//! ONNX operators on [`Tensor`]s, on any device, and the specialization pass that runs them once on
//! the CPU to learn every shape and fold constants. Floats compute in `F32`.

use super::*;
use crate::{ConvOptions, DType, Device, PoolOptions, Tensor};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// A value while running: the tensor and, for integers, their exact values on the host, which
/// operators taking shapes and indices read.
#[derive(Clone)]
pub(crate) struct Val {
    pub t: Tensor,
    pub ints: Option<Vec<i64>>,
}

impl Val {
    fn new(t: Tensor) -> Val {
        Val { t, ints: None }
    }
    fn ints(&self) -> Vec<i64> {
        match &self.ints {
            Some(v) => v.clone(),
            None => self.t.to_vec_i32().into_iter().map(i64::from).collect(),
        }
    }
    fn int_tensor(v: Vec<i64>, shape: &[usize], dev: &Device) -> Val {
        let t = v
            .iter()
            .map(|&x| x.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
        Val {
            t: Tensor::from_i32(t.collect(), shape, dev),
            ints: Some(v),
        }
    }
    pub fn kind(&self) -> Kind {
        match self.t.dtype() {
            DType::Bool => Kind::Bool,
            d if d.is_float() => Kind::Float,
            _ => Kind::Int,
        }
    }
}

pub(crate) fn upload(c: &Const, dev: &Device) -> Val {
    match c.kind {
        Kind::Float => Val::new(Tensor::from_vec(c.floats(), &c.shape, dev)),
        Kind::Int => Val::int_tensor(c.ints(), &c.shape, dev),
        Kind::Bool => {
            let mut v = Val::int_tensor(c.ints(), &c.shape, dev);
            v.t = v.t.to_dtype(DType::Bool);
            v
        }
    }
}

fn download(v: &Val) -> Const {
    let shape = v.t.shape().to_vec();
    match v.kind() {
        Kind::Float => Const::float(shape, v.t.to_vec()),
        kind => Const {
            kind,
            shape,
            data: Data::I64(v.ints()),
        },
    }
}

fn err(n: &Node, what: impl std::fmt::Display) -> Error {
    Error::Format(format!("{} {}: {what}", n.op, n.name))
}

/// Runs every node once on the CPU with zero inputs: records shapes and kinds, and keeps as
/// constants the outputs that do not depend on the inputs.
pub(crate) fn specialize(g: &mut Graph) -> Result<()> {
    let dev = Device::cpu();
    let mut vals: Vec<Option<Val>> = vec![None; g.values.len()];
    for (v, value) in g.values.iter().enumerate() {
        if let Some(c) = &value.data {
            vals[v] = Some(upload(c, &dev));
        }
    }
    for &v in &g.inputs {
        let value = &g.values[v];
        let shape = value.shape.clone().unwrap();
        let t = Tensor::zeros(&shape, &dev);
        vals[v] = Some(match value.kind {
            Kind::Float => Val::new(t),
            Kind::Int => Val::new(t.to_dtype(DType::I32)),
            Kind::Bool => Val::new(t.to_dtype(DType::Bool)),
        });
    }
    for i in 0..g.nodes.len() {
        let n = &g.nodes[i];
        let ins = n
            .inputs
            .iter()
            .map(|v| {
                v.map(|v| vals[v].clone().ok_or_else(|| err(n, "input not computed")))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let outs = eval(g, n, &ins, &dev)?;
        let constant = matches!(n.op.as_str(), "Shape" | "Size")
            || (!matches!(
                n.op.as_str(),
                "RandomNormal"
                    | "RandomUniform"
                    | "RandomNormalLike"
                    | "RandomUniformLike"
                    | "Multinomial"
                    | "Bernoulli"
            ) && n
                .inputs
                .iter()
                .flatten()
                .all(|&v| g.values[v].data.is_some()));
        let outputs = n.outputs.clone();
        for (o, val) in outputs.into_iter().zip(outs) {
            let value = &mut g.values[o];
            value.shape = Some(val.t.shape().to_vec());
            value.kind = val.kind();
            if constant {
                value.data = Some(Arc::new(download(&val)));
            }
            vals[o] = Some(val);
        }
    }
    Ok(())
}

/// Runs one node. Shape mistakes in forja panic; they become errors naming the node.
pub(crate) fn eval(g: &Graph, n: &Node, ins: &[Option<Val>], dev: &Device) -> Result<Vec<Val>> {
    let out = catch_unwind(AssertUnwindSafe(|| crate::no_grad(|| op(g, n, ins, dev))));
    match out {
        Ok(Ok(v)) if v.len() >= n.outputs.len() => Ok(v),
        Ok(Ok(_)) => Err(err(n, "too few outputs")),
        Ok(Err(e)) => Err(e),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            Err(err(n, msg))
        }
    }
}

/// `a`, negative from the end, as an index.
pub(crate) fn axis(a: i64, rank: usize) -> usize {
    if a < 0 {
        (a + rank as i64).max(0) as usize
    } else {
        a as usize
    }
}

fn one(t: Tensor) -> Result<Vec<Val>> {
    Ok(vec![Val::new(t)])
}

/// Padding `(before, after)` per spatial axis of a convolution or pooling, `auto_pad` included.
pub(crate) fn window_pads(
    n: &Node,
    size: &[usize],
    kernel: &[usize],
    stride: &[usize],
    dilation: &[usize],
) -> Vec<(usize, usize)> {
    let r = size.len();
    match n.str("auto_pad", "NOTSET").as_str() {
        "SAME_UPPER" | "SAME_LOWER" => (0..r)
            .map(|d| {
                let out = size[d].div_ceil(stride[d]);
                let span = (kernel[d] - 1) * dilation[d] + 1;
                let total = ((out - 1) * stride[d] + span).saturating_sub(size[d]);
                if n.str("auto_pad", "") == "SAME_UPPER" {
                    (total / 2, total - total / 2)
                } else {
                    (total - total / 2, total / 2)
                }
            })
            .collect(),
        "VALID" => vec![(0, 0); r],
        _ => {
            let p = n.ints("pads").unwrap_or(vec![0; 2 * r]);
            (0..r).map(|d| (p[d] as usize, p[d + r] as usize)).collect()
        }
    }
}

/// Strides and dilations of a window operator, one per spatial axis.
pub(crate) fn per_axis(n: &Node, name: &str, r: usize) -> Vec<usize> {
    n.ints(name)
        .map(|v| v.iter().map(|&s| s as usize).collect())
        .unwrap_or(vec![1; r])
}

/// The ONNX shape argument of `Reshape`: 0 copies a size, -1 takes the rest.
pub(crate) fn reshape_target(from: &[usize], spec: &[i64], allowzero: bool) -> Vec<usize> {
    let mut shape: Vec<i64> = spec
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if s == 0 && !allowzero {
                from[i] as i64
            } else {
                s
            }
        })
        .collect();
    if let Some(i) = shape.iter().position(|&s| s == -1) {
        let known: i64 = shape.iter().filter(|&&s| s != -1).product();
        shape[i] = from.iter().product::<usize>() as i64 / known.max(1);
    }
    shape.iter().map(|&s| s as usize).collect()
}

/// `x` gathered along `axis` at `idx`.
fn index_select(x: &Tensor, axis: usize, idx: &[u32]) -> Tensor {
    x.index_select(axis as isize, idx)
}

/// Axes of a reduction: attribute, or input 1 from opset 13 (ReduceSum) or 18 (the others).
fn reduce_axes(n: &Node, ins: &[Option<Val>], rank: usize) -> Option<Vec<usize>> {
    let axes = n
        .ints("axes")
        .or_else(|| ins.get(1)?.as_ref().map(Val::ints));
    match axes {
        Some(a) if !a.is_empty() => Some(a.iter().map(|&a| axis(a, rank)).collect()),
        _ if n.int("noop_with_empty_axes", 0) == 1 => None,
        _ => Some((0..rank).collect()),
    }
}

fn op(g: &Graph, n: &Node, ins: &[Option<Val>], dev: &Device) -> Result<Vec<Val>> {
    let get = |i: usize| -> Result<&Val> {
        ins.get(i)
            .and_then(Option::as_ref)
            .ok_or_else(|| err(n, format!("missing input {i}")))
    };
    let opt = |i: usize| ins.get(i).and_then(Option::as_ref);
    let x = || get(0).map(|v| &v.t);
    let y = || get(1).map(|v| &v.t);
    let alpha = |d| n.float("alpha", d);
    let float = |t: &Tensor| t.to_dtype(DType::F32);
    match n.op.as_str() {
        "Identity" => Ok(vec![get(0)?.clone()]),
        "Dropout" => {
            let mut out = vec![get(0)?.clone()];
            if n.outputs.len() > 1 {
                out.push(Val::new(
                    Tensor::ones(x()?.shape(), dev).to_dtype(DType::Bool),
                ));
            }
            Ok(out)
        }
        "Constant" => {
            if let Some(Attr::Tensor(c)) = n.attrs.get("value") {
                return Ok(vec![upload(c, dev)]);
            }
            let c = if let Some(v) = n.floats("value_floats") {
                Const::float(vec![v.len()], v)
            } else if let Some(Attr::Float(v)) = n.attrs.get("value_float") {
                Const::float(vec![], vec![*v])
            } else if let Some(Attr::Ints(v)) = n.attrs.get("value_ints") {
                Const {
                    kind: Kind::Int,
                    shape: vec![v.len()],
                    data: Data::I64(v.clone()),
                }
            } else if let Some(Attr::Int(v)) = n.attrs.get("value_int") {
                Const {
                    kind: Kind::Int,
                    shape: vec![],
                    data: Data::I64(vec![*v]),
                }
            } else {
                return Err(err(n, "constant without a value"));
            };
            Ok(vec![upload(&c, dev)])
        }
        "ConstantOfShape" => {
            let shape: Vec<usize> = get(0)?.ints().iter().map(|&s| s as usize).collect();
            let len = shape.iter().product();
            let c = match n.attrs.get("value") {
                Some(Attr::Tensor(c)) if c.kind != Kind::Float => Const {
                    kind: c.kind,
                    shape,
                    data: Data::I64(vec![c.ints()[0]; len]),
                },
                Some(Attr::Tensor(c)) => Const::float(shape, vec![c.floats()[0]; len]),
                _ => Const::float(shape, vec![0.0; len]),
            };
            Ok(vec![upload(&c, dev)])
        }
        "Shape" => {
            let r = x()?.rank() as i64;
            let clampi = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
            let (s, e) = (clampi(n.int("start", 0)), clampi(n.int("end", r)));
            let dims: Vec<i64> = x()?.shape()[s..e.max(s)]
                .iter()
                .map(|&d| d as i64)
                .collect();
            let len = dims.len();
            Ok(vec![Val::int_tensor(dims, &[len], dev)])
        }
        "Size" => Ok(vec![Val::int_tensor(vec![x()?.len() as i64], &[], dev)]),
        "Cast" => {
            let to = n.int("to", 1);
            let v = get(0)?;
            Ok(vec![match onnx::kind_of(to)? {
                Kind::Float => Val::new(float(&v.t)),
                Kind::Int if v.kind() == Kind::Float => Val::new(v.t.to_dtype(DType::I32)),
                Kind::Int => Val {
                    t: v.t.to_dtype(DType::I32),
                    ints: v.ints.clone(),
                },
                Kind::Bool => {
                    let b = v.t.ne(&Tensor::zeros(&[], dev).to_dtype(v.t.dtype()));
                    let ints = v
                        .ints
                        .as_ref()
                        .map(|i| i.iter().map(|&x| (x != 0) as i64).collect());
                    Val { t: b, ints }
                }
            }])
        }

        // Elementwise
        "Abs" => one(x()?.abs()),
        "Neg" => one(x()?.neg()),
        "Exp" => one(x()?.exp()),
        "Log" => one(x()?.ln()),
        "Sqrt" => one(x()?.sqrt()),
        "Reciprocal" => one(x()?.recip()),
        "Floor" => one(x()?.floor()),
        "Ceil" => one(x()?.ceil()),
        "Erf" => one(x()?.erf()),
        "Sin" => one(x()?.sin()),
        "Cos" => one(x()?.cos()),
        "Tanh" => one(x()?.tanh()),
        "Sigmoid" => one(x()?.sigmoid()),
        "Relu" => one(x()?.relu()),
        "LeakyRelu" => one(x()?.leaky_relu(alpha(0.01))),
        "Elu" => one(x()?.elu(alpha(1.0))),
        "Softplus" => one(x()?.softplus()),
        "HardSigmoid" => one(x()?.hard_sigmoid(alpha(0.2), n.float("beta", 0.5))),
        "HardSwish" => one(x()?.hard_swish()),
        "Mish" => one(x()?.mish()),
        "Gelu" if n.str("approximate", "none") == "tanh" => one(x()?.gelu()),
        "Gelu" => one(x()?.gelu_erf()),
        "PRelu" => one(&x()?.relu() - &(&x()?.neg().relu() * y()?)),
        "Clip" => {
            let t = x()?;
            let bound = |i: usize, name: &str| -> Option<f32> {
                opt(i).map(|v| v.t.to_vec()[0]).or(match n.attrs.get(name) {
                    Some(Attr::Float(v)) => Some(*v),
                    _ => None,
                })
            };
            let (lo, hi) = (bound(1, "min"), bound(2, "max"));
            if t.dtype().is_float() {
                return one(t.clamp(lo.unwrap_or(f32::NEG_INFINITY), hi.unwrap_or(f32::INFINITY)));
            }
            let mut v = t.clone();
            if let Some(lo) = lo {
                v = v.maximum(&Tensor::full(lo, &[], dev).to_dtype(t.dtype()));
            }
            if let Some(hi) = hi {
                v = v.minimum(&Tensor::full(hi, &[], dev).to_dtype(t.dtype()));
            }
            one(v)
        }
        "Add" | "Sub" | "Mul" | "Div" | "Pow" => {
            let (a, b) = (get(0)?, get(1)?);
            if let (Some(p), Some(q)) = (&a.ints, &b.ints) {
                // Shape arithmetic stays exact on the host.
                let shape = broadcast_shape(a.t.shape(), b.t.shape());
                let (ia, ib) = (
                    source_index(a.t.shape(), &shape),
                    source_index(b.t.shape(), &shape),
                );
                // Integer division truncates, as in onnxruntime.
                let f = |x: i64, y: i64| match n.op.as_str() {
                    "Add" => x + y,
                    "Sub" => x - y,
                    "Mul" => x * y,
                    "Div" => x.checked_div(y).unwrap_or(0),
                    _ => x.pow(y.max(0) as u32),
                };
                let v = ia.iter().zip(&ib).map(|(&i, &j)| f(p[i], q[j])).collect();
                return Ok(vec![Val::int_tensor(v, &shape, dev)]);
            }
            let (a, b) = (&a.t, &b.t);
            one(match n.op.as_str() {
                "Add" => a + b,
                "Sub" => a - b,
                "Mul" => a * b,
                "Div" if !a.dtype().is_float() && !b.dtype().is_float() => {
                    (a / b).floor().to_dtype(DType::I32)
                }
                "Div" => a / b,
                _ if b.len() == 1 => a.powf(b.to_vec()[0]),
                _ => a.pow(b),
            })
        }
        "Max" | "Min" | "Sum" | "Mean" => {
            let all: Vec<&Tensor> = ins.iter().flatten().map(|v| &v.t).collect();
            let mut acc = all[0].clone();
            for t in &all[1..] {
                acc = match n.op.as_str() {
                    "Max" => acc.maximum(t),
                    "Min" => acc.minimum(t),
                    _ => &acc + *t,
                };
            }
            one(if n.op == "Mean" {
                &acc * (1.0 / all.len() as f32)
            } else {
                acc
            })
        }
        "Equal" => one(x()?.eq(y()?)),
        "Less" => one(x()?.lt(y()?)),
        "LessOrEqual" => one(x()?.le(y()?)),
        "Greater" => one(x()?.gt(y()?)),
        "GreaterOrEqual" => one(x()?.ge(y()?)),
        "Not" => one(x()?.eq(&Tensor::zeros(&[], dev).to_dtype(x()?.dtype()))),
        "Where" => one(Tensor::where_(x()?, y()?, &get(2)?.t)),

        // Shapes
        "Reshape" => {
            let spec = n
                .ints("shape")
                .unwrap_or_else(|| ins[1].as_ref().map(Val::ints).unwrap_or_default());
            let shape = reshape_target(x()?.shape(), &spec, n.int("allowzero", 0) == 1);
            reshaped(get(0)?, &shape)
        }
        "Flatten" => {
            let a = axis(n.int("axis", 1), x()?.rank());
            let rows = x()?.shape()[..a].iter().product::<usize>();
            reshaped(get(0)?, &[rows, x()?.len() / rows.max(1)])
        }
        "Squeeze" => {
            let t = x()?;
            let r = t.rank();
            let axes = n.ints("axes").or_else(|| opt(1).map(Val::ints));
            let drop: Vec<usize> = match axes {
                Some(a) => a.iter().map(|&a| axis(a, r)).collect(),
                None => (0..r).filter(|&d| t.shape()[d] == 1).collect(),
            };
            let shape: Vec<usize> = (0..r)
                .filter(|d| !drop.contains(d))
                .map(|d| t.shape()[d])
                .collect();
            reshaped(get(0)?, &shape)
        }
        "Unsqueeze" => {
            let axes = n
                .ints("axes")
                .or_else(|| opt(1).map(Val::ints))
                .unwrap_or_default();
            let rank = x()?.rank() + axes.len();
            let mut axes: Vec<usize> = axes.iter().map(|&a| axis(a, rank)).collect();
            axes.sort();
            let mut shape = x()?.shape().to_vec();
            for a in axes {
                shape.insert(a, 1);
            }
            reshaped(get(0)?, &shape)
        }
        "Transpose" => {
            let r = x()?.rank();
            let perm: Vec<usize> = n.ints("perm").map_or((0..r).rev().collect(), |p| {
                p.iter().map(|&a| a as usize).collect()
            });
            one(x()?.permute(&perm))
        }
        "Expand" => {
            let spec: Vec<usize> = get(1)?.ints().iter().map(|&s| s as usize).collect();
            let rank = spec.len().max(x()?.rank());
            let pad = |s: &[usize]| [vec![1; rank - s.len()], s.to_vec()].concat();
            let (a, b) = (pad(x()?.shape()), pad(&spec));
            let shape: Vec<usize> = a
                .iter()
                .zip(&b)
                .map(|(&a, &b)| if a == 1 { b } else { a })
                .collect();
            one(x()?.reshape(&a).expand(&shape))
        }
        "Concat" => {
            let r = x()?.rank();
            let a = axis(n.int("axis", 0), r);
            let vals: Vec<&Val> = ins.iter().flatten().collect();
            if vals.iter().all(|v| v.ints.is_some()) && r == 1 {
                let v = vals.iter().flat_map(|v| v.ints()).collect::<Vec<_>>();
                let len = v.len();
                return Ok(vec![Val::int_tensor(v, &[len], dev)]);
            }
            let parts: Vec<&Tensor> = vals
                .iter()
                .map(|v| &v.t)
                .filter(|t| !t.is_empty())
                .collect();
            if parts.is_empty() {
                return Ok(vec![get(0)?.clone()]);
            }
            one(Tensor::cat(&parts, a as isize))
        }
        "Split" => {
            let a = axis(n.int("axis", 0), x()?.rank());
            let len = x()?.shape()[a];
            let sizes: Vec<usize> = match n.ints("split").or_else(|| opt(1).map(Val::ints)) {
                Some(s) => s.iter().map(|&s| s as usize).collect(),
                None => {
                    let parts = n.int("num_outputs", n.outputs.len() as i64) as usize;
                    let each = len.div_ceil(parts);
                    (0..parts)
                        .map(|i| each.min(len - (i * each).min(len)))
                        .collect()
                }
            };
            let mut start = 0;
            let mut out = Vec::new();
            for s in sizes {
                out.push(Val::new(x()?.narrow(a as isize, start, s)));
                start += s;
            }
            Ok(out)
        }
        "Slice" => {
            let t = x()?;
            let r = t.rank();
            let (starts, ends) = match n.ints("starts") {
                Some(s) => (s, n.ints("ends").unwrap_or_default()),
                None => (get(1)?.ints(), get(2)?.ints()),
            };
            let axes = n
                .ints("axes")
                .or_else(|| opt(3).map(Val::ints))
                .unwrap_or((0..starts.len() as i64).collect());
            let steps = opt(4).map(Val::ints).unwrap_or(vec![1; starts.len()]);
            let mut y = t.clone();
            let mut ints = get(0)?.ints.clone().filter(|_| r == 1);
            for i in 0..starts.len() {
                let a = axis(axes[i], r);
                let dim = t.shape()[a] as i64;
                let step = steps[i];
                let idx: Vec<u32> = if step > 0 {
                    let c = |v: i64| if v < 0 { (v + dim).max(0) } else { v.min(dim) };
                    (c(starts[i])..c(ends[i]))
                        .step_by(step as usize)
                        .map(|i| i as u32)
                        .collect()
                } else {
                    let c = |v: i64| {
                        if v < 0 {
                            (v + dim).max(-1)
                        } else {
                            v.min(dim - 1)
                        }
                    };
                    let (s, e) = (c(starts[i]), c(ends[i]));
                    let mut v = Vec::new();
                    let mut k = s;
                    while k > e {
                        v.push(k as u32);
                        k += step;
                    }
                    v
                };
                if let Some(iv) = &mut ints {
                    *iv = idx.iter().map(|&k| iv[k as usize]).collect();
                }
                let contiguous = step == 1;
                y = if contiguous {
                    let s = idx.first().copied().unwrap_or(0) as usize;
                    y.narrow(a as isize, s, idx.len())
                } else {
                    index_select(&y, a, &idx)
                };
            }
            match ints {
                Some(iv) => {
                    let len = iv.len();
                    Ok(vec![Val::int_tensor(iv, &[len], dev)])
                }
                None => one(y),
            }
        }
        "Gather" => {
            let t = x()?;
            let a = axis(n.int("axis", 0), t.rank());
            let iv = get(1)?;
            let dim = t.shape()[a] as i64;
            let raw = iv.ints();
            let idx: Vec<u32> = raw
                .iter()
                .map(|&i| if i < 0 { i + dim } else { i } as u32)
                .collect();
            let mut shape = t.shape()[..a].to_vec();
            shape.extend(iv.t.shape());
            shape.extend(&t.shape()[a + 1..]);
            if let (Some(src), 1) = (&get(0)?.ints, t.rank()) {
                let v = idx.iter().map(|&i| src[i as usize]).collect();
                return Ok(vec![Val::int_tensor(v, &shape, dev)]);
            }
            one(index_select(t, a, &idx).reshape(&shape))
        }
        "Pad" => {
            let t = x()?;
            let mode = n.str("mode", "constant");
            if mode != "constant" {
                return Err(err(n, format!("mode {mode} is not supported")));
            }
            let pads = n
                .ints("pads")
                .unwrap_or_else(|| ins[1].as_ref().map(Val::ints).unwrap_or_default());
            let r = t.rank();
            let axes: Vec<usize> = opt(3)
                .map(|v| v.ints().iter().map(|&a| axis(a, r)).collect())
                .unwrap_or((0..r).collect());
            let k = axes.len();
            if pads.iter().any(|&p| p < 0) {
                return Err(err(n, "negative pads are not supported"));
            }
            let mut pairs = vec![(0, 0); r];
            for (i, &a) in axes.iter().enumerate() {
                pairs[a] = (pads[i] as usize, pads[i + k] as usize);
            }
            let value = opt(2)
                .map(|v| v.t.to_vec()[0])
                .unwrap_or(n.float("value", 0.0));
            one(t.pad_value(&pairs, value))
        }

        // Products
        "MatMul" => {
            let (mut a, mut b) = (float(x()?), float(y()?));
            // forja's optimizer folds transposes of the last two axes into these attributes.
            if n.int("transA", 0) == 1 {
                a = a.transpose(-1, -2);
            }
            if n.int("transB", 0) == 1 {
                b = b.transpose(-1, -2);
            }
            let a2 = if a.rank() == 1 {
                a.reshape(&[1, a.len()])
            } else {
                a.clone()
            };
            let b2 = if b.rank() == 1 {
                b.reshape(&[b.len(), 1])
            } else {
                b.clone()
            };
            let out = a2.matmul(&b2);
            let mut shape = out.shape().to_vec();
            if b.rank() == 1 {
                shape.pop();
            }
            if a.rank() == 1 {
                shape.remove(shape.len() - if b.rank() == 1 { 1 } else { 2 });
            }
            one(out.reshape(&shape))
        }
        "Gemm" => {
            let mut a = float(x()?);
            if n.int("transA", 0) == 1 {
                a = a.transpose(-1, -2);
            }
            let b = float(y()?);
            let mut out = if n.int("transB", 0) == 1 {
                a.matmul_t(&b)
            } else {
                a.matmul(&b)
            };
            let al = n.float("alpha", 1.0);
            if al != 1.0 {
                out = &out * al;
            }
            if let Some(c) = opt(2) {
                let beta = n.float("beta", 1.0);
                out = &out
                    + &if beta == 1.0 {
                        c.t.clone()
                    } else {
                        &c.t * beta
                    };
            }
            one(out)
        }
        "Softmax" | "LogSoftmax" => {
            let t = x()?;
            let log = n.op == "LogSoftmax";
            let f = |t: &Tensor, a: isize| if log { t.log_softmax(a) } else { t.softmax(a) };
            if g.opset >= 13 {
                return one(f(t, axis(n.int("axis", -1), t.rank()) as isize));
            }
            // Before opset 13 the axes from `axis` on are flattened into one.
            let a = axis(n.int("axis", 1), t.rank());
            let rows: usize = t.shape()[..a].iter().product();
            one(f(&t.reshape(&[rows, t.len() / rows.max(1)]), 1).reshape(t.shape()))
        }

        // Windows
        "Conv" => {
            let (t, w) = (x()?, y()?);
            let r = t.rank() - 2;
            let kernel = &w.shape()[2..];
            let (stride, dilation) = (per_axis(n, "strides", r), per_axis(n, "dilations", r));
            let o = ConvOptions {
                padding: window_pads(n, &t.shape()[2..], kernel, &stride, &dilation),
                stride,
                dilation,
                groups: n.int("group", 1) as usize,
                output_padding: Vec::new(),
            };
            let mut out = t.conv(w, &o);
            if let Some(b) = opt(2) {
                let mut shape = vec![1; t.rank()];
                shape[1] = b.t.len();
                out = &out + &b.t.reshape(&shape);
            }
            one(out)
        }
        "ConvTranspose" => {
            let (t, w) = (x()?, y()?);
            let r = t.rank() - 2;
            if n.ints("output_shape").is_some() || n.str("auto_pad", "NOTSET") != "NOTSET" {
                return Err(err(n, "output_shape and auto_pad are not supported"));
            }
            let p = n.ints("pads").unwrap_or(vec![0; 2 * r]);
            let o = ConvOptions {
                stride: per_axis(n, "strides", r),
                dilation: per_axis(n, "dilations", r),
                padding: (0..r).map(|d| (p[d] as usize, p[d + r] as usize)).collect(),
                groups: n.int("group", 1) as usize,
                output_padding: n
                    .ints("output_padding")
                    .map(|v| v.iter().map(|&s| s as usize).collect())
                    .unwrap_or_default(),
            };
            let mut out = t.conv_transpose(w, &o);
            if let Some(b) = opt(2) {
                let mut shape = vec![1; t.rank()];
                shape[1] = b.t.len();
                out = &out + &b.t.reshape(&shape);
            }
            one(out)
        }
        "MaxPool" | "AveragePool" | "LpPool" => {
            let t = x()?;
            if n.op == "LpPool" || n.outputs.len() > 1 {
                return Err(err(n, "pooling indices and LpPool are not supported"));
            }
            let kernel: Vec<usize> = n
                .ints("kernel_shape")
                .unwrap_or_default()
                .iter()
                .map(|&k| k as usize)
                .collect();
            let r = kernel.len();
            let (stride, dilation) = (per_axis(n, "strides", r), per_axis(n, "dilations", r));
            let o = PoolOptions {
                padding: window_pads(n, &t.shape()[2..], &kernel, &stride, &dilation),
                kernel,
                stride,
                dilation,
                ceil_mode: n.int("ceil_mode", 0) == 1,
                count_include_pad: n.int("count_include_pad", 0) == 1,
            };
            one(if n.op == "MaxPool" {
                t.max_pool(&o)
            } else {
                t.avg_pool(&o)
            })
        }
        "GlobalAveragePool" | "GlobalMaxPool" => {
            let t = x()?;
            let axes: Vec<isize> = (2..t.rank() as isize).collect();
            if n.op == "GlobalAveragePool" {
                return one(t.mean_axes(&axes));
            }
            let mut y = t.clone();
            for &a in &axes {
                y = y.max_axis(a);
            }
            one(y)
        }

        // Normalization
        "BatchNormalization" => {
            if n.int("training_mode", 0) == 1 {
                return Err(err(n, "training mode is not supported"));
            }
            let t = x()?;
            let (scale, shift) = batch_norm_affine(n, |i| get(i).map(|v| v.t.to_vec()))?;
            let mut shape = vec![1; t.rank()];
            shape[1] = scale.len();
            let s = Tensor::from_vec(scale, &shape, dev);
            let b = Tensor::from_vec(shift, &shape, dev);
            one(&(t * &s) + &b)
        }
        "LayerNormalization" => {
            let t = x()?;
            if n.outputs.len() > 1 {
                return Err(err(n, "mean and deviation outputs are not supported"));
            }
            let a = axis(n.int("axis", -1), t.rank());
            let axes: Vec<isize> = (a as isize..t.rank() as isize).collect();
            let mut out = &t.normalize(&axes, n.float("epsilon", 1e-5)) * y()?;
            if let Some(b) = opt(2) {
                out = &out + &b.t;
            }
            one(out)
        }
        "InstanceNormalization" => {
            let t = x()?;
            let axes: Vec<isize> = (2..t.rank() as isize).collect();
            let mut shape = vec![1; t.rank()];
            shape[1] = t.shape()[1];
            let out = &t.normalize(&axes, n.float("epsilon", 1e-5)) * &y()?.reshape(&shape);
            one(&out + &get(2)?.t.reshape(&shape))
        }

        // Reductions
        "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd"
        | "ReduceSumSquare" | "ReduceL2" | "ReduceL1" => {
            let t = x()?;
            let Some(axes) = reduce_axes(n, ins, t.rank()) else {
                return Ok(vec![get(0)?.clone()]);
            };
            let src = match n.op.as_str() {
                "ReduceSumSquare" | "ReduceL2" => t.square(),
                "ReduceL1" => t.abs(),
                _ => t.clone(),
            };
            let mut y = src;
            for &a in &axes {
                y = match n.op.as_str() {
                    "ReduceMean" => y.mean_axis(a as isize),
                    "ReduceMax" => y.max_axis(a as isize),
                    "ReduceMin" => y.min_axis(a as isize),
                    "ReduceProd" => y.prod_axis(a as isize),
                    _ => y.sum_axis(a as isize),
                };
            }
            if n.op == "ReduceL2" {
                y = y.sqrt();
            }
            if n.int("keepdims", 1) == 0 {
                let shape: Vec<usize> = (0..t.rank())
                    .filter(|d| !axes.contains(d))
                    .map(|d| y.shape()[d])
                    .collect();
                y = y.reshape(&shape);
            }
            one(y)
        }
        "ArgMax" | "ArgMin" => {
            let t = x()?;
            let a = axis(n.int("axis", 0), t.rank());
            if n.int("select_last_index", 0) == 1 {
                return Err(err(n, "select_last_index is not supported"));
            }
            let mut y = if n.op == "ArgMax" {
                t.argmax_axis(a as isize)
            } else {
                t.argmin_axis(a as isize)
            };
            if n.int("keepdims", 1) == 0 {
                let mut shape = t.shape().to_vec();
                shape.remove(a);
                y = y.reshape(&shape);
            }
            one(y)
        }
        other => Err(err(n, format!("operator {other} is not supported"))),
    }
}

/// NumPy broadcasting of two shapes.
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let r = a.len().max(b.len());
    let at = |s: &[usize], i: usize| {
        if i + s.len() >= r {
            s[i + s.len() - r]
        } else {
            1
        }
    };
    (0..r).map(|i| at(a, i).max(at(b, i))).collect()
}

/// For each element of `to`, the element of a tensor of shape `from` broadcast onto it.
fn source_index(from: &[usize], to: &[usize]) -> Vec<usize> {
    let lead = to.len() - from.len();
    let total: usize = to.iter().product();
    (0..total)
        .map(|mut flat| {
            let (mut src, mut stride) = (0, 1);
            for d in (0..to.len()).rev() {
                let i = flat % to[d];
                flat /= to[d];
                if d >= lead {
                    let size = from[d - lead];
                    if size != 1 {
                        src += i * stride;
                    }
                    stride *= size;
                }
            }
            src
        })
        .collect()
}

fn reshaped(v: &Val, shape: &[usize]) -> Result<Vec<Val>> {
    Ok(vec![Val {
        t: v.t.reshape(shape),
        ints: v.ints.clone(),
    }])
}

/// Scale and shift per channel of an inference `BatchNormalization`: `x * scale + shift`.
pub(crate) fn batch_norm_affine(
    n: &Node,
    input: impl Fn(usize) -> Result<Vec<f32>>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let eps = n.float("epsilon", 1e-5);
    let (gamma, beta, mean, var) = (input(1)?, input(2)?, input(3)?, input(4)?);
    let scale: Vec<f32> = gamma
        .iter()
        .zip(&var)
        .map(|(&g, &v)| g / (v + eps).sqrt())
        .collect();
    let shift = beta
        .iter()
        .zip(&mean)
        .zip(&scale)
        .map(|((&b, &m), &s)| b - m * s)
        .collect();
    Ok((scale, shift))
}
