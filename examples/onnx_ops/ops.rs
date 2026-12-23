//! ONNX operators in terms of forja's public API.

use crate::{Node, V};
use forja::{DType, Tensor};

pub type Out = Result<Vec<V>, String>;

#[macro_export]
macro_rules! bail {
    ($($t:tt)*) => { return Err(format!($($t)*)) };
}

pub fn one(t: Tensor) -> Out {
    Ok(vec![V::new(t)])
}

/// `axis`, negative from the end, as an index.
pub fn axis(a: i64, rank: usize) -> usize {
    if a < 0 { (a + rank as i64) as usize } else { a as usize }
}

pub fn get(ins: &[Option<V>], i: usize) -> Result<&Tensor, String> {
    ins.get(i).and_then(Option::as_ref).map(|v| &v.t).ok_or(format!("missing input {i}"))
}

pub fn opt(ins: &[Option<V>], i: usize) -> Option<&V> {
    ins.get(i).and_then(Option::as_ref)
}

pub fn scalar(c: f32, like: &Tensor) -> Tensor {
    Tensor::full(c, &[], like.device()).to_dtype(like.dtype().max_float())
}

trait FloatOf {
    fn max_float(self) -> DType;
}
impl FloatOf for DType {
    /// The type a float constant takes next to a tensor of this type.
    fn max_float(self) -> DType {
        if self.is_float() { self } else { DType::F32 }
    }
}

pub fn maximum(a: &Tensor, b: &Tensor) -> Tensor {
    a.maximum(b)
}
pub fn minimum(a: &Tensor, b: &Tensor) -> Tensor {
    a.minimum(b)
}

/// The ONNX type `to` as forja keeps it: types of 16 bits or fewer as they are, wider integers
/// and doubles as the `I32` and `F32` they are computed in, as the inputs are.
pub fn onnx_type(to: i64) -> Result<DType, String> {
    Ok(match to {
        1 | 11 => DType::F32,
        10 => DType::F16,
        16 => DType::BF16,
        2 => DType::U8,
        3 => DType::I8,
        4 => DType::U16,
        5 => DType::I16,
        6 | 7 | 12 | 13 => DType::I32,
        9 => DType::Bool,
        17 => DType::F8E4M3FN,
        18 => DType::F8E4M3FNUZ,
        19 => DType::F8E5M2,
        20 => DType::F8E5M2FNUZ,
        21 => DType::U4,
        22 => DType::I4,
        23 => DType::F4E2M1,
        25 => DType::U2,
        26 => DType::I2,
        other => bail!("type {other}"),
    })
}

/// `Cast` to `to`: 8- and 4-bit floats saturate unless `saturate` is 0.
pub fn cast(n: &Node, x: &Tensor, to: DType) -> Tensor {
    if n.int("saturate", 1) == 1 { x.to_dtype_saturated(to) } else { x.to_dtype(to) }
}

/// Axes of a reduction: attribute, or input 1 from opset 13 (ReduceSum) or 18 (the others).
pub fn reduce_axes(n: &Node, ins: &[Option<V>], rank: usize) -> Option<Vec<usize>> {
    let axes = n.ints("axes").or_else(|| opt(ins, 1).map(V::ints));
    match axes {
        Some(a) if !a.is_empty() => Some(a.iter().map(|&a| axis(a, rank)).collect()),
        _ if n.int("noop_with_empty_axes", 0) == 1 => None,
        _ => Some((0..rank).collect()),
    }
}

pub fn reduce(n: &Node, ins: &[Option<V>], f: impl Fn(&Tensor, isize) -> Tensor) -> Result<Tensor, String> {
    let x = get(ins, 0)?;
    let Some(axes) = reduce_axes(n, ins, x.rank()) else {
        return Ok(x.clone());
    };
    let mut y = x.clone();
    for &a in &axes {
        y = f(&y, a as isize);
    }
    if n.int("keepdims", 1) == 0 {
        let shape: Vec<usize> = (0..x.rank()).filter(|d| !axes.contains(d)).map(|d| y.shape()[d]).collect();
        y = y.reshape(&shape);
    }
    Ok(y)
}

pub fn softmax_like(n: &Node, x: &Tensor, log: bool) -> Tensor {
    let f = |t: &Tensor, a: isize| if log { t.log_softmax(a) } else { t.softmax(a) };
    if n.opset >= 13 {
        let a = axis(n.int("axis", -1), x.rank());
        return f(x, a as isize);
    }
    // Before opset 13 the axes from `axis` on are flattened into one.
    let a = axis(n.int("axis", 1), x.rank());
    let rows: usize = x.shape()[..a].iter().product();
    let cols: usize = x.shape()[a..].iter().product();
    f(&x.reshape(&[rows, cols]), 1).reshape(x.shape())
}

/// Rows `idx` of `axis`.
pub fn index_select(x: &Tensor, axis: usize, idx: &[u32]) -> Tensor {
    let mut perm: Vec<usize> = (0..x.rank()).collect();
    perm.remove(axis);
    perm.insert(0, axis);
    let front = x.permute(&perm);
    let rest: Vec<usize> = front.shape()[1..].to_vec();
    let rows = front.reshape(&[front.shape()[0], rest.iter().product()]).select(idx);
    let mut inverse = vec![0; x.rank()];
    for (i, &p) in perm.iter().enumerate() {
        inverse[p] = i;
    }
    rows.reshape(&[&[idx.len()][..], &rest].concat()).permute(&inverse)
}

/// The ONNX shape argument of Reshape: 0 copies a dimension, -1 takes the rest.
pub fn reshape_target(x: &Tensor, spec: &[i64], allowzero: bool) -> Vec<usize> {
    let mut shape: Vec<i64> = spec
        .iter()
        .enumerate()
        .map(|(i, &s)| if s == 0 && !allowzero { x.shape()[i] as i64 } else { s })
        .collect();
    if let Some(i) = shape.iter().position(|&s| s == -1) {
        let known: i64 = shape.iter().filter(|&&s| s != -1).product();
        shape[i] = x.len() as i64 / known.max(1);
    }
    shape.iter().map(|&s| s as usize).collect()
}

pub fn unsqueeze(x: &Tensor, axes: &[i64]) -> Tensor {
    let rank = x.rank() + axes.len();
    let mut axes: Vec<usize> = axes.iter().map(|&a| axis(a, rank)).collect();
    axes.sort();
    let mut shape = x.shape().to_vec();
    for a in axes {
        shape.insert(a, 1);
    }
    x.reshape(&shape)
}

fn floor(x: &Tensor) -> Tensor {
    let t = x.to_dtype(DType::I32).to_dtype(x.dtype());
    &t - &x.lt(&t).to_dtype(x.dtype())
}

/// Half-precision inputs run in `F32` and the results are rounded back once, as runtimes do.
pub fn run(n: &Node, ins: &[Option<V>]) -> Out {
    let half = ins.iter().flatten().map(|v| v.t.dtype()).find(|d| matches!(d, DType::F16 | DType::BF16));
    let keep = ["Cast", "CastLike", "Shape", "Size", "Identity", "Reshape", "Constant"];
    match half {
        Some(h) if !keep.contains(&n.op) => {
            let wide: Vec<Option<V>> = ins
                .iter()
                .map(|v| v.as_ref().map(|v| if v.t.dtype() == h { V::new(v.t.to_dtype(DType::F32)) } else { v.clone() }))
                .collect();
            let out = run_op(n, &wide)?;
            Ok(out.into_iter().map(|v| if v.t.dtype() == DType::F32 { V::new(v.t.to_dtype(h)) } else { v }).collect())
        }
        _ => run_op(n, ins),
    }
}

fn run_op(n: &Node, ins: &[Option<V>]) -> Out {
    if let Some(out) = crate::more::run(n, ins) {
        return out;
    }
    let x = || get(ins, 0);
    let y = || get(ins, 1);
    let alpha = |d| n.float("alpha", d);
    match n.op {
        "Identity" => one(x()?.clone()),
        "Abs" => one(x()?.abs()),
        "Neg" => one(x()?.neg()),
        "Exp" => one(x()?.exp()),
        "Log" => one(x()?.ln()),
        "Sqrt" => one(x()?.sqrt()),
        "Tanh" => one(x()?.tanh()),
        "Sigmoid" => one(x()?.sigmoid()),
        "Relu" => one(x()?.relu()),
        "Reciprocal" => one(&scalar(1.0, x()?) / x()?),
        "Add" => one(x()? + y()?),
        "Sub" => one(x()? - y()?),
        "Mul" => one(x()? * y()?),
        "Div" => {
            let q = x()? / y()?;
            let int = x()?.dtype().promote_is_int(y()?.dtype());
            one(if int { q.to_dtype(DType::I32) } else { q })
        }
        "Equal" => one(x()?.eq(y()?)),
        "Less" => one(x()?.lt(y()?)),
        "LessOrEqual" => one(x()?.le(y()?)),
        "Greater" => one(x()?.gt(y()?)),
        "GreaterOrEqual" => one(x()?.ge(y()?)),
        "Not" => one((&(x()? * -1.0) + 1.0).to_dtype(DType::Bool)),
        "And" => one((x()? * y()?).to_dtype(DType::Bool)),
        "Or" => one((x()? + y()?).to_dtype(DType::Bool)),
        "Xor" => one(x()?.ne(y()?)),
        "Where" => {
            one(Tensor::where_(x()?, y()?, get(ins, 2)?))
        }
        "Sum" | "Mean" | "Max" | "Min" => {
            let all: Vec<&Tensor> = ins.iter().flatten().map(|v| &v.t).collect();
            let mut acc = all[0].clone();
            for t in &all[1..] {
                acc = match n.op {
                    "Max" => maximum(&acc, t),
                    "Min" => minimum(&acc, t),
                    _ => &acc + *t,
                };
            }
            one(if n.op == "Mean" { &acc * (1.0 / all.len() as f32) } else { acc })
        }
        "LeakyRelu" => one(&x()?.relu() - &(&x()?.neg().relu() * alpha(0.01))),
        "PRelu" => one(&x()?.relu() - &(&x()?.neg().relu() * y()?)),
        "Elu" => {
            let neg = x()?.neg().relu().neg();
            one(&x()?.relu() + &(&(neg.exp() - 1.0) * alpha(1.0)))
        }
        "Celu" => {
            let a = alpha(1.0);
            let neg = (x()? * (1.0 / a)).neg().relu().neg();
            one(&x()?.relu() + &(&(neg.exp() - 1.0) * a))
        }
        "Selu" => {
            let (a, g) = (alpha(1.673_263_2), n.float("gamma", 1.050_701));
            let neg = x()?.neg().relu().neg();
            one(&(&x()?.relu() + &(&(neg.exp() - 1.0) * a)) * g)
        }
        "Softplus" => one((x()?.exp() + 1.0).ln()),
        "Softsign" => one(x()? / &(x()?.abs() + 1.0)),
        "HardSigmoid" => {
            let v = &(x()? * alpha(0.2)) + n.float("beta", 0.5);
            one(&v.relu() - &(&v - 1.0).relu())
        }
        "HardSwish" => {
            let v = &(x()? * (1.0 / 6.0)) + 0.5;
            one(x()? * &(&v.relu() - &(&v - 1.0).relu()))
        }
        "ThresholdedRelu" => one(x()? * &(x()? - alpha(1.0)).step()),
        "Mish" => one(x()? * &(x()?.exp() + 1.0).ln().tanh()),
        "Swish" => one(x()? * &(x()? * alpha(1.0)).sigmoid()),
        "Gelu" if n.string("approximate", "none") == "tanh" => one(x()?.gelu()),
        "Sign" => one(&x()?.step() - &x()?.neg().step()),
        "Clip" => {
            let mut v = x()?.clone();
            let lo = opt(ins, 1).map(|v| v.t.clone()).or(n.has("min").then(|| scalar(n.float("min", 0.0), &v)));
            let hi = opt(ins, 2).map(|v| v.t.clone()).or(n.has("max").then(|| scalar(n.float("max", 0.0), &v)));
            if let Some(lo) = lo {
                v = maximum(&v, &lo);
            }
            if let Some(hi) = hi {
                v = minimum(&v, &hi);
            }
            one(v)
        }
        "Pow" => {
            let (a, b) = (x()?, y()?);
            if b.len() == 1 {
                return one(a.powf(b.to_vec()[0]));
            }
            one((b * &a.ln()).exp())
        }
        "IsNaN" => one(x()?.ne(x()?)),
        "IsInf" => {
            let inf = scalar(f32::INFINITY, x()?);
            let (pos, neg) = (n.int("detect_positive", 1), n.int("detect_negative", 1));
            let p = x()?.eq(&inf).to_dtype(DType::I32);
            let m = x()?.eq(&inf.neg()).to_dtype(DType::I32);
            one((&(&p * pos as f32) + &(&m * neg as f32)).to_dtype(DType::Bool))
        }
        "Expm1" => one(x()?.exp() - 1.0),
        "Log1p" => one((x()? + 1.0).ln()),
        "Floor" => one(floor(x()?)),
        "Ceil" => one(floor(&x()?.neg()).neg()),
        "Cast" => one(cast(n, x()?, onnx_type(n.int("to", 1))?)),
        "CastLike" => one(cast(n, x()?, y()?.dtype())),
        "Dropout" => {
            let mut out = vec![V::new(x()?.clone())];
            if n.outputs > 1 {
                out.push(V::new(Tensor::ones(x()?.shape(), x()?.device()).to_dtype(DType::Bool)));
            }
            Ok(out)
        }
        "Reshape" => {
            let spec = n.ints("shape").unwrap_or_else(|| ins[1].as_ref().unwrap().ints());
            one(x()?.reshape(&reshape_target(x()?, &spec, n.int("allowzero", 0) == 1)))
        }
        "Flatten" => {
            let a = axis(n.int("axis", 1), x()?.rank());
            let rows = x()?.shape()[..a].iter().product();
            one(x()?.reshape(&[rows, x()?.len() / rows.max(1)]))
        }
        "Squeeze" => {
            let axes = n.ints("axes").or_else(|| opt(ins, 1).map(V::ints));
            let t = x()?;
            let r = t.rank();
            let drop: Vec<usize> = match axes {
                Some(a) => a.iter().map(|&a| axis(a, r)).collect(),
                None => (0..r).filter(|&d| t.shape()[d] == 1).collect(),
            };
            let shape: Vec<usize> = (0..r).filter(|d| !drop.contains(d)).map(|d| t.shape()[d]).collect();
            one(t.reshape(&shape))
        }
        "Unsqueeze" => {
            let axes = n.ints("axes").unwrap_or_else(|| ins[1].as_ref().unwrap().ints());
            one(unsqueeze(x()?, &axes))
        }
        "Transpose" => {
            let r = x()?.rank();
            let perm = n.ints("perm").map_or((0..r).rev().collect(), |p| p.iter().map(|&a| a as usize).collect::<Vec<_>>());
            one(x()?.permute(&perm))
        }
        "Expand" => {
            let spec: Vec<usize> = ins[1].as_ref().unwrap().ints().iter().map(|&s| s as usize).collect();
            let rank = spec.len().max(x()?.rank());
            let pad = |s: &[usize]| [vec![1; rank - s.len()], s.to_vec()].concat();
            let (a, b) = (pad(x()?.shape()), pad(&spec));
            let shape: Vec<usize> = a.iter().zip(&b).map(|(&a, &b)| if a == 1 { b } else { a }).collect();
            one(x()?.reshape(&a).expand(&shape))
        }
        "Concat" => {
            let parts: Vec<&Tensor> = ins.iter().flatten().map(|v| &v.t).filter(|t| !t.is_empty()).collect();
            let a = axis(n.int("axis", 0), get(ins, 0)?.rank());
            if parts.is_empty() {
                return one(get(ins, 0)?.clone());
            }
            one(Tensor::cat(&parts, a as isize))
        }
        "Split" => {
            let a = axis(n.int("axis", 0), x()?.rank());
            let len = x()?.shape()[a];
            let sizes: Vec<usize> = match n.ints("split").or_else(|| opt(ins, 1).map(V::ints)) {
                Some(s) => s.iter().map(|&s| s as usize).collect(),
                None => {
                    let parts = n.int("num_outputs", n.outputs as i64) as usize;
                    let each = len.div_ceil(parts);
                    (0..parts).map(|i| each.min(len - (i * each).min(len))).collect()
                }
            };
            let mut start = 0;
            let mut out = Vec::new();
            for s in sizes {
                out.push(V::new(x()?.narrow(a as isize, start, s)));
                start += s;
            }
            Ok(out)
        }
        "Slice" => {
            let t = x()?;
            let r = t.rank();
            let (starts, ends) = match n.ints("starts") {
                Some(s) => (s, n.ints("ends").unwrap()),
                None => (ins[1].as_ref().unwrap().ints(), ins[2].as_ref().unwrap().ints()),
            };
            let axes = n.ints("axes").or_else(|| opt(ins, 3).map(V::ints)).unwrap_or((0..starts.len() as i64).collect());
            let steps = opt(ins, 4).map(V::ints).unwrap_or(vec![1; starts.len()]);
            let mut y = t.clone();
            for i in 0..starts.len() {
                let a = axis(axes[i], r);
                let dim = t.shape()[a] as i64;
                if steps[i] != 1 {
                    bail!("step {}", steps[i]);
                }
                let clampi = |v: i64| if v < 0 { (v + dim).max(0) } else { v.min(dim) };
                let (s, e) = (clampi(starts[i]), clampi(ends[i]));
                y = y.narrow(a as isize, s as usize, (e - s).max(0) as usize);
            }
            one(y)
        }
        "Shape" => {
            let r = x()?.rank() as i64;
            let clampi = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
            let (s, e) = (clampi(n.int("start", 0)), clampi(n.int("end", r)));
            let dims: Vec<i64> = x()?.shape()[s..e.max(s)].iter().map(|&d| d as i64).collect();
            Ok(vec![ints_value(dims, x()?)])
        }
        "Size" => Ok(vec![ints_value_shaped(vec![x()?.len() as i64], &[], x()?)]),
        "Constant" => {
            if let Some(t) = n.tensor("value") {
                return Ok(vec![t]);
            }
            let dev = n.dev.clone();
            if let Some(v) = n.floats("value_floats") {
                return one(Tensor::from_vec(v.clone(), &[v.len()], &dev));
            }
            if n.has("value_float") {
                return one(Tensor::full(n.float("value_float", 0.0), &[], &dev));
            }
            if let Some(v) = n.ints("value_ints") {
                return Ok(vec![ints_value(v, &Tensor::zeros(&[], &dev))]);
            }
            if n.has("value_int") {
                let v = vec![n.int("value_int", 0)];
                return Ok(vec![ints_value_shaped(v, &[], &Tensor::zeros(&[], &dev))]);
            }
            bail!("constant without a value")
        }
        "ConstantOfShape" => {
            let shape: Vec<usize> = x()?.to_vec_i32().iter().map(|&s| s as usize).collect();
            let value = n.tensor("value");
            let (v, dtype) = value.map_or((0.0, DType::F32), |v| (v.t.to_vec()[0], v.t.dtype()));
            one(Tensor::full(v, &shape, x()?.device()).to_dtype(dtype))
        }
        "Pad" => {
            let t = x()?;
            let mode = n.string("mode", "constant");
            if mode != "constant" {
                bail!("mode {mode}");
            }
            let pads = n.ints("pads").unwrap_or_else(|| ins[1].as_ref().unwrap().ints());
            let r = t.rank();
            let axes: Vec<usize> = opt(ins, 3).map(|v| v.ints().iter().map(|&a| axis(a, r)).collect()).unwrap_or((0..r).collect());
            let k = axes.len();
            if pads.iter().any(|&p| p < 0) {
                bail!("negative pads");
            }
            let mut pairs = vec![(0, 0); r];
            for (i, &a) in axes.iter().enumerate() {
                pairs[a] = (pads[i] as usize, pads[i + k] as usize);
            }
            let value = opt(ins, 2).map(|v| v.t.to_vec()[0]).unwrap_or(n.float("value", 0.0));
            if value == 0.0 {
                return one(t.pad(&pairs));
            }
            one(&(t - value).pad(&pairs) + value)
        }
        "Gather" => {
            let t = x()?;
            let a = axis(n.int("axis", 0), t.rank());
            let iv = ins[1].as_ref().unwrap();
            let dim = t.shape()[a] as i64;
            let idx: Vec<u32> = iv.ints().iter().map(|&i| if i < 0 { i + dim } else { i } as u32).collect();
            let g = index_select(t, a, &idx);
            let mut shape = t.shape()[..a].to_vec();
            shape.extend(iv.t.shape());
            shape.extend(&t.shape()[a + 1..]);
            one(g.reshape(&shape))
        }
        "Range" => {
            let s = |i: usize| ins[i].as_ref().unwrap();
            let int = s(0).t.dtype() == DType::I32;
            let (a, b, d) = if int {
                let v = |i| s(i).ints()[0] as f64;
                (v(0), v(1), v(2))
            } else {
                let v = |i: usize| s(i).t.to_vec()[0] as f64;
                (v(0), v(1), v(2))
            };
            let count = ((b - a) / d).ceil().max(0.0) as usize;
            let vals: Vec<f64> = (0..count).map(|i| a + i as f64 * d).collect();
            let dev = s(0).t.device();
            if int {
                return Ok(vec![ints_value(vals.iter().map(|&v| v as i64).collect(), &s(0).t)]);
            }
            one(Tensor::from_vec(vals.iter().map(|&v| v as f32).collect(), &[count], dev).to_dtype(s(0).t.dtype()))
        }
        "MatMul" => {
            let (a, b) = (x()?, y()?);
            let int = a.dtype().promote_is_int(b.dtype());
            let a2 = if a.rank() == 1 { a.reshape(&[1, a.len()]) } else { a.clone() };
            let b2 = if b.rank() == 1 { b.reshape(&[b.len(), 1]) } else { b.clone() };
            let mut out = a2.matmul(&b2);
            let mut shape = out.shape().to_vec();
            if b.rank() == 1 {
                shape.pop();
            }
            if a.rank() == 1 {
                shape.remove(shape.len() - if b.rank() == 1 { 1 } else { 2 });
            }
            out = out.reshape(&shape);
            one(if int { out.to_dtype(DType::I32) } else { out })
        }
        "Gemm" => {
            // Opset 29 takes any rank >= 1 for A, as a batch of rows.
            let mut a = x()?.clone();
            let mut b = y()?.clone();
            if n.int("transA", 0) == 1 && a.rank() > 1 {
                a = a.transpose(-1, -2);
            }
            if n.int("transB", 0) == 1 {
                b = b.transpose(0, 1);
            }
            let lead = a.shape()[..a.rank() - 1].to_vec();
            let k = *a.shape().last().unwrap();
            let rows: usize = lead.iter().product();
            let prod = if rows == 0 || k == 0 {
                Tensor::zeros(&[rows, b.shape()[1]], a.device()).to_dtype(a.dtype())
            } else {
                a.reshape(&[rows, k]).matmul(&b)
            };
            let prod = prod.reshape(&[&lead[..], &[b.shape()[1]]].concat());
            let mut out = &prod * n.float("alpha", 1.0);
            if let Some(c) = opt(ins, 2) {
                out = &out + &(&c.t * n.float("beta", 1.0));
            }
            one(out)
        }
        "Softmax" => one(softmax_like(n, x()?, false)),
        "LogSoftmax" => one(softmax_like(n, x()?, true)),
        "ReduceSum" => one(reduce(n, ins, |t, a| t.sum_axis(a))?),
        "ReduceMean" => one(reduce(n, ins, |t, a| t.mean_axis(a))?),
        "ReduceMax" => one(reduce(n, ins, |t, a| t.max_axis(a))?.to_dtype(x()?.dtype())),
        "ReduceMin" => one(reduce(n, ins, |t, a| t.neg().max_axis(a).neg())?.to_dtype(x()?.dtype())),
        "ReduceSumSquare" => one(reduce_of(n, ins, x()?.square())?),
        "ReduceL1" => one(reduce_of(n, ins, x()?.abs())?),
        "ReduceL2" => one(reduce_of(n, ins, x()?.square())?.sqrt()),
        "ReduceLogSum" => one(reduce(n, ins, |t, a| t.sum_axis(a))?.ln()),
        "ReduceLogSumExp" => {
            let m = reduce(n, ins, |t, a| t.max_axis(a))?;
            let keep = reduce_keep(n, ins, |t, a| t.max_axis(a))?;
            let sums = reduce_of(n, ins, (x()? - &keep).exp())?;
            one(&sums.ln() + &m)
        }
        "GlobalAveragePool" | "GlobalMaxPool" => {
            let mut t = x()?.clone();
            for a in 2..t.rank() {
                t = if n.op == "GlobalMaxPool" { t.max_axis(a as isize) } else { t.mean_axis(a as isize) };
            }
            one(t)
        }
        "LayerNormalization" => {
            let t = x()?;
            let a = axis(n.int("axis", -1), t.rank());
            if a != t.rank() - 1 || n.outputs > 1 {
                bail!("only the last axis");
            }
            let ln = forja::nn::LayerNorm {
                weight: forja::nn::Param::new(y()?),
                bias: forja::nn::Param::new(&opt(ins, 2).map_or(Tensor::zeros(y()?.shape(), t.device()), |b| b.t.clone())),
                eps: n.float("epsilon", 1e-5),
            };
            use forja::nn::Module;
            one(ln.forward(t))
        }
        "Conv" => {
            let (t, w) = (x()?, y()?);
            if t.rank() != 4 || n.int("group", 1) != 1 {
                bail!("only 2-D convolutions without groups");
            }
            let strides = n.ints("strides").unwrap_or(vec![1, 1]);
            let pads = n.ints("pads").unwrap_or(vec![0; 4]);
            let dil = n.ints("dilations").unwrap_or(vec![1, 1]);
            if strides[0] != strides[1] || pads.iter().any(|&p| p != pads[0]) || dil != [1, 1] || n.string("auto_pad", "NOTSET") != "NOTSET" {
                bail!("strides {strides:?}, pads {pads:?}, dilations {dil:?}");
            }
            let mut out = t.conv2d(w, strides[0] as usize, pads[0] as usize);
            if let Some(b) = opt(ins, 2) {
                out = &out + &b.t.reshape(&[1, b.t.len(), 1, 1]);
            }
            one(out)
        }
        "MaxPool" => {
            let t = x()?;
            let k = n.ints("kernel_shape").unwrap();
            let strides = n.ints("strides").unwrap_or(vec![1; k.len()]);
            let plain = t.rank() == 4 && k[0] == k[1] && strides[0] == strides[1];
            let pads = n.ints("pads").unwrap_or(vec![0; 4]);
            if !plain || pads.iter().any(|&p| p != 0) || n.ints("dilations").is_some_and(|d| d.iter().any(|&d| d != 1)) || n.int("ceil_mode", 0) != 0 || n.outputs > 1 || n.string("auto_pad", "NOTSET") != "NOTSET" {
                bail!("only square 2-D windows without padding");
            }
            one(t.max_pool2d(k[0] as usize, strides[0] as usize))
        }
        "ArgMax" if n.int("select_last_index", 0) == 0 => {
            let t = x()?;
            let a = axis(n.int("axis", 0), t.rank());
            if a != t.rank() - 1 {
                bail!("only the last axis");
            }
            let idx: Vec<i64> = t.argmax().iter().map(|&i| i as i64).collect();
            let mut shape = t.shape().to_vec();
            if n.int("keepdims", 1) == 1 {
                *shape.last_mut().unwrap() = 1;
            } else {
                shape.pop();
            }
            Ok(vec![ints_value_shaped(idx, &shape, t)])
        }
        "DepthToSpace" => {
            let t = x()?;
            let (b, c, h, w) = (t.shape()[0], t.shape()[1], t.shape()[2], t.shape()[3]);
            let s = n.int("blocksize", 1) as usize;
            let y = if n.string("mode", "DCR") == "DCR" {
                t.reshape(&[b, s, s, c / (s * s), h, w]).permute(&[0, 3, 4, 1, 5, 2])
            } else {
                t.reshape(&[b, c / (s * s), s, s, h, w]).permute(&[0, 1, 4, 2, 5, 3])
            };
            one(y.reshape(&[b, c / (s * s), h * s, w * s]))
        }
        "SpaceToDepth" => {
            let t = x()?;
            let (b, c, h, w) = (t.shape()[0], t.shape()[1], t.shape()[2], t.shape()[3]);
            let s = n.int("blocksize", 1) as usize;
            let perm = if n.string("mode", "DCR") == "DCR" { [0, 3, 5, 1, 2, 4] } else { [0, 1, 3, 5, 2, 4] };
            let y = t.reshape(&[b, c, h / s, s, w / s, s]).permute(&perm);
            one(y.reshape(&[b, c * s * s, h / s, w / s]))
        }
        other => bail!("operator {other}"),
    }
}

pub fn reduce_keep(n: &Node, ins: &[Option<V>], f: impl Fn(&Tensor, isize) -> Tensor) -> Result<Tensor, String> {
    let x = get(ins, 0)?;
    let mut y = x.clone();
    for &a in &reduce_axes(n, ins, x.rank()).unwrap_or_default() {
        y = f(&y, a as isize);
    }
    Ok(y)
}

/// Sum of `x`, computed from input 0, over the axes of the reduction.
pub fn reduce_of(n: &Node, ins: &[Option<V>], x: Tensor) -> Result<Tensor, String> {
    let mut ins = ins.to_vec();
    ins[0] = Some(V::new(x));
    reduce(n, &ins, |t, a| t.sum_axis(a))
}

trait IntPromote {
    fn promote_is_int(self, other: DType) -> bool;
}
impl IntPromote for DType {
    fn promote_is_int(self, other: DType) -> bool {
        !self.is_float() && !other.is_float()
    }
}

pub fn ints_value(v: Vec<i64>, like: &Tensor) -> V {
    let shape = [v.len()];
    ints_value_shaped(v, &shape, like)
}

pub fn ints_value_shaped(v: Vec<i64>, shape: &[usize], like: &Tensor) -> V {
    let t = Tensor::from_i32(v.iter().map(|&x| x as i32).collect(), shape, like.device());
    V { t, ints: Some(v) }
}
