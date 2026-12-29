//! Graphs in 8 bits, in both directions: [`Graph::quantize`] writes a calibrated graph as ONNX
//! does, with `QuantizeLinear` and `DequantizeLinear` around every operation, and
//! [`Graph::fuse_integer`] turns each `DequantizeLinear`, operation and `QuantizeLinear` into one
//! operation on the codes, which is what the CPU computes in integers.

use super::run::eval;
use super::*;
use crate::scheme::QuantScheme;
use std::collections::HashMap;

/// The codes that a constant came from. `value = (code - zero) * scale`, with one scale and zero
/// point for all or one for each entry of `axis`.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantConst {
    /// The codes, in their integer type.
    pub codes: Const,
    /// One for all, or one for each entry of `axis`.
    pub scale: Vec<f32>,
    /// As many as scales.
    pub zero: Vec<i64>,
    /// The axis of the scales, if there are several.
    pub axis: usize,
}

impl QuantConst {
    /// The codes of a constant `DequantizeLinear` with these inputs.
    pub(super) fn from_node(g: &Graph, n: &Node) -> Option<QuantConst> {
        if n.op != "DequantizeLinear" || n.int("block_size", 0) != 0 {
            return None;
        }
        let codes = g.constant(n.input(0)?)?;
        let scale = g.constant(n.input(1)?)?.floats();
        let zero = match n.input(2) {
            Some(z) => g.constant(z)?.ints(),
            None => vec![0; scale.len()],
        };
        (codes.kind() == Kind::Int && zero.len() == scale.len()).then(|| QuantConst {
            axis: axis(n.int("axis", 1), codes.shape.len()),
            codes: codes.clone(),
            scale,
            zero,
        })
    }

    /// The transposed matrix.
    pub(super) fn transposed(&self) -> Option<QuantConst> {
        let &[_, _] = self.codes.shape.as_slice() else {
            return None;
        };
        let (data, shape) = permute(&self.codes.ints(), &self.codes.shape, &[1, 0]);
        Some(QuantConst {
            codes: Const {
                dtype: self.codes.dtype,
                shape,
                data: Data::I64(data),
            },
            axis: 1 - self.axis.min(1),
            ..self.clone()
        })
    }

    /// Whether they are the weights of a product in integers, with the outputs in axis 0.
    fn is_weight(&self) -> bool {
        let bytes = matches!(self.codes.dtype, DType::I8 | DType::U8);
        bytes
            && (self.scale.len() == 1
                || (self.axis == 0 && self.scale.len() == self.codes.shape[0]))
    }
}

/// A value held as 8-bit codes.
#[derive(Clone, Copy, PartialEq)]
struct Coded {
    codes: usize,
    dtype: DType,
    scale: f32,
    zero: i64,
    /// Constants with the scale and the zero point.
    params: [usize; 2],
}

impl Coded {
    fn same_steps(&self, o: &Coded) -> bool {
        (self.dtype, self.scale, self.zero) == (o.dtype, o.scale, o.zero)
    }
    fn limits(&self) -> (i64, i64) {
        if self.dtype == DType::I8 {
            (-128, 127)
        } else {
            (0, 255)
        }
    }
}

/// Operators on codes that only move them or choose among them.
const MOVES: &[&str] = &[
    "Reshape",
    "Flatten",
    "Squeeze",
    "Unsqueeze",
    "Transpose",
    "Identity",
    "MaxPool",
];

/// Operators that work out each element from the one of input 0 alone, if the others are single
/// constants.
const ELEMENTWISE: &[&str] = &[
    "Abs",
    "Add",
    "Celu",
    "Clip",
    "Div",
    "Elu",
    "Erf",
    "Exp",
    "Gelu",
    "HardSigmoid",
    "HardSwish",
    "LeakyRelu",
    "Log",
    "Mish",
    "Mul",
    "Neg",
    "Pow",
    "Relu",
    "Selu",
    "Sigmoid",
    "Softplus",
    "Softsign",
    "Sqrt",
    "Sub",
    "Swish",
    "Tanh",
];

/// What takes the place of a node.
struct Fused {
    op: &'static str,
    inputs: Vec<Option<usize>>,
    /// More inputs, which are new constants, and their places.
    constants: Vec<(usize, Const)>,
    attrs: BTreeMap<String, Attr>,
}

impl Graph {
    fn node(&self, op: &str, name: String, inputs: Vec<Option<usize>>, output: usize) -> Node {
        Node {
            op: op.into(),
            name,
            inputs,
            outputs: vec![output],
            attrs: BTreeMap::new(),
        }
    }

    fn scalar(&self, v: Option<usize>) -> Option<&Const> {
        v.and_then(|v| self.constant(v)).filter(|c| c.len() == 1)
    }

    /// The scale and zero point of a node that quantizes to bytes or back, with one of each.
    fn steps(&self, n: &Node, codes: usize) -> Option<Coded> {
        let (scale, zero) = (self.scalar(n.input(1))?, self.scalar(n.input(2))?);
        let coded = Coded {
            codes,
            dtype: zero.dtype,
            scale: scale.floats()[0],
            zero: zero.ints()[0],
            params: [n.input(1)?, n.input(2)?],
        };
        (matches!(zero.dtype, DType::I8 | DType::U8) && n.int("block_size", 0) == 0)
            .then_some(coded)
    }

    /// Replaces the operations between `DequantizeLinear` and `QuantizeLinear`, and those whose
    /// float result is what is wanted, by operations on codes. The results are the same, up to
    /// the rounding of `f32`. Returns how many were replaced.
    ///
    /// Only for devices with values in host memory: GPUs have no use for it.
    pub(crate) fn fuse_integer(&mut self) -> usize {
        let mut count = 0;
        // Each value by the node that makes it, and who reads it.
        let mut maker: HashMap<usize, usize> = HashMap::new();
        let mut readers: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            maker.extend(n.outputs.iter().map(|&o| (o, i)));
            n.inputs
                .iter()
                .flatten()
                .for_each(|&v| readers.entry(v).or_default().push(i));
        }
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            if n.outputs.len() != 1 {
                continue;
            }
            let coded = |v: Option<usize>| {
                let m = &self.nodes[*maker.get(&v?)?];
                (m.op == "DequantizeLinear").then(|| self.steps(m, m.input(0)?))?
            };
            let Some(x) = coded(n.input(0)) else { continue };
            // The only reader of the result, through a `Relu` or `Clip` that saturating does.
            let only = |v: usize| match readers.get(&v).map(Vec::as_slice) {
                Some(&[r]) if !self.outputs.contains(&v) => Some(r),
                _ => None,
            };
            let mut end = only(n.outputs[0]);
            let mut limit = None;
            if let Some(r) = end.filter(|&r| self.nodes[r].op != "QuantizeLinear") {
                limit = self.bounds(&self.nodes[r]);
                end = limit.and_then(|_| only(self.nodes[r].outputs[0]));
            }
            let y = end
                .filter(|&r| self.nodes[r].op == "QuantizeLinear")
                .and_then(|r| {
                    let q = self.steps(&self.nodes[r], self.nodes[r].outputs[0])?;
                    let (lo, hi) = q.limits();
                    let value = |code: i64| (code - q.zero) as f32 * q.scale;
                    let (least, most) = limit.unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
                    let half = q.scale / 2.0;
                    (value(lo) > least - half && value(hi) < most + half).then_some(q)
                });
            let fused = |op, inputs: Vec<usize>| Fused {
                op,
                inputs: inputs.into_iter().map(Some).collect(),
                constants: Vec::new(),
                attrs: n.attrs.clone(),
            };
            let params = |c: Coded| [c.codes, c.params[0], c.params[1]];
            let new = match n.op.as_str() {
                "Conv" => self.fused_conv(n, x, y),
                "MatMul" | "Gemm" => self.fused_linear(n, x, y),
                "Add" if coded(n.input(1)).is_some() => {
                    let b = coded(n.input(1)).unwrap();
                    let same = self.has_shapes(n)
                        && self.shape(n.input(0).unwrap()) == self.shape(n.input(1).unwrap());
                    let ins = |y: Coded| [&params(x)[..], &params(b), &y.params].concat();
                    y.filter(|_| same)
                        .map(|y| fused("com.microsoft.QLinearAdd", ins(y)))
                }
                "GlobalAveragePool" => y.map(|y| {
                    let ins = [&params(x)[..], &y.params].concat();
                    fused("com.microsoft.QLinearGlobalAveragePool", ins)
                }),
                op => match MOVES.iter().find(|&&m| m == op) {
                    Some(op) => y.filter(|y| y.same_steps(&x)).map(|_| {
                        let mut new = fused(op, Vec::new());
                        new.inputs = n.inputs.clone();
                        new.inputs[0] = Some(x.codes);
                        new
                    }),
                    None if ELEMENTWISE.contains(&op) => y.and_then(|y| {
                        let mut new = fused("forja.Lookup", vec![x.codes]);
                        new.constants.push((1, self.table(n, x, y)?));
                        new.attrs = [(
                            "signed".to_string(),
                            Attr::Int((y.dtype == DType::I8) as i64),
                        )]
                        .into();
                        Some(new)
                    }),
                    None => None,
                },
            };
            let Some(mut new) = new else { continue };
            for (at, c) in new.constants {
                let v = self.add_const(format!("{}.{at}", self.nodes[i].name), c);
                new.inputs.resize(new.inputs.len().max(at + 1), None);
                new.inputs[at] = Some(v);
            }
            if let (Some(y), Some(end)) = (y, end) {
                // This node makes the codes now.
                self.nodes[end].outputs.clear();
                self.nodes[i].outputs = vec![y.codes];
            }
            let n = &mut self.nodes[i];
            (n.op, n.inputs, n.attrs) = (new.op.into(), new.inputs, new.attrs);
            count += 1;
        }
        self.nodes.retain(|n| !n.outputs.is_empty());
        count += self.fuse_products();
        self.skip_round_trips();
        self.remove_dead();
        count
    }

    /// The limits that a `Relu` or a `Clip` with constant ones sets.
    pub(super) fn bounds(&self, n: &Node) -> Option<(f32, f32)> {
        let limit = |i: usize, name: &str, none: f32| match n.input(i) {
            Some(v) => Some(self.scalar(Some(v))?.floats()[0]),
            None => Some(n.float(name, none)),
        };
        match n.op.as_str() {
            "Relu" => Some((0.0, f32::INFINITY)),
            "Clip" => Some((
                limit(1, "min", f32::NEG_INFINITY)?,
                limit(2, "max", f32::INFINITY)?,
            )),
            _ => None,
        }
    }

    /// `QLinearConv`, or `forja.QLinear` with the same inputs and `[outputs, inputs]` weights.
    /// Without `y` the inputs for its steps are missing, and the result is a float.
    fn weighed(
        &self,
        op: &'static str,
        n: &Node,
        x: Coded,
        y: Option<Coded>,
        w: &QuantConst,
    ) -> Option<Fused> {
        let zero = Const {
            dtype: w.codes.dtype,
            shape: vec![w.zero.len()],
            data: Data::I64(w.zero.clone()),
        };
        let scale = Const::float(vec![w.scale.len()], w.scale.clone());
        let mut constants = vec![(3, w.codes.clone()), (4, scale), (5, zero)];
        if let Some(b) = n.input(2) {
            // What was a sum of products of codes before it was opened, or can be one.
            let scale = |o: usize| x.scale * w.scale[if w.scale.len() == 1 { 0 } else { o }];
            let near = |(o, s): (usize, &f32)| (s - scale(o)).abs() <= 1e-5 * scale(o).abs();
            let codes = match &self.values[b].quant {
                Some(q)
                    if q.codes.dtype == DType::I32
                        && q.zero.iter().all(|&z| z == 0)
                        && q.scale.iter().enumerate().all(near) =>
                {
                    q.codes.ints()
                }
                _ => {
                    let c = self.constant(b)?.floats();
                    c.iter()
                        .enumerate()
                        .map(|(o, &b)| (b as f64 / scale(o) as f64).round_ties_even() as i64)
                        .collect()
                }
            };
            let outputs = w.codes.shape[0];
            if codes.len() != outputs || codes.iter().any(|b| b.abs() >= 1 << 31) {
                return None;
            }
            constants.push((
                8,
                Const {
                    dtype: DType::I32,
                    shape: vec![outputs],
                    data: Data::I64(codes),
                },
            ));
        }
        let mut inputs = vec![
            Some(x.codes),
            Some(x.params[0]),
            Some(x.params[1]),
            None,
            None,
            None,
        ];
        inputs.extend(y.map_or([None; 2], |y| y.params.map(Some)));
        Some(Fused {
            op,
            inputs,
            constants,
            attrs: n.attrs.clone(),
        })
    }

    fn fused_conv(&self, n: &Node, x: Coded, y: Option<Coded>) -> Option<Fused> {
        let w = self.values[n.input(1)?].quant.as_ref()?;
        let known = self.has_shapes(n) && matches!(w.codes.shape.len(), 3 | 4);
        (known && w.is_weight()).then(|| self.weighed("QLinearConv", n, x, y, w))?
    }

    fn fused_linear(&self, n: &Node, x: Coded, y: Option<Coded>) -> Option<Fused> {
        let w = self.values[n.input(1)?].quant.as_ref()?;
        let plain =
            n.int("transA", 0) == 0 && n.float("alpha", 1.0) == 1.0 && n.float("beta", 1.0) == 1.0;
        if !plain
            || !self.has_shapes(n)
            || self.shape(n.input(0)?).len() < 2
            || w.codes.shape.len() != 2
        {
            return None;
        }
        let w = if n.int("transB", 0) == 1 {
            w.as_ref().clone()
        } else {
            w.transposed()?
        };
        w.is_weight()
            .then(|| self.weighed("forja.QLinear", n, x, y, &w))?
    }

    /// The code that an elementwise node gives for each of the 256 of its input, as bytes.
    fn table(&self, n: &Node, x: Coded, y: Coded) -> Option<Const> {
        let cpu = Device::cpu();
        let mut ins = Vec::new();
        for (k, v) in n.inputs.iter().enumerate() {
            ins.push(match (k, v) {
                (0, _) => {
                    let code = |b: i64| {
                        if x.dtype == DType::I8 {
                            b as u8 as i8 as i64
                        } else {
                            b
                        }
                    };
                    let values = (0..256)
                        .map(|b| (code(b) - x.zero) as f32 * x.scale)
                        .collect();
                    Some(control::Slot::Tensor(ops::Val::new(Tensor::from_vec(
                        values,
                        &[256],
                        &cpu,
                    ))))
                }
                (_, Some(v)) => {
                    let c = Const {
                        shape: Vec::new(),
                        ..self.scalar(Some(*v))?.clone()
                    };
                    Some(control::Slot::Tensor(ops::upload(&c, &cpu)))
                }
                (_, None) => None,
            });
        }
        let out = eval(n, &ins, self.opset, &cpu).ok()?;
        let t = &out.first()?.val()?.t;
        if t.shape() != [256] || t.dtype() != DType::F32 {
            return None;
        }
        let (scale, zero) = (
            Tensor::full(y.scale, &[], &cpu),
            Tensor::from_i32(vec![y.zero as i32], &[], &cpu),
        );
        let codes = t
            .quantize_linear(&scale, Some(&zero), 0, 0, y.dtype)
            .to_vec_i32();
        let bytes = codes.into_iter().map(|c| c as u8 as i64).collect();
        Some(Const {
            dtype: DType::U8,
            shape: vec![256],
            data: Data::I64(bytes),
        })
    }

    /// `QLinearMatMul` and `MatMulInteger` by a constant matrix get it transposed once.
    fn fuse_products(&mut self) -> usize {
        let mut count = 0;
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            let (at, zero_at) = match n.op.as_str() {
                "QLinearMatMul" => (3, Some(5)),
                "MatMulInteger" => (1, Some(3)),
                _ => continue,
            };
            let rank = n
                .input(0)
                .and_then(|v| self.values[v].shape.as_ref())
                .map_or(0, Vec::len);
            let Some(c) = n.input(at).and_then(|v| self.constant(v)) else {
                continue;
            };
            // A zero point per row of the input has its own path.
            let one = |k: usize| n.input(k).is_none() || self.scalar(n.input(k)).is_some();
            if rank < 2
                || c.shape.len() != 2
                || !one(2)
                || !matches!(c.dtype, DType::I8 | DType::U8)
            {
                continue;
            }
            let zero = zero_at.and_then(|z| n.input(z));
            let (data, shape) = permute(&c.ints(), &c.shape, &[1, 0]);
            let turned = Const {
                dtype: c.dtype,
                shape,
                data: Data::I64(data),
            };
            let ins = match n.op.as_str() {
                "QLinearMatMul" => {
                    let mut ins = n.inputs.clone();
                    ins.resize(8, None);
                    ins
                }
                _ => vec![n.input(0), None, n.input(2), None, None, zero, None, None],
            };
            let turned = self.add_const(format!("{}.weight_t", self.nodes[i].name), turned);
            let n = &mut self.nodes[i];
            n.attrs.insert(
                "integer".into(),
                Attr::Int((n.op == "MatMulInteger") as i64),
            );
            (n.op, n.inputs) = ("forja.QLinear".into(), ins);
            n.inputs[3] = Some(turned);
            count += 1;
        }
        count
    }

    /// `DequantizeLinear` followed by a `QuantizeLinear` with the same steps leaves the codes.
    fn skip_round_trips(&mut self) {
        let mut maker: HashMap<usize, usize> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            maker.extend(n.outputs.iter().map(|&o| (o, i)));
        }
        let mut same: HashMap<usize, usize> = HashMap::new();
        for n in &self.nodes {
            let from = n
                .input(0)
                .and_then(|v| maker.get(&v))
                .map(|&m| &self.nodes[m]);
            let (Some(from), "QuantizeLinear") = (from, n.op.as_str()) else {
                continue;
            };
            if from.op != "DequantizeLinear" || self.outputs.contains(&n.outputs[0]) {
                continue;
            }
            let ends = (|| {
                Some((
                    self.steps(from, from.input(0)?)?,
                    self.steps(n, n.outputs[0])?,
                ))
            })();
            if let Some((x, y)) = ends.filter(|(x, y)| x.same_steps(y)) {
                same.insert(y.codes, same.get(&x.codes).copied().unwrap_or(x.codes));
            }
        }
        for v in self
            .nodes
            .iter_mut()
            .flat_map(|n| n.inputs.iter_mut().flatten())
        {
            *v = same.get(v).copied().unwrap_or(*v);
        }
    }

    /// The graph in 8 bits: what `quantize_static` of onnxruntime makes, with `QuantizeLinear` and
    /// `DequantizeLinear` around the operations. Values have a scale and a zero point in `U8` from
    /// the ranges of [`Graph::calibrate`], and weights a scale per output in `I8`.
    ///
    /// Convolutions, products by a constant matrix, additions, global averages and elementwise
    /// functions are quantized, except the nodes for which `keep_float` is true; the rest computes
    /// in `F32`, and so do the outputs of the graph. [`Session`] runs the result in integers on
    /// the CPU. On other devices it runs in `F32` with the values rounded, which has the same
    /// accuracy and no advantage.
    ///
    /// The graph must have been specialized, optimized and calibrated, in that order.
    pub fn quantize(&self, keep_float: impl Fn(&Node) -> bool) -> Result<Graph> {
        let mut g = self.clone();
        let mut nodes: Vec<Node> = Vec::new();
        // Values that have codes: what their readers take instead, and their constants.
        let mut done: HashMap<usize, (usize, [usize; 2])> = HashMap::new();
        // Those rounded right after they are made, for every reader.
        let mut for_all: Vec<usize> = Vec::new();
        let mut readers: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            n.inputs
                .iter()
                .flatten()
                .for_each(|&v| readers.entry(v).or_default().push(i));
        }
        let is_float =
            |v: usize| self.values[v].kind() == Kind::Float && self.values[v].data.is_none();
        let matrix = |v: Option<usize>, ranks: &[usize]| {
            let c = v.and_then(|v| self.constant(v));
            c.is_some_and(|c| c.kind() == Kind::Float && ranks.contains(&c.shape.len()))
        };
        // Nodes left in float that the codes of their input pass through: activations.
        let mut absorbed = vec![false; self.nodes.len()];
        let mut any = false;
        for (i, n) in self.nodes.iter().enumerate() {
            let coded = |k: usize| n.input(k).is_some_and(|v| done.contains_key(&v));
            let float_in = n.input(0).is_some_and(is_float);
            let others_single = (1..n.inputs.len())
                .all(|k| n.input(k).is_none() || self.scalar(n.input(k)).is_some());
            let known = self.has_shapes(n) && n.outputs.len() == 1 && float_in && !keep_float(n);
            let bias = |k: usize| n.input(k).is_none_or(|v| self.constant(v).is_some());
            let rounds = known
                && match n.op.as_str() {
                    "Conv" => matrix(n.input(1), &[3, 4]) && bias(2),
                    "MatMul" => {
                        matrix(n.input(1), &[2])
                            && n.int("transA", 0) == 0
                            && self.shape(n.input(0).unwrap()).len() > 1
                    }
                    "Gemm" => {
                        let plain = n.int("transA", 0) == 0
                            && n.float("alpha", 1.0) == 1.0
                            && n.float("beta", 1.0) == 1.0;
                        plain && matrix(n.input(1), &[2]) && bias(2)
                    }
                    "GlobalAveragePool" => coded(0),
                    "Add" if n.input(1).is_some_and(is_float) => {
                        (coded(0) || coded(1))
                            && self.shape(n.input(0).unwrap()) == self.shape(n.input(1).unwrap())
                    }
                    op if MOVES.contains(&op) => coded(0),
                    op => ELEMENTWISE.contains(&op) && others_single && (coded(0) || absorbed[i]),
                };
            let mut new = n.clone();
            if !rounds {
                for v in new.inputs.iter_mut().flatten() {
                    if for_all.contains(v) {
                        *v = done[v].0;
                    }
                }
                nodes.push(new);
                continue;
            }
            any = true;
            if !absorbed[i] {
                let count = if n.op == "Add" && n.input(1).is_some_and(is_float) {
                    2
                } else {
                    1
                };
                for v in new.inputs[..count].iter_mut().flatten() {
                    if !done.contains_key(v) {
                        let steps = g.range_steps(*v)?;
                        let to = g.round_trip(*v, steps, &mut nodes);
                        done.insert(*v, to);
                    }
                    *v = done[v].0;
                }
            }
            if matches!(n.op.as_str(), "Conv" | "MatMul" | "Gemm") {
                let x_scale = g
                    .constant(done[&n.input(0).unwrap()].1[0])
                    .unwrap()
                    .floats()[0];
                let by_rows = n.op == "Conv" || n.int("transB", 0) == 1;
                let w = g.rounded_weight(
                    n.input(1).unwrap(),
                    if by_rows { 0 } else { 1 },
                    n.input(2),
                    x_scale,
                );
                new.inputs[1] = Some(w);
            }
            let y = n.outputs[0];
            nodes.push(new);
            // An activation takes the result as it is, and what the graph returns stays in float.
            let next = match readers.get(&y).map(Vec::as_slice) {
                Some(&[r])
                    if self.bounds(&self.nodes[r]).is_some() && !keep_float(&self.nodes[r]) =>
                {
                    Some(r)
                }
                _ => None,
            };
            if self.outputs.contains(&y) || !readers.contains_key(&y) {
                continue;
            }
            if let (Some(r), "Conv" | "MatMul" | "Gemm" | "Add") = (next, n.op.as_str()) {
                absorbed[r] = true;
                continue;
            }
            let steps = if MOVES.contains(&n.op.as_str()) {
                done[&n.input(0).unwrap()].1
            } else {
                g.range_steps(y)?
            };
            let to = g.round_trip(y, steps, &mut nodes);
            done.insert(y, to);
            for_all.push(y);
        }
        if !any {
            return Err(Error::Format("no node that runs in 8 bits".into()));
        }
        g.nodes = nodes;
        Ok(g)
    }

    /// Constants with the scale and zero point for the range of a value.
    fn range_steps(&mut self, v: usize) -> Result<[usize; 2]> {
        let value = &self.values[v];
        let (lo, hi) = value.range.ok_or_else(|| {
            Error::Format(format!(
                "no range for {}: call Graph::calibrate after Graph::optimize",
                value.name
            ))
        })?;
        let name = value.name.clone();
        let (scale, zero) = QuantScheme::affine(DType::U8).step(lo.min(0.0), hi.max(0.0));
        let zero = Const {
            dtype: DType::U8,
            shape: Vec::new(),
            data: Data::I64(vec![zero as i64]),
        };
        Ok([
            self.add_const(
                format!("{name}.scale"),
                Const::float(Vec::new(), vec![scale]),
            ),
            self.add_const(format!("{name}.zero"), zero),
        ])
    }

    /// Adds the nodes that round `v` and open it again, and returns the result.
    fn round_trip(
        &mut self,
        v: usize,
        steps: [usize; 2],
        nodes: &mut Vec<Node>,
    ) -> (usize, [usize; 2]) {
        let (name, shape) = (self.values[v].name.clone(), self.values[v].shape.clone());
        let codes = self.add_value(format!("{name}.codes"), DType::U8, shape.clone());
        let back = self.add_value(format!("{name}.rounded"), DType::F32, shape);
        let [scale, zero] = steps.map(Some);
        nodes.push(self.node(
            "QuantizeLinear",
            format!("{name}.quantize"),
            vec![Some(v), scale, zero],
            codes,
        ));
        nodes.push(self.node(
            "DequantizeLinear",
            format!("{name}.dequantize"),
            vec![Some(codes), scale, zero],
            back,
        ));
        (back, steps)
    }

    /// A weight rounded to `I8` with a scale for each entry of `axis`, as a constant that knows its
    /// codes.
    fn rounded_weight(
        &mut self,
        w: usize,
        axis: usize,
        bias: Option<usize>,
        x_scale: f32,
    ) -> usize {
        let c = self.constant(w).unwrap();
        let (shape, data) = (c.shape.clone(), c.floats());
        let inner: usize = shape[axis + 1..].iter().product();
        let of = |i: usize| i / inner % shape[axis];
        let mut scale = vec![0f32; shape[axis]];
        for (i, v) in data.iter().enumerate() {
            scale[of(i)] = scale[of(i)].max(v.abs());
        }
        scale
            .iter_mut()
            .for_each(|s| *s = (*s / 127.0).max(f32::MIN_POSITIVE));
        // Outputs with tiny weights still need a scale at which the bias fits in 32 bits.
        if let Some(b) = bias.and_then(|b| self.constant(b)) {
            let b = b.floats();
            let least = |b: f32| b.abs() / (x_scale * (1 << 30) as f32);
            (scale.iter_mut().enumerate())
                .for_each(|(o, s)| *s = s.max(least(b[if b.len() == 1 { 0 } else { o }])));
        }
        let codes: Vec<i64> = data
            .iter()
            .enumerate()
            .map(|(i, v)| (v / scale[of(i)]).round_ties_even().clamp(-127.0, 127.0) as i64)
            .collect();
        let values = codes
            .iter()
            .enumerate()
            .map(|(i, &q)| q as f32 * scale[of(i)])
            .collect();
        let name = format!("{}.rounded", self.values[w].name);
        let v = self.add_const(name, Const::float(shape.clone(), values));
        self.values[v].quant = Some(Arc::new(QuantConst {
            codes: Const {
                dtype: DType::I8,
                shape,
                data: Data::I64(codes),
            },
            zero: vec![0; scale.len()],
            scale,
            axis,
        }));
        v
    }
}
