//! Calibrated graphs as TensorFlow Lite models with every tensor in 8-bit integers, the only input
//! that the Edge TPU compiler takes.
//!
//! The scheme is TensorFlow Lite's: activations in `int8` with one scale and zero point per tensor,
//! weights symmetric in `[-127, 127]` with one scale per output channel (one per matrix in fully
//! connected layers), biases in `int32` at the scale of the products. Table layouts, enum values
//! and operator versions come from TensorFlow 2.19's `schema.fbs` and `op_version.cc`.
//!
//! Images are NHWC there and NCHW here: each 4-D value stays in the layout its producer gives, and
//! is transposed only where a consumer needs the other one.
#![cfg_attr(not(feature = "npu"), allow(dead_code))]

use super::flatbuffer::{Field, Off, Table, Writer};
use super::*;
use std::collections::{HashMap, HashSet};

const INT32: i8 = 2;
const INT8: i8 = 9;

/// `BuiltinOperator` codes.
mod code {
    pub const ADD: i8 = 0;
    pub const AVERAGE_POOL_2D: i8 = 1;
    pub const CONCATENATION: i8 = 2;
    pub const CONV_2D: i8 = 3;
    pub const DEPTHWISE_CONV_2D: i8 = 4;
    pub const FULLY_CONNECTED: i8 = 9;
    pub const LOGISTIC: i8 = 14;
    pub const MAX_POOL_2D: i8 = 17;
    pub const MUL: i8 = 18;
    pub const RELU: i8 = 19;
    pub const RELU6: i8 = 21;
    pub const RESHAPE: i8 = 22;
    pub const SOFTMAX: i8 = 25;
    pub const TANH: i8 = 28;
    pub const PAD: i8 = 34;
    pub const TRANSPOSE: i8 = 39;
    pub const MEAN: i8 = 40;
    pub const SUB: i8 = 41;
    pub const MAXIMUM: i8 = 55;
    pub const MINIMUM: i8 = 57;
    pub const QUANTIZE: i8 = 114;
}

/// `ActivationFunctionType` values.
const NONE: i8 = 0;
const RELU: i8 = 1;
const RELU6: i8 = 3;

/// `real = scale * (stored - zero)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Quant {
    scale: f32,
    zero: i32,
}

impl Quant {
    /// Covers `[lo, hi]` and 0, which is stored exactly.
    fn covering((lo, hi): (f32, f32)) -> Quant {
        let (lo, hi) = (lo.min(0.0), hi.max(0.0));
        let scale = (hi - lo) / 255.0;
        if scale < f32::MIN_POSITIVE {
            return Quant {
                scale: 1.0,
                zero: 0,
            };
        }
        let zero = (-128.0 - lo / scale).round().clamp(-128.0, 127.0) as i32;
        Quant { scale, zero }
    }

    fn store(&self, v: &[f32]) -> Vec<u8> {
        v.iter()
            .map(|x| ((x / self.scale).round() + self.zero as f32).clamp(-128.0, 127.0) as i8 as u8)
            .collect()
    }
}

/// An input or output of the model: its tensor's name and whether it is stored as NHWC.
#[derive(Clone, Debug)]
pub(crate) struct Port {
    pub name: String,
    pub nhwc: bool,
}

pub(crate) struct Model {
    pub bytes: Vec<u8>,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
}

struct Tensor {
    name: String,
    shape: Vec<usize>,
    ty: i8,
    buffer: usize,
    scales: Vec<f32>,
    zero: i32,
    /// Axis that `scales` runs along.
    axis: usize,
}

struct Op {
    code: i8,
    version: i32,
    inputs: Vec<usize>,
    output: usize,
    options: Options,
}

/// Contents of the `BuiltinOptions` union. Paddings are already `Padding` values: 0 `SAME`,
/// 1 `VALID`.
#[derive(Clone, Copy)]
enum Options {
    Conv {
        padding: i8,
        stride: [usize; 2],
        dilation: [usize; 2],
        act: i8,
    },
    Depthwise {
        padding: i8,
        stride: [usize; 2],
        dilation: [usize; 2],
        multiplier: usize,
        act: i8,
    },
    Pool {
        padding: i8,
        stride: [usize; 2],
        kernel: [usize; 2],
    },
    Dense {
        act: i8,
    },
    Softmax,
    Concat {
        axis: usize,
    },
    Add {
        act: i8,
    },
    Mul {
        act: i8,
    },
    Sub {
        act: i8,
    },
    Mean {
        keep: bool,
    },
    /// Tables without fields, by their place in the union.
    Empty(i8),
    Nothing,
}

const RESHAPE_OPTIONS: Options = Options::Empty(17);
const PAD_OPTIONS: Options = Options::Empty(22);
const TRANSPOSE_OPTIONS: Options = Options::Empty(26);
const MAXIMUM_MINIMUM_OPTIONS: Options = Options::Empty(39);
const QUANTIZE_OPTIONS: Options = Options::Empty(89);

impl Options {
    fn write(self, w: &mut Writer) -> Option<(i8, Off)> {
        use Field::{Bool, F32, I8, I32};
        let i = |v: usize| I32(v as i32);
        Some(match self {
            Options::Conv {
                padding,
                stride: [sh, sw],
                dilation: [dh, dw],
                act,
            } => (
                1,
                w.table(&[
                    (0, I8(padding)),
                    (1, i(sw)),
                    (2, i(sh)),
                    (3, I8(act)),
                    (4, i(dw)),
                    (5, i(dh)),
                ]),
            ),
            Options::Depthwise {
                padding,
                stride: [sh, sw],
                dilation: [dh, dw],
                multiplier,
                act,
            } => (
                2,
                w.table(&[
                    (0, I8(padding)),
                    (1, i(sw)),
                    (2, i(sh)),
                    (3, i(multiplier)),
                    (4, I8(act)),
                    (5, i(dw)),
                    (6, i(dh)),
                ]),
            ),
            Options::Pool {
                padding,
                stride: [sh, sw],
                kernel: [kh, kw],
            } => (
                5,
                w.table(&[
                    (0, I8(padding)),
                    (1, i(sw)),
                    (2, i(sh)),
                    (3, i(kw)),
                    (4, i(kh)),
                    (5, I8(NONE)),
                ]),
            ),
            Options::Dense { act } => (8, w.table(&[(0, I8(act))])),
            Options::Softmax => (9, w.table(&[(0, F32(1.0))])),
            Options::Concat { axis } => (10, w.table(&[(0, i(axis)), (1, I8(NONE))])),
            Options::Add { act } => (11, w.table(&[(0, I8(act))])),
            Options::Mul { act } => (21, w.table(&[(0, I8(act))])),
            Options::Sub { act } => (28, w.table(&[(0, I8(act))])),
            Options::Mean { keep } => (27, w.table(&[(0, Bool(keep))])),
            Options::Empty(kind) => (kind, w.table(&[])),
            Options::Nothing => return None,
        })
    }
}

fn nhwc(s: &[usize]) -> Vec<usize> {
    vec![s[0], s[2], s[3], s[1]]
}

/// Whether an NCHW shape holds its elements in the same order as NHWC.
fn same_order(s: &[usize]) -> bool {
    s[1] == 1 || s[2] * s[3] == 1
}

fn bad(n: &Node, what: &str) -> Error {
    Error::Format(format!("{} {} in 8 bits: {what}", n.op, n.name))
}

/// Bounds of a `Clip`, from its constant inputs or, before opset 11, its attributes.
fn clip_bounds(g: &Graph, n: &Node) -> Option<(f32, f32)> {
    let bound = |i: usize, name: &str, default: f32| match n.input(i) {
        Some(v) => g.constant(v)?.floats().first().copied(),
        None => Some(n.float(name, default)),
    };
    Some((bound(1, "min", f32::MIN)?, bound(2, "max", f32::MAX)?))
}

/// Weights `[out, in]` and biases of a node that multiplies rows by a constant matrix.
fn dense(g: &Graph, n: &Node) -> Option<(Vec<f32>, [usize; 2], Vec<f32>)> {
    let w = g.constant(n.input(1)?)?;
    let gemm = n.op == "Gemm";
    let plain = n.int("transA", 0) == 0
        && (!gemm || (n.float("alpha", 1.0) == 1.0 && n.float("beta", 1.0) == 1.0));
    if !(gemm || n.op == "MatMul")
        || !plain
        || w.shape.len() != 2
        || g.shape(n.input(0)?).len() != 2
    {
        return None;
    }
    let (mut data, mut shape) = (w.floats(), w.shape.clone());
    if n.int("transB", 0) == 0 {
        (data, shape) = permute(&data, &shape, &[1, 0]);
    }
    let bias = match n.input(2) {
        Some(b) => g.constant(b)?.floats(),
        None => vec![0.0; shape[0]],
    };
    (bias.len() == shape[0]).then_some((data, [shape[0], shape[1]], bias))
}

/// Explicit padding of a pooling or convolution, or the scheme that gives the same windows.
enum Pads {
    Scheme(i8),
    Explicit([(usize, usize); 2]),
}

struct Window {
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    pads: Pads,
}

/// The windows of a 2-D convolution or pooling. TensorFlow Lite only knows `VALID`, without
/// padding, and `SAME`, which splits what is needed with the larger half at the end and leaves it
/// out of averages.
fn window(g: &Graph, n: &Node, kernel: &[usize]) -> Window {
    let (xs, ys) = (g.shape(n.input(0).unwrap()), g.shape(n.outputs[0]));
    let (stride, dilation) = (per_axis(n, "strides", 2), per_axis(n, "dilations", 2));
    let given = window_pads(n, &xs[2..], kernel, &stride, &dilation);
    let pads: [(usize, usize); 2] = std::array::from_fn(|d| {
        // Only what the windows reach, which includes the ones that `ceil_mode` adds.
        let reach = (ys[2 + d] - 1) * stride[d] + dilation[d] * (kernel[d] - 1) + 1;
        (given[d].0, reach.saturating_sub(xs[2 + d] + given[d].0))
    });
    let counted = n.int("count_include_pad", 0) == 1;
    let same = !counted
        && (0..2).all(|d| {
            let total = pads[d].0 + pads[d].1;
            ys[2 + d] == xs[2 + d].div_ceil(stride[d]) && pads[d].0 == total / 2
        });
    let pads = if pads == [(0, 0); 2] {
        Pads::Scheme(1)
    } else if same {
        Pads::Scheme(0)
    } else {
        Pads::Explicit(pads)
    };
    Window {
        kernel: [kernel[0], kernel[1]],
        stride: [stride[0], stride[1]],
        dilation: [dilation[0], dilation[1]],
        pads,
    }
}

fn pool_kernel(n: &Node) -> Option<[usize; 2]> {
    let k = n.ints("kernel_shape")?;
    (k.len() == 2).then(|| [k[0] as usize, k[1] as usize])
}

/// Whether the Edge TPU can take a tensor of this shape: only the three innermost sizes may be
/// over 1.
fn fits(s: &[usize]) -> bool {
    s.len() <= 4 && s.iter().rev().skip(3).all(|&d| d == 1)
}

/// Whether `n` can go into a model for the Edge TPU: its operators and limits, from
/// <https://coral.ai/docs/edgetpu/models-intro/#supported-operations>. Google's compiler has the
/// last word.
pub(crate) fn supports(g: &Graph, n: &Node) -> bool {
    check(g, n).unwrap_or(false)
}

fn check(g: &Graph, n: &Node) -> Option<bool> {
    let x = n.input(0)?;
    let y = *n.outputs.first()?;
    let (xs, ys) = (g.shape(x), g.shape(y));
    let rank = xs.len();
    let real = |v: usize| g.constant(v).is_none();
    let sound = n.outputs.len() == 1
        && ys.iter().product::<usize>() > 0
        && n.inputs
            .iter()
            .flatten()
            .chain([&y])
            .all(|&v| !real(v) || fits(g.shape(v)));
    if !sound {
        return Some(false);
    }
    Some(match n.op.as_str() {
        "Identity" | "Dropout" | "Relu" | "Sigmoid" | "Tanh" | "HardSwish" | "Reshape"
        | "Flatten" | "Squeeze" | "Unsqueeze" | "Transpose" => real(x),
        "Clip" => {
            let (lo, hi) = clip_bounds(g, n)?;
            real(x) && lo <= 0.0 && hi >= 0.0
        }
        "Conv" => {
            let w = g.constant(n.input(1)?)?;
            let group = n.int("group", 1) as usize;
            let dilation = per_axis(n, "dilations", rank.checked_sub(2)?);
            rank == 4
                && real(x)
                && (group == 1 || (group == xs[1] && w.shape[1] == 1))
                && dilation[0] == dilation[1]
                && n.input(2).is_none_or(|b| !real(b))
        }
        "MaxPool" | "AveragePool" => {
            let kernel = pool_kernel(n)?;
            if rank != 4 || !real(x) || per_axis(n, "dilations", 2) != [1, 1] {
                return Some(false);
            }
            match window(g, n, &kernel).pads {
                Pads::Scheme(_) => true,
                // Padding with zeros only keeps a maximum of values that are never negative.
                Pads::Explicit(_) if n.op == "MaxPool" => g.values[x].range?.0 >= 0.0,
                Pads::Explicit(_) => {
                    n.int("count_include_pad", 0) == 1 && n.int("ceil_mode", 0) == 0
                }
            }
        }
        "GlobalAveragePool" => rank == 4 && real(x),
        "ReduceMean" => {
            // Without axes the mean runs over the batch too.
            let axes = g.ints_of(n, "axes", 1)?;
            real(x) && !axes.is_empty() && axes.iter().all(|&a| axis(a, rank) > 0)
        }
        "Add" | "Sub" | "Mul" | "Max" | "Min" | "Div" => {
            let ins: Vec<usize> = n.inputs.iter().flatten().copied().collect();
            ins.len() == 2
                && ins.iter().any(|&v| real(v))
                && ins.iter().all(|&v| {
                    if real(v) {
                        g.shape(v).len() == ys.len()
                    } else {
                        g.shape(v).len() <= ys.len()
                    }
                })
                && (n.op != "Div" || g.constant(ins[1])?.floats().iter().all(|&d| d != 0.0))
        }
        "Gemm" | "MatMul" => real(x) && xs[0] == 1 && dense(g, n).is_some(),
        "Concat" => n
            .inputs
            .iter()
            .flatten()
            .all(|&v| real(v) && g.shape(v).len() == rank && !g.shape(v).contains(&0)),
        "Softmax" => {
            let a = axis(n.int("axis", if g.opset >= 13 { -1 } else { 1 }), rank);
            real(x) && a == rank - 1 && xs[..a].iter().all(|&d| d == 1)
        }
        _ => false,
    })
}

struct Lower<'a> {
    g: &'a Graph,
    tensors: Vec<Tensor>,
    buffers: Vec<Vec<u8>>,
    ops: Vec<Op>,
    /// Tensors by (value, stored as NHWC).
    vals: HashMap<(usize, bool), usize>,
    /// Values flattened from an NHWC image `[c, h, w]` without reordering it first: the matrices
    /// that multiply them have their columns reordered instead.
    flat: HashMap<usize, [usize; 3]>,
    /// Activations computed by the node before them: the node, the function and its output.
    fused: HashMap<usize, (i8, usize)>,
    outputs: &'a [usize],
}

impl Lower<'_> {
    fn tensor(&mut self, shape: Vec<usize>, q: Quant) -> usize {
        let name = format!("#{}", self.tensors.len());
        let (scales, zero) = (vec![q.scale], q.zero);
        self.tensors.push(Tensor {
            name,
            shape,
            ty: INT8,
            buffer: 0,
            scales,
            zero,
            axis: 0,
        });
        self.tensors.len() - 1
    }

    fn constant(&mut self, shape: Vec<usize>, q: Quant, data: Vec<u8>) -> usize {
        let t = self.tensor(shape, q);
        self.buffers.push(data);
        self.tensors[t].buffer = self.buffers.len() - 1;
        t
    }

    /// An `int32` list, such as axes or a shape.
    fn list(&mut self, shape: Vec<usize>, v: &[i32]) -> usize {
        let t = self.constant(
            shape,
            Quant {
                scale: 1.0,
                zero: 0,
            },
            bytemuck::cast_slice(v).to_vec(),
        );
        self.tensors[t].ty = INT32;
        self.tensors[t].scales.clear();
        t
    }

    fn quant(&self, t: usize) -> Quant {
        Quant {
            scale: self.tensors[t].scales[0],
            zero: self.tensors[t].zero,
        }
    }

    fn range(&self, v: usize) -> Result<Quant> {
        let value = &self.g.values[v];
        value
            .range
            .map(Quant::covering)
            .ok_or_else(|| uncalibrated(value))
    }

    fn op(&mut self, code: i8, version: i32, inputs: Vec<usize>, output: usize, options: Options) {
        self.ops.push(Op {
            code,
            version,
            inputs,
            output,
            options,
        });
    }

    /// `t` at another scale.
    fn requantized(&mut self, t: usize, q: Quant) -> usize {
        if self.quant(t) == q {
            return t;
        }
        let out = self.tensor(self.tensors[t].shape.clone(), q);
        self.op(code::QUANTIZE, 1, vec![t], out, QUANTIZE_OPTIONS);
        out
    }

    fn transposed(&mut self, t: usize, perm: &[usize]) -> usize {
        let shape = perm.iter().map(|&p| self.tensors[t].shape[p]).collect();
        let perm: Vec<i32> = perm.iter().map(|&p| p as i32).collect();
        let p = self.list(vec![perm.len()], &perm);
        let out = self.tensor(shape, self.quant(t));
        self.op(code::TRANSPOSE, 2, vec![t, p], out, TRANSPOSE_OPTIONS);
        out
    }

    fn reshaped(&mut self, t: usize, shape: Vec<usize>) -> usize {
        if self.tensors[t].shape == shape {
            return t;
        }
        let dims: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let s = self.list(vec![dims.len()], &dims);
        let out = self.tensor(shape, self.quant(t));
        self.op(code::RESHAPE, 1, vec![t, s], out, RESHAPE_OPTIONS);
        out
    }

    /// Value `v` in the layout asked for, which only matters in four dimensions.
    fn get(&mut self, v: usize, as_nhwc: bool) -> Result<usize> {
        let s = self.g.shape(v).to_vec();
        let as_nhwc = as_nhwc && s.len() == 4;
        if let Some(&t) = self.vals.get(&(v, as_nhwc)) {
            return Ok(t);
        }
        let from = *self.vals.get(&(v, !as_nhwc)).ok_or_else(|| {
            Error::Format(format!(
                "{} is used before it is computed",
                self.g.values[v].name
            ))
        })?;
        let t = match (same_order(&s), as_nhwc) {
            (true, true) => self.reshaped(from, nhwc(&s)),
            (true, false) => self.reshaped(from, s),
            (false, true) => self.transposed(from, &[0, 2, 3, 1]),
            (false, false) => self.transposed(from, &[0, 3, 1, 2]),
        };
        self.vals.insert((v, as_nhwc), t);
        Ok(t)
    }

    fn is_nhwc(&self, v: usize) -> bool {
        self.vals.contains_key(&(v, true))
    }

    /// A tensor for output `v` of a node, with the scale of its calibrated range or a given one.
    fn out(&mut self, v: usize, as_nhwc: bool, q: Option<Quant>) -> Result<usize> {
        let s = self.g.shape(v).to_vec();
        let as_nhwc = as_nhwc && s.len() == 4;
        let q = q.map_or_else(|| self.range(v), Ok)?;
        let t = self.tensor(if as_nhwc { nhwc(&s) } else { s }, q);
        self.vals.insert((v, as_nhwc), t);
        Ok(t)
    }

    /// The input of a pooling or convolution after `pads`, and the padding scheme left for it.
    fn padded(&mut self, t: usize, pads: Pads) -> (usize, i8) {
        let [h, w] = match pads {
            Pads::Scheme(p) => return (t, p),
            Pads::Explicit(p) => p,
        };
        let mut shape = self.tensors[t].shape.clone();
        shape[1] += h.0 + h.1;
        shape[2] += w.0 + w.1;
        let amount = [0, 0, h.0, h.1, w.0, w.1, 0, 0].map(|p| p as i32);
        let amount = self.list(vec![4, 2], &amount);
        let out = self.tensor(shape, self.quant(t));
        self.op(code::PAD, 2, vec![t, amount], out, PAD_OPTIONS);
        (out, 1)
    }

    /// Weights with a scale per slice along `axis`, and the biases that go with them.
    /// `per_channel` off gives the whole matrix one scale.
    fn weights(
        &mut self,
        (data, shape): (Vec<f32>, Vec<usize>),
        axis: usize,
        bias: &[f32],
        input: usize,
        per_channel: bool,
    ) -> (usize, usize) {
        let channels = shape[axis];
        let inner: usize = shape[axis + 1..].iter().product();
        let of = |i: usize| i / inner % channels;
        let mut max = vec![0f32; channels];
        for (i, v) in data.iter().enumerate() {
            max[of(i)] = max[of(i)].max(v.abs());
        }
        if !per_channel {
            let all = max.iter().copied().fold(0.0, f32::max);
            max.fill(all);
        }
        let input = self.quant(input).scale;
        let mut scales: Vec<f32> = max.iter().map(|m| m / 127.0).collect();
        // Channels with tiny or null weights still need a scale at which the bias fits.
        let least = |b: f32| b.abs() / (input * (1 << 30) as f32);
        if per_channel {
            for (s, &b) in scales.iter_mut().zip(bias) {
                *s = s.max(least(b));
            }
        } else {
            let need = bias.iter().map(|&b| least(b)).fold(0.0, f32::max);
            scales.iter_mut().for_each(|s| *s = s.max(need));
        }
        scales
            .iter_mut()
            .filter(|s| **s < f32::MIN_POSITIVE)
            .for_each(|s| *s = 1.0);
        let stored = data.iter().enumerate();
        let stored = stored
            .map(|(i, v)| (v / scales[of(i)]).round().clamp(-127.0, 127.0) as i8 as u8)
            .collect();
        let products: Vec<f32> = scales.iter().map(|s| s * input).collect();
        let bias: Vec<i32> = bias
            .iter()
            .zip(&products)
            .map(|(b, s)| (*b as f64 / *s as f64).round() as i32)
            .collect();
        let w = self.constant(
            shape,
            Quant {
                scale: 1.0,
                zero: 0,
            },
            stored,
        );
        let b = self.list(vec![channels], &bias);
        let keep = if per_channel { channels } else { 1 };
        self.tensors[w].scales = scales[..keep].to_vec();
        self.tensors[w].axis = axis;
        self.tensors[b].scales = products[..keep].to_vec();
        (w, b)
    }

    /// Both operands of an elementwise node with an output of rank `rank`. Constants go in 8 bits
    /// at the scale `q`, or at their own.
    fn operands(
        &mut self,
        vs: [usize; 2],
        rank: usize,
        as_nhwc: bool,
        q: Option<Quant>,
    ) -> Result<Vec<usize>> {
        let mut ins = Vec::new();
        for v in vs {
            ins.push(match self.g.constant(v) {
                Some(c) => self.elementwise_constant(c.floats(), &c.shape, rank, as_nhwc, q),
                None => {
                    let t = self.get(v, as_nhwc)?;
                    q.map_or(t, |q| self.requantized(t, q))
                }
            });
        }
        Ok(ins)
    }

    fn elementwise_constant(
        &mut self,
        mut data: Vec<f32>,
        shape: &[usize],
        rank: usize,
        as_nhwc: bool,
        q: Option<Quant>,
    ) -> usize {
        let mut shape = [vec![1; rank - shape.len()], shape.to_vec()].concat();
        if as_nhwc && rank == 4 {
            (data, shape) = permute(&data, &shape, &[0, 2, 3, 1]);
        }
        let range = data
            .iter()
            .fold((0f32, 0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let q = q.unwrap_or(Quant::covering(range));
        self.constant(shape, q, q.store(&data))
    }

    fn lower(&mut self, i: usize) -> Result<()> {
        let g = self.g;
        let n = &g.nodes[i];
        let x = n.input(0).ok_or_else(|| bad(n, "no input"))?;
        let (act, y) = self.fused.get(&i).copied().unwrap_or((NONE, n.outputs[0]));
        let xs = g.shape(x);
        match n.op.as_str() {
            "Identity" | "Dropout" => {
                for layout in [false, true] {
                    if let Some(&t) = self.vals.get(&(x, layout)) {
                        self.vals.insert((y, layout), t);
                    }
                }
            }
            "Conv" => {
                let w = g.constant(n.input(1).unwrap()).unwrap();
                let bias = n
                    .input(2)
                    .map_or(vec![0.0; w.shape[0]], |b| g.constant(b).unwrap().floats());
                let depthwise = n.int("group", 1) > 1;
                let Window {
                    stride,
                    dilation,
                    pads,
                    ..
                } = window(g, n, &w.shape[2..]);
                let input = self.get(x, true)?;
                // Weights are [out, h, w, in], or [1, h, w, out] in the depthwise case.
                let perm = if depthwise {
                    [1, 2, 3, 0]
                } else {
                    [0, 2, 3, 1]
                };
                let weights = permute(&w.floats(), &w.shape, &perm);
                let (w, b) =
                    self.weights(weights, if depthwise { 3 } else { 0 }, &bias, input, true);
                let (input, padding) = self.padded(input, pads);
                let output = self.out(y, true, None)?;
                if depthwise {
                    let multiplier = bias.len() / xs[1];
                    let o = Options::Depthwise {
                        padding,
                        stride,
                        dilation,
                        multiplier,
                        act,
                    };
                    self.op(code::DEPTHWISE_CONV_2D, 3, vec![input, w, b], output, o);
                } else {
                    let o = Options::Conv {
                        padding,
                        stride,
                        dilation,
                        act,
                    };
                    self.op(code::CONV_2D, 3, vec![input, w, b], output, o);
                }
            }
            "Gemm" | "MatMul" => {
                let (mut w, [out, k], bias) =
                    dense(g, n).ok_or_else(|| bad(n, "not a dense layer"))?;
                if let Some(&[c, h, wd]) = self.flat.get(&x) {
                    let (p, _) = permute(&w, &[out, c, h, wd], &[0, 2, 3, 1]);
                    w = p;
                }
                let input = self.get(x, false)?;
                let (w, b) = self.weights((w, vec![out, k]), 0, &bias, input, false);
                let output = self.out(y, false, None)?;
                self.op(
                    code::FULLY_CONNECTED,
                    4,
                    vec![input, w, b],
                    output,
                    Options::Dense { act },
                );
            }
            "MaxPool" | "AveragePool" => {
                let Window {
                    kernel,
                    stride,
                    pads,
                    ..
                } = window(g, n, &pool_kernel(n).unwrap());
                let input = self.get(x, true)?;
                let (input, padding) = self.padded(input, pads);
                // Pooling keeps the scale of its input.
                let output = self.out(y, true, Some(self.quant(input)))?;
                let c = if n.op == "MaxPool" {
                    code::MAX_POOL_2D
                } else {
                    code::AVERAGE_POOL_2D
                };
                self.op(
                    c,
                    2,
                    vec![input],
                    output,
                    Options::Pool {
                        padding,
                        stride,
                        kernel,
                    },
                );
            }
            "GlobalAveragePool" | "ReduceMean" => {
                let keep = n.op == "GlobalAveragePool" || n.int("keepdims", 1) == 1;
                let axes: Vec<usize> = match g.ints_of(n, "axes", 1) {
                    Some(a) if n.op == "ReduceMean" => {
                        a.iter().map(|&a| axis(a, xs.len())).collect()
                    }
                    _ => vec![2, 3],
                };
                // Without its axes the result has the order of the layout it was computed in.
                let spatial = axes.len() == 2 && axes.contains(&2) && axes.contains(&3);
                let as_nhwc = xs.len() == 4 && (spatial || (keep && self.is_nhwc(x)));
                let input = self.get(x, as_nhwc)?;
                let place = |a: usize| if as_nhwc { [0, 3, 1, 2][a] } else { a as i32 };
                let axes: Vec<i32> = axes.into_iter().map(place).collect();
                let axes = self.list(vec![axes.len()], &axes);
                let output = self.out(y, as_nhwc, None)?;
                self.op(
                    code::MEAN,
                    2,
                    vec![input, axes],
                    output,
                    Options::Mean { keep },
                );
            }
            "Relu" | "Clip" | "Sigmoid" | "Tanh" => {
                let as_nhwc = self.is_nhwc(x);
                let input = self.get(x, as_nhwc)?;
                // The kernels fix the output scale of the last two.
                let (c, version, q, o) = match n.op.as_str() {
                    "Relu" => (code::RELU, 2, None, Options::Nothing),
                    "Sigmoid" => (
                        code::LOGISTIC,
                        2,
                        Some(Quant {
                            scale: 1.0 / 256.0,
                            zero: -128,
                        }),
                        Options::Nothing,
                    ),
                    "Tanh" => (
                        code::TANH,
                        2,
                        Some(Quant {
                            scale: 1.0 / 128.0,
                            zero: 0,
                        }),
                        Options::Nothing,
                    ),
                    _ if clip_bounds(g, n) == Some((0.0, 6.0)) => {
                        (code::RELU6, 2, None, Options::Nothing)
                    }
                    // The calibrated range lies within the bounds, and storing at its scale clips.
                    _ => (code::QUANTIZE, 1, None, QUANTIZE_OPTIONS),
                };
                let output = self.out(y, as_nhwc, q)?;
                self.op(c, version, vec![input], output, o);
            }
            "HardSwish" => {
                // Not on the Edge TPU: x / 6 * relu6(x + 3).
                let as_nhwc = self.is_nhwc(x);
                let input = self.get(x, as_nhwc)?;
                let shape = self.tensors[input].shape.clone();
                let rank = shape.len();
                let three = self.elementwise_constant(vec![3.0], &[], rank, false, None);
                let sixth = self.elementwise_constant(vec![1.0 / 6.0], &[], rank, false, None);
                let gate = self.tensor(shape.clone(), Quant::covering((0.0, 6.0)));
                self.op(
                    code::ADD,
                    2,
                    vec![input, three],
                    gate,
                    Options::Add { act: RELU6 },
                );
                let Quant { scale, zero } = self.quant(input);
                let part = self.tensor(
                    shape,
                    Quant {
                        scale: scale / 6.0,
                        zero,
                    },
                );
                self.op(
                    code::MUL,
                    2,
                    vec![input, sixth],
                    part,
                    Options::Mul { act: NONE },
                );
                let output = self.out(y, as_nhwc, None)?;
                self.op(
                    code::MUL,
                    2,
                    vec![part, gate],
                    output,
                    Options::Mul { act: NONE },
                );
            }
            "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" => {
                let rank = g.shape(y).len();
                let vs = [x, n.input(1).ok_or_else(|| bad(n, "one operand"))?];
                let as_nhwc = rank == 4
                    && vs
                        .iter()
                        .any(|&v| g.constant(v).is_none() && self.is_nhwc(v));
                let q = self.range(y)?;
                // Maxima and minima compare the stored integers.
                let same = matches!(n.op.as_str(), "Max" | "Min").then_some(q);
                let ins = if n.op == "Div" {
                    let c = g.constant(vs[1]).unwrap();
                    let inverse = c.floats().iter().map(|v| 1.0 / v).collect();
                    let a = self.get(x, as_nhwc)?;
                    vec![
                        a,
                        self.elementwise_constant(inverse, &c.shape, rank, as_nhwc, None),
                    ]
                } else {
                    self.operands(vs, rank, as_nhwc, same)?
                };
                let grows = self.quant(ins[0]).scale * self.quant(ins[1]).scale / q.scale >= 1.0;
                let output = self.out(y, as_nhwc, Some(q))?;
                let (c, version, o) = match n.op.as_str() {
                    "Add" => (code::ADD, 2, Options::Add { act }),
                    "Sub" => (code::SUB, 2, Options::Sub { act }),
                    "Max" => (code::MAXIMUM, 2, MAXIMUM_MINIMUM_OPTIONS),
                    "Min" => (code::MINIMUM, 2, MAXIMUM_MINIMUM_OPTIONS),
                    _ => (code::MUL, if grows { 3 } else { 2 }, Options::Mul { act }),
                };
                self.op(c, version, ins, output, o);
            }
            "Concat" => {
                let parts: Vec<usize> = n.inputs.iter().flatten().copied().collect();
                let as_nhwc = xs.len() == 4 && parts.iter().any(|&v| self.is_nhwc(v));
                let a = axis(n.int("axis", 0), xs.len());
                let axis = if as_nhwc { [0, 3, 1, 2][a] } else { a };
                let q = self.range(y)?;
                let mut ins = Vec::new();
                for v in parts {
                    let t = self.get(v, as_nhwc)?;
                    ins.push(self.requantized(t, q));
                }
                let output = self.out(y, as_nhwc, Some(q))?;
                self.op(
                    code::CONCATENATION,
                    2,
                    ins,
                    output,
                    Options::Concat { axis },
                );
            }
            "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" => {
                let image = self.vals.get(&(x, true)).copied();
                let input = match image {
                    Some(t) if same_order(xs) => t,
                    Some(t) if self.flattens_into_dense(i) => {
                        self.flat.insert(y, [xs[1], xs[2], xs[3]]);
                        t
                    }
                    _ => self.get(x, false)?,
                };
                let t = self.reshaped(input, g.shape(y).to_vec());
                self.vals.insert((y, false), t);
            }
            "Transpose" => {
                let r = xs.len();
                let perm: Vec<usize> = n.ints("perm").map_or((0..r).rev().collect(), |p| {
                    p.iter().map(|&a| axis(a, r)).collect()
                });
                let input = self.get(x, false)?;
                let t = self.transposed(input, &perm);
                self.vals.insert((y, false), t);
            }
            "Softmax" => {
                let input = self.get(x, false)?;
                let output = self.out(
                    y,
                    false,
                    Some(Quant {
                        scale: 1.0 / 256.0,
                        zero: -128,
                    }),
                )?;
                self.op(code::SOFTMAX, 2, vec![input], output, Options::Softmax);
            }
            _ => return Err(bad(n, "operator not supported")),
        }
        Ok(())
    }

    /// Whether node `i` turns an image into rows that only dense layers of this model read.
    fn flattens_into_dense(&self, i: usize) -> bool {
        let y = self.g.nodes[i].outputs[0];
        let image = &self.g.shape(self.g.nodes[i].input(0).unwrap())[1..];
        // Outputs include every value that nodes outside this model read.
        self.g.shape(y) == [1, image.iter().product()]
            && !self.outputs.contains(&y)
            && self
                .g
                .nodes
                .iter()
                .filter(|n| n.inputs.contains(&Some(y)))
                .all(|n| {
                    n.input(0) == Some(y) && n.input(1) != Some(y) && dense(self.g, n).is_some()
                })
    }

    fn write(mut self, inputs: &[usize], outputs: &[usize]) -> Vec<u8> {
        let mut w = Writer::default();
        let indices = |v: &[usize]| v.iter().map(|&i| i as i32).collect::<Vec<i32>>();
        let buffers: Vec<Off> = std::mem::take(&mut self.buffers)
            .into_iter()
            .map(|b| {
                if b.is_empty() {
                    return w.table(&[]);
                }
                let data = w.bytes(&b, b.len(), 16);
                w.table(&[(0, Field::Off(data))])
            })
            .collect();
        let buffers = w.offsets(&buffers);
        let mut kinds: Vec<(i8, i32)> = Vec::new();
        let mut ops = Vec::new();
        for op in &self.ops {
            let kind = (op.code, op.version);
            let k = kinds.iter().position(|&k| k == kind).unwrap_or_else(|| {
                kinds.push(kind);
                kinds.len() - 1
            });
            let (ins, outs) = (w.i32s(&indices(&op.inputs)), w.i32s(&[op.output as i32]));
            let mut fields = vec![
                (0, Field::I32(k as i32)),
                (1, Field::Off(ins)),
                (2, Field::Off(outs)),
            ];
            if let Some((kind, table)) = op.options.write(&mut w) {
                fields.extend([(3, Field::I8(kind)), (4, Field::Off(table))]);
            }
            ops.push(w.table(&fields));
        }
        let ops = w.offsets(&ops);
        let mut tensors = Vec::new();
        for t in &self.tensors {
            let (name, shape) = (w.string(&t.name), w.i32s(&indices(&t.shape)));
            let mut fields = vec![
                (0, Field::Off(shape)),
                (1, Field::I8(t.ty)),
                (2, Field::I32(t.buffer as i32)),
                (3, Field::Off(name)),
            ];
            if !t.scales.is_empty() {
                let (scale, zero) = (
                    w.f32s(&t.scales),
                    w.i64s(&vec![t.zero as i64; t.scales.len()]),
                );
                let q = [
                    (2, Field::Off(scale)),
                    (3, Field::Off(zero)),
                    (6, Field::I32(t.axis as i32)),
                ];
                fields.push((4, Field::Off(w.table(&q))));
            }
            tensors.push(w.table(&fields));
        }
        let tensors = w.offsets(&tensors);
        let (ins, outs) = (w.i32s(&indices(inputs)), w.i32s(&indices(outputs)));
        let name = w.string("main");
        let graph = w.table(&[
            (0, Field::Off(tensors)),
            (1, Field::Off(ins)),
            (2, Field::Off(outs)),
            (3, Field::Off(ops)),
            (4, Field::Off(name)),
        ]);
        let graphs = w.offsets(&[graph]);
        let codes: Vec<Off> = kinds
            .iter()
            .map(|&(c, v)| {
                w.table(&[
                    (0, Field::I8(c)),
                    (2, Field::I32(v)),
                    (3, Field::I32(c as i32)),
                ])
            })
            .collect();
        let codes = w.offsets(&codes);
        let about = w.string("forja");
        let model = w.table(&[
            (0, Field::I32(3)),
            (1, Field::Off(codes)),
            (2, Field::Off(graphs)),
            (3, Field::Off(about)),
            (4, Field::Off(buffers)),
        ]);
        w.finish(model, b"TFL3")
    }
}

fn uncalibrated(v: &Value) -> Error {
    Error::Format(format!(
        "no range for {}: call Graph::calibrate after Graph::optimize to run the graph in 8 bits",
        v.name
    ))
}

/// Whether every value that a model in 8 bits may need has a range.
pub(crate) fn calibrated(g: &Graph) -> Result<()> {
    let made = g.nodes.iter().flat_map(|n| &n.outputs).chain(&g.inputs);
    let missing = made
        .map(|&v| &g.values[v])
        .find(|v| v.kind() == Kind::Float && v.data.is_none() && v.range.is_none());
    missing.map_or(Ok(()), |v| Err(uncalibrated(v)))
}

/// Nodes `nodes` of `g` as one model that reads `inputs` and gives `outputs`.
pub(crate) fn build(
    g: &Graph,
    nodes: &[usize],
    inputs: &[usize],
    outputs: &[usize],
) -> Result<Model> {
    let mut fused = HashMap::new();
    let mut skip = HashSet::new();
    let inside: HashSet<usize> = nodes.iter().copied().collect();
    for &i in nodes {
        let n = &g.nodes[i];
        let v = n.outputs[0];
        if !matches!(
            n.op.as_str(),
            "Conv" | "Gemm" | "MatMul" | "Add" | "Sub" | "Mul" | "Div"
        ) || outputs.contains(&v)
        {
            continue;
        }
        let mut readers = g
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, m)| m.inputs.contains(&Some(v)));
        let (Some((j, m)), None) = (readers.next(), readers.next()) else {
            continue;
        };
        let act = match m.op.as_str() {
            "Relu" => RELU,
            "Clip" if clip_bounds(g, m) == Some((0.0, 6.0)) => RELU6,
            _ => continue,
        };
        if inside.contains(&j) {
            fused.insert(i, (act, m.outputs[0]));
            skip.insert(j);
        }
    }
    let mut l = Lower {
        g,
        tensors: Vec::new(),
        buffers: vec![Vec::new()],
        ops: Vec::new(),
        vals: HashMap::new(),
        flat: HashMap::new(),
        fused,
        outputs,
    };
    let mut ins = Vec::new();
    for &v in inputs {
        let t = l.out(v, true, None)?;
        l.tensors[t].name = g.values[v].name.clone();
        ins.push(t);
    }
    let of = |l: &Lower, t: usize, v: usize| Port {
        name: l.tensors[t].name.clone(),
        nhwc: l.is_nhwc(v),
    };
    let in_ports = ins
        .iter()
        .zip(inputs)
        .map(|(&t, &v)| of(&l, t, v))
        .collect();
    for &i in nodes {
        if !skip.contains(&i) {
            l.lower(i)?;
        }
    }
    let (mut outs, mut out_ports) = (Vec::new(), Vec::new());
    for &v in outputs {
        let t = l.vals.get(&(v, true)).or(l.vals.get(&(v, false))).copied();
        let t = t.filter(|t| !ins.contains(t)).ok_or_else(|| {
            Error::Format(format!("{} is not computed by the model", g.values[v].name))
        })?;
        if !outs.contains(&t) {
            l.tensors[t].name = g.values[v].name.clone();
            outs.push(t);
        }
        out_ports.push(of(&l, t, v));
    }
    Ok(Model {
        bytes: l.write(&ins, &outs),
        inputs: in_ports,
        outputs: out_ports,
    })
}

/// Operators of a model, and how many of them are programs of the Edge TPU, which its compiler
/// leaves as custom operators.
pub(crate) fn compiled_ops(model: &[u8]) -> Option<(usize, usize)> {
    let root = Table::root(model, b"TFL3")?;
    let codes = root.tables(1)?;
    let ops = root.tables(2)?.first()?.tables(3)?;
    let custom = |op: &&Table| {
        let code = codes.get(op.u32(0).unwrap_or(0) as usize);
        code.and_then(|c| c.bytes(1)) == Some(b"edgetpu-custom-op")
    };
    Some((ops.len(), ops.iter().filter(custom).count()))
}

impl Graph {
    /// The whole graph as a TensorFlow Lite model in 8 bits, ready for Google's
    /// `edgetpu_compiler`. The graph must have been through [`Graph::calibrate`]. Four-dimensional
    /// inputs and outputs are NHWC in the file, unlike in the graph, and keep their names.
    pub fn to_tflite(&self) -> Result<Vec<u8>> {
        calibrated(self)?;
        if let Some(n) = self.nodes.iter().find(|n| !supports(self, n)) {
            return Err(bad(
                n,
                "not supported by the Edge TPU, or not with these shapes",
            ));
        }
        let nodes: Vec<usize> = (0..self.nodes.len()).collect();
        Ok(build(self, &nodes, &self.inputs, &self.outputs)?.bytes)
    }
}
