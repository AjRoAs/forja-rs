//! ONNX operators on [`Tensor`]s, on any device, composed from forja's operations.
//!
//! Each submodule has a `run` that answers the operators it knows and returns `None` for the
//! others. Floats compute in `F32`; the smaller types only store values.

mod attention;
mod host;
mod image;
mod index;
mod math;
mod ml;
mod nn;
mod product;
mod quantized;
mod random;
mod recurrent;
mod shape;
mod signal;
mod training;
mod window;

pub(crate) use nn::batch_norm_affine;
pub(crate) use random::is_random;
pub(crate) use shape::cut;
#[cfg(feature = "npu")]
pub(crate) use window::slice_ranges;
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
pub(crate) use window::pool_windows;
pub(crate) use window::{per_axis, window_pads};

use super::onnx::dtype_of;
use super::*;
use std::ops::Deref;

/// A tensor while running and, for integers, their exact values on the host if they are known:
/// operators that take shapes and indices read them without waiting for the device.
#[derive(Clone)]
pub(crate) struct Val {
    pub t: Tensor,
    pub ints: Option<Arc<Vec<i64>>>,
}

impl Val {
    pub fn new(t: Tensor) -> Val {
        Val { t, ints: None }
    }
    pub fn ints(&self) -> Vec<i64> {
        match &self.ints {
            Some(v) => v.to_vec(),
            None => self.t.to_vec_i32().into_iter().map(i64::from).collect(),
        }
    }
    /// Integers in the type that holds `dtype` while computing.
    pub fn from_ints(v: Vec<i64>, shape: &[usize], dtype: DType, dev: &Device) -> Val {
        let t = v
            .iter()
            .map(|&x| x.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
        Val {
            t: Tensor::from_i32(t.collect(), shape, dev).to_dtype(working(dtype)),
            ints: Some(Arc::new(v)),
        }
    }
    /// The only element.
    fn int(&self) -> Result<i64> {
        match self.ints()[..] {
            [v] => Ok(v),
            _ => Err(Error::Format(format!(
                "one integer expected, got shape {:?}",
                self.t.shape()
            ))),
        }
    }
    fn float(&self) -> Result<f32> {
        match self.t.to_vec()[..] {
            [v] => Ok(v),
            _ => Err(Error::Format(format!(
                "one value expected, got shape {:?}",
                self.t.shape()
            ))),
        }
    }
}

/// The type a value of type `dtype` has while running: floats of 16 bits or more are `F32`,
/// integers of more than 16 bits are `I32`, and the smaller types stay as they are.
pub(crate) fn working(dtype: DType) -> DType {
    if dtype.is_float() {
        DType::F32
    } else if dtype.bits() > Some(16) {
        DType::I32
    } else {
        dtype
    }
}

pub(crate) fn upload(c: &Const, dev: &Device) -> Val {
    match &c.data {
        Data::F32(v) => {
            Val::new(Tensor::from_vec(v.clone(), &c.shape, dev).to_dtype(working(c.dtype)))
        }
        Data::I64(v) => Val::from_ints(v.clone(), &c.shape, c.dtype, dev),
    }
}

pub(crate) fn download(v: &Val) -> Const {
    Const {
        dtype: v.t.dtype(),
        shape: v.t.shape().to_vec(),
        data: match Kind::of(v.t.dtype()) {
            Kind::Float => Data::F32(v.t.to_vec()),
            _ => Data::I64(v.ints()),
        },
    }
}

/// One node being run.
pub(crate) struct Call<'a> {
    pub n: &'a Node,
    pub ins: &'a [Option<Val>],
    pub opset: i64,
    pub dev: &'a Device,
}

impl Deref for Call<'_> {
    type Target = Node;
    fn deref(&self) -> &Node {
        self.n
    }
}

/// What a submodule answers: `None` for an operator it does not know.
type Out = Result<Option<Vec<Val>>>;

impl Call<'_> {
    fn opt(&self, i: usize) -> Option<&Val> {
        self.ins.get(i).and_then(Option::as_ref)
    }
    fn arg(&self, i: usize) -> Result<&Val> {
        self.opt(i)
            .ok_or_else(|| self.fail(format!("missing input {i}")))
    }
    fn t(&self, i: usize) -> Result<&Tensor> {
        self.arg(i).map(|v| &v.t)
    }
    fn fail(&self, what: impl std::fmt::Display) -> Error {
        Error::Format(what.to_string())
    }
    /// A list given as attribute `name` or, in newer operator sets, as input `i`.
    fn list(&self, name: &str, i: usize) -> Option<Vec<i64>> {
        self.ints(name).or_else(|| self.opt(i).map(Val::ints))
    }
    /// An attribute with one size per spatial axis, 1 by default.
    fn sizes(&self, name: &str, rank: usize) -> Vec<usize> {
        per_axis(self.n, name, rank)
    }
    /// The type in attribute `name`, as it is while running.
    fn dtype(&self, name: &str, default: DType) -> Result<DType> {
        match self.attrs.get(name) {
            Some(Attr::Int(t)) => dtype_of(*t),
            _ => Ok(default),
        }
    }
    fn full(&self, v: f32, shape: &[usize]) -> Tensor {
        Tensor::full(v, shape, self.dev)
    }
}

fn one(t: Tensor) -> Out {
    Ok(Some(vec![Val::new(t)]))
}

fn many(ts: impl IntoIterator<Item = Tensor>) -> Out {
    Ok(Some(ts.into_iter().map(Val::new).collect()))
}

/// Integers of 64 bits, as indices and shapes are.
fn integers(v: Vec<i64>, shape: &[usize], dev: &Device) -> Out {
    Ok(Some(vec![Val::from_ints(v, shape, DType::I64, dev)]))
}

/// `a`, negative from the end, as an index.
pub(crate) fn axis(a: i64, rank: usize) -> usize {
    if a < 0 {
        (a + rank as i64).max(0) as usize
    } else {
        a as usize
    }
}

fn usizes(v: &[i64]) -> Vec<usize> {
    v.iter().map(|&x| x as usize).collect()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect()
}

/// `v`, one value per channel, against a tensor of rank `rank` with the channels in axis 1.
fn channels(v: &Tensor, rank: usize) -> Tensor {
    let mut shape = vec![1; rank];
    shape[1] = v.len();
    v.reshape(&shape)
}

/// Operators whose first output has the type of their first input, which matters for integers of
/// 16 bits or fewer: forja computes them in `I32`, and the result wraps around in their type.
const KEEP_TYPE: &[&str] = &[
    "Abs",
    "Add",
    "BitShift",
    "BitwiseAnd",
    "BitwiseNot",
    "BitwiseOr",
    "BitwiseXor",
    "CenterCropPad",
    "Clip",
    "Compress",
    "Concat",
    "CumProd",
    "CumSum",
    "DepthToSpace",
    "Div",
    "Einsum",
    "Expand",
    "Flatten",
    "Gather",
    "GatherElements",
    "GatherND",
    "Gemm",
    "MatMul",
    "Max",
    "MaxPool",
    "MaxUnpool",
    "Min",
    "Mod",
    "Mul",
    "Neg",
    "Pad",
    "Pow",
    "ReduceL1",
    "ReduceMax",
    "ReduceMean",
    "ReduceMin",
    "ReduceProd",
    "ReduceSum",
    "ReduceSumSquare",
    "Relu",
    "Reshape",
    "Resize",
    "ReverseSequence",
    "Scatter",
    "ScatterElements",
    "ScatterND",
    "Shrink",
    "Sign",
    "Slice",
    "SpaceToDepth",
    "Split",
    "Squeeze",
    "Sub",
    "Sum",
    "TensorScatter",
    "Tile",
    "TopK",
    "Transpose",
    "Trilu",
    "Unique",
    "Unsqueeze",
    "Upsample",
];

/// `None` when no submodule knows the operator.
pub(crate) fn run(c: &Call) -> Result<Option<Vec<Val>>> {
    let modules = [
        host::run,
        math::run,
        shape::run,
        index::run,
        product::run,
        window::run,
        nn::run,
        attention::run,
        recurrent::run,
        image::run,
        signal::run,
        quantized::run,
        random::run,
        ml::run,
        training::run,
    ];
    for f in modules {
        let Some(mut out) = f(c)? else { continue };
        if KEEP_TYPE.contains(&c.op.as_str())
            && let (Some(Some(first)), Some(y)) = (c.ins.first(), out.first_mut())
        {
            let ty = first.t.dtype();
            if ty != y.t.dtype() && Kind::of(ty) != Kind::Float {
                y.t = y.t.to_dtype(ty);
            }
        }
        return Ok(Some(out));
    }
    Ok(None)
}

/// Whether some submodule knows the operator, without running it: they look at the name first and
/// at the inputs, here none, second.
pub(crate) fn knows(n: &Node) -> bool {
    let bare = Node {
        inputs: Vec::new(),
        attrs: BTreeMap::new(),
        ..n.clone()
    };
    let dev = Device::cpu();
    let c = Call {
        n: &bare,
        ins: &[],
        opset: 1,
        dev: &dev,
    };
    !matches!(run(&c), Ok(None))
}
