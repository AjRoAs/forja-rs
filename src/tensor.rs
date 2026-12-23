use crate::backend::{Binary, Buf, Conv, Download, Fold, MatMul, Reduce, Unary, View, Windows};
use crate::{DType, Device, Rng, quant};

// Operations by topic, in files of their own.
#[path = "tensor/conv.rs"]
mod conv;
#[path = "tensor/custom.rs"]
pub mod custom;
#[path = "tensor/einsum.rs"]
mod einsum;
#[path = "tensor/index.rs"]
mod index;
#[path = "tensor/math.rs"]
mod math;
#[path = "tensor/norm.rs"]
mod norm;
#[path = "tensor/quantize.rs"]
mod quantize;
#[path = "tensor/resize.rs"]
mod resize;
#[path = "tensor/sample.rs"]
mod sample;
#[path = "tensor/signal.rs"]
mod signal;
#[path = "tensor/train.rs"]
mod train;
#[path = "tensor/types.rs"]
mod types;

pub use conv::{ConvOptions, PoolOptions};
pub use index::{ScatterReduce, Unique};
pub use resize::{Coordinates, Interpolation, Nearest, Resize};
pub use sample::{GridMode, GridPadding, RoiAlign};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// `(inputs, output, output gradient) -> input gradients`.
type BackwardFn = dyn Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync;

struct Node {
    id: u64,
    shape: Vec<usize>,
    dtype: DType,
    buf: Buf,
    device: Device,
    requires_grad: bool,
    parents: Vec<Tensor>,
    backward: Option<Box<BackwardFn>>,
}

impl Drop for Node {
    /// Frees long graphs with a loop: the default recursive drop overflows the stack.
    fn drop(&mut self) {
        let mut stack = std::mem::take(&mut self.parents);
        while let Some(t) = stack.pop() {
            if let Some(mut node) = Arc::into_inner(t.0) {
                stack.append(&mut node.parents);
            }
        }
    }
}

/// An immutable, dense, row-major tensor. Cloning shares the data.
///
/// Mixed types follow PyTorch: a float type wins over an integer one, and `F16` with `BF16` gives
/// `F32`. Unlike there, arithmetic on `U8` and `Bool` returns `I32`, so it does not overflow, and
/// quantized tensors count as `F32`.
#[derive(Clone)]
pub struct Tensor(Arc<Node>);

/// Gradients by leaf tensor, as returned by [`Tensor::backward`].
#[derive(Default)]
pub struct Grads(HashMap<u64, Tensor>);

impl Grads {
    pub fn get(&self, t: &Tensor) -> Option<&Tensor> {
        self.0.get(&t.0.id)
    }
}

thread_local!(static NO_GRAD: Cell<bool> = const { Cell::new(false) });

/// Runs `f` without recording a graph.
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NO_GRAD.set(self.0);
        }
    }
    let _restore = Restore(NO_GRAD.replace(true));
    f()
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let at = |s: &[usize], d: usize| {
        if d + s.len() < rank {
            1
        } else {
            s[d + s.len() - rank]
        }
    };
    (0..rank)
        .map(|d| match (at(a, d), at(b, d)) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => panic!("shapes {a:?} and {b:?} do not broadcast"),
        })
        .collect()
}

/// Strides that read a tensor of shape `from` as if it had shape `to`.
fn broadcast_strides(from: &[usize], to: &[usize]) -> Vec<usize> {
    let lead = to.len() - from.len();
    let st = strides(from);
    (0..to.len())
        .map(|d| {
            if d < lead || from[d - lead] == 1 {
                0
            } else {
                st[d - lead]
            }
        })
        .collect()
}

impl Tensor {
    fn leaf(device: &Device, buf: Buf, shape: Vec<usize>, requires_grad: bool) -> Tensor {
        Tensor::typed_leaf(device, buf, shape, DType::F32, requires_grad)
    }

    fn typed_leaf(
        device: &Device,
        buf: Buf,
        shape: Vec<usize>,
        dtype: DType,
        requires_grad: bool,
    ) -> Tensor {
        Tensor(Arc::new(Node {
            id: next_id(),
            shape,
            dtype,
            buf,
            device: device.clone(),
            requires_grad,
            parents: Vec::new(),
            backward: None,
        }))
    }

    /// The result of an operation, in `F32`.
    fn op(
        buf: Buf,
        shape: Vec<usize>,
        parents: &[&Tensor],
        backward: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        Tensor::typed_op(buf, shape, DType::F32, parents, backward)
    }

    fn typed_op(
        buf: Buf,
        shape: Vec<usize>,
        dtype: DType,
        parents: &[&Tensor],
        backward: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        let device = parents[0].device();
        if NO_GRAD.get() || !dtype.is_float() || parents.iter().all(|p| !p.0.requires_grad) {
            return Tensor::typed_leaf(device, buf, shape, dtype, false);
        }
        Tensor(Arc::new(Node {
            id: next_id(),
            shape,
            dtype,
            buf,
            device: device.clone(),
            requires_grad: true,
            parents: parents.iter().map(|&p| p.clone()).collect(),
            backward: Some(Box::new(backward)),
        }))
    }

    // ---- creation ----

    pub fn from_vec(data: Vec<f32>, shape: &[usize], device: &Device) -> Tensor {
        assert_eq!(
            data.len(),
            numel(shape),
            "{} values do not fill shape {shape:?}",
            data.len()
        );
        let buf = device.0.upload(bytemuck::cast_vec(data));
        Tensor::leaf(device, buf, shape.to_vec(), false)
    }
    /// An `I32` tensor.
    pub fn from_i32(data: Vec<i32>, shape: &[usize], device: &Device) -> Tensor {
        assert_eq!(
            data.len(),
            numel(shape),
            "{} values do not fill shape {shape:?}",
            data.len()
        );
        let buf = device.0.upload(bytemuck::cast_vec(data));
        Tensor::typed_leaf(device, buf, shape.to_vec(), DType::I32, false)
    }
    /// A tensor of any type from its stored bytes, little-endian. Those of the quantized types are
    /// the ones of GGUF files; their blocks run along the last axis. Types of fewer than 8 bits
    /// pack the first element in the lowest bits, as ONNX does. `U32`, `I64` and `U64` values
    /// beyond `I32` saturate in operations, with a warning on stderr the first time.
    pub fn from_bytes(bytes: &[u8], shape: &[usize], dtype: DType, device: &Device) -> Tensor {
        check_blocks(shape, dtype);
        types::check_lane(bytes, dtype);
        assert_eq!(
            bytes.len(),
            dtype.bytes(numel(shape)),
            "{} bytes do not fill shape {shape:?} of {dtype:?}",
            bytes.len()
        );
        let mut words = vec![0u32; bytes.len().div_ceil(4)];
        bytemuck::cast_slice_mut(&mut words)[..bytes.len()].copy_from_slice(bytes);
        if dtype == DType::Bool {
            // Any byte but 0 is true. Operations rely on it being 1.
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
            bytes.iter_mut().for_each(|b| *b = (*b != 0) as u8);
        }
        let buf = device.0.upload(words);
        Tensor::typed_leaf(device, buf, shape.to_vec(), dtype, false)
    }
    pub fn full(value: f32, shape: &[usize], device: &Device) -> Tensor {
        Tensor::from_vec(vec![value; numel(shape)], shape, device)
    }
    pub fn zeros(shape: &[usize], device: &Device) -> Tensor {
        Tensor::full(0.0, shape, device)
    }
    pub fn ones(shape: &[usize], device: &Device) -> Tensor {
        Tensor::full(1.0, shape, device)
    }
    pub fn randn(shape: &[usize], rng: &mut Rng, device: &Device) -> Tensor {
        Tensor::from_vec(
            (0..numel(shape)).map(|_| rng.normal()).collect(),
            shape,
            device,
        )
    }
    /// Uniform in [lo, hi).
    pub fn uniform(shape: &[usize], lo: f32, hi: f32, rng: &mut Rng, device: &Device) -> Tensor {
        Tensor::from_vec(
            (0..numel(shape))
                .map(|_| lo + (hi - lo) * rng.uniform())
                .collect(),
            shape,
            device,
        )
    }

    // ---- access ----

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn rank(&self) -> usize {
        self.0.shape.len()
    }
    pub fn len(&self) -> usize {
        numel(&self.0.shape)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn device(&self) -> &Device {
        &self.0.device
    }
    pub fn dtype(&self) -> DType {
        self.0.dtype
    }
    fn words(&self) -> Vec<u32> {
        let words = self.dtype().words(self.len());
        self.device().0.download(&self.0.buf, words)
    }
    fn words_async(&self) -> Download {
        let words = self.dtype().words(self.len());
        self.device().0.download_async(&self.0.buf, words)
    }
    /// [`Tensor::to_vec`] for browsers, where a program cannot wait for the GPU. The call submits
    /// the pending work, before the future is awaited. The same code also runs elsewhere, but there
    /// the call blocks and returns a finished future.
    pub fn to_vec_async(&self) -> impl Future<Output = Vec<f32>> + Send + use<> {
        let words = self.detach().to_dtype(DType::F32).words_async();
        async { bytemuck::cast_vec(words.await) }
    }
    /// [`Tensor::to_vec_i32`] for browsers, as [`Tensor::to_vec_async`].
    pub fn to_vec_i32_async(&self) -> impl Future<Output = Vec<i32>> + Send + use<> {
        let words = self.detach().to_dtype(DType::I32).words_async();
        async { bytemuck::cast_vec(words.await) }
    }
    /// [`Tensor::item`] for browsers, as [`Tensor::to_vec_async`].
    pub fn item_async(&self) -> impl Future<Output = f32> + Send + use<> {
        assert_eq!(self.len(), 1, "item_async() on shape {:?}", self.shape());
        let values = self.to_vec_async();
        async { values.await[0] }
    }
    /// [`Tensor::argmax`] for browsers, as [`Tensor::to_vec_async`].
    pub fn argmax_async(&self) -> impl Future<Output = Vec<usize>> + Send + use<> {
        let n = *self.shape().last().expect("argmax of a scalar");
        let values = self.to_vec_async();
        async move { argmax_rows(&values.await, n) }
    }
    /// [`Tensor::to_device`] for browsers, as [`Tensor::to_vec_async`]. Moves a tensor to the CPU
    /// for what only runs there: `to_bytes`, quantizing, and operations that read values.
    pub fn to_device_async(&self, device: &Device) -> impl Future<Output = Tensor> + Send + use<> {
        let words = (self.device() != device).then(|| self.words_async());
        let (from, device) = (self.detach(), device.clone());
        async move {
            let Some(words) = words else { return from };
            let buf = device.0.upload(words.await);
            Tensor::typed_leaf(&device, buf, from.0.shape.clone(), from.dtype(), false)
        }
    }

    /// The values as `f32`, whatever the type. `I32` beyond 2^24 loses its last digits.
    pub fn to_vec(&self) -> Vec<f32> {
        bytemuck::cast_vec(self.detach().to_dtype(DType::F32).words())
    }
    /// The values as `i32`. Floats are truncated.
    pub fn to_vec_i32(&self) -> Vec<i32> {
        bytemuck::cast_vec(self.detach().to_dtype(DType::I32).words())
    }
    /// The stored bytes, as [`Tensor::from_bytes`] takes them.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes: Vec<u8> = bytemuck::cast_slice(&self.words()).to_vec();
        bytes.truncate(self.dtype().bytes(self.len()));
        bytes
    }
    /// The values without a copy, for an `F32` tensor in host memory: on the CPU and the NPUs.
    pub fn as_slice(&self) -> Option<&[f32]> {
        let words = self.device().0.host(&self.0.buf)?;
        (self.dtype() == DType::F32).then(|| &bytemuck::cast_slice(words)[..self.len()])
    }
    pub fn item(&self) -> f32 {
        assert_eq!(self.len(), 1, "item() on shape {:?}", self.shape());
        self.to_vec()[0]
    }
    /// Copies to another device. The result is detached.
    pub fn to_device(&self, device: &Device) -> Tensor {
        if self.device() == device {
            self.detach()
        } else {
            let buf = device.0.upload(self.words());
            Tensor::typed_leaf(device, buf, self.0.shape.clone(), self.dtype(), false)
        }
    }

    // ---- types ----

    /// Converts to another type. Gradients flow between float types and come back in the original
    /// one. Floats are truncated to integers, and anything but 0 is a true `Bool`. Integers wrap
    /// around in narrower ones, except that a float out of the range of a 4- or 2-bit integer
    /// gives 0, as in `ml_dtypes`. The 8- and 4-bit floats round to nearest even, and
    /// [`Tensor::to_dtype_saturated`] clamps what does not fit.
    ///
    /// Quantizing runs on the host, and needs a last axis made of whole blocks. `IQ1_S`, `IQ2_XXS`
    /// and `IQ2_XS` also need an importance matrix: see [`Tensor::quantize`].
    pub fn to_dtype(&self, dtype: DType) -> Tensor {
        let from = self.dtype();
        if from == dtype {
            return self.clone();
        }
        let shape = self.0.shape.clone();
        if dtype.is_quantized() {
            return self.quantize(dtype, None);
        }
        let cast = |buf: &Buf, from, to| self.device().0.cast(buf, from, to, self.len());
        let mut buf = self.0.buf.clone();
        let mut lane = from.lane();
        if lane != from {
            buf = cast(&buf, from, lane);
        }
        if dtype == DType::Bool && lane == DType::F32 {
            // Truncating would lose fractions: compare with 0 instead.
            let x = Tensor::leaf(self.device(), buf, shape, false);
            return x.ne(&Tensor::zeros(&[], self.device()));
        }
        if lane == DType::F32 && dtype.bits().is_some_and(|b| b < 8) && dtype.lane() == DType::I32 {
            return Tensor::leaf(self.device(), buf, shape, false).float_to_nibbles(dtype);
        }
        if lane != dtype.lane() {
            buf = cast(&buf, lane, dtype.lane());
            lane = dtype.lane();
        }
        if lane != dtype {
            buf = cast(&buf, lane, dtype);
        }
        Tensor::typed_op(buf, shape, dtype, &[self], |x, _, g| {
            vec![Some(g.to_dtype(x[0].dtype()))]
        })
    }

    /// Converts to a quantized type, with the same bytes as ggml.
    ///
    /// `importance` says how much an error in each element of the last axis matters. For the weight
    /// of a linear layer it is the mean of the squares of its inputs over some typical data, what
    /// llama.cpp calls an importance matrix (imatrix). The grid formats (`IQ1_*`, `IQ2_*`, `IQ3_*`)
    /// use it, and `IQ1_S`, `IQ2_XXS` and `IQ2_XS` panic without one: with so few bits the result
    /// would be useless. Other formats do not take one.
    pub fn quantize(&self, dtype: DType, importance: Option<&[f32]>) -> Tensor {
        assert!(dtype.is_quantized(), "{dtype:?} is not a quantized type");
        let shape = self.shape();
        check_blocks(shape, dtype);
        if let Some(q) = importance {
            let width = shape.last().copied().unwrap_or(1);
            assert_eq!(
                q.len(),
                width,
                "the importance matrix needs a value per element of the last axis of {shape:?}"
            );
            assert!(
                q.iter().all(|v| v.is_finite() && *v >= 0.0),
                "importances are finite and not negative"
            );
        }
        let bytes = quant::quantize(dtype, &self.to_vec(), importance);
        Tensor::from_bytes(&bytes, shape, dtype, self.device())
    }

    /// Runs `f` on this tensor in `F32` and rounds the result back to the original float type.
    fn as_float(&self, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let y = f(&self.to_dtype(DType::F32));
        if self.dtype().is_float() {
            y.to_dtype(self.dtype())
        } else {
            y
        }
    }
    /// The same for operations that only move values: they also work on `I32`, and return the
    /// original type unless it is quantized.
    fn as_words(&self, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let y = f(&self.to_dtype(self.dtype().lane()));
        if self.dtype().is_quantized() {
            y
        } else {
            y.to_dtype(self.dtype())
        }
    }
    /// Whether the type is one that operations compute in.
    fn is_wide(&self) -> bool {
        self.dtype().lane() == self.dtype()
    }

    // ---- autograd ----

    /// Same data without history.
    pub fn detach(&self) -> Tensor {
        Tensor::typed_leaf(
            self.device(),
            self.0.buf.clone(),
            self.0.shape.clone(),
            self.dtype(),
            false,
        )
    }
    /// Same data as a leaf that [`Tensor::backward`] differentiates with respect to.
    pub fn requires_grad(&self) -> Tensor {
        assert!(
            self.dtype().is_float(),
            "{:?} has no gradients",
            self.dtype()
        );
        Tensor::typed_leaf(
            self.device(),
            self.0.buf.clone(),
            self.0.shape.clone(),
            self.dtype(),
            true,
        )
    }

    /// Gradients of this scalar with respect to every leaf that requires them.
    pub fn backward(&self) -> Grads {
        assert_eq!(
            self.len(),
            1,
            "backward() needs a scalar, got shape {:?}",
            self.shape()
        );
        self.backward_with(&Tensor::ones(self.shape(), self.device()))
    }

    /// Gradients of every leaf when the gradient of this tensor is `grad`, of the same shape: the
    /// gradients of `(self * grad).sum()`.
    pub fn backward_with(&self, grad: &Tensor) -> Grads {
        assert_eq!(grad.shape(), self.shape(), "backward_with: gradient shape");
        let mut leaves = HashMap::new();
        if !self.0.requires_grad {
            return Grads(leaves);
        }
        no_grad(|| {
            // Ids grow with creation, so the largest pending id has no unvisited consumers.
            let mut pending = BTreeMap::new();
            pending.insert(
                self.0.id,
                (self.clone(), grad.detach().to_dtype(self.dtype())),
            );
            while let Some((id, (t, grad))) = pending.pop_last() {
                let Some(backward) = &t.0.backward else {
                    leaves.insert(id, grad);
                    continue;
                };
                for (parent, g) in t.0.parents.iter().zip(backward(&t.0.parents, &t, &grad)) {
                    let Some(g) = g.filter(|_| parent.0.requires_grad) else {
                        continue;
                    };
                    debug_assert_eq!((g.shape(), g.dtype()), (parent.shape(), parent.dtype()));
                    let sum = match pending.remove(&parent.0.id) {
                        Some((_, old)) => &old + &g,
                        None => g,
                    };
                    pending.insert(parent.0.id, (parent.clone(), sum));
                }
            }
        });
        Grads(leaves)
    }

    // ---- elementwise ----

    fn unary(
        &self,
        op: Unary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.unary(op, grad));
        }
        let buf = self.device().0.unary(op, &self.0.buf, self.len());
        Tensor::op(buf, self.0.shape.clone(), &[self], move |x, y, g| {
            vec![Some(grad(&x[0], y, g))]
        })
    }
    pub fn neg(&self) -> Tensor {
        if self.dtype().lane() == DType::I32 {
            return &Tensor::from_i32(vec![0], &[], self.device()) - self;
        }
        self.unary(Unary::Neg, |_, _, g| g.neg())
    }
    pub fn exp(&self) -> Tensor {
        self.unary(Unary::Exp, |_, y, g| g * y)
    }
    pub fn ln(&self) -> Tensor {
        self.unary(Unary::Ln, |x, _, g| g / x)
    }
    pub fn sqrt(&self) -> Tensor {
        self.unary(Unary::Sqrt, |_, y, g| &(g * 0.5) / y)
    }
    pub fn abs(&self) -> Tensor {
        if self.dtype().lane() == DType::I32 {
            let negative = self.lt(&Tensor::from_i32(vec![0], &[], self.device()));
            return self * &(&(&negative * -2.0) + 1.0);
        }
        self.unary(Unary::Abs, |x, _, g| &(g * &(&x.step() * 2.0)) - g)
    }
    pub fn tanh(&self) -> Tensor {
        self.unary(Unary::Tanh, |_, y, g| g - &(g * &y.square()))
    }
    pub fn sigmoid(&self) -> Tensor {
        self.unary(Unary::Sigmoid, |_, y, g| g * &(y - &y.square()))
    }
    pub fn relu(&self) -> Tensor {
        self.unary(Unary::Relu, |x, _, g| g * &x.step())
    }
    /// GELU, tanh approximation (`approximate="tanh"` in PyTorch).
    pub fn gelu(&self) -> Tensor {
        self.unary(Unary::Gelu, |x, _, g| {
            g * &x.unary(Unary::GeluGrad, |_, _, _| {
                unreachable!("runs under no_grad")
            })
        })
    }
    /// 1 where x > 0, else 0. Not differentiable.
    pub fn step(&self) -> Tensor {
        let x = self.detach();
        x.unary(Unary::Step, |_, _, _| unreachable!("detached input"))
    }
    pub fn square(&self) -> Tensor {
        self * self
    }
    /// x^c for non-negative x.
    pub fn powf(&self, c: f32) -> Tensor {
        self.unary(Unary::PowScalar(c), move |x, _, g| {
            g * &(&x.powf(c - 1.0) * c)
        })
    }
    /// `c` as a tensor of the integer type operations compute in, if both are integers.
    fn integer_scalar(&self, c: f32) -> Option<Tensor> {
        let fits = c.fract() == 0.0 && c.abs() <= (1 << 24) as f32;
        (self.dtype().lane() == DType::I32 && fits)
            .then(|| Tensor::from_i32(vec![c as i32], &[], self.device()))
    }
    fn add_scalar(&self, c: f32) -> Tensor {
        if let Some(c) = self.integer_scalar(c) {
            return self + &c;
        }
        self.unary(Unary::AddScalar(c), |_, _, g| g.clone())
    }
    fn mul_scalar(&self, c: f32) -> Tensor {
        if let Some(c) = self.integer_scalar(c) {
            return self * &c;
        }
        self.unary(Unary::MulScalar(c), move |_, _, g| g * c)
    }

    fn binary(
        &self,
        rhs: &Tensor,
        op: Binary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor, &Tensor) -> [Option<Tensor>; 2] + Send + Sync + 'static,
    ) -> Tensor {
        self.same_device(rhs);
        let dtype = self.dtype().promote(rhs.dtype());
        let lane = if op == Binary::Div {
            DType::F32
        } else {
            dtype.lane()
        };
        if self.dtype() != lane || rhs.dtype() != lane {
            let y = self.to_dtype(lane).binary(&rhs.to_dtype(lane), op, grad);
            return if dtype.is_float() {
                y.to_dtype(dtype)
            } else {
                y
            };
        }
        let shape = broadcast_shape(self.shape(), rhs.shape());
        let (sa, sb) = (
            broadcast_strides(self.shape(), &shape),
            broadcast_strides(rhs.shape(), &shape),
        );
        let buf = self
            .device()
            .0
            .binary(lane, op, &self.0.buf, &rhs.0.buf, &shape, &sa, &sb);
        Tensor::typed_op(buf, shape, lane, &[self, rhs], move |x, y, g| {
            let grads = grad(&x[0], &x[1], y, g);
            grads
                .into_iter()
                .zip(x)
                .map(|(g, x)| g.map(|g| g.sum_to(x.shape())))
                .collect()
        })
    }

    /// 1 where the comparison holds, else 0, in the type it was computed in.
    fn mask(&self, op: Binary, rhs: &Tensor) -> Tensor {
        let lane = self.dtype().promote(rhs.dtype()).lane();
        self.detach()
            .to_dtype(lane)
            .binary(&rhs.detach().to_dtype(lane), op, |_, _, _, _| [None, None])
    }
    fn compare(&self, op: Binary, rhs: &Tensor) -> Tensor {
        self.mask(op, rhs)
            .to_dtype(DType::I32)
            .to_dtype(DType::Bool)
    }
    /// Comparisons return `Bool` and are not differentiable.
    pub fn eq(&self, rhs: &Tensor) -> Tensor {
        self.compare(Binary::Eq, rhs)
    }
    pub fn ne(&self, rhs: &Tensor) -> Tensor {
        // Not a comparison of its own, so that NaN differs from everything.
        let equal = self.mask(Binary::Eq, rhs).to_dtype(DType::I32);
        (&equal * -1.0 + 1.0).to_dtype(DType::Bool)
    }
    pub fn lt(&self, rhs: &Tensor) -> Tensor {
        self.compare(Binary::Lt, rhs)
    }
    pub fn le(&self, rhs: &Tensor) -> Tensor {
        self.compare(Binary::Le, rhs)
    }
    pub fn gt(&self, rhs: &Tensor) -> Tensor {
        rhs.lt(self)
    }
    pub fn ge(&self, rhs: &Tensor) -> Tensor {
        rhs.le(self)
    }

    fn same_device(&self, rhs: &Tensor) {
        assert!(
            self.device() == rhs.device(),
            "tensors are on {:?} and {:?}",
            self.device(),
            rhs.device()
        );
    }

    // ---- shape ----

    fn axis(&self, axis: isize) -> usize {
        let d = if axis < 0 {
            axis + self.rank() as isize
        } else {
            axis
        };
        assert!(
            (0..self.rank() as isize).contains(&d),
            "axis {axis} out of range for shape {:?}",
            self.shape()
        );
        d as usize
    }

    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            self.len(),
            numel(shape),
            "cannot reshape {:?} to {shape:?}",
            self.shape()
        );
        check_blocks(shape, self.dtype());
        let buf = self.0.buf.clone();
        Tensor::typed_op(buf, shape.to_vec(), self.dtype(), &[self], |x, _, g| {
            vec![Some(g.reshape(x[0].shape()))]
        })
    }

    fn gather(
        &self,
        view: View,
        grad: impl Fn(&Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        if !self.is_wide() {
            return self.as_words(|x| x.gather(view, grad));
        }
        let buf = self.device().0.gather(&self.0.buf, &view);
        Tensor::typed_op(buf, view.sizes, self.dtype(), &[self], move |x, _, g| {
            vec![Some(grad(&x[0], g))]
        })
    }

    pub fn permute(&self, axes: &[usize]) -> Tensor {
        let mut inverse = vec![usize::MAX; self.rank()];
        assert_eq!(
            axes.len(),
            self.rank(),
            "permute {axes:?} on shape {:?}",
            self.shape()
        );
        for (i, &a) in axes.iter().enumerate() {
            inverse[a] = i;
        }
        assert!(
            !inverse.contains(&usize::MAX),
            "{axes:?} is not a permutation"
        );
        let st = strides(self.shape());
        let view = View {
            offset: 0,
            sizes: axes.iter().map(|&a| self.shape()[a]).collect(),
            strides: axes.iter().map(|&a| st[a]).collect(),
        };
        self.gather(view, move |_, g| g.permute(&inverse))
    }

    pub fn transpose(&self, a: isize, b: isize) -> Tensor {
        let mut axes: Vec<usize> = (0..self.rank()).collect();
        axes.swap(self.axis(a), self.axis(b));
        self.permute(&axes)
    }

    pub fn expand(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            broadcast_shape(self.shape(), shape),
            shape,
            "cannot expand {:?} to {shape:?}",
            self.shape()
        );
        if self.shape() == shape {
            return self.clone();
        }
        let view = View {
            offset: 0,
            sizes: shape.to_vec(),
            strides: broadcast_strides(self.shape(), shape),
        };
        self.gather(view, |x, g| g.sum_to(x.shape()))
    }

    /// A copy of the strided window whose element `i` is the one at `offset + sum(i[d] *
    /// strides[d])` of this tensor, counted in elements: `torch.as_strided`. Several `permute`,
    /// `narrow` and `expand` in a row are a single window, and so a single pass over memory.
    pub fn as_strided(&self, shape: &[usize], strides: &[usize], offset: usize) -> Tensor {
        assert_eq!(shape.len(), strides.len(), "as_strided to {shape:?} with strides {strides:?}");
        let empty = numel(shape) == 0;
        let last: usize = shape.iter().zip(strides).map(|(&n, &s)| n.saturating_sub(1) * s).sum();
        assert!(
            empty || offset + last < self.len(),
            "as_strided to {shape:?}, strides {strides:?}, offset {offset} leaves {:?}",
            self.shape()
        );
        let view = View {
            offset: if empty { 0 } else { offset },
            sizes: shape.to_vec(),
            strides: strides.to_vec(),
        };
        let window = view.clone();
        self.gather(view, move |x, g| {
            // Windows may overlap, so the gradient adds up by position.
            let mut pos = vec![window.offset as u32];
            for (&n, &s) in window.sizes.iter().zip(&window.strides) {
                pos = pos.iter().flat_map(|&p| (0..n).map(move |i| p + (i * s) as u32)).collect();
            }
            g.reshape(&[g.len(), 1]).select_add_rows(&pos, x.len()).reshape(x.shape())
        })
    }

    /// `len` entries of `axis` starting at `start`.
    pub fn narrow(&self, axis: isize, start: usize, len: usize) -> Tensor {
        let d = self.axis(axis);
        assert!(
            start + len <= self.shape()[d],
            "narrow {start}+{len} on axis {d} of {:?}",
            self.shape()
        );
        let st = strides(self.shape());
        let mut sizes = self.0.shape.clone();
        sizes[d] = len;
        let view = View {
            offset: start * st[d],
            sizes,
            strides: st,
        };
        self.gather(view, move |x, g| {
            let mut pads = vec![(0, 0); x.rank()];
            pads[d] = (start, x.shape()[d] - start - len);
            g.pad(&pads)
        })
    }

    /// Zero padding, `(before, after)` per axis.
    pub fn pad(&self, pads: &[(usize, usize)]) -> Tensor {
        if !self.is_wide() {
            return self.as_words(|x| x.pad(pads));
        }
        assert_eq!(
            pads.len(),
            self.rank(),
            "pad needs one pair per axis of {:?}",
            self.shape()
        );
        let shape: Vec<usize> = self
            .shape()
            .iter()
            .zip(pads)
            .map(|(s, p)| p.0 + s + p.1)
            .collect();
        let st = strides(&shape);
        let offset = pads.iter().zip(&st).map(|(p, s)| p.0 * s).sum();
        let view = View {
            offset,
            sizes: self.0.shape.clone(),
            strides: st,
        };
        let buf = self.device().0.scatter(&self.0.buf, &view, numel(&shape));
        Tensor::typed_op(buf, shape, self.dtype(), &[self], move |_, _, g| {
            let buf = g.device().0.gather(&g.0.buf, &view);
            vec![Some(Tensor::leaf(
                g.device(),
                buf,
                view.sizes.clone(),
                false,
            ))]
        })
    }

    pub fn cat(parts: &[&Tensor], axis: isize) -> Tensor {
        if let &[only] = parts {
            return only.to_dtype(only.dtype().result());
        }
        if parts.len() > 2 {
            // In halves: padding every part to the full size would cost parts x size.
            let (a, b) = parts.split_at(parts.len() / 2);
            return Tensor::cat(&[&Tensor::cat(a, axis), &Tensor::cat(b, axis)], axis);
        }
        let d = parts[0].axis(axis);
        let same = parts.iter().all(|p| p.dtype() == parts[0].dtype());
        let dtype = if same && !parts[0].dtype().is_quantized() {
            parts[0].dtype()
        } else {
            let promote = |t: DType, p: &&Tensor| t.promote(p.dtype());
            parts.iter().fold(parts[0].dtype().result(), promote)
        };
        let total: usize = parts.iter().map(|p| p.shape()[d]).sum();
        if let &[a, b] = parts {
            a.same_device(b);
            let ((outer, na, inner), (outer_b, nb, inner_b)) = (a.split_at_axis(d), b.split_at_axis(d));
            assert_eq!((outer, inner), (outer_b, inner_b), "cat of {:?} and {:?} along axis {d}", a.shape(), b.shape());
            let (x, y) = (a.to_dtype(dtype.lane()), b.to_dtype(dtype.lane()));
            if let Some(buf) = x.device().0.concat(&x.0.buf, &y.0.buf, outer, na * inner, nb * inner) {
                let mut shape = a.0.shape.clone();
                shape[d] = total;
                let axis = d as isize;
                let out = Tensor::typed_op(buf, shape, dtype.lane(), &[&x, &y], move |_, _, g| {
                    vec![Some(g.narrow(axis, 0, na)), Some(g.narrow(axis, na, nb))]
                });
                return out.to_dtype(dtype);
            }
        }
        let mut start = 0;
        let mut out: Option<Tensor> = None;
        for p in parts {
            let mut pads = vec![(0, 0); p.rank()];
            pads[d] = (start, total - start - p.shape()[d]);
            start += p.shape()[d];
            let padded = p.to_dtype(dtype.lane()).pad(&pads);
            out = Some(out.map_or(padded.clone(), |o| &o + &padded));
        }
        out.unwrap().to_dtype(dtype)
    }

    // ---- reductions ----

    fn split_at_axis(&self, d: usize) -> (usize, usize, usize) {
        (
            numel(&self.shape()[..d]),
            self.shape()[d],
            numel(&self.shape()[d + 1..]),
        )
    }

    /// Sum over one axis, kept with size 1.
    pub fn sum_axis(&self, axis: isize) -> Tensor {
        if !self.is_wide() {
            let y = self.to_dtype(self.dtype().lane()).sum_axis(axis);
            return y.to_dtype(self.dtype().result());
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        if n == 0 {
            return Tensor::zeros(&shape, self.device()).to_dtype(self.dtype());
        }
        let buf = self
            .device()
            .0
            .reduce(self.dtype(), Reduce::Sum, &self.0.buf, outer, n, inner);
        Tensor::typed_op(buf, shape, self.dtype(), &[self], |x, _, g| {
            vec![Some(g.expand(x[0].shape()))]
        })
    }
    pub fn mean_axis(&self, axis: isize) -> Tensor {
        // In one go, so that a sum too large for `F16` does not overflow.
        self.as_float(|x| &x.sum_axis(axis) * (1.0 / x.shape()[x.axis(axis)] as f32))
    }
    /// Maximum over one axis, kept with size 1. Ties share the gradient evenly.
    pub fn max_axis(&self, axis: isize) -> Tensor {
        if !self.is_wide() {
            return self.as_words(|x| x.max_axis(axis));
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        assert!(n > 0, "max over an empty axis");
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        let buf = self
            .device()
            .0
            .reduce(self.dtype(), Reduce::Max, &self.0.buf, outer, n, inner);
        Tensor::typed_op(buf, shape, self.dtype(), &[self], move |x, y, g| {
            let mask = x[0].mask(Binary::Eq, y);
            vec![Some(&mask * &(g / &mask.sum_axis(d as isize)))]
        })
    }
    /// Sum of all elements, with shape `[]`.
    pub fn sum(&self) -> Tensor {
        self.reshape(&[self.len()]).sum_axis(0).reshape(&[])
    }
    pub fn mean(&self) -> Tensor {
        self.as_float(|x| &x.sum() * (1.0 / x.len() as f32))
    }
    /// Adjoint of broadcasting: sums down to `shape`.
    fn sum_to(&self, shape: &[usize]) -> Tensor {
        if self.shape() == shape {
            return self.clone();
        }
        let lead = self.rank() - shape.len();
        let mut t = self.clone();
        for d in 0..self.rank() {
            if t.shape()[d] != 1 && (d < lead || shape[d - lead] == 1) {
                t = t.sum_axis(d as isize);
            }
        }
        t.reshape(shape)
    }
    /// Index of the maximum along the last axis. Runs on the host.
    pub fn argmax(&self) -> Vec<usize> {
        let n = *self.shape().last().expect("argmax of a scalar");
        argmax_rows(&self.to_vec(), n)
    }

    // ---- products ----

    /// Matrix product over the last two axes; leading axes broadcast.
    pub fn matmul(&self, rhs: &Tensor) -> Tensor {
        self.same_device(rhs);
        let (ra, rb) = (self.rank(), rhs.rank());
        assert!(
            ra >= 2 && rb >= 2 && self.shape()[ra - 1] == rhs.shape()[rb - 2],
            "matmul shapes {:?} and {:?}",
            self.shape(),
            rhs.shape()
        );
        if rb == 2 && ra > 2 {
            // One shared right-hand matrix: a single large product instead of a batch.
            let k = self.shape()[ra - 1];
            let mut shape = self.0.shape.clone();
            shape[ra - 1] = rhs.shape()[1];
            return self
                .reshape(&[self.len() / k.max(1), k])
                .mm(rhs, false, false)
                .reshape(&shape);
        }
        let batch = broadcast_shape(&self.shape()[..ra - 2], &rhs.shape()[..rb - 2]);
        let full = |t: &Tensor| t.expand(&[&batch[..], &t.shape()[t.rank() - 2..]].concat());
        full(self).mm(&full(rhs), false, false)
    }

    /// `self` times the transpose of the matrix `weight`, whose rows are as long as the last axis of
    /// `self`: what a linear layer computes. Leading axes of `self` are kept.
    ///
    /// The way to multiply by quantized or half-precision weights: they are read as they are stored,
    /// while other products widen them first. The quantized ones multiply in 8-bit integers on the
    /// CPU, as llama.cpp does, which adds a rounding error of about 0.5 %.
    pub fn matmul_t(&self, weight: &Tensor) -> Tensor {
        self.same_device(weight);
        let k = *self.shape().last().unwrap_or(&0);
        assert!(
            self.rank() >= 1 && weight.rank() == 2 && weight.shape()[1] == k,
            "matmul_t shapes {:?} and {:?}",
            self.shape(),
            weight.shape()
        );
        let mut shape = self.0.shape.clone();
        shape[self.rank() - 1] = weight.shape()[0];
        let rows = numel(&self.shape()[..self.rank() - 1]);
        self.reshape(&[rows, k])
            .mm(weight, false, true)
            .reshape(&shape)
    }

    /// [`Backend::matmul_packed`](crate::backend::Backend::matmul_packed) for matrices, `self` in
    /// `F32`.
    fn mm_packed(&self, weight: &Tensor) -> Option<Tensor> {
        let (m, k, n) = (self.shape()[0], self.shape()[1], weight.shape()[0]);
        if m * k * n == 0 {
            return None;
        }
        let backend = &self.device().0;
        let buf = backend.matmul_packed(&self.0.buf, &weight.0.buf, weight.dtype(), [m, k, n])?;
        Some(Tensor::op(buf, vec![m, n], &[self, weight], |x, _, g| {
            let (a, w) = (&x[0], &x[1]);
            let ga = a.0.requires_grad.then(|| g.mm(w, false, false));
            let gw =
                w.0.requires_grad
                    .then(|| g.mm(a, true, false).to_dtype(w.dtype()));
            vec![ga, gw]
        }))
    }

    /// `op(self) op(rhs)` with equal batch axes, where `op` optionally transposes the last two.
    fn mm(&self, rhs: &Tensor, ta: bool, tb: bool) -> Tensor {
        if self.dtype() != DType::F32 || rhs.dtype() != DType::F32 {
            let dtype = self.dtype().promote(rhs.dtype());
            let dtype = if dtype.is_float() { dtype } else { DType::F32 };
            let a = self.to_dtype(DType::F32);
            let packed = rhs.dtype().has_packed_product();
            let fused = (packed && self.rank() == 2 && !ta && tb).then(|| a.mm_packed(rhs));
            let y = fused
                .flatten()
                .unwrap_or_else(|| a.mm(&rhs.to_dtype(DType::F32), ta, tb));
            return y.to_dtype(dtype);
        }
        let r = self.rank();
        let (mut m, mut k) = (self.shape()[r - 2], self.shape()[r - 1]);
        if ta {
            (m, k) = (k, m);
        }
        let n = rhs.shape()[if tb { r - 2 } else { r - 1 }];
        let batch = &self.shape()[..r - 2];
        let shape = [batch, &[m, n]].concat();
        let d = MatMul {
            batch: numel(batch),
            m,
            k,
            n,
            ta,
            tb,
        };
        let buf = self.device().0.matmul(&self.0.buf, &rhs.0.buf, d);
        Tensor::op(buf, shape, &[self, rhs], move |x, _, g| {
            let (a, b) = (&x[0], &x[1]);
            let ga = a.0.requires_grad.then(|| {
                if ta {
                    b.mm(g, tb, true)
                } else {
                    g.mm(b, false, !tb)
                }
            });
            let gb = b.0.requires_grad.then(|| {
                if tb {
                    g.mm(a, true, ta)
                } else {
                    a.mm(g, !ta, false)
                }
            });
            vec![ga, gb]
        })
    }

    /// Rows `idx` of a `[rows, width]` matrix.
    pub fn select(&self, idx: &[u32]) -> Tensor {
        assert_eq!(
            self.rank(),
            2,
            "select needs a matrix, got {:?}",
            self.shape()
        );
        let (rows, width) = (self.shape()[0], self.shape()[1]);
        assert!(
            idx.iter().all(|&i| (i as usize) < rows),
            "row index out of range for {:?}",
            self.shape()
        );
        // Rows made of whole words are copied as they are stored, so that looking up a few does not
        // widen the whole table.
        let dtype = self.dtype();
        let whole = match dtype.bits() {
            Some(bits) => (width * bits).is_multiple_of(32),
            None => dtype.bytes(width).is_multiple_of(4),
        };
        if !whole {
            return self.as_words(|x| x.select(idx));
        }
        let buf = self.device().0.select(&self.0.buf, idx, dtype.words(width));
        let idx = idx.to_vec();
        let y = Tensor::typed_op(
            buf,
            vec![idx.len(), width],
            dtype,
            &[self],
            move |_, _, g| {
                let wide = g.to_dtype(DType::F32);
                let buf = g.device().0.select_add(&wide.0.buf, &idx, rows, width);
                let g = Tensor::leaf(g.device(), buf, vec![rows, width], false);
                vec![Some(g.to_dtype(dtype))]
            },
        );
        if dtype.is_quantized() {
            y.to_dtype(DType::F32)
        } else {
            y
        }
    }

    /// Sliding windows of `[n, c, h, w]` as `[n, lh, lw, c, kh, kw]`.
    fn windows(&self, kh: usize, kw: usize, stride: usize) -> Tensor {
        assert_eq!(self.rank(), 4, "expected [n, c, h, w], got {:?}", self.shape());
        self.windows_nd(&[kh, kw], &[stride, stride], &[1, 1])
    }

    /// 2-D cross-correlation of `[n, c, h, w]` with a `[out, c, kh, kw]` kernel.
    pub fn conv2d(&self, weight: &Tensor, stride: usize, padding: usize) -> Tensor {
        self.same_device(weight);
        if self.dtype() != DType::F32 || weight.dtype() != DType::F32 {
            let dtype = self.dtype().promote(weight.dtype());
            let dtype = if dtype.is_float() { dtype } else { DType::F32 };
            let weight = weight.to_dtype(DType::F32);
            let y = self.to_dtype(DType::F32).conv2d(&weight, stride, padding);
            return y.to_dtype(dtype);
        }
        let &[out, c, kh, kw] = weight.shape() else {
            panic!("expected a 4-D kernel, got {:?}", weight.shape())
        };
        assert!(
            self.rank() == 4 && self.shape()[1] == c,
            "conv2d of {:?} with {:?}",
            self.shape(),
            weight.shape()
        );
        let (n, h, w) = (self.shape()[0], self.shape()[2], self.shape()[3]);
        assert!(
            stride > 0 && kh <= h + 2 * padding && kw <= w + 2 * padding,
            "{kh}x{kw} kernel, stride {stride}, padding {padding}, on {:?}",
            self.shape()
        );
        let conv = Conv {
            n,
            c,
            h,
            w,
            out,
            kh,
            kw,
            stride,
            padding,
        };
        let (lh, lw, k) = (conv.lh(), conv.lw(), c * kh * kw);
        // `[n * lh * lw, k]`: one row per output position.
        let windows = move |x: &Tensor| {
            let p = (padding, padding);
            let x = if padding > 0 {
                x.pad(&[(0, 0), (0, 0), p, p])
            } else {
                x.clone()
            };
            x.windows(kh, kw, stride).reshape(&[n * lh * lw, k])
        };
        let Some(buf) = self.device().0.conv2d(&self.0.buf, &weight.0.buf, conv) else {
            return windows(self)
                .mm(&weight.reshape(&[out, k]), false, true)
                .reshape(&[n, lh, lw, out])
                .permute(&[0, 3, 1, 2]);
        };
        Tensor::op(
            buf,
            vec![n, out, lh, lw],
            &[self, weight],
            move |x, _, g| {
                let (dev, gb) = (&g.device().0, &g.0.buf);
                let leaf =
                    |b: Buf, t: &Tensor| Tensor::leaf(g.device(), b, t.shape().to_vec(), false);
                // `[n * lh * lw, out]`, for the gradients that the backend does not fuse.
                let rows = || g.permute(&[0, 2, 3, 1]).reshape(&[n * lh * lw, out]);
                let gx = x[0].0.requires_grad.then(|| {
                    if let Some(b) = dev.conv2d_input_grad(gb, &x[1].0.buf, conv) {
                        return leaf(b, &x[0]);
                    }
                    let cols = rows().mm(&x[1].reshape(&[out, k]), false, false);
                    let (ph, pw) = (h + 2 * padding, w + 2 * padding);
                    let fold = Fold {
                        n,
                        c,
                        size: [1, ph, pw],
                        kernel: [1, kh, kw],
                        stride: [1, stride, stride],
                        dilation: [1, 1, 1],
                    };
                    let buf = g.device().0.fold(&cols.0.buf, fold);
                    let gx = Tensor::leaf(g.device(), buf, vec![n, c, ph, pw], false);
                    if padding > 0 {
                        gx.narrow(2, padding, h).narrow(3, padding, w)
                    } else {
                        gx
                    }
                });
                let gw = x[1].0.requires_grad.then(|| {
                    match dev.conv2d_weight_grad(gb, &x[0].0.buf, conv) {
                        Some(b) => leaf(b, &x[1]),
                        None => rows()
                            .mm(&windows(&x[0]), true, false)
                            .reshape(x[1].shape()),
                    }
                });
                vec![gx, gw]
            },
        )
    }

    /// Max pooling with square windows. Elements tied for the maximum share the gradient evenly.
    pub fn max_pool2d(&self, size: usize, stride: usize) -> Tensor {
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.max_pool2d(size, stride));
        }
        let &[n, c, h, w] = self.shape() else {
            panic!("expected [n, c, h, w], got {:?}", self.shape())
        };
        assert!(
            stride > 0 && size <= h && size <= w,
            "{size}x{size} window, stride {stride}, on {:?}",
            self.shape()
        );
        // Every channel as an image of its own.
        let planes = Windows {
            n: n * c,
            c: 1,
            h,
            w,
            kh: size,
            kw: size,
            stride,
        };
        let (lh, lw) = (planes.lh(), planes.lw());
        if let Some(buf) = self.device().0.max_pool2d(&self.0.buf, planes) {
            return Tensor::op(buf, vec![n, c, lh, lw], &[self], move |x, y, g| {
                let gx = g
                    .device()
                    .0
                    .max_pool2d_grad(&x[0].0.buf, &y.0.buf, &g.0.buf, planes)
                    .expect("a backend that pools must also return the gradient");
                vec![Some(Tensor::leaf(
                    g.device(),
                    gx,
                    x[0].shape().to_vec(),
                    false,
                ))]
            });
        }
        let win = self.reshape(&[n * c, 1, h, w]).windows(size, size, stride);
        let (lh, lw) = (win.shape()[1], win.shape()[2]);
        win.reshape(&[n, c, lh, lw, size * size])
            .max_axis(-1)
            .reshape(&[n, c, lh, lw])
    }

    // ---- losses ----

    pub fn log_softmax(&self, axis: isize) -> Tensor {
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.log_softmax(axis));
        }
        self.fused_softmax(axis, true)
            .unwrap_or_else(|| self - &self.logsumexp_axis(axis))
    }
    pub fn softmax(&self, axis: isize) -> Tensor {
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.softmax(axis));
        }
        self.fused_softmax(axis, false).unwrap_or_else(|| {
            let e = (self - &self.detach().max_axis(axis)).exp();
            &e / &e.sum_axis(axis)
        })
    }
    /// Softmax in one backend call, where the backend has one.
    fn fused_softmax(&self, axis: isize, log: bool) -> Option<Tensor> {
        let axis = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(axis);
        let buf = self.device().0.softmax(&self.0.buf, outer, n, inner, log)?;
        let axis = axis as isize;
        let shape = self.0.shape.clone();
        Some(Tensor::op(buf, shape, &[self], move |_, y, g| {
            vec![Some(if log {
                g - &(&y.exp() * &g.sum_axis(axis))
            } else {
                let gy = g * y;
                &gy - &(y * &gy.sum_axis(axis))
            })]
        }))
    }
    /// Mean cross-entropy of `[n, classes]` logits against class indices. Losses are in `F32`.
    pub fn cross_entropy(&self, targets: &[u32]) -> Tensor {
        let &[n, classes] = self.shape() else {
            panic!("expected [n, classes], got {:?}", self.shape())
        };
        assert_eq!(n, targets.len(), "one target per row");
        let mut hot = vec![0.0; n * classes];
        for (row, &t) in hot.chunks_mut(classes).zip(targets) {
            row[t as usize] = -1.0 / n as f32;
        }
        (&self.to_dtype(DType::F32).log_softmax(1)
            * &Tensor::from_vec(hot, &[n, classes], self.device()))
            .sum()
    }
    pub fn mse(&self, target: &Tensor) -> Tensor {
        assert_eq!(self.shape(), target.shape(), "mse needs equal shapes");
        (&self.to_dtype(DType::F32) - &target.to_dtype(DType::F32))
            .square()
            .mean()
    }
}

fn argmax_rows(values: &[f32], n: usize) -> Vec<usize> {
    let best = |r: &[f32]| (0..n).fold(0, |best, i| if r[i] > r[best] { i } else { best });
    values.chunks(n).map(best).collect()
}

/// Blocks run along the last axis, so it has to hold whole ones.
fn check_blocks(shape: &[usize], dtype: DType) {
    if !dtype.is_quantized() {
        return;
    }
    let (block, _) = dtype.block();
    assert!(
        shape.last().unwrap_or(&1).is_multiple_of(block),
        "the last axis of {shape:?} does not hold whole blocks of {dtype:?}, of {block} elements"
    );
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (shape, dtype) = (self.shape(), self.dtype());
        write!(f, "Tensor{shape:?} {dtype:?} on {:?}", self.device())
    }
}

macro_rules! operator {
    ($trait:ident, $method:ident, $op:expr, $grad:expr, $scalar:expr) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                self.binary(rhs, $op, $grad)
            }
        }
        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                std::ops::$trait::$method(&self, &rhs)
            }
        }
        impl std::ops::$trait<f32> for &Tensor {
            type Output = Tensor;
            fn $method(self, c: f32) -> Tensor {
                let scalar: fn(&Tensor, f32) -> Tensor = $scalar;
                scalar(self, c)
            }
        }
        impl std::ops::$trait<f32> for Tensor {
            type Output = Tensor;
            fn $method(self, c: f32) -> Tensor {
                std::ops::$trait::$method(&self, c)
            }
        }
    };
}

operator!(
    Add,
    add,
    Binary::Add,
    |_, _, _, g| [Some(g.clone()), Some(g.clone())],
    |a, c| a.add_scalar(c)
);
operator!(
    Sub,
    sub,
    Binary::Sub,
    |_, _, _, g| [Some(g.clone()), Some(g.neg())],
    |a, c| a.add_scalar(-c)
);
operator!(
    Mul,
    mul,
    Binary::Mul,
    |a, b, _, g| [
        a.0.requires_grad.then(|| g * b),
        b.0.requires_grad.then(|| g * a)
    ],
    |a, c| a.mul_scalar(c)
);
operator!(
    Div,
    div,
    Binary::Div,
    |a, b, y, g| [
        a.0.requires_grad.then(|| g / b),
        b.0.requires_grad.then(|| (g * y).neg() / b.clone())
    ],
    |a, c| a.mul_scalar(1.0 / c)
);
