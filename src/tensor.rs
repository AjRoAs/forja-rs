use std::prelude::v1::*;
use crate::backend::{
    Accumulate, Binary, Buf, Conv, Curve, Download, Fold, MatMul, NormKind, Reduce, Relation, Scan, Small, Sort, Statistic,
    Unary, View, Windows,
};
use crate::backend::cpu::wide;
use crate::backend::flags::Test;
use crate::failure::{caught, fail};
use crate::{DType, Device, Result, Rng, profile, quant};

// Operations by topic, in files of their own.
#[path = "tensor/aggregate.rs"]
mod aggregate;
#[path = "tensor/activation.rs"]
mod activation;
#[path = "tensor/boxes.rs"]
mod boxes;
#[path = "tensor/autocast.rs"]
pub mod autocast;
#[path = "tensor/conv.rs"]
mod conv;
#[path = "tensor/conv_grad.rs"]
mod conv_grad;
#[path = "tensor/channels.rs"]
mod channels;
#[path = "tensor/combine.rs"]
mod combine;
#[path = "tensor/create.rs"]
mod create;
#[path = "tensor/custom.rs"]
pub mod custom;
#[path = "tensor/direct.rs"]
mod direct;
#[path = "tensor/choice.rs"]
mod choice;
#[path = "tensor/activate.rs"]
mod activate;
#[path = "tensor/curve.rs"]
mod curve;
#[path = "tensor/einsum.rs"]
mod einsum;
#[path = "tensor/functional.rs"]
pub mod functional;
#[path = "tensor/gather.rs"]
mod gather;
#[path = "tensor/halves.rs"]
mod halves;
#[path = "tensor/index.rs"]
mod index;
#[path = "tensor/integer.rs"]
pub(crate) mod integer;
#[path = "tensor/layers.rs"]
mod layers;
#[path = "tensor/linalg.rs"]
mod linalg;
#[path = "tensor/logic.rs"]
mod logic;
#[path = "tensor/recurrent.rs"]
mod recurrent;
#[path = "tensor/overlap.rs"]
mod overlap;
#[path = "tensor/loss.rs"]
pub mod loss;
#[path = "tensor/math.rs"]
mod math;
#[path = "tensor/norm.rs"]
mod norm;
#[path = "tensor/paired.rs"]
pub(crate) mod paired;
#[path = "tensor/positions.rs"]
mod positions;
#[path = "tensor/quantize.rs"]
mod quantize;
#[path = "tensor/random.rs"]
mod random;
#[path = "tensor/read.rs"]
mod read;
#[path = "tensor/resize.rs"]
mod resize;
#[path = "tensor/resample.rs"]
mod resample;
#[path = "tensor/sample.rs"]
mod sample;
#[path = "tensor/search.rs"]
mod search;
#[path = "tensor/ssm.rs"]
mod ssm;
#[path = "tensor/sequence.rs"]
mod sequence;
#[path = "tensor/signal.rs"]
mod signal;
#[path = "tensor/slice.rs"]
mod slice;
#[path = "tensor/special.rs"]
mod special;
#[path = "tensor/stats.rs"]
mod stats;
#[path = "tensor/train.rs"]
mod train;
#[cfg(feature = "std")]
pub(crate) use train::Leaves;
#[path = "tensor/trig.rs"]
mod trig;
#[path = "tensor/types.rs"]
mod types;

pub use boxes::Nms;
pub use conv::{ConvOptions, PoolOptions};
pub use index::{ScatterReduce, Unique};
pub use logic::Operand;
pub use read::{PrintOptions, Tolerance, set_print_options};
pub use resize::{Coordinates, Interpolation, Nearest, Resize};
pub use sample::{GridMode, GridPadding, RoiAlign};
pub use search::Between;
pub use signal::Stft;
pub use slice::{PadMode, Slice};
use positions::Index;
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Keep the permission in the vtable, not in each node or its captures. An ordinary
/// `typed_op` is first order only, including new operations by default.
trait BackwardFn: Send + Sync + 'static {
    /// The operation, for errors. The path of a closure names it, including through generic helpers.
    fn name(&self) -> &str {
        core::any::type_name::<Self>()
    }
    fn apply(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Vec<Option<Tensor>>;
    fn check_graph(&self) -> Result<()>;
    /// Whether it runs code from outside, which may use a group of processes.
    fn foreign(&self) -> bool {
        false
    }
    fn apply_graph(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        Ok(self.apply(x, y, g))
    }
}

fn unsupported(name: &str) -> crate::Error {
    crate::Error::Numeric(format!("backward_graph: no second derivative for {name}"))
}

const ONCE: bool = false;
const TWICE: bool = true;
/// A rule whose recorded form is another function, which may refuse the inputs it gets.
struct Linked<F, G>(F, G);

impl<F, G> BackwardFn for Linked<F, G>
where
    F: Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    G: Fn(&[Tensor], &Tensor, &Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
{
    fn apply(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        self.0(x, y, g)
    }
    fn check_graph(&self) -> Result<()> {
        Ok(())
    }
    fn apply_graph(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        self.1(x, y, g)
    }
}

struct Rule<F, const SECOND: bool>(F);

impl<F, const SECOND: bool> BackwardFn for Rule<F, SECOND>
where
    F: Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
{
    fn apply(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        self.0(x, y, g)
    }

    fn check_graph(&self) -> Result<()> {
        if SECOND {
            return Ok(());
        }
        // Diagnostic only. The closure's path names the operation, including through
        // generic helpers. Never use it to decide whether an operation is safe.
        Err(unsupported(core::any::type_name::<F>()))
    }
}

struct Node {
    id: u64,
    shape: Vec<usize>,
    dtype: DType,
    buf: Buf,
    device: Device,
    requires_grad: bool,
    parents: Vec<Tensor>,
    backward: Option<Box<dyn BackwardFn>>,
    /// See [`profile::origin`].
    origin: u64,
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
/// Mixed types follow PyTorch: a float type wins over an integer one, `F64` over the other floats,
/// and `F16` with `BF16` gives `F32`. Unlike there, arithmetic on `U8` and `Bool` returns `I32`, so
/// it does not overflow, `U64` with `I64` gives `I64`, and quantized tensors count as `F32`. Where
/// 64-bit types do not [compute in themselves](Device::computes), `F64` with `F32` gives `F32` and
/// integers give `I32`.
///
/// Numbers in the operators are `f32`: next to an `F64` tensor, `x * 0.1` multiplies by the `f32`
/// closest to 0.1. [`Tensor::mul_f64`] and [`Tensor::add_f64`] take an `f64`, and so does every
/// [`Operand`].
#[derive(Clone)]
pub struct Tensor(Arc<Node>);

/// Gradients by leaf tensor, as returned by [`Tensor::backward`].
#[derive(Clone, Default)]
pub struct Grads(HashMap<u64, Tensor>);

impl Grads {
    /// The gradient of `t`, a leaf that asked for it. `None` if the loss does not depend on it.
    pub fn get(&self, t: &Tensor) -> Option<&Tensor> {
        self.0.get(&t.0.id)
    }
}

thread_local!(static NO_GRAD: Cell<bool> = const { Cell::new(false) });

#[cfg(feature = "std")]
pub(crate) fn grad_enabled() -> bool {
    !NO_GRAD.get()
}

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

/// Gives a new thread the modes of this one: [`no_grad`] and [`autocast::autocast`].
pub(crate) fn inherit_modes() -> impl Fn() + Send + Sync {
    let (no_grad, products) = (NO_GRAD.get(), autocast::mode());
    move || {
        NO_GRAD.set(no_grad);
        autocast::set_mode(products);
    }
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
            origin: 0,
        }))
    }

    /// The result of an operation in `F32` whose gradient can be derived again.
    fn second(
        buf: Buf,
        shape: Vec<usize>,
        parents: &[&Tensor],
        backward: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        Tensor::rule::<TWICE>(buf, shape, DType::F32, parents, backward)
    }

    fn typed_op(
        buf: Buf,
        shape: Vec<usize>,
        dtype: DType,
        parents: &[&Tensor],
        backward: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        Tensor::rule::<ONCE>(buf, shape, dtype, parents, backward)
    }

    fn rule<const SECOND: bool>(
        buf: Buf,
        shape: Vec<usize>,
        dtype: DType,
        parents: &[&Tensor],
        backward: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        Tensor::op_on(parents[0].device(), buf, shape, dtype, parents, Rule::<_, SECOND>(backward))
    }

    fn op_on(
        device: &Device,
        buf: Buf,
        shape: Vec<usize>,
        dtype: DType,
        parents: &[&Tensor],
        backward: impl BackwardFn,
    ) -> Tensor {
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
            origin: profile::origin(),
        }))
    }

    // ---- creation ----

    /// An `F32` tensor with these values, the last axis changing fastest. Panics unless they fill
    /// `shape`.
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
    /// An `F64` tensor.
    pub fn from_f64(data: Vec<f64>, shape: &[usize], device: &Device) -> Tensor {
        Tensor::from_bytes(bytemuck::cast_slice(&data), shape, DType::F64, device)
    }
    /// An `I64` tensor.
    pub fn from_i64(data: Vec<i64>, shape: &[usize], device: &Device) -> Tensor {
        Tensor::from_bytes(bytemuck::cast_slice(&data), shape, DType::I64, device)
    }
    /// A tensor of any type from its stored bytes, little-endian. Those of the quantized types are
    /// the ones of GGUF files; their blocks run along the last axis. Types of fewer than 8 bits
    /// pack the first element in the lowest bits, as ONNX does. Values that operations on this
    /// device would round or saturate, because they compute the type in 32 bits, give a warning on
    /// stderr the first time.
    pub fn from_bytes(bytes: &[u8], shape: &[usize], dtype: DType, device: &Device) -> Tensor {
        check_blocks(shape, dtype);
        if !device.computes(dtype) {
            types::check_lane(bytes, dtype);
        }
        assert_eq!(
            bytes.len(),
            dtype.bytes(numel(shape)),
            "{} bytes do not fill shape {shape:?} of {dtype:?}",
            bytes.len()
        );
        if dtype != DType::Bool && let Some(buf) = device.0.upload_bytes(bytes) {
            return Tensor::typed_leaf(device, buf, shape.to_vec(), dtype, false);
        }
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
    /// [`Tensor::from_bytes`] backed by a memory-mapped file: shared without copying on the CPU
    /// when aligned, and uploaded directly on GPUs without an intermediate host copy.
    #[cfg(feature = "std")]
    pub(crate) fn from_mapped(
        map: &Arc<crate::io::Mapping>,
        offset: usize,
        bytes: usize,
        shape: &[usize],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        check_blocks(shape, dtype);
        let expected = dtype.bytes(numel(shape));
        assert_eq!(
            bytes, expected,
            "{bytes} bytes do not fill shape {shape:?} of {dtype:?}"
        );
        let slice = &map.as_bytes()[offset..offset + bytes];
        if !device.computes(dtype) {
            types::check_lane(slice, dtype);
        }
        if dtype != DType::Bool {
            if let Some(buf) = device.0.upload_mapped(map, offset, bytes) {
                return Ok(Tensor::typed_leaf(device, buf, shape.to_vec(), dtype, false));
            }
            if bytes >= 4 << 20
                && let Some(res) = device.0.upload_with(bytes, &mut |at, out| {
                    crate::io::copy_slice(&slice[at..at + out.len()], out);
                    Ok(())
                })
            {
                return Ok(Tensor::typed_leaf(device, res?, shape.to_vec(), dtype, false));
            }
            if let Some(buf) = device.0.upload_bytes(slice) {
                return Ok(Tensor::typed_leaf(device, buf, shape.to_vec(), dtype, false));
            }
        }
        Ok(Tensor::from_bytes(slice, shape, dtype, device))
    }
    /// Whether this tensor's storage points directly into a memory-mapped file without a heap copy.
    #[cfg(feature = "std")]
    pub fn is_mapped(&self) -> bool {
        crate::backend::cpu::is_mapped(&self.0.buf)
    }
    /// The mapped file that the values are in, and which bytes of it.
    #[cfg(feature = "std")]
    pub(crate) fn mapped(&self) -> Option<(&Arc<crate::io::Mapping>, std::ops::Range<usize>)> {
        crate::backend::cpu::mapped(&self.0.buf)
    }
    /// [`Tensor::from_bytes`] of what `fill` writes, given where each piece starts: for files, which then go to
    /// the device without another copy in between.
    pub(crate) fn from_pieces(shape: &[usize], dtype: DType, device: &Device, fill: crate::backend::Fill) -> Result<Tensor> {
        let bytes = dtype.bytes(numel(shape));
        // The others have values to check or to change.
        if !(dtype.is_quantized() || matches!(dtype, DType::F32 | DType::F16 | DType::BF16)) {
            let mut data = vec![0; bytes];
            fill(0, &mut data)?;
            return Ok(Tensor::from_bytes(&data, shape, dtype, device));
        }
        check_blocks(shape, dtype);
        let buf = match device.0.upload_with(bytes, fill) {
            Some(buf) => buf?,
            None => {
                let mut words = vec![0u32; bytes.div_ceil(4)];
                fill(0, &mut bytemuck::cast_slice_mut(&mut words)[..bytes])?;
                device.0.upload(words)
            }
        };
        Ok(Tensor::typed_leaf(device, buf, shape.to_vec(), dtype, false))
    }
    /// An `F32` tensor with `value` everywhere.
    pub fn full(value: f32, shape: &[usize], device: &Device) -> Tensor {
        Tensor::line(value.to_bits(), 0, shape, DType::F32, device)
            .unwrap_or_else(|| Tensor::from_vec(vec![value; numel(shape)], shape, device))
    }
    /// An `F32` tensor of zeros.
    pub fn zeros(shape: &[usize], device: &Device) -> Tensor {
        Tensor::full(0.0, shape, device)
    }
    /// An `F32` tensor of ones.
    pub fn ones(shape: &[usize], device: &Device) -> Tensor {
        Tensor::full(1.0, shape, device)
    }

    // ---- access ----

    pub(crate) fn buffer(&self) -> &Buf {
        &self.0.buf
    }
    /// Without `std` no device is made of several: see `shard.rs`.
    #[cfg(not(feature = "std"))]
    pub(crate) fn split_as(&self, _: &Tensor) -> Tensor {
        self.detach()
    }
    /// A tensor around a buffer of `device`.
    pub(crate) fn of_buffer(device: &Device, buf: Buf, shape: &[usize], dtype: DType) -> Tensor {
        Tensor::typed_leaf(device, buf, shape.to_vec(), dtype, false)
    }
    /// The same tensor in another buffer.
    pub(crate) fn with_buffer(&self, buf: Buf) -> Tensor {
        Tensor::typed_leaf(self.device(), buf, self.shape().to_vec(), self.dtype(), false)
    }
    /// The size of every axis. A scalar has none.
    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    /// How many axes it has.
    pub fn rank(&self) -> usize {
        self.0.shape.len()
    }
    /// How many elements it has.
    pub fn len(&self) -> usize {
        numel(&self.0.shape)
    }
    /// Whether it has no elements, because some axis has size 0.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The device that holds it.
    pub fn device(&self) -> &Device {
        &self.0.device
    }
    /// The type of its elements.
    pub fn dtype(&self) -> DType {
        self.0.dtype
    }
    fn words(&self) -> Vec<u32> {
        let words = self.dtype().words(self.len());
        self.device().0.download(&self.0.buf, words)
    }
    fn try_words_async(&self) -> Download {
        let words = self.dtype().words(self.len());
        self.device().0.download_async(&self.0.buf, words)
    }
    fn words_async(&self) -> impl Future<Output = Vec<u32>> + Send + use<> {
        let words = self.try_words_async();
        async { words.await.unwrap_or_else(|e| fail(e)) }
    }
    /// [`Tensor::to_vec_async`] with the failures of the GPU as an error. Where the program can
    /// wait, [`attempt`](crate::attempt) does it for [`Tensor::to_vec`] and everything else.
    pub fn try_to_vec_async(&self) -> impl Future<Output = Result<Vec<f32>>> + Send + use<> {
        let words = caught(|| self.detach().to_dtype(DType::F32).try_words_async());
        async { Ok(bytemuck::cast_vec(words?.await?)) }
    }
    /// The buffer of a tensor on `gpu:N` or on [`Gpu::from_wgpu`](crate::backend::gpu::Gpu), for
    /// shaders of the program: storage, tightly packed from the first byte, and maybe longer than
    /// the tensor. `None` on other devices.
    ///
    /// Call [`Device::flush`] before submitting work that reads it, and keep the tensor until that
    /// work is submitted: its buffer goes to another tensor afterwards. Do not write to it.
    #[cfg(feature = "gpu")]
    pub fn wgpu_buffer(&self) -> Option<wgpu::Buffer> {
        let buf = self.device().settled(&self.0.buf);
        crate::backend::gpu::Gpu::buffer(&buf).cloned()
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
        // Types of 64 bits compute on the host, where nothing waits.
        let found = self.computes_64().then(|| self.argmax());
        let values = found.is_none().then(|| self.to_vec_async());
        async move {
            match values {
                Some(values) => argmax_rows(&values.await, n),
                None => found.unwrap_or_default(),
            }
        }
    }
    /// [`Tensor::to_device`] for browsers, as [`Tensor::to_vec_async`], without gradient. Moves a tensor to the CPU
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
    /// The values as `f64`, which holds those of every type but integers beyond 2^53.
    pub fn to_vec_f64(&self) -> Vec<f64> {
        match self.dtype() {
            DType::F64 => bytemuck::pod_collect_to_vec(&self.words()),
            DType::U32 | DType::U64 => self.unsigned().into_iter().map(|v| v as f64).collect(),
            _ if self.is_integer() => self.to_vec_i64().into_iter().map(|v| v as f64).collect(),
            _ => self.to_vec().into_iter().map(f64::from).collect(),
        }
    }
    /// The values as `i64`. Floats are truncated, and what does not fit saturates.
    pub fn to_vec_i64(&self) -> Vec<i64> {
        match self.dtype() {
            DType::I64 => bytemuck::pod_collect_to_vec(&self.words()),
            DType::U32 | DType::U64 => {
                let fits = |v: u64| v.min(i64::MAX as u64) as i64;
                self.unsigned().into_iter().map(fits).collect()
            }
            _ if self.is_integer() => self.to_vec_i32().into_iter().map(i64::from).collect(),
            _ => self.to_vec_f64().into_iter().map(|v| v as i64).collect(),
        }
    }
    /// The values of a `U32` or `U64` tensor.
    fn unsigned(&self) -> Vec<u64> {
        if self.dtype() == DType::U32 {
            self.words().into_iter().map(u64::from).collect()
        } else {
            bytemuck::pod_collect_to_vec(&self.words())
        }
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
    /// The value of a tensor with a single element, converted to `f32`. Panics if it has more. It
    /// waits for the device, so avoid it in the middle of a loop.
    pub fn item(&self) -> f32 {
        assert_eq!(self.len(), 1, "item() on shape {:?}", self.shape());
        self.to_vec()[0]
    }
    /// [`Tensor::item`] as [`Tensor::to_vec_f64`] reads it.
    pub fn item_f64(&self) -> f64 {
        assert_eq!(self.len(), 1, "item_f64() on shape {:?}", self.shape());
        self.to_vec_f64()[0]
    }
    /// Copies to another device: straight from card to card between two of CUDA or two of HIP, and
    /// through the host otherwise. Gradients cross back, so the layers of a model may be on several
    /// devices.
    pub fn to_device(&self, device: &Device) -> Tensor {
        if self.device() == device {
            return if NO_GRAD.get() { self.detach() } else { self.clone() };
        }
        let words = self.dtype().words(self.len());
        self.moved(device.receive(self.device(), &self.0.buf, words), device)
    }
    /// The same values in a buffer of `device`, with the history of this tensor.
    pub(crate) fn moved(&self, buf: Buf, device: &Device) -> Tensor {
        let (shape, dtype) = (self.0.shape.clone(), self.dtype());
        let backward = |x: &[Tensor], _: &Tensor, g: &Tensor| {
            vec![Some(g.to_device(x[0].device()))]
        };
        Tensor::op_on(device, buf, shape, dtype, &[self], Rule::<_, TWICE>(backward))
    }

    // ---- types ----

    /// Converts to another type. Gradients flow between float types and come back in the original
    /// one. Floats are truncated to integers, and anything but 0 is a true `Bool`. Integers wrap
    /// around in narrower ones, but those of 64 bits and `U32` saturate in `I32`, and GPUs also
    /// take them through it to any other type. A float out of the range of a 4- or 2-bit integer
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
        let device = self.device();
        let (mut buf, mut at) = (self.0.buf.clone(), from);
        let mut step = |to: DType| {
            if at != to {
                buf = device.0.cast(&buf, at, to, self.len());
                at = to;
            }
            (buf.clone(), at)
        };
        if matches!(from, DType::U8 | DType::Bool) && dtype == DType::F32 && !self.is_empty() {
            let kernel = crate::backend::flags::to_floats();
            if let Some(buf) = device.0.custom(kernel, &[&self.0.buf], &[], self.len()) {
                return Tensor::typed_leaf(device, buf, shape, dtype, false);
            }
        }
        let is_64 = |t: DType| t.bits() == Some(64) && device.computes(t);
        // `U32` saturates in its lane, so it goes to a 64-bit type directly.
        if !(from == DType::U32 && is_64(dtype)) {
            step(device.lane(from));
        }
        let (small, integer) = (dtype.bits() < Some(32), dtype.lane() == DType::I32);
        if from.lane() == DType::F32 && integer && (dtype == DType::Bool || dtype.bits() < Some(8)) {
            let (buf, at) = step(device.lane(from));
            let x = Tensor::typed_leaf(device, buf, shape, at, false);
            if dtype == DType::Bool {
                // Truncating would lose fractions: compare with 0 instead.
                return x.ne(&Tensor::zeros(&[], device));
            }
            return x.float_to_nibbles(dtype);
        }
        if !is_64(from) {
            step(device.lane(dtype));
        } else if small && integer && dtype != DType::Bool && self.is_integer() {
            // The low word, which is how integers wrap around. Its sign does not matter here.
            let (low, _) = step(DType::U32);
            buf = device.0.cast(&low, DType::I32, dtype, self.len());
            at = dtype;
        } else if small {
            step(dtype.lane());
        }
        if at != dtype {
            buf = device.0.cast(&buf, at, dtype, self.len());
        }
        Tensor::rule::<TWICE>(buf, shape, dtype, &[self], |x, _, g| {
            vec![Some(g.to_dtype(x[0].dtype()))]
        })
    }

    /// Converts to a quantized type, with the same bytes as ggml.
    ///
    /// `importance` says how much an error in each element of the last axis matters. For the weight
    /// of a linear layer it is the mean of the squares of its inputs over some typical data, what
    /// llama.cpp calls an importance matrix (imatrix): see [`crate::io::Imatrix`]. `IQ1_S`,
    /// `IQ2_XXS` and `IQ2_XS` panic without one: with so few bits the result would be useless.
    /// `Q8_0`, `MXFP4`, `TQ1_0` and `TQ2_0` give the same with it.
    pub fn quantize(&self, dtype: DType, importance: Option<&[f32]>) -> Tensor {
        self.quantize_values(&self.to_vec(), dtype, importance)
    }
    /// [`Tensor::quantize`] for browsers, as [`Tensor::to_vec_async`].
    pub fn quantize_async(
        &self,
        dtype: DType,
        importance: Option<&[f32]>,
    ) -> impl Future<Output = Tensor> + Send + use<> {
        let (x, values) = (self.detach(), self.to_vec_async());
        let importance = importance.map(<[f32]>::to_vec);
        async move { x.quantize_values(&values.await, dtype, importance.as_deref()) }
    }
    fn quantize_values(&self, values: &[f32], dtype: DType, importance: Option<&[f32]>) -> Tensor {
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
        let bytes = quant::quantize(dtype, values, importance);
        Tensor::from_bytes(&bytes, shape, dtype, self.device())
    }

    /// The type operations on this tensor compute in.
    fn lane(&self) -> DType {
        self.device().lane(self.dtype())
    }
    /// The type arithmetic on this tensor returns.
    fn result(&self) -> DType {
        self.device().result(self.dtype())
    }
    fn promote(&self, rhs: &Tensor) -> DType {
        self.device().promote(self.dtype(), rhs.dtype())
    }
    fn is_integer(&self) -> bool {
        self.dtype().lane() == DType::I32
    }
    /// Whether the type has 64 bits and operations compute in it.
    fn computes_64(&self) -> bool {
        self.dtype().bits() == Some(64) && self.is_wide()
    }
    /// The type operations on floats compute in for this tensor: `F64` if it has that type and the
    /// device computes in it, else `F32`.
    pub(crate) fn float_lane(&self) -> DType {
        if self.lane() == DType::F64 { DType::F64 } else { DType::F32 }
    }
    pub(crate) fn to_float(&self) -> Tensor {
        self.to_dtype(self.float_lane())
    }
    /// [`Tensor::float_lane`] for an operation on two tensors.
    fn float_lane_with(&self, rhs: &Tensor) -> DType {
        if self.device().lane(self.promote(rhs)) == DType::F64 { DType::F64 } else { DType::F32 }
    }
    /// Both sides of an operation on floats in the type it computes in, and the type of its
    /// result. `None` if they already are.
    fn float_pair(&self, rhs: &Tensor) -> Option<(Tensor, Tensor, DType)> {
        let lane = self.float_lane_with(rhs);
        if self.dtype() == lane && rhs.dtype() == lane {
            return None;
        }
        let dtype = self.promote(rhs);
        let dtype = if dtype.is_float() { dtype } else { DType::F32 };
        Some((self.to_dtype(lane), rhs.to_dtype(lane), dtype))
    }
    /// Constants made on the host in the type operations on `self` compute floats in.
    fn constants(&self, values: &[f64], shape: &[usize]) -> Tensor {
        if self.float_lane() == DType::F64 {
            Tensor::from_f64(values.to_vec(), shape, self.device())
        } else {
            Tensor::from_vec(values.iter().map(|&v| v as f32).collect(), shape, self.device())
        }
    }

    /// Runs `f` on this tensor in its float lane, and rounds the result back to the original float
    /// type.
    fn as_float(&self, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let y = f(&self.to_float());
        if self.dtype().is_float() {
            y.to_dtype(self.dtype())
        } else {
            y
        }
    }
    /// The same for operations that only move values: they also work on `I32`, and return the
    /// original type unless it is quantized.
    fn as_words(&self, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let y = f(&self.to_dtype(self.lane()));
        if self.dtype().is_quantized() {
            y
        } else {
            y.to_dtype(self.dtype())
        }
    }
    /// Whether the type is one that operations compute in.
    fn is_wide(&self) -> bool {
        self.lane() == self.dtype()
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
        Tensor::backward_all(&[(self, grad)])
    }

    /// [`Tensor::backward_with`] from several outputs at once, given with their gradients: for a
    /// part of a network whose results go to another one. Outputs without history add nothing.
    pub fn backward_all(outputs: &[(&Tensor, &Tensor)]) -> Grads {
        Tensor::walk_back(outputs, None)
    }

    /// With `needed`, only through those nodes, and keeping the gradients of its targets alone.
    fn walk_back(outputs: &[(&Tensor, &Tensor)], needed: Option<&train::Needed>) -> Grads {
        no_grad(|| Tensor::propagate::<false>(outputs, needed, None).expect("ordinary backward is infallible"))
    }

    /// With `ready`, tells it every leaf and its gradient as soon as nothing else can add to it.
    fn propagate<const GRAPH: bool>(
        outputs: &[(&Tensor, &Tensor)],
        needed: Option<&train::Needed>,
        mut ready: Option<train::Ready>,
    ) -> Result<Grads> {
        let mut leaves = HashMap::new();
        {
            // Ids grow with creation, so the largest pending id has no unvisited consumers.
            let mut pending: BTreeMap<u64, (Tensor, Tensor)> = BTreeMap::new();
            let used = |t: &Tensor| t.0.requires_grad && needed.is_none_or(|n| n.passes(t));
            for (y, grad) in outputs {
                if !used(y) {
                    continue;
                }
                assert_eq!(grad.shape(), y.shape(), "backward_all: gradient shape");
                let grad = grad.to_device(y.device()).to_dtype(y.dtype());
                let sum = match pending.remove(&y.0.id) {
                    Some((_, old)) => &old + &grad,
                    None => grad,
                };
                pending.insert(y.0.id, (Tensor::clone(y), sum));
            }
            while let Some((id, (t, grad))) = pending.pop_last() {
                if needed.is_some_and(|n| n.is_target(&t)) {
                    // A local replay ends at its inputs, even if they have ancestors.
                    if GRAPH {
                        leaves.insert(id, grad);
                        continue;
                    }
                    leaves.insert(id, grad.clone());
                }
                let Some(backward) = &t.0.backward else {
                    if needed.is_none() {
                        if let Some(ready) = &mut ready {
                            (ready.tell)(&t, &grad);
                        }
                        leaves.insert(id, grad);
                    }
                    continue;
                };
                if !t.0.parents.iter().any(used) {
                    continue;
                }
                let _layer = profile::gradients(t.0.origin);
                // Operations leave out the gradients of parents that do not ask for them.
                let asking: Option<Vec<Tensor>> = (!t.0.parents.iter().all(|p| used(p) || !p.0.requires_grad))
                    .then(|| t.0.parents.iter().map(|p| if used(p) { p.clone() } else { p.detach() }).collect());
                let parents = asking.as_deref().unwrap_or(&t.0.parents);
                let contributions = if GRAPH {
                    backward.apply_graph(parents, &t, &grad)?
                } else {
                    backward.apply(parents, &t, &grad)
                };
                for (parent, g) in t.0.parents.iter().zip(contributions) {
                    let Some(g) = g.filter(|_| used(parent)) else {
                        continue;
                    };
                    // A gradient is a linear function of the one it comes from, so it cannot have less
                    // history: some kernel dropped it, and the second derivative would lack a part. A sum
                    // of no elements is a constant 0.
                    if GRAPH && grad.is_tracked() && !g.is_tracked() && !grad.is_empty() {
                        return Err(unsupported(&format!("{}, whose gradient has no history", backward.name())));
                    }
                    debug_assert_eq!((g.shape(), g.dtype()), (parent.shape(), parent.dtype()));
                    let sum = match pending.remove(&parent.0.id) {
                        Some((_, old)) => &old + &g,
                        None => g,
                    };
                    pending.insert(parent.0.id, (parent.clone(), sum));
                }
                let Some(ready) = &mut ready else { continue };
                for parent in &t.0.parents {
                    if ready.last_use(parent)
                        && let Some((leaf, grad)) = pending.remove(&parent.0.id)
                    {
                        (ready.tell)(&leaf, &grad);
                        leaves.insert(leaf.0.id, grad);
                    }
                }
            }
        }
        Ok(Grads(leaves))
    }

    // ---- elementwise ----

    fn unary(
        &self,
        op: Unary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        self.unary_rule::<ONCE>(op, grad)
    }

    fn unary_rule<const SECOND: bool>(
        &self,
        op: Unary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        let lane = self.float_lane();
        if self.dtype() != lane {
            // With a gradient, those whose own comes in one pass from the input, with the same bits.
            use Unary::*;
            let slope = matches!(
                op,
                Neg | Abs | Tanh | Sigmoid | Relu | Gelu | AddScalar(_) | MulScalar(_) | Sin | Cos | Erf | Erfc
            );
            let tracked = self.0.requires_grad && !NO_GRAD.get();
            if (slope || !tracked)
                && let Some(y) = self.detach().in_halves(Small::Unary(op), None)
            {
                if !tracked {
                    return y;
                }
                return Tensor::rule::<SECOND>(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[self], move |x, y, g| {
                    vec![Some(rounded_once(&x[0], y, g, &grad))]
                });
            }
            return self.as_float(|x| x.unary_rule::<SECOND>(op, grad));
        }
        profile::work(0, 8 * self.len());
        let buf = if lane == DType::F64 {
            wide::unary(op, &self.0.buf, self.len())
        } else {
            self.device().0.unary(op, &self.0.buf, self.len())
        };
        Tensor::rule::<SECOND>(buf, self.0.shape.clone(), lane, &[self], move |x, y, g| {
            vec![Some(grad(&x[0], y, g))]
        })
    }
    /// `-x`.
    pub fn neg(&self) -> Tensor {
        if self.is_integer() {
            return &Tensor::from_i32(vec![0], &[], self.device()) - self;
        }
        self.unary_rule::<TWICE>(Unary::Neg, |_, _, g| g.neg())
    }
    /// `e^x`.
    pub fn exp(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Exp, |_, y, g| g * y)
    }
    /// The natural logarithm. NaN below 0 and minus infinity at 0.
    pub fn ln(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Ln, |x, _, g| g / x)
    }
    /// The square root. NaN below 0.
    pub fn sqrt(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Sqrt, |_, y, g| &(g * 0.5) / y)
    }
    /// The absolute value. Its gradient at 0 is 0.
    pub fn abs(&self) -> Tensor {
        if self.is_integer() {
            let negative = self.lt(&Tensor::from_i32(vec![0], &[], self.device()));
            return self * &(&(&negative * -2.0) + 1.0);
        }
        // The sign, which at 0 is 0.
        self.unary_rule::<TWICE>(Unary::Abs, |x, _, g| {
            x.times_slope(Curve::SignSlope, [0.0; 3], g)
                .unwrap_or_else(|| g * &(&x.step() - &x.neg().step()))
        })
    }
    /// The hyperbolic tangent.
    pub fn tanh(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Tanh, |x, y, g| {
            x.times_slope(Curve::TanhSlope, [0.0; 3], g).unwrap_or_else(|| g - &(g * &y.square()))
        })
    }
    /// `1 / (1 + e^-x)`.
    pub fn sigmoid(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Sigmoid, |x, y, g| {
            x.times_slope(Curve::SigmoidSlope, [0.0; 3], g).unwrap_or_else(|| g * &(y - &y.square()))
        })
    }
    /// `max(x, 0)`. Its gradient at 0 is 0.
    pub fn relu(&self) -> Tensor {
        if self.is_integer() {
            return self.maximum(0);
        }
        self.unary_rule::<TWICE>(Unary::Relu, |x, _, g| {
            x.times_slope(Curve::ReluSlope, [0.0; 3], g).unwrap_or_else(|| g * &x.step())
        })
    }
    /// GELU, tanh approximation (`approximate="tanh"` in PyTorch).
    pub fn gelu(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Gelu, |x, _, g| {
            if !NO_GRAD.get() {
                let c = core::f64::consts::FRAC_2_SQRT_PI * core::f64::consts::FRAC_1_SQRT_2;
                let b = x.square().mul_f64(0.044715);
                let t = (x * &(&b + 1.0)).mul_f64(c).tanh();
                let dt = (&(t.square().neg() + 1.0) * &(&b * 3.0 + 1.0)).mul_f64(c);
                return &(g * 0.5) * &(&(&t + 1.0) + &(x * &dt));
            }
            x.times_slope(Curve::GeluTanhSlope, [0.0; 3], g).unwrap_or_else(|| {
                g * &x.unary(Unary::GeluGrad, |_, _, _| unreachable!("runs under no_grad"))
            })
        })
    }
    /// 1 where x > 0, else 0. Not differentiable.
    pub fn step(&self) -> Tensor {
        let x = self.detach();
        x.unary(Unary::Step, |_, _, _| unreachable!("detached input"))
    }
    /// `x * x`.
    pub fn square(&self) -> Tensor {
        if NO_GRAD.get() || !self.0.requires_grad || !self.dtype().is_float() {
            return self * self;
        }
        let x = self.detach();
        let y = &x * &x;
        // As a product it would pass over the data once more, to add its two equal halves.
        Tensor::rule::<TWICE>(y.0.buf.clone(), self.shape().to_vec(), y.dtype(), &[self], |x, _, g| {
            vec![Some(&(g * &x[0]) * 2.0)]
        })
    }
    /// x^c, NaN for negative x unless `c` is an integer.
    pub fn powf(&self, c: f32) -> Tensor {
        if c == 2.0 {
            return self.square();
        }
        if self.float_lane() == DType::F64 {
            // `c - 1` would round in the gradient.
            return self.pow(c);
        }
        self.unary_rule::<TWICE>(Unary::PowScalar(c), move |x, _, g| {
            // Do not differentiate through x^-1 at zero for a constant power.
            if !NO_GRAD.get() && (c == 0.0 || c == 1.0) {
                return g * c;
            }
            g * &(&x.powf(c - 1.0) * c)
        })
    }
    /// `c` as a tensor of the integer type operations compute in, if both are integers.
    fn integer_scalar(&self, c: f32) -> Option<Tensor> {
        if !self.is_integer() || c.fract() != 0.0 {
            return None;
        }
        // Whole numbers in `f32` convert exactly, up to the first that does not fit.
        let fits = |bits: i32| (-2f32.powi(bits - 1)..2f32.powi(bits - 1)).contains(&c);
        if fits(32) {
            return Some(Tensor::from_i32(vec![c as i32], &[], self.device()));
        }
        (self.computes_64() && fits(64)).then(|| Tensor::from_i64(vec![c as i64], &[], self.device()))
    }
    fn add_scalar(&self, c: f32) -> Tensor {
        if let Some(c) = self.integer_scalar(c) {
            return self + &c;
        }
        self.unary_rule::<TWICE>(Unary::AddScalar(c), |_, _, g| g.clone())
    }
    fn mul_scalar(&self, c: f32) -> Tensor {
        if let Some(c) = self.integer_scalar(c) {
            return self * &c;
        }
        self.unary_rule::<TWICE>(Unary::MulScalar(c), move |_, _, g| g * c)
    }
    fn div_scalar(&self, c: f32) -> Tensor {
        if self.float_lane() == DType::F64 {
            // The inverse rounded to `f32` would leave 7 digits.
            return self.mul_f64(1.0 / c as f64);
        }
        self.mul_scalar(1.0 / c)
    }
    /// `self * c` for a number that `f32` would round, which only matters to `F64` tensors. The
    /// operators take only `f32`: with both types, Rust could not infer that of a literal.
    pub fn mul_f64(&self, c: f64) -> Tensor {
        if self.float_lane() == DType::F64 {
            self * &c.operand(self)
        } else {
            self * c as f32
        }
    }
    /// `self + c`, as [`Tensor::mul_f64`].
    pub fn add_f64(&self, c: f64) -> Tensor {
        if self.float_lane() == DType::F64 {
            self + &c.operand(self)
        } else {
            self + c as f32
        }
    }

    fn binary(
        &self,
        rhs: &Tensor,
        op: Binary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor, &Tensor) -> [Option<Tensor>; 2] + Send + Sync + 'static,
    ) -> Tensor {
        self.binary_rule::<ONCE>(rhs, op, grad)
    }

    fn binary_rule<const SECOND: bool>(
        &self,
        rhs: &Tensor,
        op: Binary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor, &Tensor) -> [Option<Tensor>; 2] + Send + Sync + 'static,
    ) -> Tensor {
        self.same_device(rhs);
        let dtype = self.promote(rhs);
        let lane = if op == Binary::Div {
            self.float_lane_with(rhs)
        } else {
            self.device().lane(dtype)
        };
        if self.dtype() != lane || rhs.dtype() != lane {
            if Small::TWO.contains(&op)
                && let Some(y) = self.in_halves(Small::Binary(op), Some(rhs))
            {
                return y;
            }
            let y = self.to_dtype(lane).binary_rule::<SECOND>(&rhs.to_dtype(lane), op, grad);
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
        profile::work(0, 4 * (self.len() + rhs.len() + numel(&shape)));
        let buf = self
            .device()
            .0
            .binary(lane, op, &self.0.buf, &rhs.0.buf, &shape, &sa, &sb);
        Tensor::rule::<SECOND>(buf, shape, lane, &[self, rhs], move |x, y, g| {
            let grads = grad(&x[0], &x[1], y, g);
            grads
                .into_iter()
                .zip(x)
                .map(|(g, x)| g.map(|g| g.sum_to(x.shape())))
                .collect()
        })
    }

    /// `self op rhs` in the memory of `self`, if nobody else can see it: neither another tensor nor
    /// the graph of gradients. `None` where a new buffer is needed.
    fn binary_in_place(&mut self, rhs: &Tensor, op: Binary) -> Option<Tensor> {
        if self.is_empty()
            || !sequence::plain(&[&*self, rhs])
            || self.device() != rhs.device()
            || broadcast_shape(self.shape(), rhs.shape()) != self.shape()
        {
            return None;
        }
        let node = Arc::get_mut(&mut self.0).filter(|n| !n.requires_grad)?;
        let strides = broadcast_strides(rhs.shape(), &node.shape);
        if !node.device.0.binary_into(op, &mut node.buf, &rhs.0.buf, &node.shape, &strides) {
            return None;
        }
        profile::work(0, 4 * (2 * numel(&node.shape) + rhs.len()));
        // Another tensor from now on.
        Some(Tensor::leaf(&node.device, node.buf.clone(), node.shape.clone(), false))
    }

    /// One step of an optimizer for this leaf, which becomes another one, with `states` updated in
    /// place, or in new buffers where somebody else holds them. False, with nothing changed, where the
    /// device cannot.
    pub(crate) fn optimize(&mut self, s: &crate::backend::Step, states: &mut [Tensor], g: &Tensor) -> bool {
        let fits = |t: &Tensor| t.dtype() == DType::F32 && t.len() == self.len() && t.device() == self.device();
        if self.is_empty() || states.len() != s.states() || !states.iter().chain([&*self, g]).all(fits) {
            return false;
        }
        let mut own = Vec::with_capacity(states.len());
        for t in states.iter_mut() {
            if Arc::get_mut(&mut t.0).is_none() {
                // With a handle of its own, so that the backend sees that the buffer is shared.
                *t = Tensor::leaf(t.device(), t.0.buf.clone(), t.shape().to_vec(), false);
            }
            own.push(&mut Arc::get_mut(&mut t.0).expect("nobody else has it").buf);
        }
        let (device, len) = (self.device().clone(), self.len());
        // Reads the weights and the gradient, and reads and writes the state.
        profile::work(0, 4 * len * (3 + 2 * s.states()));
        if let Some(node) = Arc::get_mut(&mut self.0).filter(|n| n.parents.is_empty()) {
            let done = device.0.optimize(s, &mut node.buf, &mut own, &g.0.buf, len);
            if done {
                node.id = next_id();
            }
            return done;
        }
        // With a second handle to the buffer, so that the backend makes another one.
        let mut buf = self.0.buf.clone();
        let done = device.0.optimize(s, &mut buf, &mut own, &g.0.buf, len);
        if done {
            *self = Tensor::leaf(&device, buf, self.shape().to_vec(), self.0.requires_grad);
        }
        done
    }

    /// 1 where the comparison holds, else 0, in the type it was computed in.
    fn mask(&self, op: Binary, rhs: &Tensor) -> Tensor {
        let lane = self.device().lane(self.promote(rhs));
        self.detach()
            .to_dtype(lane)
            .binary(&rhs.detach().to_dtype(lane), op, |_, _, _, _| [None, None])
    }
    fn compare(&self, op: Binary, rhs: &Tensor) -> Tensor {
        if let Some(mask) = self.direct_lt(op, rhs) {
            return mask;
        }
        let how = match op {
            Binary::Eq => Relation::Eq,
            Binary::Lt => Relation::Lt,
            _ => Relation::Le,
        };
        if let Some(y) = self.relate(how, rhs) {
            return y;
        }
        self.mask(op, rhs)
            .to_dtype(DType::I32)
            .to_dtype(DType::Bool)
    }
    /// `self < rhs` of two `F32` tensors of one shape in a single pass, written as packed bytes.
    fn direct_lt(&self, op: Binary, rhs: &Tensor) -> Option<Tensor> {
        let n = u32::try_from(self.len()).ok()?;
        let same = self.dtype() == DType::F32 && rhs.dtype() == DType::F32 && self.shape() == rhs.shape();
        if op != Binary::Lt || !same || n == 0 {
            return None;
        }
        self.same_device(rhs);
        let kernel = crate::backend::movement::lt();
        let bufs = [&self.0.buf, &rhs.0.buf];
        let buf = self.device().0.custom(kernel, &bufs, &[n], self.len().div_ceil(4))?;
        Some(Tensor::typed_leaf(self.device(), buf, self.shape().to_vec(), DType::Bool, false))
    }
    /// Comparisons, with a tensor or a number, return `Bool` and are not differentiable.
    pub fn eq(&self, rhs: impl Operand) -> Tensor {
        self.compare(Binary::Eq, &rhs.operand(self))
    }
    /// `self != rhs`, true where either is NaN. See [`Tensor::eq`].
    pub fn ne(&self, rhs: impl Operand) -> Tensor {
        // Not a comparison of its own, so that NaN differs from everything.
        let rhs = rhs.operand(self);
        if let Some(y) = self.relate(Relation::Ne, &rhs) {
            return y;
        }
        let equal = self.mask(Binary::Eq, &rhs).to_dtype(DType::I32);
        (&equal * -1.0 + 1.0).to_dtype(DType::Bool)
    }
    /// `self < rhs`, false where either is NaN. See [`Tensor::eq`].
    pub fn lt(&self, rhs: impl Operand) -> Tensor {
        self.compare(Binary::Lt, &rhs.operand(self))
    }
    /// `self <= rhs`, false where either is NaN. See [`Tensor::eq`].
    pub fn le(&self, rhs: impl Operand) -> Tensor {
        self.compare(Binary::Le, &rhs.operand(self))
    }
    /// `self > rhs`, false where either is NaN. See [`Tensor::eq`].
    pub fn gt(&self, rhs: impl Operand) -> Tensor {
        rhs.operand(self).lt(self)
    }
    /// `self >= rhs`, false where either is NaN. See [`Tensor::eq`].
    pub fn ge(&self, rhs: impl Operand) -> Tensor {
        rhs.operand(self).le(self)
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

    /// The same elements in another shape, without copying them. Panics if `shape` has another
    /// number of elements: there is no -1 to work one size out.
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            self.len(),
            numel(shape),
            "cannot reshape {:?} to {shape:?}",
            self.shape()
        );
        check_blocks(shape, self.dtype());
        let buf = self.0.buf.clone();
        Tensor::rule::<TWICE>(buf, shape.to_vec(), self.dtype(), &[self], |x, _, g| {
            vec![Some(g.reshape(x[0].shape()))]
        })
    }

    /// For a small window of a packed tensor without gradients, the words that hold it and the
    /// number of its first element: converting the whole tensor to read a few was the cost.
    fn words_around(&self, view: &View) -> Option<(Tensor, usize)> {
        let (dtype, bits) = (self.dtype(), self.dtype().bits()?);
        // The gradient of a part would have its shape, not that of the whole.
        let tracked = dtype.is_float() && sequence::tracked(&[self]);
        if tracked || dtype.is_quantized() || !matches!(bits, 8 | 16) || view.is_empty() {
            return None;
        }
        let last: usize = view.sizes.iter().zip(&view.strides).map(|(&n, &s)| (n - 1) * s).sum();
        let per = 32 / bits;
        let (first, end) = (view.offset / per, (view.offset + last) / per + 1);
        if 2 * (end - first) * per > self.len() {
            return None;
        }
        let words = View { offset: first, sizes: vec![end - first], strides: vec![1] };
        let buf = self.device().0.gather(&self.0.buf, &words);
        let part = Tensor::typed_leaf(self.device(), buf, vec![(end - first) * per], dtype, false);
        Some((part, first * per))
    }

    fn gather_rule<const SECOND: bool>(
        &self,
        view: View,
        grad: impl Fn(&Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        if !self.is_wide() {
            if let Some(per) = self.per_word()
                && let Some(buf) = match view.in_whole_words(per) {
                    // Two or four elements to a word: whole words need no conversion.
                    Some(words) => Some(self.device().0.gather(&self.0.buf, &words)),
                    None => self.small_view(&view),
                }
            {
                return Tensor::rule::<SECOND>(buf, view.sizes, self.dtype(), &[self], move |x, _, g| {
                    vec![Some(grad(&x[0], g).to_dtype(x[0].dtype()))]
                });
            }
            if let Some((part, start)) = self.words_around(&view) {
                let mut view = view;
                view.offset -= start;
                return part.as_words(|x| x.gather_rule::<SECOND>(view, grad));
            }
            return self.as_words(|x| x.gather_rule::<SECOND>(view, grad));
        }
        // Moving axes of size 1, or taking everything, leaves the elements where they are.
        let buf = if view.is_empty() {
            self.device().0.upload(Vec::new())
        } else if view.is_whole(self.len()) {
            self.0.buf.clone()
        } else {
            self.device().0.gather(&self.0.buf, &in_words(&view, self.dtype()))
        };
        Tensor::rule::<SECOND>(buf, view.sizes, self.dtype(), &[self], move |x, _, g| {
            vec![Some(grad(&x[0], g))]
        })
    }

    /// The axes in another order: axis `i` of the result is axis `axes[i]`. Panics unless `axes`
    /// names each axis once.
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
        self.gather_rule::<TWICE>(view, move |_, g| g.permute(&inverse))
    }

    /// Swaps two axes. Negative ones count from the last.
    pub fn transpose(&self, a: isize, b: isize) -> Tensor {
        let mut axes: Vec<usize> = (0..self.rank()).collect();
        axes.swap(self.axis(a), self.axis(b));
        self.permute(&axes)
    }

    /// Repeats the axes of size 1, and adds axes in front, until the shape is `shape`. Panics if it
    /// cannot.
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
        // In words, so that a sum over several axes is rounded once.
        self.gather_rule::<TWICE>(view, |x, g| g.to_dtype(g.lane()).sum_to(x.shape()))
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
        self.gather_rule::<TWICE>(view, move |x, g| {
            // Windows may overlap, so the gradient adds up by position.
            let mut pos = vec![window.offset as u32];
            for (&n, &s) in window.sizes.iter().zip(&window.strides) {
                pos = pos.iter().flat_map(|&p| (0..n).map(move |i| p + (i * s) as u32)).collect();
            }
            let g = g.to_dtype(g.lane()).reshape(&[g.len(), 1]);
            g.sum_rows(&pos[..].into(), x.len()).reshape(x.shape())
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
        self.gather_rule::<TWICE>(view, move |x, g| {
            let mut pads = vec![(0, 0); x.rank()];
            pads[d] = (start, x.shape()[d] - start - len);
            g.pad(&pads)
        })
    }

    /// Zero padding, `(before, after)` per axis.
    pub fn pad(&self, pads: &[(usize, usize)]) -> Tensor {
        assert_eq!(
            pads.len(),
            self.rank(),
            "pad needs one pair per axis of {:?}",
            self.shape()
        );
        if pads.iter().all(|&p| p == (0, 0)) && self.dtype() == self.result() {
            return self.clone();
        }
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
        self.place(&view, &shape)
    }

    /// Joins tensors along an axis that they already have; the other sizes must match. Types are
    /// promoted as in any operation between two tensors. `stack` adds an axis.
    pub fn cat(parts: &[&Tensor], axis: isize) -> Tensor {
        if let &[only] = parts {
            return only.to_dtype(only.result());
        }
        if parts.len() > 4
            && let Some(y) = Tensor::cat_in_place(parts, axis)
        {
            return y;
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
            let promote = |t: DType, p: &&Tensor| p.device().promote(t, p.dtype());
            parts.iter().fold(parts[0].result(), promote)
        };
        let lane = parts[0].device().lane(dtype);
        let total: usize = parts.iter().map(|p| p.shape()[d]).sum();
        if let &[a, b] = parts {
            a.same_device(b);
            let ((outer, na, inner), (outer_b, nb, inner_b)) = (a.split_at_axis(d), b.split_at_axis(d));
            assert_eq!((outer, inner), (outer_b, inner_b), "cat of {:?} and {:?} along axis {d}", a.shape(), b.shape());
            if same && let Some(buf) = a.join_small(b, outer, na * inner, nb * inner) {
                let mut shape = a.0.shape.clone();
                shape[d] = total;
                let axis = d as isize;
                return Tensor::rule::<TWICE>(buf, shape, dtype, &[a, b], move |_, _, g| {
                    vec![Some(g.narrow(axis, 0, na)), Some(g.narrow(axis, na, nb))]
                });
            }
            let (x, y) = (a.to_dtype(lane), b.to_dtype(lane));
            let row = inner * lane.words(1);
            if let Some(buf) = x.device().0.concat(&x.0.buf, &y.0.buf, outer, na * row, nb * row) {
                let mut shape = a.0.shape.clone();
                shape[d] = total;
                let axis = d as isize;
                let out = Tensor::rule::<TWICE>(buf, shape, lane, &[&x, &y], move |_, _, g| {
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
            let padded = p.to_dtype(lane).pad(&pads);
            out = Some(out.map_or(padded.clone(), |o| &o + &padded));
        }
        out.unwrap().to_dtype(dtype)
    }

    /// [`Tensor::cat`] of many tensors of one type, each written once into the result. `None` where the
    /// device cannot write to a buffer that exists.
    fn cat_in_place(parts: &[&Tensor], axis: isize) -> Option<Tensor> {
        let first = parts[0];
        let (d, dtype) = (first.axis(axis), first.dtype());
        let own = |p: &&Tensor| p.dtype() == dtype && p.device() == first.device() && !p.is_empty();
        if dtype.bits() != Some(32) || !parts.iter().all(own) {
            return None;
        }
        let (outer, _, inner) = first.split_at_axis(d);
        let sizes: Vec<usize> = parts.iter().map(|p| p.shape()[d]).collect();
        for p in parts {
            let (o, _, i) = p.split_at_axis(d);
            assert_eq!((outer, inner), (o, i), "cat of {:?} and {:?} along axis {d}", first.shape(), p.shape());
        }
        let row = sizes.iter().sum::<usize>() * inner;
        let view = |start: usize, n: usize| View {
            offset: start * inner,
            sizes: vec![outer, n * inner],
            strides: vec![row, 1],
        };
        let backend = &first.device().0;
        let mut buf = backend.scatter(&first.0.buf, &view(0, sizes[0]), outer * row);
        let mut start = sizes[0];
        for (p, &n) in parts.iter().zip(&sizes).skip(1) {
            if !backend.write(&mut buf, &p.0.buf, &view(start, n)) {
                return None;
            }
            start += n;
        }
        let mut shape = first.shape().to_vec();
        shape[d] = start;
        Some(Tensor::rule::<TWICE>(buf, shape, dtype, parts, move |x, _, g| {
            let mut start = 0;
            let each = x.iter().zip(&sizes).map(|(x, &n)| {
                start += n;
                x.0.requires_grad.then(|| g.narrow(d as isize, start - n, n))
            });
            each.collect()
        }))
    }

    // ---- reductions ----

    fn split_at_axis(&self, d: usize) -> (usize, usize, usize) {
        (
            numel(&self.shape()[..d]),
            self.shape()[d],
            numel(&self.shape()[d + 1..]),
        )
    }

    /// [`Backend::reduce`](crate::backend::Backend::reduce), which never sees an empty result.
    fn reduce_with(&self, op: Reduce, outer: usize, n: usize, inner: usize) -> Buf {
        let backend = &self.device().0;
        if outer * inner == 0 {
            return backend.upload(Vec::new());
        }
        profile::work(0, 4 * self.len());
        backend.reduce(self.dtype(), op, &self.0.buf, outer, n, inner)
    }

    /// Sum over one axis, kept with size 1.
    pub fn sum_axis(&self, axis: isize) -> Tensor {
        if !self.is_wide() {
            if let Some(y) = self.scaled_sum(self.axis(axis), 1.0) {
                return y;
            }
            let y = self.to_dtype(self.lane()).sum_axis(axis);
            return y.to_dtype(self.result());
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        if n == 0 {
            let zero = Tensor::zeros(&shape, self.device()).to_dtype(self.dtype());
            return Tensor::rule::<TWICE>(
                zero.0.buf.clone(),
                shape,
                self.dtype(),
                &[self],
                |x, _, g| vec![Some(g.expand(x[0].shape()))],
            );
        }
        let buf = self.reduce_with(Reduce::Sum, outer, n, inner);
        Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], |x, _, g| {
            vec![Some(g.expand(x[0].shape()))]
        })
    }
    /// Mean over one axis, kept with size 1.
    pub fn mean_axis(&self, axis: isize) -> Tensor {
        if let Some(y) = self.dtype().is_float().then(|| self.axis(axis)).and_then(|d| {
            self.scaled_sum(d, 1.0 / self.shape()[d] as f32)
        }) {
            return y;
        }
        // In one go, so that a sum too large for `F16` does not overflow.
        self.as_float(|x| x.sum_axis(axis).mul_f64(1.0 / x.shape()[x.axis(axis)] as f64))
    }
    /// Maximum over one axis, kept with size 1. Ties share the gradient evenly.
    pub fn max_axis(&self, axis: isize) -> Tensor {
        self.maximum_along::<false, false>(axis)
    }

    fn maximum_along<const LOG_SUM: bool, const POOL: bool>(&self, axis: isize) -> Tensor {
        if !self.is_wide() {
            let fast = self.narrow_extreme(Statistic::Max, self.axis(axis));
            return fast.unwrap_or_else(|| self.as_words(|x| x.max_axis(axis)));
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        assert!(n > 0, "max over an empty axis");
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        let buf = self.reduce_with(Reduce::Max, outer, n, inner);
        Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], move |x, y, g| {
            if POOL && !NO_GRAD.get() {
                return vec![Some(x[0].pool_gradient(g))];
            }
            let mask = x[0].mask(Binary::Eq, y);
            // logsumexp factors out the tied maxima as a group. Their equal
            // first-order shares must still vary relative to each other.
            let mask = if LOG_SUM && !NO_GRAD.get() {
                (&x[0] - &y.detach()).exp().keep(&mask)
            } else {
                mask
            };
            vec![Some(&mask * &(g / &mask.sum_axis(d as isize)))]
        })
    }
    /// Sum of all elements, with shape `[]`.
    pub fn sum(&self) -> Tensor {
        self.reshape(&[self.len()]).sum_axis(0).reshape(&[])
    }
    /// The mean of all elements, with shape `[]`.
    pub fn mean(&self) -> Tensor {
        self.reshape(&[self.len()]).mean_axis(0).reshape(&[])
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
        match self.dtype() {
            DType::F64 => argmax_rows(&self.to_vec_f64(), n),
            t if t.bits() >= Some(32) && self.is_integer() => argmax_rows(&self.sort_keys(), n),
            _ => argmax_rows(&self.to_vec(), n),
        }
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
                .reshape(&[numel(&self.shape()[..ra - 1]), k])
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

    /// [`Tensor::matmul_t`] of each of these weights, such as those of queries, keys and values. A GPU
    /// takes less time for all of them together than one by one, if they have the same type.
    pub fn matmul_t_each(&self, weights: &[&Tensor]) -> Vec<Tensor> {
        self.joined(weights).unwrap_or_else(|| weights.iter().map(|w| self.matmul_t(w)).collect())
    }

    /// [`Tensor::swiglu`] of the products with `gate` and `up`, both `[n, k]`: the first half of a gated feed-forward
    /// layer. GPUs with tensor cores do it for many rows without writing the products.
    pub fn matmul_t_swiglu(&self, gate: &Tensor, up: &Tensor) -> Tensor {
        assert_eq!(gate.shape(), up.shape(), "matmul_t_swiglu needs equal shapes");
        if let Some((ty, [m, k])) = self.joins(&[gate, up]) {
            let n = gate.shape()[0];
            if let Some(buf) = self.device().0.matmul_packed_swiglu(&self.0.buf, &gate.0.buf, &up.0.buf, ty, [m, k, n]) {
                profile::work(4 * m * k * n, 4 * (m * k + m * n) + 2 * ty.bytes(k * n));
                let mut shape = self.0.shape.clone();
                shape[self.rank() - 1] = n;
                return Tensor::leaf(self.device(), buf, shape, false);
            }
        }
        let both = self.matmul_t_each(&[gate, up]);
        both[0].swiglu(&both[1])
    }

    /// The type of these packed weights, and the rows and columns of `self`, if one launch may multiply them all.
    fn joins(&self, weights: &[&Tensor]) -> Option<(DType, [usize; 2])> {
        let ty = weights.first()?.dtype();
        let k = *self.shape().last()?;
        let fits = |w: &&Tensor| w.dtype() == ty && w.rank() == 2 && w.shape()[1] == k && w.device() == self.device() && !w.is_empty();
        let tracked = !NO_GRAD.get() && (self.0.requires_grad || weights.iter().any(|w| w.0.requires_grad));
        let packed = self.dtype() == DType::F32 && ty.has_packed_product() && autocast::active(self.device()).is_none();
        if weights.len() < 2 || tracked || !packed || self.is_empty() || !weights.iter().all(fits) {
            return None;
        }
        Some((ty, [self.len() / k, k]))
    }

    fn joined(&self, weights: &[&Tensor]) -> Option<Vec<Tensor>> {
        let (ty, [m, k]) = self.joins(weights)?;
        let rows: Vec<usize> = weights.iter().map(|w| w.shape()[0]).collect();
        let bufs: Vec<_> = weights.iter().map(|w| &w.0.buf).collect();
        let done = self.device().0.matmul_packed_each(&self.0.buf, &bufs, ty, [m, k], &rows)?;
        let n: usize = rows.iter().sum();
        profile::work(2 * m * k * n, 4 * (m * k + m * n) + ty.bytes(k * n));
        let shaped = |(buf, n): (_, usize)| {
            let mut shape = self.0.shape.clone();
            shape[self.rank() - 1] = n;
            Tensor::leaf(self.device(), buf, shape, false)
        };
        Some(done.into_iter().zip(rows).map(shaped).collect())
    }

    /// [`Tensor::matmul`] of matrices read transposed, the first if `ta` and the second if `tb`,
    /// without copying them first. Both have the same leading axes.
    pub fn matmul_transposed(&self, rhs: &Tensor, ta: bool, tb: bool) -> Tensor {
        self.same_device(rhs);
        let (r, a, b) = (self.rank(), self.shape(), rhs.shape());
        assert!(
            r >= 2
                && rhs.rank() == r
                && a[..r - 2] == b[..r - 2]
                && a[r - 1 - ta as usize] == b[r - 2 + tb as usize],
            "matmul_transposed shapes {a:?} (transposed: {ta}) and {b:?} (transposed: {tb})"
        );
        self.mm(rhs, ta, tb)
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
        profile::work(2 * m * k * n, 4 * (m * k + m * n) + weight.dtype().bytes(k * n));
        Some(Tensor::second(buf, vec![m, n], &[self, weight], |x, _, g| {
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
        if let Some(y) = self.mm_half(rhs, ta, tb) {
            return y;
        }
        let lane = self.float_lane_with(rhs);
        if self.dtype() != lane || rhs.dtype() != lane {
            let dtype = self.promote(rhs);
            let dtype = if dtype.is_float() { dtype } else { DType::F32 };
            let a = self.to_dtype(lane);
            let packed = lane == DType::F32 && rhs.dtype().has_packed_product();
            let fused = (packed && self.rank() == 2 && !ta && tb).then(|| a.mm_packed(rhs));
            let y = fused
                .flatten()
                .unwrap_or_else(|| a.mm(&rhs.to_dtype(lane), ta, tb));
            return y.to_dtype(dtype);
        }
        let (d, shape) = self.product_sizes(rhs, ta, tb);
        profile::work(2 * d.batch * d.m * d.k * d.n, 4 * (self.len() + rhs.len() + numel(&shape)));
        let buf = if lane == DType::F64 {
            wide::matmul(&self.0.buf, &rhs.0.buf, d)
        } else {
            self.device().0.matmul(&self.0.buf, &rhs.0.buf, d)
        };
        Tensor::rule::<TWICE>(buf, shape, lane, &[self, rhs], move |x, _, g| product_grads(x, g, ta, tb))
    }

    /// The sizes of `op(self) op(rhs)` and the shape of the result.
    fn product_sizes(&self, rhs: &Tensor, ta: bool, tb: bool) -> (MatMul, Vec<usize>) {
        let r = self.rank();
        let (mut m, mut k) = (self.shape()[r - 2], self.shape()[r - 1]);
        if ta {
            (m, k) = (k, m);
        }
        let n = rhs.shape()[if tb { r - 2 } else { r - 1 }];
        let batch = &self.shape()[..r - 2];
        let d = MatMul {
            batch: numel(batch),
            m,
            k,
            n,
            ta,
            tb,
        };
        (d, [batch, &[m, n]].concat())
    }

    /// Rows `idx` of a `[rows, width]` matrix.
    pub fn select(&self, idx: &[u32]) -> Tensor {
        assert_eq!(
            self.rank(),
            2,
            "select needs a matrix, got {:?}",
            self.shape()
        );
        assert!(
            idx.iter().all(|&i| (i as usize) < self.shape()[0]),
            "row index out of range for {:?}",
            self.shape()
        );
        self.pick(&idx.into())
    }

    /// Sliding windows of `[n, c, h, w]` as `[n, lh, lw, c, kh, kw]`.
    fn windows(&self, kh: usize, kw: usize, stride: usize) -> Tensor {
        assert_eq!(self.rank(), 4, "expected [n, c, h, w], got {:?}", self.shape());
        self.windows_nd(&[kh, kw], &[stride, stride], &[1, 1])
    }

    /// 2-D cross-correlation of `[n, c, h, w]` with a `[out, c, kh, kw]` kernel.
    pub fn conv2d(&self, weight: &Tensor, stride: usize, padding: usize) -> Tensor {
        self.same_device(weight);
        if let Some(y) = self.conv_whole(weight, &ConvOptions::default().stride(&[stride]).padding(&[padding])) {
            return y;
        }
        if let Some((x, weight, dtype)) = self.float_pair(weight) {
            return x.conv2d(&weight, stride, padding).to_dtype(dtype);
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
        if let Some(y) = self.convolution(weight, conv.into(), 2) {
            return y;
        }
        let (lh, lw, k) = (conv.lh(), conv.lw(), c * kh * kw);
        // Each gradient takes as much as the convolution.
        let work = [2 * n * out * lh * lw * k, 4 * (self.len() + weight.len() + n * out * lh * lw)];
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
        let fused = (self.dtype() == DType::F32)
            .then(|| self.device().0.conv2d(&self.0.buf, &weight.0.buf, conv));
        let Some(buf) = fused.flatten() else {
            return windows(self)
                .mm(&weight.reshape(&[out, k]), false, true)
                .reshape(&[n, lh, lw, out])
                .permute(&[0, 3, 1, 2]);
        };
        profile::work(work[0], work[1]);
        Tensor::second(
            buf,
            vec![n, out, lh, lw],
            &[self, weight],
            move |x, _, g| {
                if !NO_GRAD.get() {
                    return conv_grad::gradients(x, g, &conv_grad::options(&conv.into(), 4));
                }
                let (dev, gb) = (&g.device().0, &g.0.buf);
                let leaf =
                    |b: Buf, t: &Tensor| Tensor::leaf(g.device(), b, t.shape().to_vec(), false);
                // `[n * lh * lw, out]`, for the gradients that the backend does not fuse.
                let rows = || g.permute(&[0, 2, 3, 1]).reshape(&[n * lh * lw, out]);
                let gx = x[0].0.requires_grad.then(|| {
                    if let Some(b) = dev.conv2d_input_grad(gb, &x[1].0.buf, conv) {
                        profile::work(work[0], work[1]);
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
                        Some(b) => {
                            profile::work(work[0], work[1]);
                            leaf(b, &x[1])
                        }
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
        if self.dtype() != self.float_lane() {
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
        if let Some(y) = self.max_windows(planes, vec![n, c, planes.lh(), planes.lw()]) {
            return y;
        }
        let win = self.reshape(&[n * c, 1, h, w]).windows(size, size, stride);
        let (lh, lw) = (win.shape()[1], win.shape()[2]);
        win.reshape(&[n, c, lh, lw, size * size])
            .maximum_along::<false, true>(-1)
            .reshape(&[n, c, lh, lw])
    }

    // PyTorch max pooling selects the first maximum, unlike amax. Keep
    // backward()'s historical tie sharing, but use that convention when recording.
    fn pool_gradient(&self, g: &Tensor) -> Tensor {
        let n = self.shape()[self.rank() - 1];
        let positions = Tensor::arange(0, n as i32, 1, self.device());
        g.expand(self.shape()).keep(&self.argmax_axis(-1).eq(&positions))
    }

    /// The largest value of every window, in `shape`, where the backend does it in one pass.
    pub(crate) fn max_windows(&self, w: Windows, shape: Vec<usize>) -> Option<Tensor> {
        if self.dtype() != DType::F32 {
            return None;
        }
        let buf = self.device().0.max_pool2d(&self.0.buf, w)?;
        Some(Tensor::second(buf, shape, &[self], move |x, y, g| {
            if !NO_GRAD.get() {
                let win = x[0].detach().reshape(&[w.n, 1, w.h, w.w]).windows(w.kh, w.kw, w.stride);
                let cols = win.reshape(&[g.len(), w.kh * w.kw]).pool_gradient(&g.reshape(&[g.len(), 1]));
                let fold = Fold { n: w.n, c: 1, size: [1, w.h, w.w], kernel: [1, w.kh, w.kw],
                    stride: [1, w.stride, w.stride], dilation: [1; 3] };
                return vec![Some(cols.fold_nd(fold, vec![w.n, 1, w.h, w.w]).reshape(x[0].shape()))];
            }
            let gx = g
                .device()
                .0
                .max_pool2d_grad(&x[0].0.buf, &y.0.buf, &g.0.buf, w)
                .expect("a backend that pools must also return the gradient");
            vec![Some(Tensor::leaf(g.device(), gx, x[0].shape().to_vec(), false))]
        }))
    }

    // ---- losses ----

    /// The logarithm of [`Tensor::softmax`], exact where the probability is too small for its type.
    pub fn log_softmax(&self, axis: isize) -> Tensor {
        if self.dtype() != self.float_lane() {
            let fast = (self.axis(axis) + 1 == self.rank()).then(|| self.narrow_norm(NormKind::LogSoftmax, 0.0, None, None));
            return fast.flatten().unwrap_or_else(|| self.as_float(|x| x.log_softmax(axis)));
        }
        self.fused_softmax(axis, true)
            .unwrap_or_else(|| self - &self.logsumexp_axis(axis))
    }
    /// `e^x / sum(e^x)` along `axis`.
    pub fn softmax(&self, axis: isize) -> Tensor {
        if self.dtype() != self.float_lane() {
            let fast = (self.axis(axis) + 1 == self.rank()).then(|| self.narrow_norm(NormKind::Softmax, 0.0, None, None));
            return fast.flatten().unwrap_or_else(|| self.as_float(|x| x.softmax(axis)));
        }
        self.fused_softmax(axis, false).unwrap_or_else(|| {
            let e = (self - &self.detach().max_axis(axis)).exp();
            &e / &e.sum_axis(axis)
        })
    }
    /// Softmax in one backend call, where the backend has one.
    fn fused_softmax(&self, axis: isize, log: bool) -> Option<Tensor> {
        if self.dtype() != DType::F32 {
            return None;
        }
        let axis = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(axis);
        let buf = self.device().0.softmax(&self.0.buf, outer, n, inner, log)?;
        profile::work(0, 8 * self.len());
        let axis = axis as isize;
        let shape = self.0.shape.clone();
        Some(Tensor::second(buf, shape, &[self], move |_, y, g| {
            let flags = if log { crate::backend::activations::LOG } else { 0 };
            if let Some(slope) = y.softmax_slope([outer, n, inner], g, flags) {
                return vec![Some(slope)];
            }
            vec![Some(if log {
                g - &(&y.exp() * &g.sum_axis(axis))
            } else {
                let gy = g * y;
                &gy - &(y * &gy.sum_axis(axis))
            })]
        }))
    }
    /// Mean cross-entropy of `[n, classes]` logits against class indices. Losses are in `F32`, or
    /// in `F64` where that type computes in itself. [`loss::CrossEntropy`] has weights, smoothing and
    /// classes to ignore.
    pub fn cross_entropy(&self, targets: &[u32]) -> Tensor {
        let &[n, classes] = self.shape() else {
            panic!("expected [n, classes], got {:?}", self.shape())
        };
        assert_eq!(n, targets.len(), "one target per row");
        if n == 0 {
            return self.to_float().sum().mul_f64(f64::NAN);
        }
        assert!(targets.iter().all(|&t| (t as usize) < classes), "target outside {classes} classes");
        let targets = Tensor::from_i32(targets.iter().map(|&t| t as i32).collect(), &[n], self.device());
        loss::CrossEntropy::default().forward(self, &targets)
    }
    /// The mean of the squared differences, with shape `[]`. Panics unless both shapes are equal.
    pub fn mse(&self, target: &Tensor) -> Tensor {
        assert_eq!(self.shape(), target.shape(), "mse needs equal shapes");
        let lane = self.float_lane_with(target);
        (&self.to_dtype(lane) - &target.to_dtype(lane))
            .square()
            .mean()
    }
}

/// `grad`, a formula of several operations if it is recorded, in the type that operations compute in and
/// rounded at the end, not after each of them. Without a graph it has a kernel that does the same.
fn rounded_once(x: &Tensor, y: &Tensor, g: &Tensor, grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor) -> Tensor {
    if NO_GRAD.get() || x.dtype() == x.float_lane() {
        return grad(x, y, g);
    }
    grad(&x.to_float(), &y.to_float(), &g.to_float()).to_dtype(x.dtype())
}

/// Gradients of the operands of [`Tensor::mm`], in their types.
fn product_grads(x: &[Tensor], g: &Tensor, ta: bool, tb: bool) -> Vec<Option<Tensor>> {
    let (a, b) = (&x[0], &x[1]);
    let ga = a.0.requires_grad.then(|| {
        let ga = if ta { b.mm(g, tb, true) } else { g.mm(b, false, !tb) };
        ga.to_dtype(a.dtype())
    });
    let gb = b.0.requires_grad.then(|| {
        let gb = if tb { g.mm(a, true, ta) } else { a.mm(g, !ta, false) };
        gb.to_dtype(b.dtype())
    });
    vec![ga, gb]
}

fn argmax_rows<T: PartialOrd>(values: &[T], n: usize) -> Vec<usize> {
    let best = |r: &[T]| (0..n).fold(0, |best, i| if r[i] > r[best] { i } else { best });
    values.chunks(n).map(best).collect()
}

/// A view of elements of `dtype`, which take one or two words, as backends count it.
fn in_words(view: &View, dtype: DType) -> View {
    let mut view = view.clone();
    if dtype.bits() == Some(64) {
        view.offset *= 2;
        view.strides.iter_mut().for_each(|s| *s *= 2);
        view.sizes.push(2);
        view.strides.push(1);
    }
    view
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
    ($second:ident, $trait:ident, $method:ident, $op:expr, $grad:expr, $scalar:expr) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                self.binary_rule::<$second>(rhs, $op, $grad)
            }
        }
        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(mut self, mut rhs: Tensor) -> Tensor {
                if let Some(y) = self.binary_in_place(&rhs, $op) {
                    return y;
                }
                if matches!($op, Binary::Add | Binary::Mul)
                    && let Some(y) = rhs.binary_in_place(&self, $op)
                {
                    return y;
                }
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
    TWICE,
    Add,
    add,
    Binary::Add,
    |_, _, _, g| [Some(g.clone()), Some(g.clone())],
    |a, c| a.add_scalar(c)
);
operator!(
    TWICE,
    Sub,
    sub,
    Binary::Sub,
    |_, _, _, g| [Some(g.clone()), Some(g.neg())],
    |a, c| a.add_scalar(-c)
);
operator!(
    TWICE,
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
    TWICE,
    Div,
    div,
    Binary::Div,
    |a, b, y, g| [
        a.0.requires_grad.then(|| g / b),
        b.0.requires_grad.then(|| (g * y).neg() / b.clone())
    ],
    |a, c| a.div_scalar(c)
);
