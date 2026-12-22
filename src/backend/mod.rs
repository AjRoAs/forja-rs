//! The operation set a device has to implement.
//!
//! A buffer is an array of 32-bit words. Most hold one `f32` or `i32` per word, the types that
//! operations compute in; the other [`DType`]s are packed, little-endian, with the last word padded.
//! Shapes and types live in [`crate::Tensor`]: a backend sees lengths, strides and views, and is told
//! the type where it matters. Operations without one work on `f32`, and those that only move
//! elements (`gather`, `scatter`, `select`) on words.

#[cfg(feature = "npu")]
pub mod coreml;
pub mod cpu;
mod cpu_packed;
#[cfg(any(feature = "native", feature = "npu"))]
mod dynlib;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "native")]
pub mod native;
#[cfg(feature = "npu")]
pub mod npu;
#[cfg(feature = "npu")]
pub mod offload;
#[cfg(feature = "npu")]
pub mod openvino;
#[cfg(feature = "npu")]
pub mod qnn;
#[cfg(all(feature = "npu", target_os = "linux", target_arch = "x86_64"))]
pub mod xdna;

use crate::DType;
use std::any::Any;
use std::sync::Arc;

pub type Buf = Arc<dyn Any + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    Neg,
    Exp,
    Ln,
    Sqrt,
    Abs,
    Tanh,
    Sigmoid,
    Relu,
    /// 1 where x > 0, else 0.
    Step,
    /// Tanh approximation of GELU.
    Gelu,
    GeluGrad,
    AddScalar(f32),
    MulScalar(f32),
    /// x^c for x >= 0.
    PowScalar(f32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    /// 1 where equal, else 0. The same for the next two.
    Eq,
    Lt,
    Le,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduce {
    Sum,
    Max,
}

/// A strided window over a buffer: element `i` is at `offset + sum(i[d] * strides[d])`.
#[derive(Clone, Debug)]
pub struct View {
    pub offset: usize,
    pub sizes: Vec<usize>,
    pub strides: Vec<usize>,
}

impl View {
    pub fn len(&self) -> usize {
        self.sizes.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Batched product `C[b] = op(A[b]) op(B[b])`, with `C[b]` of `m x n` and `k` the inner size.
#[derive(Clone, Copy, Debug)]
pub struct MatMul {
    pub batch: usize,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub ta: bool,
    pub tb: bool,
}

/// 2-D sliding windows. The unfolded layout is `[n, lh, lw, c, kh, kw]`.
#[derive(Clone, Copy, Debug)]
pub struct Windows {
    pub n: usize,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: usize,
}

impl Windows {
    pub fn lh(&self) -> usize {
        (self.h - self.kh) / self.stride + 1
    }
    pub fn lw(&self) -> usize {
        (self.w - self.kw) / self.stride + 1
    }
}

/// 2-D cross-correlation of `[n, c, h, w]` with `[out, c, kh, kw]`, zero padded on all four sides.
#[derive(Clone, Copy, Debug)]
pub struct Conv {
    pub n: usize,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub out: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: usize,
    pub padding: usize,
}

impl Conv {
    pub fn lh(&self) -> usize {
        (self.h + 2 * self.padding - self.kh) / self.stride + 1
    }
    pub fn lw(&self) -> usize {
        (self.w + 2 * self.padding - self.kw) / self.stride + 1
    }
}

pub trait Backend: Send + Sync {
    fn name(&self) -> String;
    fn upload(&self, words: Vec<u32>) -> Buf;
    /// Waits for pending work and copies the first `words` words to the host.
    fn download(&self, a: &Buf, words: usize) -> Vec<u32>;
    /// Converts `len` elements. One of the types is `F32` or `I32` and the other is stored in it:
    /// `F16`, `BF16` and the quantized types in `F32`, `U8` and `Bool` in `I32`. Also between
    /// `F32` and `I32`, truncating. Never to a quantized type.
    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf;

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf;
    /// On `F32` or `I32`, which `ty` tells, with a result of the same type. There is no integer
    /// `Div`, and integers wrap around. Broadcasting is expressed with zero strides.
    #[allow(clippy::too_many_arguments)]
    fn binary(
        &self,
        ty: DType,
        op: Binary,
        a: &Buf,
        b: &Buf,
        shape: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Buf;
    /// Reduces the middle axis of `[outer, n, inner]`, of `F32` or `I32`.
    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf;
    /// Copies a view into a dense buffer.
    fn gather(&self, a: &Buf, view: &View) -> Buf;
    /// Writes a dense buffer through a non-overlapping view into `len` zeros.
    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf;
    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf;
    /// Rows `idx` of an `[_, width]` matrix.
    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf;
    /// Adjoint of [`Backend::select`]: adds row `i` of `a` to row `idx[i]` of a `[rows, width]` zero matrix.
    fn select_add(&self, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf;
    /// Adjoint of the sliding-window view: sums overlapping windows back into `[n, c, h, w]`.
    fn fold(&self, a: &Buf, w: Windows) -> Buf;

    /// `A W^T` for `A` of `m x k` in `F32` and `W` of `n x k` stored as `ty`: `F16`, `BF16` or a
    /// quantized type, whose rows are whole blocks. `None` makes the caller widen `W` first.
    fn matmul_packed(&self, _a: &Buf, _w: &Buf, _ty: DType, _mkn: [usize; 3]) -> Option<Buf> {
        None
    }
    /// Softmax, or its logarithm, over the middle axis of `[outer, n, inner]` in one pass.
    /// `None` makes the caller build it from the required operations.
    fn softmax(
        &self,
        _a: &Buf,
        _outer: usize,
        _n: usize,
        _inner: usize,
        _log: bool,
    ) -> Option<Buf> {
        None
    }
    /// Convolution as `[n, out, lh, lw]` in one pass. `None` as for [`Backend::softmax`].
    fn conv2d(&self, _x: &Buf, _weight: &Buf, _c: Conv) -> Option<Buf> {
        None
    }
    /// Gradient of [`Backend::conv2d`] with respect to the input, as `[n, c, h, w]`, from the
    /// `[n, out, lh, lw]` gradient of the output. `None` as for [`Backend::softmax`].
    fn conv2d_input_grad(&self, _g: &Buf, _weight: &Buf, _c: Conv) -> Option<Buf> {
        None
    }
    /// Gradient of [`Backend::conv2d`] with respect to the kernel, as `[out, c, kh, kw]`.
    fn conv2d_weight_grad(&self, _g: &Buf, _x: &Buf, _c: Conv) -> Option<Buf> {
        None
    }
    /// Maximum of every `kh x kw` window of every channel, as `[n, c, lh, lw]`. A backend that
    /// returns it must also return [`Backend::max_pool2d_grad`].
    fn max_pool2d(&self, _x: &Buf, _w: Windows) -> Option<Buf> {
        None
    }
    /// Gradient of [`Backend::max_pool2d`] from its input `x`, its output `y` and the gradient
    /// `g` of the output. Elements tied for the maximum share the gradient evenly.
    fn max_pool2d_grad(&self, _x: &Buf, _y: &Buf, _g: &Buf, _w: Windows) -> Option<Buf> {
        None
    }
}

/// Drops unit axes and merges axes that are contiguous in every stride set.
pub(crate) fn collapse<const S: usize>(
    sizes: &[usize],
    strides: [&[usize]; S],
) -> (Vec<usize>, [Vec<usize>; S]) {
    let mut out_sizes: Vec<usize> = Vec::new();
    let mut out: [Vec<usize>; S] = std::array::from_fn(|_| Vec::new());
    for (d, &size) in sizes.iter().enumerate() {
        if size == 1 {
            continue;
        }
        let merge = !out_sizes.is_empty()
            && (0..S).all(|s| *out[s].last().unwrap() == strides[s][d] * size);
        if merge {
            *out_sizes.last_mut().unwrap() *= size;
            for s in 0..S {
                *out[s].last_mut().unwrap() = strides[s][d];
            }
        } else {
            out_sizes.push(size);
            for s in 0..S {
                out[s].push(strides[s][d]);
            }
        }
    }
    if out_sizes.is_empty() {
        out_sizes.push(1);
        out.iter_mut().for_each(|o| o.push(0));
    }
    (out_sizes, out)
}

/// Groups `idx` by destination row: `(starts, order)` with `starts.len() == rows + 1`.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn group_rows(idx: &[u32], rows: usize) -> (Vec<u32>, Vec<u32>) {
    let mut starts = vec![0u32; rows + 1];
    for &i in idx {
        starts[i as usize + 1] += 1;
    }
    for r in 0..rows {
        starts[r + 1] += starts[r];
    }
    let mut next = starts.clone();
    let mut order = vec![0u32; idx.len()];
    for (pos, &i) in idx.iter().enumerate() {
        order[next[i as usize] as usize] = pos as u32;
        next[i as usize] += 1;
    }
    (starts, order)
}

/// Neighbours folded by one pass of a GPU tree reduction, which also keeps sums accurate.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) const REDUCE_FAN: usize = 64;

/// How a GPU cuts the inner axis of a product: `(parts, inner size of each part)`.
///
/// Every work item owns a 4x4 block of the output. A small output with a long inner axis (the
/// weight gradient of a convolution) would leave the GPU idle, so the axis is then cut into parts
/// that run in parallel and are summed afterwards.
#[cfg(feature = "gpu")]
pub(crate) fn split_inner(d: &MatMul) -> (usize, usize) {
    const MIN_ITEMS: usize = 8192;
    const MIN_PART: usize = 64;
    let items = (d.batch * d.m.div_ceil(4) * d.n.div_ceil(4)).max(1);
    let parts = (MIN_ITEMS / items).clamp(1, d.k.div_ceil(MIN_PART).max(1));
    (parts, d.k.div_ceil(parts))
}

/// Whether a GPU should widen `weights` packed values and use its plain product for `m` rows of
/// activations: the kernels for packed ones unpack them again every 4 rows. Where memory is slow,
/// as it is for integrated GPUs, that costs less than reading the wide copy. Never when the copy
/// would take more than 256 MiB, since the type was chosen to save memory.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn widen_packed(ty: DType, m: usize, weights: usize, slow_memory: bool) -> bool {
    let rows = match (slow_memory, ty.is_quantized()) {
        (true, _) => 32,
        (false, true) => 8,
        (false, false) => 16,
    };
    m > rows && weights <= 1 << 26
}

/// Rounds a buffer size up so that released buffers fit later requests.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn size_class(bytes: u64) -> u64 {
    let top = bytes.max(256).next_power_of_two();
    let mid = top / 4 * 3;
    if bytes <= mid { mid } else { top }
}
