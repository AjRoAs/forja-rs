//! The operation set a device has to implement.
//!
//! Buffers are dense `f32` arrays. Shapes live in [`crate::Tensor`]; a backend only sees
//! lengths, strides and views.

#[cfg(feature = "npu")]
pub mod coreml;
pub mod cpu;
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
    /// 1 where equal, else 0.
    Eq,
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
    /// The unfolded windows as an `[n lh lw, c kh kw]` matrix over the `[n, c, h, w]` input.
    pub fn patches(&self) -> Grid {
        let (h, w, s) = (self.h, self.w, self.stride);
        Grid {
            offset: 0,
            rows: vec![(self.n, self.c * h * w), (self.lh(), s * w), (self.lw(), s)],
            cols: vec![(self.c, h * w), (self.kh, w), (self.kw, 1)],
        }
    }
}

/// A matrix laid over a buffer through strided axes, outermost first: element `(i, j)` is at
/// `offset` plus the strides of the digits of `i` over `rows` and of `j` over `cols`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid {
    pub offset: usize,
    /// `(size, stride)` pairs.
    pub rows: Vec<(usize, usize)>,
    pub cols: Vec<(usize, usize)>,
}

impl Grid {
    /// A dense row-major matrix.
    pub fn dense(rows: usize, cols: usize) -> Grid {
        Grid {
            offset: 0,
            rows: vec![(rows, cols)],
            cols: vec![(cols, 1)],
        }
    }
    pub fn height(&self) -> usize {
        self.rows.iter().map(|a| a.0).product()
    }
    pub fn width(&self) -> usize {
        self.cols.iter().map(|a| a.0).product()
    }
    pub fn transposed(&self) -> Grid {
        Grid {
            offset: self.offset,
            rows: self.cols.clone(),
            cols: self.rows.clone(),
        }
    }
    /// The elements in row-major order.
    pub fn view(&self) -> View {
        let axes = self.rows.iter().chain(&self.cols);
        View {
            offset: self.offset,
            sizes: axes.clone().map(|a| a.0).collect(),
            strides: axes.map(|a| a.1).collect(),
        }
    }
    /// Whether the grid is a whole dense row-major buffer.
    pub fn is_dense(&self) -> bool {
        let v = self.view();
        let (sizes, [strides]) = collapse(&v.sizes, [&v.strides]);
        self.offset == 0 && sizes.len() == 1 && strides[0] == 1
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
    fn upload(&self, data: Vec<f32>) -> Buf;
    /// Waits for pending work and copies the buffer to the host.
    fn download(&self, a: &Buf, len: usize) -> Vec<f32>;

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf;
    /// Broadcasting is expressed with zero strides.
    fn binary(
        &self,
        op: Binary,
        a: &Buf,
        b: &Buf,
        shape: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Buf;
    /// Reduces the middle axis of `[outer, n, inner]`.
    fn reduce(&self, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf;
    /// Copies a view into a dense buffer.
    fn gather(&self, a: &Buf, view: &View) -> Buf;
    /// Writes a dense buffer through a non-overlapping view into `len` zeros.
    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf;
    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf;
    /// Product of two matrices read through grids, written through `out` into a new buffer of
    /// `len` elements; parts of it that `out` misses are zero. Without an override it copies the
    /// operands that are not plain or transposed matrices, and then the result.
    fn matmul_grid(&self, a: &Buf, ga: &Grid, b: &Buf, gb: &Grid, out: &Grid, len: usize) -> Buf {
        let operand = |buf: &Buf, g: &Grid| {
            if g.is_dense() {
                (buf.clone(), false)
            } else if g.transposed().is_dense() {
                (buf.clone(), true)
            } else {
                (self.gather(buf, &g.view()), false)
            }
        };
        let ((a, ta), (b, tb)) = (operand(a, ga), operand(b, gb));
        let d = MatMul {
            batch: 1,
            m: ga.height(),
            k: ga.width(),
            n: gb.width(),
            ta,
            tb,
        };
        let c = self.matmul(&a, &b, d);
        if out.is_dense() && len == d.m * d.n {
            c
        } else {
            self.scatter(&c, &out.view(), len)
        }
    }
    /// Rows `idx` of an `[_, width]` matrix.
    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf;
    /// Adjoint of [`Backend::select`]: adds row `i` of `a` to row `idx[i]` of a `[rows, width]` zero matrix.
    fn select_add(&self, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf;
    /// Adjoint of the sliding-window view: sums overlapping windows back into `[n, c, h, w]`.
    fn fold(&self, a: &Buf, w: Windows) -> Buf;

    /// Softmax, or its logarithm, over the middle axis of `[outer, n, inner]` in one pass.
    /// `None` makes the caller build it from the operations above.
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
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn split_inner(d: &MatMul) -> (usize, usize) {
    const MIN_ITEMS: usize = 8192;
    const MIN_PART: usize = 64;
    let items = (d.batch * d.m.div_ceil(4) * d.n.div_ceil(4)).max(1);
    let parts = (MIN_ITEMS / items).clamp(1, d.k.div_ceil(MIN_PART).max(1));
    (parts, d.k.div_ceil(parts))
}

/// Rounds a buffer size up so that released buffers fit later requests.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn size_class(bytes: u64) -> u64 {
    let top = bytes.max(256).next_power_of_two();
    let mid = top / 4 * 3;
    if bytes <= mid { mid } else { top }
}
