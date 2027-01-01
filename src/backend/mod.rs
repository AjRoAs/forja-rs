//! The operation set a device has to implement.
//!
//! A buffer is an array of 32-bit words. Most hold one `f32` or `i32` per word, the types that
//! operations compute in; the other [`DType`]s are packed, little-endian, with the last word padded.
//! Shapes and types live in [`crate::Tensor`]: a backend sees lengths, strides and views, and is told
//! the type where it matters. Operations without one work on `f32`, and those that only move
//! elements (`gather`, `scatter`, `select`) on words.

#[cfg(feature = "npu")]
pub mod coral;
#[cfg(feature = "npu")]
pub mod coreml;
pub mod aggregate;
pub(crate) mod blocks;
pub(crate) mod flags;
#[cfg(feature = "std")]
#[cfg_attr(not(any(feature = "native", feature = "gpu")), allow(dead_code))]
pub mod cache;
pub mod cpu;
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
pub(crate) mod cpu_blocked;
#[cfg(all(target_arch = "x86_64", feature = "std"))]
mod cpu_brain;
mod cpu_float;
mod cpu_packed;
mod cpu_recurrent;
mod cpu_registers;
pub mod choice;
pub(crate) mod activations;
pub mod curve;
mod cpu_vector;
#[cfg(any(feature = "native", feature = "npu"))]
pub(crate) mod dynlib;
pub(crate) mod elements;
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) mod factor;
pub(crate) mod fft;
pub mod halves;
pub(crate) mod movement;
pub(crate) mod window;
pub(crate) mod optimize;
pub(crate) mod paired;
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) mod small_product;
#[cfg(feature = "std")]
#[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
pub mod fusion;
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
#[cfg(any(feature = "gpu", feature = "native"))]
mod planar;
#[cfg(any(feature = "gpu", feature = "native"))]
mod winograd;
#[cfg(feature = "npu")]
pub mod qnn;
pub(crate) mod integer;
pub(crate) mod random;
pub(crate) mod sequences;
#[cfg(feature = "std")]
mod known;
#[cfg(feature = "std")]
pub(crate) mod shard;
pub(crate) mod simd;
pub(crate) mod threads;
#[cfg(any(feature = "gpu", feature = "native"))]
mod vectors;
#[cfg(all(feature = "webgl", target_arch = "wasm32", not(target_feature = "atomics")))]
pub mod webgl;
#[cfg(all(feature = "npu", target_os = "linux", target_arch = "x86_64"))]
pub mod xdna;

use std::prelude::v1::*;
use crate::{DType, Result};
use std::any::Any;
#[cfg(any(feature = "gpu", feature = "native"))]
use std::collections::HashMap;
use std::sync::Arc;

pub use aggregate::{Aggregate, Statistic};
pub use crate::failure::fail;
pub use choice::Relation;
pub use curve::{Bent, Curve, Pair};
pub use halves::Small;
pub use optimize::Step;
#[cfg(feature = "std")]
pub use crate::failure::caught;
#[cfg(feature = "std")]
pub use known::{KnownKernel, known_kernel};

/// A buffer of a device. Only the backend that made it knows what is inside; cloning shares it.
pub type Buf = Arc<dyn Any + Send + Sync>;

/// What [`Backend::download_async`] returns. It does not borrow the backend or the buffer.
pub type Download = std::pin::Pin<Box<dyn Future<Output = Result<Vec<u32>>> + Send>>;

/// The operations of [`Backend::unary`], element by element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    /// `-x`.
    Neg,
    /// `e^x`.
    Exp,
    /// The natural logarithm.
    Ln,
    /// The square root.
    Sqrt,
    /// The absolute value.
    Abs,
    /// The hyperbolic tangent.
    Tanh,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// `max(x, 0)`.
    Relu,
    /// 1 where x > 0, else 0.
    Step,
    /// Tanh approximation of GELU.
    Gelu,
    /// The derivative of `Gelu`.
    GeluGrad,
    /// `x + c`.
    AddScalar(f32),
    /// `x * c`.
    MulScalar(f32),
    /// x^c for x >= 0.
    PowScalar(f32),
    /// The sine, in radians.
    Sin,
    /// The cosine, in radians.
    Cos,
    /// The error function, to about 1e-7.
    Erf,
    /// `1 - erf(x)`, with full relative precision where it is small.
    Erfc,
    /// The largest integer that is not above `x`.
    Floor,
}

// Only generated and GPU kernels number the operations.
#[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
impl Unary {
    /// Its number in the kernels, and the constant it carries.
    pub(crate) fn code(self) -> (usize, Option<f32>) {
        match self {
            Unary::Neg => (0, None),
            Unary::Exp => (1, None),
            Unary::Ln => (2, None),
            Unary::Sqrt => (3, None),
            Unary::Abs => (4, None),
            Unary::Tanh => (5, None),
            Unary::Sigmoid => (6, None),
            Unary::Relu => (7, None),
            Unary::Step => (8, None),
            Unary::Gelu => (9, None),
            Unary::GeluGrad => (10, None),
            Unary::AddScalar(c) => (11, Some(c)),
            Unary::MulScalar(c) => (12, Some(c)),
            Unary::PowScalar(c) => (13, Some(c)),
            Unary::Sin => (14, None),
            Unary::Cos => (15, None),
            Unary::Erf => (16, None),
            Unary::Floor => (17, None),
            Unary::Erfc => (18, None),
        }
    }
}

/// The operations of [`Backend::binary`], element by element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `a / b`.
    Div,
    /// 1 where equal, else 0. The same for the next two.
    Eq,
    /// 1 where `a < b`, else 0.
    Lt,
    /// 1 where `a <= b`, else 0.
    Le,
    /// The larger one, or NaN if either is. The same for `Min`.
    Max,
    /// The smaller one, or NaN if either is.
    Min,
    /// `x^y` as C's `powf`: a negative base needs a whole exponent. Integers wrap around, and with
    /// a negative exponent the result is truncated, 0 for a base of 0.
    Pow,
    /// `x` where `y` is not 0, else 0, also when `x` is infinite or NaN: what selecting by a mask
    /// is built on.
    Keep,
    /// The angle of the point `(y, x)`, given `y` first, in `[-pi, pi]`. Not on integers.
    Atan2,
    /// The exact remainder of the division truncated toward zero, with the sign of `x`: C's
    /// `fmod`. An integer divided by 0 leaves 0.
    Rem,
    /// Bitwise, only on integers, as the next four.
    And,
    /// Bitwise or.
    Or,
    /// Bitwise exclusive or.
    Xor,
    /// `x` shifted left by `y` bits. 0 if `y` is not in `0..32`.
    Shl,
    /// The same to the right, copying the sign bit: a shift out of range leaves 0 or -1.
    Shr,
    /// The quotient rounded toward zero, only of `I32`: 0 for a divisor of 0, and that of the
    /// least number by -1 wraps around.
    Quotient,
    /// The remainder with the sign of `y`, only of `I32`: 0 for a divisor of 0.
    Modulo,
}

/// What [`Backend::reduce`] computes of a line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduce {
    /// The sum.
    Sum,
    /// NaN if any element is, as `Min`.
    Max,
    /// The smallest element, or NaN if any is.
    Min,
    /// The product.
    Prod,
}

impl Reduce {
    /// What reducing no `F32` element gives.
    pub fn identity(self) -> f32 {
        match self {
            Reduce::Sum => 0.0,
            Reduce::Max => f32::NEG_INFINITY,
            Reduce::Min => f32::INFINITY,
            Reduce::Prod => 1.0,
        }
    }
}

/// What [`Backend::scan`] accumulates. All are associative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accumulate {
    /// The sum so far.
    Sum,
    /// The product so far.
    Prod,
    /// `ln(e^a + e^b)`, only on floats.
    LogSumExp,
}

/// What [`Backend::scan`] runs along: the middle axis of `[outer, n, inner]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scan {
    /// A type the backend computes in.
    pub ty: DType,
    /// What to accumulate.
    pub op: Accumulate,
    /// The product of the sizes before the axis.
    pub outer: usize,
    /// The size of the axis.
    pub n: usize,
    /// The product of the sizes after the axis.
    pub inner: usize,
    /// Leaves each element out of its own result, so that the first one is what no element gives.
    pub exclusive: bool,
    /// From the last element to the first.
    pub reverse: bool,
}

/// What [`Backend::sort`] gives of each of `lines` lines of `n` elements: from place `first` of the
/// sorted line on, `count` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sort {
    /// `F32`, `I32` or `U32`.
    pub ty: DType,
    /// How many lines there are.
    pub lines: usize,
    /// Elements of a line.
    pub n: usize,
    /// The first place of the sorted line to give.
    pub first: usize,
    /// How many places to give.
    pub count: usize,
    /// From the largest to the smallest.
    pub descending: bool,
}

/// A strided window over a buffer: element `i` is at `offset + sum(i[d] * strides[d])`.
#[derive(Clone, Debug)]
pub struct View {
    /// Where element 0 is, in elements of the buffer.
    pub offset: usize,
    /// The size of every axis.
    pub sizes: Vec<usize>,
    /// Elements of the buffer from one position of an axis to the next. 0 repeats.
    pub strides: Vec<usize>,
}

impl View {
    /// All of a buffer of `len` elements.
    pub fn whole(len: usize) -> View {
        View { offset: 0, sizes: vec![len], strides: vec![1] }
    }
    /// Elements that it gives, repeated ones included.
    pub fn len(&self) -> usize {
        self.sizes.iter().product()
    }
    /// Whether it gives no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Whether the window is all of a dense buffer of `len` elements, in order.
    pub(crate) fn is_whole(&self, len: usize) -> bool {
        let mut next = 1;
        self.offset == 0
            && self.len() == len
            && self.sizes.iter().zip(&self.strides).rev().all(|(&n, &s)| {
                let dense = n == 1 || s == next;
                next *= n;
                dense
            })
    }
    /// The window in words of `per` elements, if it is made of whole ones: a run that starts at a word,
    /// or lines of whole words that all start at one.
    pub(crate) fn in_whole_words(&self, per: usize) -> Option<View> {
        if let Some(run) = self.run_of_words(per) {
            return Some(run);
        }
        let mut axes: Vec<(usize, usize)> =
            self.sizes.iter().copied().zip(self.strides.iter().copied()).filter(|a| a.0 != 1).collect();
        let last = axes.pop().filter(|&(n, s)| s == 1 && n.is_multiple_of(per))?;
        let whole = self.offset.is_multiple_of(per) && axes.iter().all(|a| a.1.is_multiple_of(per));
        if !whole || self.is_empty() {
            return None;
        }
        let (mut sizes, mut strides): (Vec<usize>, Vec<usize>) = axes.iter().map(|&(n, s)| (n, s / per)).unzip();
        sizes.push(last.0 / per);
        strides.push(1);
        Some(View { offset: self.offset / per, sizes, strides })
    }
    /// The window in words of `per` elements, if it is a run of elements that starts at a word.
    fn run_of_words(&self, per: usize) -> Option<View> {
        let run = View { offset: 0, ..self.clone() }.is_whole(self.len());
        (run && !self.is_empty() && self.offset.is_multiple_of(per)).then(|| View {
            offset: self.offset / per,
            sizes: vec![self.len().div_ceil(per)],
            strides: vec![1],
        })
    }
}

/// Batched product `C[b] = op(A[b]) op(B[b])`, with `C[b]` of `m x n` and `k` the inner size.
#[derive(Clone, Copy, Debug)]
pub struct MatMul {
    /// How many products.
    pub batch: usize,
    /// Rows of the result.
    pub m: usize,
    /// The inner size: columns of `op(A)` and rows of `op(B)`.
    pub k: usize,
    /// Columns of the result.
    pub n: usize,
    /// Whether `op(A)` is `A` transposed.
    pub ta: bool,
    /// Whether `op(B)` is `B` transposed.
    pub tb: bool,
}

/// 2-D sliding windows. The unfolded layout is `[n, lh, lw, c, kh, kw]`.
#[derive(Clone, Copy, Debug)]
pub struct Windows {
    /// Images.
    pub n: usize,
    /// Channels.
    pub c: usize,
    /// Height of an image.
    pub h: usize,
    /// Width of an image.
    pub w: usize,
    /// Height of a window.
    pub kh: usize,
    /// Width of a window.
    pub kw: usize,
    /// From one window to the next, on both axes.
    pub stride: usize,
}

impl Windows {
    /// Windows along the height.
    pub fn lh(&self) -> usize {
        (self.h - self.kh) / self.stride + 1
    }
    /// Windows along the width.
    pub fn lw(&self) -> usize {
        (self.w - self.kw) / self.stride + 1
    }
}

/// Sliding windows over the spatial axes of `[n, c, d0, d1, d2]`. Fewer spatial axes are leading
/// ones of size 1. Window `l` starts at `l * stride` and takes every `dilation`-th element. The
/// unfolded layout is `[n, l0, l1, l2, c, k0, k1, k2]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fold {
    /// Size of the batch.
    pub n: usize,
    /// Channels.
    pub c: usize,
    /// Size of the input along each spatial axis.
    pub size: [usize; 3],
    /// Size of a window.
    pub kernel: [usize; 3],
    /// From one window to the next.
    pub stride: [usize; 3],
    /// From one element of a window to the next.
    pub dilation: [usize; 3],
}

impl Fold {
    /// Windows along each axis.
    pub fn windows(&self) -> [usize; 3] {
        std::array::from_fn(|d| {
            let span = self.dilation[d] * (self.kernel[d] - 1) + 1;
            (self.size[d] - span) / self.stride[d] + 1
        })
    }
    /// Elements of the unfolded buffer.
    pub fn unfolded_len(&self) -> usize {
        let [l0, l1, l2] = self.windows();
        let [k0, k1, k2] = self.kernel;
        self.n * l0 * l1 * l2 * self.c * k0 * k1 * k2
    }
    /// Elements of the image.
    pub fn len(&self) -> usize {
        self.n * self.c * self.size.iter().product::<usize>()
    }
    /// Whether the folded buffer has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Which pass of [`Backend::depthwise`], [`Backend::convolve`] or [`Backend::conv`]: its inputs and
/// output, with the geometry of a [`Fold`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pass {
    /// Image `[n, c, *size]` and kernel `[c, *kernel]` to `[n, c, *windows]`. For `convolve` the
    /// kernel is `[out, c / groups, *kernel]` and the output has `out` channels.
    Forward,
    /// Output gradient `[n, c, *windows]` and kernel to the image gradient `[n, c, *size]`.
    InputGrad,
    /// Output gradient and image to the kernel gradient `[c, *kernel]`.
    WeightGrad,
}

/// A cross-correlation over up to three spatial axes, unused ones first and of size 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Convolution {
    /// Size of the batch.
    pub n: usize,
    /// Channels of the input.
    pub c: usize,
    /// Channels of the output.
    pub out: usize,
    /// Divides `c` and `out`.
    pub groups: usize,
    /// Size of the input along each spatial axis, without padding.
    pub size: [usize; 3],
    /// Size of the kernel.
    pub kernel: [usize; 3],
    /// From one output to the next, in the input.
    pub stride: [usize; 3],
    /// From one element of the kernel to the next, in the input.
    pub dilation: [usize; 3],
    /// Zeros before and after each axis.
    pub padding: [(usize, usize); 3],
}

impl Convolution {
    /// The image with its padding.
    pub fn padded(&self) -> [usize; 3] {
        std::array::from_fn(|d| self.size[d] + self.padding[d].0 + self.padding[d].1)
    }
    /// Outputs along each axis, or `None` if the kernel does not fit.
    pub fn windows(&self) -> Option<[usize; 3]> {
        let size = self.padded();
        let mut out = [0; 3];
        for d in 0..3 {
            let span = self.dilation[d] * self.kernel[d].checked_sub(1)?;
            out[d] = size[d].checked_sub(span + 1)?.checked_div(self.stride[d])? + 1;
        }
        Some(out)
    }
    /// Whether the kernel fits, the groups divide the channels and nothing is empty.
    pub(crate) fn fits(&self) -> bool {
        let groups = self.groups > 0 && self.c.is_multiple_of(self.groups) && self.out.is_multiple_of(self.groups);
        let sizes = [self.n, self.c, self.out].into_iter().chain(self.size).chain(self.kernel).chain(self.dilation);
        groups && sizes.min() > Some(0) && self.windows().is_some()
    }
    /// Weights of a filter.
    pub(crate) fn taps(&self) -> usize {
        self.c / self.groups * self.kernel.iter().product::<usize>()
    }
    /// Outputs of a channel.
    #[cfg(any(feature = "gpu", feature = "native", all(feature = "std", target_arch = "x86_64")))]
    pub(crate) fn plane(&self) -> usize {
        self.windows().map_or(0, |w| w.iter().product())
    }
    /// Products of a pass, each with its sum.
    #[cfg(any(feature = "gpu", feature = "native", all(feature = "std", target_arch = "x86_64")))]
    pub(crate) fn products(&self) -> usize {
        self.n * self.out * self.plane() * self.taps()
    }
    /// Whether matrix units gain more than it costs to copy the windows, which takes as many passes
    /// over the image as the kernel has positions. From sweeps on an RTX 5060 Ti and a Radeon 880M.
    #[cfg(any(feature = "gpu", feature = "native"))]
    pub(crate) fn worth_copying(&self) -> bool {
        self.groups == 1 && self.kernel.iter().product::<usize>() <= 9
    }
    /// 3x3 without stride or dilation, which the method of Winograd computes in `F32` sooner than
    /// most matrix units.
    #[cfg(any(feature = "gpu", feature = "native"))]
    pub(crate) fn plain_3x3(&self) -> bool {
        self.kernel == [1, 3, 3] && self.stride == [1; 3] && self.dilation == [1; 3]
    }
    /// What a kernel that copies windows has to know: the sizes of the image, the kernel and the
    /// result, stride, dilation and the padding before each axis. That after it only decides how
    /// many windows there are.
    #[cfg(any(feature = "gpu", feature = "native"))]
    pub(crate) fn axes(&self) -> Option<[usize; 18]> {
        let before = self.padding.map(|p| p.0);
        let axes = [self.size, self.kernel, self.windows()?, self.stride, self.dilation, before];
        Some(std::array::from_fn(|i| axes[i / 3][i % 3]))
    }
    /// That of an image that already has its padding.
    #[cfg(feature = "native")]
    pub(crate) fn unpadded(f: Fold, out: usize, groups: usize) -> Convolution {
        let Fold { n, c, size, kernel, stride, dilation } = f;
        Convolution { n, c, out, groups, size, kernel, stride, dilation, padding: [(0, 0); 3] }
    }
    /// The same over an image that already has its padding.
    #[cfg(feature = "native")]
    pub(crate) fn fold(&self) -> Fold {
        let Convolution { n, c, kernel, stride, dilation, .. } = *self;
        Fold { n, c, size: self.padded(), kernel, stride, dilation }
    }
    /// Operations and bytes of any of its passes, for a profile.
    pub(crate) fn work(&self) -> [usize; 2] {
        let [image, kernels, result] = self.lens();
        [2 * result * (kernels / self.out.max(1)), 4 * (image + kernels + result)]
    }
    /// Elements of the image, of the kernels and of the result.
    pub fn lens(&self) -> [usize; 3] {
        let all = |v: [usize; 3]| v.iter().product::<usize>();
        [
            self.n * self.c * all(self.size),
            self.out * (self.c / self.groups) * all(self.kernel),
            self.n * self.out * self.windows().map_or(0, all),
        ]
    }
}

impl From<Conv> for Convolution {
    fn from(c: Conv) -> Convolution {
        Convolution {
            n: c.n,
            c: c.c,
            out: c.out,
            groups: 1,
            size: [1, c.h, c.w],
            kernel: [1, c.kh, c.kw],
            stride: [1, c.stride, c.stride],
            dilation: [1; 3],
            padding: [(0, 0), (c.padding, c.padding), (c.padding, c.padding)],
        }
    }
}

/// What every position of an axis of the result of [`Backend::resample`] adds up: a run of `taps`
/// positions of the input from `first` on, by their weights. A weight of 0 reads nothing, also past
/// the end of the input.
#[derive(Clone, Debug, PartialEq)]
pub struct Taps {
    /// Length of the axis in the input.
    pub input: usize,
    /// The first position of the input that each output reads.
    pub first: Vec<u32>,
    /// How many positions each output reads.
    pub taps: usize,
    /// `[first.len(), taps]`.
    pub weights: Vec<f32>,
}

impl Taps {
    /// Every position by itself.
    pub(crate) fn same(n: usize) -> Taps {
        Taps { input: n, first: (0..n as u32).collect(), taps: 1, weights: vec![1.0; n] }
    }

    /// Whether every output adds up so many values on both axes that GPUs with slow memory want a
    /// pass for each: the work items of a single one read far apart. For 7x7 averages of 224x224,
    /// 6.4 ms instead of 23.5 on a Radeon 880M with HIP; on an RTX 5060 Ti with CUDA, 1.3 instead
    /// of 0.7.
    #[cfg(any(feature = "gpu", feature = "native"))]
    pub(crate) fn are_wide([down, across]: [&Taps; 2]) -> bool {
        down.taps > 1 && across.taps > 1 && down.taps * across.taps >= 64
    }
}

/// The scale and shift that [`Backend::normalize_scaled`] applies: element `e` of the whole tensor
/// takes those of channel `e / inner % channels`.
#[derive(Clone, Copy)]
pub struct Scaling<'a> {
    /// One multiplier per channel.
    pub scale: &'a Buf,
    /// What to add afterwards, one value per channel.
    pub shift: Option<&'a Buf>,
    /// How many channels.
    pub channels: usize,
    /// Elements of a channel that lie together.
    pub inner: usize,
}

/// What [`Backend::norm_rows`] computes. The kernels know them by their position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// `(x - mean) / sqrt(var + eps)`, with the biased variance.
    Layer,
    /// `x / sqrt(mean(x^2) + eps)`.
    Rms,
    /// `e^x / sum(e^x)`.
    Softmax,
    /// The logarithm of `Softmax`.
    LogSoftmax,
    /// `x / max(sqrt(sum(x^2)), eps)`.
    Unit,
}

#[cfg(feature = "native")]
impl NormKind {
    pub(crate) const COUNT: usize = 5;
}

/// Rows of `[rows, n]` in the type `ty`, normalized into the same type.
#[derive(Clone, Copy)]
pub struct RowNorm<'a> {
    /// Which normalization.
    pub kind: NormKind,
    /// The type of the rows and of the result.
    pub ty: DType,
    /// How many rows.
    pub rows: usize,
    /// Elements of a row.
    pub n: usize,
    /// The `eps` of the formula, for those that have one.
    pub eps: f32,
    /// What to multiply and then to add at each place of a row, for the first two kinds.
    pub scale: Option<&'a Buf>,
    /// What to add at each place of a row, after `scale`.
    pub shift: Option<&'a Buf>,
    /// The type of those two: `F32` or `ty`.
    pub weights: DType,
}

/// What [`Backend::lstm`] runs through.
#[derive(Clone, Copy, Debug)]
pub struct Sequence {
    /// Sequences of each direction.
    pub batch: usize,
    /// Steps of a sequence.
    pub time: usize,
    /// Units: the size of the state.
    pub hidden: usize,
    /// From the last step to the first.
    pub reverse: bool,
    /// 2 for a bidirectional layer, whose second half runs the other way.
    pub dirs: usize,
}

/// The cell of a recurrent layer, with PyTorch's formulas. The gates of a GRU are `r, z, n`, and those
/// of an LSTM `i, f, g, o`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    /// `h = tanh(W x + U h)`: the plain recurrent layer.
    Tanh,
    /// The gated recurrent unit, with the reset gate after the product, as PyTorch.
    Gru,
    /// Long short-term memory, without peepholes or projections.
    Lstm,
}

impl Cell {
    /// Products per unit.
    pub fn gates(self) -> usize {
        match self {
            Cell::Tanh => 1,
            Cell::Gru => 3,
            Cell::Lstm => 4,
        }
    }
}

/// What [`Backend::recurrent`] runs through. Rows are the sequences of the first direction and then
/// those of the second, which runs the other way.
#[derive(Clone, Copy, Debug)]
pub struct Recurrence {
    /// Which cell.
    pub cell: Cell,
    /// Sequences of each direction.
    pub batch: usize,
    /// Steps of a sequence.
    pub time: usize,
    /// Units: the size of the state.
    pub hidden: usize,
    /// From the last step to the first.
    pub reverse: bool,
    /// 2 for a bidirectional layer.
    pub dirs: usize,
    /// Whether to leave what [`Backend::recurrent_grad`] needs.
    pub keep: bool,
}

impl Recurrence {
    /// Sequences of all directions.
    pub fn sequences(&self) -> usize {
        self.batch * self.dirs
    }
    /// Words of the result of [`Backend::recurrent`].
    pub fn words(&self) -> usize {
        let kept = match self.cell {
            Cell::Tanh => 0,
            Cell::Gru => 4,
            Cell::Lstm => 5,
        };
        self.sequences() * self.hidden * (self.time + 4 + if self.keep { kept * self.time } else { 0 })
    }
    /// Words of the result of [`Backend::recurrent_grad`].
    pub fn grad_words(&self) -> usize {
        let extra = if self.cell == Cell::Gru { self.time } else { 0 };
        self.sequences() * self.hidden * (self.time * self.cell.gates() + 3 + extra)
    }
    /// The time that step `step` of direction `dir` reads.
    pub fn at(&self, dir: usize, step: usize) -> usize {
        if self.reverse != (dir == 1) { self.time - 1 - step } else { step }
    }
}

/// A CPU kernel: input buffers and parameters to the output, all as 32-bit words.
pub type CpuKernel = Arc<dyn Fn(&[&[u32]], &[u32], &mut [u32]) + Send + Sync>;

/// A WGSL kernel for the `gpu` backend. `body` runs once per output element `i` and writes `o[i]`;
/// it reads the inputs `a`, `b`, `c`... and its parameters with `param(k)`. `functions` holds any
/// helpers it calls. The types are WGSL ones: `f32`, `i32` or `u32`.
#[derive(Clone, Debug)]
pub struct Wgsl {
    /// The type of the output.
    pub output: String,
    /// The type of each input.
    pub inputs: Vec<String>,
    /// The statements that run for each element.
    pub body: String,
    /// Functions that `body` calls. Empty without any.
    pub functions: String,
}

/// A kernel from outside forja, in the forms that backends run; a backend without its form
/// returns `None` from [`Backend::custom`]. Every form computes one 32-bit output word per work
/// item. `name` identifies the compiled kernel, so two different kernels need two names.
///
/// `c` is a function named `name` in the C dialect of `native/kernels.c`, whose macros it may
/// use: `KERNEL name(GLOBAL float* o, GLOBAL const float* a, Params p) { ITEM; o[i] = ...; }`,
/// with `PARAM(k)` for parameter `k`. HIP and OpenCL compile it when first used. CUDA runs `ptx`,
/// or compiles `c` when NVRTC is found (`FORJA_NVRTC_LIB`).
#[derive(Clone, Default)]
pub struct Kernel {
    /// Identifies the compiled kernel.
    pub name: String,
    /// For the CPU.
    pub cpu: Option<CpuKernel>,
    /// For the `gpu` backend.
    pub wgsl: Option<Wgsl>,
    /// C source, for HIP, OpenCL and CUDA with NVRTC.
    pub c: Option<String>,
    /// Compiled for CUDA, which then does not need NVRTC.
    pub ptx: Option<String>,
}

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernel")
            .field("name", &self.name)
            .field("cpu", &self.cpu.is_some())
            .field("wgsl", &self.wgsl.is_some())
            .field("c", &self.c.is_some())
            .field("ptx", &self.ptx.is_some())
            .finish()
    }
}

/// A whole WGSL compute shader for the `gpu` backend, for kernels where one invocation writes many
/// elements or a workgroup shares memory. [`Wgsl`] is enough for one element per invocation.
///
/// The bindings are declared by forja: the output `o`, the parameters `p: array<u32>` and the
/// inputs `a`, `b`, `c`..., arrays of the WGSL types given. `source` returns the rest, with the
/// entry point `main`; it runs once, when the shader called `name` is first used.
#[derive(Clone, Copy)]
pub struct Shader<'a> {
    /// Identifies the compiled shader.
    pub name: &'a str,
    /// The type of the output.
    pub output: &'a str,
    /// The type of each input.
    pub inputs: &'a [&'a str],
    /// Gives the source, when it is needed.
    pub source: &'a dyn Fn() -> String,
}

/// Whether a matrix of `rows` by `k` times itself turned takes less time as half of the result, whose other
/// half is the same numbers. Smaller ones leave a GPU idle: at 768 by 512 it took a third longer on an RTX 5060 Ti,
/// and from here on between half as long and the same.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn halves_pay(rows: usize, k: usize) -> bool {
    rows >= 1024 && k >= 128 && rows * k >= 1024 * 512
}

/// 2-D cross-correlation of `[n, c, h, w]` with `[out, c, kh, kw]`, zero padded on all four sides.
#[derive(Clone, Copy, Debug)]
pub struct Conv {
    /// Images.
    pub n: usize,
    /// Channels of the input.
    pub c: usize,
    /// Height of an image.
    pub h: usize,
    /// Width of an image.
    pub w: usize,
    /// Channels of the output.
    pub out: usize,
    /// Height of the kernel.
    pub kh: usize,
    /// Width of the kernel.
    pub kw: usize,
    /// From one output to the next, on both axes.
    pub stride: usize,
    /// Zeros on each of the four sides.
    pub padding: usize,
}

impl Conv {
    /// Height of the output.
    pub fn lh(&self) -> usize {
        (self.h + 2 * self.padding - self.kh) / self.stride + 1
    }
    /// Width of the output.
    pub fn lw(&self) -> usize {
        (self.w + 2 * self.padding - self.kw) / self.stride + 1
    }
}

/// What [`Backend::attention`] computes. Keys and values are `[batch, kv_heads, room, d]`, of which
/// the first `tk` rows of every head count: a cache keeps room for more.
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    /// Sequences.
    pub batch: usize,
    /// Heads of the queries.
    pub heads: usize,
    /// Divides `heads`: query head `h` reads key head `h / (heads / kv_heads)`.
    pub kv_heads: usize,
    /// Queries of each head.
    pub tq: usize,
    /// Keys of each head that count.
    pub tk: usize,
    /// Rows of each key head in the buffer, at least `tk`.
    pub room: usize,
    /// Values of a query and of a key in one head.
    pub d: usize,
    /// Query `i` sees the keys up to `i + tk - tq`, instead of all.
    pub causal: bool,
    /// What the scores are multiplied by.
    pub scale: f32,
    /// How keys and values are stored: `F32` or `F16`.
    pub dtype: DType,
    /// `F16` or `BF16` to round the operands of the products to it, where
    /// [`Backend::half_products`] says that it is faster.
    pub half: Option<DType>,
}

impl Attention {
    /// Keys that query `i` sees.
    pub fn visible(&self, i: usize) -> usize {
        if self.causal {
            (self.tk + i + 1).saturating_sub(self.tq).min(self.tk)
        } else {
            self.tk
        }
    }
}

/// What [`Backend::gated_delta`] runs through.
#[derive(Clone, Copy, Debug)]
pub struct Delta {
    /// Heads of all the sequences.
    pub heads: usize,
    /// Steps of a sequence.
    pub time: usize,
    /// Values of a key and of a value.
    pub dk: usize,
    /// Values of a value.
    pub dv: usize,
}

/// What [`Backend::selective_scan`] runs through.
#[derive(Clone, Copy, Debug)]
pub struct Selective {
    /// Sequences.
    pub batch: usize,
    /// Steps of a sequence.
    pub time: usize,
    /// Channels, each with a state of its own.
    pub dim: usize,
    /// Values of the state of a channel.
    pub n: usize,
}

/// Attention of single queries, each over rows of its own: [`Backend::attention_rows`].
#[derive(Clone, Copy, Debug)]
pub struct RowAttention {
    /// Heads of the queries, of all the sequences.
    pub heads: usize,
    /// Divides `heads`, as in [`Attention`].
    pub kv_heads: usize,
    /// Queries of each head.
    pub n: usize,
    /// Rows of each key head, of all the sequences together.
    pub room: usize,
    /// Values of a query and of a key in one head.
    pub d: usize,
    /// What the scores are multiplied by.
    pub scale: f32,
    /// `F32` or `F16`.
    pub dtype: DType,
}

/// Where the rows of the queries of an [`AttentionStep`] are: the first one and how many, with the new
/// one last.
#[derive(Clone, Copy)]
pub enum Places<'a> {
    /// Of the only query of each head.
    One([usize; 2]),
    /// The `n` rows are the next ones of a single sequence with so many before, from row 0 on: a prompt.
    /// Only where [`Backend::attends_prompts`].
    After(usize),
    /// `[n, 2]` integers, as for [`Backend::attention_rows`].
    Each(&'a Buf),
}

/// Rotary positions of an [`AttentionStep`].
#[derive(Clone, Copy)]
pub struct RowRope<'a> {
    /// `cos` and `sin`, `[n, pairs]`.
    pub tables: [&'a Buf; 2],
    /// How many pairs of each head turn; the rest of its values pass unchanged.
    pub pairs: usize,
    /// Pairs are neighbours, as in [`Rotary`].
    pub interleaved: bool,
    /// Before the normalization, instead of after it.
    pub first: bool,
}

/// What [`Backend::attention_step`] computes, all in `F32` except for the cache.
#[derive(Clone, Copy)]
pub struct AttentionStep<'a> {
    /// The sizes, and how the cache is stored.
    pub rows: RowAttention,
    /// Queries `[n, heads * d]`, keys and values `[n, kv_heads * d]` of the new positions, as the
    /// products give them.
    pub qkv: [&'a Buf; 3],
    /// Which rows of the cache each query reads.
    pub at: Places<'a>,
    /// Added to the three first, each as long as a row.
    pub biases: Option<[&'a Buf; 3]>,
    /// Weights `[d]` and epsilon of the RMSNorm of each query and key head.
    pub norms: Option<([&'a Buf; 2], f32)>,
    /// How to rotate queries and keys, if they are.
    pub rope: Option<RowRope<'a>>,
}

/// What [`Backend::rope`] rotates: the first `dims` of `d` values of every row, in pairs of
/// neighbours if `interleaved`, else the first half of `dims` with the second.
#[derive(Clone, Copy, Debug)]
pub struct Rotary {
    /// The product of the sizes before the time axis.
    pub outer: usize,
    /// Positions.
    pub time: usize,
    /// Values of a row.
    pub d: usize,
    /// How many of them turn, from the first on.
    pub dims: usize,
    /// Whether pairs are neighbours.
    pub interleaved: bool,
}

/// FNV-1a, ignoring the carriage returns that git may add on Windows.
#[cfg_attr(not(any(feature = "gpu", feature = "native")), allow(dead_code))]
pub(crate) fn hash(text: &str) -> u64 {
    let bytes = text.bytes().filter(|b| *b != b'\r');
    bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Writes the piece of some data that starts at a byte.
pub type Fill<'a> = &'a mut dyn FnMut(usize, &mut [u8]) -> Result<()>;

/// What a device has to compute. The 13 methods without a body are enough for everything else in
/// forja: the rest are shorter ways that a backend takes where it can, and what they give up on,
/// with `None` or `false`, is composed from those 13.
///
/// [`Tensor`](crate::Tensor) checks shapes and types before it calls. Buffers are those that the
/// same backend gave.
pub trait Backend: Send + Sync {
    /// The name of the device, to show.
    fn name(&self) -> String;
    /// The backend itself, for one that recognizes others of its kind to copy straight between
    /// them.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
    /// Bytes that the invocations of a workgroup of a [`Shader`] may share, on a backend that runs them.
    fn shared_memory(&self) -> Option<u32> {
        None
    }
    /// Bytes that the items of a group may share in a kernel of any language: the least that a GPU has if it does not tell.
    fn group_memory(&self) -> u32 {
        self.shared_memory().unwrap_or(32 << 10)
    }
    /// The memory of the device, if it can tell. `free` is what this process can still take.
    fn memory(&self) -> Option<crate::DeviceMemory> {
        None
    }
    /// Whether a device with buffers of its own takes them from the memory of the host, as
    /// integrated GPUs do.
    fn shares_memory(&self) -> bool {
        false
    }
    /// What this program holds in the device, for a backend with buffers of its own.
    fn usage(&self) -> Option<crate::MemoryUsage> {
        None
    }
    /// Refuses to hold more than `bytes`, or as much as fits with `None`. False if the backend
    /// cannot.
    fn limit_memory(&self, _bytes: Option<u64>) -> bool {
        false
    }
    /// Gives the memory of released buffers back to the system.
    fn release_memory(&self) -> Result<()> {
        Ok(())
    }
    /// Starts the launches that are waiting in a queue of the program.
    fn flush(&self) -> Result<()> {
        Ok(())
    }
    /// Waits for everything launched.
    fn sync(&self) -> Result<()> {
        crate::failure::caught(|| drop(self.download(&self.upload(vec![0]), 1)))
    }
    /// What times the kernels of this device. `None` for those that compute in the host, whose
    /// operations are timed there, and for those that cannot tell.
    #[cfg(feature = "std")]
    fn clock(&self) -> Option<&dyn crate::profile::Clock> {
        None
    }
    /// A buffer with these words, which the device keeps.
    fn upload(&self, words: Vec<u32>) -> Buf;
    /// Uploads `bytes` directly without copying them into a `Vec<u32>` first. `None` if the
    /// backend has no shorter path than [`Backend::upload`].
    fn upload_bytes(&self, _bytes: &[u8]) -> Option<Buf> {
        None
    }
    /// A read-only view of `[offset..offset + bytes]` inside a memory-mapped file, without copying
    /// it. `None` if the backend copies to its own memory or the range is not aligned for it.
    #[cfg(feature = "std")]
    fn upload_mapped(
        &self,
        _map: &Arc<crate::io::Mapping>,
        _offset: usize,
        _bytes: usize,
    ) -> Option<Buf> {
        None
    }
    /// A buffer of `bytes` bytes that `fill` writes in pieces, each given by where it starts and the place for
    /// it, in order. For what comes from a file: it is copied to the device while the next piece is read.
    /// `None` without a shorter way than [`Backend::upload`].
    fn upload_with(&self, _bytes: usize, _fill: Fill) -> Option<Result<Buf>> {
        None
    }
    /// A table that `make` gives, such as the roots of a Fourier transform. GPUs keep the last ones, by a
    /// key that no other table has: writing and uploading one took longer than a short transform.
    fn table(&self, _key: [u32; 4], make: &dyn Fn() -> Vec<u32>) -> Buf {
        self.upload(make())
    }
    /// Waits for pending work and copies the first `words` words to the host.
    fn download(&self, a: &Buf, words: usize) -> Vec<u32>;
    /// `words` words from word `at` on, where the backend can copy them without the ones before.
    fn download_part(&self, _a: &Buf, _at: usize, _words: usize) -> Option<Vec<u32>> {
        None
    }
    /// The same without blocking, for browsers. The work is submitted by the call, not when the
    /// future is first polled. Elsewhere it blocks and returns a finished future.
    fn download_async(&self, a: &Buf, words: usize) -> Download {
        Box::pin(std::future::ready(crate::failure::caught(|| self.download(a, words))))
    }
    /// A copy of the first `words` of a buffer of another device, when there is a shorter way than
    /// through the memory of the program. `None` makes the caller go through it.
    fn receive(&self, _from: &crate::Device, _a: &Buf, _words: usize) -> Option<Buf> {
        None
    }
    /// Whether [`Backend::receive`] has such a way from this device.
    fn reaches(&self, _from: &crate::Device) -> bool {
        false
    }
    /// Several [`Backend::download`]s, with a single wait where the backend can.
    fn download_many(&self, parts: &[(&Buf, usize)]) -> Vec<Vec<u32>> {
        parts.iter().map(|&(a, words)| self.download(a, words)).collect()
    }
    /// Whether operations also compute in `F64`, `I64` and `U64`, instead of rounding them to 32
    /// bits. Only for backends that keep tensors in host memory, in the buffers of the CPU backend:
    /// `cast`, `binary` and `reduce` then take those types too, and what has no type here runs on
    /// the CPU (`backend/cpu_wide.rs`). In views, an element is an axis of two words.
    fn computes_64(&self) -> bool {
        false
    }
    /// Converts `len` elements. One of the types is `F32` or `I32` and the other is stored in it:
    /// `F16`, `BF16` and the quantized types in `F32`, `U8` and `Bool` in `I32`. Also between
    /// `F32` and `I32`, truncating. Never to a quantized type.
    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf;

    /// `op` of the first `len` elements, in `F32`.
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
    /// The position of the first maximum (minimum with `min`) along the middle axis of
    /// `[outer, n, inner]`, `n > 0`, as `outer * inner` words of `I32`, in one pass. The first NaN
    /// beats any number. `ty` is a type the backend computes in, and no result is empty. `None`
    /// makes the caller build it from the required operations.
    fn arg_extreme(
        &self,
        _ty: DType,
        _a: &Buf,
        _outer: usize,
        _n: usize,
        _inner: usize,
        _min: bool,
    ) -> Option<Buf> {
        None
    }
    /// The running total of every line of [`Scan`], in one pass or two, and always the same for the
    /// same input. No size is 0. `None` as for [`Backend::softmax`].
    fn scan(&self, _a: &Buf, _s: &Scan) -> Option<Buf> {
        None
    }
    /// The maximum so far (minimum with `min`) along the middle axis of `[outer, n, inner]`, and its
    /// position in `I32`, the last one if it repeats. From the first NaN on it is NaN, with the
    /// position of the last one so far. No size is 0. `None` as for [`Backend::softmax`].
    fn running_extreme(&self, _ty: DType, _a: &Buf, _shape: [usize; 3], _min: bool) -> Option<[Buf; 2]> {
        None
    }
    /// Of a sorted line of `n` elements of a type of [`Sort`], how many different ones come before
    /// each, in `I32`: equal ones are in runs, which this numbers. Equal means what it does for
    /// [`Backend::sort`]. `None` as for [`Backend::softmax`].
    fn number_runs(&self, _ty: DType, _sorted: &Buf, _n: usize) -> Option<Buf> {
        None
    }
    /// Of a sorted line of `n` elements, whose positions before sorting are `order` and which are in
    /// runs of equal ones numbered from 0 in `run`: the run of every element by its position before,
    /// and where in the line each of the `runs` runs starts. `None` as for [`Backend::softmax`].
    fn undo_sort(&self, _order: &Buf, _run: &Buf, _n: usize, _runs: usize) -> Option<[Buf; 2]> {
        None
    }
    /// The elements that [`Sort`] asks for, with their bits, and their positions within the line in
    /// `I32`. Equal ones keep their order, also downwards. Both zeros are equal, and so are all NaN,
    /// which are above infinity. No size is 0. `None` makes the caller use [`Backend::argsort`].
    fn sort(&self, _a: &Buf, _s: &Sort) -> Option<[Buf; 2]> {
        None
    }
    /// A statistic of every line along the middle axis, in one pass over the stored type. `None` makes
    /// the caller build it from the required operations: always where [`Aggregate::is_defined`] is
    /// false.
    fn aggregate(&self, _a: &Buf, _s: &Aggregate) -> Option<Buf> {
        None
    }
    /// Copies a view into a dense buffer.
    fn gather(&self, a: &Buf, view: &View) -> Buf;
    /// Writes a dense buffer through a non-overlapping view into `len` zeros.
    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf;
    /// The matrix product that `d` describes, in `F32`.
    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf;
    /// Rows `idx` of an `[_, width]` matrix.
    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf;
    /// [`Backend::select`] with `count` indices that are already on the device, all in range.
    /// `None` makes the caller read them first.
    fn select_indexed(&self, _a: &Buf, _idx: &Buf, _count: usize, _width: usize) -> Option<Buf> {
        None
    }
    /// Reduces the rows of `a` that share an `idx` into that row of a `[rows, width]` matrix. A row
    /// that none has gets [`Reduce::identity`]. With `Sum`, the adjoint of [`Backend::select`].
    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf;
    /// For `count` indices below `rows` that are already on the device, which ones hold each row:
    /// what [`Backend::reduce_groups`] takes, in a layout of the backend's own. `None` makes the
    /// caller read them and use [`Backend::select_reduce`].
    fn group(&self, _idx: &Buf, _count: usize, _rows: usize) -> Option<Buf> {
        None
    }
    /// [`Backend::select_reduce`] with the indices as [`Backend::group`] returned them. Rows are
    /// combined in order, so that the result does not depend on scheduling.
    fn reduce_groups(&self, _op: Reduce, _a: &Buf, _groups: &Buf, _rows: usize, _width: usize) -> Buf {
        unreachable!("a backend that groups must also reduce the groups")
    }
    /// For `count` indices below `rows` on the device, what each of `rows` rows holds after `count`
    /// new ones are written there in order: `rows + i` for the last `i` with that index, or its
    /// own number. `None` makes the caller read them.
    fn last_writer(&self, _idx: &Buf, _count: usize, _rows: usize) -> Option<Buf> {
        None
    }
    /// For each of `lines` lines of `n` `I32` keys, the positions within the line that sort it
    /// upwards. Equal keys keep their order. `None` makes the caller sort on the host.
    fn argsort(&self, _keys: &Buf, _lines: usize, _n: usize) -> Option<Buf> {
        None
    }
    /// Adjoint of the sliding-window view: sums overlapping windows back into the image.
    fn fold(&self, a: &Buf, f: Fold) -> Buf;

    /// `A W^T` for `A` of `m x k` in `F32` and `W` of `n x k` stored as `ty`: `F16`, `BF16` or a
    /// quantized type, whose rows are whole blocks. `None` makes the caller widen `W` first.
    fn matmul_packed(&self, _a: &Buf, _w: &Buf, _ty: DType, _mkn: [usize; 3]) -> Option<Buf> {
        None
    }
    /// [`Backend::matmul_packed`] of the same `a` `[m, k]` and several matrices of one type, which have
    /// `rows` rows. `None` where it is no better than one by one.
    fn matmul_packed_each(&self, _a: &Buf, _ws: &[&Buf], _ty: DType, _mk: [usize; 2], _rows: &[usize]) -> Option<Vec<Buf>> {
        None
    }
    /// [`Backend::swiglu`] of the products of `a` `[m, k]` with two matrices `[n, k]` of one type, `gate` and `up`, without
    /// writing them. `None` where it is no better than one by one.
    fn matmul_packed_swiglu(&self, _a: &Buf, _gate: &Buf, _up: &Buf, _ty: DType, _mkn: [usize; 3]) -> Option<Buf> {
        None
    }
    /// Rounds the operands of large `F32` products and convolutions to TF32 from now on, where that
    /// is faster: see [`Device::set_tf32`](crate::Device::set_tf32). False if this backend never
    /// does.
    fn set_tf32(&self, _on: bool) -> bool {
        false
    }
    /// Whether [`Backend::set_tf32`] is on.
    fn tf32(&self) -> bool {
        false
    }
    /// Whether [`Backend::matmul_half`] runs for `ty`, `F16` or `BF16`, which means that it is
    /// faster than products in `F32`.
    fn half_products(&self, _ty: DType) -> bool {
        false
    }
    /// [`Backend::matmul`] of operands stored as the first type, `F16` or `BF16`, added up in `F32`
    /// and returned as the second: the same or `F32`.
    fn matmul_half(&self, _a: &Buf, _b: &Buf, _types: [DType; 2], _d: MatMul) -> Option<Buf> {
        None
    }
    /// A convolution or one of its gradients, as [`Pass`] says, in one pass and without copying a
    /// padded image. The operands are stored as the first type, `F32`, `F16` or `BF16`, and the
    /// result as the second: the same or `F32`. `None` as for [`Backend::softmax`], also for a
    /// gradient alone.
    fn conv(&self, _a: &Buf, _b: &Buf, _types: [DType; 2], _c: &Convolution, _pass: Pass) -> Option<Buf> {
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
    /// The maximum of each of `len` windows, with the parameters of `window_arg` in
    /// `native/window.c`, and its position in `I32`. `None` makes the caller take a kernel for each.
    fn max_positions(&self, _a: &Buf, _windows: &[u32; 12], _len: usize) -> Option<[Buf; 2]> {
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
    /// `[outer, na + nb]` from `[outer, na]` and `[outer, nb]`, in words. `None` as for
    /// [`Backend::softmax`].
    fn concat(&self, _a: &Buf, _b: &Buf, _outer: usize, _na: usize, _nb: usize) -> Option<Buf> {
        None
    }
    /// The words of a buffer that lives in host memory. `None` on other devices.
    fn host<'a>(&self, _a: &'a Buf) -> Option<&'a [u32]> {
        None
    }
    /// Runs a [`Shader`] in `groups` workgroups, writing a new buffer of `out_words` words. `None`
    /// on backends that do not run WGSL.
    fn dispatch(
        &self,
        _s: &Shader,
        _inputs: &[&Buf],
        _params: &[u32],
        _out_words: usize,
        _groups: [u32; 3],
    ) -> Option<Buf> {
        None
    }
    /// Rows normalized in the type they are stored in, for inference: `F16`, `BF16` and, where it
    /// gains something, `F32`, which only [`NormKind::Unit`] asks for. `None` makes the caller convert, or use the methods for `F32`.
    fn norm_rows(&self, _a: &Buf, _s: &RowNorm) -> Option<Buf> {
        None
    }
    /// `(x - mean) / sqrt(var + eps)` of every row of `[rows, n]`, with the biased variance, in one
    /// pass. `None` as for [`Backend::softmax`].
    fn normalize(&self, _a: &Buf, _rows: usize, _n: usize, _eps: f32) -> Option<Buf> {
        None
    }
    /// [`Backend::normalize`] followed by a scale and shift per channel, for inference. `None` as
    /// for [`Backend::softmax`].
    fn normalize_scaled(&self, _a: &Buf, _rows: usize, _n: usize, _eps: f32, _s: Scaling) -> Option<Buf> {
        None
    }
    /// Pass convolution, one kernel per channel, of an already padded `[n, c, *size]` by
    /// `[c, *kernel]` (the geometry of `f`), or one of its gradients, as [`Pass`] says. A
    /// backend that returns the forward pass must also return both gradients.
    fn depthwise(&self, _a: &Buf, _b: &Buf, _f: Fold, _pass: Pass) -> Option<Buf> {
        None
    }
    /// Convolution in groups of the padded image, as [`Pass`] says, or one of its gradients, with the
    /// channels of the output and the number of groups. `None` makes the caller copy the windows, also
    /// for the image gradient alone.
    fn convolve(&self, _a: &Buf, _b: &Buf, _f: Fold, _out_groups: [usize; 2], _pass: Pass) -> Option<Buf> {
        None
    }
    /// A convolution, padding included, or one of its gradients, as [`Pass`] says: what the methods
    /// above do and more. `None` as for [`Backend::softmax`]. A backend that returns the forward pass
    /// must also return both gradients.
    fn convolution(&self, _a: &Buf, _b: &Buf, _c: &Convolution, _pass: Pass) -> Option<Buf> {
        None
    }
    /// Sums of the values of `[planes, h, w]` near every position of `[planes, oh, ow]`, times
    /// `factor`: resizing, average pooling and their gradients. `None` as for [`Backend::softmax`].
    fn resample(&self, _a: &Buf, _planes: usize, _axes: [&Taps; 2], _factor: f32) -> Option<Buf> {
        None
    }
    /// One LSTM step after the products, for inference: `gates` `[batch, 4 * hidden]` in
    /// PyTorch's order `i, f, g, o` and the cell state `c` `[batch, hidden]` to
    /// `[batch, 2 * hidden]`, the new `h` and then the new `c` of every row. `peephole`
    /// `[3 * hidden]` weighs the cell state in `i`, `f` and `o`. `None` as for [`Backend::softmax`].
    fn lstm_cell(&self, _gates: &Buf, _c: &Buf, _peephole: Option<&Buf>, _batch: usize, _hidden: usize) -> Option<Buf> {
        None
    }
    /// A whole LSTM layer, for inference: `gates` `[dirs * batch, time, 4 * hidden]` holds the
    /// products with the input, bias included, in PyTorch's order `i, f, g, o`, `w`
    /// `[dirs, 4 * hidden, hidden]` the recurrent weights and `state` the first `h` and `c`
    /// `[dirs * batch, hidden]`. Returns the outputs `[dirs * batch, time, hidden]` and after them
    /// the last `h` and the last `c`. `None` as for [`Backend::softmax`].
    fn lstm(&self, _gates: &Buf, _w: &Buf, _state: [&Buf; 2], _s: Sequence) -> Option<Buf> {
        None
    }
    /// A recurrent layer. `gates` `[rows, time, gates * hidden]` holds the products with the
    /// input, `w` `[dirs, gates * hidden, hidden]` the recurrent weights, `bias` `[dirs, 2, gates *
    /// hidden]` what every step adds to the products with the states and to those with the input, and `state` the first `h` and `c` `[rows, hidden]`; without
    /// an LSTM `c` is any buffer as long. Returns the outputs `[rows, time, hidden]`, and `[rows,
    /// hidden]` each of the last `h`, the last `c`, the first `h` and the first `c`. With `keep`, then
    /// come the gates of an LSTM, or of a GRU with the last product, `[rows, time, 4, hidden]`, and the
    /// cells of an LSTM, `[rows, time, hidden]`. `None` as for [`Backend::softmax`].
    fn recurrent(&self, _gates: &Buf, _w: &Buf, _bias: &Buf, _state: [&Buf; 2], _r: Recurrence) -> Option<Buf> {
        None
    }
    /// The gradients of `gates` `[rows, time, gates * hidden]` and of the first `h` and `c` `[rows,
    /// hidden]`, from the result of [`Backend::recurrent`] with `keep`, the weights, and the gradient of
    /// the outputs, the last `h` and the last `c`. After `[rows, hidden]` words of no use, a GRU has
    /// the gradient of what `w` and `bias` add to its last gate, `[rows, time, hidden]`. For the others
    /// it is that of the gates. A backend with [`Backend::recurrent`] also has this one.
    fn recurrent_grad(&self, _kept: &Buf, _w: &Buf, _grad: &Buf, _r: Recurrence) -> Option<Buf> {
        None
    }
    /// [`Backend::recurrent`] with `keep`, and the state that each step started from, `[rows, time, hidden]`, which the
    /// gradient of `w` multiplies: without it several copies join it. `None` as for [`Backend::softmax`].
    fn recurrent_kept(&self, _gates: &Buf, _w: &Buf, _bias: &Buf, _state: [&Buf; 2], _r: Recurrence) -> Option<[Buf; 2]> {
        None
    }
    /// The gradient of [`Backend::recurrent_kept`], from its first result. `grad` is as in [`Backend::recurrent_grad`] for
    /// an LSTM, and only that of the outputs for the others. Returns the gradients of `gates` and of the first `h` and
    /// `c`, as there; that of what `w` and `bias` add to the gates, `[rows, time, gates * hidden]`, which without a GRU
    /// is the start of the first buffer; and the sums over time `[rows, 2, gates * hidden]` of the second and of
    /// the first. A backend with [`Backend::recurrent_kept`] also has this one.
    fn recurrent_kept_grad(&self, _kept: &Buf, _w: &Buf, _grad: &Buf, _r: Recurrence) -> Option<[Buf; 3]> {
        None
    }
    /// `a = a op b` in `F32`, in place, with `a` of `shape` and `b` read through the strides `sb`.
    /// False, with `a` untouched, as for [`Backend::write`], and for operations other than the four
    /// of arithmetic.
    fn binary_into(&self, _op: Binary, _a: &mut Buf, _b: &Buf, _shape: &[usize], _sb: &[usize]) -> bool {
        false
    }
    /// One step of an optimizer over `len` weights in `F32`, with the state in place and the weights
    /// too. A buffer that somebody else holds stays as it is, and a new one takes its place. False, with
    /// everything untouched, only when the backend has no kernel for it, never for who holds what: basic
    /// operations round in other places, and a training that continues from a file must give the same bits.
    fn optimize(&self, _s: &Step, _w: &mut Buf, _states: &mut [&mut Buf], _g: &Buf, _len: usize) -> bool {
        false
    }
    /// Copies the words of `src` into `dst` through a non-overlapping view, in place. False, with
    /// `dst` untouched, when somebody else holds the buffer or the backend cannot write to one that
    /// exists; the caller then builds a new one. What was launched before still sees the old words.
    fn write(&self, _dst: &mut Buf, _src: &Buf, _view: &View) -> bool {
        false
    }
    /// Scaled dot-product attention, softmax included, as `[batch, heads, tq, d]` from queries of
    /// that shape in `F32`. `None` as for [`Backend::softmax`].
    fn attention(&self, _q: &Buf, _k: &Buf, _v: &Buf, _a: &Attention) -> Option<Buf> {
        None
    }
    /// Whether [`Backend::attention`] and [`Backend::attention_rows`] read keys and values quantized in this type, whose
    /// rows are whole words.
    fn attends_blocks(&self, _dtype: DType) -> bool {
        false
    }
    /// Attention of queries `[heads, n, d]` over keys and values `[kv_heads, room, d]` where query `i`
    /// of every head sees `at[i][1]` rows from `at[i][0]` on: `at` `[n, 2]` holds integers, and no
    /// count is 0. `None` as for [`Backend::softmax`].
    fn attention_rows(&self, _q: &Buf, _k: &Buf, _v: &Buf, _at: &Buf, _a: &RowAttention) -> Option<Buf> {
        None
    }
    /// Writes `[kv_heads, n, width]` words over the last row that each query of
    /// [`Backend::attention_rows`] sees. The sizes are `[kv_heads, n, room, width]`. As
    /// [`Backend::write`].
    fn write_rows(&self, _dst: &mut Buf, _src: &Buf, _at: &Buf, _sizes: [usize; 4]) -> bool {
        false
    }
    /// Whether [`Backend::attention_step`] takes [`Places::After`] with `n` rows, heads of `d` values and
    /// a cache of that type.
    fn attends_prompts(&self, _n: usize, _d: usize, _cache: DType) -> bool {
        false
    }
    /// Attention when each sequence gets one more position, from the products on: the queries, keys and
    /// values get their biases, normalization and rotation, the keys and values are written to the
    /// cache `[kv_heads, room, d]` as [`Backend::write_rows`] does, and the result is
    /// [`Backend::attention_rows`] as `[n, heads * d]`. The values are those of the operations one by
    /// one. `None`, with nothing written, when somebody else holds the cache or there is no kernel.
    fn attention_step(&self, _s: &AttentionStep, _cache: [&mut Buf; 2]) -> Option<Buf> {
        None
    }
    /// The sum of two buffers `[rows, n]` and its [`Backend::rms_norm`]. `None` as for
    /// [`Backend::softmax`].
    fn add_rms_norm(&self, _ab: [&Buf; 2], _scale: Option<&Buf>, _rows: usize, _n: usize, _eps: f32) -> Option<[Buf; 2]> {
        None
    }
    /// `x / sqrt(mean(x^2) + eps)` of every row of `[rows, n]`, times `scale` `[n]` if there is
    /// one. `None` as for [`Backend::softmax`].
    fn rms_norm(&self, _x: &Buf, _scale: Option<&Buf>, _rows: usize, _n: usize, _eps: f32) -> Option<Buf> {
        None
    }
    /// Rotary embedding of `[outer, time, d]` with `cos` and `sin` `[time, dims / 2]`. `None` as
    /// for [`Backend::softmax`].
    fn rope(&self, _x: &Buf, _cos: &Buf, _sin: &Buf, _r: &Rotary) -> Option<Buf> {
        None
    }
    /// Whether `how` holds between the elements of two buffers of type `F32` or `I32`, broadcast as
    /// in [`Backend::binary`], as a `Bool`. `None` as for [`Backend::softmax`].
    fn compare(&self, _ty: DType, _how: Relation, _xy: [&Buf; 2], _shape: &[usize], _sx: &[usize], _sy: &[usize]) -> Option<Buf> {
        None
    }
    /// The words of `a` where the `Bool` `c` holds and else those of `b`. The strides are those of
    /// `c`, `a` and `b`, as in [`Backend::binary`]. `None` as for [`Backend::softmax`].
    fn choose(&self, _c: &Buf, _ab: [&Buf; 2], _shape: &[usize], _strides: [&[usize]; 3]) -> Option<Buf> {
        None
    }
    /// A [`Curve`] of every element of `x`. A slope comes with a gradient `g`, which it multiplies, and
    /// the others without. `None` as for [`Backend::softmax`].
    fn curve(&self, _c: Bent, _x: &Buf, _g: Option<&Buf>, _len: usize) -> Option<Buf> {
        None
    }
    /// A [`Pair`] of the elements of two buffers, read from the positions `at` on with broadcasting as
    /// in [`Backend::binary`]. `None` as for [`Backend::softmax`].
    fn pair(&self, _f: Pair, _xy: [&Buf; 2], _at: [usize; 2], _shape: &[usize], _sx: &[usize], _sy: &[usize]) -> Option<Buf> {
        None
    }
    /// An operation on every element of `x`, of type `F16` or `BF16`, or of `x` and `y`, which a slope has
    /// as the gradient that it multiplies: the bits
    /// that converting to `F32`, computing and converting back gives. `None` as for
    /// [`Backend::softmax`].
    fn halves(&self, _f: Small, _ty: DType, _x: &Buf, _y: Option<&Buf>, _len: usize) -> Option<Buf> {
        None
    }
    /// [`Backend::halves`] of the `len` elements that the kernel `move_turn` makes of `x` with these
    /// parameters. Only for the layer that joins operations: `None` leaves them apart.
    fn halves_turned(&self, _f: Small, _ty: DType, _x: &Buf, _turn: &[u32; 12], _len: usize) -> Option<Buf> {
        None
    }
    /// `gate * sigmoid(gate) * up`, element by element. `None` as for [`Backend::softmax`].
    fn swiglu(&self, _gate: &Buf, _up: &Buf, _len: usize) -> Option<Buf> {
        None
    }
    /// The gated delta rule of [`Tensor::gated_delta`](crate::Tensor::gated_delta) from queries,
    /// keys and values, `decay` and `gain`, and the first state: the outputs `[heads, time, dv]` and
    /// after them the last state `[heads, dk, dv]`. `None` as for [`Backend::softmax`].
    fn gated_delta(&self, _qkv: [&Buf; 3], _gates: [&Buf; 2], _state: &Buf, _d: Delta) -> Option<Buf> {
        None
    }
    /// The scan of [`Tensor::selective_scan`](crate::Tensor::selective_scan) from `u`, `delta`, `b` and `c`, the last two
    /// `[batch, time, n]`, `a` and the first state: the outputs `[batch, time, dim]`, without `d` and `z`, and after them
    /// the last state `[batch, dim, n]`. `None` as for [`Backend::softmax`].
    fn selective_scan(&self, _udbc: [&Buf; 4], _a: &Buf, _state: &Buf, _s: Selective) -> Option<Buf> {
        None
    }
    /// Runs a [`Kernel`] from outside forja over a new buffer of `out_words` words, one work item
    /// per word. `None` when the kernel has no form for this backend.
    fn custom(&self, _k: &Kernel, _inputs: &[&Buf], _params: &[u32], _out_words: usize) -> Option<Buf> {
        None
    }
    /// What generated kernels can take, for a backend that has [`Backend::fused`].
    #[cfg(feature = "std")]
    fn fusion_limits(&self) -> Option<fusion::Limits> {
        None
    }
    /// Builds the kernel of a chain of operations, to be found by `key`. False when this device has
    /// no compiler.
    #[cfg(feature = "std")]
    fn compile(&self, _key: &str, _p: &fusion::Program) -> crate::Result<bool> {
        Ok(false)
    }
    /// Runs a kernel that [`Backend::compile`] built, with a new buffer for each output.
    #[cfg(feature = "std")]
    fn fused(&self, _key: &str, _p: &fusion::Program, _inputs: &[&Buf]) -> Option<Vec<Buf>> {
        None
    }
    /// The layer that puts operations off, if the device has one.
    #[cfg(feature = "std")]
    fn fuser(&self) -> Option<&fusion::Fuser> {
        None
    }
    /// What records operations as a graph, on the device of [`crate::Device::capture`].
    #[cfg(feature = "std")]
    fn tape(&self) -> Option<&crate::graph::capture::Tape> {
        None
    }
    /// The runtime that compiles whole graphs for this device, used by
    /// [`crate::graph::Session`]. `None`: graphs run node by node.
    #[cfg(feature = "std")]
    fn graph_engine(&self) -> Option<&dyn crate::graph::Engine> {
        None
    }
}

/// Whether every stride of these `(size, stride)` is larger than all that the axes after it span,
/// so that dividing by them in order finds the only position of an element.
#[cfg(any(feature = "gpu", feature = "webgl"))]
pub(crate) fn is_box(dims: &[(usize, usize)]) -> bool {
    let mut span = 0;
    dims.iter().rev().all(|&(size, stride)| {
        let fits = stride > span;
        span += size.saturating_sub(1) * stride;
        fits
    })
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

/// Groups `idx` by destination row: the `rows + 1` starts of the groups, and after them the
/// positions in `idx` of every group, in order.
#[cfg(any(feature = "gpu", feature = "native", all(feature = "webgl", target_arch = "wasm32")))]
pub(crate) fn group_rows(idx: &[u32], rows: usize) -> Vec<u32> {
    let mut table = vec![0u32; rows + 1];
    for &i in idx {
        table[i as usize + 1] += 1;
    }
    for r in 0..rows {
        table[r + 1] += table[r];
    }
    let mut next = table.clone();
    table.resize(rows + 1 + idx.len(), 0);
    for (pos, &i) in idx.iter().enumerate() {
        table[rows + 1 + next[i as usize] as usize] = pos as u32;
        next[i as usize] += 1;
    }
    table
}

/// Neighbours folded by one pass of a GPU tree reduction, which also keeps sums accurate.
#[cfg_attr(not(any(feature = "gpu", feature = "native", all(feature = "webgl", target_arch = "wasm32"))), allow(dead_code))]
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
/// activations: the kernels for packed ones unpack them again every 4 rows, or 16. `rows` tells up to how
/// many of them those are faster on this backend, for quantized types and for the others. Never
/// when the copy would take more than 256 MiB, since the type was chosen to save memory.
///
/// Measured on CUDA, HIP and Vulkan. Measuring on the user's machine instead was considered and left
/// out: these limits lose about 1% to the best choice on CUDA and HIP, while a machine busy with
/// something else measures anything.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn widen_packed(ty: DType, m: usize, weights: usize, rows: [usize; 2]) -> bool {
    m > rows[!ty.is_quantized() as usize] && weights <= 1 << 26
}

/// Rounds a buffer size up so that released buffers fit later requests.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn size_class(bytes: u64) -> u64 {
    let top = bytes.max(256).next_power_of_two();
    // Most of the large ones are weights, which nobody reuses: rounding them more wastes memory.
    if bytes > 64 << 20 {
        return bytes.next_multiple_of(top / 16);
    }
    let mid = top / 4 * 3;
    if bytes <= mid { mid } else { top }
}

/// Buffers of a single word on a device, by value. The numbers of expressions repeat, and a training
/// step uses hundreds. Nothing changes a buffer that is shared, so everybody gets the same one.
#[cfg(any(feature = "gpu", feature = "native"))]
#[derive(Default)]
struct Words(std::sync::Mutex<HashMap<u32, Buf>>, std::sync::Mutex<HashMap<[u32; 4], Buf>>);

#[cfg(any(feature = "gpu", feature = "native"))]
impl Words {
    fn get(&self, word: u32, make: impl FnOnce() -> Buf) -> Buf {
        const MOST: usize = 1024;
        let mut known = crate::failure::lock(&self.0);
        if known.len() >= MOST && !known.contains_key(&word) {
            known.clear();
        }
        known.entry(word).or_insert_with(make).clone()
    }

    /// [`Backend::table`]. Long ones are not kept.
    fn table(&self, key: [u32; 4], make: &dyn Fn() -> Vec<u32>, upload: impl FnOnce(Vec<u32>) -> Buf) -> Buf {
        const MOST: usize = 64;
        const LONGEST: usize = 1 << 17;
        if let Some(b) = crate::failure::lock(&self.1).get(&key) {
            return b.clone();
        }
        let words = make();
        let short = words.len() <= LONGEST;
        let b = upload(words);
        if short {
            let mut known = crate::failure::lock(&self.1);
            if known.len() >= MOST {
                known.clear();
            }
            known.insert(key, b.clone());
        }
        b
    }

    fn clear(&self) {
        crate::failure::lock(&self.0).clear();
        crate::failure::lock(&self.1).clear();
    }
}
