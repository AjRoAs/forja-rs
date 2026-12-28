//! What runs the kernels of `backend/activations.rs`: activations of several tensors and gradients that take
//! more than one tensor besides that of the result. Every function returns `None` where the device has not
//! got the kernel, and then the caller composes the result from basic operations.

use super::*;
use crate::backend::activations::{LINES, LINES_SLOPE, LOG, NEGATE, ROWS, ROWS_SLOPE, Slope, Which, kernel, tail, three};
use crate::backend::cpu::activations::run_wide;

/// Rows of up to this many values take an item each, and longer ones a group: for a short one most of it would
/// have nothing to do. As in the softmax of `native/mod.rs`.
const SHORT: usize = 32;
/// Values of a line that is no row up to which a GPU takes it in one pass. An item reads the whole line, so
/// few long ones leave the GPU idle: with 1024 values the gradient of basic operations takes 0.4 to 0.6 of the
/// time on an RTX 5060 Ti, and with 4096 a fifth. With 256 one pass is ahead.
const TALL: usize = 256;
/// Groups along one axis of a launch of a shader.
const MOST: usize = 65535;
/// Elements of a block of `[n, inner]` of 16 bits up to which the CPU takes lines that are no rows in one pass.
const HOST_BLOCK: usize = 1 << 16;

/// Whether the type has 16 bits, which kernels widen and round.
fn narrow(ty: DType) -> bool {
    matches!(ty, DType::F16 | DType::BF16)
}

impl Tensor {
    /// A kernel of the family for `F32`, `F16` and `BF16`, and for `F64` where the CPU computes in it. Without
    /// gradients. `params` are those of the kernel, without those of the type.
    pub(super) fn activation(which: Which, inputs: &[&Tensor], params: &[u32], shape: &[usize]) -> Option<Tensor> {
        let (first, len) = (inputs[0], numel(shape));
        inputs.iter().for_each(|t| first.same_device(t));
        let ty = first.dtype();
        if inputs.iter().any(|t| t.dtype() != ty) || len == 0 {
            return None;
        }
        let params = [params, &tail(ty, len)?].concat();
        let y = match ty {
            DType::F32 | DType::F16 | DType::BF16 => Tensor::launch(kernel(which), inputs, &params, shape, ty)?,
            DType::F64 if first.computes_64() && !matches!(which, Which::Two | Which::Rows | Which::RowsSlope) => {
                let bufs: Vec<_> = inputs.iter().map(|t| (&t.0.buf, t.len())).collect();
                let buf = run_wide(which, &bufs, &params, len);
                Tensor::typed_leaf(first.device(), buf, shape.to_vec(), DType::F64, false)
            }
            _ => return None,
        };
        profile::work(0, inputs.iter().map(|t| t.dtype().words(t.len()) * 4).sum::<usize>());
        Some(y)
    }

    /// This gradient times the slope `f` at `x` and `y`, which broadcast to it.
    pub(super) fn times_three(&self, f: Slope, x: &Tensor, y: &Tensor) -> Option<Tensor> {
        let [sx, sy] = [x, y].map(|t| broadcast_strides(t.shape(), self.shape()));
        if self.is_empty() {
            return None;
        }
        Tensor::activation(Which::Three, &[self, x, y], &three(f, self.shape(), [&sx, &sy])?, self.shape())
    }

    /// PReLU or `ln(e^x + e^y)` of two tensors of 16 bits that broadcast, without gradients.
    pub(super) fn two_halves(&self, f: Slope, rhs: &Tensor) -> Option<Tensor> {
        let shape = broadcast_shape(self.shape(), rhs.shape());
        if !narrow(self.dtype()) {
            return None;
        }
        let [sa, sb] = [self, rhs].map(|t| broadcast_strides(t.shape(), &shape));
        let (a, b) = (self.detach(), rhs.detach());
        Tensor::activation(Which::Two, &[&a, &b], &three(f, &shape, [&sa, &sb])?, &shape)
    }

    /// A softmax along axis `d` in one pass, and the gradient in another: of `-x` with [`NEGATE`], with a 0
    /// more among the values with `QUIET`. For `F32`, `F16`, `BF16` and the `F64` of the CPU.
    pub(super) fn soft(&self, d: usize, flags: u32) -> Option<Tensor> {
        let (outer, n, inner) = self.split_at_axis(d);
        if self.is_empty() || self.too_tall(n, inner) {
            return None;
        }
        // The CPU widens a block of `[n, inner]` at a time, in one thread: with 4096x1024 by the first axis it
        // took 5.5 ms against 2.5 converting the whole tensor, whose lines `F32` takes in one pass.
        if narrow(self.dtype()) && inner > 1 && n * inner > HOST_BLOCK && self.in_host_words() {
            return None;
        }
        let x = self.detach();
        let (lines, shape) = (outer * inner, self.shape());
        // On the host both are the same.
        let rows = inner == 1 && n > SHORT && !x.in_host_words();
        let sizes = [lines, n, inner].map(|v| v as u32);
        let [row, line] = [[sizes[0], sizes[1], flags].to_vec(), [&sizes[..], &[flags]].concat()];
        let y = (rows.then(|| Tensor::activation(Which::Rows, &[&x], &row, shape)).flatten())
            .or_else(|| Tensor::activation(Which::Lines, &[&x], &line, shape))
            .or_else(|| {
                // Through Vulkan the softmax of rows of 16 bits is faster than this shader: the softmin of
                // 4096x1024 of BF16 took 0.078 ms negating first and 0.088 in one pass on an RTX 5060 Ti.
                if rows && narrow(x.dtype()) && flags == NEGATE {
                    return Some(x.neg().softmax(d as isize));
                }
                if rows { x.shader(&ROWS, &[], lines, n, inner, &row) } else { x.lines(&LINES, &[], n, inner, &line) }
            })?;
        let slope = flags & NEGATE;
        Some(Tensor::rule::<TWICE>(y.0.buf.clone(), shape.to_vec(), y.dtype(), &[self], move |_, y, g| {
            vec![Some(y.softmax_slope([outer, n, inner], g, slope).unwrap_or_else(|| {
                rounded_once(y, y, g, |_, y, g| {
                    let gy = g * y;
                    let v = &gy - &(y * &gy.sum_axis(d as isize));
                    if slope != 0 { v.neg() } else { v }
                })
            }))]
        }))
    }

    /// The gradient of the input of a softmax, which this is, along the middle axis of `[outer, n, inner]`, from
    /// that of the result: of its logarithm with [`LOG`], and negated with [`NEGATE`].
    pub(super) fn softmax_slope(&self, [outer, n, inner]: [usize; 3], g: &Tensor, flags: u32) -> Option<Tensor> {
        if !NO_GRAD.get() {
            return None;
        }
        if inner == 1
            && self.dtype() == DType::F32
            && flags & NEGATE == 0
            && let Some(slope) = sequence::softmax_slope(self, g, n, flags & LOG != 0)
        {
            return Some(slope);
        }
        if self.too_tall(n, inner) || self.is_empty() {
            return None;
        }
        let sizes = [outer * inner, n, inner].map(|v| v as u32);
        let (y, g) = (self.detach(), g.detach());
        let rows = inner == 1 && n > SHORT && !y.in_host_words();
        let [row, line] = [[sizes[0], sizes[1], flags].to_vec(), [&sizes[..], &[flags]].concat()];
        (rows.then(|| Tensor::activation(Which::RowsSlope, &[&y, &g], &row, y.shape())).flatten())
            .or_else(|| Tensor::activation(Which::LinesSlope, &[&y, &g], &line, y.shape()))
            .or_else(|| {
                if rows {
                    y.shader(&ROWS_SLOPE, &[&g], outer, n, inner, &row)
                } else {
                    y.lines(&LINES_SLOPE, &[&g], n, inner, &line)
                }
            })
    }

    fn in_host_words(&self) -> bool {
        self.device().0.host(&self.0.buf).is_some()
    }
    /// Whether basic operations are faster than an item for each line, by [`TALL`].
    fn too_tall(&self, n: usize, inner: usize) -> bool {
        inner > 1 && n > TALL && !self.in_host_words()
    }
    /// A shader with an item for each line.
    fn lines(&self, shader: &custom::Shader, more: &[&Tensor], n: usize, inner: usize, sizes: &[u32]) -> Option<Tensor> {
        self.shader(shader, more, (sizes[0] as usize).div_ceil(64), n, inner, sizes)
    }
    /// A shader in so many groups, that takes how many items or groups there are along x, then `sizes` and the
    /// parameters of the type. Those of 16 bits only where no two items write the same word: in lines that are
    /// rows of an even length.
    fn shader(
        &self,
        shader: &custom::Shader,
        more: &[&Tensor],
        groups: usize,
        n: usize,
        inner: usize,
        sizes: &[u32],
    ) -> Option<Tensor> {
        let ty = self.dtype();
        let typed = ty == DType::F32 || (narrow(ty) && inner == 1 && n.is_multiple_of(2));
        if !typed || more.iter().any(|t| t.dtype() != ty) || u32::try_from(self.len()).is_err() {
            return None;
        }
        let across = groups.min(MOST);
        let down = groups.div_ceil(across);
        if down > MOST {
            return None;
        }
        let per = if [ROWS.name, ROWS_SLOPE.name].contains(&shader.name) { across } else { 64 * across } as u32;
        let params: Vec<u32> = [&[per][..], sizes, &tail(ty, self.len())?].concat();
        let inputs: Vec<&Tensor> = std::iter::once(self).chain(more.iter().copied()).collect();
        Tensor::dispatch(shader, &inputs, &params, [across as u32, down as u32, 1], self.shape(), ty)
    }
}
