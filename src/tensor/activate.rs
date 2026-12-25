//! What runs the kernels of `backend/activations.rs`: activations of several tensors and gradients that take
//! more than one tensor besides that of the result. Every function returns `None` where the device has not
//! got the kernel, and then the caller composes the result from basic operations.

use super::*;
use crate::backend::activations::{LINES, LINES_SLOPE, ROWS, Slope, Which, kernel, three};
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

impl Tensor {
    /// A kernel of the family, for `F32`, and for `F64` where the CPU computes in it. Without gradients.
    pub(super) fn activation(which: Which, inputs: &[&Tensor], params: &[u32], shape: &[usize]) -> Option<Tensor> {
        let (first, len) = (inputs[0], numel(shape));
        inputs.iter().for_each(|t| first.same_device(t));
        if inputs.iter().any(|t| t.dtype() != first.dtype()) || len == 0 || u32::try_from(len).is_err() {
            return None;
        }
        let y = match first.dtype() {
            DType::F32 => Tensor::launch(kernel(which), inputs, params, shape, DType::F32)?,
            DType::F64 if first.computes_64() && which != Which::Rows => {
                let bufs: Vec<_> = inputs.iter().map(|t| (&t.0.buf, t.len())).collect();
                let buf = run_wide(which, &bufs, params, len);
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

    /// `e^x / (1 + sum e^x)` along axis `d` in one pass, and the gradient in another.
    pub(super) fn quiet(&self, d: usize) -> Option<Tensor> {
        let (outer, n, inner) = self.split_at_axis(d);
        if self.is_empty() || self.too_tall(n, inner) {
            return None;
        }
        let x = self.detach();
        let (lines, shape) = (outer * inner, self.shape());
        // On the host both are the same.
        let rows = inner == 1 && n > SHORT && x.device().0.host(&x.0.buf).is_none();
        let sizes = [lines, n, inner].map(|v| v as u32);
        let y = (rows.then(|| Tensor::activation(Which::Rows, &[&x], &sizes[..2], shape)).flatten())
            .or_else(|| Tensor::activation(Which::Lines, &[&x], &sizes, shape))
            .or_else(|| if rows { x.shader(&ROWS, &[], lines, &sizes[..2]) } else { x.lines(&LINES, &[], &sizes) })?;
        Some(Tensor::typed_op(y.0.buf.clone(), shape.to_vec(), y.dtype(), &[self], move |_, y, g| {
            vec![Some(y.softmax_slope([outer, n, inner], g, false).unwrap_or_else(|| {
                let gy = g * y;
                &gy - &(y * &gy.sum_axis(d as isize))
            }))]
        }))
    }

    /// The gradient of the input of a softmax, which this is, or its logarithm, along the middle axis of
    /// `[outer, n, inner]`, from that of the result.
    pub(super) fn softmax_slope(&self, [outer, n, inner]: [usize; 3], g: &Tensor, log: bool) -> Option<Tensor> {
        if inner == 1
            && self.dtype() == DType::F32
            && let Some(slope) = sequence::softmax_slope(self, g, n, log)
        {
            return Some(slope);
        }
        if self.too_tall(n, inner) {
            return None;
        }
        let sizes = [outer * inner, n, inner, usize::from(log)].map(|v| v as u32);
        let (y, g) = (self.detach(), g.detach());
        Tensor::activation(Which::LinesSlope, &[&y, &g], &sizes, y.shape())
            .or_else(|| y.lines(&LINES_SLOPE, &[&g], &sizes))
    }

    /// Whether basic operations are faster than an item for each line, by [`TALL`].
    fn too_tall(&self, n: usize, inner: usize) -> bool {
        inner > 1 && n > TALL && self.device().0.host(&self.0.buf).is_none()
    }
    /// A shader with an item for each of `sizes[0]` lines.
    fn lines(&self, shader: &custom::Shader, more: &[&Tensor], sizes: &[u32]) -> Option<Tensor> {
        self.shader(shader, more, (sizes[0] as usize).div_ceil(64), sizes)
    }
    /// A shader in so many groups, that takes how many items or groups there are along x and then `sizes`.
    fn shader(&self, shader: &custom::Shader, more: &[&Tensor], groups: usize, sizes: &[u32]) -> Option<Tensor> {
        if self.dtype() != DType::F32 || more.iter().any(|t| t.dtype() != DType::F32) || u32::try_from(self.len()).is_err() {
            return None;
        }
        let across = groups.min(MOST);
        let down = groups.div_ceil(across);
        if down > MOST {
            return None;
        }
        let per = if shader.name == ROWS.name { across } else { 64 * across } as u32;
        let params: Vec<u32> = std::iter::once(per).chain(sizes.iter().copied()).collect();
        let inputs: Vec<&Tensor> = std::iter::once(self).chain(more.iter().copied()).collect();
        Tensor::dispatch(shader, &inputs, &params, [across as u32, down as u32, 1], self.shape(), DType::F32)
    }
}
