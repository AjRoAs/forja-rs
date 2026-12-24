//! Products of 8-bit codes in integers, where the values are in host memory: on the CPU and the
//! NPUs, which compute the rest on it. `None` makes the caller compute them in `F32`.

use super::*;
use crate::PoolOptions;
use crate::backend::integer::{
    self, Codes, Image, Line, MAX_TERMS, Output, Rounded, Steps, Weights,
};

/// The weights of a product or convolution: `[out, ..]` codes and what goes with each output, one
/// value or one for all. `bias`, added to the sums, may be empty.
pub(crate) struct IntWeights<'a> {
    pub codes: &'a Tensor,
    pub zero: &'a [i32],
    pub scale: &'a [f32],
    pub bias: &'a [i32],
}

impl Output {
    fn dtype(self) -> DType {
        match self {
            Output::I32 => DType::I32,
            Output::F32 => DType::F32,
            Output::Codes { signed: true, .. } => DType::I8,
            Output::Codes { signed: false, .. } => DType::U8,
        }
    }
}

/// `[smallest, largest]` code of `I8` or `U8`.
pub(crate) fn limits(dtype: DType) -> [i32; 2] {
    if dtype == DType::I8 {
        [-128, 127]
    } else {
        [0, 255]
    }
}

impl Tensor {
    fn codes(&self) -> Option<Codes<'_>> {
        if !matches!(self.dtype(), DType::I8 | DType::U8) {
            return None;
        }
        let words = self.device().0.host(&self.0.buf)?;
        Some(Codes {
            bytes: &bytemuck::cast_slice(words)[..self.len()],
            signed: self.dtype() == DType::I8,
        })
    }

    fn with_codes(&self, words: Vec<u32>, shape: Vec<usize>, dtype: DType) -> Tensor {
        Tensor::typed_leaf(
            self.device(),
            self.device().0.upload(words),
            shape,
            dtype,
            false,
        )
    }

    /// Whether an operation can use codes without losing a gradient.
    pub(crate) fn wants_grad(&self) -> bool {
        self.0.requires_grad && !NO_GRAD.get()
    }

    /// `X W^T` of `[.., k]` codes by `[n, k]` ones, with a zero point and a scale for each row of
    /// `X` or one for all. Only [`Output::F32`] reads the scales of `X`.
    pub(crate) fn int_product(
        &self,
        zero: &[i32],
        scale: &[f32],
        w: &IntWeights,
        output: Output,
    ) -> Option<Tensor> {
        let &[n, k] = w.codes.shape() else {
            return None;
        };
        if self.shape().last() != Some(&k) || k == 0 || k > MAX_TERMS {
            return None;
        }
        let weights = Weights {
            codes: w.codes.codes()?,
            zero: w.zero,
            scale: w.scale,
            bias: w.bias,
        };
        let m = self.len() / k;
        let words = integer::product(self.codes()?, zero, scale, &weights, [m, k, n], output);
        let mut shape = self.0.shape.clone();
        *shape.last_mut()? = n;
        Some(self.with_codes(words, shape, output.dtype()))
    }

    /// The convolution of `[n, c, ..]` codes by `[out, c / groups, ..]` ones, over one or two axes.
    pub(crate) fn int_conv(
        &self,
        zero: i32,
        w: &IntWeights,
        o: &ConvOptions,
        output: Output,
    ) -> Option<Tensor> {
        let r = self.rank().checked_sub(2).filter(|r| matches!(r, 1 | 2))?;
        let (x, ws) = (self.shape(), w.codes.shape());
        let groups = o.groups.max(1);
        if ws.len() != r + 2 || ws[1] * groups != x[1] || !ws[0].is_multiple_of(groups) {
            return None;
        }
        // A missing first axis has size 1.
        let two = |v: &[usize], all: usize| match *v {
            [] => Some([all, all]),
            [v] => Some(if r == 1 { [1, v] } else { [v, v] }),
            [a, b] if r == 2 => Some([a, b]),
            _ => None,
        };
        let pads = |f: fn(&(usize, usize)) -> usize| {
            let v: Vec<usize> = o.padding.iter().map(f).collect();
            match v[..] {
                [] => Some([0, 0]),
                [v] if r == 1 => Some([0, v]),
                [v] => Some([v, v]),
                [a, b] if r == 2 => Some([a, b]),
                _ => None,
            }
        };
        let (size, kernel) = (two(&x[2..], 1)?, two(&ws[2..], 1)?);
        let (stride, dilation) = (two(&o.stride, 1)?, two(&o.dilation, 1)?);
        let (before, after) = (pads(|p| p.0)?, pads(|p| p.1)?);
        let mut windows = [0; 2];
        for d in 0..2 {
            let span = dilation[d] * kernel[d].checked_sub(1)? + 1;
            windows[d] = (size[d] + before[d] + after[d]).checked_sub(span)? / stride[d] + 1;
        }
        let g = Image {
            n: x[0],
            c: x[1],
            size,
            out: ws[0],
            groups,
            kernel,
            stride,
            dilation,
            before,
            windows,
        };
        if self.is_empty() || ws[1] * kernel[0] * kernel[1] > MAX_TERMS {
            return None;
        }
        let weights = Weights {
            codes: w.codes.codes()?,
            zero: w.zero,
            scale: w.scale,
            bias: w.bias,
        };
        let words = integer::convolution(self.codes()?, zero, &weights, g, output);
        let mut shape = vec![x[0], ws[0]];
        shape.extend(&windows[2 - r..]);
        Some(self.with_codes(words, shape, output.dtype()))
    }

    /// Rows of the last axis as codes of `dtype`, `I8` or `U8`, between `limits`.
    pub(crate) fn int_round(
        &self,
        steps: Steps,
        dtype: DType,
        limits: [i32; 2],
    ) -> Option<(Tensor, Vec<f32>, Vec<i32>)> {
        let k = *self.shape().last()?;
        let Rounded { words, scale, zero } = integer::round(self.as_slice()?, k, steps, limits);
        Some((
            self.with_codes(words, self.0.shape.clone(), dtype),
            scale,
            zero,
        ))
    }

    /// `(self - zero) * scale + (rhs - zero) * scale`, in steps of the result, plus its zero point,
    /// for codes of the same shape. Each side is `(zero, scale)`.
    pub(crate) fn int_add(
        &self,
        a: (i32, f32),
        rhs: &Tensor,
        b: (i32, f32),
        zero: i32,
        dtype: DType,
    ) -> Option<Tensor> {
        if self.shape() != rhs.shape() {
            return None;
        }
        let line = |codes, (z, step): (i32, f32)| Line {
            codes,
            offset: -(z as f32 * step),
            step,
        };
        let words = integer::add(
            line(self.codes()?, a),
            line(rhs.codes()?, b),
            zero,
            limits(dtype),
        );
        Some(self.with_codes(words, self.0.shape.clone(), dtype))
    }

    /// Codes of `dtype` read from a table with the result for each of the 256 bytes.
    pub(crate) fn int_lookup(&self, table: &[u8; 256], dtype: DType) -> Option<Tensor> {
        let words = integer::lookup(self.codes()?.bytes, table);
        Some(self.with_codes(words, self.0.shape.clone(), dtype))
    }

    /// The largest code of each window over one or two axes, with a window count that is not rounded
    /// up.
    pub(crate) fn int_max_pool(&self, o: &PoolOptions) -> Option<Tensor> {
        let r = self.rank().checked_sub(2).filter(|r| matches!(r, 1 | 2))?;
        if o.ceil_mode || self.is_empty() {
            return None;
        }
        let x = self.codes()?;
        // A missing first axis has size 1.
        let two = |v: &[usize], none: usize| if r == 1 { [none, v[0]] } else { [v[0], v[1]] };
        let (before, after): (Vec<usize>, Vec<usize>) = o.padding.iter().copied().unzip();
        let size = two(&self.shape()[2..], 1);
        let (kernel, stride, dilation) =
            (two(&o.kernel, 1), two(&o.stride, 1), two(&o.dilation, 1));
        let (before, after) = (two(&before, 0), two(&after, 0));
        let mut windows = [0; 2];
        for d in 0..2 {
            let span = dilation[d] * kernel[d].checked_sub(1)? + 1;
            windows[d] = (size[d] + before[d] + after[d]).checked_sub(span)? / stride[d] + 1;
        }
        let g = Image {
            n: self.shape()[0],
            c: self.shape()[1],
            size,
            out: self.shape()[1],
            groups: 1,
            kernel,
            stride,
            dilation,
            before,
            windows,
        };
        let mut shape = self.shape()[..2].to_vec();
        shape.extend(&windows[2 - r..]);
        Some(self.with_codes(integer::max_pool(x, &g), shape, self.dtype()))
    }

    /// The sum of each plane of `[n, c, ..]` codes, as `[n, c, 1, ..]` in `I32`.
    pub(crate) fn int_plane_sums(&self) -> Option<Tensor> {
        let plane: usize = self.shape().get(2..)?.iter().product();
        if plane == 0 {
            return None;
        }
        let sums = integer::sums(self.codes()?, plane);
        let mut shape = vec![1; self.rank()];
        shape[..2].copy_from_slice(&self.shape()[..2]);
        Some(self.with_codes(bytemuck::cast_vec(sums), shape, DType::I32))
    }
}
