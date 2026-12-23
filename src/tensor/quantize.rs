//! `QuantizeLinear` and `DequantizeLinear` of ONNX: per tensor, per axis and by blocks.

use super::*;

impl Tensor {
    /// `saturate(round(self / scale) + zero)` in type `to`, an integer of up to 32 bits or a small
    /// float, rounding to nearest even. Without `zero` it is 0.
    ///
    /// `scale` and `zero` have one value for the whole tensor, or one per position of `axis`, or,
    /// if `block` is not 0, the shape of `self` with `axis` divided by `block` and rounded up:
    /// each value then covers `block` consecutive elements of `axis`.
    pub fn quantize_linear(
        &self,
        scale: &Tensor,
        zero: Option<&Tensor>,
        axis: isize,
        block: usize,
        to: DType,
    ) -> Tensor {
        let small = to.is_small_float();
        assert!(
            small || (to.lane() == DType::I32 && to != DType::Bool && to.bits().unwrap() <= 32),
            "quantize_linear to {to:?}"
        );
        let mut q = &self.to_dtype(DType::F32) / &self.spread(scale, axis, block);
        if !small {
            q = q.round();
        }
        if let Some(z) = zero {
            q = &q + &self.spread(z, axis, block);
        }
        if small {
            return q.to_dtype_saturated(to);
        }
        let bits = to.bits().unwrap() as i32;
        let signed = matches!(
            to,
            DType::I32 | DType::I16 | DType::I8 | DType::I4 | DType::I2
        );
        let (lo, hi) = if signed {
            (-(2f64.powi(bits - 1)), 2f64.powi(bits - 1) - 1.0)
        } else {
            (0.0, 2f64.powi(bits) - 1.0)
        };
        q.clamp(lo as f32, hi as f32).to_dtype(to)
    }

    /// `(self - zero) * scale` in the type of `scale`, whose shapes are those of
    /// [`Tensor::quantize_linear`].
    pub fn dequantize_linear(
        &self,
        scale: &Tensor,
        zero: Option<&Tensor>,
        axis: isize,
        block: usize,
    ) -> Tensor {
        let mut v = self.to_dtype(DType::F32);
        if let Some(z) = zero {
            v = &v - &self.spread(z, axis, block);
        }
        (&v * &self.spread(scale, axis, block)).to_dtype(scale.dtype())
    }

    /// A scale or zero in `F32`, shaped to broadcast with `self`.
    fn spread(&self, v: &Tensor, axis: isize, block: usize) -> Tensor {
        let v = v.to_dtype(DType::F32);
        if v.len() == 1 || self.rank() == 0 {
            return v.reshape(&[]);
        }
        let a = self.axis(axis);
        let size = self.shape()[a];
        let mut shape = self.shape().to_vec();
        if block > 0 {
            shape[a] = size.div_ceil(block);
            assert_eq!(
                v.shape(),
                shape,
                "scales for {:?} in blocks of {block} along axis {a}",
                self.shape()
            );
            let idx: Vec<u32> = (0..size).map(|i| (i / block) as u32).collect();
            return v.index_select(a as isize, &idx);
        }
        assert_eq!(
            v.shape(),
            [size],
            "scales for axis {a} of {:?}",
            self.shape()
        );
        shape.fill(1);
        shape[a] = size;
        v.reshape(&shape)
    }
}
