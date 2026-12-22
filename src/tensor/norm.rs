//! Normalizations. The layers in [`crate::nn`] add their scales and shifts.

use super::*;

impl Tensor {
    /// `(x - mean) / sqrt(var + eps)` over `axes`, with the biased variance: the core of layer,
    /// instance, group and batch normalization. Half types are computed in `F32`.
    pub fn normalize(&self, axes: &[isize], eps: f32) -> Tensor {
        self.as_float(|x| {
            let centered = x - &x.mean_axes(axes);
            &centered / &(centered.square().mean_axes(axes) + eps).sqrt()
        })
    }
    /// `x / sqrt(mean(x^2) + eps)` over `axes`.
    pub fn rms_normalize(&self, axes: &[isize], eps: f32) -> Tensor {
        self.as_float(|x| x / &(x.square().mean_axes(axes) + eps).sqrt())
    }
    /// Lp normalization along one axis: `x / ||x||_p`, for `p` 1 or 2. A zero vector stays zero.
    pub fn lp_normalize(&self, axis: isize, p: u32) -> Tensor {
        self.as_float(|x| {
            let norm = match p {
                1 => x.abs().sum_axis(axis),
                2 => x.square().sum_axis(axis).sqrt(),
                _ => panic!("Lp normalization with p = {p}"),
            };
            let zero = norm.eq(&Tensor::zeros(&[], x.device()));
            x / &Tensor::where_(&zero, &Tensor::ones(&[], x.device()), &norm)
        })
    }
}
