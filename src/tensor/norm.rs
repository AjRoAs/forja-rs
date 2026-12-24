//! Normalizations. The layers in [`crate::nn`] add their scales and shifts.

use super::*;
use crate::backend::Scaling;

impl Tensor {
    /// `(x - mean) / sqrt(var + eps)` over `axes`, with the biased variance: the core of layer,
    /// instance, group and batch normalization. Half types are computed in `F32`.
    pub fn normalize(&self, axes: &[isize], eps: f32) -> Tensor {
        self.as_float(|x| {
            if let Some(y) = x.normalize_rows(axes, eps) {
                return y;
            }
            let centered = x - &x.mean_axes(axes);
            &centered / &(centered.square().mean_axes(axes) + eps).sqrt()
        })
    }

    /// The `rows` equal parts of this tensor normalized and then scaled and shifted per channel, in
    /// one pass and without gradients; `None` where that is not possible. Element `e` of the tensor
    /// belongs to channel `e / inner % scale.len()`.
    pub(crate) fn normalize_scaled(
        &self,
        rows: usize,
        eps: f32,
        scale: &Tensor,
        shift: Option<&Tensor>,
        inner: usize,
    ) -> Option<Tensor> {
        let mut inputs = vec![self, scale];
        inputs.extend(shift);
        if self.is_empty() || !sequence::plain(&inputs) {
            return None;
        }
        inputs.iter().for_each(|t| self.same_device(t));
        let s = Scaling {
            scale: &scale.0.buf,
            shift: shift.map(|t| &t.0.buf),
            channels: scale.len(),
            inner,
        };
        let buf = self.device().0.normalize_scaled(&self.0.buf, rows, self.len() / rows, eps, s)?;
        Some(Tensor::leaf(self.device(), buf, self.shape().to_vec(), false))
    }

    /// [`Tensor::normalize`] in one pass of the backend, when `axes` are the trailing ones.
    fn normalize_rows(&self, axes: &[isize], eps: f32) -> Option<Tensor> {
        let r = self.rank();
        let mut ds: Vec<usize> = axes.iter().map(|&a| self.axis(a)).collect();
        ds.sort();
        ds.dedup();
        let trailing = !ds.is_empty() && ds.iter().enumerate().all(|(i, &d)| d == r - ds.len() + i);
        let n: usize = self.shape()[r - ds.len()..].iter().product();
        if !trailing || n == 0 || self.dtype() != DType::F32 {
            return None;
        }
        let rows = self.len() / n;
        let buf = self.device().0.normalize(&self.0.buf, rows, n, eps)?;
        crate::profile::work(0, 8 * self.len());
        let shape = self.shape().to_vec();
        Some(Tensor::op(buf, shape.clone(), &[self], move |x, y, g| {
            // (g - mean(g) - y mean(g y)) / std, per row.
            let (x, y, g) = (x[0].reshape(&[rows, n]), y.reshape(&[rows, n]), g.reshape(&[rows, n]));
            let inv = (x.var_axes(&[1]) + eps).sqrt().recip();
            let gx = &(&(&g - &g.mean_axis(1)) - &(&y * &(&g * &y).mean_axis(1))) * &inv;
            vec![Some(gx.reshape(&shape))]
        }))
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
