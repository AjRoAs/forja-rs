//! Normalizations. The layers in [`crate::nn`] add their scales and shifts.

use super::*;
use crate::backend::{NormKind, RowNorm, Scaling, Statistic};

/// The gradients of `(x - mean) inv scale + shift` per channel of `[n, c, ...]`, with the statistics of `x`
/// itself, for `x` (if `wanted`), `scale` and `shift`, from that of the result: two passes over the data.
/// `None` on devices that fuse the operations of the formula.
fn channel_slopes(x: &Tensor, g: &Tensor, [mean, inv, scale]: [&Tensor; 3], wanted: bool) -> Option<[Option<Tensor>; 3]> {
    let (n, c) = (x.shape()[0], x.shape()[1]);
    let inner = x.len() / (n * c);
    if !sequence::plain(&[g]) || x.len() != g.len() {
        return None;
    }
    let p = [inner as u32, c as u32];
    let (x, scale) = (x.detach(), scale.detach());
    let sums = Tensor::launch(crate::backend::cpu::channel_slope_sums(), &[&x, g, mean], &p, &[c, 2], DType::F32)?;
    profile::work(0, 8 * x.len());
    let part = |i: usize| sums.narrow(1, i, 1).reshape(&[c]);
    let (first, second) = (part(0), part(1));
    let gx = if wanted {
        // With h = g scale and z = (x - mean) inv: (h - mean(h) - z mean(h z)) inv.
        let each = 1.0 / (n * inner) as f32;
        let of = [mean.clone(), &first * each, &(&second * each) * &inv.square(), inv * &scale];
        let of = Tensor::cat(&of.each_ref(), 0);
        profile::work(0, 12 * x.len());
        Some(Tensor::launch(crate::backend::cpu::channel_slope(), &[&x, g, &of], &p, x.shape(), DType::F32)?)
    } else {
        None
    };
    Some([gx, Some(&second * inv), Some(first)])
}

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

    /// The mean of every channel of `[n, c, ...]`, as `[c]`.
    fn channel_means(&self) -> Tensor {
        let (n, c) = (self.shape()[0], self.shape()[1]);
        self.reshape(&[n, c, self.len() / n / c]).mean_axis(2).mean_axis(0).reshape(&[c])
    }

    /// `(self - mean) * scale + shift`, all of them `[c]` for the channels of `[n, c, ...]`.
    pub(crate) fn channel_affine(&self, mean: &Tensor, scale: &Tensor, shift: &Tensor) -> Tensor {
        let c = self.shape()[1];
        let inputs = [self, mean, scale, shift];
        let inner = self.len() / (self.shape()[0] * c).max(1);
        if !self.is_empty() && sequence::plain(&inputs) && inputs[1..].iter().all(|t| t.len() == c) {
            inputs[1..].iter().for_each(|t| self.same_device(t));
            let bufs = inputs.map(|t| &t.0.buf);
            // Devices that fuse operations make one kernel of the three below.
            let kernel = crate::backend::cpu::channel_affine();
            if let Some(buf) = self.device().0.custom(kernel, &bufs, &[inner as u32, c as u32], self.len()) {
                profile::work(0, 8 * self.len());
                return Tensor::leaf(self.device(), buf, self.shape().to_vec(), false);
            }
        }
        let mut shape = vec![1; self.rank()];
        shape[1] = c;
        let [mean, scale, shift] = [mean, scale, shift].map(|t| t.reshape(&shape));
        &(&(self - &mean) * &scale) + &shift
    }

    /// `[n, c, ...]` normalized per channel, times `scale` plus `shift` (both `[c]`), and the mean and
    /// the biased variance of each channel: the data is read once for both. `None` where the device
    /// cannot, and for short channels.
    pub(crate) fn normalize_channels(&self, eps: f32, scale: &Tensor, shift: &Tensor) -> Option<[Tensor; 3]> {
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let inner = self.len() / (n * c).max(1);
        if self.dtype() != DType::F32 || inner < 16 {
            return None;
        }
        let x = self.detach();
        let both = x.reshape(&[n, c, inner]).aggregated_together(Statistic::Var, 2, inner as f32)?;
        let scale_now = scale.detach();
        // Those of the whole channel from those of its `n` parts of the same size.
        let moments = channels::Moments::of(&both, n, &scale_now, eps);
        let [mean, var, inv, by] = match &moments {
            Some(all) => [0, 1, 2, 3].map(|i| all.part(i)),
            None => {
                let [var, mean] = [0, n * c].map(|at| both.narrow(0, at, n * c).reshape(&[n, c]));
                let var = (&var.mean_axis(0) + &mean.var_axes(&[0])).reshape(&[c]);
                let inv = (&var + eps).sqrt().recip();
                let by = &inv * &scale_now;
                [mean.mean_axis(0).reshape(&[c]), var, inv, by]
            }
        };
        let y = x.channel_affine(&mean, &by, &shift.detach());
        let parents = [self, scale, shift];
        if NO_GRAD.get() || !parents.iter().any(|t| t.0.requires_grad) {
            return Some([y, mean, var]);
        }
        let (m, wanted) = (mean.clone(), parents.map(|t| t.0.requires_grad));
        let y = Tensor::second(y.0.buf.clone(), self.shape().to_vec(), &parents, move |p, _, g| {
            // With z = (x - mean) / std and h = g scale, per channel:
            // x: (h - mean(h) - z mean(h z)) / std, scale: sum(g z), shift: sum(g).
            let count = (n * inner) as f32;
            let linked;
            let (m, inv) = if NO_GRAD.get() {
                let known = moments.as_ref().and_then(|all| all.slopes(&p[0], g, wanted[0]));
                if let Some([gx, gz, g1]) = known.or_else(|| channel_slopes(&p[0], g, [&m, &inv, &p[1]], wanted[0])) {
                    return vec![gx, gz.filter(|_| wanted[1]), g1.filter(|_| wanted[2])];
                }
                (&m, &inv)
            } else {
                // Reuse the exact saved statistics, not a second forward with
                // different rounding or another update to the running averages.
                let mut shape = vec![1; g.rank()];
                shape[1] = c;
                let mean = Tensor::second(m.0.buf.clone(), vec![c], &[&p[0]], {
                    let shape = shape.clone();
                    move |x, _, h| vec![Some((h / count).reshape(&shape).expand(x[0].shape()))]
                });
                let centered = &p[0] - &mean.reshape(&shape);
                let std_inv = Tensor::second(inv.0.buf.clone(), vec![c], &[&centered], move |x, y, h| {
                    let slope = (&(h * y) * &y.square()) / -count;
                    vec![Some(&x[0] * &slope.reshape(&shape))]
                });
                linked = (mean, std_inv);
                (&linked.0, &linked.1)
            };
            let zero = Tensor::zeros(&[c], g.device());
            let z = p[0].channel_affine(m, inv, &zero);
            let (g1, gz) = (g.channel_means(), (g * &z).channel_means());
            let gx = wanted[0].then(|| {
                let mut shape = vec![1; g.rank()];
                shape[1] = c;
                let by = inv * &p[1];
                let [a, b, by] = [&g1, &gz, &by].map(|t| t.reshape(&shape));
                &(&(g - &a) - &(&z * &b)) * &by
            });
            vec![gx, wanted[1].then(|| &gz * count), wanted[2].then(|| &g1 * count)]
        });
        Some([y, mean, var])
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

    /// The last axis normalized, times `scale` plus `shift`, for tensors that want gradients: one pass, and
    /// another for the gradient of this tensor. `None` where the device or the types do not allow it.
    pub(crate) fn normalize_tracked(&self, eps: f32, scale: &Tensor, shift: Option<&Tensor>) -> Option<Tensor> {
        let n = *self.shape().last()?;
        let (own, by) = (shift.map(Tensor::detach), scale.detach());
        let y = self.detach().normalize_scaled(self.len() / n.max(1), eps, &by, own.as_ref(), 1)?;
        let mut parents = vec![self, scale];
        parents.extend(shift);
        let wanted: Vec<bool> = parents.iter().map(|t| t.0.requires_grad).collect();
        Some(Tensor::second(y.0.buf.clone(), self.shape().to_vec(), &parents, move |p, _, g| {
            let (x, scale) = (&p[0], &p[1]);
            let gx = wanted[0].then(|| {
                sequence::norm_slope(x, g, Some(scale), n, eps).unwrap_or_else(|| {
                    // With h = g scale and z the normalized x: (h - mean(h) - z mean(h z)) / std.
                    let (h, z) = (g * scale, x.normalize(&[-1], eps));
                    let inv = (x.var_axes(&[-1]) + eps).sqrt().recip();
                    &(&(&h - &h.mean_axis(-1)) - &(&z * &(&h * &z).mean_axis(-1))) * &inv
                })
            });
            let by = wanted[1].then(|| (g * &x.normalize(&[-1], eps)).sum_to(scale.shape()));
            let mut all = vec![gx, by];
            all.extend(p.get(2).map(|s| wanted[2].then(|| g.sum_to(s.shape()))));
            all
        }))
    }

    /// The last axis normalized without leaving the type of this tensor, which is a narrow one.
    /// Without gradients: those are computed in `F32`. The scale and the shift are in `F32` or in
    /// that type.
    pub(crate) fn narrow_norm(
        &self,
        kind: NormKind,
        eps: f32,
        scale: Option<&Tensor>,
        shift: Option<&Tensor>,
    ) -> Option<Tensor> {
        let weights = scale.or(shift).map_or(DType::F32, |w| w.dtype());
        let mut inputs = vec![self];
        inputs.extend(scale);
        inputs.extend(shift);
        let narrow = |t: DType| matches!(t, DType::F16 | DType::BF16);
        let typed = inputs[1..].iter().all(|w| w.dtype() == weights) && (weights == DType::F32 || weights == self.dtype());
        let tracked = !NO_GRAD.get() && inputs.iter().any(|t| t.0.requires_grad);
        let direct = narrow(self.dtype()) || kind == NormKind::Unit && self.dtype() == DType::F32;
        if !direct || !typed || tracked || self.is_empty() {
            return None;
        }
        inputs.iter().for_each(|t| self.same_device(t));
        let n = *self.shape().last()?;
        let s = RowNorm {
            kind,
            ty: self.dtype(),
            rows: self.len() / n,
            n,
            eps,
            scale: scale.map(|t| &t.0.buf),
            shift: shift.map(|t| &t.0.buf),
            weights,
        };
        let buf = self.device().0.norm_rows(&self.0.buf, &s)?;
        crate::profile::work(0, 4 * self.len());
        Some(Tensor::typed_leaf(self.device(), buf, self.0.shape.clone(), self.dtype(), false))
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
        Some(Tensor::second(buf, shape.clone(), &[self], move |x, y, g| {
            if let Some(gx) = sequence::norm_slope(&x[0], g, None, n, eps) {
                return vec![Some(gx)];
            }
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
