//! Activation functions composed from the basic operations, with PyTorch's values and gradients,
//! also on the boundaries. [`crate::nn::Activation`] names them for layers and configurations.

use super::*;
use crate::backend::activations::{NEGATE, QUIET, Slope};
use crate::backend::{Curve, Pair};

/// `e^-x` still fits below this argument of `e^x`.
fn largest_exp(dtype: DType) -> f32 {
    if dtype == DType::F64 { 709.0 } else { 88.0 }
}

impl Tensor {
    /// `ln(1 + e^(beta x)) / beta`, and `x` itself where `beta x` is above `threshold`, as
    /// `torch.nn.functional.softplus(x, beta, threshold)`.
    pub fn softplus_with(&self, beta: f32, threshold: f32) -> Tensor {
        // From 18 on `x` and the sum are the same number of 24 bits, and the slope is 1.
        let plain = beta == 1.0 && threshold >= 18.0 && self.float_lane() != DType::F64;
        let (curve, slope) = if plain {
            (Curve::Softplus, Curve::SoftplusSlope)
        } else {
            (Curve::SoftplusWith, Curve::SoftplusWithSlope)
        };
        let of = f64::from(beta);
        let k = [of, f64::from(threshold), 1.0 / of];
        self.curved(curve, Some(slope), if plain { &[] } else { &k }, |x| x.softplus_composed(beta, threshold))
    }

    fn softplus_composed(&self, beta: f32, threshold: f32) -> Tensor {
        self.as_float(|x| {
            let scaled = x * beta;
            let over = scaled.gt(threshold.min(largest_exp(x.dtype())));
            // The exponential never sees a large argument, so no infinity reaches the gradient.
            let y = scaled.masked_fill(&over, 0.0).exp().log1p();
            Tensor::where_(&over, x, &y.mul_f64(1.0 / f64::from(beta)))
        })
    }

    /// `alpha (e^(x / alpha) - 1)` at and below 0, `x` above: the common part of CELU and SELU.
    fn exponential_tail(&self, alpha: f64) -> Tensor {
        let positive = self.gt(0.0);
        let tail = self
            .masked_fill(&positive, 0.0)
            .mul_f64(1.0 / alpha)
            .expm1()
            .mul_f64(alpha);
        Tensor::where_(&positive, self, &tail)
    }

    /// `x` for positive `x`, else `alpha (e^(x / alpha) - 1)`.
    pub fn celu(&self, alpha: f32) -> Tensor {
        if !self.dtype().is_float() {
            return self.to_float().celu(alpha);
        }
        let alpha = f64::from(alpha);
        self.curved(Curve::Elu, Some(Curve::EluSlope), &[alpha, 1.0, 1.0 / alpha], |x| x.exponential_tail(alpha))
    }

    /// The self-normalizing `scale * elu(x, alpha)` with the constants of the paper.
    pub fn selu(&self) -> Tensor {
        const ALPHA: f64 = 1.673_263_242_354_377_2;
        const SCALE: f64 = 1.050_700_987_355_480_5;
        if !self.dtype().is_float() {
            return self.to_float().selu();
        }
        self.curved(Curve::Elu, Some(Curve::EluSlope), &[ALPHA * SCALE, SCALE, 1.0], |x| {
            let positive = x.gt(0.0);
            let tail = x.masked_fill(&positive, 0.0).expm1().mul_f64(ALPHA);
            Tensor::where_(&positive, x, &tail).mul_f64(SCALE)
        })
    }

    /// `x` for positive `x`, else `weight * x`. `weight` has one value, or one per entry of
    /// axis 1.
    pub fn prelu(&self, weight: &Tensor) -> Tensor {
        self.same_device(weight);
        let n = weight.len();
        let weight = if n == 1 {
            weight.reshape(&[])
        } else {
            assert!(
                self.rank() >= 2 && self.shape()[1] == n,
                "{n} PReLU weights for {:?}",
                self.shape()
            );
            let mut shape = vec![1; self.rank()];
            shape[1] = n;
            weight.reshape(&shape)
        };
        let halves = matches!(self.dtype(), DType::F16 | DType::BF16) && weight.dtype() == self.dtype();
        if let Some(y) = halves.then(|| self.paired(Pair::Prelu, &weight)).flatten() {
            return self.prelu_of(y, &weight);
        }
        if let Some((x, w, dtype)) = self.float_pair(&weight) {
            return x.prelu_with(&w).to_dtype(dtype);
        }
        self.prelu_with(&weight)
    }

    /// `x` and a weight that broadcasts to it, both in the type they compute in.
    fn prelu_with(&self, weight: &Tensor) -> Tensor {
        if let Some(y) = self.paired(Pair::Prelu, weight) {
            return self.prelu_of(y, weight);
        }
        let positive = self.gt(0.0);
        let negative = &self.masked_fill(&positive, 0.0) * weight;
        Tensor::where_(&positive, self, &negative)
    }

    /// `y`, the PReLU of `x` and `weight` in one pass, with its gradients. The weight's is summed in `F32`
    /// from `F16` and `BF16`, as their conversions would.
    fn prelu_of(&self, y: Tensor, weight: &Tensor) -> Tensor {
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), y.dtype(), &[self, weight], |x, _, g| {
            if !NO_GRAD.get() {
                let mask = x[0].le(0.0);
                let gx = x[0].is_tracked().then(|| Tensor::where_(&mask, &(g * &x[1]), g));
                let gw = x[1].is_tracked().then(|| {
                    let ty = g.float_lane();
                    (&g.to_dtype(ty) * &x[0].to_dtype(ty)).keep(&mask).sum_to(x[1].shape()).to_dtype(g.dtype())
                });
                return vec![gx, gw];
            }
            let outside = || x[0].step().neg() + 1.0;
            let gx = x[0].0.requires_grad.then(|| {
                g.times_three(Slope::Prelu, &x[0], &x[1])
                    .unwrap_or_else(|| &g.keep(&x[0].step()) + &(g * &x[1]).keep(&outside()))
            });
            let gw = x[1].0.requires_grad.then(|| {
                let ty = g.dtype();
                if matches!(ty, DType::F16 | DType::BF16) {
                    let [wx, wg] = [&x[0], g].map(|t| t.detach().to_dtype(DType::F32));
                    let each = wx.paired(Pair::PreluWeight, &wg);
                    let each = each.unwrap_or_else(|| (&wg * &wx).keep(&(wx.step().neg() + 1.0)));
                    return each.sum_to(x[1].shape()).to_dtype(ty);
                }
                let each = x[0].paired(Pair::PreluWeight, g);
                each.unwrap_or_else(|| (g * &x[0]).keep(&outside())).sum_to(x[1].shape())
            });
            vec![gx, gw]
        })
    }

    /// `x - bias sign(x)` where `|x| > lambda`, else 0: ONNX `Shrink`.
    pub fn shrink(&self, lambda: f32, bias: f32) -> Tensor {
        self.curved(Curve::Shrink, Some(Curve::ShrinkSlope), &[lambda.into(), bias.into()], |x| {
            let small = x.abs().le(lambda);
            (x - &(&x.sign() * bias)).masked_fill(&small, 0.0)
        })
    }

    /// `x` where `|x| > lambda`, else 0.
    pub fn hard_shrink(&self, lambda: f32) -> Tensor {
        self.curved(Curve::Shrink, Some(Curve::ShrinkSlope), &[lambda.into(), 0.0], |x| {
            x.masked_fill(&x.abs().le(lambda), 0.0)
        })
    }

    /// `x` moved `lambda` towards 0, and 0 within `lambda` of it.
    pub fn soft_shrink(&self, lambda: f32) -> Tensor {
        self.shrink(lambda, lambda)
    }

    /// `x / (1 + |x|)`.
    pub fn softsign(&self) -> Tensor {
        self.curved(Curve::Softsign, Some(Curve::SoftsignSlope), &[], |x| x / &(x.abs() + 1.0))
    }

    /// `ln(sigmoid(x))`, without rounding to `ln(0)`.
    pub fn log_sigmoid(&self) -> Tensor {
        self.curved(Curve::LogSigmoid, Some(Curve::LogSigmoidSlope), &[], |x| x.neg().softplus().neg())
    }

    /// `x - tanh(x)`.
    pub fn tanhshrink(&self) -> Tensor {
        self.curved(Curve::Tanhshrink, Some(Curve::TanhshrinkSlope), &[], |x| x - &x.tanh())
    }

    /// `x` above `threshold`, else `value`.
    pub fn threshold(&self, threshold: f32, value: f32) -> Tensor {
        self.curved(Curve::Threshold, Some(Curve::ThresholdSlope), &[threshold.into(), value.into()], |x| {
            let value = Tensor::full(value, &[], x.device()).to_dtype(x.dtype());
            Tensor::where_(&x.le(threshold), &value, x)
        })
    }

    /// `x` above `alpha`, else 0: [`Tensor::threshold`] with 0.
    pub fn thresholded_relu(&self, alpha: f32) -> Tensor {
        self.threshold(alpha, 0.0)
    }

    /// `softmax(-x)`.
    pub fn softmin(&self, axis: isize) -> Tensor {
        let typed = matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16) || self.computes_64();
        if let Some(y) = typed.then(|| self.soft(self.axis(axis), NEGATE)).flatten() {
            return y;
        }
        if matches!(self.dtype(), DType::F16 | DType::BF16) {
            return self.as_float(|x| x.softmin(axis));
        }
        self.neg().softmax(axis)
    }

    /// `e^x / (1 + sum e^x)` along `axis`: a softmax that may give every entry little weight.
    pub fn quiet_softmax(&self, axis: isize) -> Tensor {
        if self.is_empty() {
            return self.to_dtype(self.result());
        }
        if matches!(self.dtype(), DType::F16 | DType::BF16)
            && let Some(y) = self.soft(self.axis(axis), QUIET)
        {
            return y;
        }
        self.as_float(|x| {
            if let Some(y) = x.soft(x.axis(axis), QUIET) {
                return y;
            }
            // The largest value is factored out; a row of -inf keeps 0 instead.
            let top = x.detach().max_axis(axis);
            let top = top.masked_fill(&top.eq(f32::NEG_INFINITY), 0.0);
            let e = (x - &top).exp();
            let below = &e.sum_axis(axis) + &top.neg().exp();
            &e / &below
        })
    }
}
