//! Activation functions composed from the basic operations, with PyTorch's values and gradients,
//! also on the boundaries. [`crate::nn::Activation`] names them for layers and configurations.

use super::*;

/// `e^-x` still fits below this argument of `e^x`.
fn largest_exp(dtype: DType) -> f32 {
    if dtype == DType::F64 { 709.0 } else { 88.0 }
}

impl Tensor {
    pub(super) fn smooth(&self, mish: bool) -> Option<Tensor> {
        if self.dtype() != DType::F32 || self.is_empty() {
            return None;
        }
        let kernels = crate::backend::cpu_smooth::kernels();
        let i = 2 * usize::from(mish);
        let buf = self.device().0.custom(&kernels[i], &[&self.0.buf], &[], self.len())?;
        profile::work(0, 8 * self.len());
        Some(Tensor::op(buf, self.shape().to_vec(), &[self], move |xs, _, g| {
            let x = &xs[0];
            let dx = Tensor::launch(&kernels[i + 1], &[x, g], &[], x.shape(), DType::F32).unwrap_or_else(|| {
                if mish {
                    let t = x.softplus().tanh();
                    g * &(&t + &(x * &(&(t.square().neg() + 1.0) * &x.sigmoid())))
                } else {
                    g * &x.sigmoid()
                }
            });
            vec![Some(dx)]
        }))
    }

    /// `ln(1 + e^(beta x)) / beta`, and `x` itself where `beta x` is above `threshold`, as
    /// `torch.nn.functional.softplus(x, beta, threshold)`.
    pub fn softplus_with(&self, beta: f32, threshold: f32) -> Tensor {
        if beta == 1.0
            && threshold >= 88.0
            && let Some(y) = self.smooth(false)
        {
            return y;
        }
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
        self.as_float(|x| x.exponential_tail(f64::from(alpha)))
    }

    /// The self-normalizing `scale * elu(x, alpha)` with the constants of the paper.
    pub fn selu(&self) -> Tensor {
        const ALPHA: f64 = 1.673_263_242_354_377_2;
        const SCALE: f64 = 1.050_700_987_355_480_5;
        self.as_float(|x| {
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
        let positive = self.gt(0.0);
        let negative = &self.masked_fill(&positive, 0.0) * &weight;
        Tensor::where_(&positive, self, &negative)
    }

    /// `x - bias sign(x)` where `|x| > lambda`, else 0: ONNX `Shrink`.
    pub fn shrink(&self, lambda: f32, bias: f32) -> Tensor {
        let small = self.abs().le(lambda);
        (self - &(&self.sign() * bias)).masked_fill(&small, 0.0)
    }

    /// `x` where `|x| > lambda`, else 0.
    pub fn hard_shrink(&self, lambda: f32) -> Tensor {
        self.masked_fill(&self.abs().le(lambda), 0.0)
    }

    /// `x` moved `lambda` towards 0, and 0 within `lambda` of it.
    pub fn soft_shrink(&self, lambda: f32) -> Tensor {
        self.shrink(lambda, lambda)
    }

    /// `x / (1 + |x|)`.
    pub fn softsign(&self) -> Tensor {
        self / &(self.abs() + 1.0)
    }

    /// `ln(sigmoid(x))`, without rounding to `ln(0)`.
    pub fn log_sigmoid(&self) -> Tensor {
        self.neg().softplus().neg()
    }

    /// `x - tanh(x)`.
    pub fn tanhshrink(&self) -> Tensor {
        self - &self.tanh()
    }

    /// `x` above `threshold`, else `value`.
    pub fn threshold(&self, threshold: f32, value: f32) -> Tensor {
        let value = Tensor::full(value, &[], self.device()).to_dtype(self.dtype());
        Tensor::where_(&self.gt(threshold), self, &value)
    }

    /// `x` above `alpha`, else 0: [`Tensor::threshold`] with 0.
    pub fn thresholded_relu(&self, alpha: f32) -> Tensor {
        self.threshold(alpha, 0.0)
    }

    /// `softmax(-x)`.
    pub fn softmin(&self, axis: isize) -> Tensor {
        self.neg().softmax(axis)
    }

    /// `e^x / (1 + sum e^x)` along `axis`: a softmax that may give every entry little weight.
    pub fn quiet_softmax(&self, axis: isize) -> Tensor {
        self.as_float(|x| {
            // The largest value is factored out; a row of -inf keeps 0 instead.
            let top = x.detach().max_axis(axis);
            let top = top.masked_fill(&top.eq(f32::NEG_INFINITY), 0.0);
            let e = (x - &top).exp();
            let below = &e.sum_axis(axis) + &top.neg().exp();
            &e / &below
        })
    }
}
