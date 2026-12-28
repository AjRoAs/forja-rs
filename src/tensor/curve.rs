//! Functions that a backend computes in one pass, with their gradients: [`Curve`] and [`Pair`].

use super::*;
use crate::backend::activations::{Slope, Which};
use crate::backend::cpu::wide_curve;
use crate::backend::{Bent, Curve, Pair, Small};

/// The constants of a curve and 0 for those it does not take.
fn all_of(k: &[f64]) -> [f64; 3] {
    let mut all = [0.0; 3];
    all[..k.len()].copy_from_slice(k);
    all
}
fn bent(curve: Curve, k: [f64; 3]) -> Bent {
    Bent { curve, k: k.map(|k| k as f32) }
}

// The one-pass slope returns a leaf. When recording, use the same tensor formulas
// as the fallbacks in trig.rs and math.rs, including the output and its gradient.
struct CurveBackward {
    curve: Curve,
    slope: Option<Curve>,
    k: [f64; 3],
}

type Formula = fn(&Tensor, &Tensor, &Tensor, [f64; 3]) -> Tensor;

impl CurveBackward {
    fn formula(&self) -> Result<Formula> {
        use Curve::*;
        Ok(match self.curve {
            Round | Ceil | Trunc => |_, _, g, _| g * 0.0,
            Log1p => |x, _, g, _| g / &(x + 1.0),
            Expm1 => |x, _, g, _| g * &x.exp(),
            Tan => |_, y, g, _| g * &(y.square() + 1.0),
            Asin => |x, _, g, _| g / &x.other_leg(),
            Acos => |x, _, g, _| (g / &x.other_leg()).neg(),
            Atan => |x, _, g, _| g / &(x.square() + 1.0),
            Sinh => |x, _, g, _| g * &x.cosh(),
            Cosh => |x, _, g, _| g * &x.sinh(),
            Asinh => |x, _, g, _| g / &x.hypot(1.0),
            Acosh => |x, _, g, _| &(g / &(x - 1.0).sqrt()) / &(x + 1.0).sqrt(),
            Atanh => |x, _, g, _| g / &(&(x + 1.0) * &(x.neg() + 1.0)),
            Softplus => |x, _, g, _| g * &x.sigmoid(),
            SoftplusWith => |x, _, g, [beta, threshold, _]| {
                let z = x.mul_f64(beta);
                Tensor::where_(&z.gt(threshold), g, &(g * &z.sigmoid()))
            },
            LogSigmoid => |x, _, g, _| g * &x.neg().sigmoid(),
            Tanhshrink => |x, _, g, _| g * &x.tanh().square(),
            Softsign => |x, _, g, _| g / &(x.abs() + 1.0).square(),
            LeakyRelu => |x, _, g, [a, ..]| Tensor::where_(&x.gt(0.), g, &g.mul_f64(a)),
            Threshold => |x, _, g, [a, ..]| g.keep(&x.gt(a)),
            Shrink => |x, _, g, [a, ..]| g.keep(&x.abs().gt(a)),
            Clamp => |x, _, g, [a, b, _]| g.keep(&(&x.gt(a) & &x.lt(b))),
            Elu => |x, _, g, [a, b, c]| {
                let positive = x.gt(0.);
                let tail = x.masked_fill(&positive, 0.).mul_f64(c).exp();
                Tensor::where_(&positive, &g.mul_f64(b), &(g * &tail.mul_f64(a * c)))
            },
            HardSigmoid => |x, _, g, [a, b, _]| {
                let t = x.mul_f64(a) + b as f32;
                g.mul_f64(a).keep(&(&t.gt(0.) & &t.lt(1.)))
            },
            HardSwish => |x, _, g, _| {
                let mid = g * &(x.mul_f64(1. / 3.) + 0.5);
                Tensor::where_(&x.ge(3.), g, &mid.keep(&x.gt(-3.)))
            },
            Silu => |x, _, g, _| {
                let s = x.sigmoid();
                &(g * &s) * &(&(x * &(s.neg() + 1.)) + 1.)
            },
            Mish => |x, _, g, _| {
                let t = x.softplus().tanh();
                g * &(&t + &(&(x * &x.sigmoid()) * &(t.square().neg() + 1.)))
            },
            Gelu => |x, _, g, _| {
                use core::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};
                let cdf = x.mul_f64(-FRAC_1_SQRT_2).erfc() * 0.5;
                let pdf = (x.square() * -0.5).exp().mul_f64(0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2);
                g * &(&cdf + &(x * &pdf))
            },
            other => return Err(unsupported(&format!("{other:?}"))),
        })
    }
}

impl BackwardFn for CurveBackward {
    fn check_graph(&self) -> Result<()> {
        self.formula().map(|_| ())
    }

    fn apply(&self, x: &[Tensor], y: &Tensor, g: &Tensor) -> Vec<Option<Tensor>> {
        let dx = if NO_GRAD.get() {
            match self.slope {
                Some(s) => x[0].times_slope(s, self.k, g).expect("a device with a curve has its slope"),
                None => g * 0.0,
            }
        } else {
            let formula = self.formula().expect("checked before backward");
            rounded_once(&x[0], y, g, |x, y, g| formula(x, y, g, self.k))
        };
        vec![Some(dx)]
    }
}

impl Tensor {
    /// `curve` with the constants `k` in one pass, or what `compose` makes of basic operations where
    /// the device has no kernel for it and for integers. The gradient is `slope` times that of the
    /// result, 0 without one.
    pub(super) fn curved(
        &self,
        curve: Curve,
        slope: Option<Curve>,
        k: &[f64],
        compose: impl FnOnce(&Tensor) -> Tensor,
    ) -> Tensor {
        if !self.dtype().is_float() {
            return compose(self);
        }
        let all = all_of(k);
        if let Some(y) = self.detach().in_halves(Small::Curve(bent(curve, all)), None) {
            return Tensor::op_on(self.device(), y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[self],
                CurveBackward { curve, slope, k: all });
        }
        self.as_float(|x| x.one_pass(curve, slope, k).unwrap_or_else(|| compose(x)))
    }

    /// `None` for types that operations do not compute in, too.
    pub(super) fn one_pass(&self, curve: Curve, slope: Option<Curve>, k: &[f64]) -> Option<Tensor> {
        let all = all_of(k);
        let buf = self.curve_buf(curve, all, None)?;
        Some(Tensor::op_on(
            self.device(),
            buf,
            self.0.shape.clone(),
            self.dtype(),
            &[self],
            CurveBackward { curve, slope, k: all },
        ))
    }

    fn curve_buf(&self, curve: Curve, k: [f64; 3], g: Option<&Tensor>) -> Option<Buf> {
        let (ty, n) = (self.dtype(), self.len());
        if g.is_some_and(|g| g.dtype() != ty) || n == 0 {
            return None;
        }
        let of = g.map(|g| &g.0.buf);
        let buf = match ty {
            DType::F32 => (self.device().0).curve(bent(curve, k), &self.0.buf, of, n),
            DType::F64 if self.computes_64() => wide_curve::curve(curve, k, &self.0.buf, of, n),
            _ => None,
        }?;
        profile::work(0, ty.words(n) * 4 * (2 + usize::from(g.is_some())));
        Some(buf)
    }

    /// `g` times `slope` of `self`, without gradients. `None` where `one_pass` is.
    pub(super) fn times_slope(&self, slope: Curve, k: [f64; 3], g: &Tensor) -> Option<Tensor> {
        if !NO_GRAD.get() {
            return None;
        }
        let ty = self.dtype();
        if matches!(ty, DType::F16 | DType::BF16) && g.dtype() == ty {
            let (x, g) = (self.detach(), g.detach());
            return x.in_halves(Small::Curve(bent(slope, k)), Some(&g)).or_else(|| {
                let y = x.to_dtype(DType::F32).times_slope(slope, k, &g.to_dtype(DType::F32))?;
                Some(y.to_dtype(ty))
            });
        }
        let buf = self.curve_buf(slope, k, Some(g))?;
        Some(Tensor::typed_leaf(self.device(), buf, self.0.shape.clone(), ty, false))
    }

    /// `f` of two tensors that broadcast, in one pass and without gradients. `None` where the device
    /// has no kernel for it, and for types that operations do not compute in.
    pub(super) fn paired(&self, f: Pair, rhs: &Tensor) -> Option<Tensor> {
        self.same_device(rhs);
        let shape = broadcast_shape(self.shape(), rhs.shape());
        if self.dtype() != rhs.dtype() || numel(&shape) == 0 {
            return None;
        }
        let strides = [self, rhs].map(|t| broadcast_strides(t.shape(), &shape));
        if self.computes_64() && self.dtype() == DType::F64 {
            let [sa, sb] = &strides;
            let buf = wide_curve::pair(f, [&self.0.buf, &rhs.0.buf], &shape, sa, sb)?;
            profile::work(0, 24 * numel(&shape));
            return Some(Tensor::typed_leaf(self.device(), buf, shape, DType::F64, false));
        }
        if matches!(self.dtype(), DType::F16 | DType::BF16) {
            let f = match f {
                Pair::Prelu => Slope::Prelu,
                Pair::LogAddExp => Slope::LogAddExp,
                _ => return None,
            };
            return self.two_halves(f, rhs);
        }
        if self.dtype() != DType::F32 {
            return None;
        }
        self.paired_at(f, rhs, [0, 0], shape, strides)
    }

    fn paired_at(
        &self,
        f: Pair,
        rhs: &Tensor,
        at: [usize; 2],
        shape: Vec<usize>,
        [sa, sb]: [Vec<usize>; 2],
    ) -> Option<Tensor> {
        let buf = self
            .device()
            .0
            .pair(f, [&self.0.buf, &rhs.0.buf], at, &shape, &sa, &sb)?;
        profile::work(0, 12 * numel(&shape));
        Some(Tensor::leaf(self.device(), buf, shape, false))
    }

    /// `self + rhs * s`, as a residual connection has it. The CPU does it in one pass; GPUs join the
    /// two operations by themselves.
    pub fn add_scaled(&self, rhs: &Tensor, s: f32) -> Tensor {
        self.same_device(rhs);
        let plain =
            self.dtype() == DType::F32 && rhs.dtype() == DType::F32 && self.shape() == rhs.shape();
        let host = |t: &Tensor| self.device().0.host(&t.0.buf).is_some();
        if !plain || self.is_empty() || !host(self) || !host(rhs) {
            return self + &(rhs * s);
        }
        let n = self.len();
        let [a, b] = [self, rhs].map(|t| &crate::backend::cpu::data(&t.0.buf)[..n]);
        let buf = crate::backend::cpu::curve::add_scaled(a, b, s);
        profile::work(2 * n, 12 * n);
        Tensor::second(buf, self.0.shape.clone(), &[self, rhs], move |_, _, g| {
            vec![Some(g.clone()), Some(g * s)]
        })
    }

    /// Gated linear unit: the first half of `axis` times the sigmoid of the second.
    pub fn glu(&self, axis: isize) -> Tensor {
        let d = self.axis(axis);
        let half = self.shape()[d] / 2;
        let mut shape = self.0.shape.clone();
        shape[d] = half;
        let compose = |x: &Tensor| {
            &x.narrow(d as isize, 0, half) * &x.narrow(d as isize, half, half).sigmoid()
        };
        let ty = self.dtype();
        if numel(&shape) == 0 || !(matches!(ty, DType::F32 | DType::F16 | DType::BF16) || self.computes_64()) {
            return compose(self);
        }
        let st = strides(self.shape());
        let at = [0, half * st[d]];
        let sizes = [half, self.shape()[d], self.split_at_axis(d).2].map(|v| v as u32);
        let one = if ty == DType::F32 {
            self.paired_at(Pair::Gate, self, at, shape, [st.clone(), st])
        } else {
            Tensor::activation(Which::Glu, &[&self.detach()], &sizes, &shape)
        };
        let Some(y) = one else {
            return compose(self);
        };
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), ty, &[self], move |x, _, g| {
            let x = &x[0];
            let one = if NO_GRAD.get() {
                Tensor::activation(Which::GluSlope, &[g, x], &sizes, x.shape())
            } else { None };
            vec![Some(one.unwrap_or_else(|| rounded_once(x, x, g, |x, _, g| {
                let [a, b] = [0, half].map(|at| x.narrow(d as isize, at, half));
                let part = b.sigmoid();
                let gates = &(g * &a) * &(&part - &part.square());
                let rest = x.shape()[d] - 2 * half;
                let mut pads = vec![(0, 0); x.rank()];
                pads[d].1 = rest;
                Tensor::cat(&[&(g * &part), &gates], d as isize).pad_value(&pads, 0.0)
            })))]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::View;

    /// Reading a few elements of a small type takes their words, not a conversion of the whole there
    /// and back. With a gradient it converts, because that of a part has another shape.
    #[test]
    fn a_few_small_elements_need_only_their_words() {
        let few = View { offset: 5, sizes: vec![1], strides: vec![1] };
        for dtype in [DType::F16, DType::BF16, DType::Bool, DType::I8] {
            let x = Tensor::ones(&[1000], &Device::cpu()).to_dtype(dtype);
            let (part, first) = x.words_around(&few).unwrap_or_else(|| panic!("{dtype:?}"));
            assert!(part.len() <= 4 && first <= 5 && 5 < first + part.len(), "{dtype:?}");
        }
        let x = Tensor::ones(&[1000], &Device::cpu()).to_dtype(DType::F16).requires_grad();
        assert!(x.words_around(&few).is_none());
        assert!(crate::no_grad(|| x.words_around(&few).is_some()));
    }
}
