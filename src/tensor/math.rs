//! Elementwise functions, selection by masks and reductions beyond sums and maxima.

use super::*;
use crate::backend::activations::{Slope, Which};
use crate::backend::{Curve, Pair};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

impl Tensor {
    /// `f` of every element of an `F64` tensor on a device that computes in it, for functions that
    /// the standard library has and other devices compose.
    pub(super) fn native<const SECOND: bool>(
        &self,
        f: impl Fn(f64) -> f64 + Sync,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        let buf = wide::map(&self.0.buf, self.len(), f);
        Tensor::rule::<SECOND>(buf, self.0.shape.clone(), DType::F64, &[self], move |x, y, g| {
            vec![Some(grad(&x[0], y, g))]
        })
    }

    /// The sine, in radians.
    pub fn sin(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Sin, |x, _, g| {
            x.times_slope(Curve::SinSlope, [0.0; 3], g).unwrap_or_else(|| g * &x.cos())
        })
    }
    /// The cosine, in radians.
    pub fn cos(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Cos, |x, _, g| {
            x.times_slope(Curve::CosSlope, [0.0; 3], g).unwrap_or_else(|| (g * &x.sin()).neg())
        })
    }
    /// The error function.
    pub fn erf(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Erf, |x, _, g| x.erf_slope(g))
    }
    /// `1 - erf(x)`, precise where it is small.
    pub fn erfc(&self) -> Tensor {
        self.unary_rule::<TWICE>(Unary::Erfc, |x, _, g| x.erf_slope(g).neg())
    }
    fn erf_slope(&self, g: &Tensor) -> Tensor {
        self.times_slope(Curve::ErfSlope, [0.0; 3], g)
            .unwrap_or_else(|| g * &self.square().neg().exp().mul_f64(FRAC_2_SQRT_PI))
    }
    /// Rounds down. The gradient is 0, as in PyTorch. Integers stay as they are.
    pub fn floor(&self) -> Tensor {
        if !self.dtype().is_float() {
            return self.clone();
        }
        self.unary_rule::<TWICE>(Unary::Floor, |_, _, g| g * 0.0)
    }
    /// The smallest integer that is not below `x`. Its gradient is 0.
    pub fn ceil(&self) -> Tensor {
        self.curved(Curve::Ceil, None, &[], |x| x.neg().floor().neg())
    }
    /// Rounds to the nearest integer, halves to even, as `torch.round`.
    pub fn round(&self) -> Tensor {
        if !self.dtype().is_float() {
            return self.clone();
        }
        if self.float_lane() == DType::F64 {
            return self.native::<TWICE>(f64::round_ties_even, |_, _, g| g * 0.0);
        }
        self.curved(Curve::Round, None, &[], |input| {
            let x = input.detach();
            let r = (&x + 0.5).floor();
            // A tie rounded up to an odd number goes back down.
            let tie = (&r - &x).eq(&Tensor::full(0.5, &[], x.device()));
            let odd = (&r - &(&(&r * 0.5).floor() * 2.0)).ne(&Tensor::zeros(&[], x.device()));
            let fix = tie.to_dtype(DType::I32) * odd.to_dtype(DType::I32);
            let y = &r - &fix.to_dtype(r.dtype());
            Tensor::rule::<TWICE>(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[input], |_, _, g| {
                vec![Some(g * 0.0)]
            })
        })
    }
    /// Rounds toward zero.
    pub fn trunc(&self) -> Tensor {
        self.curved(Curve::Trunc, None, &[], |x| {
            let negative = x.lt(&Tensor::zeros(&[], x.device()));
            Tensor::where_(&negative, &x.ceil(), &x.floor())
        })
    }
    /// -1, 0 or 1. Not differentiable.
    pub fn sign(&self) -> Tensor {
        self.detach().curved(Curve::Sign, None, &[], |x| {
            let zero = Tensor::zeros(&[], x.device()).to_dtype(x.result());
            let pos = x.gt(&zero).to_dtype(DType::I32);
            let neg = x.lt(&zero).to_dtype(DType::I32);
            (&pos - &neg).to_dtype(x.result())
        })
    }
    /// `1 / x`.
    pub fn recip(&self) -> Tensor {
        &Tensor::full(1.0, &[], self.device()).to_dtype(self.result()) / self
    }

    // ---- activations ----

    /// `x * sigmoid(x)`, also called swish.
    pub fn silu(&self) -> Tensor {
        self.curved(Curve::Silu, Some(Curve::SiluSlope), &[], |x| x * &x.sigmoid())
    }
    /// GELU with the error function, PyTorch's default (`approximate="none"`).
    /// Written with `erfc`, so that it keeps its digits for negative `x`, where `1 + erf` cancels.
    pub fn gelu_erf(&self) -> Tensor {
        self.curved(Curve::Gelu, Some(Curve::GeluSlope), &[], |x| {
            &(x * 0.5) * &x.mul_f64(-FRAC_1_SQRT_2).erfc()
        })
    }
    /// `ln(1 + e^x)`, without overflowing for large `x`: [`Tensor::softplus_with`] with a
    /// threshold past which the two are the same number.
    pub fn softplus(&self) -> Tensor {
        self.softplus_with(1.0, 709.0)
    }
    /// `x` where it is positive, else `slope * x`.
    pub fn leaky_relu(&self, slope: f32) -> Tensor {
        self.curved(Curve::LeakyRelu, Some(Curve::LeakyReluSlope), &[slope.into()], |x| {
            &x.relu() - &(&x.neg().relu() * slope)
        })
    }
    /// `x` for positive `x`, else `alpha * (e^x - 1)`.
    pub fn elu(&self, alpha: f32) -> Tensor {
        self.curved(Curve::Elu, Some(Curve::EluSlope), &[alpha.into(), 1.0, 1.0], |x| {
            let neg = x.neg().relu().neg();
            &x.relu() + &(&(neg.exp() - 1.0) * alpha)
        })
    }
    /// `clamp(alpha * x + beta, 0, 1)`; PyTorch's `hardsigmoid` has `alpha = 1/6`, `beta = 0.5`.
    pub fn hard_sigmoid(&self, alpha: f32, beta: f32) -> Tensor {
        self.curved(Curve::HardSigmoid, Some(Curve::HardSigmoidSlope), &[alpha.into(), beta.into()], |x| {
            (&(x * alpha) + beta).clamp(0.0, 1.0)
        })
    }
    /// `x * clamp(x / 6 + 0.5, 0, 1)`.
    pub fn hard_swish(&self) -> Tensor {
        self.curved(Curve::HardSwish, Some(Curve::HardSwishSlope), &[], |x| {
            x * &(x.mul_f64(1.0 / 6.0) + 0.5).clamp(0.0, 1.0)
        })
    }
    /// `x * tanh(softplus(x))`.
    pub fn mish(&self) -> Tensor {
        self.curved(Curve::Mish, Some(Curve::MishSlope), &[], |x| x * &x.softplus().tanh())
    }
    // ---- two inputs ----

    /// Elementwise maximum, NaN if either side is. Ties share the gradient evenly, as in PyTorch.
    pub fn maximum(&self, rhs: impl Operand) -> Tensor {
        self.extremum(&rhs.operand(self), Binary::Max)
    }
    /// Elementwise minimum, with the rules of [`Tensor::maximum`].
    pub fn minimum(&self, rhs: impl Operand) -> Tensor {
        self.extremum(&rhs.operand(self), Binary::Min)
    }
    fn extremum(&self, rhs: &Tensor, op: Binary) -> Tensor {
        self.binary_rule::<TWICE>(rhs, op, move |a, b, _, g| {
            let ty = g.dtype();
            let half_ties = &a.mask(Binary::Eq, b).to_dtype(ty) * 0.5;
            let (lt, gt) = (a.mask(Binary::Lt, b).to_dtype(ty), b.mask(Binary::Lt, a).to_dtype(ty));
            let (wins_a, wins_b) = if op == Binary::Max { (gt, lt) } else { (lt, gt) };
            [
                a.0.requires_grad.then(|| g * &(&wins_a + &half_ties)),
                b.0.requires_grad.then(|| g * &(&wins_b + &half_ties)),
            ]
        })
    }
    /// `self^rhs`. A negative base needs a whole exponent, else the result is NaN. Integers are
    /// exact and wrap around; a negative exponent truncates them, and gives 0 for a base of 0.
    pub fn pow(&self, rhs: impl Operand) -> Tensor {
        self.binary_rule::<TWICE>(&rhs.operand(self), Binary::Pow, |a, b, y, g| {
            [
                // `x^0` and `0^y` are constant, where the formulas give 0 * inf.
                a.0.requires_grad.then(|| {
                    if !NO_GRAD.get() {
                        // Masking b == 0 would also kill the mixed derivative 1/a.
                        let base = a.masked_fill(&(&a.eq(0.0) & &b.eq(0.0)), 1.0);
                        return g * &(b * &base.pow(&(b - 1.0)));
                    }
                    g * &(b * &a.pow(&(b - 1.0))).keep(&b.ne(0.0))
                }),
                b.0.requires_grad.then(|| g * &(y * &a.ln()).keep(&!(&a.eq(0.0) & &b.ge(0.0)))),
            ]
        })
    }
    /// `self` where `mask` is not 0, else 0, even where `self` is infinite or NaN. One pass, where
    /// [`Tensor::where_`] takes several.
    pub fn keep(&self, mask: &Tensor) -> Tensor {
        let mask = mask.detach();
        self.binary_rule::<TWICE>(&mask, Binary::Keep, |_, m, _, g| [Some(g.keep(m)), None])
    }
    /// `a` where `cond` holds, else `b`, as `torch.where`. Infinities and NaN on the side not taken
    /// do not leak into the result or the gradients.
    pub fn where_(cond: &Tensor, a: &Tensor, b: &Tensor) -> Tensor {
        let dtype = a.promote(b);
        let lane = a.device().lane(dtype);
        let (a, b) = (a.to_dtype(lane), b.to_dtype(lane));
        if let Some(y) = Tensor::direct_where(cond, &a, &b) {
            return y.to_dtype(dtype);
        }
        let cond = cond.detach().to_dtype(DType::Bool);
        if let Some(y) = Tensor::choose(&cond, &a, &b) {
            return y.to_dtype(dtype);
        }
        // In the type of the values, so that each of the two uses does not convert it again.
        let yes = cond.to_dtype(lane);
        let no = yes.eq(&Tensor::zeros(&[], cond.device()));
        let (a, b) = (a.keep(&yes), b.keep(&no));
        if !dtype.is_float() {
            return &a + &b;
        }
        // One of the two words is 0, so joining their bits takes the other as it is. A sum would
        // turn -0 into 0.
        let bits = if lane == DType::F64 { DType::I64 } else { DType::I32 };
        let words = |t: &Tensor| t.reinterpret(bits);
        let y = words(&a).binary(&words(&b), Binary::Or, |_, _, _, _| [None, None]);
        let y = Tensor::rule::<TWICE>(y.0.buf.clone(), y.shape().to_vec(), lane, &[&a, &b], |x, _, g| {
            x.iter().map(|x| Some(g.sum_to(x.shape()))).collect()
        });
        y.to_dtype(dtype)
    }
    /// [`Tensor::where_`] in one pass for an `F32` result and a `Bool` mask of its shape, with `a`
    /// of that shape or a number. The chosen words are copied, so -0 and NaN payloads stay.
    fn direct_where(cond: &Tensor, a: &Tensor, b: &Tensor) -> Option<Tensor> {
        let number = a.rank() == 0;
        let fits = cond.shape() == b.shape() && (number || a.shape() == b.shape());
        let types = b.dtype() == DType::F32 && a.dtype() == DType::F32 && cond.dtype() == DType::Bool;
        if !fits || !types || b.is_empty() || u32::try_from(b.len()).is_err() {
            return None;
        }
        a.same_device(b);
        a.same_device(cond);
        let kernel = crate::backend::movement::choose();
        let bufs = [&a.0.buf, &b.0.buf, &cond.0.buf];
        let buf = a.device().0.custom(kernel, &bufs, &[u32::from(number)], b.len())?;
        let mask = cond.detach();
        let y = Tensor::rule::<TWICE>(buf, b.shape().to_vec(), DType::F32, &[a, b], move |x, _, g| {
            let zero = Tensor::zeros(&[], g.device());
            let taken = g.keep(&mask).sum_to(x[0].shape());
            vec![Some(taken), Some(g.masked_fill(&mask, &zero))]
        });
        Some(y)
    }
    /// A number, not a larger tensor, in the type arithmetic on this tensor returns.
    fn number(&self, value: impl Operand) -> Tensor {
        let value = value.operand(self).detach();
        assert_eq!(value.rank(), 0, "expected a number, got a tensor of shape {:?}", value.shape());
        value.to_dtype(self.result())
    }
    /// `value` where `mask` holds.
    pub fn masked_fill(&self, mask: &Tensor, value: impl Operand) -> Tensor {
        Tensor::where_(mask, &self.number(value), self)
    }
    /// Limits every value to `[lo, hi]`. As in PyTorch, values on a bound get no gradient.
    pub fn clamp(&self, lo: impl Operand, hi: impl Operand) -> Tensor {
        if let (Some(lo), Some(hi)) = (lo.constant(), hi.constant())
            && self.dtype().is_float()
            && !lo.is_nan()
            && !hi.is_nan()
        {
            return self.curved(Curve::Clamp, Some(Curve::ClampSlope), &[lo, hi], |x| {
                x.clamp_to(x.number(lo), x.number(hi))
            });
        }
        self.clamp_to(self.number(lo), self.number(hi))
    }
    fn clamp_to(&self, lo: Tensor, hi: Tensor) -> Tensor {
        let (lane, ty) = (self.float_lane(), self.dtype());
        // Comparisons and choices of numbers of 16 bits are exact, so they are not widened.
        let halves = matches!(ty, DType::F16 | DType::BF16) && lo.dtype() == ty && hi.dtype() == ty;
        if ty.is_float() && ty != lane && !halves {
            return self.as_float(|x| x.clamp_to(lo.to_dtype(lane), hi.to_dtype(lane)));
        }
        let y = no_grad(|| {
            let one = Tensor::activation(Which::Clamp, &[self, &lo, &hi], &[], self.shape());
            one.unwrap_or_else(|| self.maximum(&lo).minimum(&hi))
        });
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[self], move |x, _, g| {
            if NO_GRAD.get() && let Some(slope) = Tensor::activation(Which::ClampSlope, &[g, &x[0], &lo, &hi], &[], g.shape()) {
                return vec![Some(slope)];
            }
            let inside = &x[0].mask(Binary::Lt, &hi).to_dtype(DType::I32)
                * &lo.mask(Binary::Lt, &x[0]).to_dtype(DType::I32);
            vec![Some(g * &inside.to_dtype(g.dtype()))]
        })
    }

    // ---- reductions ----

    /// Minimum over one axis, kept with size 1. Ties share the gradient evenly.
    pub fn min_axis(&self, axis: isize) -> Tensor {
        self.extreme_axis(axis, Reduce::Min)
    }
    fn extreme_axis(&self, axis: isize, op: Reduce) -> Tensor {
        if op == Reduce::Max {
            return self.max_axis(axis);
        }
        if !self.is_wide() {
            let fast = self.narrow_extreme(Statistic::Min, self.axis(axis));
            return fast.unwrap_or_else(|| self.as_words(|x| x.extreme_axis(axis, op)));
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        assert!(n > 0, "minimum over an empty axis");
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        let buf = self.reduce_with(op, outer, n, inner);
        Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], move |x, y, g| {
            let mask = x[0].mask(Binary::Eq, y);
            vec![Some(&mask * &(g / &mask.sum_axis(d as isize)))]
        })
    }
    /// Product over one axis, kept with size 1.
    pub fn prod_axis(&self, axis: isize) -> Tensor {
        if !self.is_wide() {
            let y = self.to_dtype(self.lane()).prod_axis(axis);
            return y.to_dtype(self.result());
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        if n == 0 {
            return Tensor::full(1.0, &shape, self.device()).to_dtype(self.dtype());
        }
        let buf = self.reduce_with(Reduce::Prod, outer, n, inner);
        Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], move |x, _, g| {
            if !NO_GRAD.get() {
                // A product with two zeros has nonzero mixed derivatives. Never
                // replace zeros or divide by the input in the recorded formula.
                let before = x[0].cumprod(axis, true, false);
                let after = x[0].cumprod(axis, true, true);
                return vec![Some(g * &(&before * &after))];
            }
            // The product of the others: dividing works if zeros are left out of it. With one zero
            // only that element has a gradient, and with more none has.
            let zero = x[0].eq(0.0);
            let zeros = zero.to_dtype(DType::I32).sum_axis(axis);
            let x = x[0].masked_fill(&zero, 1.0);
            let counts = &zeros.eq(0) | &(&zeros.eq(1) & &zero);
            vec![Some((&(g * &x.prod_axis(axis)) / &x).keep(&counts))]
        })
    }
    /// Sum over several axes, each kept with size 1.
    pub fn sum_axes(&self, axes: &[isize]) -> Tensor {
        // Neighbouring axes are one line, added up in one pass and rounded once.
        if let Some((x, d)) = self.joined_axes(axes) {
            return x.sum_axis(d as isize).reshape(&self.reduced(axes));
        }
        axes.iter().fold(self.clone(), |t, &a| t.sum_axis(a))
    }
    /// Mean over several axes, each kept with size 1.
    pub fn mean_axes(&self, axes: &[isize]) -> Tensor {
        if let Some((x, d)) = self.joined_axes(axes) {
            return x.mean_axis(d as isize).reshape(&self.reduced(axes));
        }
        self.as_float(|x| {
            let count: usize = axes.iter().map(|&a| x.shape()[x.axis(a)]).product();
            x.sum_axes(axes).mul_f64(1.0 / count as f64)
        })
    }
    /// Biased variance (divided by the count) over several axes, kept with size 1.
    pub fn var_axes(&self, axes: &[isize]) -> Tensor {
        if let Some((x, d)) = self.joined_axes(axes)
            && let Some(y) = x.variance(d, x.shape()[d] as f64)
        {
            return y.reshape(&self.reduced(axes));
        }
        self.as_float(|x| (x - &x.mean_axes(axes)).square().mean_axes(axes))
    }
    /// `ln(sum(exp(x)))` over one axis, kept with size 1, without overflowing. The maxima stay out
    /// of the sum, `m + ln_1p(rest + maxima - 1)`, so that a sum of 1 plus tiny terms keeps them.
    pub fn logsumexp_axis(&self, axis: isize) -> Tensor {
        if let Some(y) = self.log_sum_exp(self.axis(axis)) {
            return y;
        }
        self.as_float(|x| {
            let m = x.maximum_along::<true, false>(axis);
            // An axis of infinities would give NaN; their shift is 0 instead.
            let finite = m.detach().abs().lt(&Tensor::full(f32::INFINITY, &[], x.device()));
            let m = m.keep(&finite);
            let top = x.detach().mask(Binary::Eq, &m.detach()).to_dtype(DType::I32);
            let below = top.eq(&Tensor::zeros(&[], x.device()));
            let rest = (x - &m).exp().keep(&below).sum_axis(axis);
            let ties = top.sum_axis(axis).to_dtype(x.dtype());
            // The gradient of `m` gives the maxima their share: 1 - rest / sum.
            &m + &(&rest + &(ties - 1.0)).log1p()
        })
    }
    /// `ln(1 + x)`, precise for small `x`.
    pub fn log1p(&self) -> Tensor {
        let slope = |x: &Tensor, g: &Tensor| {
            x.times_slope(Curve::Log1pSlope, [0.0; 3], g).unwrap_or_else(|| g / &(x + 1.0))
        };
        if self.float_lane() == DType::F64 {
            return self.native::<TWICE>(f64::ln_1p, move |x, _, g| slope(x, g));
        }
        if !self.dtype().is_float() {
            return self.to_float().log1p();
        }
        self.curved(Curve::Log1p, Some(Curve::Log1pSlope), &[], |input| {
            let y = no_grad(|| {
                let x = input;
                // Near 0, as `2 atanh(s)`. WGSL bounds the error of `log` near 1 by an absolute
                // 2^-21, so no formula with `ln(1 + x)` is precise there.
                let s = x / &(x + 2.0);
                let z = s.square();
                let mut p = &z * (1.0 / 7.0) + 1.0 / 5.0;
                for c in [1.0 / 3.0, 1.0] {
                    p = &p * &z + c;
                }
                Tensor::where_(&x.abs().lt(0.25), &(&(&s * 2.0) * &p), &(x + 1.0).ln())
            });
            Tensor::rule::<TWICE>(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[input], move |x, _, g| {
                vec![Some(slope(&x[0], g))]
            })
        })
    }
    /// `e^x - 1`, precise for small `x`.
    pub fn expm1(&self) -> Tensor {
        if self.float_lane() == DType::F64 {
            return self.native::<TWICE>(f64::exp_m1, |x, y, g| {
                x.times_slope(Curve::Expm1Slope, [0.0; 3], g).unwrap_or_else(|| g * &(y + 1.0))
            });
        }
        if !self.dtype().is_float() {
            return self.to_float().expm1();
        }
        self.curved(Curve::Expm1, Some(Curve::Expm1Slope), &[], |x| {
            let y = no_grad(|| &(x * 0.5).tanh() * &(x.exp() + 1.0));
            Tensor::rule::<TWICE>(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[x], |_, y, g| {
                vec![Some(g * &(y + 1.0))]
            })
        })
    }
    /// Index of the first maximum along `axis`, as `I32` of the same rank with size 1 there.
    pub fn argmax_axis(&self, axis: isize) -> Tensor {
        self.arg_extreme(axis, false)
    }
    /// Index of the first minimum along `axis`: see [`Tensor::argmax_axis`].
    pub fn argmin_axis(&self, axis: isize) -> Tensor {
        self.arg_extreme(axis, true)
    }
    fn arg_extreme(&self, axis: isize, min: bool) -> Tensor {
        let op = if min { Statistic::ArgMin } else { Statistic::ArgMax };
        if let Some(y) = self.aggregated(op, self.axis(axis), 1.0) {
            return y;
        }
        let x = self.detach().to_dtype(self.lane());
        let d = x.axis(axis);
        let (outer, n, inner) = x.split_at_axis(d);
        // One pass where the backend has it. An empty axis goes on to the panic below.
        if outer * n * inner > 0 {
            crate::profile::work(0, 4 * x.len());
            let backend = &x.device().0;
            if let Some(buf) = backend.arg_extreme(x.dtype(), &x.0.buf, outer, n, inner, min) {
                let mut shape = x.shape().to_vec();
                shape[d] = 1;
                return Tensor::typed_leaf(x.device(), buf, shape, DType::I32, false);
            }
        }
        let best = if min { x.min_axis(axis) } else { x.max_axis(axis) };
        let mut hit = x.mask(Binary::Eq, &best);
        if x.dtype().is_float() {
            // NaN is never equal to itself: a NaN maximum takes the first NaN, as PyTorch does.
            hit = &hit + &x.is_nan().to_dtype(x.dtype());
        }
        let mut shape = vec![1; x.rank()];
        shape[d] = n;
        // The smallest index that hits: n - max(n - i). In the type of `x`, which saves passes over
        // it, if that holds the numbers.
        let ty = if n < 1 << 24 { x.dtype() } else { DType::I32 };
        let left = Tensor::from_i32((0..n as i32).map(|i| n as i32 - i).collect(), &shape, x.device());
        let score = left.to_dtype(ty).keep(&hit).max_axis(axis).to_dtype(DType::I32);
        &(&score * -1.0) + n as f32
    }
    /// Running sum along `axis`. `exclusive` leaves each element out of its own sum; `reverse`
    /// sums from the end.
    pub fn cumsum(&self, axis: isize, exclusive: bool, reverse: bool) -> Tensor {
        self.scan(Accumulate::Sum, axis, exclusive, reverse, 0.0, |a, b| a + b)
    }
    /// Running product along `axis`, as [`Tensor::cumsum`]. The gradient is exact where the input
    /// has zeros: it never divides.
    pub fn cumprod(&self, axis: isize, exclusive: bool, reverse: bool) -> Tensor {
        self.scan(Accumulate::Prod, axis, exclusive, reverse, 1.0, |a, b| a * b)
    }
    /// `ln(cumsum(exp(x)))` along `axis` without overflowing, as `torch.logcumsumexp` and ONNX
    /// `LogCumSumExp`. An exclusive scan starts at `-inf`.
    pub fn logcumsumexp(&self, axis: isize, exclusive: bool, reverse: bool) -> Tensor {
        self.as_float(|x| x.scan(Accumulate::LogSumExp, axis, exclusive, reverse, f32::NEG_INFINITY, Tensor::logaddexp))
    }
    /// `y`, the `logaddexp` of `a` and `b` in one pass, with its gradients. Those that are summed over the axes
    /// of a broadcast are summed in `F32` from `F16` and `BF16`, as their conversions would.
    fn logaddexp_of(y: Tensor, ab: [&Tensor; 2]) -> Tensor {
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), y.dtype(), &ab, |x, _, g| {
            let part = |a: &Tensor, b: &Tensor| {
                a.0.requires_grad.then(|| {
                    if !NO_GRAD.get() {
                        // exp(a - y) loses the share when y rounds to a. Shift
                        // both terms by the same constant before normalizing.
                        let shift = a.detach().maximum(&b.detach());
                        let u = (a - &shift).exp();
                        let v = (b - &shift).exp();
                        return (g * &(&u / &(&u + &v))).sum_to(a.shape());
                    }
                    let ty = g.dtype();
                    let wide = matches!(ty, DType::F16 | DType::BF16) && a.shape() != g.shape();
                    let [g, a, b] = [g, a, b].map(|t| if wide { t.detach().to_dtype(DType::F32) } else { t.clone() });
                    let each = g.times_three(Slope::LogAddExp, &a, &b);
                    let sum = each.unwrap_or_else(|| &g * &(&a - &b).sigmoid()).sum_to(a.shape());
                    if wide { sum.to_dtype(ty) } else { sum }
                })
            };
            vec![part(&x[0], &x[1]), part(&x[1], &x[0])]
        })
    }
    /// `ln(e^self + e^rhs)` without overflowing, as `torch.logaddexp`.
    pub fn logaddexp(&self, rhs: &Tensor) -> Tensor {
        let halves = matches!(self.dtype(), DType::F16 | DType::BF16) && rhs.dtype() == self.dtype();
        if let Some(y) = halves.then(|| self.paired(Pair::LogAddExp, rhs)).flatten() {
            return Tensor::logaddexp_of(y, [self, rhs]);
        }
        if let Some((a, b, dtype)) = self.float_pair(rhs) {
            return a.logaddexp(&b).to_dtype(dtype);
        }
        self.as_float(|a| {
            let b = rhs;
            if let Some(y) = a.paired(Pair::LogAddExp, b) {
                return Tensor::logaddexp_of(y, [a, b]);
            }
            // The larger one is factored out; infinities and NaN shift by 0 instead.
            let m = a.detach().maximum(&b.detach());
            let finite = m.abs().lt(&Tensor::full(f32::INFINITY, &[], a.device()));
            let m = m.keep(&finite);
            &m + &(&(a - &m).exp() + &(b - &m).exp()).ln()
        })
    }
    /// One LSTM step in one pass of the backend, `(h, c)` from the gates and the cell state, when
    /// no gradient is wanted: [`crate::nn::lstm`] composes it otherwise.
    pub(crate) fn lstm_cell(gates: &Tensor, c: &Tensor, peephole: Option<&Tensor>) -> Option<(Tensor, Tensor)> {
        let inputs = [Some(gates), Some(c), peephole];
        let inputs = inputs.iter().flatten();
        let tracked = !NO_GRAD.get() && inputs.clone().any(|t| t.0.requires_grad);
        if tracked || inputs.clone().any(|t| t.dtype() != DType::F32) {
            return None;
        }
        let (batch, hidden) = (c.shape()[0], c.shape()[1]);
        let buf = gates.device().0.lstm_cell(&gates.0.buf, &c.0.buf, peephole.map(|p| &p.0.buf), batch, hidden)?;
        let both = Tensor::leaf(gates.device(), buf, vec![batch, 2 * hidden], false);
        Some((both.narrow(1, 0, hidden), both.narrow(1, hidden, hidden)))
    }
    /// A scan in one operation of the backend, or else with `op`, an associative operation whose
    /// identity is `identity`, in `log2(n)` doubling steps: after step `s` each element holds the
    /// `2^s` up to it.
    fn scan(
        &self,
        kind: Accumulate,
        axis: isize,
        exclusive: bool,
        reverse: bool,
        identity: f32,
        op: impl Fn(&Tensor, &Tensor) -> Tensor,
    ) -> Tensor {
        if let Some(y) = self.scan_with(kind, self.axis(axis), exclusive, reverse) {
            return y;
        }
        let d = self.axis(axis);
        let mut x = if reverse { self.flip(&[d as isize]) } else { self.clone() };
        let n = x.shape()[d];
        let shift = |t: &Tensor, by: usize| {
            let mut pads = vec![(0, 0); t.rank()];
            pads[d] = (by, 0);
            t.narrow(d as isize, 0, n - by).pad_value(&pads, identity)
        };
        if exclusive && n > 0 {
            x = shift(&x, 1);
        }
        let mut step = 1;
        while step < n {
            x = op(&x, &shift(&x, step));
            step *= 2;
        }
        if reverse { x.flip(&[d as isize]) } else { x }
    }

    /// `None` where the backend has no scan, and for a gradient other than the one of the sum, which
    /// comes from the composition.
    fn scan_with(&self, op: Accumulate, d: usize, exclusive: bool, reverse: bool) -> Option<Tensor> {
        let tracked = self.0.requires_grad && !NO_GRAD.get();
        if self.is_empty() || tracked && op != Accumulate::Sum {
            return None;
        }
        // The type of `self + self`, which is what the composition gives.
        let dtype = self.promote(self);
        let x = self.detach().to_dtype(self.device().lane(dtype));
        let (outer, n, inner) = self.split_at_axis(d);
        let s = Scan { ty: x.dtype(), op, outer, n, inner, exclusive, reverse };
        profile::work(x.len(), 4 * x.len());
        let buf = self.device().0.scan(&x.0.buf, &s)?;
        let y = Tensor::typed_leaf(self.device(), buf, self.shape().to_vec(), x.dtype(), false).to_dtype(dtype);
        if !tracked {
            return Some(y);
        }
        let grad = move |x: &[Tensor], _: &Tensor, g: &Tensor| {
            // Every element is in the sums from its own on.
            vec![Some(g.cumsum(d as isize, exclusive, !reverse).to_dtype(x[0].dtype()))]
        };
        Some(Tensor::rule::<TWICE>(y.0.buf.clone(), y.shape().to_vec(), dtype, &[self], grad))
    }
}
