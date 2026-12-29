//! Trigonometric and hyperbolic functions with their inverses, and remainders.
//!
//! All but `atan2` and `fmod` are composed, each in the form that keeps its digits near 0 and does
//! not overflow early. Gradients use the closed formulas, as PyTorch does.

use super::*;
use crate::backend::{Curve, Pair};
use std::f32::consts::LN_2;

impl Tensor {
    /// `curve` in one pass where the device has it. Else `f`, computed in `F32` without a graph, or `native` where the tensor computes in `F64`, with
    /// the gradient that `grad` gives from the input, the output and the gradient of the output.
    fn closed<const SECOND: bool>(
        &self,
        curve: [Curve; 2],
        native: fn(f64) -> f64,
        f: impl FnOnce(&Tensor) -> Tensor,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        if self.float_lane() == DType::F64 {
            return self.native::<SECOND>(native, move |x, y, g| {
                x.times_slope(curve[1], [0.0; 3], g).unwrap_or_else(|| grad(x, y, g))
            });
        }
        if !self.dtype().is_float() {
            return self.to_float().closed::<SECOND>(curve, native, f, grad);
        }
        self.curved(curve[0], Some(curve[1]), &[], |x| {
            let y = no_grad(|| f(x));
            Tensor::rule::<SECOND>(y.0.buf.clone(), y.0.shape.clone(), DType::F32, &[x], move |x, y, g| {
                vec![Some(grad(&x[0], y, g))]
            })
        })
    }
    /// The same for two inputs that broadcast.
    fn closed2<const SECOND: bool>(
        &self,
        rhs: &Tensor,
        pair: Pair,
        f: impl FnOnce(&Tensor, &Tensor) -> Tensor,
        grad: impl Fn(&Tensor, &Tensor, &Tensor, &Tensor) -> [Tensor; 2] + Send + Sync + 'static,
    ) -> Tensor {
        let (dtype, lane) = (self.promote(rhs), self.float_lane_with(rhs));
        let (a, b) = (self.to_dtype(lane), rhs.to_dtype(lane));
        let y = no_grad(|| a.paired(pair, &b).unwrap_or_else(|| f(&a, &b)));
        let y = Tensor::rule::<SECOND>(
            y.0.buf.clone(),
            y.0.shape.clone(),
            lane,
            &[&a, &b],
            move |x, y, g| {
                let grads = grad(&x[0], &x[1], y, g);
                grads
                    .into_iter()
                    .zip(x)
                    .map(|(g, x)| Some(g.sum_to(x.shape())))
                    .collect()
            },
        );
        if dtype.is_float() {
            y.to_dtype(dtype)
        } else {
            y
        }
    }

    /// The tangent, in radians.
    pub fn tan(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Tan, Curve::TanSlope],
            f64::tan,
            |x| &x.sin() / &x.cos(),
            |_, y, g| g * &(y.square() + 1.0),
        )
    }
    /// The inverse of the sine, in radians. NaN outside `[-1, 1]`.
    pub fn asin(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Asin, Curve::AsinSlope],
            f64::asin,
            |x| x.atan2(&x.other_leg()),
            |x, _, g| g / &x.other_leg(),
        )
    }
    /// The inverse of the cosine, in radians. NaN outside `[-1, 1]`.
    pub fn acos(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Acos, Curve::AcosSlope],
            f64::acos,
            |x| x.other_leg().atan2(x),
            |x, _, g| (g / &x.other_leg()).neg(),
        )
    }
    /// `sqrt(1 - x^2)`, precise near 1.
    pub(super) fn other_leg(&self) -> Tensor {
        (&(self + 1.0) * &(self.neg() + 1.0)).sqrt()
    }
    /// The inverse of the tangent, in radians.
    pub fn atan(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Atan, Curve::AtanSlope],
            f64::atan,
            |x| x.atan2(1.0),
            |x, _, g| g / &(x.square() + 1.0),
        )
    }
    /// The angle of the point `(rhs, self)` in `[-pi, pi]`, as `torch.atan2`. The gradient at the
    /// origin is 0.
    pub fn atan2(&self, rhs: impl Operand) -> Tensor {
        let rhs = rhs.operand(self);
        if !self.promote(&rhs).is_float() {
            return self.to_dtype(DType::F32).atan2(&rhs.to_dtype(DType::F32));
        }
        self.binary_rule::<TWICE>(&rhs, Binary::Atan2, |a, b, _, g| {
            let r = &a.square() + &b.square();
            let g = (g / &r).keep(&r.gt(0.0));
            [Some(&g * b), Some((&g * a).neg())]
        })
    }
    /// The hyperbolic sine.
    pub fn sinh(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Sinh, Curve::SinhSlope],
            f64::sinh,
            |x| {
                // Halves of the exponent, so that it overflows only where the result does.
                let h = (&x.abs() * 0.5).exp();
                let large = &(&(&h * 0.5) * &h) - &(&(&h.recip() * 0.5) / &h);
                // The subtraction cancels near 0.
                let z = x.square();
                let mut p = &z * (1.0 / 362880.0) + 1.0 / 5040.0;
                for c in [1.0 / 120.0, 1.0 / 6.0] {
                    p = &p * &z + c;
                }
                let small = x + &(&(&p * &z) * x);
                Tensor::where_(&x.abs().lt(1.0), &small, &(&large * &x.sign()))
            },
            |x, _, g| g * &x.cosh(),
        )
    }
    /// The hyperbolic cosine.
    pub fn cosh(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Cosh, Curve::CoshSlope],
            f64::cosh,
            |x| {
                let h = (&x.abs() * 0.5).exp();
                &(&(&h * 0.5) * &h) + &(&(&h.recip() * 0.5) / &h)
            },
            |x, _, g| g * &x.sinh(),
        )
    }
    /// The inverse of the hyperbolic sine.
    pub fn asinh(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Asinh, Curve::AsinhSlope],
            libm::asinh,
            |x| {
                let a = x.abs();
                let s = a.square();
                let y = (&a + &(&s / &((&s + 1.0).sqrt() + 1.0))).log1p();
                // The square overflows long before the logarithm matters.
                let y = Tensor::where_(&a.gt(1e4), &(a.ln() + LN_2), &y);
                &y * &x.sign()
            },
            |x, _, g| g / &x.hypot(1.0),
        )
    }
    /// NaN below 1.
    pub fn acosh(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Acosh, Curve::AcoshSlope],
            libm::acosh,
            |x| {
                let t = x - 1.0;
                let y = (&t + &(&t * &(&t + 2.0)).sqrt()).log1p();
                let y = Tensor::where_(&x.gt(1e4), &(x.ln() + LN_2), &y);
                y.masked_fill(&x.lt(1.0), f32::NAN)
            },
            |x, _, g| &(g / &(x - 1.0).sqrt()) / &(x + 1.0).sqrt(),
        )
    }
    /// The inverse of the hyperbolic tangent. NaN outside `[-1, 1]`.
    pub fn atanh(&self) -> Tensor {
        self.closed::<TWICE>(
            [Curve::Atanh, Curve::AtanhSlope],
            libm::atanh,
            |x| {
                let a = x.abs();
                let y = (&(&a * 2.0) / &(a.neg() + 1.0)).log1p();
                &(&y * 0.5) * &x.sign()
            },
            |x, _, g| g / &(&(x + 1.0) * &(x.neg() + 1.0)),
        )
    }
    /// `sqrt(self^2 + rhs^2)` without overflowing on the way, as `torch.hypot`.
    pub fn hypot(&self, rhs: impl Operand) -> Tensor {
        self.closed2::<TWICE>(
            &rhs.operand(self),
            Pair::Hypot,
            |a, b| {
                let (a, b) = (a.abs(), b.abs());
                let (hi, lo) = (a.maximum(&b), a.minimum(&b));
                let ratio = (&lo / &hi).keep(&hi.gt(0.0));
                let y = &hi * &(ratio.square() + 1.0).sqrt();
                // Infinite even next to NaN, as in C.
                y.masked_fill(&(&a.is_inf() | &b.is_inf()), f32::INFINITY)
            },
            |a, b, y, g| {
                let g = g / y;
                [&g * a, &g * b]
            },
        )
    }

    // ---- remainders ----

    /// The remainder of the division truncated toward zero, exact and with the sign of `self`:
    /// `torch.fmod`. An integer divided by 0 leaves 0, and a float NaN.
    pub fn fmod(&self, rhs: impl Operand) -> Tensor {
        self.binary_rule::<TWICE>(&rhs.operand(self), Binary::Rem, |a, b, _, g| {
            [Some(g.clone()), Some((g * &(a / b).trunc()).neg())]
        })
    }
    /// The remainder of the division rounded down, with the sign of `rhs`: `torch.remainder`.
    pub fn remainder(&self, rhs: impl Operand) -> Tensor {
        let rhs = rhs.operand(self);
        let floored = |a: &Tensor, b: &Tensor| {
            let r = a.fmod(b);
            let other_side = &(&r.lt(0) ^ &b.lt(0)) & &r.ne(0);
            &r + &b.keep(&other_side)
        };
        if self.dtype() == DType::I32 && rhs.dtype() == DType::I32 {
            return self.binary(&rhs, Binary::Modulo, |_, _, _, _| [None, None]);
        }
        if !self.promote(&rhs).is_float() {
            return floored(self, &rhs);
        }
        self.closed2::<TWICE>(&rhs, Pair::Remainder, floored, |a, b, _, g| {
            [g.clone(), (g * &(a / b).floor()).neg()]
        })
    }
    /// The quotient rounded toward zero, as `torch.div(rounding_mode="trunc")`. Exact on integers,
    /// where dividing by 0 gives any value. Not differentiable.
    pub fn div_trunc(&self, rhs: impl Operand) -> Tensor {
        let (a, b) = (self.detach(), rhs.operand(self).detach());
        let ty = a.promote(&b);
        if ty.is_float() {
            let one = (a.dtype() == ty && b.dtype() == ty).then(|| a.paired(Pair::DivTrunc, &b));
            return one.flatten().unwrap_or_else(|| (&a / &b).trunc());
        }
        if ty == DType::I32 {
            return a.binary(&b, Binary::Quotient, |_, _, _, _| [None, None]);
        }
        // Without the remainder the quotient is whole. A float finds its first digits, 24 or 53
        // bits, and what is left of the dividend the others.
        let (a, b) = (a.to_dtype(ty), b.to_dtype(ty));
        let (float, signed) = (DType::F64, DType::I64);
        let divisor = b.to_dtype(float);
        let part = |x: &Tensor| (&x.to_dtype(float) / &divisor).round();
        let whole = &a - &a.fmod(&b);
        let q = part(&whole).to_dtype(ty);
        // The first part may be too large, so what is left has a sign.
        let left = (&whole - &(&q * &b)).reinterpret(signed);
        &q + &part(&left).to_dtype(signed).reinterpret(ty)
    }
    /// Rounds to `decimals` places, halves to even, as `torch.round(decimals=..)`. Negative ones
    /// round to tens, hundreds... The scaling is inexact, so a value next to a half may go either
    /// way. The gradient is 0.
    pub fn round_to(&self, decimals: i32) -> Tensor {
        let scale = 10f64.powi(decimals.abs());
        self.as_float(|x| {
            // A division: the inverse of a power of ten is not exact.
            let ten = scale.operand(x);
            if decimals >= 0 {
                &(x * &ten).round() / &ten
            } else {
                &(x / &ten).round() * &ten
            }
        })
    }
}
