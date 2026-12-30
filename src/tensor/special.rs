//! Special functions: gamma and its relatives, the inverse of the error function, Bessel functions.
//!
//! In `F32` they are composed of other operations, so they run on every device; in `F64`, on the
//! host with functions of one number. The incomplete gamma function always runs on the host.
//! Gradients use the closed formulas.

use super::*;
use std::f64::consts::{FRAC_2_SQRT_PI, PI};

/// `lgamma(1 + z) / z` for `|z| <= 0.5`, fitted at the zeros of a Chebyshev polynomial: 3e-9 at most
/// from the exact one.
#[allow(clippy::excessive_precision)]
const NEAR_ONE: [f64; 14] = [
    -0.5772156660660149,
    0.8224670345226528,
    -0.4006851789493021,
    0.270580378787237,
    -0.20741435891538418,
    0.16958435116024717,
    -0.14337446581434476,
    0.1248726364485153,
    -0.11874458344532031,
    0.10708670724892291,
    -0.05055401639838745,
    0.045277978095051095,
    -0.17768288175299005,
    0.16629278220160754,
];

/// Giles' approximation of `erfinv(x) / x` from `w = -ln(1 - x^2)`: in `w - 2.5` below 5, and in
/// `sqrt(w) - 3` from there on.
const CENTRE: [f64; 9] = [
    1.50140941,
    0.246640727,
    -0.00417768164,
    -0.00125372503,
    0.00021858087,
    -4.39150654e-06,
    -3.5233877e-06,
    3.43273939e-07,
    2.81022636e-08,
];
const TAILS: [f64; 9] = [
    2.83297682,
    1.00167406,
    0.00943887047,
    -0.0076224613,
    0.00573950773,
    -0.00367342844,
    0.00134934322,
    0.000100950558,
    -0.000200214257,
];

/// `B_2k / (2k)!`, of the formula of Euler and Maclaurin.
const TAIL: [f64; 8] = [
    1.0 / 12.0,
    -1.0 / 720.0,
    1.0 / 30_240.0,
    -1.0 / 1_209_600.0,
    1.0 / 47_900_160.0,
    -691.0 / 1_307_674_368_000.0,
    1.0 / 74_724_249_600.0,
    -3_617.0 / 10_670_622_842_880_000.0,
];

/// `sin(pi r)` for `r` from -0.5 to 0.5. In `F32` by its series, because the sine of Vulkan and WebGPU
/// only promises absolute digits.
fn sine(r: &Tensor) -> Tensor {
    let p = r.mul_f64(PI);
    if p.dtype() == DType::F64 {
        return p.sin();
    }
    let series = [1.0, -1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0, 1.0 / 362_880.0, -1.0 / 39_916_800.0, 1.0 / 6_227_020_800.0];
    &p * &polynomial(&p.square(), &series)
}
/// `cos(pi r)` for the same `r`.
fn cosine(r: &Tensor) -> Tensor {
    sine(&(&r.abs().neg() + 0.5))
}

/// `sum c[k] x^k`.
fn polynomial(x: &Tensor, c: &[f64]) -> Tensor {
    let (last, rest) = c.split_last().expect("coefficients");
    let full = x.mul_f64(0.0).add_f64(*last);
    rest.iter().rev().fold(full, |y, &c| (&y * x).add_f64(c))
}
fn horner(x: f64, c: &[f64]) -> f64 {
    c.iter().rev().fold(0.0, |y, c| y * x + c)
}

/// The coefficients of the series of `I_order(x) / (x / 2)^order` in `(x / 2)^2`, and those of the
/// asymptotic one in `1 / x`.
fn bessel_terms(order: usize, near: usize, far: usize) -> [Vec<f64>; 2] {
    let (mut a, mut b) = (vec![1.0], vec![1.0]);
    for k in 1..near {
        a.push(a[k - 1] / (k * (k + order)) as f64);
    }
    for k in 1..far {
        let odd = (2 * k - 1) as f64;
        b.push(-b[k - 1] * (4.0 * (order * order) as f64 - odd * odd) / (8 * k) as f64);
    }
    [a, b]
}

fn digamma(x: f64) -> f64 {
    if x == 0.0 {
        return -1f64.copysign(x) * f64::INFINITY;
    }
    if x < 0.0 {
        let r = x - libm::rint(x);
        return if r == 0.0 || !x.is_finite() { f64::NAN } else { digamma(1.0 - x) - PI / libm::tan(PI * r) };
    }
    let (mut x, mut sum) = (x, 0.0);
    while x < 12.0 {
        sum -= 1.0 / x;
        x += 1.0;
    }
    let w = 1.0 / (x * x);
    let series = [1.0 / 12.0, -1.0 / 120.0, 1.0 / 252.0, -1.0 / 240.0, 1.0 / 132.0, -691.0 / 32_760.0, 1.0 / 12.0];
    sum + libm::log(x) - 0.5 / x - w * horner(w, &series)
}

fn erfinv(x: f64) -> f64 {
    let a = x.abs();
    if a >= 1.0 || a.is_nan() {
        return if a == 1.0 { x * f64::INFINITY } else { f64::NAN };
    }
    let w = -libm::log((1.0 - a) * (1.0 + a));
    let mut y = a * if w < 5.0 { horner(w - 2.5, &CENTRE) } else { horner(libm::sqrt(w) - 3.0, &TAILS) };
    for _ in 0..3 {
        // The side that has digits: near 1 it is that of `1 - erf`.
        let off = if a > 0.5 { (1.0 - a) - libm::erfc(y) } else { libm::erf(y) - a };
        y -= off / (FRAC_2_SQRT_PI * libm::exp(-y * y));
    }
    y.copysign(x)
}

pub(super) fn bessel(order: usize, x: f64) -> f64 {
    bessel_of(order, &bessel_terms(order, 80, 26), x)
}
fn bessel_of(order: usize, [near, far]: &[Vec<f64>; 2], x: f64) -> f64 {
    let a = x.abs();
    let y = if a < 30.0 {
        let half = a / 2.0;
        horner(half * half, near) * if order == 1 { half } else { 1.0 }
    } else if a.is_finite() {
        // The exponential alone overflows a little earlier.
        let half = libm::exp(a / 2.0);
        half / libm::sqrt(2.0 * PI * a) * horner(1.0 / a, far) * half
    } else {
        a
    };
    if order == 1 { y.copysign(x) } else { y }
}

/// The regularized incomplete gamma function of `x` with parameter `a`, below `x` or above.
fn incomplete_gamma(a: f64, x: f64, above: bool) -> f64 {
    let end = |lower: f64| if above { 1.0 - lower } else { lower };
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 || (a == 0.0 && x == 0.0) || (a.is_infinite() && x.is_infinite()) {
        return f64::NAN;
    }
    if a == 0.0 || x.is_infinite() {
        return end(1.0);
    }
    if x == 0.0 || a.is_infinite() {
        return end(0.0);
    }
    let front = libm::exp(a * libm::log(x) - x - libm::lgamma(a));
    const MOST: usize = 1_000_000;
    if x < a + 1.0 {
        let (mut term, mut sum) = (1.0 / a, 1.0 / a);
        for n in 1..MOST {
            term *= x / (a + n as f64);
            sum += term;
            if term < sum * f64::EPSILON {
                break;
            }
        }
        return end(sum * front);
    }
    // The continued fraction, by the method of Lentz.
    let mut b = x + 1.0 - a;
    let (mut c, mut d) = (1.0 / f64::MIN_POSITIVE, 1.0 / b);
    let mut h = d;
    for n in 1..MOST {
        let k = n as f64 * (a - n as f64);
        b += 2.0;
        let nonzero = |v: f64| if v.abs() < f64::MIN_POSITIVE { f64::MIN_POSITIVE } else { v };
        d = 1.0 / nonzero(k * d + b);
        c = nonzero(b + k / c);
        h *= d * c;
        if (d * c - 1.0).abs() < f64::EPSILON {
            break;
        }
    }
    let upper = front * h;
    if above { upper } else { 1.0 - upper }
}

/// The density at `x` of the gamma distribution of concentration `a` and rate 1: the slope of [`incomplete_gamma`].
fn gamma_density(a: f64, x: f64) -> f64 {
    if x == 0.0 && a == 1.0 { 1.0 } else { libm::exp((a - 1.0) * libm::log(x) - x - libm::lgamma(a)) }
}

/// How fast the point `x` under which a gamma distribution of concentration `a` has the same probability moves with `a`:
/// the gradient of a draw. By the implicit function theorem, `-dP/da / dP/dx`, both from the sums of
/// [`incomplete_gamma`] without the factor that they share, so that nothing underflows.
pub(super) fn gamma_quantile_slope(a: f64, x: f64) -> f64 {
    if !(a > 0.0 && a.is_finite() && x >= 0.0) {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return 0.0;
    }
    const MOST: usize = 1_000_000;
    let small = |step: f64, sum: f64| step.abs() <= sum.abs() * f64::EPSILON;
    if x < a + 1.0 {
        // `P Gamma(a + 1) e^x / x^a` and its slope along `a`.
        let (mut term, mut sum) = (1.0, 1.0);
        let (mut term_a, mut sum_a) = (0.0, 0.0);
        for n in 1..MOST {
            let by = 1.0 / (a + n as f64);
            term_a = (term_a - term * by) * x * by;
            term *= x * by;
            sum += term;
            sum_a += term_a;
            if small(term, sum) && small(term_a, sum_a) {
                break;
            }
        }
        return -x / a * ((libm::log(x) - digamma(a + 1.0)) * sum + sum_a);
    }
    // The continued fraction of `Q Gamma(a) e^x / x^a`, and its slope along `a`.
    let mut b = x + 1.0 - a;
    let (mut c, mut c_a) = (1.0 / f64::MIN_POSITIVE, 0.0);
    let (mut d, mut d_a) = (1.0 / b, 1.0 / (b * b));
    let (mut h, mut h_a) = (d, d_a);
    for n in 1..MOST {
        let n = n as f64;
        let k = n * (a - n);
        b += 2.0;
        // `b` goes down with `a`, and `k` goes up by `n`.
        let below = k * d + b;
        d_a = -(n * d + k * d_a - 1.0) / (below * below);
        d = 1.0 / below;
        c_a = -1.0 + n / c - k * c_a / (c * c);
        c = b + k / c;
        let (step, step_a) = (c * d, c_a * d + c * d_a);
        h_a = h_a * step + h * step_a;
        h *= step;
        if (step - 1.0).abs() < f64::EPSILON && small(h * step_a, h_a) {
            break;
        }
    }
    x * ((libm::log(x) - digamma(a)) * h + h_a)
}

impl Tensor {
    /// `native` of each element where the tensor computes in `F64`, else `f` in `F32` without a graph;
    /// the gradient that `grad` gives from the input, the output and the gradient of the output.
    fn special(
        &self,
        native: impl Fn(f64) -> f64 + Sync,
        f: impl FnOnce(&Tensor) -> Tensor,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        if self.float_lane() == DType::F64 {
            return self.to_float().native::<TWICE>(native, grad);
        }
        self.as_float(|x| {
            let y = no_grad(|| f(x));
            x.twice(&y, &[x], move |x, y, g| vec![Some(grad(&x[0], y, g))])
        })
    }

    /// The logarithm of the absolute value of the gamma function. Infinite at 0 and at the negative
    /// integers.
    pub fn lgamma(&self) -> Tensor {
        let f = |x: &Tensor| {
            let a = x.abs();
            let (first, second) = (a.lt(0.5), a.lt(1.5));
            let near = Tensor::where_(&second, &(&a - 1.0), &(&a - 2.0));
            let near = Tensor::where_(&first, &a, &near);
            // From `lgamma(1 + z)` to one more or one less.
            let step = Tensor::where_(&second, &near.mul_f64(0.0), &near.log1p());
            let step = Tensor::where_(&first, &a.ln().neg(), &step);
            let small = &(&near * &polynomial(&near, &NEAR_ONE)) + &step;
            let w = a.recip();
            let rest = polynomial(&w.square(), &[1.0 / 12.0, -1.0 / 360.0, 1.0 / 1260.0, -1.0 / 1680.0, 1.0 / 1188.0]);
            let half = 0.5 * (libm::log(2.0 * PI) - 1.0);
            let large = &(&(&a - 0.5) * &(&a.ln() - 1.0)).add_f64(half) + &(&w * &rest);
            let y = Tensor::where_(&a.lt(2.5), &small, &large);
            // On the other side, by reflection.
            let size = sine(&(&a - &a.round())).abs();
            let other = &(&size.ln().neg().add_f64(libm::log(PI)) - &a.ln()) - &y;
            Tensor::where_(&x.lt(0.0), &other, &y).masked_fill(&a.is_inf(), f32::INFINITY)
        };
        self.special(libm::lgamma, f, |x, _, g| g * &x.digamma())
    }

    /// The derivative of [`Tensor::lgamma`]. Infinite at 0 and NaN at the negative integers, as in
    /// PyTorch.
    pub fn digamma(&self) -> Tensor {
        let f = |x: &Tensor| {
            let below = x.lt(0.0);
            let a = Tensor::where_(&below, &(&x.neg() + 1.0), x);
            let sum = (1..6).fold(a.recip(), |sum, k| &sum + &(&a + k as f32).recip());
            let b = &a + 6.0;
            let w = b.recip();
            let rest = polynomial(&w.square(), &[1.0 / 12.0, -1.0 / 120.0, 1.0 / 252.0]);
            let y = &(&(&b.ln() - &(&w * 0.5)) - &(&w.square() * &rest)) - &sum;
            let r = x - &x.round();
            let other = &y - &(&cosine(&r) / &sine(&r)).mul_f64(PI);
            let y = Tensor::where_(&below, &other.masked_fill(&r.eq(0.0), f32::NAN), &y);
            let one = Tensor::ones(&[], x.device());
            Tensor::where_(&x.eq(0.0), &one.copysign(x).mul_f64(f64::NEG_INFINITY), &y)
        };
        self.special(digamma, f, |x, _, g| g * &x.polygamma(1))
    }

    /// The derivative of order `n` of [`Tensor::digamma`]: `torch.polygamma`.
    pub fn polygamma(&self, n: usize) -> Tensor {
        if n == 0 {
            return self.digamma();
        }
        let ty = if self.dtype().is_float() { self.dtype() } else { DType::F32 };
        let whole = |x: &Tensor| {
            let factor: f64 = (1..=n).map(|k| k as f64).product();
            let s = Tensor::from_i32(vec![n as i32 + 1], &[], x.device()).to_dtype(x.dtype());
            s.hurwitz(x).mul_f64(if n % 2 == 1 { factor } else { -factor })
        };
        let x = self.to_float();
        let y = no_grad(|| {
            // By reflection, which reaches all negative numbers.
            let below = x.lt(0.0);
            let y = whole(&Tensor::where_(&below, &(&x.neg() + 1.0), &x));
            let r = &x - &x.round();
            let sine = sine(&r);
            let other = if n == 1 {
                &sine.recip().mul_f64(PI).square() - &y
            } else {
                // The derivatives of `cot`: each is the last one's as a polynomial of `cot`, by `-(1 + cot^2)`.
                let mut slope = vec![0.0, 1.0];
                for _ in 0..n {
                    let mut next = vec![0.0; slope.len() + 1];
                    for (k, &c) in slope.iter().enumerate().skip(1) {
                        next[k - 1] -= k as f64 * c;
                        next[k + 1] -= k as f64 * c;
                    }
                    slope = next;
                }
                let by = PI.powi(n as i32 + 1);
                let slope: Vec<f64> = slope.iter().map(|c| c * by).collect();
                let turn = polynomial(&(&cosine(&r) / &sine), &slope);
                let same = if n.is_multiple_of(2) { y.clone() } else { y.neg() };
                // At the poles every formula gives an infinity, whose sign is that of the function.
                let pole = if n.is_multiple_of(2) { f32::NEG_INFINITY } else { f32::INFINITY };
                (&same - &turn).masked_fill(&r.eq(0.0), pole)
            };
            Tensor::where_(&below, &other, &y)
        });
        let y = x.twice(&y, &[&x], move |x, _, g| vec![Some(g * &x[0].polygamma(n + 1))]);
        y.to_dtype(ty)
    }

    /// Hurwitz's zeta function, the sum of `(q + k)^-self` for every `k` from 0 on: `torch.special.zeta`.
    /// With `q` of 1 it is Riemann's. Infinite for an exponent of 1 and NaN for a smaller one, and NaN
    /// for `q` from -16 down. The gradient is only that of `q`: panics if `self` asks for one, instead of losing it.
    pub fn zeta(&self, q: &Tensor) -> Tensor {
        assert!(NO_GRAD.get() || !self.0.requires_grad, "zeta has no gradient for its exponent: detach it");
        self.same_device(q);
        let lane = self.float_lane_with(q);
        let dtype = self.promote(q);
        let (s, q) = (self.detach().to_dtype(lane), q.to_dtype(lane));
        let y = no_grad(|| s.hurwitz(&q));
        let y = q.twice(&y, &[&q], move |q, _, g| {
            let next = &s + 1.0;
            let slope = if NO_GRAD.get() { next.hurwitz(&q[0]) } else { next.zeta(&q[0]) };
            vec![Some((&(g * &s) * &slope).neg().sum_to(q[0].shape()))]
        });
        if dtype.is_float() { y.to_dtype(dtype) } else { y }
    }
    fn hurwitz(&self, q: &Tensor) -> Tensor {
        // The first terms, and Euler and Maclaurin for the others.
        const FIRST: usize = 16;
        let (s, minus) = (self, self.neg());
        let sum = (1..FIRST).fold(q.pow(&minus), |sum, k| &sum + &(q + k as f32).pow(&minus));
        let a = q + FIRST as f32;
        let power = a.pow(&minus);
        let w = a.recip();
        let mut rest = &(&a / &(s - 1.0)) + 0.5;
        let mut term = s * &w;
        for (k, &c) in TAIL.iter().enumerate() {
            rest = &rest + &term.mul_f64(c);
            let k = 2 * k as i32;
            term = &(&term * &(&(s + (k + 1) as f32) * &(s + (k + 2) as f32))) * &w.square();
        }
        let y = &sum + &(&power * &rest);
        let pole = &s.eq(1.0) | &(&q.le(0.0) & &q.eq(&q.floor()));
        let y = y.masked_fill(&pole, f32::INFINITY);
        y.masked_fill(&(&s.lt(1.0) | &q.le(-(FIRST as f32))), f32::NAN)
    }

    /// The inverse of [`Tensor::erf`]. Infinite at -1 and 1, and NaN beyond.
    pub fn erfinv(&self) -> Tensor {
        let f = |x: &Tensor| {
            let w = (&(&x.neg() + 1.0) * &(x + 1.0)).ln().neg();
            let centre = polynomial(&(&w - 2.5), &CENTRE);
            let tails = polynomial(&(&w.sqrt() - 3.0), &TAILS);
            let y = &Tensor::where_(&w.lt(5.0), &centre, &tails) * x;
            Tensor::where_(&x.abs().eq(1.0), &(x * f32::INFINITY), &y)
        };
        self.special(erfinv, f, |_, y, g| (g * &y.square().exp()).mul_f64(1.0 / FRAC_2_SQRT_PI))
    }

    /// The modified Bessel function of the first kind and order 0.
    pub fn i0(&self) -> Tensor {
        let terms = bessel_terms(0, 80, 26);
        self.special(|x| bessel_of(0, &terms, x), |x| x.bessel(0), |x, _, g| g * &x.i1())
    }
    /// The same of order 1.
    pub fn i1(&self) -> Tensor {
        let terms = bessel_terms(1, 80, 26);
        let slope = |x: &Tensor, y: &Tensor, g: &Tensor| {
            let zero = x.eq(0.0);
            // A division by 0 would leave NaN in the derivative of the masked side too.
            let ratio = if NO_GRAD.get() { y / x } else { y / &x.masked_fill(&zero, 1.0) };
            g * &(&x.i0() - &ratio).masked_fill(&zero, 0.5)
        };
        self.special(|x| bessel_of(1, &terms, x), |x| x.bessel(1), slope)
    }
    fn bessel(&self, order: usize) -> Tensor {
        let a = self.abs();
        let [near, far] = bessel_terms(order, 19, 10);
        let half = &a * 0.5;
        let small = polynomial(&half.square(), &near);
        let small = if order == 1 { &small * &half } else { small };
        let grow = half.exp();
        let large = &(&(&grow / &a.mul_f64(2.0 * PI).sqrt()) * &polynomial(&a.recip(), &far)) * &grow;
        let y = Tensor::where_(&a.lt(10.0), &small, &large).masked_fill(&a.is_inf(), f32::INFINITY);
        if order == 1 { y.copysign(self) } else { y }
    }

    /// `sin(pi x) / (pi x)`, 1 at 0.
    pub fn sinc(&self) -> Tensor {
        // The distance to the nearest integer, and the sign that the integer gives to sine and cosine: exact
        // zeros, and all the digits far from 0.
        let turn = |x: &Tensor| {
            let n = x.round();
            let odd = &n - &(&(&n * 0.5).floor() * 2.0);
            (x - &n, &(&odd * -2.0) + 1.0)
        };
        self.as_float(|x| {
            let y = no_grad(|| {
                let (rest, sign) = turn(x);
                (&(&sine(&rest) * &sign) / &x.mul_f64(PI)).masked_fill(&x.eq(0.0), 1.0)
            });
            x.twice(&y, &[x], move |x, y, g| {
                let x = &x[0];
                let p = x.mul_f64(PI);
                // Near 0 the two terms cancel.
                let series = [-1.0 / 3.0, 1.0 / 30.0, -1.0 / 840.0, 1.0 / 45_360.0, -1.0 / 3_991_680.0, 1.0 / 518_918_400.0];
                let near = &p * &polynomial(&p.square(), &series);
                let (rest, sign) = turn(x);
                let close = p.abs().lt(0.5);
                let by = if NO_GRAD.get() { p } else { p.masked_fill(&close, 1.0) };
                let far = &(&(&cosine(&rest) * &sign) - y) / &by;
                vec![Some((g * &Tensor::where_(&close, &near, &far)).mul_f64(PI))]
            })
        })
    }

    /// `self * ln(rhs)`, 0 where `self` is 0 unless `rhs` is NaN.
    pub fn xlogy(&self, rhs: impl Operand) -> Tensor {
        let rhs = rhs.operand(self);
        self.same_device(&rhs);
        let (lane, dtype) = (self.float_lane_with(&rhs), self.promote(&rhs));
        let (a, b) = (self.to_dtype(lane), rhs.to_dtype(lane));
        let y = no_grad(|| (&a * &b.ln()).masked_fill(&(&a.eq(0.0) & &!&b.is_nan()), 0.0));
        let y = a.twice(&y, &[&a, &b], |x, _, g| {
            let (a, b) = (&x[0], &x[1]);
            let zero = a.eq(0.0);
            let da = a.0.requires_grad.then(|| (g * &b.ln()).masked_fill(&(&zero & &b.le(0.0)), 0.0).sum_to(a.shape()));
            let db = b.0.requires_grad.then(|| {
                if NO_GRAD.get() {
                    return (g * &(a / b)).masked_fill(&zero, 0.0).sum_to(b.shape());
                }
                // Where `a` is 0 the slope is 0, but its derivative along `a` is `1 / b`.
                let both = &zero & &b.eq(0.0);
                (g * &(a / &b.expand(g.shape()).masked_fill(&both, 1.0))).sum_to(b.shape())
            });
            vec![da, db]
        });
        if dtype.is_float() { y.to_dtype(dtype) } else { y }
    }

    /// The regularized lower incomplete gamma function with parameter `self` of `x`:
    /// `torch.special.gammainc`. Computed in `F64` on the host, which it waits for. With gradients for both, which
    /// PyTorch only has for `x`; that of `self` cannot be derived again.
    pub fn igamma(&self, x: &Tensor) -> Tensor {
        self.incomplete_gamma(x, false)
    }
    /// The upper one, `1 - igamma`, precise where it is small.
    pub fn igammac(&self, x: &Tensor) -> Tensor {
        self.incomplete_gamma(x, true)
    }
    fn incomplete_gamma(&self, x: &Tensor, above: bool) -> Tensor {
        let (lane, dtype) = (self.float_lane_with(x), self.promote(x));
        let (a, x) = (self.to_dtype(lane), x.to_dtype(lane));
        let y = a.on_host_with(&x, |a, x| incomplete_gamma(a, x, above));
        // The gradients of `igamma`; those of the other one have the other sign.
        let along = move |of: &Tensor, g: Tensor| Some(if above { g.neg() } else { g }.sum_to(of.shape()));
        let grad = move |i: &[Tensor], _: &Tensor, g: &Tensor| {
            let (a, x) = (&i[0], &i[1]);
            let da = || along(a, g * &a.on_host_with(x, |a, x| -gamma_quantile_slope(a, x) * gamma_density(a, x)));
            let dx = || along(x, g * &a.on_host_with(x, gamma_density));
            vec![a.0.requires_grad.then(da).flatten(), x.0.requires_grad.then(dx).flatten()]
        };
        let again = move |i: &[Tensor], _: &Tensor, g: &Tensor| {
            let (a, x) = (&i[0], &i[1]);
            if a.0.requires_grad {
                return Err(super::unsupported("igamma in its first argument"));
            }
            let size = a.on_host_with(a, |a, _| libm::lgamma(a));
            let slope = (&(&(a - 1.0).xlogy(x) - x) - &size).exp();
            Ok(vec![None, along(x, g * &slope)])
        };
        let (buf, shape) = (y.0.buf.clone(), y.0.shape.clone());
        let y = Tensor::op_on(x.device(), buf, shape, lane, &[&a, &x], super::Linked(grad, again));
        if dtype.is_float() { y.to_dtype(dtype) } else { y }
    }
    /// `f` of each pair of elements, computed on the host, in the type of `self`.
    pub(super) fn on_host_with(&self, rhs: &Tensor, f: impl Fn(f64, f64) -> f64) -> Tensor {
        self.same_device(rhs);
        let shape = broadcast_shape(self.shape(), rhs.shape());
        let read = |x: &Tensor| x.detach().expand(&shape).to_vec_f64();
        let v = read(self).into_iter().zip(read(rhs)).map(|(a, b)| f(a, b)).collect();
        Tensor::from_f64(v, &shape, &Device::cpu()).to_dtype(self.dtype()).to_device(self.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::EULER_GAMMA as EULER;

    #[test]
    fn functions_of_one_number() {
        let near = |a: f64, b: f64| assert!((a - b).abs() <= 1e-14 * b.abs().max(1.0), "{a} and not {b}");
        assert!((NEAR_ONE[0] + EULER).abs() < 3e-9);
        near(digamma(1.0), -EULER);
        near(digamma(0.5), -EULER - 2.0 * std::f64::consts::LN_2);
        near(digamma(-0.5), digamma(0.5) + 2.0);
        near(libm::erf(erfinv(0.3)), 0.3);
        let x = 1.0 - 1e-10;
        near(libm::erfc(erfinv(x)) / (1.0 - x), 1.0);
        near(bessel(0, 1.0), 1.266_065_877_752_008_4);
        near(bessel(1, 1.0), 0.565_159_103_992_485);
        // Both formulas, on either side of where one follows the other.
        near(bessel(0, 30.0) / bessel(0, 30.0f64.next_down()), 1.0);
        near(incomplete_gamma(1.0, 2.0, true), (-2.0f64).exp());
        near(incomplete_gamma(1.0, 1.5, false), 1.0 - (-1.5f64).exp());
        near(incomplete_gamma(0.5, 0.25, false), libm::erf(0.5));
    }

    /// Against mpmath 1.3 with 40 digits: `-diff(P, a) / pdf`.
    #[test]
    fn draws_move_with_their_concentration() {
        for (a, x, want) in [
            (0.05, 1e-8, 3.584_567_186_483_295_5e-6),
            (0.3, 0.2, 1.212_037_261_289_722_4),
            (1.0, 1.0, 1.173_563_027_224_726_9),
            (2.5, 0.7, 0.526_332_791_996_870_5),
            (2.5, 6.0, 1.602_986_649_220_241_2),
            (7.0, 7.9, 1.087_314_036_800_643),
            (7.0, 8.1, 1.100_684_348_296_197_2),
            (60.0, 45.0, 0.865_440_316_378_392_6),
            (60.0, 80.0, 1.153_921_957_656_880_6),
            (1000.0, 1010.0, 1.005_150_929_676_534_3),
            (0.2, 3.0, 5.440_340_739_319_624),
        ] {
            let got = gamma_quantile_slope(a, x);
            // `x / a` times terms that cancel: the digits of `ln x` that are lost grow with `x`.
            assert!((got / want - 1.0).abs() < 1e-14 * (20.0 + x), "{a} {x}: {got} and not {want}");
        }
        assert_eq!(gamma_quantile_slope(2.0, 0.0), 0.0);
        assert!(gamma_quantile_slope(-1.0, 1.0).is_nan());
    }
}
