//! Activations, their slopes and [`Pair`]s on `F64`, each in one pass: the formulas of `cpu_curve.rs` with the
//! digits of the wider type, also without branches so that the loops vectorize. The functions that the
//! standard library computes one by one stay in `cpu_wide.rs`.

use super::*;
use crate::backend::curve::{Curve, Pair};
use crate::backend::simd::widest_fma;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LOG2_E, SQRT_2};

/// `a * b + c`, with one rounding where the CPU has it.
#[inline(always)]
fn ma<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn poly<const FMA: bool>(x: f64, c: &[f64]) -> f64 {
    let mut y = c[0];
    let mut i = 1;
    while i < c.len() {
        y = ma::<FMA>(y, x, c[i]);
        i += 1;
    }
    y
}

#[inline(always)]
fn sel(c: bool, a: f64, b: f64) -> f64 {
    if c { a } else { b }
}

/// Adding it rounds to an integer, which is then also in the low bits of the sum.
const MAGIC: f64 = 6_755_399_441_055_744.0;
/// ln(2) in two parts, the first with enough zeros at its end for its multiples to be exact.
const LN_2_HIGH: f64 = 6.931_471_803_691_238e-1;
const LN_2_LOW: f64 = 1.908_214_929_270_587_7e-10;

/// `2^n` for a whole `n` in `-1022..=1023`.
#[inline(always)]
fn two(n: f64) -> f64 {
    f64::from_bits((n + MAGIC).to_bits().wrapping_sub(MAGIC.to_bits()).wrapping_add(1023) << 52)
}

/// The power of 2 nearest to `e^(x + low)` and what is left of the exponent.
#[inline(always)]
fn split_exp<const F: bool>(x: f64, low: f64) -> (f64, f64) {
    let n = ma::<F>(x + low, LOG2_E, MAGIC) - MAGIC;
    (n, ma::<F>(n, -LN_2_LOW, ma::<F>(n, -LN_2_HIGH, x) + low))
}

/// `e^r - 1` for `|r| <= ln(2) / 2`.
#[inline(always)]
fn small_expm1<const F: bool>(r: f64) -> f64 {
    let p = poly::<F>(
        r,
        &[
            1. / 6_227_020_800.,
            1. / 479_001_600.,
            1. / 39_916_800.,
            1. / 3_628_800.,
            1. / 362_880.,
            1. / 40_320.,
            1. / 5040.,
            1. / 720.,
            1. / 120.,
            1. / 24.,
            1. / 6.,
            0.5,
        ],
    );
    ma::<F>(p, r * r, r)
}

/// `e^(x + low)` for a `low` that `x` would round.
#[inline(always)]
fn exp_of<const F: bool>(x: f64, low: f64) -> f64 {
    let c = sel(x < -746.0, -746.0, x);
    let c = sel(c > 710.0, 710.0, c);
    let (n, r) = split_exp::<F>(c, low);
    // In two steps, since the power alone may be out of range.
    let h = (n * 0.5 + MAGIC) - MAGIC;
    (small_expm1::<F>(r) + 1.0) * two(h) * two(n - h)
}
#[inline(always)]
pub(super) fn exp<const F: bool>(x: f64) -> f64 {
    exp_of::<F>(x, 0.0)
}

#[inline(always)]
fn expm1<const F: bool>(x: f64) -> f64 {
    let c = sel(x < -40.0, -40.0, x);
    let c = sel(c > 709.0, 709.0, c);
    let (n, r) = split_exp::<F>(c, 0.0);
    let p = two(n);
    let y = ma::<F>(small_expm1::<F>(r), p, p - 1.0);
    // The first digits of a tiny `x` are its own, sign of 0 included.
    sel(x > 709.0, exp::<F>(x), sel(x == 0.0, x, y))
}

/// `ln(1 + x)` for `x` from 0 to 1.
#[inline(always)]
fn log1p_unit<const F: bool>(x: f64) -> f64 {
    let u = 1.0 + x;
    // What the sum lost, which is all of a tiny `x`.
    let lost = (x - (u - 1.0)) / u;
    let high = u > SQRT_2;
    let f = sel(high, u * 0.5, u) - 1.0;
    let e = sel(high, 1.0, 0.0);
    let s = f / (2.0 + f);
    let z = s * s;
    let r = z * poly::<F>(
        z,
        &[2. / 23., 2. / 21., 2. / 19., 2. / 17., 2. / 15., 2. / 13., 2. / 11., 2. / 9., 2. / 7., 2. / 5., 2. / 3.],
    );
    let half = 0.5 * f * f;
    let low = ma::<F>(s, half + r, ma::<F>(e, LN_2_LOW, lost));
    ma::<F>(e, LN_2_HIGH, f - (half - low))
}

#[inline(always)]
fn tanh<const F: bool>(x: f64) -> f64 {
    let a = x.abs();
    let e = expm1::<F>(2.0 * sel(a > 25.0, 25.0, a));
    (e / (e + 2.0)).copysign(x)
}

/// The quotients of `erfc` in FreeBSD's `s_erf.c`, for sizes below 0.84375, 1.25 and 1 / 0.35 and for the
/// rest, from the highest power down.
const ERFC_OVER: [[f64; 8]; 4] = [
    [
        0.0,
        0.0,
        0.0,
        -2.376_301_665_665_016_3e-5,
        -5.770_270_296_489_442e-3,
        -2.848_174_957_559_851e-2,
        -3.250_421_072_470_015e-1,
        1.283_791_670_955_125_6e-1,
    ],
    [
        0.0,
        -2.166_375_594_868_791e-3,
        3.547_830_432_561_823_6e-2,
        -1.108_946_942_823_966_8e-1,
        3.183_466_199_011_617_5e-1,
        -3.722_078_760_357_013e-1,
        4.148_561_186_837_483_3e-1,
        -2.362_118_560_752_659_4e-3,
    ],
    [
        -9.814_329_344_169_145,
        -8.128_743_550_630_66e1,
        -1.846_050_929_067_110_4e2,
        -1.623_966_694_625_734_7e2,
        -6.237_533_245_032_601e1,
        -1.055_862_622_532_329_1e1,
        -6.938_585_727_071_818e-1,
        -9.864_944_034_847_148e-3,
    ],
    [
        0.0,
        -4.835_191_916_086_514e2,
        -1.025_095_131_611_077_2e3,
        -6.375_664_433_683_896e2,
        -1.606_363_848_558_219_2e2,
        -1.775_795_491_775_475_2e1,
        -7.992_832_376_805_23e-1,
        -9.864_942_924_700_1e-3,
    ],
];
const ERFC_UNDER: [[f64; 9]; 4] = [
    [
        0.0,
        0.0,
        0.0,
        -3.960_228_278_775_368e-6,
        1.324_947_380_043_216_4e-4,
        5.081_306_281_875_766e-3,
        6.502_224_998_876_73e-2,
        3.979_172_239_591_553_5e-1,
        1.0,
    ],
    [
        0.0,
        0.0,
        1.198_449_984_679_910_7e-2,
        1.363_708_391_202_905e-2,
        1.261_712_198_087_616_4e-1,
        7.182_865_441_419_627e-2,
        5.403_979_177_021_71e-1,
        1.064_208_804_008_442_3e-1,
        1.0,
    ],
    [
        -6.042_441_521_485_81e-2,
        6.570_249_770_319_282,
        1.086_350_055_417_794_4e2,
        4.290_081_400_275_678_3e2,
        6.453_872_717_332_679e2,
        4.345_658_774_752_292_3e2,
        1.376_577_541_435_190_4e2,
        1.965_127_166_743_925_7e1,
        1.0,
    ],
    [
        0.0,
        -2.244_095_244_658_582e1,
        4.745_285_412_069_554e2,
        2.553_050_406_433_164_4e3,
        3.199_858_219_508_595_5e3,
        1.536_729_586_084_437e3,
        3.257_925_129_965_739e2,
        3.033_806_074_348_246e1,
        1.0,
    ],
];

/// `1 - erf(x)`, with full relative precision where it is small.
#[inline(always)]
fn erfc<const F: bool>(x: f64) -> f64 {
    /// `erf(1)` in few digits, which the second quotient corrects.
    const ERF_1: f64 = 8.450_629_115_104_675e-1;
    let a = x.abs();
    let a = sel(a > 28.0, 28.0, a);
    let (near, middle, far) = (a < 0.84375, a < 1.25, a < 1.0 / 0.35);
    let t = sel(near, a * a, sel(middle, a - 1.0, 1.0 / (a * a)));
    // The coefficients of the part where `x` is, chosen one by one so that the loop vectorizes.
    let pick = |c: [f64; 4]| sel(near, c[0], sel(middle, c[1], sel(far, c[2], c[3])));
    let mut over = pick(ERFC_OVER.map(|c| c[0]));
    let mut under = pick(ERFC_UNDER.map(|c| c[0]));
    let mut i = 1;
    while i < 8 {
        over = ma::<F>(over, t, pick([ERFC_OVER[0][i], ERFC_OVER[1][i], ERFC_OVER[2][i], ERFC_OVER[3][i]]));
        under = ma::<F>(under, t, pick([ERFC_UNDER[0][i], ERFC_UNDER[1][i], ERFC_UNDER[2][i], ERFC_UNDER[3][i]]));
        i += 1;
    }
    let q = over / ma::<F>(under, t, 1.0);
    let small = sel(x < 0.25, 1.0 - ma::<F>(x, q, x), 0.5 - ma::<F>(x, q, x - 0.5));
    // The square of the first half of the digits is exact.
    let z = f64::from_bits(a.to_bits() & 0xffff_ffff_0000_0000);
    let tail = exp_of::<F>(-z * z, (z - a) * (z + a) + (q - 0.5625)) / a;
    let y = sel(middle, 1.0 - ERF_1 - q, tail);
    sel(near, small, sel(x < 0.0, 2.0 - y, y))
}

/// `e^-|x|` and `1 / (1 + e^-|x|)`.
#[inline(always)]
fn logistic<const F: bool>(x: f64) -> (f64, f64) {
    let e = exp::<F>(-x.abs());
    (e, 1.0 / (1.0 + e))
}
#[inline(always)]
fn sigmoid<const F: bool>(x: f64) -> f64 {
    let (e, r) = logistic::<F>(x);
    sel(x > 0.0, 1.0, e) * r
}
#[inline(always)]
fn softplus<const F: bool>(x: f64) -> f64 {
    sel(x > 0.0, x, 0.0) + log1p_unit::<F>(exp::<F>(-x.abs()))
}

macro_rules! each {
    ($x:ident, $out:ident, |$v:ident| $e:expr) => {
        for (o, &$v) in $out.iter_mut().zip($x) {
            *o = $e;
        }
    };
}
macro_rules! both {
    ($x:ident, $g:ident, $out:ident, |$v:ident| $e:expr) => {
        for ((o, &$v), &g) in $out.iter_mut().zip($x).zip($g) {
            *o = g * $e;
        }
    };
}

#[inline(always)]
fn curve_row<const F: bool>(c: Curve, [k0, k1, k2]: [f64; 3], x: &[f64], out: &mut [f64]) {
    match c {
        Curve::Softplus => each!(x, out, |x| softplus::<F>(x)),
        Curve::SoftplusWith => each!(x, out, |x| {
            let z = k0 * x;
            sel(z > k1, x, softplus::<F>(z) * k2)
        }),
        Curve::Mish => each!(x, out, |x| {
            let e = exp::<F>(-x.abs());
            let n = sel(x > 0.0, 1.0 + 2.0 * e, e * (2.0 + e));
            x * (n / (n + sel(x > 0.0, 2.0 * e * e, 2.0)))
        }),
        Curve::LogSigmoid => each!(x, out, |x| sel(x < 0.0, x, 0.0) - log1p_unit::<F>(exp::<F>(-x.abs()))),
        Curve::Elu => each!(x, out, |x| sel(x > 0.0, k1 * x, k0 * expm1::<F>(k2 * x))),
        Curve::LeakyRelu => each!(x, out, |x| sel(x > 0.0, x, k0 * x)),
        Curve::HardSigmoid => each!(x, out, |x| {
            let y = k0 * x + k1;
            sel(y < 0.0, 0.0, sel(y > 1.0, 1.0, y))
        }),
        Curve::HardSwish => each!(x, out, |x| {
            let y = x * (1.0 / 6.0) + 0.5;
            x * sel(y < 0.0, 0.0, sel(y > 1.0, 1.0, y))
        }),
        Curve::Clamp => each!(x, out, |x| {
            let y = sel(x < k0, k0, x);
            sel(y > k1, k1, y)
        }),
        Curve::Threshold => each!(x, out, |x| sel(x <= k0, k1, x)),
        Curve::Shrink => {
            each!(x, out, |x| sel(x.abs() <= k0, 0.0, sel(x > 0.0, x - k1, sel(x < 0.0, x + k1, x))))
        }
        Curve::Softsign => each!(x, out, |x| x / (1.0 + x.abs())),
        Curve::Tanhshrink => each!(x, out, |x| x - tanh::<F>(x)),
        Curve::Silu => each!(x, out, |x| x * sigmoid::<F>(x)),
        Curve::Gelu => each!(x, out, |x| 0.5 * x * erfc::<F>(x * -FRAC_1_SQRT_2)),
        Curve::Trunc => each!(x, out, |x| x.trunc()),
        Curve::Ceil => each!(x, out, |x| x.ceil()),
        Curve::Sign => each!(x, out, |x| sel(x > 0.0, 1.0, sel(x < 0.0, -1.0, 0.0))),
        other => unreachable!("{other:?} is not in `VALUES`"),
    }
}
widest_fma!(curve_best, curve_row, (c: Curve, k: [f64; 3], x: &[f64], out: &mut [f64]));

const VALUES: [Curve; 18] = [
    Curve::Softplus,
    Curve::SoftplusWith,
    Curve::Mish,
    Curve::LogSigmoid,
    Curve::Elu,
    Curve::LeakyRelu,
    Curve::HardSigmoid,
    Curve::HardSwish,
    Curve::Clamp,
    Curve::Threshold,
    Curve::Shrink,
    Curve::Softsign,
    Curve::Tanhshrink,
    Curve::Silu,
    Curve::Gelu,
    Curve::Trunc,
    Curve::Ceil,
    Curve::Sign,
];

#[inline(always)]
fn slope_row<const F: bool>(c: Curve, [k0, k1, k2]: [f64; 3], x: &[f64], g: &[f64], out: &mut [f64]) {
    let one = |yes: bool| sel(yes, 1.0, 0.0);
    match c {
        Curve::SoftplusSlope => both!(x, g, out, |x| sigmoid::<F>(x)),
        Curve::SoftplusWithSlope => both!(x, g, out, |x| {
            let z = k0 * x;
            sel(z > k1, 1.0, sigmoid::<F>(z))
        }),
        Curve::MishSlope => both!(x, g, out, |x| {
            let e = exp::<F>(-x.abs());
            let n = 1.0 + 2.0 * e;
            let d = n + 2.0 * e * e;
            let h = 2.0 + e * (2.0 + e);
            let p = (4.0 + 4.0 * x) + e * ((6.0 + 4.0 * x) + e * (4.0 + e));
            sel(x > 0.0, n / d + x * (4.0 * e * e * (1.0 + e) / (d * d)), e * (p / (h * h)))
        }),
        Curve::LogSigmoidSlope => both!(x, g, out, |x| sigmoid::<F>(-x)),
        Curve::EluSlope => both!(x, g, out, |x| sel(x > 0.0, k1, k0 * k2 * exp::<F>(k2 * x))),
        Curve::LeakyReluSlope => both!(x, g, out, |x| sel(x > 0.0, 1.0, k0)),
        Curve::HardSigmoidSlope => both!(x, g, out, |x| {
            let y = k0 * x + k1;
            sel((y > 0.0) & (y < 1.0), k0, 0.0)
        }),
        Curve::HardSwishSlope => {
            both!(x, g, out, |x| sel(x <= -3.0, 0.0, sel(x >= 3.0, 1.0, x * (1.0 / 3.0) + 0.5)))
        }
        Curve::ClampSlope => both!(x, g, out, |x| one((x > k0) & (x < k1))),
        Curve::ThresholdSlope => both!(x, g, out, |x| one(x > k0)),
        Curve::ShrinkSlope => both!(x, g, out, |x| sel(x.abs() <= k0, 0.0, 1.0)),
        Curve::SoftsignSlope => both!(x, g, out, |x| {
            let r = 1.0 / (1.0 + x.abs());
            r * r
        }),
        Curve::TanhshrinkSlope => both!(x, g, out, |x| {
            let t = tanh::<F>(x);
            t * t
        }),
        Curve::SiluSlope => both!(x, g, out, |x| {
            let (e, r) = logistic::<F>(x);
            sel(x > 0.0, 1.0, e) * r + x * (e * r * r)
        }),
        Curve::GeluSlope => both!(x, g, out, |x| {
            let density = 0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * exp::<F>(-0.5 * x * x);
            0.5 * erfc::<F>(x * -FRAC_1_SQRT_2) + x * density
        }),
        Curve::GeluTanhSlope => both!(x, g, out, |x| {
            const A: f64 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
            const B: f64 = 0.044715;
            let t = tanh::<F>(A * (x + B * x * x * x));
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * A * (1.0 + 3.0 * B * x * x)
        }),
        Curve::ReluSlope => both!(x, g, out, |x| one(x > 0.0)),
        Curve::SigmoidSlope => both!(x, g, out, |x| {
            let (e, r) = logistic::<F>(x);
            e * r * r
        }),
        Curve::TanhSlope => both!(x, g, out, |x| {
            let (e, r) = logistic::<F>(2.0 * x);
            4.0 * e * r * r
        }),
        Curve::ErfSlope => both!(x, g, out, |x| FRAC_2_SQRT_PI * exp::<F>(-x * x)),
        Curve::SignSlope => both!(x, g, out, |x| sel(x > 0.0, 1.0, sel(x < 0.0, -1.0, 0.0))),
        Curve::Log1pSlope => both!(x, g, out, |x| 1.0 / (1.0 + x)),
        Curve::Expm1Slope => both!(x, g, out, |x| exp::<F>(x)),
        // The functions of the standard library, one by one.
        Curve::SinSlope => both!(x, g, out, |x| x.cos()),
        Curve::CosSlope => both!(x, g, out, |x| -x.sin()),
        Curve::TanSlope => both!(x, g, out, |x| 1.0 + x.tan() * x.tan()),
        Curve::SinhSlope => both!(x, g, out, |x| x.cosh()),
        Curve::CoshSlope => both!(x, g, out, |x| x.sinh()),
        Curve::AsinSlope => both!(x, g, out, |x| 1.0 / ((1.0 + x) * (1.0 - x)).sqrt()),
        Curve::AcosSlope => both!(x, g, out, |x| -1.0 / ((1.0 + x) * (1.0 - x)).sqrt()),
        Curve::AtanSlope => both!(x, g, out, |x| 1.0 / (1.0 + x * x)),
        // The square overflows where the 1 no longer counts.
        Curve::AsinhSlope => both!(x, g, out, |x| {
            let a = x.abs();
            1.0 / sel(a > 1e10, a, (a * a + 1.0).sqrt())
        }),
        Curve::AcoshSlope => both!(x, g, out, |x| 1.0 / (x - 1.0).sqrt() / (x + 1.0).sqrt()),
        Curve::AtanhSlope => both!(x, g, out, |x| 1.0 / ((1.0 + x) * (1.0 - x))),
        other => unreachable!("{other:?} is no slope"),
    }
}
widest_fma!(slope_best, slope_row, (c: Curve, k: [f64; 3], x: &[f64], g: &[f64], out: &mut [f64]));

/// The curve `c` of every element of an `F64` buffer, and by the gradient `g` for a slope. `None` for those
/// that `cpu_wide.rs` computes with the standard library.
pub(crate) fn curve(c: Curve, k: [f64; 3], a: &Buf, g: Option<&Buf>, len: usize) -> Option<Buf> {
    if g.is_none() && !VALUES.contains(&c) {
        return None;
    }
    let _span = host("curve in 64 bits");
    let a = wide::read::<f64>(a, len);
    let g = g.map(|g| wide::read::<f64>(g, len));
    Some(wide::write(len, |out| {
        for_rows(out, 1, |s, o| {
            let x = &a[s..s + o.len()];
            match &g {
                Some(g) => slope_best(c, k, x, &g[s..s + o.len()], o),
                None => curve_best(c, k, x, o),
            }
        })
    }))
}

/// [`Backend::pair`] of `F64` buffers for the activations of two tensors, and `None` for the others.
pub(crate) fn pair(f: Pair, ab: [&Buf; 2], shape: &[usize], sa: &[usize], sb: &[usize]) -> Option<Buf> {
    let sigmoid = |y: f64| {
        let e = (-y.abs()).exp();
        if y > 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) }
    };
    let _span = host("pair in 64 bits");
    Some(match f {
        Pair::Prelu => wide::zip(ab, shape, sa, sb, |x: f64, y| if x > 0.0 { x } else { y * x }),
        Pair::PreluWeight => wide::zip(ab, shape, sa, sb, |x: f64, y| if x > 0.0 { 0.0 } else { x * y }),
        Pair::Gate => wide::zip(ab, shape, sa, sb, move |x: f64, y| x * sigmoid(y)),
        Pair::LogAddExp => wide::zip(ab, shape, sa, sb, |x: f64, y| {
            let (hi, lo) = if x > y { (x, y) } else { (y, x) };
            if x == y { x + std::f64::consts::LN_2 } else { hi + (lo - hi).exp().ln_1p() }
        }),
        _ => return None,
    })
}
