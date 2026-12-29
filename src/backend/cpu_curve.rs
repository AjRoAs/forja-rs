//! Elementary functions on the CPU, written without branches so that the loops over them vectorize:
//! the [`Curve`]s, the [`Pair`]s and the [`Unary`] and [`Binary`] operations that would otherwise
//! call the C library once per element.
//!
//! The approximations are those of Cephes, within about 2 units in the last place, except where a
//! comment says more. Few arguments fall outside of what a formula covers (an angle above 1e5, a
//! power that is not of a positive number); a block that has one goes through the library.

use super::*;
use crate::backend::curve::{Bent, Curve, Pair};
use crate::backend::simd::widest_fma;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};

/// Elements computed at a time: few enough for the results to stay in the first cache until they are
/// written to memory.
pub(super) const BLOCK: usize = 1024;
/// Results of so many bytes do not fit in the caches together with what they are made of. They are written around them, which saves
/// reading the memory that is about to be overwritten: a third of the traffic of `y = f(x)`.
const STREAM: usize = 12 << 20;
/// The same for what is read and written together, where a loop knows it: a thread per core has a bit less than the 34 MiB
/// of caches of a Ryzen AI 9 HX 370.
const HELD: usize = 34 << 20;
/// After [`stream`], before other threads are told: orders those writes before the next ones.
#[inline]
pub(crate) fn settle() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every x86-64 has SSE, and it only orders writes.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
}

/// Copies `from` to `to` without bringing `to` to the cache.
#[inline]
pub(crate) fn stream(from: &[u8], to: &mut [u8]) {
    assert_eq!(from.len(), to.len());
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let head = to.as_ptr().align_offset(16).min(to.len());
        to[..head].copy_from_slice(&from[..head]);
        let end = head + (to.len() - head) / 16 * 16;
        for i in (head..end).step_by(16) {
            // SAFETY: 16 bytes from `i` are in both slices, `to` is aligned there, and every x86-64
            // has SSE2.
            unsafe {
                _mm_stream_si128(
                    to.as_mut_ptr().add(i).cast(),
                    _mm_loadu_si128(from.as_ptr().add(i).cast()),
                )
            };
        }
        to[end..].copy_from_slice(&from[end..]);
    }
    #[cfg(not(target_arch = "x86_64"))]
    to.copy_from_slice(from);
}

/// Calls `f(start, block)` over consecutive blocks of at most [`BLOCK`] elements of `out`, none with
/// parts of two rows of `row` unless that is 1. `f` writes all of a block.
pub(crate) fn for_blocks<T: Pod + Send>(
    out: &mut [T],
    row: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    for_blocks_worth(out, row, 0, f)
}

/// [`for_blocks`] of one row where reading `read` bytes takes longer than what is done with them.
pub(crate) fn for_blocks_reading<T: Pod + Send>(out: &mut [T], read: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let around = size_of_val(out) + read > HELD;
    for_blocks_around(out, 1, 0, around, f)
}

/// [`for_blocks`] where an element takes about `cost` picoseconds.
fn for_blocks_worth<T: Pod + Send>(
    out: &mut [T],
    row: usize,
    cost: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let around = size_of_val(out) >= STREAM;
    for_blocks_around(out, row, cost, around, f)
}

/// [`for_blocks_worth`] that writes around the caches or not.
fn for_blocks_around<T: Pod + Send>(
    out: &mut [T],
    row: usize,
    cost: usize,
    around: bool,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let around = around && cfg!(target_arch = "x86_64") && size_of::<T>() <= 4;
    for_rows_worth(out, row, cost, |start, chunk| {
        let mut near = [0.0f32; BLOCK];
        let line = if row == 1 { chunk.len() } else { row };
        for (l, line_out) in chunk.chunks_mut(line).enumerate() {
            for (i, block) in line_out.chunks_mut(BLOCK).enumerate() {
                let at = start + l * line + i * BLOCK;
                if around {
                    let near = &mut bytemuck::cast_slice_mut(&mut near)[..block.len()];
                    f(at, near);
                    stream(bytemuck::cast_slice(near), bytemuck::cast_slice_mut(block));
                } else {
                    f(at, block);
                }
            }
        }
        if around {
            settle();
        }
    });
}

// ---- elementary functions ----

/// `a * b + c`, with one rounding where the CPU has it.
#[inline(always)]
fn ma<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}
#[inline(always)]
fn mad<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn poly<const FMA: bool>(x: f32, c: &[f32]) -> f32 {
    let mut y = c[0];
    let mut i = 1;
    while i < c.len() {
        y = ma::<FMA>(y, x, c[i]);
        i += 1;
    }
    y
}
#[inline(always)]
fn poly64<const FMA: bool>(x: f64, c: &[f64]) -> f64 {
    let mut y = c[0];
    let mut i = 1;
    while i < c.len() {
        y = mad::<FMA>(y, x, c[i]);
        i += 1;
    }
    y
}

#[inline(always)]
fn sel(c: bool, a: f32, b: f32) -> f32 {
    if c { a } else { b }
}

/// Adding it rounds to an integer, which is then also in the low bits of the sum.
const MAGIC: f32 = 12_582_912.0;

/// `2^n` for `n` in `-126..=127`.
#[inline(always)]
fn two(n: i32) -> f32 {
    f32::from_bits((n.wrapping_add(127) as u32) << 23)
}

/// The power of 2 nearest to `e^x` and what is left of `x`, for `x` in `-104..=89`.
#[inline(always)]
fn split_exp<const F: bool>(x: f32) -> (i32, f32) {
    let t = ma::<F>(x, std::f32::consts::LOG2_E, MAGIC);
    let n = t - MAGIC;
    let r = ma::<F>(n, 2.121_944_4e-4, ma::<F>(n, -0.693_359_4, x));
    (t.to_bits().wrapping_sub(MAGIC.to_bits()) as i32, r)
}

/// `e^r - 1` for `|r| <= ln(2) / 2`.
#[inline(always)]
fn small_expm1<const F: bool>(r: f32) -> f32 {
    let p = poly::<F>(
        r,
        &[
            1.984_127e-4,
            1.388_888_9e-3,
            8.333_334e-3,
            4.166_666_8e-2,
            1.666_666_7e-1,
            0.5,
        ],
    );
    ma::<F>(p, r * r, r)
}

#[inline(always)]
pub(super) fn exp<const F: bool>(x: f32) -> f32 {
    let c = sel(x < -104.0, -104.0, x);
    let c = sel(c > 89.0, 89.0, c);
    let (n, r) = split_exp::<F>(c);
    // In two steps, since the power alone may be out of range.
    let h = n >> 1;
    (small_expm1::<F>(r) + 1.0) * two(h) * two(n.wrapping_sub(h))
}

#[inline(always)]
fn expm1<const F: bool>(x: f32) -> f32 {
    let c = sel(x < -20.0, -20.0, x);
    let c = sel(c > 87.0, 87.0, c);
    let (n, r) = split_exp::<F>(c);
    let p = two(n);
    let y = ma::<F>(small_expm1::<F>(r), p, p - 1.0);
    // The first digits of a tiny `x` are its own, sign of 0 included.
    sel(x > 87.0, exp::<F>(x), sel(x == 0.0, x, y))
}

/// For normal `x > 0`. Anything else, NaN included, gives some number.
#[inline(always)]
fn ln_normal<const F: bool>(x: f32) -> f32 {
    let bits = x.to_bits() as i32;
    let e = bits.wrapping_sub(0x3f35_04f3) >> 23;
    let m = f32::from_bits(bits.wrapping_sub(e << 23) as u32) - 1.0;
    let e = e as f32;
    let z = m * m;
    let p = poly::<F>(
        m,
        &[
            7.037_683_6e-2,
            -1.151_461e-1,
            1.167_699_9e-1,
            -1.242_014_1e-1,
            1.424_932_3e-1,
            -1.666_805_7e-1,
            2.000_071_5e-1,
            -2.499_999_4e-1,
            3.333_333e-1,
        ],
    );
    let y = ma::<F>(m * z, p, e * -2.121_944_4e-4);
    let y = ma::<F>(z, -0.5, y);
    ma::<F>(e, 0.693_359_4, m + y)
}

#[inline(always)]
fn ln<const F: bool>(x: f32) -> f32 {
    let tiny = x < f32::MIN_POSITIVE;
    let y = ln_normal::<F>(sel(tiny, x * 8_388_608.0, x)) - sel(tiny, 23.0 * LN_2, 0.0);
    let y = sel(x == 0.0, f32::NEG_INFINITY, y);
    let y = sel(x < 0.0, f32::NAN, y);
    sel((x == f32::INFINITY) | x.is_nan(), x, y)
}

#[inline(always)]
fn log1p<const F: bool>(x: f32) -> f32 {
    let u = 1.0 + x;
    // What the sum lost, which is all of a tiny `x`.
    let lost = (x - (u - 1.0)) / u;
    let y = ln_normal::<F>(u) + sel(x < 1e8, lost, 0.0);
    let y = sel(x == -1.0, f32::NEG_INFINITY, y);
    let y = sel(x < -1.0, f32::NAN, y);
    sel((x == 0.0) | (x == f32::INFINITY) | x.is_nan(), x, y)
}

#[inline(always)]
fn tanh<const F: bool>(x: f32) -> f32 {
    let a = x.abs();
    let e = expm1::<F>(2.0 * sel(a > 10.0, 10.0, a));
    (e / (e + 2.0)).copysign(x)
}

/// Sine and cosine for `|x| <= ANGLE`.
#[inline(always)]
fn sin_cos<const F: bool>(x: f32) -> (f32, f32) {
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    let x = f64::from(x);
    let t = mad::<F>(x, std::f64::consts::FRAC_2_PI, MAGIC);
    let r = mad::<F>(t - MAGIC, -std::f64::consts::FRAC_PI_2, x) as f32;
    let q = t.to_bits() as u32;
    let z = r * r;
    let s = ma::<F>(
        r * z,
        poly::<F>(z, &[-1.951_529_6e-4, 8.332_161e-3, -1.666_665_5e-1]),
        r,
    );
    let c = poly::<F>(z, &[2.443_315_7e-5, -1.388_731_6e-3, 4.166_664_6e-2]);
    let c = ma::<F>(z * z, c, ma::<F>(z, -0.5, 1.0));
    let (a, b) = if q & 1 == 0 { (s, c) } else { (c, s) };
    let sign = |y: f32, flip: u32| f32::from_bits(y.to_bits() ^ (flip & 2) << 30);
    (sign(a, q), sign(b, q.wrapping_add(1)))
}
const ANGLE: f32 = 1e5;

/// `asin(a) - a` for `0 <= a <= 0.5`.
#[inline(always)]
fn asin_rest<const F: bool>(a: f32) -> f32 {
    let z = a * a;
    a * z
        * poly::<F>(
            z,
            &[
                4.216_32e-2,
                2.418_131e-2,
                4.547_002_6e-2,
                7.495_300_3e-2,
                1.666_675_2e-1,
            ],
        )
}

#[inline(always)]
fn asin<const F: bool>(x: f32) -> f32 {
    let a = x.abs();
    let far = a > 0.5;
    let t = sel(far, (0.5 * (1.0 - a)).sqrt(), a);
    let y = t + asin_rest::<F>(t);
    sel(far, FRAC_PI_2 - 2.0 * y, y).copysign(x)
}

#[inline(always)]
fn acos<const F: bool>(x: f32) -> f32 {
    let a = x.abs();
    let far = a > 0.5;
    let t = sel(far, (0.5 * (1.0 - a)).sqrt(), a);
    let y = t + asin_rest::<F>(t);
    let beyond = sel(x > 0.0, 2.0 * y, PI - 2.0 * y);
    sel(far, beyond, FRAC_PI_2 - y.copysign(x))
}

/// The angle of the point `(1, t)` for `0 <= t <= 1`.
#[inline(always)]
fn atan_unit<const F: bool>(t: f32) -> f32 {
    let far = t > 0.414_213_57;
    let t = sel(far, (t - 1.0) / (t + 1.0), t);
    let z = t * t;
    let p = poly::<F>(
        z,
        &[
            8.053_744_5e-2,
            -1.387_768_6e-1,
            1.997_771_1e-1,
            -3.333_295e-1,
        ],
    );
    ma::<F>(p * z, t, t) + sel(far, FRAC_PI_4, 0.0)
}

#[inline(always)]
fn atan2<const F: bool>(y: f32, x: f32) -> f32 {
    let (ay, ax) = (y.abs(), x.abs());
    let (hi, lo) = if ay > ax { (ay, ax) } else { (ax, ay) };
    let t = sel(lo == 0.0, 0.0, sel(lo == f32::INFINITY, 1.0, lo / hi));
    let r = atan_unit::<F>(t);
    let r = sel(ay > ax, FRAC_PI_2 - r, r);
    let r = sel(x.is_sign_negative(), PI - r, r);
    sel(x.is_nan() || y.is_nan(), f32::NAN, r.copysign(y))
}

/// `sinh` and `cosh` of `|x|`, the first for 1 and above.
#[inline(always)]
fn hyperbolic<const F: bool>(x: f32) -> (f32, f32) {
    // Halves of the exponent, so that it overflows only where the result does.
    let h = exp::<F>(x.abs() * 0.5);
    let (large, small) = (0.5 * h * h, 0.5 / h / h);
    (large - small, large + small)
}

#[inline(always)]
fn sinh<const F: bool>(x: f32) -> f32 {
    let z = x * x;
    let near = ma::<F>(
        x * z,
        poly::<F>(
            z,
            &[2.755_731_9e-6, 1.984_127e-4, 8.333_334e-3, 1.666_666_7e-1],
        ),
        x,
    );
    sel(x.abs() < 1.0, near, hyperbolic::<F>(x).0.copysign(x))
}

#[inline(always)]
fn asinh<const F: bool>(x: f32) -> f32 {
    let a = x.abs();
    let s = a * a;
    // The square overflows long before the logarithm matters.
    let near = log1p::<F>(a + s / ((s + 1.0).sqrt() + 1.0));
    sel(a > 1e4, ln::<F>(a) + LN_2, near).copysign(x)
}

#[inline(always)]
fn acosh<const F: bool>(x: f32) -> f32 {
    let t = x - 1.0;
    let near = log1p::<F>(t + (t * (t + 2.0)).sqrt());
    sel(x < 1.0, f32::NAN, sel(x > 1e4, ln::<F>(x) + LN_2, near))
}

#[inline(always)]
fn atanh<const F: bool>(x: f32) -> f32 {
    let a = x.abs();
    let y = 0.5 * log1p::<F>(2.0 * a / (1.0 - a));
    sel(a > 1.0, f32::NAN, y).copysign(x)
}

/// `1 - erf(z)` for `z >= 0`, with full relative precision where it is small. Shaders use the same
/// formula.
#[inline(always)]
fn erfc_positive<const F: bool>(z: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.5 * z);
    t * exp::<F>(poly::<F>(t, &ERFC) - z * z)
}

#[inline(always)]
fn erfc<const F: bool>(x: f32) -> f32 {
    let y = erfc_positive::<F>(x.abs());
    // An infinity would leave the difference of two.
    let y = sel(x.abs() == f32::INFINITY, 0.0, y);
    sel(x >= 0.0, y, 2.0 - y)
}

/// To about 1e-7: a Taylor series near 0, where relative precision matters, and `1 - erfc` beyond.
#[inline(always)]
fn erf<const F: bool>(x: f32) -> f32 {
    let z = x * x;
    let near = x * ma::<F>(
        poly::<F>(z, &ERF_SMALL),
        z,
        std::f32::consts::FRAC_2_SQRT_PI,
    );
    let far = sel(x.abs() > 6.0, 1.0, 1.0 - erfc_positive::<F>(x.abs()));
    sel(x.is_nan(), x, sel(x.abs() < 0.5, near, far.copysign(x)))
}

#[inline(always)]
fn gelu_tanh<const F: bool>(x: f32) -> f32 {
    tanh::<F>(GELU_A * (x + GELU_B * x * x * x))
}

/// `x^y` by the C library. That of Windows gives 0 for some results that are subnormal, but not in `f64`.
#[inline(always)]
fn library_power(x: f32, y: f32) -> f32 {
    if cfg!(windows) { f64::from(x).powf(f64::from(y)) as f32 } else { x.powf(y) }
}

/// `x^y` for positive `x` that are normal numbers, through `f64`: rounded as the C library in all but
/// a few in a million.
#[inline(always)]
fn power<const F: bool>(x: f32, y: f32) -> f32 {
    let bits = x.to_bits() as i32;
    let e = bits.wrapping_sub(0x3f35_04f3) >> 23;
    let m = f64::from(f32::from_bits(bits.wrapping_sub(e << 23) as u32));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let p = poly64::<F>(
        z,
        &[
            1. / 15.,
            1. / 13.,
            1. / 11.,
            1. / 9.,
            1. / 7.,
            1. / 5.,
            1. / 3.,
            1.,
        ],
    );
    let log = mad::<F>(f64::from(e), std::f64::consts::LN_2, 2.0 * s * p);
    let t = f64::from(y) * log;
    // Far enough for the result to be 0 or infinite.
    let t = if t < -110.0 { -110.0 } else { t };
    let t = if t > 90.0 { 90.0 } else { t };
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    let n = mad::<F>(t, std::f64::consts::LOG2_E, MAGIC);
    let r = mad::<F>(n - MAGIC, -std::f64::consts::LN_2, t);
    let c = [
        1. / 362_880.,
        1. / 40_320.,
        1. / 5040.,
        1. / 720.,
        1. / 120.,
        1. / 24.,
        1. / 6.,
        0.5,
        1.,
        1.,
    ];
    let scale = f64::from_bits(n.to_bits().wrapping_sub(MAGIC.to_bits()).wrapping_add(1023) << 52);
    (poly64::<F>(r, &c) * scale) as f32
}

/// The remainder of the division truncated toward zero, for quotients below 2^28 and `y` other
/// than 0: exact, since the product has less than 53 bits.
#[inline(always)]
fn small_rem<const F: bool>(x: f32, y: f32) -> f32 {
    let (a, b) = (f64::from(x.abs()), f64::from(y.abs()));
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    let q = (a / b + MAGIC) - MAGIC;
    let r = mad::<F>(-q, b, a);
    ((if r < 0.0 { r + b } else { r }) as f32).copysign(x)
}

// ---- loops ----

/// `out = f(x)` for every element.
macro_rules! each {
    ($x:ident, $out:ident, |$v:ident| $e:expr) => {
        for (o, &$v) in $out.iter_mut().zip($x) {
            *o = $e;
        }
    };
}
/// `out = f(x, y)` for every element.
macro_rules! both {
    ($x:ident, $y:ident, $out:ident, |$v:ident, $w:ident| $e:expr) => {
        for ((o, &$v), &$w) in $out.iter_mut().zip($x).zip($y) {
            *o = $e;
        }
    };
}

#[inline(always)]
fn unary_row<const F: bool>(op: Unary, x: &[f32], out: &mut [f32]) {
    let near = |x: &[f32]| x.iter().fold(true, |all, v| all & (v.abs() <= ANGLE));
    match op {
        Unary::Neg => each!(x, out, |x| -x),
        Unary::Exp => each!(x, out, |x| exp::<F>(x)),
        Unary::Ln => each!(x, out, |x| ln::<F>(x)),
        Unary::Sqrt => each!(x, out, |x| x.sqrt()),
        Unary::Abs => each!(x, out, |x| x.abs()),
        Unary::Tanh => each!(x, out, |x| tanh::<F>(x)),
        Unary::Sigmoid => each!(x, out, |x| {
            let (e, r) = logistic::<F>(x);
            sel(x > 0.0, 1.0, e) * r
        }),
        Unary::Relu => each!(x, out, |x| sel(x <= 0.0, 0.0, x)),
        Unary::Step => each!(x, out, |x| sel(x > 0.0, 1.0, 0.0)),
        Unary::Gelu => each!(x, out, |x| 0.5 * x * (1.0 + gelu_tanh::<F>(x))),
        Unary::GeluGrad => each!(x, out, |x| gelu_tanh_slope::<F>(x)),
        Unary::AddScalar(c) => each!(x, out, |x| x + c),
        Unary::MulScalar(c) => each!(x, out, |x| x * c),
        Unary::PowScalar(c) => {
            if normal(x) && c.is_finite() {
                each!(x, out, |x| power::<F>(x, c));
            } else {
                each!(x, out, |x| library_power(x, c));
            }
        }
        Unary::Sin if near(x) => each!(x, out, |x| sin_cos::<F>(x).0),
        Unary::Sin => each!(x, out, |x| x.sin()),
        Unary::Cos if near(x) => each!(x, out, |x| sin_cos::<F>(x).1),
        Unary::Cos => each!(x, out, |x| x.cos()),
        Unary::Erf => each!(x, out, |x| erf::<F>(x)),
        Unary::Erfc => each!(x, out, |x| erfc::<F>(x)),
        Unary::Floor => each!(x, out, |x| x.floor()),
    }
}
widest_fma!(pub(super) unary_best, unary_row, (op: Unary, x: &[f32], out: &mut [f32]));

#[inline(always)]
fn gelu_tanh_slope<const F: bool>(x: f32) -> f32 {
    let t = gelu_tanh::<F>(x);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_A * (1.0 + 3.0 * GELU_B * x * x)
}

/// Whether all are positive, finite and not subnormal.
#[inline(always)]
fn normal(x: &[f32]) -> bool {
    x.iter().fold(true, |all, &v| {
        all & (f32::MIN_POSITIVE..=f32::MAX).contains(&v)
    })
}

/// `e^-|x|` and `1 / (1 + e^-|x|)`.
#[inline(always)]
fn logistic<const F: bool>(x: f32) -> (f32, f32) {
    let e = exp::<F>(-x.abs());
    (e, 1.0 / (1.0 + e))
}

#[inline(always)]
fn curve_row<const F: bool>(c: Bent, x: &[f32], out: &mut [f32]) {
    let [k0, k1, k2] = c.k;
    match c.curve {
        Curve::Softplus => each!(x, out, |x| sel(x > 0.0, x, 0.0)
            + log1p::<F>(exp::<F>(-x.abs()))),
        Curve::SoftplusWith => each!(x, out, |x| {
            let z = k0 * x;
            let y = (sel(z > 0.0, z, 0.0) + log1p::<F>(exp::<F>(-z.abs()))) * k2;
            sel(z > k1, x, y)
        }),
        Curve::Mish => each!(x, out, |x| {
            let e = exp::<F>(-x.abs());
            let n = sel(x > 0.0, 1.0 + 2.0 * e, e * (2.0 + e));
            x * (n / (n + sel(x > 0.0, 2.0 * e * e, 2.0)))
        }),
        Curve::LogSigmoid => each!(x, out, |x| sel(x < 0.0, x, 0.0)
            - log1p::<F>(exp::<F>(-x.abs()))),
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
        Curve::Shrink => each!(x, out, |x| {
            sel(
                x.abs() <= k0,
                0.0,
                sel(x > 0.0, x - k1, sel(x < 0.0, x + k1, x)),
            )
        }),
        Curve::Softsign => each!(x, out, |x| x / (1.0 + x.abs())),
        Curve::Tanhshrink => each!(x, out, |x| x - tanh::<F>(x)),
        Curve::Silu => each!(x, out, |x| {
            let (e, r) = logistic::<F>(x);
            x * (sel(x > 0.0, 1.0, e) * r)
        }),
        Curve::Gelu => each!(x, out, |x| 0.5
            * x
            * erfc::<F>(x * -std::f32::consts::FRAC_1_SQRT_2)),
        Curve::Round => each!(x, out, |x| {
            // Adding 2^23 rounds to an integer, halves to even.
            let a = x.abs();
            sel(a < 8_388_608.0, (a + 8_388_608.0) - 8_388_608.0, a).copysign(x)
        }),
        Curve::Trunc => each!(x, out, |x| x.trunc()),
        Curve::Ceil => each!(x, out, |x| x.ceil()),
        Curve::Sign => each!(x, out, |x| sel(x > 0.0, 1.0, sel(x < 0.0, -1.0, 0.0))),
        Curve::Log1p => each!(x, out, |x| log1p::<F>(x)),
        Curve::Expm1 => each!(x, out, |x| expm1::<F>(x)),
        Curve::Tan => {
            if x.iter().fold(true, |all, v| all & (v.abs() <= ANGLE)) {
                each!(x, out, |x| {
                    let (s, c) = sin_cos::<F>(x);
                    s / c
                });
            } else {
                each!(x, out, |x| x.tan());
            }
        }
        Curve::Asin => each!(x, out, |x| asin::<F>(x)),
        Curve::Acos => each!(x, out, |x| acos::<F>(x)),
        Curve::Atan => each!(x, out, |x| atan2::<F>(x, 1.0)),
        Curve::Sinh => each!(x, out, |x| sinh::<F>(x)),
        Curve::Cosh => each!(x, out, |x| hyperbolic::<F>(x).1),
        Curve::Asinh => each!(x, out, |x| asinh::<F>(x)),
        Curve::Acosh => each!(x, out, |x| acosh::<F>(x)),
        Curve::Atanh => each!(x, out, |x| atanh::<F>(x)),
        slope => unreachable!("{slope:?} without a gradient"),
    }
}
widest_fma!(pub(super) curve_best, curve_row, (c: Bent, x: &[f32], out: &mut [f32]));

#[inline(always)]
fn slope_row<const F: bool>(c: Bent, x: &[f32], g: &[f32], out: &mut [f32]) {
    let [k0, k1, k2] = c.k;
    match c.curve {
        Curve::SoftplusSlope => both!(x, g, out, |x, g| {
            let (e, r) = logistic::<F>(x);
            g * (sel(x > 0.0, 1.0, e) * r)
        }),
        Curve::SoftplusWithSlope => both!(x, g, out, |x, g| {
            let z = k0 * x;
            let (e, r) = logistic::<F>(z);
            g * sel(z > k1, 1.0, sel(z > 0.0, 1.0, e) * r)
        }),
        Curve::Log1pSlope => both!(x, g, out, |x, g| g / (1.0 + x)),
        Curve::Expm1Slope => both!(x, g, out, |x, g| g * exp::<F>(x)),
        Curve::MishSlope => both!(x, g, out, |x, g| {
            let e = exp::<F>(-x.abs());
            let n = 1.0 + 2.0 * e;
            let d = n + 2.0 * e * e;
            let h = 2.0 + e * (2.0 + e);
            let p = (4.0 + 4.0 * x) + e * ((6.0 + 4.0 * x) + e * (4.0 + e));
            g * sel(
                x > 0.0,
                n / d + x * (4.0 * e * e * (1.0 + e) / (d * d)),
                e * (p / (h * h)),
            )
        }),
        Curve::LogSigmoidSlope => both!(x, g, out, |x, g| {
            let (e, r) = logistic::<F>(x);
            g * (sel(x > 0.0, e, 1.0) * r)
        }),
        Curve::EluSlope => both!(x, g, out, |x, g| g * sel(
            x > 0.0,
            k1,
            k0 * k2 * exp::<F>(k2 * x)
        )),
        Curve::LeakyReluSlope => both!(x, g, out, |x, g| g * sel(x > 0.0, 1.0, k0)),
        Curve::HardSigmoidSlope => both!(x, g, out, |x, g| {
            let y = k0 * x + k1;
            g * sel((y > 0.0) & (y < 1.0), k0, 0.0)
        }),
        Curve::HardSwishSlope => {
            both!(x, g, out, |x, g| g * sel(
                x <= -3.0,
                0.0,
                sel(x >= 3.0, 1.0, x * (1.0 / 3.0) + 0.5)
            ))
        }
        Curve::ClampSlope => both!(x, g, out, |x, g| g * sel((x > k0) & (x < k1), 1.0, 0.0)),
        Curve::ThresholdSlope => both!(x, g, out, |x, g| g * sel(x > k0, 1.0, 0.0)),
        Curve::ShrinkSlope => both!(x, g, out, |x, g| g * sel(x.abs() <= k0, 0.0, 1.0)),
        Curve::SoftsignSlope => both!(x, g, out, |x, g| {
            let r = 1.0 / (1.0 + x.abs());
            g * (r * r)
        }),
        Curve::TanhshrinkSlope => both!(x, g, out, |x, g| {
            let t = tanh::<F>(x);
            g * (t * t)
        }),
        Curve::SiluSlope => both!(x, g, out, |x, g| {
            let (e, r) = logistic::<F>(x);
            g * (sel(x > 0.0, 1.0, e) * r + x * (e * r * r))
        }),
        Curve::GeluSlope => both!(x, g, out, |x, g| {
            let half = 0.5 * erfc::<F>(x * -std::f32::consts::FRAC_1_SQRT_2);
            g * (half + x * (0.398_942_3 * exp::<F>(-0.5 * x * x)))
        }),
        Curve::GeluTanhSlope => both!(x, g, out, |x, g| g * gelu_tanh_slope::<F>(x)),
        Curve::ReluSlope => both!(x, g, out, |x, g| g * sel(x > 0.0, 1.0, 0.0)),
        Curve::SigmoidSlope => both!(x, g, out, |x, g| {
            let (e, r) = logistic::<F>(x);
            g * (e * r * r)
        }),
        Curve::TanhSlope => both!(x, g, out, |x, g| {
            let (e, r) = logistic::<F>(2.0 * x);
            g * (4.0 * e * r * r)
        }),
        Curve::SinSlope | Curve::CosSlope | Curve::TanSlope => {
            let near = x.iter().fold(true, |all, v| all & (v.abs() <= ANGLE));
            match c.curve {
                Curve::SinSlope if near => both!(x, g, out, |x, g| g * sin_cos::<F>(x).1),
                Curve::SinSlope => both!(x, g, out, |x, g| g * x.cos()),
                Curve::CosSlope if near => both!(x, g, out, |x, g| -g * sin_cos::<F>(x).0),
                Curve::CosSlope => both!(x, g, out, |x, g| -g * x.sin()),
                _ if near => both!(x, g, out, |x, g| {
                    let (s, c) = sin_cos::<F>(x);
                    g * (1.0 + (s / c) * (s / c))
                }),
                _ => both!(x, g, out, |x, g| {
                    let t = x.tan();
                    g * (1.0 + t * t)
                }),
            }
        }
        Curve::ErfSlope => {
            both!(x, g, out, |x, g| g
                * (std::f32::consts::FRAC_2_SQRT_PI * exp::<F>(-x * x)))
        }
        Curve::SignSlope => both!(x, g, out, |x, g| g * sel(
            x > 0.0,
            1.0,
            sel(x < 0.0, -1.0, 0.0)
        )),
        Curve::AsinSlope => both!(x, g, out, |x, g| g / ((1.0 + x) * (1.0 - x)).sqrt()),
        Curve::AcosSlope => both!(x, g, out, |x, g| -g / ((1.0 + x) * (1.0 - x)).sqrt()),
        Curve::AtanSlope => both!(x, g, out, |x, g| g / (1.0 + x * x)),
        Curve::SinhSlope => both!(x, g, out, |x, g| g * hyperbolic::<F>(x).1),
        Curve::CoshSlope => both!(x, g, out, |x, g| g * sinh::<F>(x)),
        Curve::AsinhSlope => both!(x, g, out, |x, g| {
            let a = x.abs();
            g / sel(a > 1e6, a, (a * a + 1.0).sqrt())
        }),
        Curve::AcoshSlope => both!(x, g, out, |x, g| g / (x - 1.0).sqrt() / (x + 1.0).sqrt()),
        Curve::AtanhSlope => both!(x, g, out, |x, g| g / ((1.0 + x) * (1.0 - x))),
        value => unreachable!("{value:?} is no slope"),
    }
}
widest_fma!(pub(super) slope_best, slope_row, (c: Bent, x: &[f32], g: &[f32], out: &mut [f32]));

/// The functions of two numbers that take more than an instruction.
#[derive(Clone, Copy)]
enum Two {
    Pow,
    Rem,
    Atan2,
    Pair(Pair),
}

#[inline(always)]
fn two_row<const F: bool>(f: Two, x: &[f32], y: &[f32], out: &mut [f32]) {
    // Whether every remainder is one of `small_rem`. A NaN is not.
    let small = |x: &[f32], y: &[f32]| {
        (x.iter().zip(y)).fold(true, |all, (&x, &y)| {
            all & (x.abs() <= y.abs() * 2.0e8) & (y.abs() <= 1e30) & (y != 0.0)
        })
    };
    match f {
        Two::Pow => {
            let whole = y.iter().fold(true, |all, v| all & (v.abs() <= f32::MAX));
            if whole && normal(x) {
                both!(x, y, out, |x, y| power::<F>(x, y));
            } else {
                both!(x, y, out, |x, y| library_power(x, y));
            }
        }
        Two::Atan2 => both!(x, y, out, |x, y| atan2::<F>(x, y)),
        Two::Rem if small(x, y) => both!(x, y, out, |x, y| small_rem::<F>(x, y)),
        Two::Rem => both!(x, y, out, |x, y| x % y),
        Two::Pair(Pair::Remainder) => {
            if small(x, y) {
                both!(x, y, out, |x, y| {
                    let r = small_rem::<F>(x, y);
                    sel((r != 0.0) & ((r < 0.0) != (y < 0.0)), r + y, r)
                });
            } else {
                both!(x, y, out, |x, y| {
                    let r = x % y;
                    sel((r != 0.0) & ((r < 0.0) != (y < 0.0)), r + y, r)
                });
            }
        }
        Two::Pair(Pair::DivTrunc) => both!(x, y, out, |x, y| (x / y).trunc()),
        Two::Pair(Pair::Hypot) => both!(x, y, out, |x, y| {
            let (a, b) = (f64::from(x), f64::from(y));
            let r = (a * a + b * b).sqrt() as f32;
            // Infinite even next to NaN, as in C.
            sel(
                (x.abs() == f32::INFINITY) | (y.abs() == f32::INFINITY),
                f32::INFINITY,
                r,
            )
        }),
        Two::Pair(Pair::LogAddExp) => both!(x, y, out, |x, y| {
            let (hi, lo) = if x > y { (x, y) } else { (y, x) };
            sel(x == y, x + LN_2, hi + log1p::<F>(exp::<F>(lo - hi)))
        }),
        Two::Pair(Pair::Prelu) => both!(x, y, out, |x, y| sel(x > 0.0, x, y * x)),
        Two::Pair(Pair::PreluWeight) => both!(x, y, out, |x, y| sel(x > 0.0, 0.0, x * y)),
        Two::Pair(Pair::Gate) => both!(x, y, out, |x, y| {
            let (e, r) = logistic::<F>(y);
            x * (sel(y > 0.0, 1.0, e) * r)
        }),
    }
}
widest_fma!(two_best, two_row, (f: Two, x: &[f32], y: &[f32], out: &mut [f32]));

/// To half precision, 16 numbers at a time where the CPU can: `half` takes 8.
pub(super) fn to_half(x: &[f32], out: &mut [f16]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        #[target_feature(enable = "avx512f")]
        fn wide(x: &[[f32; 16]], out: &mut [[f16; 16]]) {
            use std::arch::x86_64::*;
            for (x, o) in x.iter().zip(out) {
                // SAFETY: both arrays have the size of what is read and written.
                unsafe {
                    let y =
                        _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm512_loadu_ps(x.as_ptr()));
                    _mm256_storeu_si256(o.as_mut_ptr().cast(), y);
                }
            }
        }
        let ((x, x_rest), (out, out_rest)) = (x.as_chunks(), out.as_chunks_mut());
        // SAFETY: the CPU has the instruction set.
        unsafe { wide(x, out) };
        return out_rest.convert_from_f32_slice(x_rest);
    }
    out.convert_from_f32_slice(x)
}

// ---- what the backend calls ----

/// Picoseconds for an element of most functions here.
const CURVE: usize = 600;

/// `f(x, y)` for blocks of the operand and of the result.
fn one(a: Source, cost: usize, f: impl Fn(&[f32], &mut [f32]) + Sync) -> Buf {
    match a {
        Source::Dense(a) => typed(a.len(), |out| {
            for_blocks_worth(out, 1, cost, |s, c| f(&a[s..s + c.len()], c))
        }),
        // An expanded row of whole blocks needs neither a gather nor a temporary
        // input. Split it at block boundaries, not just between entire copies.
        Source::View(a, v) if v.strides == [0, 1] && v.sizes[1].is_multiple_of(BLOCK) => {
            let row = &data(&a)[v.offset..][..v.sizes[1]];
            typed(v.len(), |out| {
                for_blocks_worth(out, BLOCK, cost, |s, c| {
                    f(&row[s % row.len()..][..c.len()], c)
                })
            })
        }
        Source::View(a, v) => buf(pending::map(&a, &v, |rows| {
            let mut near = [0.0f32; BLOCK];
            for block in rows.chunks_mut(BLOCK) {
                let near = &mut near[..block.len()];
                near.copy_from_slice(block);
                f(near, block);
            }
        })),
    }
}

pub(super) fn unary(op: Unary, a: Source) -> Buf {
    use Unary::*;
    let cost = match op {
        Neg | Sqrt | Abs | Relu | Step | AddScalar(_) | MulScalar(_) | Floor => 0,
        Erf | Erfc | GeluGrad | PowScalar(_) => 1200,
        _ => CURVE,
    };
    one(a, cost, |x, y| unary_best(op, x, y))
}

pub(super) fn curve(c: Bent, a: Source) -> Buf {
    one(a, CURVE, |x, y| curve_best(c, x, y))
}

/// The curve `c`, a slope, by `g`.
pub(super) fn slope(c: Bent, a: &[f32], g: &[f32]) -> Buf {
    typed(a.len(), |out| {
        for_blocks_worth(out, 1, CURVE, |s, o| {
            slope_best(c, &a[s..s + o.len()], &g[s..s + o.len()], o)
        })
    })
}

#[inline(always)]
fn scaled<const FMA: bool>(a: &[f32], b: &[f32], s: f32, out: &mut [f32]) {
    out.iter_mut()
        .zip(a.iter().zip(b))
        .for_each(|(o, (&a, &b))| *o = a + b * s);
}
widest_fma!(scaled_best, scaled, (a: &[f32], b: &[f32], s: f32, out: &mut [f32]));

/// `a + b * s`, rounded after the product too, as the two operations are.
pub(crate) fn add_scaled(a: &[f32], b: &[f32], s: f32) -> Buf {
    typed(a.len(), |out| {
        for_blocks(out, 1, |at, o| {
            scaled_best(&a[at..at + o.len()], &b[at..at + o.len()], s, o)
        })
    })
}

/// `f` over `shape`, reading `a` and `b` through strides.
fn two_strided(f: Two, a: &[f32], b: &[f32], shape: &[usize], sa: &[usize], sb: &[usize]) -> Buf {
    /// `n` numbers that are `step` apart, copied to `to` if they are not together.
    fn together<'a>(from: &'a [f32], step: usize, n: usize, to: &'a mut [f32]) -> &'a [f32] {
        match step {
            1 => return &from[..n],
            0 => to[..n].fill(from[0]),
            _ => to[..n]
                .iter_mut()
                .zip(from.iter().step_by(step))
                .for_each(|(v, &x)| *v = x),
        }
        &to[..n]
    }
    typed(shape.iter().product(), |out: &mut [f32]| {
        strided(a, b, out, shape, sa, sb, |x, ia, y, ib, out| {
            let (mut xs, mut ys) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let n = out.len();
            two_best(
                f,
                together(x, ia, n, &mut xs),
                together(y, ib, n, &mut ys),
                out,
            );
        })
    })
}

/// Calls `f` for blocks of `out`, of `shape`, with the operands from the first element on and the
/// strides of both inside the block.
pub(super) fn strided<T: Pod + Send + Sync, O: Pod + Send>(
    a: &[T],
    b: &[T],
    out: &mut [O],
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
    f: impl Fn(&[T], usize, &[T], usize, &mut [O]) + Sync,
) {
    let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
    let last = sizes.len() - 1;
    let (row, ia, ib) = (sizes[last], sa[last], sb[last]);
    if last == 0 {
        return for_blocks(out, 1, |s, c| f(&a[s * ia..], ia, &b[s * ib..], ib, c));
    }
    for_blocks(out, row, |s, c| {
        let (r, at) = (s / row, s % row);
        let pa = &a[row_offset(r, &sizes[..last], &sa[..last]) + at * ia..];
        let pb = &b[row_offset(r, &sizes[..last], &sb[..last]) + at * ib..];
        f(pa, ia, pb, ib, c);
    })
}

/// The operations of [`Backend::binary`] that take more than an instruction.
pub(super) fn binary(
    op: Binary,
    a: &[f32],
    b: &[f32],
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
) -> Buf {
    let f = match op {
        Binary::Pow => Two::Pow,
        Binary::Rem => Two::Rem,
        Binary::Atan2 => Two::Atan2,
        _ => unreachable!("{op:?} is one instruction"),
    };
    two_strided(f, a, b, shape, sa, sb)
}

pub(super) fn pair(
    f: Pair,
    a: &[f32],
    b: &[f32],
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
) -> Buf {
    two_strided(Two::Pair(f), a, b, shape, sa, sb)
}

/// `f` of `x` and `y` element by element, with the bits of [`pair`].
pub(super) fn pair_block(f: Pair, x: &[f32], y: &[f32], out: &mut [f32]) {
    two_best(Two::Pair(f), x, y, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Units in the last place between `got` and the exact value.
    fn off(got: f32, want: f64) -> f64 {
        let near = want as f32;
        if got == near || got.is_nan() && near.is_nan() {
            return 0.0;
        }
        if !got.is_finite() || !near.is_finite() {
            return f64::INFINITY;
        }
        // A subnormal result has the spacing of the smallest normal ones.
        let unit = f64::from(near.abs().max(f32::MIN_POSITIVE)) * f64::from(f32::EPSILON) * 0.75;
        (f64::from(got) - want).abs() / unit
    }

    /// Every sign, exponent and some mantissas of `f32`, and what is special.
    fn all_sizes() -> Vec<f32> {
        let mut x: Vec<f32> = (0..1u32 << 18)
            .map(|i| f32::from_bits(i.wrapping_mul(16_381)))
            .collect();
        x.extend((-40_000..40_000).map(|i| i as f32 * 0.0027));
        x.extend((-10_000..10_000).map(|i| i as f32 / 10_000.0));
        x.extend([
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        x
    }

    #[test]
    fn functions_are_within_units_of_the_exact_value() {
        type Exact = fn(f64) -> f64;
        let unary: [(Unary, Exact, f64); 7] = [
            (Unary::Exp, f64::exp, 2.0),
            (Unary::Ln, f64::ln, 2.0),
            (Unary::Tanh, f64::tanh, 4.0),
            (Unary::Sigmoid, |x| 1.0 / (1.0 + (-x).exp()), 3.0),
            (Unary::Sin, f64::sin, 2.0),
            (Unary::Cos, f64::cos, 2.0),
            (Unary::Sqrt, f64::sqrt, 1.0),
        ];
        let curves: [(Curve, Exact, f64); 14] = [
            (Curve::Log1p, f64::ln_1p, 3.0),
            (Curve::Expm1, f64::exp_m1, 3.0),
            (Curve::Tan, f64::tan, 4.0),
            (Curve::Asin, f64::asin, 4.0),
            (Curve::Acos, f64::acos, 4.0),
            (Curve::Atan, f64::atan, 4.0),
            (Curve::Sinh, f64::sinh, 5.0),
            (Curve::Cosh, f64::cosh, 5.0),
            (Curve::Asinh, libm::asinh, 5.0),
            (
                Curve::Acosh,
                |x| if x < 1.0 { f64::NAN } else { libm::acosh(x) },
                5.0,
            ),
            (Curve::Atanh, libm::atanh, 5.0),
            (Curve::Round, f64::round_ties_even, 0.0),
            (Curve::Trunc, f64::trunc, 0.0),
            (
                Curve::Softplus,
                |x| x.max(0.0) + (-x.abs()).exp().ln_1p(),
                4.0,
            ),
        ];
        let x = all_sizes();
        let check = |name: String, got: Buf, f: Exact, most: f64| {
            let worst = (x.iter().zip(data(&got)))
                .map(|(&x, &y)| (off(y, f(f64::from(x))), x, y))
                .fold((0.0, 0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a });
            assert!(
                worst.0 <= most,
                "{name} of {:e} is {:e}: {} units off",
                worst.1,
                worst.2,
                worst.0
            );
        };
        for (op, f, most) in unary {
            check(format!("{op:?}"), super::unary(op, (&x).into()), f, most);
        }
        for (curve, f, most) in curves {
            check(
                format!("{curve:?}"),
                super::curve(Bent { curve, k: [0.0; 3] }, (&x).into()),
                f,
                most,
            );
        }
    }

    #[test]
    fn functions_of_two_numbers_are_within_units_of_the_exact_value() {
        type Exact = fn(f64, f64) -> f64;
        let few: Vec<f32> = all_sizes()
            .into_iter()
            .step_by(577)
            .chain([0.0, -0.0, 1.0, 3.0, f32::INFINITY, f32::NAN])
            .collect();
        let n = few.len();
        let x: Vec<f32> = few.iter().flat_map(|&x| vec![x; n]).collect();
        let y = few.repeat(n);
        let floored = |x: f64, y: f64| {
            let r = x % y;
            if r != 0.0 && (r < 0.0) != (y < 0.0) {
                r + y
            } else {
                r
            }
        };
        let cases: [(&str, Two, Exact, f64); 6] = [
            ("pow", Two::Pow, f64::powf, 1.0),
            ("atan2", Two::Atan2, f64::atan2, 4.0),
            ("rem", Two::Rem, |x, y| x % y, 0.0),
            ("hypot", Two::Pair(Pair::Hypot), f64::hypot, 1.0),
            ("remainder", Two::Pair(Pair::Remainder), floored, 1.0),
            (
                "prelu",
                Two::Pair(Pair::Prelu),
                |x, y| if x > 0.0 { x } else { x * y },
                1.0,
            ),
        ];
        for (name, f, exact, most) in cases {
            // As a grid, so that blocks of ordinary numbers do not go through the library, and as pairs.
            let whole = two_strided(f, &x, &y, &[n * n], &[1], &[1]);
            let grid = two_strided(f, &few, &few, &[n, n], &[1, 0], &[0, 1]);
            for (what, got) in [("pairs", whole), ("grid", grid)] {
                for ((&x, &y), &g) in x.iter().zip(&y).zip(data(&got)) {
                    let e = off(g, exact(f64::from(x), f64::from(y)));
                    assert!(
                        e <= most,
                        "{name} of {x:e} and {y:e} in {what} is {g:e}: {e} units off"
                    );
                }
            }
        }
        let small: Vec<f32> = (1..4000).map(|i| i as f32 * 0.37).collect();
        for y in [0.1f32, 0.3, 1.0, 7.7] {
            let got = two_strided(Two::Rem, &small, &[y], &[small.len()], &[1], &[0]);
            assert!(
                small.iter().zip(data(&got)).all(|(x, r)| *r == x % y),
                "remainders by {y}"
            );
            let got = two_strided(Two::Pow, &small, &[y], &[small.len()], &[1], &[0]);
            for (x, r) in small.iter().zip(data(&got)) {
                assert!(
                    off(*r, f64::from(*x).powf(f64::from(y))) <= 1.0,
                    "{x}^{y}: {r}"
                );
            }
        }
    }

    #[test]
    fn repeated_rows_are_read_in_place() {
        let row = 3 * BLOCK;
        let x = buf((0..row + 3).map(|i| i as f32).collect());
        let view = View { offset: 3, sizes: vec![17, row], strides: vec![0, 1] };
        let src = &data(&x)[3..];
        let out = one(Source::View(x.clone(), view), 0, |input, output| {
            assert!(src.as_ptr_range().contains(&input.as_ptr()), "copied before the operation");
            for (dst, &v) in output.iter_mut().zip(input) {
                *dst = -v;
            }
        });
        assert!(data(&out).iter().zip(src.iter().cycle()).all(|(o, v)| *o == -*v));
    }

    #[test]
    fn halves_are_those_of_the_library() {
        let x = all_sizes();
        for n in [0, 5, 16, 33, x.len()] {
            let (mut got, mut want) = (vec![f16::ZERO; n], vec![f16::ZERO; n]);
            to_half(&x[..n], &mut got);
            want.convert_from_f32_slice(&x[..n]);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(g, w)| g.to_bits() == w.to_bits())
            );
        }
    }

    /// Results large enough to be written around the caches, from an address that is not aligned.
    #[test]
    fn large_results_are_complete() {
        for n in [STREAM / 4, STREAM / 4 + 5] {
            let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
            let got = super::unary(Unary::AddScalar(1.0), (&x).into());
            assert!(
                data(&got)
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == i as f32 + 1.0)
            );
            let mut out = vec![0.0f32; n + 3];
            for skip in 0..4 {
                for_blocks(&mut out[skip..n], 1, |s, c| {
                    c.iter_mut()
                        .enumerate()
                        .for_each(|(i, v)| *v = (s + i + skip) as f32)
                });
                assert!(
                    out[skip..n]
                        .iter()
                        .enumerate()
                        .all(|(i, &v)| v == (i + skip) as f32)
                );
            }
        }
    }
}
