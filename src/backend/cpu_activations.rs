//! The CPU forms of `backend/activations.rs`, for `F32` and for `F64`, without branches in the inner loops so
//! that they vectorize. `F16` and `BF16` are widened, go through the loops of `F32` and are rounded.

use super::curve::{BLOCK, for_blocks};
use super::*;
use crate::backend::activations::{AXES, LOG, NEGATE, QUIET, SIZES, Which};
use crate::backend::simd::widest_fma;

/// The two types that these compute in.
trait Real:
    Pod
    + Send
    + Sync
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    /// Minus infinity.
    const LOW: Self;
    fn e_to<const F: bool>(self) -> Self;
}
impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    const LOW: f32 = f32::NEG_INFINITY;
    #[inline(always)]
    fn e_to<const F: bool>(self) -> f32 {
        super::curve::exp::<F>(self)
    }
}
impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    const LOW: f64 = f64::NEG_INFINITY;
    #[inline(always)]
    fn e_to<const F: bool>(self) -> f64 {
        super::wide_curve::exp::<F>(self)
    }
}

#[inline(always)]
fn sel<T>(c: bool, a: T, b: T) -> T {
    if c { a } else { b }
}

/// `e^-|x|` and `1 / (1 + e^-|x|)`.
#[inline(always)]
fn logistic<T: Real, const F: bool>(x: T) -> (T, T) {
    let e = sel(x > T::ZERO, -x, x).e_to::<F>();
    (e, T::ONE / (T::ONE + e))
}
#[inline(always)]
fn sigmoid<T: Real, const F: bool>(x: T) -> T {
    let (e, r) = logistic::<T, F>(x);
    sel(x > T::ZERO, T::ONE, e) * r
}

/// Values added up at a time.
const LANES: usize = 16;

/// The sum of `f` of the elements of two rows.
#[inline(always)]
fn sum<T: Real>(x: &[T], y: &[T], f: impl Fn(T, T) -> T) -> T {
    let mut acc = [T::ZERO; LANES];
    let ((xs, x_tail), (ys, y_tail)) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    for (x, y) in xs.iter().zip(ys) {
        for i in 0..LANES {
            acc[i] = acc[i] + f(x[i], y[i]);
        }
    }
    for (i, (&x, &y)) in x_tail.iter().zip(y_tail).enumerate() {
        acc[i] = acc[i] + f(x, y);
    }
    acc.into_iter().fold(T::ZERO, |a, b| a + b)
}

/// The sign that values are multiplied by, which `NEGATE` in `flags` makes -1.
#[inline(always)]
fn sign<T: Real>(flags: u32) -> T {
    if flags & NEGATE != 0 { -T::ONE } else { T::ONE }
}

/// A softmax over the middle axis of blocks of `[n, inner]`: of `x`, or of `-x` with [`NEGATE`], with a 0 more
/// among the values with [`QUIET`], `e^x / (1 + sum e^x)`.
#[inline(always)]
fn quiet<T: Real, const F: bool>(x: &[T], n: usize, inner: usize, flags: u32, out: &mut [T]) {
    let (s, quiet) = (sign::<T>(flags), flags & QUIET != 0);
    // The largest value, at least the 0 of a quiet one, is factored out.
    let start = if quiet { T::ZERO } else { T::LOW };
    let extra = |m: T| if quiet { (-m).e_to::<F>() } else { T::ZERO };
    if inner == 1 {
        for (x, o) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            let mut tops = [start; LANES];
            let (xs, tail) = x.as_chunks::<LANES>();
            for x in xs {
                for i in 0..LANES {
                    let v = s * x[i];
                    tops[i] = sel(v > tops[i], v, tops[i]);
                }
            }
            let m = tops.iter().copied().chain(tail.iter().map(|&v| s * v)).fold(start, |m, v| sel(v > m, v, m));
            for (o, &x) in o.iter_mut().zip(x) {
                *o = (s * x - m).e_to::<F>();
            }
            let scale = T::ONE / (sum(o, o, |e, _| e) + extra(m));
            for o in o.iter_mut() {
                *o = *o * scale;
            }
        }
        return;
    }
    let mut kept = vec![T::ZERO; 2 * inner];
    let (m, sums) = kept.split_at_mut(inner);
    for (x, o) in x.chunks_exact(n * inner).zip(out.chunks_exact_mut(n * inner)) {
        m.fill(start);
        for x in x.chunks_exact(inner) {
            for (m, &v) in m.iter_mut().zip(x) {
                let v = s * v;
                *m = sel(v > *m, v, *m);
            }
        }
        for (sum, &m) in sums.iter_mut().zip(&*m) {
            *sum = extra(m);
        }
        for (x, o) in x.chunks_exact(inner).zip(o.chunks_exact_mut(inner)) {
            for (((o, &x), &m), sum) in o.iter_mut().zip(x).zip(&*m).zip(&mut *sums) {
                *o = (s * x - m).e_to::<F>();
                *sum = *sum + *o;
            }
        }
        for sum in sums.iter_mut() {
            *sum = T::ONE / *sum;
        }
        for o in o.chunks_exact_mut(inner) {
            for (o, &sum) in o.iter_mut().zip(&*sums) {
                *o = *o * sum;
            }
        }
    }
}

/// The gradient of a softmax `y` over the middle axis of blocks of `[n, inner]`, or of its logarithm with
/// [`LOG`], from that of the result; negated with [`NEGATE`].
#[inline(always)]
fn softmax_slope<T: Real, const F: bool>(y: &[T], g: &[T], n: usize, inner: usize, flags: u32, out: &mut [T]) {
    let (log, s) = (flags & LOG != 0, sign::<T>(flags));
    let term = |y: T, g: T| if log { g } else { g * y };
    let slope = |y: T, g: T, sum: T| s * if log { g - y.e_to::<F>() * sum } else { g * y - y * sum };
    let block = n * inner;
    let mut sums = vec![T::ZERO; inner];
    for ((y, g), o) in y.chunks_exact(block).zip(g.chunks_exact(block)).zip(out.chunks_exact_mut(block)) {
        if inner == 1 {
            let sum = sum(y, g, term);
            for ((o, &y), &g) in o.iter_mut().zip(y).zip(g) {
                *o = slope(y, g, sum);
            }
            continue;
        }
        sums.fill(T::ZERO);
        for (y, g) in y.chunks_exact(inner).zip(g.chunks_exact(inner)) {
            for ((sum, &y), &g) in sums.iter_mut().zip(y).zip(g) {
                *sum = *sum + term(y, g);
            }
        }
        for ((y, g), o) in y.chunks_exact(inner).zip(g.chunks_exact(inner)).zip(o.chunks_exact_mut(inner)) {
            for (((o, &y), &g), &sum) in o.iter_mut().zip(y).zip(g).zip(&sums) {
                *o = slope(y, g, sum);
            }
        }
    }
}

/// `g` times a slope of `x` and `y`, by the number of [`Slope`](crate::backend::activations::Slope).
#[inline(always)]
fn three<T: Real, const F: bool>(f: u32, g: &[T], x: &[T], y: &[T], out: &mut [T]) {
    let all = out.iter_mut().zip(g).zip(x).zip(y);
    if f == 0 {
        all.for_each(|(((o, &g), &x), &y)| *o = g * sel(x > T::ZERO, T::ONE, y));
    } else {
        for (((o, &g), &x), &y) in all {
            *o = g * sigmoid::<T, F>(x - y);
        }
    }
}

#[inline(always)]
fn clamp<T: Real, const F: bool>(x: &[T], lo: T, hi: T, out: &mut [T]) {
    #[allow(clippy::eq_op)]
    for (o, &x) in out.iter_mut().zip(x) {
        let y = sel((x > lo) | (x != x), x, lo);
        *o = sel((y < hi) | (y != y), y, hi);
    }
}
#[inline(always)]
fn clamp_slope<T: Real, const F: bool>(g: &[T], x: &[T], lo: T, hi: T, out: &mut [T]) {
    for ((o, &g), &x) in out.iter_mut().zip(g).zip(x) {
        *o = g * sel((lo < x) & (x < hi), T::ONE, T::ZERO);
    }
}

/// `a sigmoid(b)` with `Some(a)`, else the gradients of `a` and of `b` in it.
#[inline(always)]
fn gate_slopes<T: Real, const F: bool>(g: &[T], a: Option<&[T]>, b: &[T], out: &mut [T]) {
    match a {
        None => {
            for ((o, &g), &b) in out.iter_mut().zip(g).zip(b) {
                *o = g * sigmoid::<T, F>(b);
            }
        }
        Some(a) => {
            for (((o, &g), &a), &b) in out.iter_mut().zip(g).zip(a).zip(b) {
                let (e, r) = logistic::<T, F>(b);
                *o = g * (a * (e * r * r));
            }
        }
    }
}

/// The loops above for a type, compiled for the registers that the CPU has, and what divides the work.
macro_rules! family {
    ($name:ident, $t:ty) => {
        mod $name {
            use super::*;

            #[inline(always)]
            fn quiet_<const F: bool>(x: &[$t], n: usize, inner: usize, flags: u32, out: &mut [$t]) {
                quiet::<$t, F>(x, n, inner, flags, out)
            }
            widest_fma!(pub(super) quiet_best, quiet_, (x: &[$t], n: usize, inner: usize, flags: u32, out: &mut [$t]));
            #[inline(always)]
            fn softmax_slope_<const F: bool>(y: &[$t], g: &[$t], n: usize, inner: usize, flags: u32, out: &mut [$t]) {
                softmax_slope::<$t, F>(y, g, n, inner, flags, out)
            }
            widest_fma!(pub(super) softmax_slope_best, softmax_slope_, (y: &[$t], g: &[$t], n: usize, inner: usize, flags: u32, out: &mut [$t]));
            #[inline(always)]
            fn three_<const F: bool>(f: u32, g: &[$t], x: &[$t], y: &[$t], out: &mut [$t]) {
                three::<$t, F>(f, g, x, y, out)
            }
            widest_fma!(pub(super) three_best, three_, (f: u32, g: &[$t], x: &[$t], y: &[$t], out: &mut [$t]));
            #[inline(always)]
            fn clamp_<const F: bool>(x: &[$t], lo: $t, hi: $t, out: &mut [$t]) {
                clamp::<$t, F>(x, lo, hi, out)
            }
            widest_fma!(pub(super) clamp_best, clamp_, (x: &[$t], lo: $t, hi: $t, out: &mut [$t]));
            #[inline(always)]
            fn clamp_slope_<const F: bool>(g: &[$t], x: &[$t], lo: $t, hi: $t, out: &mut [$t]) {
                clamp_slope::<$t, F>(g, x, lo, hi, out)
            }
            widest_fma!(pub(super) clamp_slope_best, clamp_slope_, (g: &[$t], x: &[$t], lo: $t, hi: $t, out: &mut [$t]));
            #[inline(always)]
            fn gate_slopes_<const F: bool>(g: &[$t], a: Option<&[$t]>, b: &[$t], out: &mut [$t]) {
                gate_slopes::<$t, F>(g, a, b, out)
            }
            widest_fma!(pub(super) gate_slopes_best, gate_slopes_, (g: &[$t], a: Option<&[$t]>, b: &[$t], out: &mut [$t]));

            /// Numbers that are `step` apart, copied to `to` if they are not together.
            fn together<'a>(from: &'a [$t], step: usize, to: &'a mut [$t]) -> &'a [$t] {
                match step {
                    1 => return &from[..to.len()],
                    0 => to.fill(from[0]),
                    _ => to.iter_mut().zip(from.iter().step_by(step)).for_each(|(v, &x)| *v = x),
                }
                to
            }

            pub fn run(which: Which, inputs: &[&[$t]], p: &[u32], out: &mut [$t]) {
                let at = |i: usize| p[i] as usize;
                match which {
                    Which::Three => {
                        let rank = at(1);
                        let part = |k: usize| -> Vec<usize> {
                            p[SIZES + k * AXES..][..rank].iter().map(|&v| v as usize).collect()
                        };
                        let (sizes, sx, sy) = (part(0), part(1), part(2));
                        let last = rank.saturating_sub(1);
                        let (row, ix, iy) = if rank == 0 { (1, 0, 0) } else { (sizes[last], sx[last], sy[last]) };
                        // Blocks that hold parts of two rows would read the operands in two places.
                        for_blocks(out, if last == 0 { 1 } else { row }, |s, o| {
                            let (r, c) = (s / row, s % row);
                            let place = |strides: &[usize], step: usize| {
                                if last == 0 { s * step } else { row_offset(r, &sizes[..last], &strides[..last]) + c * step }
                            };
                            let (mut xs, mut ys) = ([<$t>::ZERO; BLOCK], [<$t>::ZERO; BLOCK]);
                            let n = o.len();
                            let x = together(&inputs[1][place(&sx, ix)..], ix, &mut xs[..n]);
                            let y = together(&inputs[2][place(&sy, iy)..], iy, &mut ys[..n]);
                            three_best(p[0], &inputs[0][s..s + n], x, y, o)
                        })
                    }
                    Which::Clamp => {
                        let (lo, hi) = (inputs[1][0], inputs[2][0]);
                        for_blocks(out, 1, |s, o| clamp_best(&inputs[0][s..s + o.len()], lo, hi, o))
                    }
                    Which::ClampSlope => {
                        let (lo, hi) = (inputs[2][0], inputs[3][0]);
                        for_blocks(out, 1, |s, o| {
                            let of = s..s + o.len();
                            clamp_slope_best(&inputs[0][of.clone()], &inputs[1][of], lo, hi, o)
                        })
                    }
                    Which::Glu => {
                        let (half, n, inner) = (at(0), at(1), at(2));
                        // Both halves of a block are together, a run of `half inner` each.
                        let part = half * inner;
                        for_rows_worth(out, part, 300, |s, o| {
                            for (b, o) in o.chunks_exact_mut(part).enumerate() {
                                let x = &inputs[0][(s / part + b) * n * inner..][..2 * part];
                                let (values, gates) = x.split_at(part);
                                // The values take the place of the gradient.
                                gate_slopes_best(values, None, gates, o);
                            }
                        })
                    }
                    Which::GluSlope => {
                        let (half, n, inner) = (at(0), at(1), at(2));
                        let (g, x) = (inputs[0], inputs[1]);
                        // A line has a place in one half; one of a single element is a part of a run of `half`.
                        let run = if inner == 1 { half } else { inner };
                        for_rows_worth(out, n * inner, 600, |s, o| {
                            for (b, o) in o.chunks_exact_mut(n * inner).enumerate() {
                                let first = s / (n * inner) + b;
                                let (g, x) = (&g[first * half * inner..][..half * inner], &x[first * n * inner..][..n * inner]);
                                let (values, gates) = x.split_at(half * inner);
                                let (one, rest) = o.split_at_mut(half * inner);
                                let (two, none) = rest.split_at_mut(half * inner);
                                for k in (0..half * inner).step_by(run) {
                                    let of = k..k + run;
                                    gate_slopes_best(&g[of.clone()], None, &gates[of.clone()], &mut one[of.clone()]);
                                    gate_slopes_best(&g[of.clone()], Some(&values[of.clone()]), &gates[of.clone()], &mut two[of]);
                                }
                                none.fill(0.0);
                            }
                        })
                    }
                    Which::Lines => {
                        let (n, inner, flags) = (at(1), at(2), p[3]);
                        for_rows_worth(out, n * inner, 400, |s, o| quiet_best(&inputs[0][s..s + o.len()], n, inner, flags, o))
                    }
                    Which::LinesSlope => {
                        let (n, inner, flags) = (at(1), at(2), p[3]);
                        for_rows_worth(out, n * inner, 200, |s, o| {
                            let of = s..s + o.len();
                            softmax_slope_best(&inputs[0][of.clone()], &inputs[1][of], n, inner, flags, o)
                        })
                    }
                    Which::Two | Which::Rows | Which::RowsSlope => unreachable!("{which:?} has no CPU form of its own"),
                }
            }
        }
    };
}
family!(single, f32);
family!(double, f64);

/// A kernel of the family, on words that hold the type of the next to last parameter.
pub(crate) fn run(which: Which, inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let t = p[p.len() - 2];
    let ty = [DType::F32, DType::F16, DType::BF16][t as usize];
    let len = p[p.len() - 1] as usize;
    if ty == DType::F32 && !matches!(which, Which::Two | Which::Glu) {
        let inputs: Vec<&[f32]> = inputs.iter().map(|w| bytemuck::cast_slice(w)).collect();
        return single::run(which, &inputs, p, bytemuck::cast_slice_mut(out));
    }
    let _span = host(if ty == DType::F32 { "activation" } else { "activation in 16 bits" });
    if ty == DType::F32 {
        // Not launched: `Backend::pair` does these in `F32`.
        let x: Vec<&[f32]> = inputs.iter().map(|w| bytemuck::cast_slice(w)).collect();
        let y = pair_whole(which, &x, p, len);
        return out.copy_from_slice(bytemuck::cast_slice(&data(&y)[..len]));
    }
    if let Some(last) = out.last_mut() {
        *last = 0;
    }
    let inputs: Vec<&[u16]> = inputs.iter().map(|w| bytemuck::cast_slice(w)).collect();
    halves(which, ty, &inputs, p, &mut bytemuck::cast_slice_mut::<u32, u16>(out)[..len])
}

/// [`Which::Two`] or [`Which::Glu`] of `F32` through `Backend::pair`.
fn pair_whole(which: Which, x: &[&[f32]], p: &[u32], len: usize) -> Buf {
    let at = |i: usize| p[i] as usize;
    if which == Which::Glu {
        let (half, n, inner) = (at(0), at(1), at(2));
        let st = [n * inner, inner, 1];
        return super::curve::pair(Pair::Gate, x[0], &x[0][half * inner..], &[len / (half * inner), half, inner], &st, &st);
    }
    let rank = at(1);
    let part = |k: usize| -> Vec<usize> { p[SIZES + k * AXES..][..rank].iter().map(|&v| v as usize).collect() };
    let f = if p[0] == 0 { Pair::Prelu } else { Pair::LogAddExp };
    super::curve::pair(f, x[0], x[1], &part(0), &part(1), &part(2))
}

/// The kernels on `F16` and `BF16`: a block at a time is widened while it is in the first cache, goes through
/// the loops of `F32` and is rounded, which gives the bits of converting, computing in `F32` and converting back.
fn halves(which: Which, ty: DType, inputs: &[&[u16]], p: &[u32], out: &mut [u16]) {
    use super::halves::{narrow, widen};
    let at = |i: usize| p[i] as usize;
    let one = |x: u16| {
        let mut v = [0.0];
        widen(ty, &[x], &mut v);
        v[0]
    };
    // `to.len()` numbers that are `step` apart from the start of `from`, widened.
    let gather = |from: &[u16], step: usize, to: &mut [f32]| match step {
        1 => widen(ty, &from[..to.len()], to),
        0 => to.fill(one(from[0])),
        _ => {
            let mut h = [0u16; BLOCK];
            h.iter_mut().zip(from.iter().step_by(step)).for_each(|(v, &x)| *v = x);
            widen(ty, &h[..to.len()], to)
        }
    };
    match which {
        Which::Three | Which::Two => {
            let rank = at(1);
            let part = |k: usize| -> Vec<usize> { p[SIZES + k * AXES..][..rank].iter().map(|&v| v as usize).collect() };
            let (sizes, sx, sy) = (part(0), part(1), part(2));
            let last = rank.saturating_sub(1);
            let (row, ix, iy) = if rank == 0 { (1, 0, 0) } else { (sizes[last], sx[last], sy[last]) };
            // The operands that broadcast, after the gradient of `Three`.
            let k = usize::from(which == Which::Three);
            for_blocks(out, if last == 0 { 1 } else { row }, |s, o| {
                let (r, c, n) = (s / row, s % row, o.len());
                let place = |strides: &[usize], step: usize| {
                    if last == 0 { s * step } else { row_offset(r, &sizes[..last], &strides[..last]) + c * step }
                };
                let [mut xs, mut ys, mut gs, mut ys2] = [[0.0f32; BLOCK]; 4];
                let (x, y, y2) = (&mut xs[..n], &mut ys[..n], &mut ys2[..n]);
                gather(&inputs[k][place(&sx, ix)..], ix, x);
                gather(&inputs[k + 1][place(&sy, iy)..], iy, y);
                if which == Which::Three {
                    widen(ty, &inputs[0][s..s + n], &mut gs[..n]);
                    single::three_best(p[0], &gs[..n], x, y, y2);
                } else {
                    let f = if p[0] == 0 { Pair::Prelu } else { Pair::LogAddExp };
                    super::curve::pair_block(f, x, y, y2);
                }
                narrow(ty, y2, o)
            })
        }
        Which::Clamp | Which::ClampSlope => {
            let slope = usize::from(which == Which::ClampSlope);
            let (lo, hi) = (one(inputs[1 + slope][0]), one(inputs[2 + slope][0]));
            for_blocks(out, 1, |s, o| {
                let n = o.len();
                let [mut a, mut b, mut y] = [[0.0f32; BLOCK]; 3];
                widen(ty, &inputs[0][s..s + n], &mut a[..n]);
                if which == Which::Clamp {
                    single::clamp_best(&a[..n], lo, hi, &mut y[..n]);
                } else {
                    widen(ty, &inputs[1][s..s + n], &mut b[..n]);
                    single::clamp_slope_best(&a[..n], &b[..n], lo, hi, &mut y[..n]);
                }
                narrow(ty, &y[..n], o)
            })
        }
        Which::Glu => {
            let (half, n, inner) = (at(0), at(1), at(2));
            let part = half * inner;
            for_rows_worth(out, part, 300, |s, o| {
                for (b, o) in o.chunks_exact_mut(part).enumerate() {
                    let x = &inputs[0][(s / part + b) * n * inner..];
                    for k in (0..part).step_by(BLOCK) {
                        let m = BLOCK.min(part - k);
                        let [mut v, mut g, mut y] = [[0.0f32; BLOCK]; 3];
                        widen(ty, &x[k..k + m], &mut v[..m]);
                        widen(ty, &x[part + k..part + k + m], &mut g[..m]);
                        super::curve::pair_block(Pair::Gate, &v[..m], &g[..m], &mut y[..m]);
                        narrow(ty, &y[..m], &mut o[k..k + m]);
                    }
                }
            })
        }
        Which::GluSlope => {
            let (half, n, inner) = (at(0), at(1), at(2));
            let part = half * inner;
            for_rows_worth(out, n * inner, 600, |s, o| {
                for (b, o) in o.chunks_exact_mut(n * inner).enumerate() {
                    let first = s / (n * inner) + b;
                    let (g, x) = (&inputs[0][first * part..][..part], &inputs[1][first * n * inner..][..n * inner]);
                    let (values, gates) = x.split_at(part);
                    let (one, rest) = o.split_at_mut(part);
                    let (two, none) = rest.split_at_mut(part);
                    for k in (0..part).step_by(BLOCK) {
                        let (of, m) = (k..k + BLOCK.min(part - k), BLOCK.min(part - k));
                        let [mut wg, mut wv, mut wgate, mut y] = [[0.0f32; BLOCK]; 4];
                        widen(ty, &g[of.clone()], &mut wg[..m]);
                        widen(ty, &values[of.clone()], &mut wv[..m]);
                        widen(ty, &gates[of.clone()], &mut wgate[..m]);
                        single::gate_slopes_best(&wg[..m], None, &wgate[..m], &mut y[..m]);
                        narrow(ty, &y[..m], &mut one[of.clone()]);
                        single::gate_slopes_best(&wg[..m], Some(&wv[..m]), &wgate[..m], &mut y[..m]);
                        narrow(ty, &y[..m], &mut two[of]);
                    }
                    none.fill(0);
                }
            })
        }
        Which::Lines | Which::LinesSlope => {
            let (n, inner, flags) = (at(1), at(2), p[3]);
            let (block, slope) = (n * inner, which == Which::LinesSlope);
            for_rows_worth(out, block, if slope { 200 } else { 400 }, |s, o| {
                // A line at a time, while it is in the cache.
                let mut kept = vec![0.0f32; 3 * block];
                let (a, rest) = kept.split_at_mut(block);
                let (b, y) = rest.split_at_mut(block);
                for (j, o) in o.chunks_exact_mut(block).enumerate() {
                    let of = s + j * block..s + (j + 1) * block;
                    widen(ty, &inputs[0][of.clone()], a);
                    if slope {
                        widen(ty, &inputs[1][of], b);
                        single::softmax_slope_best(a, b, n, inner, flags, y);
                    } else {
                        single::quiet_best(a, n, inner, flags, y);
                    }
                    narrow(ty, y, o)
                }
            })
        }
        Which::Rows | Which::RowsSlope => unreachable!("{which:?} has no CPU form"),
    }
}

/// The same on `F64`, for a result of `len` elements and inputs of as many as `lens` says.
pub(crate) fn run_wide(which: Which, inputs: &[(&Buf, usize)], p: &[u32], len: usize) -> Buf {
    let _span = host("activation in 64 bits");
    let inputs: Vec<_> = inputs.iter().map(|(b, len)| wide::read::<f64>(b, *len)).collect();
    let inputs: Vec<&[f64]> = inputs.iter().map(|v| &v[..]).collect();
    wide::write(len, |out| double::run(which, &inputs, p, out))
}
