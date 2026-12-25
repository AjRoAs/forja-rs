//! The CPU forms of `backend/activations.rs`, for `F32` and for `F64`, without branches in the inner loops so
//! that they vectorize.

use super::curve::{BLOCK, for_blocks};
use super::*;
use crate::backend::activations::{AXES, SIZES, Which};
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
    fn e_to<const F: bool>(self) -> Self;
}
impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    #[inline(always)]
    fn e_to<const F: bool>(self) -> f32 {
        super::curve::exp::<F>(self)
    }
}
impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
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

/// `e^x / (1 + sum e^x)` over the middle axis of blocks of `[n, inner]`.
#[inline(always)]
fn quiet<T: Real, const F: bool>(x: &[T], n: usize, inner: usize, out: &mut [T]) {
    if inner == 1 {
        for (x, o) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            // The largest value, at least 0, is factored out.
            let mut tops = [T::ZERO; LANES];
            let (xs, tail) = x.as_chunks::<LANES>();
            for x in xs {
                for i in 0..LANES {
                    tops[i] = sel(x[i] > tops[i], x[i], tops[i]);
                }
            }
            let m = tops.iter().chain(tail).fold(T::ZERO, |m, &v| sel(v > m, v, m));
            for (o, &x) in o.iter_mut().zip(x) {
                *o = (x - m).e_to::<F>();
            }
            let scale = T::ONE / (sum(o, o, |e, _| e) + (-m).e_to::<F>());
            for o in o.iter_mut() {
                *o = *o * scale;
            }
        }
        return;
    }
    let mut kept = vec![T::ZERO; 2 * inner];
    let (m, s) = kept.split_at_mut(inner);
    for (x, o) in x.chunks_exact(n * inner).zip(out.chunks_exact_mut(n * inner)) {
        m.fill(T::ZERO);
        for x in x.chunks_exact(inner) {
            for (m, &v) in m.iter_mut().zip(x) {
                *m = sel(v > *m, v, *m);
            }
        }
        for (s, &m) in s.iter_mut().zip(&*m) {
            *s = (-m).e_to::<F>();
        }
        for (x, o) in x.chunks_exact(inner).zip(o.chunks_exact_mut(inner)) {
            for (((o, &x), &m), s) in o.iter_mut().zip(x).zip(&*m).zip(&mut *s) {
                *o = (x - m).e_to::<F>();
                *s = *s + *o;
            }
        }
        for s in s.iter_mut() {
            *s = T::ONE / *s;
        }
        for o in o.chunks_exact_mut(inner) {
            for (o, &s) in o.iter_mut().zip(&*s) {
                *o = *o * s;
            }
        }
    }
}

/// The gradient of a softmax `y` over the middle axis of blocks of `[n, inner]`, or of its logarithm, from that
/// of the result.
#[inline(always)]
fn softmax_slope<T: Real, const F: bool>(y: &[T], g: &[T], n: usize, inner: usize, log: bool, out: &mut [T]) {
    let term = |y: T, g: T| if log { g } else { g * y };
    let slope = |y: T, g: T, s: T| if log { g - y.e_to::<F>() * s } else { g * y - y * s };
    let block = n * inner;
    let mut sums = vec![T::ZERO; inner];
    for ((y, g), o) in y.chunks_exact(block).zip(g.chunks_exact(block)).zip(out.chunks_exact_mut(block)) {
        if inner == 1 {
            let s = sum(y, g, term);
            for ((o, &y), &g) in o.iter_mut().zip(y).zip(g) {
                *o = slope(y, g, s);
            }
            continue;
        }
        sums.fill(T::ZERO);
        for (y, g) in y.chunks_exact(inner).zip(g.chunks_exact(inner)) {
            for ((s, &y), &g) in sums.iter_mut().zip(y).zip(g) {
                *s = *s + term(y, g);
            }
        }
        for ((y, g), o) in y.chunks_exact(inner).zip(g.chunks_exact(inner)).zip(o.chunks_exact_mut(inner)) {
            for (((o, &y), &g), &s) in o.iter_mut().zip(y).zip(g).zip(&sums) {
                *o = slope(y, g, s);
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

/// The gradients of `a` and of `b` in `a sigmoid(b)`.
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
            fn quiet_<const F: bool>(x: &[$t], n: usize, inner: usize, out: &mut [$t]) {
                quiet::<$t, F>(x, n, inner, out)
            }
            widest_fma!(quiet_best, quiet_, (x: &[$t], n: usize, inner: usize, out: &mut [$t]));
            #[inline(always)]
            fn softmax_slope_<const F: bool>(y: &[$t], g: &[$t], n: usize, inner: usize, log: bool, out: &mut [$t]) {
                softmax_slope::<$t, F>(y, g, n, inner, log, out)
            }
            widest_fma!(softmax_slope_best, softmax_slope_, (y: &[$t], g: &[$t], n: usize, inner: usize, log: bool, out: &mut [$t]));
            #[inline(always)]
            fn three_<const F: bool>(f: u32, g: &[$t], x: &[$t], y: &[$t], out: &mut [$t]) {
                three::<$t, F>(f, g, x, y, out)
            }
            widest_fma!(three_best, three_, (f: u32, g: &[$t], x: &[$t], y: &[$t], out: &mut [$t]));
            #[inline(always)]
            fn clamp_<const F: bool>(x: &[$t], lo: $t, hi: $t, out: &mut [$t]) {
                clamp::<$t, F>(x, lo, hi, out)
            }
            widest_fma!(clamp_best, clamp_, (x: &[$t], lo: $t, hi: $t, out: &mut [$t]));
            #[inline(always)]
            fn clamp_slope_<const F: bool>(g: &[$t], x: &[$t], lo: $t, hi: $t, out: &mut [$t]) {
                clamp_slope::<$t, F>(g, x, lo, hi, out)
            }
            widest_fma!(clamp_slope_best, clamp_slope_, (g: &[$t], x: &[$t], lo: $t, hi: $t, out: &mut [$t]));
            #[inline(always)]
            fn gate_slopes_<const F: bool>(g: &[$t], a: Option<&[$t]>, b: &[$t], out: &mut [$t]) {
                gate_slopes::<$t, F>(g, a, b, out)
            }
            widest_fma!(gate_slopes_best, gate_slopes_, (g: &[$t], a: Option<&[$t]>, b: &[$t], out: &mut [$t]));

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
                    Which::Lines | Which::Rows => {
                        let (n, inner) = (at(1), if which == Which::Rows { 1 } else { at(2) });
                        for_rows_worth(out, n * inner, 400, |s, o| quiet_best(&inputs[0][s..s + o.len()], n, inner, o))
                    }
                    Which::LinesSlope => {
                        let (n, inner, log) = (at(1), at(2), p[3] != 0);
                        for_rows_worth(out, n * inner, 200, |s, o| {
                            let of = s..s + o.len();
                            softmax_slope_best(&inputs[0][of.clone()], &inputs[1][of], n, inner, log, o)
                        })
                    }
                }
            }
        }
    };
}
family!(single, f32);
family!(double, f64);

/// A kernel of the family, on words that hold `F32`.
pub(crate) fn run(which: Which, inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let inputs: Vec<&[f32]> = inputs.iter().map(|w| bytemuck::cast_slice(w)).collect();
    single::run(which, &inputs, p, bytemuck::cast_slice_mut(out))
}

/// The same on `F64`, for a result of `len` elements and inputs of as many as `lens` says.
pub(crate) fn run_wide(which: Which, inputs: &[(&Buf, usize)], p: &[u32], len: usize) -> Buf {
    let _span = host("activation in 64 bits");
    let inputs: Vec<_> = inputs.iter().map(|(b, len)| wide::read::<f64>(b, *len)).collect();
    let inputs: Vec<&[f64]> = inputs.iter().map(|v| &v[..]).collect();
    wide::write(len, |out| double::run(which, &inputs, p, out))
}
