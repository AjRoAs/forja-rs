//! The CPU forms of paired.rs, without branches in the inner loops so that they vectorize.

use super::super::{cpu::Ptr, simd::widest_fma, threads};
use super::KINDS;
use std::prelude::v1::*;

/// Elements of a task: they fit in the second cache with the inputs and the result.
const TASK: usize = 1 << 14;
/// Values added up at a time, a sum for each.
const LANES: usize = 32;

// ---- elementary functions, with the approximations of Cephes ----

#[inline(always)]
fn ma<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}
#[inline(always)]
fn sel(c: bool, a: f32, b: f32) -> f32 {
    if c { a } else { b }
}
#[inline(always)]
fn poly<const FMA: bool, const N: usize>(x: f32, c: [f32; N]) -> f32 {
    let mut y = c[0];
    for &c in &c[1..] {
        y = ma::<FMA>(y, x, c);
    }
    y
}
/// `2^n` for `n` in `-126..=127`.
#[inline(always)]
fn two(n: i32) -> f32 {
    f32::from_bits((n.wrapping_add(127) as u32) << 23)
}
#[inline(always)]
fn exp<const F: bool>(x: f32) -> f32 {
    // Adding it rounds to an integer, which is then also in the low bits of the sum.
    const MAGIC: f32 = 12_582_912.0;
    let c = sel(x < -104.0, -104.0, x);
    let c = sel(c > 89.0, 89.0, c);
    let t = ma::<F>(c, std::f32::consts::LOG2_E, MAGIC);
    let n = t - MAGIC;
    let r = ma::<F>(n, 2.121_944_4e-4, ma::<F>(n, -0.693_359_4, c));
    let p = poly::<F, 6>(
        r,
        [
            1.984_127e-4,
            1.388_888_9e-3,
            8.333_334e-3,
            4.166_666_8e-2,
            1.666_666_7e-1,
            0.5,
        ],
    );
    let n = t.to_bits().wrapping_sub(MAGIC.to_bits()) as i32;
    // In two steps, since the power alone may be out of range.
    let h = n >> 1;
    (ma::<F>(p, r * r, r) + 1.0) * two(h) * two(n.wrapping_sub(h))
}
#[inline(always)]
fn ln<const F: bool>(x: f32) -> f32 {
    // Numbers too small to be normal go 25 powers of 2 up.
    let tiny = x < f32::MIN_POSITIVE;
    let y = sel(tiny, x * 33_554_432.0, x);
    let bits = y.to_bits() as i32;
    let e = bits.wrapping_sub(0x3f35_04f3) >> 23;
    let m = f32::from_bits(bits.wrapping_sub(e << 23) as u32) - 1.0;
    let e = e as f32 - sel(tiny, 25.0, 0.0);
    let z = m * m;
    let p = poly::<F, 9>(
        m,
        [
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
    let y = ma::<F>(z, -0.5, ma::<F>(m * z, p, e * -2.121_944_4e-4));
    let y = ma::<F>(e, 0.693_359_4, m + y);
    let y = sel(x < f32::INFINITY, y, x);
    let y = sel(x == 0.0, f32::NEG_INFINITY, y);
    sel(x < 0.0, f32::NAN, y)
}
/// `ln(1 + x)`: what the sum rounds off comes back as the first term of the series.
#[inline(always)]
fn ln_1p<const F: bool>(x: f32) -> f32 {
    let u = 1.0 + x;
    let y = ln::<F>(u) - ((u - 1.0) - x) / u;
    sel(u == 0.0, f32::NEG_INFINITY, y)
}
#[inline(always)]
fn softplus<const F: bool>(x: f32) -> f32 {
    sel(x > 0.0, x, 0.0) + ln_1p::<F>(exp::<F>(-x.abs()))
}
#[inline(always)]
fn sigmoid<const F: bool>(x: f32) -> f32 {
    let e = exp::<F>(-x.abs());
    sel(x > 0.0, 1.0, e) / (1.0 + e)
}
#[inline(always)]
fn sign(e: f32) -> f32 {
    sel(e > 0.0, 1.0, sel(e < 0.0, -1.0, e))
}
/// NaN stays NaN.
#[inline(always)]
fn least(x: f32, m: f32) -> f32 {
    sel(x < m, m, x)
}

/// `t - (a - b)^2`, with the digits that are left where both are nearly equal: also those that `a - b` lost.
#[inline(always)]
fn left<const F: bool>(t: f32, a: f32, b: f32) -> f32 {
    let e = a - b;
    let y = e - a;
    let lost = (a - (e - y)) + (-b - y);
    // Without a fused multiply-add the square has to stay whole until it is taken away.
    let left = if F {
        ma::<F>(-e, e, t)
    } else {
        (f64::from(t) - f64::from(e) * f64::from(e)) as f32
    };
    sel(e.abs() < 1e18, left - 2.0 * e * lost, left)
}

// ---- losses ----

/// The constants of a loss.
#[derive(Clone, Copy)]
struct Constants {
    p: f32,
    q: f32,
}

#[inline(always)]
fn value<const F: bool, const KIND: usize>(a: f32, b: f32, c: f32, k: Constants) -> f32 {
    let Constants { p, q } = k;
    let e = a - b;
    let s = e.abs();
    match KIND {
        0 => e * e,
        1 => s,
        2 => sel(s <= p, 0.5 * e * e, p * (s - 0.5 * p)),
        3 => sel(s < p, 0.5 * e * e / p, s - 0.5 * p),
        4 => {
            let t = least(c, p);
            0.5 * (ln::<F>(t) + e * e / t) + q
        }
        5 | 6 => {
            let t = if KIND == 5 {
                exp::<F>(a) - b * a
            } else {
                a - b * ln::<F>(a + p)
            };
            if q == 0.0 {
                return t;
            }
            let full = b * ln::<F>(b) - b + 0.5 * ln::<F>(std::f32::consts::TAU * b);
            sel(b > 1.0, t + full, t)
        }
        7 => -(b * least(ln::<F>(a), -100.0) + (1.0 - b) * least(ln_1p::<F>(-a), -100.0)),
        8 => (1.0 - b) * a + softplus::<F>(-a),
        9 => sel(b == 0.0, 0.0, b * (ln::<F>(b) - a)),
        10 => exp::<F>(b) * (b - a),
        11 => sel(b > 0.0, a, least(p - a, 0.0)),
        12 => softplus::<F>(-(a * b)),
        _ => least(p - e * c, 0.0),
    }
}

/// With respect to `a`, or to `c` with `THIRD`.
#[inline(always)]
fn slope<const F: bool, const KIND: usize, const THIRD: bool>(
    a: f32,
    b: f32,
    c: f32,
    k: Constants,
) -> f32 {
    let p = k.p;
    let e = a - b;
    let s = e.abs();
    match KIND {
        0 => 2.0 * e,
        1 => sign(e),
        2 => sel(s <= p, e, p * sign(e)),
        3 => sel(s < p, e / p, sign(e)),
        4 => {
            let t = least(c, p);
            if THIRD {
                0.5 * left::<F>(t, a, b) / t / t
            } else {
                e / t
            }
        }
        5 => exp::<F>(a) - b,
        6 => 1.0 - b / (a + p),
        7 => (1.0 - b) / least(1.0 - a, 1e-12) - b / least(a, 1e-12),
        8 => {
            // Of the two forms, the one that keeps its digits.
            let e = exp::<F>(-a.abs());
            let s = e / (1.0 + e);
            sel(a > 0.0, (1.0 - b) - s, s - b)
        }
        9 => -b,
        10 => -exp::<F>(b),
        11 => sel(b > 0.0, 1.0, sel(p - a > 0.0, -1.0, 0.0)),
        12 => -b * sigmoid::<F>(-(a * b)),
        _ => sel(p - e * c > 0.0, -c, 0.0),
    }
}

type Three<'a> = [&'a [f32]; 3];

#[inline(always)]
fn sum_kind<const F: bool, const KIND: usize>([a, b, c]: Three, k: Constants) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let ((a, a_rest), (b, b_rest), (c, c_rest)) = (
        a.as_chunks::<LANES>(),
        b.as_chunks::<LANES>(),
        c.as_chunks::<LANES>(),
    );
    for ((a, b), c) in a.iter().zip(b).zip(c) {
        for i in 0..LANES {
            lanes[i] += value::<F, KIND>(a[i], b[i], c[i], k);
        }
    }
    let mut rest = 0.0;
    for ((&a, &b), &c) in a_rest.iter().zip(b_rest).zip(c_rest) {
        rest += value::<F, KIND>(a, b, c, k);
    }
    lanes.iter().sum::<f32>() + rest
}
#[inline(always)]
fn each_kind<const F: bool, const KIND: usize>(
    [a, b, c]: Three,
    k: Constants,
    scale: f32,
    out: &mut [f32],
) {
    for (((o, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
        *o = value::<F, KIND>(a, b, c, k) * scale;
    }
}
#[inline(always)]
fn grad_kind<const F: bool, const KIND: usize, const THIRD: bool>(
    g: &[f32],
    [a, b, c]: Three,
    k: Constants,
    scale: f32,
    out: &mut [f32],
) {
    if let &[g] = g {
        let g = g * scale;
        for (((o, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
            *o = g * slope::<F, KIND, THIRD>(a, b, c, k);
        }
    } else {
        for ((((o, &g), &a), &b), &c) in out.iter_mut().zip(g).zip(a).zip(b).zip(c) {
            *o = g * scale * slope::<F, KIND, THIRD>(a, b, c, k);
        }
    }
}

/// `$f::<F, KIND ..>(..)` for the `kind` at hand.
macro_rules! by_kind {
    ($kind:expr, |$k:ident| $call:expr) => {
        by_kind!(@ $kind, $k, $call, 0 1 2 3 4 5 6 7 8 9 10 11 12 13)
    };
    (@ $kind:expr, $k:ident, $call:expr, $($n:literal)*) => {
        match $kind {
            $($n => {
                const $k: usize = $n;
                $call
            })*
            _ => unreachable!("one of {KINDS} losses"),
        }
    };
}

#[inline(always)]
#[allow(non_upper_case_globals)]
fn sum_part<const F: bool>(kind: usize, x: Three, k: Constants, out: &mut f32) {
    *out = by_kind!(kind, |K| sum_kind::<F, K>(x, k));
}
widest_fma!(sum_best, sum_part, (kind: usize, x: Three, k: Constants, out: &mut f32));
#[inline(always)]
fn each_part<const F: bool>(kind: usize, x: Three, k: Constants, scale: f32, out: &mut [f32]) {
    by_kind!(kind, |K| each_kind::<F, K>(x, k, scale, out))
}
widest_fma!(each_best, each_part, (kind: usize, x: Three, k: Constants, scale: f32, out: &mut [f32]));
#[inline(always)]
fn grad_part<const F: bool>(
    kind: usize,
    third: bool,
    g: &[f32],
    x: Three,
    k: Constants,
    scale: f32,
    out: &mut [f32],
) {
    if third {
        return grad_kind::<F, 4, true>(g, x, k, scale, out);
    }
    by_kind!(kind, |K| grad_kind::<F, K, false>(g, x, k, scale, out))
}
widest_fma!(grad_best, grad_part,
    (kind: usize, third: bool, g: &[f32], x: Three, k: Constants, scale: f32, out: &mut [f32]));

fn floats(words: &[u32]) -> &[f32] {
    bytemuck::cast_slice(words)
}

/// Calls `f(start, part)` over the parts of `out`, on several threads. They have whole rows of `row`.
fn in_parts(out: &mut [f32], row: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let len = out.len();
    let size = TASK.div_ceil(row.max(1)) * row.max(1);
    let to = Ptr(out.as_mut_ptr());
    threads::run(len.div_ceil(size), |t| {
        let at = t * size;
        // SAFETY: every task has a part of its own.
        f(at, unsafe { to.part(at, size.min(len - at)) })
    });
}

/// The sum of `f(start, end)` over parts of `0..n`, always the same ones.
fn total(n: usize, f: impl Fn(usize, usize) -> f32 + Sync) -> f64 {
    let mut sums = vec![0.0f32; n.div_ceil(TASK)];
    let to = Ptr(sums.as_mut_ptr());
    threads::run(sums.len(), |t| {
        // SAFETY: as above.
        let own = unsafe { to.part(t, 1) };
        own[0] = f(t * TASK, n.min((t + 1) * TASK));
    });
    sums.into_iter().map(f64::from).sum()
}

/// With as many parts as elements, each loss. Otherwise the first part has the whole sum, also by teams.
pub(super) fn sum(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let (kind, n) = (params[0] as usize, params[1] as usize);
    let [scale, p, q] = [2, 3, 4].map(|i| f32::from_bits(params[i]));
    let x = [0, 1, 2].map(|i| &floats(inputs[i])[..n]);
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    let part = |from: usize, to: usize| x.map(|x| &x[from..to]);
    if out.len() == n && params[5] == 0 {
        return in_parts(out, 1, |at, out| {
            each_best(
                kind,
                part(at, at + out.len()),
                Constants { p, q },
                scale,
                out,
            )
        });
    }
    out.fill(0.0);
    let sum = total(n, |from, to| {
        let mut y = 0.0;
        sum_best(kind, part(from, to), Constants { p, q }, &mut y);
        y
    });
    out[0] = (sum * f64::from(scale)) as f32;
}

pub(super) fn grad(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let n = out.len();
    let kind = params[0] as usize;
    let [scale, p] = [1, 2].map(|i| f32::from_bits(params[i]));
    let g = floats(inputs[0]);
    let x = [1, 2, 3].map(|i| &floats(inputs[i])[..n]);
    in_parts(bytemuck::cast_slice_mut(out), 1, |at, out| {
        let part = at..at + out.len();
        let g = if params[3] == 1 {
            &g[part.clone()]
        } else {
            &g[..1]
        };
        let k = Constants { p, q: 0.0 };
        grad_best(
            kind,
            params[4] == 1,
            g,
            x.map(|x| &x[part.clone()]),
            k,
            scale,
            out,
        )
    });
}

// ---- rows ----

#[inline(always)]
fn row_sums<const F: bool>(kind: u32, [a, b, c]: Three, eps: f32, out: &mut [f32; 3]) {
    let mut s = [[0.0f32; LANES]; 3];
    let ((a, a_rest), (b, b_rest), (c, c_rest)) = (
        a.as_chunks::<LANES>(),
        b.as_chunks::<LANES>(),
        c.as_chunks::<LANES>(),
    );
    match kind {
        0 => {
            for (a, b) in a.iter().zip(b) {
                for i in 0..LANES {
                    s[0][i] = ma::<F>(a[i], b[i], s[0][i]);
                }
            }
        }
        1 => {
            for (a, b) in a.iter().zip(b) {
                for i in 0..LANES {
                    let d = a[i] - b[i] + eps;
                    s[0][i] = ma::<F>(d, d, s[0][i]);
                }
            }
        }
        3 => {
            for ((a, b), c) in a.iter().zip(b).zip(c) {
                for i in 0..LANES {
                    let d = a[i] - b[i] + eps;
                    s[0][i] = ma::<F>(d, d, s[0][i]);
                }
                for i in 0..LANES {
                    let d = a[i] - c[i] + eps;
                    s[1][i] = ma::<F>(d, d, s[1][i]);
                }
            }
        }
        _ => {
            for (a, b) in a.iter().zip(b) {
                for i in 0..LANES {
                    s[0][i] = ma::<F>(a[i], b[i], s[0][i]);
                }
                for i in 0..LANES {
                    s[1][i] = ma::<F>(a[i], a[i], s[1][i]);
                }
                for i in 0..LANES {
                    s[2][i] = ma::<F>(b[i], b[i], s[2][i]);
                }
            }
        }
    }
    for (i, ((&a, &b), &c)) in a_rest.iter().zip(b_rest).zip(c_rest).enumerate() {
        let (d, f) = (a - b + eps, a - c + eps);
        s[0][i] += if kind & 1 == 1 { d * d } else { a * b };
        s[1][i] += if kind == 3 { f * f } else { a * a };
        s[2][i] += b * b;
    }
    *out = s.map(|s| s.iter().sum());
}
widest_fma!(row_best, row_sums, (kind: u32, x: Three, eps: f32, out: &mut [f32; 3]));

/// The first lane of every row has the whole sum.
pub(super) fn rows(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let [n_rows, n, lanes, kind] = [0, 1, 2, 3].map(|i| params[i] as usize);
    let eps = f32::from_bits(params[4]);
    let sums = [1, 1, 3, 2][kind];
    let x = [0, 1, 2].map(|i| floats(inputs[i]));
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    out.fill(0.0);
    let width = lanes * sums;
    // Long rows are cut, and short ones go several to a task.
    let cut = n.div_ceil(TASK).max(1);
    let run = (TASK / n.max(1)).max(1);
    let mut parts = vec![[0.0f32; 3]; if cut > 1 { n_rows * cut } else { 0 }];
    let (to, cuts) = (Ptr(out.as_mut_ptr()), Ptr(parts.as_mut_ptr()));
    threads::run(
        if cut > 1 {
            n_rows * cut
        } else {
            n_rows.div_ceil(run)
        },
        |t| {
            if cut > 1 {
                let (row, k) = (t / cut, t % cut);
                let part = row * n + k * TASK..row * n + n.min((k + 1) * TASK);
                // SAFETY: every task has an element of its own.
                row_best(kind as u32, x.map(|x| &x[part.clone()]), eps, unsafe {
                    &mut cuts.part(t, 1)[0]
                });
                return;
            }
            for row in t * run..n_rows.min((t + 1) * run) {
                let (part, mut s) = (row * n..(row + 1) * n, [0.0; 3]);
                row_best(kind as u32, x.map(|x| &x[part.clone()]), eps, &mut s);
                // SAFETY: every row belongs to one task.
                unsafe { to.part(row * width, sums) }.copy_from_slice(&s[..sums]);
            }
        },
    );
    for (t, part) in parts.iter().enumerate() {
        for (k, v) in part[..sums].iter().enumerate() {
            out[t / cut * width + k] += v;
        }
    }
}

#[inline(always)]
fn mix_row<const F: bool>(kind: u32, [a, b, c]: Three, u: f32, v: f32, eps: f32, out: &mut [f32]) {
    let each = out.iter_mut().zip(a).zip(b);
    match kind {
        0 => each.for_each(|((o, _), &b)| *o = u * b),
        1 => each.for_each(|((o, &a), &b)| *o = u * (a - b + eps)),
        3 => each
            .zip(c)
            .for_each(|(((o, &a), &b), &c)| *o = ma::<F>(u, a - b + eps, v * (a - c + eps))),
        _ => each.for_each(|((o, &a), &b)| *o = ma::<F>(u, b, v * a)),
    }
}
widest_fma!(mix_best, mix_row, (kind: u32, x: Three, u: f32, v: f32, eps: f32, out: &mut [f32]));

pub(super) fn rows_grad(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let (n, kind, eps) = (params[0] as usize, params[1], f32::from_bits(params[2]));
    let x = [0, 1, 2].map(|i| floats(inputs[i]));
    let [u, v] = [3, 4].map(|i| floats(inputs[i]));
    // Not in whole rows: one may be the whole tensor.
    in_parts(bytemuck::cast_slice_mut(out), 1, |start, out| {
        let mut at = start;
        while at < start + out.len() {
            let row = at / n;
            let end = ((row + 1) * n).min(start + out.len());
            let part = &mut out[at - start..end - start];
            mix_best(kind, x.map(|x| &x[at..end]), u[row], v[row], eps, part);
            at = end;
        }
    });
}

#[inline(always)]
fn mix_all<const F: bool>([a, b, c]: Three, [u, v, w]: [f32; 3], out: &mut [f32]) {
    let each = out.iter_mut().zip(a).zip(b);
    if w == 0.0 {
        return each.for_each(|((o, &a), &b)| *o = ma::<F>(u, a, v * b));
    }
    each.zip(c)
        .for_each(|(((o, &a), &b), &c)| *o = ma::<F>(u, a, ma::<F>(v, b, w * c)));
}
widest_fma!(mix_all_best, mix_all, (x: Three, by: [f32; 3], out: &mut [f32]));

pub(super) fn mix(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let x = [0, 1, 2].map(|i| floats(inputs[i]));
    let by = [0, 1, 2].map(|i| f32::from_bits(params[i]));
    in_parts(bytemuck::cast_slice_mut(out), 1, |start, out| {
        mix_all_best(x.map(|x| &x[start..][..out.len()]), by, out);
    });
}

/// What of `Over`, by its number.
#[inline(always)]
fn over<const WHAT: u32>(v: f32) -> f32 {
    let of = match WHAT {
        0 => v,
        1 => v * v,
        2 => 1.0,
        _ => 2.0 * v,
    };
    sel(v <= 0.0, 0.0, sel(v > 0.0, of, v))
}
#[inline(always)]
fn over_sum<const WHAT: u32>(x: &[f32], add: f32) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let (blocks, rest) = x.as_chunks::<LANES>();
    for b in blocks {
        for i in 0..LANES {
            lanes[i] += over::<WHAT>(b[i] + add);
        }
    }
    for (l, &x) in lanes.iter_mut().zip(rest) {
        *l += over::<WHAT>(x + add);
    }
    lanes.iter().sum()
}
#[inline(always)]
fn over_row<const F: bool>(what: u32, x: &[f32], add: f32, out: &mut f32) {
    *out = match what {
        0 => over_sum::<0>(x, add),
        1 => over_sum::<1>(x, add),
        2 => over_sum::<2>(x, add),
        _ => over_sum::<3>(x, add),
    };
}
widest_fma!(over_best, over_row, (what: u32, x: &[f32], add: f32, out: &mut f32));
#[inline(always)]
fn slopes_row<const F: bool>(what: u32, x: &[f32], add: f32, g: f32, out: &mut [f32]) {
    let each = out.iter_mut().zip(x);
    match what {
        0 => each.for_each(|(o, &x)| *o = g * over::<0>(x + add)),
        1 => each.for_each(|(o, &x)| *o = g * over::<1>(x + add)),
        2 => each.for_each(|(o, &x)| *o = g * over::<2>(x + add)),
        _ => each.for_each(|(o, &x)| *o = g * over::<3>(x + add)),
    }
}
widest_fma!(slopes_best, slopes_row, (what: u32, x: &[f32], add: f32, g: f32, out: &mut [f32]));

/// The first lane of every row has the whole sum.
pub(super) fn margin(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let [n_rows, n, lanes] = [0, 1, 2].map(|i| params[i] as usize);
    let (what, margin, scale) = (
        params[3],
        f32::from_bits(params[4]),
        f32::from_bits(params[5]),
    );
    let both = params[6] == 1;
    let (x, right) = (&floats(inputs[0])[..n_rows * n], &inputs[1][..n_rows]);
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    out.fill(0.0);
    let to = Ptr(out.as_mut_ptr());
    let run = (TASK / n.max(1)).max(1);
    threads::run(n_rows.div_ceil(run), |t| {
        for row in t * run..n_rows.min((t + 1) * run) {
            let (x, right) = (&x[row * n..][..n], right[row] as usize);
            // In two parts around the right class, so that nothing has to be taken away.
            let (add, cut) = match x.get(right) {
                Some(low) => (margin - low, right),
                None => (margin, n),
            };
            let total = |what: u32| {
                let (mut before, mut after) = (0.0, 0.0);
                over_best(what, &x[..cut], add, &mut before);
                over_best(what, &x[(cut + 1).min(n)..], add, &mut after);
                before + after
            };
            // SAFETY: every row belongs to one task.
            let own = unsafe { to.part(row * lanes, 1) };
            own[0] = total(what) * scale;
            if both {
                // SAFETY: as above.
                let own = unsafe { to.part((n_rows + row) * lanes, 1) };
                own[0] = total(what + 2);
            }
        }
    });
    if params[7] == 1 {
        // The first team has it all.
        let values = &mut out[..n_rows * lanes];
        let sum: f64 = values.iter().map(|&v| f64::from(v)).sum();
        values.fill(0.0);
        if let Some(first) = values.first_mut() {
            *first = sum as f32;
        }
    }
}

pub(super) fn margin_grad(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let (n, what, each) = (params[0] as usize, params[1], params[4] == 1);
    let [margin, scale] = [2, 3].map(|i| f32::from_bits(params[i]));
    let (g, x, right, sums) = (
        floats(inputs[0]),
        floats(inputs[1]),
        inputs[2],
        floats(inputs[3]),
    );
    in_parts(bytemuck::cast_slice_mut(out), n, |start, out| {
        for (r, out) in out.chunks_exact_mut(n).enumerate() {
            let row = start / n + r;
            let (x, right) = (&x[row * n..][..n], right[row] as usize);
            let g = g[if each { row } else { 0 }] * scale;
            let low = x.get(right).copied();
            slopes_best(what, x, margin - low.unwrap_or(0.0), g, out);
            if low.is_some() {
                out[right] = -g * sums[row];
            }
        }
    });
}

#[inline(always)]
fn decay_part<const F: bool>(x: &[f32], y: &[f32], [a, b, c]: [f32; 3], out: &mut [f32]) {
    let each = out.iter_mut().zip(x).zip(y);
    if a == 0.0 {
        return each.for_each(|((o, _), &y)| *o = ma::<F>(b, y * y, c));
    }
    each.for_each(|((o, &x), &y)| *o = ma::<F>(a, x, ma::<F>(b, y * y, c)));
}
widest_fma!(decay_best, decay_part, (x: &[f32], y: &[f32], by: [f32; 3], out: &mut [f32]));

pub(super) fn decay(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let [x, y] = [0, 1].map(|i| floats(inputs[i]));
    let by = [0, 1, 2].map(|i| f32::from_bits(params[i]));
    in_parts(bytemuck::cast_slice_mut(out), 1, |at, out| {
        let part = at..at + out.len();
        decay_best(&x[part.clone()], &y[part], by, out);
    });
}

/// The sums of `w^2` and of `(r c g)^2` over part of a row.
#[inline(always)]
fn outer_part<const F: bool>(w: &[f32], g: &[f32], r: f32, c: &[f32], out: &mut [f32; 2]) {
    let mut s = [[0.0f32; LANES]; 2];
    let ((w, w_rest), (g, g_rest), (c, c_rest)) =
        (w.as_chunks::<LANES>(), g.as_chunks::<LANES>(), c.as_chunks::<LANES>());
    for ((w, g), c) in w.iter().zip(g).zip(c) {
        for i in 0..LANES {
            s[0][i] = ma::<F>(w[i], w[i], s[0][i]);
        }
        for i in 0..LANES {
            let u = r * c[i] * g[i];
            s[1][i] = ma::<F>(u, u, s[1][i]);
        }
    }
    for (i, ((&w, &g), &c)) in w_rest.iter().zip(g_rest).zip(c_rest).enumerate() {
        let u = r * c * g;
        s[0][i] = ma::<F>(w, w, s[0][i]);
        s[1][i] = ma::<F>(u, u, s[1][i]);
    }
    *out = s.map(|s| s.iter().sum());
}
widest_fma!(outer_best, outer_part, (w: &[f32], g: &[f32], r: f32, c: &[f32], out: &mut [f32; 2]));

/// Calls `f(elements, row, first column)` for each piece of a row of `n` in `from..to`.
fn by_rows(n: usize, from: usize, to: usize, mut f: impl FnMut(std::ops::Range<usize>, usize, usize)) {
    let mut at = from;
    while at < to {
        let end = ((at / n + 1) * n).min(to);
        f(at..end, at / n, at % n);
        at = end;
    }
}

/// The first part of each sum has all of it.
pub(super) fn outer_sums(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let [len, m, n, parts] = [0, 1, 2, 3].map(|i| params[i] as usize);
    let [w, g, r, c] = [0, 1, 2, 3].map(|i| floats(inputs[i]));
    let mut sums = vec![[0.0f32; 2]; len.div_ceil(TASK)];
    let to = Ptr(sums.as_mut_ptr());
    threads::run(len.div_ceil(TASK), |t| {
        // SAFETY: every task has an element of its own.
        let own = unsafe { &mut to.part(t, 1)[0] };
        by_rows(n, t * TASK, len.min((t + 1) * TASK), |e, row, column| {
            let mut s = [0.0; 2];
            let c = &c[row / m * n + column..][..e.len()];
            outer_best(&w[e.clone()], &g[e], r[row], c, &mut s);
            own.iter_mut().zip(s).for_each(|(o, s)| *o += s);
        });
    });
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    out.fill(0.0);
    for (k, at) in [(0, 0), (1, parts)] {
        out[at] = sums.iter().map(|s| f64::from(s[k])).sum::<f64>() as f32;
    }
}

#[inline(always)]
fn outer_move<const F: bool>(w: &[f32], g: &[f32], keep: f32, by: f32, c: &[f32], out: &mut [f32]) {
    for (((o, &w), &g), &c) in out.iter_mut().zip(w).zip(g).zip(c) {
        *o = ma::<F>(-(by * c), g, keep * w);
    }
}
widest_fma!(outer_move_best, outer_move,
    (w: &[f32], g: &[f32], keep: f32, by: f32, c: &[f32], out: &mut [f32]));

pub(super) fn outer_step(inputs: &[&[u32]], params: &[u32], out: &mut [u32]) {
    let (m, n) = (params[0] as usize, params[1] as usize);
    let [len, mut rate, decay, over, size] = [2, 3, 4, 5, 6].map(|i| f32::from_bits(params[i]));
    let [w, g, r, c, s] = [0, 1, 2, 3, 4].map(|i| floats(inputs[i]));
    if size >= 0.0 {
        rate *= least((s[0] / len).sqrt(), size);
    }
    let step = rate / least((s[1] / len).sqrt() * over, 1.0);
    in_parts(bytemuck::cast_slice_mut(out), 1, |start, out| {
        by_rows(n, start, start + out.len(), |e, row, column| {
            let c = &c[row / m * n + column..][..e.len()];
            let out = &mut out[e.start - start..e.end - start];
            outer_move_best(&w[e.clone()], &g[e], 1.0 - rate * decay, step * r[row], c, out);
        });
    });
}
