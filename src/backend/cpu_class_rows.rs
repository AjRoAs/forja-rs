//! The CPU forms of `class_rows` and `class_rows_grad` of sequences.rs: the cross-entropy of each row of
//! logits without writing its `log_softmax`, and its gradient. Loops go over whole arrays of lanes and
//! have no branches, so that they vectorize.

use super::super::cpu::{Ptr, for_rows};
use super::super::simd::widest_fma;
use super::super::threads;
use super::{Classes, SOFT, WEIGHTED, floats};
use std::prelude::v1::*;

/// Values taken at a time.
const LANES: usize = 32;
/// Values of a task, at least.
const TASK: usize = 1 << 15;

/// `e^x` for `x <= 0`, 0 below the smallest normal number. NaN stays NaN.
#[inline(always)]
fn exp<const FMA: bool>(x: f32) -> f32 {
    // Adding it rounds to an integer, which is then also in the low bits of the sum.
    const MAGIC: f32 = 12_582_912.0;
    let ma = |a: f32, b: f32, c: f32| if FMA { a.mul_add(b, c) } else { a * b + c };
    let c = if x < -87.0 { -87.0 } else { x };
    let t = ma(c, std::f32::consts::LOG2_E, MAGIC);
    let n = t - MAGIC;
    let r = ma(n, 2.121_944_4e-4, ma(n, -0.693_359_4, c));
    let p = ma(1.987_569_1e-4, r, 1.398_199_9e-3);
    let p = ma(p, r, 8.333_452e-3);
    let p = ma(p, r, 4.166_579_6e-2);
    let p = ma(p, r, 1.666_666_5e-1);
    let p = ma(p, r, 0.5);
    let p = ma(p, r * r, r) + 1.0;
    let scale = f32::from_bits(t.to_bits().wrapping_sub(MAGIC.to_bits()).wrapping_add(127) << 23);
    if x < -87.0 { 0.0 } else { p * scale }
}

#[inline(always)]
fn largest(x: &[f32]) -> f32 {
    let (chunks, tail) = x.as_chunks::<LANES>();
    let mut top = [f32::NEG_INFINITY; LANES];
    for c in chunks {
        for i in 0..LANES {
            top[i] = if c[i] > top[i] { c[i] } else { top[i] };
        }
    }
    top.iter().chain(tail).fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m })
}

/// Sums over a row with maximum `m`: `e^(v - m)` of all but the maxima, how many maxima there are, and
/// `q (m - v)` and `q` if `FAR`, where `q(j)` are lanes `j..` of what each value counts.
#[inline(always)]
fn sums<const FMA: bool, const FAR: bool>(x: &[f32], m: f32, q: impl Fn(usize) -> f32) -> [f32; 4] {
    let mut acc = [[0.0f32; LANES]; 4];
    let add = |acc: &mut [[f32; LANES]; 4], i: usize, j: usize, v: f32| {
        let tie = v == m;
        acc[0][i] += if tie { 0.0 } else { exp::<FMA>(v - m) };
        acc[1][i] += if tie { 1.0 } else { 0.0 };
        if FAR {
            let q = q(j);
            // What counts nothing adds nothing, whatever its value.
            acc[2][i] += if q == 0.0 { 0.0 } else { q * (m - v) };
            acc[3][i] += q;
        }
    };
    let (chunks, tail) = x.as_chunks::<LANES>();
    for (n, c) in chunks.iter().enumerate() {
        for (i, &v) in c.iter().enumerate() {
            add(&mut acc, i, n * LANES + i, v);
        }
    }
    for (i, &v) in tail.iter().enumerate() {
        add(&mut acc, i, chunks.len() * LANES + i, v);
    }
    acc.map(|a| a.iter().sum())
}

struct Job<'a> {
    a: &'a [f32],
    targets: &'a [u32],
    weights: &'a [f32],
    k: Classes<'a>,
}

impl Job<'_> {
    /// The three numbers of a row, as `native/class_rows.c` says.
    #[inline(always)]
    fn row<const FMA: bool>(&self, g: usize) -> [f32; 3] {
        let (k, n) = (&self.k, self.k.classes);
        let x = &self.a[g * n..][..n];
        let even = k.smoothing / n as f32;
        let lift = |s: f32, ties: f32| (s + (ties - 1.0)).ln_1p();
        if k.has(SOFT) {
            let p = &floats(self.targets)[g * n..][..n];
            let m = largest(x);
            let [s, ties, far, mass] = sums::<FMA, true>(x, m, |j| p[j] * (1.0 - k.smoothing) + even);
            let lift = lift(s, ties);
            return [far + mass * lift, m, mass / (s + ties)];
        }
        let t = self.targets[g];
        if k.ignored.contains(&t) {
            return [0.0; 3];
        }
        let (m, t) = (largest(x), t as usize);
        let weighted = k.has(WEIGHTED);
        let far;
        let [s, ties, ..] = if k.smoothing == 0.0 {
            far = 0.0;
            sums::<FMA, false>(x, m, |_| 0.0)
        } else {
            let all = if weighted {
                sums::<FMA, true>(x, m, |j| self.weights[j])
            } else {
                sums::<FMA, true>(x, m, |_| 1.0)
            };
            far = all[2];
            all
        };
        let lift = lift(s, ties);
        let (mut loss, mut total) = (0.0, 0.0);
        if t < n {
            total = (1.0 - k.smoothing) * if weighted { self.weights[t] } else { 1.0 };
            loss = total * ((m - x[t]) + lift);
        }
        if k.smoothing > 0.0 {
            let every = if weighted { self.weights[n] } else { n as f32 };
            loss += even * (far + every * lift);
            total += even * every;
        }
        [loss, m, total / (s + ties)]
    }
}

#[inline(always)]
fn losses<const FMA: bool>(job: &Job, rows: usize, from: usize, to: usize, out: &Ptr) {
    for g in from..to {
        for (i, v) in job.row::<FMA>(g).into_iter().enumerate() {
            // SAFETY: the result has three parts of `rows` numbers, and each row belongs to one task.
            unsafe { out.part(i * rows + g, 1)[0] = v };
        }
    }
}
widest_fma!(losses_best, losses, (job: &Job, rows: usize, from: usize, to: usize, out: &Ptr));

pub(super) fn class_rows(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let rows = p[0] as usize;
    let job = Job { a: floats(inputs[0]), targets: inputs[1], weights: floats(inputs[2]), k: Classes::of_rows(p) };
    assert_eq!(out.len(), 3 * rows);
    let each = TASK.div_ceil(job.k.classes);
    let to = Ptr(bytemuck::cast_slice_mut::<u32, f32>(out).as_mut_ptr());
    threads::spread(rows.div_ceil(each), |i| losses_best(&job, rows, i * each, ((i + 1) * each).min(rows), &to));
}

/// `(e^(a - top) total - share) g`, with `share` as in `class_rows`.
#[inline(always)]
fn slopes<const FMA: bool>(job: &Job, first: usize, of: &[f32], g: &[f32], out: &mut [f32]) {
    let (k, n) = (&job.k, job.k.classes);
    let rows = g.len();
    let even = k.smoothing / n as f32;
    for (r, o) in out.chunks_mut(n).enumerate() {
        let r = first + r;
        let (x, g) = (&job.a[r * n..][..n], g[r]);
        let (top, total) = (of[rows + r], of[2 * rows + r]);
        if k.has(SOFT) {
            let p = &floats(job.targets)[r * n..][..n];
            for ((o, &x), &p) in o.iter_mut().zip(x).zip(p) {
                *o = (exp::<FMA>(x - top) * total - (p * (1.0 - k.smoothing) + even)) * g;
            }
            continue;
        }
        let t = job.targets[r];
        if k.ignored.contains(&t) {
            o.fill(0.0);
            continue;
        }
        if k.has(WEIGHTED) {
            for ((o, &x), &w) in o.iter_mut().zip(x).zip(job.weights) {
                *o = (exp::<FMA>(x - top) * total - even * w) * g;
            }
        } else {
            for (o, &x) in o.iter_mut().zip(x) {
                *o = (exp::<FMA>(x - top) * total - even) * g;
            }
        }
        let t = t as usize;
        if t < n {
            let w = if k.has(WEIGHTED) { job.weights[t] } else { 1.0 };
            o[t] = (exp::<FMA>(x[t] - top) * total - (even * w + (1.0 - k.smoothing) * w)) * g;
        }
    }
}
widest_fma!(slopes_best, slopes, (job: &Job, first: usize, of: &[f32], g: &[f32], out: &mut [f32]));

pub(super) fn class_rows_grad(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let job = Job { a: floats(inputs[0]), targets: inputs[1], weights: floats(inputs[2]), k: Classes::of_rows(p) };
    let (rows, n) = (p[0] as usize, job.k.classes);
    let (of, g) = (floats(inputs[3]), &floats(inputs[4])[..rows]);
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    for_rows(out, n, |start, part| slopes_best(&job, start / n, of, g, part));
}

/// The gradient of a softmax over rows of `n` values `y`, or of its logarithm, from that of the result.
#[inline(always)]
fn softmax_slopes<const FMA: bool>(y: &[f32], g: &[f32], n: usize, log: bool, out: &mut [f32]) {
    for ((y, g), o) in y.chunks_exact(n).zip(g.chunks_exact(n)).zip(out.chunks_exact_mut(n)) {
        let mut acc = [0.0f32; LANES];
        let ((ys, y_tail), (gs, g_tail)) = (y.as_chunks::<LANES>(), g.as_chunks::<LANES>());
        for (y, g) in ys.iter().zip(gs) {
            for i in 0..LANES {
                acc[i] += if log { g[i] } else { g[i] * y[i] };
            }
        }
        let tail: f32 = y_tail.iter().zip(g_tail).map(|(y, g)| if log { *g } else { g * y }).sum();
        let sum = acc.iter().sum::<f32>() + tail;
        if log {
            for ((o, &y), &g) in o.iter_mut().zip(y).zip(g) {
                *o = g - exp::<FMA>(y) * sum;
            }
        } else {
            for ((o, &y), &g) in o.iter_mut().zip(y).zip(g) {
                *o = g * y - y * sum;
            }
        }
    }
}
widest_fma!(softmax_slopes_best, softmax_slopes, (y: &[f32], g: &[f32], n: usize, log: bool, out: &mut [f32]));

pub(super) fn softmax_grad(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (y, g, n) = (floats(inputs[0]), floats(inputs[1]), p[1] as usize);
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    for_rows(out, n, |start, part| {
        let len = part.len();
        softmax_slopes_best(&y[start..][..len], &g[start..][..len], n, p[2] != 0, part);
    });
}

/// `norm_grad` of `native/class_rows.c` for some rows of `n` values `x`, with `scale` empty if there is none.
#[inline(always)]
fn norm_slopes<const FMA: bool>(x: &[f32], g: &[f32], scale: &[f32], n: usize, eps: f32, out: &mut [f32]) {
    // The sums of `f` of the two rows, a register of lanes at a time.
    #[inline(always)]
    fn sums(x: &[f32], h: &[f32], f: impl Fn(f32, f32) -> [f32; 2]) -> [f32; 2] {
        let (mut a, mut b) = ([0.0f32; LANES], [0.0f32; LANES]);
        let ((xs, x_tail), (hs, h_tail)) = (x.as_chunks::<LANES>(), h.as_chunks::<LANES>());
        for (x, h) in xs.iter().zip(hs) {
            for i in 0..LANES {
                let [p, q] = f(x[i], h[i]);
                a[i] += p;
                b[i] += q;
            }
        }
        for (i, (&x, &h)) in x_tail.iter().zip(h_tail).enumerate() {
            let [p, q] = f(x, h);
            a[i] += p;
            b[i] += q;
        }
        [a, b].map(|v| v.iter().sum::<f32>() / x.len() as f32)
    }
    for ((x, g), o) in x.chunks_exact(n).zip(g.chunks_exact(n)).zip(out.chunks_exact_mut(n)) {
        if scale.is_empty() {
            o.copy_from_slice(g);
        } else {
            for ((o, &g), &w) in o.iter_mut().zip(g).zip(scale) {
                *o = g * w;
            }
        }
        let [mean, d] = sums(x, o, |x, h| [x, h]);
        let [var, k] = sums(x, o, |x, h| [(x - mean) * (x - mean), (x - mean) * h]);
        let v = 1.0 / (var + eps);
        let (k, inv) = (k * v, v.sqrt());
        for (o, &x) in o.iter_mut().zip(x) {
            *o = (*o - d - (x - mean) * k) * inv;
        }
    }
}
widest_fma!(norm_slopes_best, norm_slopes, (x: &[f32], g: &[f32], scale: &[f32], n: usize, eps: f32, out: &mut [f32]));

pub(super) fn norm_grad(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (x, g, n) = (floats(inputs[0]), floats(inputs[1]), p[1] as usize);
    let scale = if p[3] != 0 { &floats(inputs[2])[..n] } else { &[] };
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    for_rows(out, n, |start, part| {
        let len = part.len();
        norm_slopes_best(&x[start..][..len], &g[start..][..len], scale, n, f32::from_bits(p[2]), part);
    });
}
