//! CPU kernels of transformer decoders in one pass: attention, RMS normalization, rotary embedding
//! and SwiGLU.

use super::*;
use crate::backend::simd::widest_fma;
use crate::backend::threads;

/// Loops with fewer multiplications run on the calling thread.
const SERIAL: usize = 1 << 18;
/// Queries of a head that are multiplied together.
const BLOCK: usize = 32;

#[inline(always)]
fn madd<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// `scale * q . k[r]` for `R` rows of `k`. A function that is always inlined and not a closure: one
/// compiled apart would lose the instruction set, and call the C library for every `mul_add`.
#[inline(always)]
fn dot_rows<const FMA: bool, const R: usize>(q: &[f32], k: &[f32], scale: f32) -> [f32; R] {
    let d = q.len();
    let k = &k[..R * d];
    let mut acc = [[0.0f32; 16]; R];
    let whole = d / 16 * 16;
    for at in (0..whole).step_by(16) {
        let q: &[f32; 16] = q[at..at + 16].try_into().unwrap();
        for r in 0..R {
            let k: &[f32; 16] = k[r * d + at..][..16].try_into().unwrap();
            for i in 0..16 {
                acc[r][i] = madd::<FMA>(q[i], k[i], acc[r][i]);
            }
        }
    }
    let mut out = [0.0; R];
    for r in 0..R {
        let mut sum = 0.0;
        for i in whole..d {
            sum += q[i] * k[r * d + i];
        }
        for v in acc[r] {
            sum += v;
        }
        out[r] = scale * sum;
    }
    out
}

/// `scores[j] = scale * q . k[j]` for the rows of `k`.
#[inline(always)]
fn dots<const FMA: bool>(q: &[f32], k: &[f32], scale: f32, scores: &mut [f32]) {
    let d = q.len();
    let whole = scores.len() / 4 * 4;
    for j in (0..whole).step_by(4) {
        scores[j..j + 4].copy_from_slice(&dot_rows::<FMA, 4>(q, &k[j * d..], scale));
    }
    for j in whole..scores.len() {
        scores[j] = dot_rows::<FMA, 1>(q, &k[j * d..], scale)[0];
    }
}

/// `out += sum p[j] v[j]` over the rows of `v`, four at a time.
#[inline(always)]
fn weigh<const FMA: bool>(p: &[f32], v: &[f32], out: &mut [f32]) {
    let d = out.len();
    let whole = p.len() / 4 * 4;
    for (p, v) in p.as_chunks::<4>().0.iter().zip(v.chunks_exact(4 * d)) {
        let (v0, v) = v.split_at(d);
        let (v1, v) = v.split_at(d);
        let (v2, v3) = v.split_at(d);
        for i in 0..d {
            let a = madd::<FMA>(p[0], v0[i], out[i]);
            let a = madd::<FMA>(p[1], v1[i], a);
            let a = madd::<FMA>(p[2], v2[i], a);
            out[i] = madd::<FMA>(p[3], v3[i], a);
        }
    }
    for (p, v) in p[whole..].iter().zip(v[whole * d..].chunks_exact(d)) {
        for (o, v) in out.iter_mut().zip(v) {
            *o = madd::<FMA>(*p, *v, *o);
        }
    }
}

widest_fma!(dots_best, dots, (q: &[f32], k: &[f32], scale: f32, scores: &mut [f32]));
widest_fma!(weigh_best, weigh, (p: &[f32], v: &[f32], out: &mut [f32]));

/// Opens blocks of `Q8_0`: a scale in `F16` and 32 codes.
#[inline(always)]
fn open<const FMA: bool>(blocks: &[[u8; 34]], out: &mut [[f32; 32]]) {
    for (b, out) in blocks.iter().zip(out) {
        let scale = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let codes: &[u8; 32] = b[2..].try_into().unwrap();
        for i in 0..32 {
            out[i] = scale * f32::from(codes[i] as i8);
        }
    }
}
widest_fma!(open_best, open, (blocks: &[[u8; 34]], out: &mut [[f32; 32]]));

/// Rows `from..to` of `d` keys or values, widened into `wide` if they are stored in `F16` or `Q8_0`.
fn rows<'a>(
    b: &'a Buf,
    (dtype, d): (DType, usize),
    [from, to]: [usize; 2],
    wide: &'a mut Vec<f32>,
) -> &'a [f32] {
    let at = from * d;
    let len = (to - from) * d;
    if dtype == DType::F32 {
        return &data(b)[at..][..len];
    }
    if wide.len() < len {
        wide.resize(len, 0.0);
    }
    if dtype == DType::Q8_0 {
        let blocks = &view::<u8>(b)[at / 32 * 34..][..len / 32 * 34];
        open_best(blocks.as_chunks().0, wide[..len].as_chunks_mut().0);
        return &wide[..len];
    }
    halves::open_f16(&view::<f16>(b)[at..][..len], &mut wide[..len]);
    &wide[..len]
}

/// One query over the `seen` keys from row `first` on.
fn one_query(
    (dtype, scale): (DType, f32),
    (q, k, v): (&[f32], &Buf, &Buf),
    (first, seen): (usize, usize),
    out: &mut [f32],
    memory: &mut [Vec<f32>; 3],
) {
    // Rows that fit in the first-level cache once widened.
    const PART: usize = 64;
    let stored = (dtype, q.len());
    let step = if dtype == DType::F32 {
        seen.max(1)
    } else {
        PART
    };
    let [wide, scores, p] = memory;
    scores.resize(seen, 0.0);
    p.resize(seen, 0.0);
    for from in (0..seen).step_by(step) {
        let to = (from + step).min(seen);
        let k = rows(k, stored, [first + from, first + to], wide);
        dots_best(q, k, scale, &mut scores[from..to]);
    }
    softmax_best(scores, p, seen, 1, false);
    out.fill(0.0);
    for from in (0..seen).step_by(step) {
        let to = (from + step).min(seen);
        let v = rows(v, stored, [first + from, first + to], wide);
        weigh_best(&p[from..to], v, out);
    }
}

/// `c = scale a b` on this thread, all row-major, `a` `m x k` and `b` `k x n`, or `n x k` with `tb`.
#[allow(clippy::too_many_arguments)]
fn product(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    [m, k, n]: [usize; 3],
    stride: usize,
    tb: bool,
    scale: f32,
) {
    let (b_rs, b_cs) = if tb { (1, k as isize) } else { (n as isize, 1) };
    assert!(m > 0 && k > 0 && n > 0);
    assert!(stride >= k && a.len() >= (m - 1) * stride + k && b.len() >= k * n && c.len() >= m * n);
    // SAFETY: the assert bounds the three matrices.
    unsafe {
        crate::gemm::gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            stride as isize,
            b.as_ptr(),
            b_cs,
            b_rs,
            0.0,
            scale,
            false,
            false,
            false,
            crate::gemm::Parallelism::None,
        )
    }
}

/// Queries `first..first + out.len() / d` of a head, through matrix products.
fn many_queries(
    a: &Attention,
    (q, k, v): (&[f32], &Buf, &Buf),
    (kv, first): (usize, usize),
    out: &mut [f32],
    memory: &mut [Vec<f32>; 3],
) {
    let count = out.len() / a.d;
    let seen = a.visible(first + count - 1);
    let [wide, scores, p] = memory;
    scores.resize(count * seen, 0.0);
    p.resize(count * seen, 0.0);
    let (stored, kept) = ((a.dtype, a.d), [kv * a.room, kv * a.room + seen]);
    let k = rows(k, stored, kept, wide);
    product(q, k, scores, [count, a.d, seen], a.d, true, a.scale);
    let lines = scores.chunks_exact(seen).zip(p.chunks_exact_mut(seen));
    for (i, (s, p)) in lines.enumerate() {
        let n = a.visible(first + i);
        softmax_best(&s[..n], &mut p[..n], n, 1, false);
        p[n..].fill(0.0);
    }
    let v = rows(v, stored, kept, wide);
    product(p, v, out, [count, seen, a.d], seen, false, 1.0);
}

pub(super) fn attention(q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Option<Buf> {
    let &Attention {
        batch,
        heads,
        kv_heads,
        tq,
        tk,
        d,
        ..
    } = a;
    if a.visible(0) == 0 || batch * heads * tq * d == 0 {
        // A query without keys: let the composed operations say what that gives.
        return None;
    }
    let lines = batch * heads * tq;
    let q = &data(q)[..lines * d];
    let mut out = scratch(lines * d);
    // With few queries, packing for the products costs more than it saves.
    let few = tq < 4;
    let block = if few { 1 } else { BLOCK };
    let per_head = tq.div_ceil(block);
    let tasks = batch * heads * per_head;
    let ptr = Ptr(out.as_mut_ptr());
    let task = |memory: &mut [Vec<f32>; 3], t: usize| {
        let (head, first) = (t / per_head, t % per_head * block);
        let count = block.min(tq - first);
        let at = (head * tq + first) * d;
        // SAFETY: every task writes queries of its own.
        let out = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(at), count * d) };
        let kv = head / (heads / kv_heads);
        let q = &q[at..][..count * d];
        if few {
            one_query((a.dtype, a.scale), (q, k, v), (kv * a.room, a.visible(first)), out, memory);
        } else {
            many_queries(a, (q, k, v), (kv, first), out, memory);
        }
    };
    if lines * tk * d < SERIAL {
        let mut memory = Default::default();
        (0..tasks).for_each(|t| task(&mut memory, t));
    } else {
        threads::run_with(tasks, Default::default, task);
    }
    Some(buf(out))
}

/// Attention with a mask, in blocks of queries like [`attention`]. Inputs and parameters as in
/// `native/attention.c`, for any `d`.
pub(crate) fn attention_masked(inputs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [heads, kv_heads, tq, tk, room, d] = [0, 1, 2, 3, 4, 5].map(|i| p[i] as usize);
    let (causal, scale, kind) = (p[6] != 0, f32::from_bits(p[7]), p[8]);
    let steps = [9, 10, 11, 12].map(|i| p[i] as usize);
    let [q, k, v] = [0, 1, 2].map(|i| bytemuck::cast_slice::<u32, f32>(inputs[i]));
    let mask = inputs[3];
    let hides = |word: u32| if kind == 1 { word == 0 } else { f32::from_bits(word) == f32::NEG_INFINITY };
    let lines = out.len() / d;
    let per_head = tq.div_ceil(BLOCK);
    let ptr = Ptr(bytemuck::cast_slice_mut::<u32, f32>(out).as_mut_ptr());
    let task = |memory: &mut [Vec<f32>; 2], t: usize| {
        let (head, first) = (t / per_head, t % per_head * BLOCK);
        let count = BLOCK.min(tq - first);
        let mask = &mask[head / heads * steps[0] + head % heads * steps[1] + first * steps[2]..];
        // Keys up to the last one that each query sees, or all if it sees none: the result is NaN then.
        let mut ends = [0; BLOCK];
        for (i, end) in ends[..count].iter_mut().enumerate() {
            let all = if causal { (tk + first + i + 1).saturating_sub(tq).min(tk) } else { tk };
            let last = (0..all).rev().find(|j| !hides(mask[i * steps[2] + j * steps[3]]));
            *end = last.map_or(all, |j| j + 1);
        }
        let seen = ends.into_iter().max().unwrap();
        let [scores, p] = memory;
        scores.resize(count * seen, 0.0);
        p.resize(count * seen, 0.0);
        let at = (head * tq + first) * d;
        let from = (head / heads * kv_heads + head % heads / (heads / kv_heads)) * room * d;
        product(&q[at..][..count * d], &k[from..][..seen * d], scores, [count, d, seen], d, true, scale);
        for (i, (s, p)) in scores.chunks_exact_mut(seen).zip(p.chunks_exact_mut(seen)).enumerate() {
            let n = ends[i];
            for (j, s) in s[..n].iter_mut().enumerate() {
                let word = mask[i * steps[2] + j * steps[3]];
                *s = match kind {
                    1 if word == 0 => f32::NEG_INFINITY,
                    1 => *s,
                    _ => *s + f32::from_bits(word),
                };
            }
            softmax_best(&s[..n], &mut p[..n], n, 1, false);
            p[n..].fill(0.0);
        }
        // SAFETY: every task writes queries of its own.
        let out = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(at), count * d) };
        product(p, &v[from..][..seen * d], out, [count, seen, d], seen, false, 1.0);
    };
    let tasks = lines / tq * per_head;
    if lines * tk * d < SERIAL {
        let mut memory = Default::default();
        (0..tasks).for_each(|t| task(&mut memory, t));
    } else {
        threads::run_with(tasks, Default::default, task);
    }
}

/// Query `i` of every head over `at[2 * i + 1]` rows from `at[2 * i]` on.
pub(super) fn attention_rows(q: &Buf, k: &Buf, v: &Buf, at: &[i32], a: &RowAttention) -> Buf {
    let &RowAttention { heads, kv_heads, n, room, d, .. } = a;
    let q = &data(q)[..heads * n * d];
    let mut out = scratch(q.len());
    let ptr = Ptr(out.as_mut_ptr());
    let task = |memory: &mut [Vec<f32>; 3], t: usize| {
        let (head, i) = (t / n, t % n);
        // SAFETY: every task writes a query of its own.
        let out = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(t * d), d) };
        let kv = head / (heads / kv_heads);
        let rows = (kv * room + at[2 * i] as usize, at[2 * i + 1] as usize);
        one_query((a.dtype, a.scale), (&q[t * d..][..d], k, v), rows, out, memory);
    };
    let seen: usize = at.as_chunks::<2>().0.iter().map(|at| at[1] as usize).sum();
    if heads * seen * d < SERIAL {
        let mut memory = Default::default();
        (0..heads * n).for_each(|t| task(&mut memory, t));
    } else {
        threads::run_with(heads * n, Default::default, task);
    }
    buf(out)
}

#[inline(always)]
fn rms_rows<const FMA: bool>(
    x: &[f32],
    scale: Option<&[f32]>,
    out: &mut [f32],
    n: usize,
    eps: f32,
) {
    for (x, out) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let mut lanes = [0.0f32; 16];
        let (xs, tail) = x.as_chunks::<16>();
        for x in xs {
            for i in 0..16 {
                lanes[i] = madd::<FMA>(x[i], x[i], lanes[i]);
            }
        }
        let sum = lanes.iter().sum::<f32>() + tail.iter().map(|v| v * v).sum::<f32>();
        let r = 1.0 / (sum / n as f32 + eps).sqrt();
        match scale {
            Some(w) => {
                for ((o, &x), &w) in out.iter_mut().zip(x).zip(w) {
                    *o = x * r * w;
                }
            }
            None => out.iter_mut().zip(x).for_each(|(o, &x)| *o = x * r),
        }
    }
}
widest_fma!(rms_best, rms_rows, (x: &[f32], scale: Option<&[f32]>, out: &mut [f32], n: usize, eps: f32));

pub(super) fn rms_norm(x: &[f32], scale: Option<&[f32]>, rows: usize, n: usize, eps: f32) -> Buf {
    let x = &x[..rows * n];
    let scale = scale.map(|s| &s[..n]);
    let mut out = scratch(x.len());
    if n > 0 {
        for_rows(&mut out, n, |s, c| {
            rms_best(&x[s..s + c.len()], scale, c, n, eps)
        });
    }
    buf(out)
}

/// One row of `dims` values and what is left of it.
#[inline(always)]
fn rotate_row<const FMA: bool>(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    interleaved: bool,
    out: &mut [f32],
) {
    let half = cos.len();
    let sin = &sin[..half];
    out[2 * half..].copy_from_slice(&x[2 * half..]);
    if interleaved {
        let pairs = x.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<2>().0);
        for (([a, b], o), (&c, &s)) in pairs.zip(cos.iter().zip(sin)) {
            *o = [a * c - b * s, b * c + a * s];
        }
        return;
    }
    let (a, b) = (&x[..half], &x[half..2 * half]);
    let (oa, ob) = out[..2 * half].split_at_mut(half);
    for i in 0..half {
        oa[i] = a[i] * cos[i] - b[i] * sin[i];
        ob[i] = b[i] * cos[i] + a[i] * sin[i];
    }
}
widest_fma!(rotate_best, rotate_row, (x: &[f32], cos: &[f32], sin: &[f32], interleaved: bool, out: &mut [f32]));

pub(super) fn rope(x: &[f32], cos: &[f32], sin: &[f32], r: &Rotary) -> Buf {
    let (d, half) = (r.d, r.dims / 2);
    let mut out = scratch(r.outer * r.time * d);
    if d > 0 {
        for_rows(&mut out, d, |s, c| {
            for (i, o) in c.chunks_exact_mut(d).enumerate() {
                let line = s / d + i;
                let t = line % r.time * half;
                rotate_best(
                    &x[line * d..][..d],
                    &cos[t..][..half],
                    &sin[t..][..half],
                    r.interleaved,
                    o,
                );
            }
        });
    }
    buf(out)
}

/// The exponential is that of [`exp_neg`], so both signs go through `e^-|x|`.
#[inline(always)]
fn silu_of(x: f32) -> f32 {
    let e = exp_neg(-x.abs());
    x * ((if x > 0.0 { 1.0 } else { e }) / (1.0 + e))
}

#[inline(always)]
fn swiglu_rows<const FMA: bool>(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = silu_of(g) * u;
    }
}
widest_fma!(swiglu_best, swiglu_rows, (gate: &[f32], up: &[f32], out: &mut [f32]));

pub(super) fn swiglu(gate: &[f32], up: &[f32], len: usize) -> Buf {
    let mut out = scratch(len);
    for_rows(&mut out, 1, |s, c| {
        swiglu_best(&gate[s..s + c.len()], &up[s..s + c.len()], c)
    });
    buf(out)
}

/// The gated delta rule of one head: `x` are the values, `s` its state `[dk, dv]`, `old` memory for
/// a row of it.
#[inline(always)]
fn delta_head<const FMA: bool>(
    [q, k, x]: [&[f32]; 3],
    [decay, gain]: [&[f32]; 2],
    s: &mut [f32],
    out: &mut [f32],
    old: &mut [f32],
    dk: usize,
) {
    let dv = old.len();
    for (t, (x, out)) in x.chunks_exact(dv).zip(out.chunks_exact_mut(dv)).enumerate() {
        let (q, k) = (&q[t * dk..][..dk], &k[t * dk..][..dk]);
        old.fill(0.0);
        weigh::<FMA>(k, s, old);
        for (o, x) in old.iter_mut().zip(x) {
            *o = (x - decay[t] * *o) * gain[t];
        }
        out.fill(0.0);
        for ((s, k), q) in s.chunks_exact_mut(dv).zip(k).zip(q) {
            for ((s, o), y) in s.iter_mut().zip(&*old).zip(&mut *out) {
                *s = madd::<FMA>(*k, *o, decay[t] * *s);
                *y = madd::<FMA>(*q, *s, *y);
            }
        }
    }
}
widest_fma!(delta_best, delta_head, (qkv: [&[f32]; 3], gates: [&[f32]; 2], s: &mut [f32], out: &mut [f32], old: &mut [f32], dk: usize));

pub(super) fn gated_delta(qkv: [&[f32]; 3], gates: [&[f32]; 2], state: &[f32], d: Delta) -> Buf {
    let Delta { heads, time, dk, dv } = d;
    let (outputs, size) = (heads * time * dv, dk * dv);
    let mut out = scratch(outputs + heads * size);
    out[outputs..].copy_from_slice(&state[..heads * size]);
    let ptr = Ptr(out.as_mut_ptr());
    let task = |old: &mut Vec<f32>, h: usize| {
        old.resize(dv, 0.0);
        // SAFETY: every head has outputs and a state of its own.
        let (y, s) = unsafe {
            (
                std::slice::from_raw_parts_mut(ptr.get().add(h * time * dv), time * dv),
                std::slice::from_raw_parts_mut(ptr.get().add(outputs + h * size), size),
            )
        };
        let [q, k, x] = qkv;
        let own = |n: usize| h * time * n..(h + 1) * time * n;
        delta_best([&q[own(dk)], &k[own(dk)], &x[own(dv)]], gates.map(|g| &g[own(1)]), s, y, old, dk);
    };
    if 3 * heads * time * size < SERIAL {
        let mut old = Vec::new();
        (0..heads).for_each(|h| task(&mut old, h));
    } else {
        threads::run_with(heads, Vec::new, task);
    }
    buf(out)
}

/// Channels that a thread takes through a whole sequence: their states stay in its first-level cache.
const CHANNELS: usize = 64;

/// The selective scan of the channels from `first` on, as many as `h` has states of `n`. `y` is that of
/// all the channels, `[time, dim]`.
#[inline(always)]
fn selective_channels<const FMA: bool>(
    [u, delta, b, c]: [&[f32]; 4],
    a: &[f32],
    h: &mut [f32],
    y: &Ptr,
    [first, dim, n]: [usize; 3],
) {
    let count = h.len() / n;
    let whole = n / 16 * 16;
    for t in 0..u.len() / dim {
        let (u, delta) = (&u[t * dim + first..][..count], &delta[t * dim + first..][..count]);
        let (b, c) = (&b[t * n..][..n], &c[t * n..][..n]);
        for i in 0..count {
            let (h, a) = (&mut h[i * n..][..n], &a[i * n..][..n]);
            let (u, delta) = (u[i], delta[i]);
            let mut acc = [0.0f32; 16];
            for at in (0..whole).step_by(16) {
                // Arrays and no closures, or the exponentials are not computed together.
                let h: &mut [f32; 16] = (&mut h[at..at + 16]).try_into().unwrap();
                let a: &[f32; 16] = a[at..at + 16].try_into().unwrap();
                let b: &[f32; 16] = b[at..at + 16].try_into().unwrap();
                let c: &[f32; 16] = c[at..at + 16].try_into().unwrap();
                for j in 0..16 {
                    h[j] = madd::<FMA>(curve::exp::<FMA>(delta * a[j]), h[j], delta * b[j] * u);
                    acc[j] = madd::<FMA>(h[j], c[j], acc[j]);
                }
            }
            // In halves: one after another, the 16 sums took longer than all the rest.
            let mut half = 8;
            while half > 0 {
                for j in 0..half {
                    acc[j] += acc[j + half];
                }
                half /= 2;
            }
            let mut sum = acc[0];
            for j in whole..n {
                h[j] = madd::<FMA>(curve::exp::<FMA>(delta * a[j]), h[j], delta * b[j] * u);
                sum += h[j] * c[j];
            }
            // SAFETY: the row has `dim` values, and no other thread writes those of these channels.
            unsafe { *y.get().add(t * dim + first + i) = sum };
        }
    }
}
widest_fma!(selective_best, selective_channels, (udbc: [&[f32]; 4], a: &[f32], h: &mut [f32], y: &Ptr, sizes: [usize; 3]));

pub(super) fn selective_scan(udbc: [&[f32]; 4], a: &[f32], state: &[f32], s: Selective) -> Buf {
    let Selective { batch, time, dim, n } = s;
    let (outputs, size) = (batch * time * dim, dim * n);
    let mut out = scratch(outputs + batch * size);
    let ptr = Ptr(out.as_mut_ptr());
    let parts = dim.div_ceil(CHANNELS);
    let task = |t: usize| {
        let (at, first) = (t / parts, t % parts * CHANNELS);
        let count = CHANNELS.min(dim - first);
        // SAFETY: every sequence has outputs, and every channel a state of its own after them.
        let (y, h) = unsafe { (Ptr(ptr.get().add(at * time * dim)), ptr.part(outputs + at * size + first * n, count * n)) };
        h.copy_from_slice(&state[at * size + first * n..][..count * n]);
        let [u, delta, b, c] = udbc;
        let own = |n: usize| at * time * n..(at + 1) * time * n;
        let udbc = [&u[own(dim)], &delta[own(dim)], &b[own(n)], &c[own(n)]];
        selective_best(udbc, &a[first * n..][..count * n], h, &y, [first, dim, n]);
    };
    // An exponential takes as long as several products.
    if 32 * batch * time * size < SERIAL {
        (0..batch * parts).for_each(task);
    } else {
        threads::run(batch * parts, task);
    }
    buf(out)
}
