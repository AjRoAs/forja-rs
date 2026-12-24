use crate::rayon::prelude::*;
use std::prelude::v1::*;

pub(super) fn choose(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let mask = bytemuck::cast_slice::<u32, u8>(xs[2]);
    let (a, b) = (xs[0], xs[1]);
    out.par_chunks_mut(16384)
        .enumerate()
        .for_each(|(chunk, dst)| {
            let start = chunk * 16384;
            let end = start + dst.len();
            let pairs = dst.iter_mut().zip(&mask[start..end]).zip(&b[start..end]);
            if p[0] != 0 {
                for ((v, &m), &y) in pairs {
                    *v = if m != 0 { a[0] } else { y };
                }
            } else {
                for (((v, &m), &y), &x) in pairs.zip(&a[start..end]) {
                    *v = if m != 0 { x } else { y };
                }
            }
        });
}

pub(super) fn lt(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let n = p[0] as usize;
    let a = bytemuck::cast_slice::<u32, f32>(xs[0]);
    let b = bytemuck::cast_slice::<u32, f32>(xs[1]);
    bytemuck::cast_slice_mut::<u32, u8>(out)[..n]
        .par_chunks_mut(16384)
        .enumerate()
        .for_each(|(chunk, dst)| {
            let start = chunk * 16384;
            let end = start + dst.len();
            for ((v, &x), &y) in dst.iter_mut().zip(&a[start..end]).zip(&b[start..end]) {
                *v = u8::from(x < y);
            }
        });
}

pub(super) fn triangle(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (rows, cols, k, lower) = (p[0] as usize, p[1] as usize, p[2] as i32, p[3] != 0);
    out.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
        let end =
            ((i % rows) as i64 + i64::from(k) + i64::from(lower)).clamp(0, cols as i64) as usize;
        let range = if lower { 0..end } else { end..cols };
        row[range.clone()].copy_from_slice(&xs[0][i * cols..][range]);
    });
}

const PART: usize = 1 << 14;

/// Element `i` of `[outer, n, inner]` moved `p[2]` places along the middle axis, wrapping around.
pub(super) fn roll(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (n, inner, shift) = (p[0] as usize, p[1] as usize, p[2] as usize);
    out.par_chunks_mut(n * inner)
        .zip(xs[0].par_chunks(n * inner))
        .for_each(|(dst, src)| {
            let cut = (n - shift) * inner;
            dst[..shift * inner].copy_from_slice(&src[cut..]);
            dst[shift * inner..].copy_from_slice(&src[..cut]);
        });
}

/// Index `j` of an axis of `n`, counted from the end when negative, and clamped as GPUs do.
fn wrap(j: i32, n: usize) -> usize {
    let j = if j < 0 {
        i64::from(j) + n as i64
    } else {
        i64::from(j)
    };
    j.clamp(0, n as i64 - 1) as usize
}

/// Element `idx[i]` along the middle axis of `[outer, n, inner]`, for indices `[outer, m, inner]`.
pub(super) fn take(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (n, m, inner) = (p[0] as usize, p[1] as usize, p[2] as usize);
    let (a, idx) = (xs[0], bytemuck::cast_slice::<u32, i32>(xs[1]));
    out.par_chunks_mut(PART)
        .enumerate()
        .for_each(|(part, dst)| {
            for (k, v) in dst.iter_mut().enumerate() {
                let i = part * PART + k;
                *v = a[(i / (m * inner) * n + wrap(idx[i], n)) * inner + i % inner];
            }
        });
}

/// How [`scatter`] combines one more value `v` into `w`.
fn combine(op: u32, w: f32, v: f32) -> f32 {
    match op {
        0 => w + v,
        1 if v > w || v.is_nan() => v,
        2 if v < w || v.is_nan() => v,
        _ => w,
    }
}

/// Values `[outer, m, inner]` combined in order into the middle axis of `[outer, n, inner]`,
/// starting from the own values: `p[3]` 0 sums, 1 takes the largest and 2 the smallest. In order,
/// as PyTorch on the CPU, so the result does not depend on scheduling.
pub(super) fn scatter(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (n, m, inner, op) = (p[0] as usize, p[1] as usize, p[2] as usize, p[3]);
    let (own, src) = (
        bytemuck::cast_slice::<u32, f32>(xs[0]),
        bytemuck::cast_slice::<u32, f32>(xs[2]),
    );
    let idx = bytemuck::cast_slice::<u32, i32>(xs[1]);
    let out = bytemuck::cast_slice_mut::<u32, f32>(out);
    // Tasks own a run of columns of one block, so writes never overlap.
    let width = inner.min(PART);
    let runs = inner.div_ceil(width);
    let blocks: Vec<&mut [f32]> = out.chunks_mut(n * inner).collect();
    let shared: Vec<_> = blocks
        .into_iter()
        .map(|b| std::sync::Mutex::new(b))
        .collect();
    (0..shared.len() * runs).into_par_iter().for_each(|task| {
        let (o, run) = (task / runs, task % runs);
        let cols = run * width..((run + 1) * width).min(inner);
        let base = o * n * inner;
        let mut acc = Vec::with_capacity(n * cols.len());
        for j in 0..n {
            acc.extend_from_slice(&own[base + j * inner..][cols.clone()]);
        }
        for k in 0..m {
            let row = (o * m + k) * inner;
            for (c, col) in cols.clone().enumerate() {
                let w = &mut acc[wrap(idx[row + col], n) * cols.len() + c];
                *w = combine(op, *w, src[row + col]);
            }
        }
        let mut block = shared[o].lock().unwrap();
        for (j, values) in acc.chunks(cols.len()).enumerate() {
            block[j * inner..][cols.clone()].copy_from_slice(values);
        }
    });
}
