use crate::backend::cpu::curve;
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
    let around = n >= AROUND;
    let (out, tail) = bytemuck::cast_slice_mut::<u32, u8>(out).split_at_mut(n);
    tail.fill(0);
    out
        .par_chunks_mut(16384)
        .enumerate()
        .for_each(|(chunk, dst)| {
            let start = chunk * 16384;
            let less = |dst: &mut [u8], at: usize| {
                let pairs = a[at..at + dst.len()].iter().zip(&b[at..]);
                dst.iter_mut().zip(pairs).for_each(|(v, (x, y))| *v = u8::from(x < y));
            };
            if !around {
                return less(dst, start);
            }
            let mut near = [0u8; 4096];
            for (k, dst) in dst.chunks_mut(4096).enumerate() {
                let near = &mut near[..dst.len()];
                less(near, start + k * 4096);
                curve::stream(near, dst);
            }
            curve::settle();
        });
}

pub(super) fn triangle(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (rows, cols, k, lower) = (p[0] as usize, p[1] as usize, p[2] as i32, p[3] != 0);
    out.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
        let end =
            ((i % rows) as i64 + i64::from(k) + i64::from(lower)).clamp(0, cols as i64) as usize;
        let range = if lower { 0..end } else { end..cols };
        row[if lower { end..cols } else { 0..end }].fill(0);
        row[range.clone()].copy_from_slice(&xs[0][i * cols..][range]);
    });
}

const PART: usize = 1 << 14;
/// Words that fit well in the second cache of a core.
const CACHED: usize = 1 << 17;
/// From this many elements on, results are written around the caches: they would not stay there, and
/// bringing the memory first only to overwrite it takes a tenth more time.
const AROUND: usize = 1 << 22;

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
    let n = n as i32;
    (j + (n & (j >> 31))).clamp(0, n - 1) as usize
}

/// Element `idx[i]` along the middle axis of `[outer, n, inner]`, for indices `[outer, m, inner]`.
pub(super) fn take(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (n, m, inner) = (p[0] as usize, p[1] as usize, p[2] as usize);
    let (a, idx) = (xs[0], bytemuck::cast_slice::<u32, i32>(xs[1]));
    // A whole column at once, or a row of all the columns.
    let (line, per) = if inner == 1 { (m, 1) } else { (inner, m) };
    lines(out, line, |l, dst| {
        let block = &a[l / per * n * inner..][..n * inner];
        let idx = &idx[l * line..][..line];
        if inner == 1 {
            dst.iter_mut().zip(idx).for_each(|(v, &j)| *v = block[wrap(j, n)]);
        } else {
            for (c, (v, &j)) in dst.iter_mut().zip(idx).enumerate() {
                *v = block[wrap(j, n) * inner + c];
            }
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
    let float = |k: usize| bytemuck::cast_slice::<u32, f32>(xs[k]);
    let idx = bytemuck::cast_slice::<u32, i32>(xs[1]);
    let (sizes, out) = ([p[0], p[1], p[2]], bytemuck::cast_slice_mut::<u32, f32>(out));
    let op = p[3];
    if op == 0 {
        columns(float(0), idx, float(2), sizes, out, |w, v| w + v);
    } else {
        columns(float(0), idx, float(2), sizes, out, |w, v| combine(op, w, v));
    }
}

/// What [`scatter`] and [`put`] share.
fn columns<T: bytemuck::Pod + Send + Sync>(
    own: &[T],
    idx: &[i32],
    src: &[T],
    sizes: [u32; 3],
    out: &mut [T],
    f: impl Fn(T, T) -> T + Sync,
) {
    let [n, m, inner] = sizes.map(|v| v as usize);
    // Tasks own a run of columns of one block, so writes never overlap, and as few as fit in the
    // cache next to the thread, since they land on any row.
    let width = (CACHED / n).max(16).min(inner);
    let around = out.len() >= AROUND;
    let runs = inner.div_ceil(width);
    let few = (PART / (n.max(m) * width)).max(1);
    assert!(out.len() == own.len() && own.len().is_multiple_of(n * inner));
    let tasks = out.len() / (n * inner) * runs;
    let out = crate::backend::cpu::Ptr(out.as_mut_ptr());
    (0..tasks).into_par_iter().with_min_len(few).for_each_init(Vec::new, |acc, task| {
        let (o, run) = (task / runs, task % runs);
        let cols = run * width..((run + 1) * width).min(inner);
        let base = o * n * inner;
        acc.clear();
        for j in 0..n {
            acc.extend_from_slice(&own[base + j * inner..][cols.clone()]);
        }
        for k in 0..m {
            let row = (o * m + k) * inner;
            let (idx, src) = (&idx[row..][cols.clone()], &src[row..][cols.clone()]);
            for (c, (&j, &v)) in idx.iter().zip(src).enumerate() {
                let w = &mut acc[wrap(j, n) * cols.len() + c];
                *w = f(*w, v);
            }
        }
        for (j, values) in acc.chunks(cols.len()).enumerate() {
            // SAFETY: inside `out`, as asserted, and no other task has these columns of this block.
            let line = unsafe { out.part(base + j * inner + cols.start, cols.len()) };
            if around {
                curve::stream(bytemuck::cast_slice(values), bytemuck::cast_slice_mut(line));
            } else {
                line.copy_from_slice(values);
            }
        }
        if around {
            curve::settle();
        }
    });
}

/// Tasks of whole lines of `line` words, of about [`PART`] words, with the number of the first line.
fn lines<T: Send>(out: &mut [T], line: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let per = PART.div_ceil(line);
    out.par_chunks_mut(per * line)
        .enumerate()
        .for_each(|(k, part)| {
            for (j, dst) in part.chunks_mut(line).enumerate() {
                f(k * per + j, dst);
            }
        });
}

pub(super) fn line(_: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (start, step) = (p[0], p[1]);
    lines(out, PART, |k, dst| {
        if step == 0 {
            dst.fill(start);
            return;
        }
        let first = start.wrapping_add(((k * PART) as u32).wrapping_mul(step));
        for (i, v) in dst.iter_mut().enumerate() {
            *v = first.wrapping_add((i as u32).wrapping_mul(step));
        }
    });
}

pub(super) fn band(_: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (cols, lo, hi) = (p[0] as usize, i64::from(p[1] as i32), i64::from(p[2] as i32));
    // The columns of row `r` that hold.
    let held = |r: usize, len: usize| {
        let at = |c: i64| c.clamp(0, len as i64) as usize;
        let start = at(r as i64 + lo);
        start..at(r as i64 + hi + 1).max(start)
    };
    if p[3] != 0 {
        lines(out, cols, |r, row| {
            row.fill(0);
            let range = held(r, row.len());
            row[range].fill(1f32.to_bits());
        });
        return;
    }
    let bytes = bytemuck::cast_slice_mut::<u32, u8>(out);
    let (bytes, tail) = bytes.split_at_mut(p[4] as usize);
    tail.fill(0);
    lines(bytes, cols, |r, row| {
        row.fill(0);
        let range = held(r, row.len());
        row[range].fill(1);
    });
}

/// Where line `r` of the first three of four axes starts, with wrapping strides.
fn at_line(mut r: usize, first: u32, sizes: &[u32], strides: &[u32]) -> u32 {
    let mut at = first;
    for d in (0..3).rev() {
        at = at.wrapping_add(((r % sizes[d] as usize) as u32).wrapping_mul(strides[d]));
        r /= sizes[d] as usize;
    }
    at
}

/// Reads a line from `at` on with a stride that may be negative.
fn copy_line<T: Copy>(dst: &mut [T], a: &[T], at: u32, stride: u32) {
    let (at, n) = (at as usize, dst.len());
    match stride as i32 {
        0 => dst.fill(a[at]),
        1 => dst.copy_from_slice(&a[at..at + n]),
        -1 => {
            let src = &a[at + 1 - n..=at];
            dst.iter_mut().zip(src.iter().rev()).for_each(|(v, &x)| *v = x);
        }
        s if s > 0 => {
            let src = a[at..].iter().step_by(s as usize);
            dst.iter_mut().zip(src).for_each(|(v, &x)| *v = x);
        }
        s => {
            for (j, v) in dst.iter_mut().enumerate() {
                *v = a[(at as i64 + j as i64 * i64::from(s)) as usize];
            }
        }
    }
}

pub(super) fn walk(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (sizes, strides) = (&p[1..5], &p[5..9]);
    lines(out, sizes[3] as usize, |r, dst| {
        copy_line(dst, xs[0], at_line(r, p[0], sizes, strides), strides[3]);
    });
}

/// Which element of an axis of `n` a border `before` long takes at `j`.
fn edge(j: usize, before: usize, n: usize, mode: u32) -> usize {
    let (k, n) = (j as i64 - before as i64, n as i64);
    let k = match mode {
        _ if (0..n).contains(&k) => k,
        0 if k < 0 => -k,
        0 => 2 * (n - 1) - k,
        1 => k.clamp(0, n - 1),
        _ => k.rem_euclid(n),
    };
    k as usize
}

pub(super) fn pad(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let at = |k: usize| -> [usize; 4] { std::array::from_fn(|d| p[k + d] as usize) };
    let (to, from, before) = (at(1), at(5), at(9));
    let (n, left) = (from[3], before[3]);
    lines(out, to[3], |r, dst| {
        let (mut rest, mut line, mut size) = (r, 0, 1);
        for d in (0..3).rev() {
            line += size * edge(rest % to[d], before[d], from[d], p[0]);
            size *= from[d];
            rest /= to[d];
        }
        let src = &xs[0][line * n..][..n];
        for (j, v) in dst[..left].iter_mut().enumerate() {
            *v = src[edge(j, left, n, p[0])];
        }
        dst[left..left + n].copy_from_slice(src);
        for (j, v) in dst[left + n..].iter_mut().enumerate() {
            *v = src[edge(left + n + j, left, n, p[0])];
        }
    });
}

pub(super) fn paste(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let at = |k: usize| -> [usize; 4] { std::array::from_fn(|d| p[k + d] as usize) };
    let (sizes, start, step, count) = (at(0), at(4), at(8), at(12));
    lines(out, sizes[3], |r, dst| {
        dst.copy_from_slice(&xs[0][r * sizes[3]..][..sizes[3]]);
        let (mut rest, mut from) = (r, p[20]);
        for d in (0..3).rev() {
            let j = (rest % sizes[d]).wrapping_sub(start[d]);
            let k = j / step[d];
            if k >= count[d] || k * step[d] != j {
                return;
            }
            from = from.wrapping_add((k as u32).wrapping_mul(p[16 + d]));
            rest /= sizes[d];
        }
        let dst = &mut dst[start[3]..];
        if step[3] == 1 {
            copy_line(&mut dst[..count[3]], xs[1], from, p[19]);
        } else {
            for (k, v) in dst.iter_mut().step_by(step[3]).take(count[3]).enumerate() {
                *v = xs[1][from.wrapping_add((k as u32).wrapping_mul(p[19])) as usize];
            }
        }
    });
}

/// [`walk`] for elements of 8 or 16 bits.
pub(super) fn small(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    if p[0] == 16 {
        small_of::<u16>(xs[0], p, out);
    } else {
        small_of::<u8>(xs[0], p, out);
    }
}

fn small_of<T: bytemuck::Pod + Send + Sync>(a: &[u32], p: &[u32], out: &mut [u32]) {
    let (a, first, sizes, strides) = (bytemuck::cast_slice::<u32, T>(a), p[2], &p[3..7], &p[7..11]);
    let (out, tail) = bytemuck::cast_slice_mut::<u32, T>(out).split_at_mut(p[1] as usize);
    tail.fill(T::zeroed());
    if strides.iter().all(|&s| s as i32 >= 0) {
        let wide = |v: &[u32]| v.iter().map(|&v| v as usize).collect::<Vec<_>>();
        let (sizes, [st]) = crate::backend::collapse(&wide(sizes), [&wide(strides)]);
        return crate::backend::cpu::gather_into(&a[first as usize..], &sizes, &st, out);
    }
    lines(out, sizes[3] as usize, |r, dst| copy_line(dst, a, at_line(r, first, sizes, strides), strides[3]));
}

/// [`join`] for elements of 8 or 16 bits.
pub(super) fn join_small(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    if p[0] == 16 {
        join_of::<u16>(xs, p, out);
    } else {
        join_of::<u8>(xs, p, out);
    }
}

fn join_of<T: bytemuck::Pod + Send + Sync>(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (a, b) = (bytemuck::cast_slice::<u32, T>(xs[0]), bytemuck::cast_slice::<u32, T>(xs[1]));
    let (n, m) = (p[2] as usize, p[3] as usize);
    let (out, tail) = bytemuck::cast_slice_mut::<u32, T>(out).split_at_mut(p[1] as usize);
    tail.fill(T::zeroed());
    lines(out, n + m, |row, dst| {
        let (x, y) = dst.split_at_mut(n);
        x.copy_from_slice(&a[row * n..][..n]);
        y.copy_from_slice(&b[row * m..][..m]);
    });
}

pub(super) fn join(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [n, m, first_a, first_b] = [0, 1, 2, 3].map(|k| p[k] as usize);
    lines(out, n + m, |row, dst| {
        let (a, b) = dst.split_at_mut(n);
        a.copy_from_slice(&xs[0][first_a + row * n..][..n]);
        b.copy_from_slice(&xs[1][first_b + row * m..][..m]);
    });
}

pub(super) fn select(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (n, m, inner) = (p[0] as usize, p[1] as usize, p[2] as usize);
    let first = if p[3] == 1 { 0 } else { i32::MIN };
    let idx: Vec<usize> = (xs[1][..m].iter()).map(|&j| wrap((j as i32).max(first), n)).collect();
    if inner == 1 {
        lines(out, m, |o, dst| {
            let src = &xs[0][o * n..][..n];
            dst.iter_mut().zip(&idx).for_each(|(v, &j)| *v = src[j]);
        });
        return;
    }
    lines(out, inner, |q, dst| {
        dst.copy_from_slice(&xs[0][(q / m * n + idx[q % m]) * inner..][..inner]);
    });
}

pub(super) fn merge(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (n, m, inner) = (p[0] as usize, p[1] as usize, p[2] as usize);
    lines(out, inner, |q, dst| {
        let k = xs[2][q % n] as usize;
        let src = if k == 0 || k > m {
            &xs[0][q * inner..]
        } else {
            &xs[1][(q / n * m + k - 1) * inner..]
        };
        dst.copy_from_slice(&src[..inner]);
    });
}

pub(super) fn add(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let (n, m, inner) = (p[0] as usize, p[1] as usize, p[2] as usize);
    let (a, b) = (
        bytemuck::cast_slice::<u32, f32>(xs[0]),
        bytemuck::cast_slice::<u32, f32>(xs[1]),
    );
    let (starts, numbers) = xs[2].split_at(n + 1);
    lines(bytemuck::cast_slice_mut::<u32, f32>(out), inner, |q, dst| {
        let own = &a[q * inner..][..inner];
        let row = |s: usize| &b[(q / n * m + numbers[s] as usize) * inner..][..inner];
        let (first, end) = (starts[q % n] as usize, starts[q % n + 1] as usize);
        match end - first {
            0 => dst.copy_from_slice(own),
            1 => (dst.iter_mut().zip(own).zip(row(first))).for_each(|((v, &x), &y)| *v = x + y),
            _ => {
                dst.fill(0.0);
                for s in first..end {
                    dst.iter_mut().zip(row(s)).for_each(|(v, &y)| *v += y);
                }
                dst.iter_mut().zip(own).for_each(|(v, &x)| *v += x);
            }
        }
    });
}

pub(super) fn put(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let idx = bytemuck::cast_slice::<u32, i32>(xs[1]);
    columns(xs[0], idx, xs[2], [p[0], p[1], p[2]], out, |_, v| v);
}

pub(super) fn hot(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let classes = p[0] as usize;
    lines(out, classes, |r, row| {
        row.fill(0);
        if let Some(v) = row.get_mut(xs[0][r] as usize) {
            *v = 1f32.to_bits();
        }
    });
}

/// The windows of a row, `count` of them `stride` apart starting at `first`, whose element is inside
/// an axis of `n`.
fn inside(first: i64, count: usize, stride: usize, n: usize) -> std::ops::Range<usize> {
    let up = |x: i64| (x.max(0) as usize).div_ceil(stride).min(count);
    let start = up(-first);
    start..up(n as i64 - first).max(start)
}

pub(super) fn unfold(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let at = |k: usize| p[k] as usize;
    let (h, w, kh, kw, lh, lw) = (at(0), at(1), at(2), at(3), at(4), at(5));
    let (sh, sw) = (at(6), at(7));
    lines(out, lw, |r, dst| {
        let (ly, q) = (r % lh, r / lh);
        let (v, u, image) = (q % kw, q / kw % kh, q / kw / kh);
        let y = (ly * sh + u * at(8)).wrapping_sub(at(10));
        if y >= h {
            dst.fill(0);
            return;
        }
        let src = &xs[0][(image * h + y) * w..][..w];
        let first = (v * at(9)) as i64 - at(11) as i64;
        let held = inside(first, lw, sw, w);
        dst[..held.start].fill(0);
        dst[held.end..].fill(0);
        let from = (first + (held.start * sw) as i64) as usize;
        if !held.is_empty() {
            copy_line(&mut dst[held], src, from as u32, sw as u32);
        }
    });
}

pub(super) fn fold(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let at = |k: usize| p[k] as usize;
    let (h, w, kh, kw, lh, lw) = (at(0), at(1), at(2), at(3), at(4), at(5));
    let (sh, sw) = (at(6), at(7));
    let a = bytemuck::cast_slice::<u32, f32>(xs[0]);
    lines(bytemuck::cast_slice_mut::<u32, f32>(out), w, |r, dst| {
        let (y, image) = (r % h + at(10), r / h);
        dst.fill(0.0);
        for u in 0..kh {
            let dy = y.wrapping_sub(u * at(8));
            let ly = dy / sh;
            if ly >= lh || ly * sh != dy {
                continue;
            }
            for v in 0..kw {
                let src = &a[(((image * kh + u) * kw + v) * lh + ly) * lw..][..lw];
                let first = (v * at(9)) as i64 - at(11) as i64;
                let held = inside(first, lw, sw, w);
                if held.is_empty() {
                    continue;
                }
                let dst = &mut dst[(first + (held.start * sw) as i64) as usize..];
                if sw == 1 {
                    dst.iter_mut().zip(&src[held]).for_each(|(v, &x)| *v += x);
                } else {
                    dst.iter_mut().step_by(sw).zip(&src[held]).for_each(|(v, &x)| *v += x);
                }
            }
        }
    });
}
