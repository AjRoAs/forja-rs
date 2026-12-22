//! Portable CPU backend: Rayon for threads, `gemm` for runtime-dispatched SIMD products.

use super::*;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Below this many elements threads cost more than they save.
const PAR: usize = 32 * 1024;
const CHUNK: usize = 8 * 1024;

pub struct Cpu;

/// A CPU buffer. Large ones are kept when freed, because memory fresh from the system has to
/// be zeroed, which takes longer than most operations.
struct Data(Vec<f32>);

/// Free buffers by length.
struct Pool {
    values: usize,
    free: BTreeMap<usize, Vec<Vec<f32>>>,
}
static POOL: Mutex<Pool> = Mutex::new(Pool {
    values: 0,
    free: BTreeMap::new(),
});
const POOL_MIN: usize = 32 * 1024;
/// 512 MiB. Past it everything is released, so sizes that are no longer used do not pile up.
const POOL_MAX: usize = 1 << 27;

impl Drop for Data {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        if v.len() < POOL_MIN {
            return;
        }
        let Ok(mut pool) = POOL.lock() else { return };
        if pool.values + v.len() > POOL_MAX {
            pool.free.clear();
            pool.values = 0;
        }
        pool.values += v.len();
        pool.free.entry(v.len()).or_default().push(v);
    }
}

pub(crate) fn buf(data: Vec<f32>) -> Buf {
    Arc::new(Data(data))
}

pub(crate) fn data(b: &Buf) -> &[f32] {
    &b.downcast_ref::<Data>()
        .expect("buffer does not belong to the CPU backend")
        .0
}

/// `len` values with arbitrary contents, for results that are written in full.
fn scratch(len: usize) -> Vec<f32> {
    if len >= POOL_MIN
        && let Ok(mut pool) = POOL.lock()
        && let Some(v) = pool.free.get_mut(&len).and_then(Vec::pop)
    {
        pool.values -= len;
        return v;
    }
    vec![0.0; len]
}

/// Calls `f(start, chunk)` over consecutive chunks of whole `row`-sized rows.
fn for_rows(out: &mut [f32], row: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    if out.is_empty() {
        return;
    }
    if out.len() < PAR {
        f(0, out);
    } else {
        let size = CHUNK.div_ceil(row) * row;
        out.par_chunks_mut(size)
            .enumerate()
            .for_each(|(i, c)| f(i * size, c));
    }
}

fn map(a: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    let mut out = scratch(a.len());
    for_rows(&mut out, 1, |s, c| {
        let n = c.len();
        for (o, &x) in c.iter_mut().zip(&a[s..s + n]) {
            *o = f(x);
        }
    });
    out
}

/// Offset of row `r` when `sizes` lists every axis except the innermost.
fn row_offset(mut r: usize, sizes: &[usize], strides: &[usize]) -> usize {
    let mut off = 0;
    for d in (0..sizes.len()).rev() {
        off += (r % sizes[d]) * strides[d];
        r /= sizes[d];
    }
    off
}

fn zip(
    a: &[f32],
    b: &[f32],
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
    f: impl Fn(f32, f32) -> f32 + Sync,
) -> Vec<f32> {
    let len = shape.iter().product();
    let (sizes, [sa, sb]) = collapse(shape, [sa, sb]);
    let last = sizes.len() - 1;
    let (row, ia, ib) = (sizes[last], sa[last], sb[last]);
    let mut out = scratch(len);
    if last == 0 && ia == 1 && ib == 1 {
        for_rows(&mut out, 1, |s, c| {
            let n = c.len();
            for ((o, &x), &y) in c.iter_mut().zip(&a[s..s + n]).zip(&b[s..s + n]) {
                *o = f(x, y);
            }
        });
        return out;
    }
    for_rows(&mut out, row, |s, c| {
        for (i, line) in c.chunks_mut(row).enumerate() {
            let r = s / row + i;
            let pa = &a[row_offset(r, &sizes[..last], &sa[..last])..];
            let pb = &b[row_offset(r, &sizes[..last], &sb[..last])..];
            match (ia, ib) {
                (1, 1) => line
                    .iter_mut()
                    .zip(pa)
                    .zip(pb)
                    .for_each(|((o, &x), &y)| *o = f(x, y)),
                (1, 0) => line.iter_mut().zip(pa).for_each(|(o, &x)| *o = f(x, pb[0])),
                (0, 1) => line.iter_mut().zip(pb).for_each(|(o, &y)| *o = f(pa[0], y)),
                _ => line
                    .iter_mut()
                    .enumerate()
                    .for_each(|(j, o)| *o = f(pa[j * ia], pb[j * ib])),
            }
        }
    });
    out
}

/// Blocked sum: vectorizes, and keeps the rounding error far below a running sum.
fn sum(x: &[f32]) -> f32 {
    x.chunks(1024)
        .map(|block| {
            let mut lanes = [0.0f32; 16];
            let (chunks, tail) = block.as_chunks::<16>();
            let tail: f32 = tail.iter().sum();
            for c in chunks {
                for (l, &v) in lanes.iter_mut().zip(c) {
                    *l += v;
                }
            }
            lanes.iter().sum::<f32>() + tail
        })
        .sum()
}

/// `e^x` for `x <= 0` to about 1e-7 relative. Results below the smallest normal number are 0 and
/// NaN stays NaN. Branch-free so that the loops around it vectorize.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    // Adding 1.5 * 2^23 rounds to an integer, which is then also in the low bits of the sum.
    const MAGIC: f32 = 12_582_912.0;
    let c = if x < -87.0 { -87.0 } else { x };
    let t = c * std::f32::consts::LOG2_E + MAGIC;
    let n = t - MAGIC;
    let r = c - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 0.5;
    let p = p * r * r + r + 1.0;
    let n = t.to_bits().wrapping_sub(MAGIC.to_bits());
    let scale = f32::from_bits(n.wrapping_add(127) << 23);
    if x < -87.0 { 0.0 } else { p * scale }
}

/// Maximum that ignores NaN, in lanes so that it vectorizes.
fn max(x: &[f32]) -> f32 {
    let (chunks, tail) = x.as_chunks::<16>();
    let mut lanes = [f32::NEG_INFINITY; 16];
    for c in chunks {
        for (l, &v) in lanes.iter_mut().zip(c) {
            *l = if v > *l { v } else { *l };
        }
    }
    lanes
        .iter()
        .chain(tail)
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
}

/// Softmax over the middle axis of `[outer, n, inner]`, shifted by the maximum as usual.
#[inline(always)]
fn softmax(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    if inner == 1 {
        for (x, out) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            let m = max(x);
            let mut lanes = [0.0f32; 16];
            let (xs, x_tail) = x.as_chunks::<16>();
            let (os, o_tail) = out.as_chunks_mut::<16>();
            for (o, x) in os.iter_mut().zip(xs) {
                for i in 0..16 {
                    o[i] = exp_neg(x[i] - m);
                    lanes[i] += o[i];
                }
            }
            let mut s: f32 = lanes.iter().sum();
            for (o, &x) in o_tail.iter_mut().zip(x_tail) {
                *o = exp_neg(x - m);
                s += *o;
            }
            if log {
                let l = s.ln();
                out.iter_mut().zip(x).for_each(|(o, &x)| *o = x - m - l);
            } else {
                out.iter_mut().for_each(|o| *o /= s);
            }
        }
        return;
    }
    let block = n * inner;
    for (x, out) in x.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
        let mut m = x[..inner].to_vec();
        for line in x.chunks_exact(inner).skip(1) {
            for (m, &v) in m.iter_mut().zip(line) {
                *m = if v > *m { v } else { *m };
            }
        }
        let mut s = vec![0.0f32; inner];
        for (o, x) in out.chunks_exact_mut(inner).zip(x.chunks_exact(inner)) {
            for j in 0..inner {
                o[j] = exp_neg(x[j] - m[j]);
                s[j] += o[j];
            }
        }
        if log {
            s.iter_mut().for_each(|s| *s = s.ln());
        }
        for (o, x) in out.chunks_exact_mut(inner).zip(x.chunks_exact(inner)) {
            for j in 0..inner {
                o[j] = if log { x[j] - m[j] - s[j] } else { o[j] / s[j] };
            }
        }
    }
}

// The compiler only vectorizes for instruction sets it is told about, so the wide ones get a copy.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn softmax_avx2(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    softmax(x, out, n, inner, log)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn softmax_avx512(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    softmax(x, out, n, inner, log)
}

fn softmax_best(x: &[f32], out: &mut [f32], n: usize, inner: usize, log: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU has the instruction set.
            return unsafe { softmax_avx512(x, out, n, inner, log) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: as above.
            return unsafe { softmax_avx2(x, out, n, inner, log) };
        }
    }
    softmax(x, out, n, inner, log)
}

/// Windows are packed for about this many values at a time, to stay in the cache.
const CONV_BLOCK: usize = 64 * 1024;

struct Ptr(*mut f32);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

pub(crate) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_A * (x + GELU_B * x * x * x)).tanh())
}
pub(crate) const GELU_A: f32 = 0.797_884_6; // sqrt(2 / pi)
pub(crate) const GELU_B: f32 = 0.044715;

fn gelu_grad(x: f32) -> f32 {
    let t = (GELU_A * (x + GELU_B * x * x * x)).tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_A * (1.0 + 3.0 * GELU_B * x * x)
}

impl Backend for Cpu {
    fn name(&self) -> String {
        format!(
            "CPU ({}, {} threads)",
            std::env::consts::ARCH,
            rayon::current_num_threads()
        )
    }
    fn upload(&self, data: Vec<f32>) -> Buf {
        buf(data)
    }
    fn download(&self, a: &Buf, len: usize) -> Vec<f32> {
        data(a)[..len].to_vec()
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let a = &data(a)[..len];
        buf(match op {
            Unary::Neg => map(a, |x| -x),
            Unary::Exp => map(a, f32::exp),
            Unary::Ln => map(a, f32::ln),
            Unary::Sqrt => map(a, f32::sqrt),
            Unary::Abs => map(a, f32::abs),
            Unary::Tanh => map(a, f32::tanh),
            Unary::Sigmoid => map(a, |x| 1.0 / (1.0 + (-x).exp())),
            Unary::Relu => map(a, |x| x.max(0.0)),
            Unary::Step => map(a, |x| if x > 0.0 { 1.0 } else { 0.0 }),
            Unary::Gelu => map(a, gelu),
            Unary::GeluGrad => map(a, gelu_grad),
            Unary::AddScalar(c) => map(a, |x| x + c),
            Unary::MulScalar(c) => map(a, |x| x * c),
            Unary::PowScalar(c) => map(a, |x| x.powf(c)),
        })
    }

    fn binary(
        &self,
        op: Binary,
        a: &Buf,
        b: &Buf,
        shape: &[usize],
        sa: &[usize],
        sb: &[usize],
    ) -> Buf {
        let (a, b) = (data(a), data(b));
        buf(match op {
            Binary::Add => zip(a, b, shape, sa, sb, |x, y| x + y),
            Binary::Sub => zip(a, b, shape, sa, sb, |x, y| x - y),
            Binary::Mul => zip(a, b, shape, sa, sb, |x, y| x * y),
            Binary::Div => zip(a, b, shape, sa, sb, |x, y| x / y),
            Binary::Eq => zip(a, b, shape, sa, sb, |x, y| if x == y { 1.0 } else { 0.0 }),
        })
    }

    fn reduce(&self, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let a = data(a);
        let mut out = scratch(outer * inner);
        let body = |start: usize, c: &mut [f32]| {
            if inner == 1 {
                for (i, o) in c.iter_mut().enumerate() {
                    let row = &a[(start + i) * n..][..n];
                    *o = match op {
                        Reduce::Sum => sum(row),
                        Reduce::Max => row.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                    };
                }
                return;
            }
            // A chunk is either a run of whole rows or, when outer == 1, part of the only row.
            let row = inner.min(c.len());
            for (i, line) in c.chunks_mut(row).enumerate() {
                let pos = start + i * row;
                let (o, first) = (pos / inner, pos % inner);
                line.copy_from_slice(&a[o * n * inner + first..][..line.len()]);
                for j in 1..n {
                    let src = &a[(o * n + j) * inner + first..][..line.len()];
                    match op {
                        Reduce::Sum => line.iter_mut().zip(src).for_each(|(l, &v)| *l += v),
                        Reduce::Max => line.iter_mut().zip(src).for_each(|(l, &v)| *l = l.max(v)),
                    }
                }
            }
        };
        if outer * n * inner < PAR || out.is_empty() {
            body(0, &mut out);
        } else {
            let size = if outer == 1 {
                (CHUNK / n).max(256)
            } else {
                (CHUNK / (n * inner)).max(1) * inner
            };
            out.par_chunks_mut(size)
                .enumerate()
                .for_each(|(i, c)| body(i * size, c));
        }
        buf(out)
    }

    fn gather(&self, a: &Buf, v: &View) -> Buf {
        let a = &data(a)[v.offset..];
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let last = sizes.len() - 1;
        let (row, step) = (sizes[last], st[last]);
        let mut out = scratch(v.len());
        for_rows(&mut out, row, |s, c| {
            for (i, line) in c.chunks_mut(row).enumerate() {
                let src = &a[row_offset(s / row + i, &sizes[..last], &st[..last])..];
                match step {
                    1 => line.copy_from_slice(&src[..row]),
                    0 => line.fill(src[0]),
                    _ => line
                        .iter_mut()
                        .zip(src.iter().step_by(step))
                        .for_each(|(o, &x)| *o = x),
                }
            }
        });
        buf(out)
    }

    fn scatter(&self, a: &Buf, v: &View, len: usize) -> Buf {
        let a = data(a);
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let last = sizes.len() - 1;
        let (row, step) = (sizes[last], st[last]);
        let mut out = vec![0.0; len];
        if !v.is_empty() {
            for (r, src) in a[..v.len()].chunks(row).enumerate() {
                let dst = &mut out[v.offset + row_offset(r, &sizes[..last], &st[..last])..];
                if step == 1 {
                    dst[..row].copy_from_slice(src);
                } else {
                    src.iter().enumerate().for_each(|(j, &x)| dst[j * step] = x);
                }
            }
        }
        buf(out)
    }

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        let MatMul {
            batch,
            m,
            k,
            n,
            ta,
            tb,
        } = d;
        let (a, b) = (data(a), data(b));
        assert!(a.len() >= batch * m * k && b.len() >= batch * k * n);
        if k == 0 {
            return buf(vec![0.0; batch * m * n]);
        }
        let mut out = scratch(batch * m * n);
        let (a_rs, a_cs) = if ta { (1, m) } else { (k, 1) };
        let (b_rs, b_cs) = if tb { (1, k) } else { (n, 1) };
        let ptr = Ptr(out.as_mut_ptr());
        let one = |i: usize, par: gemm::Parallelism| {
            // SAFETY: the assert above bounds both inputs; batches write disjoint m*n blocks of `out`.
            unsafe {
                gemm::gemm(
                    m,
                    n,
                    k,
                    ptr.get().add(i * m * n),
                    1,
                    n as isize,
                    false,
                    a.as_ptr().add(i * m * k),
                    a_cs as isize,
                    a_rs as isize,
                    b.as_ptr().add(i * k * n),
                    b_cs as isize,
                    b_rs as isize,
                    0.0,
                    1.0,
                    false,
                    false,
                    false,
                    par,
                )
            }
        };
        let work = m * n * k;
        if batch >= 4 && batch * work > PAR {
            (0..batch)
                .into_par_iter()
                .for_each(|i| one(i, gemm::Parallelism::None));
        } else {
            let par = if work > 64 * PAR / 8 {
                gemm::Parallelism::Rayon(0)
            } else {
                gemm::Parallelism::None
            };
            (0..batch).for_each(|i| one(i, par));
        }
        buf(out)
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        let a = data(a);
        let mut out = Vec::with_capacity(idx.len() * width);
        for &i in idx {
            out.extend_from_slice(&a[i as usize * width..][..width]);
        }
        buf(out)
    }

    fn select_add(&self, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        let a = data(a);
        let mut out = vec![0.0; rows * width];
        for (src, &i) in a.chunks(width).zip(idx) {
            out[i as usize * width..][..width]
                .iter_mut()
                .zip(src)
                .for_each(|(o, &x)| *o += x);
        }
        buf(out)
    }

    fn fold(&self, a: &Buf, w: Windows) -> Buf {
        let a = data(a);
        let (lh, lw) = (w.lh(), w.lw());
        let image = w.c * w.h * w.w;
        let window = w.c * w.kh * w.kw;
        let mut out = vec![0.0; w.n * image];
        out.par_chunks_mut(image).enumerate().for_each(|(i, img)| {
            for (l, win) in a[i * lh * lw * window..][..lh * lw * window]
                .chunks(window)
                .enumerate()
            {
                let (y0, x0) = (l / lw * w.stride, l % lw * w.stride);
                for (r, line) in win.chunks(w.kw).enumerate() {
                    let at = (r / w.kh * w.h + y0 + r % w.kh) * w.w + x0;
                    img[at..at + w.kw]
                        .iter_mut()
                        .zip(line)
                        .for_each(|(o, &x)| *o += x);
                }
            }
        });
        buf(out)
    }

    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        let a = &data(a)[..outer * n * inner];
        let mut out = scratch(a.len());
        for_rows(&mut out, n * inner, |s, c| {
            softmax_best(&a[s..s + c.len()], c, n, inner, log)
        });
        Some(buf(out))
    }

    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let (x, weight) = (data(x), data(weight));
        let (lh, lw) = (c.lh(), c.lw());
        let (image, k, l) = (c.c * c.h * c.w, c.c * c.kh * c.kw, lh * lw);
        assert!(x.len() >= c.n * image && weight.len() >= c.out * k);
        if k == 0 {
            return Some(buf(vec![0.0; c.n * c.out * l]));
        }
        let mut out = scratch(c.n * c.out * l);
        // A block is a few output rows of one image. Its windows are packed as `[k, positions]`,
        // and their product with the kernel lands directly in the `[out, lh, lw]` layout. Read as
        // column-major matrices all three are contiguous, which is what `gemm` is fastest on.
        let rows = (CONV_BLOCK / (k * lw)).clamp(1, lh);
        let blocks = lh.div_ceil(rows);
        let ptr = Ptr(out.as_mut_ptr());
        (0..c.n * blocks).into_par_iter().for_each_init(
            || vec![0.0f32; k * rows * lw],
            |cols, b| {
                let (i, y0) = (b / blocks, b % blocks * rows);
                let p = rows.min(lh - y0) * lw;
                let img = &x[i * image..][..image];
                for (r, line) in cols[..k * p].chunks_exact_mut(p).enumerate() {
                    let (ch, ky, kx) = (r / (c.kh * c.kw), r / c.kw % c.kh, r % c.kw);
                    // Output columns lo..hi read inside the image; the rest is padding.
                    let lo = c.padding.saturating_sub(kx).div_ceil(c.stride).min(lw);
                    let hi = (c.w + c.padding)
                        .checked_sub(kx + 1)
                        .map_or(0, |last| last / c.stride + 1)
                        .clamp(lo, lw);
                    for (dy, dst) in line.chunks_exact_mut(lw).enumerate() {
                        let iy = (y0 + dy) * c.stride + ky;
                        if iy < c.padding || iy >= c.h + c.padding || lo == hi {
                            dst.fill(0.0);
                            continue;
                        }
                        let src = &img[(ch * c.h + iy - c.padding) * c.w..][..c.w];
                        let src = &src[lo * c.stride + kx - c.padding..];
                        dst[..lo].fill(0.0);
                        dst[hi..].fill(0.0);
                        if c.stride == 1 {
                            dst[lo..hi].copy_from_slice(&src[..hi - lo]);
                        } else {
                            dst[lo..hi]
                                .iter_mut()
                                .zip(src.iter().step_by(c.stride))
                                .for_each(|(d, &s)| *d = s);
                        }
                    }
                }
                // SAFETY: the assert above bounds the kernel, `cols` holds `k * p` values, and
                // blocks write disjoint `out x p` parts of `out`.
                unsafe {
                    gemm::gemm(
                        p,
                        c.out,
                        k,
                        ptr.get().add(i * c.out * l + y0 * lw),
                        l as isize,
                        1,
                        false,
                        cols.as_ptr(),
                        p as isize,
                        1,
                        weight.as_ptr(),
                        k as isize,
                        1,
                        0.0,
                        1.0,
                        false,
                        false,
                        false,
                        gemm::Parallelism::None,
                    )
                }
            },
        );
        Some(buf(out))
    }
}
