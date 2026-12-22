//! Portable CPU backend: Rayon for threads, `gemm` for runtime-dispatched SIMD products.

use super::*;
use rayon::prelude::*;

/// Below this many elements threads cost more than they save.
const PAR: usize = 32 * 1024;
const CHUNK: usize = 8 * 1024;

pub struct Cpu;

pub(crate) fn data(b: &Buf) -> &[f32] {
    b.downcast_ref::<Vec<f32>>()
        .expect("buffer does not belong to the CPU backend")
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
    let mut out = vec![0.0; a.len()];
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
    let mut out = vec![0.0; len];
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
        Arc::new(data)
    }
    fn download(&self, a: &Buf, len: usize) -> Vec<f32> {
        data(a)[..len].to_vec()
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        let a = &data(a)[..len];
        Arc::new(match op {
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
        Arc::new(match op {
            Binary::Add => zip(a, b, shape, sa, sb, |x, y| x + y),
            Binary::Sub => zip(a, b, shape, sa, sb, |x, y| x - y),
            Binary::Mul => zip(a, b, shape, sa, sb, |x, y| x * y),
            Binary::Div => zip(a, b, shape, sa, sb, |x, y| x / y),
            Binary::Eq => zip(a, b, shape, sa, sb, |x, y| if x == y { 1.0 } else { 0.0 }),
        })
    }

    fn reduce(&self, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        let a = data(a);
        let mut out = vec![0.0f32; outer * inner];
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
        Arc::new(out)
    }

    fn gather(&self, a: &Buf, v: &View) -> Buf {
        let a = &data(a)[v.offset..];
        let (sizes, [st]) = collapse(&v.sizes, [&v.strides]);
        let last = sizes.len() - 1;
        let (row, step) = (sizes[last], st[last]);
        let mut out = vec![0.0; v.len()];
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
        Arc::new(out)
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
        Arc::new(out)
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
        let mut out = vec![0.0f32; batch * m * n];
        if out.is_empty() || k == 0 {
            return Arc::new(out);
        }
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
        Arc::new(out)
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        let a = data(a);
        let mut out = Vec::with_capacity(idx.len() * width);
        for &i in idx {
            out.extend_from_slice(&a[i as usize * width..][..width]);
        }
        Arc::new(out)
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
        Arc::new(out)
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
        Arc::new(out)
    }
}
