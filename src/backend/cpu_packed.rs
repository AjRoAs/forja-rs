//! CPU products `A W^T` that read `W` in its stored type, without a copy of it in `f32`.
//!
//! Quantized weights multiply in integers, as in ggml: every group of activations is rounded to
//! 8 bits with one scale, so the result differs from the product with the dequantized weights by
//! about the same 0.5 %. Half-precision weights are widened a few rows at a time, with no loss.

use super::cpu::Ptr;
use crate::DType;
use crate::quant::{self, Blocks, Format};
use rayon::prelude::*;

/// Products with fewer multiplications run on the calling thread.
const SERIAL: usize = 1 << 17;

/// Runs `f` for `0..tasks`, each call with memory made by `init`.
fn for_tasks<T>(
    tasks: usize,
    serial: bool,
    init: impl Fn() -> T + Sync + Send,
    f: impl Fn(&mut T, usize) + Sync + Send,
) {
    if serial {
        let mut memory = init();
        (0..tasks).for_each(|i| f(&mut memory, i));
    } else {
        (0..tasks).into_par_iter().for_each_init(init, f);
    }
}

/// Activations rounded to -127..=127.
struct Activations {
    q: Vec<i8>,
    /// One scale per group of the weight format.
    d: Vec<f32>,
    /// Sums of 16 consecutive codes.
    sums: Vec<i32>,
}

impl Activations {
    fn new(x: &[f32], group: usize) -> Activations {
        let mut out = Activations {
            q: vec![0; x.len()],
            d: vec![0.0; x.len() / group],
            sums: vec![0; x.len() / 16],
        };
        let round = |(((x, q), d), sums): (((&[f32], &mut [i8]), &mut f32), &mut [i32])| {
            let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if max == 0.0 {
                return;
            }
            let scale = 127.0 / max;
            *d = 1.0 / scale;
            for ((x, q), sum) in x.chunks_exact(16).zip(q.chunks_exact_mut(16)).zip(sums) {
                for (q, x) in q.iter_mut().zip(x) {
                    *q = round_code(x * scale);
                    *sum += *q as i32;
                }
            }
        };
        let groups = x
            .par_chunks_exact(group)
            .zip(out.q.par_chunks_exact_mut(group))
            .zip(&mut out.d)
            .zip(out.sums.par_chunks_exact_mut(group / 16));
        groups.with_min_len(32 * 1024 / group).for_each(round);
        out
    }
}

/// Nearest integer, ties to even: the sum has it in its low bits.
#[inline(always)]
fn round_code(x: f32) -> i8 {
    const MAGIC: f32 = 12_582_912.0;
    (x + MAGIC).to_bits() as i8
}

/// One product with quantized weights, as its tasks see it.
struct Job<'a> {
    dtype: DType,
    f: Format,
    w: &'a [u8],
    row_bytes: usize,
    x: &'a Activations,
    m: usize,
    k: usize,
    n: usize,
    out: Ptr,
}

/// One weight row times one activation row.
#[inline(always)]
fn dot<const GROUP: usize, const SUB: usize>(
    b: &Blocks,
    zero: i32,
    q: &[i8],
    d: &[f32],
    sums: &[i32],
) -> f32 {
    let mut total = 0.0;
    for (g, d) in d.iter().enumerate() {
        let (mut scaled, mut mins) = (0i32, 0i32);
        for at in (g * GROUP..(g + 1) * GROUP).step_by(SUB) {
            let (u, q) = (&b.codes[at..at + SUB], &q[at..at + SUB]);
            let mut t = 0i32;
            for i in 0..SUB {
                t += u[i] as i32 * q[i] as i32;
            }
            let sum: i32 = sums[at / 16..(at + SUB) / 16].iter().sum();
            scaled += b.scale[at / SUB] * (t - zero * sum);
            if SUB == 32 {
                mins += b.min[at / 32] * sum;
            }
        }
        total += d * (b.d[g] * scaled as f32 + b.o[g] * mins as f32);
    }
    total
}

/// Weight rows `r0..r1` times every activation row.
#[inline(always)]
fn rows(job: &Job, b: &mut Blocks, r0: usize, r1: usize) {
    let &Job { f, x, m, k, n, .. } = job;
    let groups = k / f.group;
    // As many activation rows at a time as fit in the first-level cache.
    let tile = (24 * 1024 / k).max(1);
    for i0 in (0..m).step_by(tile) {
        for r in r0..r1 {
            quant::unpack(
                job.dtype,
                &job.w[r * job.row_bytes..][..job.row_bytes],
                b,
            );
            for i in i0..(i0 + tile).min(m) {
                let q = &x.q[i * k..][..k];
                let d = &x.d[i * groups..][..groups];
                let sums = &x.sums[i * k / 16..][..k / 16];
                let y = match (f.group, f.sub) {
                    (32, _) => dot::<32, 32>(b, f.zero, q, d, sums),
                    (_, 32) => dot::<256, 32>(b, f.zero, q, d, sums),
                    _ => dot::<256, 16>(b, f.zero, q, d, sums),
                };
                // SAFETY: only this task writes columns `r0..r1` of the `m x n` result.
                unsafe { *job.out.get().add(i * n + r) = y };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    pub fn has_vnni() -> bool {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
    }

    // `rows` vectorizes by itself; these copies tell the compiler what the CPU has.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub fn rows_vnni(job: &Job, b: &mut Blocks, r0: usize, r1: usize) {
        rows(job, b, r0, r1)
    }
    #[target_feature(enable = "avx2,fma")]
    pub fn rows_avx2(job: &Job, b: &mut Blocks, r0: usize, r1: usize) {
        rows(job, b, r0, r1)
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub fn unpack_vnni(dtype: DType, bytes: &[u8], b: &mut Blocks) {
        quant::unpack(dtype, bytes, b)
    }

    /// 16 activation rows side by side: for every 4 values along `k`, the 4 of each row.
    pub struct Band {
        q: Vec<i8>,
        d: Vec<f32>,
        sums: Vec<i32>,
    }

    impl Band {
        pub fn new(x: &Activations, m: usize, k: usize, group: usize, band: usize) -> Band {
            let mut out = Band {
                q: vec![0; k * 16],
                d: vec![0.0; k / group * 16],
                sums: vec![0; k],
            };
            for j in 0..(m - band * 16).min(16) {
                let i = band * 16 + j;
                for (l, q) in x.q[i * k..][..k].as_chunks::<4>().0.iter().enumerate() {
                    out.q[l * 64 + j * 4..][..4].copy_from_slice(&q.map(|v| v));
                }
                for (g, d) in x.d[i * k / group..][..k / group].iter().enumerate() {
                    out.d[g * 16 + j] = *d;
                }
                for (s, sum) in x.sums[i * k / 16..][..k / 16].iter().enumerate() {
                    out.sums[s * 16 + j] = *sum;
                }
            }
            out
        }
    }

    /// 8 weight rows, starting at row `r` of `b`, times a band: an outer product, where one
    /// instruction multiplies 4 weights by the 64 activations they meet.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub fn band8(f: Format, k: usize, b: &Blocks, r: usize, x: &Band, out: &mut [[f32; 16]; 8]) {
        let zero = _mm512_setzero_si512();
        let codes = &b.codes[r * k..(r + 8) * k];
        assert!(x.q.len() == k * 16 && x.sums.len() == k && k.is_multiple_of(f.group));
        let load = |at: usize| {
            let sums: &[i32; 16] = x.sums[at..at + 16].try_into().unwrap();
            // SAFETY: 16 values.
            unsafe { _mm512_loadu_si512(sums.as_ptr().cast()) }
        };
        let mut total = [_mm512_setzero_ps(); 8];
        for g in 0..k / f.group {
            let (mut scaled, mut mins) = ([zero; 8], [zero; 8]);
            for at in (g * f.group..(g + 1) * f.group).step_by(f.sub) {
                let mut t = [zero; 8];
                for l in (at..at + f.sub).step_by(4) {
                    // SAFETY: `l + 4 <= k`; the assert above gives both lengths.
                    unsafe {
                        let q = _mm512_loadu_si512(x.q.as_ptr().add(l * 16).cast());
                        for (i, t) in t.iter_mut().enumerate() {
                            let u = codes.as_ptr().add(i * k + l).cast::<i32>().read_unaligned();
                            *t = _mm512_dpbusd_epi32(*t, _mm512_set1_epi32(u), q);
                        }
                    }
                }
                let mut sum = load(at);
                if f.sub == 32 {
                    sum = _mm512_add_epi32(sum, load(at + 16));
                }
                let shift = _mm512_mullo_epi32(sum, _mm512_set1_epi32(f.zero));
                for i in 0..8 {
                    let s = _mm512_set1_epi32(b.scale[((r + i) * k + at) / f.sub]);
                    let v = _mm512_mullo_epi32(_mm512_sub_epi32(t[i], shift), s);
                    scaled[i] = _mm512_add_epi32(scaled[i], v);
                    if f.sub == 32 && f.zero == 0 {
                        let m = _mm512_set1_epi32(b.min[((r + i) * k + at) / 32]);
                        mins[i] = _mm512_add_epi32(mins[i], _mm512_mullo_epi32(sum, m));
                    }
                }
            }
            let d: &[f32; 16] = x.d[g * 16..][..16].try_into().unwrap();
            // SAFETY: 16 values.
            let d = unsafe { _mm512_loadu_ps(d.as_ptr()) };
            for i in 0..8 {
                let at = (r + i) * k / f.group + g;
                let v = _mm512_mul_ps(_mm512_cvtepi32_ps(scaled[i]), _mm512_set1_ps(b.d[at]));
                let o = _mm512_set1_ps(b.o[at]);
                let v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(mins[i]), o, v);
                total[i] = _mm512_fmadd_ps(v, d, total[i]);
            }
        }
        for (out, total) in out.iter_mut().zip(total) {
            // SAFETY: 16 values.
            unsafe { _mm512_storeu_ps(out.as_mut_ptr(), total) };
        }
    }

    /// The whole product in bands, for many activation rows.
    pub fn bands(job: &Job) {
        /// Weight rows per task, a multiple of 8: unpacked, they stay in the second-level cache.
        const ROWS: usize = 32;
        let &Job { f, m, k, n, .. } = job;
        let band = |i| Band::new(job.x, m, k, f.group, i);
        let bands: Vec<Band> = (0..m.div_ceil(16)).into_par_iter().map(band).collect();
        for_tasks(
            n.div_ceil(ROWS),
            m * k * n < SERIAL,
            || Blocks::new(f, ROWS * k),
            |b, task| {
                let r0 = task * ROWS;
                let count = ROWS.min(n - r0);
                let bytes = &job.w[r0 * job.row_bytes..][..count * job.row_bytes];
                // SAFETY: the caller detected these instructions; so for `band8` below.
                unsafe { unpack_vnni(job.dtype, bytes, b) };
                let mut res = [[0.0; 16]; 8];
                for (i, band) in bands.iter().enumerate() {
                    // The last rows of a short group are left over from the previous task and only
                    // reach results that are not written.
                    for r in (0..count).step_by(8) {
                        unsafe { band8(f, k, b, r, band, &mut res) };
                        for (c, res) in res[..(count - r).min(8)].iter().enumerate() {
                            for (j, &y) in res[..(m - i * 16).min(16)].iter().enumerate() {
                                // SAFETY: only this task writes these columns.
                                unsafe {
                                    *job.out.get().add((i * 16 + j) * n + r0 + r + c) = y;
                                }
                            }
                        }
                    }
                }
            },
        );
    }
}

/// `A W^T` with quantized `W`: `a` is `m x k`, `w` holds `n` rows of `k` elements, and `out` gets
/// all of its `m x n` values.
pub(super) fn quantized(
    dtype: DType,
    a: &[f32],
    w: &[u8],
    [m, k, n]: [usize; 3],
    out: &mut [f32],
) {
    let f = quant::format(dtype);
    let row_bytes = dtype.bytes(k);
    assert!(a.len() == m * k && w.len() >= n * row_bytes && out.len() == m * n);
    let x = Activations::new(a, f.group);
    let job = Job {
        dtype,
        f,
        w,
        row_bytes,
        x: &x,
        m,
        k,
        n,
        out: Ptr(out.as_mut_ptr()),
    };
    #[allow(unused_mut)]
    let mut run: unsafe fn(&Job, &mut Blocks, usize, usize) = rows;
    #[cfg(target_arch = "x86_64")]
    if x86::has_vnni() {
        if m >= 8 {
            return x86::bands(&job);
        }
        run = x86::rows_vnni;
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        run = x86::rows_avx2;
    }
    let step = (SERIAL / (m * k).max(1)).clamp(4, 256);
    for_tasks(
        n.div_ceil(step),
        m * k * n < SERIAL,
        || Blocks::new(f, k),
        // SAFETY: `run` only needs instructions that were detected.
        |b, i| unsafe { run(&job, b, i * step, ((i + 1) * step).min(n)) },
    );
}

#[inline(always)]
fn dot_f32<const FMA: bool>(a: &[f32], b: &[f32]) -> f32 {
    let add = |s: f32, a: f32, b: f32| if FMA { a.mul_add(b, s) } else { s + a * b };
    let mut lanes = [0.0f32; 64];
    let ((a, a_tail), (b, b_tail)) = (a.as_chunks::<64>(), b.as_chunks::<64>());
    for (a, b) in a.iter().zip(b) {
        for i in 0..64 {
            lanes[i] = add(lanes[i], a[i], b[i]);
        }
    }
    let tail = a_tail
        .iter()
        .zip(b_tail)
        .fold(0.0, |s, (&a, &b)| add(s, a, b));
    lanes.iter().sum::<f32>() + tail
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    dot_f32::<true>(a, b)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    dot_f32::<true>(a, b)
}

/// `A W^T` with `W` in half precision, of which `widen` converts a run of values.
pub(super) fn half<T: Sync>(
    a: &[f32],
    w: &[T],
    widen: impl Fn(&[T], &mut [f32]) + Sync + Send,
    [m, k, n]: [usize; 3],
    out: &mut [f32],
) {
    assert!(a.len() == m * k && w.len() >= n * k && out.len() == m * n);
    #[allow(unused_mut)]
    let mut dot: unsafe fn(&[f32], &[f32]) -> f32 = dot_f32::<false>;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        dot = dot_avx512;
    } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        dot = dot_avx2;
    }
    // With many activation rows, blocks of weights that fit in the second-level cache go through
    // `gemm`; with few, each weight is used so little that a plain dot product wins.
    let many = m >= 4;
    let block = if many { 64 * 1024 / k.max(1) } else { 1 }.max(1);
    let step = (SERIAL / (m * k).max(1)).clamp(block, 256.max(block));
    let ptr = Ptr(out.as_mut_ptr());
    for_tasks(
        n.div_ceil(step),
        m * k * n < SERIAL,
        || vec![0.0f32; block * k],
        |wide, i| {
            for r in (i * step..((i + 1) * step).min(n)).step_by(block) {
                let count = block.min(n - r);
                let wide = &mut wide[..count * k];
                widen(&w[r * k..][..count * k], wide);
                if !many {
                    for i in 0..m {
                        // SAFETY: a detected instruction set; only this task writes column `r`.
                        unsafe { *ptr.get().add(i * n + r) = dot(&a[i * k..][..k], wide) };
                    }
                    continue;
                }
                // SAFETY: the assert above bounds `a` and `out`; `wide` holds `count` rows.
                unsafe {
                    gemm::gemm(
                        m,
                        count,
                        k,
                        ptr.get().add(r),
                        1,
                        n as isize,
                        false,
                        a.as_ptr(),
                        1,
                        k as isize,
                        wide.as_ptr(),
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
            }
        },
    );
}
