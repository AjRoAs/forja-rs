//! CPU products `A W^T` that read quantized `W` as stored, without a copy of it in `f32`.
//!
//! They multiply in integers, as in ggml: every group of activations is rounded to 8 bits with one
//! scale, so the result differs from the product with the dequantized weights by about 0.5 %.

use std::prelude::v1::*;
use super::cpu::{Aligned, Ptr};
use super::threads;
use crate::DType;
use crate::quant::{self, Blocks, Format};
use half::f16;

/// Products with fewer multiplications run on the calling thread.
const SERIAL: usize = 1 << 17;

/// Runs `f` for `0..tasks`, each call with memory made by `init`.
fn for_tasks<T>(
    tasks: usize,
    serial: bool,
    init: impl Fn() -> T + Sync,
    f: impl Fn(&mut T, usize) + Sync,
) {
    if serial {
        let mut memory = init();
        return (0..tasks).for_each(|i| f(&mut memory, i));
    }
    threads::run_with(tasks, init, f);
}

/// Activations rounded to -127..=127.
struct Activations {
    q: Aligned<i8>,
    /// One scale per group of the weight format.
    d: Vec<f32>,
    /// Sums of 16 consecutive codes.
    sums: Vec<i32>,
    /// Sum of a whole group, times its scale.
    totals: Vec<f32>,
}

impl Activations {
    /// Rounds `x` for products with `dtype` weights. Like ggml's `Q8_0` and `Q8_1` blocks, groups
    /// of 32 keep their scale in half precision, and for weights with a minimum (`Q8_1`) also the
    /// scaled sum; groups of 256 (`Q8_K`) keep both in `f32`.
    fn new(x: &[f32], dtype: DType) -> Activations {
        let group = quant::format(dtype).group;
        let half_scales = group == 32;
        let half_sums = matches!(dtype, DType::Q4_1 | DType::Q5_1);
        let mut out = Activations {
            q: Aligned::zeros(x.len()),
            d: vec![0.0; x.len() / group],
            sums: vec![0; x.len() / 16],
            totals: vec![0.0; x.len() / group],
        };
        // Below this a loop on several threads costs more than it saves.
        const PART: usize = 16 * 1024;
        let round = |x: &[f32], q: &mut [i8], d: &mut [f32], totals: &mut [f32], sums: &mut [i32]| {
            #[cfg(target_arch = "x86_64")]
            if x86::has_avx2() {
                // SAFETY: the CPU has the instructions.
                return unsafe { x86::round_groups(x, q, d, totals, sums, group, half_scales, half_sums) };
            }
            round_groups(x, q, d, totals, sums, group, half_scales, half_sums)
        };
        if x.len() < 2 * PART {
            round(x, &mut out.q, &mut out.d, &mut out.totals, &mut out.sums);
            return out;
        }
        let (q, sums) = (Ptr(out.q.as_mut_ptr()), Ptr(out.sums.as_mut_ptr()));
        let (d, totals) = (Ptr(out.d.as_mut_ptr()), Ptr(out.totals.as_mut_ptr()));
        threads::run(x.len().div_ceil(PART), |i| {
            let at = i * PART;
            let x = &x[at..(at + PART).min(x.len())];
            let (g, len) = (at / group, x.len());
            // SAFETY: each task has its own part of `x` and of the four results.
            unsafe {
                let (d, totals) = (d.part(g, len / group), totals.part(g, len / group));
                round(x, q.part(at, len), d, totals, sums.part(at / 16, len / 16))
            }
        });
        out
    }

    /// Codes, scales and sums of row `i`.
    #[inline(always)]
    fn row(&self, i: usize, k: usize, group: usize) -> (&[i8], &[f32], &[i32]) {
        (
            &self.q[i * k..][..k],
            &self.d[i * k / group..][..k / group],
            &self.sums[i * k / 16..][..k / 16],
        )
    }
}

/// Fills the codes, scales and sums of whole groups of `x`, all of which start at 0.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn round_groups(
    x: &[f32],
    q: &mut [i8],
    d: &mut [f32],
    totals: &mut [f32],
    sums: &mut [i32],
    group: usize,
    half_scales: bool,
    half_sums: bool,
) {
    let groups = x.chunks_exact(group).zip(q.chunks_exact_mut(group));
    let scales = d.iter_mut().zip(totals).zip(sums.chunks_exact_mut(group / 16));
    for ((x, q), ((d, total), sums)) in groups.zip(scales) {
        let runs = x.as_chunks::<16>().0;
        // Positive float bits sort NaNs above infinity. Keep them in the scale: the codes
        // alone cannot carry a NaN through the integer dot product.
        let mut lanes = [0u32; 16];
        for x in runs {
            for (m, x) in lanes.iter_mut().zip(x) {
                *m = (*m).max(x.abs().to_bits());
            }
        }
        let max = f32::from_bits(lanes.into_iter().max().unwrap());
        if max == 0.0 {
            continue;
        }
        let scale = 127.0 / max;
        *d = if half_scales {
            f16::from_f32(max / 127.0).to_f32()
        } else {
            1.0 / scale
        };
        for ((x, q), sum) in runs.iter().zip(q.as_chunks_mut::<16>().0).zip(sums) {
            for (q, x) in q.iter_mut().zip(x) {
                *q = round_code(x * scale);
            }
            *sum = q.iter().map(|&q| q as i32).sum();
            *total += *sum as f32;
        }
        *total = if half_sums {
            f16::from_f32(*total * (max / 127.0)).to_f32()
        } else {
            *total * *d
        };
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

/// Weight rows `r0..r1` times every activation row. `b` holds one row.
fn rows(job: &Job, b: &mut Blocks, r0: usize, r1: usize) {
    let &Job { f, m, k, n, .. } = job;
    for r in r0..r1 {
        let bytes = &job.w[r * job.row_bytes..][..job.row_bytes];
        quant::unpack(job.dtype, bytes, b, quant::codes);
        for i in 0..m {
            let (q, d, sums) = job.x.row(i, k, f.group);
            let mut total = 0.0;
            for (g, d) in d.iter().enumerate() {
                let (mut scaled, mut mins) = (0i32, 0i32);
                for at in (g * f.group..(g + 1) * f.group).step_by(16) {
                    let pairs = b.codes[at..at + 16].iter().zip(&q[at..at + 16]);
                    let t: i32 = pairs.map(|(&u, &q)| u as i32 * q as i32).sum();
                    let sum = sums[at / 16];
                    scaled += b.scale[at / f.sub] * (t - f.zero * sum);
                    mins += b.min[at / f.sub] * sum;
                }
                total += if f.group == 32 && f.zero == 0 {
                    // The minimum meets the rounded sum, as with ggml's `Q8_1` blocks.
                    d * b.d[g] * scaled as f32 + b.o[g] * job.x.totals[i * k / f.group + g]
                } else {
                    d * (b.d[g] * scaled as f32 + b.o[g] * mins as f32)
                };
            }
            // SAFETY: only this task writes columns `r0..r1` of the `m x n` result.
            unsafe { *job.out.get().add(i * n + r) = total };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[path = "cpu_wide_dots.rs"]
mod wide_dots;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;
    use std::ops::Range;

    pub fn has_avx2() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }

    pub fn has_vnni() -> bool {
        has_avx2()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
    }

    /// [`super::round_groups`] with wide registers.
    #[target_feature(enable = "avx2,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub fn round_groups(
        x: &[f32],
        q: &mut [i8],
        d: &mut [f32],
        totals: &mut [f32],
        sums: &mut [i32],
        group: usize,
        half_scales: bool,
        half_sums: bool,
    ) {
        super::round_groups(x, q, d, totals, sums, group, half_scales, half_sums)
    }

    /// [`quant::codes`] of the block at `b`, in a register.
    ///
    /// # Safety
    /// Needs AVX2 and a whole block. So do the functions below.
    #[inline(always)]
    unsafe fn codes(dtype: DType, b: *const u8, run: usize) -> __m256i {
        unsafe {
            let low4 = _mm256_set1_epi8(15);
            let load = |at: usize| _mm256_loadu_si256(b.add(at).cast());
            let nibbles = |at: usize| {
                let v = _mm_loadu_si128(b.add(at).cast());
                _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), low4)
            };
            // Bit `i` of the 4 bytes at `at`, as the fifth bit of byte `i`.
            let fifth = |at: usize| {
                let bits = b.add(at).cast::<i32>().read_unaligned();
                _mm256_and_si256(spread(bits), _mm256_set1_epi8(16))
            };
            let shift = |v, count: usize| _mm256_srl_epi16(v, _mm_cvtsi32_si128(count as i32));
            // Four 2-bit codes per byte, across 32 bytes for every 128 elements.
            let pairs = |at: usize| {
                let v = shift(load(at + run / 4 * 32), run % 4 * 2);
                _mm256_and_si256(v, _mm256_set1_epi8(3))
            };
            let table = |v, t: &[u8; 16]| {
                let t = _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr().cast()));
                _mm256_shuffle_epi8(t, v)
            };
            if dtype.is_grid() {
                let block = std::slice::from_raw_parts(b, dtype.block().1);
                let (v, bits) = quant::grid_points(dtype, block, run);
                let [v0, v1, v2, v3] = v.map(|v| v as i64);
                return grid(
                    quant::is_iq1(dtype),
                    _mm256_set_epi64x(v3, v2, v1, v0),
                    bits,
                );
            }
            match dtype {
                DType::Q2K => return pairs(16),
                DType::Q3K => {
                    let high = _mm256_and_si256(shift(load(0), run), _mm256_set1_epi8(1));
                    return _mm256_or_si256(pairs(32), _mm256_slli_epi16(high, 2));
                }
                DType::IQ4_NL => return table(nibbles(2), &quant::IQ4),
                DType::IQ4_XS => return table(nibbles(8 + run * 16), &quant::IQ4),
                DType::MXFP4 => return table(nibbles(1), &quant::FP4),
                DType::TQ2_0 => return pairs(0),
                DType::TQ1_0 => return tq1(b, run),
                _ => {}
            }
            match dtype {
                DType::Q8_0 => _mm256_xor_si256(load(2), _mm256_set1_epi8(-128)),
                DType::Q4_0 => nibbles(2),
                DType::Q4_1 => nibbles(4),
                DType::Q5_0 => _mm256_or_si256(nibbles(6), fifth(2)),
                DType::Q5_1 => _mm256_or_si256(nibbles(8), fifth(4)),
                DType::Q4K => _mm256_and_si256(shift(load(16 + run / 2 * 32), run % 2 * 4), low4),
                DType::Q5K => {
                    let low = shift(load(48 + run / 2 * 32), run % 2 * 4);
                    let high = _mm256_and_si256(shift(load(16), run), _mm256_set1_epi8(1));
                    _mm256_or_si256(_mm256_and_si256(low, low4), _mm256_slli_epi16(high, 4))
                }
                _ => {
                    let (half, r) = (run / 4, run % 4);
                    let low = shift(load(half * 64 + r % 2 * 32), r / 2 * 4);
                    let high = shift(load(128 + half * 32), 2 * r);
                    let high = _mm256_and_si256(high, _mm256_set1_epi8(3));
                    _mm256_or_si256(_mm256_and_si256(low, low4), _mm256_slli_epi16(high, 4))
                }
            }
        }
    }

    /// Bit `i` as the whole byte `i`.
    #[inline(always)]
    unsafe fn spread(bits: i32) -> __m256i {
        unsafe {
            let byte = _mm256_set_epi64x(
                0x0303_0303_0303_0303,
                0x0202_0202_0202_0202,
                0x0101_0101_0101_0101,
                0,
            );
            let mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let bits = _mm256_shuffle_epi8(_mm256_set1_epi32(bits), byte);
            _mm256_cmpeq_epi8(_mm256_and_si256(bits, mask), mask)
        }
    }

    /// The codes of a grid format from its [`quant::grid_points`].
    #[inline(always)]
    unsafe fn grid(iq1: bool, v: __m256i, bits: u32) -> __m256i {
        unsafe {
            let mask = spread(bits as i32);
            if iq1 {
                return _mm256_add_epi8(v, _mm256_and_si256(mask, _mm256_set1_epi8(2)));
            }
            let signed = _mm256_sub_epi8(_mm256_xor_si256(v, mask), mask);
            _mm256_add_epi8(signed, _mm256_set1_epi8(64))
        }
    }

    /// The codes of run `run` of a `TQ1_0` block: [`quant::trit`] of the bytes of [`quant::tq1_place`],
    /// with byte products done in 16 bits.
    #[inline(always)]
    unsafe fn tq1(b: *const u8, run: usize) -> __m256i {
        unsafe {
            let pow = |n: usize| _mm_set1_epi8(quant::POW3[n] as i8);
            let middle = _mm_loadu_si128(b.add(32).cast());
            let (bytes, times) = match run {
                0..5 => (
                    _mm256_loadu_si256(b.cast()),
                    _mm256_set1_epi8(quant::POW3[run] as i8),
                ),
                5 | 6 => (
                    _mm256_set_m128i(middle, middle),
                    _mm256_set_m128i(pow(2 * run - 9), pow(2 * run - 10)),
                ),
                _ => {
                    let last = _mm_set1_epi32(b.add(48).cast::<i32>().read_unaligned());
                    let times = _mm_set_epi32(0x1b1b_1b1b, 0x0909_0909, 0x0303_0303, 0x0101_0101);
                    (
                        _mm256_set_m128i(last, middle),
                        _mm256_set_m128i(times, pow(4)),
                    )
                }
            };
            let low = _mm256_set1_epi16(0xff);
            let high = |v| _mm256_srli_epi16(v, 8);
            // Bytes times bytes, modulo 256.
            let even = _mm256_and_si256(_mm256_mullo_epi16(bytes, times), low);
            let odd = _mm256_slli_epi16(_mm256_mullo_epi16(high(bytes), high(times)), 8);
            let q = _mm256_or_si256(even, odd);
            // The top trit: 3 q / 256.
            let three = _mm256_set1_epi16(3);
            let even = high(_mm256_mullo_epi16(_mm256_and_si256(q, low), three));
            let odd = _mm256_andnot_si256(low, _mm256_mullo_epi16(high(q), three));
            _mm256_or_si256(even, odd)
        }
    }

    /// Half-precision values. Several at a time, because the 2-byte load of a single one merges into
    /// a register in use and waits for it: the products with blocks of 32 took twice as long.
    #[inline(always)]
    unsafe fn widen(h: [i16; 8]) -> [f32; 8] {
        unsafe {
            let mut out = [0.0; 8];
            _mm256_storeu_ps(
                out.as_mut_ptr(),
                _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().cast())),
            );
            out
        }
    }
    #[inline(always)]
    pub unsafe fn half_at(b: *const u8, at: usize) -> f32 {
        unsafe {
            let h = b.add(at).cast::<i16>().read_unaligned();
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
        }
    }

    #[inline(always)]
    pub unsafe fn sum(v: __m256) -> f32 {
        unsafe {
            let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)))
        }
    }

    /// The weight row at `w` times `R` activation rows from row `i`. `products` adds the products
    /// of 32 codes in groups of 4, in order.
    #[inline(always)]
    unsafe fn dots<const R: usize>(
        dtype: DType,
        w: *const u8,
        job: &Job,
        i: usize,
        products: &impl Fn(__m256i, __m256i) -> __m256i,
    ) -> [f32; R] {
        let f = quant::format(dtype);
        let size = dtype.block().1;
        let groups = job.k / f.group;
        let x: [_; R] = std::array::from_fn(|r| job.x.row(i + r, job.k, f.group));
        // SAFETY: the row has `groups` blocks, and the activation rows as many groups.
        unsafe {
            let codes_at = |r: usize, at: usize| _mm256_loadu_si256(x[r].0.as_ptr().add(at).cast());
            let sums_at = |r: usize, at: usize| _mm256_loadu_si256(x[r].2.as_ptr().add(at).cast());
            let scale_of = |r: usize, g: usize| *x[r].1.get_unchecked(g);
            let mut total = [_mm256_setzero_ps(); R];
            // What the zero point and the minimum add, which only needs the sums of the activations.
            let mut rest = [0.0f32; R];
            let has_min = matches!(dtype, DType::Q4_1 | DType::Q5_1);
            let (mut scale, mut min) = ([0.0; 8], [0.0; 8]);
            for g in 0..groups {
                let b = w.add(g * size);
                if f.group == 32 {
                    if g % 8 == 0 {
                        let block = |i: usize| w.add((g + i).min(groups - 1) * size);
                        let header = |at: usize| {
                            widen(std::array::from_fn(|i| {
                                block(i).add(at).cast::<i16>().read_unaligned()
                            }))
                        };
                        scale = if dtype == DType::MXFP4 {
                            std::array::from_fn(|i| quant::e8m0_half(*block(i)))
                        } else {
                            header(0)
                        };
                        if has_min {
                            min = header(2);
                        }
                    }
                    let u = codes(dtype, b, 0);
                    let d = scale[g % 8];
                    let base = if has_min {
                        min[g % 8]
                    } else {
                        d * -(f.zero as f32)
                    };
                    for r in 0..R {
                        let t = _mm256_cvtepi32_ps(products(u, codes_at(r, g * 32)));
                        total[r] = _mm256_fmadd_ps(t, _mm256_set1_ps(d * scale_of(r, g)), total[r]);
                        rest[r] += base * *job.x.totals.get_unchecked((i + r) * groups + g);
                    }
                    continue;
                }
                if !matches!(dtype, DType::Q4K | DType::Q5K) {
                    let (d, o, scales, mins) = sixteen(dtype, b);
                    let mut scaled = [_mm256_setzero_si256(); R];
                    for run in 0..8 {
                        let u = codes(dtype, b, run);
                        // Scale 2 run for the first 16 codes, scale 2 run + 1 for the others.
                        let at = (run % 4 * 2) as i32;
                        let pick = _mm256_add_epi32(
                            _mm256_set1_epi32(at),
                            _mm256_set_epi32(1, 1, 1, 1, 0, 0, 0, 0),
                        );
                        let s = _mm256_permutevar8x32_epi32(scales[run / 4], pick);
                        for (r, scaled) in scaled.iter_mut().enumerate() {
                            let t = products(u, codes_at(r, g * 256 + run * 32));
                            *scaled = _mm256_add_epi32(*scaled, _mm256_mullo_epi32(t, s));
                        }
                    }
                    for r in 0..R {
                        let (a, b) = (sums_at(r, g * 16), sums_at(r, g * 16 + 8));
                        let x = scale_of(r, g);
                        // The zero point in integers, where it cancels exactly.
                        let dot = |s: [__m256i; 2]| {
                            let a = _mm256_mullo_epi32(a, s[0]);
                            _mm256_add_epi32(a, _mm256_mullo_epi32(b, s[1]))
                        };
                        let shift = _mm256_mullo_epi32(dot(scales), _mm256_set1_epi32(f.zero));
                        let scaled = _mm256_cvtepi32_ps(_mm256_sub_epi32(scaled[r], shift));
                        total[r] = _mm256_fmadd_ps(scaled, _mm256_set1_ps(d * x), total[r]);
                        if let Some(mins) = mins {
                            let mins = _mm256_cvtepi32_ps(dot(mins));
                            total[r] = _mm256_fmadd_ps(mins, _mm256_set1_ps(o * x), total[r]);
                        }
                    }
                    continue;
                }
                let d = half_at(b, 0);
                let mut scaled = [_mm256_setzero_si256(); R];
                // Integer scales of the 8 runs, and the minimums.
                let (s, m) = quant::scales_mins(&*b.add(4).cast());
                let wide =
                    |v: [u8; 8]| _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(v)));
                let (scales, mins, base) = (wide(s), wide(m), -half_at(b, 2));
                for run in 0..8 {
                    let u = codes(dtype, b, run);
                    let s = _mm256_permutevar8x32_epi32(scales, _mm256_set1_epi32(run as i32));
                    for (r, scaled) in scaled.iter_mut().enumerate() {
                        let t = products(u, codes_at(r, g * 256 + run * 32));
                        *scaled = _mm256_add_epi32(*scaled, _mm256_mullo_epi32(t, s));
                    }
                }
                for r in 0..R {
                    let (a, b) = (sums_at(r, g * 16), sums_at(r, g * 16 + 8));
                    let sums = _mm256_permute4x64_epi64(_mm256_hadd_epi32(a, b), 0b11_01_10_00);
                    let others = _mm256_mullo_epi32(sums, mins);
                    let x = scale_of(r, g);
                    let scaled = _mm256_cvtepi32_ps(scaled[r]);
                    total[r] = _mm256_fmadd_ps(scaled, _mm256_set1_ps(d * x), total[r]);
                    let others = _mm256_cvtepi32_ps(others);
                    total[r] = _mm256_fmadd_ps(others, _mm256_set1_ps(base * x), total[r]);
                }
            }
            std::array::from_fn(|r| sum(total[r]) + rest[r])
        }
    }

    /// The header of a block of 256 with a scale per 16 elements: `d`, `o`, the 16 integer scales
    /// and the minimums, if any, 8 per register.
    #[inline(always)]
    unsafe fn sixteen(
        dtype: DType,
        b: *const u8,
    ) -> (f32, f32, [__m256i; 2], Option<[__m256i; 2]>) {
        unsafe {
            let signed = |s: __m128i| {
                [
                    _mm256_cvtepi8_epi32(s),
                    _mm256_cvtepi8_epi32(_mm_unpackhi_epi64(s, s)),
                ]
            };
            let load = |s: &[i8; 16]| signed(_mm_loadu_si128(s.as_ptr().cast()));
            match dtype {
                DType::Q6K => (
                    half_at(b, 208),
                    0.0,
                    signed(_mm_loadu_si128(b.add(192).cast())),
                    None,
                ),
                DType::Q3K => (
                    half_at(b, 108),
                    0.0,
                    load(&quant::q3_scales(&*b.add(96).cast())),
                    None,
                ),
                DType::Q2K => {
                    let v = _mm_loadu_si128(b.cast());
                    let low4 = _mm_set1_epi8(15);
                    let s = _mm_and_si128(v, low4);
                    let m = _mm_and_si128(_mm_srli_epi16(v, 4), low4);
                    (half_at(b, 80), -half_at(b, 82), signed(s), Some(signed(m)))
                }
                DType::IQ4_XS => {
                    let s = quant::iq4_scales(std::slice::from_raw_parts(b, 8));
                    (
                        half_at(b, 0),
                        0.0,
                        load(&std::array::from_fn(|j| s[j / 2])),
                        None,
                    )
                }
                DType::TQ1_0 | DType::TQ2_0 => {
                    let at = if dtype == DType::TQ1_0 { 52 } else { 64 };
                    let one = _mm256_set1_epi32(1);
                    (half_at(b, at), 0.0, [one, one], None)
                }
                _ if dtype.is_grid() => {
                    let block = std::slice::from_raw_parts(b, dtype.block().1);
                    let (d, s) = quant::grid_header(dtype, block);
                    (d, 0.0, load(&s), None)
                }
                _ => unreachable!("{dtype:?} has no scale per 16"),
            }
        }
    }

    #[inline(always)]
    unsafe fn rows_of(
        dtype: DType,
        job: &Job,
        r0: usize,
        r1: usize,
        products: impl Fn(__m256i, __m256i) -> __m256i,
    ) {
        let &Job { m, k, n, .. } = job;
        // As many activation rows at a time as fit in the first-level cache.
        let tile = (24 * 1024 / k).max(1).next_multiple_of(4);
        for i0 in (0..m).step_by(tile) {
            let end = (i0 + tile).min(m);
            for r in r0..r1 {
                let mut i = i0;
                // SAFETY: `w` has `n` rows; only this task writes columns `r0..r1` of the result.
                unsafe {
                    let w = job.w.as_ptr().add(r * job.row_bytes);
                    let put = |i: usize, y: f32| *job.out.get().add(i * n + r) = y;
                    while i + 4 <= end {
                        let y = dots::<4>(dtype, w, job, i, &products);
                        y.into_iter().enumerate().for_each(|(j, y)| put(i + j, y));
                        i += 4;
                    }
                    while i < end {
                        put(i, dots::<1>(dtype, w, job, i, &products)[0]);
                        i += 1;
                    }
                }
            }
        }
    }

    /// `rows_of` with the format as a constant, for the compiler to drop the others.
    macro_rules! rows_of_any {
        ($job:ident, $r0:ident, $r1:ident, $products:expr, $($dtype:ident)*) => {
            match $job.dtype {
                $(DType::$dtype => unsafe { rows_of(DType::$dtype, $job, $r0, $r1, $products) },)*
                _ => unreachable!(),
            }
        };
    }

    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni")]
    pub fn rows_vnni(job: &Job, _: &mut Blocks, r0: usize, r1: usize) {
        let products = |u, q| _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, q);
        rows_of_any!(job, r0, r1, products, Q8_0 Q4_0 Q4_1 Q5_0 Q5_1 Q4K Q5K Q6K Q2K Q3K IQ4_NL IQ4_XS MXFP4 TQ1_0 TQ2_0
            IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub fn rows_avx2(job: &Job, _: &mut Blocks, r0: usize, r1: usize) {
        // Through 16 bits, where sums of two products cannot overflow.
        let products = |u, q| {
            let half = |u, q| _mm256_madd_epi16(_mm256_cvtepu8_epi16(u), _mm256_cvtepi8_epi16(q));
            let low = half(_mm256_castsi256_si128(u), _mm256_castsi256_si128(q));
            let high = half(
                _mm256_extracti128_si256(u, 1),
                _mm256_extracti128_si256(q, 1),
            );
            _mm256_permute4x64_epi64(_mm256_hadd_epi32(low, high), 0b11_01_10_00)
        };
        rows_of_any!(job, r0, r1, products, Q8_0 Q4_0 Q4_1 Q5_0 Q5_1 Q4K Q5K Q6K Q2K Q3K IQ4_NL IQ4_XS MXFP4 TQ1_0 TQ2_0
            IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S)
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    fn unpack(dtype: DType, bytes: &[u8], b: &mut Blocks) {
        quant::unpack(dtype, bytes, b, |dtype, b, run, out| {
            // SAFETY: a whole block, and 32 bytes to write.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), codes(dtype, b.as_ptr(), run)) }
        })
    }

    /// 16 activation rows side by side: for every 4 values along `k`, the 4 of each row.
    pub struct Band {
        q: Aligned<i8>,
        d: Vec<f32>,
        totals: Vec<f32>,
        /// -zero times each sub-block sum, shared by every weight row.
        bias: Vec<i32>,
        /// Sums of `sub` codes, for the blocks of 256 with minimums: for every two, those of each row.
        pairs: Vec<i16>,
    }

    impl Band {
        pub fn new(x: &Activations, m: usize, k: usize, f: Format, band: usize, flip: bool) -> Band {
            let Format { group, sub, zero } = f;
            let with_pairs = group == 256 && zero == 0;
            let mut out = Band {
                q: Aligned::zeros(k * 16),
                d: vec![0.0; k / group * 16],
                totals: vec![0.0; if group == 32 && zero == 0 { k / group * 16 } else { 0 }],
                bias: vec![0; if zero != 0 { k / sub * 16 } else { 0 }],
                pairs: vec![0; if with_pairs { k / sub * 16 } else { 0 }],
            };
            for j in 0..(m - band * 16).min(16) {
                let i = band * 16 + j;
                for (l, q) in x.q[i * k..][..k].as_chunks::<4>().0.iter().enumerate() {
                    let mask = if flip { i8::MIN } else { 0 };
                    out.q[l * 64 + j * 4..][..4].copy_from_slice(&q.map(|v| v ^ mask));
                }
                for (g, d) in x.d[i * k / group..][..k / group].iter().enumerate() {
                    out.d[g * 16 + j] = *d;
                    if !out.totals.is_empty() {
                        out.totals[g * 16 + j] = x.totals[i * k / group + g];
                    }
                }
                if zero != 0 {
                    let sums = x.sums[i * k / 16..][..k / 16].chunks_exact(sub / 16);
                    for (s, sums) in sums.enumerate() {
                        out.bias[s * 16 + j] = -zero * sums.iter().sum::<i32>();
                    }
                } else if with_pairs {
                    let sums = x.sums[i * k / 16..][..k / 16].chunks_exact(sub / 16);
                    for (s, sums) in sums.enumerate() {
                        // At most 32 codes of 127.
                        out.pairs[s / 2 * 32 + j * 2 + s % 2] = sums.iter().sum::<i32>() as i16;
                    }
                }
            }
            out
        }
    }

    /// With unsigned activations the signed weight bytes can be broadcast directly
    /// from memory by VPDPBUSD. Undo the +128 once per weight group, shared by all bands.
    fn corrections<const SUB: usize>(b: &Blocks, out: &mut [i32]) {
        for (g, correction) in out.iter_mut().enumerate() {
            let codes = &b.codes[g * 256..][..256];
            let scales = &b.scale[g * (256 / SUB)..][..256 / SUB];
            let mut sum = 0;
            for (weights, &s) in codes.chunks_exact(SUB).zip(scales) {
                sum += weights.iter().map(|&v| v as i32).sum::<i32>() * s;
            }
            *correction = -128 * sum;
        }
    }

    /// Adds to `out` 8 weight rows, starting at row `r` of `b`, times a band, for elements `part` of
    /// the rows: an outer product, where one instruction multiplies 4 weights by the 64 activations
    /// they meet.
    ///
    /// The sizes of the format are constants, or the inner loop would divide by them. `MIN`: it has
    /// minimums and no zero point. `UNIT`: all its integer scales are 1 or
    /// already applied. `FLIP`: activations are unsigned and weights signed.
    ///
    /// # Safety
    /// Needs the instructions, 8 rows of `k` elements in `b` from `r` on, and `k` in the band.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn band8<const GROUP: usize, const SUB: usize, const MIN: bool, const UNIT: bool, const FLIP: bool>(
        k: usize,
        part: Range<usize>,
        b: &Blocks,
        r: usize,
        x: &Band,
        out: &mut [[f32; 16]; 8],
        correction: &[i32],
    ) {
        assert!(x.q.len() == k * 16 && k.is_multiple_of(GROUP));
        assert!(!FLIP || correction.len() >= (r + 8) * (k / GROUP));
        assert!(MIN || x.bias.len() == k / SUB * 16);
        assert!(!MIN || GROUP != 32 || x.totals.len() == k / GROUP * 16);
        assert!(part.end <= k && part.start.is_multiple_of(GROUP));
        assert!(b.codes.len() >= (r + 8) * k && (!MIN || GROUP == 32 || x.pairs.len() == k / SUB * 16));
        // Groups of 32 with a minimum take it from the rounded sums, as ggml's `Q8_1` blocks do.
        let half_min = MIN && GROUP == 32;
        let none = _mm512_setzero_si512();
        // SAFETY: all of these have a value per element, sub-block or group of the rows above.
        unsafe {
            let codes = b.codes.as_ptr().add(r * k);
            let (scales, minimums) = (b.scale.as_ptr().add(r * k / SUB), b.min.as_ptr().add(r * k / SUB));
            let (ds, os) = (b.d.as_ptr().add(r * k / GROUP), b.o.as_ptr().add(r * k / GROUP));
            let (subs, groups) = (k / SUB, k / GROUP);
            let mut total = [_mm512_setzero_ps(); 8];
            for (total, out) in total.iter_mut().zip(&*out) {
                *total = _mm512_loadu_ps(out.as_ptr());
            }
            for g in part.start / GROUP..part.end / GROUP {
                let mut scaled = [none; 8];
                if FLIP {
                    for (i, v) in scaled.iter_mut().enumerate() {
                        *v = _mm512_set1_epi32(*correction.get_unchecked((r + i) * groups + g));
                    }
                }
                for s in g * GROUP / SUB..(g + 1) * GROUP / SUB {
                    let bias = if MIN { none } else { _mm512_loadu_si512(x.bias.as_ptr().add(s * 16).cast()) };
                    let mut t = if UNIT && FLIP { scaled } else { [bias; 8] };
                    for l in 0..SUB / 4 {
                        let l = s * SUB + l * 4;
                        let q = _mm512_loadu_si512(x.q.as_ptr().add(l * 16).cast());
                        for (i, t) in t.iter_mut().enumerate() {
                            let u = codes.add(i * k + l).cast::<i32>().read_unaligned();
                            let w = _mm512_set1_epi32(u);
                            *t = if FLIP {
                                _mm512_dpbusd_epi32(*t, q, w)
                            } else {
                                _mm512_dpbusd_epi32(*t, w, q)
                            };
                        }
                    }
                    if UNIT && FLIP {
                        scaled = t;
                        continue;
                    }
                    for i in 0..8 {
                        let mut v = t[i];
                        if !UNIT {
                            let s = _mm512_set1_epi32(*scales.add(i * subs + s));
                            v = _mm512_mullo_epi32(v, s);
                        }
                        scaled[i] = _mm512_add_epi32(scaled[i], v);
                    }
                }
                let mut mins = [none; 8];
                if MIN && !half_min {
                    for s in (g * GROUP / SUB..(g + 1) * GROUP / SUB).step_by(2) {
                        let sums = _mm512_loadu_si512(x.pairs.as_ptr().add(s * 16).cast());
                        for (i, mins) in mins.iter_mut().enumerate() {
                            // Both are below 64.
                            let m = minimums.add(i * subs + s);
                            let m = _mm512_set1_epi32(*m | *m.add(1) << 16);
                            *mins = _mm512_dpwssd_epi32(*mins, sums, m);
                        }
                    }
                }
                let d = _mm512_loadu_ps(x.d.as_ptr().add(g * 16));
                for i in 0..8 {
                    let at = i * groups + g;
                    let v = _mm512_mul_ps(_mm512_cvtepi32_ps(scaled[i]), _mm512_set1_ps(*ds.add(at)));
                    let o = _mm512_set1_ps(*os.add(at));
                    if half_min {
                        let totals = _mm512_loadu_ps(x.totals.as_ptr().add(g * 16));
                        total[i] = _mm512_fmadd_ps(v, d, total[i]);
                        total[i] = _mm512_fmadd_ps(o, totals, total[i]);
                    } else if MIN {
                        let v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(mins[i]), o, v);
                        total[i] = _mm512_fmadd_ps(v, d, total[i]);
                    } else {
                        total[i] = _mm512_fmadd_ps(v, d, total[i]);
                    }
                }
            }
            for (out, total) in out.iter_mut().zip(total) {
                _mm512_storeu_ps(out.as_mut_ptr(), total);
            }
        }
    }

    /// The whole product in bands, for many activation rows. `wide`: with [`wide_dots`], which the
    /// caller detected.
    pub fn bands(job: &Job, wide: bool) {
        /// Weight rows per task, a multiple of 8: unpacked, they stay in the second-level cache.
        const ROWS: usize = 32;
        /// Elements of the rows at a time: the part of a band stays in the first-level cache while
        /// all the weight rows of the task pass over it.
        const PART: usize = 1024;
        let &Job { f, m, k, n, .. } = job;
        let unit = f.group == 32 || matches!(job.dtype, DType::TQ1_0 | DType::TQ2_0);
        // Only these formats have raw codes below 128 and enough reuse to
        // amortize the correction. Other formats keep unsigned weights.
        let flip = m >= 128 && matches!(job.dtype, DType::Q2K | DType::Q3K | DType::Q4K | DType::Q5K | DType::Q6K | DType::IQ2_S);
        let band8 = match (f.group, f.sub, f.zero == 0, unit, flip) {
            (256, 32, true, _, true) => band8::<256, 32, true, false, true>,
            (256, 16, false, _, true) => band8::<256, 16, false, false, true>,
            (256, 16, true, _, true) => band8::<256, 16, true, true, true>,
            (32, _, false, _, _) => band8::<32, 32, false, true, false>,
            (32, _, true, _, _) => band8::<32, 32, true, true, false>,
            (_, 32, false, true, _) => band8::<256, 32, false, true, false>,
            (_, 32, false, false, _) => band8::<256, 32, false, false, false>,
            (_, 32, true, _, _) => band8::<256, 32, true, false, false>,
            (_, _, false, _, _) => band8::<256, 16, false, false, false>,
            (_, _, true, _, _) => band8::<256, 16, true, false, false>,
        };
        let mut bands: Vec<Option<Band>> = (0..m.div_ceil(16)).map(|_| None).collect();
        let slots = Ptr(bands.as_mut_ptr());
        threads::run(bands.len(), |i| {
            // SAFETY: each task has a band of its own.
            unsafe { slots.part(i, 1)[0] = Some(Band::new(job.x, m, k, f, i, flip)) }
        });
        let bands: Vec<Band> = bands.into_iter().flatten().collect();
        for_tasks(
            n.div_ceil(ROWS),
            m * k * n < SERIAL,
            || (Blocks::new(f, ROWS * k), vec![0i32; if flip { ROWS * (k / 256) } else { 0 }]),
            |(b, correction), task| {
                let r0 = task * ROWS;
                let count = ROWS.min(n - r0);
                let bytes = &job.w[r0 * job.row_bytes..][..count * job.row_bytes];
                // SAFETY: the caller detected these instructions; so for `band8` below.
                unsafe {
                    if wide {
                        wide_dots::unpack(job.dtype, bytes, b)
                    } else {
                        unpack(job.dtype, bytes, b)
                    }
                };
                if flip {
                    if f.sub == 16 {
                        corrections::<16>(b, correction);
                        if job.dtype == DType::Q2K {
                            // A two-bit code times a four-bit scale fits in one byte.
                            // Apply the scale once, after computing the original correction.
                            for (codes, &s) in b.codes[..count * k].chunks_exact_mut(16).zip(&b.scale) {
                                for code in codes {
                                    *code *= s as u8;
                                }
                            }
                        }
                    } else {
                        corrections::<32>(b, correction);
                    }
                }
                for (i, band) in bands.iter().enumerate() {
                    let mut res = [[[0.0; 16]; 8]; ROWS / 8];
                    for at in (0..k).step_by(PART) {
                        let part = at..(at + PART).min(k);
                        // The last rows of a short group are left over from the previous task and
                        // only reach results that are not written.
                        for (r, res) in (0..count).step_by(8).zip(&mut res) {
                            unsafe { band8(k, part.clone(), b, r, band, res, correction) };
                        }
                    }
                    for (c, res) in res.as_flattened()[..count].iter().enumerate() {
                        for (j, &y) in res[..(m - i * 16).min(16)].iter().enumerate() {
                            // SAFETY: only this task writes these columns.
                            unsafe { *job.out.get().add((i * 16 + j) * n + r0 + c) = y };
                        }
                    }
                }
            },
        );
    }
}

/// `A W^T` with quantized `W`: `a` is `m x k`, `w` holds `n` rows of `k` elements, and `out` gets
/// all of its `m x n` values.
pub(super) fn quantized(dtype: DType, a: &[f32], w: &[u8], [m, k, n]: [usize; 3], out: &mut [f32]) {
    let f = quant::format(dtype);
    let row_bytes = dtype.bytes(k);
    assert!(a.len() == m * k && w.len() >= n * row_bytes && out.len() == m * n);
    let x = Activations::new(a, dtype);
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
            return x86::bands(&job, wide_dots::detected());
        }
        run = x86::rows_vnni;
        if wide_dots::detected() {
            run = |job, _, r0, r1| unsafe { wide_dots::rows(job, r0, r1) };
        } else if wide_dots::older(dtype) {
            run = |job, _, r0, r1| unsafe { wide_dots::rows_older(job, r0, r1) };
        }
    } else if x86::has_avx2() {
        run = x86::rows_avx2;
    }
    // About 3 us each: the threads end the loop at nearly the same time.
    let step = (SERIAL / 4 / (m * k).max(1)).clamp(4, 256);
    for_tasks(
        n.div_ceil(step),
        m * k * n < SERIAL,
        || Blocks::new(f, k),
        // SAFETY: `run` only needs instructions that were detected.
        |b, i| unsafe { run(&job, b, i * step, ((i + 1) * step).min(n)) },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn large_quantized_products_match_smaller_batches() {
        if !x86::has_vnni() {
            return;
        }
        // End with a partial band, weight tile and depth panel.
        let (m, k, n) = (129, 1280, 37);
        let mut rng = crate::Rng::new(17);
        let a: Vec<_> = (0..m * k).map(|_| rng.normal()).collect();
        let w: Vec<_> = (0..n * k).map(|_| rng.normal()).collect();
        for dtype in [DType::Q2K, DType::Q3K, DType::Q4K, DType::Q5K, DType::Q6K, DType::IQ2_S] {
            let importance = dtype.is_grid().then(|| vec![1.0; k]);
            let weights = quant::quantize(dtype, &w, importance.as_deref());
            let mut full = vec![f32::NAN; m * n];
            let mut split = vec![f32::NAN; m * n];
            quantized(dtype, &a, &weights, [m, k, n], &mut full);
            for (x, y) in a.chunks(65 * k).zip(split.chunks_mut(65 * n)) {
                quantized(dtype, x, &weights, [x.len() / k, k, n], y);
            }
            assert_eq!(full, split, "{dtype:?}");
        }
    }

    /// This machine only takes one of the paths by itself.
    #[test]
    fn every_instruction_set_gives_the_same_products() {
        let mut rng = crate::Rng::new(6);
        let mut normal = |len: usize| -> Vec<f32> { (0..len).map(|_| rng.normal()).collect() };
        let (m, n) = (19, 37);
        let (all_a, all_w) = (normal(m * 768), normal(n * 768));
        let quantized = DType::ALL.into_iter().filter(|t| t.is_quantized());
        // Exercise every tail of the eight-block loop, including rows shorter than a batch.
        let sizes = |t: DType| -> &'static [usize] {
            if t.block().0 == 32 {
                &[32, 256, 288, 320, 352, 384, 416, 448, 480, 512]
            } else {
                &[512, 768]
            }
        };
        for (dtype, k) in quantized.flat_map(|t| sizes(t).iter().map(move |&k| (t, k))) {
            let (a, w) = (&all_a[..m * k], &all_w[..n * k]);
            let importance = dtype.is_grid().then_some(&a[..k]);
            let squares = importance.map(|a| a.iter().map(|v| v * v).collect::<Vec<_>>());
            let w = quant::quantize(dtype, w, squares.as_deref());
            let f = quant::format(dtype);
            let x = Activations::new(a, dtype);
            let product = |run: &dyn Fn(&Job)| {
                let mut out = vec![f32::NAN; m * n];
                run(&Job {
                    dtype,
                    f,
                    w: &w,
                    row_bytes: dtype.bytes(k),
                    x: &x,
                    m,
                    k,
                    n,
                    out: Ptr(out.as_mut_ptr()),
                });
                out
            };
            let blocks = || Blocks::new(f, k);
            let want = product(&|job| rows(job, &mut blocks(), 0, n));
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            #[allow(unused_mut)]
            let mut others: Vec<(&str, Vec<f32>)> = Vec::new();
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: each only runs if the CPU has its instructions.
                if x86::has_avx2() {
                    let run = |job: &Job| unsafe { x86::rows_avx2(job, &mut blocks(), 0, n) };
                    others.push(("AVX2", product(&run)));
                }
                if x86::has_vnni() {
                    let run = |job: &Job| unsafe { x86::rows_vnni(job, &mut blocks(), 0, n) };
                    others.push(("VNNI", product(&run)));
                    others.push(("VNNI in bands", product(&|job| x86::bands(job, false))));
                }
                if wide_dots::older(dtype) {
                    let run = |job: &Job| unsafe { wide_dots::rows_older(job, 0, n) };
                    others.push(("AVX-512 without VBMI", product(&run)));
                }
                if wide_dots::detected() {
                    let run = |job: &Job| unsafe { wide_dots::rows(job, 0, n) };
                    others.push(("VBMI and GFNI", product(&run)));
                    others.push(("VBMI and GFNI in bands", product(&|job| x86::bands(job, true))));
                }
            }
            for (name, got) in others {
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    let near = (g - w).abs() <= 1e-6 * scale;
                    assert!(near, "{dtype:?} with {name}, value {i}: {g}, not {w}");
                }
            }
        }
    }

    /// Also for bytes that no quantizer writes.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn any_bytes_unpack_the_same() {
        if !wide_dots::detected() {
            return;
        }
        let mut rng = crate::Rng::new(8);
        for dtype in DType::ALL.into_iter().filter(|t| t.is_quantized()) {
            let (f, len) = (quant::format(dtype), 256 * 40);
            let bytes: Vec<u8> = (0..dtype.bytes(len)).map(|_| (rng.uniform() * 256.0) as u8).collect();
            let (mut want, mut got) = (Blocks::new(f, len), Blocks::new(f, len));
            quant::unpack(dtype, &bytes, &mut want, quant::codes);
            // SAFETY: the instructions were detected.
            unsafe { wide_dots::unpack(dtype, &bytes, &mut got) };
            assert!(got.codes == want.codes, "codes of {dtype:?}");
            let same = |a: &[f32], b: &[f32]| {
                let mut pairs = a.iter().zip(b);
                pairs.all(|(a, b)| a == b || a.is_nan() && b.is_nan())
            };
            assert!(same(&got.d, &want.d) && same(&got.o, &want.o), "header of {dtype:?}");
            if f.group == 256 {
                assert!(got.scale == want.scale && got.min == want.min, "scales of {dtype:?}");
            }
        }
    }
}
