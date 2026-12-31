//! The block formats of GGUF: unpacking and the reference quantizers of ggml (`ggml-quants.c`, MIT).
//!
//! Every format is the same formula with different sizes. A block of `group` elements has a scale
//! `d` and an offset `o`, and each run of `sub` codes a small integer scale `s` and minimum `m`:
//!
//! `value = d * s * (code - zero) + o * m`
//!
//! Formats whose values come from a table (`IQ4_NL`, `IQ4_XS`, `MXFP4`) store as code the table
//! value plus `zero`, so the formula still holds. So do those with a grid, in [`iq`].

pub(crate) mod grids;
mod iq;

#[cfg(feature = "gpu")]
pub(crate) use grids::LEVELS;
#[cfg(target_arch = "x86_64")]
pub(crate) use iq::{header as grid_header, is_iq1, points as grid_points, word as grid_word};

use std::prelude::v1::*;
use crate::DType;
use half::f16;

/// Sizes of a format, in elements.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Format {
    /// Elements per block; also how many activations share a scale in an integer product.
    pub group: usize,
    /// Elements per integer scale and minimum: 16 or 32.
    pub sub: usize,
    pub zero: i32,
}

#[inline]
pub(crate) fn format(dtype: DType) -> Format {
    let (group, sub, zero) = match dtype {
        DType::Q8_0 => (32, 32, 128),
        DType::Q4_0 => (32, 32, 8),
        DType::Q5_0 => (32, 32, 16),
        DType::Q4_1 | DType::Q5_1 => (32, 32, 0),
        DType::Q4K | DType::Q5K => (256, 32, 0),
        DType::Q6K => (256, 16, 32),
        DType::Q2K => (256, 16, 0),
        DType::Q3K => (256, 16, 4),
        DType::IQ4_NL => (32, 32, 128),
        DType::IQ4_XS => (256, 32, 128),
        DType::MXFP4 => (32, 32, 12),
        DType::TQ1_0 | DType::TQ2_0 => (256, 32, 1),
        DType::IQ1_S => (256, 32, iq::IQ1_ZERO),
        DType::IQ1_M => (256, 16, iq::IQ1_ZERO),
        DType::IQ2_XXS | DType::IQ3_XXS | DType::IQ3_S => (256, 32, iq::SIGNED_ZERO),
        DType::IQ2_XS | DType::IQ2_S => (256, 16, iq::SIGNED_ZERO),
        _ => unreachable!("{dtype:?} is not quantized"),
    };
    Format { group, sub, zero }
}

/// ggml's `kvalues_iq4nl` plus 128.
pub(crate) const IQ4: [u8; 16] = [
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
];
/// The E2M1 values doubled (ggml's `kvalues_mxfp4`) plus 12.
pub(crate) const FP4: [u8; 16] = [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0];
/// Powers of 3 that move trit `n` of a `TQ1_0` byte to the top.
pub(crate) const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Unpacked blocks: one byte per code, and the four factors.
pub(crate) struct Blocks {
    pub codes: Vec<u8>,
    pub scale: Vec<i32>,
    pub min: Vec<i32>,
    pub d: Vec<f32>,
    pub o: Vec<f32>,
}

impl Blocks {
    /// Room for `len` elements.
    pub fn new(f: Format, len: usize) -> Blocks {
        Blocks {
            codes: vec![0; len],
            scale: vec![0; len / f.sub],
            min: vec![0; len / f.sub],
            d: vec![0.0; len / f.group],
            o: vec![0.0; len / f.group],
        }
    }
}

/// Half precision to `f32`, without the branches or run-time detection of the `half` crate.
#[inline(always)]
fn widen(h: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(h) as u32;
    let bits = (h & 0x7fff) << 13;
    const EXPONENTS: f32 = f32::from_bits((127 + 112) << 23);
    let finite = (f32::from_bits(bits) * EXPONENTS).to_bits();
    let special = bits | 0x7f80_0000;
    let magnitude = if h & 0x7c00 == 0x7c00 {
        special
    } else {
        finite
    };
    f32::from_bits(magnitude | (h & 0x8000) << 16)
}

/// Half of the power of two of an E8M0 scale, since the table of `MXFP4` is doubled.
#[inline(always)]
pub(crate) fn e8m0_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits((e as u32 - 1) << 23)
    }
}

/// The `N` bytes at `at`.
#[inline(always)]
fn part<const N: usize>(b: &[u8], at: usize) -> &[u8; N] {
    b[at..at + N].try_into().unwrap()
}

/// Trit `n` of a `TQ1_0` byte, 0 to 2: the bytes hold `ceil(256 * trits / 243)`.
#[inline(always)]
pub(crate) fn trit(byte: u8, n: usize) -> u8 {
    ((byte.wrapping_mul(POW3[n]) as u16 * 3) >> 8) as u8
}

/// The byte and trit of element `e` of a `TQ1_0` block: 32 bytes of 5 trits for elements 0..160,
/// 16 more for 160..240 and 4 of 4 trits for the last 16.
#[inline(always)]
pub(crate) fn tq1_place(e: usize) -> (usize, usize) {
    match e {
        0..160 => (e % 32, e / 32),
        160..240 => (32 + (e - 160) % 16, (e - 160) / 16),
        _ => (48 + (e - 240) % 4, (e - 240) / 4),
    }
}

/// The 32 codes of run `run` of block `b`.
pub(crate) fn codes(dtype: DType, b: &[u8], run: usize, out: &mut [u8; 32]) {
    if dtype.is_grid() {
        return iq::codes(dtype, b, run, out);
    }
    // Low nibbles first, then the high ones; and bit `i` of 4 bytes as the fifth bit of code `i`.
    let nibble = |at: usize, i: usize| (b[at + i % 16] >> (i / 16 * 4)) & 15;
    let fifth = |at: usize, i: usize| ((b[at + i / 8] >> (i % 8)) & 1) << 4;
    // Four 2-bit codes per byte, across 32 bytes for every 128 elements.
    let pair = |at: usize, i: usize| (b[at + run / 4 * 32 + i] >> (run % 4 * 2)) & 3;
    for (i, out) in out.iter_mut().enumerate() {
        *out = match dtype {
            DType::Q8_0 => b[2 + i] ^ 0x80,
            DType::Q4_0 => nibble(2, i),
            DType::Q4_1 => nibble(4, i),
            DType::Q5_0 => nibble(6, i) | fifth(2, i),
            DType::Q5_1 => nibble(8, i) | fifth(4, i),
            DType::Q4K => (b[16 + run / 2 * 32 + i] >> (run % 2 * 4)) & 15,
            DType::Q5K => {
                let low = (b[48 + run / 2 * 32 + i] >> (run % 2 * 4)) & 15;
                low | ((b[16 + i] >> run) & 1) << 4
            }
            DType::Q6K => {
                let (half, r) = (run / 4, run % 4);
                let low = (b[half * 64 + r % 2 * 32 + i] >> (r / 2 * 4)) & 15;
                low | ((b[128 + half * 32 + i] >> (2 * r)) & 3) << 4
            }
            DType::Q2K => pair(16, i),
            DType::Q3K => pair(32, i) | ((b[i] >> run) & 1) << 2,
            DType::IQ4_NL => IQ4[nibble(2, i) as usize],
            DType::IQ4_XS => IQ4[nibble(8 + run * 16, i) as usize],
            DType::MXFP4 => FP4[nibble(1, i) as usize],
            DType::TQ1_0 => {
                let (at, n) = tq1_place(run * 32 + i);
                trit(b[at], n)
            }
            DType::TQ2_0 => pair(0, i),
            _ => unreachable!("{dtype:?} is not quantized"),
        };
    }
}

/// The 6-bit scales and minimums of the 8 runs of a K format.
#[inline(always)]
pub(crate) fn scales_mins(b: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let word = |i: usize| u32::from_le_bytes(*part(b, i * 4));
    let (a, b, c) = (word(0), word(1), word(2));
    let join = |low: u32, high: u32| (low as u64 | (high as u64) << 32).to_le_bytes();
    (
        join(
            a & 0x3f3f_3f3f,
            (c & 0x0f0f_0f0f) | ((a >> 2) & 0x3030_3030),
        ),
        join(
            b & 0x3f3f_3f3f,
            ((c >> 4) & 0x0f0f_0f0f) | ((b >> 2) & 0x3030_3030),
        ),
    )
}

/// The 16 signed 6-bit scales of a `Q3_K` block: low nibbles in the first 8 bytes, the top two
/// bits in the last 4.
#[inline(always)]
pub(crate) fn q3_scales(b: &[u8; 12]) -> [i8; 16] {
    std::array::from_fn(|j| {
        let low = if j < 8 { b[j] & 15 } else { b[j - 8] >> 4 };
        let high = (b[8 + j % 4] >> (2 * (j / 4))) & 3;
        (low | high << 4) as i8 - 32
    })
}

/// The 6-bit scales of the 8 runs of an `IQ4_XS` block, minus 32.
#[inline(always)]
pub(crate) fn iq4_scales(b: &[u8]) -> [i8; 8] {
    let high = u16::from_le_bytes(*part(b, 2));
    std::array::from_fn(|r| {
        let low = (b[4 + r / 2] >> (4 * (r % 2))) & 15;
        (low | (((high >> (2 * r)) & 3) as u8) << 4) as i8 - 32
    })
}

/// Unpacks whole blocks, their codes with `codes`: the function above or a faster one.
#[inline(always)]
pub(crate) fn unpack(
    dtype: DType,
    bytes: &[u8],
    out: &mut Blocks,
    codes: impl Fn(DType, &[u8], usize, &mut [u8; 32]),
) {
    let (group, size) = dtype.block();
    let runs = group / 32;
    let out_codes = out.codes.as_chunks_mut::<32>().0;
    for (g, b) in bytes.chunks_exact(size).enumerate() {
        for run in 0..runs {
            codes(dtype, b, run, &mut out_codes[g * runs + run]);
        }
        match dtype {
            DType::Q6K => {
                out.d[g] = widen(*part(b, 208));
                let scales: &[u8; 16] = part(b, 192);
                out.scale[g * 16..][..16].copy_from_slice(&scales.map(|s| s as i8 as i32));
            }
            DType::Q4K | DType::Q5K => {
                out.d[g] = widen(*part(b, 0));
                out.o[g] = -widen(*part(b, 2));
                let (s, m) = scales_mins(part(b, 4));
                out.scale[g * 8..][..8].copy_from_slice(&s.map(i32::from));
                out.min[g * 8..][..8].copy_from_slice(&m.map(i32::from));
            }
            DType::Q2K => {
                out.d[g] = widen(*part(b, 80));
                out.o[g] = -widen(*part(b, 82));
                let s: &[u8; 16] = part(b, 0);
                out.scale[g * 16..][..16].copy_from_slice(&s.map(|s| (s & 15) as i32));
                out.min[g * 16..][..16].copy_from_slice(&s.map(|s| (s >> 4) as i32));
            }
            DType::Q3K => {
                out.d[g] = widen(*part(b, 108));
                let s = q3_scales(part(b, 96));
                out.scale[g * 16..][..16].copy_from_slice(&s.map(i32::from));
            }
            DType::IQ4_XS => {
                out.d[g] = widen(*part(b, 0));
                out.scale[g * 8..][..8].copy_from_slice(&iq4_scales(b).map(i32::from));
            }
            DType::TQ1_0 | DType::TQ2_0 => {
                out.d[g] = widen(*part(b, if dtype == DType::TQ1_0 { 52 } else { 64 }));
                out.scale[g * 8..][..8].fill(1);
            }
            _ if dtype.is_grid() => {
                let (d, scales) = iq::header(dtype, b);
                out.d[g] = d;
                let sub = format(dtype).sub;
                let scales = scales.iter().step_by(sub / 16);
                for (out, s) in out.scale[g * (256 / sub)..].iter_mut().zip(scales) {
                    *out = *s as i32;
                }
            }
            DType::MXFP4 => {
                out.d[g] = e8m0_half(b[0]);
                out.scale[g] = 1;
            }
            _ => {
                out.d[g] = widen(*part(b, 0));
                out.scale[g] = 1;
                if matches!(dtype, DType::Q4_1 | DType::Q5_1) {
                    (out.o[g], out.min[g]) = (widen(*part(b, 2)), 1);
                }
            }
        }
    }
}

/// Values of whole blocks.
pub(crate) fn dequantize(dtype: DType, bytes: &[u8], out: &mut [f32]) {
    let f = format(dtype);
    let mut blocks = Blocks::new(f, f.group);
    let size = dtype.block().1;
    for (b, out) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(f.group)) {
        unpack(dtype, b, &mut blocks, codes);
        for (i, out) in out.iter_mut().enumerate() {
            let scale = blocks.d[0] * blocks.scale[i / f.sub] as f32;
            let min = blocks.o[0] * blocks.min[i / f.sub] as f32;
            *out = scale * (blocks.codes[i] as i32 - f.zero) as f32 + min;
        }
    }
}

/// Encodes whole blocks, with the same bytes as ggml. `importance` has a weight for each element of
/// a row; [`DType::needs_importance`] says which formats need it. `Q8_0`, `MXFP4`, `TQ1_0` and
/// `TQ2_0` have nothing to choose, so they ignore it.
pub(crate) fn quantize(dtype: DType, x: &[f32], importance: Option<&[f32]>) -> Vec<u8> {
    use crate::rayon::prelude::*;
    let (group, size) = dtype.block();
    if dtype.is_grid() {
        assert!(
            importance.is_some() || !dtype.needs_importance(),
            "{dtype:?} needs an importance matrix: quantize with `Tensor::quantize`"
        );
        assert!(
            x.iter().all(|v| v.is_finite()),
            "{dtype:?} cannot store NaN or infinity"
        );
    }
    // In formats with blocks of 32 the mean square is that of the whole row.
    let squares: Vec<f32> = match (importance, dtype) {
        (Some(q), DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1) => {
            x.par_chunks(q.len()).map(mean_square).collect()
        }
        _ => Vec::new(),
    };
    let mut out = vec![0u8; dtype.bytes(x.len())];
    // Blocks with a search take long enough to be tasks of their own.
    let least = if importance.is_some() || dtype.is_grid() {
        1
    } else {
        64
    };
    let blocks = out.par_chunks_mut(size).zip(x.par_chunks(group));
    blocks
        .enumerate()
        .with_min_len(least)
        .for_each(|(i, (out, x))| {
            let q = importance.map(|q| &q[i * group % q.len()..][..group]);
            // The weights of the elements of a block of 32.
            let weights = || {
                let q = q?;
                let mean = squares[i * group / importance?.len()];
                Some(weigh::<32>(x, q, mean))
            };
            match dtype {
                _ if dtype.is_grid() => iq::quantize(dtype, x, q, out),
                DType::Q8_0 => q8_0(x, out),
                DType::Q4_0 => symmetric(x, 8, weights(), out),
                DType::Q5_0 => symmetric(x, 16, weights(), out),
                DType::Q4_1 => with_minimum(x, 15, weights(), out),
                DType::Q5_1 => with_minimum(x, 31, weights(), out),
                DType::Q4K | DType::Q5K => k_4_5(x, dtype == DType::Q5K, q, out),
                DType::Q6K => k_6(x, q, out),
                DType::Q2K => k_2(x, q, out),
                DType::Q3K => k_3(x, q, out),
                DType::IQ4_NL | DType::IQ4_XS => iq4(x, q, out),
                DType::MXFP4 => mxfp4(x, out),
                DType::TQ1_0 | DType::TQ2_0 => ternary(x, dtype == DType::TQ1_0, out),
                _ => unreachable!("{dtype:?} is not quantized"),
            }
        });
    out
}

fn mean_square(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32
}

/// How much the error of each element counts: its importance times a mean of its size and that of
/// the elements around it, whose mean square is `mean`.
fn weigh<const N: usize>(x: &[f32], importance: &[f32], mean: f32) -> [f32; N] {
    std::array::from_fn(|i| importance[i] * (mean + x[i] * x[i]).sqrt())
}

fn put_half(out: &mut [u8], at: usize, v: f32) {
    out[at..at + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
}

fn inverse(d: f32) -> f32 {
    if d != 0.0 { 1.0 / d } else { 0.0 }
}

fn round(x: f32) -> i32 {
    x.round_ties_even() as i32
}

fn q8_0(x: &[f32], out: &mut [u8]) {
    let d = x.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
    let id = inverse(d);
    put_half(out, 0, d);
    for (o, x) in out[2..].iter_mut().zip(x) {
        *o = (x * id).round() as i8 as u8;
    }
}

/// Writes 32 codes of 4 or 5 bits: fifth bits first, if there are any, then the nibbles.
fn put_codes(codes: &[u8; 32], five: bool, out: &mut [u8]) {
    let mut at = 0;
    if five {
        for (o, codes) in out.iter_mut().zip(codes.chunks(8)) {
            *o = codes.iter().rev().fold(0, |bits, c| bits << 1 | c >> 4);
        }
        at = 4;
    }
    for i in 0..16 {
        out[at + i] = (codes[i] & 15) | (codes[i + 16] & 15) << 4;
    }
}

/// Writes 2-bit codes: four per byte, element `l` of every 128 with elements `l + 32`, `l + 64`
/// and `l + 96` above it.
fn put_pairs(codes: &[u8], out: &mut [u8]) {
    let (out, codes) = (out.as_chunks_mut::<32>().0, codes.as_chunks::<128>().0);
    for (out, codes) in out.iter_mut().zip(codes) {
        for (l, o) in out.iter_mut().enumerate() {
            *o = (0..4).fold(0, |q, n| q | codes[l + 32 * n] << (2 * n));
        }
    }
}

/// Q4_0 and Q5_0: codes around `zero`, where the value of largest magnitude is code 0.
fn symmetric(x: &[f32], zero: u8, weights: Option<[f32; 32]>, out: &mut [u8]) {
    if let Some(w) = weights {
        let (d, codes) = fit_scale::<32>(x, zero as i32, |i| w[i]);
        put_half(out, 0, d);
        return put_codes(&codes, zero == 16, &mut out[2..]);
    }
    let mut max = 0.0f32;
    for &v in x {
        if v.abs() > max.abs() {
            max = v;
        }
    }
    let d = max / -(zero as f32);
    let id = inverse(d);
    put_half(out, 0, d);
    let codes = std::array::from_fn(|i| {
        let code = (x[i] * id + (zero as f32 + 0.5)) as i32;
        code.min(2 * zero as i32 - 1) as u8
    });
    put_codes(&codes, zero == 16, &mut out[2..]);
}

/// Q4_1 and Q5_1: codes from the minimum to the maximum.
fn with_minimum(x: &[f32], top: u8, weights: Option<[f32; 32]>, out: &mut [u8]) {
    if let Some(w) = weights {
        let (d, min, codes) = fit_scale_min(x, &w, top as i32, SEARCH);
        put_half(out, 0, d);
        put_half(out, 2, -min);
        return put_codes(&codes, top == 31, &mut out[4..]);
    }
    let min = x.iter().copied().fold(f32::MAX, f32::min);
    let max = x.iter().copied().fold(f32::MIN, f32::max);
    let d = (max - min) / top as f32;
    let id = inverse(d);
    put_half(out, 0, d);
    put_half(out, 2, min);
    let codes = std::array::from_fn(|i| (((x[i] - min) * id + 0.5) as i32).min(top as i32) as u8);
    put_codes(&codes, top == 31, &mut out[4..]);
}

/// The scales that [`fit_scale_min`] tries: those that spread the values over `top + first`,
/// `top + first + delta`... codes. `mad` weighs absolute errors instead of squares.
#[derive(Clone, Copy)]
struct Search {
    first: f32,
    delta: f32,
    steps: i32,
    mad: bool,
}

/// What ggml tries when it has an importance matrix, whatever the format.
const SEARCH: Search = Search {
    first: -0.9,
    delta: 0.05,
    steps: 36,
    mad: false,
};

/// Scale, negated minimum and codes for up to 32 values `x` with weights `w` and codes up to
/// `top`, by weighted least squares over the candidate scales of `search`. ggml's
/// `make_qkx2_quants` and `make_qkx3_quants`.
fn fit_scale_min(x: &[f32], w: &[f32], top: i32, search: Search) -> (f32, f32, [u8; 32]) {
    let Search {
        first,
        delta,
        steps,
        mad,
    } = search;
    let n = x.len();
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        return (0.0, -min, [0; 32]);
    }
    let error = |codes: &[u8; 32], scale: f32, min: f32| {
        let mut sum = 0.0f32;
        for i in 0..n {
            let diff = scale * codes[i] as f32 + min - x[i];
            sum += w[i] * if mad { diff.abs() } else { diff * diff };
        }
        sum
    };
    let encode = |iscale: f32, min: f32| -> [u8; 32] {
        std::array::from_fn(|i| {
            if i < n {
                round(iscale * (x[i] - min)).clamp(0, top) as u8
            } else {
                0
            }
        })
    };
    let iscale = top as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_codes = encode(iscale, min);
    let mut best = error(&best_codes, scale, min);
    for step in 0..=steps {
        // As in ggml, each candidate starts from the best minimum so far.
        let iscale = (first + delta * step as f32 + top as f32) / (max - min);
        let codes = encode(iscale, min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let l = codes[i] as f32;
            sum_l += w[i] * l;
            sum_l2 += w[i] * l * l;
            sum_xl += w[i] * l * x[i];
        }
        let det = sum_w * sum_l2 - sum_l * sum_l;
        if det > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let e = error(&codes, this_scale, this_min);
            if e < best {
                (best, scale, min, best_codes) = (e, this_scale, this_min, codes);
            }
        }
    }
    (scale, -min, best_codes)
}

/// A scale for the values `x`, none negative, with weights `w`, and their codes up to `top`, refined
/// by moving one code at a time. ggml's `make_qp_quants`.
fn fit_positive<const N: usize>(x: &[f32; N], w: &[f32; N], top: i32) -> (f32, [u8; N]) {
    // ggml's macro, which takes the second value when they are equal.
    let max = x.iter().fold(0.0f32, |m, &v| if m > v { m } else { v });
    if max < TINY {
        return (0.0, [0; N]);
    }
    let error = |iscale: f32| {
        let scale = 1.0 / iscale;
        let mut sum = 0.0f32;
        for i in 0..N {
            let diff = x[i] - scale * round(iscale * x[i]).min(top) as f32;
            sum += w[i] * diff * diff;
        }
        sum
    };
    let mut iscale = top as f32 / max;
    let mut best = error(iscale);
    for step in (-4..=4).filter(|&s| s != 0) {
        let this = (0.1 * step as f32 + top as f32) / max;
        let e = error(this);
        if e < best {
            (best, iscale) = (e, this);
        }
    }
    let mut l = [0u8; N];
    let (mut sum_lx, mut sum_l2) = (0.0f32, 0.0f32);
    for i in 0..N {
        l[i] = round(iscale * x[i]).min(top) as u8;
        sum_lx += w[i] * x[i] * l[i] as f32;
        sum_l2 += w[i] * l[i] as f32 * l[i] as f32;
    }
    for _ in 0..5 {
        let mut changed = false;
        for i in 0..N {
            let mut slx = sum_lx - w[i] * x[i] * l[i] as f32;
            let mut sl2 = sum_l2 - w[i] * l[i] as f32 * l[i] as f32;
            if slx > 0.0 && sl2 > 0.0 {
                let new = round(x[i] * sl2 / slx).min(top);
                if new != l[i] as i32 {
                    slx += w[i] * x[i] * new as f32;
                    sl2 += w[i] * new as f32 * new as f32;
                    if slx * slx * sum_l2 > sum_lx * sum_lx * sl2 {
                        (l[i], sum_lx, sum_l2) = (new as u8, slx, sl2);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    (if sum_l2 > 0.0 { sum_lx / sum_l2 } else { 0.0 }, l)
}

/// Scales and minimums of the `RUNS` runs of a K block as ggml chooses them with an importance
/// matrix: their factors, their codes up to `most` and the codes of the elements.
#[allow(clippy::type_complexity)]
fn fit_runs<const RUNS: usize, const N: usize>(
    x: &[f32],
    importance: &[f32],
    mean: f32,
    top: i32,
    most: i32,
) -> ([f32; 2], [[u8; RUNS]; 2], [[u8; 32]; RUNS]) {
    let (mut scales, mut mins, mut sums) = ([0.0f32; RUNS], [0.0f32; RUNS], [0.0f32; RUNS]);
    let mut codes = [[0u8; 32]; RUNS];
    for j in 0..RUNS {
        let at = j * N..(j + 1) * N;
        let w: [f32; N] = weigh(&x[at.clone()], &importance[at.clone()], mean);
        sums[j] = w.iter().sum();
        (scales[j], mins[j], codes[j]) = fit_scale_min(&x[at], &w, top, SEARCH);
    }
    let (d, s) = fit_positive(&scales, &sums, most);
    let (dmin, m) = fit_positive(&mins, &sums, most);
    ([d, dmin], [s, m], codes)
}

fn k_4_5(x: &[f32], five: bool, importance: Option<&[f32]>, out: &mut [u8]) {
    let (top, first, steps) = if five { (31, -0.5, 15) } else { (15, -1.0, 20) };
    if let Some(q) = importance {
        let ([d, dmin], [s, m], codes) = fit_runs::<8, 32>(x, q, 2.0 * mean_square(x), top, 63);
        return put_k_4_5(x, five, [d, dmin], [s, m], &codes, out);
    }
    let search = Search {
        first,
        delta: 0.1,
        steps,
        mad: false,
    };
    let fits: [(f32, f32, [u8; 32]); 8] = std::array::from_fn(|j| {
        let x = &x[j * 32..][..32];
        let sum_x2: f32 = x.iter().map(|v| v * v).sum();
        let average = (sum_x2 / 32.0).sqrt();
        let w: [f32; 32] = std::array::from_fn(|i| average + x[i].abs());
        fit_scale_min(x, &w, top, search)
    });
    // ggml's comparisons, which keep +0 over -0.
    let max_scale = fits
        .iter()
        .fold(0.0f32, |m, f| if f.0 > m { f.0 } else { m });
    let max_min = fits
        .iter()
        .fold(0.0f32, |m, f| if f.1 > m { f.1 } else { m });
    let inv = |max: f32| if max > 0.0 { 63.0 / max } else { 0.0 };
    let (inv_scale, inv_min) = (inv(max_scale), inv(max_min));
    let s = fits.map(|f| (round(inv_scale * f.0) as u8).min(63));
    let m = fits.map(|f| (round(inv_min * f.1) as u8).min(63));
    let factors = [max_scale / 63.0, max_min / 63.0];
    put_k_4_5(x, five, factors, [s, m], &fits.map(|f| f.2), out)
}

/// Writes a block of Q4_K or Q5_K from its factors and the 6-bit scales and minimums of its runs,
/// and chooses its codes again for them. `fitted` are the codes before rounding the scales.
fn put_k_4_5(
    x: &[f32],
    five: bool,
    factors: [f32; 2],
    [s, m]: [[u8; 8]; 2],
    fitted: &[[u8; 32]; 8],
    out: &mut [u8],
) {
    let top = if five { 31 } else { 15 };
    put_half(out, 0, factors[0]);
    put_half(out, 2, factors[1]);
    let (d, dmin) = (widen(*part(out, 0)), widen(*part(out, 2)));
    for (j, (s, m)) in s.into_iter().zip(m).enumerate() {
        let q = &mut out[4..16];
        if j < 4 {
            (q[j], q[j + 4]) = (s, m);
        } else {
            q[j + 4] = (s & 15) | (m & 15) << 4;
            q[j - 4] |= (s >> 4) << 6;
            q[j] |= (m >> 4) << 6;
        }
    }
    let (scales, mins) = scales_mins(part(out, 4));
    for j in 0..8 {
        let (scale, min) = (d * scales[j] as f32, dmin * mins[j] as f32);
        for i in 0..32 {
            // Where the scale rounds to 0, ggml keeps the codes of the fit.
            let code = if scale != 0.0 {
                round((x[j * 32 + i] + min) / scale).clamp(0, top) as u8
            } else {
                fitted[j][i]
            };
            let low = if five { 48 } else { 16 } + j / 2 * 32 + i;
            out[low] |= (code & 15) << (j % 2 * 4);
            if five {
                out[16 + i] |= (code >> 4) << j;
            }
        }
    }
}

/// The 2-bit codes of Q2_K: a scale and a minimum per 16 values, both with 4 bits.
fn k_2(x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let mut codes = [0u8; 256];
    if let Some(q) = importance {
        let ([d, dmin], [s, m], fitted) = fit_runs::<16, 16>(x, q, mean_square(x), 3, 15);
        for j in 0..16 {
            out[j] = s[j] | m[j] << 4;
            codes[j * 16..][..16].copy_from_slice(&fitted[j][..16]);
        }
        put_half(out, 80, d);
        put_half(out, 82, dmin);
        return put_k_2(x, codes, out);
    }
    let search = Search {
        first: -0.5,
        delta: 0.1,
        steps: 15,
        mad: true,
    };
    let mut fits = [(0.0f32, 0.0f32); 16];
    for (j, fit) in fits.iter_mut().enumerate() {
        let x = &x[j * 16..][..16];
        let w: [f32; 16] = std::array::from_fn(|i| x[i].abs());
        let (scale, min, c) = fit_scale_min(x, &w, 3, search);
        *fit = (scale, min);
        codes[j * 16..][..16].copy_from_slice(&c[..16]);
    }
    let largest = |f: fn(&(f32, f32)) -> f32| {
        fits.iter()
            .fold(0.0f32, |m, v| if f(v) > m { f(v) } else { m })
    };
    let (max_scale, max_min) = (largest(|f| f.0), largest(|f| f.1));
    if max_scale > 0.0 {
        let iscale = 15.0 / max_scale;
        for (o, f) in out.iter_mut().zip(&fits) {
            *o = round(iscale * f.0) as u8;
        }
        put_half(out, 80, max_scale / 15.0);
    }
    if max_min > 0.0 {
        let iscale = 15.0 / max_min;
        for (o, f) in out.iter_mut().zip(&fits) {
            *o |= (round(iscale * f.1) << 4) as u8;
        }
        put_half(out, 82, max_min / 15.0);
    }
    put_k_2(x, codes, out)
}

/// Chooses the codes of a Q2_K block for the scales already in it and writes them. Where a scale is
/// 0 those of the fit, `codes`, stay.
fn put_k_2(x: &[f32], mut codes: [u8; 256], out: &mut [u8]) {
    let (d, dmin) = (widen(*part(out, 80)), widen(*part(out, 82)));
    for j in 0..16 {
        let scale = d * (out[j] & 15) as f32;
        if scale == 0.0 {
            continue;
        }
        let min = dmin * (out[j] >> 4) as f32;
        for i in 0..16 {
            codes[j * 16 + i] = round((x[j * 16 + i] + min) / scale).clamp(0, 3) as u8;
        }
    }
    put_pairs(&codes, &mut out[16..80]);
}

/// Scale and codes -4..=3 for 16 values, refined by moving one code at a time. ggml's
/// `make_q3_quants` with `do_rmse`.
fn fit_q3(x: &[f32]) -> (f32, [i8; 16]) {
    let (mut max, mut amax) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            (amax, max) = (v.abs(), v);
        }
    }
    if amax < TINY {
        // ggml leaves these codes at 0, not at the zero point.
        return (0.0, [-4; 16]);
    }
    let iscale = -4.0 / max;
    let mut l = [0i8; 16];
    let (mut sum_lx, mut sum_l2) = (0.0f32, 0.0f32);
    for i in 0..16 {
        l[i] = round(iscale * x[i]).clamp(-4, 3) as i8;
        let w = x[i] * x[i];
        sum_lx += w * x[i] * l[i] as f32;
        sum_l2 += w * l[i] as f32 * l[i] as f32;
    }
    for _ in 0..5 {
        let mut changed = false;
        for i in 0..16 {
            let w = x[i] * x[i];
            let mut slx = sum_lx - w * x[i] * l[i] as f32;
            if slx > 0.0 {
                let mut sl2 = sum_l2 - w * l[i] as f32 * l[i] as f32;
                let new = round(x[i] * sl2 / slx).clamp(-4, 3);
                if new != l[i] as i32 {
                    slx += w * x[i] * new as f32;
                    sl2 += w * new as f32 * new as f32;
                    if sl2 > 0.0 && slx * slx * sum_l2 > sum_lx * sum_lx * sl2 {
                        (l[i], sum_lx, sum_l2) = (new as i8, slx, sl2);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    (if sum_l2 > 0.0 { sum_lx / sum_l2 } else { 0.0 }, l)
}

/// The 3-bit codes of Q3_K: a signed 6-bit scale per 16 values.
fn k_3(x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let mut codes = [0u8; 256];
    let mut scales = [0.0f32; 16];
    let put_scale = |out: &mut [u8], j: usize, l: u8| {
        let q = &mut out[96..108];
        if j < 8 {
            q[j] = l & 15;
        } else {
            q[j - 8] |= (l & 15) << 4;
        }
        q[8 + j % 4] |= (l >> 4) << (2 * (j / 4));
    };
    if let Some(q) = importance {
        let mean = 2.0 * mean_square(x);
        let mut sums = [0.0f32; 16];
        for j in 0..16 {
            let at = j * 16..(j + 1) * 16;
            let w: [f32; 16] = weigh(&x[at.clone()], &q[at.clone()], mean);
            sums[j] = w.iter().sum();
            let (scale, fitted) = fit_scale::<16>(&x[at.clone()], 4, |i| w[i]);
            scales[j] = scale;
            codes[at].copy_from_slice(&fitted);
        }
        let (d, l) = fit_scale::<16>(&scales, 32, |j| sums[j]);
        for (j, l) in l.into_iter().enumerate() {
            put_scale(out, j, l);
        }
        put_half(out, 108, d);
        return put_k_3(x, codes, out);
    }
    let (mut max_scale, mut amax) = (0.0f32, 0.0f32);
    for (j, scale) in scales.iter_mut().enumerate() {
        let (s, l) = fit_q3(&x[j * 16..][..16]);
        *scale = s;
        for (c, l) in codes[j * 16..][..16].iter_mut().zip(l) {
            *c = (l + 4) as u8;
        }
        if s.abs() > amax {
            (amax, max_scale) = (s.abs(), s);
        }
    }
    if max_scale != 0.0 {
        let iscale = -32.0 / max_scale;
        for (j, s) in scales.iter().enumerate() {
            // ggml keeps the nearest integer in an `int8_t` before clamping it.
            put_scale(
                out,
                j,
                ((round(iscale * s) as i8).clamp(-32, 31) + 32) as u8,
            );
        }
        put_half(out, 108, 1.0 / iscale);
    }
    put_k_3(x, codes, out)
}

/// As [`put_k_2`], for a Q3_K block.
fn put_k_3(x: &[f32], mut codes: [u8; 256], out: &mut [u8]) {
    let d = widen(*part(out, 108));
    for (j, s) in q3_scales(part(out, 96)).into_iter().enumerate() {
        let scale = d * s as f32;
        if scale == 0.0 {
            continue;
        }
        for i in 0..16 {
            codes[j * 16 + i] = (round(x[j * 16 + i] / scale).clamp(-4, 3) + 4) as u8;
        }
    }
    for (j, c) in codes.iter_mut().enumerate() {
        if *c > 3 {
            out[j % 32] |= 1 << (j / 32);
            *c -= 4;
        }
    }
    put_pairs(&codes, &mut out[32..96]);
}

/// Scale for `N` values and codes `-zero..zero`, with the weights that `weight` tells, and the codes
/// plus `zero`. ggml's `make_qx_quants`.
fn fit_scale<const N: usize>(
    x: &[f32],
    zero: i32,
    weight: impl Fn(usize) -> f32,
) -> (f32, [u8; N]) {
    let mut max = 0.0f32;
    for &v in x {
        if v.abs() > max.abs() {
            max = v;
        }
    }
    if max.abs() < TINY {
        return (0.0, [0; N]);
    }
    let encode = |iscale: f32| -> [u8; N] {
        std::array::from_fn(|i| (round(iscale * x[i]).clamp(-zero, zero - 1) + zero) as u8)
    };
    let sums = |codes: &[u8; N]| {
        let (mut sum_xl, mut sum_l2) = (0.0f32, 0.0f32);
        for (i, (&v, &c)) in x.iter().zip(codes).enumerate() {
            let l = (c as i32 - zero) as f32;
            let w = weight(i);
            sum_xl += w * v * l;
            sum_l2 += w * l * l;
        }
        (sum_xl, sum_l2)
    };
    let mut codes = encode(-zero as f32 / max);
    let (sum_xl, sum_l2) = sums(&codes);
    let mut scale = if sum_l2 != 0.0 { sum_xl / sum_l2 } else { 0.0 };
    let mut best = scale * sum_xl;
    for step in (-9..=9).filter(|&s| s != 0) {
        let these = encode(-(zero as f32 + 0.1 * step as f32) / max);
        let (sum_xl, sum_l2) = sums(&these);
        if sum_l2 > 0.0 && sum_xl * sum_xl > best * sum_l2 {
            scale = sum_xl / sum_l2;
            best = scale * sum_xl;
            codes = these;
        }
    }
    (scale, codes)
}
const TINY: f32 = 1e-15;

fn k_6(x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let fits: [(f32, [u8; 16]); 16] = std::array::from_fn(|j| {
        let run = &x[j * 16..][..16];
        match importance {
            // Without the size of the elements, unlike the other formats.
            Some(q) => fit_scale(run, 32, |i| q[j * 16 + i]),
            None => fit_scale(run, 32, |i| run[i] * run[i]),
        }
    });
    let mut max = 0.0f32;
    for &(s, _) in &fits {
        if s.abs() > max.abs() {
            max = s;
        }
    }
    if max.abs() < TINY {
        return;
    }
    let iscale = -128.0 / max;
    put_half(out, 208, 1.0 / iscale);
    let d = widen(*part(out, 208));
    for (j, (s, codes)) in fits.into_iter().enumerate() {
        let s = round(iscale * s).min(127) as i8;
        out[192 + j] = s as u8;
        let scale = d * s as f32;
        for i in 0..16 {
            // Where the scale rounds to 0, ggml keeps the codes of the fit.
            let code = if scale != 0.0 {
                (round(x[j * 16 + i] / scale).clamp(-32, 31) + 32) as u8
            } else {
                codes[i]
            };
            let at = j * 16 + i;
            let (half, run, l) = (at / 128, at / 32 % 4, at % 32);
            out[half * 64 + run % 2 * 32 + l] |= (code & 15) << (run / 2 * 4);
            out[128 + half * 32 + l] |= (code >> 4) << (2 * run);
        }
    }
}

/// The table of IQ4_NL and IQ4_XS, as ggml's `kvalues_iq4nl`.
const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// The entry of `IQ4_VALUES` nearest to `x`, by bisection as in ggml's `best_index_int8`.
fn nearest_iq4(x: f32) -> u8 {
    let v = |i: usize| IQ4_VALUES[i] as f32;
    if x <= v(0) {
        return 0;
    }
    if x >= v(15) {
        return 15;
    }
    let (mut low, mut high) = (0, 15);
    while high - low > 1 {
        let mid = (low + high) / 2;
        if x < v(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    (if x - v(high - 1) < v(high) - x {
        high - 1
    } else {
        high
    }) as u8
}

/// IQ4_NL (one run of 32) and IQ4_XS (8 runs and a 6-bit scale each): ggml's
/// `quantize_row_iq4_nl_impl` with 7 tries.
fn iq4(x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    const TRIES: i32 = 7;
    let runs = x.len() / 32;
    let mut codes = [0u8; 256];
    let mut scales = [0.0f32; 8];
    let (mut max_scale, mut amax_scale) = (0.0f32, 0.0f32);
    let mean = 2.0 * mean_square(x);
    for (r, scale) in scales[..runs].iter_mut().enumerate() {
        let x = &x[r * 32..][..32];
        let w: [f32; 32] = match importance {
            Some(q) => weigh(x, &q[r * 32..], mean),
            None => std::array::from_fn(|i| x[i] * x[i]),
        };
        let (mut max, mut amax) = (0.0f32, 0.0f32);
        for &v in x {
            if v.abs() > amax {
                (amax, max) = (v.abs(), v);
            }
        }
        if amax < TINY {
            continue;
        }
        let sums = |id: f32| {
            let (mut sum_qx, mut sum_q2) = (0.0f32, 0.0f32);
            for (&v, w) in x.iter().zip(w) {
                let q = IQ4_VALUES[nearest_iq4(id * v) as usize] as f32;
                sum_qx += w * q * v;
                sum_q2 += w * q * q;
            }
            (sum_qx, sum_q2)
        };
        let (sum_qx, sum_q2) = sums(1.0 / (-max / IQ4_VALUES[0] as f32));
        let mut d = if sum_q2 > 0.0 { sum_qx / sum_q2 } else { 0.0 };
        let mut best = d * sum_qx;
        for t in -TRIES..=TRIES {
            let (sum_qx, sum_q2) = sums((t + IQ4_VALUES[0] as i32) as f32 / max);
            if sum_q2 > 0.0 && sum_qx * sum_qx > best * sum_q2 {
                d = sum_qx / sum_q2;
                best = d * sum_qx;
            }
        }
        *scale = d;
        if d.abs() > amax_scale {
            (amax_scale, max_scale) = (d.abs(), d);
        }
    }
    let encode = |codes: &mut [u8], x: &[f32], id: f32| {
        for (c, v) in codes.iter_mut().zip(x) {
            *c = nearest_iq4(id * v);
        }
    };
    if runs > 1 {
        // The unrounded super-block scale, as in ggml.
        let d = -max_scale / 32.0;
        put_half(out, 0, d);
        let id = inverse(d);
        let mut high = 0u16;
        for (r, s) in scales.iter().enumerate() {
            let l = round(id * s).clamp(-32, 31);
            let dl = d * l as f32;
            encode(&mut codes[r * 32..][..32], &x[r * 32..][..32], inverse(dl));
            let l = (l + 32) as u8;
            out[4 + r / 2] |= (l & 15) << (4 * (r % 2));
            high |= ((l >> 4) as u16) << (2 * r);
        }
        out[2..4].copy_from_slice(&high.to_le_bytes());
    } else {
        put_half(out, 0, scales[0]);
        encode(&mut codes[..32], x, inverse(scales[0]));
    }
    let q = &mut out[if runs > 1 { 8 } else { 2 }..];
    for r in 0..runs {
        for j in 0..16 {
            q[16 * r + j] = codes[32 * r + j] | codes[32 * r + 16 + j] << 4;
        }
    }
}

/// MXFP4: the power of two that puts the largest magnitude in the top of the E2M1 range, and the
/// nearest of its 16 values for every element. ggml's `quantize_row_mxfp4_ref`.
fn mxfp4(x: &[f32], out: &mut [u8]) {
    const VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let amax = x
        .iter()
        .fold(0.0f32, |m, v| if m < v.abs() { v.abs() } else { m });
    // `log2f` of the C library, as ggml uses; through `i32` as x86 converts out-of-range values.
    let e = if amax > 0.0 {
        (amax.log2().floor() - 2.0 + 127.0) as i32 as u8
    } else {
        0
    };
    let d = e8m0_half(e);
    out[0] = e;
    let nearest = |v: f32| {
        let mut best = (0, (VALUES[0] as f32 * d - v).abs());
        for (i, &q) in VALUES.iter().enumerate().skip(1) {
            let err = (q as f32 * d - v).abs();
            if err < best.1 {
                best = (i as u8, err);
            }
        }
        best.0
    };
    for j in 0..16 {
        out[1 + j] = nearest(x[j]) | nearest(x[16 + j]) << 4;
    }
}

/// TQ1_0 and TQ2_0: codes -1, 0 and 1 times the largest magnitude.
fn ternary(x: &[f32], tq1: bool, out: &mut [u8]) {
    let amax = x
        .iter()
        .fold(0.0f32, |m, v| if m > v.abs() { m } else { v.abs() });
    let id = inverse(amax);
    put_half(out, if tq1 { 52 } else { 64 }, amax);
    // ggml's `lroundf`: halves away from zero.
    let code = |v: f32| ((v * id).round() as i32 + 1) as u8;
    if !tq1 {
        let codes: [u8; 256] = std::array::from_fn(|i| code(x[i]));
        return put_pairs(&codes, &mut out[..64]);
    }
    // Five trits per byte, the first one most significant, as a fraction of 243 rounded up.
    let pack = |trits: &mut dyn Iterator<Item = u8>| {
        let q = trits.fold(0u8, |q, t| q * 3 + t);
        (q as u16 * 256).div_ceil(243) as u8
    };
    for m in 0..32 {
        out[m] = pack(&mut (0..5).map(|n| code(x[m + 32 * n])));
    }
    for m in 0..16 {
        out[32 + m] = pack(&mut (0..5).map(|n| code(x[160 + m + 16 * n])));
    }
    for j in 0..4 {
        let last = (0..4).map(|n| code(x[240 + j + 4 * n])).chain([0]);
        out[48 + j] = pack(&mut last.into_iter());
    }
}
