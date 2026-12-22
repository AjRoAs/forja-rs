//! The block formats of GGUF: unpacking and the reference quantizers of ggml (`ggml-quants.c`, MIT).
//!
//! Every format is the same formula with different sizes. A block of `group` elements has a scale
//! `d` and an offset `o`, and each run of `sub` codes a small integer scale `s`, and each run of 32
//! an integer minimum `m`:
//!
//! `value = d * s * (code - zero) + o * m`

use crate::DType;
use half::f16;

/// Sizes of a format, in elements.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Format {
    /// Elements per block; also how many activations share a scale in an integer product.
    pub group: usize,
    /// Elements per integer scale.
    pub sub: usize,
    pub zero: i32,
}

pub(crate) fn format(dtype: DType) -> Format {
    let (group, sub, zero) = match dtype {
        DType::Q8_0 => (32, 32, 128),
        DType::Q4_0 => (32, 32, 8),
        DType::Q5_0 => (32, 32, 16),
        DType::Q4_1 | DType::Q5_1 => (32, 32, 0),
        DType::Q4K | DType::Q5K => (256, 32, 0),
        DType::Q6K => (256, 16, 32),
        _ => unreachable!("{dtype:?} is not quantized"),
    };
    Format { group, sub, zero }
}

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
            min: vec![0; len / 32],
            d: vec![0.0; len / f.group],
            o: vec![0.0; len / f.group],
        }
    }
}

#[inline(always)]
fn half_at(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[i], b[i + 1]])).to_f32_const()
}

/// 32 codes from 16 bytes: low nibbles first, then the high ones.
#[inline(always)]
fn nibbles(b: &[u8], out: &mut [u8]) {
    let (b, out) = (&b[..16], &mut out[..32]);
    let (lo, hi) = out.split_at_mut(16);
    for i in 0..16 {
        lo[i] = b[i] & 15;
        hi[i] = b[i] >> 4;
    }
}

/// Adds bit `i` of the 4 bytes at `b` to code `i` as its fifth bit.
#[inline(always)]
fn fifth_bits(b: &[u8], out: &mut [u8]) {
    for (out, &bits) in out.as_chunks_mut::<8>().0.iter_mut().zip(b) {
        // One bit per byte, moved to bit 4.
        let spread = (bits as u64 * 0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
        let ones = ((spread + 0x7f7f_7f7f_7f7f_7f7f) >> 7) & 0x0101_0101_0101_0101;
        *out = (u64::from_le_bytes(*out) | ones << 4).to_le_bytes();
    }
}

/// The 6-bit scale and minimum of sub-block `j` of a K format.
#[inline(always)]
fn scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Unpacks whole blocks. Inlined, so that callers compiled for wide registers vectorize it.
#[inline(always)]
pub(crate) fn unpack(dtype: DType, bytes: &[u8], out: &mut Blocks) {
    let (group, size) = dtype.block();
    for (g, b) in bytes.chunks_exact(size).enumerate() {
        let b = &b[..size];
        let codes = &mut out.codes[g * group..][..group];
        if group == 32 {
            out.scale[g] = 1;
            out.d[g] = half_at(b, 0);
            match dtype {
                DType::Q8_0 => {
                    let b = &b[2..34];
                    codes.iter_mut().zip(b).for_each(|(c, &b)| *c = b ^ 0x80);
                }
                DType::Q4_0 => nibbles(&b[2..], codes),
                DType::Q5_0 => {
                    nibbles(&b[6..], codes);
                    fifth_bits(&b[2..6], codes);
                }
                _ => {
                    out.o[g] = half_at(b, 2);
                    out.min[g] = 1;
                    if dtype == DType::Q4_1 {
                        nibbles(&b[4..], codes);
                    } else {
                        nibbles(&b[8..], codes);
                        fifth_bits(&b[4..8], codes);
                    }
                }
            }
            continue;
        }
        if dtype == DType::Q6K {
            for run in 0..8 {
                let (half, r) = (run / 4, run % 4);
                let low = &b[half * 64 + r % 2 * 32..][..32];
                let high = &b[128 + half * 32..][..32];
                let codes = &mut codes[run * 32..][..32];
                for i in 0..32 {
                    let nibble = (low[i] >> (r / 2 * 4)) & 15;
                    codes[i] = nibble | ((high[i] >> (2 * r)) & 3) << 4;
                }
            }
            for i in 0..16 {
                out.scale[g * 16 + i] = b[192 + i] as i8 as i32;
            }
            out.d[g] = half_at(b, 208);
            continue;
        }
        out.d[g] = half_at(b, 0);
        out.o[g] = -half_at(b, 2);
        let five = dtype == DType::Q5K;
        let low = &b[if five { 48 } else { 16 }..];
        for j in 0..8 {
            let (s, m) = scale_min(j, &b[4..16]);
            out.scale[g * 8 + j] = s as i32;
            out.min[g * 8 + j] = m as i32;
            let low = &low[j / 2 * 32..][..32];
            let codes = &mut codes[j * 32..][..32];
            for i in 0..32 {
                codes[i] = (low[i] >> (j % 2 * 4)) & 15;
            }
            if five {
                let high = &b[16..48];
                for i in 0..32 {
                    codes[i] |= ((high[i] >> j) & 1) << 4;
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
        unpack(dtype, b, &mut blocks);
        for (i, out) in out.iter_mut().enumerate() {
            let scale = blocks.d[0] * blocks.scale[i / f.sub] as f32;
            let min = blocks.o[0] * blocks.min[i / 32] as f32;
            *out = scale * (blocks.codes[i] as i32 - f.zero) as f32 + min;
        }
    }
}

/// Encodes whole blocks, with the same bytes as ggml without an importance matrix.
pub(crate) fn quantize(dtype: DType, x: &[f32]) -> Vec<u8> {
    use rayon::prelude::*;
    let (group, size) = dtype.block();
    let mut out = vec![0u8; dtype.bytes(x.len())];
    out.par_chunks_mut(size)
        .zip(x.par_chunks(group))
        .with_min_len(64)
        .for_each(|(out, x)| match dtype {
            DType::Q8_0 => q8_0(x, out),
            DType::Q4_0 => symmetric(x, 8, out),
            DType::Q5_0 => symmetric(x, 16, out),
            DType::Q4_1 => with_minimum(x, 15, out),
            DType::Q5_1 => with_minimum(x, 31, out),
            DType::Q4K | DType::Q5K => k_4_5(x, dtype == DType::Q5K, out),
            DType::Q6K => k_6(x, out),
            _ => unreachable!("{dtype:?} is not quantized"),
        });
    out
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

/// Q4_0 and Q5_0: codes around `zero`, where the value of largest magnitude is code 0.
fn symmetric(x: &[f32], zero: u8, out: &mut [u8]) {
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
fn with_minimum(x: &[f32], top: u8, out: &mut [u8]) {
    let min = x.iter().copied().fold(f32::MAX, f32::min);
    let max = x.iter().copied().fold(f32::MIN, f32::max);
    let d = (max - min) / top as f32;
    let id = inverse(d);
    put_half(out, 0, d);
    put_half(out, 2, min);
    let codes = std::array::from_fn(|i| (((x[i] - min) * id + 0.5) as i32).min(top as i32) as u8);
    put_codes(&codes, top == 31, &mut out[4..]);
}

/// Scale and negated minimum for 32 values and codes up to `top`, by weighted least squares over
/// several candidate scales. ggml's `make_qkx2_quants`.
fn fit_scale_min(x: &[f32], top: i32, first: f32, steps: i32) -> (f32, f32) {
    let sum_x2: f32 = x.iter().map(|v| v * v).sum();
    let average = (sum_x2 / 32.0).sqrt();
    let mut w = [0.0f32; 32];
    w.iter_mut()
        .zip(x)
        .for_each(|(w, v)| *w = average + v.abs());
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..32 {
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
        return (0.0, -min);
    }
    let error = |codes: &[i32; 32], scale: f32, min: f32| {
        let mut sum = 0.0f32;
        for i in 0..32 {
            let diff = scale * codes[i] as f32 + min - x[i];
            sum += w[i] * (diff * diff);
        }
        sum
    };
    let encode = |iscale: f32, min: f32| -> [i32; 32] {
        std::array::from_fn(|i| round(iscale * (x[i] - min)).clamp(0, top))
    };
    let iscale = top as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best = error(&encode(iscale, min), scale, min);
    for step in 0..=steps {
        // As in ggml, each candidate starts from the best minimum so far.
        let iscale = (first + 0.1 * step as f32 + top as f32) / (max - min);
        let codes = encode(iscale, min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..32 {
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
                (best, scale, min) = (e, this_scale, this_min);
            }
        }
    }
    (scale, -min)
}

fn k_4_5(x: &[f32], five: bool, out: &mut [u8]) {
    let (top, first, steps) = if five { (31, -0.5, 15) } else { (15, -1.0, 20) };
    let fits: [(f32, f32); 8] =
        std::array::from_fn(|j| fit_scale_min(&x[j * 32..][..32], top, first, steps));
    let max_scale = fits.iter().fold(0.0f32, |m, f| m.max(f.0));
    let max_min = fits.iter().fold(0.0f32, |m, f| m.max(f.1));
    let inv = |max: f32| if max > 0.0 { 63.0 / max } else { 0.0 };
    let (inv_scale, inv_min) = (inv(max_scale), inv(max_min));
    put_half(out, 0, max_scale / 63.0);
    put_half(out, 2, max_min / 63.0);
    let (d, dmin) = (half_at(out, 0), half_at(out, 2));
    for (j, (scale, min)) in fits.into_iter().enumerate() {
        let s = (round(inv_scale * scale) as u8).min(63);
        let m = (round(inv_min * min) as u8).min(63);
        let q = &mut out[4..16];
        if j < 4 {
            (q[j], q[j + 4]) = (s, m);
        } else {
            q[j + 4] = (s & 15) | (m & 15) << 4;
            q[j - 4] |= (s >> 4) << 6;
            q[j] |= (m >> 4) << 6;
        }
    }
    for j in 0..8 {
        let (s, m) = scale_min(j, &out[4..16]);
        let (scale, min) = (d * s as f32, dmin * m as f32);
        for i in 0..32 {
            // ggml keeps the codes of the fit when the scale rounds to 0; they do not matter then.
            let code = if scale != 0.0 {
                round((x[j * 32 + i] + min) / scale).clamp(0, top) as u8
            } else {
                0
            };
            let low = if five { 48 } else { 16 } + j / 2 * 32 + i;
            out[low] |= (code & 15) << (j % 2 * 4);
            if five {
                out[16 + i] |= (code >> 4) << j;
            }
        }
    }
}

/// Scale for 16 values and codes -32..=31, weighted by the squares of the values. ggml's
/// `make_qx_quants`.
fn fit_scale(x: &[f32]) -> f32 {
    let mut max = 0.0f32;
    for &v in x {
        if v.abs() > max.abs() {
            max = v;
        }
    }
    if max.abs() < TINY {
        return 0.0;
    }
    let sums = |iscale: f32| {
        let (mut sum_xl, mut sum_l2) = (0.0f32, 0.0f32);
        for &v in x {
            let l = round(iscale * v).clamp(-32, 31) as f32;
            let w = v * v;
            sum_xl += w * v * l;
            sum_l2 += w * l * l;
        }
        (sum_xl, sum_l2)
    };
    let (sum_xl, sum_l2) = sums(-32.0 / max);
    let mut scale = if sum_l2 != 0.0 { sum_xl / sum_l2 } else { 0.0 };
    let mut best = scale * sum_xl;
    for step in (-9..=9).filter(|&s| s != 0) {
        let (sum_xl, sum_l2) = sums(-(32.0 + 0.1 * step as f32) / max);
        if sum_l2 > 0.0 && sum_xl * sum_xl > best * sum_l2 {
            scale = sum_xl / sum_l2;
            best = scale * sum_xl;
        }
    }
    scale
}
const TINY: f32 = 1e-15;

fn k_6(x: &[f32], out: &mut [u8]) {
    let scales: [f32; 16] = std::array::from_fn(|j| fit_scale(&x[j * 16..][..16]));
    let mut max = 0.0f32;
    for s in scales {
        if s.abs() > max.abs() {
            max = s;
        }
    }
    if max.abs() < TINY {
        return;
    }
    let iscale = -128.0 / max;
    put_half(out, 208, 1.0 / iscale);
    let d = half_at(out, 208);
    for (j, s) in scales.into_iter().enumerate() {
        let s = round(iscale * s).min(127) as i8;
        out[192 + j] = s as u8;
        let scale = d * s as f32;
        for i in 0..16 {
            let code = if scale != 0.0 {
                round(x[j * 16 + i] / scale).clamp(-32, 31) + 32
            } else {
                0
            } as u8;
            let at = j * 16 + i;
            let (half, run, l) = (at / 128, at / 32 % 4, at % 32);
            out[half * 64 + run % 2 * 32 + l] |= (code & 15) << (run / 2 * 4);
            out[128 + half * 32 + l] |= (code >> 4) << (2 * run);
        }
    }
}
