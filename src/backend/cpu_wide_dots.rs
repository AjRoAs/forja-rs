//! Products of quantized weights with few rows of activations, for processors with AVX-512 and its
//! VNNI, VBMI and GFNI parts (Zen 4, Ice Lake and later).
//!
//! With one row of activations nothing is reused, so most of the time goes to unpacking. Here a
//! block of 256 unpacks as four registers of 64 codes. Two instructions do most of it:
//!
//! - `gf2p8affine` moves any bits of a byte anywhere, so it takes a field out in one step.
//! - `vpermi2b` and `vpmultishiftqb` read the points of a small grid from registers and spread them,
//!   without a load for each.
//!
//! The formats without a grid also run on processors that have neither (Cascade Lake, Cooper Lake), with `NEW` false: a
//! field then takes a shift and a mask.

// By number, as the instructions of each register go; iterators bring closures, which may be compiled
// apart and without the instruction set.
#![allow(clippy::needless_range_loop)]

use std::prelude::v1::*;
use super::Job;
use super::x86::{half_at, has_vnni, sum};
use crate::DType;
use crate::quant::{self, Blocks, grid_word, grids};
use std::arch::x86_64::*;

pub fn detected() -> bool {
    has_vnni()
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("gfni")
        && is_x86_feature_detected!("bmi2")
}

/// Whether [`rows`] takes `dtype` without the instructions of [`detected`].
pub fn older(dtype: DType) -> bool {
    let grid = dtype.is_grid() || dtype == DType::TQ1_0;
    !grid && has_vnni() && is_x86_feature_detected!("bmi2")
}

/// The matrix of `gf2p8affine` that moves `bits` bits from `from` to `to` and clears the others.
const fn field(from: usize, bits: usize, to: usize) -> u64 {
    let (mut m, mut i) = (0, 0);
    while i < bits {
        // The row of result bit `j` is byte `7 - j`.
        m |= 1 << (from + i) << (8 * (7 - (to + i)));
        i += 1;
    }
    m
}

/// Keeps 7 bits and sets the top one so that the byte has an even number of ones.
const EVEN: u64 = field(0, 7, 0) | 0x7f;

/// `quant::codes` for 64 elements, or their magnitudes, and the signs apart.
struct Codes {
    u: [__m512i; 4],
    /// The elements that are negative, in the grids with signs.
    signs: Option<[u64; 4]>,
}

/// The header of a block of 256: its scale and offset, and an integer scale and minimum for every 16
/// elements.
struct Header {
    d: f32,
    o: f32,
    scales: __m512i,
    mins: Option<__m512i>,
}

/// Bytes that `vpermb` turns into those of `values`, by their low bits.
const fn cycle<const N: usize>(values: [u8; N]) -> [u8; 64] {
    let (mut out, mut i) = ([0; 64], 0);
    while i < 64 {
        out[i] = values[i % N];
        i += 1;
    }
    out
}

/// Half of the bytes of the points of a grid: `HIGH` is 0 for the low ones and 1 for the others.
const fn plane<const P: usize>(place: (usize, usize), high: usize) -> [u8; P] {
    assert!(place.1 == P);
    let (mut out, mut i) = ([0; P], 0);
    while i < P {
        out[i] = (grids::LEVELS[place.0 + i] >> (8 * high)) as u8;
        i += 1;
    }
    out
}
static IQ2XXS: [[u8; 256]; 2] = [plane(grids::IQ2XXS, 0), plane(grids::IQ2XXS, 1)];
static IQ3XXS: [[u8; 256]; 2] = [plane(grids::IQ3XXS, 0), plane(grids::IQ3XXS, 1)];
static IQ3S: [[u8; 512]; 2] = [plane(grids::IQ3S, 0), plane(grids::IQ3S, 1)];

/// For each quarter of 64 results, the numbers for `vpermi2b` that fill words of `width` bytes with
/// a byte of the low plane and one of the high.
const fn spread(width: usize) -> [[u8; 64]; 4] {
    let (mut out, mut i) = ([[0; 64]; 4], 0);
    while i < 256 {
        let point = i / width;
        out[i / 64][i % 64] = (point + 64 * (i % width % 2)) as u8;
        i += 1;
    }
    out
}
static BY_8: [[u8; 64]; 4] = spread(8);
static BY_4: [[u8; 64]; 4] = spread(4);

#[inline(always)]
unsafe fn load(b: *const u8) -> __m512i {
    unsafe { _mm512_loadu_si512(b.cast()) }
}

/// The 32 bytes at `b`, twice.
#[inline(always)]
unsafe fn twice(b: *const u8) -> __m512i {
    unsafe { _mm512_broadcast_i64x4(_mm256_loadu_si256(b.cast())) }
}

/// `bits` bits of each byte, moved to bit `to` and without the others: from bit `low` in the first half of `v`, and from
/// `high` in the second.
#[inline(always)]
unsafe fn halves<const NEW: bool>(v: __m512i, [low, high]: [usize; 2], bits: usize, to: usize) -> __m512i {
    unsafe {
        let (l, h) = (field(low, bits, to) as i64, field(high, bits, to) as i64);
        let each = |l, h| _mm512_set_epi64(h, h, h, h, l, l, l, l);
        if NEW {
            return _mm512_gf2p8affine_epi64_epi8::<0>(v, each(l, h));
        }
        let v = _mm512_srlv_epi64(v, each(low as i64, high as i64));
        let v = _mm512_and_si512(v, _mm512_set1_epi8((1 << bits) - 1));
        _mm512_sllv_epi64(v, _mm512_set1_epi64(to as i64))
    }
}

/// The low nibbles of the 16 bytes at `b`, and then the high ones.
#[inline(always)]
unsafe fn nibbles_16<const NEW: bool>(b: *const u8) -> __m256i {
    unsafe {
        let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(b.cast()));
        if NEW {
            let (l, h) = (field(0, 4, 0) as i64, field(4, 4, 0) as i64);
            return _mm256_gf2p8affine_epi64_epi8::<0>(v, _mm256_set_epi64x(h, h, l, l));
        }
        _mm256_and_si256(_mm256_srlv_epi64(v, _mm256_set_epi64x(4, 4, 0, 0)), _mm256_set1_epi8(15))
    }
}

/// `table[i]` for each byte of `i`.
#[inline(always)]
unsafe fn look_up(table: *const u8, i: __m512i) -> __m512i {
    unsafe {
        let part = |p: usize| load(table.add(64 * p));
        let low = _mm512_permutex2var_epi8(part(0), i, part(1));
        let high = _mm512_permutex2var_epi8(part(2), i, part(3));
        _mm512_mask_blend_epi8(_mm512_movepi8_mask(i), low, high)
    }
}

/// 256 values from the two planes of their points: points of `width` elements, whose level takes
/// the bits that `shifts` says, and the value of each level.
#[inline(always)]
unsafe fn open(
    planes: [__m512i; 2],
    by: &[[u8; 64]; 4],
    shifts: [i8; 8],
    values: &[u8; 64],
) -> [__m512i; 4] {
    unsafe {
        let shifts = _mm512_set1_epi64(i64::from_le_bytes(shifts.map(|s| s as u8)));
        let values = load(values.as_ptr());
        let mut out = [_mm512_setzero_si512(); 4];
        for q in 0..4 {
            let words = _mm512_permutex2var_epi8(planes[0], load(by[q].as_ptr()), planes[1]);
            // Only the low bits of each byte count, both here and in the table.
            out[q] = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shifts, words), values);
        }
        out
    }
}

/// 64 elements of a grid whose points have 8, read one by one. The 8 numbers are below the count of
/// points: every caller masks them to 9, 10 or 11 bits.
#[inline(always)]
unsafe fn eight_points(dtype: DType, i: &[u16; 8]) -> __m512i {
    unsafe {
        // Volatile, or the compiler takes them out of the register that was stored, one by one.
        let at = |a: usize| std::ptr::read_volatile(&i[a]) as usize;
        let pair = |a: usize| {
            let low = _mm_loadl_epi64(grid_word(dtype, at(a)).cast());
            let high = grid_word(dtype, at(a + 1));
            _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(low), high.cast()))
        };
        let a = _mm256_inserti128_si256(_mm256_castsi128_si256(pair(0)), pair(2), 1);
        let b = _mm256_inserti128_si256(_mm256_castsi128_si256(pair(4)), pair(6), 1);
        join(a, b)
    }
}

/// In one cache line, or the loads would wait for a store in two parts.
#[repr(align(64))]
struct Numbers([u16; 32]);

/// The points of 64 elements. The low bytes of their numbers are at `low`; `high` has the rest,
/// `bits` bits for each, of which those of `keep` count. With whole numbers instead of
/// [`numbers`], one row takes 15 to 30 % less.
#[inline(always)]
unsafe fn scalar_points(dtype: DType, low: *const u8, high: u32, bits: u32, keep: usize) -> __m512i {
    unsafe {
        let point = |i: usize| {
            // Volatile, or the compiler joins them in a register to take them out again.
            let low = std::ptr::read_volatile(low.add(i)) as usize;
            // The runs of 4 numbers start at bits 0 and 16, or 8 with two bits for each.
            let start = i as u32 / 4 * if bits == 2 { 8 } else { 16 } + i as u32 % 4 * bits;
            let high = if start >= 8 { high >> (start - 8) } else { high << (8 - start) };
            grid_word(dtype, low | high as usize & keep << 8)
        };
        let pair = |a: usize| {
            let v = _mm_loadl_epi64(point(a).cast());
            _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(v), point(a + 1).cast()))
        };
        let a = _mm256_inserti128_si256(_mm256_castsi128_si256(pair(0)), pair(2), 1);
        let b = _mm256_inserti128_si256(_mm256_castsi128_si256(pair(4)), pair(6), 1);
        join(a, b)
    }
}

/// 32 numbers of points, in memory: a load for each is cheaper than taking them out of a register.
#[inline(always)]
unsafe fn numbers(v: __m512i) -> Numbers {
    let mut out = Numbers([0; 32]);
    // By halves: some processors store 32 bytes at a time, and pass them on to the loads sooner.
    unsafe {
        let to = out.0.as_mut_ptr();
        _mm256_store_si256(to.cast(), _mm512_castsi512_si256(v));
        _mm256_store_si256(to.add(16).cast(), _mm512_extracti64x4_epi64(v, 1));
    }
    out
}

#[inline(always)]
unsafe fn masks(v: __m256i) -> [u64; 4] {
    let mut out = [0u64; 4];
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
    out
}

/// The signs of four groups of 8 from each 32 bits: 7 bits of each, and an even number in all.
#[inline(always)]
unsafe fn even_signs(v: __m256i) -> [u64; 4] {
    unsafe {
        let shifts = _mm256_set1_epi64x(i64::from_le_bytes([0, 7, 14, 21, 32, 39, 46, 53]));
        let sevens = _mm256_multishift_epi64_epi8(shifts, v);
        masks(_mm256_gf2p8affine_epi64_epi8::<0>(
            sevens,
            _mm256_set1_epi64x(EVEN as i64),
        ))
    }
}

/// The codes of the block of 256 at `b`.
///
/// # Safety
/// Needs the instructions of [`detected`], or [`older`] if not `NEW`, and a whole block, as do the functions below.
#[inline(always)]
unsafe fn codes<const NEW: bool>(dtype: DType, b: *const u8) -> Codes {
    unsafe {
        let mut u = [_mm512_setzero_si512(); 4];
        let mut signs = None;
        let word = |at: usize| b.add(at).cast::<u32>().read_unaligned();
        let long = |at: usize| b.add(at).cast::<u64>().read_unaligned();
        // Bit `n` of 32 bytes, for run `n`, moved to bit `to`.
        let bit = |at: usize, q: usize, to: usize| halves::<NEW>(twice(b.add(at)), [2 * q, 2 * q + 1], 1, to);
        // Four 2-bit codes per byte, across 32 bytes for every 128 elements.
        let pairs = |at: usize, q: usize| {
            let r = q % 2 * 4;
            halves::<NEW>(twice(b.add(at + q / 2 * 32)), [r, r + 2], 2, 0)
        };
        let nibbles = |at: usize, q: usize| halves::<NEW>(twice(b.add(at + q * 32)), [0, 4], 4, 0);
        // Loops, and never closures given to iterators: compiled apart, those lose the instruction
        // set and call a function for each instruction.
        match dtype {
            DType::Q4K => {
                for q in 0..4 {
                    u[q] = nibbles(16, q);
                }
            }
            DType::Q5K => {
                for q in 0..4 {
                    u[q] = _mm512_or_si512(nibbles(48, q), bit(16, q, 4));
                }
            }
            DType::Q6K => {
                for q in 0..4 {
                    let (half, r) = (q / 2, q % 2 * 4);
                    let low = halves::<NEW>(load(b.add(half * 64)), [r, r], 4, 0);
                    let top = twice(b.add(128 + half * 32));
                    let top = halves::<NEW>(top, [r, r + 2], 2, 4);
                    u[q] = _mm512_or_si512(low, top);
                }
            }
            DType::Q2K | DType::TQ2_0 => {
                let at = if dtype == DType::Q2K { 16 } else { 0 };
                for q in 0..4 {
                    u[q] = pairs(at, q);
                }
            }
            DType::Q3K => {
                for q in 0..4 {
                    u[q] = _mm512_or_si512(pairs(32, q), bit(0, q, 2));
                }
            }
            DType::IQ4_XS => {
                let table = _mm512_broadcast_i32x4(_mm_loadu_si128(quant::IQ4.as_ptr().cast()));
                for q in 0..4 {
                    let at = b.add(8 + q * 32);
                    let v = join(nibbles_16::<NEW>(at), nibbles_16::<NEW>(at.add(16)));
                    u[q] = _mm512_shuffle_epi8(table, v);
                }
            }
            DType::TQ1_0 => {
                // Times 3 moves the next trit to the top of its byte.
                let times3 = |v| _mm256_add_epi8(_mm256_add_epi8(v, v), v);
                let middle = _mm_loadu_si128(b.add(32).cast());
                let last = _mm_set1_epi32(word(48) as i32);
                let mut runs = [_mm256_loadu_si256(b.cast()); 8];
                for i in 1..5 {
                    runs[i] = times3(runs[i - 1]);
                }
                // 16 bytes hold the trits of 80 elements: those times 1 and 3, 9 and 27, and 81.
                let both = _mm256_set_m128i(middle, middle);
                let three = times3(both);
                runs[5] = _mm256_blend_epi32(both, three, 0xf0);
                let nine = times3(three);
                let more = times3(nine);
                runs[6] = _mm256_blend_epi32(nine, more, 0xf0);
                // The last 4 bytes hold 4 trits each.
                let l1 = _mm256_castsi128_si256(last);
                let (l3, l9) = (times3(l1), times3(times3(l1)));
                let l27 = times3(l9);
                let low = _mm256_blend_epi32(l1, l3, 0b0010);
                let high = _mm256_blend_epi32(l9, l27, 0b1000);
                let ends = _mm256_blend_epi32(low, high, 0b1100);
                runs[7] = _mm256_permute2x128_si256(times3(more), ends, 0x20);
                for q in 0..4 {
                    let v = join(runs[2 * q], runs[2 * q + 1]);
                    // The top trit, `3 v / 256`: the byte passes a third, and two thirds, of 256.
                    let one = _mm512_set1_epi8(1);
                    let a = _mm512_cmpgt_epu8_mask(v, _mm512_set1_epi8(85));
                    let b = _mm512_cmpgt_epu8_mask(v, _mm512_set1_epi8(170u8 as i8));
                    let t = _mm512_maskz_mov_epi8(a, one);
                    u[q] = _mm512_mask_add_epi8(t, b, t, one);
                }
            }
            DType::IQ2_XXS => {
                // 8 times 4 points, 28 bits of signs and 4 of scale.
                let v = load(b.add(2));
                let i = _mm512_castsi256_si512(_mm512_cvtepi64_epi32(v));
                let planes = [
                    look_up(IQ2XXS[0].as_ptr(), i),
                    look_up(IQ2XXS[1].as_ptr(), i),
                ];
                const VALUES: [u8; 64] = cycle([8, 25, 43, 0]);
                u = open(planes, &BY_8, [0, 2, 4, 6, 8, 10, 12, 14], &VALUES);
                signs = Some(even_signs(_mm512_cvtepi64_epi32(_mm512_srli_epi64(v, 32))));
            }
            DType::IQ3_XXS => {
                let i = load(b.add(2));
                let planes = [
                    look_up(IQ3XXS[0].as_ptr(), i),
                    look_up(IQ3XXS[1].as_ptr(), i),
                ];
                const VALUES: [u8; 64] = cycle([4, 12, 20, 28, 36, 44, 52, 62]);
                u = open(planes, &BY_4, [0, 3, 6, 9, 32, 35, 38, 41], &VALUES);
                signs = Some(even_signs(_mm256_loadu_si256(b.add(66).cast())));
            }
            DType::IQ3_S => {
                let (i, ninth) = (load(b.add(2)), long(66));
                let mut planes = [_mm512_setzero_si512(); 2];
                for (plane, table) in planes.iter_mut().zip(&IQ3S) {
                    let t = table.as_ptr();
                    *plane = _mm512_mask_blend_epi8(ninth, look_up(t, i), look_up(t.add(256), i));
                }
                const VALUES: [u8; 64] = cycle([1, 3, 5, 7, 9, 11, 13, 15]);
                u = open(planes, &BY_4, [0, 3, 6, 9, 32, 35, 38, 41], &VALUES);
                signs = Some(masks(_mm256_loadu_si256(b.add(74).cast())));
            }
            DType::IQ2_XS => {
                // 9 bits of a point and 7 of signs.
                let v = load(b.add(2));
                let i = numbers(_mm512_and_si512(v, _mm512_set1_epi16(511)));
                for q in 0..4 {
                    u[q] = eight_points(dtype, i.0[q * 8..].first_chunk().unwrap());
                }
                let v = _mm512_cvtepi16_epi8(_mm512_srli_epi16(v, 9));
                let v = _mm256_gf2p8affine_epi64_epi8::<0>(v, _mm256_set1_epi64x(EVEN as i64));
                signs = Some(masks(v));
            }
            DType::IQ2_S => {
                for q in 0..4 {
                    let high = b.add(66 + 2 * q).cast::<u16>().read_unaligned() as u32;
                    u[q] = scalar_points(dtype, b.add(2 + 8 * q), high, 2, 3);
                }
                signs = Some(masks(_mm256_loadu_si256(b.add(34).cast())));
            }
            DType::IQ1_S | DType::IQ1_M => {
                let small = dtype == DType::IQ1_S;
                let (low, high) = if small { (2, 34) } else { (0, 32) };
                for q in 0..4 {
                    let high = word(high + 4 * q);
                    let v = scalar_points(dtype, b.add(low + 8 * q), high, if small { 3 } else { 4 }, 7);
                    // Whether the 8 elements of each number move up.
                    let up = if small {
                        let up = !high;
                        ((up >> 15 & 1) * 15) | ((up >> 31) * 240)
                    } else {
                        _pext_u32(!high, 0x8888_8888)
                    };
                    u[q] = _mm512_mask_add_epi64(v, up as u8, v, _mm512_set1_epi8(2));
                }
            }
            _ => unreachable!("{dtype:?} has no blocks of 256"),
        }
        Codes { u, signs }
    }
}

/// Two halves of a register.
#[inline(always)]
unsafe fn join(low: __m256i, high: __m256i) -> __m512i {
    unsafe { _mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1) }
}

#[inline(always)]
unsafe fn header(dtype: DType, b: *const u8) -> Header {
    unsafe {
        let long = |at: usize| b.add(at).cast::<u64>().read_unaligned();
        let word = |at: usize| b.add(at).cast::<u32>().read_unaligned();
        let sixteen = |at: usize| _mm_loadu_si128(b.add(at).cast());
        let low4 = _mm_set1_epi8(15);
        // 8 bytes, each for 32 elements.
        let each_twice = |v: u64| {
            let v = _mm_cvtsi64_si128(v as i64);
            _mm_unpacklo_epi8(v, v)
        };
        // The nibbles of 8 bytes, in order.
        let nibbles = |v: u64| {
            let v = _mm_cvtsi64_si128(v as i64);
            _mm_and_si128(_mm_unpacklo_epi8(v, _mm_srli_epi16(v, 4)), low4)
        };
        let odd = |v: __m128i| _mm_add_epi8(_mm_add_epi8(v, v), _mm_set1_epi8(1));
        const NIBBLES: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let (d, scales) = match dtype {
            DType::Q4K | DType::Q5K => {
                let (s, m) = quant::scales_mins(&*b.add(4).cast());
                return Header {
                    d: half_at(b, 0),
                    o: -half_at(b, 2),
                    scales: _mm512_cvtepu8_epi32(each_twice(u64::from_le_bytes(s))),
                    mins: Some(_mm512_cvtepu8_epi32(each_twice(u64::from_le_bytes(m)))),
                };
            }
            DType::Q2K => {
                let v = sixteen(0);
                return Header {
                    d: half_at(b, 80),
                    o: -half_at(b, 82),
                    scales: _mm512_cvtepu8_epi32(_mm_and_si128(v, low4)),
                    mins: Some(_mm512_cvtepu8_epi32(_mm_and_si128(
                        _mm_srli_epi16(v, 4),
                        low4,
                    ))),
                };
            }
            DType::Q6K => (half_at(b, 208), sixteen(192)),
            DType::Q3K => {
                let v = _mm_loadl_epi64(b.add(96).cast());
                let low = _mm_and_si128(_mm_unpacklo_epi64(v, _mm_srli_epi16(v, 4)), low4);
                // Bits 0 and 1 of the last 4 bytes, then 2 and 3...
                let v = _mm_srlv_epi32(_mm_set1_epi32(word(104) as i32), _mm_set_epi32(6, 4, 2, 0));
                let high = _mm_slli_epi16(_mm_and_si128(v, _mm_set1_epi8(3)), 4);
                (
                    half_at(b, 108),
                    _mm_sub_epi8(_mm_or_si128(low, high), _mm_set1_epi8(32)),
                )
            }
            DType::IQ4_XS => {
                let low = _pdep_u64(word(4) as u64, NIBBLES);
                let high = _pdep_u64((word(0) >> 16) as u64, 0x3030_3030_3030_3030);
                (
                    half_at(b, 0),
                    _mm_sub_epi8(each_twice(low | high), _mm_set1_epi8(32)),
                )
            }
            DType::TQ1_0 => (half_at(b, 52), _mm_set1_epi8(1)),
            DType::TQ2_0 => (half_at(b, 64), _mm_set1_epi8(1)),
            DType::IQ2_XXS => {
                let v = _mm512_cvtepi64_epi8(_mm512_srli_epi64(load(b.add(2)), 60));
                (half_at(b, 0) * 0.125, odd(_mm_unpacklo_epi8(v, v)))
            }
            DType::IQ3_XXS => {
                let v = _mm256_srli_epi32(_mm256_loadu_si256(b.add(66).cast()), 28);
                let v = _mm256_cvtepi32_epi8(v);
                (half_at(b, 0) * 0.25, odd(_mm_unpacklo_epi8(v, v)))
            }
            DType::IQ2_XS => (half_at(b, 0) * 0.125, odd(nibbles(long(66)))),
            DType::IQ2_S => (half_at(b, 0) * 0.125, odd(nibbles(long(74)))),
            DType::IQ3_S => (
                half_at(b, 0),
                odd(each_twice(_pdep_u64(word(106) as u64, NIBBLES))),
            ),
            DType::IQ1_S => {
                let v = _mm_and_si128(_mm_srli_epi16(sixteen(34), 12), _mm_set1_epi16(7));
                (
                    half_at(b, 0) * 0.125,
                    odd(_mm_or_si128(v, _mm_slli_epi16(v, 8))),
                )
            }
            DType::IQ1_M => {
                let v = long(48);
                let shifts = [0, 3, 6, 9, 16, 19, 22, 25, 32, 35, 38, 41, 48, 51, 54, 57i8];
                let shifts = _mm_loadu_si128(shifts.as_ptr().cast());
                let s = _mm_multishift_epi64_epi8(shifts, _mm_set1_epi64x(v as i64));
                let d = _mm_cvtsi32_si128(_pext_u64(v, 0xf000_f000_f000_f000) as i32);
                (
                    _mm_cvtss_f32(_mm_cvtph_ps(d)) * 0.125,
                    odd(_mm_and_si128(s, _mm_set1_epi8(7))),
                )
            }
            _ => unreachable!("{dtype:?} has no blocks of 256"),
        };
        Header {
            d,
            o: 0.0,
            scales: _mm512_cvtepi8_epi32(scales),
            mins: None,
        }
    }
}

/// The weight row at `w`, in blocks of 256, times `R` activation rows from row `i`.
#[inline(always)]
unsafe fn dots_256<const NEW: bool, const R: usize>(dtype: DType, w: *const u8, job: &Job, i: usize) -> [f32; R] {
    let (size, groups) = (dtype.block().1, job.k / 256);
    let zero = quant::format(dtype).zero;
    let ternary = matches!(dtype, DType::TQ1_0 | DType::TQ2_0);
    // SAFETY: the row has `groups` blocks, and the activation rows as many groups.
    unsafe {
        let mut total = [_mm512_setzero_ps(); R];
        for g in 0..groups {
            let b = w.add(g * size);
            if NEW || R == 1 {
                for at in (0..size).step_by(64) {
                    _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(AHEAD + at).cast());
                }
            }
            let c = codes::<NEW>(dtype, b);
            let h = header(dtype, b);
            let four = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
            let mut scales = [h.scales; 4];
            for (q, s) in scales.iter_mut().enumerate() {
                let i = _mm512_add_epi32(four, _mm512_set1_epi32(4 * q as i32));
                *s = _mm512_permutexvar_epi32(i, h.scales);
            }
            // What the zero point takes away only needs the sums of the activations.
            let shift = _mm512_mullo_epi32(h.scales, _mm512_set1_epi32(-zero));
            for r in 0..R {
                let x = job.x.q.as_ptr().add((i + r) * job.k + g * 256);
                let sums = job.x.sums.as_ptr().add((i + r) * job.k / 16 + g * 16);
                let sums = _mm512_loadu_si512(sums.cast());
                let mut scaled = _mm512_setzero_si512();
                for q in 0..4 {
                    let mut x = _mm512_loadu_si512(x.add(q * 64).cast());
                    if let Some(signs) = c.signs {
                        x = _mm512_mask_sub_epi8(x, signs[q], _mm512_setzero_si512(), x);
                    }
                    if ternary {
                        scaled = _mm512_dpbusd_epi32(scaled, c.u[q], x);
                        continue;
                    }
                    let t = _mm512_dpbusd_epi32(_mm512_setzero_si512(), c.u[q], x);
                    scaled = _mm512_add_epi32(scaled, _mm512_mullo_epi32(t, scales[q]));
                }
                if ternary {
                    scaled = _mm512_sub_epi32(scaled, sums);
                } else if c.signs.is_none() && zero != 0 {
                    scaled = _mm512_add_epi32(scaled, _mm512_mullo_epi32(sums, shift));
                }
                let x = *job.x.d.as_ptr().add((i + r) * groups + g);
                total[r] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(scaled),
                    _mm512_set1_ps(h.d * x),
                    total[r],
                );
                if let Some(mins) = h.mins {
                    let mins = _mm512_cvtepi32_ps(_mm512_mullo_epi32(sums, mins));
                    total[r] = _mm512_fmadd_ps(mins, _mm512_set1_ps(h.o * x), total[r]);
                }
            }
        }
        let mut out = [0.0; R];
        for r in 0..R {
            out[r] = _mm512_reduce_add_ps(total[r]);
        }
        out
    }
}

/// The codes of a block of 32.
#[inline(always)]
unsafe fn codes_32<const NEW: bool>(dtype: DType, b: *const u8) -> __m256i {
    unsafe {
        let nibbles = |at: usize| nibbles_16::<NEW>(b.add(at));
        // Bit `i` of the 4 bytes at `at`, as the fifth bit of byte `i`.
        let fifth = |low: __m256i, at: usize| {
            let bits = b.add(at).cast::<u32>().read_unaligned();
            _mm256_mask_add_epi8(low, bits, low, _mm256_set1_epi8(16))
        };
        let table = |v: __m256i, t: &[u8; 16]| {
            _mm256_shuffle_epi8(
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr().cast())),
                v,
            )
        };
        match dtype {
            DType::Q8_0 => {
                _mm256_xor_si256(_mm256_loadu_si256(b.add(2).cast()), _mm256_set1_epi8(-128))
            }
            DType::Q4_0 => nibbles(2),
            DType::Q4_1 => nibbles(4),
            DType::Q5_0 => fifth(nibbles(6), 2),
            DType::Q5_1 => fifth(nibbles(8), 4),
            DType::IQ4_NL => table(nibbles(2), &quant::IQ4),
            DType::MXFP4 => table(nibbles(1), &quant::FP4),
            _ => unreachable!("{dtype:?} has no blocks of 32"),
        }
    }
}

/// How far ahead of the products the weights are asked for, in bytes.
const AHEAD: usize = 2048;

/// The weight row at `w`, in blocks of 32, times `R` activation rows from row `i`.
#[inline(always)]
unsafe fn dots_32<const NEW: bool, const R: usize>(dtype: DType, w: *const u8, job: &Job, i: usize) -> [f32; R] {
    /// Sums under way for each row, for the additions not to wait for one another.
    const WIDE: usize = 4;
    let groups = job.k / 32;
    // SAFETY: the row has `groups` blocks, and the activation rows as many groups.
    unsafe {
        let mut total = [[_mm256_setzero_ps(); WIDE]; R];
        // The same for two blocks at a time.
        let mut pairs = [[_mm512_setzero_ps(); WIDE]; R];
        // What the zero point or the minimum adds only needs the sums of the activations.
        let mut rest = [_mm256_setzero_ps(); R];
        // Keep the full batches at a constant count so the compiler can use fixed
        // weight offsets and unroll the eight dot products without tail checks.
        #[inline(always)]
        unsafe fn batch<const NEW: bool, const R: usize>(
            dtype: DType, w: *const u8, job: &Job, i: usize, g: usize, count: usize,
            total: &mut [[__m256; WIDE]; R], pairs: &mut [[__m512; WIDE]; R], rest: &mut [__m256; R],
        ) {
            let (size, groups) = (dtype.block().1, job.k / 32);
            let has_min = matches!(dtype, DType::Q4_1 | DType::Q5_1);
            unsafe {
                let mask = (0xffu32 >> (8 - count)) as u8;
                let block = |j: usize| w.add((g + j.min(count - 1)) * size);
                if NEW || R == 1 {
                    // Few rows of activations go through the weights as fast as they arrive, and by itself the
                    // processor asks for the next ones too late. Past the end it does nothing. Four rows were
                    // only measured with the new instructions.
                    for at in (0..8 * size).step_by(64) {
                        _mm_prefetch::<_MM_HINT_T0>(block(0).wrapping_add(AHEAD + at).cast());
                    }
                }
                // The headers of 8 blocks: one at a time, each load waits for the register before it.
                macro_rules! halves_at {
                    ($at:expr) => {{
                        let half = |j: usize| block(j).add($at).cast::<i16>().read_unaligned() as i32;
                        let v = _mm_cvtsi32_si128(half(0));
                        let v = _mm_insert_epi16(v, half(1), 1);
                        let v = _mm_insert_epi16(v, half(2), 2);
                        let v = _mm_insert_epi16(v, half(3), 3);
                        let v = _mm_insert_epi16(v, half(4), 4);
                        let v = _mm_insert_epi16(v, half(5), 5);
                        let v = _mm_insert_epi16(v, half(6), 6);
                        _mm256_cvtph_ps(_mm_insert_epi16(v, half(7), 7))
                    }};
                }
                let scale = if dtype == DType::MXFP4 {
                    let e: [f32; 8] = std::array::from_fn(|j| quant::e8m0_half(*block(j)));
                    _mm256_loadu_ps(e.as_ptr())
                } else {
                    halves_at!(0)
                };
                let base = if has_min {
                    halves_at!(2)
                } else {
                    _mm256_mul_ps(scale, _mm256_set1_ps(-(job.f.zero as f32)))
                };
                let mut scales = [[0.0f32; 8]; R];
                for r in 0..R {
                    let at = (i + r) * groups + g;
                    let x = _mm256_maskz_loadu_ps(mask, job.x.d.as_ptr().add(at));
                    _mm256_storeu_ps(scales[r].as_mut_ptr(), _mm256_mul_ps(scale, x));
                    let sums = _mm256_maskz_loadu_ps(mask, job.x.totals.as_ptr().add(at));
                    rest[r] = _mm256_fmadd_ps(base, sums, rest[r]);
                }
                if !NEW && count == 8 {
                    // A sixth less time than one by one on Cascade Lake.
                    for j in 0..4 {
                        let u = join(codes_32::<NEW>(dtype, block(2 * j)), codes_32::<NEW>(dtype, block(2 * j + 1)));
                        let (a, b) = (2 * j as i32, 2 * j as i32 + 1);
                        let each = _mm512_set_epi32(b, b, b, b, b, b, b, b, a, a, a, a, a, a, a, a);
                        for r in 0..R {
                            let x = job.x.q.as_ptr().add((i + r) * job.k + (g + 2 * j) * 32);
                            let t = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, _mm512_loadu_si512(x.cast()));
                            let s = _mm512_castps256_ps512(_mm256_loadu_ps(scales[r].as_ptr()));
                            let s = _mm512_permutexvar_ps(each, s);
                            pairs[r][j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(t), s, pairs[r][j]);
                        }
                    }
                    return;
                }
                for j in 0..8 {
                    // Not as the end of the range: with a constant one, `j % WIDE` is known.
                    if j == count {
                        break;
                    }
                    let u = codes_32::<NEW>(dtype, block(j));
                    for r in 0..R {
                        let x = job.x.q.as_ptr().add((i + r) * job.k + (g + j) * 32);
                        let t = _mm256_dpbusd_epi32(
                            _mm256_setzero_si256(),
                            u,
                            _mm256_loadu_si256(x.cast()),
                        );
                        let sum = &mut total[r][j % WIDE];
                        *sum =
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(scales[r][j]), *sum);
                    }
                }
            }
        }
        let full = groups / 8 * 8;
        for g in (0..full).step_by(8) {
            batch::<NEW, R>(dtype, w, job, i, g, 8, &mut total, &mut pairs, &mut rest);
        }
        if full < groups {
            batch::<NEW, R>(dtype, w, job, i, full, groups - full, &mut total, &mut pairs, &mut rest);
        }
        let mut out = [0.0; R];
        for r in 0..R {
            let [a, b, c, d] = total[r];
            let all = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
            out[r] = sum(_mm256_add_ps(all, rest[r]));
            if !NEW {
                let [a, b, c, d] = pairs[r];
                out[r] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)));
            }
        }
        out
    }
}

/// [`quant::unpack`] with these instructions.
#[inline(always)]
unsafe fn unpack_blocks(dtype: DType, bytes: &[u8], out: &mut Blocks) {
    let f = quant::format(dtype);
    let size = dtype.block().1;
    let groups = bytes.len() / size;
    let subs = groups * (f.group / f.sub);
    assert!(
        out.codes.len() >= groups * f.group && out.scale.len() >= subs && out.min.len() >= subs
    );
    assert!(out.d.len() >= groups && out.o.len() >= groups);
    // SAFETY: the asserts above.
    unsafe {
        for g in 0..groups {
            let b = bytes.as_ptr().add(g * size);
            let to = out.codes.as_mut_ptr().add(g * f.group);
            if f.group == 32 {
                _mm256_storeu_si256(to.cast(), codes_32::<true>(dtype, b));
                out.d[g] = if dtype == DType::MXFP4 {
                    quant::e8m0_half(*b)
                } else {
                    half_at(b, 0)
                };
                if f.zero == 0 {
                    out.o[g] = half_at(b, 2);
                }
                continue;
            }
            let c = codes::<true>(dtype, b);
            for q in 0..4 {
                let mut u = c.u[q];
                if let Some(signs) = c.signs {
                    let zero = _mm512_set1_epi8(f.zero as i8);
                    u = _mm512_mask_sub_epi8(_mm512_add_epi8(zero, u), signs[q], zero, u);
                }
                _mm512_storeu_si512(to.add(q * 64).cast(), u);
            }
            let h = header(dtype, b);
            (out.d[g], out.o[g]) = (h.d, h.o);
            let mins = h.mins.unwrap_or(_mm512_setzero_si512());
            if f.sub == 16 {
                _mm512_storeu_si512(out.scale.as_mut_ptr().add(g * 16).cast(), h.scales);
                _mm512_storeu_si512(out.min.as_mut_ptr().add(g * 16).cast(), mins);
            } else {
                // Each one is there twice.
                let store =
                    |to: *mut i32, v| _mm256_storeu_si256(to.cast(), _mm512_cvtepi64_epi32(v));
                store(out.scale.as_mut_ptr().add(g * 8), h.scales);
                store(out.min.as_mut_ptr().add(g * 8), mins);
            }
        }
    }
}

#[inline(always)]
unsafe fn dots<const NEW: bool, const R: usize>(dtype: DType, w: *const u8, job: &Job, i: usize) -> [f32; R] {
    unsafe {
        if dtype.block().0 == 32 {
            dots_32::<NEW, R>(dtype, w, job, i)
        } else {
            dots_256::<NEW, R>(dtype, w, job, i)
        }
    }
}

/// Weight rows `r0..r1` times every activation row.
///
/// # Safety
/// As in [`codes`], and nobody else writes columns `r0..r1` of the result.
#[inline(always)]
unsafe fn rows_as<const NEW: bool>(dtype: DType, job: &Job, r0: usize, r1: usize) {
    for r in r0..r1 {
        // SAFETY: `w` has `n` rows.
        unsafe {
            let w = job.w.as_ptr().add(r * job.row_bytes);
            let out = job.out.get().add(r);
            let mut i = 0;
            while i + 4 <= job.m {
                for (j, y) in dots::<NEW, 4>(dtype, w, job, i).into_iter().enumerate() {
                    *out.add((i + j) * job.n) = y;
                }
                i += 4;
            }
            while i < job.m {
                *out.add(i * job.n) = dots::<NEW, 1>(dtype, w, job, i)[0];
                i += 1;
            }
        }
    }
}

macro_rules! rows_of {
    ($($name:ident $dtype:ident)*) => {
        /// The products with 8 rows or more need neither the scales of the blocks of 32, which are
        /// all 1, nor the number of their minimums: `out` does not get them.
        ///
        /// # Safety
        /// Needs the instructions of [`detected`].
        #[target_feature(enable = "avx2,fma,f16c,bmi2,gfni,avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
        pub unsafe fn unpack(dtype: DType, bytes: &[u8], out: &mut Blocks) {
            unsafe {
                match dtype {
                    $(DType::$dtype => unpack_blocks(DType::$dtype, bytes, out),)*
                    _ => unreachable!(),
                }
            }
        }
        $(#[target_feature(enable = "avx2,fma,f16c,bmi2,gfni,avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
        unsafe fn $name(job: &Job, r0: usize, r1: usize) {
            // SAFETY: only this task writes these columns.
            unsafe { rows_as::<true>(DType::$dtype, job, r0, r1) }
        })*
        /// Weight rows `r0..r1` times every activation row, of which there are few.
        ///
        /// # Safety
        /// Needs the instructions of [`detected`].
        pub unsafe fn rows(job: &Job, r0: usize, r1: usize) {
            unsafe {
                match job.dtype {
                    $(DType::$dtype => $name(job, r0, r1),)*
                    _ => unreachable!(),
                }
            }
        }
    };
}
rows_of!(q8_0 Q8_0 q4_0 Q4_0 q4_1 Q4_1 q5_0 Q5_0 q5_1 Q5_1 q4k Q4K q5k Q5K q6k Q6K q2k Q2K q3k Q3K iq4_nl IQ4_NL
    iq4_xs IQ4_XS mxfp4 MXFP4 tq1_0 TQ1_0 tq2_0 TQ2_0 iq1_s IQ1_S iq1_m IQ1_M iq2_xxs IQ2_XXS iq2_xs IQ2_XS
    iq2_s IQ2_S iq3_xxs IQ3_XXS iq3_s IQ3_S);

macro_rules! rows_older {
    ($($name:ident $dtype:ident)*) => {
        $(#[target_feature(enable = "avx2,fma,f16c,bmi2,avx512f,avx512bw,avx512vl,avx512vnni")]
        unsafe fn $name(job: &Job, r0: usize, r1: usize) {
            // SAFETY: only this task writes these columns.
            unsafe { rows_as::<false>(DType::$dtype, job, r0, r1) }
        })*
        /// [`rows`] on processors without VBMI and GFNI.
        ///
        /// # Safety
        /// Needs that [`older`] says so of the format.
        pub unsafe fn rows_older(job: &Job, r0: usize, r1: usize) {
            unsafe {
                match job.dtype {
                    $(DType::$dtype => $name(job, r0, r1),)*
                    _ => unreachable!(),
                }
            }
        }
    };
}
rows_older!(old_q8_0 Q8_0 old_q4_0 Q4_0 old_q4_1 Q4_1 old_q5_0 Q5_0 old_q5_1 Q5_1 old_q4k Q4K old_q5k Q5K old_q6k Q6K
    old_q2k Q2K old_q3k Q3K old_iq4_nl IQ4_NL old_iq4_xs IQ4_XS old_mxfp4 MXFP4 old_tq2_0 TQ2_0);
