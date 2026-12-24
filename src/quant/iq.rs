//! The formats of GGUF whose codes are points of a grid: `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`,
//! `IQ2_S`, `IQ3_XXS` and `IQ3_S`.
//!
//! Only some combinations of 8 (or 4) codes exist, so a block stores the number of a combination
//! instead of every code. The `IQ2` and `IQ3` grids hold magnitudes, with the signs apart; where
//! only 7 of 8 signs are stored, the number of negative ones is even. The `IQ1` grid holds -1, 0
//! and 1, and each group moves them up or down by 1/8.

use std::prelude::v1::*;
use super::{TINY, grids, part, put_half, widen};
use crate::DType;
use std::sync::OnceLock;

// ---- Reading ----

/// Values of a grid of 8 elements per point, one byte each, from those of its three levels.
const fn eights<const P: usize>(place: (usize, usize), values: [u8; 3]) -> [u64; P] {
    assert!(place.1 == P);
    let mut out = [0; P];
    let mut i = 0;
    while i < P {
        let (levels, mut e) = (grids::LEVELS[place.0 + i], 0);
        while e < 8 {
            out[i] |= (values[(levels >> (2 * e) & 3) as usize] as u64) << (8 * e);
            e += 1;
        }
        i += 1;
    }
    out
}

/// Values of a grid of 4 elements per point.
const fn fours<const P: usize>(place: (usize, usize), values: [u8; 8]) -> [u32; P] {
    assert!(place.1 == P);
    let mut out = [0; P];
    let mut i = 0;
    while i < P {
        let (levels, mut e) = (grids::LEVELS[place.0 + i], 0);
        while e < 4 {
            out[i] |= (values[(levels >> (3 * e) & 7) as usize] as u32) << (8 * e);
            e += 1;
        }
        i += 1;
    }
    out
}

static IQ2XXS: [u64; 256] = eights(grids::IQ2XXS, [8, 25, 43]);
static IQ2XS: [u64; 512] = eights(grids::IQ2XS, [8, 25, 43]);
static IQ2S: [u64; 1024] = eights(grids::IQ2S, [8, 25, 43]);
/// Eight times the values, plus 8.
static IQ1S: [u64; 2048] = eights(grids::IQ1S, [0, 8, 16]);
static IQ3XXS: [u32; 256] = fours(grids::IQ3XXS, [4, 12, 20, 28, 36, 44, 52, 62]);
static IQ3S: [u32; 512] = fours(grids::IQ3S, [1, 3, 5, 7, 9, 11, 13, 15]);

/// The zero point of the formats with signs, above every magnitude.
pub(super) const SIGNED_ZERO: i32 = 64;
/// The zero point of `IQ1`: codes are `8 * value + 9`, once the value has moved by 1/8.
pub(super) const IQ1_ZERO: i32 = 9;

pub(crate) fn is_iq1(dtype: DType) -> bool {
    matches!(dtype, DType::IQ1_S | DType::IQ1_M)
}

/// `table[i]`. A volatile read, or the compiler joins those of a run in a gather instruction, which
/// on Zen makes products with one row of activations up to 1.9 times slower.
#[inline(always)]
fn entry<T: Copy, const P: usize>(table: &'static [T; P], i: usize) -> T {
    // SAFETY: a valid reference.
    unsafe { std::ptr::read_volatile(&table[i]) }
}

/// Where the 8 elements of point `i` are, for the grids that have 8 and whose indices need more than a
/// byte: as [`points`] gives them.
///
/// # Safety
/// There is a point `i`: below 512 in `IQ2_XS`, 1024 in `IQ2_S` and 2048 in the `IQ1` ones.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn word(dtype: DType, i: usize) -> *const u64 {
    // SAFETY: the caller's.
    unsafe {
        match dtype {
            DType::IQ2_XS => IQ2XS.as_ptr().add(i),
            DType::IQ2_S => IQ2S.as_ptr().add(i),
            _ => IQ1S.as_ptr().add(i),
        }
    }
}

/// Sets the top bit of every byte so that the byte has an even number of ones.
#[inline(always)]
fn even(x: u32) -> u32 {
    let p = x ^ x >> 4;
    let p = p ^ p >> 2;
    x | ((p ^ p >> 1) & 0x0101_0101) << 7
}

/// Four fields of 7 bits, one per byte.
#[inline(always)]
fn sevens(x: u32) -> u32 {
    (x & 0x7f) | (x << 1 & 0x7f00) | (x << 2 & 0x7f_0000) | (x << 3 & 0x7f00_0000)
}

/// The 32 elements of run `run` of block `b`, as a byte `v` and a bit `s` for each. With signs the
/// code is `SIGNED_ZERO + v`, or `- v` where `s` is set; in `IQ1` it is `v + 2 * s`.
#[inline(always)]
pub(crate) fn points(dtype: DType, b: &[u8], run: usize) -> ([u64; 4], u32) {
    // For the compiler to see that no index leaves the block.
    let r = run & 7;
    let word = |at: usize| u32::from_le_bytes(*part(b, at));
    let short = |at: usize| u16::from_le_bytes(*part(b, at)) as usize;
    let bytes = |at: usize| part::<4>(b, at).map(usize::from);
    let pair = |a: u32, b: u32| a as u64 | (b as u64) << 32;
    match dtype {
        DType::IQ2_XXS => (
            bytes(2 + 8 * r).map(|i| entry(&IQ2XXS, i)),
            even(sevens(word(6 + 8 * r))),
        ),
        DType::IQ2_XS => {
            let q: [usize; 4] = std::array::from_fn(|l| short(2 + 8 * r + 2 * l));
            let signs = u32::from_le_bytes(q.map(|q| (q >> 9) as u8));
            (q.map(|q| entry(&IQ2XS, q & 511)), even(signs))
        }
        DType::IQ2_S => {
            let (low, high) = (bytes(2 + 4 * r), b[66 + r] as usize);
            let at = |l: usize| low[l] | (high >> (2 * l) & 3) << 8;
            (
                std::array::from_fn(|l| entry(&IQ2S, at(l))),
                word(2 + 32 + 4 * r),
            )
        }
        DType::IQ3_XXS => {
            let q: &[u8; 8] = part(b, 2 + 8 * r);
            let four = |i: usize| entry(&IQ3XXS, q[i] as usize);
            (
                std::array::from_fn(|l| pair(four(2 * l), four(2 * l + 1))),
                even(sevens(word(66 + 4 * r))),
            )
        }
        DType::IQ3_S => {
            let (q, high): (&[u8; 8], _) = (part(b, 2 + 8 * r), b[66 + r] as usize);
            let four = |i: usize| entry(&IQ3S, q[i] as usize | (high >> i & 1) << 8);
            (
                std::array::from_fn(|l| pair(four(2 * l), four(2 * l + 1))),
                word(74 + 4 * r),
            )
        }
        DType::IQ1_S => {
            let (low, high) = (bytes(2 + 4 * r), short(34 + 2 * r));
            let at = |l: usize| low[l] | (high >> (3 * l) & 7) << 8;
            let up = if high >> 15 == 0 { u32::MAX } else { 0 };
            (std::array::from_fn(|l| entry(&IQ1S, at(l))), up)
        }
        DType::IQ1_M => {
            let (low, high) = (bytes(4 * r), short(32 + 2 * r));
            let at = |l: usize| low[l] | (high >> (4 * l) & 7) << 8;
            // Bit 3 of each nibble, inverted, as a whole byte.
            let up = |l: usize| if high >> (4 * l + 3) & 1 == 0 { 255 } else { 0 };
            (
                std::array::from_fn(|l| entry(&IQ1S, at(l))),
                u32::from_le_bytes(std::array::from_fn(up)),
            )
        }
        _ => unreachable!("{dtype:?} has no grid"),
    }
}

/// The 32 codes of run `run` of block `b`.
pub(super) fn codes(dtype: DType, b: &[u8], run: usize, out: &mut [u8; 32]) {
    let (values, bits) = points(dtype, b, run);
    let one = is_iq1(dtype);
    for (l, (out, v)) in out
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(values)
        .enumerate()
    {
        for (j, (out, v)) in out.iter_mut().zip(v.to_le_bytes()).enumerate() {
            let s = (bits >> (8 * l + j)) as u8 & 1;
            *out = match (one, s) {
                (true, _) => v + 2 * s,
                (_, 0) => SIGNED_ZERO as u8 + v,
                _ => SIGNED_ZERO as u8 - v,
            };
        }
    }
}

/// The scale of a block, and an odd one from 1 to 31 for every 16 elements.
#[inline(always)]
pub(crate) fn header(dtype: DType, b: &[u8]) -> (f32, [i8; 16]) {
    let odd = |v: u8| 2 * v as i8 + 1;
    let nibble = |at: usize, j: usize| b[at + j / 2] >> (4 * (j % 2)) & 15;
    let d = || widen(*part(b, 0));
    match dtype {
        DType::IQ2_XXS => (
            d() * 0.125,
            std::array::from_fn(|j| odd(b[9 + j / 2 * 8] >> 4)),
        ),
        DType::IQ2_XS => (d() * 0.125, std::array::from_fn(|j| odd(nibble(66, j)))),
        DType::IQ2_S => (d() * 0.125, std::array::from_fn(|j| odd(nibble(74, j)))),
        DType::IQ3_XXS => (
            d() * 0.25,
            std::array::from_fn(|j| odd(b[69 + j / 2 * 4] >> 4)),
        ),
        DType::IQ3_S => (d(), std::array::from_fn(|j| odd(nibble(106, j / 2)))),
        DType::IQ1_S => (
            d() * 0.125,
            std::array::from_fn(|j| odd(b[35 + j / 2 * 2] >> 4 & 7)),
        ),
        DType::IQ1_M => {
            let sc: [u16; 4] = std::array::from_fn(|i| u16::from_le_bytes(*part(b, 48 + 2 * i)));
            let d = sc[0] >> 12 | sc[1] >> 8 & 0xf0 | sc[2] >> 4 & 0xf00 | sc[3] & 0xf000;
            (
                widen(d.to_le_bytes()) * 0.125,
                std::array::from_fn(|j| odd((sc[j / 4] >> (3 * (j % 4)) & 7) as u8)),
            )
        }
        _ => unreachable!("{dtype:?} has no grid"),
    }
}

// ---- Quantizing ----
//
// After ggml's `quantize_row_iq*_impl`, operation by operation: the bytes only come out the same if
// every sum rounds in the same order. One difference is on purpose: where 32 values of an `IQ3_S`
// block are all 0, ggml (b13548) skips them without moving its output pointers, and the rest of the
// block is written 32 places too early. Here every run goes to its place.

/// The points of a grid of `N` elements by levels, and for every combination of levels that is not
/// one of them, those near it.
struct Grid<const N: usize> {
    points: Vec<[u8; N]>,
    /// By packed levels: the point, or `OFF` plus where its list starts in `near`.
    map: Vec<u32>,
    /// Lists of points, each after its length, from near to far and then by number.
    near: Vec<u16>,
}
const OFF: u32 = 1 << 31;

impl<const N: usize> Grid<N> {
    const BITS: usize = if N == 8 { 2 } else { 3 };
    /// Levels are 0 to `TOP`.
    const TOP: i32 = if N == 8 { 2 } else { 7 };

    /// Lists hold the points at the `shells` smallest distances. Runs on one thread: a worker of
    /// Rayon that waited here could pick up another block, which would wait for this very grid.
    fn new((start, count): (usize, usize), shells: usize) -> Grid<N> {
        let mask = (1 << Self::BITS) - 1;
        let levels =
            |u: usize| -> [u8; N] { std::array::from_fn(|e| (u >> (Self::BITS * e) & mask) as u8) };
        let packed = &grids::LEVELS[start..start + count];
        let points: Vec<[u8; N]> = packed.iter().map(|&u| levels(u as usize)).collect();
        let mut map = vec![OFF; 1 << (Self::BITS * N)];
        for (i, &u) in packed.iter().enumerate() {
            map[u as usize] = i as u32;
        }
        let mut near = Vec::new();
        let mut distances = vec![0u8; count];
        for (u, map) in map.iter_mut().enumerate() {
            let from = levels(u);
            if *map != OFF || from.iter().any(|&l| l as i32 > Self::TOP) {
                continue;
            }
            // Squared distances, at most 4 * 7 * 7.
            let mut seen = [false; 256];
            for (d, p) in distances.iter_mut().zip(&points) {
                let steps = p.iter().zip(&from).map(|(&a, &b)| a.abs_diff(b));
                *d = steps.map(|d| d * d).sum();
                seen[*d as usize] = true;
            }
            let start = near.len();
            near.push(0);
            for shell in (0..=255).filter(|&d| seen[d as usize]).take(shells) {
                let at = distances.iter().enumerate().filter(|(_, d)| **d == shell);
                near.extend(at.map(|(i, _)| i as u16));
            }
            near[start] = (near.len() - start - 1) as u16;
            *map = OFF | start as u32;
        }
        Grid { points, map, near }
    }

    /// The point with these levels, or the near one with the smallest weighted error when `scale`
    /// multiplies `values[level]`; and whether it was on the grid.
    fn snap(
        &self,
        levels: [u8; N],
        x: &[f32],
        w: &[f32],
        scale: f32,
        values: &[f32],
    ) -> (u16, bool) {
        let packed = (0..N).fold(0, |u, e| u | (levels[e] as usize) << (Self::BITS * e));
        let found = self.map[packed];
        if found & OFF == 0 {
            return (found as u16, true);
        }
        let mut errors = [[0.0f32; 8]; N];
        for (e, errors) in errors.iter_mut().enumerate() {
            for (error, q) in errors.iter_mut().zip(values) {
                let diff = scale * q - x[e];
                *error = w[e] * diff * diff;
            }
        }
        let at = (found & !OFF) as usize;
        let list = &self.near[at + 1..][..self.near[at] as usize];
        let (mut best, mut point) = (f32::MAX, list[0]);
        for &i in list {
            let p = &self.points[i as usize];
            let mut sum = 0.0;
            for (errors, &level) in errors.iter().zip(p) {
                sum += errors[level as usize & 7];
            }
            if sum < best {
                (best, point) = (sum, i);
            }
        }
        (point, false)
    }
}

fn grid8(dtype: DType) -> &'static Grid<8> {
    static GRIDS: [OnceLock<Grid<8>>; 4] = [const { OnceLock::new() }; 4];
    let (i, place, shells) = match dtype {
        DType::IQ2_XXS => (0, grids::IQ2XXS, 2),
        DType::IQ2_XS => (1, grids::IQ2XS, 2),
        DType::IQ2_S => (2, grids::IQ2S, 1),
        _ => (3, grids::IQ1S, 3),
    };
    GRIDS[i].get_or_init(|| Grid::new(place, shells))
}
fn grid4(dtype: DType) -> &'static Grid<4> {
    static GRIDS: [OnceLock<Grid<4>>; 2] = [const { OnceLock::new() }; 2];
    let (i, place, shells) = match dtype {
        DType::IQ3_XXS => (0, grids::IQ3XXS, 2),
        _ => (1, grids::IQ3S, 3),
    };
    GRIDS[i].get_or_init(|| Grid::new(place, shells))
}

/// Nearest integer as ggml computes it, wrapping around beyond 2^22.
fn nearest(x: f32) -> i32 {
    ((x + 12_582_912.0).to_bits() & 0x7f_ffff) as i32 - 0x40_0000
}

/// The integer `l` in `0..=top` that makes `2 l + 1` nearest to `x`.
fn odd_level(x: f32, top: i32) -> i32 {
    nearest(0.5 * (x - 1.0)).clamp(0, top)
}

/// The odd values that levels stand for while fitting a scale.
const ODD: [f32; 8] = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0];

/// Which groups are looked up again with the scale found.
#[derive(Clone, Copy, PartialEq)]
enum Again {
    /// Those whose levels were not on the grid.
    Off,
    /// All of them if any was not, or if no candidate was good.
    AllIfAny,
    Always,
}

/// The scales that a format tries.
#[derive(Clone, Copy)]
struct Search {
    /// Tries on each side of the first one, and the distance between them.
    tries: i32,
    step: f32,
    again: Again,
}

/// Scale and points for the magnitudes `x` of a run, by weighted least squares over scales around
/// the one that gives `max` the highest value.
fn fit<const N: usize, const R: usize>(
    grid: &Grid<N>,
    x: &[f32; R],
    w: &[f32; R],
    max: f32,
    mut scale: f32,
    search: Search,
) -> (f32, [u16; 8]) {
    let groups = R / N;
    let top = (2 * Grid::<N>::TOP + 1) as f32;
    let root = w.map(f32::sqrt);
    let snap = |k: usize, id: f32, scale: f32| {
        let x = &x[k * N..][..N];
        let levels = std::array::from_fn(|i| odd_level(id * x[i], Grid::<N>::TOP) as u8);
        grid.snap(levels, x, &root[k * N..][..N], scale, &ODD)
    };
    let sums = |points: &[u16; 8]| {
        let (mut sum_qx, mut sum_q2) = (0.0f32, 0.0f32);
        for (k, &point) in points[..groups].iter().enumerate() {
            for (i, &level) in grid.points[point as usize].iter().enumerate() {
                let (w, x, q) = (w[k * N + i], x[k * N + i], ODD[level as usize & 7]);
                sum_qx += w * x * q;
                sum_q2 += w * q * q;
            }
        }
        (sum_qx, sum_q2)
    };
    let mut best = 0.0;
    let mut points = [0u16; 8];
    let mut on = [search.again == Again::Off; 8];
    let mut last = None;
    for t in -search.tries..=search.tries {
        let id = (top + t as f32 * search.step) / max;
        let these: [(u16, bool); 8] = std::array::from_fn(|k| {
            if k < groups {
                snap(k, id, 1.0 / id)
            } else {
                (0, true)
            }
        });
        // The same points as the last time cannot be better.
        if last.replace(these) == Some(these) {
            continue;
        }
        let candidate = these.map(|p| p.0);
        let (sum_qx, sum_q2) = sums(&candidate);
        if sum_q2 > 0.0 && sum_qx * sum_qx > best * sum_q2 {
            scale = sum_qx / sum_q2;
            best = scale * sum_qx;
            (points, on) = (candidate, these.map(|p| p.1));
        }
    }
    let any_off = on[..groups].contains(&false);
    if scale > 0.0 && (any_off || search.again == Again::Always) {
        for k in 0..groups {
            if search.again != Again::Off || !on[k] {
                points[k] = snap(k, 1.0 / scale, scale).0;
            }
        }
        let (sum_qx, sum_q2) = sums(&points);
        if sum_q2 > 0.0 {
            scale = sum_qx / sum_q2;
        }
    }
    (scale, points)
}

/// Scale for magnitudes `x` with codes 0 to 4, refined one code at a time. ggml's
/// `make_qp_quants`, whose codes are bytes: those of negative values wrap around.
fn fit_positive(x: &[f32; 32], w: &[f32; 32]) -> f32 {
    const TOP: i32 = 4;
    let max = x.iter().fold(0.0f32, |m, &v| m.max(v));
    if max < TINY {
        return 0.0;
    }
    let mut iscale = TOP as f32 / max;
    let scale = 1.0 / iscale;
    let mut best = 0.0f32;
    for (x, w) in x.iter().zip(w) {
        let diff = x - scale * (nearest(iscale * x) as u8) as f32;
        best += w * diff * diff;
    }
    for t in (-4..=4).filter(|&t| t != 0) {
        let this = (0.1 * t as f32 + TOP as f32) / max;
        let scale = 1.0 / this;
        let mut error = 0.0f32;
        for (x, w) in x.iter().zip(w) {
            let diff = x - scale * nearest(this * x).min(TOP) as f32;
            error += w * diff * diff;
        }
        if error < best {
            (best, iscale) = (error, this);
        }
    }
    let mut codes = [0u8; 32];
    let (mut sum_lx, mut sum_l2) = (0.0f32, 0.0f32);
    for i in 0..32 {
        let l = nearest(iscale * x[i]).min(TOP);
        codes[i] = l as u8;
        sum_lx += w[i] * x[i] * l as f32;
        sum_l2 += w[i] * l as f32 * l as f32;
    }
    for _ in 0..5 {
        let mut changed = false;
        for i in 0..32 {
            let l = codes[i] as f32;
            let mut slx = sum_lx - w[i] * x[i] * l;
            let mut sl2 = sum_l2 - w[i] * l * l;
            if slx > 0.0 && sl2 > 0.0 {
                let new = nearest(x[i] * sl2 / slx).min(TOP);
                if new != codes[i] as i32 {
                    slx += w[i] * x[i] * new as f32;
                    sl2 += w[i] * new as f32 * new as f32;
                    if slx * slx * sum_l2 > sum_lx * sum_lx * sl2 {
                        (codes[i], sum_lx, sum_l2) = (new as u8, slx, sl2);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    if sum_l2 > 0.0 { sum_lx / sum_l2 } else { 0.0 }
}

/// How much the error of each element of `x` counts: its importance times a mean of its size and
/// that of the block, `sigma2` being the mean square.
fn weigh<const R: usize>(
    x: &[f32],
    importance: Option<&[f32]>,
    sigma2: f32,
    without: impl Fn(f32) -> f32,
) -> [f32; R] {
    std::array::from_fn(|i| match importance {
        Some(q) => q[i] * (sigma2 + x[i] * x[i]).sqrt(),
        None => without(x[i]),
    })
}

/// Magnitudes, and the signs as bits, 8 per byte. With `even`, the number of negative ones in a
/// group is made even by giving the element that matters least the wrong sign.
fn split_signs<const R: usize>(x: &[f32], w: &[f32; R], even: bool) -> ([f32; R], [u8; 4]) {
    let mut out: [f32; R] = std::array::from_fn(|i| if x[i] >= 0.0 { x[i] } else { -x[i] });
    let mut signs = [0u8; 4];
    for (k, signs) in signs[..R / 8].iter_mut().enumerate() {
        let at = k * 8..k * 8 + 8;
        *signs = at
            .clone()
            .fold(0, |s, i| s | ((x[i] < 0.0) as u8) << (i % 8));
        if even && signs.count_ones() % 2 == 1 {
            let cost = |i: usize| w[i] * x[i] * x[i];
            let least = at.fold(k * 8, |m, i| if cost(i) < cost(m) { i } else { m });
            out[least] = -out[least];
            *signs ^= 1 << (least % 8);
        }
    }
    (out, signs)
}

fn or_word(out: &mut [u8], at: usize, bits: u32) {
    for (o, b) in out[at..at + 4].iter_mut().zip(bits.to_le_bytes()) {
        *o |= b;
    }
}

/// A block of a format with signs, in runs of `R` elements that share a scale.
fn signed<const N: usize, const R: usize>(
    grid: &Grid<N>,
    dtype: DType,
    x: &[f32],
    importance: Option<&[f32]>,
    out: &mut [u8],
) {
    // The smallest magnitude that is not taken for 0, and a factor that ggml found to work.
    let (tiny, fudge) = match dtype {
        DType::IQ2_XXS | DType::IQ2_XS => (TINY, 1.0),
        DType::IQ2_S => (1e-8, 0.9875),
        DType::IQ3_XXS => (1e-8, 1.0125),
        _ => (f32::from_bits(1), 1.033),
    };
    let search = match dtype {
        DType::IQ2_XXS => (6, 0.1, Again::Always),
        DType::IQ2_XS | DType::IQ2_S => (9, 0.1, Again::Off),
        DType::IQ3_XXS => (15, 0.2, Again::Off),
        _ => (9, 0.2, Again::AllIfAny),
    };
    let (tries, step, again) = search;
    let search = Search { tries, step, again };
    let even = !matches!(dtype, DType::IQ2_S | DType::IQ3_S);
    let sum: f32 = x.iter().fold(0.0, |s, v| s + v * v);
    let sigma2 = match dtype {
        DType::IQ2_XXS | DType::IQ2_XS => sum / 256.0,
        _ => 2.0 * sum / 256.0,
    };
    let mut scales = [0.0f32; 16];
    for (r, (x, slot)) in x.as_chunks::<R>().0.iter().zip(&mut scales).enumerate() {
        let w: [f32; R] = weigh(x, importance.map(|q| &q[r * R..]), sigma2, |v| {
            if dtype == DType::IQ2_S {
                0.25 * sigma2 + v * v
            } else {
                v * v
            }
        });
        let (x, mut signs) = split_signs(x, &w, even);
        let max = x.iter().fold(x[0], |m, &v| m.max(v));
        if max < tiny {
            continue;
        }
        let (mut max, mut scale) = (max, max / (2 * Grid::<N>::TOP + 1) as f32);
        if dtype == DType::IQ2_XXS {
            scale = fit_positive(x[..].try_into().unwrap(), w[..].try_into().unwrap());
            max = scale * 3.0;
            if max <= 0.0 {
                continue;
            }
        }
        let (mut scale, points) = fit(grid, &x, &w, max, scale, search);
        if scale < 0.0 {
            scale = -scale;
            signs = signs.map(|s| !s);
        }
        for (k, &point) in points[..R / N].iter().enumerate() {
            // The number of the group in the block.
            let (g, low, high) = (r * (R / N) + k, point as u8, (point >> 8) as u8);
            match dtype {
                DType::IQ2_XXS => out[2 + g / 4 * 8 + g % 4] = low,
                DType::IQ2_XS => (out[2 + 2 * g], out[3 + 2 * g]) = (low, high),
                DType::IQ2_S => {
                    out[2 + g] = low;
                    out[66 + g / 4] |= high << (2 * (g % 4));
                }
                DType::IQ3_XXS => out[2 + g] = low,
                _ => {
                    out[2 + g] = low;
                    out[66 + g / 8] |= high << (g % 8);
                }
            }
        }
        for (k, &s) in signs[..R / 8].iter().enumerate() {
            let (g, seven) = (r * (R / 8) + k, (s & 127) as u32);
            match dtype {
                DType::IQ2_XXS => or_word(out, 6 + g / 4 * 8, seven << (7 * (g % 4))),
                DType::IQ2_XS => out[3 + 2 * g] |= s << 1,
                DType::IQ2_S => out[34 + g] = s,
                DType::IQ3_XXS => or_word(out, 66 + g / 4 * 4, seven << (7 * (g % 4))),
                _ => out[74 + g] = s,
            }
        }
        *slot = scale;
    }
    let max = scales.iter().fold(0.0f32, |m, &s| m.max(s));
    if max == 0.0 {
        if even {
            out.fill(0);
        }
        return;
    }
    let d = max / 31.0;
    put_half(out, 0, d * fudge);
    let id = 1.0 / d;
    for (r, scale) in scales[..256 / R].iter().enumerate() {
        let l = odd_level(id * scale, 15) as u8;
        match dtype {
            DType::IQ2_XXS => out[9 + 8 * r] |= l << 4,
            DType::IQ2_XS => out[66 + r / 2] |= l << (4 * (r % 2)),
            DType::IQ2_S => out[74 + r / 2] |= l << (4 * (r % 2)),
            DType::IQ3_XXS => out[69 + 4 * r] |= l << 4,
            _ => out[106 + r / 2] |= l << (4 * (r % 2)),
        }
    }
}

/// -1, 0 and 1 moved up by 1/8, and down.
const UP: [f32; 3] = [-0.875, 0.125, 1.125];
const DOWN: [f32; 3] = [-1.125, -0.125, 0.875];

/// The order of the values of a run, from low to high.
fn order<const R: usize>(x: &[f32]) -> [usize; R] {
    let mut order = std::array::from_fn(|i| i);
    order.sort_by(|&a: &usize, &b| x[a].partial_cmp(&x[b]).expect("finite values"));
    order
}

/// Levels of a run: the first `cuts.0` elements in order are 0, those up to `cuts.1` are 1 and the
/// rest are 2, or the opposite.
fn cut<const R: usize>(order: &[usize; R], cuts: (usize, usize), flip: bool) -> [u8; R] {
    let mut levels = [0; R];
    for (j, &i) in order.iter().enumerate() {
        let level = (j >= cuts.0) as u8 + (j >= cuts.1) as u8;
        levels[i] = if flip { 2 - level } else { level };
    }
    levels
}

/// Points of the groups of a run, whose levels stand for `values[group]`, and the scale: a new one
/// if some levels were not on the grid.
fn snap_ternary<const R: usize>(
    x: &[f32],
    w: &[f32; R],
    levels: &[u8; R],
    mut scale: f32,
    values: impl Fn(usize) -> &'static [f32; 3],
) -> (f32, [u16; 4]) {
    let grid = grid8(DType::IQ1_S);
    let mut points = [0; 4];
    let mut all_on = true;
    for (k, point) in points[..R / 8].iter_mut().enumerate() {
        let (levels, x, w) = (*part(levels, k * 8), &x[k * 8..], &w[k * 8..]);
        let (p, on) = grid.snap(levels, x, w, scale, values(k));
        *point = p;
        all_on &= on;
    }
    if !all_on {
        let (mut sum_qx, mut sum_q2) = (0.0f32, 0.0f32);
        for (k, &point) in points[..R / 8].iter().enumerate() {
            for (j, &level) in grid.points[point as usize].iter().enumerate() {
                let (w, q) = (w[8 * k + j], values(k)[level as usize]);
                sum_qx += w * q * x[8 * k + j];
                sum_q2 += w * q * q;
            }
        }
        if sum_qx > 0.0 && sum_q2 > 0.0 {
            scale = sum_qx / sum_q2;
        }
    }
    (scale, points)
}

fn largest(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// The best split of a run so far: scale, score, the two cuts and which way each half moves.
struct Split {
    scale: f32,
    score: f32,
    cuts: Option<(usize, usize)>,
    way: usize,
}
impl Split {
    fn offer(&mut self, sum_qx: f32, sum_q2: f32, cuts: (usize, usize), way: usize) {
        if sum_q2 > 0.0 && sum_qx * sum_qx > self.score * sum_q2 {
            self.scale = sum_qx / sum_q2;
            self.score = self.scale * sum_qx;
            (self.cuts, self.way) = (Some(cuts), way);
        }
    }
}

fn iq1_s(x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let sum: f32 = x.iter().fold(0.0, |s, v| s + v * v);
    let sigma2 = 2.0 * sum / 256.0;
    let (mut scales, mut down) = ([0.0f32; 8], [false; 8]);
    for (r, x) in x.as_chunks::<32>().0.iter().enumerate() {
        let w: [f32; 32] = weigh(x, importance.map(|q| &q[r * 32..]), sigma2, |v| v * v);
        let max = largest(x);
        if max < 1e-12 {
            continue;
        }
        // With three values, the best split of the sorted elements is found by trying all.
        let order = order::<32>(x);
        let (mut sx, mut sw) = ([0.0f32; 33], [0.0f32; 33]);
        for (j, &i) in order.iter().enumerate() {
            sx[j + 1] = sx[j] + w[i] * x[i];
            sw[j + 1] = sw[j] + w[i];
        }
        let mut best = Split {
            scale: max,
            score: -f32::MAX,
            cuts: None,
            way: 0,
        };
        for a in 0..=32 {
            for b in a..=32 {
                for (way, v) in [UP, DOWN].iter().enumerate() {
                    let qx = sx[a] * v[0] + (sx[b] - sx[a]) * v[1] + (sx[32] - sx[b]) * v[2];
                    let q2 = sw[a] * v[0] * v[0]
                        + (sw[b] - sw[a]) * v[1] * v[1]
                        + (sw[32] - sw[b]) * v[2] * v[2];
                    best.offer(qx, q2, (a, b), way);
                }
            }
        }
        let Some(cuts) = best.cuts else { continue };
        let flip = best.scale < 0.0;
        let levels = cut(&order, cuts, flip);
        down[r] = (best.way == 1) != flip;
        let values = if down[r] { &DOWN } else { &UP };
        let (scale, points) = snap_ternary(x, &w, &levels, best.scale.abs(), |_| values);
        let mut high = 0;
        for (k, &p) in points.iter().enumerate() {
            out[2 + 4 * r + k] = p as u8;
            high |= (p >> 8) << (3 * k);
        }
        out[34 + 2 * r..][..2].copy_from_slice(&high.to_le_bytes());
        scales[r] = scale;
    }
    let max = scales.iter().fold(0.0f32, |m, &s| m.max(s));
    if max == 0.0 {
        return;
    }
    let d = max / 15.0;
    put_half(out, 0, d * 1.125);
    let id = 1.0 / d;
    for (r, scale) in scales.iter().enumerate() {
        let l = odd_level(id * scale, 7) as u8 | (down[r] as u8) << 3;
        out[35 + 2 * r] |= l << 4;
    }
}

fn iq1_m(x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    let sum: f32 = x.iter().fold(0.0, |s, v| s + v * v);
    let sigma2 = 2.0 * sum / 256.0;
    let weights = |r: usize| -> [f32; 16] {
        let importance = importance.map(|q| &q[r * 16..]);
        weigh(&x[r * 16..], importance, sigma2, |v| v * v)
    };
    // Bit 1 of a way: the first half moves down. Bit 0: the second one does.
    let values = |way: usize, k: usize| if way >> (1 - k) & 1 == 0 { &UP } else { &DOWN };
    let (mut scales, mut ways) = ([0.0f32; 16], [0usize; 16]);
    for (r, x) in x.as_chunks::<16>().0.iter().enumerate() {
        let w = weights(r);
        let max = largest(x);
        if max < 1e-7 {
            continue;
        }
        let order = order::<16>(x);
        // Sums over the elements of each half, in the order of the whole run.
        let (mut sx, mut sw) = ([[0.0f32; 17]; 2], [[0.0f32; 17]; 2]);
        for (j, &i) in order.iter().enumerate() {
            let h = i / 8;
            sx[h][j + 1] = sx[h][j] + w[i] * x[i];
            sx[1 - h][j + 1] = sx[1 - h][j];
            sw[h][j + 1] = sw[h][j] + w[i];
            sw[1 - h][j + 1] = sw[1 - h][j];
        }
        let mut best = Split {
            scale: max,
            score: -f32::MAX,
            cuts: None,
            way: 0,
        };
        for a in 0..=16 {
            for b in a..=16 {
                // By half, moved up and down. Values are 1 apart, which leaves three terms.
                let (mut qx, mut q2) = ([[0.0f32; 2]; 2], [[0.0f32; 2]; 2]);
                for h in 0..2 {
                    for (m, v) in [UP, DOWN].iter().enumerate() {
                        qx[h][m] = sx[h][16] * v[2] - (sx[h][a] + sx[h][b]);
                        q2[h][m] = sw[h][16] * v[2] * v[2]
                            + sw[h][a] * (v[0] * v[0] - v[1] * v[1])
                            + sw[h][b] * (v[1] * v[1] - v[2] * v[2]);
                    }
                }
                for way in 0..4 {
                    let (first, second) = (way >> 1, way & 1);
                    let sum_qx = qx[0][first] + qx[1][second];
                    best.offer(sum_qx, q2[0][first] + q2[1][second], (a, b), way);
                }
            }
        }
        let Some(cuts) = best.cuts else { continue };
        let flip = best.scale < 0.0;
        let levels = cut(&order, cuts, flip);
        ways[r] = if flip { 3 - best.way } else { best.way };
        let (scale, points) =
            snap_ternary(x, &w, &levels, best.scale.abs(), |k| values(ways[r], k));
        out[2 * r] = points[0] as u8;
        out[2 * r + 1] = points[1] as u8;
        out[32 + r] = (points[0] >> 8 | points[1] >> 8 << 4) as u8;
        scales[r] = scale;
    }
    let max = scales.iter().fold(0.0f32, |m, &s| m.max(s));
    if max == 0.0 {
        return;
    }
    let mut d = max / 15.0;
    let id = 1.0 / d;
    let mut packed = [0u16; 4];
    let (mut sum_qx, mut sum_q2) = (0.0f32, 0.0f32);
    for (r, scale) in scales.iter().enumerate() {
        let l = odd_level(id * scale, 7);
        packed[r / 4] |= (l as u16) << (3 * (r % 4));
        let (w, high) = (weights(r), out[32 + r] as usize);
        for k in 0..2 {
            let point = out[2 * r + k] as usize | (high >> (4 * k) & 7) << 8;
            for (j, &level) in grid8(DType::IQ1_M).points[point].iter().enumerate() {
                let q = values(ways[r], k)[level as usize] * (2 * l + 1) as f32;
                sum_qx += w[8 * k + j] * q * x[r * 16 + 8 * k + j];
                sum_q2 += w[8 * k + j] * q * q;
            }
        }
        out[32 + r] |= ((ways[r] >> 1) << 3 | (ways[r] & 1) << 7) as u8;
    }
    if sum_q2 > 0.0 {
        d = sum_qx / sum_q2;
    }
    let mut half = [0; 2];
    put_half(&mut half, 0, d * 1.1125);
    let half = u16::from_le_bytes(half);
    for (i, sc) in packed.iter_mut().enumerate() {
        *sc |= (half >> (4 * i) & 15) << 12;
        out[48 + 2 * i..][..2].copy_from_slice(&sc.to_le_bytes());
    }
}

/// Encodes a block of 256 values into zeroed bytes.
pub(super) fn quantize(dtype: DType, x: &[f32], importance: Option<&[f32]>, out: &mut [u8]) {
    match dtype {
        DType::IQ2_XXS => signed::<8, 32>(grid8(dtype), dtype, x, importance, out),
        DType::IQ2_XS | DType::IQ2_S => signed::<8, 16>(grid8(dtype), dtype, x, importance, out),
        DType::IQ3_XXS | DType::IQ3_S => signed::<4, 32>(grid4(dtype), dtype, x, importance, out),
        DType::IQ1_S => iq1_s(x, importance, out),
        _ => iq1_m(x, importance, out),
    }
}
