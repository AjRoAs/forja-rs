//! Products and convolutions of 8-bit codes on the CPU, added up in 32-bit integers.
//!
//! Both are the same product: outputs by positions, where a position is a row of activations or a
//! window of an image. Positions are packed 32 at a time, with 4 consecutive values of each one
//! side by side, which is what `vpdpbusd` multiplies and adds in one instruction. Activations are
//! unsigned there, so signed ones are moved by 128 along with their zero point.
//!
//! Zero points come out of the sum: `S (x - zx)(w - zw) = S xw - zx S w - zw S x + k zx zw`.

use std::prelude::v1::*;
use super::cpu::Ptr;
use super::simd::widest_fma;
use super::threads;
use std::borrow::Cow;

/// Positions of a block.
const P: usize = 32;
/// Products with fewer multiplications run on the calling thread.
const SERIAL: usize = 1 << 18;
/// More terms than this could overflow a sum.
pub(crate) const MAX_TERMS: usize = 1 << 15;

/// 8-bit codes, as bytes.
#[derive(Clone, Copy)]
pub(crate) struct Codes<'a> {
    pub bytes: &'a [u8],
    pub signed: bool,
}

/// What becomes of a sum `s` of output `o` at position `p`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Output {
    /// `s`.
    I32,
    /// `s * scale[o] * x_scale[p]`.
    F32,
    /// `s * scale[o]` rounded to nearest even, plus `zero`, saturated to 8 bits.
    Codes { signed: bool, zero: i32 },
}

impl Output {
    fn bytes(self) -> usize {
        match self {
            Output::Codes { .. } => 1,
            _ => 4,
        }
    }
    /// Words that `len` values take.
    fn words(self, len: usize) -> usize {
        (len * self.bytes()).div_ceil(4)
    }
}

/// The weights of a product or convolution, one row of `k` codes per output.
pub(crate) struct Weights<'a> {
    pub codes: Codes<'a>,
    /// One per output, or one for all.
    pub zero: &'a [i32],
    /// The same, if the output has a scale.
    pub scale: &'a [f32],
    /// Added to each sum: one per output, or empty.
    pub bias: &'a [i32],
}

/// The geometry of a convolution of `[n, c, h, w]` by `[out, c / groups, kh, kw]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Image {
    pub n: usize,
    pub c: usize,
    pub size: [usize; 2],
    pub out: usize,
    pub groups: usize,
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// Before the first row and column. What lies outside of the image is the zero point.
    pub before: [usize; 2],
    /// Rows and columns of the output.
    pub windows: [usize; 2],
}

/// Codes moved to the range of the other sign.
fn flipped(codes: Codes<'_>, signed: bool) -> Cow<'_, [u8]> {
    if codes.signed == signed {
        return Cow::Borrowed(codes.bytes);
    }
    Cow::Owned(codes.bytes.iter().map(|b| b ^ 0x80).collect())
}

/// What the blocks of a product share.
struct Job<'a> {
    k: usize,
    /// Signed, `k` per output.
    weights: &'a [i8],
    sums: Vec<i32>,
    zero: Vec<i32>,
    scale: Vec<f32>,
    bias: &'a [i32],
    output: Output,
    out: Ptr<u8>,
}

/// Some positions, at most [`P`], and where their results go: that of output `o` at position `p`
/// is number `start + o * per_output + p * per_position`.
struct Block<'a> {
    x: Layout<'a>,
    count: usize,
    zero: [i32; P],
    scale: [f32; P],
    /// Sums of the codes of each position. Only where a weight has a zero point.
    sums: [i32; P],
    start: usize,
    per_output: usize,
    per_position: usize,
}

#[derive(Clone, Copy)]
enum Layout<'a> {
    /// For every 4 values along `k`, padded with zeros, the 4 of each of [`P`] positions.
    Packed(&'a [u8]),
    /// `k` values after another for each position.
    Rows(&'a [u8]),
}

impl<'a> Job<'a> {
    fn new(
        k: usize,
        outputs: usize,
        w: &Weights<'a>,
        codes: &'a [u8],
        output: Output,
        out: Ptr<u8>,
    ) -> Job<'a> {
        assert!(codes.len() >= outputs * k && k <= MAX_TERMS);
        assert!(w.bias.is_empty() || w.bias.len() == outputs);
        // Unsigned weights were moved by 128, and their zero points move with them.
        let shift = if w.codes.signed { 0 } else { 128 };
        let one = |v: &[i32], o: usize| v[if v.len() == 1 { 0 } else { o }];
        let weights: &[i8] = bytemuck::cast_slice(codes);
        let scale = match output {
            Output::I32 => vec![1.0; outputs],
            _ if w.scale.len() == 1 => vec![w.scale[0]; outputs],
            _ => w.scale.to_vec(),
        };
        assert_eq!(scale.len(), outputs);
        let sum = |row: &[i8]| row.iter().map(|&v| v as i32).sum::<i32>();
        Job {
            k,
            weights,
            sums: (0..outputs).map(|o| sum(&weights[o * k..][..k])).collect(),
            zero: (0..outputs).map(|o| one(w.zero, o) - shift).collect(),
            scale,
            bias: w.bias,
            output,
            out,
        }
    }

    fn has_zeros(&self) -> bool {
        self.zero.iter().any(|&z| z != 0)
    }

    /// Outputs `lo..hi` of a block.
    fn run(&self, b: &Block, lo: usize, hi: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
            fn vnni(j: &Job, b: &Block, lo: usize, hi: usize) {
                rows::<true>(j, b, lo, hi)
            }
            #[target_feature(enable = "avx2,fma")]
            fn avx2(j: &Job, b: &Block, lo: usize, hi: usize) {
                rows::<false>(j, b, lo, hi)
            }
            if has_vnni() {
                // SAFETY: the CPU has the instruction set.
                return unsafe { vnni(self, b, lo, hi) };
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: as above.
                return unsafe { avx2(self, b, lo, hi) };
            }
        }
        rows::<false>(self, b, lo, hi)
    }
}

#[cfg(target_arch = "x86_64")]
fn has_vnni() -> bool {
    // The tests compare the two paths.
    #[cfg(test)]
    if PLAIN.get() {
        return false;
    }
    is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq")
}

#[cfg(test)]
thread_local!(static PLAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

/// `VNNI` only where the caller is compiled for it.
#[inline(always)]
fn rows<const VNNI: bool>(j: &Job, b: &Block, lo: usize, hi: usize) {
    let mut o = lo;
    while o < hi {
        let mut sums = [[0i32; P]; 12];
        let done = match hi - o {
            12.. => {
                products::<VNNI, 12>(j, b, o, (&mut sums[..]).try_into().unwrap());
                12
            }
            4.. => {
                products::<VNNI, 4>(j, b, o, (&mut sums[..4]).try_into().unwrap());
                4
            }
            _ => {
                products::<VNNI, 1>(j, b, o, (&mut sums[..1]).try_into().unwrap());
                1
            }
        };
        for (i, sums) in sums[..done].iter().enumerate() {
            finish(j, b, o + i, sums);
        }
        o += done;
    }
}

/// Sums of the products of outputs `o..o + R` with the codes as they are.
#[inline(always)]
fn products<const VNNI: bool, const R: usize>(
    j: &Job,
    b: &Block,
    o: usize,
    out: &mut [[i32; P]; R],
) {
    let w = &j.weights[o * j.k..(o + R) * j.k];
    match b.x {
        Layout::Packed(x) => {
            assert!(x.len() >= j.k.div_ceil(4) * 4 * P);
            #[cfg(target_arch = "x86_64")]
            if VNNI {
                // SAFETY: the caller has the instruction set, and the lengths are checked above.
                return unsafe {
                    if b.count <= P / 2 {
                        x86::packed::<R, 1>(x, w, j.k, out)
                    } else {
                        x86::packed::<R, 2>(x, w, j.k, out)
                    }
                };
            }
            for (g, x) in x
                .as_chunks::<{ 4 * P }>()
                .0
                .iter()
                .take(j.k.div_ceil(4))
                .enumerate()
            {
                for (r, out) in out.iter_mut().enumerate() {
                    let w = four(&w[r * j.k..][..j.k], g).map(i32::from);
                    for (s, x) in out.iter_mut().zip(x.as_chunks::<4>().0) {
                        *s += x[0] as i32 * w[0]
                            + x[1] as i32 * w[1]
                            + x[2] as i32 * w[2]
                            + x[3] as i32 * w[3];
                    }
                }
            }
        }
        Layout::Rows(x) => {
            for (p, x) in x.chunks_exact(j.k.max(1)).take(b.count).enumerate() {
                #[cfg(target_arch = "x86_64")]
                if VNNI {
                    // SAFETY: as above.
                    let sums = unsafe { x86::rows::<R>(x, w) };
                    (0..R).for_each(|r| out[r][p] = sums[r]);
                    continue;
                }
                for (r, out) in out.iter_mut().enumerate() {
                    let w = &w[r * j.k..][..j.k];
                    out[p] = x.iter().zip(w).map(|(&x, &w)| x as i32 * w as i32).sum();
                }
            }
        }
    }
}

/// Values `4 g..4 g + 4` of a row, zeros past its end.
#[inline(always)]
fn four(w: &[i8], g: usize) -> [i8; 4] {
    match w.get(4 * g..4 * g + 4) {
        Some(w) => [w[0], w[1], w[2], w[3]],
        None => std::array::from_fn(|i| w.get(4 * g + i).copied().unwrap_or(0)),
    }
}

/// Takes the zero points out of the sums of output `o` and stores its results.
#[inline(always)]
fn finish(j: &Job, b: &Block, o: usize, sums: &[i32; P]) {
    let (of_weights, zero) = (j.sums[o], j.zero[o]);
    let bias = j.bias.get(o).copied().unwrap_or(0);
    let k = j.k as i32;
    let mut s = [0i32; P];
    for p in 0..P {
        let moved = b.zero[p].wrapping_mul((k.wrapping_mul(zero)).wrapping_sub(of_weights));
        s[p] = sums[p]
            .wrapping_add(moved)
            .wrapping_sub(zero.wrapping_mul(b.sums[p]))
            .wrapping_add(bias);
    }
    let scale = j.scale[o];
    let at = |p: usize| b.start + o * b.per_output + p * b.per_position;
    match j.output {
        Output::Codes { signed, zero } => {
            let (lo, hi) = if signed { (-128, 127) } else { (0, 255) };
            let (lo, hi) = ((lo - zero) as f32, (hi - zero) as f32);
            let mut q = [0u8; P];
            for p in 0..P {
                // `max` and `min` leave a number even if the scale is NaN.
                let v = (s[p] as f32 * scale).max(lo).min(hi).round_ties_even();
                // SAFETY: a number of at most 9 bits.
                q[p] = (unsafe { v.to_int_unchecked::<i32>() } + zero) as u8;
            }
            store(j, &q, b, at);
        }
        Output::F32 => {
            let mut v = [0f32; P];
            for p in 0..P {
                v[p] = s[p] as f32 * (scale * b.scale[p]);
            }
            store(j, &v, b, at);
        }
        Output::I32 => store(j, &s, b, at),
    }
}

/// Writes the first values of `v`, one per position.
#[inline(always)]
fn store<T: Copy>(j: &Job, v: &[T; P], b: &Block, at: impl Fn(usize) -> usize) {
    let out = j.out.get().cast::<T>();
    // SAFETY: the drivers size the output for every output and position, and no two blocks share
    // a position and an output.
    unsafe {
        if b.per_position == 1 && b.count == P {
            out.add(at(0)).cast::<[T; P]>().write_unaligned(*v);
        } else if b.per_position == 1 {
            std::ptr::copy_nonoverlapping(v.as_ptr(), out.add(at(0)), b.count);
        } else {
            for (p, &v) in v[..b.count].iter().enumerate() {
                out.add(at(p)).write(v);
            }
        }
    }
}

/// Loops go by index and without closures: iterators that are compiled apart lose the instruction
/// set of the caller, and each step becomes a call.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
mod x86 {
    use super::{P, Run};
    use std::arch::x86_64::*;

    /// The windows of `runs` as [`Layout::Packed`](super::Layout): value `l` from `x[offsets[l]]`
    /// on and `stride` apart.
    ///
    /// # Safety
    /// Needs AVX-512 with VNNI, a stride of 1 or 2, `4 * P` values of `out` for every 4 offsets and `x`
    /// with every value that the windows read, and one more if the stride is 2.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
    pub unsafe fn pack(x: &[u8], offsets: &[usize], runs: &[Run], stride: usize, out: &mut [u8]) {
        unsafe {
            // Loads begin before the run, so that its values fall in their places. What the mask
            // leaves out is not read.
            let mut masks = [0u32; P];
            for i in 0..runs.len() {
                masks[i] = (u32::MAX >> (P - runs[i].len)) << runs[i].at;
            }
            let k = offsets.len();
            for g in 0..k.div_ceil(4) {
                let mut v = [_mm256_setzero_si256(); 4];
                for i in 0..4.min(k - 4 * g) {
                    let x = x.as_ptr().add(offsets[4 * g + i]);
                    for r in 0..runs.len() {
                        let (r, m) = (&runs[r], masks[r]);
                        let x = x.wrapping_add(r.from).wrapping_sub(r.at * stride);
                        v[i] = if stride == 1 {
                            _mm256_mask_loadu_epi8(v[i], m, x.cast())
                        } else {
                            _mm512_mask_cvtepi16_epi8(
                                v[i],
                                m,
                                _mm512_maskz_loadu_epi16(m, x.cast()),
                            )
                        };
                    }
                }
                let (ab, cd) = (
                    _mm256_unpacklo_epi8(v[0], v[1]),
                    _mm256_unpacklo_epi8(v[2], v[3]),
                );
                let (ef, gh) = (
                    _mm256_unpackhi_epi8(v[0], v[1]),
                    _mm256_unpackhi_epi8(v[2], v[3]),
                );
                let low = _mm512_castsi256_si512(_mm256_unpacklo_epi16(ab, cd));
                let low = _mm512_inserti64x4::<1>(low, _mm256_unpackhi_epi16(ab, cd));
                let high = _mm512_castsi256_si512(_mm256_unpacklo_epi16(ef, gh));
                let high = _mm512_inserti64x4::<1>(high, _mm256_unpackhi_epi16(ef, gh));
                let out = out.as_mut_ptr().add(g * 4 * P);
                _mm512_storeu_si512(out.cast(), _mm512_shuffle_i32x4::<0b10_00_10_00>(low, high));
                _mm512_storeu_si512(
                    out.add(64).cast(),
                    _mm512_shuffle_i32x4::<0b11_01_11_01>(low, high),
                );
            }
        }
    }

    /// Products of packed positions, `V` registers of 16.
    ///
    /// # Safety
    /// Needs AVX-512 with VNNI, `x` of `ceil(k / 4) * 4 * P` values and `w` of `R * k`.
    #[inline(always)]
    pub unsafe fn packed<const R: usize, const V: usize>(
        x: &[u8],
        w: &[i8],
        k: usize,
        out: &mut [[i32; P]; R],
    ) {
        unsafe {
            let mut sums = [[_mm512_setzero_si512(); V]; R];
            let (x, w) = (x.as_ptr(), w.as_ptr());
            for g in 0..k / 4 {
                for (r, sums) in sums.iter_mut().enumerate() {
                    let four =
                        _mm512_set1_epi32(w.add(r * k + 4 * g).cast::<i32>().read_unaligned());
                    for (v, sum) in sums.iter_mut().enumerate() {
                        let x = _mm512_loadu_si512(x.add(g * 4 * P + v * 64).cast());
                        *sum = _mm512_dpbusd_epi32(*sum, x, four);
                    }
                }
            }
            if !k.is_multiple_of(4) {
                let g = k / 4;
                for (r, sums) in sums.iter_mut().enumerate() {
                    let mut four = [0i8; 4];
                    for (i, f) in four.iter_mut().enumerate().take(k % 4) {
                        *f = *w.add(r * k + 4 * g + i);
                    }
                    let four = _mm512_set1_epi32(bytemuck::cast(four));
                    for (v, sum) in sums.iter_mut().enumerate() {
                        let x = _mm512_loadu_si512(x.add(g * 4 * P + v * 64).cast());
                        *sum = _mm512_dpbusd_epi32(*sum, x, four);
                    }
                }
            }
            for r in 0..R {
                for v in 0..V {
                    _mm512_storeu_si512(out[r].as_mut_ptr().add(v * 16).cast(), sums[r][v]);
                }
            }
        }
    }

    /// Sums of [`P`] windows, `stride` values apart from `x` on, by a kernel with rows of `fours`
    /// groups of 4 values. Its rows are `line` values apart in the image, and its columns
    /// `dilation`.
    ///
    /// # Safety
    /// Needs AVX-512 with VNNI, `3 * (stride + dilation) < 16` and 16 readable values from each one
    /// of the windows on.
    #[inline(always)]
    pub unsafe fn windows(
        x: *const u8,
        line: usize,
        [stride, dilation]: [usize; 2],
        w: &[i32],
        fours: usize,
        out: &mut [i32; P],
    ) {
        unsafe {
            // Each lane has 4 windows of 4 values, within 16 consecutive ones.
            let mut from = [0u8; 16];
            for (i, f) in from.iter_mut().enumerate() {
                *f = (i / 4 * stride + i % 4 * dilation) as u8;
            }
            let from = _mm512_broadcast_i32x4(_mm_loadu_si128(from.as_ptr().cast()));
            let mut sums = [_mm512_setzero_si512(); P / 16];
            for (y, w) in w.chunks_exact(fours).enumerate() {
                for (g, &four) in w.iter().enumerate() {
                    let four = _mm512_set1_epi32(four);
                    let x = x.add(y * line + 4 * g * dilation);
                    for (v, sum) in sums.iter_mut().enumerate() {
                        let x = x.add(v * 16 * stride);
                        let lanes = _mm512_castsi128_si512(_mm_loadu_si128(x.cast()));
                        let lanes = _mm512_inserti32x4::<1>(
                            lanes,
                            _mm_loadu_si128(x.add(4 * stride).cast()),
                        );
                        let lanes = _mm512_inserti32x4::<2>(
                            lanes,
                            _mm_loadu_si128(x.add(8 * stride).cast()),
                        );
                        let lanes = _mm512_inserti32x4::<3>(
                            lanes,
                            _mm_loadu_si128(x.add(12 * stride).cast()),
                        );
                        *sum = _mm512_dpbusd_epi32(*sum, _mm512_shuffle_epi8(lanes, from), four);
                    }
                }
            }
            for (v, &sum) in sums.iter().enumerate() {
                _mm512_storeu_si512(out.as_mut_ptr().add(v * 16).cast(), sum);
            }
        }
    }

    /// Products of one position with `R` rows of weights.
    ///
    /// # Safety
    /// Needs AVX-512 with VNNI and `w` of `R` rows as long as `x`.
    #[inline(always)]
    pub unsafe fn rows<const R: usize>(x: &[u8], w: &[i8]) -> [i32; R] {
        let k = x.len();
        debug_assert!(w.len() >= R * k);
        unsafe {
            let mut sums = [_mm512_setzero_si512(); R];
            let (x, w) = (x.as_ptr(), w.as_ptr());
            for at in (0..k / 64 * 64).step_by(64) {
                let x = _mm512_loadu_si512(x.add(at).cast());
                for (r, sum) in sums.iter_mut().enumerate() {
                    *sum =
                        _mm512_dpbusd_epi32(*sum, x, _mm512_loadu_si512(w.add(r * k + at).cast()));
                }
            }
            if !k.is_multiple_of(64) {
                let (at, mask) = (k / 64 * 64, (1u64 << (k % 64)) - 1);
                let x = _mm512_maskz_loadu_epi8(mask, x.add(at).cast());
                for (r, sum) in sums.iter_mut().enumerate() {
                    let w = _mm512_maskz_loadu_epi8(mask, w.add(r * k + at).cast());
                    *sum = _mm512_dpbusd_epi32(*sum, x, w);
                }
            }
            let mut out = [0; R];
            for r in 0..R {
                out[r] = _mm512_reduce_add_epi32(sums[r]);
            }
            out
        }
    }
}

/// `X W^T` for `[m, k]` activations, with a zero point and a scale per row or one for all, and
/// `[n, k]` weights: `[m, n]` results, in words.
pub(crate) fn product(
    x: Codes,
    x_zero: &[i32],
    x_scale: &[f32],
    w: &Weights,
    [m, k, n]: [usize; 3],
    output: Output,
) -> Vec<u32> {
    let mut out = vec![0u32; output.words(m * n)];
    if out.is_empty() {
        return out;
    }
    let shift = if x.signed { 128 } else { 0 };
    let (x, codes) = (flipped(x, false), flipped(w.codes, true));
    assert!(x.len() >= m * k);
    let job = Job::new(k, n, w, &codes, output, Ptr(out.as_mut_ptr().cast()));
    let zeros = job.has_zeros();
    // Few rows are not worth packing.
    let packed = m >= 4;
    let blocks = m.div_ceil(P);
    let work = m * n * k;
    // Outputs of a task: all, unless there are too few blocks for the threads.
    let parts = if work < SERIAL || blocks >= 16 {
        1
    } else {
        (work / (SERIAL / 2))
            .min(n.div_ceil(12))
            .min(64 / blocks)
            .max(1)
    };
    let each = n.div_ceil(parts).next_multiple_of(12);
    let pick = |v: usize, len: usize| if len == 1 { 0 } else { v };
    let block = |memory: &mut Vec<u8>, t: usize| {
        let (at, part) = (t / parts * P, t % parts);
        let (lo, hi) = ((part * each).min(n), ((part + 1) * each).min(n));
        if lo == hi {
            return;
        }
        let count = (m - at).min(P);
        let rows = &x[at * k..(at + count) * k];
        let mut b = Block {
            x: Layout::Rows(rows),
            count,
            zero: [0; P],
            scale: [0.0; P],
            sums: [0; P],
            start: at * n,
            per_output: 1,
            per_position: n,
        };
        for p in 0..count {
            b.zero[p] = x_zero[pick(at + p, x_zero.len())] + shift;
            b.scale[p] = x_scale[pick(at + p, x_scale.len())];
            if zeros {
                b.sums[p] = rows[p * k..][..k].iter().map(|&v| v as i32).sum();
            }
        }
        if packed {
            pack_rows(rows, k, memory);
            b.x = Layout::Packed(memory);
        }
        job.run(&b, lo, hi);
    };
    let tasks = blocks * parts;
    if work < SERIAL {
        let mut memory = Vec::new();
        (0..tasks).for_each(|t| block(&mut memory, t));
    } else {
        threads::run_with(tasks, Vec::new, block);
    }
    out
}

/// At most [`P`] rows of `k` codes as [`Layout::Packed`].
fn pack_rows(rows: &[u8], k: usize, out: &mut Vec<u8>) {
    out.clear();
    out.resize(k.div_ceil(4) * 4 * P, 0);
    for (p, row) in rows.chunks_exact(k.max(1)).enumerate() {
        let (fours, rest) = row.as_chunks::<4>();
        for (g, four) in fours.iter().enumerate() {
            out[(g * P + p) * 4..][..4].copy_from_slice(four);
        }
        if !rest.is_empty() {
            out[(fours.len() * P + p) * 4..][..rest.len()].copy_from_slice(rest);
        }
    }
}

/// The convolution of `[n, c, h, w]` codes: `[n, out, rows, columns]` results, in words. One zero
/// point for the whole image, and its scale is part of that of the weights.
pub(crate) fn convolution(
    x: Codes,
    x_zero: i32,
    w: &Weights,
    mut g: Image,
    output: Output,
) -> Vec<u32> {
    if g.kernel == [1, 1] && g.stride == [1, 1] && g.before == [0, 0] && g.windows == g.size {
        // Every pixel on its own: one long row packs best.
        g.size = [1, g.size[0] * g.size[1]];
        g.windows = g.size;
    }
    if g.groups == g.c && g.c > 1 && 3 * (g.stride[1] + g.dilation[1]) < 16 {
        return depthwise(x, x_zero, w, &g, output);
    }
    let positions = g.windows[0] * g.windows[1];
    let (per_group, k) = (g.out / g.groups, g.c / g.groups * g.kernel[0] * g.kernel[1]);
    let mut out = vec![0u32; output.words(g.n * g.out * positions)];
    if out.is_empty() {
        return out;
    }
    let shift = if x.signed { 128 } else { 0 };
    let (x, codes) = (flipped(x, false), flipped(w.codes, true));
    let zero = x_zero + shift;
    assert!(x.len() >= g.n * g.c * g.size[0] * g.size[1] && (0..=255).contains(&zero));
    let x = bordered(x, &mut g, zero as u8);
    let image = g.c * g.size[0] * g.size[1];
    let job = Job::new(k, g.out, w, &codes, output, Ptr(out.as_mut_ptr().cast()));
    let zeros = job.has_zeros();
    // A group of one output and one input channel is little work: a task takes several.
    let blocks = positions.div_ceil(P);
    let work = g.n * g.out * k * positions;
    let units = g.n * g.groups * blocks;
    let parts = if work < SERIAL || units >= 16 {
        1
    } else {
        (work / (SERIAL / 2))
            .min(per_group.div_ceil(12))
            .min(64 / units)
            .max(1)
    };
    let each = per_group.div_ceil(parts).next_multiple_of(12);
    let offsets: Vec<usize> = (0..k)
        .map(|l| {
            let [kh, kw] = g.kernel;
            let (channel, ky, kx) = (l / (kh * kw), l / kw % kh, l % kw);
            (channel * g.size[0] + ky * g.dilation[0]) * g.size[1] + kx * g.dilation[1]
        })
        .collect();
    let unit = |memory: &mut Vec<u8>, t: usize| {
        let (u, part) = (t / parts, t % parts);
        let (lo, hi) = (
            (part * each).min(per_group),
            ((part + 1) * each).min(per_group),
        );
        if lo == hi {
            return;
        }
        let (i, group, at) = (
            u / (g.groups * blocks),
            u / blocks % g.groups,
            u % blocks * P,
        );
        let count = (positions - at).min(P);
        let channels = g.c / g.groups;
        let plane = g.size[0] * g.size[1];
        let x = &x[i * image + group * channels * plane..][..channels * plane];
        pack(x, &g, &offsets, at, count, memory);
        let mut b = Block {
            x: Layout::Packed(memory),
            count,
            zero: [zero; P],
            scale: [1.0; P],
            sums: [0; P],
            start: i * g.out * positions + at,
            per_output: positions,
            per_position: 1,
        };
        if zeros {
            for four in memory.as_chunks::<{ 4 * P }>().0 {
                for (s, v) in b.sums.iter_mut().zip(four.as_chunks::<4>().0) {
                    *s += v.iter().map(|&v| v as i32).sum::<i32>();
                }
            }
        }
        job.run(&b, group * per_group + lo, group * per_group + hi);
    };
    let tasks = units * parts;
    if work < SERIAL {
        let mut memory = Vec::new();
        (0..tasks).for_each(|t| unit(&mut memory, t));
        return out;
    }
    // Tasks of at least some 20 us.
    let run = (SERIAL / 2).div_ceil((work / tasks).max(1)).min(tasks);
    threads::run_with(tasks.div_ceil(run), Vec::new, |memory, r| {
        (r * run..((r + 1) * run).min(tasks)).for_each(|t| unit(memory, t));
    });
    out
}

/// Rows of an image with its borders, where windows are read without checks.
struct Padded<'a> {
    values: &'a [u8],
    width: usize,
}

/// [`convolution`] with one input channel per group. Packing windows for a single output costs more
/// than their products, so they are read where they are.
fn depthwise(x: Codes, x_zero: i32, w: &Weights, g: &Image, output: Output) -> Vec<u32> {
    let [rows, columns] = g.windows;
    let positions = rows * columns;
    let (per_group, k) = (g.out / g.groups, g.kernel[0] * g.kernel[1]);
    let mut out = vec![0u32; output.words(g.n * g.out * positions)];
    if out.is_empty() {
        return out;
    }
    let shift = if x.signed { 128 } else { 0 };
    let (x, codes) = (flipped(x, false), flipped(w.codes, true));
    let zero = x_zero + shift;
    let plane = g.size[0] * g.size[1];
    assert!(x.len() >= g.n * g.c * plane && (0..=255).contains(&zero));
    let job = Job::new(k, g.out, w, &codes, output, Ptr(out.as_mut_ptr().cast()));
    // Columns that the windows of a row reach, and what a load may read after them.
    let reach = |d: usize, windows: usize| {
        (windows - 1) * g.stride[d] + (g.kernel[d] - 1) * g.dilation[d] + 1
    };
    let width = reach(1, columns.next_multiple_of(P)) + 16;
    let units = g.n * g.groups;
    let work = g.n * g.out * k * positions;
    // Tasks are channels, or some rows of one if there are few.
    let parts = if work < SERIAL {
        1
    } else {
        (work / (SERIAL / 2))
            .div_ceil(units)
            .min(64usize.div_ceil(units))
            .min(rows)
    };
    let each = rows.div_ceil(parts);
    let unit = |memory: &mut Vec<u8>, t: usize| {
        let (u, part) = (t / parts, t % parts);
        let (lo, hi) = ((part * each).min(rows), ((part + 1) * each).min(rows));
        if lo == hi {
            return;
        }
        let x = &x[u * plane..][..plane];
        let height = reach(0, hi - lo);
        memory.clear();
        memory.resize(height * width, zero as u8);
        for (y, to) in memory.chunks_exact_mut(width).enumerate() {
            let from = (lo * g.stride[0] + y).wrapping_sub(g.before[0]);
            if from < g.size[0] && g.before[1] < width {
                let len = g.size[1].min(width - g.before[1]);
                to[g.before[1]..][..len].copy_from_slice(&x[from * g.size[1]..][..len]);
            }
        }
        let x = Padded {
            values: memory,
            width,
        };
        let (i, group) = (u / g.groups, u % g.groups);
        for o in group * per_group..(group + 1) * per_group {
            let start = (i * g.out + o) * positions;
            job.slide(&x, g, zero, o, lo..hi, start);
        }
    };
    let tasks = units * parts;
    if work < SERIAL {
        let mut memory = Vec::new();
        (0..tasks).for_each(|t| unit(&mut memory, t));
        return out;
    }
    let run = (SERIAL / 2).div_ceil((work / tasks).max(1)).min(tasks);
    threads::run_with(tasks.div_ceil(run), Vec::new, |memory, r| {
        (r * run..((r + 1) * run).min(tasks)).for_each(|t| unit(memory, t));
    });
    out
}

impl Job<'_> {
    /// Rows `rows` of output `o`, whose results begin at `start`, over a channel padded from the
    /// first row of the first window.
    fn slide(
        &self,
        x: &Padded,
        g: &Image,
        zero: i32,
        o: usize,
        rows: std::ops::Range<usize>,
        start: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
            fn vnni(
                j: &Job,
                x: &Padded,
                g: &Image,
                zero: i32,
                o: usize,
                rows: std::ops::Range<usize>,
                start: usize,
            ) {
                slide_rows::<true>(j, x, g, zero, o, rows, start)
            }
            #[target_feature(enable = "avx2,fma")]
            fn avx2(
                j: &Job,
                x: &Padded,
                g: &Image,
                zero: i32,
                o: usize,
                rows: std::ops::Range<usize>,
                start: usize,
            ) {
                slide_rows::<false>(j, x, g, zero, o, rows, start)
            }
            if has_vnni() {
                // SAFETY: the CPU has the instruction set.
                return unsafe { vnni(self, x, g, zero, o, rows, start) };
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: as above.
                return unsafe { avx2(self, x, g, zero, o, rows, start) };
            }
        }
        slide_rows::<false>(self, x, g, zero, o, rows, start)
    }
}

/// `VNNI` only where the caller is compiled for it.
#[inline(always)]
fn slide_rows<const VNNI: bool>(
    j: &Job,
    x: &Padded,
    g: &Image,
    zero: i32,
    o: usize,
    rows: std::ops::Range<usize>,
    start: usize,
) {
    let (columns, first) = (g.windows[1], rows.start);
    let w = Kernel::new(&j.weights[o * j.k..][..j.k], g);
    let ones = vec![1; if j.zero[o] != 0 { j.k } else { 0 }];
    let ones = (!ones.is_empty()).then(|| Kernel::new(&ones, g));
    let mut b = Block {
        x: Layout::Rows(&[]),
        count: 0,
        zero: [zero; P],
        scale: [1.0; P],
        sums: [0; P],
        start: 0,
        per_output: 0,
        per_position: 1,
    };
    for row in rows {
        for at in (0..columns).step_by(P) {
            let from = (row - first) * g.stride[0] * x.width + at * g.stride[1];
            if let Some(ones) = &ones {
                b.sums = slid::<VNNI>(x, g, from, ones);
            }
            b.count = (columns - at).min(P);
            b.start = start + row * columns + at;
            finish(j, &b, o, &slid::<VNNI>(x, g, from, &w));
        }
    }
}

/// The kernel of one output.
struct Kernel<'a> {
    values: &'a [i8],
    /// Each row in groups of 4, with zeros at the end.
    fours: Vec<i32>,
}

impl Kernel<'_> {
    fn new<'a>(values: &'a [i8], g: &Image) -> Kernel<'a> {
        let rows = values.chunks_exact(g.kernel[1]);
        let fours = |row: &[i8]| {
            (0..row.len().div_ceil(4))
                .map(|i| bytemuck::cast(four(row, i)))
                .collect::<Vec<i32>>()
        };
        Kernel {
            values,
            fours: rows.flat_map(fours).collect(),
        }
    }
}

/// Sums of the products of [`P`] windows, the first of which begins at `from`, by one kernel.
#[inline(always)]
fn slid<const VNNI: bool>(x: &Padded, g: &Image, from: usize, w: &Kernel) -> [i32; P] {
    let ([kh, kw], [stride, dilation]) = (g.kernel, [g.stride[1], g.dilation[1]]);
    let mut sums = [0i32; P];
    let last = from + (kh - 1) * g.dilation[0] * x.width + (P - 1) * stride + (kw - 1) * dilation;
    let fours = kw.div_ceil(4);
    assert!(last + 16 <= x.values.len() && w.fours.len() == kh * fours);
    #[cfg(target_arch = "x86_64")]
    if VNNI {
        // SAFETY: the caller has the instruction set. A load begins at a value of a window, at most
        // `last`, and reads 16.
        unsafe {
            x86::windows(
                x.values.as_ptr().add(from),
                g.dilation[0] * x.width,
                [stride, dilation],
                &w.fours,
                fours,
                &mut sums,
            )
        };
        return sums;
    }
    for (l, &w) in w.values.iter().enumerate() {
        let x = &x.values[from + l / kw * g.dilation[0] * x.width + l % kw * dilation..];
        if stride == 1 {
            sums.iter_mut()
                .zip(&x[..P])
                .for_each(|(s, &x)| *s += x as i32 * w as i32);
        } else {
            sums.iter_mut()
                .zip(x.iter().step_by(stride))
                .for_each(|(s, &x)| *s += x as i32 * w as i32);
        }
    }
    sums
}

/// Positions in one row of the output: the first in the block, how many, and where the window of the
/// first begins.
#[derive(Clone, Copy, Default)]
struct Run {
    at: usize,
    len: usize,
    from: usize,
}

/// The image with zero points where windows reach out of it, and with `g` changed to match, so that
/// nothing has to be checked later.
fn bordered<'a>(x: Cow<'a, [u8]>, g: &mut Image, zero: u8) -> Cow<'a, [u8]> {
    let reach = |d: usize| (g.windows[d] - 1) * g.stride[d] + (g.kernel[d] - 1) * g.dilation[d] + 1;
    let ([h, w], [height, width]) = (g.size, [reach(0), reach(1)]);
    // With strides, what is read passes the last value by one.
    if g.stride[1] == 1 && g.before == [0, 0] && height <= h && width <= w {
        return x;
    }
    let width = width + 1;
    let [top, left] = g.before;
    let mut out = vec![zero; g.n * g.c * height * width];
    let to = Ptr(out.as_mut_ptr());
    let len = w.min(width.saturating_sub(left));
    parts(g.n * g.c, out.len(), |c| {
        for y in 0..h.min(height.saturating_sub(top)) {
            let from = &x[(c * h + y) * w..][..len];
            // SAFETY: a row of its own plane, within the `height * width` values of each.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    from.as_ptr(),
                    to.get().add((c * height + top + y) * width + left),
                    len,
                )
            };
        }
    });
    (g.size, g.before) = ([height, width], [0, 0]);
    Cow::Owned(out)
}

/// The windows of positions `first..first + count` of some channels `x`, which have their borders,
/// as [`Layout::Packed`]. `offsets` says where each value of a window is, from its first one.
fn pack(x: &[u8], g: &Image, offsets: &[usize], first: usize, count: usize, out: &mut Vec<u8>) {
    let k = offsets.len();
    out.clear();
    out.resize(k.div_ceil(4) * 4 * P, 0);
    let mut runs = [Run::default(); P];
    let (mut found, mut at) = (0, 0);
    while at < count {
        let (row, column) = ((first + at) / g.windows[1], (first + at) % g.windows[1]);
        let len = (g.windows[1] - column).min(count - at);
        let from = row * g.stride[0] * g.size[1] + column * g.stride[1];
        runs[found] = Run { at, len, from };
        found += 1;
        at += len;
    }
    let runs = &runs[..found];
    // The last value of a window has the largest offset.
    let last = runs
        .iter()
        .map(|r| r.from + (r.len - 1) * g.stride[1])
        .max()
        .unwrap_or(0);
    let last = last + offsets.last().copied().unwrap_or(0);
    assert!(last < x.len() && offsets.is_sorted());
    #[cfg(target_arch = "x86_64")]
    if has_vnni() && g.stride[1] <= 2 && (g.stride[1] == 1 || last + 1 < x.len()) {
        // SAFETY: the CPU has the instruction set, and the last value read, one more with strides,
        // is checked above.
        return unsafe { x86::pack(x, offsets, runs, g.stride[1], out) };
    }
    let mut lines = [[0u8; P]; 4];
    for (g4, out) in out.as_chunks_mut::<{ 4 * P }>().0.iter_mut().enumerate() {
        for (i, line) in lines.iter_mut().enumerate() {
            if 4 * g4 + i >= k {
                *line = [0; P];
                continue;
            }
            for r in runs {
                let from = x[offsets[4 * g4 + i] + r.from..]
                    .iter()
                    .step_by(g.stride[1]);
                line[r.at..r.at + r.len]
                    .iter_mut()
                    .zip(from)
                    .for_each(|(l, x)| *l = *x);
            }
        }
        interleave(&lines, out);
    }
}

#[inline(always)]
fn interleave(lines: &[[u8; P]; 4], out: &mut [u8; 4 * P]) {
    for p in 0..P {
        for i in 0..4 {
            out[4 * p + i] = lines[i][p];
        }
    }
}

/// The smallest and largest of the values and 0, and whether all are finite.
#[inline(always)]
fn range_fma<const FMA: bool>(x: &[f32], out: &mut (f32, f32, bool)) {
    let (mut lo, mut hi, mut bad) = ([0f32; 16], [0f32; 16], [0u32; 16]);
    let (chunks, rest) = x.as_chunks::<16>();
    let mut last = [0f32; 16];
    last[..rest.len()].copy_from_slice(rest);
    for c in chunks.iter().chain([&last]) {
        for i in 0..16 {
            lo[i] = lo[i].min(c[i]);
            hi[i] = hi[i].max(c[i]);
            bad[i] |= !c[i].is_finite() as u32;
        }
    }
    let lo = lo.into_iter().fold(0.0, f32::min);
    *out = (lo, hi.into_iter().fold(0.0, f32::max), bad == [0; 16]);
}
widest_fma!(range_into, range_fma, (x: &[f32], out: &mut (f32, f32, bool)));

/// `round(x / scale) + zero`, to nearest even and saturated to `[lo, hi]`, as bytes.
#[inline(always)]
fn round_fma<const FMA: bool>(
    x: &[f32],
    scale: f32,
    zero: i32,
    [lo, hi]: [i32; 2],
    out: &mut [u8],
) {
    let (least, most) = ((lo - zero) as f32, (hi - zero) as f32);
    for (out, &x) in out.iter_mut().zip(x) {
        let v = (x / scale).round_ties_even().max(least).min(most);
        // SAFETY: `max` and `min` leave a number of at most 9 bits, even from NaN.
        *out = (unsafe { v.to_int_unchecked::<i32>() } + zero) as u8;
    }
}
widest_fma!(round_row, round_fma, (x: &[f32], scale: f32, zero: i32, limits: [i32; 2], out: &mut [u8]));

/// 8-bit codes, in words, with their scales and zero points.
pub(crate) struct Rounded {
    pub words: Vec<u32>,
    pub scale: Vec<f32>,
    pub zero: Vec<i32>,
}

pub(crate) enum Steps<'a> {
    /// The same scale and zero point for all.
    Fixed(f32, i32),
    /// Those that this gives for the smallest and largest of the values of a row and 0, which are
    /// NaN if one is not finite.
    PerRow(&'a (dyn Fn(f32, f32) -> (f32, i32) + Sync)),
}

/// Rows of `k` values as codes between the limits.
pub(crate) fn round(x: &[f32], k: usize, steps: Steps, limits: [i32; 2]) -> Rounded {
    let mut words = vec![0u32; x.len().div_ceil(4)];
    let out = Ptr::<u8>(words.as_mut_ptr().cast());
    let k = k.max(1);
    let rows = x.len() / k;
    // Long rows are cut in parts, once their range is known.
    const PART: usize = 1 << 14;
    let (scale, zero): (Vec<f32>, Vec<i32>) = match steps {
        Steps::Fixed(scale, zero) => (vec![scale], vec![zero]),
        Steps::PerRow(f) => {
            let per = k.div_ceil(PART);
            let mut all = vec![(0f32, 0f32, true); rows * per];
            let found = Ptr(all.as_mut_ptr());
            parts(rows * per, x.len(), |i| {
                let row = &x[i / per * k..][..k];
                let part = &row[i % per * PART..((i % per + 1) * PART).min(k)];
                // SAFETY: each task has its own element.
                range_into(part, unsafe { &mut *found.get().add(i) });
            });
            let row = |parts: &[(f32, f32, bool)]| {
                let (lo, hi, ok) = parts.iter().fold((0f32, 0f32, true), |a, b| {
                    (a.0.min(b.0), a.1.max(b.1), a.2 & b.2)
                });
                if ok { f(lo, hi) } else { f(f32::NAN, f32::NAN) }
            };
            all.chunks_exact(per).map(row).unzip()
        }
    };
    let whole = if scale.len() == 1 { x.len() } else { k };
    let per = whole.div_ceil(PART);
    parts(scale.len() * per, x.len(), |i| {
        let from = i / per * whole + i % per * PART;
        let len = (whole - i % per * PART).min(PART);
        // SAFETY: tasks write parts that do not overlap, within the words allocated.
        let out = unsafe { std::slice::from_raw_parts_mut(out.get().add(from), len) };
        round_row(
            &x[from..from + len],
            scale[i / per],
            zero[i / per],
            limits,
            out,
        );
    });
    Rounded { words, scale, zero }
}

/// Runs `f` for `0..tasks`, on several threads if there are enough `values` to work on.
fn parts(tasks: usize, values: usize, f: impl Fn(usize) + Sync) {
    if values < 1 << 16 {
        (0..tasks).for_each(f);
    } else {
        threads::run(tasks, &f);
    }
}

/// Codes through a table with a value for each of the 256.
pub(crate) fn lookup(x: &[u8], table: &[u8; 256]) -> Vec<u32> {
    let mut words = vec![0u32; x.len().div_ceil(4)];
    let out: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
    for (out, &x) in out.iter_mut().zip(x) {
        *out = table[x as usize];
    }
    words
}

/// An addend of [`add`]: `offset + step * code`, in steps of the result.
#[derive(Clone, Copy)]
pub(crate) struct Line<'a> {
    pub codes: Codes<'a>,
    pub offset: f32,
    pub step: f32,
}

/// The sum of two lines, rounded to nearest even, plus `zero`, saturated to the limits.
pub(crate) fn add(a: Line, b: Line, zero: i32, limits: [i32; 2]) -> Vec<u32> {
    let len = a.codes.bytes.len();
    assert_eq!(len, b.codes.bytes.len());
    let mut words = vec![0u32; len.div_ceil(4)];
    let out = Ptr::<u8>(words.as_mut_ptr().cast());
    let (ca, cb) = (flipped(a.codes, false), flipped(b.codes, false));
    let line = |l: Line| {
        (
            if l.codes.signed {
                l.offset - 128.0 * l.step
            } else {
                l.offset
            },
            l.step,
        )
    };
    let (la, lb) = (line(a), line(b));
    const PART: usize = 1 << 14;
    parts(len.div_ceil(PART), len, |i| {
        let range = i * PART..((i + 1) * PART).min(len);
        // SAFETY: parts that do not overlap, within the words allocated.
        let out =
            unsafe { std::slice::from_raw_parts_mut(out.get().add(range.start), range.len()) };
        add_row(&ca[range.clone()], &cb[range], [la, lb], zero, limits, out);
    });
    words
}

#[inline(always)]
fn add_fma<const FMA: bool>(
    a: &[u8],
    b: &[u8],
    [la, lb]: [(f32, f32); 2],
    zero: i32,
    [lo, hi]: [i32; 2],
    out: &mut [u8],
) {
    let (least, most) = ((lo - zero) as f32, (hi - zero) as f32);
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        let v = (la.0 + a as f32 * la.1) + (lb.0 + b as f32 * lb.1);
        let v = v.round_ties_even().max(least).min(most);
        // SAFETY: as in `round_fma`.
        *out = (unsafe { v.to_int_unchecked::<i32>() } + zero) as u8;
    }
}
widest_fma!(add_row, add_fma, (a: &[u8], b: &[u8], lines: [(f32, f32); 2], zero: i32, limits: [i32; 2], out: &mut [u8]));

/// The largest code of each window of the `g.n * g.c` planes of an image. Those out of it do not
/// count. The other fields of `g` about channels are not read.
pub(crate) fn max_pool(x: Codes, g: &Image) -> Vec<u32> {
    let ([h, w], [rows, columns]) = (g.size, g.windows);
    let planes = g.n * g.c;
    let mut words = vec![0u32; (planes * rows * columns).div_ceil(4)];
    if words.is_empty() {
        return words;
    }
    let out = Ptr::<u8>(words.as_mut_ptr().cast());
    // Unsigned, so that 0 is the smallest.
    let codes = flipped(x, false);
    assert!(codes.len() >= planes * h * w);
    let flip = if x.signed { 0x80 } else { 0 };
    let reach = (columns - 1) * g.stride[1] + 1;
    let width = reach + (g.kernel[1] - 1) * g.dilation[1];
    let left = g.before[1].min(width);
    let len = w.min(width - left);
    parts(planes, planes * h * w, |p| {
        let x = &codes[p * h * w..][..h * w];
        let (mut line, mut most) = (vec![0u8; width], vec![0u8; reach]);
        for row in 0..rows {
            line.fill(0);
            for ky in 0..g.kernel[0] {
                let y = (row * g.stride[0] + ky * g.dilation[0]).wrapping_sub(g.before[0]);
                if y < h {
                    larger(&x[y * w..][..len], &mut line[left..left + len]);
                }
            }
            most.fill(0);
            for kx in 0..g.kernel[1] {
                larger(&line[kx * g.dilation[1]..][..reach], &mut most);
            }
            // SAFETY: a row of its own plane, within the words allocated.
            let out = unsafe {
                std::slice::from_raw_parts_mut(out.get().add((p * rows + row) * columns), columns)
            };
            for (out, v) in out.iter_mut().zip(most.iter().step_by(g.stride[1])) {
                *out = v ^ flip;
            }
        }
    });
    words
}

#[inline(always)]
fn larger_fma<const FMA: bool>(x: &[u8], out: &mut [u8]) {
    for (out, &x) in out.iter_mut().zip(x) {
        *out = (*out).max(x);
    }
}
widest_fma!(larger, larger_fma, (x: &[u8], out: &mut [u8]));

/// The sum of each row of `n` codes.
pub(crate) fn sums(x: Codes, n: usize) -> Vec<i32> {
    let value = |v: &u8| if x.signed { *v as i8 as i32 } else { *v as i32 };
    x.bytes
        .chunks_exact(n)
        .map(|r| r.iter().map(value).sum())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    fn random(len: usize, rng: &mut Rng) -> Vec<u8> {
        // Extremes are frequent: they are what overflows.
        let byte = |rng: &mut Rng| match (rng.uniform() * 4.0) as u32 {
            0 => 255,
            1 => 128,
            _ => (rng.uniform() * 256.0) as u8,
        };
        (0..len).map(|_| byte(rng)).collect()
    }

    fn value(c: &Codes, i: usize) -> i64 {
        if c.signed {
            c.bytes[i] as i8 as i64
        } else {
            c.bytes[i] as i64
        }
    }

    /// Both paths of the CPU.
    fn both(f: impl Fn() -> Vec<u32> + Sync) -> [Vec<u32>; 2] {
        // One thread, so that the choice reaches the loops.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let plain = pool.install(|| {
            PLAIN.set(true);
            f()
        });
        [f(), plain]
    }

    #[test]
    fn products_match_plain_sums() {
        let mut rng = Rng::new(3);
        let sizes = [
            [1, 1, 1],
            [1, 130, 27],
            [3, 64, 5],
            [4, 7, 13],
            [17, 66, 30],
            [33, 5, 12],
            [40, 64, 14],
            [70, 131, 50],
            [2, 600, 700],
        ];
        for [m, k, n] in sizes {
            for signs in 0..4 {
                let (x, w) = (random(m * k, &mut rng), random(n * k, &mut rng));
                let x = Codes {
                    bytes: &x,
                    signed: signs & 1 == 1,
                };
                let w = Codes {
                    bytes: &w,
                    signed: signs & 2 == 2,
                };
                let small = |signed: bool, rng: &mut Rng| {
                    (rng.uniform() * 256.0) as i32 - if signed { 128 } else { 0 }
                };
                let x_zero: Vec<i32> = (0..m).map(|_| small(x.signed, &mut rng)).collect();
                // Weights without zero points take another path.
                let centered = w.signed && signs & 1 == 0;
                let zero: Vec<i32> = (0..n)
                    .map(|_| {
                        if centered {
                            0
                        } else {
                            small(w.signed, &mut rng)
                        }
                    })
                    .collect();
                let bias: Vec<i32> = (0..n).map(|o| o as i32 * 1000 - 5000).collect();
                let weights = Weights {
                    codes: w,
                    zero: &zero,
                    scale: &[],
                    bias: &bias,
                };
                let want: Vec<u32> = (0..m * n)
                    .map(|i| {
                        let (p, o) = (i / n, i % n);
                        let term = |l| {
                            (value(&x, p * k + l) - x_zero[p] as i64)
                                * (value(&w, o * k + l) - zero[o] as i64)
                        };
                        ((0..k).map(term).sum::<i64>() + bias[o] as i64) as i32 as u32
                    })
                    .collect();
                for (path, got) in
                    both(|| product(x, &x_zero, &[1.0], &weights, [m, k, n], Output::I32))
                        .iter()
                        .enumerate()
                {
                    assert!(*got == want, "{m}x{k}x{n}, signs {signs}, path {path}");
                }
            }
        }
    }

    #[test]
    fn convolutions_match_plain_sums() {
        let mut rng = Rng::new(4);
        let base = Image {
            n: 2,
            c: 6,
            size: [9, 11],
            out: 12,
            groups: 1,
            kernel: [3, 3],
            stride: [1, 1],
            dilation: [1, 1],
            before: [1, 1],
            windows: [9, 11],
        };
        let cases = [
            base,
            Image {
                groups: 6,
                out: 6,
                ..base
            },
            Image {
                groups: 2,
                stride: [2, 1],
                windows: [5, 11],
                ..base
            },
            Image {
                dilation: [1, 2],
                before: [0, 3],
                kernel: [2, 3],
                windows: [8, 12],
                ..base
            },
            Image {
                kernel: [1, 1],
                before: [0, 0],
                ..base
            },
            Image {
                kernel: [1, 1],
                before: [0, 0],
                stride: [2, 2],
                windows: [5, 6],
                ..base
            },
            Image {
                n: 1,
                c: 40,
                out: 90,
                size: [20, 20],
                windows: [20, 20],
                ..base
            },
            Image {
                n: 1,
                c: 64,
                out: 64,
                groups: 64,
                size: [40, 40],
                windows: [40, 40],
                ..base
            },
            // One input channel per group: strides, dilation, wide kernels, several outputs.
            Image {
                groups: 6,
                out: 12,
                stride: [2, 2],
                windows: [5, 6],
                ..base
            },
            Image {
                groups: 6,
                dilation: [2, 2],
                before: [2, 2],
                ..base
            },
            Image {
                groups: 6,
                kernel: [2, 7],
                before: [0, 3],
                windows: [8, 11],
                ..base
            },
            Image {
                groups: 6,
                stride: [3, 5],
                dilation: [1, 2],
                before: [4, 5],
                windows: [5, 4],
                ..base
            },
            Image {
                n: 1,
                c: 2,
                out: 2,
                groups: 2,
                size: [150, 70],
                windows: [150, 70],
                ..base
            },
            Image {
                n: 1,
                c: 64,
                out: 200,
                size: [3, 3],
                windows: [3, 3],
                ..base
            },
        ];
        for (case, g) in cases.into_iter().enumerate() {
            let cg = g.c / g.groups;
            let k = cg * g.kernel[0] * g.kernel[1];
            for signs in 0..4 {
                let (x, w) = (
                    random(g.n * g.c * g.size[0] * g.size[1], &mut rng),
                    random(g.out * k, &mut rng),
                );
                let x = Codes {
                    bytes: &x,
                    signed: signs & 1 == 1,
                };
                let w = Codes {
                    bytes: &w,
                    signed: signs & 2 == 2,
                };
                let x_zero = if x.signed { -7 } else { 9 };
                let zero = if w.signed { 0 } else { 131 };
                let weights = Weights {
                    codes: w,
                    zero: &[zero],
                    scale: &[],
                    bias: &[],
                };
                let mut want = Vec::new();
                for i in 0..g.n * g.out * g.windows[0] * g.windows[1] {
                    let (row, column) = (i / g.windows[1] % g.windows[0], i % g.windows[1]);
                    let o = i / (g.windows[0] * g.windows[1]) % g.out;
                    let n = i / (g.windows[0] * g.windows[1] * g.out);
                    let mut sum = 0;
                    for l in 0..k {
                        let c = o / (g.out / g.groups) * cg + l / (g.kernel[0] * g.kernel[1]);
                        let (ky, kx) = (l / g.kernel[1] % g.kernel[0], l % g.kernel[1]);
                        let y = (row * g.stride[0] + ky * g.dilation[0]) as isize
                            - g.before[0] as isize;
                        let z = (column * g.stride[1] + kx * g.dilation[1]) as isize
                            - g.before[1] as isize;
                        if y < 0 || z < 0 || y as usize >= g.size[0] || z as usize >= g.size[1] {
                            continue;
                        }
                        let at = ((n * g.c + c) * g.size[0] + y as usize) * g.size[1] + z as usize;
                        sum +=
                            (value(&x, at) - x_zero as i64) * (value(&w, o * k + l) - zero as i64);
                    }
                    want.push(sum as i32 as u32);
                }
                for (path, got) in both(|| convolution(x, x_zero, &weights, g, Output::I32))
                    .iter()
                    .enumerate()
                {
                    assert!(*got == want, "case {case}, signs {signs}, path {path}");
                }
            }
        }
    }

    #[test]
    fn results_round_to_even_and_saturate() {
        // One value times one weight, so that the sums are 0, 1, 2...
        let x: Vec<u8> = (0..=255).collect();
        let codes = Codes {
            bytes: &[1],
            signed: true,
        };
        for (scale, zero, signed) in [
            (0.5, 3, false),
            (2.0, 0, false),
            (-0.5, 100, false),
            (1.5, -100, true),
            (f32::NAN, 5, false),
        ] {
            let w = Weights {
                codes,
                zero: &[0],
                scale: &[scale],
                bias: &[],
            };
            let x = Codes {
                bytes: &x,
                signed: false,
            };
            let got = product(
                x,
                &[0],
                &[1.0],
                &w,
                [256, 1, 1],
                Output::Codes { signed, zero },
            );
            let got: &[u8] = bytemuck::cast_slice(&got);
            for (i, &g) in got.iter().enumerate() {
                let (lo, hi) = if signed { (-128, 127) } else { (0, 255) };
                let want = if scale.is_nan() {
                    lo
                } else {
                    ((i as f32 * scale).round_ties_even() as i32 + zero).clamp(lo, hi)
                };
                assert_eq!(g, want as u8, "{i} * {scale} + {zero}");
            }
        }
    }
}
