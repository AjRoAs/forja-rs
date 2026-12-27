//! Products of `BF16` matrices and convolutions with the instruction that x86 has for them, `vdpbf16ps`: it adds two products to
//! each `f32`, so it does twice the work of a fused multiply-add. Sums stay in `f32` until the end. Numbers below
//! 1.2e-38, the smallest normal one, count as zeros.

use super::cpu::{Aligned, Ptr, buf, data, scratch};
use super::threads;
use super::{Buf, Convolution, MatMul};
use half::bf16;
use std::arch::x86_64::*;
use std::prelude::v1::*;

/// Rows of A and columns of B, in two registers, that the kernel takes: 28 sums, 2 of B and one of A.
const MR: usize = 14;
const NR: usize = 32;
/// Rows and columns of the result that one task computes. From a sweep on a Zen 5 with 10 cores of two kinds:
/// four times as many took a tenth longer with matrices of 1024, since the slow cores finish later.
const ROWS: usize = 4 * MR;
const COLS: usize = 2 * NR;
/// Pairs along the inner axis at a time: with them a strip of B takes two thirds of the first cache.
const DEPTH: usize = 256;
/// Multiplications from which packing pays.
const WORK: usize = 1 << 18;
/// The same for a convolution.
const CONV_WORK: usize = 1 << 22;

fn runs() -> bool {
    is_x86_feature_detected!("avx512bf16")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
}

/// Whether `d` goes faster this way than in `f32`.
pub(super) fn wins(d: &MatMul) -> bool {
    d.m >= 2 * MR && d.n >= NR && d.k >= 16 && d.m * d.k * d.n >= WORK && runs()
}

/// The same for a convolution, of one or two axes.
pub(super) fn conv_wins(c: &Convolution) -> bool {
    let flat = c.size[0] == 1 && c.kernel[0] == 1 && c.padding[0] == (0, 0);
    let wide = c.windows().is_some_and(|w| w[2] >= NR / 2);
    flat && wide
        && c.groups == 1
        && c.stride == [1; 3]
        && c.c >= 16
        && c.out >= MR
        && c.products() >= CONV_WORK
        && runs()
}

/// One operand in strips of `L` rows of A or columns of B, its lanes. A strip holds, for each pair along the inner
/// axis, the two values of every lane together. What is missing at the ends is zero.
struct Strips<'a> {
    from: &'a [bf16],
    lanes: usize,
    k: usize,
    /// Whether the values of a lane are contiguous, and not those of a place of the inner axis.
    along: bool,
}

impl Strips<'_> {
    #[target_feature(enable = "avx512f,avx512bw")]
    fn fill<const L: usize>(&self, strip: usize, out: &mut [[u32; L]]) {
        let first = strip * L;
        let lanes = L.min(self.lanes - first);
        if lanes < L || !self.k.is_multiple_of(2) {
            out.as_flattened_mut().fill(0);
        }
        if self.along {
            for lane in 0..lanes {
                let line = &self.from[(first + lane) * self.k..][..self.k];
                let (pairs, rest) = line.as_chunks::<2>();
                for (o, p) in out.iter_mut().zip(pairs) {
                    o[lane] = u32::from(p[0].to_bits()) | u32::from(p[1].to_bits()) << 16;
                }
                if let [last] = rest {
                    out[self.k / 2][lane] = u32::from(last.to_bits());
                }
            }
            return;
        }
        for (p, o) in out.iter_mut().enumerate() {
            let line = |i: usize| &self.from[i * self.lanes + first..][..lanes];
            let low = line(2 * p);
            if 2 * p + 1 < self.k {
                for ((o, a), b) in o.iter_mut().zip(low).zip(line(2 * p + 1)) {
                    *o = u32::from(a.to_bits()) | u32::from(b.to_bits()) << 16;
                }
            } else {
                o.iter_mut()
                    .zip(low)
                    .for_each(|(o, a)| *o = u32::from(a.to_bits()));
            }
        }
    }

    /// All the strips, one after another, in memory that is used again, since new pages take longer than the
    /// packing. They begin at a cache line, which is the second value returned.
    fn pack<const L: usize>(&self) -> (Buf, usize) {
        let pairs = self.k.div_ceil(2);
        let strips = self.lanes.div_ceil(L);
        let mut out = scratch(strips * pairs * L + 16);
        let start = out.as_ptr().align_offset(64);
        let to = Ptr(out[start..][..strips * pairs * L]
            .as_mut_ptr()
            .cast::<u32>());
        threads::spread(strips, |s| {
            // SAFETY: each task has a strip of its own, and `wins` found the instructions.
            unsafe { self.fill::<L>(s, to.part(s * pairs * L, pairs * L).as_chunks_mut().0) }
        });
        (buf(out), start)
    }
}

/// Adds the product of a strip of A and one of B to `sums`, whose rows are `COLS` apart.
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
fn kernel(a: &[[u32; MR]], b: &[[u32; NR]], sums: &mut [f32]) {
    assert!(a.len() == b.len() && sums.len() >= (MR - 1) * COLS + NR);
    // SAFETY: the assert bounds the sums, and the arrays the operands.
    unsafe {
        let at = |r: usize, half: usize| sums.as_ptr().add(r * COLS + 16 * half);
        let mut c: [[__m512; 2]; MR] = [[_mm512_setzero_ps(); 2]; MR];
        for (r, c) in c.iter_mut().enumerate() {
            *c = [_mm512_loadu_ps(at(r, 0)), _mm512_loadu_ps(at(r, 1))];
        }
        for (a, b) in a.iter().zip(b) {
            let low = _mm512_loadu_si512(b.as_ptr().cast());
            let high = _mm512_loadu_si512(b.as_ptr().add(16).cast());
            let [low, high]: [__m512bh; 2] = std::mem::transmute([low, high]);
            macro_rules! row {
                ($($r:literal)*) => {$(
                    let x: __m512bh = std::mem::transmute(_mm512_set1_epi32(a[$r] as i32));
                    c[$r][0] = _mm512_dpbf16_ps(c[$r][0], x, low);
                    c[$r][1] = _mm512_dpbf16_ps(c[$r][1], x, high);
                )*};
            }
            row!(0 1 2 3 4 5 6 7 8 9 10 11 12 13);
        }
        let to = sums.as_mut_ptr();
        for (r, c) in c.iter().enumerate() {
            _mm512_storeu_ps(to.add(r * COLS), c[0]);
            _mm512_storeu_ps(to.add(r * COLS + 16), c[1]);
        }
    }
}

/// `C = A B` for one matrix of each. `keep(at, sums)` takes the values of the result from `at` on.
pub(super) fn product(a: &[bf16], b: &[bf16], d: &MatMul, keep: impl Fn(usize, &[f32]) + Sync) {
    let &MatMul {
        m, k, n, ta, tb, ..
    } = d;
    assert!(a.len() == m * k && b.len() == k * n);
    let pairs = k.div_ceil(2);
    let (a, first_a) = Strips {
        from: a,
        lanes: m,
        k,
        along: !ta,
    }
    .pack::<MR>();
    let (b, first_b) = Strips {
        from: b,
        lanes: n,
        k,
        along: tb,
    }
    .pack::<NR>();
    let (a, b): (&[u32], &[u32]) = (
        bytemuck::cast_slice(&data(&a)[first_a..]),
        bytemuck::cast_slice(&data(&b)[first_b..]),
    );
    let (a, b): (&[[u32; MR]], &[[u32; NR]]) = (a.as_chunks().0, b.as_chunks().0);
    let (down, across) = (m.div_ceil(ROWS), n.div_ceil(COLS));
    threads::spread(down * across, |t| {
        let (top, left) = (t / across * ROWS, t % across * COLS);
        let (rows, cols) = (ROWS.min(m - top), COLS.min(n - left));
        let mut sums = Aligned::<f32>::zeros(ROWS * COLS);
        for from in (0..pairs).step_by(DEPTH) {
            let depth = DEPTH.min(pairs - from);
            for j in 0..cols.div_ceil(NR) {
                let b = &b[(left / NR + j) * pairs + from..][..depth];
                for i in 0..rows.div_ceil(MR) {
                    let a = &a[(top / MR + i) * pairs + from..][..depth];
                    // SAFETY: `wins` found the instructions.
                    unsafe { kernel(a, b, &mut sums[i * MR * COLS + j * NR..]) };
                }
            }
        }
        for (r, sums) in sums.chunks(COLS).take(rows).enumerate() {
            keep((top + r) * n + left, &sums[..cols]);
        }
    });
}

/// Pairs of channels of an image with zeros around, by line, pair and column: a run along a line is then what the
/// kernel reads for as many windows, so that no window is copied.
struct Lines {
    all: Buf,
    /// Values per line of one pair, and pairs.
    row: usize,
    pairs: usize,
}

impl Lines {
    #[target_feature(enable = "avx512f,avx512bw")]
    fn fill(low: &[bf16], high: Option<&[bf16]>, out: &mut [u32]) {
        match high {
            Some(high) => {
                for ((o, a), b) in out.iter_mut().zip(low).zip(high) {
                    *o = u32::from(a.to_bits()) | u32::from(b.to_bits()) << 16;
                }
            }
            None => out
                .iter_mut()
                .zip(low)
                .for_each(|(o, a)| *o = u32::from(a.to_bits())),
        }
    }

    fn new(x: &[bf16], c: &Convolution) -> Lines {
        let ([_, h, w], [_, (top, bottom), (left, right)]) = (c.size, c.padding);
        // The last strip of windows may read this much past the end of its line.
        let (row, pairs, tall) = (left + w + right + NR, c.c.div_ceil(2), top + h + bottom);
        let line = row * pairs;
        let mut out = scratch(tall * line);
        let to = Ptr(out.as_mut_ptr().cast::<u32>());
        threads::spread(tall, |y| {
            // SAFETY: each task has a line of its own.
            let out = unsafe { to.part(y * line, line) };
            out.fill(0);
            let Some(y) = y.checked_sub(top).filter(|&y| y < h) else {
                return;
            };
            for (p, out) in out.chunks_exact_mut(row).enumerate() {
                let from = |ch: usize| &x[(ch * h + y) * w..][..w];
                let high = (2 * p + 1 < c.c).then(|| from(2 * p + 1));
                // SAFETY: `conv_wins` found the instructions.
                unsafe { Lines::fill(from(2 * p), high, &mut out[left..]) };
            }
        });
        Lines {
            all: buf(out),
            row,
            pairs,
        }
    }
}

/// The sums of `MR` filters over `NR` windows side by side. `taps` says where in `lines` the first window reads the
/// first pair of channels, for each place of the kernel; the other pairs come `row` apart.
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
fn windows(
    filters: &[[u32; MR]],
    lines: &[u32],
    taps: &[usize],
    row: usize,
    sums: &mut [[f32; NR]; MR],
) {
    let pairs = filters.len() / taps.len();
    assert!(
        pairs > 0
            && taps
                .iter()
                .all(|t| t + (pairs - 1) * row + NR <= lines.len())
    );
    // SAFETY: the assert bounds what is read from `lines`.
    unsafe {
        let mut kept: [[__m512; 2]; MR] = [[_mm512_setzero_ps(); 2]; MR];
        for (filters, &tap) in filters.chunks_exact(pairs).zip(taps) {
            let mut b = lines.as_ptr().add(tap);
            // With one array for both loops the compiler writes it to memory in every step, twice as slow.
            let mut c = kept;
            for a in filters {
                let [low, high]: [__m512bh; 2] = std::mem::transmute([
                    _mm512_loadu_si512(b.cast()),
                    _mm512_loadu_si512(b.add(16).cast()),
                ]);
                b = b.wrapping_add(row);
                macro_rules! filter {
                    ($($r:literal)*) => {$(
                        let x: __m512bh = std::mem::transmute(_mm512_set1_epi32(a[$r] as i32));
                        c[$r][0] = _mm512_dpbf16_ps(c[$r][0], x, low);
                        c[$r][1] = _mm512_dpbf16_ps(c[$r][1], x, high);
                    )*};
                }
                filter!(0 1 2 3 4 5 6 7 8 9 10 11 12 13);
            }
            kept = c;
        }
        for (sums, c) in sums.iter_mut().zip(&kept) {
            _mm512_storeu_ps(sums.as_mut_ptr(), c[0]);
            _mm512_storeu_ps(sums.as_mut_ptr().add(16), c[1]);
        }
    }
}

/// A convolution that [`conv_wins`] takes. `keep` as in [`product`].
pub(super) fn conv(
    x: &[bf16],
    weight: &[bf16],
    c: &Convolution,
    keep: impl Fn(usize, &[f32]) + Sync,
) {
    let [_, tall, wide] = c.windows().expect("checked by `conv_wins`");
    let ([_, k1, k2], [_, d1, d2]) = (c.kernel, c.dilation);
    let (places, pairs) = (k1 * k2, c.c.div_ceil(2));
    let image = c.c * c.size[1] * c.size[2];
    assert!(x.len() == c.n * image && weight.len() == c.out * c.c * places);
    // By strip of filters, place in the kernel and pair of channels.
    let strips = c.out.div_ceil(MR);
    let each = places * pairs;
    let mut packed = scratch(strips * each * MR);
    let to = Ptr(packed.as_mut_ptr().cast::<u32>());
    threads::spread(strips, |s| {
        // SAFETY: each task has a strip of its own.
        let to: &mut [[u32; MR]] = unsafe { to.part(s * each * MR, each * MR) }
            .as_chunks_mut()
            .0;
        to.fill([0; MR]);
        for (lane, filter) in weight
            .chunks_exact(c.c * places)
            .skip(s * MR)
            .take(MR)
            .enumerate()
        {
            for (ch, filter) in filter.chunks_exact(places).enumerate() {
                for (place, v) in filter.iter().enumerate() {
                    to[place * pairs + ch / 2][lane] |= u32::from(v.to_bits()) << (16 * (ch % 2));
                }
            }
        }
    });
    let packed = buf(packed);
    let packed: &[[u32; MR]] = bytemuck::cast_slice::<f32, u32>(data(&packed))
        .as_chunks()
        .0;
    for (i, x) in x.chunks_exact(image).enumerate() {
        let lines = Lines::new(x, c);
        let (row, step) = (lines.row, lines.row * lines.pairs);
        let lines: &[u32] = bytemuck::cast_slice(data(&lines.all));
        // Consecutive tasks, which mostly fall to one thread, keep their filters and move down the image: all the
        // filters together do not fit in the second cache.
        const LINES: usize = 4;
        let parts = tall.div_ceil(LINES);
        threads::spread(strips * parts, |t| {
            let (strip, part) = (t / parts, t % parts);
            let mut sums = [[0.0f32; NR]; MR];
            let mut taps = vec![0; places];
            for y in part * LINES..tall.min((part + 1) * LINES) {
                for at in (0..wide).step_by(NR) {
                    for (p, tap) in taps.iter_mut().enumerate() {
                        *tap = (y + p / k2 * d1) * step + at + p % k2 * d2;
                    }
                    // SAFETY: `conv_wins` found the instructions.
                    unsafe {
                        windows(
                            &packed[strip * each..][..each],
                            lines,
                            &taps,
                            row,
                            &mut sums,
                        )
                    };
                    let first = strip * MR;
                    for (f, sums) in (first..c.out.min(first + MR)).zip(&sums) {
                        keep(
                            ((i * c.out + f) * tall + y) * wide + at,
                            &sums[..NR.min(wide - at)],
                        );
                    }
                }
            }
        });
    }
}
