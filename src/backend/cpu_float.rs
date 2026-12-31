//! CPU products `A W^T` with floating-point weights of any width and few rows in `A`, where the
//! packing of `gemm` costs more than it saves.
//!
//! Every value is a dot product of two rows that already are contiguous. Several rows of `W` and of
//! `A` go together, so that one load serves many of them.

use std::prelude::v1::*;
#[cfg(target_arch = "x86_64")]
use super::cpu::Aligned;
use super::cpu::Ptr;
use super::threads;
use half::{bf16, f16, slice::HalfFloatSliceExt};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
use std::ops::Deref;

/// Products with fewer multiplications run on the calling thread.
const SERIAL: usize = 1 << 17;
/// The same for [`product`] with weights that fit in the caches of one core. Two threads take little less than one for so
/// short a loop, 40 µs, and in a program that makes one after another the rest of the threads never sleep.
const ALONE: usize = 1 << 20;
/// With more rows than this in `A`, what `gemm` saves in the caches pays for its packing.
#[cfg(target_arch = "x86_64")]
const FEW: usize = 32;
/// The same with AVX-512, whose [`tile`]s are larger. At 512 rows both take about as long.
#[cfg(target_arch = "x86_64")]
const FEW_WIDE: usize = 256;

/// Weights as they are stored.
pub(super) trait Stored: Copy + Sync + 'static {
    fn widen(w: &[Self], out: &mut [f32]);
    /// 8 values from `w`, in a register.
    ///
    /// # Safety
    /// Needs AVX2 and F16C, and 8 values.
    #[cfg(target_arch = "x86_64")]
    unsafe fn load(w: *const Self) -> __m256;
    /// Whether [`Stored::load_wide`] gives the 16 values at even places first and then the others,
    /// instead of all in order.
    #[cfg(target_arch = "x86_64")]
    const SPLIT: bool = false;
    /// The values from `w` whose bit is set in `mask`, and zeros for the others.
    ///
    /// # Safety
    /// Needs AVX-512 with its BW and VL parts, and that the values exist.
    #[cfg(target_arch = "x86_64")]
    unsafe fn load_wide(w: *const Self, mask: u32) -> [__m512; 2];
}

impl Stored for f32 {
    fn widen(w: &[f32], out: &mut [f32]) {
        out.copy_from_slice(w)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load(w: *const f32) -> __m256 {
        unsafe { _mm256_loadu_ps(w) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load_wide(w: *const f32, mask: u32) -> [__m512; 2] {
        unsafe {
            let high = _mm512_maskz_loadu_ps((mask >> 16) as u16, w.wrapping_add(16));
            [_mm512_maskz_loadu_ps(mask as u16, w), high]
        }
    }
}

impl Stored for f16 {
    fn widen(w: &[f16], out: &mut [f32]) {
        w.convert_to_f32_slice(out)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load(w: *const f16) -> __m256 {
        unsafe { _mm256_cvtph_ps(_mm_loadu_si128(w.cast())) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load_wide(w: *const f16, mask: u32) -> [__m512; 2] {
        unsafe {
            let high = _mm256_maskz_loadu_epi16((mask >> 16) as u16, w.wrapping_add(16).cast());
            let low = _mm256_maskz_loadu_epi16(mask as u16, w.cast());
            [_mm512_cvtph_ps(low), _mm512_cvtph_ps(high)]
        }
    }
}

impl Stored for bf16 {
    fn widen(w: &[bf16], out: &mut [f32]) {
        w.convert_to_f32_slice(out)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load(w: *const bf16) -> __m256 {
        unsafe {
            let w = _mm256_cvtepu16_epi32(_mm_loadu_si128(w.cast()));
            _mm256_castsi256_ps(_mm256_slli_epi32(w, 16))
        }
    }
    /// A value is the high half of the same number in `f32`: those at odd places are already there.
    #[cfg(target_arch = "x86_64")]
    const SPLIT: bool = true;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load_wide(w: *const bf16, mask: u32) -> [__m512; 2] {
        unsafe {
            let w = _mm512_maskz_loadu_epi16(mask, w.cast());
            let odd = _mm512_maskz_mov_epi16(0xaaaa_aaaa, w);
            [
                _mm512_castsi512_ps(_mm512_slli_epi32(w, 16)),
                _mm512_castsi512_ps(odd),
            ]
        }
    }
}

/// `a` as [`tile`] reads it: rows of a multiple of 32 values, in the order of
/// [`Stored::load_wide`]. A copy also starts at a cache line, so a few rows are always copied.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn arrange<'a, T: Stored>(a: &'a [f32], k: usize) -> Box<dyn Deref<Target = [f32]> + 'a> {
    if !T::SPLIT && k.is_multiple_of(32) && a.len() > 16 * k {
        return Box::new(a);
    }
    let wide = k.next_multiple_of(32);
    let mut out = Aligned::zeros(a.len() / k * wide);
    for (a, out) in a.chunks_exact(k).zip(out.chunks_exact_mut(wide)) {
        if !T::SPLIT {
            out[..k].copy_from_slice(a);
            continue;
        }
        let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
        let (blocks, tail) = a.as_chunks::<32>();
        for (src, dst) in blocks.iter().zip(out.as_chunks_mut::<32>().0) {
            // SAFETY: both blocks contain two complete vectors.
            unsafe {
                let lo = _mm512_loadu_ps(src.as_ptr());
                let hi = _mm512_loadu_ps(src.as_ptr().add(16));
                _mm512_storeu_ps(dst.as_mut_ptr(), _mm512_permutex2var_ps(lo, even, hi));
                _mm512_storeu_ps(dst.as_mut_ptr().add(16), _mm512_permutex2var_ps(lo, odd, hi));
            }
        }
        for (i, &x) in tail.iter().enumerate() {
            out[blocks.len() * 32 + i / 2 + i % 2 * 16] = x;
        }
    }
    Box::new(out)
}

/// `A W^T`, as the tasks see it: `a` is `m x k` and `w` has `n` rows.
#[cfg(target_arch = "x86_64")]
struct Job<'a, T> {
    a: &'a [f32],
    w: &'a [T],
    m: usize,
    k: usize,
    n: usize,
    out: Ptr,
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
fn has_avx512() -> bool {
    has_avx2()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
}

/// Columns `r..r + C` of the result, for rows `i..i + R`: `C` rows of weights times `R` of `a`.
///
/// # Safety
/// Those rows exist, `a` is [`arrange`]d, and nobody else writes these columns.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl")]
unsafe fn tile<T: Stored, const C: usize, const R: usize>(job: &Job<T>, r: usize, i: usize) {
    let &Job { k, n, .. } = job;
    unsafe {
        let row = k.next_multiple_of(32);
        let (w, a) = (job.w.as_ptr().add(r * k), job.a.as_ptr().add(i * row));
        let mut sums = [[_mm512_setzero_ps(); R]; C];
        // Once for 32 elements, and once for those left at the end.
        macro_rules! step {
            ($at:expr, $mask:expr) => {{
                let mut y = [[_mm512_setzero_ps(); 2]; C];
                for c in 0..C {
                    y[c] = T::load_wide(w.add(c * k + $at), $mask);
                }
                for half in 0..2 {
                    for j in 0..R {
                        let x = _mm512_loadu_ps(a.add(j * row + $at + 16 * half));
                        for c in 0..C {
                            sums[c][j] = _mm512_fmadd_ps(x, y[c][half], sums[c][j]);
                        }
                    }
                }
            }};
        }
        let whole = k / 32 * 32;
        for at in (0..whole).step_by(32) {
            step!(at, !0);
        }
        if whole < k {
            step!(whole, (1u32 << (k - whole)) - 1);
        }
        for (c, sums) in sums.iter().enumerate() {
            for (j, &sum) in sums.iter().enumerate() {
                *job.out.get().add((i + j) * n + r + c) = _mm512_reduce_add_ps(sum);
            }
        }
    }
}

/// Column `r` of the result when `a` has one row. The time goes to reading the weights, which is
/// faster in order than from several rows at once.
///
/// # Safety
/// As in [`tile`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl")]
unsafe fn one_row<T: Stored>(job: &Job<T>, r: usize) {
    /// Registers with sums, for the additions not to wait for one another.
    const WIDE: usize = 4;
    /// How many bytes ahead the weights are asked for: the processor alone does not fill the bandwidth of the memory.
    const AHEAD: usize = 2048;
    let k = job.k;
    unsafe {
        let (w, a) = (job.w.as_ptr().add(r * k), job.a.as_ptr());
        let mut sums = [_mm512_setzero_ps(); WIDE];
        macro_rules! step {
            ($j:expr, $at:expr, $mask:expr) => {
                let y = T::load_wide(w.add($at), $mask);
                for half in 0..2 {
                    let x = _mm512_loadu_ps(a.add($at + 16 * half));
                    sums[$j + half] = _mm512_fmadd_ps(x, y[half], sums[$j + half]);
                }
            };
        }
        let whole = k / (16 * WIDE) * (16 * WIDE);
        for at in (0..whole).step_by(16 * WIDE) {
            for line in (0..16 * WIDE * size_of::<T>()).step_by(64) {
                // An address that nobody reads: it may be past the end.
                _mm_prefetch::<_MM_HINT_T0>(w.add(at).cast::<i8>().wrapping_add(AHEAD + line));
            }
            for j in (0..WIDE).step_by(2) {
                step!(j, at + 16 * j, !0);
            }
        }
        for at in (whole..k).step_by(32) {
            let left = k - at;
            step!(0, at, if left >= 32 { !0 } else { (1u32 << left) - 1 });
        }
        let [a, b, c, d] = sums;
        let sum = _mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d));
        *job.out.get().add(r) = _mm512_reduce_add_ps(sum);
    }
}

/// Columns `r0..r1` of the whole result, by tiles.
///
/// # Safety
/// Nobody else writes these columns.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl")]
unsafe fn rows_wide<T: Stored>(job: &Job<T>, r0: usize, r1: usize) {
    if job.m == 1 {
        // SAFETY: as here.
        return (r0..r1).for_each(|r| unsafe { one_row(job, r) });
    }
    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vl")]
    unsafe fn weights<T: Stored, const R: usize>(job: &Job<T>, i: usize, r0: usize, r1: usize) {
        let mut r = r0;
        unsafe {
            while r + 4 <= r1 {
                tile::<T, 4, R>(job, r, i);
                r += 4;
            }
            while r < r1 {
                tile::<T, 1, R>(job, r, i);
                r += 1;
            }
        }
    }
    let mut i = 0;
    while i < job.m {
        // SAFETY: `i` and the rows after it are below `m`.
        unsafe {
            match job.m - i {
                1 => weights::<T, 1>(job, i, r0, r1),
                2 => weights::<T, 2>(job, i, r0, r1),
                3 => weights::<T, 3>(job, i, r0, r1),
                4 => weights::<T, 4>(job, i, r0, r1),
                5 => weights::<T, 5>(job, i, r0, r1),
                _ => weights::<T, 6>(job, i, r0, r1),
            }
        }
        i += 6;
    }
}

/// The weight row `w` times `R` consecutive rows of `a`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
fn dots<T: Stored, const R: usize>(a: &[f32], w: &[T]) -> [f32; R] {
    /// Registers per activation row, to have enough additions under way.
    const WIDE: usize = 2;
    let k = w.len();
    assert!(a.len() >= R * k);
    let mut sums = [[_mm256_setzero_ps(); WIDE]; R];
    let whole = k / (8 * WIDE) * (8 * WIDE);
    for at in (0..whole).step_by(8 * WIDE) {
        for j in 0..WIDE {
            // SAFETY: `at + 8 * WIDE <= k`, and `a` has `R` rows of `k`.
            unsafe {
                let y = T::load(w.as_ptr().add(at + j * 8));
                for (r, sums) in sums.iter_mut().enumerate() {
                    let x = _mm256_loadu_ps(a.as_ptr().add(r * k + at + j * 8));
                    sums[j] = _mm256_fmadd_ps(x, y, sums[j]);
                }
            }
        }
    }
    let mut last = [0.0f32; 8 * WIDE];
    let last = &mut last[..k - whole];
    T::widen(&w[whole..], last);
    std::array::from_fn(|r| {
        let mut lanes = [0.0f32; 8];
        // SAFETY: room for 8 values.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(sums[r][0], sums[r][1])) };
        let tail = a[r * k + whole..].iter().zip(&*last);
        tail.fold(lanes.iter().sum(), |s, (a, w)| s + a * w)
    })
}

/// [`rows_wide`] without AVX-512.
///
/// # Safety
/// Nobody else writes these columns.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows_avx2<T: Stored>(job: &Job<T>, r0: usize, r1: usize) {
    let &Job { a, w, m, k, n, .. } = job;
    // As many activation rows at a time as fit in the first-level cache.
    let tile = (8 * 1024 / k.max(1)).max(1).next_multiple_of(4);
    for i0 in (0..m).step_by(tile) {
        let end = (i0 + tile).min(m);
        for r in r0..r1 {
            let w = &w[r * k..][..k];
            // SAFETY: only this task writes column `r`.
            let put = |i: usize, y: f32| unsafe { *job.out.get().add(i * n + r) = y };
            let mut i = i0;
            while i + 4 <= end {
                let y = dots::<T, 4>(&a[i * k..], w);
                y.into_iter().enumerate().for_each(|(j, y)| put(i + j, y));
                i += 4;
            }
            while i < end {
                put(i, dots::<T, 1>(&a[i * k..], w)[0]);
                i += 1;
            }
        }
    }
}

/// Whether [`product`] beats `gemm` for `m` rows of `k` values in `f32`, by `n` rows of weights.
pub(super) fn wins([m, k, n]: [usize; 3]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if k >= 64 && m * k * n >= SERIAL {
        return m <= FEW && has_avx2() || m <= FEW_WIDE && has_avx512();
    }
    let _ = (m, k, n);
    false
}

/// `A W^T`: `a` is `m x k`, `w` has `n` rows of `k` and `out` gets all of its `m x n` values.
pub(super) fn product<T: Stored>(a: &[f32], w: &[T], [m, k, n]: [usize; 3], out: &mut [f32]) {
    assert!(a.len() == m * k && w.len() >= n * k && out.len() == m * n);
    let to = Ptr(out.as_mut_ptr());
    let for_tasks = |tasks: usize, f: &(dyn Fn(&mut Vec<f32>, usize) + Sync)| {
        if m * k * n < if k * n < SERIAL { ALONE } else { SERIAL } {
            let mut memory = Vec::new();
            return (0..tasks).for_each(|i| f(&mut memory, i));
        }
        threads::run_with(tasks, Vec::new, f);
    };
    #[cfg(target_arch = "x86_64")]
    {
        let job = Job {
            a,
            w,
            m,
            k,
            n,
            out: Ptr(to.get()),
        };
        let step = (2 * SERIAL / (m * k).max(1)).clamp(16, 256);
        let part = |i: usize| (i * step, ((i + 1) * step).min(n));
        // SAFETY: the instructions were detected, and every task has columns of its own.
        if has_avx512() && m <= FEW_WIDE {
            let a = unsafe { arrange::<T>(a, k) };
            let job = Job { a: &a, ..job };
            return for_tasks(n.div_ceil(step), &|_, i| unsafe {
                rows_wide(&job, part(i).0, part(i).1)
            });
        }
        if has_avx2() && m <= FEW {
            return for_tasks(n.div_ceil(step), &|_, i| unsafe {
                rows_avx2(&job, part(i).0, part(i).1)
            });
        }
    }
    // Blocks of rows that fit in the second-level cache once widened.
    let block = (64 * 1024 / k.max(1)).max(1);
    for_tasks(n.div_ceil(block), &|wide, task| {
        let r = task * block;
        let count = block.min(n - r);
        wide.resize(block * k, 0.0);
        T::widen(&w[r * k..][..count * k], &mut wide[..count * k]);
        // SAFETY: the assert above bounds `a` and `out`; `wide` holds `count` rows, and only
        // this task writes their columns.
        unsafe {
            crate::gemm::gemm(
                m,
                count,
                k,
                to.get().add(r),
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
                crate::gemm::Parallelism::None,
            )
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn arranged_rows_keep_bits_and_zero_padding() {
        if !has_avx512() {
            return;
        }
        for k in 32usize..=96 {
            let a: Vec<_> = (1..=3 * k).map(|i| f32::from_bits(0xff80_0000 | i as u32)).collect();
            let wide = k.next_multiple_of(32);
            // SAFETY: AVX-512 was detected above.
            let (split, plain) = unsafe { (arrange::<bf16>(&a, k), arrange::<f16>(&a, k)) };
            for (r, row) in a.chunks_exact(k).enumerate() {
                for i in 0..wide {
                    let bits = row.get(i).copied().unwrap_or_default().to_bits();
                    let j = i / 32 * 32 + i % 32 / 2 + i % 2 * 16;
                    assert_eq!(split[r * wide + j].to_bits(), bits);
                    assert_eq!(plain[r * wide + i].to_bits(), bits);
                }
            }
        }
    }

    /// Lengths that leave a rest in every loop, and the instruction sets this machine would not
    /// pick by itself.
    #[test]
    fn every_path_gives_the_exact_product() {
        let mut rng = crate::Rng::new(3);
        for (m, k, n) in [
            (1, 64, 9), (1, 87, 9),
            (5, 71, 6),
            (7, 200, 19),
            (17, 131, 34),
            (40, 96, 5),
            (300, 40, 5),
        ] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rng.normal()).collect();
            check(&a, &w, [m, k, n]);
            let half: Vec<f16> = w.iter().map(|&v| f16::from_f32(v)).collect();
            check(&a, &half, [m, k, n]);
            let brain: Vec<bf16> = w.iter().map(|&v| bf16::from_f32(v)).collect();
            check(&a, &brain, [m, k, n]);
        }
    }

    fn check<T: Stored>(a: &[f32], w: &[T], [m, k, n]: [usize; 3]) {
        let mut wide = vec![0.0; w.len()];
        T::widen(w, &mut wide);
        let near = |name: &str, got: &[f32]| {
            for (at, &got) in got.iter().enumerate() {
                let pairs = || a[at / n * k..][..k].iter().zip(&wide[at % n * k..][..k]);
                let want: f64 = pairs().map(|(&a, &w)| a as f64 * w as f64).sum();
                let size: f64 = pairs().map(|(&a, &w)| (a as f64 * w as f64).abs()).sum();
                let error = (got as f64 - want).abs();
                assert!(
                    error <= 1e-6 * size,
                    "{name} {m}x{k}x{n}, value {at}: {got}, not {want}"
                );
            }
        };
        let mut out = vec![f32::NAN; m * n];
        product(a, w, [m, k, n], &mut out);
        near("product", &out);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            out.fill(f32::NAN);
            let job = Job {
                a,
                w,
                m,
                k,
                n,
                out: Ptr(out.as_mut_ptr()),
            };
            // SAFETY: the CPU has the instructions, and nothing else uses `out`.
            unsafe { rows_avx2(&job, 0, n) };
            near("AVX2", &out);
        }
    }
}
