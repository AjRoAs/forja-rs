//! Resizing, average pooling and their gradients on the CPU: each line of the input is resampled
//! across once, and the lines of the output are sums of those, which stay in the cache. Where the
//! output has fewer lines, the sums go first.

use super::*;
use crate::backend::simd::widest_fma;

/// Outputs of a line that are computed together.
const LANES: usize = 16;
/// Values from which the output is written past the cache, which otherwise reads each line of it
/// from memory before it is overwritten.
const STREAM: usize = 8 << 20;
/// Taps from which each output is a product of two runs of values.
const LONG: usize = 12;
/// The base of positions that are not close together.
const FAR: u32 = u32::MAX;

/// An axis with its taps in blocks of [`LANES`] outputs, and in each block by tap.
struct Across {
    /// The line goes through as it is.
    same: bool,
    out: usize,
    input: usize,
    taps: usize,
    first: Vec<u32>,
    /// `[blocks, taps]`. Inside of the input also where the weight is 0, as past the last output.
    at: Vec<[u32; LANES]>,
    weights: Vec<[f32; LANES]>,
    /// The position that each one of `at` counts from, with 32 values of the input after it, or
    /// [`FAR`] if they count from the start of the line.
    base: Vec<u32>,
    /// `[out, taps]`, as they came.
    rows: Vec<f32>,
}

impl Across {
    fn new(t: &Taps, wide: bool) -> Across {
        let (out, taps) = (t.first.len(), t.taps);
        assert_eq!(t.weights.len(), out * taps);
        let same = out == t.input
            && taps == 1
            && t.first.iter().enumerate().all(|(i, &f)| f as usize == i)
            && t.weights.iter().all(|&w| w == 1.0);
        let (first, rows) = (t.first.clone(), t.weights.clone());
        let mut a = Across { same, out, input: t.input, taps, first, at: vec![], weights: vec![], base: vec![], rows };
        for (&first, weights) in t.first.iter().zip(t.weights.chunks_exact(taps)) {
            let last = weights.iter().rposition(|&w| w != 0.0);
            assert!(last.is_none_or(|k| first as usize + k < t.input), "a tap outside of the input");
        }
        if same || a.long() {
            return a;
        }
        let end = t.input.saturating_sub(1);
        for from in (0..out).step_by(LANES) {
            let last = (from + LANES).min(out) - 1;
            for k in 0..taps {
                let at = |l: usize| (t.first[(from + l).min(last)] as usize + k).min(end) as u32;
                let weight = |l: usize| if from + l > last { 0.0 } else { t.weights[(from + l) * taps + k] };
                let mut at: [u32; LANES] = std::array::from_fn(at);
                let mut base = at.into_iter().fold(t.input.saturating_sub(32) as u32, u32::min);
                if wide && t.input >= 32 && at.iter().all(|&i| i - base < 32) {
                    at.iter_mut().for_each(|i| *i -= base);
                } else {
                    base = FAR;
                }
                a.at.push(at);
                a.base.push(base);
                a.weights.push(std::array::from_fn(weight));
            }
        }
        a
    }
    /// Whether each output is better computed alone.
    fn long(&self) -> bool {
        self.taps >= LONG
    }
}

/// Whether `line_wide` and `sum_wide` can run.
fn has_wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[inline(always)]
fn fused<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// A line of the input to a line of the output.
#[inline(always)]
fn line<const FMA: bool>(x: &[f32], o: &mut [f32], t: &Across) {
    assert!(x.len() == t.input && !x.is_empty() && o.len() == t.out);
    let blocks = t.at.chunks_exact(t.taps).zip(t.weights.chunks_exact(t.taps));
    for (o, (at, weights)) in o.chunks_mut(LANES).zip(blocks) {
        let mut sum = [0.0f32; LANES];
        for (at, w) in at.iter().zip(weights) {
            for l in 0..LANES {
                let v = x[at[l] as usize];
                // A weight of 0 hides what it is next to.
                sum[l] = if w[l] == 0.0 { sum[l] } else { fused::<FMA>(w[l], v, sum[l]) };
            }
        }
        o.copy_from_slice(&sum[..o.len()]);
    }
}
widest_fma!(line_narrow, line, (x: &[f32], o: &mut [f32], t: &Across));

/// [`line`] with each output alone, from the run of the input that it covers.
#[inline(always)]
fn line_long<const FMA: bool>(x: &[f32], o: &mut [f32], t: &Across) {
    assert!(x.len() == t.input && !x.is_empty() && o.len() == t.out);
    for ((o, &first), weights) in o.iter_mut().zip(&t.first).zip(t.rows.chunks_exact(t.taps)) {
        let mut sum = [0.0f32; LANES];
        for (x, w) in x[first as usize..].chunks(LANES).zip(weights.chunks(LANES)) {
            for ((s, &v), &w) in sum.iter_mut().zip(x).zip(w) {
                *s = if w == 0.0 { *s } else { fused::<FMA>(w, v, *s) };
            }
        }
        let half: [f32; 8] = std::array::from_fn(|l| sum[l] + sum[l + 8]);
        let quarter: [f32; 4] = std::array::from_fn(|l| half[l] + half[l + 4]);
        *o = (quarter[0] + quarter[2]) + (quarter[1] + quarter[3]);
    }
}
widest_fma!(line_long_best, line_long, (x: &[f32], o: &mut [f32], t: &Across));

/// [`line`] where the positions of a block are mostly in two registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn line_wide(x: &[f32], o: &mut [f32], t: &Across) {
    use core::arch::x86_64::*;
    assert!(x.len() == t.input && !x.is_empty() && o.len() == t.out);
    let zero = _mm512_setzero_ps();
    for (b, o) in o.chunks_mut(LANES).enumerate() {
        let mut sum = zero;
        for k in b * t.taps..(b + 1) * t.taps {
            let (at, w, base) = (&t.at[k], &t.weights[k], t.base[k]);
            // SAFETY: both arrays have 16 elements. `Across::new` only gives a base with 32 values
            // of the input from it on, and otherwise positions inside of the input, which has the
            // length of `x`.
            let (v, w) = unsafe {
                let at = _mm512_loadu_si512(at.as_ptr().cast());
                let v = if base == FAR {
                    _mm512_i32gather_ps::<4>(at, x.as_ptr())
                } else {
                    let from = x.as_ptr().add(base as usize);
                    _mm512_permutex2var_ps(_mm512_loadu_ps(from), at, _mm512_loadu_ps(from.add(16)))
                };
                (v, _mm512_loadu_ps(w.as_ptr()))
            };
            let used = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(w, zero);
            sum = _mm512_mask3_fmadd_ps(w, v, sum, used);
        }
        let mask = ((1u32 << o.len()) - 1) as __mmask16;
        // SAFETY: the mask has as many lanes as `o`.
        unsafe { _mm512_mask_storeu_ps(o.as_mut_ptr(), mask, sum) };
    }
}

fn line_best(x: &[f32], o: &mut [f32], t: &Across, wide: bool) {
    if t.long() {
        return line_long_best(x, o, t);
    }
    #[cfg(target_arch = "x86_64")]
    if wide {
        // SAFETY: `wide` says that the CPU has the instruction set.
        return unsafe { line_wide(x, o, t) };
    }
    let _ = (wide, &t.base);
    line_narrow(x, o, t);
}

/// `o` as the sum of some lines, each times its weight, times `factor`.
#[inline(always)]
fn sum<const FMA: bool>(lines: &[(f32, &[f32])], factor: f32, o: &mut [f32]) {
    let ((w, x), rest) = lines.split_first().expect("a line to add");
    o.iter_mut().zip(*x).for_each(|(o, &v)| *o = w * v);
    for (w, x) in rest {
        o.iter_mut().zip(*x).for_each(|(o, &v)| *o = fused::<FMA>(*w, v, *o));
    }
    if factor != 1.0 {
        o.iter_mut().for_each(|v| *v *= factor);
    }
}
widest_fma!(sum_narrow, sum, (lines: &[(f32, &[f32])], factor: f32, o: &mut [f32]));

/// [`sum`] a register at a time, past the cache with `stream` where `o` allows it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn sum_wide(lines: &[(f32, &[f32])], factor: f32, o: &mut [f32], stream: bool) {
    use core::arch::x86_64::*;
    let (&(w0, x0), rest) = lines.split_first().expect("a line to add");
    assert!(lines.iter().all(|l| l.1.len() == o.len()));
    let stream = stream && o.as_ptr().addr().is_multiple_of(64);
    let (w0, by) = (_mm512_set1_ps(w0), _mm512_set1_ps(factor));
    let len = o.len();
    for i in (0..len).step_by(LANES) {
        let n = LANES.min(len - i);
        let mask = ((1u32 << n) - 1) as __mmask16;
        // SAFETY: every line has `len` values, and the mask those that are left from `i` on.
        unsafe {
            let mut v = _mm512_mul_ps(w0, _mm512_maskz_loadu_ps(mask, x0.as_ptr().add(i)));
            for (w, x) in rest {
                v = _mm512_fmadd_ps(_mm512_set1_ps(*w), _mm512_maskz_loadu_ps(mask, x.as_ptr().add(i)), v);
            }
            if factor != 1.0 {
                v = _mm512_mul_ps(v, by);
            }
            if stream && n == LANES {
                _mm512_stream_ps(o.as_mut_ptr().add(i), v);
            } else {
                _mm512_mask_storeu_ps(o.as_mut_ptr().add(i), mask, v);
            }
        }
    }
}

fn sum_best(lines: &[(f32, &[f32])], factor: f32, o: &mut [f32], [wide, stream]: [bool; 2]) {
    #[cfg(target_arch = "x86_64")]
    if wide {
        // SAFETY: `wide` says that the CPU has the instruction set.
        return unsafe { sum_wide(lines, factor, o, stream) };
    }
    let _ = (wide, stream);
    sum_narrow(lines, factor, o);
}

pub(super) fn resample(a: &[f32], planes: usize, axes: [&Taps; 2], factor: f32) -> Buf {
    resample_with(a, planes, axes, factor, has_wide())
}

fn resample_with(a: &[f32], planes: usize, [down, across]: [&Taps; 2], factor: f32, wide: bool) -> Buf {
    let (h, w, oh, ow) = (down.input, across.input, down.first.len(), across.first.len());
    assert!(a.len() >= planes * h * w && down.weights.len() == oh * down.taps);
    let mut out = scratch(planes * oh * ow);
    if out.is_empty() {
        return buf(out);
    }
    if h * w == 0 {
        out.fill(0.0);
        return buf(out);
    }
    let t = Across::new(across, wide);
    let stream = out.len() >= STREAM;
    // Values that go through each step, where one across costs about twice as much.
    let (lines, taps) = (oh * down.taps, 2 * t.taps);
    let sums_first = !t.same && lines * w + oh * ow * taps < lines.min(h) * ow * taps + lines * ow;
    let whole = t.same || sums_first;
    for_rows(&mut out, ow, |s, chunk| {
        // The last lines that were resampled across, each at its number modulo the taps.
        let mut kept = vec![0.0f32; if whole { 0 } else { down.taps * ow }];
        let mut which = vec![usize::MAX; down.taps];
        let mut added = vec![0.0f32; if sums_first { w } else { 0 }];
        for (i, o) in chunk.chunks_exact_mut(ow).enumerate() {
            let (plane, y) = ((s / ow + i) / oh, (s / ow + i) % oh);
            let first = down.first[y] as usize;
            let weights = down.weights[y * down.taps..][..down.taps].iter().enumerate();
            let used = weights.filter(|t| *t.1 != 0.0).map(|(k, &weight)| {
                assert!(first + k < h, "a tap outside of the input");
                (weight, plane * h + first + k)
            });
            let input = |row: usize| &a[row * w..][..w];
            let count = used.clone().count();
            if count == 0 {
                o.fill(0.0);
                continue;
            }
            if !whole {
                for (_, row) in used.clone() {
                    let slot = row % down.taps;
                    if which[slot] != row {
                        line_best(input(row), &mut kept[slot * ow..][..ow], &t, wide);
                        which[slot] = row;
                    }
                }
            }
            let line = |(weight, row): (f32, usize)| {
                (weight, if whole { input(row) } else { &kept[row % down.taps * ow..][..ow] })
            };
            let (to, stream) = if sums_first { (&mut added[..], false) } else { (&mut o[..], stream) };
            // Few lines, as almost always, need no memory of their own.
            let mut some: [(f32, &[f32]); 4] = [(0.0, &[]); 4];
            if count <= some.len() {
                some.iter_mut().zip(used).for_each(|(s, l)| *s = line(l));
                sum_best(&some[..count], factor, to, [wide, stream]);
            } else {
                sum_best(&used.map(line).collect::<Vec<_>>(), factor, to, [wide, stream]);
            }
            if sums_first {
                line_best(&added, o, &t, wide);
            }
        }
        #[cfg(target_arch = "x86_64")]
        if stream {
            // SAFETY: every x86-64 has it.
            unsafe { core::arch::x86_64::_mm_sfence() };
        }
    });
    buf(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every output against its definition: taps near and far, few and many, and lines of any
    /// length.
    #[test]
    fn lines_are_the_sums_of_their_taps() {
        for (h, w) in [(1, 1), (3, 5), (9, 31), (12, 32), (7, 50), (40, 113)] {
            for (oh, ow, down, across) in [(5, 7, 1, 1), (9, 33, 2, 2), (3, 16, 3, 4), (2, 3, 20, 25), (17, 64, 1, 13)] {
                let axis = |input: usize, out: usize, taps: usize| {
                    let taps = taps.min(input);
                    let first = (0..out).map(|i| (i * 7919 % (input - taps + 1)) as u32).collect();
                    let weight = |i: usize| if i % 5 == 3 { 0.0 } else { (i % 11) as f32 - 4.5 };
                    Taps { input, first, taps, weights: (0..out * taps).map(weight).collect() }
                };
                let (down, across) = (axis(h, oh, down), axis(w, ow, across));
                let a: Vec<f32> = (0..2 * h * w).map(|i| (i * 31 % 17) as f32 - 8.0).collect();
                for wide in [false, has_wide()] {
                    let y = resample_with(&a, 2, [&down, &across], 0.5, wide);
                    for (i, &y) in data(&y).iter().enumerate() {
                        let (p, r, c) = (i / (oh * ow), i / ow % oh, i % ow);
                        let mut want = 0.0;
                        for u in 0..down.taps {
                            for v in 0..across.taps {
                                let at = (p * h + down.first[r] as usize + u) * w + across.first[c] as usize + v;
                                want += down.weights[r * down.taps + u] * across.weights[c * across.taps + v] * a[at];
                            }
                        }
                        // Quarters of whole numbers: exact.
                        assert_eq!(y, 0.5 * want, "{h}x{w} to {oh}x{ow} at {i}, {wide}");
                    }
                }
            }
        }
    }
}
