//! The largest or smallest number of each row with AVX-512, in one pass that also looks for NaN: the
//! portable loop takes two, and joining its lanes takes longer than reading a row of 256.

use core::arch::x86_64::*;

/// Writes the extreme of each row of `n` numbers of `x`: NaN if the row has one.
///
/// # Safety
/// The processor must have AVX-512F.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rows(least: bool, x: &[f32], n: usize, out: &mut [f32]) {
    if least { of::<true>(x, n, out) } else { of::<false>(x, n, out) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn of<const LEAST: bool>(x: &[f32], n: usize, out: &mut [f32]) {
    // The second operand where one is NaN: what was found before.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn further<const LEAST: bool>(v: __m512, m: __m512) -> __m512 {
        if LEAST { _mm512_min_ps(v, m) } else { _mm512_max_ps(v, m) }
    }
    let start = _mm512_set1_ps(if LEAST { f32::INFINITY } else { f32::NEG_INFINITY });
    for (x, out) in x.chunks_exact(n).zip(out) {
        let mut m = [start; 4];
        let mut nan: __mmask16 = 0;
        let (blocks, rest) = x.as_chunks::<64>();
        for block in blocks {
            // SAFETY: 16 numbers from each multiple of 16 in the block.
            let v: [__m512; 4] = std::array::from_fn(|k| unsafe { _mm512_loadu_ps(block.as_ptr().add(16 * k)) });
            // Of two registers at a time: whether either has a NaN in some lane.
            nan |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v[0], v[1]) | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v[2], v[3]);
            m = [further::<LEAST>(v[0], m[0]), further::<LEAST>(v[1], m[1]), further::<LEAST>(v[2], m[2]), further::<LEAST>(v[3], m[3])];
        }
        for (k, part) in rest.chunks(16).enumerate() {
            let mask = ((1u32 << part.len()) - 1) as __mmask16;
            // SAFETY: the lanes of the mask are in the part.
            let v = unsafe { _mm512_mask_loadu_ps(start, mask, part.as_ptr()) };
            nan |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
            m[k] = further::<LEAST>(v, m[k]);
        }
        let one = further::<LEAST>(further::<LEAST>(m[0], m[1]), further::<LEAST>(m[2], m[3]));
        let one = if LEAST { _mm512_reduce_min_ps(one) } else { _mm512_reduce_max_ps(one) };
        *out = if nan == 0 { one } else { f32::NAN };
    }
}

#[cfg(test)]
mod tests {
    use std::prelude::v1::*;

    /// Every length, with a NaN, an infinity or the extreme itself in every place.
    #[test]
    fn extremes_of_rows_of_every_length() {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        for n in (1..70).chain([127, 128, 200, 257]) {
            let row: Vec<f32> = (0..n).map(|i| ((i * 37 + 11) % 101) as f32 - 50.0).collect();
            for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 99.0, -99.0] {
                let x: Vec<f32> = (0..n).flat_map(|at| (0..n).map(move |i| (i, at))).map(|(i, at)| if i == at { special } else { row[i] }).collect();
                for least in [false, true] {
                    let mut out = vec![0.0; n];
                    // SAFETY: checked above.
                    unsafe { super::rows(least, &x, n, &mut out) };
                    for (x, y) in x.chunks(n).zip(out) {
                        let want = if special.is_nan() {
                            f32::NAN
                        } else if least {
                            x.iter().copied().fold(f32::INFINITY, f32::min)
                        } else {
                            x.iter().copied().fold(f32::NEG_INFINITY, f32::max)
                        };
                        assert!(want == y || want.is_nan() && y.is_nan(), "{n} {special} {least}: {y} for {want}");
                    }
                }
            }
        }
    }
}
