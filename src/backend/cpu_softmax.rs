//! Softmax over the last axis with AVX-512: masks take the place of the scalar loop over what is
//! left of a row, which is the whole row when it has 10 classes, and a large result is written
//! past the cache, which otherwise reads every line of it from memory before overwriting it.

use super::log_sum;
use core::arch::x86_64::*;

/// Rows up to this length are computed in memory of the thread and then written once. That
/// memory has a register more, to store whole ones: a masked store holds up the load after it.
const NEAR: usize = 4096;

#[repr(align(64))]
struct Near([f32; NEAR + 16]);

/// `e^x` for `x <= 0`, the same formula as the one for any processor: about 1e-7 relative, 0 below
/// the smallest normal number, and NaN stays NaN.
#[inline]
#[target_feature(enable = "avx512f")]
fn exp_neg(x: __m512) -> __m512 {
    let low = _mm512_set1_ps(-87.0);
    // The maximum gives its second operand when one of them is NaN.
    let c = _mm512_max_ps(low, x);
    let n = _mm512_roundscale_ps::<8>(_mm512_mul_ps(c, _mm512_set1_ps(core::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_359_4), c);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.121_944_4e-4), r);
    let p = _mm512_set1_ps(1.987_569_1e-4);
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.398_199_9e-3));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333_452e-3));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.166_579_6e-2));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.666_666_5e-1));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    let p = _mm512_add_ps(
        _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r),
        _mm512_set1_ps(1.0),
    );
    // Not below -87, which is also true of NaN.
    let keep = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(x, low);
    _mm512_maskz_scalef_ps(keep, p, n)
}

/// The first `n` lanes, for `n` up to 16.
#[inline(always)]
fn first(n: usize) -> __mmask16 {
    ((1u32 << n) - 1) as __mmask16
}

/// Rows that fit in one register never touch memory between reading and writing.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn short(x: *const f32, out: *mut f32, rows: usize, n: usize, log: bool) {
    let k = first(n);
    let lowest = _mm512_set1_ps(f32::NEG_INFINITY);
    for i in 0..rows {
        // SAFETY: masked loads and stores only touch the lanes of the mask, which the caller owns.
        let v = unsafe { _mm512_mask_loadu_ps(lowest, k, x.add(i * n)) };
        let m = _mm512_set1_ps(_mm512_reduce_max_ps(v));
        let d = _mm512_sub_ps(v, m);
        let e = exp_neg(d);
        // The maxima count 1 each whatever their exponential is: that of an infinite one is NaN.
        let tie = _mm512_mask_cmp_ps_mask::<_CMP_EQ_OQ>(k, v, m);
        let rest = _mm512_mask_reduce_add_ps(k & !tie, e);
        let ties = tie.count_ones() as f32;
        let o = if log {
            _mm512_sub_ps(d, _mm512_set1_ps(log_sum(rest, ties)))
        } else {
            _mm512_div_ps(e, _mm512_set1_ps(rest + ties))
        };
        unsafe { _mm512_mask_storeu_ps(out.add(i * n), k, o) };
    }
}

/// The maximum of `n > 16` values.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn max(x: *const f32, n: usize) -> f32 {
    let mut m = [_mm512_set1_ps(f32::NEG_INFINITY); 4];
    let mut j = 0;
    // SAFETY: every load stays within the `n` values of the caller.
    unsafe {
        while j + 64 <= n {
            for (l, m) in m.iter_mut().enumerate() {
                *m = _mm512_max_ps(_mm512_loadu_ps(x.add(j + 16 * l)), *m);
            }
            j += 64;
        }
        while j + 16 <= n {
            m[0] = _mm512_max_ps(_mm512_loadu_ps(x.add(j)), m[0]);
            j += 16;
        }
        m[1] = _mm512_mask_max_ps(
            m[1],
            first(n - j),
            _mm512_maskz_loadu_ps(first(n - j), x.add(j)),
            m[1],
        );
    }
    _mm512_reduce_max_ps(_mm512_max_ps(
        _mm512_max_ps(m[0], m[1]),
        _mm512_max_ps(m[2], m[3]),
    ))
}

/// The end of a row that does not fill a cache line, which the start of the next row completes.
/// Writing the two parts apart would bring the line from memory, and that wait is longer than the
/// work of a short row.
struct Carry {
    line: __m512,
    len: usize,
}

/// Writes the `n` values of a row at `out`: `f(j, mask)` gives lanes `mask` of the 16 from `j` on,
/// which may start before the row when the mask leaves those out. With `carry` whole cache lines
/// go past the cache, rows of over 16 values follow each other, and the last one leaves its end
/// in `carry`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn write(
    out: *mut f32,
    n: usize,
    carry: Option<&mut Carry>,
    f: impl Fn(isize, __mmask16) -> __m512,
) {
    let mut j = 0;
    // SAFETY: stores stay within the rows, and streamed ones start at a cache line.
    unsafe {
        let Some(carry) = carry else {
            while j + 16 <= n {
                _mm512_storeu_ps(out.add(j), f(j as isize, !0));
                j += 16;
            }
            if j < n {
                _mm512_mask_storeu_ps(out.add(j), first(n - j), f(j as isize, first(n - j)));
            }
            return;
        };
        // Under 16, since the addresses of values are multiples of their 4 bytes.
        let head = out.align_offset(64).min(n);
        if carry.len > 0 {
            // The row before ended `carry.len` values into this line, and `head` is the rest.
            let new = !first(carry.len);
            let line = _mm512_mask_blend_ps(new, carry.line, f(-(carry.len as isize), new));
            _mm512_stream_ps(out.sub(carry.len), line);
        } else if head > 0 {
            _mm512_mask_storeu_ps(out, first(head), f(0, first(head)));
        }
        j = head;
        while j + 16 <= n {
            _mm512_stream_ps(out.add(j), f(j as isize, !0));
            j += 16;
        }
        (carry.line, carry.len) = (f(j as isize, first(n - j)), n - j);
    }
}

/// Softmax of each row of `n` values. With `stream` the result is written past the cache.
///
/// # Safety
/// The processor must have AVX-512F, and `x` and `out` hold the same whole number of rows.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn rows(x: &[f32], out: &mut [f32], n: usize, log: bool, stream: bool) {
    debug_assert!(x.len() == out.len() && x.len().is_multiple_of(n));
    let count = x.len() / n;
    if n <= 16 {
        // SAFETY: `count` rows of `n` values on both sides.
        return unsafe { short(x.as_ptr(), out.as_mut_ptr(), count, n, log) };
    }
    let mut near = Near([0.0; NEAR + 16]);
    // Longer rows are computed where they go, which a streamed store could not read back.
    let stream = stream && n <= NEAR;
    let mut carry = Carry {
        line: _mm512_setzero_ps(),
        len: 0,
    };
    for i in 0..count {
        // SAFETY: row `i` of both, `n` values each; `near` holds a row when it is used.
        unsafe {
            let (x, out) = (x.as_ptr().add(i * n), out.as_mut_ptr().add(i * n));
            let m = _mm512_set1_ps(max(x, n));
            let e = if n <= NEAR { near.0.as_mut_ptr() } else { out };
            // The exponentials, their sum without the maxima, and how many maxima there are.
            let (mut sums, mut ties) = ([_mm512_setzero_ps(); 2], 0);
            let mut j = 0;
            while j + 32 <= n {
                for (l, s) in sums.iter_mut().enumerate() {
                    let v = _mm512_loadu_ps(x.add(j + 16 * l));
                    let y = exp_neg(_mm512_sub_ps(v, m));
                    _mm512_storeu_ps(e.add(j + 16 * l), y);
                    let tie = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(v, m);
                    *s = _mm512_mask_add_ps(*s, !tie, *s, y);
                    ties += tie.count_ones();
                }
                j += 32;
            }
            while j < n {
                let k = first((n - j).min(16));
                let v = _mm512_maskz_loadu_ps(k, x.add(j));
                let y = exp_neg(_mm512_sub_ps(v, m));
                if n <= NEAR {
                    _mm512_storeu_ps(e.add(j), y);
                } else {
                    _mm512_mask_storeu_ps(e.add(j), k, y);
                }
                let tie = _mm512_mask_cmp_ps_mask::<_CMP_EQ_OQ>(k, v, m);
                sums[0] = _mm512_mask_add_ps(sums[0], k & !tie, sums[0], y);
                ties += tie.count_ones();
                j += 16;
            }
            let rest = _mm512_reduce_add_ps(_mm512_add_ps(sums[0], sums[1]));
            let carry = stream.then_some(&mut carry);
            if log {
                let l = _mm512_set1_ps(log_sum(rest, ties as f32));
                write(out, n, carry, |j, k| {
                    let v = _mm512_maskz_loadu_ps(k, x.wrapping_offset(j));
                    _mm512_sub_ps(_mm512_sub_ps(v, m), l)
                });
            } else {
                let s = _mm512_set1_ps(rest + ties as f32);
                write(out, n, carry, |j, k| {
                    _mm512_div_ps(_mm512_maskz_loadu_ps(k, e.wrapping_offset(j)), s)
                });
            }
        }
    }
    if stream {
        // SAFETY: the last `carry.len` values of `out`.
        unsafe {
            let end = out.as_mut_ptr().add(out.len() - carry.len);
            _mm512_mask_storeu_ps(end, first(carry.len), carry.line);
        }
        // Streamed stores are only ordered with respect to other threads after this.
        _mm_sfence();
    }
}
