//! Registers of the running CPU as a type, for loops that the compiler does not vectorize well by itself.
//!
//! With arrays of 16 numbers instead, the compiler took the butterflies of the Fourier transform apart and
//! went through the stack with pieces of other sizes than it had stored: 6 to 10 times slower.

use std::prelude::v1::*;

/// The most numbers that a vector has.
pub(super) const MOST: usize = 16;

/// Numbers that are computed together. Every method is always inlined, so that it gets the instructions of
/// its caller: those of x86 may only be used under the `target_feature` of theirs.
pub(super) trait Vector: Copy {
    type Num: Copy + Default;
    const LEN: usize;
    fn splat(v: Self::Num) -> Self;
    /// The first [`Vector::LEN`] of `v`.
    fn load(v: &[Self::Num]) -> Self;
    fn store(self, v: &mut [Self::Num]);
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    /// `self * b + c`.
    fn mul_add(self, b: Self, c: Self) -> Self;
    /// `self * b - c`.
    fn mul_sub(self, b: Self, c: Self) -> Self;
    /// Rows to columns, of the first [`Vector::LEN`] rows.
    fn transpose(m: &mut [Self; MOST]);
    /// The last lane first.
    fn reverse(self) -> Self;
    /// The numbers at even and at odd places of `a` and then `b`.
    fn unzip(a: Self, b: Self) -> (Self, Self);
    /// The inverse of [`Vector::unzip`].
    fn zip(a: Self, b: Self) -> (Self, Self);
}

/// Without instructions of its own: whatever the compiler makes of loops.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct Lanes<T, const W: usize>([T; W]);

macro_rules! lanes {
    ($t:ident, $w:literal) => {
        impl Vector for Lanes<$t, $w> {
            type Num = $t;
            const LEN: usize = $w;
            #[inline(always)]
            fn splat(v: $t) -> Self {
                Lanes([v; $w])
            }
            #[inline(always)]
            fn load(v: &[$t]) -> Self {
                Lanes(*v.first_chunk().unwrap())
            }
            #[inline(always)]
            fn store(self, v: &mut [$t]) {
                *v.first_chunk_mut().unwrap() = self.0;
            }
            #[inline(always)]
            fn add(mut self, b: Self) -> Self {
                for i in 0..$w {
                    self.0[i] += b.0[i];
                }
                self
            }
            #[inline(always)]
            fn sub(mut self, b: Self) -> Self {
                for i in 0..$w {
                    self.0[i] -= b.0[i];
                }
                self
            }
            #[inline(always)]
            fn mul(mut self, b: Self) -> Self {
                for i in 0..$w {
                    self.0[i] *= b.0[i];
                }
                self
            }
            #[inline(always)]
            fn mul_add(mut self, b: Self, c: Self) -> Self {
                for i in 0..$w {
                    // Elsewhere it may be a call to a library.
                    self.0[i] = if cfg!(target_arch = "aarch64") {
                        self.0[i].mul_add(b.0[i], c.0[i])
                    } else {
                        self.0[i] * b.0[i] + c.0[i]
                    };
                }
                self
            }
            #[inline(always)]
            fn mul_sub(self, b: Self, c: Self) -> Self {
                self.mul_add(b, Self::splat(0.0).sub(c))
            }
            #[inline(always)]
            fn transpose(m: &mut [Self; MOST]) {
                for i in 0..$w {
                    for j in 0..i {
                        (m[i].0[j], m[j].0[i]) = (m[j].0[i], m[i].0[j]);
                    }
                }
            }
            #[inline(always)]
            fn reverse(mut self) -> Self {
                self.0.reverse();
                self
            }
            #[inline(always)]
            fn unzip(a: Self, b: Self) -> (Self, Self) {
                let (mut even, mut odd) = (a, b);
                for i in 0..$w / 2 {
                    (even.0[i], even.0[i + $w / 2]) = (a.0[2 * i], b.0[2 * i]);
                    (odd.0[i], odd.0[i + $w / 2]) = (a.0[2 * i + 1], b.0[2 * i + 1]);
                }
                (even, odd)
            }
            #[inline(always)]
            fn zip(a: Self, b: Self) -> (Self, Self) {
                let (mut low, mut high) = (a, b);
                for i in 0..$w / 2 {
                    (low.0[2 * i], low.0[2 * i + 1]) = (a.0[i], b.0[i]);
                    (high.0[2 * i], high.0[2 * i + 1]) = (a.0[i + $w / 2], b.0[i + $w / 2]);
                }
                (low, high)
            }
        }
    };
}
lanes!(f32, 16);
lanes!(f64, 8);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{MOST, Vector};
    use std::arch::x86_64::*;

    macro_rules! vector {
        (
            $v:ident, $t:ident, $len:literal, $splat:ident, $load:ident, $store:ident, $add:ident, $sub:ident,
            $mul:ident, $mul_add:ident, $mul_sub:ident, $transpose:ident, $reverse:ident, $unzip:ident, $zip:ident
        ) => {
            // SAFETY of all: a function with the instructions calls them, as the trait asks, and the
            // slices are checked.
            impl Vector for $v {
                type Num = $t;
                const LEN: usize = $len;
                #[inline(always)]
                fn splat(v: $t) -> Self {
                    unsafe { $splat(v) }
                }
                #[inline(always)]
                fn load(v: &[$t]) -> Self {
                    unsafe { $load(v[..$len].as_ptr()) }
                }
                #[inline(always)]
                fn store(self, v: &mut [$t]) {
                    unsafe { $store(v[..$len].as_mut_ptr(), self) }
                }
                #[inline(always)]
                fn add(self, b: Self) -> Self {
                    unsafe { $add(self, b) }
                }
                #[inline(always)]
                fn sub(self, b: Self) -> Self {
                    unsafe { $sub(self, b) }
                }
                #[inline(always)]
                fn mul(self, b: Self) -> Self {
                    unsafe { $mul(self, b) }
                }
                #[inline(always)]
                fn mul_add(self, b: Self, c: Self) -> Self {
                    unsafe { $mul_add(self, b, c) }
                }
                #[inline(always)]
                fn mul_sub(self, b: Self, c: Self) -> Self {
                    unsafe { $mul_sub(self, b, c) }
                }
                #[inline(always)]
                fn transpose(m: &mut [Self; MOST]) {
                    unsafe { $transpose(m) }
                }
                #[inline(always)]
                fn reverse(self) -> Self {
                    unsafe { $reverse(self) }
                }
                #[inline(always)]
                fn unzip(a: Self, b: Self) -> (Self, Self) {
                    unsafe { $unzip(a, b) }
                }
                #[inline(always)]
                fn zip(a: Self, b: Self) -> (Self, Self) {
                    unsafe { $zip(a, b) }
                }
            }
        };
    }
    vector!(
        __m512, f32, 16, _mm512_set1_ps, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_add_ps, _mm512_sub_ps,
        _mm512_mul_ps, _mm512_fmadd_ps, _mm512_fmsub_ps, transpose_512, reverse_512, unzip_512, zip_512
    );
    vector!(
        __m512d, f64, 8, _mm512_set1_pd, _mm512_loadu_pd, _mm512_storeu_pd, _mm512_add_pd, _mm512_sub_pd,
        _mm512_mul_pd, _mm512_fmadd_pd, _mm512_fmsub_pd, transpose_512d, reverse_512d, unzip_512d, zip_512d
    );
    vector!(
        __m256, f32, 8, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_add_ps, _mm256_sub_ps,
        _mm256_mul_ps, _mm256_fmadd_ps, _mm256_fmsub_ps, transpose_256, reverse_256, unzip_256, zip_256
    );
    vector!(
        __m256d, f64, 4, _mm256_set1_pd, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_add_pd, _mm256_sub_pd,
        _mm256_mul_pd, _mm256_fmadd_pd, _mm256_fmsub_pd, transpose_256d, reverse_256d, unzip_256d, zip_256d
    );

    /// Rows `from`, `from + by`... of four quarters each, to columns `at`, `at + to`...
    macro_rules! quarters {
        ($shuffle:ident, $x:ident, $m:ident, $j:expr, $by:literal) => {
            let (a, b, c, d) = ($x[$j], $x[$j + $by], $x[$j + 2 * $by], $x[$j + 3 * $by]);
            let (p, q) = ($shuffle::<0x88>(a, b), $shuffle::<0xDD>(a, b));
            let (r, s) = ($shuffle::<0x88>(c, d), $shuffle::<0xDD>(c, d));
            $m[$j] = $shuffle::<0x88>(p, r);
            $m[$j + $by] = $shuffle::<0x88>(q, s);
            $m[$j + 2 * $by] = $shuffle::<0xDD>(p, r);
            $m[$j + 3 * $by] = $shuffle::<0xDD>(q, s);
        };
    }

    #[inline(always)]
    unsafe fn reverse_512(a: __m512) -> __m512 {
        unsafe { _mm512_permutexvar_ps(_mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), a) }
    }
    #[inline(always)]
    unsafe fn reverse_512d(a: __m512d) -> __m512d {
        unsafe { _mm512_permutexvar_pd(_mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0), a) }
    }
    #[inline(always)]
    unsafe fn reverse_256(a: __m256) -> __m256 {
        unsafe { _mm256_permutevar8x32_ps(a, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)) }
    }
    #[inline(always)]
    unsafe fn reverse_256d(a: __m256d) -> __m256d {
        unsafe { _mm256_permute4x64_pd::<0x1B>(a) }
    }
    #[inline(always)]
    unsafe fn transpose_512(m: &mut [__m512; MOST]) {
        unsafe {
            let mut x = *m;
            for i in 0..4 {
                let (a, b, c, d) = (m[4 * i], m[4 * i + 1], m[4 * i + 2], m[4 * i + 3]);
                let (p, q) = (_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
                let (r, s) = (_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
                // Not with `map`: it stays as a call, with the registers in memory.
                let (p, q) = (_mm512_castps_pd(p), _mm512_castps_pd(q));
                let (r, s) = (_mm512_castps_pd(r), _mm512_castps_pd(s));
                x[4 * i] = _mm512_castpd_ps(_mm512_unpacklo_pd(p, r));
                x[4 * i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(p, r));
                x[4 * i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(q, s));
                x[4 * i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(q, s));
            }
            for j in 0..4 {
                quarters!(_mm512_shuffle_f32x4, x, m, j, 4);
            }
        }
    }
    #[inline(always)]
    unsafe fn transpose_512d(m: &mut [__m512d; MOST]) {
        unsafe {
            let mut x = *m;
            for i in 0..4 {
                x[2 * i] = _mm512_unpacklo_pd(m[2 * i], m[2 * i + 1]);
                x[2 * i + 1] = _mm512_unpackhi_pd(m[2 * i], m[2 * i + 1]);
            }
            for j in 0..2 {
                quarters!(_mm512_shuffle_f64x2, x, m, j, 2);
            }
        }
    }
    #[inline(always)]
    unsafe fn transpose_256(m: &mut [__m256; MOST]) {
        unsafe {
            let mut x = *m;
            for i in 0..2 {
                let (a, b, c, d) = (m[4 * i], m[4 * i + 1], m[4 * i + 2], m[4 * i + 3]);
                let (p, q) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
                let (r, s) = (_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
                x[4 * i] = _mm256_shuffle_ps::<0x44>(p, r);
                x[4 * i + 1] = _mm256_shuffle_ps::<0xEE>(p, r);
                x[4 * i + 2] = _mm256_shuffle_ps::<0x44>(q, s);
                x[4 * i + 3] = _mm256_shuffle_ps::<0xEE>(q, s);
            }
            for j in 0..4 {
                m[j] = _mm256_permute2f128_ps::<0x20>(x[j], x[4 + j]);
                m[4 + j] = _mm256_permute2f128_ps::<0x31>(x[j], x[4 + j]);
            }
        }
    }
    #[inline(always)]
    unsafe fn transpose_256d(m: &mut [__m256d; MOST]) {
        unsafe {
            let (a, b) = (_mm256_unpacklo_pd(m[0], m[1]), _mm256_unpackhi_pd(m[0], m[1]));
            let (c, d) = (_mm256_unpacklo_pd(m[2], m[3]), _mm256_unpackhi_pd(m[2], m[3]));
            m[0] = _mm256_permute2f128_pd::<0x20>(a, c);
            m[1] = _mm256_permute2f128_pd::<0x20>(b, d);
            m[2] = _mm256_permute2f128_pd::<0x31>(a, c);
            m[3] = _mm256_permute2f128_pd::<0x31>(b, d);
        }
    }

    #[inline(always)]
    unsafe fn unzip_512(a: __m512, b: __m512) -> (__m512, __m512) {
        unsafe {
            let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
            (_mm512_permutex2var_ps(a, even, b), _mm512_permutex2var_ps(a, odd, b))
        }
    }
    #[inline(always)]
    unsafe fn zip_512(a: __m512, b: __m512) -> (__m512, __m512) {
        unsafe {
            let low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let high = _mm512_add_epi32(low, _mm512_set1_epi32(8));
            (_mm512_permutex2var_ps(a, low, b), _mm512_permutex2var_ps(a, high, b))
        }
    }
    #[inline(always)]
    unsafe fn unzip_512d(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
        unsafe {
            let even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let odd = _mm512_add_epi64(even, _mm512_set1_epi64(1));
            (_mm512_permutex2var_pd(a, even, b), _mm512_permutex2var_pd(a, odd, b))
        }
    }
    #[inline(always)]
    unsafe fn zip_512d(a: __m512d, b: __m512d) -> (__m512d, __m512d) {
        unsafe {
            let low = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
            let high = _mm512_add_epi64(low, _mm512_set1_epi64(4));
            (_mm512_permutex2var_pd(a, low, b), _mm512_permutex2var_pd(a, high, b))
        }
    }
    #[inline(always)]
    unsafe fn unzip_256(a: __m256, b: __m256) -> (__m256, __m256) {
        unsafe {
            let order = |v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(v)));
            (order(_mm256_shuffle_ps::<0x88>(a, b)), order(_mm256_shuffle_ps::<0xDD>(a, b)))
        }
    }
    #[inline(always)]
    unsafe fn zip_256(a: __m256, b: __m256) -> (__m256, __m256) {
        unsafe {
            let (low, high) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            (_mm256_permute2f128_ps::<0x20>(low, high), _mm256_permute2f128_ps::<0x31>(low, high))
        }
    }
    #[inline(always)]
    unsafe fn unzip_256d(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let (even, odd) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
            (_mm256_permute4x64_pd::<0xD8>(even), _mm256_permute4x64_pd::<0xD8>(odd))
        }
    }
    #[inline(always)]
    unsafe fn zip_256d(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let (low, high) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
            (_mm256_permute2f128_pd::<0x20>(low, high), _mm256_permute2f128_pd::<0x31>(low, high))
        }
    }
}
