//! Matrix products for one core without SIMD, called as the crate `gemm`.
//!
//! That crate also builds without `std`, but it copies both matrices to memory of its own and brings
//! kernels for complex numbers and half precision. A microcontroller has neither the memory nor the
//! caches that the copies are for.

use core::any::TypeId;
use core::mem::transmute_copy;
use core::ops::{Add, Mul};

#[derive(Clone, Copy)]
pub enum Parallelism {
    None,
    /// The same as `None`.
    Rayon(usize),
}

/// Rows and columns of the block whose sums stay in registers: 16 of the 32 that an Arm FPU has.
const BLOCK: usize = 4;

/// `dst = alpha * dst + beta * lhs * rhs`, or without the first term unless `read_dst`, for `lhs` of
/// `m x k` and `rhs` of `k x n`. Strides are in elements. The numbers are real: nothing is
/// conjugated. `T` is `f32` or `f64`.
///
/// # Safety
/// The three matrices have to be readable, and `dst` writable, at every position that the sizes and
/// strides reach, and `dst` must not overlap the others.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm<T: Copy + 'static>(
    m: usize,
    n: usize,
    k: usize,
    dst: *mut T,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const T,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const T,
    rhs_cs: isize,
    rhs_rs: isize,
    alpha: T,
    beta: T,
    _conj_dst: bool,
    _conj_lhs: bool,
    _conj_rhs: bool,
    _parallelism: Parallelism,
) {
    macro_rules! run {
        ($real:ty, $product:ident) => {
            // SAFETY: `T` is `$real`, and the caller answers for the rest.
            unsafe {
                $product(
                    [m, n, k],
                    (dst.cast(), [dst_rs, dst_cs]),
                    (lhs.cast(), [lhs_rs, lhs_cs]),
                    (rhs.cast(), [rhs_rs, rhs_cs]),
                    read_dst.then(|| transmute_copy(&alpha)),
                    transmute_copy(&beta),
                )
            }
        };
    }
    if TypeId::of::<T>() == TypeId::of::<f32>() {
        run!(f32, product_f32)
    } else if TypeId::of::<T>() == TypeId::of::<f64>() {
        run!(f64, product_f64)
    } else {
        unreachable!("products are of f32 or f64")
    }
}

/// A matrix and its row and column strides.
type At<P> = (P, [isize; 2]);

/// The two products as functions without type parameters, which this crate compiles itself: a program
/// can ask for speed here and for size everywhere else.
macro_rules! products {
    ($($name:ident $t:ty),+) => {$(
        /// # Safety
        /// That of [`product`].
        #[inline(never)]
        unsafe fn $name(
            sizes: [usize; 3],
            dst: At<*mut $t>,
            lhs: At<*const $t>,
            rhs: At<*const $t>,
            alpha: Option<$t>,
            beta: $t,
        ) {
            // SAFETY: as the caller says.
            unsafe { product(sizes, dst, lhs, rhs, alpha, beta) }
        }
    )+};
}
products!(product_f32 f32, product_f64 f64);

/// [`gemm`], with row and column strides next to each matrix, and `alpha` only if `dst` is read.
///
/// # Safety
/// The same.
#[inline(always)]
unsafe fn product<T: Copy + Default + Add<Output = T> + Mul<Output = T>>(
    [m, n, k]: [usize; 3],
    (dst, [dst_rs, dst_cs]): At<*mut T>,
    (lhs, [lhs_rs, lhs_cs]): At<*const T>,
    (rhs, [rhs_rs, rhs_cs]): At<*const T>,
    alpha: Option<T>,
    beta: T,
) {
    let mut sums = [[T::default(); BLOCK]; BLOCK];
    for i in (0..m).step_by(BLOCK) {
        for j in (0..n).step_by(BLOCK) {
            let (rows, cols) = (BLOCK.min(m - i), BLOCK.min(n - j));
            // SAFETY: the caller answers for every position below `m`, `n` and `k`.
            unsafe {
                let a = Lines {
                    at: lhs.offset(i as isize * lhs_rs),
                    line: lhs_rs,
                    step: lhs_cs,
                };
                let b = Lines {
                    at: rhs.offset(j as isize * rhs_cs),
                    line: rhs_cs,
                    step: rhs_rs,
                };
                match (rows, cols) {
                    (BLOCK, BLOCK) => block::<T, BLOCK, BLOCK>(k, a, b, &mut sums),
                    // A vector times a matrix, as a linear layer on one input.
                    (1, BLOCK) => block::<T, 1, BLOCK>(k, a, b, &mut sums),
                    _ => {
                        for (r, sums) in sums.iter_mut().enumerate().take(rows) {
                            for (c, sum) in sums.iter_mut().enumerate().take(cols) {
                                let mut one = [[T::default(); BLOCK]; BLOCK];
                                block::<T, 1, 1>(k, a.skip(r), b.skip(c), &mut one);
                                *sum = one[0][0];
                            }
                        }
                    }
                }
                let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                for (r, sums) in sums.iter().enumerate().take(rows) {
                    for (c, &sum) in sums.iter().enumerate().take(cols) {
                        let to = dst.offset(r as isize * dst_rs + c as isize * dst_cs);
                        *to = match alpha {
                            Some(alpha) => alpha * *to + beta * sum,
                            None => beta * sum,
                        };
                    }
                }
            }
        }
    }
}

/// Neighbouring rows or columns, `line` apart, read along `step`.
#[derive(Clone, Copy)]
struct Lines<T> {
    at: *const T,
    line: isize,
    step: isize,
}

impl<T: Copy> Lines<T> {
    /// # Safety
    /// Line `i` has to exist.
    unsafe fn skip(self, i: usize) -> Lines<T> {
        Lines {
            // SAFETY: as the caller says.
            at: unsafe { self.at.offset(i as isize * self.line) },
            ..self
        }
    }
    /// # Safety
    /// `N` lines have to reach position `p`.
    #[inline(always)]
    unsafe fn across<const N: usize>(self, p: usize) -> [T; N] {
        core::array::from_fn(|i| {
            let at = p as isize * self.step + i as isize * self.line;
            // SAFETY: as the caller says.
            unsafe { *self.at.offset(at) }
        })
    }
}

/// The products of `M` rows and `N` columns of length `k`.
///
/// # Safety
/// Those rows and columns have to be readable.
#[inline(always)]
unsafe fn block<T, const M: usize, const N: usize>(
    k: usize,
    a: Lines<T>,
    b: Lines<T>,
    out: &mut [[T; BLOCK]; BLOCK],
) where
    T: Copy + Default + Add<Output = T> + Mul<Output = T>,
{
    let mut sums = [[T::default(); N]; M];
    for p in 0..k {
        // SAFETY: as the caller says.
        let (x, y) = unsafe { (a.across::<M>(p), b.across::<N>(p)) };
        for (sums, &x) in sums.iter_mut().zip(&x) {
            for (sum, &y) in sums.iter_mut().zip(&y) {
                *sum = *sum + x * y;
            }
        }
    }
    for (out, sums) in out.iter_mut().zip(&sums) {
        out[..N].copy_from_slice(sums);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// Whole numbers, so that every order of adding gives the same.
    fn numbers(len: usize, seed: usize) -> Vec<f64> {
        (0..len)
            .map(|i| ((i * 7 + seed) % 13) as f64 - 6.0)
            .collect()
    }

    /// Column and row strides of an `r x c` matrix by rows and by columns, with gaps.
    fn layouts(r: usize, c: usize) -> [(usize, usize); 2] {
        [(1, c + 1), (r + 2, 1)]
    }

    fn check(m: usize, n: usize, k: usize) {
        let room = |r: usize, c: usize| (r + 2) * (c + 2);
        let (a, b) = (numbers(room(m, k), 1), numbers(room(k, n), 5));
        let before = numbers(room(m, n), 3);
        for case in 0..16 {
            let (acs, ars) = layouts(m, k)[case & 1];
            let (bcs, brs) = layouts(k, n)[case >> 1 & 1];
            let (dcs, drs) = layouts(m, n)[case >> 2 & 1];
            let read = case >> 3 == 1;
            let mut out = before.clone();
            // SAFETY: every buffer has room for two more rows and columns.
            unsafe {
                gemm(
                    m,
                    n,
                    k,
                    out.as_mut_ptr(),
                    dcs as isize,
                    drs as isize,
                    read,
                    a.as_ptr(),
                    acs as isize,
                    ars as isize,
                    b.as_ptr(),
                    bcs as isize,
                    brs as isize,
                    3.0,
                    2.0,
                    false,
                    false,
                    false,
                    Parallelism::None,
                );
            }
            let mut want = before.clone();
            for i in 0..m {
                for j in 0..n {
                    let sum: f64 = (0..k)
                        .map(|p| a[i * ars + p * acs] * b[p * brs + j * bcs])
                        .sum();
                    let to = &mut want[i * drs + j * dcs];
                    *to = if read { 3.0 * *to } else { 0.0 } + 2.0 * sum;
                }
            }
            assert_eq!(out, want, "{m}x{k}x{n}, case {case}");
        }
    }

    #[test]
    fn products_of_every_shape_and_layout() {
        for m in [0, 1, 3, 4, 5, 9] {
            for n in [0, 1, 4, 6, 8] {
                for k in [0, 1, 2, 7] {
                    check(m, n, k);
                }
            }
        }
    }
}
