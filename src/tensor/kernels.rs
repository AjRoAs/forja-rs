//! The inner loops of the factorizations in dense.rs, compiled for the registers of this CPU.

use super::*;
use crate::backend::simd::widest_fma;
use std::borrow::Cow;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// `f32` or `f64`.
pub(in crate::tensor) trait Real:
    Copy
    + Send
    + Sync
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const EPSILON: f64;
    fn abs(self) -> Self;
    fn root(self) -> Self;
    fn wide(self) -> f64;
    fn from_wide(v: f64) -> Self;
    /// A copy of the values of a tensor on any device.
    fn read(t: &Tensor) -> Vec<Self>;
    fn view(t: &Tensor) -> Cow<'_, [Self]>;
    /// A tensor on the CPU.
    fn tensor(v: Vec<Self>, shape: &[usize]) -> Tensor;
    /// Memory with any contents.
    fn spare(len: usize) -> Vec<Self>;
    fn fma(self, b: Self, c: Self) -> Self;
    fn dot(a: &[Self], b: &[Self]) -> Self;
    /// `y += f x`
    fn axpy(y: &mut [Self], f: Self, x: &[Self]);
    /// `x /= d`
    fn divide(x: &mut [Self], d: Self);
    /// The sum of the squares.
    fn squares(x: &[Self]) -> f64;
    /// `y[j] = v_j . x` for the columns `v_j` of `v`, `ld` apart.
    fn dots(y: &mut [Self; WIDE], v: &[Self], ld: usize, x: &[Self]);
    /// `y += sum f[j] v_j` for the same.
    fn combine(y: &mut [Self], v: &[Self], ld: usize, f: &[Self; WIDE]);
    /// `u` with `u^T u = a` in the upper triangle of `n` rows. `bad` gets the row whose pivot is
    /// not positive.
    fn cholesky(a: &mut [Self], n: usize, bad: &mut Option<usize>);
    /// `p a = l u` in place for columns of `m`, as many steps as `pivots`: at step `k`, rows `k` and
    /// `pivots[k]` are swapped.
    fn lu(a: &mut [Self], m: usize, pivots: &mut [usize]);
    /// The same for rows of `n`, of a matrix whose sides are at most [`SMALL`].
    fn lu_rows(a: &mut [Self], n: usize, pivots: &mut [usize]);
}

/// The largest side of a matrix for [`Real::lu_rows`].
pub(super) const SMALL: usize = 64;
/// Columns that these loops take together.
pub(super) const WIDE: usize = 8;

#[inline(always)]
fn madd<T: Real, const FMA: bool>(a: T, b: T, c: T) -> T {
    if FMA { a.fma(b, c) } else { a * b + c }
}
/// The sum of all lanes, by halves, which stays in vectors.
#[inline(always)]
fn total<T: Real, const N: usize>(mut v: [T; N]) -> T {
    let mut n = N;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            v[i] += v[i + n];
        }
    }
    v[0]
}
#[inline(always)]
fn dot_lanes<T: Real, const FMA: bool>(a: &[T], b: &[T], out: &mut T) {
    let mut lanes = [T::ZERO; 32];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<32>(), b.as_chunks::<32>());
    for (a, b) in a.iter().zip(b) {
        for i in 0..32 {
            lanes[i] = madd::<T, FMA>(a[i], b[i], lanes[i]);
        }
    }
    *out = total(lanes);
    for (&a, &b) in a_rest.iter().zip(b_rest) {
        *out += a * b;
    }
}
#[inline(always)]
fn axpy_lanes<T: Real, const FMA: bool>(y: &mut [T], f: T, x: &[T]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y = madd::<T, FMA>(x, f, *y);
    }
}
#[inline(always)]
fn divide_lanes<T: Real, const FMA: bool>(x: &mut [T], d: T) {
    for x in x.iter_mut() {
        *x = *x / d;
    }
}
/// The place of the first of the largest magnitudes. A NaN is not larger than anything, and nothing
/// is larger than a NaN at the start.
#[inline(always)]
fn largest_lanes<T: Real, const FMA: bool>(x: &[T], out: &mut usize) {
    let mut most = [T::ZERO; 32];
    let (blocks, rest) = x.as_chunks::<32>();
    for b in blocks {
        for i in 0..32 {
            let v = b[i].abs();
            most[i] = if v > most[i] { v } else { most[i] };
        }
    }
    let mut n = 32;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            most[i] = if most[i + n] > most[i] {
                most[i + n]
            } else {
                most[i]
            };
        }
    }
    let mut top = most[0];
    for v in rest {
        top = if v.abs() > top { v.abs() } else { top };
    }
    *out = 0;
    if x.is_empty() || x[0].wide().is_nan() {
        return;
    }
    for (b, block) in blocks.iter().enumerate() {
        let mut found = false;
        for v in block {
            found |= v.abs() == top;
        }
        if found {
            *out = b * 32;
            break;
        }
        *out = b * 32 + 32;
    }
    while *out < x.len() && x[*out].abs() != top {
        *out += 1;
    }
}
#[inline(always)]
fn squares_lanes<T: Real, const FMA: bool>(x: &[T], out: &mut f64) {
    let mut lanes = [0.0f64; 32];
    let (blocks, rest) = x.as_chunks::<32>();
    for b in blocks {
        for i in 0..32 {
            let v = b[i].wide();
            lanes[i] = madd::<f64, FMA>(v, v, lanes[i]);
        }
    }
    *out = 0.0;
    for v in lanes {
        *out += v;
    }
    for v in rest {
        *out += v.wide() * v.wide();
    }
}
#[inline(always)]
fn dots_lanes<T: Real, const FMA: bool>(y: &mut [T; WIDE], v: &[T], ld: usize, x: &[T]) {
    const N: usize = 16;
    let m = x.len();
    let v: [&[T]; WIDE] = [0, 1, 2, 3, 4, 5, 6, 7].map(|j| &v[j * ld..][..m]);
    let mut lanes = [[T::ZERO; N]; WIDE];
    let (blocks, rest) = x.as_chunks::<N>();
    for (b, x) in blocks.iter().enumerate() {
        for j in 0..WIDE {
            let v: &[T; N] = v[j][b * N..][..N].try_into().unwrap();
            for i in 0..N {
                lanes[j][i] = madd::<T, FMA>(v[i], x[i], lanes[j][i]);
            }
        }
    }
    let start = m - rest.len();
    for (j, lanes) in lanes.into_iter().enumerate() {
        let mut sum = total(lanes);
        for (&v, &x) in v[j][start..].iter().zip(rest) {
            sum += v * x;
        }
        y[j] = sum;
    }
}
/// The part of [`combine_lanes`] that fits in blocks of `N`, from `from` on. Where it ends.
#[inline(always)]
fn combine_blocks<T: Real, const FMA: bool, const N: usize>(
    y: &mut [T],
    v: &[&[T]; WIDE],
    from: usize,
    f: &[T; WIDE],
) -> usize {
    let mut at = from;
    while at + N <= y.len() {
        let to: &mut [T; N] = (&mut y[at..at + N]).try_into().unwrap();
        let mut sum = *to;
        for j in 0..WIDE {
            let v: &[T; N] = v[j][at..at + N].try_into().unwrap();
            for i in 0..N {
                sum[i] = madd::<T, FMA>(v[i], f[j], sum[i]);
            }
        }
        *to = sum;
        at += N;
    }
    at
}
#[inline(always)]
fn combine_lanes<T: Real, const FMA: bool>(y: &mut [T], v: &[T], ld: usize, f: &[T; WIDE]) {
    let m = y.len();
    let v: [&[T]; WIDE] = [0, 1, 2, 3, 4, 5, 6, 7].map(|j| &v[j * ld..][..m]);
    let at = combine_blocks::<T, FMA, 64>(y, &v, 0, f);
    let at = combine_blocks::<T, FMA, 16>(y, &v, at, f);
    for i in at..m {
        let mut sum = y[i];
        for j in 0..WIDE {
            sum = madd::<T, FMA>(v[j][i], f[j], sum);
        }
        y[i] = sum;
    }
}
/// See [`Real::lu_rows`].
#[inline(always)]
fn lu_rows_lanes<T: Real, const FMA: bool>(a: &mut [T], n: usize, pivots: &mut [usize]) {
    const N: usize = 16;
    let m = a.len() / n;
    let mut column = [T::ZERO; SMALL];
    let mut from = [T::ZERO; SMALL];
    let whole = n / N * N;
    for k in 0..pivots.len() {
        for i in k..m {
            column[i] = a[i * n + k];
        }
        let mut at = 0;
        largest_lanes::<T, FMA>(&column[k..m], &mut at);
        let at = k + at;
        pivots[k] = at;
        let (done, rest) = a.split_at_mut((k + 1) * n);
        let row = &mut done[k * n..];
        if at != k {
            let other = &mut rest[(at - k - 1) * n..][..n];
            for (x, y) in row.iter_mut().zip(other) {
                std::mem::swap(x, y);
            }
            column.swap(k, at);
        }
        let pivot = column[k];
        if pivot == T::ZERO {
            // The column is already 0: `u` gets a 0 on its diagonal.
            continue;
        }
        divide_lanes::<T, FMA>(&mut column[k + 1..m], pivot);
        // With zeros before the pivot, whole blocks leave what is there as it is.
        for j in 0..n {
            from[j] = if j > k { row[j] } else { T::ZERO };
        }
        let start = (k + 1) / N * N;
        for (i, row) in rest.chunks_exact_mut(n).enumerate() {
            let l = column[k + 1 + i];
            row[k] = l;
            let mut at = start;
            while at < whole {
                let to: &mut [T; N] = (&mut row[at..at + N]).try_into().unwrap();
                let from: &[T; N] = from[at..at + N].try_into().unwrap();
                for j in 0..N {
                    to[j] = madd::<T, FMA>(from[j], -l, to[j]);
                }
                at += N;
            }
            for j in at.max(k + 1)..n {
                row[j] = madd::<T, FMA>(from[j], -l, row[j]);
            }
        }
    }
}
/// See [`Real::lu`].
#[inline(always)]
fn lu_lanes<T: Real, const FMA: bool>(p: &mut [T], m: usize, pivots: &mut [usize]) {
    let k = pivots.len();
    let mut from = 0;
    while from < k {
        let to = k.min(from + WIDE);
        // Columns without a pivot, whose step is skipped so as not to make `0 * inf`.
        let mut empty = [false; WIDE];
        for j in from..to {
            let mut at = 0;
            largest_lanes::<T, FMA>(&p[j * m + j..(j + 1) * m], &mut at);
            let at = j + at;
            pivots[j] = at;
            if at != j {
                for c in p.chunks_exact_mut(m) {
                    c.swap(j, at);
                }
            }
            let pivot = p[j * m + j];
            if pivot == T::ZERO {
                // The column is already 0: `u` gets a 0 on its diagonal.
                empty[j - from] = true;
                continue;
            }
            let (done, rest) = p.split_at_mut((j + 1) * m);
            let l = &mut done[j * m + j + 1..];
            divide_lanes::<T, FMA>(l, pivot);
            for c in rest.chunks_exact_mut(m).take(to - j - 1) {
                let (head, tail) = c.split_at_mut(j + 1);
                axpy_lanes::<T, FMA>(tail, -head[j], l);
            }
        }
        let (done, rest) = p.split_at_mut(to * m);
        let l = &done[from * m..];
        for c in rest.chunks_exact_mut(m) {
            let mut f = [T::ZERO; WIDE];
            let (head, tail) = c.split_at_mut(to);
            for j in 0..to - from {
                if !empty[j] {
                    f[j] = -head[from + j];
                    for i in from + j + 1..to {
                        head[i] += f[j] * l[j * m + i];
                    }
                }
            }
            if to - from == WIDE {
                combine_lanes::<T, FMA>(tail, &l[to..], m, &f);
            } else {
                for j in 0..to - from {
                    axpy_lanes::<T, FMA>(tail, f[j], &l[j * m + to..(j + 1) * m]);
                }
            }
        }
        from = to;
    }
}
#[inline(always)]
fn cholesky_lanes<T: Real, const FMA: bool>(a: &mut [T], n: usize, bad: &mut Option<usize>) {
    for k in 0..n {
        let (done, rest) = a.split_at_mut((k + 1) * n);
        let row = &mut done[k * n..];
        let d = row[k];
        if !(d > T::ZERO && d.wide().is_finite()) {
            *bad = Some(k);
            return;
        }
        let d = d.root();
        row[k] = d;
        for v in row[k + 1..].iter_mut() {
            *v = *v / d;
        }
        for (i, to) in rest.chunks_exact_mut(n).enumerate() {
            let i = k + 1 + i;
            let f = -row[i];
            for (y, &x) in to[i..].iter_mut().zip(&row[i..]) {
                *y = madd::<T, FMA>(x, f, *y);
            }
        }
    }
}

macro_rules! wide {
    ($t:ident, $name:ident, $of:ident, $lanes:ident, ($($a:ident: $ty:ty),*)) => {
        #[inline(always)]
        fn $of<const FMA: bool>($($a: $ty),*) {
            $lanes::<$t, FMA>($($a),*)
        }
        widest_fma!($name, $of, ($($a: $ty),*));
    };
}
macro_rules! real {
    ($t:ident, $read:ident, $view:ident, $make:ident, $spare:ident) => {
        const _: () = {
    wide!($t, dot, dot_of, dot_lanes, (a: &[$t], b: &[$t], out: &mut $t));
    wide!($t, axpy, axpy_of, axpy_lanes, (y: &mut [$t], f: $t, x: &[$t]));
    wide!($t, divide, divide_of, divide_lanes, (x: &mut [$t], d: $t));
    wide!($t, squares, squares_of, squares_lanes, (x: &[$t], out: &mut f64));
    wide!($t, dots, dots_of, dots_lanes,
                (y: &mut [$t; WIDE], v: &[$t], ld: usize, x: &[$t]));
    wide!($t, combine, combine_of, combine_lanes,
                (y: &mut [$t], v: &[$t], ld: usize, f: &[$t; WIDE]));
    wide!($t, cholesky, cholesky_of, cholesky_lanes,
                (a: &mut [$t], n: usize, bad: &mut Option<usize>));
            wide!($t, lu, lu_of, lu_lanes, (a: &mut [$t], m: usize, pivots: &mut [usize]));
            wide!($t, lu_rows, lu_rows_of, lu_rows_lanes, (a: &mut [$t], n: usize, pivots: &mut [usize]));

            impl Real for $t {
                const ZERO: $t = 0.0;
                const ONE: $t = 1.0;
                const EPSILON: f64 = <$t>::EPSILON as f64;
                #[inline(always)]
                fn abs(self) -> $t {
                    self.abs()
                }
                #[inline(always)]
                fn root(self) -> $t {
                    self.sqrt()
                }
                #[inline(always)]
                fn wide(self) -> f64 {
                    self as f64
                }
                #[inline(always)]
                fn from_wide(v: f64) -> $t {
                    v as $t
                }
                fn read(t: &Tensor) -> Vec<$t> {
                    t.$read()
                }
                fn view(t: &Tensor) -> Cow<'_, [$t]> {
                    t.$view()
                }
                fn tensor(v: Vec<$t>, shape: &[usize]) -> Tensor {
                    Tensor::$make(v, shape)
                }
                fn spare(len: usize) -> Vec<$t> {
                    Tensor::$spare(len)
                }
                #[inline(always)]
                fn fma(self, b: $t, c: $t) -> $t {
                    self.mul_add(b, c)
                }
                fn dot(a: &[$t], b: &[$t]) -> $t {
                    let mut out = 0.0;
                    dot(a, b, &mut out);
                    out
                }
                fn axpy(y: &mut [$t], f: $t, x: &[$t]) {
                    axpy(y, f, x)
                }
                fn divide(x: &mut [$t], d: $t) {
                    divide(x, d)
                }
                fn squares(x: &[$t]) -> f64 {
                    let mut out = 0.0;
                    squares(x, &mut out);
                    out
                }
                fn dots(y: &mut [$t; WIDE], v: &[$t], ld: usize, x: &[$t]) {
                    dots(y, v, ld, x)
                }
                fn combine(y: &mut [$t], v: &[$t], ld: usize, f: &[$t; WIDE]) {
                    combine(y, v, ld, f)
                }
                fn cholesky(a: &mut [$t], n: usize, bad: &mut Option<usize>) {
                    cholesky(a, n, bad)
                }
                fn lu(a: &mut [$t], m: usize, pivots: &mut [usize]) {
                    lu(a, m, pivots)
                }
                fn lu_rows(a: &mut [$t], n: usize, pivots: &mut [usize]) {
                    lu_rows(a, n, pivots)
                }
            }
        };
    };
}
real!(f32, copy_f32, view_f32, host_f32, spare_f32);
real!(f64, to_vec_f64, view_f64, host_f64, spare_f64);
