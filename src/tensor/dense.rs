//! Dense factorizations in host memory: LU, Cholesky, QR and singular values.
//!
//! All of them split the matrix in halves until a few columns are left, so nearly all the work is
//! in products by `gemm`, which is vectorized and runs on several threads.

use super::*;
use crate::backend::simd::widest_fma;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// `f32` or `f64`.
pub(super) trait Real:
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
    /// The values of a tensor of this type.
    fn read(t: &Tensor) -> Vec<Self>;
    fn tensor(v: Vec<Self>, shape: &[usize]) -> Tensor;
    fn dot(a: &[Self], b: &[Self]) -> Self;
    /// `y += f x`
    fn axpy(y: &mut [Self], f: Self, x: &[Self]);
    fn fma(self, b: Self, c: Self) -> Self;
}

#[inline(always)]
fn dot_lanes<T: Real, const FMA: bool>(a: &[T], b: &[T], out: &mut T) {
    let mut lanes = [T::ZERO; 32];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<32>(), b.as_chunks::<32>());
    for (a, b) in a.iter().zip(b) {
        for i in 0..32 {
            lanes[i] = if FMA {
                a[i].fma(b[i], lanes[i])
            } else {
                a[i] * b[i] + lanes[i]
            };
        }
    }
    *out = lanes.into_iter().fold(T::ZERO, |s, v| s + v);
    for (&a, &b) in a_rest.iter().zip(b_rest) {
        *out += a * b;
    }
}
#[inline(always)]
fn axpy_lanes<T: Real, const FMA: bool>(y: &mut [T], f: T, x: &[T]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y = if FMA { x.fma(f, *y) } else { x * f + *y };
    }
}
macro_rules! loops {
    ($t:ident, $dot:ident, $dot_of:ident, $axpy:ident, $axpy_of:ident) => {
        #[inline(always)]
        fn $dot_of<const FMA: bool>(a: &[$t], b: &[$t], out: &mut $t) {
            dot_lanes::<$t, FMA>(a, b, out)
        }
        #[inline(always)]
        fn $axpy_of<const FMA: bool>(y: &mut [$t], f: $t, x: &[$t]) {
            axpy_lanes::<$t, FMA>(y, f, x)
        }
        widest_fma!($dot, $dot_of, (a: &[$t], b: &[$t], out: &mut $t));
        widest_fma!($axpy, $axpy_of, (y: &mut [$t], f: $t, x: &[$t]));
    };
}
loops!(f32, dot_f32, dot_of_f32, axpy_f32, axpy_of_f32);
loops!(f64, dot_f64, dot_of_f64, axpy_f64, axpy_of_f64);

macro_rules! real {
    ($t:ty, $read:ident, $make:ident, $dot:ident, $axpy:ident) => {
        impl Real for $t {
            const ZERO: $t = 0.0;
            const ONE: $t = 1.0;
            const EPSILON: f64 = <$t>::EPSILON as f64;
            fn abs(self) -> $t {
                self.abs()
            }
            fn root(self) -> $t {
                self.sqrt()
            }
            fn wide(self) -> f64 {
                self as f64
            }
            fn from_wide(v: f64) -> $t {
                v as $t
            }
            fn read(t: &Tensor) -> Vec<$t> {
                t.$read()
            }
            fn tensor(v: Vec<$t>, shape: &[usize]) -> Tensor {
                Tensor::$make(v, shape, &Device::cpu())
            }
            fn dot(a: &[$t], b: &[$t]) -> $t {
                let mut out = 0.0;
                $dot(a, b, &mut out);
                out
            }
            fn axpy(y: &mut [$t], f: $t, x: &[$t]) {
                $axpy(y, f, x)
            }
            #[inline(always)]
            fn fma(self, b: $t, c: $t) -> $t {
                self.mul_add(b, c)
            }
        }
    };
}
real!(f32, to_vec, from_vec, dot_f32, axpy_f32);
real!(f64, to_vec_f64, from_f64, dot_f64, axpy_f64);

/// Columns that are factored one by one.
const PANEL: usize = 8;
/// Rows of a triangle that are solved one by one.
const TRIANGLE: usize = 16;

/// A window of a matrix that somebody else owns. Windows of the same matrix may be alive together:
/// every function here writes only the ones it says, and reads the others.
#[derive(Clone, Copy)]
pub(super) struct Mat<T> {
    p: *mut T,
    pub m: usize,
    pub n: usize,
    /// Steps from a row, and from a column, to the next.
    rs: isize,
    cs: isize,
}
// SAFETY: threads get windows that do not overlap.
unsafe impl<T: Send> Send for Mat<T> {}
unsafe impl<T: Sync> Sync for Mat<T> {}

impl<T: Real> Mat<T> {
    /// A whole row-major matrix.
    pub fn new(a: &mut [T], m: usize, n: usize) -> Mat<T> {
        assert_eq!(a.len(), m * n);
        Mat {
            p: a.as_mut_ptr(),
            m,
            n,
            rs: n as isize,
            cs: 1,
        }
    }
    fn place(self, i: usize, j: usize) -> *mut T {
        debug_assert!(i < self.m && j < self.n);
        self.p
            .wrapping_offset(i as isize * self.rs + j as isize * self.cs)
    }
    #[inline(always)]
    pub fn at(self, i: usize, j: usize) -> T {
        // SAFETY: the position is inside of the window, which is inside of the matrix.
        unsafe { *self.place(i, j) }
    }
    #[inline(always)]
    pub fn set(self, i: usize, j: usize, v: T) {
        // SAFETY: as in `at`.
        unsafe { *self.place(i, j) = v }
    }
    /// `m x n` values from row `i` and column `j` on.
    pub fn sub(self, i: usize, j: usize, m: usize, n: usize) -> Mat<T> {
        assert!(i + m <= self.m && j + n <= self.n);
        let p = self
            .p
            .wrapping_offset(i as isize * self.rs + j as isize * self.cs);
        Mat { p, m, n, ..self }
    }
    pub fn t(self) -> Mat<T> {
        Mat {
            p: self.p,
            m: self.n,
            n: self.m,
            rs: self.cs,
            cs: self.rs,
        }
    }
    /// The rows from last to first.
    fn flip(self) -> Mat<T> {
        let last = (self.m as isize - 1).max(0);
        Mat {
            p: self.p.wrapping_offset(last * self.rs),
            rs: -self.rs,
            ..self
        }
    }
    /// Row `i` from column `from` on, of a window whose rows are contiguous.
    #[allow(clippy::mut_from_ref)]
    fn row<'a>(self, i: usize, from: usize) -> &'a mut [T] {
        assert!(self.cs == 1 && i < self.m && from <= self.n);
        let p = self.p.wrapping_offset(i as isize * self.rs + from as isize);
        // SAFETY: inside of the window. Callers never hold the same row twice.
        unsafe { std::slice::from_raw_parts_mut(p, self.n - from) }
    }
    /// The same for columns.
    fn column<'a>(self, j: usize, from: usize) -> &'a mut [T] {
        self.t().row(j, from)
    }
    fn swap_rows(self, i: usize, j: usize) {
        if i == j {
            return;
        }
        if self.cs == 1 {
            return self.row(i, 0).swap_with_slice(self.row(j, 0));
        }
        for k in 0..self.n {
            let v = self.at(i, k);
            self.set(i, k, self.at(j, k));
            self.set(j, k, v);
        }
    }
    fn fill(self, v: T) {
        for i in 0..self.m {
            for j in 0..self.n {
                self.set(i, j, v);
            }
        }
    }
    fn copy_from(self, from: Mat<T>) {
        assert_eq!((self.m, self.n), (from.m, from.n));
        for i in 0..self.m {
            for j in 0..self.n {
                self.set(i, j, from.at(i, j));
            }
        }
    }
}

/// `c = alpha a b`, or `c += alpha a b` to `add`. `c` overlaps neither of the others.
pub(super) fn product<T: Real>(c: Mat<T>, add: bool, alpha: T, a: Mat<T>, b: Mat<T>) {
    assert!(a.m == c.m && b.n == c.n && a.n == b.m);
    if c.m == 0 || c.n == 0 {
        return;
    }
    if a.n == 0 {
        if !add {
            c.fill(T::ZERO);
        }
        return;
    }
    let par = if c.m * c.n * a.n > 1 << 18 {
        crate::gemm::Parallelism::Rayon(0)
    } else {
        crate::gemm::Parallelism::None
    };
    // SAFETY: windows are inside of their matrices, and the assert makes their sizes agree.
    unsafe {
        crate::gemm::gemm(
            c.m,
            c.n,
            a.n,
            c.p,
            c.cs,
            c.rs,
            add,
            a.p,
            a.cs,
            a.rs,
            b.p,
            b.cs,
            b.rs,
            T::ONE,
            alpha,
            false,
            false,
            false,
            par,
        )
    }
}

/// `b = l^-1 b` for the lower triangle of `l`. `unit`: its diagonal is 1, whatever is stored.
fn solve_lower<T: Real>(l: Mat<T>, b: Mat<T>, unit: bool) {
    let n = l.m;
    assert!(l.n == n && b.m == n);
    if n > TRIANGLE {
        let h = n / 2;
        let (top, bottom) = (b.sub(0, 0, h, b.n), b.sub(h, 0, n - h, b.n));
        solve_lower(l.sub(0, 0, h, h), top, unit);
        product(bottom, true, -T::ONE, l.sub(h, 0, n - h, h), top);
        return solve_lower(l.sub(h, h, n - h, n - h), bottom, unit);
    }
    if b.cs == 1 {
        for i in 0..n {
            let row = b.row(i, 0);
            for j in 0..i {
                T::axpy(row, -l.at(i, j), b.row(j, 0));
            }
            if !unit {
                let d = l.at(i, i);
                row.iter_mut().for_each(|x| *x = *x / d);
            }
        }
        return;
    }
    for c in 0..b.n {
        for i in 0..n {
            let mut x = b.at(i, c);
            for j in 0..i {
                x -= l.at(i, j) * b.at(j, c);
            }
            b.set(i, c, if unit { x } else { x / l.at(i, i) });
        }
    }
}

/// Which triangle a system has and how it enters it.
#[derive(Clone, Copy, Default)]
pub(super) struct Triangle {
    pub upper: bool,
    pub unit: bool,
    pub transposed: bool,
    /// `x a = b` instead of `a x = b`.
    pub right: bool,
}

pub(super) fn solve_triangle<T: Real>(a: Mat<T>, b: Mat<T>, how: Triangle) {
    let b = if how.right { b.t() } else { b };
    // `x a = b` is `a^T x^T = b^T`.
    let transposed = how.transposed != how.right;
    let (a, upper) = if transposed {
        (a.t(), !how.upper)
    } else {
        (a, how.upper)
    };
    if upper {
        // From the last row up, an upper triangle is a lower one.
        solve_lower(a.flip().t().flip().t(), b.flip(), how.unit)
    } else {
        solve_lower(a, b, how.unit)
    }
}

/// `p a = l u` with row pivots, in place: `u` in the upper triangle, `l`, whose diagonal is 1,
/// below it. At step `k`, rows `k` and `pivots[k]` were swapped.
pub(super) fn lu<T: Real>(a: Mat<T>, pivots: &mut [usize]) {
    let k = a.m.min(a.n);
    assert_eq!(pivots.len(), k);
    if k > PANEL {
        let h = k / 2;
        let (left, right) = (a.sub(0, 0, a.m, h), a.sub(0, h, a.m, a.n - h));
        let (first, second) = pivots.split_at_mut(h);
        lu(left, first);
        first
            .iter()
            .enumerate()
            .for_each(|(i, &p)| right.swap_rows(i, p));
        let (top, bottom) = (
            right.sub(0, 0, h, right.n),
            right.sub(h, 0, a.m - h, right.n),
        );
        solve_lower(left.sub(0, 0, h, h), top, true);
        product(bottom, true, -T::ONE, left.sub(h, 0, a.m - h, h), top);
        lu(bottom, second);
        for (i, p) in second.iter_mut().enumerate() {
            *p += h;
            left.swap_rows(h + i, *p);
        }
        return;
    }
    for (j, pivot) in pivots.iter_mut().enumerate() {
        let mut p = j;
        for i in j + 1..a.m {
            if a.at(i, j).abs() > a.at(p, j).abs() {
                p = i;
            }
        }
        *pivot = p;
        a.swap_rows(j, p);
        let pivot = a.at(j, j);
        if pivot == T::ZERO {
            // The column is already 0: `u` gets a 0 on its diagonal.
            continue;
        }
        for i in j + 1..a.m {
            let f = a.at(i, j) / pivot;
            a.set(i, j, f);
            T::axpy(a.row(i, j + 1), -f, a.row(j, j + 1));
        }
    }
}

/// Where each row of `p a` comes from, from the swaps of [`lu`].
pub(super) fn permutation(pivots: &[usize], rows: usize) -> Vec<usize> {
    let mut from: Vec<usize> = (0..rows).collect();
    pivots
        .iter()
        .enumerate()
        .for_each(|(i, &p)| from.swap(i, p));
    from
}

/// The lower triangle of `c -= a a^T`.
fn symmetric_update<T: Real>(c: Mat<T>, a: Mat<T>) {
    let n = c.m;
    if n <= 32 {
        // The upper triangle is written too, and nobody reads it.
        return product(c, true, -T::ONE, a, a.t());
    }
    let h = n / 2;
    let (top, bottom) = (a.sub(0, 0, h, a.n), a.sub(h, 0, n - h, a.n));
    symmetric_update(c.sub(0, 0, h, h), top);
    product(c.sub(h, 0, n - h, h), true, -T::ONE, bottom, top.t());
    symmetric_update(c.sub(h, h, n - h, n - h), bottom);
}

/// `a = l l^T` in place, from the lower triangle, which is the only one with a meaning afterwards.
/// The error is the first row whose pivot is not positive.
pub(super) fn cholesky<T: Real>(a: Mat<T>) -> std::result::Result<(), usize> {
    let n = a.m;
    if n > TRIANGLE {
        let h = n / 2;
        let below = a.sub(h, 0, n - h, h);
        cholesky(a.sub(0, 0, h, h))?;
        let how = Triangle {
            transposed: true,
            right: true,
            ..Default::default()
        };
        solve_triangle(a.sub(0, 0, h, h), below, how);
        symmetric_update(a.sub(h, h, n - h, n - h), below);
        return cholesky(a.sub(h, h, n - h, n - h)).map_err(|i| i + h);
    }
    for j in 0..n {
        for i in j..n {
            let mut v = a.at(i, j);
            for k in 0..j {
                v -= a.at(i, k) * a.at(j, k);
            }
            if i > j {
                a.set(i, j, v / a.at(j, j));
            } else if v > T::ZERO && v.wide().is_finite() {
                a.set(j, j, v.root());
            } else {
                return Err(j);
            }
        }
    }
    Ok(())
}

/// `[1; v]` and `tau` such that `(1 - tau [1; v] [1; v]^T) x = [beta; 0]`, written over column 0 of
/// `x` as `[beta; v]`: LAPACK's `larfg`, whose signs this keeps.
fn reflector<T: Real>(x: Mat<T>) -> T {
    let largest = (1..x.m).fold(0.0f64, |m, i| m.max(x.at(i, 0).wide().abs()));
    if largest == 0.0 {
        return T::ZERO;
    }
    let alpha = x.at(0, 0).wide();
    // Scaled, so that squares neither overflow nor vanish.
    let scale = largest.max(alpha.abs());
    let squares: f64 = (0..x.m).map(|i| (x.at(i, 0).wide() / scale).powi(2)).sum();
    let beta = -(scale * squares.root()).copysign(alpha);
    for i in 1..x.m {
        x.set(i, 0, T::from_wide(x.at(i, 0).wide() / (alpha - beta)));
    }
    x.set(0, 0, T::from_wide(beta));
    T::from_wide((beta - alpha) / beta)
}

/// The reflectors that [`qr`] leaves below the diagonal, with their ones and zeros written out.
fn reflectors<T: Real>(a: Mat<T>) -> Vec<T> {
    let mut v = vec![T::ZERO; a.m * a.n];
    for (i, row) in v.chunks_exact_mut(a.n.max(1)).enumerate() {
        for (j, x) in row.iter_mut().enumerate().take(i + 1) {
            *x = if i == j { T::ONE } else { a.at(i, j) };
        }
    }
    v
}

/// `c = q^T c` for the reflectors `v`, written out, and their `t`.
fn reflect<T: Real>(v: Mat<T>, t: Mat<T>, c: Mat<T>) {
    let (mut w, mut tw) = (vec![T::ZERO; v.n * c.n], vec![T::ZERO; v.n * c.n]);
    let (w, tw) = (Mat::new(&mut w, v.n, c.n), Mat::new(&mut tw, v.n, c.n));
    product(w, false, T::ONE, v.t(), c);
    product(tw, false, T::ONE, t.t(), w);
    product(c, true, -T::ONE, v, tw);
}

/// `a = q r` for at least as many rows as columns, which are contiguous, in place: `r` in the upper
/// triangle, and below it the reflectors `v` of `q = 1 - v t v^T`. `t` starts as zeros.
fn qr<T: Real>(a: Mat<T>, t: Mat<T>) {
    let (m, n) = (a.m, a.n);
    if n > PANEL {
        let h = n / 2;
        let (left, right) = (a.sub(0, 0, m, h), a.sub(0, h, m, n - h));
        let (t1, t2) = (t.sub(0, 0, h, h), t.sub(h, h, n - h, n - h));
        qr(left, t1);
        let mut v1 = reflectors(left);
        let v1 = Mat::new(&mut v1, m, h);
        reflect(v1, t1, right);
        let rest = right.sub(h, 0, m - h, n - h);
        qr(rest, t2);
        // The corner of `t`: -t1 (v1^T v2) t2.
        let mut v2 = reflectors(rest);
        let v2 = Mat::new(&mut v2, m - h, n - h);
        let mut w = vec![T::ZERO; 2 * h * (n - h)];
        let (w1, w2) = w.split_at_mut(h * (n - h));
        let (w1, w2) = (Mat::new(w1, h, n - h), Mat::new(w2, h, n - h));
        product(w1, false, T::ONE, v1.sub(h, 0, m - h, h).t(), v2);
        product(w2, false, T::ONE, w1, t2);
        product(t.sub(0, h, h, n - h), false, -T::ONE, t1, w2);
        return;
    }
    for j in 0..n {
        let tau = reflector(a.sub(j, j, m - j, 1));
        t.set(j, j, tau);
        // `w = v^T a` for the columns on both sides: those of earlier reflectors build `t`.
        let v = &*a.column(j, j + 1);
        let mut w = [T::ZERO; PANEL];
        for (c, w) in w.iter_mut().enumerate().take(n) {
            if c != j {
                *w = a.at(j, c) + T::dot(v, a.column(c, j + 1));
            }
        }
        for (c, &w) in w.iter().enumerate().take(n).skip(j + 1) {
            let f = tau * w;
            a.set(j, c, a.at(j, c) - f);
            T::axpy(a.column(c, j + 1), -f, v);
        }
        for i in 0..j {
            let mut v = T::ZERO;
            for (k, &w) in w.iter().enumerate().take(j).skip(i) {
                v += t.at(i, k) * w;
            }
            t.set(i, j, -tau * v);
        }
    }
}

/// `a = q r` as `(q, r)`, row-major, with `width` columns in `q` and rows in `r`: the smaller side
/// of `a`, or all its rows.
pub(super) fn q_and_r<T: Real>(
    mut a: Vec<T>,
    m: usize,
    n: usize,
    width: usize,
) -> (Vec<T>, Vec<T>) {
    let k = m.min(n);
    let mut t = vec![T::ZERO; k * k];
    let mut q = vec![T::ZERO; m * width];
    let mut across = vec![T::ZERO; m * n];
    Mat::new(&mut across, n, m).copy_from(Mat::new(&mut a, m, n).t());
    let (a, t) = (Mat::new(&mut across, n, m).t(), Mat::new(&mut t, k, k));
    qr(a.sub(0, 0, m, k), t);
    let mut v = reflectors(a.sub(0, 0, m, k));
    let v = Mat::new(&mut v, m, k);
    if n > k {
        reflect(v, t, a.sub(0, k, m, n - k));
    }
    // q = 1 - v (t v^T), its first columns.
    let mut w = vec![T::ZERO; k * width];
    let w = Mat::new(&mut w, k, width);
    product(w, false, T::ONE, t, v.sub(0, 0, width, k).t());
    let out = Mat::new(&mut q, m, width);
    product(out, false, -T::ONE, v, w);
    (0..width).for_each(|i| out.set(i, i, out.at(i, i) + T::ONE));
    let mut r = vec![T::ZERO; width * n];
    let to = Mat::new(&mut r, width, n);
    for i in 0..k {
        (i..n).for_each(|j| to.set(i, j, a.at(i, j)));
    }
    (q, r)
}

// ---- singular values ----

fn dot(a: &[f64], b: &[f64]) -> f64 {
    f64::dot(a, b)
}

/// `(a, b) = (c a - s b, s a + c b)`.
#[inline(always)]
fn turn_lanes<const FMA: bool>(a: &mut [f64], b: &mut [f64], c: f64, s: f64) {
    for (a, b) in a.iter_mut().zip(b) {
        let (x, y) = (*a, *b);
        *a = c * x - s * y;
        *b = s * x + c * y;
    }
}
widest_fma!(turn, turn_lanes, (a: &mut [f64], b: &mut [f64], c: f64, s: f64));

/// Passes over all pairs of rows: they converge quadratically, and 6 to 10 are the usual.
const SWEEPS: usize = 60;
/// Rows that are made orthogonal together, half of them from each of two blocks.
const PAIR: usize = 64;

/// Turns pairs of rows of `w` until all are orthogonal and in decreasing length, and does the same
/// to those of `g`. Whether anything had to turn.
fn orthogonalize_few(w: Mat<f64>, g: Mat<f64>, tol: f64) -> bool {
    let n = w.m;
    let mut turned = false;
    for _ in 0..SWEEPS {
        let mut squares: Vec<f64> = (0..n).map(|i| dot(w.row(i, 0), w.row(i, 0))).collect();
        let mut done = true;
        for i in 0..n {
            for j in i + 1..n {
                if squares[j] > squares[i] {
                    w.swap_rows(i, j);
                    g.swap_rows(i, j);
                    squares.swap(i, j);
                }
                let (a, b) = (squares[i], squares[j]);
                let c = dot(w.row(i, 0), w.row(j, 0));
                if c.abs() <= tol * (a.root() * b.root()) || b == 0.0 {
                    continue;
                }
                done = false;
                let z = (b - a) / (2.0 * c);
                let t = 1f64.copysign(z) / (z.abs() + z.hypot(1.0));
                let cos = 1.0 / t.hypot(1.0);
                turn(w.row(i, 0), w.row(j, 0), cos, cos * t);
                turn(g.row(i, 0), g.row(j, 0), cos, cos * t);
                squares[i] = a - t * c;
                squares[j] = (b + t * c).max(0.0);
            }
        }
        if done {
            break;
        }
        turned = true;
    }
    turned
}

/// One pair of blocks of rows: the same as [`orthogonalize_few`], which works on the triangle of
/// their factorization and leaves the long rows to a product.
fn orthogonalize_pair(w: [Mat<f64>; 2], g: [Mat<f64>; 2], tol: f64) -> bool {
    let (rows, len) = (w[0].m + w[1].m, w[0].n);
    let gathered = |from: [Mat<f64>; 2]| {
        let mut both = vec![0.0; rows * from[0].n];
        let to = Mat::new(&mut both, rows, from[0].n);
        to.sub(0, 0, from[0].m, to.n).copy_from(from[0]);
        to.sub(from[0].m, 0, from[1].m, to.n).copy_from(from[1]);
        both
    };
    let mut both = gathered(w);
    let mut gram = vec![0.0; rows * rows];
    let all = Mat::new(&mut both, rows, len);
    let gram = Mat::new(&mut gram, rows, rows);
    product(gram, false, 1.0, all, all.t());
    let near = |i: usize, j: usize| {
        let (a, b) = (gram.at(i, i), gram.at(j, j));
        // Rows of equal length are in order whichever comes first.
        gram.at(i, j).abs() <= tol * (a.root() * b.root()) && a * (1.0 + 1e-6) >= b
    };
    if (0..rows).all(|i| (i + 1..rows).all(|j| near(i, j))) {
        return false;
    }
    // The rows are `l q`, and turning those of `l` turns them all.
    let mut t = vec![0.0; rows * rows];
    let r = all.t();
    qr(r, Mat::new(&mut t, rows, rows));
    let mut l = vec![0.0; rows * rows];
    let l = Mat::new(&mut l, rows, rows);
    for i in 0..rows {
        (0..=i).for_each(|j| l.set(i, j, r.at(j, i)));
    }
    let mut j = vec![0.0; rows * rows];
    let j = Mat::new(&mut j, rows, rows);
    (0..rows).for_each(|i| j.set(i, i, 1.0));
    orthogonalize_few(l, j, tol);
    for to in [w, g] {
        let mut from = gathered(to);
        let from = Mat::new(&mut from, rows, to[0].n);
        product(to[0], false, 1.0, j.sub(0, 0, to[0].m, rows), from);
        product(to[1], false, 1.0, j.sub(to[0].m, 0, to[1].m, rows), from);
    }
    true
}

/// `g w` with orthogonal rows, `g` orthogonal and starting as the identity.
fn orthogonalize(w: Mat<f64>, g: Mat<f64>, tol: f64) {
    let n = w.m;
    if n <= PAIR {
        orthogonalize_few(w, g, tol);
        return;
    }
    let size = PAIR / 2;
    let blocks = n.div_ceil(size);
    let block = |x: Mat<f64>, i: usize| {
        let from = i * size;
        x.sub(from, 0, size.min(n - from), x.n)
    };
    // A tournament: every round pairs all blocks, and after the last each has met all others.
    let seats = blocks.next_multiple_of(2);
    for _ in 0..SWEEPS {
        let mut turned = false;
        for round in 0..seats - 1 {
            let seat = |k: usize| {
                if k == 0 {
                    0
                } else {
                    (k - 1 + round) % (seats - 1) + 1
                }
            };
            let pairs = (0..seats / 2).into_par_iter().map(|k| {
                let (a, b) = (seat(k), seat(seats - 1 - k));
                let (a, b) = (a.min(b), a.max(b));
                if b >= blocks {
                    return false;
                }
                orthogonalize_pair([block(w, a), block(w, b)], [block(g, a), block(g, b)], tol)
            });
            turned |= pairs.filter(|&turned| turned).count() > 0;
        }
        if !turned {
            return;
        }
    }
}

/// `(u, s, v^T)` of an `m x n` matrix with `k` singular values, the smaller of both sizes, in
/// decreasing order: one-sided Jacobi rotations on the triangle of its QR factorization.
pub(super) fn svd(mut a: Vec<f64>, m: usize, n: usize, tol: f64) -> [Vec<f64>; 3] {
    let k = m.min(n);
    if m < n {
        let mut across = vec![0.0; m * n];
        Mat::new(&mut across, n, m).copy_from(Mat::new(&mut a, m, n).t());
        let [mut u, s, mut vt] = svd(across, n, m, tol);
        let mut out = [vec![0.0; m * k], vec![0.0; k * n]];
        Mat::new(&mut out[0], m, k).copy_from(Mat::new(&mut vt, k, m).t());
        Mat::new(&mut out[1], k, n).copy_from(Mat::new(&mut u, n, k).t());
        let [u, vt] = out;
        return [u, s, vt];
    }
    if a.iter().any(|v| !v.is_finite()) {
        return [m * k, k, k * n].map(|len| vec![f64::NAN; len]);
    }
    let largest = a.iter().fold(0.0f64, |x, v| x.max(v.abs()));
    // A power of two loses no digits.
    let scale = if largest > 0.0 {
        largest.log2().floor().exp2()
    } else {
        1.0
    };
    a.iter_mut().for_each(|v| *v /= scale);
    let (mut q, mut w) = q_and_r(a, m, n, k);
    let mut g = vec![0.0; k * k];
    let (w, g) = (Mat::new(&mut w, k, n), Mat::new(&mut g, k, k));
    (0..k).for_each(|i| g.set(i, i, 1.0));
    orthogonalize(w, g, tol);
    let length = |i: usize| dot(w.row(i, 0), w.row(i, 0)).root();
    let lengths: Vec<f64> = (0..k).map(length).collect();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));

    // a = q w = q g^T (g w), and the rows of `g w` are those of `s v^T`.
    let (mut turned, mut vt) = (vec![0.0; k * k], vec![0.0; k * n]);
    let turned = Mat::new(&mut turned, k, k);
    let rows = Mat::new(&mut vt, k, n);
    // Shorter rows are rounding errors of a matrix without full rank, or zeros.
    let least = lengths[order[0]] * f64::EPSILON * f64::EPSILON;
    let mut rank = 0;
    for (to, &from) in order.iter().enumerate() {
        turned.row(to, 0).copy_from_slice(g.row(from, 0));
        if lengths[from] > least {
            let v = w.row(from, 0).iter().map(|v| v / lengths[from]);
            rows.row(to, 0).iter_mut().zip(v).for_each(|(o, v)| *o = v);
            rank += 1;
        }
    }
    if rank < k {
        // Any directions orthogonal to the others will do.
        let mut known = vec![0.0; n * rank];
        Mat::new(&mut known, n, rank).copy_from(rows.sub(0, 0, rank, n).t());
        let (mut all, _) = q_and_r(known, n, rank, n);
        let missing = Mat::new(&mut all, n, n).sub(0, rank, n, k - rank);
        rows.sub(rank, 0, k - rank, n).copy_from(missing.t());
    }
    let mut u = vec![0.0; m * k];
    product(
        Mat::new(&mut u, m, k),
        false,
        1.0,
        Mat::new(&mut q, m, k),
        turned.t(),
    );
    let s = order.iter().map(|&i| lengths[i] * scale).collect();
    [u, s, vt]
}
