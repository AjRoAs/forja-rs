//! Dense factorizations in host memory: LU, Cholesky, QR and singular values.
//!
//! All of them work on panels of a few columns, copied so that each column is contiguous, and
//! leave the rest to products by `gemm`. Those are cut into tiles for the threads of
//! [`threads`], and whoever updates the columns of the next panel factors it too, so that nobody
//! waits for it. Singular values go through a bidiagonal matrix (bidiagonal.rs), or through
//! rotations if the matrix is small. The inner loops are in kernels.rs.

use super::*;
use crate::backend::simd::widest_fma;
use crate::backend::threads;
use std::sync::Mutex;

#[path = "bidiagonal.rs"]
mod bidiagonal;
#[path = "kernels.rs"]
mod kernels;
pub(super) use kernels::Real;
use kernels::WIDE;

/// Columns of a panel, and the order up to which a matrix is one panel.
const PANEL: usize = 64;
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
// SAFETY: threads get windows that do not overlap, or that they only read.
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
    /// A whole row-major matrix that nobody may write to.
    pub fn read_only(a: &[T], m: usize, n: usize) -> Mat<T> {
        assert_eq!(a.len(), m * n);
        let p = a.as_ptr().cast_mut();
        Mat {
            p,
            m,
            n,
            rs: n as isize,
            cs: 1,
        }
    }
    /// A whole column-major matrix.
    fn columns(a: &mut [T], m: usize, n: usize) -> Mat<T> {
        Mat::new(a, n, m).t()
    }
    #[inline(always)]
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
        if i != j {
            self.row(i, 0).swap_with_slice(self.row(j, 0));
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
        if self.cs == 1 && from.cs == 1 {
            return (0..self.m).for_each(|i| self.row(i, 0).copy_from_slice(from.row(i, 0)));
        }
        if self.rs == 1 && from.rs == 1 {
            return self.t().copy_from(from.t());
        }
        // By squares, so that both sides stay in the cache.
        const SIDE: usize = 16;
        for i in (0..self.m).step_by(SIDE) {
            for j in (0..self.n).step_by(SIDE) {
                for i in i..self.m.min(i + SIDE) {
                    for j in j..self.n.min(j + SIDE) {
                        self.set(i, j, from.at(i, j));
                    }
                }
            }
        }
    }
    /// [`Mat::copy_from`] on several threads.
    fn copy_wide(self, from: Mat<T>) {
        let size = tile(self.m, self.n, 1 << 15).next_multiple_of(16);
        threads::run(self.m.div_ceil(size), |i| {
            let (at, rows) = (i * size, size.min(self.m - i * size));
            self.sub(at, 0, rows, self.n)
                .copy_from(from.sub(at, 0, rows, self.n));
        });
    }
}

/// How many of `count` rows or columns go in a tile: enough for a few tiles per thread, and for
/// at least `least` steps in each, when one takes `each`.
fn tile(count: usize, each: usize, least: usize) -> usize {
    let threads = crate::rayon::current_num_threads();
    let even = count.div_ceil(threads.max(1));
    even.max(least.div_ceil(each.max(1))).max(1)
}

fn multiply<T: Real>(
    c: Mat<T>,
    add: bool,
    alpha: T,
    a: Mat<T>,
    b: Mat<T>,
    par: crate::gemm::Parallelism,
) {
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
/// `c = alpha a b`, or `c += alpha a b` to `add`. `c` overlaps neither of the others.
pub(super) fn product<T: Real>(c: Mat<T>, add: bool, alpha: T, a: Mat<T>, b: Mat<T>) {
    let par = if c.m * c.n * a.n > 1 << 18 {
        crate::gemm::Parallelism::Rayon(0)
    } else {
        crate::gemm::Parallelism::None
    };
    multiply(c, add, alpha, a, b, par)
}
/// The same on this thread, for tiles.
fn product_here<T: Real>(c: Mat<T>, add: bool, alpha: T, a: Mat<T>, b: Mat<T>) {
    multiply(c, add, alpha, a, b, crate::gemm::Parallelism::None)
}

// ---- triangles ----

/// `b = l^-1 b` on this thread for the lower triangle of `l` and contiguous rows of `b`. `unit`:
/// the diagonal is 1, whatever is stored.
fn solve_lower<T: Real>(l: Mat<T>, b: Mat<T>, unit: bool) {
    let n = l.m;
    assert!(l.n == n && b.m == n);
    if n > TRIANGLE {
        let h = (n / 2).next_multiple_of(TRIANGLE);
        let (top, bottom) = (b.sub(0, 0, h, b.n), b.sub(h, 0, n - h, b.n));
        solve_lower(l.sub(0, 0, h, h), top, unit);
        product_here(bottom, true, -T::ONE, l.sub(h, 0, n - h, h), top);
        return solve_lower(l.sub(h, h, n - h, n - h), bottom, unit);
    }
    for i in 0..n {
        let row = b.row(i, 0);
        for j in 0..i {
            T::axpy(row, -l.at(i, j), b.row(j, 0));
        }
        if !unit {
            T::divide(row, l.at(i, i));
        }
    }
}

/// `a x = b` for one `b`, in place.
fn solve_vector<T: Real>(a: Mat<T>, upper: bool, unit: bool, x: &mut [T]) {
    let n = x.len();
    let by_rows = a.cs == 1;
    for k in 0..n {
        let i = if upper { n - 1 - k } else { k };
        let others = if upper { i + 1..n } else { 0..i };
        if by_rows {
            x[i] -= T::dot(&a.row(i, 0)[others.clone()], &x[others]);
        }
        if !unit {
            x[i] = x[i] / a.at(i, i);
        }
        if !by_rows {
            let others = if upper { 0..i } else { i + 1..n };
            let f = -x[i];
            T::axpy(&mut x[others.clone()], f, &a.column(i, 0)[others]);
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
    let n = a.m;
    if n == 0 || b.n == 0 {
        return;
    }
    let size = if b.n < 4 {
        1
    } else {
        tile(b.n, n * n, 1 << 17).next_multiple_of(16)
    };
    threads::run(b.n.div_ceil(size), |i| {
        let b = b.sub(0, i * size, n, size.min(b.n - i * size));
        if b.n == 1 {
            let mut x: Vec<T> = (0..n).map(|i| b.at(i, 0)).collect();
            solve_vector(a, upper, how.unit, &mut x);
            return x.iter().enumerate().for_each(|(i, &v)| b.set(i, 0, v));
        }
        let mut copy = Vec::new();
        let rows = if b.cs == 1 {
            b
        } else {
            copy.resize(n * b.n, T::ZERO);
            let rows = Mat::new(&mut copy, n, b.n);
            rows.copy_from(b);
            rows
        };
        if upper {
            // From the last row up, an upper triangle is a lower one.
            solve_lower(a.flip().t().flip().t(), rows.flip(), how.unit)
        } else {
            solve_lower(a, rows, how.unit)
        }
        if b.cs != 1 {
            b.copy_from(rows);
        }
    });
}

// ---- LU ----

/// Factors the `m x n` columns of `p` on this thread, as [`lu`].
fn lu_panel<T: Real>(p: &mut [T], m: usize, n: usize, pivots: &mut [usize]) {
    let k = pivots.len();
    for from in (0..k).step_by(WIDE) {
        let to = k.min(from + WIDE);
        // Columns without a pivot, whose step is skipped so as not to make `0 * inf`.
        let mut empty = [false; WIDE];
        for j in from..to {
            let at = j + T::largest(&p[j * m + j..(j + 1) * m]);
            pivots[j] = at;
            if at != j {
                (0..n).for_each(|c| p.swap(c * m + j, c * m + at));
            }
            let pivot = p[j * m + j];
            if pivot == T::ZERO {
                // The column is already 0: `u` gets a 0 on its diagonal.
                empty[j - from] = true;
                continue;
            }
            let (done, rest) = p.split_at_mut((j + 1) * m);
            let l = &mut done[j * m + j + 1..];
            T::divide(l, pivot);
            for c in rest.chunks_exact_mut(m).take(to - j - 1) {
                let f = -c[j];
                T::axpy(&mut c[j + 1..], f, l);
            }
        }
        let (done, rest) = p.split_at_mut(to * m);
        let l = &done[from * m..];
        for c in rest.chunks_exact_mut(m) {
            let mut f = [T::ZERO; WIDE];
            for j in from..to {
                if !empty[j - from] {
                    f[j - from] = -c[j];
                    for i in j + 1..to {
                        c[i] += f[j - from] * l[(j - from) * m + i];
                    }
                }
            }
            if to - from == WIDE {
                T::combine(&mut c[to..], &l[to..], m, &f);
            } else {
                for (j, &f) in f.iter().enumerate().take(to - from) {
                    T::axpy(&mut c[to..], f, &l[j * m + to..(j + 1) * m]);
                }
            }
        }
    }
}

/// `p a = l u` with row pivots, in place: `u` in the upper triangle, `l`, whose diagonal is 1,
/// below it. The rows of `a` are contiguous. At step `k`, rows `k` and `pivots[k]` were swapped.
pub(super) fn lu<T: Real>(a: Mat<T>, pivots: &mut [usize]) {
    let (m, n, k) = (a.m, a.n, a.m.min(a.n));
    assert_eq!(pivots.len(), k);
    if k == 0 {
        return;
    }
    let block = if k <= 2048 { PANEL } else { 2 * PANEL };
    let whole = k <= PANEL && n <= 2 * PANEL;
    let first = if whole { n } else { block.min(k) };
    let mut now = vec![T::ZERO; m * first];
    let mut next = vec![T::ZERO; if whole { 0 } else { m * first }];
    let left = a.sub(0, 0, m, first);
    let panel = Mat::columns(&mut now, m, first);
    panel.copy_from(left);
    lu_panel(&mut now, m, first, &mut pivots[..first.min(k)]);
    left.copy_from(panel);
    if whole {
        return;
    }
    let (mut at, mut width) = (0, first);
    loop {
        let (r, after) = (m - at, at + width);
        let panel = Mat::columns(&mut now[..r * width], r, width);
        let (swaps, later) = pivots[at..].split_at_mut(width);
        let swaps = &*swaps;
        // Swaps the rows of some columns, which have not seen those of this panel.
        let swapped = |from: usize, count: usize| {
            let c = a.sub(at, from, r, count);
            swaps
                .iter()
                .enumerate()
                .for_each(|(i, &p)| c.swap_rows(i, p));
            c
        };
        let update = |from: usize, count: usize| {
            let c = swapped(from, count);
            let (top, bottom) = (c.sub(0, 0, width, count), c.sub(width, 0, r - width, count));
            solve_lower(panel.sub(0, 0, width, width), top, true);
            let l = panel.sub(width, 0, r - width, width);
            product_here(bottom, true, -T::ONE, l, top);
            bottom
        };
        let following = block.min(k - after);
        let start = after + following;
        let work = r * width;
        let size = tile(n - start, work, 1 << 17).next_multiple_of(16);
        let tiles = (n - start).div_ceil(size);
        let ahead = Mutex::new((&mut next, later));
        threads::run(tiles + 2, |i| {
            if i == 0 && following > 0 {
                let c = update(after, following);
                let mut ahead = ahead.lock().unwrap();
                let (next, later) = &mut *ahead;
                let next = &mut next[..c.m * following];
                let copy = Mat::columns(next, c.m, following);
                copy.copy_from(c);
                lu_panel(next, c.m, following, &mut later[..following]);
                c.copy_from(copy);
            } else if i > 0 && i <= tiles {
                let from = start + (i - 1) * size;
                update(from, size.min(n - from));
            } else if i > tiles && at > 0 {
                swapped(0, at);
            }
        });
        swaps_from(&mut pivots[at..after], at);
        if following == 0 {
            return;
        }
        std::mem::swap(&mut now, &mut next);
        (at, width) = (after, following);
    }
}
/// Rows of a panel as rows of the matrix.
fn swaps_from(pivots: &mut [usize], at: usize) {
    pivots.iter_mut().for_each(|p| *p += at);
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

// ---- Cholesky ----

/// `a = l l^T` in place for a matrix of up to a panel.
fn cholesky_panel<T: Real>(a: Mat<T>) -> std::result::Result<(), usize> {
    let n = a.m;
    let mut u = vec![T::ZERO; n * n];
    for (i, row) in u.chunks_exact_mut(n.max(1)).enumerate() {
        (i..n).for_each(|j| row[j] = a.at(j, i));
    }
    let mut bad = None;
    T::cholesky(&mut u, n, &mut bad);
    for i in 0..n {
        (0..=i).for_each(|j| a.set(i, j, u[j * n + i]));
    }
    bad.map_or(Ok(()), Err)
}

/// `a = l l^T` in place, from the lower triangle, which is the only one with a meaning afterwards.
/// The rows of `a` are contiguous. The error is the first row whose pivot is not positive.
pub(super) fn cholesky<T: Real>(a: Mat<T>) -> std::result::Result<(), usize> {
    let n = a.m;
    if n <= PANEL {
        return cholesky_panel(a);
    }
    let mut copy = vec![T::ZERO; PANEL * n];
    for at in (0..n).step_by(PANEL) {
        let width = PANEL.min(n - at);
        let corner = a.sub(at, at, width, width);
        cholesky_panel(corner).map_err(|i| i + at)?;
        let after = at + width;
        let r = n - after;
        // The rows below, across: l21^T = l11^-1 a21^T.
        let across = Mat::new(&mut copy[..width * r], width, r);
        let below = a.sub(after, at, r, width);
        let size = tile(r, width * width, 1 << 15).next_multiple_of(16);
        threads::run(r.div_ceil(size), |i| {
            let (from, rows) = (i * size, size.min(r - i * size));
            let (b, x) = (
                below.sub(from, 0, rows, width),
                across.sub(0, from, width, rows),
            );
            x.copy_from(b.t());
            solve_lower(corner, x, false);
            b.copy_from(x.t());
        });
        // Tiles of rows, up to the diagonal, with about the same number of elements.
        let rest = a.sub(after, after, r, r);
        let tiles = (r * r * width / 2).div_ceil(1 << 17);
        let tiles = tiles.min(2 * crate::rayon::current_num_threads());
        let edge = |i: usize| {
            let part = (i as f64 / tiles as f64).root() * r as f64;
            (part as usize).next_multiple_of(8).min(r)
        };
        threads::run(tiles, |i| {
            let (from, to) = (edge(i), if i + 1 == tiles { r } else { edge(i + 1) });
            if from < to {
                let c = rest.sub(from, 0, to - from, to);
                let l = across.sub(0, from, width, to - from).t();
                product_here(c, true, -T::ONE, l, across.sub(0, 0, width, to));
            }
        });
    }
    Ok(())
}

// ---- QR ----

/// Turns `x` into `[beta; v]` and gives `tau` such that `(1 - tau [1; v] [1; v]^T) x = [beta; 0]`:
/// LAPACK's `larfg`, whose signs this keeps.
fn reflector<T: Real>(x: &mut [T]) -> T {
    let (head, tail) = x.split_at_mut(1);
    let alpha = head[0].wide();
    let squares = T::squares(tail);
    let all = alpha * alpha + squares;
    let beta = if (1e-280..1e290).contains(&all) && squares > 0.0 || all.is_nan() {
        -all.root().copysign(alpha)
    } else {
        // Scaled, so that squares neither overflow nor vanish.
        let largest = tail.iter().fold(0.0f64, |m, v| m.max(v.wide().abs()));
        if largest == 0.0 {
            return T::ZERO;
        }
        let scale = largest.max(alpha.abs());
        let squares: f64 = tail.iter().map(|v| (v.wide() / scale).powi(2)).sum();
        -(scale * (squares + (alpha / scale).powi(2)).root()).copysign(alpha)
    };
    let d = alpha - beta;
    if d.abs() > 1e-30 && T::from_wide(d).wide().is_finite() {
        T::divide(tail, T::from_wide(d));
    } else {
        tail.iter_mut()
            .for_each(|v| *v = T::from_wide(v.wide() / d));
    }
    head[0] = T::from_wide(beta);
    T::from_wide((beta - alpha) / beta)
}

/// Some reflectors after each other: `1 - v t v^T` over the rows from `at` on.
struct Block<T> {
    at: usize,
    rows: usize,
    width: usize,
    /// Their vectors in columns, with their ones and zeros written out.
    v: Vec<T>,
    t: Vec<T>,
}

/// Turns the diagonal of `t` into the triangle of the block, from the products `g = v^T v`.
fn triangle_of<T: Real>(t: Mat<T>, g: Mat<T>) {
    let n = t.m;
    if n <= WIDE {
        for j in 1..n {
            let tau = t.at(j, j);
            let mut row = [T::ZERO; WIDE];
            for (i, row) in row.iter_mut().enumerate().take(j) {
                for k in i..j {
                    *row += t.at(i, k) * g.at(k, j);
                }
            }
            (0..j).for_each(|i| t.set(i, j, -tau * row[i]));
        }
        return;
    }
    let h = (n / 2).next_multiple_of(WIDE);
    let (t1, t2) = (t.sub(0, 0, h, h), t.sub(h, h, n - h, n - h));
    triangle_of(t1, g.sub(0, 0, h, h));
    triangle_of(t2, g.sub(h, h, n - h, n - h));
    let mut w = vec![T::ZERO; h * (n - h)];
    let w = Mat::new(&mut w, h, n - h);
    product_here(w, false, T::ONE, g.sub(0, h, h, n - h), t2);
    product_here(t.sub(0, h, h, n - h), false, -T::ONE, t1, w);
}

impl<T: Real> Block<T> {
    /// From the vectors, written out, and their `tau`.
    fn new(at: usize, rows: usize, mut v: Vec<T>, taus: &[T]) -> Block<T> {
        let width = taus.len();
        let (mut t, mut g) = (vec![T::ZERO; width * width], vec![T::ZERO; width * width]);
        let (tm, gm) = (
            Mat::new(&mut t, width, width),
            Mat::new(&mut g, width, width),
        );
        taus.iter().enumerate().for_each(|(i, &v)| tm.set(i, i, v));
        let vm = Mat::columns(&mut v[..rows * width], rows, width);
        product_here(gm, false, T::ONE, vm.t(), vm);
        triangle_of(tm, gm);
        Block {
            at,
            rows,
            width,
            v,
            t,
        }
    }
    /// Applies the reflectors, or their transpose, to the columns of a whole matrix `c`.
    fn apply(&self, c: Mat<T>, transposed: bool) {
        let v = &self.v[..self.rows * self.width];
        let v = Mat::read_only(v, self.width, self.rows).t();
        let t = Mat::read_only(&self.t, self.width, self.width);
        let t = if transposed { t.t() } else { t };
        let c = c.sub(self.at, 0, self.rows, c.n);
        let mut w = vec![T::ZERO; 2 * self.width * c.n];
        let (w, tw) = w.split_at_mut(self.width * c.n);
        let (w, tw) = (
            Mat::columns(w, self.width, c.n),
            Mat::columns(tw, self.width, c.n),
        );
        product_here(w, false, T::ONE, v.t(), c);
        product_here(tw, false, T::ONE, t, w);
        product_here(c, true, -T::ONE, v, tw);
    }
}

/// Factors the columns of `p`, which are the rows from `at` on of a matrix, on this thread: `r`
/// stays in the upper triangle.
fn qr_panel<T: Real>(p: &mut [T], m: usize, n: usize, at: usize) -> Block<T> {
    let mut v = vec![T::ZERO; m * n];
    let mut taus = vec![T::ZERO; n];
    for from in (0..n).step_by(WIDE) {
        let to = n.min(from + WIDE);
        for j in from..to {
            let (done, rest) = p.split_at_mut((j + 1) * m);
            let x = &mut done[j * m + j..];
            let tau = reflector(x);
            taus[j] = tau;
            let x = &x[1..];
            v[j * m + j] = T::ONE;
            v[j * m + j + 1..(j + 1) * m].copy_from_slice(x);
            for c in rest.chunks_exact_mut(m).take(to - j - 1) {
                let f = -tau * (c[j] + T::dot(x, &c[j + 1..]));
                c[j] += f;
                T::axpy(&mut c[j + 1..], f, x);
            }
        }
        if to == n {
            break;
        }
        // All the others at once.
        let v = &v[from * m + from..to * m];
        let (mut g, mut t) = ([T::ZERO; WIDE * WIDE], [T::ZERO; WIDE * WIDE]);
        for j in 0..WIDE {
            let row: &mut [T; WIDE] = (&mut g[j * WIDE..][..WIDE]).try_into().unwrap();
            T::dots(row, v, m, &v[j * m..][..m - from]);
            t[j * WIDE + j] = taus[from + j];
        }
        triangle_of(Mat::new(&mut t, WIDE, WIDE), Mat::new(&mut g, WIDE, WIDE));
        for c in p[to * m..].chunks_exact_mut(m) {
            let (mut w, mut f) = ([T::ZERO; WIDE], [T::ZERO; WIDE]);
            T::dots(&mut w, v, m, &c[from..]);
            for j in 0..WIDE {
                (0..=j).for_each(|i| f[j] -= t[i * WIDE + j] * w[i]);
            }
            T::combine(&mut c[from..], v, m, &f);
        }
    }
    Block::new(at, m, v, &taus)
}

/// The reflectors of the first `k` columns of `a`, whose columns are contiguous and which keeps `r`
/// in its upper triangle.
fn qr<T: Real>(a: Mat<T>, k: usize) -> Vec<Block<T>> {
    let (m, n) = (a.m, a.n);
    // The rows from `at` on of some columns, factored in a copy.
    let factor = |at: usize, width: usize| {
        let c = a.sub(at, at, m - at, width);
        let mut copy = vec![T::ZERO; c.m * width];
        let to = Mat::columns(&mut copy, c.m, width);
        to.copy_from(c);
        let block = qr_panel(&mut copy, c.m, width, at);
        c.copy_from(to);
        block
    };
    if k == 0 {
        return Vec::new();
    }
    let mut blocks = vec![factor(0, PANEL.min(k))];
    loop {
        let last = &blocks[blocks.len() - 1];
        let after = last.at + last.width;
        let following = PANEL.min(k - after);
        let start = after + following;
        let size = tile(n - start, last.rows * last.width, 1 << 16).next_multiple_of(8);
        let ahead = Mutex::new(None);
        threads::run((n - start).div_ceil(size) + 1, |i| {
            if i > 0 {
                let from = start + (i - 1) * size;
                last.apply(a.sub(0, from, m, size.min(n - from)), true);
            } else if following > 0 {
                last.apply(a.sub(0, after, m, following), true);
                *ahead.lock().unwrap() = Some(factor(after, following));
            }
        });
        match ahead.into_inner().unwrap() {
            Some(block) => blocks.push(block),
            None => return blocks,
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
    let mut across = vec![T::ZERO; m * n];
    let rows = Mat::new(&mut a, m, n);
    let columns = Mat::columns(&mut across, m, n);
    columns.t().copy_wide(rows.t());
    let blocks = qr(columns, k);
    let mut q = vec![T::ZERO; m * width];
    let out = Mat::new(&mut q, m, width);
    // Each tile of columns of the identity goes through the blocks from last to first, but for
    // those that only touch its zeros.
    let size = tile(width, m * k, 1 << 17).next_multiple_of(8);
    threads::run(width.div_ceil(size), |i| {
        let (from, count) = (i * size, size.min(width - i * size));
        let mut tile = vec![T::ZERO; m * count];
        (0..count).for_each(|j| tile[j * m + from + j] = T::ONE);
        let tile = Mat::columns(&mut tile, m, count);
        for block in blocks.iter().rev() {
            if block.at < from + count {
                block.apply(tile, false);
            }
        }
        out.sub(0, from, m, count).copy_from(tile);
    });
    let mut r = vec![T::ZERO; width * n];
    let to = Mat::new(&mut r, width, n);
    to.sub(0, 0, k, n).copy_wide(columns.sub(0, 0, k, n));
    for i in 1..k {
        to.row(i, 0)[..i].fill(T::ZERO);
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
/// The order up to which rotations of whole rows are fast enough.
const FEW: usize = 64;
/// The order up to which `F32` matrices are computed in `f64`, which costs them little.
const PRECISE: usize = 256;

/// Turns pairs of rows of `w` until all are orthogonal and in decreasing length, and does the same
/// to those of `g`.
fn orthogonalize(w: Mat<f64>, g: Mat<f64>, tol: f64) {
    let n = w.m;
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
    }
}

/// `(g, s, v)` with `w = g^T diag(s) v` for a `k x n` matrix with no more rows than columns: one
/// orthogonal row of `g` and one of `v` for each singular value, in decreasing order.
fn singular_rows(mut w: Vec<f64>, k: usize, n: usize, tol: f64) -> [Vec<f64>; 3] {
    let mut g = vec![0.0; k * k];
    let (w, g) = (Mat::new(&mut w, k, n), Mat::new(&mut g, k, k));
    (0..k).for_each(|i| g.set(i, i, 1.0));
    orthogonalize(w, g, tol);
    let length = |i: usize| dot(w.row(i, 0), w.row(i, 0)).root();
    let lengths: Vec<f64> = (0..k).map(length).collect();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));

    let (mut turned, mut v) = (vec![0.0; k * k], vec![0.0; k * n]);
    let (left, rows) = (Mat::new(&mut turned, k, k), Mat::new(&mut v, k, n));
    // Shorter rows are rounding errors of a matrix without full rank, or zeros.
    let least = order.first().map_or(0.0, |&i| lengths[i]) * f64::EPSILON * f64::EPSILON;
    let mut rank = 0;
    for (to, &from) in order.iter().enumerate() {
        left.row(to, 0).copy_from_slice(g.row(from, 0));
        if lengths[from] > least {
            let v = w.row(from, 0).iter().map(|v| v / lengths[from]);
            rows.row(to, 0).iter_mut().zip(v).for_each(|(o, v)| *o = v);
            rank += 1;
        }
    }
    complete(rows, rank);
    [turned, order.iter().map(|&i| lengths[i]).collect(), v]
}
/// Fills the rows from `rank` on with any directions orthogonal to the others and to each other.
fn complete(rows: Mat<f64>, rank: usize) {
    let (k, n) = (rows.m, rows.n);
    if rank < k {
        let mut known = vec![0.0; n * rank];
        Mat::new(&mut known, n, rank).copy_from(rows.sub(0, 0, rank, n).t());
        let (mut all, _) = q_and_r(known, n, rank, n);
        let missing = Mat::new(&mut all, n, n).sub(0, rank, n, k - rank);
        rows.sub(rank, 0, k - rank, n).copy_from(missing.t());
    }
}

/// `(u, s, v^T)` of an `m x n` matrix with `k` singular values, the smaller of both sizes, in
/// decreasing order.
pub(super) fn svd<T: Real>(mut a: Vec<T>, m: usize, n: usize) -> [Vec<T>; 3] {
    let k = m.min(n);
    if size_of::<T>() == 4 && k <= PRECISE {
        let wide = a.iter().map(|v| v.wide()).collect::<Vec<f64>>();
        return svd(wide, m, n).map(|v| v.iter().map(|&v| T::from_wide(v)).collect());
    }
    if m < n {
        let mut across = vec![T::ZERO; m * n];
        Mat::new(&mut across, n, m).copy_wide(Mat::new(&mut a, m, n).t());
        let [mut u, s, mut vt] = svd(across, n, m);
        let mut out = [vec![T::ZERO; m * k], vec![T::ZERO; k * n]];
        Mat::new(&mut out[0], m, k).copy_wide(Mat::new(&mut vt, k, m).t());
        Mat::new(&mut out[1], k, n).copy_wide(Mat::new(&mut u, n, k).t());
        let [u, vt] = out;
        return [u, s, vt];
    }
    let mut largest = 0.0f64;
    for v in &a {
        let v = v.wide().abs();
        if !v.is_finite() {
            return [m * k, k, k * n].map(|len| vec![T::from_wide(f64::NAN); len]);
        }
        largest = largest.max(v);
    }
    // A power of two loses no digits.
    let scale = if largest > 0.0 {
        largest.log2().floor().exp2()
    } else {
        1.0
    };
    let scaled = |v: &[f64]| v.iter().map(|v| T::from_wide(v * scale)).collect();
    if k <= FEW {
        let tol = f64::EPSILON * 4.0 * (m.max(n) as f64).root();
        let a = a.iter().map(|v| v.wide() / scale).collect();
        let (mut q, r) = q_and_r(a, m, n, k);
        // a = q r = q g^T s v^T
        let [mut g, s, vt] = singular_rows(r, k, n, tol);
        let mut u = vec![0.0; m * k];
        let (out, q) = (Mat::new(&mut u, m, k), Mat::new(&mut q, m, k));
        product(out, false, 1.0, q, Mat::new(&mut g, k, k).t());
        let narrow = |v: &[f64]| v.iter().map(|&v| T::from_wide(v)).collect();
        return [narrow(&u), scaled(&s), narrow(&vt)];
    }
    a.iter_mut()
        .for_each(|v| *v = T::from_wide(v.wide() / scale));
    if m == n {
        let mut across = vec![T::ZERO; n * n];
        Mat::columns(&mut across, n, n)
            .t()
            .copy_wide(Mat::new(&mut a, n, n).t());
        let (u, s, vt) = bidiagonal::svd(across, n);
        return [u, scaled(&s), vt];
    }
    let (mut q, mut r) = q_and_r(a, m, n, k);
    let mut across = vec![T::ZERO; n * n];
    Mat::columns(&mut across, n, n).copy_wide(Mat::new(&mut r, n, n));
    let (mut turned, s, vt) = bidiagonal::svd(across, n);
    let mut u = vec![T::ZERO; m * k];
    product(
        Mat::new(&mut u, m, k),
        false,
        T::ONE,
        Mat::new(&mut q, m, k),
        Mat::new(&mut turned, k, k),
    );
    [u, scaled(&s), vt]
}
