//! Singular values of a square matrix through a bidiagonal one.
//!
//! Reflectors from both sides leave two diagonals (LAPACK's `gebrd`: half of the work is products
//! by vectors, over tiles of columns that stay with their thread). Those are split in halves down
//! to a few rows, and the singular values of two halves joined by one row are the roots of a
//! function with one pole for each value of the halves (Gu and Eisenstat, "A divide-and-conquer
//! algorithm for the bidiagonal SVD", 1995). The roots are found in `f64` for both types, as
//! distances to the nearest pole, and the vectors follow from the row for which those roots are
//! exact, so they are orthogonal however close two values are.

use super::*;

/// Rows of the pieces that are solved by rotations.
const LEAF: usize = 24;
/// Columns that are reduced before the rest of the matrix is updated.
const STRIP: usize = 32;

/// `(u, s, v^T)` of the column-major `n x n` matrix `a`, the vectors row-major and the values in
/// decreasing order.
pub(super) fn svd<T: Real>(mut a: Vec<T>, n: usize) -> (Vec<T>, Vec<f64>, Vec<T>) {
    let (mut d, mut e) = (vec![0.0; n], vec![0.0; n]);
    let (left, right) = reduce(&mut a, n, &mut d, &mut e);
    let (mut u, mut v) = (a, vec![T::ZERO; n * n]);
    u.fill(T::ZERO);
    let (um, vm) = (Mat::columns(&mut u, n, n), Mat::columns(&mut v, n, n));
    let s = conquer(&d, &e, um, vm);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| s[j].total_cmp(&s[i]));
    let (mut out, mut vt) = (vec![T::ZERO; n * n], vec![T::ZERO; n * n]);
    let (to, vt_rows) = (Mat::new(&mut out, n, n), Mat::new(&mut vt, n, n));
    let size = tile(n, 2 * n * n, 1 << 17).next_multiple_of(8);
    let tiles = n.div_ceil(size);
    threads::run(2 * tiles, |i| {
        let from = i % tiles * size;
        let columns = &order[from..n.min(from + size)];
        let (source, blocks) = if i < tiles { (um, &left) } else { (vm, &right) };
        let mut c = vec![T::ZERO; n * columns.len()];
        let c = Mat::columns(&mut c, n, columns.len());
        for (j, &at) in columns.iter().enumerate() {
            c.column(j, 0).copy_from_slice(source.column(at, 0));
        }
        for block in blocks.iter().rev() {
            block.apply(c, false);
        }
        if i < tiles {
            to.sub(0, from, n, c.n).copy_from(c);
        } else {
            vt_rows.sub(from, 0, c.n, n).copy_from(c.t());
        }
    });
    (out, order.iter().map(|&i| s[i]).collect(), vt)
}

// ---- to two diagonals ----

/// `y += sum f[j] m_j` for the first columns of `m`, `ld` apart. They are there in groups of 8,
/// with zeros if need be.
fn add_columns<T: Real>(y: &mut [T], m: &[T], ld: usize, f: &[T], sign: T) {
    for (g, f) in f.chunks(WIDE).enumerate() {
        let mut all = [T::ZERO; WIDE];
        all.iter_mut().zip(f).for_each(|(a, &f)| *a = sign * f);
        T::combine(y, &m[g * WIDE * ld..], ld, &all);
    }
}
/// `y[j] = m_j . x` for the same.
fn dot_columns<T: Real>(y: &mut [T], m: &[T], ld: usize, x: &[T]) {
    for (g, y) in y.chunks_mut(WIDE).enumerate() {
        let mut all = [T::ZERO; WIDE];
        T::dots(&mut all, &m[g * WIDE * ld..], ld, x);
        y.copy_from_slice(&all[..y.len()]);
    }
}

/// [`reflector`] for a matrix whose largest element is about 1. What is left of one without full
/// rank are rounding errors, and then those of rounding errors, down to numbers without digits:
/// these count as 0.
fn reflect<T: Real>(x: &mut [T]) -> T {
    if T::squares(x) < 1e-60 {
        x.fill(T::ZERO);
        return T::ZERO;
    }
    reflector(x)
}
/// `a = q b p^T` with `b` upper bidiagonal: `d` on the diagonal and `e` right of it. Gives the
/// reflectors of `q` and of `p`.
fn reduce<T: Real>(
    a: &mut [T],
    n: usize,
    d: &mut [f64],
    e: &mut [f64],
) -> (Vec<Block<T>>, Vec<Block<T>>) {
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for at in (0..n).step_by(STRIP) {
        let r = n - at;
        let width = STRIP.min(r);
        // The rest of the matrix is `a - v y^T - x u^T`, and every column of these is as long as
        // what is left of it.
        let new = || vec![T::ZERO; r * STRIP];
        let (mut v, mut u, mut x, mut y) = (new(), new(), new(), new());
        let mut taus = [[T::ZERO; STRIP]; 2];
        let mut row = vec![T::ZERO; r];
        // Tiles of columns: a thread keeps its own through the strip.
        let size = tile(r, r, 1 << 14).next_multiple_of(WIDE);
        let tiles = r.div_ceil(size);
        let mut parts = vec![T::ZERO; if tiles > 1 { tiles * r } else { 0 }];
        for i in 0..width {
            let coefficients = |m: &[T], count: usize| -> [T; STRIP] {
                std::array::from_fn(|j| if j < count { m[j * r + i] } else { T::ZERO })
            };
            let (yi, ui) = (coefficients(&y, i), coefficients(&u, i));
            let c = &mut a[(at + i) * n + at + i..][..r - i];
            add_columns(c, &v[i..], r, &yi[..i], -T::ONE);
            add_columns(c, &x[i..], r, &ui[..i], -T::ONE);
            let tau = reflect(c);
            taus[0][i] = tau;
            d[at + i] = c[0].wide();
            let vi = &mut v[i * r..][..r];
            vi[i] = T::ONE;
            vi[i + 1..].copy_from_slice(&c[1..]);
            if i + 1 == r {
                break;
            }

            // y = tau (a - v y^T - x u^T)^T v_i, over the columns that are left.
            let a = &*a;
            let after = i + 1;
            let vi = &v[i * r + i..][..r - i];
            {
                let (y_new, row) = (&mut y[i * r..][..r], &mut row[..]);
                let (y_new, row) = (Mat::new(y_new, 1, r), Mat::new(row, 1, r));
                threads::run(tiles, |t| {
                    let (from, to) = ((t * size).max(after), r.min((t + 1) * size));
                    if from >= to {
                        return;
                    }
                    let columns = &a[(at + from) * n + at + i..];
                    let y = y_new.sub(0, from, 1, to - from).row(0, 0);
                    let whole = (to - from) / WIDE * WIDE;
                    dot_columns(&mut y[..whole], columns, n, vi);
                    for j in whole..to - from {
                        y[j] = T::dot(&columns[j * n..][..r - i], vi);
                    }
                    let row = row.sub(0, from, 1, to - from).row(0, 0);
                    for (j, x) in row.iter_mut().enumerate() {
                        *x = columns[j * n];
                    }
                });
            }
            let (mut vv, mut xv) = ([T::ZERO; STRIP], [T::ZERO; STRIP]);
            dot_columns(&mut vv[..i], &v[i..], r, vi);
            dot_columns(&mut xv[..i], &x[i..], r, vi);
            let (known, y_new) = y.split_at_mut(i * r);
            let y_new = &mut y_new[after..r];
            // Whole groups of columns reach the one being made, so the last ones go one by one.
            add_known(y_new, &known[after.min(known.len())..], r, &vv[..i]);
            add_columns(y_new, &u[after..], r, &xv[..i], -T::ONE);
            y_new.iter_mut().for_each(|y| *y = *y * tau);

            // Row i of what is left, and its reflector.
            let (vi, xi) = (coefficients(&v, i + 1), coefficients(&x, i));
            let line = &mut row[after..];
            add_columns(line, &y[after..], r, &vi[..i + 1], -T::ONE);
            add_columns(line, &u[after..], r, &xi[..i], -T::ONE);
            let tau = reflect(line);
            taus[1][i] = tau;
            e[at + i] = line[0].wide();
            line[0] = T::ONE;
            u[i * r + after..][..r - after].copy_from_slice(line);
            let ui = &*line;

            // x = tau (a - v y^T - x u^T) u_i, over the rows that are left.
            let x_new = &mut vec![T::ZERO; r - after][..];
            let sum = |t: usize, out: &mut [T]| {
                let (from, to) = ((t * size).max(after), r.min((t + 1) * size));
                if from < to {
                    let columns = &a[(at + from) * n + at + after..];
                    let f = &ui[from - after..to - after];
                    let whole = f.len() / WIDE * WIDE;
                    add_columns(out, columns, n, &f[..whole], T::ONE);
                    for j in whole..f.len() {
                        T::axpy(out, f[j], &columns[j * n..][..r - after]);
                    }
                }
            };
            if tiles == 1 {
                sum(0, x_new);
            } else {
                let all = Mat::new(&mut parts, tiles, r);
                threads::run(tiles, |t| {
                    let part = &mut all.row(t, 0)[..r - after];
                    part.fill(T::ZERO);
                    sum(t, part);
                });
                add_known(x_new, &parts, r, &vec![-T::ONE; tiles]);
            }
            let (mut yu, mut uu) = ([T::ZERO; STRIP], [T::ZERO; STRIP]);
            dot_columns(&mut yu[..i + 1], &y[after..], r, ui);
            dot_columns(&mut uu[..i], &u[after..], r, ui);
            add_columns(x_new, &v[after..], r, &yu[..i + 1], -T::ONE);
            add_columns(x_new, &x[after..], r, &uu[..i], -T::ONE);
            for (to, &v) in x[i * r + after..][..r - after].iter_mut().zip(&*x_new) {
                *to = v * tau;
            }
        }
        if r > width {
            let rest = Mat::columns(a, n, n).sub(at + width, at + width, r - width, r - width);
            let columns = |m: &mut Vec<T>| {
                Mat::columns(&mut m[..r * width], r, width).sub(width, 0, r - width, width)
            };
            let (v, u, x, y) = (
                columns(&mut v),
                columns(&mut u),
                columns(&mut x),
                columns(&mut y),
            );
            let size = tile(rest.n, rest.m * width, 1 << 16).next_multiple_of(WIDE);
            threads::run(rest.n.div_ceil(size), |i| {
                let (from, count) = (i * size, size.min(rest.n - i * size));
                let c = rest.sub(0, from, rest.m, count);
                product_here(c, true, -T::ONE, v, y.sub(from, 0, count, width).t());
                product_here(c, true, -T::ONE, x, u.sub(from, 0, count, width).t());
            });
        }
        left.push(Block::new(at, r, v, &taus[0][..width]));
        right.push(Block::new(at, r, u, &taus[1][..width]));
    }
    (left, right)
}
/// `y -= sum f[j] m_j` where only those columns are there.
fn add_known<T: Real>(y: &mut [T], m: &[T], ld: usize, f: &[T]) {
    let whole = f.len() / WIDE * WIDE;
    add_columns(y, m, ld, &f[..whole], -T::ONE);
    for j in whole..f.len() {
        T::axpy(y, -f[j], &m[j * ld..][..y.len()]);
    }
}

// ---- divide and conquer ----

/// Rows `from..from + n` of the matrix. Its columns are as many, or one more if `wide`, whose
/// place in `v` holds the direction that these rows do not reach.
struct Piece {
    from: usize,
    n: usize,
    wide: bool,
}
/// The pieces by level, with the whole matrix last.
fn pieces(n: usize) -> Vec<Vec<Piece>> {
    let mut levels = vec![vec![Piece {
        from: 0,
        n,
        wide: false,
    }]];
    loop {
        let mut next = Vec::new();
        for p in &levels[levels.len() - 1] {
            if p.n > LEAF {
                let first = p.n / 2;
                next.push(Piece {
                    from: p.from,
                    n: first,
                    wide: true,
                });
                next.push(Piece {
                    from: p.from + first + 1,
                    n: p.n - first - 1,
                    wide: p.wide,
                });
            }
        }
        if next.is_empty() {
            levels.reverse();
            return levels;
        }
        levels.push(next);
    }
}

/// The singular values of the upper bidiagonal matrix with diagonals `d` and `e`, in any order. The
/// columns of `u` and `v`, which start as zeros, get their vectors.
fn conquer<T: Real>(d: &[f64], e: &[f64], u: Mat<T>, v: Mat<T>) -> Vec<f64> {
    let n = d.len();
    let mut s = vec![0.0; n];
    let values = Mat::new(&mut s, 1, n);
    for level in pieces(n) {
        // The large pieces one after the other, each on all threads.
        let together = level.len() > 2;
        let one = |i: usize| {
            let p: &Piece = &level[i];
            let s = values.sub(0, p.from, 1, p.n).row(0, 0);
            if p.n <= LEAF {
                small(p, d, e, s, u, v);
            } else {
                join(p, d, e, s, u, v, together);
            }
        };
        if together {
            threads::run(level.len(), one);
        } else {
            (0..level.len()).for_each(one);
        }
    }
    s
}

/// A piece of few rows, by rotations.
fn small<T: Real>(p: &Piece, d: &[f64], e: &[f64], s: &mut [f64], u: Mat<T>, v: Mat<T>) {
    let (n, m) = (p.n, p.n + p.wide as usize);
    let mut b = vec![0.0; n * m];
    for i in 0..n {
        b[i * m + i] = d[p.from + i];
        if i + 1 < m {
            b[i * m + i + 1] = e[p.from + i];
        }
    }
    let tol = f64::EPSILON * 4.0 * (m as f64).root();
    let [g, values, mut rows] = singular_rows(b, n, m, tol);
    s.copy_from_slice(&values);
    rows.resize(m * m, 0.0);
    if p.wide {
        complete(Mat::new(&mut rows, m, m), n);
    }
    let copy = |to: Mat<T>, from: &[f64], n: usize| {
        for (i, &v) in from.iter().enumerate() {
            to.set(p.from + i % n, p.from + i / n, T::from_wide(v));
        }
    };
    copy(u, &g, n);
    copy(v, &rows, m);
}

/// A singular value of one of the halves: its place among the columns of `u` and `v`, and which
/// halves of them are not 0.
#[derive(Clone, Copy)]
struct Pole {
    d: f64,
    z: f64,
    at: usize,
    halves: [bool; 2],
}

/// Two columns `(x, y) = (c x + s y, c y - s x)`.
fn rotate<T: Real>(m: Mat<T>, rows: (usize, usize), x: usize, y: usize, c: f64, s: f64) {
    let m = m.sub(rows.0, 0, rows.1, m.n);
    let (c, s) = (T::from_wide(c), T::from_wide(s));
    for (x, y) in m.column(x, 0).iter_mut().zip(m.column(y, 0)) {
        (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
    }
}

/// Joins the halves of a piece, whose values are in `s`.
fn join<T: Real>(p: &Piece, d: &[f64], e: &[f64], s: &mut [f64], u: Mat<T>, v: Mat<T>, here: bool) {
    let (from, n) = (p.from, p.n);
    let first = n / 2;
    let middle = from + first;
    let (alpha, beta) = (d[middle], e[middle]);
    let spare = from + n;
    let each = |tasks: usize, f: &(dyn Fn(usize) + Sync)| {
        if here {
            (0..tasks).for_each(f);
        } else {
            threads::run(tasks, f);
        }
    };

    // In the directions of the halves the matrix is the middle row `z` over a diagonal.
    let mut zero = alpha * v.at(middle, middle).wide();
    let mut halves = [true, false];
    if p.wide {
        // Both halves have a direction they do not reach: one that takes all of `z`, one without.
        let other = beta * v.at(middle + 1, spare).wide();
        let length = zero.hypot(other);
        if other != 0.0 {
            let rows = (from, n + 1);
            rotate(v, rows, middle, spare, zero / length, other / length);
            halves = [true, true];
            zero = length;
        }
    }
    let mut poles: Vec<Pole> = (0..n)
        .filter(|&i| i != first)
        .map(|i| {
            let top = i < first;
            let z = if top {
                alpha * v.at(middle, from + i).wide()
            } else {
                beta * v.at(middle + 1, from + i).wide()
            };
            Pole {
                d: s[i],
                z,
                at: from + i,
                halves: [top, !top],
            }
        })
        .collect();
    poles.sort_by(|a, b| a.d.total_cmp(&b.d));

    // Values that the row does not change, or so close that a rotation leaves one unchanged.
    let largest = poles[poles.len() - 1].d.max(alpha.abs()).max(beta.abs());
    // The largest element of the whole matrix is about 1, and the fourth powers below must not
    // vanish.
    let tol = (4.0 * T::EPSILON * largest).max(1e-60);
    if zero.abs() <= tol {
        zero = tol;
    }
    let mut kept = vec![Pole {
        d: 0.0,
        z: zero,
        at: middle,
        halves,
    }];
    for mut pole in poles {
        if pole.z.abs() <= tol {
            continue;
        }
        let last = kept.len() - 1;
        if last > 0 && pole.d - kept[last].d <= tol {
            let near = kept[last];
            let length = pole.z.hypot(near.z);
            let (c, s) = (pole.z / length, -near.z / length);
            rotate(u, (from, n), near.at, pole.at, c, s);
            rotate(v, (from, n + p.wide as usize), near.at, pole.at, c, s);
            pole.z = length;
            pole.halves = [0, 1].map(|h| pole.halves[h] || near.halves[h]);
            kept[last] = pole;
        } else {
            pole.d = pole.d.max(tol / 2.0);
            kept.push(pole);
        }
    }

    let k = kept.len();
    let (poles, z): (Vec<f64>, Vec<f64>) = kept.iter().map(|p| (p.d, p.z)).unzip();
    let squares: Vec<f64> = z.iter().map(|z| z * z).collect();
    let total: f64 = squares.iter().sum();
    // Every root as a pole and the distance from it.
    let mut roots = vec![0.0; 2 * k];
    let (near, away) = roots.split_at_mut(k);
    let tasks = k.div_ceil(16);
    {
        let (near, away) = (Mat::new(near, 1, k), Mat::new(away, 1, k));
        each(tasks, &|t| {
            for i in t * 16..k.min(t * 16 + 16) {
                let (pole, distance) = root(&poles, &squares, i, total);
                near.set(0, i, pole);
                away.set(0, i, distance);
            }
        });
    }
    let (near, away) = (&*near, &*away);
    // The row whose roots are exactly these.
    let mut exact = vec![0.0; k];
    {
        let exact = Mat::new(&mut exact, 1, k);
        each(tasks, &|t| {
            for j in t * 16..k.min(t * 16 + 16) {
                let d = poles[j];
                let last = k - 1;
                let mut square = (near[last] - d + away[last]) * (near[last] + d + away[last]);
                ratios(&near[..j], &away[..j], &poles[..j], d, &mut square);
                ratios(
                    &near[j..last],
                    &away[j..last],
                    &poles[j + 1..],
                    d,
                    &mut square,
                );
                exact.set(0, j, square.abs().root().copysign(z[j]));
            }
        });
    }

    // Columns with a top half first and those with a bottom half last.
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|&j| match kept[j].halves {
        [true, false] => 0,
        [true, true] => 1,
        _ => 2,
    });
    let count = |h: usize| kept.iter().filter(|p| p.halves[h]).count();
    let (tops, bottoms) = (count(0), count(1));
    let (mut left, mut right) = (vec![T::ZERO; k * k], vec![T::ZERO; k * k]);
    let (left, right) = (
        Mat::columns(&mut left, k, k),
        Mat::columns(&mut right, k, k),
    );
    each(tasks, &|t| {
        let (mut a, mut b) = (vec![0.0; k], vec![0.0; k]);
        for i in t * 16..k.min(t * 16 + 16) {
            vectors(&poles, &exact, near[i], away[i], &mut a, &mut b);
            let (a_length, b_length) = (dot(&a, &a).root(), dot(&b, &b).root());
            let (left, right) = (left.column(i, 0), right.column(i, 0));
            for (to, &j) in order.iter().enumerate() {
                left[to] = T::from_wide(a[j] / a_length);
                right[to] = T::from_wide(b[j] / b_length);
            }
        }
    });

    // The new vectors take the places of the old ones that went into them.
    for (m, q, height, is_left) in [(u, left, n, true), (v, right, n + p.wide as usize, false)] {
        let mut new = vec![T::ZERO; height * k];
        let new = Mat::columns(&mut new, height, k);
        let split = first + !is_left as usize;
        let bottom = first + 1;
        for (at, rows, start, columns) in [
            (0, split, 0, tops),
            (bottom, height - bottom, k - bottoms, bottoms),
        ] {
            let mut old = vec![T::ZERO; rows * columns];
            let old = Mat::columns(&mut old, rows, columns);
            each(columns.div_ceil(16), &|t| {
                for j in t * 16..columns.min(t * 16 + 16) {
                    let from = m.sub(from + at, kept[order[start + j]].at, rows, 1);
                    old.column(j, 0).copy_from_slice(from.column(0, 0));
                }
            });
            let (to, q) = (new.sub(at, 0, rows, k), q.sub(start, 0, columns, k));
            if here {
                product_here(to, false, T::ONE, old, q);
            } else {
                product(to, false, T::ONE, old, q);
            }
        }
        if is_left {
            let row = order.iter().position(|&j| j == 0).unwrap();
            (0..k).for_each(|i| new.set(first, i, q.at(row, i)));
        }
        each(tasks, &|t| {
            for (i, pole) in kept.iter().enumerate().skip(t * 16).take(16) {
                let to = m.sub(from, pole.at, height, 1);
                to.column(0, 0).copy_from_slice(new.column(i, 0));
            }
        });
    }
    for i in 0..k {
        s[kept[i].at - from] = near[i] + away[i];
    }
}

/// Sums `z / (d^2 - x^2)` and `z / (d^2 - x^2)^2` for `x = near + away`.
#[inline(always)]
fn sums_lanes<const FMA: bool>(d: &[f64], z: &[f64], near: f64, away: f64, out: &mut [f64; 2]) {
    const N: usize = 16;
    let (mut a, mut b) = ([0.0f64; N], [0.0f64; N]);
    let ((d, d_rest), (z, z_rest)) = (d.as_chunks::<N>(), z.as_chunks::<N>());
    for (d, z) in d.iter().zip(z) {
        for i in 0..N {
            let over = 1.0 / ((d[i] - near - away) * (d[i] + near + away));
            let term = z[i] * over;
            a[i] += term;
            b[i] += term * over;
        }
    }
    *out = [0.0; 2];
    for i in 0..N {
        out[0] += a[i];
        out[1] += b[i];
    }
    for (d, z) in d_rest.iter().zip(z_rest) {
        let over = 1.0 / ((d - near - away) * (d + near + away));
        out[0] += z * over;
        out[1] += z * over * over;
    }
}
widest_fma!(sums, sums_lanes, (d: &[f64], z: &[f64], near: f64, away: f64, out: &mut [f64; 2]));

/// Multiplies `out` by `(x^2 - d^2) / (pole^2 - d^2)` for every root `x = near + away`.
#[inline(always)]
fn ratios_lanes<const FMA: bool>(near: &[f64], away: &[f64], poles: &[f64], d: f64, out: &mut f64) {
    const N: usize = 16;
    let mut all = [1.0f64; N];
    let ratio = |x: f64, y: f64, p: f64| ((x - d + y) * (x + d + y)) / ((p - d) * (p + d));
    let whole = near.len() / N * N;
    let (nears, _) = near.as_chunks::<N>();
    for (g, x) in nears.iter().enumerate() {
        let y: &[f64; N] = away[g * N..][..N].try_into().unwrap();
        let p: &[f64; N] = poles[g * N..][..N].try_into().unwrap();
        for i in 0..N {
            all[i] *= ((x[i] - d + y[i]) * (x[i] + d + y[i])) / ((p[i] - d) * (p[i] + d));
        }
    }
    for v in all {
        *out *= v;
    }
    for i in whole..near.len() {
        *out *= ratio(near[i], away[i], poles[i]);
    }
}
widest_fma!(ratios, ratios_lanes,
    (near: &[f64], away: &[f64], poles: &[f64], d: f64, out: &mut f64));

/// The singular vectors, of any length, of the row `z` over the diagonal `d` (whose first element
/// is 0) for the value `near + away`: `left` is `[-1, d z / (d^2 - x^2)]`, `right` `z / (d^2 - x^2)`.
#[inline(always)]
fn vectors_lanes<const FMA: bool>(
    d: &[f64],
    z: &[f64],
    near: f64,
    away: f64,
    left: &mut [f64],
    right: &mut [f64],
) {
    for (((d, z), left), right) in d.iter().zip(z).zip(left.iter_mut()).zip(right) {
        let v = z / ((d - near - away) * (d + near + away));
        *right = v;
        *left = d * v;
    }
    left[0] = -1.0;
}
widest_fma!(vectors, vectors_lanes,
    (d: &[f64], z: &[f64], near: f64, away: f64, left: &mut [f64], right: &mut [f64]));

/// Root `i` of `1 + sum z / (d^2 - x^2)`, which lies between `d[i]` and the next pole: the nearest
/// pole and the distance from it. `total` is the sum of `z`.
fn root(d: &[f64], z: &[f64], i: usize, total: f64) -> (f64, f64) {
    let k = d.len();
    if k == 1 {
        return (0.0, total.root());
    }
    let last = i + 1 == k;
    // The sums up to pole i and from there on.
    let at = |near: f64, away: f64| {
        let (mut low, mut high) = ([0.0; 2], [0.0; 2]);
        sums(&d[..i + 1], &z[..i + 1], near, away, &mut low);
        sums(&d[i + 1..], &z[i + 1..], near, away, &mut high);
        (low, high)
    };
    let (near, mut least, mut most, mut x);
    if last {
        near = d[i];
        (least, most) = (0.0, total / (near + (near * near + total).root()));
        x = most / 2.0;
    } else {
        let gap = d[i + 1] - d[i];
        let (low, high) = at(d[i], gap / 2.0);
        let f = 1.0 + low[0] + high[0];
        // Without the two poles around it the function is nearly constant.
        let pole = |j: usize| z[j] / ((d[j] - d[i] - gap / 2.0) * (d[j] + d[i] + gap / 2.0));
        let c = f - pole(i) - pole(i + 1);
        let wide = gap * (d[i + 1] + d[i]);
        let both = z[i] + z[i + 1];
        let (a, b);
        if f >= 0.0 {
            (near, least, most) = (d[i], 0.0, gap / 2.0);
            (a, b) = (c * wide + both, z[i] * wide);
        } else {
            (near, least, most) = (d[i + 1], -gap / 2.0, 0.0);
            (a, b) = (both - c * wide, -z[i + 1] * wide);
        }
        let turn = (a * a - 4.0 * b * c).abs().root();
        let square = if a > 0.0 {
            2.0 * b / (a + turn)
        } else {
            (a - turn) / (2.0 * c)
        };
        x = square / (near + (near * near + square).root());
    }
    let mut before = f64::INFINITY;
    for step in 0..200 {
        if !(x > least && x < most) {
            x = least + (most - least) / 2.0;
            if !(x > least && x < most) {
                break;
            }
        }
        let (low, high) = at(near, x);
        let f = 1.0 + low[0] + high[0];
        if f.abs() <= 2.0 * f64::EPSILON * (1.0 - low[0] + high[0]) {
            break;
        }
        if f < 0.0 {
            least = x;
        } else {
            most = x;
        }
        // The two poles around the root (or before the last one), with weights that agree with the
        // slopes, and a constant: the root of that is a quadratic equation in `x^2`.
        let (p, q) = if last { (i - 1, i) } else { (i, i + 1) };
        let from = |j: usize| (d[j] - near - x) * (d[j] + near + x);
        let (dp, dq) = (from(p), from(q));
        let (slope_p, slope_q) = if last {
            let own = z[q] / (dq * dq);
            (low[1] - own, own)
        } else {
            (low[1], high[1])
        };
        let c = f - dp * slope_p - dq * slope_q;
        let c = if last { c.abs() } else { c };
        let a = (dp + dq) * f - dp * dq * (slope_p + slope_q);
        let b = dp * dq * f;
        let turn = (a * a - 4.0 * b * c).abs().root();
        let mut more = match (last, a > 0.0) {
            (true, true) => (a + turn) / (2.0 * c),
            (true, false) => 2.0 * b / (a - turn),
            (false, true) => 2.0 * b / (a + turn),
            (false, false) => (a - turn) / (2.0 * c),
        };
        if !more.is_finite() || more * f >= 0.0 {
            more = -f / (slope_p + slope_q);
        }
        let value = near + x;
        let square = value * value + more;
        let next = if square > 0.0 {
            x + more / (value + square.root())
        } else {
            f64::NAN
        };
        let slow = f.abs() > before / 2.0 && step % 2 == 1;
        before = f.abs();
        if next == x {
            break;
        }
        x = if slow { f64::NAN } else { next };
    }
    if !(x > least || x < most) {
        x = least + (most - least) / 2.0;
    }
    (near, x)
}
