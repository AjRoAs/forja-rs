//! Linear algebra: factorizations, systems, determinants, and products and norms of vectors.
//!
//! Matrices are the last two axes, and the axes before them count matrices. The factorizations
//! run on the host (dense.rs) unless the device has something faster: cuSOLVER and cuBLAS, or the
//! kernels of small.rs for many small matrices.

use super::*;
use crate::rayon::prelude::*;
use crate::{Error, Result};
use std::borrow::Cow;

#[cfg(any(feature = "gpu", feature = "native"))]
#[path = "blocked.rs"]
mod blocked;
/// Without GPUs there is nobody to ask.
#[cfg(not(any(feature = "gpu", feature = "native")))]
mod blocked {
    use super::*;
    pub enum Lu {}
    pub fn cholesky(_: &Tensor) -> Option<Tensor> {
        None
    }
    pub fn qr(_: &Tensor) -> Option<(Tensor, Tensor)> {
        None
    }
    pub fn lu(_: &Tensor, _: Option<&Tensor>, _: bool) -> Option<Lu> {
        None
    }
    impl Lu {
        pub fn rows(&self) -> &[usize] {
            match *self {}
        }
        pub fn pivots(&self) -> &[f32] {
            match *self {}
        }
        pub fn factors(&self) -> Tensor {
            match *self {}
        }
        pub fn solution(&self) -> Tensor {
            match *self {}
        }
    }
}
#[path = "dense.rs"]
mod dense;
#[path = "small.rs"]
mod small;
#[path = "systems.rs"]
mod systems;
use dense::{Mat, Real, Triangle};

/// Calls a function generic in the element type with that of a tensor.
macro_rules! by_type {
    ($x:expr, $f:ident($($a:expr),*)) => {
        if $x.dtype() == DType::F64 { $f::<f64>($($a),*) } else { $f::<f32>($($a),*) }
    };
}

/// `f` of every matrix of `size` elements, on several threads if there is enough work.
fn each<T: Real, R: Send>(
    a: &mut [T],
    size: usize,
    f: impl Fn(&mut [T]) -> R + Send + Sync,
) -> Vec<R> {
    if size == 0 {
        return Vec::new();
    }
    if a.len() <= size {
        // One matrix may use all threads by itself.
        return a.chunks_mut(size).map(f).collect();
    }
    a.par_chunks_mut(size)
        .with_min_len(few(size))
        .map(f)
        .collect()
}
/// The same with a part of `other` for each one.
fn each_with<T: Real>(
    (a, size): (&mut [T], usize),
    (other, part): (&mut [T], usize),
    f: impl Fn(&mut [T], &mut [T]) + Send + Sync,
) {
    if a.len() == size && other.len() == part {
        f(a, other);
    } else if size > 0 && part > 0 {
        let pairs = a.par_chunks_mut(size).zip(other.par_chunks_mut(part));
        pairs.with_min_len(few(size)).for_each(|(a, b)| f(a, b));
    }
}
/// How many matrices of `size` elements are worth a thread.
fn few(size: usize) -> usize {
    (1 << 12) / size + 1
}

/// The rows that the pivots of a factorization `p a = l u` choose, for every matrix.
type Rows = Arc<Vec<usize>>;

type DeviceLu = (Tensor, Rows, Option<Tensor>);

/// An identity for every matrix of `x`, made on its device, where [`vendor_lu`] has a library.
fn identities(x: &Tensor) -> Option<Tensor> {
    if x.dtype() != DType::F32 || !x.device().id().starts_with("cuda") {
        return None;
    }
    let kernel = custom::Kernel {
        name: "linalg_eye".into(),
        c: Some(
            "KERNEL linalg_eye(GLOBAL float* o, GLOBAL const float* a, Params p) { ITEM; \
             const idx k = i % (PARAM(0) * PARAM(0)); \
             o[i] = k / PARAM(0) == k % PARAM(0) ? 1.0f : 0.0f; }"
                .into(),
        ),
        ..Default::default()
    };
    let n = x.shape()[x.rank() - 1] as u32;
    Tensor::launch(&kernel, &[&x.detach()], &[n], x.shape(), DType::F32)
}

/// Many determinants, or solutions for `b`, through cuBLAS. For CUDA only, and for the orders that the
/// kernel of small.rs does not take: up to 64 that one needs from half to nine tenths of the time.
fn vendor_many(x: &Tensor, b: Option<&Tensor>) -> Option<Tensor> {
    #[cfg(feature = "native")]
    {
        let (count, m, n) = x.matrices("cuBLAS");
        let real = |t: &Tensor| t.dtype() == DType::F32 && !t.is_empty();
        if count < 2 || m != n || !(65..128).contains(&n) || !real(x) || !b.is_none_or(real) {
            return None;
        }
        let dev = x.device();
        let native = dev.native()?;
        let a = dev.settled(x.buffer());
        let Some(b) = b else {
            let d = native.det_batched(&a, count, n)?;
            return Some(Tensor::leaf(dev, d, x.batch().to_vec(), false));
        };
        let cols = b.len() / n / count;
        let y = native.solve_batched(&a, count, n, (&dev.settled(b.buffer()), cols))?;
        Some(Tensor::leaf(dev, y, b.shape().to_vec(), false))
    }
    #[cfg(not(feature = "native"))]
    {
        let _ = (x, b);
        None
    }
}

/// `p`, and `l` and `u` in one matrix, of many through cuBLAS, for the same orders.
fn vendor_many_lu(x: &Tensor) -> Option<(Tensor, Tensor)> {
    #[cfg(feature = "native")]
    {
        let (count, m, n) = x.matrices("lu");
        if count < 2 || m != n || !(65..128).contains(&n) || x.dtype() != DType::F32 {
            return None;
        }
        let dev = x.device();
        let (p, both) = dev
            .native()?
            .lu_batched(&dev.settled(x.buffer()), count, n)?;
        let whole = |b| Tensor::leaf(dev, b, x.shape().to_vec(), false);
        Some((whole(p), whole(both)))
    }
    #[cfg(not(feature = "native"))]
    {
        let _ = x;
        None
    }
}

/// Through cuSOLVER and cuBLAS.
fn vendor_lu(x: &Tensor, b: Option<&Tensor>) -> Option<DeviceLu> {
    #[cfg(feature = "native")]
    {
        let (count, m, n) = x.matrices("lu");
        // One large matrix goes to cuSOLVER, many small ones to batched cuBLAS.
        let batched = count > 1 && (8..128).contains(&n);
        if !(count == 1 && n >= 128 || batched)
            || n != m
            || x.dtype() != DType::F32
            || b.is_some_and(|b| b.is_empty() || b.dtype() != DType::F32)
        {
            return None;
        }
        let dev = x.device();
        let native = dev.native()?;
        // cuSOLVER's getrf can move a NaN into `l` and leave `u` finite, so a NaN matrix would
        // get a finite determinant: such matrices go to the host, which keeps it.
        if !batched && dev.id().starts_with("cuda") && !x.sum().item().is_finite() {
            return None;
        }
        let rhs = b.map(|v| (dev.settled(v.buffer()), v.len() / n / count));
        let rhs = rhs.as_ref().map(|(r, c)| (r, *c));
        let a = dev.settled(x.buffer());
        let (lu, pivots, solution) = if batched {
            native.getrf_batched(&a, count, n, rhs)?
        } else {
            native.getrf(&a, n, rhs)?
        };
        let rows = pivots.chunks(n).flat_map(|p| dense::permutation(p, n));
        Some((
            x.with_buffer(lu),
            Arc::new(rows.collect()),
            b.zip(solution).map(|(r, s)| r.with_buffer(s)),
        ))
    }
    #[cfg(not(feature = "native"))]
    {
        let _ = (x, b);
        None
    }
}

/// `l` and `u` in one matrix, on the CPU or on the device of `x`.
fn packed_lu(x: &Tensor) -> (Tensor, Rows) {
    if let Some((lu, rows)) = small::lu(x) {
        return (lu, Arc::new(rows));
    }
    if let Some(f) = blocked::lu(x, None, false) {
        return (f.factors().reshape(x.shape()), f.rows().to_vec().into());
    }
    if let Some((lu, rows, _)) = vendor_lu(x, None) {
        return (lu, rows);
    }
    by_type!(x, factor_lu(x))
}

/// `l` and `u` in one matrix on the CPU, and the rows of `p a`.
fn factor_lu<T: Real>(x: &Tensor) -> (Tensor, Rows) {
    let (count, m, n) = x.matrices("lu");
    let mut a = T::read(x);
    let mut rows = each(&mut a, m * n, |a| {
        let mut pivots = vec![0; m.min(n)];
        dense::lu(Mat::new(a, m, n), &mut pivots);
        dense::permutation(&pivots, m)
    });
    // Empty matrices.
    rows.resize_with(count, || (0..m).collect());
    (T::tensor(a, x.shape()), rows.concat().into())
}

/// `p`, `l` and `u` of many matrices on the CPU, without the way back. The thread that factors a matrix
/// also writes its three parts, while it still has them in its cache.
fn many_lu(x: &Tensor) -> Option<[Tensor; 3]> {
    let (count, m, n) = x.matrices("lu");
    let k = m.min(n);
    if count < 2 || k == 0 || x.dtype() != DType::F32 || x.device() != &Device::cpu() {
        return None;
    }
    let from = f32::view(x);
    let [mut p, mut l, mut u] = [m * m, m * k, k * n].map(|size| f32::spare(count * size));
    let parts = p
        .par_chunks_mut(m * m)
        .zip(l.par_chunks_mut(m * k))
        .zip(u.par_chunks_mut(k * n));
    parts
        .zip(from.par_chunks(m * n))
        .with_min_len(few(m * n))
        .for_each_init(
            || (vec![0.0; m * n], vec![0; k]),
            |(a, pivots), (((p, l), u), from)| {
                a.copy_from_slice(from);
                dense::lu(Mat::new(a, m, n), pivots);
                p.fill(0.0);
                for (i, &row) in dense::permutation(pivots, m).iter().enumerate() {
                    p[row * m + i] = 1.0;
                }
                for (i, (l, a)) in l.chunks_mut(k).zip(a.chunks(n)).enumerate() {
                    let below = i.min(k);
                    l[..below].copy_from_slice(&a[..below]);
                    l[below..].fill(0.0);
                    if let Some(one) = l.get_mut(i) {
                        *one = 1.0;
                    }
                }
                for (i, (u, a)) in u.chunks_mut(n).zip(a.chunks(n)).enumerate() {
                    u[..i].fill(0.0);
                    u[i..].copy_from_slice(&a[i..]);
                }
            },
        );
    let shape = |rows: usize, cols: usize| [x.batch(), &[rows, cols]].concat();
    Some([
        f32::tensor(p, &shape(m, m)),
        f32::tensor(l, &shape(m, k)),
        f32::tensor(u, &shape(k, n)),
    ])
}

/// Copies the rows of every matrix of `x`: row `i` of the result is row `rows[i]`, or the other way
/// around to undo it.
fn move_rows<T: Real>(x: &Tensor, rows: &[usize], undo: bool) -> Tensor {
    let (_, m, n) = x.matrices("rows");
    let from = T::view(x);
    let mut to = T::spare(from.len());
    for (at, &row) in rows.iter().enumerate() {
        let (a, b) = (at * n, (at / m * m + row) * n);
        let (a, b) = if undo { (b, a) } else { (a, b) };
        to[a..a + n].copy_from_slice(&from[b..b + n]);
    }
    T::tensor(to, x.shape())
}

fn solve_triangles<T: Real>(a: &Tensor, b: &Tensor, how: Triangle) -> Tensor {
    let (_, n, _) = a.matrices("triangle");
    let (_, rows, cols) = b.matrices("right side");
    let (l, mut x) = (T::view(a), T::read(b));
    let size = rows * cols;
    let solve = |(i, x): (usize, &mut [T])| {
        let l = Mat::read_only(&l[i * n * n..][..n * n], n, n);
        dense::solve_triangle(l, Mat::new(x, rows, cols), how);
    };
    if size > 0 && x.len() == size {
        solve((0, &mut x));
    } else if size > 0 {
        let all = x.par_chunks_mut(size).with_min_len(few(n * n));
        all.enumerate().for_each(solve);
    }
    T::tensor(x, b.shape())
}

/// `a x = b`, or `a^T x = b`, from [`factor_lu`].
fn solve_factored(lu: &Tensor, rows: &[usize], b: &Tensor, transposed: bool) -> Tensor {
    let l = Triangle {
        unit: true,
        transposed,
        ..Default::default()
    };
    let u = Triangle {
        upper: true,
        transposed,
        ..Default::default()
    };
    if transposed {
        let y = lu.solve_triangle(b, u);
        let z = lu.solve_triangle(&y, l);
        return by_type!(z, move_rows(&z, rows, true));
    }
    let pb = by_type!(b, move_rows(b, rows, false));
    lu.solve_triangle(&lu.solve_triangle(&pb, l), u)
}

/// The product of some pivots and a sign.
fn multiplied<T: Real>(pivots: impl Iterator<Item = f64>, sign: f64) -> T {
    // Mantissa and exponent apart: partial products may leave the range of `f64`.
    let (mut mantissa, mut exponent) = (sign, 0i64);
    for v in pivots {
        let (m, e) = libm::frexp(mantissa * v);
        (mantissa, exponent) = (m, exponent + e as i64);
    }
    T::from_wide(libm::scalbn(mantissa, exponent.clamp(-5000, 5000) as i32))
}

/// The sign of a permutation: every cycle of even length changes it.
fn parity(rows: &[usize]) -> f64 {
    let (mut sign, mut seen) = (1.0, vec![false; rows.len()]);
    for start in 0..rows.len() {
        let (mut at, mut len) = (start, 0);
        while !std::mem::replace(&mut seen[at], true) {
            at = rows[at];
            len += 1;
        }
        if len > 0 && len % 2 == 0 {
            sign = -sign;
        }
    }
    sign
}

/// The determinants where no gradient needs the factors: a thread ends each matrix while it is in
/// its cache.
fn det_only<T: Real>(x: &Tensor) -> Tensor {
    let (_, n, _) = x.matrices("det");
    let mut a = T::read(x);
    let d = each(&mut a, n * n, |a| {
        let mut pivots = vec![0; n];
        dense::lu(Mat::new(a, n, n), &mut pivots);
        let swaps = pivots.iter().enumerate().filter(|(i, p)| i != *p).count();
        let sign = if swaps % 2 == 0 { 1.0 } else { -1.0 };
        multiplied((0..n).map(|k| a[k * (n + 1)].wide()), sign)
    });
    T::tensor(d, x.batch())
}

/// `x` with `a x = b` in the same way. The error is the first matrix with a pivot of 0.
fn solve_only<T: Real>(a: &Tensor, b: &Tensor) -> std::result::Result<Tensor, usize> {
    let (_, n, cols) = b.matrices("right side");
    let (mut lu, mut x) = (T::read(a), T::read(b));
    each_with((&mut lu, n * n), (&mut x, n * cols), |a, x| {
        let (a, x) = (Mat::new(a, n, n), Mat::new(x, n, cols));
        let mut pivots = vec![0; n];
        dense::lu(a, &mut pivots);
        if (0..n).any(|k| a.at(k, k) == T::ZERO) {
            return;
        }
        for (i, &p) in pivots.iter().enumerate() {
            x.swap_rows(i, p);
        }
        for (upper, unit) in [(false, true), (true, false)] {
            let how = Triangle {
                upper,
                unit,
                ..Default::default()
            };
            dense::solve_triangle(a, x, how);
        }
    });
    let zero = |a: &[T]| (0..n).any(|k| a[k * (n + 1)] == T::ZERO);
    match lu.chunks(n * n).position(zero) {
        Some(i) => Err(i),
        None => Ok(T::tensor(x, b.shape())),
    }
}

/// The determinant of every matrix, and whether it has an inverse to speak of.
fn determinants<T: Real>(lu: &Tensor, rows: &[usize]) -> (Vec<T>, Vec<bool>) {
    let (count, n, _) = lu.matrices("det");
    let a = T::read(&lu.diagonal());
    let mut regular = Vec::with_capacity(count);
    let one = |i: usize| {
        let pivots = || (0..n).map(|k| a[i * n + k].wide());
        let (least, most) = pivots().fold((f64::INFINITY, 0.0f64), |(lo, hi), v| {
            (lo.min(v.abs()), hi.max(v.abs()))
        });
        regular.push(least > most * T::EPSILON * n as f64);
        multiplied(pivots(), parity(&rows[i * n..(i + 1) * n]))
    };
    ((0..count).map(one).collect(), regular)
}

/// The first matrix with a pivot of 0.
fn singular(lu: &Tensor) -> Option<usize> {
    let n = lu.shape()[lu.rank() - 1];
    let pivots = lu.diagonal().to_vec_f64();
    pivots.iter().position(|p| *p == 0.0).map(|i| i / n)
}

fn factor_cholesky<T: Real>(x: &Tensor) -> Result<Tensor> {
    let (_, n, _) = x.matrices("cholesky");
    let mut a = T::read(x);
    let results = each(&mut a, n * n, |a| {
        dense::cholesky(Mat::new(a, n, n))?;
        for (r, row) in a.chunks_exact_mut(n).enumerate() {
            row[r + 1..].fill(T::ZERO);
        }
        Ok(())
    });
    for (i, result) in results.into_iter().enumerate() {
        result.map_err(|row: usize| {
            Error::Numeric(format!(
                "cholesky: matrix {i} of {:?} is not positive definite, as its first {} rows show",
                x.shape(),
                row + 1
            ))
        })?;
    }
    Ok(T::tensor(a, x.shape()))
}

/// One shared-memory tile per matrix. Only the diagonal comes back to check the pivots.
/// Re-run rejected batches on the host for the exact error (and borderline roundoff).
fn batch_cholesky(x: &Tensor) -> Option<Tensor> {
    let (count, ..) = x.matrices("cholesky");
    #[cfg(feature = "native")]
    let (_, n, _) = x.matrices("cholesky");
    if count > 1
        && let Some(l) = small::cholesky(x)
    {
        return Some(l);
    }
    if count == 1
        && let Some(l) = blocked::cholesky(x)
    {
        return Some(l);
    }
    #[cfg(feature = "native")]
    if x.dtype() == DType::F32 && (count == 1 && n >= 128 || count > 1 && n >= 8) {
        let dev = x.device();
        if let Some(native) = dev.native() {
            let a = dev.settled(&x.0.buf);
            let buf = if count == 1 {
                native.potrf(&a, n)
            } else {
                native.potrf_batched(&a, count, n)
            };
            if let Some(buf) = buf {
                let l = Tensor::leaf(dev, buf, x.shape().to_vec(), false);
                // cuSOLVER can accept a non-finite pivot. Match the host contract.
                let good = l
                    .diagonal()
                    .to_vec()
                    .iter()
                    .all(|&d| d > 0.0 && d.is_finite());
                return good.then_some(l);
            }
        }
    }
    None
}

/// `q` and `r` of every matrix, one after the other in a flat row per matrix.
fn factor_qr<T: Real>(x: &Tensor, width: usize) -> Tensor {
    let (count, m, n) = x.matrices("qr");
    let mut a = T::read(x);
    let each_len = m * width + width * n;
    let mut out = vec![T::ZERO; count * each_len];
    if n == 0 {
        // Without columns, `q` is all there is.
        (0..count * width)
            .for_each(|i| out[i / width * each_len + i % width * (width + 1)] = T::ONE);
    }
    each_with((&mut a, m * n), (&mut out, each_len), |a, out| {
        let (q, r) = dense::q_and_r(a.to_vec(), m, n, width);
        out[..m * width].copy_from_slice(&q);
        out[m * width..].copy_from_slice(&r);
    });
    T::tensor(out, &[x.batch(), &[each_len]].concat())
}

/// `u`, `s` and `v^T` of every matrix, in the same way.
fn factor_svd<T: Real>(x: &Tensor) -> Tensor {
    let (count, m, n) = x.matrices("svd");
    let k = m.min(n);
    let mut a = T::read(x);
    let each_len = k * (m + 1 + n);
    let mut out = T::spare(count * each_len);
    each_with((&mut a, m * n), (&mut out, each_len), |a, out| {
        let [u, s, vt] = dense::svd(a.to_vec(), m, n);
        let (to_u, rest) = out.split_at_mut(m * k);
        let (to_s, to_vt) = rest.split_at_mut(k);
        to_u.copy_from_slice(&u);
        to_s.copy_from_slice(&s);
        to_vt.copy_from_slice(&vt);
    });
    T::tensor(out, &[x.batch(), &[each_len]].concat())
}

/// `q` and `r` of one large square matrix through cuSOLVER, as [`factor_qr`].
fn vendor_qr(x: &Tensor) -> Option<Tensor> {
    #[cfg(feature = "native")]
    {
        let (count, m, n) = x.matrices("orthogonal");
        if count != 1 || n != m || !(128..=16384).contains(&n) || x.dtype() != DType::F32 {
            return None;
        }
        let dev = x.device();
        let native = dev.native()?;
        let a = dev.settled(x.buffer());
        let packed = native.qr_square(&a, n)?;
        let len = 2 * n * n;
        Some(Tensor::leaf(
            dev,
            packed,
            [x.batch(), &[len]].concat(),
            false,
        ))
    }
    #[cfg(not(feature = "native"))]
    {
        let _ = x;
        None
    }
}

/// `a x b` in one pass for two `F32` tensors of the same shape that record no gradient: each item
/// reads its two partners, `inner` apart. GPU compilers may fuse a product into the subtraction.
fn cross_kernel(a: &Tensor, b: &Tensor, axis: isize) -> Option<Tensor> {
    if a.shape() != b.shape()
        || a.dtype() != DType::F32
        || b.dtype() != DType::F32
        || a.0.requires_grad
        || b.0.requires_grad
        || a.is_empty()
    {
        return None;
    }
    let inner: usize = a.shape()[a.axis(axis) + 1..].iter().product();
    if a.device() == &Device::cpu() && b.device() == a.device() {
        let y = crate::backend::cpu::cross::whole(a.buffer(), b.buffer(), inner, a.len());
        return Some(Tensor::leaf(a.device(), y, a.shape().to_vec(), false));
    }
    let kernel = custom::Kernel {
        name: "linalg_cross".into(),
        cpu: Some(Arc::new(|x: &[&[u32]], p: &[u32], o: &mut [u32]| {
            crate::backend::cpu::cross::cross(x[0], x[1], p[0] as usize, o)
        })),
        wgsl: Some(custom::Wgsl {
            output: "f32".into(),
            inputs: vec!["f32".into(), "f32".into()],
            body: "let n = param(0u); let c = i / n % 3u; let base = i - c * n; \
                   let j = base + (c + 1u) % 3u * n; let k = base + (c + 2u) % 3u * n; \
                   let p = a[j] * b[k]; let q = a[k] * b[j]; o[i] = p - q;"
                .into(),
            functions: String::new(),
        }),
        c: Some(
            "KERNEL linalg_cross(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, \
             Params p) { ITEM; const idx n = PARAM(0), c = i / n % 3, base = i - c * n; \
             const idx j = base + (c + 1) % 3 * n, k = base + (c + 2) % 3 * n; \
             o[i] = a[j] * b[k] - a[k] * b[j]; }"
                .into(),
        ),
        ..Default::default()
    };
    Tensor::launch(&kernel, &[a, b], &[inner as u32], a.shape(), DType::F32)
}

/// The lower triangle below a diagonal of ones, or the upper one with its diagonal. The gradient
/// is that of the elements that are kept.
fn triangle(x: &Tensor, lower: bool) -> Tensor {
    let (_, m, n) = x.matrices("triangle");
    let slow = || {
        if lower {
            let one = Tensor::eye(m.max(n), x.device());
            let one = one.narrow(0, 0, m).narrow(1, 0, n).to_dtype(x.dtype());
            &x.tril(-1) + &one
        } else {
            x.triu(0)
        }
    };
    if x.dtype() != DType::F32 || x.is_empty() {
        return slow();
    }
    let kernel = custom::Kernel {
        name: "linalg_triangle".into(),
        cpu: Some(Arc::new(|x: &[&[u32]], p: &[u32], o: &mut [u32]| {
            let (m, n, lower) = (p[0] as usize, p[1] as usize, p[2] != 0);
            let rows = o.par_chunks_mut(n).zip(x[0].par_chunks(n));
            rows.with_min_len(few(n)).enumerate().for_each(|(i, (o, x))| {
                let at = (i % m).min(n);
                if lower {
                    o[..at].copy_from_slice(&x[..at]);
                    o[at..].fill(0);
                    if let Some(o) = o.get_mut(at) {
                        *o = 1f32.to_bits();
                    }
                } else {
                    o[..at].fill(0);
                    o[at..].copy_from_slice(&x[at..]);
                }
            });
        })),
        wgsl: Some(custom::Wgsl {
            output: "u32".into(),
            inputs: vec!["u32".into()],
            body: "let c = i % param(1u); let r = i / param(1u) % param(0u); \
                   if (param(2u) != 0u) { o[i] = select(select(0u, 0x3f800000u, c == r), a[i], c < r); } \
                   else { o[i] = select(0u, a[i], c >= r); }"
                .into(),
            functions: String::new(),
        }),
        c: Some(
            "KERNEL linalg_triangle(GLOBAL idx* o, GLOBAL const idx* a, Params p) { ITEM; \
             const idx c = i % PARAM(1), r = i / PARAM(1) % PARAM(0); \
             if (PARAM(2)) o[i] = c < r ? a[i] : c == r ? 0x3f800000u : 0u; \
             else o[i] = c >= r ? a[i] : 0u; }"
                .into(),
        ),
        ..Default::default()
    };
    let params = [m as u32, n as u32, lower as u32];
    match Tensor::launch(&kernel, &[x], &params, x.shape(), DType::F32) {
        Some(y) => x.twice(&y, &[x], move |_, _, g| {
            vec![Some(if lower { g.tril(-1) } else { g.triu(0) })]
        }),
        None => slow(),
    }
}

/// The transpose of the last two axes.
fn t(x: &Tensor) -> Tensor {
    x.transpose(-1, -2)
}

/// The rows of `x` back where [`Rows`] took them from, recorded.
fn rows_back(x: &Tensor, rows: &[usize]) -> Tensor {
    let (_, m, n) = x.matrices("rows");
    let mut from = vec![0u32; rows.len()];
    for (at, &row) in rows.iter().enumerate() {
        from[at / m * m + row] = at as u32;
    }
    x.reshape(&[rows.len(), n]).select(&from).reshape(x.shape())
}

/// `det(a) a^-T` without dividing: for singular matrices, each cofactor from the determinant of what is
/// left without its row and column.
fn cofactors(x: &Tensor) -> Result<Tensor> {
    /// The minors take `n^4` elements.
    const LARGEST: usize = 64;
    let n = x.order("det");
    if n > LARGEST {
        return Err(unsupported(&format!("det of singular matrices of more than {LARGEST} rows, not {n}")));
    }
    if n == 1 {
        return Ok(Tensor::ones(x.shape(), x.device()).to_dtype(x.dtype()));
    }
    let others = |i: usize| (0..n).filter(move |&k| k != i);
    let minor = |at: usize| others(at / n).flat_map(move |r| others(at % n).map(move |c| (r * n + c) as u32));
    let from: Vec<u32> = (0..n * n).flat_map(minor).collect();
    let count = numel(x.batch());
    let minors = x.reshape(&[count, n * n]).index_select(1, &from).reshape(&[count, n * n, n - 1, n - 1]);
    let signs = (0..n * n).map(|at| if (at / n + at % n).is_multiple_of(2) { 1.0 } else { -1.0 }).collect();
    let signs = Tensor::from_vec(signs, &[n, n], x.device()).to_dtype(x.dtype());
    Ok(&minors.det().reshape(x.shape()) * &signs)
}

/// `gaps` with ones on the diagonal, where they are 0, for those between the values of a matrix. An error if another one is 0:
/// there the derivative of the vectors does not exist, nor the second one of the values.
fn apart(gaps: &Tensor, what: &str) -> Result<Tensor> {
    let n = gaps.order(what);
    let same = gaps.to_vec_f64().iter().enumerate().any(|(i, &v)| v == 0.0 && i % (n * n) / n != i % n);
    if same {
        return Err(unsupported(&format!("{what} with two equal values")));
    }
    Ok(gaps + &Tensor::eye(n, gaps.device()).to_dtype(gaps.dtype()))
}

/// Values of tensors for the host, which this file calls through [`Real`].
impl Tensor {
    /// A copy, in memory that may have been used before.
    fn copy_f32(&self) -> Vec<f32> {
        if self.dtype() != DType::F32 || self.device() != &Device::cpu() {
            return self.to_vec();
        }
        let from = &crate::backend::cpu::data(&self.0.buf)[..self.len()];
        let mut to = crate::backend::cpu::scratch(self.len());
        let chunks = to.par_chunks_mut(1 << 16).zip(from.par_chunks(1 << 16));
        chunks.for_each(|(to, from)| to.copy_from_slice(from));
        to
    }
    fn view_f32(&self) -> Cow<'_, [f32]> {
        if self.dtype() == DType::F32 && self.device() == &Device::cpu() {
            Cow::Borrowed(&crate::backend::cpu::data(&self.0.buf)[..self.len()])
        } else {
            Cow::Owned(self.to_vec())
        }
    }
    fn view_f64(&self) -> Cow<'_, [f64]> {
        Cow::Owned(self.to_vec_f64())
    }
    /// A tensor on the CPU whose memory is used again after it.
    fn host_f32(v: Vec<f32>, shape: &[usize]) -> Tensor {
        assert_eq!(v.len(), numel(shape));
        let buf = crate::backend::cpu::buf(v);
        Tensor::leaf(&Device::cpu(), buf, shape.to_vec(), false)
    }
    fn host_f64(v: Vec<f64>, shape: &[usize]) -> Tensor {
        Tensor::from_f64(v, shape, &Device::cpu())
    }
    /// Values to write over.
    fn spare_f32(len: usize) -> Vec<f32> {
        crate::backend::cpu::scratch(len)
    }
    fn spare_f64(len: usize) -> Vec<f64> {
        vec![0.0; len]
    }
}

impl Tensor {
    /// `(matrices, rows, columns)`.
    fn matrices(&self, what: &str) -> (usize, usize, usize) {
        let &[.., m, n] = self.shape() else {
            panic!("{what} needs matrices, got {:?}", self.shape())
        };
        (numel(self.batch()), m, n)
    }
    /// The axes that count matrices.
    fn batch(&self) -> &[usize] {
        &self.shape()[..self.rank() - 2]
    }
    fn order(&self, what: &str) -> usize {
        let (_, m, n) = self.matrices(what);
        assert!(
            m == n,
            "{what} needs square matrices, got {:?}",
            self.shape()
        );
        n
    }
    /// `f` of this tensor on the CPU, recorded there and here with one gradient function that also
    /// runs on the CPU: it gets the results and their gradient.
    fn on_cpu(
        &self,
        y: Tensor,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Tensor {
        let y = y.to_device(self.device());
        let grad = Arc::new(grad);
        let linked = grad.clone();
        let rule = Linked(
            move |x: &[Tensor], y: &Tensor, g: &Tensor| {
                let here = Tensor::read_all(&[y, g]);
                let dx = grad(&x[0], &here[0], &here[1]).unwrap_or_else(|e| panic!("{e}"));
                vec![Some(dx.to_device(x[0].device()))]
            },
            move |x: &[Tensor], y: &Tensor, g: &Tensor| {
                // Copies with history instead: the result and its gradient are functions too.
                let [y, g] = [y, g].map(|t| t.to_device(&Device::cpu()));
                Ok(vec![Some(linked(&x[0], &y, &g)?.to_device(x[0].device()))])
            },
        );
        Tensor::op_on(self.device(), y.0.buf.clone(), y.0.shape.clone(), self.dtype(), &[self], rule)
    }
    /// The `rows x cols` matrices that start at `at` of the last axis.
    fn matrix_at(&self, at: usize, rows: usize, cols: usize) -> Tensor {
        let batch = &self.shape()[..self.rank() - 1];
        self.narrow(-1, at, rows * cols)
            .reshape(&[batch, &[rows, cols]].concat())
    }
    fn solve_triangle(&self, b: &Tensor, how: Triangle) -> Tensor {
        if !NO_GRAD.get() && (self.is_tracked() || b.is_tracked()) {
            if how.right {
                // `x a = b` is `a^T x^T = b^T`.
                return t(&self.solve_triangle(&t(b), Triangle { right: false, transposed: !how.transposed, ..how }));
            }
            return if how.transposed {
                t(self).solve_triangular(b, !how.upper, how.unit)
            } else {
                self.solve_triangular(b, how.upper, how.unit)
            };
        }
        by_type!(self, solve_triangles(self, b, how))
    }

    // ---- factorizations ----

    /// `(p, l, u)` with `self = p l u`: `p` a permutation, `l` `[.., m, k]` with ones on its
    /// diagonal and nothing above it, and `u` `[.., k, n]` with nothing below it, where `k` is the
    /// smaller of `m` and `n`. As `torch.linalg.lu`.
    pub fn lu(&self) -> (Tensor, Tensor, Tensor) {
        let x = self.to_float();
        let (_, m, n) = x.matrices("lu");
        let k = m.min(n);
        let ty = self.float_result();
        if !x.0.requires_grad
            && let Some(parts) = small::split_lu(&x).or_else(|| many_lu(&x))
        {
            let [p, l, u] = parts.map(|part| part.to_dtype(ty));
            return (p, l, u);
        }
        if !x.0.requires_grad
            && let Some((p, both)) = vendor_many_lu(&x)
        {
            let (l, u) = (triangle(&both, true), triangle(&both, false));
            return (p.to_dtype(ty), l.to_dtype(ty), u.to_dtype(ty));
        }
        let (both, rows) = packed_lu(&x);

        // Where the 1 of every row of `p` is: `rows` holds m entries for each matrix.
        let mut inverse = vec![0i32; rows.len()];
        for (at, &row) in rows.iter().enumerate() {
            inverse[at / m * m + row] = (at % m) as i32;
        }
        let p = if both.device() != &Device::cpu() {
            // Upload only that, not a dense m by m matrix.
            Tensor::from_i32(inverse, &[x.batch(), &[m]].concat(), self.device()).one_hot(m)
        } else {
            let mut p = Tensor::spare_f32(rows.len() * m);
            if m > 0 {
                let lines = p.par_chunks_mut(m).with_min_len(few(m));
                lines.enumerate().for_each(|(i, line)| {
                    line.fill(0.0);
                    line[inverse[i] as usize] = 1.0;
                });
            }
            Tensor::host_f32(p, &[x.batch(), &[m, m]].concat()).to_device(self.device())
        };

        let packed = x.on_cpu(both, move |_, lu, g| {
            // With `m = n`: p l^-T (low(l^T gl) + up(gu u^T)) u^-T. The rest of a tall or wide
            // matrix is a function of its square part, whose gradient it adds to.
            let (l1, u1) = (lu.narrow(-2, 0, k), lu.narrow(-1, 0, k));
            let square = l1.narrow(-1, 0, k);
            let unit = &square.tril(-1) + &Tensor::eye(k, lu.device()).to_dtype(lu.dtype());
            let g1 = g.narrow(-2, 0, k).narrow(-1, 0, k);
            let mut low = t(&unit).matmul(&g1.tril(-1));
            let mut up = g1.triu(0).matmul(&t(&square.triu(0)));
            let (tall, wide) = (
                g.narrow(-2, k, m - k).narrow(-1, 0, k),
                g.narrow(-1, k, n - k).narrow(-2, 0, k),
            );
            if m > k {
                up = &up - &t(&u1.narrow(-2, k, m - k)).matmul(&tall);
            }
            if n > k {
                low = &low - &wide.matmul(&t(&l1.narrow(-1, k, n - k)));
            }
            let left = Triangle {
                unit: true,
                transposed: true,
                ..Default::default()
            };
            let right = Triangle {
                upper: true,
                transposed: true,
                right: true,
                ..Default::default()
            };
            let middle = &low.tril(-1) + &up.triu(0);
            let mut out = square.solve_triangle(&square.solve_triangle(&middle, left), right);
            if m > k {
                out = Tensor::cat(&[&out, &square.solve_triangle(&tall, right)], -2);
            }
            if n > k {
                out = Tensor::cat(&[&out, &square.solve_triangle(&wide, left)], -1);
            }
            Ok(if NO_GRAD.get() { by_type!(out, move_rows(&out, &rows, true)) } else { rows_back(&out, &rows) })
        });
        let l = triangle(&packed.narrow(-1, 0, k), true);
        let u = triangle(&packed.narrow(-2, 0, k), false);
        (p.to_dtype(ty), l.to_dtype(ty), u.to_dtype(ty))
    }

    /// The triangle `l` of a symmetric positive definite matrix `l l^T`, or with `upper` the `u` of
    /// `u^T u`. Only that triangle of `self` is read; the gradient is symmetric, as in
    /// `torch.linalg.cholesky`. An [`Error::Numeric`] if a matrix is not positive definite.
    pub fn cholesky(&self, upper: bool) -> Result<Tensor> {
        if upper {
            return Ok(t(&t(self).cholesky(false)?));
        }
        self.order("cholesky");
        let x = self.to_float();
        let l = if let Some(l) = batch_cholesky(&x) {
            l
        } else {
            by_type!(x, factor_cholesky(&x))?
        };
        let y = x.on_cpu(l, |_, l, g| {
            // l^-T low(l^T g) l^-1, half of the diagonal, made symmetric.
            let p = t(l).matmul(&g.tril(0));
            let p = (&p.tril(0) + &p.tril(-1)) * 0.5;
            let left = Triangle {
                transposed: true,
                ..Default::default()
            };
            let right = Triangle {
                right: true,
                ..Default::default()
            };
            let s = l.solve_triangle(&l.solve_triangle(&p, left), right);
            Ok((&s + &t(&s)) * 0.5)
        });
        Ok(y.to_dtype(self.float_result()))
    }

    /// `(q, r)` with `self = q r`: orthonormal columns and nothing below the diagonal. `reduced`
    /// gives `[.., m, k]` and `[.., k, n]`, where `k` is the smaller of `m` and `n`, else `q` is
    /// square. The signs are those of LAPACK, and so of `torch.linalg.qr`. With more rows than
    /// columns, the square `q` is not a differentiable function: asking for its gradient panics.
    pub fn qr(&self, reduced: bool) -> (Tensor, Tensor) {
        let x = self.to_float();
        let (_, m, n) = x.matrices("qr");
        let width = if reduced { m.min(n) } else { m };
        let ty = self.float_result();
        let ours = blocked::qr(&x);
        if let Some((q, r)) = &ours
            && (NO_GRAD.get() || !x.is_tracked())
        {
            return (q.to_dtype(ty), r.to_dtype(ty));
        }
        let joined = |(q, r): (Tensor, Tensor)| {
            let flat = [q, r].map(|x| x.reshape(&[x.batch(), &[m * n]].concat()));
            Tensor::cat(&[&flat[0], &flat[1]], -1)
        };
        let both = (ours.map(joined))
            .or_else(|| vendor_qr(&x))
            .unwrap_or_else(|| by_type!(x, factor_qr(&x, width)));
        let both = x.on_cpu(both, move |from, y, g| {
            assert!(width <= n, "no gradient for the full QR factorization of a tall matrix, {m} x {n}: use the reduced one");
            let q = y.matrix_at(0, m, width);
            let r = y.matrix_at(m * width, width, n).narrow(-1, 0, n.min(width));
            let gr = g.matrix_at(m * width, width, n).triu(0);
            let mut gq = g.matrix_at(0, m, width);
            // Columns past the square are q^T times those of the matrix.
            let rest = (n > m).then(|| gr.narrow(-1, m, n - m));
            if let Some(gr) = &rest {
                gq = &gq + &from.narrow(-1, m, n - m).to_device(&Device::cpu()).matmul(&t(gr));
            }
            // (gq + q sym(gr r^T - q^T gq)) r^-T, with sym copying the upper triangle down.
            let e = &gr.narrow(-1, 0, r.shape()[r.rank() - 1]).matmul(&t(&r)) - &t(&q).matmul(&gq);
            let e = &e.triu(0) + &t(&e.triu(1));
            let how = Triangle { upper: true, transposed: true, right: true, ..Default::default() };
            let out = r.solve_triangle(&(&gq + &q.matmul(&e)), how);
            Ok(match rest {
                Some(gr) => Tensor::cat(&[&out, &q.matmul(&gr)], -1),
                None => out,
            })
        });
        let q = both.matrix_at(0, m, width);
        (
            q.to_dtype(ty),
            both.matrix_at(m * width, width, n).to_dtype(ty),
        )
    }

    /// Singular values: `(u, s, vt)` with `self = u diag(s) vt`, `u` `[.., m, k]`, `s` `[.., k]` in
    /// decreasing order and `vt` `[.., k, n]`, where `k` is the smaller of `m` and `n`. As
    /// `torch.linalg.svd(full_matrices=False)`, up to the sign of each pair of singular vectors.
    ///
    /// Computed in the type of the tensor, small matrices in `F64` (but for batches on GPUs). The
    /// gradient of `u` and `vt` is not finite where two singular values are equal, that of `s`
    /// always is.
    pub fn svd(&self) -> (Tensor, Tensor, Tensor) {
        let x = self.to_float();
        let (_, m, n) = x.matrices("svd");
        let k = m.min(n);
        let small = || Some(small::svd(&x)?.reshape(&[x.batch(), &[k * (m + 1 + n)]].concat()));
        let all = small().unwrap_or_else(|| by_type!(x, factor_svd(&x)));
        let all = x.on_cpu(all, move |_, y, g| {
            let part = |y: &Tensor| {
                (
                    y.matrix_at(0, m, k),
                    y.matrix_at(m * k, 1, k),
                    y.matrix_at((m + 1) * k, k, n),
                )
            };
            let ((u, s, vt), (gu, gs, gvt)) = (part(y), part(g));
            // u ((skew(u^T gu) / e) s + s (skew(vt gvt^T) / e) + diag(gs)) vt, and what is outside
            // of the spaces of `u` and `v`. e = s_j^2 - s_i^2.
            let e = &s.square() - &t(&s.square());
            let recording = !NO_GRAD.get();
            let e = if recording { apart(&e, "svd")? } else { e };
            if recording && m != n && s.to_vec_f64().contains(&0.0) {
                return Err(unsupported("svd of a matrix without full rank that is not square"));
            }
            let over = |a: Tensor, b: &Tensor| {
                if recording {
                    return &a / b;
                }
                // 0 / 0 is what somebody who only uses `s` gets with equal values.
                (&a / b).keep(&a.ne(0.0))
            };
            let skew = |a: Tensor| over(&a - &t(&a), &e);
            let (ut, v) = (t(&u), t(&vt));
            let mut middle = &skew(ut.matmul(&gu)) * &s;
            middle = &middle + &(&t(&s) * &skew(vt.matmul(&t(&gvt))));
            let eye = Tensor::eye(k, y.device()).to_dtype(y.dtype());
            middle = &middle + &(&eye * &gs);
            let mut out = u.matmul(&middle).matmul(&vt);
            if m > k {
                let rest = &gu - &u.matmul(&ut.matmul(&gu));
                out = &out + &over(rest, &s).matmul(&vt);
            }
            if n > k {
                let rest = &gvt - &gvt.matmul(&v).matmul(&vt);
                out = &out + &u.matmul(&over(rest, &t(&s)));
            }
            Ok(out)
        });
        let ty = self.float_result();
        let s = all.narrow(-1, m * k, k);
        (
            all.matrix_at(0, m, k).to_dtype(ty),
            s.to_dtype(ty),
            all.matrix_at((m + 1) * k, k, n).to_dtype(ty),
        )
    }

    /// `x` with `self x = b` for square matrices. `b` holds vectors `[.., n]` if it has one axis, or
    /// one less than `self` and the shape of its rows; else matrices `[.., n, k]`. The axes before
    /// broadcast. As `torch.linalg.solve`. An [`Error::Numeric`] if a matrix is singular.
    ///
    /// `a.solve(&Tensor::eye(n, device))` is the inverse, but solving is faster and more precise
    /// than multiplying by it.
    pub fn solve(&self, b: &Tensor) -> Result<Tensor> {
        self.same_device(b);
        let n = self.order("solve");
        let vectors = b.rank() == 1 || b.shape() == &self.shape()[..self.rank() - 1];
        if vectors {
            let x = self.solve(&b.unsqueeze(-1))?;
            return Ok(x.squeeze(&[-1]));
        }
        assert!(
            b.rank() >= 2 && b.shape()[b.rank() - 2] == n,
            "solve of {:?} for {:?}",
            self.shape(),
            b.shape()
        );
        let lane = self.float_lane_with(b);
        let dtype = self.promote(b);
        let dtype = if dtype.is_float() { dtype } else { DType::F32 };
        let batch = broadcast_shape(self.batch(), b.batch());
        let whole = |x: &Tensor| {
            x.to_dtype(lane)
                .expand(&[&batch, &x.shape()[x.rank() - 2..]].concat())
        };
        let (a, b) = (whole(self), whole(b));
        let tracked = a.0.requires_grad || b.0.requires_grad;
        let direct = vendor_many(&a, Some(&b)).or_else(|| small::solve(&a, &b));
        if let (false, Some(x)) = (tracked, &direct) {
            return Ok(x.to_dtype(dtype));
        }
        let error = |i| Error::Numeric(format!("solve: matrix {i} of {batch:?} is singular"));
        let (lu, rows, x) = if let Some(x) = direct {
            let (lu, rows) = packed_lu(&a);
            (lu, rows, x)
        } else if let Some(f) = blocked::lu(&a, Some(&b), false) {
            let x = f.solution().reshape(b.shape());
            if !tracked {
                return Ok(x.to_dtype(dtype));
            }
            (f.factors().reshape(a.shape()), f.rows().to_vec().into(), x)
        } else if let Some((lu, rows, Some(x))) = vendor_lu(&a, Some(&b)) {
            (lu, rows, x)
        } else if !tracked && !b.is_empty() {
            let x = by_type!(a, solve_only(&a, &b)).map_err(error)?;
            return Ok(x.to_device(self.device()).to_dtype(dtype));
        } else {
            let (lu, rows) = by_type!(a, factor_lu(&a));
            if let Some(i) = singular(&lu) {
                return Err(error(i));
            }
            let b = b.detach().to_device(&Device::cpu());
            let x = solve_factored(&lu, &rows, &b, false).to_device(self.device());
            (lu, rows, x)
        };
        let once = move |inputs: &[Tensor], x: &Tensor, g: &Tensor| {
            let lu = lu.to_device(&Device::cpu());
            // b's is a^-T g, and a's is minus that times x^T.
            let gb = solve_factored(&lu, &rows, &g.to_device(&Device::cpu()), true)
                .to_device(g.device());
            let ga = inputs[0].0.requires_grad.then(|| gb.matmul(&t(x)).neg());
            vec![ga, Some(gb)]
        };
        let linked = |inputs: &[Tensor], x: &Tensor, g: &Tensor| {
            let gb = t(&inputs[0]).solve(g)?;
            let ga = inputs[0].is_tracked().then(|| gb.matmul(&t(x)).neg());
            Ok(vec![ga, Some(gb)])
        };
        let (buf, shape) = (x.0.buf.clone(), x.0.shape.clone());
        let x = Tensor::op_on(a.device(), buf, shape, a.dtype(), &[&a, &b], Linked(once, linked));
        Ok(x.to_dtype(dtype))
    }

    /// Inverts each square matrix, returning a numeric error for a singular batch member.
    /// Prefer [`Tensor::solve`] when applying the inverse to a right-hand side.
    pub fn inverse(&self) -> Result<Tensor> {
        let n = self.order("inverse");
        let ty = self.float_result();
        let x = self.to_float();
        let eye = || {
            Tensor::eye(n, &Device::cpu())
                .to_dtype(x.dtype())
                .expand(x.shape())
        };
        let y = if let Some(y) = small::inverse(&x) {
            y
        } else if let Some(f) = blocked::lu(&x, None, true) {
            f.solution().reshape(x.shape())
        } else if let Some((_, _, Some(y))) =
            identities(&x).and_then(|eye| vendor_lu(&x, Some(&eye)))
        {
            y
        } else {
            let (lu, rows) = by_type!(x, factor_lu(&x));
            if let Some(i) = singular(&lu) {
                let batch = x.batch();
                return Err(Error::Numeric(format!(
                    "inverse: matrix {i} of {batch:?} is singular"
                )));
            }
            solve_factored(&lu, &rows, &eye(), false).to_device(self.device())
        };
        let y = x.twice(&y, &[&x], |_, y, g| {
            // -y^T g y^T
            vec![Some(t(y).matmul(g).matmul(&t(y)).neg())]
        });
        Ok(y.to_dtype(ty))
    }

    /// The determinant of square matrices, `[..]`. Its gradient is right for singular ones too.
    pub fn det(&self) -> Tensor {
        let n = self.order("det");
        let x = self.to_float();
        if !x.0.requires_grad
            && let Some(d) = vendor_many(&x, None)
        {
            return d.to_dtype(self.float_result());
        }
        if !x.0.requires_grad
            && let Some(d) = small::det(&x)
        {
            return d.to_dtype(self.float_result());
        }
        if !x.0.requires_grad
            && let Some(f) = blocked::lu(&x, None, false)
        {
            let pivots = f.pivots().iter().map(|&p| p.into());
            let d = multiplied::<f32>(pivots, parity(f.rows()));
            let d = Tensor::from_vec(vec![d], x.batch(), self.device());
            return d.to_dtype(self.float_result());
        }
        // One large matrix on CUDA has its own LU. Everything else ends on the host.
        let vendor = x.device().id().starts_with("cuda") && x.dtype() == DType::F32;
        if !x.0.requires_grad && !x.is_empty() && !vendor {
            let d = by_type!(x, det_only(&x)).to_device(self.device());
            return d.to_dtype(self.float_result());
        }
        let (lu, rows) = packed_lu(&x);
        fn values<T: Real>(lu: &Tensor, rows: &[usize]) -> (Tensor, bool) {
            let (d, regular) = determinants::<T>(lu, rows);
            (T::tensor(d, lu.batch()), regular.iter().all(|r| *r))
        }
        let (d, regular) = by_type!(lu, values(&lu, &rows));
        let y = x.on_cpu(d, move |original, d, g| {
            let scale = |by: &Tensor| by.reshape(&[by.shape(), &[1, 1]].concat());
            if !NO_GRAD.get() {
                let x = original.to_device(&Device::cpu());
                return Ok(if regular { &t(&x.inverse()?) * &scale(&(g * d)) } else { &cofactors(&x)? * &scale(g) });
            }
            if regular {
                // The cofactors are det(a) a^-T.
                let lu = lu.to_device(&Device::cpu());
                let eye = Tensor::eye(n, d.device())
                    .to_dtype(d.dtype())
                    .expand(lu.shape());
                return Ok(&solve_factored(&lu, &rows, &eye, true) * &scale(&(g * d)));
            }
            // From a = u s v^T they are det(u) det(v) u diag(products of the other s) v^T.
            let (u, s, vt) = original.to_device(&Device::cpu()).svd();
            let others = (0..n).map(|i| {
                let left = Tensor::cat(&[&s.narrow(-1, 0, i), &s.narrow(-1, i + 1, n - i - 1)], -1);
                left.prod_axis(-1)
            });
            let others: Vec<Tensor> = others.collect();
            let others = Tensor::cat(&others.iter().collect::<Vec<_>>(), -1).unsqueeze(-2);
            let sign = (&u.det() * &vt.det()).round();
            Ok(&(&u * &others).matmul(&vt) * &scale(&(g * &sign)))
        });
        y.to_dtype(self.float_result())
    }
    /// The type of the results of float operations on this tensor: its own if it is a float.
    fn float_result(&self) -> DType {
        if self.dtype().is_float() && !self.dtype().is_quantized() {
            self.dtype()
        } else {
            DType::F32
        }
    }

    // ---- diagonals and products ----

    /// The diagonal of matrices `[.., m, n]`, as `[.., k]` with `k` the smaller of `m` and `n`.
    pub fn diagonal(&self) -> Tensor {
        let (_, m, n) = self.matrices("diagonal");
        let mut strides = strides(self.shape());
        strides.truncate(self.rank() - 1);
        strides[self.rank() - 2] = n + 1;
        let view = View {
            offset: 0,
            sizes: [self.batch(), &[m.min(n)]].concat(),
            strides,
        };
        let back = view.clone();
        self.gather_rule::<TWICE>(view, move |x, g| g.place(&back, x.shape()))
    }
    /// The sum of the diagonal of matrices, `[..]`.
    pub fn trace(&self) -> Tensor {
        self.diagonal().sum_axis(-1).squeeze(&[-1])
    }
    /// Matrices `[.., m, n]` times vectors `[.., n]`: `[.., m]`. The axes before broadcast.
    pub fn matvec(&self, vector: &Tensor) -> Tensor {
        let y = if self.is_integer() && vector.is_integer() {
            // The product of matrices is one of floats.
            (self * &vector.unsqueeze(-2)).sum_axis(-1)
        } else {
            self.matmul(&vector.unsqueeze(-1))
        };
        y.squeeze(&[-1])
    }
    /// Every element of `axis` times every one of `rhs`: `axis` becomes two, first that of `self`.
    /// The other axes broadcast.
    pub fn outer(&self, rhs: &Tensor, axis: isize) -> Tensor {
        let (a, b) = (self.axis(axis) as isize, rhs.axis(axis) as isize);
        assert!(
            self.rank() == rhs.rank() && a == b,
            "outer of {:?} and {:?}",
            self.shape(),
            rhs.shape()
        );
        &self.unsqueeze(a + 1) * &rhs.unsqueeze(a)
    }
    /// The sum of the products of two vectors.
    pub fn dot(&self, rhs: &Tensor) -> Tensor {
        assert!(
            self.rank() == 1 && self.shape() == rhs.shape(),
            "dot of {:?} and {:?}",
            self.shape(),
            rhs.shape()
        );
        if self.dtype() != DType::F32 || rhs.dtype() != DType::F32 || self.is_empty() {
            return (self * rhs).sum();
        }
        self.same_device(rhs);
        // In one pass, without the products in memory.
        let d = MatMul { batch: 1, m: 1, k: self.len(), n: 1, ta: false, tb: false };
        let buf = self.device().0.matmul(&self.0.buf, &rhs.0.buf, d);
        profile::work(2 * d.k, 8 * d.k);
        Tensor::second(buf, vec![], &[self, rhs], |x, _, g| {
            vec![x[0].0.requires_grad.then(|| g * &x[1]), x[1].0.requires_grad.then(|| g * &x[0])]
        })
    }
    /// The cross product of the vectors of 3 elements along `axis`.
    pub fn cross(&self, rhs: &Tensor, axis: isize) -> Tensor {
        for x in [self, rhs] {
            assert_eq!(
                x.shape()[x.axis(axis)],
                3,
                "cross over axis {axis} of {:?}",
                x.shape()
            );
        }
        if let Some(y) = cross_kernel(self, rhs, axis) {
            return y;
        }
        // (a2 b3 - a3 b2, a3 b1 - a1 b3, a1 b2 - a2 b1)
        let at = |x: &Tensor, by: &[u32; 3]| x.index_select(axis, by);
        let (next, last) = ([1, 2, 0], [2, 0, 1]);
        &(&at(self, &next) * &at(rhs, &last)) - &(&at(self, &last) * &at(rhs, &next))
    }

    // ---- norms ----

    /// The `p`-norm of the vectors along `axes` taken together, which are kept with size 1:
    /// `sum(|x|^p)^(1/p)`. 0 counts the elements that are not 0, and an infinite `p` gives the
    /// largest absolute value, or the smallest if it is negative. As `torch.linalg.vector_norm`;
    /// where the 2-norm is 0, so is its gradient.
    pub fn vector_norm(&self, p: f32, axes: &[isize]) -> Tensor {
        if self.is_integer() && (p == 0.0 || p == 1.0) {
            let one = if p == 0.0 {
                self.ne(0).to_dtype(self.result())
            } else {
                self.abs()
            };
            return one.sum_axes(axes);
        }
        if let Some((x, d)) = self.joined_axes(axes)
            && self.dtype().is_float()
            && let Some(y) = x.norm_of(p, d)
        {
            return y.reshape(&self.reduced(axes));
        }
        self.as_float(|x| {
            if p == 0.0 {
                return x.ne(0.0).to_dtype(x.dtype()).sum_axes(axes);
            } else if p == 1.0 {
                return x.abs().sum_axes(axes);
            } else if p == f32::INFINITY {
                return x.abs().max_axes(axes);
            } else if p == f32::NEG_INFINITY {
                return x.abs().min_axes(axes);
            } else if p != 2.0 {
                return x.abs().pow(p).sum_axes(axes).pow(1.0 / p as f64);
            }
            let y = no_grad(|| x.square().sum_axes(axes).sqrt());
            Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), x.dtype(), &[x], |x, y, g| {
                if !NO_GRAD.get() {
                    let part = &x[0] / &y.masked_fill(&y.eq(0.0), 1.0);
                    return vec![Some((g * &part).keep(&y.ne(0.0)))];
                }
                vec![Some((g * &(&x[0] / y)).keep(&y.ne(0.0)))]
            })
        })
    }
    /// `x / max(norm, eps)` with the [`Tensor::vector_norm`] along `axis`, as
    /// `torch.nn.functional.normalize`.
    pub fn vector_normalize(&self, p: f32, axis: isize, eps: f32) -> Tensor {
        if p == 2.0
            && self.axis(axis) + 1 == self.rank()
            && let Some(y) = self.narrow_norm(crate::backend::NormKind::Unit, eps, None, None)
        {
            return y;
        }
        self.as_float(|x| x / &x.vector_norm(p, &[axis]).maximum(eps))
    }
}
