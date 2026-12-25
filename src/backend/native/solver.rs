//! Optional dense CUDA factorization on the default stream, like the native kernels.
use super::*;
use crate::backend::dynlib::{self, api};
use std::ffi::{c_int, c_void};
use std::path::PathBuf;

type Handle = *mut c_void;
api!(Functions {
    create = "cusolverDnCreate": unsafe extern "C" fn(*mut Handle) -> c_int,
    destroy = "cusolverDnDestroy": unsafe extern "C" fn(Handle) -> c_int,
    qr_size = "cusolverDnSgeqrf_bufferSize": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int,
    qr = "cusolverDnSgeqrf": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut f32, *mut f32, c_int, *mut c_int) -> c_int,
    q_size = "cusolverDnSorgqr_bufferSize": unsafe extern "C" fn(Handle, c_int, c_int, c_int, *const f32, c_int, *const f32, *mut c_int) -> c_int,
    q = "cusolverDnSorgqr": unsafe extern "C" fn(Handle, c_int, c_int, c_int, *mut f32, c_int, *const f32, *mut f32, c_int, *mut c_int) -> c_int,
    lu_size = "cusolverDnSgetrf_bufferSize": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int,
    getrf = "cusolverDnSgetrf": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut f32, *mut c_int, *mut c_int) -> c_int,
    getrs = "cusolverDnSgetrs": unsafe extern "C" fn(Handle, c_int, c_int, c_int, *const f32, c_int, *const c_int, *mut f32, c_int, *mut c_int) -> c_int,
    params = "cusolverDnCreateParams": unsafe extern "C" fn(*mut Handle) -> c_int,
    drop_params = "cusolverDnDestroyParams": unsafe extern "C" fn(Handle) -> c_int,
    size = "cusolverDnXpotrf_bufferSize": unsafe extern "C" fn(Handle, Handle, c_int, i64, c_int, *const c_void, i64, c_int, *mut usize, *mut usize) -> c_int,
    potrf = "cusolverDnXpotrf": unsafe extern "C" fn(Handle, Handle, c_int, i64, c_int, *mut c_void, i64, c_int, *mut c_void, usize, *mut c_void, usize, *mut c_int) -> c_int,
    svd_info = "cusolverDnCreateGesvdjInfo": unsafe extern "C" fn(*mut Handle) -> c_int,
    drop_svd_info = "cusolverDnDestroyGesvdjInfo": unsafe extern "C" fn(Handle) -> c_int,
    svd_size = "cusolverDnSgesvdjBatched_bufferSize": unsafe extern "C" fn(Handle, c_int, c_int, c_int, *const f32, c_int, *const f32, *const f32, c_int, *const f32, c_int, *mut c_int, Handle, c_int) -> c_int,
    svd = "cusolverDnSgesvdjBatched": unsafe extern "C" fn(Handle, c_int, c_int, c_int, *mut f32, c_int, *mut f32, *mut f32, c_int, *mut f32, c_int, *mut f32, c_int, *mut c_int, Handle, c_int) -> c_int,
    potrf_batched = "cusolverDnSpotrfBatched": unsafe extern "C" fn(Handle, c_int, c_int, *mut *mut f32, c_int, *mut c_int, c_int) -> c_int,
});

// Batched LU lives in cuBLAS (cublas_api.h), not in cuSOLVER.
api!(BlasFunctions {
    create = "cublasCreate_v2": unsafe extern "C" fn(*mut Handle) -> c_int,
    destroy = "cublasDestroy_v2": unsafe extern "C" fn(Handle) -> c_int,
    getrf = "cublasSgetrfBatched": unsafe extern "C" fn(Handle, c_int, *const *mut f32, c_int, *mut c_int, *mut c_int, c_int) -> c_int,
    getrs = "cublasSgetrsBatched": unsafe extern "C" fn(Handle, c_int, c_int, c_int, *const *const f32, c_int, *const c_int, *const *mut f32, c_int, *mut c_int, c_int) -> c_int,
});

struct Batched {
    f: BlasFunctions,
    handle: Mutex<Context>,
}

pub struct Solver {
    f: Functions,
    handle: Mutex<Context>,
    blas: Option<Batched>,
}
struct Context(Handle);
// SAFETY: calls are serialized and Driver::solver makes the owning CUDA context current.
unsafe impl Send for Context {}

impl Solver {
    pub(super) fn open() -> Option<Self> {
        let names = [
            "libcusolver.so.12",
            "libcusolver.so.11",
            "libcusolver.so",
            "cusolver64_12.dll",
            "cusolver64_11.dll",
        ]
        .map(PathBuf::from);
        let f = Functions::load(dynlib::open("CUSOLVER", &names).ok()?).ok()?;
        let mut h = std::ptr::null_mut();
        // SAFETY: writable handle, initialized on success.
        if unsafe { (f.create)(&mut h) } != 0 {
            return None;
        }
        Some(Self {
            f,
            handle: Mutex::new(Context(h)),
            blas: Batched::open(),
        })
    }
}
impl Batched {
    fn open() -> Option<Self> {
        let names = [
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so",
            "cublas64_13.dll",
            "cublas64_12.dll",
        ]
        .map(PathBuf::from);
        let f = BlasFunctions::load(dynlib::open("CUBLAS", &names).ok()?).ok()?;
        let mut h = std::ptr::null_mut();
        // SAFETY: writable handle, initialized on success.
        if unsafe { (f.create)(&mut h) } != 0 {
            return None;
        }
        Some(Self {
            f,
            handle: Mutex::new(Context(h)),
        })
    }
}
impl Drop for Batched {
    fn drop(&mut self) {
        // SAFETY: unique owner of the handle created above, no calls in flight.
        unsafe {
            (self.f.destroy)(lock(&self.handle).0);
        }
    }
}
impl Drop for Solver {
    fn drop(&mut self) {
        // SAFETY: unique owner of the handle created above, no calls in flight.
        unsafe {
            (self.f.destroy)(lock(&self.handle).0);
        }
    }
}

impl Native {
    /// Device addresses of `count` consecutive matrices of `words` floats.
    fn addresses(&self, base: &Buf, count: usize, words: usize) -> NativeBuf {
        let start = raw(base);
        let all: Vec<u64> = (0..count as u64)
            .map(|i| start + i * 4 * words as u64)
            .collect();
        // `host` sizes its buffer in 32-bit words.
        self.host::<u32>(bytemuck::cast_slice(&all))
    }

    /// `[count, n, n]` row-major to column-major and back: the transpose of every matrix.
    fn turn(&self, x: &Buf, count: usize, rows: usize, cols: usize) -> Buf {
        let view = View {
            offset: 0,
            sizes: vec![count, cols, rows],
            strides: vec![rows * cols, 1, cols],
        };
        self.gather(x, &view)
    }

    /// Queues the LU of `count` column-major matrices in place: their addresses and pivots. Nobody
    /// has looked at the pivots yet, and the addresses must live until the queue has been waited for.
    fn factor_many(&self, lu: &Buf, count: usize, order: usize) -> Option<(NativeBuf, Buf)> {
        let n = c_int::try_from(order).ok()?;
        let batch = c_int::try_from(count).ok()?;
        let driver = &self.0.driver;
        let blas = driver.solver()?.blas.as_ref()?;
        let pointers = self.addresses(lu, count, order * order);
        let pivots: Buf = Arc::new(self.alloc(count * order));
        let info: Buf = Arc::new(self.alloc(count));
        driver.flush().ok()?;
        let guard = lock(&blas.handle);
        let status = self.timed(
            false,
            || "cublasSgetrfBatched".into(),
            || {
                // SAFETY: `count` pointers to private n x n copies, count*n pivots, count infos.
                Ok(unsafe {
                    (blas.f.getrf)(
                        guard.0,
                        n,
                        pointers.mem as *const *mut f32,
                        n,
                        raw(&pivots) as *mut c_int,
                        raw(&info) as *mut c_int,
                        batch,
                    )
                })
            },
        );
        (self.check("cublasSgetrfBatched", status) == 0).then_some((pointers, pivots))
    }

    /// The determinants of many small matrices, all on the device. `None` if a pivot is 0 or not
    /// finite.
    pub(crate) fn det_batched(&self, input: &Buf, count: usize, order: usize) -> Option<Buf> {
        // A matrix and its transpose have the same determinant, so a plain copy will do.
        let copy = View {
            offset: 0,
            sizes: vec![count * order * order],
            strides: vec![1],
        };
        let lu = self.gather(input, &copy);
        let (pointers, pivots) = self.factor_many(&lu, count, order)?;
        let kernel = Kernel {
            name: "solver_det".into(),
            c: Some(include_str!("solver_det.c").into()),
            ..Default::default()
        };
        let params = [order as u32, count as u32];
        let all = self.custom(&kernel, &[&lu, &pivots], &params, 2 * count)?;
        let part = |offset| View {
            offset,
            sizes: vec![count],
            strides: vec![1],
        };
        let good = self.download(&self.gather(&all, &part(count)), count);
        drop(pointers);
        let good = good.iter().all(|&g| g == 1f32.to_bits());
        good.then(|| self.gather(&all, &part(0)))
    }

    /// `p`, and `l` and `u` in one matrix, for many small ones, without a pivot leaving the device.
    /// `None` if one is 0 or not finite.
    pub(crate) fn lu_batched(&self, input: &Buf, count: usize, order: usize) -> Option<(Buf, Buf)> {
        let lu = self.turn(input, count, order, order);
        let (pointers, pivots) = self.factor_many(&lu, count, order)?;
        // Column `c` of `p` has its 1 in the row that the swaps brought to `c`.
        let kernel = Kernel {
            name: "solver_rows".into(),
            c: Some("KERNEL solver_rows(GLOBAL float* o, GLOBAL const int* pivots, Params p) { ITEM; const idx n = PARAM(0), g = i / (n * n), r = i / n % n; idx at = i % n; for (idx k = n; k-- > 0;) { const idx q = (idx)pivots[g * n + k] - 1; at = at == k ? q : at == q ? k : at; } o[i] = at == r ? 1.0f : 0.0f; }".into()),
            ..Default::default()
        };
        let p = self.custom(&kernel, &[&pivots], &[order as u32], count * order * order)?;
        let both = self.turn(&lu, count, order, order);
        let diagonal = View {
            offset: 0,
            sizes: vec![count, order],
            strides: vec![order * order, order + 1],
        };
        // This waits for the queue, so the addresses are free afterwards.
        let values = self.download(&self.gather(&lu, &diagonal), count * order);
        drop(pointers);
        let good = |&v: &u32| {
            let v = f32::from_bits(v);
            v != 0.0 && v.is_finite()
        };
        values.iter().all(good).then_some((p, both))
    }

    /// `x` with `a x = b` for many small matrices, without giving the factors. `None` if a pivot is
    /// 0 or not finite.
    pub(crate) fn solve_batched(
        &self,
        input: &Buf,
        count: usize,
        order: usize,
        (b, cols): (&Buf, usize),
    ) -> Option<Buf> {
        let n = c_int::try_from(order).ok()?;
        let (nrhs, batch) = (c_int::try_from(cols).ok()?, c_int::try_from(count).ok()?);
        let driver = &self.0.driver;
        let blas = driver.solver()?.blas.as_ref()?;
        let lu = self.turn(input, count, order, order);
        let (pointers, pivots) = self.factor_many(&lu, count, order)?;
        let x = self.turn(b, count, order, cols);
        let targets = self.addresses(&x, count, order * cols);
        driver.flush().ok()?;
        let mut host_info: c_int = 0;
        let guard = lock(&blas.handle);
        let status = self.timed(
            false,
            || "cublasSgetrsBatched".into(),
            || {
                // SAFETY: factors and pivots above; targets point at private n x nrhs copies.
                // CUBLAS_OP_N is 0, and this call's info is a host integer.
                Ok(unsafe {
                    (blas.f.getrs)(
                        guard.0,
                        0,
                        n,
                        nrhs,
                        pointers.mem as *const *const f32,
                        n,
                        raw(&pivots) as *const c_int,
                        targets.mem as *const *mut f32,
                        n,
                        &mut host_info,
                        batch,
                    )
                })
            },
        );
        drop(guard);
        if self.check("cublasSgetrsBatched", status) != 0 || host_info != 0 {
            // What was queued may still read the addresses.
            driver.sync().ok()?;
            return None;
        }
        // One column is the same in both orders.
        let x = if cols == 1 {
            x
        } else {
            self.turn(&x, count, cols, order)
        };
        let diagonal = View {
            offset: 0,
            sizes: vec![count, order],
            strides: vec![order * order, order + 1],
        };
        // This waits for the queue, so the addresses are free afterwards.
        let pivots = self.download(&self.gather(&lu, &diagonal), count * order);
        drop((pointers, targets));
        let good = |&v: &u32| {
            let v = f32::from_bits(v);
            v != 0.0 && v.is_finite()
        };
        pivots.iter().all(good).then_some(x)
    }

    /// Many small LU factorizations in one call, and optionally their solves. `None` if any
    /// matrix is singular: the host then names it.
    pub(crate) fn getrf_batched(
        &self,
        input: &Buf,
        count: usize,
        order: usize,
        rhs: Option<(&Buf, usize)>,
    ) -> Option<(Buf, Vec<usize>, Option<Buf>)> {
        let n = c_int::try_from(order).ok()?;
        let batch = c_int::try_from(count).ok()?;
        let driver = &self.0.driver;
        let blas = driver.solver()?.blas.as_ref()?;
        let lu = self.turn(input, count, order, order);
        let pointers = self.addresses(&lu, count, order * order);
        let pivots: Buf = Arc::new(self.alloc(count * order));
        let info: Buf = Arc::new(self.alloc(count));
        driver.flush().ok()?;
        let guard = lock(&blas.handle);
        let h = guard.0;
        let a = pointers.mem as *const *mut f32;
        let ipiv = raw(&pivots) as *mut c_int;
        let status = self.timed(
            false,
            || "cublasSgetrfBatched".into(),
            || {
                // SAFETY: `count` pointers to private n x n copies, count*n pivots, count infos.
                Ok(unsafe { (blas.f.getrf)(h, n, a, n, ipiv, raw(&info) as *mut c_int, batch) })
            },
        );
        if self.check("cublasSgetrfBatched", status) != 0 {
            return None;
        }
        if self.download(&info, count).iter().any(|&i| i != 0) {
            return None;
        }
        let solution = if let Some((b, cols)) = rhs {
            let nrhs = c_int::try_from(cols).ok()?;
            let x = self.turn(b, count, order, cols);
            let targets = self.addresses(&x, count, order * cols);
            driver.flush().ok()?;
            let mut host_info: c_int = 0;
            let status = self.timed(
                false,
                || "cublasSgetrsBatched".into(),
                || {
                    // SAFETY: factors and pivots above; targets point at private n x nrhs copies.
                    // CUBLAS_OP_N is 0, and this call's info is a host integer.
                    Ok(unsafe {
                        (blas.f.getrs)(
                            h,
                            0,
                            n,
                            nrhs,
                            a as *const *const f32,
                            n,
                            ipiv,
                            targets.mem as *const *mut f32,
                            n,
                            &mut host_info,
                            batch,
                        )
                    })
                },
            );
            if self.check("cublasSgetrsBatched", status) != 0 || host_info != 0 {
                return None;
            }
            // The pointer arrays must outlive the queued work.
            driver.sync().ok()?;
            Some(self.turn(&x, count, cols, order))
        } else {
            None
        };
        let pivots = self
            .download(&pivots, count * order)
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                (i % order + 1..=order)
                    .contains(&(p as usize))
                    .then(|| p as usize - 1)
            })
            .collect::<Option<Vec<_>>>()?;
        drop(pointers);
        Some((self.turn(&lu, count, order, order), pivots, solution))
    }

    /// Singular values of many matrices of up to 32 by 32, by rotations: for each one `u`
    /// `[m, k]`, `s` in decreasing order and `v^T` `[k, n]`, one after the other. `None` if one did
    /// not converge or is close to one without full rank, whose vectors would not be orthogonal.
    pub(crate) fn svd_batched(&self, input: &Buf, count: usize, m: usize, n: usize) -> Option<Buf> {
        let (rows, cols) = (c_int::try_from(m).ok()?, c_int::try_from(n).ok()?);
        let batch = c_int::try_from(count).ok()?;
        let k = m.min(n);
        let driver = &self.0.driver;
        let solver = driver.solver()?;
        let a = self.turn(input, count, m, n);
        let s: Buf = Arc::new(self.alloc(count * k));
        let u: Buf = Arc::new(self.alloc(count * m * m));
        let v: Buf = Arc::new(self.alloc(count * n * n));
        let info: Buf = Arc::new(self.alloc(count));
        driver.flush().ok()?;
        let guard = lock(&solver.handle);
        let h = guard.0;
        let mut params = std::ptr::null_mut();
        // SAFETY: writable handle, initialized on success and destroyed below.
        if unsafe { (solver.f.svd_info)(&mut params) } != 0 {
            return None;
        }
        const VECTORS: c_int = 1; // CUSOLVER_EIG_MODE_VECTOR
        let [a, s_at, u_at, v_at] = [&a, &s, &u, &v].map(|b| raw(b) as *mut f32);
        let mut words = 0;
        // SAFETY: `count` column-major matrices in every buffer, sized above, and a host integer.
        let sized = unsafe {
            (solver.f.svd_size)(
                h, VECTORS, rows, cols, a, rows, s_at, u_at, rows, v_at, cols, &mut words, params,
                batch,
            )
        };
        let work = self.alloc(usize::try_from(words).unwrap_or(0).max(1));
        let status = self.timed(
            false,
            || "cusolverDnSgesvdjBatched".into(),
            || {
                if sized != 0 {
                    return Ok(sized);
                }
                // SAFETY: the same buffers, the workspace just asked for and `count` infos.
                Ok(unsafe {
                    (solver.f.svd)(
                        h,
                        VECTORS,
                        rows,
                        cols,
                        a,
                        rows,
                        s_at,
                        u_at,
                        rows,
                        v_at,
                        cols,
                        work.mem as *mut f32,
                        words,
                        raw(&info) as *mut c_int,
                        params,
                        batch,
                    )
                })
            },
        );
        // SAFETY: created above; the call that used it has returned.
        unsafe {
            (solver.f.drop_svd_info)(params);
        }
        drop(guard);
        if self.check("cusolverDnSgesvdjBatched", status) != 0 {
            return None;
        }
        // Rows of `u`, `s`, and the columns of `v`, which are the rows of its transpose.
        let join = Kernel {
            name: "solver_svd".into(),
            c: Some("KERNEL solver_svd(GLOBAL float* o, GLOBAL const float* u, GLOBAL const float* s, GLOBAL const float* v, Params p) { ITEM; const idx m = PARAM(0), n = PARAM(1), k = PARAM(2), each = PARAM(3); const idx g = i / each; idx t = i % each; if (t < m * k) { o[i] = u[g * m * m + t % k * m + t / k]; return; } t -= m * k; if (t < k) { o[i] = s[g * k + t]; return; } o[i] = v[g * n * n + t - k]; }".into()),
            ..Default::default()
        };
        let each = k * (m + 1 + n);
        let params = [m, n, k, each].map(|v| v as u32);
        let all = self.custom(&join, &[&u, &s, &v], &params, count * each)?;
        if self.download(&info, count).iter().any(|&i| i != 0) {
            return None;
        }
        let least = f32::EPSILON * m.max(n) as f32 * 4.0;
        let s = self.download(&s, count * k);
        let sound = |s: &[u32]| {
            let (top, last) = (f32::from_bits(s[0]), f32::from_bits(s[k - 1]));
            top.is_finite() && last > top * least
        };
        s.chunks_exact(k).all(sound).then_some(all)
    }

    /// Many Cholesky factorizations in one call; the lower triangle of row-major storage is the
    /// upper one of column-major, so no transpose is needed.
    pub(crate) fn potrf_batched(&self, input: &Buf, count: usize, order: usize) -> Option<Buf> {
        let n = c_int::try_from(order).ok()?;
        let batch = c_int::try_from(count).ok()?;
        let driver = &self.0.driver;
        let solver = driver.solver()?;
        let copy = Kernel {
            name: "solver_lower_many".into(),
            // potrfBatched only takes CUBLAS_FILL_MODE_LOWER: mirror the row-major lower
            // triangle into the column-major lower one (row-major upper).
            c: Some("KERNEL solver_lower_many(GLOBAL float* o, GLOBAL const float* a, Params p) { ITEM; idx n = PARAM(0); idx k = i % (n * n); idx r = k / n, c = k % n; o[i] = c >= r ? a[i - k + c * n + r] : 0.0f; }".into()),
            ..Default::default()
        };
        let out = self.custom(&copy, &[input], &[n as u32], count * order * order)?;
        let pointers = self.addresses(&out, count, order * order);
        let info: Buf = Arc::new(self.alloc(count));
        driver.flush().ok()?;
        let guard = lock(&solver.handle);
        const LOWER: c_int = 0;
        let status = self.timed(
            false,
            || "cusolverDnSpotrfBatched".into(),
            || {
                // SAFETY: `count` pointers to private n x n copies and `count` device infos.
                Ok(unsafe {
                    (solver.f.potrf_batched)(
                        guard.0,
                        LOWER,
                        n,
                        pointers.mem as *mut *mut f32,
                        n,
                        raw(&info) as *mut c_int,
                        batch,
                    )
                })
            },
        );
        if self.check("cusolverDnSpotrfBatched", status) != 0 {
            return None;
        }
        let ok = self.download(&info, count).iter().all(|&i| i == 0);
        drop(pointers);
        // Column-major L back to row-major L.
        ok.then(|| self.turn(&out, count, order, order))
    }

    /// Square QR. Save R before orgqr replaces the reflectors with explicit Q.
    pub(crate) fn qr_square(&self, input: &Buf, order: usize) -> Option<Buf> {
        let n = c_int::try_from(order).ok()?;
        let len = order.checked_mul(order)?;
        let driver = &self.0.driver;
        let solver = driver.solver()?;
        let view = View {
            offset: 0,
            sizes: vec![order, order],
            strides: vec![1, order],
        };
        let q = self.gather(input, &view);
        driver.flush().ok()?;
        let guard = lock(&solver.handle);
        let h = guard.0;
        let a = raw(&q) as *mut f32;
        let tau = self.alloc(order);
        let t = tau.mem as *mut f32;
        let info: Buf = Arc::new(self.alloc(1));
        let i = raw(&info) as *mut c_int;
        let (mut x, mut y) = (0, 0);
        // SAFETY: n by n column-major copy, n coefficients, host workspace sizes.
        unsafe {
            if (solver.f.qr_size)(h, n, n, a, n, &mut x) != 0
                || (solver.f.q_size)(h, n, n, n, a, n, t, &mut y) != 0
            {
                return None;
            }
        }
        let words = x.max(y);
        let work = self.alloc(usize::try_from(words).ok()?.max(1));
        let w = work.mem as *mut f32;
        // SAFETY: private allocations above, shared workspace sufficient for both calls.
        if unsafe { (solver.f.qr)(h, n, n, a, n, t, w, words, i) } != 0
            || self.download(&info, 1)[0] != 0
        {
            return None;
        }
        let upper = Kernel { name: "qr_upper".into(), c: Some("KERNEL qr_upper(GLOBAL float* o, GLOBAL const float* a, Params p) { ITEM; idx n = PARAM(0); o[i] = i%n >= i/n ? a[(i%n)*n+i/n] : 0.0f; }".into()), ..Default::default() };
        let r = self.custom(&upper, &[&q], &[n as u32], len)?;
        driver.flush().ok()?;
        // SAFETY: geqrf initialized tau and A; the default stream preserves the R copy.
        if unsafe { (solver.f.q)(h, n, n, n, a, n, t, w, words, i) } != 0
            || self.download(&info, 1)[0] != 0
        {
            return None;
        }
        self.concat(&self.gather(&q, &view), &r, 1, len, len)
    }

    /// One square factorization and optionally a solve. Both vendor calls mutate
    /// column-major matrices, so always gather private copies, even for vectors.
    pub(crate) fn getrf(
        &self,
        input: &Buf,
        order: usize,
        rhs: Option<(&Buf, usize)>,
    ) -> Option<(Buf, Vec<usize>, Option<Buf>)> {
        let n = c_int::try_from(order).ok()?;
        let driver = &self.0.driver;
        let solver = driver.solver()?;
        let transpose = |x: &Buf, m, k| {
            self.gather(
                x,
                &View {
                    offset: 0,
                    sizes: vec![k, m],
                    strides: vec![1, k],
                },
            )
        };
        let lu = transpose(input, order, order);
        driver.flush().ok()?;
        let guard = lock(&solver.handle);
        let h = guard.0;
        let a = raw(&lu) as *mut f32;
        let mut words = 0;
        // SAFETY: square column-major copy, writable workspace size.
        if unsafe { (solver.f.lu_size)(h, n, n, a, n, &mut words) } != 0 {
            return None;
        }
        let work = self.alloc(usize::try_from(words).ok()?.max(1));
        let info: Buf = Arc::new(self.alloc(1));
        let pivots: Buf = Arc::new(self.alloc(order));
        let ipiv = raw(&pivots) as *mut c_int;
        let status = self.timed(
            false,
            || "cusolverDnSgetrf".into(),
            || {
                // SAFETY: workspace sized above, n pivot integers and one status word.
                Ok(unsafe {
                    (solver.f.getrf)(
                        h,
                        n,
                        n,
                        a,
                        n,
                        work.mem as *mut f32,
                        ipiv,
                        raw(&info) as *mut c_int,
                    )
                })
            },
        );
        if self.check("cusolverDnSgetrf", status) != 0 || self.download(&info, 1)[0] != 0 {
            return None;
        }
        let solution = if let Some((b, cols)) = rhs {
            let nrhs = c_int::try_from(cols).ok()?;
            let x = transpose(b, order, cols);
            driver.flush().ok()?;
            let status = self.timed(
                false,
                || "cusolverDnSgetrs".into(),
                || {
                    // SAFETY: unmodified LU and pivots above, n by nrhs private copy; CUBLAS_OP_N.
                    Ok(unsafe {
                        (solver.f.getrs)(
                            h,
                            0,
                            n,
                            nrhs,
                            a,
                            n,
                            ipiv,
                            raw(&x) as *mut f32,
                            n,
                            raw(&info) as *mut c_int,
                        )
                    })
                },
            );
            if self.check("cusolverDnSgetrs", status) != 0 || self.download(&info, 1)[0] != 0 {
                return None;
            }
            Some(transpose(&x, cols, order))
        } else {
            None
        };
        let pivots = self
            .download(&pivots, order)
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                (i + 1..=order)
                    .contains(&(p as usize))
                    .then(|| p as usize - 1)
            })
            .collect::<Option<Vec<_>>>()?;
        Some((transpose(&lu, order, order), pivots, solution))
    }

    /// Cholesky of one large matrix. If a pivot is not positive, the diagonal has a NaN.
    pub(crate) fn potrf(&self, input: &Buf, order: usize) -> Option<Buf> {
        let n = c_int::try_from(order).ok()?;
        let len = order.checked_mul(order)?;
        let driver = &self.0.driver;
        let solver = driver.solver()?;
        // The lower triangle of rows as the lower one of columns, with zeros in the other.
        let copy = Kernel {
            name: "solver_mirror".into(),
            c: Some("KERNEL solver_mirror(GLOBAL float* o, GLOBAL const float* a, Params p) { ITEM; const idx n = PARAM(0), r = i / n, c = i % n; o[i] = c >= r ? a[c * n + r] : 0.0f; }".into()),
            ..Default::default()
        };
        let out = self.custom(&copy, &[input], &[n as u32], len)?;
        driver.flush().ok()?;
        let guard = lock(&solver.handle);
        let h = guard.0;
        let a = raw(&out) as *mut f32;
        // The 64-bit interface factors a lower triangle in one kernel. For an upper one it launches
        // about a hundred, as cusolverDnSpotrf does for both, and takes more than twice as long.
        const LOWER: c_int = 0; // cublasFillMode_t
        const REAL: c_int = 0; // CUDA_R_32F
        let (mut on_device, mut on_host) = (0, 0);
        let mut params = std::ptr::null_mut();
        // SAFETY: writable handle, initialized on success and destroyed below.
        if unsafe { (solver.f.params)(&mut params) } != 0 {
            return None;
        }
        // SAFETY: a has n*n floats and lda=n, and both sizes are writable host integers.
        let sized = unsafe {
            (solver.f.size)(
                h,
                params,
                LOWER,
                n as i64,
                REAL,
                a as *const c_void,
                n as i64,
                REAL,
                &mut on_device,
                &mut on_host,
            )
        };
        let work = self.alloc(on_device.div_ceil(4).max(1));
        let mut host = vec![0u64; on_host.div_ceil(8).max(1)];
        let info: Buf = Arc::new(self.alloc(1));
        let status = self.timed(
            false,
            || "cusolverDnXpotrf".into(),
            || {
                if sized != 0 {
                    return Ok(sized);
                }
                // SAFETY: private output, both workspaces as large as just asked, one device
                // integer for info. The host workspace outlives the wait for info below.
                Ok(unsafe {
                    (solver.f.potrf)(
                        h,
                        params,
                        LOWER,
                        n as i64,
                        REAL,
                        a as *mut c_void,
                        n as i64,
                        REAL,
                        work.mem as *mut c_void,
                        on_device,
                        host.as_mut_ptr() as *mut c_void,
                        on_host,
                        raw(&info) as *mut c_int,
                    )
                })
            },
        );
        // SAFETY: created above; the call that used it has returned.
        unsafe {
            (solver.f.drop_params)(params);
        }
        if on_host > 0 {
            // The queued work may still read it.
            driver.sync().ok()?;
        }
        drop(host);
        if self.check("cusolverDnXpotrf", status) != 0 {
            return None;
        }
        // Back to rows. What the library leaves in the other triangle does not count. The caller
        // reads the diagonal anyway, so a failure is a NaN there and costs no wait of its own.
        let back = Kernel {
            name: "solver_unmirror".into(),
            c: Some("KERNEL solver_unmirror(GLOBAL float* o, GLOBAL const float* a, GLOBAL const int* info, Params p) { ITEM; const idx n = PARAM(0), r = i / n, c = i % n; o[i] = c > r ? 0.0f : c == r && info[0] ? AS_FLOAT(0x7fc00000u) : a[c * n + r]; }".into()),
            ..Default::default()
        };
        self.custom(&back, &[&out, &info], &[n as u32], len)
    }
}
