//! Optional dense CUDA factorization on the default stream, like the native kernels.
use super::*;
use crate::backend::dynlib::{self, api};
use std::ffi::{c_int, c_void};
use std::path::PathBuf;

type Handle = *mut c_void;
api!(Functions {
    create = "cusolverDnCreate": unsafe extern "C" fn(*mut Handle) -> c_int,
    destroy = "cusolverDnDestroy": unsafe extern "C" fn(Handle) -> c_int,
    lu_size = "cusolverDnSgetrf_bufferSize": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int,
    getrf = "cusolverDnSgetrf": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut f32, *mut c_int, *mut c_int) -> c_int,
    getrs = "cusolverDnSgetrs": unsafe extern "C" fn(Handle, c_int, c_int, c_int, *const f32, c_int, *const c_int, *mut f32, c_int, *mut c_int) -> c_int,
    size = "cusolverDnSpotrf_bufferSize": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int,
    potrf = "cusolverDnSpotrf": unsafe extern "C" fn(Handle, c_int, c_int, *mut f32, c_int, *mut f32, c_int, *mut c_int) -> c_int,
});

pub struct Solver {
    f: Functions,
    handle: Mutex<Context>,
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
        })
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

    /// Copy only the lower triangle into private storage: potrf overwrites its input.
    pub(crate) fn potrf(&self, input: &Buf, order: usize) -> Option<Buf> {
        let n = c_int::try_from(order).ok()?;
        let len = order.checked_mul(order)?;
        let driver = &self.0.driver;
        let solver = driver.solver()?;
        let copy = Kernel {
            name: "solver_lower".into(),
            c: Some("KERNEL solver_lower(GLOBAL float* o, GLOBAL const float* a, Params p) { ITEM; idx n = PARAM(0); o[i] = i%n <= i/n ? a[i] : 0.0f; }".into()),
            ..Default::default()
        };
        let out = self.custom(&copy, &[input], &[n as u32], len)?;
        driver.flush().ok()?;
        let guard = lock(&solver.handle);
        let h = guard.0;
        let a = raw(&out) as *mut f32;
        // Row-major lower is column-major upper (cublasFillMode_t).
        const UPPER: c_int = 1;
        let mut words = 0;
        // SAFETY: a has n*n floats and lda=n, words is a writable host integer.
        if unsafe { (solver.f.size)(h, UPPER, n, a, n, &mut words) } != 0 {
            return None;
        }
        let work = self.alloc(usize::try_from(words).ok()?.max(1));
        let info: Buf = Arc::new(self.alloc(1));
        let status = self.timed(
            false,
            || "cusolverDnSpotrf".into(),
            || {
                // SAFETY: private output, work size just queried, one device integer for info.
                Ok(unsafe {
                    (solver.f.potrf)(
                        h,
                        UPPER,
                        n,
                        a,
                        n,
                        work.mem as *mut f32,
                        words,
                        raw(&info) as *mut c_int,
                    )
                })
            },
        );
        if self.check("cusolverDnSpotrf", status) != 0 {
            return None;
        }
        (self.download(&info, 1)[0] == 0).then_some(out)
    }
}
