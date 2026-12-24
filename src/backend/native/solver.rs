//! Optional dense CUDA factorization on the default stream, like the native kernels.
use super::*;
use crate::backend::dynlib::{self, api};
use std::ffi::{c_int, c_void};
use std::path::PathBuf;

type Handle = *mut c_void;
api!(Functions {
    create = "cusolverDnCreate": unsafe extern "C" fn(*mut Handle) -> c_int,
    destroy = "cusolverDnDestroy": unsafe extern "C" fn(Handle) -> c_int,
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
