//! Products of half-precision matrices through cuBLAS, NVIDIA's own library.
//!
//! The matrix units of an RTX card (tensor cores) multiply `F16` and `BF16` several times faster
//! than its ordinary cores multiply `F32`, but no public instruction of PTX reaches them: only
//! NVIDIA's libraries do. cuBLAS is opened when a product first asks for it. Without it CUDA works
//! as before, in `F32`.

use super::*;
use crate::Error;
use crate::backend::dynlib::{self, api};
use std::ffi::{c_int, c_longlong, c_void};
use std::path::PathBuf;

/// `cublasGemmStridedBatchedEx`, with the algorithm argument its headers hide.
type GemmEx = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    c_longlong,
    *const c_void,
    c_int,
    c_int,
    c_longlong,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    c_longlong,
    c_int,
    c_int,
    c_int,
) -> c_int;

api!(Functions {
    create = "cublasCreate_v2": unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    gemm = "cublasGemmStridedBatchedEx": GemmEx,
});

pub struct Blas {
    f: Functions,
    /// A handle must not be used by two threads at once.
    handle: Mutex<Handle>,
}

struct Handle(*mut c_void);

// SAFETY: a cuBLAS handle may move between threads that have its context current.
unsafe impl Send for Handle {}

/// A dense matrix, one per batch entry, in row-major order.
#[derive(Clone, Copy)]
pub struct Dense {
    pub mem: u64,
    /// Elements from one row to the next, and from one matrix of the batch to the next.
    pub row: usize,
    pub batch: usize,
    /// Read as its transpose.
    pub flip: bool,
}

fn check(what: &str, status: c_int) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    if status == 3 {
        return Err(Error::OutOfMemory(format!("{what} found no memory to work in")));
    }
    Err(Error::Device(format!("{what} returned error {status}")))
}

impl Blas {
    /// The context of the device must be current.
    pub fn open() -> Result<Blas> {
        let mut names: Vec<PathBuf> = [
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so",
            "cublas64_13.dll",
            "cublas64_12.dll",
        ]
        .map(PathBuf::from)
        .into();
        let root =
            std::env::var_os("CUDA_PATH").map_or_else(|| "/usr/local/cuda".into(), PathBuf::from);
        let inside = [
            ("lib64", "libcublas.so"),
            ("bin", "cublas64_13.dll"),
            ("bin", "cublas64_12.dll"),
        ];
        names.extend(inside.map(|(dir, name)| root.join(dir).join(name)));
        let f = Functions::load(dynlib::open("CUBLAS", &names)?)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: a valid out pointer.
        check("cublasCreate", unsafe { (f.create)(&mut handle) })?;
        Ok(Blas {
            f,
            handle: Mutex::new(Handle(handle)),
        })
    }

    /// `C = A B` for `batch` products of `m x k` by `k x n`, both stored as `ty` (`F16` or `BF16`),
    /// added up in `F32` and written in `F32`. It runs after the launches before it, as they do.
    pub fn product(
        &self,
        ty: DType,
        a: Dense,
        b: Dense,
        c: Dense,
        [batch, m, k, n]: [usize; 4],
    ) -> Result<()> {
        const FLOAT: c_int = 0;
        const COMPUTE_32F: c_int = 68;
        const DEFAULT_ALGORITHM: c_int = -1;
        let ty = match ty {
            DType::F16 => 2,
            DType::BF16 => 14,
            _ => unreachable!("{ty:?} is not a half-precision type"),
        };
        let int = |v: usize| {
            c_int::try_from(v)
                .map_err(|_| Error::Device(format!("product too large for cuBLAS: {v}")))
        };
        let (one, zero) = (1.0f32, 0.0f32);
        let handle = self.handle.lock().unwrap();
        // cuBLAS stores by columns: there these buffers hold the transposes, and C^T = B^T A^T.
        // SAFETY: the signature of cublas_api.h; the buffers hold the matrices described, and the
        // scalars are read before the call returns.
        check("cublasGemmStridedBatchedEx", unsafe {
            (self.f.gemm)(
                handle.0,
                b.flip as c_int,
                a.flip as c_int,
                int(n)?,
                int(m)?,
                int(k)?,
                (&raw const one).cast(),
                b.mem as *const c_void,
                ty,
                int(b.row)?,
                b.batch as c_longlong,
                a.mem as *const c_void,
                ty,
                int(a.row)?,
                a.batch as c_longlong,
                (&raw const zero).cast(),
                c.mem as *mut c_void,
                FLOAT,
                int(c.row)?,
                c.batch as c_longlong,
                int(batch)?,
                COMPUTE_32F,
                DEFAULT_ALGORITHM,
            )
        })
    }
}
