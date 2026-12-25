//! Products of matrices through cuBLAS, NVIDIA's own library.
//!
//! The matrix units of an RTX card (tensor cores) multiply `F16`, `BF16` and TF32 several times
//! faster than its ordinary cores multiply `F32`, but no public instruction of PTX reaches them:
//! only NVIDIA's libraries do. cuBLAS is opened when a product first asks for it. Without it CUDA
//! works in `F32` with the kernels of forja.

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

/// `cublasGemmEx`, the same for one product.
type OneGemmEx = unsafe extern "C" fn(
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
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;

api!(Functions {
    create = "cublasCreate_v2": unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    one = "cublasGemmEx": OneGemmEx,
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

impl Dense {
    /// The address of the first element, of type `ty`, where buffers are addresses.
    pub fn first(&self, ty: DType) -> u64 {
        self.mem + self.at as u64 * if ty == DType::F32 { 4 } else { 2 }
    }
}

/// The types of a product: of its operands, of its result, which is the same or `F32`, and whether
/// `F32` operands may be rounded to TF32. Sums are in `F32`.
#[derive(Clone, Copy)]
pub struct Types {
    pub of: DType,
    pub to: DType,
    pub tf32: bool,
}

/// A vendor's library of matrix products.
pub trait Products: Send + Sync {
    /// Whether it multiplies matrices of `F32` faster than the kernels of forja, and in TF32.
    fn wide(&self) -> bool;
    /// `C = A B` for `batch` products of `m x k` by `k x n`. It runs after the launches before it, as
    /// they do.
    fn product(&self, types: Types, a: Dense, b: Dense, c: Dense, sizes: [usize; 4]) -> Result<()>;
}

/// A dense matrix, one per batch entry, in row-major order.
#[derive(Clone, Copy)]
pub struct Dense {
    pub mem: u64,
    /// Elements before the first one.
    pub at: usize,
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

}

impl Products for Blas {
    fn wide(&self) -> bool {
        true
    }

    fn product(
        &self,
        types: Types,
        a: Dense,
        b: Dense,
        c: Dense,
        [batch, m, k, n]: [usize; 4],
    ) -> Result<()> {
        const COMPUTE_32F: c_int = 68;
        const COMPUTE_32F_FAST_TF32: c_int = 77;
        const DEFAULT_ALGORITHM: c_int = -1;
        let code = |ty: DType| match ty {
            DType::F32 => 0,
            DType::F16 => 2,
            DType::BF16 => 14,
            _ => unreachable!("{ty:?} is not a type of cuBLAS products"),
        };
        let (ty, to) = (code(types.of), code(types.to));
        let compute = if types.tf32 { COMPUTE_32F_FAST_TF32 } else { COMPUTE_32F };
        let int = |v: usize| {
            c_int::try_from(v)
                .map_err(|_| Error::Device(format!("product too large for cuBLAS: {v}")))
        };
        let (one, zero) = (1.0f32, 0.0f32);
        let handle = self.handle.lock().unwrap();
        // cuBLAS stores by columns: there these buffers hold the transposes, and C^T = B^T A^T.
        if batch == 1 {
            // SAFETY: as below.
            return check("cublasGemmEx", unsafe {
                (self.f.one)(
                    handle.0,
                    b.flip as c_int,
                    a.flip as c_int,
                    int(n)?,
                    int(m)?,
                    int(k)?,
                    (&raw const one).cast(),
                    b.first(types.of) as *const c_void,
                    ty,
                    int(b.row)?,
                    a.first(types.of) as *const c_void,
                    ty,
                    int(a.row)?,
                    (&raw const zero).cast(),
                    c.first(types.to) as *mut c_void,
                    to,
                    int(c.row)?,
                    compute,
                    DEFAULT_ALGORITHM,
                )
            });
        }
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
                b.first(types.of) as *const c_void,
                ty,
                int(b.row)?,
                b.batch as c_longlong,
                a.first(types.of) as *const c_void,
                ty,
                int(a.row)?,
                a.batch as c_longlong,
                (&raw const zero).cast(),
                c.first(types.to) as *mut c_void,
                to,
                int(c.row)?,
                c.batch as c_longlong,
                int(batch)?,
                compute,
                DEFAULT_ALGORITHM,
            )
        })
    }
}
