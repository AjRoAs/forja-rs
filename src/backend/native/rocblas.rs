//! Products of matrices through rocBLAS, AMD's own library: it has kernels in half precision tuned
//! for each card. Optional, and opened when a product in half precision first asks for it. Those in
//! `F32` stay with the kernels of forja, which are faster.

use super::cublas::{Dense, Products, Types};
use super::*;
use crate::Error;
use crate::backend::dynlib::api;
use std::ffi::{c_int, c_void};

/// `rocblas_gemm_strided_batched_ex`.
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
    i64,
    *const c_void,
    c_int,
    c_int,
    i64,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    i64,
    *mut c_void,
    c_int,
    c_int,
    i64,
    c_int,
    c_int,
    c_int,
    i32,
    u32,
) -> c_int;

api!(Functions {
    create = "rocblas_create_handle": unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    gemm = "rocblas_gemm_strided_batched_ex": GemmEx,
});

pub struct Blas {
    f: Functions,
    /// A handle must not be used by two threads at once.
    handle: Mutex<Handle>,
}

struct Handle(*mut c_void);

// SAFETY: a rocBLAS handle may move between threads that have its device current.
unsafe impl Send for Handle {}

fn check(what: &str, status: c_int) -> Result<()> {
    match status {
        0 => Ok(()),
        5 => Err(Error::OutOfMemory(format!("{what} found no memory to work in"))),
        _ => Err(Error::Device(format!("{what} returned error {status}"))),
    }
}

impl Blas {
    /// The device must be current.
    pub fn open() -> Result<Blas> {
        let names = ["librocblas.so.5", "librocblas.so.4", "librocblas.so", "rocblas.dll"];
        let f = Functions::load(cuda_hip::rocm_library("ROCBLAS", &names)?)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: a valid out pointer.
        check("rocblas_create_handle", unsafe { (f.create)(&mut handle) })?;
        Ok(Blas { f, handle: Mutex::new(Handle(handle)) })
    }
}

impl Products for Blas {
    fn wide(&self) -> bool {
        false
    }

    fn product(&self, types: Types, a: Dense, b: Dense, c: Dense, [batch, m, k, n]: [usize; 4]) -> Result<()> {
        const F32: c_int = 151;
        const STANDARD: c_int = 0;
        let code = |ty: DType| match ty {
            DType::F32 => F32,
            DType::F16 => 150,
            DType::BF16 => 168,
            _ => unreachable!("{ty:?} is not a type of rocBLAS products"),
        };
        let (ty, to) = (code(types.of), code(types.to));
        let turn = |flip: bool| if flip { 112 } else { 111 };
        let int = |v: usize| {
            c_int::try_from(v).map_err(|_| Error::Device(format!("product too large for rocBLAS: {v}")))
        };
        let (one, zero) = (1.0f32, 0.0f32);
        let handle = lock(&self.handle);
        // It stores by columns: there these buffers hold the transposes, and C^T = B^T A^T.
        // SAFETY: the signature of rocblas-functions.h; the buffers hold the matrices described, and
        // the scalars are read before the call returns.
        check("rocblas_gemm_strided_batched_ex", unsafe {
            (self.f.gemm)(
                handle.0,
                turn(b.flip),
                turn(a.flip),
                int(n)?,
                int(m)?,
                int(k)?,
                (&raw const one).cast(),
                b.first(types.of) as *const c_void,
                ty,
                int(b.row)?,
                b.batch as i64,
                a.first(types.of) as *const c_void,
                ty,
                int(a.row)?,
                a.batch as i64,
                (&raw const zero).cast(),
                c.first(types.to) as *const c_void,
                to,
                int(c.row)?,
                c.batch as i64,
                c.first(types.to) as *mut c_void,
                to,
                int(c.row)?,
                c.batch as i64,
                int(batch)?,
                F32,
                STANDARD,
                0,
                0,
            )
        })
    }
}
