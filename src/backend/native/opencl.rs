//! OpenCL 1.2, for GPUs from any vendor.

use super::*;
use crate::Error;
use crate::backend::dynlib::{self, api};
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

type Handle = *mut c_void;
type Status = c_int;

api!(Cl {
    platforms = "clGetPlatformIDs": unsafe extern "system" fn(c_uint, *mut Handle, *mut c_uint) -> Status,
    devices = "clGetDeviceIDs": unsafe extern "system" fn(Handle, u64, c_uint, *mut Handle, *mut c_uint) -> Status,
    device_info = "clGetDeviceInfo": unsafe extern "system" fn(Handle, c_uint, usize, *mut c_void, *mut usize) -> Status,
    context = "clCreateContext": unsafe extern "system" fn(*const isize, c_uint, *const Handle, Handle, Handle, *mut Status) -> Handle,
    queue = "clCreateCommandQueue": unsafe extern "system" fn(Handle, Handle, u64, *mut Status) -> Handle,
    program = "clCreateProgramWithSource": unsafe extern "system" fn(Handle, c_uint, *const *const c_char, *const usize, *mut Status) -> Handle,
    build = "clBuildProgram": unsafe extern "system" fn(Handle, c_uint, *const Handle, *const c_char, Handle, Handle) -> Status,
    build_info = "clGetProgramBuildInfo": unsafe extern "system" fn(Handle, Handle, c_uint, usize, *mut c_void, *mut usize) -> Status,
    kernel = "clCreateKernel": unsafe extern "system" fn(Handle, *const c_char, *mut Status) -> Handle,
    set_arg = "clSetKernelArg": unsafe extern "system" fn(Handle, c_uint, usize, *const c_void) -> Status,
    run = "clEnqueueNDRangeKernel": unsafe extern "system" fn(Handle, Handle, c_uint, *const usize, *const usize, *const usize, c_uint, Handle, Handle) -> Status,
    buffer = "clCreateBuffer": unsafe extern "system" fn(Handle, u64, usize, Handle, *mut Status) -> Handle,
    release = "clReleaseMemObject": unsafe extern "system" fn(Handle) -> Status,
    read = "clEnqueueReadBuffer": unsafe extern "system" fn(Handle, Handle, c_uint, usize, usize, *mut c_void, c_uint, Handle, Handle) -> Status,
    write = "clEnqueueWriteBuffer": unsafe extern "system" fn(Handle, Handle, c_uint, usize, usize, *const c_void, c_uint, Handle, Handle) -> Status,
    flush = "clFlush": unsafe extern "system" fn(Handle) -> Status,
});

const TYPE_GPU: u64 = 1 << 2;
const DEVICE_NAME: c_uint = 0x102B;
const MAX_WORK_GROUP_SIZE: c_uint = 0x1004;
const HOST_UNIFIED_MEMORY: c_uint = 0x1035;
const SINGLE_FP_CONFIG: c_uint = 0x101B;
/// Bit of `SINGLE_FP_CONFIG`: division and square root can round as IEEE 754 asks.
const EXACT_DIVISION: u64 = 1 << 7;
const BUILD_LOG: c_uint = 0x1183;
/// Queued launches between flushes, so the device starts before the next read.
const FLUSH_EVERY: usize = 16;

fn check(what: &str, status: Status) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Device(format!(
            "{what} returned OpenCL error {status}"
        )))
    }
}

fn cl() -> Result<&'static Cl> {
    static CL: OnceLock<Option<Cl>> = OnceLock::new();
    let names = [
        "libOpenCL.so.1",
        "libOpenCL.so",
        "OpenCL.dll",
        "/System/Library/Frameworks/OpenCL.framework/OpenCL",
    ];
    CL.get_or_init(|| {
        dynlib::open("OPENCL", &names.map(PathBuf::from))
            .and_then(Cl::load)
            .ok()
    })
    .as_ref()
    .ok_or_else(|| Error::Device("no OpenCL runtime".into()))
}

fn gpus(cl: &Cl) -> Vec<Handle> {
    let null: Handle = std::ptr::null_mut();
    let mut out = Vec::new();
    // SAFETY: the usual two-call pattern: ask for the count, then fill that many handles.
    unsafe {
        let mut n = 0;
        if (cl.platforms)(0, null.cast(), &mut n) != 0 {
            return out;
        }
        let mut platforms = vec![null; n as usize];
        (cl.platforms)(n, platforms.as_mut_ptr(), &mut n);
        for p in platforms {
            let mut n = 0;
            if (cl.devices)(p, TYPE_GPU, 0, null.cast(), &mut n) == 0 && n > 0 {
                let mut devices = vec![null; n as usize];
                if (cl.devices)(p, TYPE_GPU, n, devices.as_mut_ptr(), &mut n) == 0 {
                    out.extend(devices);
                }
            }
        }
    }
    out
}

fn device_name(cl: &Cl, device: Handle) -> String {
    let mut buf = [0u8; 256];
    // SAFETY: a valid device and a buffer of the stated size.
    unsafe {
        (cl.device_info)(
            device,
            DEVICE_NAME,
            buf.len(),
            buf.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        )
    };
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..len]).trim().to_string()
}

/// Names of the OpenCL GPUs; empty without a runtime.
pub fn opencl_devices() -> Vec<String> {
    cl().map(|cl| gpus(cl).into_iter().map(|d| device_name(cl, d)).collect())
        .unwrap_or_default()
}

/// Queue, kernels and launches since the last flush. `clSetKernelArg` is not thread safe.
struct Queue {
    kernels: Vec<Handle>,
    pending: usize,
}

struct OpenCl {
    cl: &'static Cl,
    name: String,
    group: usize,
    unified: bool,
    context: Handle,
    device: Handle,
    side: usize,
    queue: Handle,
    state: Mutex<Queue>,
}

// SAFETY: OpenCL objects are thread safe except kernels, which the mutex guards.
unsafe impl Send for OpenCl {}
unsafe impl Sync for OpenCl {}

pub fn opencl(index: usize) -> Result<Native> {
    let cl = cl()?;
    let device = *gpus(cl)
        .get(index)
        .ok_or_else(|| Error::Device(format!("no OpenCL GPU {index}")))?;
    let null: Handle = std::ptr::null_mut();
    // SAFETY: handles come from the calls above them, and every status is checked before use.
    unsafe {
        let (mut status, mut max_group) = (0, 0usize);
        let size = size_of::<usize>();
        check(
            "clGetDeviceInfo",
            (cl.device_info)(
                device,
                MAX_WORK_GROUP_SIZE,
                size,
                (&raw mut max_group).cast(),
                null.cast(),
            ),
        )?;
        let mut unified: c_uint = 0;
        // Without an answer it stays 0.
        (cl.device_info)(
            device,
            HOST_UNIFIED_MEMORY,
            size_of::<c_uint>(),
            (&raw mut unified).cast(),
            null.cast(),
        );
        let side = if max_group >= 256 { 16 } else { 8 };
        let context = (cl.context)(std::ptr::null(), 1, &device, null, null, &mut status);
        check("clCreateContext", status)?;
        let queue = (cl.queue)(context, device, 0, &mut status);
        check("clCreateCommandQueue", status)?;
        let program = build(cl, context, device, side, SOURCE)?;
        let mut kernels = Vec::new();
        for k in KERNELS {
            let symbol = CString::new(k).unwrap();
            kernels.push((cl.kernel)(program, symbol.as_ptr(), &mut status));
            check(k, status)?;
        }
        let state = Mutex::new(Queue {
            kernels,
            pending: 0,
        });
        let name = device_name(cl, device);
        Ok(Native::new(Box::new(OpenCl {
            cl,
            name,
            group: side * side,
            unified: unified != 0,
            context,
            device,
            side,
            queue,
            state,
        })))
    }
}

/// Compiles a program for one device.
fn build(cl: &Cl, context: Handle, device: Handle, side: usize, source: &str) -> Result<Handle> {
    let null: Handle = std::ptr::null_mut();
    let mut status = 0;
    // SAFETY: valid handles; the source pointer and length describe one string.
    unsafe {
        let program = (cl.program)(context, 1, &source.as_ptr().cast(), &source.len(), &mut status);
        check("clCreateProgramWithSource", status)?;
        // By default a quotient may be 2.5 units off, which moves the ties of a quantization.
        let mut floats = 0u64;
        (cl.device_info)(
            device,
            SINGLE_FP_CONFIG,
            size_of::<u64>(),
            (&raw mut floats).cast(),
            std::ptr::null_mut(),
        );
        let exact = if floats & EXACT_DIVISION != 0 {
            " -cl-fp32-correctly-rounded-divide-sqrt"
        } else {
            ""
        };
        let options = format!("-cl-std=CL1.2 -DGROUP={} -DSIDE={side}{exact}", side * side);
        let options = CString::new(options).unwrap();
        if (cl.build)(program, 1, &device, options.as_ptr(), null, null) != 0 {
            let mut len = 0;
            (cl.build_info)(program, device, BUILD_LOG, 0, null, &mut len);
            let mut log = vec![0u8; len];
            (cl.build_info)(program, device, BUILD_LOG, len, log.as_mut_ptr().cast(), null.cast());
            return Err(Error::Device(format!(
                "kernel compilation failed: {}",
                String::from_utf8_lossy(&log)
            )));
        }
        Ok(program)
    }
}

impl Driver for OpenCl {
    fn name(&self) -> String {
        format!("{} (OpenCL)", self.name)
    }
    fn group(&self) -> usize {
        self.group
    }
    fn slow_memory(&self) -> bool {
        self.unified
    }
    fn load(&self, k: &Kernel) -> Result<Option<usize>> {
        let Some(c) = &k.c else { return Ok(None) };
        let program = build(self.cl, self.context, self.device, self.side, &custom_source(c))?;
        let symbol = CString::new(k.name.as_str()).map_err(|e| Error::Device(e.to_string()))?;
        let mut status = 0;
        // SAFETY: a program built above.
        let kernel = unsafe { (self.cl.kernel)(program, symbol.as_ptr(), &mut status) };
        check(&k.name, status)?;
        let mut state = self.state.lock().unwrap();
        state.kernels.push(kernel);
        Ok(Some(state.kernels.len() - 1))
    }
    fn alloc(&self, bytes: usize) -> Result<u64> {
        let mut status = 0;
        // SAFETY: flag 0 is read-write device memory.
        let mem =
            unsafe { (self.cl.buffer)(self.context, 0, bytes, std::ptr::null_mut(), &mut status) };
        check("clCreateBuffer", status)?;
        Ok(mem as u64)
    }
    fn free(&self, mem: u64) {
        // SAFETY: created above, released once; the runtime keeps it alive for queued commands.
        unsafe { (self.cl.release)(mem as Handle) };
    }
    fn write(&self, mem: u64, data: &[u8]) -> Result<()> {
        let null: Handle = std::ptr::null_mut();
        // SAFETY: a blocking copy within the buffer.
        check("clEnqueueWriteBuffer", unsafe {
            (self.cl.write)(
                self.queue,
                mem as Handle,
                1,
                0,
                data.len(),
                data.as_ptr().cast(),
                0,
                null,
                null,
            )
        })
    }
    fn read(&self, mem: u64, data: &mut [u8]) -> Result<()> {
        let null: Handle = std::ptr::null_mut();
        // SAFETY: a blocking copy within the buffer.
        check("clEnqueueReadBuffer", unsafe {
            (self.cl.read)(
                self.queue,
                mem as Handle,
                1,
                0,
                data.len(),
                data.as_mut_ptr().cast(),
                0,
                null,
                null,
            )
        })
    }
    fn launch(&self, kernel: usize, mems: &[u64], params: &Params, groups: usize) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let k = state.kernels[kernel];
        let null: Handle = std::ptr::null_mut();
        let global = groups * self.group;
        // SAFETY: argument sizes match the kernel; the runtime copies the values.
        unsafe {
            for (i, m) in mems.iter().enumerate() {
                let handle = *m as Handle;
                check(
                    "clSetKernelArg",
                    (self.cl.set_arg)(
                        k,
                        i as c_uint,
                        size_of::<Handle>(),
                        (&raw const handle).cast(),
                    ),
                )?;
            }
            let params = (params as *const Params).cast();
            check(
                "clSetKernelArg",
                (self.cl.set_arg)(k, mems.len() as c_uint, size_of::<Params>(), params),
            )?;
            let status = (self.cl.run)(
                self.queue,
                k,
                1,
                null.cast(),
                &global,
                &self.group,
                0,
                null,
                null,
            );
            check("clEnqueueNDRangeKernel", status)?;
            state.pending += 1;
            if state.pending >= FLUSH_EVERY {
                state.pending = 0;
                check("clFlush", (self.cl.flush)(self.queue))?;
            }
        }
        Ok(())
    }
}
