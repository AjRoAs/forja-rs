//! CUDA and HIP. HIP copies CUDA's driver API, so one table of functions covers both.
//!
//! CUDA loads PTX built from `kernels.c` in advance, so it needs only the display driver, not the
//! toolkit. AMD has no portable instruction set: HIP compiles the source at start-up with hipRTC,
//! part of the ROCm runtime.

use super::*;
use crate::Error;
use crate::backend::dynlib::{self, api};
use libloading::Library;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

const PTX: &str = include_str!("../../../assets/cuda/kernels.ptx");
const GROUP: usize = 256;

type Status = c_int;

struct Functions {
    init: unsafe extern "system" fn(c_uint) -> Status,
    count: unsafe extern "system" fn(*mut c_int) -> Status,
    device_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> Status,
    attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> Status,
    alloc: unsafe extern "system" fn(*mut u64, usize) -> Status,
    free: unsafe extern "system" fn(u64) -> Status,
    write: unsafe extern "system" fn(u64, *const c_void, usize) -> Status,
    /// The same write without waiting for the launches before it, which a stream may order. Only
    /// for CUDA, which promises to have copied ordinary host memory when it returns.
    write_later: Option<unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> Status>,
    read: unsafe extern "system" fn(*mut c_void, u64, usize) -> Status,
    load: unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> Status,
    function: unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const c_char) -> Status,
    #[allow(clippy::type_complexity)]
    launch: unsafe extern "system" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> Status,
}

/// Makes the device current on the calling thread, which both APIs track per thread.
enum Current {
    Cuda {
        set: unsafe extern "system" fn(*mut c_void) -> Status,
        context: *mut c_void,
    },
    Hip {
        set: unsafe extern "system" fn(c_int) -> Status,
        device: c_int,
    },
}

struct Gpu {
    f: Functions,
    api: &'static str,
    name: String,
    integrated: bool,
    current: Current,
    kernels: Vec<*mut c_void>,
    /// Kernels from outside forja, numbered after [`KERNELS`].
    custom: Mutex<Vec<*mut c_void>>,
    /// HIP's compiler, kept for those kernels.
    rtc: Option<Rtc>,
    /// CUDA compute capability as `major * 10 + minor`, 0 on HIP.
    capability: c_int,
    /// cuBLAS, looked for once.
    blas: OnceLock<Option<cublas::Blas>>,
}

// SAFETY: contexts and functions may be used from any thread once made current there.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn check(what: &str, status: Status) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Device(format!("{what} returned error {status}")))
    }
}

fn functions(lib: &'static Library, cuda: bool) -> Result<Functions> {
    macro_rules! get {
        ($cuda:literal, $hip:literal) => {{
            let name: &str = if cuda { $cuda } else { $hip };
            // SAFETY: `Functions` declares the signatures of both headers; device pointers and
            // `void*` have the same ABI on 64-bit targets.
            unsafe {
                *lib.get(name.as_bytes())
                    .map_err(|e| Error::Device(e.to_string()))?
            }
        }};
    }
    Ok(Functions {
        init: get!("cuInit", "hipInit"),
        count: get!("cuDeviceGetCount", "hipGetDeviceCount"),
        device_name: get!("cuDeviceGetName", "hipDeviceGetName"),
        attribute: get!("cuDeviceGetAttribute", "hipDeviceGetAttribute"),
        alloc: get!("cuMemAlloc_v2", "hipMalloc"),
        free: get!("cuMemFree_v2", "hipFree"),
        write: get!("cuMemcpyHtoD_v2", "hipMemcpyHtoD"),
        // SAFETY: the signature of cuda.h.
        write_later: cuda.then(|| unsafe { lib.get(b"cuMemcpyHtoDAsync_v2").ok().map(|f| *f) }).flatten(),
        read: get!("cuMemcpyDtoH_v2", "hipMemcpyDtoH"),
        load: get!("cuModuleLoadData", "hipModuleLoadData"),
        function: get!("cuModuleGetFunction", "hipModuleGetFunction"),
        launch: get!("cuLaunchKernel", "hipModuleLaunchKernel"),
    })
}

fn cuda_library() -> Result<&'static Library> {
    dynlib::open(
        "CUDA",
        &["libcuda.so.1", "libcuda.so", "nvcuda.dll"].map(PathBuf::from),
    )
}

/// ROCm's own directory goes first: distributions also ship old copies in the default path.
fn rocm_library(key: &str, names: &[&str]) -> Result<&'static Library> {
    let root = std::env::var_os("ROCM_PATH").or_else(|| std::env::var_os("HIP_PATH"));
    let root = root.map_or_else(|| PathBuf::from("/opt/rocm"), PathBuf::from);
    let dir = root.join(if cfg!(windows) { "bin" } else { "lib" });
    let inside = names.iter().map(|n| dir.join(n));
    let candidates: Vec<PathBuf> = inside.chain(names.iter().map(PathBuf::from)).collect();
    dynlib::open(key, &candidates)
}

fn hip_library() -> Result<&'static Library> {
    rocm_library(
        "HIP",
        &[
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so",
            "amdhip64_7.dll",
            "amdhip64_6.dll",
        ],
    )
}

fn names(f: &Functions) -> Result<Vec<String>> {
    // SAFETY: plain queries with valid pointers.
    unsafe {
        check("init", (f.init)(0))?;
        let mut n = 0;
        check("device count", (f.count)(&mut n))?;
        (0..n)
            .map(|i| {
                let mut buf = [0u8; 256];
                check(
                    "device name",
                    (f.device_name)(buf.as_mut_ptr().cast(), 256, i),
                )?;
                let len = buf.iter().position(|&c| c == 0).unwrap_or(256);
                Ok(String::from_utf8_lossy(&buf[..len]).into_owned())
            })
            .collect()
    }
}

/// Names of the CUDA devices; empty without a driver.
pub fn cuda_devices() -> Vec<String> {
    cuda_library()
        .and_then(|l| names(&functions(l, true)?))
        .unwrap_or_default()
}

pub fn hip_devices() -> Vec<String> {
    hip_library()
        .and_then(|l| names(&functions(l, false)?))
        .unwrap_or_default()
}

pub fn cuda(index: usize) -> Result<Native> {
    let lib = cuda_library()?;
    let f = functions(lib, true)?;
    let name = names(&f)?
        .get(index)
        .cloned()
        .ok_or_else(|| Error::Device(format!("no CUDA device {index}")))?;
    let mut context = std::ptr::null_mut();
    // SAFETY: signatures from cuda.h.
    let set = unsafe {
        let get = |e: libloading::Error| Error::Device(e.to_string());
        type Retain = unsafe extern "system" fn(*mut *mut c_void, c_int) -> Status;
        let retain = lib
            .get::<Retain>(b"cuDevicePrimaryCtxRetain")
            .map_err(get)?;
        check(
            "cuDevicePrimaryCtxRetain",
            retain(&mut context, index as c_int),
        )?;
        *lib.get(b"cuCtxSetCurrent").map_err(get)?
    };
    let ptx = CString::new(PTX).expect("PTX is text");
    Gpu::open(
        f,
        "CUDA",
        (name, index),
        Current::Cuda { set, context },
        ptx.as_bytes_with_nul(),
        None,
    )
}

pub fn hip(index: usize) -> Result<Native> {
    let lib = hip_library()?;
    let f = functions(lib, false)?;
    let name = names(&f)?
        .get(index)
        .cloned()
        .ok_or_else(|| Error::Device(format!("no HIP device {index}")))?;
    // SAFETY: signature from hip_runtime_api.h.
    let set = unsafe {
        *lib.get(b"hipSetDevice")
            .map_err(|e| Error::Device(e.to_string()))?
    };
    let current = Current::Hip {
        set,
        device: index as c_int,
    };
    current.make()?;
    let rtc = hip_rtc(lib)?;
    let code = rtc.compile(&[HIP_BOUND])?;
    Gpu::open(f, "HIP", (name, index), current, &code, Some(rtc))
}

/// NVRTC, which only kernels from outside forja need: forja's own come as PTX.
fn nvrtc() -> Result<Rtc> {
    let names = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so", "nvrtc64_130_0.dll", "nvrtc64_120_0.dll"].map(PathBuf::from);
    let lib = dynlib::open("NVRTC", &names)?;
    let RtcCuda { create, compile, log_size, log, code_size, code } = RtcCuda::load(lib)?;
    Ok(Rtc { create, compile, log_size, log, code_size, code })
}

/// Up to ROCm 6 hipRTC is also inside the HIP library; since 7 only in its own.
fn hip_rtc(lib: &'static Library) -> Result<Rtc> {
    Rtc::load(lib).or_else(|_| {
        let names = [
            "libhiprtc.so.7",
            "libhiprtc.so.6",
            "libhiprtc.so",
            "hiprtc0700.dll",
            "hiprtc0600.dll",
        ];
        Rtc::load(rocm_library("HIPRTC", &names)?)
    })
}

/// Without it HIP assumes groups of 1024 and caps registers to fit them: the 8 x 8 product then
/// spills to scratch memory and runs 25 times slower. NVRTC has no such option.
const HIP_BOUND: &str = "--gpu-max-threads-per-block=256";

impl Current {
    fn make(&self) -> Result<()> {
        // SAFETY: a live context or a valid device index.
        unsafe {
            match self {
                Current::Cuda { set, context } => check("cuCtxSetCurrent", set(*context)),
                Current::Hip { set, device } => check("hipSetDevice", set(*device)),
            }
        }
    }
}

impl Gpu {
    fn open(
        f: Functions,
        api: &'static str,
        (name, index): (String, usize),
        current: Current,
        code: &[u8],
        rtc: Option<Rtc>,
    ) -> Result<Native> {
        current.make()?;
        let mut integrated = 0;
        // Its number in cuda.h and in hip_runtime_api.h. Without an answer it stays 0.
        let attribute = if api == "CUDA" { 18 } else { 16 };
        // SAFETY: a valid out pointer.
        unsafe { (f.attribute)(&mut integrated, attribute, index as c_int) };
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR, for kernels compiled here.
        let (mut major, mut minor) = (0, 0);
        if api == "CUDA" {
            // SAFETY: valid out pointers.
            unsafe {
                (f.attribute)(&mut major, 75, index as c_int);
                (f.attribute)(&mut minor, 76, index as c_int);
            }
        }
        let mut kernels = Vec::new();
        // SAFETY: `code` is a complete module, NUL-terminated when it is PTX.
        unsafe {
            let mut module = std::ptr::null_mut();
            check(
                "loading kernels",
                (f.load)(&mut module, code.as_ptr().cast()),
            )?;
            for k in KERNELS {
                let (mut function, symbol) = (std::ptr::null_mut(), CString::new(k).unwrap());
                check(k, (f.function)(&mut function, module, symbol.as_ptr()))?;
                kernels.push(function);
            }
        }
        Ok(Native::new(Box::new(Gpu {
            f,
            api,
            name,
            integrated: integrated != 0,
            current,
            kernels,
            custom: Mutex::new(Vec::new()),
            rtc,
            capability: major * 10 + minor,
            blas: OnceLock::new(),
        })))
    }

    /// Loads one function from a module: PTX (NUL-terminated) or a HIP code object.
    fn load_function(&self, code: &[u8], name: &str) -> Result<*mut c_void> {
        self.current.make()?;
        let (mut module, mut function) = (std::ptr::null_mut(), std::ptr::null_mut());
        let symbol = CString::new(name).map_err(|e| Error::Device(e.to_string()))?;
        // SAFETY: `code` is a complete module; modules stay loaded for the life of the device.
        unsafe {
            check("loading a kernel", (self.f.load)(&mut module, code.as_ptr().cast()))?;
            check(name, (self.f.function)(&mut function, module, symbol.as_ptr()))?;
        }
        Ok(function)
    }
}

impl Driver for Gpu {
    fn name(&self) -> String {
        format!("{} ({})", self.name, self.api)
    }
    fn load(&self, k: &Kernel) -> Result<Option<usize>> {
        let code = match (self.api, &k.ptx, &k.c) {
            ("CUDA", Some(ptx), _) => [ptx.as_bytes(), &[0]].concat(),
            ("CUDA", None, Some(c)) => {
                let Ok(rtc) = nvrtc() else { return Ok(None) };
                // The device's own target, or an older one this NVRTC knows: PTX runs on newer
                // GPUs, and NVRTC releases drop old targets as they add new ones.
                let source = custom_source(c);
                let mut targets = vec![self.capability, 75, 50];
                targets.dedup();
                let mut result = Err(Error::Device("no target".into()));
                for t in targets {
                    result = rtc.compile_source(&source, &[&format!("--gpu-architecture=compute_{t}")]);
                    if result.is_ok() {
                        break;
                    }
                }
                result?
            }
            (_, _, Some(c)) => {
                let rtc = self.rtc.as_ref().expect("HIP keeps its compiler");
                rtc.compile_source(&custom_source(c), &[HIP_BOUND])?
            }
            _ => return Ok(None),
        };
        let function = self.load_function(&code, &k.name)?;
        let mut custom = self.custom.lock().unwrap();
        custom.push(function);
        Ok(Some(KERNELS.len() + custom.len() - 1))
    }
    fn blas(&self) -> Option<&cublas::Blas> {
        if self.api != "CUDA" || self.current.make().is_err() {
            return None;
        }
        self.blas.get_or_init(|| cublas::Blas::open().ok()).as_ref()
    }
    fn group(&self) -> usize {
        GROUP
    }
    fn slow_memory(&self) -> bool {
        self.integrated
    }
    fn alloc(&self, bytes: usize) -> Result<u64> {
        self.current.make()?;
        let mut p = 0;
        // SAFETY: valid out pointer.
        check("alloc", unsafe { (self.f.alloc)(&mut p, bytes) })?;
        Ok(p)
    }
    fn free(&self, mem: u64) {
        // Failure means the context is gone, and the memory with it.
        // SAFETY: allocated above and freed once.
        let _ = self.current.make().map(|_| unsafe { (self.f.free)(mem) });
    }
    fn write(&self, mem: u64, data: &[u8]) -> Result<()> {
        self.current.make()?;
        // SAFETY: the buffer holds at least `data.len()` bytes.
        check("write", unsafe {
            match self.f.write_later {
                Some(write) => write(mem, data.as_ptr().cast(), data.len(), std::ptr::null_mut()),
                None => (self.f.write)(mem, data.as_ptr().cast(), data.len()),
            }
        })
    }
    fn read(&self, mem: u64, data: &mut [u8]) -> Result<()> {
        self.current.make()?;
        // SAFETY: as above. The copy follows all work on the default stream.
        check("read", unsafe {
            (self.f.read)(data.as_mut_ptr().cast(), mem, data.len())
        })
    }
    fn launch(&self, kernel: usize, mems: &[u64], params: &Params, groups: usize) -> Result<()> {
        self.current.make()?;
        let groups =
            c_uint::try_from(groups).map_err(|_| Error::Device("dispatch too large".into()))?;
        let mut args: Vec<*mut c_void> = mems
            .iter()
            .map(|m| m as *const u64 as *mut c_void)
            .collect();
        args.push(params as *const Params as *mut c_void);
        let null = std::ptr::null_mut();
        let function = match self.kernels.get(kernel) {
            Some(&k) => k,
            None => self.custom.lock().unwrap()[kernel - KERNELS.len()],
        };
        // SAFETY: arguments match the kernel; the driver copies them before returning.
        check("launch", unsafe {
            (self.f.launch)(
                function,
                groups,
                1,
                1,
                GROUP as c_uint,
                1,
                1,
                0,
                null,
                args.as_mut_ptr(),
                null.cast(),
            )
        })
    }
}

type Program = *mut c_void;
type Strings = *const *const c_char;

// The run-time compiler, whose interface HIP again copies from CUDA.
api!(Rtc {
    create = "hiprtcCreateProgram": unsafe extern "C" fn(*mut Program, *const c_char, *const c_char, c_int, Strings, Strings) -> Status,
    compile = "hiprtcCompileProgram": unsafe extern "C" fn(Program, c_int, Strings) -> Status,
    log_size = "hiprtcGetProgramLogSize": unsafe extern "C" fn(Program, *mut usize) -> Status,
    log = "hiprtcGetProgramLog": unsafe extern "C" fn(Program, *mut c_char) -> Status,
    code_size = "hiprtcGetCodeSize": unsafe extern "C" fn(Program, *mut usize) -> Status,
    code = "hiprtcGetCode": unsafe extern "C" fn(Program, *mut c_char) -> Status,
});

api!(RtcCuda {
    create = "nvrtcCreateProgram": unsafe extern "C" fn(*mut Program, *const c_char, *const c_char, c_int, Strings, Strings) -> Status,
    compile = "nvrtcCompileProgram": unsafe extern "C" fn(Program, c_int, Strings) -> Status,
    log_size = "nvrtcGetProgramLogSize": unsafe extern "C" fn(Program, *mut usize) -> Status,
    log = "nvrtcGetProgramLog": unsafe extern "C" fn(Program, *mut c_char) -> Status,
    code_size = "nvrtcGetPTXSize": unsafe extern "C" fn(Program, *mut usize) -> Status,
    code = "nvrtcGetPTX": unsafe extern "C" fn(Program, *mut c_char) -> Status,
});

impl Rtc {
    fn compile(&self, extra: &[&str]) -> Result<Vec<u8>> {
        self.compile_source(SOURCE, extra)
    }

    fn compile_source(&self, source: &str, extra: &[&str]) -> Result<Vec<u8>> {
        let source = CString::new(source).map_err(|e| Error::Device(e.to_string()))?;
        let options = ["-DGROUP=256", "-DSIDE=16"]
            .iter()
            .chain(extra)
            .map(|o| CString::new(*o).unwrap());
        let options: Vec<CString> = options.collect();
        let pointers: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
        let null = std::ptr::null;
        // SAFETY: NUL-terminated inputs, and output buffers of the size the library asked for.
        unsafe {
            let mut program = std::ptr::null_mut();
            check(
                "create program",
                (self.create)(
                    &mut program,
                    source.as_ptr(),
                    c"forja".as_ptr(),
                    0,
                    null(),
                    null(),
                ),
            )?;
            if (self.compile)(program, pointers.len() as c_int, pointers.as_ptr()) != 0 {
                let mut size = 0;
                check("log size", (self.log_size)(program, &mut size))?;
                let mut log = vec![0u8; size.max(1)];
                check("log", (self.log)(program, log.as_mut_ptr().cast()))?;
                return Err(Error::Device(format!(
                    "kernel compilation failed: {}",
                    String::from_utf8_lossy(&log)
                )));
            }
            let mut size = 0;
            check("code size", (self.code_size)(program, &mut size))?;
            let mut code = vec![0u8; size];
            check("code", (self.code)(program, code.as_mut_ptr().cast()))?;
            Ok(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rebuilds the embedded PTX after a change in kernels.c:
    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_ptx -- --ignored`.
    /// NVRTC 12 still targets Maxwell (compute_50); newer releases drop old GPUs.
    #[test]
    #[ignore = "writes assets/cuda/kernels.ptx; needs NVRTC"]
    fn build_ptx() {
        let rtc = nvrtc().unwrap();
        let ptx = rtc.compile(&["--gpu-architecture=compute_50"]).unwrap();
        let text = format!(
            "// kernels.c {:016x}\n{}",
            fingerprint(),
            String::from_utf8(ptx).unwrap().trim_end_matches('\0')
        );
        std::fs::write(
            concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/kernels.ptx"),
            text,
        )
        .unwrap();
    }

    /// The same for the kernels of block weights, after a change in backend/blocks.rs.
    #[test]
    #[ignore = "writes assets/cuda/blocks.ptx; needs NVRTC"]
    fn build_blocks_ptx() {
        let source = custom_source(&crate::backend::blocks::source());
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/blocks.ptx");
        std::fs::write(path, format!("// blocks.rs {:016x}\n{text}", hash(&source))).unwrap();
    }

    /// The same for the windows of half-precision convolutions, in half.rs.
    #[test]
    #[ignore = "writes assets/cuda/half.ptx; needs NVRTC"]
    fn build_half_ptx() {
        let source = half::source();
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/half.ptx");
        std::fs::write(path, format!("// half.rs {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_half_ptx_is_current() {
        let want = format!("// half.rs {:016x}", hash(&half::source()));
        assert!(half::embedded_ptx().starts_with(&want), "run build_half_ptx");
    }

    #[test]
    fn embedded_blocks_ptx_is_current() {
        let source = custom_source(&crate::backend::blocks::source());
        let want = format!("// blocks.rs {:016x}", hash(&source));
        let ptx = crate::backend::blocks::embedded_ptx();
        assert!(ptx.starts_with(&want), "run build_blocks_ptx");
    }

    /// The same for the Fourier transforms, after a change in backend/fft.rs.
    #[test]
    #[ignore = "writes assets/cuda/fft.ptx; needs NVRTC"]
    fn build_fft_ptx() {
        let source = custom_source(&crate::backend::fft::source());
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/fft.ptx");
        std::fs::write(path, format!("// fft.rs {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_fft_ptx_is_current() {
        let source = custom_source(&crate::backend::fft::source());
        let want = format!("// fft.rs {:016x}", hash(&source));
        let ptx = crate::backend::fft::embedded_ptx();
        assert!(ptx.starts_with(&want), "run build_fft_ptx");
    }

    /// FNV-1a of the source, ignoring carriage returns that git may add on Windows.
    fn fingerprint() -> u64 {
        hash(SOURCE)
    }
    fn hash(source: &str) -> u64 {
        let bytes = source.bytes().filter(|b| *b != b'\r');
        bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
        })
    }

    /// Spilled registers go to scratch memory, which made the HIP product 25 times slower. The
    /// code object metadata is MessagePack: a size of 0 is the single byte 0 after the key.
    #[test]
    fn hip_kernels_use_no_scratch() {
        if hip_devices().is_empty() {
            return;
        }
        let rtc = hip_rtc(hip_library().unwrap()).unwrap();
        // Block weights have a product and an opening kernel for each of 4 code widths.
        let blocks = custom_source(&crate::backend::blocks::source());
        let fft = custom_source(&crate::backend::fft::source());
        for (source, kernels) in [(SOURCE, KERNELS.len()), (&blocks, 8), (&fft, 11)] {
            let code = rtc.compile_source(source, &[HIP_BOUND]).unwrap();
            let key = b".private_segment_fixed_size";
            let sizes: Vec<u8> = (0..code.len().saturating_sub(key.len()))
                .filter(|&i| code[i..].starts_with(key))
                .map(|i| code[i + key.len()])
                .collect();
            assert_eq!(sizes.len(), kernels, "metadata not found");
            assert!(sizes.iter().all(|&s| s == 0), "scratch sizes {sizes:?}");
        }
    }

    #[test]
    fn embedded_ptx_is_current() {
        assert!(
            PTX.starts_with(&format!("// kernels.c {:016x}", fingerprint())),
            "run build_ptx"
        );
    }
}
