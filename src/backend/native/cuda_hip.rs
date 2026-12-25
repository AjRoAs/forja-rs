//! CUDA and HIP. HIP copies CUDA's driver API, so one table of functions covers both.
//!
//! CUDA loads PTX built from `kernels.c` in advance, so it needs only the display driver, not the
//! toolkit. AMD has no portable instruction set: HIP compiles the source at start-up with hipRTC,
//! part of the ROCm runtime.

use super::*;
use crate::backend::cache::Entry;
use crate::backend::dynlib::{self, api};
use crate::hardware::{amd_architecture, pci_address};
use libloading::Library;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::os::raw::c_float;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const PTX: &str = include_str!("../../../assets/cuda/kernels.ptx");
const GROUP: usize = 256;
/// What both compilers get for every program.
const OPTIONS: [&str; 2] = ["-DGROUP=256", "-DSIDE=16"];
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`; the next one is `_MINOR`.
const CAPABILITY_MAJOR: c_int = 75;

type Status = c_int;

/// A device that has not been opened.
#[derive(Clone)]
pub(crate) struct Found {
    pub name: String,
    pub pci: Option<String>,
    pub driver: String,
    pub architecture: String,
}

struct Functions {
    init: unsafe extern "system" fn(c_uint) -> Status,
    count: unsafe extern "system" fn(*mut c_int) -> Status,
    device_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> Status,
    device_pci: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> Status,
    version: unsafe extern "system" fn(*mut c_int) -> Status,
    attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> Status,
    alloc: unsafe extern "system" fn(*mut u64, usize) -> Status,
    free: unsafe extern "system" fn(u64) -> Status,
    memory: unsafe extern "system" fn(*mut usize, *mut usize) -> Status,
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
    sync: unsafe extern "system" fn() -> Status,
    event: unsafe extern "system" fn(*mut *mut c_void, c_uint) -> Status,
    record: unsafe extern "system" fn(*mut c_void, *mut c_void) -> Status,
    /// Milliseconds between two events.
    elapsed: unsafe extern "system" fn(*mut c_float, *mut c_void, *mut c_void) -> Status,
    drop_event: unsafe extern "system" fn(*mut c_void) -> Status,
    copy_peer: Option<CopyPeer>,
    new_stream: Option<unsafe extern "system" fn(*mut *mut c_void, c_uint) -> Status>,
    /// HIP only: `launch` in work items, with an event for the start of the kernel and one for its
    /// end.
    launch_timed: Option<LaunchTimed>,
    /// CUDA only: memory of the host that the GPU sees, its address there, and making the GPU wait
    /// for a value in it.
    hold: Option<(HostAlloc, HostAddress, WaitValue)>,
}

/// Destination and source, each an address with the context of CUDA or the device of HIP that it is
/// in, and the bytes.
#[derive(Clone, Copy)]
enum CopyPeer {
    Cuda(unsafe extern "system" fn(u64, *mut c_void, u64, *mut c_void, usize) -> Status),
    Hip(unsafe extern "system" fn(u64, c_int, u64, c_int, usize) -> Status),
}

type LaunchTimed = unsafe extern "system" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    usize,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut c_void,
    *mut c_void,
    c_uint,
) -> Status;
type HostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> Status;
type HostAddress = unsafe extern "system" fn(*mut u64, *mut c_void, c_uint) -> Status;
type WaitValue = unsafe extern "system" fn(*mut c_void, u64, c_uint, c_uint) -> Status;

/// Launches that CUDA holds back while they are timed. The start of a kernel is noted when the GPU
/// gets there, so one without other work would count the time until the program launches the kernel.
/// Held back, they run one right after another.
#[derive(Default)]
struct Hold {
    /// The word that the GPU waits for, in the host and as it sees it. Null until it is needed.
    word: usize,
    address: u64,
    /// The value that lets the last ones go.
    ticket: u32,
}

/// Launches held back at most. The driver keeps about a thousand commands, and stops the program
/// when there are more.
const HELD: u32 = 64;

/// Empty kernels in a row, to know what one takes.
const EMPTY: u32 = 9;

thread_local! {
    /// The events for the next launch of this thread on HIP.
    static EVENTS: std::cell::Cell<Option<Stamp>> = const { std::cell::Cell::new(None) };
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
    /// The modules loaded from the PTX of those kernels, by its hash: it may have several.
    modules: Mutex<HashMap<u64, usize>>,
    /// HIP's compiler, kept for those kernels, and what it compiles for: the card and the version
    /// of the runtime.
    rtc: Option<(Rtc, String)>,
    /// Seconds that two events add to the kernel between them, about 2 us of an RTX 5060 Ti: the
    /// time of an empty kernel between events, less that of one in a row of them.
    empty: Mutex<f64>,
    hold: Mutex<Hold>,
    /// Launches held back now.
    held: AtomicU32,
    /// CUDA compute capability as `major * 10 + minor`, 0 on HIP.
    capability: c_int,
    /// cuBLAS or rocBLAS, looked for once.
    blas: OnceLock<Option<Box<dyn cublas::Products>>>,
    solver: OnceLock<Option<solver::Solver>>,
    /// The same for cuDNN.
    dnn: OnceLock<Option<cudnn::Dnn>>,
    early: OnceLock<Option<early::Early>>,
}

// SAFETY: contexts and functions may be used from any thread once made current there.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn check(what: &str, status: Status) -> Result<()> {
    if status == 0 {
        Ok(())
    } else if status == 2 {
        // The same number in both APIs.
        Err(Error::OutOfMemory(format!("{what} found no free memory")))
    } else {
        Err(Error::Device(format!("{what} returned error {status}")))
    }
}


/// A function of the library with the signature that the caller asks for, which has to be that of
/// the header.
fn symbol<T: Copy>(lib: &Library, name: &str) -> Result<T> {
    // SAFETY: see above.
    unsafe { lib.get::<T>(name.as_bytes()) }
        .map(|f| *f)
        .map_err(|e| Error::Device(e.to_string()))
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
        device_pci: get!("cuDeviceGetPCIBusId", "hipDeviceGetPCIBusId"),
        version: get!("cuDriverGetVersion", "hipRuntimeGetVersion"),
        attribute: get!("cuDeviceGetAttribute", "hipDeviceGetAttribute"),
        alloc: get!("cuMemAlloc_v2", "hipMalloc"),
        free: get!("cuMemFree_v2", "hipFree"),
        memory: get!("cuMemGetInfo_v2", "hipMemGetInfo"),
        write: get!("cuMemcpyHtoD_v2", "hipMemcpyHtoD"),
        // SAFETY: the signature of cuda.h.
        write_later: cuda.then(|| unsafe { lib.get(b"cuMemcpyHtoDAsync_v2").ok().map(|f| *f) }).flatten(),
        read: get!("cuMemcpyDtoH_v2", "hipMemcpyDtoH"),
        load: get!("cuModuleLoadData", "hipModuleLoadData"),
        function: get!("cuModuleGetFunction", "hipModuleGetFunction"),
        launch: get!("cuLaunchKernel", "hipModuleLaunchKernel"),
        sync: get!("cuCtxSynchronize", "hipDeviceSynchronize"),
        event: get!("cuEventCreate", "hipEventCreateWithFlags"),
        record: get!("cuEventRecord", "hipEventRecord"),
        elapsed: get!("cuEventElapsedTime", "hipEventElapsedTime"),
        drop_event: get!("cuEventDestroy_v2", "hipEventDestroy"),
        copy_peer: match cuda {
            true => symbol(lib, "cuMemcpyPeer").ok().map(CopyPeer::Cuda),
            false => symbol(lib, "hipMemcpyPeer").ok().map(CopyPeer::Hip),
        },
        new_stream: symbol(lib, if cuda { "cuStreamCreate" } else { "hipStreamCreateWithFlags" }).ok(),
        launch_timed: if cuda { None } else { symbol(lib, "hipExtModuleLaunchKernel").ok() },
        hold: if cuda {
            let all = || {
                Ok::<_, Error>((
                    symbol(lib, "cuMemHostAlloc")?,
                    symbol(lib, "cuMemHostGetDevicePointer_v2")?,
                    symbol(lib, "cuStreamWaitValue32_v2")?,
                ))
            };
            all().ok()
        } else {
            None
        },
    })
}

fn cuda_library() -> Result<&'static Library> {
    dynlib::open(
        "CUDA",
        &["libcuda.so.1", "libcuda.so", "nvcuda.dll"].map(PathBuf::from),
    )
}

/// ROCm's own directory goes first: distributions also ship old copies in the default path.
pub(super) fn rocm_library(key: &str, names: &[&str]) -> Result<&'static Library> {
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

/// The devices of one of the two APIs.
fn devices(f: &Functions, cuda: bool) -> Result<Vec<Found>> {
    // SAFETY: plain queries with valid pointers.
    unsafe {
        check("init", (f.init)(0))?;
        let (mut n, mut version) = (0, 0);
        check("device count", (f.count)(&mut n))?;
        (f.version)(&mut version);
        (0..n)
            .map(|i| {
                let text = |what: &str, ask: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> Status| {
                    let mut buf = [0u8; 256];
                    check(what, ask(buf.as_mut_ptr().cast(), 256, i))?;
                    let len = buf.iter().position(|&c| c == 0).unwrap_or(256);
                    Ok::<_, Error>(String::from_utf8_lossy(&buf[..len]).into_owned())
                };
                let pci = text("device address", f.device_pci).ok().and_then(|t| pci_address(&t));
                let (driver, architecture) = if cuda {
                    let (mut major, mut minor) = (0, 0);
                    (f.attribute)(&mut major, CAPABILITY_MAJOR, i);
                    (f.attribute)(&mut minor, CAPABILITY_MAJOR + 1, i);
                    let driver = format!("CUDA {}.{}", version / 1000, version / 10 % 100);
                    (driver, format!("compute {major}.{minor}"))
                } else {
                    let (major, minor) = (version / 10_000_000, version / 100_000 % 100);
                    let driver = format!("HIP {major}.{minor}.{}", version % 100_000);
                    (driver, pci.as_deref().and_then(amd_architecture).unwrap_or_default())
                };
                Ok(Found {
                    name: text("device name", f.device_name)?,
                    pci,
                    driver,
                    architecture,
                })
            })
            .collect()
    }
}

/// The CUDA devices; none without a driver.
pub(crate) fn cuda_devices() -> Vec<Found> {
    cuda_library()
        .and_then(|l| devices(&functions(l, true)?, true))
        .unwrap_or_default()
}

pub(crate) fn hip_devices() -> Vec<Found> {
    hip_library()
        .and_then(|l| devices(&functions(l, false)?, false))
        .unwrap_or_default()
}

pub fn cuda(index: usize) -> Result<Native> {
    let lib = cuda_library()?;
    let f = functions(lib, true)?;
    let name = devices(&f, true)?
        .get(index)
        .map(|d| d.name.clone())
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
    let current = Current::Cuda { set, context };
    current.make()?;
    let module = f.module(ptx.as_bytes_with_nul())?;
    Gpu::open(
        f,
        "CUDA",
        (name, index),
        current,
        module,
        None,
    )
}

pub fn hip(index: usize) -> Result<Native> {
    let lib = hip_library()?;
    let f = functions(lib, false)?;
    let found = devices(&f, false)?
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
    // Without a known architecture the name of the card stands for it.
    let target = format!("{} {} {}", found.name, found.architecture, found.driver);
    let module = compiled("hip", &target, SOURCE, || rtc.compile(&[HIP_BOUND]), |code| f.module(code))?;
    Gpu::open(f, "HIP", (found.name, index), current, module, Some((rtc, target)))
}

/// Loads the program that `compile` makes from `source`, from the disk if it was made before.
fn compiled<T>(
    api: &str,
    target: &str,
    source: &str,
    compile: impl FnOnce() -> Result<Vec<u8>>,
    load: impl Fn(&[u8]) -> Result<T>,
) -> Result<T> {
    let entry = Entry::new(api, &[target, &OPTIONS.join(" "), HIP_BOUND, source]);
    // One that no longer loads is compiled again.
    if let Some(program) = entry.load().and_then(|code| load(&code).ok()) {
        return Ok(program);
    }
    let code = compile()?;
    let program = load(&code)?;
    entry.store(code);
    Ok(program)
}

impl Functions {
    /// Loads a whole program: PTX, NUL-terminated, or a HIP code object. It stays for the life of
    /// the device, which has to be current.
    fn module(&self, code: &[u8]) -> Result<*mut c_void> {
        let mut module = std::ptr::null_mut();
        // SAFETY: a valid out pointer and a complete program.
        check("loading kernels", unsafe { (self.load)(&mut module, code.as_ptr().cast()) })?;
        Ok(module)
    }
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
        module: *mut c_void,
        rtc: Option<(Rtc, String)>,
    ) -> Result<Native> {
        current.make()?;
        let mut integrated = 0;
        // Its number in cuda.h and in hip_runtime_api.h. Without an answer it stays 0.
        let attribute = if api == "CUDA" { 18 } else { 16 };
        // SAFETY: a valid out pointer.
        unsafe { (f.attribute)(&mut integrated, attribute, index as c_int) };
        let (mut major, mut minor) = (0, 0);
        if api == "CUDA" {
            // SAFETY: valid out pointers.
            unsafe {
                (f.attribute)(&mut major, CAPABILITY_MAJOR, index as c_int);
                (f.attribute)(&mut minor, CAPABILITY_MAJOR + 1, index as c_int);
            }
        }
        let mut kernels = Vec::new();
        // SAFETY: a module loaded on this device.
        unsafe {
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
            modules: Default::default(),
            rtc,
            empty: Default::default(),
            hold: Default::default(),
            held: AtomicU32::new(0),
            capability: major * 10 + minor,
            blas: OnceLock::new(),
            solver: OnceLock::new(),
            dnn: OnceLock::new(),
            early: OnceLock::new(),
        })))
    }

    /// Loads one function from a module: PTX (NUL-terminated) or a HIP code object.
    fn load_function(&self, code: &[u8], name: &str) -> Result<*mut c_void> {
        self.let_go();
        self.current.make()?;
        self.function(self.f.module(code)?, name)
    }

    fn function(&self, module: *mut c_void, name: &str) -> Result<*mut c_void> {
        self.current.make()?;
        let mut function = std::ptr::null_mut();
        let symbol = CString::new(name).map_err(|e| Error::Device(e.to_string()))?;
        // SAFETY: a module of this device.
        check(name, unsafe {
            (self.f.function)(&mut function, module, symbol.as_ptr())
        })?;
        Ok(function)
    }
}

impl Driver for Gpu {
    /// The PTX of forja comes from NVRTC 12, whose `atan2f`, `asinhf` and `acoshf` are not those of
    /// NVRTC 13.
    fn alone(&self) -> (&'static [Binary], &'static [Curve], &'static [Pair]) {
        if self.api == "CUDA" { (&[Binary::Atan2], &[Curve::Asinh, Curve::Acosh], &[]) } else { (&[], &[], &[]) }
    }
    fn name(&self) -> String {
        format!("{} ({})", self.name, self.api)
    }
    fn load(&self, k: &Kernel) -> Result<Option<usize>> {
        let load = |code: &[u8]| self.load_function(code, &k.name);
        let function = match (self.api, &k.ptx, &k.c) {
            ("CUDA", Some(ptx), _) => {
                let mut modules = lock(&self.modules);
                let key = hash(ptx);
                let module = match modules.get(&key) {
                    Some(&m) => m as *mut c_void,
                    None => {
                        self.let_go();
                        self.current.make()?;
                        let m = self.f.module(&[ptx.as_bytes(), &[0]].concat())?;
                        modules.insert(key, m as usize);
                        m
                    }
                };
                self.function(module, &k.name)?
            }
            ("CUDA", None, Some(c)) => {
                let Ok(rtc) = nvrtc() else { return Ok(None) };
                // The device's own target, or an older one this NVRTC knows: PTX runs on newer
                // GPUs, and NVRTC releases drop old targets as they add new ones.
                let source = custom_source(c);
                let mut targets = vec![self.capability, 75, 50];
                targets.dedup();
                let compile = || {
                    let mut first = None;
                    for t in targets {
                        match rtc.compile_source(&source, &[&format!("--gpu-architecture=compute_{t}")]) {
                            Ok(code) => return Ok(code),
                            // Those after it may only say that the target is too old.
                            Err(e) => first = first.or(Some(e)),
                        }
                    }
                    Err(first.expect("there is a target"))
                };
                let target = format!("compute {}", self.capability);
                compiled("cuda", &target, &source, compile, load)?
            }
            (_, _, Some(c)) => {
                let (rtc, target) = self.rtc.as_ref().expect("HIP keeps its compiler");
                let source = custom_source(c);
                compiled("hip", target, &source, || rtc.compile_source(&source, &[HIP_BOUND]), load)?
            }
            _ => return Ok(None),
        };
        let mut custom = lock(&self.custom);
        custom.push(function);
        Ok(Some(KERNELS.len() + custom.len() - 1))
    }
    fn solver(&self) -> Option<&solver::Solver> {
        if self.api != "CUDA" || self.current.make().is_err() {
            return None;
        }
        self.let_go();
        self.solver.get_or_init(solver::Solver::open).as_ref()
    }
    fn instruction(&self) -> Option<Instruction> {
        match self.api {
            "HIP" => Some(Instruction::Pairs),
            _ => (self.capability >= 80).then_some(Instruction::Tensor),
        }
    }
    fn blas(&self) -> Option<&dyn cublas::Products> {
        self.current.make().ok()?;
        let open = || -> Option<Box<dyn cublas::Products>> {
            if self.api == "CUDA" {
                return Some(Box::new(cublas::Blas::open().ok()?));
            }
            Some(Box::new(rocblas::Blas::open().ok()?))
        };
        // Opening a library waits for the GPU, which never ends while launches are held back.
        if self.blas.get().is_none() {
            self.let_go();
        }
        self.blas.get_or_init(open).as_deref()
    }
    fn dnn(&self) -> Option<&cudnn::Dnn> {
        if self.api != "CUDA" || self.current.make().is_err() {
            return None;
        }
        if self.dnn.get().is_none() {
            self.let_go();
        }
        self.dnn.get_or_init(|| cudnn::Dnn::open().ok()).as_ref()
    }
    fn marks(&self) -> bool {
        self.early().is_some()
    }
    fn mark(&self) -> Result<usize> {
        self.current.make()?;
        self.early().expect("it makes marks").mark()
    }
    fn forget(&self, parts: &early::Parts) {
        if let Some(early) = self.early() {
            early.forget(parts);
        }
    }
    fn read_parts(&self, mem: u64, parts: &early::Parts, data: &mut [u32]) -> Result<()> {
        self.let_go();
        self.current.make()?;
        self.early().expect("it made the marks").read(mem, parts, data)
    }
    fn peer(&self) -> Option<Peer> {
        self.f.copy_peer?;
        let handle = match self.current {
            Current::Cuda { context, .. } => context as usize,
            Current::Hip { device, .. } => device as usize,
        };
        Some(Peer { api: self.api, handle })
    }
    fn copy_from(&self, mem: u64, from: &dyn Driver, source: u64, bytes: usize) -> Result<bool> {
        let (Some(to), Some(peer), Some(copy)) = (self.peer(), from.peer(), self.f.copy_peer) else {
            return Ok(false);
        };
        // What the profiler holds back has to run first.
        from.flush()?;
        self.let_go();
        let status = match copy {
            // It waits for all the work of both contexts.
            CopyPeer::Cuda(copy) => {
                self.current.make()?;
                // SAFETY: live contexts and buffers of at least `bytes`.
                unsafe { copy(mem, to.handle as *mut c_void, source, peer.handle as *mut c_void, bytes) }
            }
            // HIP does not promise that.
            CopyPeer::Hip(copy) => {
                from.sync()?;
                self.sync()?;
                // SAFETY: as above, with the numbers of the devices.
                unsafe { copy(mem, to.handle as c_int, source, peer.handle as c_int, bytes) }
            }
        };
        check("copy between cards", status).map(|()| true)
    }
    fn ccl(&self) -> Option<&'static ccl::Library> {
        self.current.make().ok()?;
        ccl::Library::of(self.api)
    }
    fn stream(&self) -> Result<usize> {
        self.current.make()?;
        let create = self.f.new_stream.ok_or_else(|| Error::Device("no function for streams".into()))?;
        let mut stream = std::ptr::null_mut();
        // SAFETY: a valid out pointer. Without flags, it takes turns with the default stream.
        check("making a stream", unsafe { create(&mut stream, 0) })?;
        Ok(stream as usize)
    }
    fn group(&self) -> usize {
        GROUP
    }
    fn takes_turns(&self) -> bool {
        self.api == "CUDA"
    }
    // They have been tried on one card of 2025: older than Turing goes on with cuSOLVER, and HIP with
    // the host.
    fn factors(&self) -> bool {
        self.api == "CUDA" && !self.integrated && self.capability >= 75
    }
    fn slow_memory(&self) -> bool {
        self.integrated
    }
    fn memory(&self) -> Option<(u64, Option<u64>)> {
        self.current.make().ok()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: valid out pointers.
        let status = unsafe { (self.f.memory)(&mut free, &mut total) };
        (status == 0).then_some((total as u64, Some(free as u64)))
    }
    fn alloc(&self, bytes: usize) -> Result<u64> {
        self.let_go();
        self.current.make()?;
        let mut p = 0;
        // SAFETY: valid out pointer.
        check("alloc", unsafe { (self.f.alloc)(&mut p, bytes) })?;
        Ok(p)
    }
    fn free(&self, mem: u64) {
        self.let_go();
        // Failure means the context is gone, and the memory with it.
        // SAFETY: allocated above and freed once.
        let _ = self.current.make().map(|_| unsafe { (self.f.free)(mem) });
    }
    fn write(&self, mem: u64, data: &[u8]) -> Result<()> {
        self.let_go();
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
        self.let_go();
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
            None => lock(&self.custom)[kernel - KERNELS.len()],
        };
        if let Some(([start, end], launch)) = EVENTS.take().zip(self.f.launch_timed) {
            let items = groups
                .checked_mul(GROUP as c_uint)
                .ok_or_else(|| Error::Device("dispatch too large to time".into()))?;
            let (start, end) = (start as *mut c_void, end as *mut c_void);
            // SAFETY: as below, with events that `open_stamp` made.
            return check("launch", unsafe {
                launch(function, items, 1, 1, GROUP as c_uint, 1, 1, 0, null, args.as_mut_ptr(), null.cast(), start, end, 0)
            });
        }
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
    fn flush(&self) -> Result<()> {
        self.let_go();
        Ok(())
    }
    fn sync(&self) -> Result<()> {
        self.let_go();
        self.current.make()?;
        // SAFETY: the device is current.
        check("waiting", unsafe { (self.f.sync)() })
    }
    fn watch(&self, on: bool) -> Result<()> {
        *lock(&self.empty) = 0.0;
        // HIP gives the times of the kernel itself.
        if on && self.f.launch_timed.is_none() {
            // Of length 0, so every work item leaves at once.
            let mem = self.alloc(4)?;
            let launch = |count: u32| {
                let start = self.open_stamp(true)?;
                for _ in 0..count {
                    self.launch(UNARY, &[mem, mem], &[0; 48], 1)?;
                }
                self.close_stamp(start)
            };
            let counts = (0..HELD).map(|i| if i % 2 == 0 { 1 } else { EMPTY });
            let stamps = counts.map(launch).collect::<Result<Vec<Stamp>>>();
            let done = self.sync();
            self.free(mem);
            let stamps = stamps.and_then(|s| done.map(|()| s))?;
            let times: Vec<f64> = self.times(&stamps)?.iter().map(|t| t.1 - t.0).collect();
            let middle = |odd: usize| {
                let mut t: Vec<f64> = times.iter().skip(odd).step_by(2).copied().collect();
                t.sort_by(f64::total_cmp);
                t[t.len() / 2]
            };
            let (one, many) = (middle(0), middle(1));
            // What each one takes in a row stays in the times: a program without events pays it.
            *lock(&self.empty) = (one - (many - one) / f64::from(EMPTY - 1)).max(0.0);
        }
        Ok(())
    }
    fn open_stamp(&self, kernel: bool) -> Result<Stamp> {
        if kernel && self.f.launch_timed.is_some() {
            let stamp = [self.event(false)?, self.event(false)?];
            EVENTS.set(Some(stamp));
            return Ok(stamp);
        }
        if kernel { self.hold_back()? } else { self.let_go() }
        Ok([self.event(true)?, 0])
    }
    fn close_stamp(&self, start: Stamp) -> Result<Stamp> {
        // A launch that failed did not take them.
        EVENTS.set(None);
        if start[1] != 0 {
            return Ok(start);
        }
        Ok([start[0], self.event(true)?])
    }
    fn times(&self, stamps: &[Stamp]) -> Result<Vec<(f64, f64)>> {
        self.current.make()?;
        let between = |a: usize, b: usize| {
            let mut ms = 0.0;
            // SAFETY: events that have been recorded and waited for.
            check("event time", unsafe {
                (self.f.elapsed)(&mut ms, a as *mut c_void, b as *mut c_void)
            })?;
            Ok::<_, Error>(f64::from(ms) / 1e3)
        };
        let empty = *lock(&self.empty);
        let mut now = 0.0;
        let mut last = None;
        // From each event to the next, since the times come in `f32`.
        let times = stamps.iter().map(|&[start, end]| {
            now += last.map_or(Ok(0.0), |l| between(l, start))?;
            let from = now;
            let kernel = between(start, end)?;
            now += kernel;
            last = Some(end);
            Ok((from, from + (kernel - empty).max(0.0)))
        });
        let times = times.collect();
        for &e in stamps.as_flattened() {
            // SAFETY: made by `event` and not used again.
            unsafe { (self.f.drop_event)(e as *mut c_void) };
        }
        times
    }
}

impl Gpu {
    fn early(&self) -> Option<&early::Early> {
        let open = || cuda_library().ok().and_then(early::Early::open);
        self.early.get_or_init(|| if self.api == "CUDA" { open() } else { None }).as_ref()
    }

    /// Makes the GPU wait with what is launched from now on, until [`Gpu::let_go`] or the next
    /// time that there are enough. Whatever waits for the GPU has to let go first.
    fn hold_back(&self) -> Result<()> {
        let Some((alloc, address, wait)) = self.f.hold else { return Ok(()) };
        if self.held.load(Ordering::Acquire) >= HELD {
            self.let_go();
        }
        let mut hold = lock(&self.hold);
        if self.held.fetch_add(1, Ordering::AcqRel) > 0 {
            return Ok(());
        }
        self.current.make()?;
        let mut start = || -> Result<()> {
            // SAFETY: valid out pointers; the word lives as long as the device.
            unsafe {
                if hold.word == 0 {
                    let mut word = std::ptr::null_mut();
                    // CU_MEMHOSTALLOC_DEVICEMAP
                    check("memory of the host", alloc(&mut word, 4, 2))?;
                    word.cast::<u32>().write_volatile(0);
                    check("address of the host", address(&mut hold.address, word, 0))?;
                    hold.word = word as usize;
                }
                hold.ticket = hold.ticket.wrapping_add(1);
                // CU_STREAM_WAIT_VALUE_GEQ, on the default stream.
                check("holding launches", wait(std::ptr::null_mut(), hold.address, hold.ticket, 0))
            }
        };
        let result = start();
        if result.is_err() {
            self.held.store(0, Ordering::Release);
        }
        result
    }

    /// Lets the GPU run what [`Gpu::hold_back`] kept.
    fn let_go(&self) {
        if self.held.load(Ordering::Acquire) == 0 {
            return;
        }
        let hold = lock(&self.hold);
        if self.held.swap(0, Ordering::AcqRel) > 0 && hold.word != 0 {
            // SAFETY: a word allocated by `hold_back`, which the GPU only reads.
            unsafe { (hold.word as *mut u32).write_volatile(hold.ticket) };
        }
    }

    /// An event, which with `record` the GPU reaches after what has been launched.
    fn event(&self, record: bool) -> Result<usize> {
        self.current.make()?;
        let mut e = std::ptr::null_mut();
        // SAFETY: a valid out pointer, and the default stream, where every launch goes.
        unsafe {
            check("making an event", (self.f.event)(&mut e, 0))?;
            if record {
                check("recording an event", (self.f.record)(e, std::ptr::null_mut()))?;
            }
        }
        Ok(e as usize)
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
        let options = OPTIONS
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

/// PTX of a whole program for the oldest cards.
#[cfg(test)]
pub(super) fn ptx(source: &str) -> Result<String> {
    ptx_for(50, source)
}

/// The same for GPUs from the compute capability `target / 10` on.
#[cfg(test)]
pub(super) fn ptx_for(target: usize, source: &str) -> Result<String> {
    let ptx = nvrtc()?.compile_source(source, &[&format!("--gpu-architecture=compute_{target}")])?;
    let text = String::from_utf8(ptx).map_err(|e| Error::Device(e.to_string()))?;
    Ok(text.trim_end_matches('\0').into())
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

    /// The files with a module for each kernel, and what is in them: names and sources.
    fn parted() -> [(&'static str, &'static [&'static str], &'static [String]); 3] {
        [
            ("curves", &curve::native::NAMES, curve::native::sources()),
            ("choices", &choice::native::NAMES, choice::native::sources()),
            ("halves", &halves::native::NAMES, halves::native::sources()),
        ]
    }

    fn parted_mark(sources: &[String]) -> String {
        let all: String = sources.iter().map(|c| custom_source(c)).collect();
        format!("// made from {:016x}\n", hash(&all))
    }

    /// The same for native/aggregate.c, whose kernels are compiled apart.
    #[test]
    #[ignore = "writes assets/cuda/aggregate.ptx; needs NVRTC"]
    fn build_aggregate_ptx() {
        build_many("aggregate", super::super::aggregate::tests::sources());
    }
    #[test]
    #[ignore = "writes assets/cuda/norms.ptx; needs NVRTC"]
    fn build_norms_ptx() {
        build_many("norms", super::super::norms::tests::sources());
    }
    fn build_many(file: &str, sources: Vec<(String, String)>) {
        let rtc = nvrtc().unwrap();
        let mut all = super::super::aggregate::tests::heading(&format!("{file}.c"), &sources);
        for (name, source) in sources {
            let ptx = rtc.compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
            let text = String::from_utf8(ptx).unwrap();
            // Without comments and empty lines, which are a tenth of it.
            let lines = text.trim_end_matches('\0').lines().filter(|l| !l.is_empty() && !l.starts_with("//"));
            all += &format!("//# {name}\n");
            lines.for_each(|l| all += &format!("{l}\n"));
        }
        std::fs::write(format!("{}/assets/cuda/{file}.ptx", env!("CARGO_MANIFEST_DIR")), all).unwrap();
    }

    /// The same for the kernels of backend/curve.rs, backend/choice.rs and backend/halves.rs.
    #[test]
    #[ignore = "writes assets/cuda/curves.ptx, choices.ptx and halves.ptx; needs NVRTC"]
    fn build_parted_ptx() {
        let rtc = nvrtc().unwrap();
        for (file, names, sources) in parted() {
            let mut text = parted_mark(sources);
            for (name, c) in names.iter().zip(sources) {
                let ptx = rtc.compile_source(&custom_source(c), &["--gpu-architecture=compute_50"]).unwrap();
                let ptx = String::from_utf8(ptx).unwrap();
                text += &format!("// kernel {name}\n{}\n", ptx.trim_end_matches('\0').trim_end());
            }
            let path = format!("{}/assets/cuda/{file}.ptx", env!("CARGO_MANIFEST_DIR"));
            std::fs::write(path, text).unwrap();
        }
    }

    #[test]
    fn parted_ptx_matches_its_source() {
        let files = [
            include_str!("../../../assets/cuda/curves.ptx"),
            include_str!("../../../assets/cuda/choices.ptx"),
            include_str!("../../../assets/cuda/halves.ptx"),
        ];
        for (ptx, (file, _, sources)) in files.iter().zip(parted()) {
            assert!(ptx.starts_with(&parted_mark(sources)), "{file}: run the test build_parted_ptx");
        }
    }

    #[test]
    #[ignore = "writes assets/cuda/flags.ptx; needs NVRTC"]
    fn build_flags_ptx() {
        let source = custom_source(crate::backend::flags::source());
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/flags.ptx");
        std::fs::write(path, format!("// flags {:016x}\n{}", hash(&source), text.trim_end_matches('\0'))).unwrap();
    }
    #[test]
    fn flags_ptx_matches_source() {
        let want = format!("// flags {:016x}\n", hash(&custom_source(crate::backend::flags::source())));
        assert!(crate::backend::flags::embedded_ptx().starts_with(&want), "run build_flags_ptx");
    }

    /// The same for convolutions, pooling and resizing, after a change in conv.c.
    #[test]
    #[ignore = "writes assets/cuda/conv.ptx; needs NVRTC"]
    fn build_conv_ptx() {
        let source = conv::source();
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/conv.ptx");
        std::fs::write(path, format!("// conv.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_conv_ptx_is_current() {
        let want = format!("// conv.c {:016x}", hash(&conv::source()));
        assert!(conv::embedded_ptx().starts_with(&want), "run build_conv_ptx");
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

    /// The same for the losses, after a change in paired.c.
    #[test]
    #[ignore = "writes assets/cuda/paired.ptx; needs NVRTC"]
    fn build_paired_ptx() {
        let source = custom_source(crate::backend::paired::SOURCE);
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/paired.ptx");
        std::fs::write(path, format!("// paired.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_paired_ptx_is_current() {
        let want = format!("// paired.c {:016x}", hash(&custom_source(crate::backend::paired::SOURCE)));
        assert!(crate::backend::paired::PTX.starts_with(&want), "run build_paired_ptx");
    }

    /// The same for the optimizers, after a change in optimize.c.
    #[test]
    #[ignore = "writes assets/cuda/optimize.ptx; needs NVRTC"]
    fn build_optimize_ptx() {
        let source = custom_source(crate::backend::optimize::SOURCE);
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/optimize.ptx");
        std::fs::write(path, format!("// optimize.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_optimize_ptx_is_current() {
        let want = format!("// optimize.c {:016x}", hash(&custom_source(crate::backend::optimize::SOURCE)));
        assert!(crate::backend::optimize::PTX.starts_with(&want), "run build_optimize_ptx");
    }

    /// The same for the kernel that measures the peak of a device, in profile/peaks.rs.
    #[test]
    #[ignore = "writes assets/cuda/peaks.ptx; needs NVRTC"]
    fn build_peaks_ptx() {
        let source = custom_source(crate::profile::peak_source().0);
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/peaks.ptx");
        std::fs::write(path, format!("// peaks.rs {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_peaks_ptx_is_current() {
        let (source, ptx) = crate::profile::peak_source();
        let want = format!("// peaks.rs {:016x}", hash(&custom_source(source)));
        assert!(ptx.starts_with(&want), "run build_peaks_ptx");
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

    /// The same for running totals and sorting, in order.c.
    #[test]
    #[ignore = "writes assets/cuda/order.ptx; needs NVRTC"]
    fn build_order_ptx() {
        let source = order::source();
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/order.ptx");
        std::fs::write(path, format!("// order.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_order_ptx_is_current() {
        let want = format!("// order.c {:016x}", hash(&order::source()));
        assert!(order::embedded_ptx().starts_with(&want), "run build_order_ptx");
    }

    #[test]
    fn embedded_half_ptx_is_current() {
        let want = format!("// half.rs {:016x}", hash(&half::source()));
        assert!(half::embedded_ptx().starts_with(&want), "run build_half_ptx");
    }

    /// The same for the products with vectors, in vector.c.
    #[test]
    #[ignore = "writes assets/cuda/vector.ptx; needs NVRTC"]
    fn build_vector_ptx() {
        let source = vector::source();
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/vector.ptx");
        std::fs::write(path, format!("// vector.rs {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_vector_ptx_is_current() {
        let want = format!("// vector.rs {:016x}", hash(&vector::source()));
        assert!(vector::embedded_ptx().starts_with(&want), "run build_vector_ptx");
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

    /// The same for losses, inverse STFT and recurrent layers, after a change in the C sources that
    /// backend/sequences.rs names.
    #[test]
    #[ignore = "writes assets/cuda/sequences.ptx; needs NVRTC"]
    fn build_sequences_ptx() {
        let source = custom_source(&crate::backend::sequences::source());
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/sequences.ptx");
        std::fs::write(path, format!("// sequences.rs {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_sequences_ptx_is_current() {
        let source = custom_source(&crate::backend::sequences::source());
        let want = format!("// sequences.rs {:016x}", hash(&source));
        let ptx = crate::backend::sequences::embedded_ptx();
        assert!(ptx.starts_with(&want), "run build_sequences_ptx");
    }

    #[test]
    fn embedded_fft_ptx_is_current() {
        let source = custom_source(&crate::backend::fft::source());
        let want = format!("// fft.rs {:016x}", hash(&source));
        let ptx = crate::backend::fft::embedded_ptx();
        assert!(ptx.starts_with(&want), "run build_fft_ptx");
    }

    /// The same for random numbers, after a change in backend/random.rs.
    #[test]
    #[ignore = "writes assets/cuda/random.ptx; needs NVRTC"]
    fn build_random_ptx() {
        let source = custom_source(&crate::backend::random::source());
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/random.ptx");
        std::fs::write(path, format!("// random.rs {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_random_ptx_is_current() {
        let source = custom_source(&crate::backend::random::source());
        let want = format!("// random.rs {:016x}", hash(&source));
        let ptx = crate::backend::random::embedded_ptx();
        assert!(ptx.starts_with(&want), "run build_random_ptx");
    }

    /// The same for the direct indexing kernels, after a change in native/movement.c.
    #[test]
    #[ignore = "writes assets/cuda/movement.ptx; needs NVRTC"]
    fn build_movement_ptx() {
        let source = custom_source(crate::backend::movement::SOURCE);
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/movement.ptx");
        std::fs::write(path, format!("// movement.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_movement_ptx_is_current() {
        let source = custom_source(crate::backend::movement::SOURCE);
        let want = format!("// movement.c {:016x}", hash(&source));
        let ptx = crate::backend::movement::embedded_ptx();
        assert!(ptx.starts_with(&want), "run build_movement_ptx");
    }

    /// The same for the kernels over windows, after a change in native/window.c.
    #[test]
    #[ignore = "writes assets/cuda/window.ptx; needs NVRTC"]
    fn build_window_ptx() {
        let source = custom_source(crate::backend::window::SOURCE);
        let ptx = nvrtc()
            .unwrap()
            .compile_source(&source, &["--gpu-architecture=compute_50"])
            .unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/window.ptx");
        std::fs::write(path, format!("// window.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_window_ptx_is_current() {
        let source = custom_source(crate::backend::window::SOURCE);
        let want = format!("// window.c {:016x}", hash(&source));
        let ptx = crate::backend::window::embedded_ptx();
        assert!(ptx.starts_with(&want), "run build_window_ptx");
    }

    fn fingerprint() -> u64 {
        hash(SOURCE)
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
        let movement = custom_source(crate::backend::movement::SOURCE);
        let window = custom_source(crate::backend::window::SOURCE);
        let convolutions = conv::source();
        // Without the macro that makes some of them.
        let count = |start: &str| convolutions.matches(start).count();
        let own = count("\nKERNEL ") - count("\nKERNEL BOUNDS name(") + count("\nDENSE(");
        let packed: Vec<String> = packed::all().map(|(_, source)| source).collect();
        let mut alone = super::super::aggregate::tests::sources();
        alone.extend(super::super::norms::tests::sources());
        let one = packed.iter().chain(alone.iter().map(|(_, source)| source)).map(|source| (&source[..], 1));
        let sequences = custom_source(&crate::backend::sequences::source());
        let shared = [
            (SOURCE, KERNELS.len()),
            (&blocks, 8),
            (&fft, 21),
            (&convolutions, own),
            (&movement, 29),
            (&window, 13),
            (&sequences, 12),
        ];
        for (source, kernels) in shared.into_iter().chain(one) {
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
