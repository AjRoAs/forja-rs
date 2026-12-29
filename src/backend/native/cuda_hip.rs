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
/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
const CORES: c_int = 16;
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
    hold: Option<HoldBack>,
}

/// Memory of the host that the GPU sees, and making the GPU wait for a value in it. CUDA also has to
/// tell the address that the GPU knows it by.
#[derive(Clone, Copy)]
enum HoldBack {
    Cuda(HostAlloc, HostAddress, WaitValue),
    Hip(HostAlloc, WaitMasked),
}

/// Destination and source, each an address with the context of CUDA or the device of HIP that it is
/// in, and the bytes.
#[derive(Clone, Copy)]
enum CopyPeer {
    Cuda(unsafe extern "system" fn(u64, *mut c_void, u64, *mut c_void, usize) -> Status),
    Hip(unsafe extern "system" fn(u64, c_int, u64, c_int, usize) -> Status),
}

type HostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> Status;
type HostAddress = unsafe extern "system" fn(*mut u64, *mut c_void, c_uint) -> Status;
type WaitValue = unsafe extern "system" fn(*mut c_void, u64, c_uint, c_uint) -> Status;
type WaitMasked = unsafe extern "system" fn(*mut c_void, u64, c_uint, c_uint, c_uint) -> Status;

/// Launches that the GPU holds back while they are timed. The start of a kernel is noted when the GPU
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

/// Launches held back at most, of all threads. The driver keeps about a thousand commands, and stops
/// the program when there are more.
const HELD: u32 = 64;

/// Empty kernels in a row, to know what one takes.
const EMPTY: u32 = 9;
/// Times that this is measured, about half a millisecond each.
const ROUNDS: usize = 8;

/// What HIP times kernels with: the GPU writes the count of its own clock before and after each one.
/// The events of HIP do not serve. It translates their times to the clock of the host again in every
/// query, and `hipEventElapsedTime` gives another answer each time for the same two events, up to
/// milliseconds away: see `scripts/hip_event_clock.c`.
struct Marks {
    /// The kernel that writes the count to an address.
    function: usize,
    /// Counts per second.
    rate: f64,
    /// Memory for [`MARKS`] counts each, while somebody is timing, and the places not in use.
    chunks: Vec<u64>,
    idle: Vec<u64>,
}

const MARKS: usize = 4096;
const MARK: &str = "extern \"C\" __global__ void mark(unsigned long long* o) { *o = wall_clock64(); }";
/// `hipDeviceAttributeCanUseStreamWaitValue` and `hipDeviceAttributeWallClockRate`, in kHz.
const CAN_WAIT: c_int = 10013;
const CLOCK_RATE: c_int = 10017;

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
    /// Its number among those of the API.
    index: c_int,
    integrated: bool,
    /// SMs of a card of NVIDIA, or 1.
    cores: usize,
    current: Current,
    kernels: Vec<*mut c_void>,
    /// Kernels from outside forja, numbered after [`KERNELS`].
    custom: Mutex<Vec<*mut c_void>>,
    /// The modules loaded from the PTX of those kernels, by its hash: it may have several.
    modules: Mutex<HashMap<u64, usize>>,
    /// HIP's compiler, kept for those kernels, and what it compiles for: the card and the version
    /// of the runtime.
    rtc: Option<(Rtc, String)>,
    /// Seconds from event to event with an empty kernel in between, and with [`EMPTY`] of them: the
    /// shortest since the device was opened. See [`Gpu::time_empty`].
    empty: Mutex<Option<[f64; 2]>>,
    hold: Mutex<Hold>,
    /// Launches since the GPU was told to hold back, counting that as one. 0 while it does not.
    held: AtomicU32,
    /// Threads inside a call that may wait for the GPU, during which nothing is held back.
    waiting: AtomicU32,
    /// HIP only, from the first profile on.
    marks: Mutex<Option<Marks>>,
    /// CUDA compute capability as `major * 10 + minor`, 0 on HIP.
    capability: c_int,
    /// cuBLAS or rocBLAS, looked for once.
    blas: OnceLock<Option<Box<dyn cublas::Products>>>,
    solver: OnceLock<Option<solver::Solver>>,
    /// The same for cuDNN.
    dnn: OnceLock<Option<cudnn::Dnn>>,
    miopen: OnceLock<Option<miopen::Dnn>>,
    early: OnceLock<Option<early::Early>>,
    staged: OnceLock<Option<staged::Staged>>,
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
        hold: {
            let all = || match cuda {
                true => Ok::<_, Error>(HoldBack::Cuda(
                    symbol(lib, "cuMemHostAlloc")?,
                    symbol(lib, "cuMemHostGetDevicePointer_v2")?,
                    symbol(lib, "cuStreamWaitValue32_v2")?,
                )),
                false => Ok(HoldBack::Hip(
                    symbol(lib, "hipExtMallocWithFlags")?,
                    symbol(lib, "hipStreamWaitValue32")?,
                )),
            };
            all().ok()
        },
    })
}

fn cuda_library() -> Result<&'static Library> {
    dynlib::open(
        "CUDA",
        &["libcuda.so.1", "libcuda.so", "nvcuda.dll"].map(PathBuf::from),
    )
}

/// Where ROCm is, if it is installed.
pub(super) fn rocm_root() -> PathBuf {
    let root = std::env::var_os("ROCM_PATH").or_else(|| std::env::var_os("HIP_PATH"));
    root.map_or_else(|| PathBuf::from("/opt/rocm"), PathBuf::from)
}

/// The directory with the ROCm libraries. All come from it: kernels that a newer rocBLAS carries do not run on
/// the HIP of an older ROCm, which ends the process, and both may be installed at once. The one with rocBLAS
/// goes first; newer packages keep it one directory down.
fn rocm_directory() -> Option<&'static PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    let find = || {
        if let Some(own) = std::env::var_os("FORJA_HIP_LIB") {
            return PathBuf::from(own).parent().filter(|d| d.is_dir()).map(Into::into);
        }
        let root = rocm_root();
        let has = |dir: &PathBuf, part: &str| {
            let files = std::fs::read_dir(dir).into_iter().flatten().flatten();
            files.into_iter().any(|f| f.file_name().to_string_lossy().contains(part))
        };
        let dirs = if cfg!(windows) { ["bin", "core/bin"] } else { ["lib", "core/lib"] }.map(|d| root.join(d));
        let mut whole: Vec<PathBuf> = dirs.into_iter().filter(|d| has(d, "amdhip64")).collect();
        whole.sort_by_key(|d| !has(d, "rocblas"));
        let dir = whole.into_iter().next()?;
        // `LD_LIBRARY_PATH` may lead HIP to those of another version. Once loaded, these are the ones it gets.
        #[cfg(target_os = "linux")]
        for (key, name) in [("HSA", "libhsa-runtime64.so.1"), ("COMGR", "libamd_comgr.so.3")] {
            let _ = dynlib::open(key, &[dir.join(name)]);
        }
        Some(dir)
    };
    FOUND.get_or_init(find).as_ref()
}

/// ROCm's own directory goes first: distributions also ship old copies in the default path.
pub(super) fn rocm_library(key: &str, names: &[&str]) -> Result<&'static Library> {
    let names = names.iter().map(PathBuf::from);
    let candidates: Vec<PathBuf> = match rocm_directory() {
        Some(dir) => names.map(|n| dir.join(n)).collect(),
        None => names.collect(),
    };
    dynlib::open(key, &candidates)
}

fn hip_library() -> Result<&'static Library> {
    let library = rocm_library(
        "HIP",
        &[
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so",
            "amdhip64_7.dll",
            "amdhip64_6.dll",
        ],
    )?;
    #[cfg(target_os = "linux")]
    variables::settle();
    // Now, although few programs need it (3 ms and 9 MB): opened once HIP is in use, joining a group ends the
    // process inside HIP. See `scripts/rccl_late.c`.
    ccl::Library::of("HIP");
    Ok(library)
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

/// Whether HIP finds the compiler of its kernels. On Windows the driver brings HIP without it.
pub(crate) fn hip_compiles() -> bool {
    hip_library().and_then(hip_rtc).is_ok()
}

/// The NVIDIA card number `index` through CUDA, whose driver is loaded now. Fails without it.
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

/// The AMD card number `index` through HIP. Fails without ROCm's libraries.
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
    let source = for_hip(SOURCE);
    let module = compiled("hip", &target, &source, || rtc.compile_source(&source, &[HIP_BOUND]), |code| f.module(code))?;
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
        let mut names = ["libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"].map(String::from).to_vec();
        // On Windows the name has the minor version too: HIP 7.2 brings `hiprtc0702.dll`.
        names.extend([7, 6].iter().flat_map(|major| (0..20).rev().map(move |minor| format!("hiprtc{major:02}{minor:02}.dll"))));
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        Rtc::load(rocm_library("HIPRTC", &names)?)
    })
}

/// Without it HIP assumes groups of 1024 and caps registers to fit them: the 8 x 8 product then
/// spills to scratch memory and runs 25 times slower. NVRTC has no such option.
const HIP_BOUND: &str = "--gpu-max-threads-per-block=256";

/// A program for HIP, with forja's own `powf` and `logf` if it uses them.
fn for_hip(source: &str) -> String {
    let pow = if source.contains("F(pow)") { include_str!("hip_pow.c") } else { "" };
    let log = if source.contains("F(log)") { include_str!("hip_log.c") } else { "" };
    format!("{pow}{log}{source}")
}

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
        mut f: Functions,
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
        let (mut major, mut minor, mut cores) = (0, 0, 0);
        if api == "CUDA" {
            // SAFETY: valid out pointers.
            unsafe {
                (f.attribute)(&mut major, CAPABILITY_MAJOR, index as c_int);
                (f.attribute)(&mut minor, CAPABILITY_MAJOR + 1, index as c_int);
                (f.attribute)(&mut cores, CORES, index as c_int);
            }
        }
        if api == "HIP" {
            let mut can = 0;
            // SAFETY: a valid out pointer. An older HIP does not know the question.
            if unsafe { (f.attribute)(&mut can, CAN_WAIT, index as c_int) } != 0 || can != 1 {
                f.hold = None;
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
            index: index as c_int,
            integrated: integrated != 0,
            cores: cores.max(1) as usize,
            current,
            kernels,
            custom: Mutex::new(Vec::new()),
            modules: Default::default(),
            rtc,
            empty: Default::default(),
            hold: Default::default(),
            held: AtomicU32::new(0),
            waiting: AtomicU32::new(0),
            marks: Default::default(),
            capability: major * 10 + minor,
            blas: OnceLock::new(),
            solver: OnceLock::new(),
            dnn: OnceLock::new(),
            miopen: OnceLock::new(),
            early: OnceLock::new(),
            staged: OnceLock::new(),
        })))
    }

    /// Loads one function from a module: PTX (NUL-terminated) or a HIP code object.
    fn load_function(&self, code: &[u8], name: &str) -> Result<*mut c_void> {
        let _free = self.unheld();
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
                        let _free = self.unheld();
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
                let source = for_hip(&custom_source(c));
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
        let _free = self.unheld();
        self.solver.get_or_init(solver::Solver::open).as_ref()
    }
    fn wave_matrix(&self) -> bool {
        self.rtc.as_ref().is_some_and(|(_, target)| target.contains(" gfx11"))
    }
    fn instruction(&self) -> Option<Instruction> {
        match self.api {
            "HIP" => Some(Instruction::Pairs),
            _ => (self.capability >= 80).then_some(Instruction::Tensor),
        }
    }
    fn cores(&self) -> usize {
        self.cores
    }
    fn streams(&self) -> bool {
        self.api == "CUDA" && self.capability >= 80
    }
    fn blas(&self) -> Option<&dyn cublas::Products> {
        self.current.make().ok()?;
        let open = || -> Option<Box<dyn cublas::Products>> {
            if self.api == "CUDA" {
                return Some(Box::new(cublas::Blas::open().ok()?));
            }
            Some(Box::new(rocblas::Blas::open().ok()?))
        };
        if let Some(known) = self.blas.get() {
            return known.as_deref();
        }
        let _free = self.unheld();
        self.blas.get_or_init(open).as_deref()
    }
    fn miopen(&self) -> Option<&miopen::Dnn> {
        if self.api != "HIP" || self.current.make().is_err() {
            return None;
        }
        if let Some(known) = self.miopen.get() {
            return known.as_ref();
        }
        let _free = self.unheld();
        self.miopen.get_or_init(miopen::Dnn::open).as_ref()
    }
    fn dnn(&self) -> Option<&cudnn::Dnn> {
        if self.api != "CUDA" || self.current.make().is_err() {
            return None;
        }
        if let Some(known) = self.dnn.get() {
            return known.as_ref();
        }
        let _free = self.unheld();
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
        let _free = self.unheld();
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
        let _free = (from.unheld(), self.unheld());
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
    fn address(&self) -> Option<String> {
        let mut text = [0u8; 64];
        // SAFETY: a buffer of the length that it is told.
        let status = unsafe { (self.f.device_pci)(text.as_mut_ptr().cast(), 64, self.index) };
        pci_address(std::ffi::CStr::from_bytes_until_nul(&text).ok()?.to_str().ok().filter(|_| status == 0)?)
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
    fn roomy(&self) -> bool {
        self.api == "CUDA"
    }
    fn sequences(&self) -> bool {
        true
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
    // Windows lends the memory of the host to a full card, which is then many times slower.
    fn capacity(&self) -> Option<u64> {
        let (total, _) = cfg!(windows).then(|| self.memory())??;
        Some(total)
    }
    fn alloc(&self, bytes: usize) -> Result<u64> {
        let _free = self.unheld();
        self.current.make()?;
        let mut p = 0;
        // SAFETY: valid out pointer.
        check("alloc", unsafe { (self.f.alloc)(&mut p, bytes) })?;
        Ok(p)
    }
    fn free(&self, mem: u64) {
        let _free = self.unheld();
        // Failure means the context is gone, and the memory with it.
        // SAFETY: allocated above and freed once.
        let _ = self.current.make().map(|_| unsafe { (self.f.free)(mem) });
    }
    fn write(&self, mem: u64, data: &[u8]) -> Result<()> {
        let _free = self.unheld();
        self.current.make()?;
        // SAFETY: the buffer holds at least `data.len()` bytes.
        check("write", unsafe {
            match self.f.write_later {
                Some(write) => write(mem, data.as_ptr().cast(), data.len(), std::ptr::null_mut()),
                None => (self.f.write)(mem, data.as_ptr().cast(), data.len()),
            }
        })
    }
    fn write_with(&self, mem: u64, bytes: usize, fill: Fill) -> Option<Result<()>> {
        if self.api != "CUDA" {
            return None;
        }
        let staged = self.staged.get_or_init(|| cuda_library().ok().and_then(staged::Staged::open)).as_ref()?;
        let _free = self.unheld();
        Some(self.current.make().and_then(|()| staged.write(mem, bytes, fill)))
    }
    fn read(&self, mem: u64, at: usize, data: &mut [u8]) -> Result<()> {
        let _free = self.unheld();
        self.current.make()?;
        // SAFETY: as above. The copy follows all work on the default stream.
        check("read", unsafe {
            (self.f.read)(data.as_mut_ptr().cast(), mem + at as u64, data.len())
        })
    }
    fn launch_of(&self, items: usize, kernel: usize, mems: &[u64], params: &Params, groups: usize) -> Result<()> {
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
        // SAFETY: arguments match the kernel; the driver copies them before returning.
        let done = check("launch", unsafe {
            (self.f.launch)(
                function,
                groups,
                1,
                1,
                items as c_uint,
                1,
                1,
                0,
                null,
                args.as_mut_ptr(),
                null.cast(),
            )
        });
        self.count_held();
        done
    }
    fn unheld(&self) -> Unheld<'_> {
        self.waiting.fetch_add(1, Ordering::SeqCst);
        // Always through the lock: a launch that was about to be held back did not see the count.
        self.release(&lock(&self.hold));
        Unheld(Some(&self.waiting))
    }
    fn flush(&self) -> Result<()> {
        self.let_go();
        Ok(())
    }
    fn sync(&self) -> Result<()> {
        let _free = self.unheld();
        self.current.make()?;
        // SAFETY: the device is current.
        check("waiting", unsafe { (self.f.sync)() })
    }
    fn watch(&self, on: bool) -> Result<()> {
        if self.api == "HIP" {
            self.watch_marks(on)?;
        }
        if on {
            self.time_empty()?;
        }
        Ok(())
    }
    fn open_stamp(&self, kernel: bool) -> Result<Stamp> {
        // Both now, so that nothing but the launch comes between them.
        let stamp = [self.event()?, self.event()?];
        if kernel { self.hold_back()? } else { self.let_go() }
        self.record(stamp[0])?;
        Ok(stamp)
    }
    fn close_stamp(&self, stamp: Stamp) -> Result<Stamp> {
        self.record(stamp[1]).map(|()| stamp)
    }
    fn times(&self, stamps: &[Stamp]) -> Result<Vec<(f64, f64)>> {
        // What each empty kernel takes in a row stays in the times: a program without events pays it.
        let empty = lock(&self.empty).map_or(0.0, |[one, many]| one - (many - one) / f64::from(EMPTY - 1));
        let clean = |(start, end): (f64, f64)| (start, start + (end - start - empty.max(0.0)).max(0.0));
        Ok(self.raw_times(stamps)?.into_iter().map(clean).collect())
    }
}

impl Gpu {
    /// The times with what the events add.
    fn raw_times(&self, stamps: &[Stamp]) -> Result<Vec<(f64, f64)>> {
        self.current.make()?;
        if self.api == "HIP" {
            return self.read_marks(stamps);
        }
        let between = |a: usize, b: usize| {
            let mut ms = 0.0;
            // SAFETY: events that have been recorded and waited for.
            check("event time", unsafe {
                (self.f.elapsed)(&mut ms, a as *mut c_void, b as *mut c_void)
            })?;
            Ok::<_, Error>(f64::from(ms) / 1e3)
        };
        let mut now = 0.0;
        let mut last = None;
        // From each event to the next, since the times come in `f32`.
        let times = stamps.iter().map(|&[start, end]| {
            now += last.map_or(Ok(0.0), |l| between(l, start))?;
            let from = now;
            now += between(start, end)?;
            last = Some(end);
            Ok((from, now))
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
    /// Measures what events add to the time of a kernel, about 2.6 us of an RTX 5060 Ti. Other threads
    /// and programs that use the GPU make samples longer, up to ten times. Taking too much away would
    /// leave the shortest kernels without any time, so it keeps the round that they disturbed least, for
    /// as long as the device is open. In each round the one in the middle: the lowest are half as long.
    /// Windows leaves tens of us between most launches, even held back, so there one of the lowest.
    fn time_empty(&self) -> Result<()> {
        // Of length 0, so every work item leaves at once.
        let mem = self.alloc(4)?;
        let launch = |count: u32| {
            let start = self.open_stamp(true)?;
            for _ in 0..count {
                self.launch(UNARY, &[mem, mem], &[0; 48], 1)?;
            }
            self.close_stamp(start)
        };
        let known = *lock(&self.empty);
        let mut least = known.unwrap_or([f64::INFINITY; 2]);
        let mut measure = || -> Result<()> {
            for _ in 0..ROUNDS {
                let counts = (0..HELD).map(|i| if i % 2 == 0 { 1 } else { EMPTY });
                let stamps = counts.map(launch).collect::<Result<Vec<Stamp>>>();
                self.sync()?;
                let times: Vec<f64> = self.raw_times(&stamps?)?.iter().map(|t| t.1 - t.0).collect();
                for (odd, least) in least.iter_mut().enumerate() {
                    let mut t: Vec<f64> = times.iter().skip(odd).step_by(2).copied().collect();
                    t.sort_by(f64::total_cmp);
                    *least = least.min(t[t.len() / if cfg!(windows) { 10 } else { 2 }]);
                }
            }
            Ok(())
        };
        let done = measure();
        self.free(mem);
        done?;
        *lock(&self.empty) = Some(least);
        Ok(())
    }

    fn early(&self) -> Option<&early::Early> {
        let open = || cuda_library().ok().and_then(early::Early::open);
        self.early.get_or_init(|| if self.api == "CUDA" { open() } else { None }).as_ref()
    }

    /// Makes the GPU wait with what is launched from now on, until [`Gpu::let_go`] or until there is
    /// enough. Not while a thread waits for the GPU, which would wait for what is held back too, maybe
    /// with a lock of the driver that this one needs to go on. Then a kernel launched to an idle GPU
    /// counts the few microseconds of its launch.
    ///
    /// So whatever may wait for the GPU has to do it with [`Driver::unheld`].
    fn hold_back(&self) -> Result<()> {
        let Some(with) = self.f.hold else { return Ok(()) };
        let mut hold = lock(&self.hold);
        if self.waiting.load(Ordering::SeqCst) > 0 || self.held.load(Ordering::Acquire) > 0 {
            return Ok(());
        }
        self.current.make()?;
        // SAFETY: valid out pointers; the word lives as long as the device.
        unsafe {
            if hold.word == 0 {
                let (mut word, mut address) = (std::ptr::null_mut(), 0);
                match with {
                    HoldBack::Cuda(alloc, find, _) => {
                        // CU_MEMHOSTALLOC_DEVICEMAP
                        check("memory of the host", alloc(&mut word, 4, 2))?;
                        check("address of the host", find(&mut address, word, 0))?;
                    }
                    HoldBack::Hip(alloc, _) => {
                        // hipMallocSignalMemory, which has to be 8 bytes.
                        check("memory of the host", alloc(&mut word, 8, 2))?;
                        address = word as u64;
                    }
                }
                word.cast::<u32>().write_volatile(0);
                (hold.word, hold.address) = (word as usize, address);
            }
            hold.ticket = hold.ticket.wrapping_add(1);
            // On the default stream, until the word is not less than the ticket.
            let (stream, address, ticket) = (std::ptr::null_mut(), hold.address, hold.ticket);
            check(
                "holding launches",
                match with {
                    HoldBack::Cuda(.., wait) => wait(stream, address, ticket, 0),
                    HoldBack::Hip(_, wait) => wait(stream, address, ticket, 0, u32::MAX),
                },
            )?;
        }
        self.held.store(1, Ordering::Release);
        Ok(())
    }

    /// Counts a launch of any thread, and lets go when there are enough.
    fn count_held(&self) {
        let more = |n: u32| (n > 0).then_some(n + 1);
        let before = self.held.try_update(Ordering::AcqRel, Ordering::Relaxed, more);
        if before.is_ok_and(|n| n >= HELD) {
            self.let_go();
        }
    }

    /// Lets the GPU run what [`Gpu::hold_back`] kept.
    fn let_go(&self) {
        if self.held.load(Ordering::Acquire) > 0 {
            self.release(&lock(&self.hold));
        }
    }

    fn release(&self, hold: &Hold) {
        if self.held.swap(0, Ordering::AcqRel) > 0 {
            // SAFETY: a word allocated by `hold_back`, which the GPU only reads.
            unsafe { (hold.word as *mut u32).write_volatile(hold.ticket) };
        }
    }

    /// An event of CUDA, or a place for a mark on HIP.
    fn event(&self) -> Result<usize> {
        if self.api == "HIP" {
            let mut marks = lock(&self.marks);
            let marks = marks.as_mut().expect("a profile that has started");
            if marks.idle.is_empty() {
                let chunk = self.alloc(8 * MARKS)?;
                marks.chunks.push(chunk);
                marks.idle.extend((0..MARKS as u64).map(|i| chunk + 8 * i));
            }
            return Ok(marks.idle.pop().expect("just added") as usize);
        }
        self.current.make()?;
        let mut e = std::ptr::null_mut();
        // SAFETY: a valid out pointer.
        check("making an event", unsafe { (self.f.event)(&mut e, 0) })?;
        Ok(e as usize)
    }

    /// Makes the GPU note the time in `event` once it has done what has been launched.
    fn record(&self, event: usize) -> Result<()> {
        self.current.make()?;
        let null = std::ptr::null_mut();
        if self.api != "HIP" {
            // SAFETY: a live event, and the default stream, where every launch goes.
            return check("recording an event", unsafe { (self.f.record)(event as *mut c_void, null) });
        }
        let mark = lock(&self.marks).as_ref().expect("a profile that has started").function;
        let mut args = [std::ptr::from_ref(&event) as *mut c_void];
        // SAFETY: one item, which writes 8 bytes to a place in a chunk.
        check("noting the time", unsafe {
            (self.f.launch)(mark as *mut c_void, 1, 1, 1, 1, 1, 1, 0, null, args.as_mut_ptr(), null.cast())
        })
    }

    /// Gets ready for marks, or frees their memory.
    fn watch_marks(&self, on: bool) -> Result<()> {
        let mut marks = lock(&self.marks);
        if !on {
            if let Some(m) = marks.as_mut() {
                m.idle.clear();
                m.chunks.drain(..).for_each(|c| self.free(c));
            }
            return Ok(());
        }
        if marks.is_none() {
            let Current::Hip { device, .. } = self.current else { unreachable!("only HIP has marks") };
            let mut rate = 0;
            // SAFETY: a valid out pointer.
            let known = unsafe { (self.f.attribute)(&mut rate, CLOCK_RATE, device) } == 0;
            if !known || rate <= 0 {
                return Err(Error::Device("this version of ROCm does not tell the rate of the GPU's clock".into()));
            }
            let (rtc, target) = self.rtc.as_ref().expect("HIP keeps its compiler");
            let compile = || rtc.compile_source(MARK, &[HIP_BOUND]);
            let function = compiled("hip", target, MARK, compile, |code| self.load_function(code, "mark"))?;
            *marks = Some(Marks {
                function: function as usize,
                rate: f64::from(rate) * 1e3,
                chunks: Vec::new(),
                idle: Vec::new(),
            });
        }
        Ok(())
    }

    /// The times of finished marks, in seconds from the first one.
    fn read_marks(&self, stamps: &[Stamp]) -> Result<Vec<(f64, f64)>> {
        let mut marks = lock(&self.marks);
        let marks = marks.as_mut().expect("a profile that has started");
        let mut counts = Vec::new();
        for &c in &marks.chunks {
            let mut all = vec![0u64; MARKS];
            self.read(c, 0, bytemuck::cast_slice_mut(&mut all))?;
            counts.push(all);
        }
        let count = |at: usize| {
            let at = at as u64;
            let inside = |&c: &u64| (c..c + 8 * MARKS as u64).contains(&at);
            let chunk = marks.chunks.iter().position(inside).expect("a place in a chunk");
            counts[chunk][(at - marks.chunks[chunk]) as usize / 8]
        };
        let first = stamps.first().map_or(0, |s| count(s[0]));
        // Two threads may have launched theirs in another order.
        let seconds = |at: usize| count(at).wrapping_sub(first) as i64 as f64 / marks.rate;
        let times = stamps.iter().map(|&[start, end]| (seconds(start), seconds(end))).collect();
        marks.idle.extend(stamps.as_flattened().iter().map(|&s| s as u64));
        Ok(times)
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
        let ptx = rtc.compile_source(SOURCE, &["--gpu-architecture=compute_50"]).unwrap();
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
    #[test]
    #[ignore = "writes assets/cuda/recurrent.ptx; needs NVRTC"]
    fn build_recurrent_ptx() {
        build_many("recurrent", super::super::recurrent::tests::sources());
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

    /// The same for small products, after a change in small_product.c.
    #[test]
    #[ignore = "writes assets/cuda/small_product.ptx; needs NVRTC"]
    fn build_small_product_ptx() {
        let source = custom_source(crate::backend::small_product::SOURCE);
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/small_product.ptx");
        std::fs::write(path, format!("// small_product.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_small_product_ptx_is_current() {
        let want = format!("// small_product.c {:016x}", hash(&custom_source(crate::backend::small_product::SOURCE)));
        assert!(crate::backend::small_product::PTX.starts_with(&want), "run build_small_product_ptx");
    }

    /// The same for activations of several tensors, after a change in activations.c.
    #[test]
    #[ignore = "writes assets/cuda/activations.ptx; needs NVRTC"]
    fn build_activations_ptx() {
        let source = custom_source(crate::backend::activations::source());
        let ptx = nvrtc().unwrap().compile_source(&source, &["--gpu-architecture=compute_50"]).unwrap();
        let text = String::from_utf8(ptx).unwrap();
        let text = text.trim_end_matches('\0');
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/activations.ptx");
        std::fs::write(path, format!("// activations.c {:016x}\n{text}", hash(&source))).unwrap();
    }

    #[test]
    fn embedded_activations_ptx_is_current() {
        let want = format!("// activations.c {:016x}", hash(&custom_source(crate::backend::activations::source())));
        assert!(crate::backend::activations::PTX.starts_with(&want), "run build_activations_ptx");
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
        // The driver of AMD for Windows comes without hipRTC, and then no kernel can be built.
        let rtc = match hip_rtc(hip_library().unwrap()) {
            Err(_) if cfg!(windows) => return,
            rtc => rtc.unwrap(),
        };
        // Block weights have a product and an opening kernel for each of 4 code widths.
        let blocks = custom_source(&crate::backend::blocks::source());
        let fft = custom_source(&crate::backend::fft::source());
        let movement = custom_source(crate::backend::movement::SOURCE);
        let window = custom_source(crate::backend::window::SOURCE);
        let convolutions = conv::source();
        // Without the macro that makes some of them.
        let count = |start: &str| convolutions.matches(start).count();
        let own = count("\nKERNEL ") - count("\nKERNEL BOUNDS name(") + count("\nDENSE(") + count("\nSTRIPS(");
        let packed: Vec<String> = packed::all().map(|(_, source)| source).collect();
        let mut alone = super::super::aggregate::tests::sources();
        alone.extend(super::super::norms::tests::sources());
        let one = packed.iter().chain(alone.iter().map(|(_, source)| source)).map(|source| (&source[..], 1));
        let sequences = custom_source(&crate::backend::sequences::source());
        // The same generated kernels as in the PTX, except attend_tiles (excluded by __HIP__).
        let entries = |ptx: &str| {
            ptx.lines()
                .filter(|line| line.contains(".entry ") && !line.contains(".entry attend_tiles("))
                .count()
        };
        let shared = [
            (SOURCE, KERNELS.len()),
            (&blocks, 8),
            (&fft, entries(crate::backend::fft::embedded_ptx())),
            (&convolutions, own),
            (&movement, 29),
            (&window, 15),
            (&sequences, entries(crate::backend::sequences::embedded_ptx())),
        ];
        for (source, kernels) in shared.into_iter().chain(one) {
            let code = rtc.compile_source(&for_hip(source), &[HIP_BOUND]).unwrap();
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
