//! OpenCL 1.2, for GPUs from any vendor.

use super::cuda_hip::Found;
use super::*;
use crate::backend::cache::Entry;
use crate::backend::dynlib::{self, api};
use crate::hardware::amd_architecture;
use std::cell::Cell;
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
    binary = "clCreateProgramWithBinary": unsafe extern "system" fn(Handle, c_uint, *const Handle, *const usize, *const *const u8, *mut Status, *mut Status) -> Handle,
    build = "clBuildProgram": unsafe extern "system" fn(Handle, c_uint, *const Handle, *const c_char, Handle, Handle) -> Status,
    build_info = "clGetProgramBuildInfo": unsafe extern "system" fn(Handle, Handle, c_uint, usize, *mut c_void, *mut usize) -> Status,
    program_info = "clGetProgramInfo": unsafe extern "system" fn(Handle, c_uint, usize, *mut c_void, *mut usize) -> Status,
    release_program = "clReleaseProgram": unsafe extern "system" fn(Handle) -> Status,
    kernel = "clCreateKernel": unsafe extern "system" fn(Handle, *const c_char, *mut Status) -> Handle,
    set_arg = "clSetKernelArg": unsafe extern "system" fn(Handle, c_uint, usize, *const c_void) -> Status,
    run = "clEnqueueNDRangeKernel": unsafe extern "system" fn(Handle, Handle, c_uint, *const usize, *const usize, *const usize, c_uint, Handle, Handle) -> Status,
    buffer = "clCreateBuffer": unsafe extern "system" fn(Handle, u64, usize, Handle, *mut Status) -> Handle,
    release = "clReleaseMemObject": unsafe extern "system" fn(Handle) -> Status,
    read = "clEnqueueReadBuffer": unsafe extern "system" fn(Handle, Handle, c_uint, usize, usize, *mut c_void, c_uint, Handle, Handle) -> Status,
    write = "clEnqueueWriteBuffer": unsafe extern "system" fn(Handle, Handle, c_uint, usize, usize, *const c_void, c_uint, Handle, Handle) -> Status,
    flush = "clFlush": unsafe extern "system" fn(Handle) -> Status,
    finish = "clFinish": unsafe extern "system" fn(Handle) -> Status,
    event_time = "clGetEventProfilingInfo": unsafe extern "system" fn(Handle, c_uint, usize, *mut c_void, *mut usize) -> Status,
    release_event = "clReleaseEvent": unsafe extern "system" fn(Handle) -> Status,
});

const TYPE_GPU: u64 = 1 << 2;
const DEVICE_NAME: c_uint = 0x102B;
const DEVICE_VERSION: c_uint = 0x102F;
const DRIVER_VERSION: c_uint = 0x102D;
/// `cl_khr_pci_bus_info`: domain, bus, device and function.
const PCI_BUS_INFO: c_uint = 0x410F;
const MAX_WORK_GROUP_SIZE: c_uint = 0x1004;
const HOST_UNIFIED_MEMORY: c_uint = 0x1035;
const MAX_COMPUTE_UNITS: c_uint = 0x1002;
const LOCAL_MEM_SIZE: c_uint = 0x1023;
/// Bytes of local memory that a product with tiles 16 deep takes in groups of 256: two tiles of 16 rows of
/// `SPAN` values and `KT` offsets, for each operand.
/// The steps of `recurrent.c` take 37 KiB with 32 columns at a time, and 21 with 16.
const DEEP_TILES: u64 = 2 * 4 * (2 * 16 * (8 * 16 + 4) + 256);
const GLOBAL_MEM_SIZE: c_uint = 0x101F;
/// `cl_amd_device_attribute_query`: the KiB free, and those of the largest block.
const GLOBAL_FREE_MEMORY_AMD: c_uint = 0x4039;
/// `cl_nv_device_attribute_query`: the first number of the compute capability, 8 since Ampere.
const COMPUTE_CAPABILITY_MAJOR_NV: c_uint = 0x4000;
const SINGLE_FP_CONFIG: c_uint = 0x101B;
/// Bit of `SINGLE_FP_CONFIG`: division and square root can round as IEEE 754 asks.
const EXACT_DIVISION: u64 = 1 << 7;
const BUILD_LOG: c_uint = 0x1183;
const BINARY_SIZES: c_uint = 0x1165;
const BINARIES: c_uint = 0x1166;
const QUEUE_PROFILING: u64 = 1 << 1;
const COMMAND_START: c_uint = 0x1282;
const COMMAND_END: c_uint = 0x1283;
const NO_SUCH_KERNEL: Status = -46;
/// Queued launches between flushes, so the device starts before the next read.
const FLUSH_EVERY: usize = 16;

thread_local! {
    /// Whether the next command of this thread should leave its event in the second one.
    static WANTED: Cell<bool> = const { Cell::new(false) };
    static EVENT: Cell<Handle> = const { Cell::new(std::ptr::null_mut()) };
}

fn check(what: &str, status: Status) -> Result<()> {
    if status == 0 {
        Ok(())
    } else if [-4, -6, -61].contains(&status) {
        // An allocation that failed, now or when first used, or a buffer larger than any may be. With
        // -6 it is the memory of the host, but NVIDIA also says so of a context without room.
        Err(Error::OutOfMemory(format!("{what} returned OpenCL error {status}")))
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
        // Any driver may answer below, and that of AMD starts ROCm.
        #[cfg(target_os = "linux")]
        if cuda_hip::rocm_root().is_dir() {
            variables::settle();
        }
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
    // Windows gives the platforms in another order once a program has loaded Vulkan, and an id has to be the same card
    // before and after. Those that go through Direct3D 12 are last: they are the same cards again.
    if cfg!(windows) {
        out.sort_by_cached_key(|&d| {
            let pci = device_pci(cl, d);
            (device_text(cl, d, DEVICE_VERSION).contains("D3D12"), pci.is_none(), pci, device_text(cl, d, DEVICE_NAME))
        });
    }
    out
}

fn device_text(cl: &Cl, device: Handle, what: c_uint) -> String {
    let mut buf = [0u8; 1024];
    // SAFETY: a valid device and a buffer of the stated size.
    unsafe {
        (cl.device_info)(
            device,
            what,
            buf.len(),
            buf.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        )
    };
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..len]).trim().to_string()
}

fn device_pci(cl: &Cl, device: Handle) -> Option<String> {
    let mut at = [0 as c_uint; 4];
    let size = size_of_val(&at);
    // SAFETY: as above.
    let status = unsafe {
        (cl.device_info)(device, PCI_BUS_INFO, size, at.as_mut_ptr().cast(), std::ptr::null_mut())
    };
    let [domain, bus, slot, function] = at;
    (status == 0).then(|| format!("{domain:04x}:{bus:02x}:{slot:02x}.{function:x}"))
}

/// The OpenCL GPUs; none without a runtime.
pub(crate) fn opencl_devices() -> Vec<Found> {
    let found = |cl: &Cl, d: Handle| {
        let pci = device_pci(cl, d);
        Found {
            name: device_text(cl, d, DEVICE_NAME),
            architecture: pci.as_deref().and_then(amd_architecture).unwrap_or_default(),
            pci,
            driver: format!("{}, {}", device_text(cl, d, DEVICE_VERSION), device_text(cl, d, DRIVER_VERSION)),
        }
    };
    cl().map(|cl| gpus(cl).into_iter().map(|d| found(cl, d)).collect())
        .unwrap_or_default()
}

/// Queue, kernels and launches since the last flush. `clSetKernelArg` is not thread safe.
struct Queue {
    /// The one that commands go to: [`OpenCl::plain`], or one that notes their times.
    queue: Handle,
    timed: Option<Handle>,
    kernels: Vec<Handle>,
    pending: usize,
}

struct OpenCl {
    cl: &'static Cl,
    name: String,
    group: usize,
    unified: bool,
    cores: usize,
    /// Whether it has tensor cores with the instructions of [`units`].
    tensor: bool,
    roomy: bool,
    context: Handle,
    device: Handle,
    side: usize,
    plain: Handle,
    /// Where new buffers get their memory, without waiting for what the other queue has to do.
    side_queue: Handle,
    state: Mutex<Queue>,
}

// SAFETY: OpenCL objects are thread safe except kernels, which the mutex guards.
unsafe impl Send for OpenCl {}
unsafe impl Sync for OpenCl {}

/// The OpenCL device number `index`, counted over all platforms. Fails without an OpenCL driver.
pub fn opencl(index: usize) -> Result<Native> {
    open(cl()?, index)
}

fn open(cl: &'static Cl, index: usize) -> Result<Native> {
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
        let mut cores: c_uint = 0;
        (cl.device_info)(device, MAX_COMPUTE_UNITS, size_of::<c_uint>(), (&raw mut cores).cast(), null.cast());
        let mut major: c_uint = 0;
        // Only NVIDIA answers.
        (cl.device_info)(device, COMPUTE_CAPABILITY_MAJOR_NV, size_of::<c_uint>(), (&raw mut major).cast(), null.cast());
        let side = if max_group >= 256 { 16 } else { 8 };
        let context = (cl.context)(std::ptr::null(), 1, &device, null, null, &mut status);
        check("clCreateContext", status)?;
        let queue = (cl.queue)(context, device, 0, &mut status);
        check("clCreateCommandQueue", status)?;
        let side_queue = (cl.queue)(context, device, 0, &mut status);
        check("clCreateCommandQueue", status)?;
        let program = build(cl, context, device, side, SOURCE)?;
        let mut kernels = Vec::new();
        for k in KERNELS {
            let symbol = CString::new(k).unwrap();
            kernels.push((cl.kernel)(program, symbol.as_ptr(), &mut status));
            check(k, status)?;
        }
        let state = Mutex::new(Queue {
            queue,
            timed: None,
            kernels,
            pending: 0,
        });
        let name = device_text(cl, device, DEVICE_NAME);
        Ok(Native::new(Box::new(OpenCl {
            cl,
            name,
            group: side * side,
            unified: unified != 0,
            cores: (cores as usize).max(1),
            tensor: major >= 8 && max_group >= 256,
            roomy: major > 0 && max_group >= 384,
            context,
            device,
            side,
            plain: queue,
            side_queue,
            state,
        })))
    }
}

/// The local memory that a work group may take.
fn local_bytes(cl: &Cl, device: Handle) -> u64 {
    let mut local = 0u64;
    // SAFETY: a live device, and as many bytes as the answer has. Without one it stays 0.
    unsafe {
        (cl.device_info)(device, LOCAL_MEM_SIZE, size_of::<u64>(), (&raw mut local).cast(), std::ptr::null_mut())
    };
    local
}

/// Compiles a program for one device, or takes it from the disk if it was compiled before.
fn build(cl: &Cl, context: Handle, device: Handle, side: usize, source: &str) -> Result<Handle> {
    let null: Handle = std::ptr::null_mut();
    let mut status = 0;
    // SAFETY: valid handles; the source pointer and length describe one string.
    unsafe {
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
        // AMD has 32 KiB and builds the deep ones all the same: launching them fails.
        let shallow = (side == 16 && local_bytes(cl, device) < DEEP_TILES).then(|| {
            source.replace("#define BK 16\n", "#define BK 8\n").replace("#define RC_DEEP 32\n", "#define RC_DEEP 16\n")
        });
        let source = shallow.as_deref().unwrap_or(source);
        let options = format!("-cl-std=CL1.2 -DGROUP={} -DSIDE={side}{exact}", side * side);
        let [name, version, driver] =
            [DEVICE_NAME, DEVICE_VERSION, DRIVER_VERSION].map(|w| device_text(cl, device, w));
        let entry = Entry::new("opencl", &[&name, &version, &driver, &options, source]);
        let options = CString::new(options).unwrap();
        if let Some(code) = entry.load() {
            let mut loaded = 0;
            let program =
                (cl.binary)(context, 1, &device, &code.len(), &code.as_ptr(), &mut loaded, &mut status);
            if status == 0 && loaded == 0 && (cl.build)(program, 1, &device, options.as_ptr(), null, null) == 0 {
                return Ok(program);
            }
            if !program.is_null() {
                (cl.release_program)(program);
            }
        }
        let program = (cl.program)(context, 1, &source.as_ptr().cast(), &source.len(), &mut status);
        check("clCreateProgramWithSource", status)?;
        if (cl.build)(program, 1, &device, options.as_ptr(), null, null) != 0 {
            let mut len = 0;
            (cl.build_info)(program, device, BUILD_LOG, 0, null, &mut len);
            let mut log = vec![0u8; len];
            (cl.build_info)(program, device, BUILD_LOG, len, log.as_mut_ptr().cast(), null.cast());
            (cl.release_program)(program);
            let log = String::from_utf8_lossy(&log);
            let log = log.trim_matches(|c: char| c == '\0' || c.is_whitespace());
            if log.is_empty() {
                // A compiler has something to say of a wrong program.
                return Err(Error::OutOfMemory("no room to compile a kernel".into()));
            }
            return Err(Error::Device(format!("kernel compilation failed: {log}")));
        }
        // The program has one device, so there is one size and one pointer.
        let mut len = 0usize;
        let size = size_of::<usize>();
        if (cl.program_info)(program, BINARY_SIZES, size, (&raw mut len).cast(), null.cast()) == 0 && len > 0 {
            let mut code = vec![0u8; len];
            let mut to = code.as_mut_ptr();
            let size = size_of::<*mut u8>();
            if (cl.program_info)(program, BINARIES, size, (&raw mut to).cast(), null.cast()) == 0 {
                entry.store(code);
            }
        }
        Ok(program)
    }
}

/// Where a command should leave its event, if somebody wants it.
fn event_slot(event: &mut Handle) -> Handle {
    if WANTED.get() { (event as *mut Handle).cast() } else { std::ptr::null_mut() }
}

impl OpenCl {
    fn queue(&self) -> Handle {
        lock(&self.state).queue
    }

    /// Makes the driver give a new buffer its memory. That of NVIDIA otherwise waits until it sends
    /// the first launch that uses it, maybe long after `clEnqueueNDRangeKernel` returned 0. Without
    /// room it then drops that launch and those sent together with it, dozens and of any
    /// thread. Only their events tell: a read that follows returns 0 and whatever the memory had.
    fn commit(&self, mem: Handle) -> Result<()> {
        let null: Handle = std::ptr::null_mut();
        let word = 0u32;
        let touch = || {
            // SAFETY: a blocking copy into a buffer of at least a word.
            check("clEnqueueWriteBuffer", unsafe {
                (self.cl.write)(self.side_queue, mem, 1, 0, 4, (&raw const word).cast(), 0, null, null)
            })
        };
        touch().or_else(|_| {
            // What was released stays until the launches that use it end.
            self.sync()?;
            touch()
        })
    }

    /// Keeps the event of a command for [`Driver::close_stamp`].
    fn keep(&self, event: Handle) {
        if !event.is_null() {
            let old = EVENT.replace(event);
            if !old.is_null() {
                // SAFETY: an event of this thread that nobody took.
                unsafe { (self.cl.release_event)(old) };
            }
        }
    }
}

impl Driver for OpenCl {
    fn name(&self) -> String {
        format!("{} (OpenCL)", self.name)
    }
    fn group(&self) -> usize {
        self.group
    }
    // Only where they have been tried.
    fn factors(&self) -> bool {
        !self.unified && self.group == 256 && self.name.contains("NVIDIA")
    }
    fn local_bytes(&self) -> u64 {
        local_bytes(self.cl, self.device)
    }
    fn roomy(&self) -> bool {
        self.roomy && self.group == 256
    }
    fn instruction(&self) -> Option<Instruction> {
        self.tensor.then_some(Instruction::Tensor)
    }
    fn cores(&self) -> usize {
        self.cores
    }
    fn slow_memory(&self) -> bool {
        self.unified
    }
    // Its products pass sums through the memory of the group, which CUDA and HIP do in registers.
    fn packed_rows(&self) -> [usize; 2] {
        [32, 32]
    }
    fn memory(&self) -> Option<(u64, Option<u64>)> {
        let ask = |what: c_uint, out: &mut [u64]| {
            // SAFETY: a live device and a buffer of the stated size.
            let status = unsafe {
                (self.cl.device_info)(
                    self.device,
                    what,
                    size_of_val(out),
                    out.as_mut_ptr().cast(),
                    std::ptr::null_mut(),
                )
            };
            status == 0
        };
        let (mut total, mut free) = ([0], [0; 2]);
        if !ask(GLOBAL_MEM_SIZE, &mut total) {
            return None;
        }
        // The standard has no way to ask for what is free.
        let known = cfg!(target_pointer_width = "64") && ask(GLOBAL_FREE_MEMORY_AMD, &mut free);
        Some((total[0], known.then_some(free[0] << 10)))
    }
    fn load(&self, k: &Kernel) -> Result<Option<usize>> {
        let Some(c) = &k.c else { return Ok(None) };
        let program = build(self.cl, self.context, self.device, self.side, &custom_source(c))?;
        let symbol = CString::new(k.name.as_str()).map_err(|e| Error::Device(e.to_string()))?;
        let mut status = 0;
        // SAFETY: a program built above.
        let kernel = unsafe { (self.cl.kernel)(program, symbol.as_ptr(), &mut status) };
        if status != 0 {
            // SAFETY: made above, and nobody else has it.
            unsafe { (self.cl.release_program)(program) };
        }
        if status == NO_SUCH_KERNEL && c.contains(&k.name) {
            // The program compiled but the card has no room for it, and then it has no kernels.
            return Err(Error::OutOfMemory(format!("no room for the kernel {}", k.name)));
        }
        check(&k.name, status)?;
        let mut state = lock(&self.state);
        state.kernels.push(kernel);
        Ok(Some(state.kernels.len() - 1))
    }
    fn alloc(&self, bytes: usize) -> Result<u64> {
        let mut status = 0;
        // SAFETY: flag 0 is read-write device memory.
        let mem =
            unsafe { (self.cl.buffer)(self.context, 0, bytes, std::ptr::null_mut(), &mut status) };
        check("clCreateBuffer", status)?;
        self.commit(mem).inspect_err(|_| self.free(mem as u64))?;
        Ok(mem as u64)
    }
    fn free(&self, mem: u64) {
        // SAFETY: created above, released once; the runtime keeps it alive for queued commands.
        unsafe { (self.cl.release)(mem as Handle) };
    }
    fn write(&self, mem: u64, data: &[u8]) -> Result<()> {
        let null: Handle = std::ptr::null_mut();
        let mut event = null;
        // SAFETY: a blocking copy within the buffer.
        check("clEnqueueWriteBuffer", unsafe {
            (self.cl.write)(
                self.queue(),
                mem as Handle,
                1,
                0,
                data.len(),
                data.as_ptr().cast(),
                0,
                null,
                event_slot(&mut event),
            )
        })?;
        self.keep(event);
        Ok(())
    }
    fn read(&self, mem: u64, at: usize, data: &mut [u8]) -> Result<()> {
        let null: Handle = std::ptr::null_mut();
        let mut event = null;
        // SAFETY: a blocking copy within the buffer.
        check("clEnqueueReadBuffer", unsafe {
            (self.cl.read)(
                self.queue(),
                mem as Handle,
                1,
                at,
                data.len(),
                data.as_mut_ptr().cast(),
                0,
                null,
                event_slot(&mut event),
            )
        })?;
        self.keep(event);
        Ok(())
    }
    fn launch_of(&self, items: usize, kernel: usize, mems: &[u64], params: &Params, groups: usize) -> Result<()> {
        let mut state = lock(&self.state);
        let k = state.kernels[kernel];
        let null: Handle = std::ptr::null_mut();
        let mut event = null;
        let global = groups * items;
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
                state.queue,
                k,
                1,
                null.cast(),
                &global,
                &items,
                0,
                null,
                event_slot(&mut event),
            );
            check("clEnqueueNDRangeKernel", status)?;
            self.keep(event);
            state.pending += 1;
            if state.pending >= FLUSH_EVERY {
                state.pending = 0;
                check("clFlush", (self.cl.flush)(state.queue))?;
            }
        }
        Ok(())
    }
    fn addresses(&self) -> bool {
        false
    }
    // A driver may put more than that in the memory of the host.
    fn capacity(&self) -> Option<u64> {
        self.memory().map(|(total, _)| total)
    }
    fn sync(&self) -> Result<()> {
        // SAFETY: a live queue.
        check("clFinish", unsafe { (self.cl.finish)(self.queue()) })
    }
    fn flush(&self) -> Result<()> {
        // SAFETY: as above.
        check("clFlush", unsafe { (self.cl.flush)(self.queue()) })
    }
    /// Only a queue made for it notes times, and noting them costs something. Commands in the other
    /// one have to finish first, since nothing orders two queues.
    fn watch(&self, on: bool) -> Result<()> {
        let mut state = lock(&self.state);
        // SAFETY: live handles, and a status checked before the queue is used.
        unsafe {
            check("clFinish", (self.cl.finish)(state.queue))?;
            if on && state.timed.is_none() {
                let mut status = 0;
                let queue = (self.cl.queue)(self.context, self.device, QUEUE_PROFILING, &mut status);
                check("clCreateCommandQueue", status)?;
                state.timed = Some(queue);
            }
        }
        state.pending = 0;
        state.queue = state.timed.filter(|_| on).unwrap_or(self.plain);
        Ok(())
    }
    fn open_stamp(&self, _kernel: bool) -> Result<Stamp> {
        WANTED.set(true);
        Ok([0; 2])
    }
    fn close_stamp(&self, _: Stamp) -> Result<Stamp> {
        WANTED.set(false);
        Ok([EVENT.replace(std::ptr::null_mut()) as usize, 0])
    }
    fn times(&self, stamps: &[Stamp]) -> Result<Vec<(f64, f64)>> {
        let one = |&[event, _]: &Stamp| {
            let mut times = [0u64; 2];
            for (what, to) in [COMMAND_START, COMMAND_END].into_iter().zip(&mut times) {
                // SAFETY: the event of a finished command, and a result of the stated size.
                check("clGetEventProfilingInfo", unsafe {
                    let to = std::ptr::from_mut(to).cast();
                    (self.cl.event_time)(event as Handle, what, size_of::<u64>(), to, std::ptr::null_mut())
                })?;
            }
            // Subtracted as integers: the clock may count from years ago.
            Ok(times)
        };
        let times: Result<Vec<[u64; 2]>> = stamps.iter().map(one).collect();
        for &[event, _] in stamps {
            // SAFETY: not used again.
            unsafe { (self.cl.release_event)(event as Handle) };
        }
        let times = times?;
        let origin = times.first().map_or(0, |t| t[0]);
        let seconds = |t: u64| t.saturating_sub(origin) as f64 / 1e9;
        Ok(times.into_iter().map(|[a, b]| (seconds(a), seconds(b))).collect())
    }
}

#[cfg(test)]
mod tests;
