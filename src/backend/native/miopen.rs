//! Optional HIP Winograd convolutions. MIOpen's single kernel does not send the
//! transformed image and products through system memory on an integrated GPU.
//! ABI: ROCm 7.2, miopen/miopen.h, Find mode with zero workspace.
use super::*;
use crate::backend::dynlib::api;
use std::ffi::{c_int, c_void};

type Obj = *mut c_void;
type Create = unsafe extern "C" fn(*mut Obj) -> c_int;
type Destroy = unsafe extern "C" fn(Obj) -> c_int;
type Find = unsafe extern "C" fn(
    Obj,
    Obj,
    Obj,
    Obj,
    Obj,
    Obj,
    Obj,
    Obj,
    c_int,
    *mut c_int,
    *mut Perf,
    Obj,
    usize,
    bool,
) -> c_int;
type Run = unsafe extern "C" fn(
    Obj,
    *const f32,
    Obj,
    Obj,
    Obj,
    Obj,
    Obj,
    c_int,
    *const f32,
    Obj,
    Obj,
    Obj,
    usize,
) -> c_int;

/// miopenConvAlgoPerf_t. Its first field is a union of three C enums.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Perf {
    algorithm: c_int,
    time: f32,
    workspace: usize,
}

api!(Functions {
    create = "miopenCreate": Create,
    destroy = "miopenDestroy": Destroy,
    tensor = "miopenCreateTensorDescriptor": Create,
    free_tensor = "miopenDestroyTensorDescriptor": Destroy,
    shape = "miopenSet4dTensorDescriptor": unsafe extern "C" fn(Obj, c_int, c_int, c_int, c_int, c_int) -> c_int,
    conv = "miopenCreateConvolutionDescriptor": Create,
    free_conv = "miopenDestroyConvolutionDescriptor": Destroy,
    init = "miopenInitConvolutionDescriptor": unsafe extern "C" fn(Obj, c_int, c_int, c_int, c_int, c_int, c_int, c_int) -> c_int,
    attribute = "miopenSetConvolutionAttribute": unsafe extern "C" fn(Obj, c_int, c_int) -> c_int,
    room = "miopenConvolutionForwardGetWorkSpaceSize": unsafe extern "C" fn(Obj, Obj, Obj, Obj, Obj, *mut usize) -> c_int,
    mode = "miopenSetConvolutionFindMode": unsafe extern "C" fn(Obj, c_int) -> c_int,
    groups = "miopenSetConvolutionGroupCount": unsafe extern "C" fn(Obj, c_int) -> c_int,
    forward = "miopenFindConvolutionForwardAlgorithm": Find,
    input = "miopenFindConvolutionBackwardDataAlgorithm": Find,
    weights = "miopenFindConvolutionBackwardWeightsAlgorithm": Find,
    run_weights = "miopenConvolutionBackwardWeights": Run,
    run_forward = "miopenConvolutionForward": Run,
    run_input = "miopenConvolutionBackwardData": Run,
});

/// miopenSetTuningPolicy, which older versions lack.
type Tune = unsafe extern "C" fn(Obj, c_int) -> c_int;
/// Of miopenTuningPolicy_t.
const TUNE_NONE: c_int = 1;
const TUNE_SEARCH: c_int = 3;

/// Of miopenConvAlgorithm_t.
const WINOGRAD: c_int = 3;
const GEMM: c_int = 0;
const IN_PLACE: c_int = 5;

struct Object(Obj, Destroy);
impl Object {
    fn new(create: Create, destroy: Destroy) -> Option<Self> {
        let mut obj = std::ptr::null_mut();
        // SAFETY: writable out pointer; take ownership only after success.
        (unsafe { create(&mut obj) } == 0).then(|| Self(obj, destroy))
    }
}
impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: paired with its constructor, once, while the library is loaded.
        unsafe { (self.1)(self.0) };
    }
}

struct State {
    handle: Object,
    solutions: HashMap<(Convolution, Pass), bool>,
    /// Those of half precision, by whether they may round inside: the algorithm and its memory in bytes, or
    /// `None` without one.
    halves: HashMap<(Convolution, DType, bool), Option<(c_int, usize)>>,
}
// SAFETY: one handle per device, mutex-serialized, with the device current on each call.
unsafe impl Send for State {}

pub struct Dnn {
    f: Functions,
    tune: Option<Tune>,
    state: Mutex<State>,
}

impl Dnn {
    pub(super) fn open() -> Option<Self> {
        let library = cuda_hip::rocm_library("MIOPEN", &["libMIOpen.so.1", "MIOpen.dll"]).ok()?;
        let f = Functions::load(library).ok()?;
        // SAFETY: the signature in miopen.h.
        let tune = unsafe { library.get::<Tune>(b"miopenSetTuningPolicy") }.ok().map(|t| *t);
        let handle = Object::new(f.create, f.destroy)?;
        Some(Self {
            f,
            tune,
            state: Mutex::new(State {
                handle,
                solutions: HashMap::new(),
                halves: HashMap::new(),
            }),
        })
    }

    fn tensor(&self, shape: [usize; 4]) -> Option<Object> {
        self.tensor_of(DType::F32, shape)
    }

    fn tensor_of(&self, ty: DType, shape: [usize; 4]) -> Option<Object> {
        let ty = match ty {
            DType::F16 => 0,
            DType::F32 => 1,
            DType::BF16 => 5,
            _ => return None,
        };
        let t = Object::new(self.f.tensor, self.f.free_tensor)?;
        let [n, c, h, w] = shape.map(|d| d as c_int);
        // SAFETY: live descriptor, contiguous NCHW, a miopenDataType_t. Length checked by accepts.
        (unsafe { (self.f.shape)(t.0, ty, n, c, h, w) } == 0).then_some(t)
    }

    fn run(&self, c: &Convolution, pass: Pass, [a, b, out]: [u64; 3]) -> Option<()> {
        let mut state = lock(&self.state);
        let handle = state.handle.0;
        let key = (*c, pass);
        if state.solutions.get(&key) == Some(&false) {
            return None;
        }
        let f = &self.f;
        let [_, h, w] = c.size;
        let [_, oh, ow] = c.windows()?;
        let k = c.kernel[1];
        let x = self.tensor([c.n, c.c, h, w])?;
        let weight = self.tensor([c.out, c.c, k, k])?;
        let y = self.tensor([c.n, c.out, oh, ow])?;
        let conv = Object::new(f.conv, f.free_conv)?;
        let pad = (k / 2) as c_int;
        let stride = c.stride[1] as c_int;
        // SAFETY: live descriptor, cross-correlation and unit dilation;
        // MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC = 1.
        unsafe {
            if (f.init)(conv.0, 0, pad, pad, stride, stride, 1, 1) != 0
                || (f.attribute)(conv.0, 1, 1) != 0
            {
                return None;
            }
        }
        let (find, run, [first, second, dst]) = match pass {
            Pass::Forward => (f.forward, f.run_forward, [x.0, weight.0, y.0]),
            Pass::InputGrad => (f.input, f.run_input, [y.0, weight.0, x.0]),
            Pass::WeightGrad => (f.weights, f.run_weights, [y.0, x.0, weight.0]),
        };
        let null = std::ptr::null_mut();
        // Find registers the solver on this handle. Immediate mode misses stride 2
        // when the installation lacks a precomputed solver database.
        let usable = state.solutions.entry(key).or_insert_with(|| {
            let mut perf = Perf::default();
            let mut count = 0;
            // The kernel gradient is fastest with fewer work groups than the GPU has units: 11 instead of 12 on a
            // Radeon 880M, 4.3 ms instead of 4.65. MIOpen times them all the first time and keeps the best on disk.
            let policy = |p: c_int| {
                if let Some(tune) = self.tune.filter(|_| pass == Pass::WeightGrad) {
                    // SAFETY: a live handle and a miopenTuningPolicy_t. If it fails the default stays.
                    unsafe { tune(handle, p) };
                }
            };
            policy(TUNE_SEARCH);
            // miopenConvolutionFindModeNormal: the others take a choice stored before the search existed.
            if self.tune.is_some() && pass == Pass::WeightGrad {
                // SAFETY: a live descriptor. If it fails the default mode stays.
                unsafe { (f.mode)(conv.0, 1) };
            }
            // SAFETY: live buffers matching the descriptors, one result slot. No workspace.
            let status = unsafe {
                find(
                    handle, first, a as Obj, second, b as Obj, conv.0, dst, out as Obj, 1,
                    &mut count, &mut perf, null, 0, false,
                )
            };
            policy(TUNE_NONE);
            status == 0 && count == 1 && perf.algorithm == WINOGRAD && perf.workspace == 0
        });
        if !*usable {
            return None;
        }
        // SAFETY: same descriptors and handle as Find, host scalars live through the call.
        let status = unsafe {
            run(
                handle, &1.0, first, a as Obj, second, b as Obj, conv.0, WINOGRAD, &0.0, dst,
                out as Obj, null, 0,
            )
        };
        if status != 0 {
            *usable = false;
            return None;
        }
        Some(())
    }
}

impl Dnn {
    /// A convolution with operands and result in `ty`, by whichever algorithm MIOpen times as the fastest the
    /// first time. `room` gives memory to work in, by its size in bytes. Its transforms of Winograd in `F16`
    /// lose two digits, up to 5e-4 of the magnitudes added up where the others lose 3e-7: only if `rough`.
    fn half(
        &self,
        c: &Convolution,
        (ty, rough): (DType, bool),
        [a, b, out]: [u64; 3],
        room: impl Fn(usize) -> NativeBuf,
    ) -> Option<()> {
        let mut state = lock(&self.state);
        let handle = state.handle.0;
        let key = (*c, ty, rough);
        let known = state.halves.get(&key).copied();
        if known == Some(None) {
            return None;
        }
        let f = &self.f;
        let [_, h, w] = c.size;
        let [_, oh, ow] = c.windows()?;
        let [_, kh, kw] = c.kernel;
        let x = self.tensor_of(ty, [c.n, c.c, h, w])?;
        let weight = self.tensor_of(ty, [c.out, c.c / c.groups, kh, kw])?;
        let y = self.tensor_of(ty, [c.n, c.out, oh, ow])?;
        let conv = Object::new(f.conv, f.free_conv)?;
        let int = |v: usize| v as c_int;
        let [(ph, _), (pw, _)] = [c.padding[1], c.padding[2]];
        // Not asked to be deterministic: that leaves out the kernels that read the windows in place, up to a third
        // faster. Only their gradients of the weights add with atomics; forward they repeat their bits (`tests/half.rs`).
        // The mode, miopenConvolutionFindModeNormal, times them all: others only return the first one, which may be
        // Winograd's.
        // SAFETY: live descriptor, cross-correlation.
        unsafe {
            let [sh, sw, dh, dw] = [c.stride[1], c.stride[2], c.dilation[1], c.dilation[2]].map(int);
            if (f.init)(conv.0, 0, int(ph), int(pw), sh, sw, dh, dw) != 0
                || (f.groups)(conv.0, int(c.groups)) != 0
                || (f.mode)(conv.0, 1) != 0
            {
                return None;
            }
        }
        let null: Obj = std::ptr::null_mut();
        let (x_at, w_at, y_at) = (a as Obj, b as Obj, out as Obj);
        let found = known.flatten().or_else(|| {
            let mut most = 0;
            // SAFETY: live descriptors and a writable size.
            if unsafe { (f.room)(handle, weight.0, x.0, conv.0, y.0, &mut most) } != 0 {
                return None;
            }
            let work = (most > 0).then(|| room(most));
            let work = work.as_ref().map_or(null, |m| m.mem as Obj);
            let (mut perf, mut count) = ([Perf::default(); 16], 0);
            // SAFETY: live buffers matching the descriptors, 16 result slots, and the memory asked for.
            let status = unsafe {
                (f.forward)(
                    handle, x.0, x_at, weight.0, w_at, conv.0, y.0, y_at, 16, &mut count, perf.as_mut_ptr(), work, most, false,
                )
            };
            if status != 0 {
                return None;
            }
            // From the fastest on.
            let found = &perf[..(count.max(0) as usize).min(perf.len())];
            let known = |a: c_int| [GEMM, IN_PLACE].contains(&a) || a == WINOGRAD && (rough || ty != DType::F16);
            let fits = |p: &&Perf| p.workspace <= most && known(p.algorithm);
            found.iter().find(fits).map(|p| (p.algorithm, p.workspace))
        });
        let done = found.is_some_and(|(algorithm, bytes)| {
            let work = (bytes > 0).then(|| room(bytes));
            let work = work.as_ref().map_or(null, |m| m.mem as Obj);
            // SAFETY: same descriptors and handle as Find, host scalars live through the call.
            let status = unsafe {
                (f.run_forward)(
                    handle, &1.0, x.0, x_at, weight.0, w_at, conv.0, algorithm, &0.0, y.0, y_at, work, bytes,
                )
            };
            status == 0
        });
        state.halves.insert(key, found.filter(|_| done));
        done.then_some(())
    }
}

/// Convolutions in half precision worth the time that MIOpen takes to choose.
fn half_accepts(c: &Convolution, rough: bool) -> bool {
    c.groups == 1
        && c.size[0] == 1
        && c.kernel[0] == 1
        // The kernels of forja are faster with one axis, and with few channels unless Winograd's may round.
        && c.size[1] > 1
        && (rough || c.c >= 16)
        && c.padding[0] == (0, 0)
        && c.padding.iter().all(|p| p.0 == p.1)
        && c.lens().into_iter().all(|n| n > 0 && n <= i32::MAX as usize)
        && c.products() >= 1 << 28
}

fn accepts(c: &Convolution, pass: Pass) -> bool {
    let k = c.kernel[1];
    let shape = match (k, c.stride) {
        (3, [1, 1, 1]) => c.c.min(c.out) >= 64 && c.c.max(c.out) <= 384,
        (5, [1, 1, 1]) => c.c.min(c.out) >= 64,
        (7, [1, 2, 2]) => c.c == 3 && pass == Pass::Forward,
        _ => false,
    };
    shape
        && (pass != Pass::WeightGrad || k == 3)
        && c.groups == 1
        && c.size[0] == 1
        && c.kernel == [1, k, k]
        && c.dilation == [1; 3]
        && c.padding == [(0, 0), (k / 2, k / 2), (k / 2, k / 2)]
        && c.lens().into_iter().all(|n| n <= i32::MAX as usize)
        && c.products() >= 1 << 28
}

impl Native {
    /// [`Backend::conv`] forward with operands and result in `F16` or `BF16`.
    pub(super) fn miopen_half(&self, a: &Buf, b: &Buf, ty: DType, c: &Convolution) -> Option<Buf> {
        let rough = self.0.rough.load(Ordering::Relaxed);
        if !half_accepts(c, rough) {
            return None;
        }
        let dnn = self.0.driver.miopen()?;
        let out = self.alloc(ty.words(c.lens()[2]));
        let launch = || {
            self.0.driver.flush()?;
            Ok(dnn.half(c, (ty, rough), [raw(a), raw(b), out.mem], |bytes| self.alloc(bytes.div_ceil(4))))
        };
        self.check("MIOpen", self.timed(false, || "MIOpen convolution".into(), launch))?;
        Some(Arc::new(out))
    }

    pub(super) fn miopen_pass(&self, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
        if !self.0.driver.slow_memory()
            || !accepts(c, pass)
            || std::env::var_os("FORJA_WINOGRAD").is_some_and(|v| v == "0")
        {
            return None;
        }
        let dnn = self.0.driver.miopen()?;
        let [image, kernel, result] = c.lens();
        let out = self.alloc(match pass {
            Pass::Forward => result,
            Pass::InputGrad => image,
            Pass::WeightGrad => kernel,
        });
        let launch = || {
            self.0.driver.flush()?;
            Ok(dnn.run(c, pass, [raw(a), raw(b), out.mem]))
        };
        self.check(
            "MIOpen",
            self.timed(false, || "MIOpen Winograd".into(), launch),
        )?;
        Some(Arc::new(out))
    }
}
