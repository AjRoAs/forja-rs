//! Convolutions and their gradients through cuDNN, NVIDIA's own library.
//!
//! It reads the windows of an image in place on the matrix units of the card, which nothing
//! outside NVIDIA's libraries can do: see [`super::cublas`]. It is optional, and opened when a
//! convolution first asks for it.
//!
//! This is its graph API, where a convolution is a graph of one operation. The older functions
//! (`cudnnConvolutionForward`) choose among fewer kernels: in half precision they took up to 4
//! times longer.

use super::*;
use crate::Error;
use crate::backend::dynlib::{self, api};
use std::collections::hash_map::Entry;
use std::ffi::{c_int, c_void};
use std::path::PathBuf;

type Object = *mut c_void;

api!(Functions {
    create = "cudnnCreate": unsafe extern "C" fn(*mut Object) -> c_int,
    describe = "cudnnBackendCreateDescriptor": unsafe extern "C" fn(c_int, *mut Object) -> c_int,
    destroy = "cudnnBackendDestroyDescriptor": unsafe extern "C" fn(Object) -> c_int,
    set = "cudnnBackendSetAttribute": unsafe extern "C" fn(Object, c_int, c_int, i64, *const c_void) -> c_int,
    get = "cudnnBackendGetAttribute":
        unsafe extern "C" fn(Object, c_int, c_int, i64, *mut i64, *mut c_void) -> c_int,
    finalize = "cudnnBackendFinalize": unsafe extern "C" fn(Object) -> c_int,
    execute = "cudnnBackendExecute": unsafe extern "C" fn(Object, Object, Object) -> c_int,
});

/// `cudnnBackendAttributeType_t`: what the elements of an attribute are.
mod kind {
    pub const HANDLE: i32 = 0;
    pub const DATA_TYPE: i32 = 1;
    pub const INT64: i32 = 3;
    pub const FLOAT: i32 = 4;
    pub const VOID_PTR: i32 = 6;
    pub const CONVOLUTION_MODE: i32 = 7;
    pub const HEURISTIC_MODE: i32 = 8;
    pub const NUMERICAL_NOTE: i32 = 11;
    pub const DESCRIPTOR: i32 = 15;
}

/// `cudnnBackendDescriptorType_t`.
mod new {
    pub const CONVOLUTION: i32 = 1;
    pub const ENGINE: i32 = 2;
    pub const ENGINE_CONFIG: i32 = 3;
    pub const HEURISTIC: i32 = 4;
    pub const PLAN: i32 = 5;
    pub const FORWARD: i32 = 10;
    pub const FILTER_GRAD: i32 = 11;
    pub const IMAGE_GRAD: i32 = 12;
    pub const GRAPH: i32 = 15;
    pub const PACK: i32 = 16;
    pub const TENSOR: i32 = 17;
}

/// `cudnnBackendAttributeName_t`.
mod attribute {
    pub const COMPUTE_TYPE: i32 = 100;
    pub const CONVOLUTION_MODE: i32 = 101;
    pub const DILATIONS: i32 = 102;
    pub const STRIDES: i32 = 103;
    pub const PADDING_AFTER: i32 = 104;
    pub const PADDING_BEFORE: i32 = 105;
    pub const AXES: i32 = 106;
    pub const HEURISTIC_MODE: i32 = 200;
    pub const HEURISTIC_GRAPH: i32 = 201;
    pub const HEURISTIC_RESULTS: i32 = 202;
    pub const CONFIG_ENGINE: i32 = 300;
    pub const PLAN_HANDLE: i32 = 400;
    pub const PLAN_CONFIG: i32 = 401;
    pub const PLAN_WORKSPACE: i32 = 402;
    /// The first one of each pass. After it come beta, the geometry, the filter, the image and the
    /// result.
    pub const FORWARD_ALPHA: i32 = 700;
    pub const IMAGE_GRAD_ALPHA: i32 = 706;
    pub const FILTER_GRAD_ALPHA: i32 = 712;
    pub const GRAPH_HANDLE: i32 = 800;
    pub const GRAPH_OPERATIONS: i32 = 801;
    pub const TENSOR_ALIGNMENT: i32 = 900;
    pub const TENSOR_TYPE: i32 = 901;
    pub const TENSOR_SIZES: i32 = 902;
    pub const TENSOR_STRIDES: i32 = 903;
    pub const TENSOR_ID: i32 = 906;
    pub const PACK_IDS: i32 = 1000;
    pub const PACK_POINTERS: i32 = 1001;
    pub const PACK_WORKSPACE: i32 = 1003;
    pub const ENGINE_GLOBAL_INDEX: i32 = 1301;
    pub const ENGINE_NUMERICAL_NOTE: i32 = 1303;
}

/// Names of the tensors of a graph: the image, the filter and the result.
const IDS: [i64; 3] = [1, 2, 3];

/// What decides how a convolution runs: its type, whether `F32` may be rounded to TF32, its
/// geometry and the pass.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    pub ty: DType,
    pub tf32: bool,
    pub shape: Convolution,
    pub pass: Pass,
}

/// An object of the library.
struct Descriptor {
    object: Object,
    destroy: unsafe extern "C" fn(Object) -> c_int,
}

impl Drop for Descriptor {
    fn drop(&mut self) {
        // SAFETY: made by `Functions::descriptor` and not used again.
        unsafe { (self.destroy)(self.object) };
    }
}

/// A convolution ready to run.
struct Plan {
    plan: Descriptor,
    /// Bytes to work in.
    memory: usize,
}

struct State {
    handle: Object,
    /// `None` for what cuDNN does not compute.
    plans: HashMap<Key, Option<Plan>>,
}

// SAFETY: a cuDNN handle may move between threads that have its context current, and the
// descriptors are plain memory.
unsafe impl Send for State {}

pub struct Dnn {
    f: Functions,
    /// A handle must not be used by two threads at once.
    state: Mutex<State>,
}

/// Plans kept. Programs whose images change size would otherwise pile them up.
const PLANS: usize = 1024;

fn check(what: &str, status: c_int) -> Result<()> {
    match status {
        0 => Ok(()),
        // CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED and its twin for the card.
        4003 | 4004 => Err(Error::OutOfMemory(format!("{what} found no memory to work in"))),
        _ => Err(Error::Device(format!("{what} returned error {status}"))),
    }
}

impl Functions {
    fn descriptor(&self, what: i32) -> Result<Descriptor> {
        let mut object = std::ptr::null_mut();
        // SAFETY: a valid out pointer.
        check("cudnnBackendCreateDescriptor", unsafe { (self.describe)(what, &mut object) })?;
        Ok(Descriptor { object, destroy: self.destroy })
    }

    /// Sets an attribute. `T` must be the C type of `kind`.
    fn set<T>(&self, d: &Descriptor, name: i32, kind: i32, values: &[T]) -> Result<()> {
        // SAFETY: the library copies as many elements as it is told.
        let status = unsafe { (self.set)(d.object, name, kind, values.len() as i64, values.as_ptr().cast()) };
        check("cudnnBackendSetAttribute", status)
    }

    /// Reads an attribute, up to what `values` has room for, and returns how many there were.
    fn get<T>(&self, d: &Descriptor, name: i32, kind: i32, values: &mut [T]) -> Result<usize> {
        let (mut count, to) = (0, values.as_mut_ptr().cast());
        // SAFETY: the library writes at most as many elements as it is told.
        let status = unsafe { (self.get)(d.object, name, kind, values.len() as i64, &mut count, to) };
        check("cudnnBackendGetAttribute", status)?;
        Ok((count.max(0) as usize).min(values.len()))
    }

    fn finalize(&self, d: Descriptor) -> Result<Descriptor> {
        // SAFETY: a live descriptor.
        check("cudnnBackendFinalize", unsafe { (self.finalize)(d.object) })?;
        Ok(d)
    }

    fn tensor(&self, id: i64, ty: c_int, sizes: &[i64]) -> Result<Descriptor> {
        let mut strides = vec![1; sizes.len()];
        for d in (0..sizes.len() - 1).rev() {
            strides[d] = strides[d + 1] * sizes[d + 1];
        }
        let d = self.descriptor(new::TENSOR)?;
        self.set(&d, attribute::TENSOR_TYPE, kind::DATA_TYPE, &[ty])?;
        self.set(&d, attribute::TENSOR_SIZES, kind::INT64, sizes)?;
        self.set(&d, attribute::TENSOR_STRIDES, kind::INT64, &strides)?;
        self.set(&d, attribute::TENSOR_ID, kind::INT64, &[id])?;
        // Bytes. The buffers of the pool start at multiples of more.
        self.set(&d, attribute::TENSOR_ALIGNMENT, kind::INT64, &[32i64])?;
        self.finalize(d)
    }

    /// The graph of a pass, or `None` for types it has no kernels for.
    fn graph(&self, handle: Object, key: &Key) -> Result<Option<Descriptor>> {
        const FLOAT: c_int = 0;
        const CROSS_CORRELATION: c_int = 1;
        let c = &key.shape;
        let Some(windows) = c.windows() else { return Ok(None) };
        let ty = match key.ty {
            DType::F32 => FLOAT,
            DType::F16 => 2,
            DType::BF16 => 9,
            _ => return Ok(None),
        };
        // One axis is computed as two.
        let skip = (c.size[0] == 1 && c.kernel[0] == 1 && c.padding[0] == (0, 0)) as usize;
        let list = |head: &[usize], v: [usize; 3]| -> Vec<i64> {
            head.iter().chain(&v[skip..]).map(|&v| v as i64).collect()
        };
        let image = self.tensor(IDS[0], ty, &list(&[c.n, c.c], c.size))?;
        let filter = self.tensor(IDS[1], ty, &list(&[c.out, c.c / c.groups], c.kernel))?;
        let result = self.tensor(IDS[2], ty, &list(&[c.n, c.out], windows))?;
        let geometry = self.descriptor(new::CONVOLUTION)?;
        // Sums are always in `F32`.
        self.set(&geometry, attribute::COMPUTE_TYPE, kind::DATA_TYPE, &[FLOAT])?;
        self.set(&geometry, attribute::CONVOLUTION_MODE, kind::CONVOLUTION_MODE, &[CROSS_CORRELATION])?;
        self.set(&geometry, attribute::AXES, kind::INT64, &[3 - skip as i64])?;
        self.set(&geometry, attribute::PADDING_BEFORE, kind::INT64, &list(&[], c.padding.map(|p| p.0)))?;
        self.set(&geometry, attribute::PADDING_AFTER, kind::INT64, &list(&[], c.padding.map(|p| p.1)))?;
        self.set(&geometry, attribute::DILATIONS, kind::INT64, &list(&[], c.dilation))?;
        self.set(&geometry, attribute::STRIDES, kind::INT64, &list(&[], c.stride))?;
        let geometry = self.finalize(geometry)?;
        let (what, first) = match key.pass {
            Pass::Forward => (new::FORWARD, attribute::FORWARD_ALPHA),
            Pass::WeightGrad => (new::FILTER_GRAD, attribute::FILTER_GRAD_ALPHA),
            Pass::InputGrad => (new::IMAGE_GRAD, attribute::IMAGE_GRAD_ALPHA),
        };
        let operation = self.descriptor(what)?;
        self.set(&operation, first, kind::FLOAT, &[1.0f32])?;
        self.set(&operation, first + 1, kind::FLOAT, &[0.0f32])?;
        for (at, d) in (first + 2..).zip([&geometry, &filter, &image, &result]) {
            self.set(&operation, at, kind::DESCRIPTOR, &[d.object])?;
        }
        let operation = self.finalize(operation)?;
        let graph = self.descriptor(new::GRAPH)?;
        self.set(&graph, attribute::GRAPH_OPERATIONS, kind::DESCRIPTOR, &[operation.object])?;
        self.set(&graph, attribute::GRAPH_HANDLE, kind::HANDLE, &[handle])?;
        self.finalize(graph).map(Some)
    }

    /// The first engine that a heuristic of the library proposes and that keeps the precision asked
    /// for.
    fn choose(&self, handle: Object, key: &Key, graph: &Descriptor, mode: c_int) -> Result<Option<Plan>> {
        const TENSOR_CORE: c_int = 0;
        const DOWN_CONVERT_INPUTS: c_int = 1;
        const REDUCED_PRECISION_REDUCTION: c_int = 2;
        const NONDETERMINISTIC: c_int = 4;
        const WINOGRAD: c_int = 5;
        const PROPOSALS: usize = 32;
        let heuristic = self.descriptor(new::HEURISTIC)?;
        self.set(&heuristic, attribute::HEURISTIC_GRAPH, kind::DESCRIPTOR, &[graph.object])?;
        self.set(&heuristic, attribute::HEURISTIC_MODE, kind::HEURISTIC_MODE, &[mode])?;
        let heuristic = self.finalize(heuristic)?;
        let found = (0..PROPOSALS).map(|_| self.descriptor(new::ENGINE_CONFIG)).collect::<Result<Vec<_>>>()?;
        let mut objects: Vec<Object> = found.iter().map(|d| d.object).collect();
        let count = self.get(&heuristic, attribute::HEURISTIC_RESULTS, kind::DESCRIPTOR, &mut objects)?;
        for config in &found[..count] {
            let engine = self.descriptor(new::ENGINE)?;
            self.get(config, attribute::CONFIG_ENGINE, kind::DESCRIPTOR, &mut [engine.object])?;
            let mut notes = [-1; 16];
            let count = self.get(&engine, attribute::ENGINE_NUMERICAL_NOTE, kind::NUMERICAL_NOTE, &mut notes)?;
            let loses = |note: &c_int| match *note {
                // Training that resumes has to give the same bits as without the pause.
                REDUCED_PRECISION_REDUCTION | NONDETERMINISTIC => true,
                TENSOR_CORE | DOWN_CONVERT_INPUTS => key.ty == DType::F32 && !key.tf32,
                // In TF32 it was up to 0.3 away from whole numbers that the other engines give exactly, and took
                // 1.8 and 3.3 times as long in the shapes it was proposed for (5x5, few channels, 9.28.1).
                WINOGRAD => key.tf32,
                _ => false,
            };
            if notes[..count].iter().any(loses) {
                continue;
            }
            // In `F16` this engine writes 0 for what should be minus infinity, also for sums too large for the type
            // (versions 9.28.1 and 9.29.0, in 145 of 780 shapes, all of few channels).
            const LOSES_INFINITY: i64 = 47;
            let mut index = [-1i64];
            self.get(&engine, attribute::ENGINE_GLOBAL_INDEX, kind::INT64, &mut index)?;
            if key.ty == DType::F16 && index[0] == LOSES_INFINITY {
                continue;
            }
            let plan = self.descriptor(new::PLAN)?;
            self.set(&plan, attribute::PLAN_HANDLE, kind::HANDLE, &[handle])?;
            self.set(&plan, attribute::PLAN_CONFIG, kind::DESCRIPTOR, &[config.object])?;
            // Some proposals turn out not to work for this graph.
            let plan = match self.finalize(plan) {
                Err(e @ Error::OutOfMemory(_)) => return Err(e),
                Err(_) => continue,
                Ok(plan) => plan,
            };
            let mut memory = [0i64];
            self.get(&plan, attribute::PLAN_WORKSPACE, kind::INT64, &mut memory)?;
            return Ok(Some(Plan { plan, memory: memory[0].max(0) as usize }));
        }
        Ok(None)
    }

    fn plan(&self, handle: Object, key: &Key) -> Result<Option<Plan>> {
        const INSTANT: c_int = 0;
        const FALLBACK: c_int = 2;
        let Some(graph) = self.graph(handle, key)? else { return Ok(None) };
        for mode in [INSTANT, FALLBACK] {
            if let Some(plan) = self.choose(handle, key, &graph, mode)? {
                return Ok(Some(plan));
            }
        }
        Ok(None)
    }
}

impl Dnn {
    /// The context of the device must be current.
    pub fn open() -> Result<Dnn> {
        let mut names: Vec<PathBuf> =
            ["libcudnn.so.9", "libcudnn.so.8", "libcudnn.so", "cudnn64_9.dll", "cudnn64_8.dll"]
                .map(PathBuf::from)
                .into();
        let root = std::env::var_os("CUDA_PATH").map_or_else(|| "/usr/local/cuda".into(), PathBuf::from);
        let inside = [("lib64", "libcudnn.so"), ("bin", "cudnn64_9.dll"), ("bin", "cudnn64_8.dll")];
        names.extend(inside.map(|(dir, name)| root.join(dir).join(name)));
        let f = Functions::load(dynlib::open("CUDNN", &names)?)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: a valid out pointer.
        check("cudnnCreate", unsafe { (f.create)(&mut handle) })?;
        let state = State { handle, plans: HashMap::new() };
        Ok(Dnn { f, state: Mutex::new(state) })
    }

    /// Runs the pass of `key` over the operands `a` and `b`, in the order of [`Backend::conv`].
    /// `room` gives memory to work in, by its size in bytes; it is only used by what is launched
    /// here. False if cuDNN has no method for it.
    pub(super) fn run(&self, key: &Key, [a, b, out]: [u64; 3], room: impl FnOnce(usize) -> NativeBuf) -> Result<bool> {
        let (f, mut state) = (&self.f, lock(&self.state));
        let handle = state.handle;
        if state.plans.len() >= PLANS && !state.plans.contains_key(key) {
            state.plans.clear();
        }
        let plan = match state.plans.entry(*key) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(match f.plan(handle, key) {
                Err(e @ Error::OutOfMemory(_)) => return Err(e),
                // What it cannot describe it cannot compute either.
                plan => plan.unwrap_or(None),
            }),
        };
        let Some(Plan { plan, memory }) = plan else { return Ok(false) };
        let work = (*memory > 0).then(|| room(*memory));
        let work = work.as_ref().map_or(0, |m| m.mem);
        let tensors = match key.pass {
            Pass::Forward => [a, b, out],
            Pass::InputGrad => [out, b, a],
            Pass::WeightGrad => [b, out, a],
        };
        let pack = f.descriptor(new::PACK)?;
        f.set(&pack, attribute::PACK_POINTERS, kind::VOID_PTR, &tensors.map(|p| p as *mut c_void))?;
        f.set(&pack, attribute::PACK_IDS, kind::INT64, &IDS)?;
        f.set(&pack, attribute::PACK_WORKSPACE, kind::VOID_PTR, &[work as *mut c_void])?;
        let pack = f.finalize(pack)?;
        // SAFETY: buffers of the sizes described.
        check("cudnnBackendExecute", unsafe { (f.execute)(handle, plan.object, pack.object) })?;
        Ok(true)
    }
}
