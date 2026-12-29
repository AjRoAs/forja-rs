//! Qualcomm Hexagon NPUs through QNN (AI Engine Direct), one graph per shape.
//!
//! NOT TESTED ON QUALCOMM HARDWARE: only run with the x86 build of `libQnnHtp.so`, which emulates
//! the NPU and computed in f32 precision, not the fp16 of the real one. Needs the QNN runtime:
//! `libQnnHtp.so` or `QnnHtp.dll` with its stub and skel libraries, or `FORJA_QNN_LIB=/path`.

use super::MatMul;
use super::dynlib;
use super::offload::{MatMulEngine, large_product};
use crate::{Error, Result};
use qnn_sys::*;
use crate::rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::sync::Mutex;

type Interface = *const QnnInterface_ImplementationV2_40_t;
/// Sizes m, k and n.
type Key = [usize; 3];

/// Largest first matrix per graph. The compiler does not cut it to fit the memory inside the NPU:
/// the emulated one refuses anything above 4 MiB of f32. The second matrix has no such limit.
const MAX_FIRST: usize = 1 << 20;

/// `QNN_HTP_BACKEND_ID`; the precision option below exists only there.
const HTP_BACKEND: u32 = 6;

struct Graph {
    handle: Qnn_GraphHandle_t,
    /// Inputs a and b, and the output, with the ids QNN gave them.
    tensors: [Qnn_Tensor_t; 3],
    /// Referenced by `tensors`.
    _dims: Box<[[u32; 2]; 3]>,
}

struct State {
    context: Qnn_ContextHandle_t,
    graphs: HashMap<Key, Graph>,
}

/// An NPU of Qualcomm through QNN, for matrix products and for whole graphs.
pub struct Qnn {
    f: Interface,
    htp: bool,
    name: String,
    state: Mutex<State>,
}

// SAFETY: QNN handles are thread safe, and graphs are used under the mutex.
unsafe impl Send for Qnn {}
unsafe impl Sync for Qnn {}

fn check(what: &str, code: Qnn_ErrorHandle_t) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Device(format!(
            "QNN {what} returned error {code:#x}"
        )))
    }
}

/// Calls a function of the interface table. Reading single fields through the raw pointer stays
/// inside older, shorter tables: new functions are only ever appended.
macro_rules! call {
    ($f:expr, $name:ident($($arg:expr),*)) => {{
        let function = (&raw const (*$f).$name).read();
        let function = function.ok_or_else(|| Error::Device(concat!("QNN lacks ", stringify!($name)).into()))?;
        check(stringify!($name), function($($arg),*))
    }};
}

fn library() -> Result<&'static libloading::Library> {
    let names = ["libQnnHtp.so", "QnnHtp.dll"];
    let mut candidates: Vec<PathBuf> = names.iter().map(PathBuf::from).collect();
    if let Some(root) = std::env::var_os("QNN_SDK_ROOT").map(PathBuf::from) {
        let dirs = [
            "aarch64-oe-linux-gcc11.2",
            "aarch64-ubuntu-gcc9.4",
            "aarch64-android",
            "aarch64-windows-msvc",
        ];
        for d in dirs {
            candidates.extend(names.iter().map(|n| root.join("lib").join(d).join(n)));
        }
    }
    dynlib::open("QNN", &candidates)
}

/// Whether a QNN backend library loads.
pub fn available() -> bool {
    library().is_ok()
}

fn tensor(name: &'static CStr, kind: Qnn_TensorType_t, dims: *mut u32) -> Qnn_Tensor_t {
    // SAFETY: zero is valid for every field: integers, null pointers and unions of them.
    let mut t: Qnn_TensorV1_t = unsafe { std::mem::zeroed() };
    t.name = name.as_ptr();
    t.type_ = kind;
    t.dataType = QNN_DATATYPE_FLOAT_32;
    t.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
    t.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
    t.rank = 2;
    t.dimensions = dims;
    t.memType = QNN_TENSORMEMTYPE_RAW;
    Qnn_Tensor_t {
        version: QNN_TENSOR_VERSION_1,
        __bindgen_anon_1: Qnn_Tensor_t__bindgen_ty_1 { v1: t },
    }
}

fn bind(t: &mut Qnn_Tensor_t, data: *mut f32, len: usize) -> Result<()> {
    let bytes = u32::try_from(len * 4).map_err(|_| Error::Device("matrix over 4 GiB".into()))?;
    t.__bindgen_anon_1.v1.__bindgen_anon_1.clientBuf = Qnn_ClientBuffer_t {
        data: data.cast(),
        dataSize: bytes,
    };
    Ok(())
}

impl Qnn {
    /// Loads the libraries of QNN, and fails without them.
    pub fn open() -> Result<Qnn> {
        let lib = library()?;
        // SAFETY: the calls follow the order the QNN documentation requires, and every result is
        // checked. The library is never unloaded, so the interface table stays valid.
        unsafe {
            let get = lib
                .get::<QnnInterface_getProvidersFn_t>(b"QnnInterface_getProviders")
                .map_err(|e| Error::Device(e.to_string()))?;
            let (mut list, mut count) = (std::ptr::null_mut::<*const QnnInterface_t>(), 0);
            check("getProviders", get(&mut list, &mut count))?;
            if list.is_null() || count == 0 {
                return Err(Error::Device("QNN reports no providers".into()));
            }
            let provider = *list;
            let version = (&raw const (*provider).apiVersion).read().coreApiVersion;
            if version.major != QNN_API_VERSION_MAJOR {
                return Err(Error::Device(format!(
                    "QNN API {}.{} is not supported",
                    version.major, version.minor
                )));
            }
            let f: Interface = (&raw const (*provider).__bindgen_anon_1).cast();
            let id = (&raw const (*provider).backendId).read();
            let provider_name = (&raw const (*provider).providerName).read();
            let name = CStr::from_ptr(provider_name).to_string_lossy().into_owned();
            let (mut backend, mut context) = (std::ptr::null_mut(), std::ptr::null_mut());
            call!(
                f,
                backendCreate(std::ptr::null_mut(), std::ptr::null_mut(), &mut backend)
            )?;
            call!(
                f,
                contextCreate(
                    backend,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut context
                )
            )?;
            let state = Mutex::new(State {
                context,
                graphs: HashMap::new(),
            });
            Ok(Qnn {
                f,
                htp: id == HTP_BACKEND,
                name,
                state,
            })
        }
    }

    fn build(&self, context: Qnn_ContextHandle_t, key: Key) -> Result<Graph> {
        let [m, k, n] = key.map(|size| size as u32);
        let mut dims = Box::new([[m, k], [k, n], [m, n]]);
        let mut tensors = [
            tensor(c"a", QNN_TENSOR_TYPE_APP_WRITE, dims[0].as_mut_ptr()),
            tensor(c"b", QNN_TENSOR_TYPE_APP_WRITE, dims[1].as_mut_ptr()),
            tensor(c"c", QNN_TENSOR_TYPE_APP_READ, dims[2].as_mut_ptr()),
        ];
        let name = CString::new(format!("matmul_{m}_{k}_{n}")).unwrap();
        let null = std::ptr::null_mut;
        let handle = self.create_graph(context, &name)?;
        // SAFETY: every pointer refers to a local that outlives the call using it; QNN copies names
        // and dimensions into the graph.
        unsafe {
            for t in &mut tensors {
                call!(self.f, tensorCreateGraphTensor(handle, t))?;
            }
            let [a, b, c] = tensors;
            let (mut inputs, mut outputs) = ([a, b], [c]);
            let node = Qnn_OpConfigV1_t {
                name: c"product".as_ptr(),
                packageName: QNN_OP_PACKAGE_NAME_QTI_AISW.as_ptr().cast(),
                typeName: QNN_OP_MAT_MUL.as_ptr().cast(),
                numOfParams: 0,
                params: std::ptr::null_mut(),
                numOfInputs: 2,
                inputTensors: inputs.as_mut_ptr(),
                numOfOutputs: 1,
                outputTensors: outputs.as_mut_ptr(),
            };
            let op = Qnn_OpConfig_t {
                version: QNN_OPCONFIG_VERSION_1,
                __bindgen_anon_1: Qnn_OpConfig_t__bindgen_ty_1 { v1: node },
            };
            call!(self.f, graphAddNode(handle, op))?;
            call!(self.f, graphFinalize(handle, null(), null()))?;
        }
        Ok(Graph {
            handle,
            tensors,
            _dims: dims,
        })
    }

    /// An empty graph in `context`; on the HTP, computing floats in fp16 as the chip does.
    fn create_graph(&self, context: Qnn_ContextHandle_t, name: &CStr) -> Result<Qnn_GraphHandle_t> {
        // The HTP computes float graphs in fp16.
        let mut precision = QnnHtpGraph_CustomConfig_t {
            option: QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION,
            __bindgen_anon_1: QnnHtpGraph_CustomConfig_t__bindgen_ty_1 {
                precision: QNN_PRECISION_FLOAT16,
            },
        };
        let custom = QnnGraph_Config_t__bindgen_ty_1 {
            customConfig: (&raw mut precision).cast(),
        };
        let config = QnnGraph_Config_t {
            option: QNN_GRAPH_CONFIG_OPTION_CUSTOM,
            __bindgen_anon_1: custom,
        };
        let mut configs = [&raw const config, std::ptr::null()];
        let configs = if self.htp {
            configs.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: the configuration and the name outlive the call.
        unsafe {
            call!(
                self.f,
                graphCreate(context, name.as_ptr(), configs, &mut handle)
            )?;
        }
        Ok(handle)
    }

    /// Product of matrices that are not transposed.
    fn run(&self, key: Key, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if !state.graphs.contains_key(&key) {
            // Graphs belong to the context and are only released with it.
            let graph = self.build(state.context, key)?;
            state.graphs.insert(key, graph);
        }
        let [mut ta, mut tb, mut tc] = state.graphs[&key].tensors;
        bind(&mut ta, a.as_ptr().cast_mut(), a.len())?;
        bind(&mut tb, b.as_ptr().cast_mut(), b.len())?;
        bind(&mut tc, out.as_mut_ptr(), out.len())?;
        let (handle, inputs, null) = (state.graphs[&key].handle, [ta, tb], std::ptr::null_mut);
        // SAFETY: buffers have the graph's shapes and the call is synchronous.
        unsafe {
            call!(
                self.f,
                graphExecute(handle, inputs.as_ptr(), 2, &mut tc, 1, null(), null())
            )
        }
    }
}

impl MatMulEngine for Qnn {
    fn name(&self) -> String {
        format!("Qualcomm QNN {}", self.name)
    }
    fn accepts(&self, d: &MatMul) -> bool {
        large_product(d)
    }
    fn graph_engine(&self) -> Option<&dyn crate::graph::Engine> {
        Some(self)
    }
    fn product(&self, a: &[f32], b: &[f32], d: MatMul, out: &mut [f32]) -> Result<()> {
        let MatMul { m, k, n, .. } = d;
        // A transposed input would hit the limit of `MAX_FIRST` too, whichever side it is on.
        let a = if d.ta { transposed(a, m) } else { a.into() };
        let b = if d.tb { transposed(b, k) } else { b.into() };
        let rows = (MAX_FIRST / k).clamp(1, m);
        a.chunks(rows * k)
            .zip(out.chunks_mut(rows * n))
            .try_for_each(|(a, out)| self.run([a.len() / k, k, n], a, &b, out))
    }
}

/// Turns a matrix with rows of `width` values into its transpose.
fn transposed(x: &[f32], width: usize) -> Cow<'static, [f32]> {
    let height = x.len() / width;
    let mut out = vec![0.0; x.len()];
    out.par_chunks_mut(height)
        .enumerate()
        .for_each(|(j, line)| {
            for (i, v) in line.iter_mut().enumerate() {
                *v = x[i * width + j];
            }
        });
    out.into()
}

// After `call!`, which it uses.
mod graph;
