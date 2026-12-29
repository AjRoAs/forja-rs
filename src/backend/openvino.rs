//! Intel NPUs and GPUs through the OpenVINO C API, one compiled MatMul model per shape.
//!
//! NOT TESTED ON INTEL HARDWARE: only run with OpenVINO's CPU plugin and with its GPU
//! plugin on an NVIDIA card.

use super::MatMul;
use super::dynlib::{self, api};
use super::offload::{MatMulEngine, large_product};
use crate::{Error, Result};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

type Handle = *mut c_void;
type Status = c_int;

const F32: c_int = 4;
/// Compiled shapes kept before starting over.
const MAX_MODELS: usize = 64;

#[repr(C)]
struct Shape {
    rank: i64,
    dims: *mut i64,
}

#[repr(C)]
struct DeviceList {
    names: *mut *mut c_char,
    count: usize,
}

api!(Ov {
    core = "ov_core_create": unsafe extern "C" fn(*mut Handle) -> Status,
    devices = "ov_core_get_available_devices": unsafe extern "C" fn(Handle, *mut DeviceList) -> Status,
    devices_free = "ov_available_devices_free": unsafe extern "C" fn(*mut DeviceList),
    property = "ov_core_get_property": unsafe extern "C" fn(Handle, *const c_char, *const c_char, *mut *mut c_char) -> Status,
    free = "ov_free": unsafe extern "C" fn(*const c_char),
    read_model = "ov_core_read_model_from_memory_buffer": unsafe extern "C" fn(Handle, *const c_char, usize, Handle, *mut Handle) -> Status,
    compile = "ov_core_compile_model": unsafe extern "C" fn(Handle, Handle, *const c_char, usize, *mut Handle, ...) -> Status,
    model_free = "ov_model_free": unsafe extern "C" fn(Handle),
    compiled_free = "ov_compiled_model_free": unsafe extern "C" fn(Handle),
    request = "ov_compiled_model_create_infer_request": unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    request_free = "ov_infer_request_free": unsafe extern "C" fn(Handle),
    tensor = "ov_tensor_create_from_host_ptr": unsafe extern "C" fn(c_int, Shape, *mut c_void, *mut Handle) -> Status,
    tensor_free = "ov_tensor_free": unsafe extern "C" fn(Handle),
    set_input = "ov_infer_request_set_input_tensor_by_index": unsafe extern "C" fn(Handle, usize, Handle) -> Status,
    set_output = "ov_infer_request_set_output_tensor_by_index": unsafe extern "C" fn(Handle, usize, Handle) -> Status,
    infer = "ov_infer_request_infer": unsafe extern "C" fn(Handle) -> Status,
    last_error = "ov_get_last_err_msg": unsafe extern "C" fn() -> *const c_char,
});

struct Runtime {
    ov: Ov,
    core: Handle,
}

// SAFETY: ov::Core is documented as thread safe.
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

impl Runtime {
    fn check(&self, what: &str, status: Status) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: returns null or a string that lives until the next failing call.
        let detail = unsafe {
            let p = (self.ov.last_error)();
            if p.is_null() {
                "".into()
            } else {
                CStr::from_ptr(p).to_string_lossy()
            }
        };
        Err(Error::Device(format!(
            "OpenVINO {what} failed ({status}): {detail}"
        )))
    }
}

fn runtime() -> Result<&'static Runtime> {
    static RUNTIME: OnceLock<std::result::Result<Runtime, String>> = OnceLock::new();
    let load = || -> Result<Runtime> {
        let names = ["libopenvino_c.so", "openvino_c.dll", "libopenvino_c.dylib"];
        let mut candidates: Vec<PathBuf> = names.iter().map(PathBuf::from).collect();
        if let Some(root) = std::env::var_os("INTEL_OPENVINO_DIR").map(PathBuf::from) {
            let dirs = [
                "runtime/lib/intel64",
                "runtime/bin/intel64/Release",
                "runtime/lib/aarch64",
            ];
            for d in dirs {
                candidates.extend(names.iter().map(|n| root.join(d).join(n)));
            }
        }
        let ov = Ov::load(dynlib::open("OPENVINO", &candidates)?)?;
        let mut rt = Runtime {
            ov,
            core: std::ptr::null_mut(),
        };
        // SAFETY: valid out pointer.
        let status = unsafe { (rt.ov.core)(&mut rt.core) };
        rt.check("core creation", status)?;
        Ok(rt)
    };
    RUNTIME
        .get_or_init(|| load().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| Error::Device(e.clone()))
}

/// Device names such as `CPU`, `GPU` and `NPU`; empty without the runtime.
pub fn devices() -> Vec<String> {
    let Ok(rt) = runtime() else { return Vec::new() };
    let mut list = DeviceList {
        names: std::ptr::null_mut(),
        count: 0,
    };
    // SAFETY: the library fills the list, which is read before it is freed.
    unsafe {
        if (rt.ov.devices)(rt.core, &mut list) != 0 {
            return Vec::new();
        }
        let names = (0..list.count).map(|i| {
            CStr::from_ptr(*list.names.add(i))
                .to_string_lossy()
                .into_owned()
        });
        let names = names.collect();
        (rt.ov.devices_free)(&mut list);
        names
    }
}

/// The hardware behind a device name, such as `Intel(R) AI Boost`.
pub fn full_name(device: &str) -> String {
    let (Ok(rt), Ok(name)) = (runtime(), CString::new(device)) else {
        return String::new();
    };
    let mut value = std::ptr::null_mut();
    // SAFETY: on success the library returns a string that is freed with its own function.
    unsafe {
        if (rt.ov.property)(
            rt.core,
            name.as_ptr(),
            c"FULL_DEVICE_NAME".as_ptr(),
            &mut value,
        ) != 0
        {
            return String::new();
        }
        let text = CStr::from_ptr(value).to_string_lossy().trim().to_string();
        (rt.ov.free)(value);
        text
    }
}

/// An IR document with one MatMul of two inputs.
fn model_xml(d: &MatMul) -> String {
    let a = if d.ta { [d.k, d.m] } else { [d.m, d.k] };
    let b = if d.tb { [d.n, d.k] } else { [d.k, d.n] };
    let port = |id: usize, s: [usize; 2]| {
        format!(
            r#"<port id="{id}" precision="FP32"><dim>{}</dim><dim>{}</dim></port>"#,
            s[0], s[1]
        )
    };
    let parameter = |id: usize, name: &str, s: [usize; 2]| {
        format!(
            r#"<layer id="{id}" name="{name}" type="Parameter" version="opset1"><data shape="{},{}" element_type="f32"/><output>{}</output></layer>"#,
            s[0],
            s[1],
            port(0, s)
        )
    };
    format!(
        r#"<?xml version="1.0"?><net name="matmul" version="11"><layers>{}{}<layer id="2" name="product" type="MatMul" version="opset1"><data transpose_a="{}" transpose_b="{}"/><input>{}{}</input><output>{}</output></layer><layer id="3" name="c" type="Result" version="opset1"><input>{}</input></layer></layers><edges><edge from-layer="0" from-port="0" to-layer="2" to-port="0"/><edge from-layer="1" from-port="0" to-layer="2" to-port="1"/><edge from-layer="2" from-port="2" to-layer="3" to-port="0"/></edges></net>"#,
        parameter(0, "a", a),
        parameter(1, "b", b),
        d.ta,
        d.tb,
        port(0, a),
        port(1, b),
        port(2, [d.m, d.n]),
        port(0, [d.m, d.n])
    )
}

/// A compiled shape with its inference request.
struct Model {
    rt: &'static Runtime,
    compiled: Handle,
    request: Handle,
}

// SAFETY: used by one thread at a time, under the engine's mutex.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: created in `Model::new`, freed once. The free functions accept null.
        unsafe {
            (self.rt.ov.request_free)(self.request);
            (self.rt.ov.compiled_free)(self.compiled);
        }
    }
}

struct Tensor(&'static Runtime, Handle);

impl Drop for Tensor {
    fn drop(&mut self) {
        // SAFETY: created by `tensor`, freed once.
        unsafe { (self.0.ov.tensor_free)(self.1) }
    }
}

fn tensor(rt: &'static Runtime, rows: usize, cols: usize, data: *mut f32) -> Result<Tensor> {
    let mut dims = [rows as i64, cols as i64];
    let mut t = std::ptr::null_mut();
    // SAFETY: `data` holds rows * cols values and outlives the tensor in `product`.
    let status = unsafe {
        (rt.ov.tensor)(
            F32,
            Shape {
                rank: 2,
                dims: dims.as_mut_ptr(),
            },
            data.cast(),
            &mut t,
        )
    };
    rt.check("tensor creation", status)?;
    Ok(Tensor(rt, t))
}

impl Model {
    fn new(rt: &'static Runtime, device: &CStr, d: &MatMul) -> Result<Model> {
        let xml = CString::new(model_xml(d)).unwrap();
        let null = std::ptr::null_mut();
        let mut model = null;
        let mut out = Model {
            rt,
            compiled: null,
            request: null,
        };
        // SAFETY: the XML outlives the call and has no weights; handles are checked before use.
        unsafe {
            let status = (rt.ov.read_model)(
                rt.core,
                xml.as_ptr(),
                xml.as_bytes().len(),
                null,
                &mut model,
            );
            rt.check("model parsing", status)?;
            let status = (rt.ov.compile)(rt.core, model, device.as_ptr(), 0, &mut out.compiled);
            (rt.ov.model_free)(model);
            rt.check("compilation", status)?;
            rt.check(
                "request creation",
                (rt.ov.request)(out.compiled, &mut out.request),
            )?;
        }
        Ok(out)
    }
}

type Key = (usize, usize, usize, bool, bool);

/// A device of Intel's OpenVINO, for matrix products and for whole graphs.
pub struct OpenVino {
    rt: &'static Runtime,
    device: CString,
    models: Mutex<HashMap<Key, Model>>,
}

impl OpenVino {
    /// `device` is an OpenVINO name: `NPU`, `GPU`, `GPU.1`, `CPU`.
    pub fn open(device: &str) -> Result<OpenVino> {
        let rt = runtime()?;
        let found = devices();
        if !found.iter().any(|d| d == device) {
            return Err(Error::Device(format!(
                "OpenVINO has no device {device:?}, only {found:?}"
            )));
        }
        Ok(OpenVino {
            rt,
            device: CString::new(device).unwrap(),
            models: Default::default(),
        })
    }
}

impl MatMulEngine for OpenVino {
    fn name(&self) -> String {
        format!("OpenVINO {}", self.device.to_string_lossy())
    }
    fn accepts(&self, d: &MatMul) -> bool {
        large_product(d)
    }
    fn graph_engine(&self) -> Option<&dyn crate::graph::Engine> {
        Some(self)
    }
    fn product(&self, a: &[f32], b: &[f32], d: MatMul, out: &mut [f32]) -> Result<()> {
        let mut models = self.models.lock().unwrap();
        let key = (d.m, d.k, d.n, d.ta, d.tb);
        if !models.contains_key(&key) {
            if models.len() >= MAX_MODELS {
                models.clear();
            }
            models.insert(key, Model::new(self.rt, &self.device, &d)?);
        }
        let request = models[&key].request;
        let (a_dims, b_dims) = (
            if d.ta { (d.k, d.m) } else { (d.m, d.k) },
            if d.tb { (d.n, d.k) } else { (d.k, d.n) },
        );
        let ta = tensor(self.rt, a_dims.0, a_dims.1, a.as_ptr().cast_mut())?;
        let tb = tensor(self.rt, b_dims.0, b_dims.1, b.as_ptr().cast_mut())?;
        let tc = tensor(self.rt, d.m, d.n, out.as_mut_ptr())?;
        // SAFETY: tensors match the model's shapes, and inference ends before they are dropped.
        unsafe {
            self.rt
                .check("input a", (self.rt.ov.set_input)(request, 0, ta.1))?;
            self.rt
                .check("input b", (self.rt.ov.set_input)(request, 1, tb.1))?;
            self.rt
                .check("output", (self.rt.ov.set_output)(request, 0, tc.1))?;
            self.rt.check("inference", (self.rt.ov.infer)(request))
        }
    }
}

mod graph;
