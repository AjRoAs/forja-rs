//! Google Coral accelerators (the Edge TPU on USB, PCIe or M.2): whole graphs in 8 bits, for
//! inference only.
//!
//! NOT TESTED ON A CORAL: only the same models on TensorFlow Lite's CPU kernels, which is what the
//! `tflite` device runs.
//!
//! A graph goes through three programs from Google. forja writes it as a TensorFlow Lite model
//! (`graph/tflite.rs`); `edgetpu_compiler`, a closed program for Linux on x86-64, turns it into
//! another one whose operators are Edge TPU programs; and TensorFlow Lite runs that one with
//! `libedgetpu`, which drives the chip, as its delegate. Both libraries are loaded at run time, and
//! have to come from the same version of TensorFlow because they share C++ structures.

use super::MatMul;
use super::dynlib::{self, api};
use super::offload::MatMulEngine;
use crate::graph::{Compiled, Engine, Graph, Kind, Node, permute, tflite};
use crate::{Error, Result};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

type Handle = *mut c_void;

/// `TfLiteType` values.
const FLOAT32: c_int = 1;
const UINT8: c_int = 3;
const INT8: c_int = 9;

/// `TfLiteQuantizationParams`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Quantization {
    scale: f32,
    zero: i32,
}

// `tensorflow/lite/core/c/c_api.h` of TensorFlow 2.19.
api!(Lite {
    version = "TfLiteVersion": unsafe extern "C" fn() -> *const c_char,
    model = "TfLiteModelCreate": unsafe extern "C" fn(*const c_void, usize) -> Handle,
    model_free = "TfLiteModelDelete": unsafe extern "C" fn(Handle),
    options = "TfLiteInterpreterOptionsCreate": unsafe extern "C" fn() -> Handle,
    options_free = "TfLiteInterpreterOptionsDelete": unsafe extern "C" fn(Handle),
    threads = "TfLiteInterpreterOptionsSetNumThreads": unsafe extern "C" fn(Handle, i32),
    delegate = "TfLiteInterpreterOptionsAddDelegate": unsafe extern "C" fn(Handle, Handle),
    interpreter = "TfLiteInterpreterCreate": unsafe extern "C" fn(Handle, Handle) -> Handle,
    interpreter_free = "TfLiteInterpreterDelete": unsafe extern "C" fn(Handle),
    allocate = "TfLiteInterpreterAllocateTensors": unsafe extern "C" fn(Handle) -> c_int,
    invoke = "TfLiteInterpreterInvoke": unsafe extern "C" fn(Handle) -> c_int,
    input_count = "TfLiteInterpreterGetInputTensorCount": unsafe extern "C" fn(Handle) -> i32,
    input = "TfLiteInterpreterGetInputTensor": unsafe extern "C" fn(Handle, i32) -> Handle,
    output_count = "TfLiteInterpreterGetOutputTensorCount": unsafe extern "C" fn(Handle) -> i32,
    output = "TfLiteInterpreterGetOutputTensor": unsafe extern "C" fn(Handle, i32) -> Handle,
    kind = "TfLiteTensorType": unsafe extern "C" fn(Handle) -> c_int,
    rank = "TfLiteTensorNumDims": unsafe extern "C" fn(Handle) -> i32,
    dim = "TfLiteTensorDim": unsafe extern "C" fn(Handle, i32) -> i32,
    size = "TfLiteTensorByteSize": unsafe extern "C" fn(Handle) -> usize,
    data = "TfLiteTensorData": unsafe extern "C" fn(Handle) -> *mut c_void,
    name = "TfLiteTensorName": unsafe extern "C" fn(Handle) -> *const c_char,
    quantization = "TfLiteTensorQuantizationParams": unsafe extern "C" fn(Handle) -> Quantization,
});

/// `edgetpu_device`.
#[repr(C)]
struct RawDevice {
    /// 0 for PCIe and M.2, 1 for USB.
    bus: c_int,
    path: *const c_char,
}

// `tflite/public/edgetpu_c.h` of libedgetpu.
api!(EdgeTpu {
    list = "edgetpu_list_devices": unsafe extern "C" fn(*mut usize) -> *mut RawDevice,
    list_free = "edgetpu_free_devices": unsafe extern "C" fn(*mut RawDevice),
    delegate = "edgetpu_create_delegate": unsafe extern "C" fn(c_int, *const c_char, *const c_void, usize) -> Handle,
    delegate_free = "edgetpu_free_delegate": unsafe extern "C" fn(Handle),
    version = "edgetpu_version": unsafe extern "C" fn() -> *const c_char,
});

fn paths(names: &[&str]) -> Vec<PathBuf> {
    names.iter().map(PathBuf::from).collect()
}

fn lite() -> Result<&'static Lite> {
    static LIB: OnceLock<std::result::Result<Lite, String>> = OnceLock::new();
    let names = [
        "libtensorflowlite_c.so",
        "tensorflowlite_c.dll",
        "libtensorflowlite_c.dylib",
    ];
    let load = || Lite::load(dynlib::open("TFLITE", &paths(&names))?);
    LIB.get_or_init(|| load().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| Error::Device(e.clone()))
}

fn edge_tpu() -> Result<&'static EdgeTpu> {
    static LIB: OnceLock<std::result::Result<EdgeTpu, String>> = OnceLock::new();
    let names = ["libedgetpu.so.1", "edgetpu.dll", "libedgetpu.1.dylib"];
    let load = || EdgeTpu::load(dynlib::open("EDGETPU", &paths(&names))?);
    LIB.get_or_init(|| load().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| Error::Device(e.clone()))
}

/// Whether the TensorFlow Lite library is there, which both devices need.
pub fn available() -> bool {
    lite().is_ok()
}

/// A string from a library, which may be null.
fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the libraries return strings that end in a null byte and outlive this copy.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// An Edge TPU that `libedgetpu` can reach.
#[derive(Clone, Debug)]
pub struct Tpu {
    bus: c_int,
    path: CString,
}

impl Tpu {
    /// The bus and the path of the device, to show.
    pub fn name(&self) -> String {
        let bus = if self.bus == 1 { "USB" } else { "PCIe" };
        format!("Coral Edge TPU ({bus}, {})", self.path.to_string_lossy())
    }
}

/// The Edge TPUs of this machine; empty without `libedgetpu`.
pub fn devices() -> Vec<Tpu> {
    let Ok(tpu) = edge_tpu() else {
        return Vec::new();
    };
    let mut count = 0;
    // SAFETY: the library returns `count` devices, copied here before they are freed.
    unsafe {
        let list = (tpu.list)(&mut count);
        if list.is_null() {
            return Vec::new();
        }
        let found = (0..count).map(|i| {
            let d = &*list.add(i);
            Tpu {
                bus: d.bus,
                path: CStr::from_ptr(d.path).to_owned(),
            }
        });
        let found = found.collect();
        (tpu.list_free)(list);
        found
    }
}

/// An input or output of a [`Model`].
#[derive(Clone, Debug, PartialEq)]
pub struct Port {
    /// The name in the model.
    pub name: String,
    /// The shape in the model, where images are NHWC.
    pub shape: Vec<usize>,
}

/// A TensorFlow Lite model ready to run: any `*_edgetpu.tflite` on an Edge TPU, or an uncompiled
/// one on the CPU. Values go in and out as `f32` whatever the model stores, in the shapes of the
/// file, where images are NHWC.
///
/// Boards that cannot run the compiler use this directly: export the graph with
/// [`Graph::to_tflite`], compile it on a PC and load the result here.
pub struct Model {
    lite: &'static Lite,
    delegate: Handle,
    model: Handle,
    interpreter: Handle,
    /// Read by the interpreter while it lives.
    _bytes: Vec<u8>,
}

// SAFETY: nothing in the library is tied to the thread that created it, and running takes
// `&mut self`.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: each handle is null or was created in `Model::load`, and the interpreter goes
        // before what it uses.
        unsafe {
            if !self.interpreter.is_null() {
                (self.lite.interpreter_free)(self.interpreter);
            }
            if !self.model.is_null() {
                (self.lite.model_free)(self.model);
            }
            if !self.delegate.is_null()
                && let Ok(tpu) = edge_tpu()
            {
                (tpu.delegate_free)(self.delegate);
            }
        }
    }
}

impl Model {
    /// `tpu` is one of [`devices`], or `None` for the CPU.
    pub fn load(bytes: Vec<u8>, tpu: Option<&Tpu>) -> Result<Model> {
        let lite = lite()?;
        let null = std::ptr::null_mut;
        let fail = |what: &str| Err(Error::Device(format!("TensorFlow Lite: {what}")));
        let mut m = Model {
            lite,
            delegate: null(),
            model: null(),
            interpreter: null(),
            _bytes: bytes,
        };
        // SAFETY: the bytes live as long as the model, moving `m` does not move them, and every
        // handle is checked before use.
        unsafe {
            m.model = (lite.model)(m._bytes.as_ptr().cast(), m._bytes.len());
            if m.model.is_null() {
                return fail("not a valid model");
            }
            if let Some(t) = tpu {
                m.delegate = (edge_tpu()?.delegate)(t.bus, t.path.as_ptr(), std::ptr::null(), 0);
                if m.delegate.is_null() {
                    return Err(Error::Device(format!(
                        "{} does not open: is another process using it, or is permission missing (udev rules)?",
                        t.name()
                    )));
                }
            }
            let options = (lite.options)();
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
            (lite.threads)(options, threads as i32);
            if !m.delegate.is_null() {
                (lite.delegate)(options, m.delegate);
            }
            m.interpreter = (lite.interpreter)(m.model, options);
            (lite.options_free)(options);
            if m.interpreter.is_null() {
                return fail("it cannot run this model (its message is on stderr)");
            }
            if (lite.allocate)(m.interpreter) != 0 {
                return fail("allocation failed (its message is on stderr)");
            }
        }
        for t in m.input_tensors().into_iter().chain(m.output_tensors()) {
            // SAFETY: tensors of a live interpreter.
            let kind = unsafe { (lite.kind)(t) };
            if ![FLOAT32, UINT8, INT8].contains(&kind) {
                return fail(&format!(
                    "inputs and outputs of type {kind} are not supported"
                ));
            }
        }
        Ok(m)
    }

    fn input_tensors(&self) -> Vec<Handle> {
        // SAFETY: indices below the count the interpreter gives.
        unsafe {
            let count = (self.lite.input_count)(self.interpreter);
            (0..count)
                .map(|i| (self.lite.input)(self.interpreter, i))
                .collect()
        }
    }

    fn output_tensors(&self) -> Vec<Handle> {
        // SAFETY: as above.
        unsafe {
            let count = (self.lite.output_count)(self.interpreter);
            (0..count)
                .map(|i| (self.lite.output)(self.interpreter, i))
                .collect()
        }
    }

    fn port(&self, t: Handle) -> Port {
        // SAFETY: a tensor of this interpreter.
        unsafe {
            Port {
                name: text((self.lite.name)(t)),
                shape: (0..(self.lite.rank)(t))
                    .map(|d| (self.lite.dim)(t, d) as usize)
                    .collect(),
            }
        }
    }

    /// The inputs of the model, in the order that [`Model::run`] takes them.
    pub fn inputs(&self) -> Vec<Port> {
        self.input_tensors()
            .into_iter()
            .map(|t| self.port(t))
            .collect()
    }

    /// The outputs of the model, in the order that [`Model::run`] gives them.
    pub fn outputs(&self) -> Vec<Port> {
        self.output_tensors()
            .into_iter()
            .map(|t| self.port(t))
            .collect()
    }

    /// Runs the model on one buffer per input, in the order of [`Model::inputs`].
    pub fn run(&mut self, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let tensors = self.input_tensors();
        if tensors.len() != inputs.len() {
            return Err(Error::Format(format!(
                "{} inputs given, the model takes {}",
                inputs.len(),
                tensors.len()
            )));
        }
        let lite = self.lite;
        for (&t, x) in tensors.iter().zip(inputs) {
            // SAFETY: the tensor's memory is allocated and nothing else uses it now; its size is
            // checked against the elements written.
            unsafe {
                let (kind, q, bytes) = ((lite.kind)(t), (lite.quantization)(t), (lite.size)(t));
                let len = if kind == FLOAT32 { bytes / 4 } else { bytes };
                if len != x.len() {
                    let port = self.port(t);
                    return Err(Error::Format(format!(
                        "input {} takes {len} values, not {}",
                        port.name,
                        x.len()
                    )));
                }
                let to = std::slice::from_raw_parts_mut((lite.data)(t).cast::<u8>(), bytes);
                let store = |v: f32, lo: f32, hi: f32| {
                    ((v / q.scale).round() + q.zero as f32).clamp(lo, hi)
                };
                match kind {
                    FLOAT32 => to.copy_from_slice(bytemuck::cast_slice(x)),
                    INT8 => to
                        .iter_mut()
                        .zip(*x)
                        .for_each(|(o, &v)| *o = store(v, -128.0, 127.0) as i8 as u8),
                    _ => to
                        .iter_mut()
                        .zip(*x)
                        .for_each(|(o, &v)| *o = store(v, 0.0, 255.0) as u8),
                }
            }
        }
        // SAFETY: the interpreter is allocated and used by this thread alone.
        let status = unsafe { (lite.invoke)(self.interpreter) };
        if status != 0 {
            return Err(Error::Device(format!(
                "TensorFlow Lite: inference failed ({status}; see stderr)"
            )));
        }
        let read = |t: Handle| {
            // SAFETY: outputs are complete once the call above returns.
            unsafe {
                let (kind, q) = ((lite.kind)(t), (lite.quantization)(t));
                let from = std::slice::from_raw_parts((lite.data)(t).cast::<u8>(), (lite.size)(t));
                match kind {
                    FLOAT32 => bytemuck::pod_collect_to_vec(from),
                    INT8 => from
                        .iter()
                        .map(|&v| (v as i8 as i32 - q.zero) as f32 * q.scale)
                        .collect(),
                    _ => from
                        .iter()
                        .map(|&v| (v as i32 - q.zero) as f32 * q.scale)
                        .collect(),
                }
            }
        };
        Ok(self.output_tensors().into_iter().map(read).collect())
    }
}

/// `FORJA_EDGETPU_COMPILER`, or `edgetpu_compiler` in the `PATH`.
fn compiler() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("FORJA_EDGETPU_COMPILER") {
        return Ok(p.into());
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let found = std::env::split_paths(&path)
        .map(|d| d.join("edgetpu_compiler"))
        .find(|p| p.is_file());
    found.ok_or_else(|| {
        Error::Device(
            "edgetpu_compiler is not in the PATH (FORJA_EDGETPU_COMPILER points to it). It only exists for Linux on \
             x86-64; on other machines, compile the file of Graph::to_tflite on a PC and load it with coral::Model"
                .into(),
        )
    })
}

/// Compiles a model for the Edge TPU with Google's compiler.
pub fn compile(model: &[u8]) -> Result<Vec<u8>> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let id = COUNT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("forja-coral-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let out = compiler().and_then(|c| compile_in(Command::new(c), &dir, model));
    let _ = std::fs::remove_dir_all(&dir);
    out
}

fn compile_in(mut compiler: Command, dir: &Path, model: &[u8]) -> Result<Vec<u8>> {
    let input = dir.join("model.tflite");
    std::fs::write(&input, model)?;
    let run = compiler.arg("-s").arg("-o").arg(dir).arg(&input).output();
    let run = run.map_err(|e| Error::Device(format!("{:?}: {e}", compiler.get_program())))?;
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    if !run.status.success() {
        return Err(Error::Device(format!(
            "edgetpu_compiler failed ({}): {}",
            run.status,
            said.trim()
        )));
    }
    let compiled = std::fs::read(dir.join("model_edgetpu.tflite"))?;
    let (ops, programs) = tflite::compiled_ops(&compiled)
        .ok_or_else(|| Error::Format("edgetpu_compiler wrote no valid model".into()))?;
    if std::env::var_os("FORJA_GRAPH_LOG").is_some() {
        eprintln!(
            "edgetpu_compiler: {programs} programs, {} operators on the CPU\n{}",
            ops - programs,
            said.trim()
        );
    }
    if programs == 0 {
        return Err(Error::Device(format!(
            "edgetpu_compiler put nothing on the Edge TPU: {}",
            said.trim()
        )));
    }
    Ok(compiled)
}

/// The devices `coral:N` and `tflite`.
pub struct Coral {
    /// `None` runs the models in 8 bits on the CPU, without compiling them.
    tpu: Option<Tpu>,
}

impl Coral {
    /// The Edge TPU number `index` of [`devices`]. Fails without `libedgetpu` or TensorFlow Lite.
    pub fn open(index: usize) -> Result<Coral> {
        let version = text(unsafe {
            // SAFETY: no preconditions; loading fails first if the library is missing.
            (edge_tpu()?.version)()
        });
        lite()?;
        let found = devices();
        let tpu = found.get(index).cloned().ok_or_else(|| {
            Error::Device(format!(
                "no Edge TPU {index}: libedgetpu ({version}) finds {}",
                found.len()
            ))
        })?;
        Ok(Coral { tpu: Some(tpu) })
    }

    /// Models in 8 bits on the CPU, without an Edge TPU. Fails without TensorFlow Lite.
    pub fn cpu() -> Result<Coral> {
        lite().map(|_| Coral { tpu: None })
    }

    fn label(&self) -> String {
        match &self.tpu {
            Some(t) => t.name(),
            None => {
                // SAFETY: no preconditions.
                let version = lite()
                    .map(|l| text(unsafe { (l.version)() }))
                    .unwrap_or_default();
                format!("TensorFlow Lite {version} on the CPU")
            }
        }
    }
}

impl MatMulEngine for Coral {
    fn name(&self) -> String {
        self.label()
    }
    fn scope(&self) -> &'static str {
        "whole graphs in 8 bits; single operations on the CPU"
    }
    fn accepts(&self, _d: &MatMul) -> bool {
        false
    }
    fn product(&self, _a: &[f32], _b: &[f32], _d: MatMul, _out: &mut [f32]) -> Result<()> {
        Err(Error::Device("the Edge TPU only runs whole graphs".into()))
    }
    fn graph_engine(&self) -> Option<&dyn Engine> {
        Some(self)
    }
}

/// A compiled run of nodes, with what it takes to go from the graph's tensors to the model's.
struct Program {
    model: Model,
    /// For each input of the model, the input of the program that it reads.
    feeds: Vec<usize>,
    /// For each output of the program, the output of the model it comes from.
    results: Vec<usize>,
    /// Shapes in the graph of the values that the model stores as NHWC.
    inputs: Vec<Option<Vec<usize>>>,
    outputs: Vec<Option<Vec<usize>>>,
}

impl Compiled for Program {
    fn run(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) -> Result<()> {
        let ordered: Vec<Vec<f32>> = self
            .feeds
            .iter()
            .map(|&i| match &self.inputs[i] {
                Some(s) => permute(inputs[i], s, &[0, 2, 3, 1]).0,
                None => inputs[i].to_vec(),
            })
            .collect();
        let got = self
            .model
            .run(&ordered.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
        for ((out, &r), shape) in outputs.iter_mut().zip(&self.results).zip(&self.outputs) {
            match shape {
                Some(s) => {
                    let stored = [s[0], s[2], s[3], s[1]];
                    out.copy_from_slice(&permute(&got[r], &stored, &[0, 3, 1, 2]).0);
                }
                None => out.copy_from_slice(&got[r]),
            }
        }
        Ok(())
    }
}

impl Engine for Coral {
    fn name(&self) -> String {
        self.label()
    }

    fn supports(&self, g: &Graph, n: &Node) -> bool {
        tflite::supports(g, n) && n.outputs.iter().all(|&o| g.values[o].kind() == Kind::Float)
    }

    fn check(&self, g: &Graph) -> Result<()> {
        if self.tpu.is_some() {
            compiler()?;
        }
        tflite::calibrated(g)
    }

    fn compile(
        &self,
        g: &Graph,
        nodes: &[usize],
        inputs: &[usize],
        outputs: &[usize],
    ) -> Result<Box<dyn Compiled>> {
        let built = tflite::build(g, nodes, inputs, outputs)?;
        let bytes = if self.tpu.is_some() {
            compile(&built.bytes)?
        } else {
            built.bytes
        };
        let model = Model::load(bytes, self.tpu.as_ref())?;
        // The compiler keeps the names of inputs and outputs; nothing promises their order.
        let place = |ports: &[Port], name: &str| {
            let at = ports.iter().position(|p| p.name == name);
            at.ok_or_else(|| Error::Format(format!("the compiled model lost {name}")))
        };
        let names: Vec<Port> = built
            .inputs
            .iter()
            .map(|p| Port {
                name: p.name.clone(),
                shape: Vec::new(),
            })
            .collect();
        let feeds = model
            .inputs()
            .iter()
            .map(|p| place(&names, &p.name))
            .collect::<Result<_>>()?;
        let ports = model.outputs();
        let results = built
            .outputs
            .iter()
            .map(|p| place(&ports, &p.name))
            .collect::<Result<_>>()?;
        let shapes = |ports: &[tflite::Port], vs: &[usize]| -> Vec<Option<Vec<usize>>> {
            ports
                .iter()
                .zip(vs)
                .map(|(p, &v)| p.nhwc.then(|| g.shape(v).to_vec()))
                .collect()
        };
        Ok(Box::new(Program {
            model,
            feeds,
            results,
            inputs: shapes(&built.inputs, inputs),
            outputs: shapes(&built.outputs, outputs),
        }))
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::graph::flatbuffer::{Field, Writer};

    /// Operators and buffers aside, a model with one Edge TPU program and one `ADD`.
    fn half_compiled() -> Vec<u8> {
        let mut w = Writer::default();
        let name = w.string("edgetpu-custom-op");
        let codes = [
            w.table(&[(0, Field::I8(32)), (1, Field::Off(name))]),
            w.table(&[(0, Field::I8(0))]),
        ];
        let codes = w.offsets(&codes);
        let ops = [
            w.table(&[(0, Field::I32(0))]),
            w.table(&[(0, Field::I32(1))]),
        ];
        let ops = w.offsets(&ops);
        let graph = w.table(&[(3, Field::Off(ops))]);
        let graphs = w.offsets(&[graph]);
        let model = w.table(&[
            (0, Field::I32(3)),
            (1, Field::Off(codes)),
            (2, Field::Off(graphs)),
        ]);
        w.finish(model, b"TFL3")
    }

    #[test]
    fn what_the_compiler_answers() {
        let run = |file: Option<(&str, &[u8])>, model: &[u8]| {
            let kind = file.map_or("copy", |f| f.0);
            let dir = std::env::temp_dir()
                .join(format!("forja-coral-test-{}-{kind}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            if let Some((name, bytes)) = file {
                std::fs::write(dir.join(name), bytes).unwrap();
            }
            let mut sh = Command::new("sh");
            sh.arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/fake_edgetpu_compiler.sh"
            ));
            let out = compile_in(sh, &dir, model);
            std::fs::remove_dir_all(&dir).unwrap();
            out.map_err(|e| e.to_string())
        };
        let compiled = half_compiled();
        assert_eq!(tflite::compiled_ops(&compiled), Some((2, 1)));
        assert_eq!(run(Some(("ready", &compiled)), b"").unwrap(), compiled);
        let e = run(Some(("refuse", b"")), b"").unwrap_err();
        assert!(e.contains("Internal compiler error"), "{e}");
        // A file with every operator left on the CPU, and one that is not a model.
        let mut w = Writer::default();
        let codes = w.offsets(&[]);
        let ops = w.offsets(&[]);
        let graph = w.table(&[(3, Field::Off(ops))]);
        let graphs = w.offsets(&[graph]);
        let model = w.table(&[(1, Field::Off(codes)), (2, Field::Off(graphs))]);
        let e = run(None, &w.finish(model, b"TFL3")).unwrap_err();
        assert!(e.contains("nothing on the Edge TPU"), "{e}");
        assert!(
            run(Some(("ready", b"junk")), b"")
                .unwrap_err()
                .contains("no valid model")
        );
    }
}
