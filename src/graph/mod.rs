//! Whole models as graphs: read from ONNX, specialized to fixed input shapes, simplified, and run
//! on any device. On an NPU whose runtime takes whole graphs (QNN, OpenVINO), the graph goes to it
//! in one piece and runs there without returning to the CPU between operations.
//!
//! ```no_run
//! use forja::{Device, Tensor, graph::{Graph, Session}};
//! let graph = Graph::load_onnx("model.onnx")?.specialize(&[&[1, 3, 224, 224]])?.optimized();
//! let session = Session::new(&graph, &Device::open("qnn")?)?;
//! let x = Tensor::zeros(&[1, 3, 224, 224], &Device::cpu());
//! let y = session.run(&[x])?;
//! # Ok::<(), forja::Error>(())
//! ```
//!
//! [`Session::split`] runs one on several devices, when it does not fit in the fast one.

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
mod blocked;
pub(crate) mod capture;
mod control;
mod custom;
pub(crate) mod flatbuffer;
mod integer;
mod onnx;
mod ops;
mod optimize;
pub(crate) mod proto;
mod run;
mod save;
mod session;
mod split;
mod train;
pub(crate) mod tflite;

pub use capture::Capture;
pub use custom::Custom;
pub use integer::QuantConst;
pub use optimize::Report;
pub use session::{Item, Part, Session};
pub use split::{GraphBlock, Times};
pub use train::TrainingSession;

#[cfg(feature = "npu")]
pub(crate) use ops::slice_ranges;
pub(crate) use ops::{axis, per_axis, window_pads};

/// `data` of shape `shape` with its axes reordered: axis `d` of the result is axis `perm[d]`.
pub(crate) fn permute<T: Copy>(
    data: &[T],
    shape: &[usize],
    perm: &[usize],
) -> (Vec<T>, Vec<usize>) {
    let r = shape.len();
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let mut stride = vec![1; r];
    for d in (0..r.saturating_sub(1)).rev() {
        stride[d] = stride[d + 1] * shape[d + 1];
    }
    let mut out = Vec::with_capacity(data.len());
    let mut idx = vec![0; r];
    for _ in 0..data.len() {
        out.push(data[(0..r).map(|d| idx[d] * stride[perm[d]]).sum::<usize>()]);
        for d in (0..r).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    (out, out_shape)
}

use crate::{DType, Device, Error, Result, Tensor};
use std::collections::BTreeMap;
use std::sync::Arc;

/// What a value holds. Integers and booleans live on the host as `i64` while they are constants;
/// on a device, integers of more than 16 bits are `I32` tensors and the others keep their type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Floats.
    Float,
    /// Integers.
    Int,
    /// Booleans.
    Bool,
}

impl Kind {
    /// What a value of type `dtype` holds.
    pub fn of(dtype: DType) -> Kind {
        match dtype {
            DType::Bool => Kind::Bool,
            d if d.lane() == DType::F32 => Kind::Float,
            _ => Kind::Int,
        }
    }
}

/// The contents of a constant.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    /// Floats, whatever their type in the file.
    F32(Vec<f32>),
    /// Integers and booleans.
    I64(Vec<i64>),
}

/// A tensor known before running: a weight, or the result of folding constants.
#[derive(Clone, Debug, PartialEq)]
pub struct Const {
    /// The type in the file. `F16`, `BF16` and `F64` compute in `F32`.
    pub dtype: DType,
    /// The size of every axis.
    pub shape: Vec<usize>,
    /// The elements, the last axis changing fastest.
    pub data: Data,
}

impl Const {
    /// Whether it holds floats, integers or booleans.
    pub fn kind(&self) -> Kind {
        Kind::of(self.dtype)
    }
    /// A copy of the elements as `f32`.
    pub fn floats(&self) -> Vec<f32> {
        match &self.data {
            Data::F32(v) => v.clone(),
            Data::I64(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }
    /// A copy of the elements as `i64`, truncated if they are floats.
    pub fn ints(&self) -> Vec<i64> {
        match &self.data {
            Data::F32(v) => v.iter().map(|&x| x as i64).collect(),
            Data::I64(v) => v.clone(),
        }
    }
    /// How many elements it has.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    /// Whether it has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The value on the CPU in its own type, as an input for [`Session::run`].
    pub fn to_tensor(&self) -> Tensor {
        let cpu = Device::cpu();
        match &self.data {
            Data::F32(v) => Tensor::from_vec(v.clone(), &self.shape, &cpu).to_dtype(self.dtype),
            Data::I64(v) if self.dtype == DType::U32 => {
                let bytes: Vec<u8> = v.iter().flat_map(|&x| (x as u32).to_le_bytes()).collect();
                Tensor::from_bytes(&bytes, &self.shape, DType::U32, &cpu)
            }
            Data::I64(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let wide = Tensor::from_bytes(&bytes, &self.shape, DType::I64, &cpu);
                if self.dtype.bits() > Some(32) {
                    wide
                } else {
                    wide.to_dtype(self.dtype)
                }
            }
        }
    }
    pub(crate) fn float(shape: Vec<usize>, data: Vec<f32>) -> Const {
        Const {
            dtype: DType::F32,
            shape,
            data: Data::F32(data),
        }
    }
    pub(crate) fn int(shape: Vec<usize>, data: Vec<i64>) -> Const {
        Const {
            dtype: DType::I64,
            shape,
            data: Data::I64(data),
        }
    }
}

/// The value of an attribute of a [`Node`].
#[derive(Clone, Debug, PartialEq)]
pub enum Attr {
    /// An integer.
    Int(i64),
    /// A float.
    Float(f32),
    /// A list of integers.
    Ints(Vec<i64>),
    /// A list of floats.
    Floats(Vec<f32>),
    /// A text.
    Str(String),
    /// A list of texts.
    Strs(Vec<String>),
    /// A tensor.
    Tensor(Arc<Const>),
    /// The body of `If`, `Loop`, `Scan` and the like.
    Graph(Arc<Body>),
    /// What [`Graph::set_operator`] put in place of the operator.
    Custom(Arc<Custom>),
}

/// A subgraph. The values it takes from the graphs around it are inputs of its node, after the
/// ones ONNX lists, so passes over the outer graph need not look inside. Constants are always
/// taken from outside, which uploads them once however many times the body runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    /// The nodes and values of the subgraph, numbered on their own.
    pub graph: Graph,
    /// Which input of the node gives each captured value: `(input, value of the body)`.
    pub captures: Vec<(usize, usize)>,
}

/// An operation with ONNX semantics: `op` is the ONNX operator name, with its domain in front if it
/// is not the default one (`ai.onnx.ml.Scaler`), and the attributes keep their ONNX names. `inputs`
/// may have holes where ONNX leaves optional inputs out.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// The operator.
    pub op: String,
    /// The name in the file, which may be empty.
    pub name: String,
    /// Indices in [`Graph::values`].
    pub inputs: Vec<Option<usize>>,
    /// Indices in [`Graph::values`].
    pub outputs: Vec<usize>,
    /// The attributes by name. Those left out are not here.
    pub attrs: BTreeMap<String, Attr>,
}

impl Node {
    /// An integer attribute, or `default` when it is missing.
    pub fn int(&self, name: &str, default: i64) -> i64 {
        match self.attrs.get(name) {
            Some(Attr::Int(v)) => *v,
            _ => default,
        }
    }
    /// A float attribute, or `default` when it is missing.
    pub fn float(&self, name: &str, default: f32) -> f32 {
        match self.attrs.get(name) {
            Some(Attr::Float(v)) => *v,
            Some(Attr::Int(v)) => *v as f32,
            _ => default,
        }
    }
    /// A list attribute, or `None` when it is missing.
    pub fn ints(&self, name: &str) -> Option<Vec<i64>> {
        match self.attrs.get(name) {
            Some(Attr::Ints(v)) => Some(v.clone()),
            Some(Attr::Int(v)) => Some(vec![*v]),
            _ => None,
        }
    }
    /// A list of floats, or `None` when it is missing.
    pub fn floats(&self, name: &str) -> Option<Vec<f32>> {
        match self.attrs.get(name) {
            Some(Attr::Floats(v)) => Some(v.clone()),
            _ => None,
        }
    }
    /// A list of texts, or `None` when it is missing.
    pub fn strs(&self, name: &str) -> Option<Vec<String>> {
        match self.attrs.get(name) {
            Some(Attr::Strs(v)) => Some(v.clone()),
            _ => None,
        }
    }
    /// The subgraph in attribute `name`.
    pub fn body(&self, name: &str) -> Option<&Body> {
        match self.attrs.get(name) {
            Some(Attr::Graph(b)) => Some(b),
            _ => None,
        }
    }
    /// Every subgraph of the node.
    pub(crate) fn bodies(&self) -> impl Iterator<Item = &Body> {
        self.attrs.values().filter_map(|a| match a {
            Attr::Graph(b) => Some(&**b),
            _ => None,
        })
    }
    /// A text attribute, or `default` when it is missing.
    pub fn str(&self, name: &str, default: &str) -> String {
        match self.attrs.get(name) {
            Some(Attr::Str(v)) => v.clone(),
            _ => default.into(),
        }
    }
    /// Input `i`, if the node has it.
    pub fn input(&self, i: usize) -> Option<usize> {
        self.inputs.get(i).copied().flatten()
    }
}

impl Graph {
    /// Floating-point initializers of an imported graph, ready to become model parameters.
    /// Names match the initializer names in the ONNX file.
    pub fn parameters(&self, device: &Device) -> Vec<(String, Tensor)> {
        self.values
            .iter()
            .filter_map(|value| {
                let c = value.data.as_deref()?;
                if !matches!(c.dtype, DType::F32 | DType::F16 | DType::BF16 | DType::F64) {
                    return None;
                }
                Some((
                    value.name.clone(),
                    c.to_tensor().to_device(device).requires_grad(),
                ))
            })
            .collect()
    }

    /// Writes updated floating-point values back to matching initializers.
    pub fn set_parameters(&mut self, parameters: &BTreeMap<String, Tensor>) -> Result<()> {
        let mut replacements = Vec::with_capacity(parameters.len());
        for (name, updated) in parameters {
            let Some((id, value)) = self.values.iter().enumerate().find(|(_, v)| &v.name == name) else {
                return Err(Error::Format(format!("unknown parameter {name}")));
            };
            let Some(old) = value.data.as_deref() else {
                return Err(Error::Format(format!("{name} is not an initializer")));
            };
            if !matches!(old.dtype, DType::F32 | DType::F16 | DType::BF16 | DType::F64)
                || !updated.dtype().is_float() {
                return Err(Error::Format(format!("{name}: expected floating-point values")));
            }
            if updated.shape() != old.shape.as_slice() {
                return Err(Error::Format(format!(
                    "{}: shape {:?}, expected {:?}",
                    value.name,
                    updated.shape(),
                    old.shape
                )));
            }
            let dtype = old.dtype;
            let tensor = updated
                .to_device(&Device::cpu())
                .detach()
                .to_dtype(DType::F32);
            let values = tensor.to_vec();
            replacements.push((id, Arc::new(Const {
                dtype,
                shape: old.shape.clone(),
                data: Data::F32(values),
            })));
        }
        for (id, value) in replacements {
            self.values[id].data = Some(value);
        }
        Ok(())
    }

    /// The integer list a node takes as attribute `name` or, in newer operator sets, as constant
    /// input `i`. `None` if it has neither or the input is not constant.
    pub fn ints_of(&self, n: &Node, name: &str, i: usize) -> Option<Vec<i64>> {
        n.ints(name)
            .or_else(|| n.input(i).and_then(|v| self.constant(v)).map(Const::ints))
    }
}

/// A named value of the graph: an input, a constant or the output of a node.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    /// The name in the file.
    pub name: String,
    /// The type of its elements.
    pub dtype: DType,
    /// Known after [`Graph::specialize`], except for values whose shape depends on the data, such
    /// as the boxes that `NonMaxSuppression` keeps and whatever is computed from them.
    pub shape: Option<Vec<usize>>,
    /// The contents of a constant. `None` for what is only known when it runs.
    pub data: Option<Arc<Const>>,
    /// Smallest and largest elements seen by [`Graph::calibrate`].
    pub range: Option<(f32, f32)>,
    /// The codes that a constant came from, if it was quantized.
    pub quant: Option<Arc<QuantConst>>,
}

impl Value {
    /// Whether it holds floats, integers or booleans.
    pub fn kind(&self) -> Kind {
        Kind::of(self.dtype)
    }
}

/// What the file declares about an output.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Declared {
    /// `None` when it is missing or not a tensor.
    pub dtype: Option<DType>,
    /// `None` for a named or missing size.
    pub dims: Vec<Option<usize>>,
}

/// A model as ONNX describes it: operations over numbered values. See [the module](self).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    /// The operations, each after those it reads from.
    pub nodes: Vec<Node>,
    /// Every value: inputs, constants and results.
    pub values: Vec<Value>,
    /// What to give to run it, as indices in `values`.
    pub inputs: Vec<usize>,
    /// What it returns, as indices in `values`.
    pub outputs: Vec<usize>,
    /// Sizes the file declares for each input; `None` for a named or missing size.
    pub input_dims: Vec<Vec<Option<usize>>>,
    /// Inputs that are sequences, optional values or text, not tensors of numbers.
    pub sequences: Vec<usize>,
    /// Types and sizes the file declares for each output; empty if there is no file.
    pub declared: Vec<Declared>,
    /// Inputs and outputs for which the file says nothing about the shape, not even how many axes.
    /// Their sizes above are empty, like those of one with no axes.
    pub unshaped: Vec<usize>,
    /// Version of the default ONNX operator set, which changes some operators.
    pub opset: i64,
    /// Versions of the other sets the file uses, by domain.
    pub domains: BTreeMap<String, i64>,
}

impl Graph {
    /// Reads an ONNX model. Weights stored in separate files are read from the model's folder.
    pub fn load_onnx(path: impl AsRef<std::path::Path>) -> Result<Graph> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        onnx::parse(&bytes, path.parent())
    }

    /// Reads an ONNX model from memory; weights must be inside it.
    pub fn from_onnx_bytes(bytes: &[u8]) -> Result<Graph> {
        onnx::parse(bytes, None)
    }

    /// Reads a serialized ONNX `TensorProto`, the format of the test data next to ONNX models.
    /// Returns its name and contents.
    pub fn load_tensor(bytes: &[u8]) -> Result<(String, Const)> {
        onnx::tensor(bytes, None)
    }

    /// Adds a value and returns its index.
    pub fn add_value(&mut self, name: String, dtype: DType, shape: Option<Vec<usize>>) -> usize {
        self.values.push(Value {
            name,
            dtype,
            shape,
            data: None,
            range: None,
            quant: None,
        });
        self.values.len() - 1
    }

    /// Adds a constant value and returns its index.
    pub fn add_const(&mut self, name: String, c: Const) -> usize {
        self.add_shared(name, Arc::new(c))
    }

    fn add_shared(&mut self, name: String, c: Arc<Const>) -> usize {
        self.values.push(Value {
            name,
            dtype: c.dtype,
            shape: Some(c.shape.clone()),
            data: Some(c),
            range: None,
            quant: None,
        });
        self.values.len() - 1
    }

    /// The shape of value `v`. Panics if it is not known: see [`Value::shape`].
    pub fn shape(&self, v: usize) -> &[usize] {
        self.values[v]
            .shape
            .as_deref()
            .unwrap_or_else(|| panic!("shape of {} is unknown", self.values[v].name))
    }

    /// Whether the shapes of everything node `n` reads and writes are known.
    pub(crate) fn has_shapes(&self, n: &Node) -> bool {
        let mut all = n.inputs.iter().flatten().chain(&n.outputs);
        all.all(|&v| self.values[v].shape.is_some())
    }

    /// The contents of value `v`, if it is a constant.
    pub fn constant(&self, v: usize) -> Option<&Const> {
        self.values[v].data.as_deref()
    }

    /// Fixes the shape of every input, works out the shape of every value and computes on the
    /// host everything that only depends on constants, such as the shape arithmetic exporters
    /// leave in the graph. Engines that compile whole graphs need all of this. An `If` whose
    /// condition turns out constant is replaced by the branch it takes. The shape given for an
    /// input that is a sequence is ignored.
    pub fn specialize(&self, shapes: &[&[usize]]) -> Result<Graph> {
        if shapes.len() != self.inputs.len() {
            return Err(Error::Format(format!(
                "the graph has {} inputs, {} shapes given",
                self.inputs.len(),
                shapes.len()
            )));
        }
        for (i, (s, d)) in shapes.iter().zip(&self.input_dims).enumerate() {
            let fits =
                s.len() == d.len() && s.iter().zip(d).all(|(s, d)| d.is_none_or(|d| d == *s));
            let v = self.inputs[i];
            if !fits && !d.is_empty() && !self.sequences.contains(&v) {
                return Err(Error::Format(format!(
                    "input {} has shape {d:?}, not {s:?}",
                    self.values[self.inputs[i]].name
                )));
            }
        }
        let mut g = self.clone();
        for (&v, s) in g.inputs.iter().zip(shapes) {
            if !self.sequences.contains(&v) {
                g.values[v].shape = Some(s.to_vec());
            }
        }
        run::specialize(&mut g)?;
        g.remove_dead();
        Ok(g)
    }

    /// Nodes in order, without the ones whose outputs nobody reads.
    pub(crate) fn remove_dead(&mut self) {
        let mut live = vec![false; self.values.len()];
        for &o in &self.outputs {
            live[o] = true;
        }
        let mut keep = vec![false; self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate().rev() {
            if n.outputs
                .iter()
                .any(|&o| live[o] && self.values[o].data.is_none())
            {
                keep[i] = true;
                for v in n.inputs.iter().flatten() {
                    live[*v] = true;
                }
            }
        }
        let mut k = keep.into_iter();
        self.nodes.retain(|_| k.next().unwrap());
    }

    /// Number of nodes per operator, for reports.
    pub fn op_counts(&self) -> BTreeMap<String, usize> {
        let mut m = BTreeMap::new();
        for n in &self.nodes {
            *m.entry(n.op.clone()).or_insert(0) += 1;
        }
        m
    }
}

/// A device runtime that compiles graphs of several operations, such as the NPU runtimes. forja
/// hands it runs of consecutive nodes it [`supports`](Engine::supports); with every node
/// supported, the whole model is one program and the device never waits on the CPU.
pub trait Engine: Send + Sync {
    /// The name of the device, to show.
    fn name(&self) -> String;
    /// Whether node `n` of the specialized graph `g` can run inside a compiled graph.
    fn supports(&self, g: &Graph, n: &Node) -> bool;
    /// Refuses a graph that lacks something every program needs, with an error for the user.
    /// Otherwise the nodes the engine refuses run through forja.
    fn check(&self, _g: &Graph) -> Result<()> {
        Ok(())
    }
    /// Compiles nodes `nodes` of `g`, reading `inputs` and producing `outputs`, all float values.
    fn compile(
        &self,
        g: &Graph,
        nodes: &[usize],
        inputs: &[usize],
        outputs: &[usize],
    ) -> Result<Box<dyn Compiled>>;
}

/// A compiled graph. Buffers hold `f32` values in the shapes of the graph.
pub trait Compiled: Send {
    /// Computes `outputs` from `inputs`, in the order given to [`Engine::compile`].
    fn run(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) -> Result<()>;
}
