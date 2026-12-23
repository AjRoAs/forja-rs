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

pub(crate) mod flatbuffer;
mod onnx;
mod optimize;
mod proto;
mod run;
mod session;
pub(crate) mod tflite;

pub use optimize::Report;
pub use session::Session;

pub(crate) use run::{axis, per_axis, window_pads};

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

use crate::{Error, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

/// What a value holds. Integers and booleans live on the host as `i64` while they are constants;
/// on a device they are `I32` and `Bool` tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Float,
    Int,
    Bool,
}

/// The contents of a constant.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
}

/// A tensor known before running: a weight, or the result of folding constants.
#[derive(Clone, Debug, PartialEq)]
pub struct Const {
    pub kind: Kind,
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Const {
    pub fn floats(&self) -> Vec<f32> {
        match &self.data {
            Data::F32(v) => v.clone(),
            Data::I64(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }
    pub fn ints(&self) -> Vec<i64> {
        match &self.data {
            Data::F32(v) => v.iter().map(|&x| x as i64).collect(),
            Data::I64(v) => v.clone(),
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub(crate) fn float(shape: Vec<usize>, data: Vec<f32>) -> Const {
        Const {
            kind: Kind::Float,
            shape,
            data: Data::F32(data),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Attr {
    Int(i64),
    Float(f32),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
    Str(String),
    Tensor(Const),
}

/// An operation with ONNX semantics: `op` is the ONNX operator name and the attributes keep their
/// ONNX names. `inputs` may have holes where ONNX leaves optional inputs out.
#[derive(Clone, Debug)]
pub struct Node {
    pub op: String,
    pub name: String,
    pub inputs: Vec<Option<usize>>,
    pub outputs: Vec<usize>,
    pub attrs: BTreeMap<String, Attr>,
}

impl Node {
    pub fn int(&self, name: &str, default: i64) -> i64 {
        match self.attrs.get(name) {
            Some(Attr::Int(v)) => *v,
            _ => default,
        }
    }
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
    pub fn floats(&self, name: &str) -> Option<Vec<f32>> {
        match self.attrs.get(name) {
            Some(Attr::Floats(v)) => Some(v.clone()),
            _ => None,
        }
    }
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
    /// The integer list a node takes as attribute `name` or, in newer operator sets, as constant
    /// input `i`. `None` if it has neither or the input is not constant.
    pub fn ints_of(&self, n: &Node, name: &str, i: usize) -> Option<Vec<i64>> {
        n.ints(name)
            .or_else(|| n.input(i).and_then(|v| self.constant(v)).map(Const::ints))
    }
}

/// A named value of the graph: an input, a constant or the output of a node.
#[derive(Clone, Debug)]
pub struct Value {
    pub name: String,
    pub kind: Kind,
    /// Known for every value after [`Graph::specialize`].
    pub shape: Option<Vec<usize>>,
    pub data: Option<Arc<Const>>,
    /// Smallest and largest elements seen by [`Graph::calibrate`].
    pub range: Option<(f32, f32)>,
}

#[derive(Clone, Debug)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub values: Vec<Value>,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// Sizes the file declares for each input; `None` for a named or missing size.
    pub input_dims: Vec<Vec<Option<usize>>>,
    /// Version of the default ONNX operator set, which changes some operators.
    pub opset: i64,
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
    pub fn add_value(&mut self, name: String, kind: Kind, shape: Option<Vec<usize>>) -> usize {
        self.values.push(Value {
            name,
            kind,
            shape,
            data: None,
            range: None,
        });
        self.values.len() - 1
    }

    /// Adds a constant value and returns its index.
    pub fn add_const(&mut self, name: String, c: Const) -> usize {
        self.values.push(Value {
            name,
            kind: c.kind,
            shape: Some(c.shape.clone()),
            data: Some(Arc::new(c)),
            range: None,
        });
        self.values.len() - 1
    }

    pub fn shape(&self, v: usize) -> &[usize] {
        self.values[v]
            .shape
            .as_deref()
            .unwrap_or_else(|| panic!("shape of {} is unknown", self.values[v].name))
    }

    pub fn constant(&self, v: usize) -> Option<&Const> {
        self.values[v].data.as_deref()
    }

    /// Fixes the shape of every input, works out the shape of every value and computes on the
    /// host everything that only depends on constants, such as the shape arithmetic exporters
    /// leave in the graph. Engines that compile whole graphs need all of this.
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
            if !fits && !d.is_empty() {
                return Err(Error::Format(format!(
                    "input {} has shape {d:?}, not {s:?}",
                    self.values[self.inputs[i]].name
                )));
            }
        }
        let mut g = self.clone();
        for (&v, s) in g.inputs.iter().zip(shapes) {
            g.values[v].shape = Some(s.to_vec());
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
    fn run(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) -> Result<()>;
}
