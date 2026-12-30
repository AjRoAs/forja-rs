//! Differentiable execution of a subset of ONNX operators.

use super::control::Slot;
use super::ops::{Val, upload};
use super::run::eval_tracked;
use super::{Data, Graph, Node};
use crate::nn::Param;
use crate::{DType, Device, Error, Result, Tensor};
use std::collections::BTreeSet;
use std::sync::Arc;

/// The inputs of an operator that gradients go through.
enum Paths {
    All,
    Only(&'static [usize]),
}

/// `None` for an operator that is not trained. Others are compared with PyTorch in
/// `tests/onnx_train.rs`.
fn paths(op: &str) -> Option<Paths> {
    Some(match op {
        "Identity" | "Add" | "Sub" | "Mul" | "Div" | "MatMul" | "Gemm" | "Einsum" | "Sum" | "Mean" | "Max"
        | "Min" | "Concat" | "Neg" | "Abs" | "Exp" | "Log" | "Sqrt" | "Reciprocal" | "Sin" | "Cos" | "Erf"
        | "Relu" | "LeakyRelu" | "PRelu" | "Elu" | "Selu" | "Celu" | "Sigmoid" | "Tanh" | "Softplus"
        | "Softsign" | "HardSigmoid" | "HardSwish" | "Mish" | "Swish" | "Gelu" | "Softmax" | "LogSoftmax"
        | "Conv" | "ConvTranspose" | "LayerNormalization" | "RMSNormalization" | "InstanceNormalization"
        | "GroupNormalization" | "Tan" | "Asin" | "Acos" | "Atan" | "Sinh" | "Cosh" | "Asinh" | "Acosh" | "Atanh"
        | "ThresholdedRelu" | "Shrink" | "GridSample" => Paths::All,
        // The rest of their inputs are read on the host, or have no derivative.
        "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" | "Transpose" | "Expand" | "Tile" | "Split"
        | "Slice" | "Pad" | "Trilu" | "DepthToSpace" | "SpaceToDepth" | "Gather" | "GatherElements"
        | "CumSum" | "Pow" | "Clip" | "Cast" | "Dropout" | "MaxPool" | "AveragePool"
        | "GlobalAveragePool" | "GlobalMaxPool" | "LRN" | "LpNormalization" | "ReduceSum" | "ReduceMean"
        | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceL1" | "ReduceL2" | "ReduceSumSquare"
        | "ReduceLogSumExp" | "ReduceLogSum" | "Resize" | "Upsample" | "AffineGrid" | "RoiAlign" | "TopK" | "GatherND"
        | "Compress" | "ReverseSequence" | "LpPool" | "GlobalLpPool" | "SoftmaxCrossEntropyLoss" | "NegativeLogLikelihoodLoss" => Paths::Only(&[0]),
        "BatchNormalization" => Paths::Only(&[0, 1, 2]),
        "Where" => Paths::Only(&[1, 2]),
        "ScatterElements" | "Scatter" | "ScatterND" => Paths::Only(&[0, 2]),
        "TensorScatter" => Paths::Only(&[0, 1]),
        "OneHot" => Paths::Only(&[2]),
        // All but the lengths.
        "LSTM" | "GRU" | "RNN" => Paths::Only(&[0, 1, 2, 3, 5, 6, 7]),
        // The mask, the states of the cache and the tables too.
        "Attention" => Paths::Only(&[0, 1, 2, 3, 4, 5]),
        "RotaryEmbedding" => Paths::Only(&[0, 1, 2]),
        // Integers and booleans, which have no gradient.
        "Shape" | "Size" | "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" | "Not" | "And"
        | "Or" | "ArgMax" | "ArgMin" => Paths::All,
        // They only take shapes, limits and the like.
        "ConstantOfShape" | "Range" => Paths::Only(&[]),
        _ => return None,
    })
}

/// [`eval_tracked`], failing where a gradient would be lost instead of leaving it out.
fn step(n: &Node, ins: &[Option<Slot>], opset: i64, device: &Device) -> Result<Vec<Slot>> {
    let tracked = |s: &Slot| s.val().is_some_and(|v| v.t.is_tracked());
    let from: Vec<usize> = (0..ins.len())
        .filter(|&i| crate::tensor::grad_enabled() && ins[i].as_ref().is_some_and(tracked))
        .collect();
    let fail = |why: String| Err(Error::Format(format!("{} {}: {why}", n.op, n.name)));
    if let Some(Paths::Only(ways)) = paths(&n.op)
        && let Some(i) = from.iter().find(|i| !ways.contains(i))
    {
        return fail(format!("no gradient goes through input {i}, which depends on a parameter"));
    }
    let outs = eval_tracked(n, ins, opset, device)?;
    let lost = |s: &Slot| s.val().is_some_and(|v| v.t.dtype().is_float() && !v.t.is_tracked());
    if !from.is_empty() && outs.iter().take(n.outputs.len()).any(lost) {
        return fail("its result lost the gradient".into());
    }
    Ok(outs)
}

/// A node-by-node, differentiable ONNX session. Construct it from the original, unoptimized graph:
/// specialization and optimization can fold weights into constants and lose their identity.
///
/// Only operators explicitly supported for training are accepted, and running fails if a gradient
/// would be lost, as in an exponent that depends on a parameter. `BatchNormalization` keeps the
/// statistics of the file, as `eval()` does in PyTorch, and trains its scale and shift. Control flow,
/// custom operators and compiled graph engines are not supported.
pub struct TrainingSession {
    graph: Graph,
    device: Device,
    parameters: Vec<(usize, String, Param)>,
}

impl TrainingSession {
    /// Marks the named floating-point initializers as trainable.
    pub fn new(graph: &Graph, names: &[&str], device: &Device) -> Result<Self> {
        let mut seen = BTreeSet::new();
        let mut parameters = Vec::new();
        for &name in names {
            if !seen.insert(name) {
                return Err(Error::Format(format!("duplicate parameter {name}")));
            }
            let Some((id, value)) = graph
                .values
                .iter()
                .enumerate()
                .find(|(_, v)| v.name == name)
            else {
                return Err(Error::Format(format!("unknown parameter {name}")));
            };
            if graph.inputs.contains(&id) {
                return Err(Error::Format(format!(
                    "{name}: parameter is also a graph input"
                )));
            }
            let Some(c) = value.data.as_ref() else {
                return Err(Error::Format(format!("{name} is not an initializer")));
            };
            if !matches!(c.dtype, DType::F32 | DType::F16 | DType::BF16) {
                return Err(Error::Format(format!(
                    "{name}: unsupported parameter type {:?}",
                    c.dtype
                )));
            }
            parameters.push((
                id,
                name.to_string(),
                Param::new(&c.to_tensor().to_device(device)),
            ));
        }
        for n in &graph.nodes {
            let fail = |why: &str| Err(Error::Format(format!("{} {}: {why}", n.op, n.name)));
            if n.custom().is_some() || paths(&n.op).is_none() {
                return fail("not supported for training");
            }
            if n.op == "BatchNormalization" && (n.int("training_mode", 0) != 0 || n.outputs.len() > 1) {
                return fail("only trained with its statistics fixed: export the model for inference");
            }
        }
        Ok(Self {
            graph: graph.clone(),
            device: device.clone(),
            parameters,
        })
    }

    /// Parameters in the order requested, for an optimizer.
    pub fn params(&self) -> Vec<(String, Param)> {
        self.parameters
            .iter()
            .map(|(_, name, p)| (name.clone(), p.clone()))
            .collect()
    }

    /// Executes the graph with autograd enabled. Floating-point initializers and inputs use the
    /// same `F32` working precision as the inference session.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let g = &self.graph;
        if inputs.len() != g.inputs.len() {
            return Err(Error::Format(format!(
                "{} inputs given, expected {}",
                inputs.len(),
                g.inputs.len()
            )));
        }
        let mut vals: Vec<Option<Slot>> = g
            .values
            .iter()
            .map(|v| {
                v.data
                    .as_ref()
                    .map(|c| Slot::Tensor(upload(c, &self.device)))
            })
            .collect();
        for (id, _, p) in &self.parameters {
            let value = p.get().to_dtype(super::ops::working(g.values[*id].dtype));
            vals[*id] = Some(Slot::Tensor(Val::new(value)));
        }
        for (index, (&id, input)) in g.inputs.iter().zip(inputs).enumerate() {
            let declared = g.input_dims.get(index).map(Vec::as_slice).unwrap_or(&[]);
            if !declared.is_empty()
                && (input.rank() != declared.len()
                    || input
                        .shape()
                        .iter()
                        .zip(declared)
                        .any(|(a, b)| b.is_some_and(|b| *a != b)))
            {
                return Err(Error::Format(format!(
                    "{}: incompatible input shape {:?}",
                    g.values[id].name,
                    input.shape()
                )));
            }
            let value = input
                .to_device(&self.device)
                .to_dtype(super::ops::working(g.values[id].dtype));
            vals[id] = Some(Slot::Tensor(Val::new(value)));
        }
        for n in &g.nodes {
            let ins: Vec<_> = n
                .inputs
                .iter()
                .map(|id| id.and_then(|id| vals[id].clone()))
                .collect();
            let outs = step(n, &ins, g.opset, &self.device)?;
            for (&id, out) in n.outputs.iter().zip(outs) {
                vals[id] = Some(out);
            }
        }
        g.outputs
            .iter()
            .map(|&id| {
                vals[id]
                    .as_ref()
                    .and_then(Slot::val)
                    .map(|v| v.t.clone())
                    .ok_or_else(|| {
                        Error::Format(format!("{}: missing tensor output", g.values[id].name))
                    })
            })
            .collect()
    }

    /// A graph with the current parameter values, suitable for ONNX export.
    pub fn graph(&self) -> Graph {
        let mut graph = self.graph.clone();
        for (id, _, p) in &self.parameters {
            let old = graph.values[*id]
                .data
                .as_ref()
                .expect("validated initializer");
            let data = Data::F32(p.get().to_dtype(DType::F32).to_vec());
            let mut value = old.as_ref().clone();
            value.data = data;
            graph.values[*id].data = Some(Arc::new(value));
        }
        graph
    }
}
