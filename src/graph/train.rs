//! Differentiable execution of a subset of ONNX operators.

use super::control::Slot;
use super::ops::{Val, upload};
use super::run::eval_tracked;
use super::{Data, Graph};
use crate::nn::Param;
use crate::{DType, Device, Error, Result, Tensor};
use std::collections::BTreeSet;
use std::sync::Arc;

/// A node-by-node, differentiable ONNX session. Construct it from the original, unoptimized graph:
/// specialization and optimization can fold weights into constants and lose their identity.
///
/// Only operators explicitly supported for training are accepted. This does not update ONNX
/// running statistics or support control flow, custom operators, or compiled graph engines.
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
            if n.custom().is_some()
                || !matches!(
                    n.op.as_str(),
                    "Identity"
                        | "Add"
                        | "Sub"
                        | "Mul"
                        | "Div"
                        | "MatMul"
                        | "Gemm"
                        | "Relu"
                        | "Sigmoid"
                        | "Tanh"
                        | "Neg"
                        | "Exp"
                        | "Log"
                        | "Sqrt"
                )
            {
                return Err(Error::Format(format!(
                    "{} {}: not supported for training",
                    n.op, n.name
                )));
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
            let outs = eval_tracked(n, &ins, g.opset, &self.device)?;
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
