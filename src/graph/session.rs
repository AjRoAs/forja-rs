//! Running a specialized graph on a device.

use super::run::{Val, eval, upload};
use super::*;
use crate::{Device, Tensor};
use std::sync::Mutex;

enum Step {
    /// One node, through forja's operations on the device.
    Node(usize),
    /// Consecutive nodes compiled by the device's graph engine.
    Compiled {
        program: Mutex<Box<dyn Compiled>>,
        nodes: Vec<usize>,
        inputs: Vec<usize>,
        outputs: Vec<usize>,
    },
}

/// A graph ready to run on one device. On devices with a graph [`Engine`] (the NPUs reached
/// through QNN and OpenVINO), runs of supported nodes are compiled into one program each; the rest
/// runs node by node, on the CPU for those devices.
pub struct Session {
    graph: Graph,
    device: Device,
    consts: Vec<Option<Val>>,
    steps: Vec<Step>,
}

impl Session {
    /// `graph` must come from [`Graph::specialize`].
    pub fn new(graph: &Graph, device: &Device) -> Result<Session> {
        Session::build(graph, device, true)
    }

    /// The same without the device's graph engine: every node on its own, as on a GPU.
    pub fn node_by_node(graph: &Graph, device: &Device) -> Result<Session> {
        Session::build(graph, device, false)
    }

    fn build(graph: &Graph, device: &Device, compile: bool) -> Result<Session> {
        let used = graph
            .nodes
            .iter()
            .flat_map(|n| n.inputs.iter().flatten().chain(&n.outputs));
        if let Some(&v) = used
            .chain(&graph.inputs)
            .find(|&&v| graph.values[v].shape.is_none())
        {
            return Err(Error::Format(format!(
                "shape of {} unknown: specialize the graph first",
                graph.values[v].name
            )));
        }
        let g = graph.clone();
        let engine = if compile {
            device.0.graph_engine()
        } else {
            None
        };
        if let Some(e) = engine {
            e.check(&g)?;
        }
        let mut steps = Vec::new();
        let mut run: Vec<usize> = Vec::new();
        let float = |v: usize| g.values[v].kind == Kind::Float;
        for (i, n) in g.nodes.iter().enumerate() {
            let ok = engine.is_some_and(|e| {
                n.inputs
                    .iter()
                    .flatten()
                    .chain(&n.outputs)
                    .all(|&v| float(v) || g.constant(v).is_some())
                    && e.supports(&g, n)
            });
            if ok {
                run.push(i);
                continue;
            }
            if !run.is_empty() {
                compile_or_split(&g, engine.unwrap(), std::mem::take(&mut run), &mut steps);
            }
            steps.push(Step::Node(i));
        }
        if !run.is_empty() {
            compile_or_split(&g, engine.unwrap(), run, &mut steps);
        }
        // Constants that nodes run by forja read, uploaded once.
        let mut consts = vec![None; g.values.len()];
        for s in &steps {
            if let Step::Node(i) = s {
                for &v in g.nodes[*i].inputs.iter().flatten() {
                    if let (Some(c), None) = (g.constant(v), &consts[v]) {
                        consts[v] = Some(upload(c, device));
                    }
                }
            }
        }
        for &o in &g.outputs {
            if let (Some(c), None) = (g.constant(o), &consts[o]) {
                consts[o] = Some(upload(c, device));
            }
        }
        Ok(Session {
            graph: g,
            device: device.clone(),
            consts,
            steps,
        })
    }

    /// Number of compiled programs. With 1 and [`Session::host_nodes`] 0, the whole model runs on
    /// the device in one go.
    pub fn programs(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Step::Compiled { .. }))
            .count()
    }

    /// Nodes that run one at a time through forja's operations.
    pub fn host_nodes(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| matches!(s, Step::Node(_)))
            .count()
    }

    /// Operators of the nodes left out of compiled programs.
    pub fn host_ops(&self) -> Vec<String> {
        self.steps
            .iter()
            .filter_map(|s| match s {
                Step::Node(i) => Some(self.graph.nodes[*i].op.clone()),
                _ => None,
            })
            .collect()
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Runs the graph. Inputs may be on any device; outputs are on the session's device.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.run_watched(inputs, &mut |_, _| Ok(()))
    }

    /// [`Session::run`], showing each input and each value computed to `watch`.
    fn run_watched(
        &self,
        inputs: &[Tensor],
        watch: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Vec<Tensor>> {
        let g = &self.graph;
        if inputs.len() != g.inputs.len() {
            return Err(Error::Format(format!(
                "{} inputs given, the graph takes {}",
                inputs.len(),
                g.inputs.len()
            )));
        }
        let mut vals: Vec<Option<Val>> = self.consts.clone();
        for (&v, t) in g.inputs.iter().zip(inputs) {
            if t.shape() != g.shape(v) {
                return Err(Error::Format(format!(
                    "input {} has shape {:?}, the graph was specialized for {:?}",
                    g.values[v].name,
                    t.shape(),
                    g.shape(v)
                )));
            }
            watch(v, t)?;
            vals[v] = Some(Val {
                t: t.to_device(&self.device),
                ints: None,
            });
        }
        for s in &self.steps {
            match s {
                Step::Node(i) => {
                    let n = &g.nodes[*i];
                    let ins: Vec<Option<Val>> = n
                        .inputs
                        .iter()
                        .map(|v| v.and_then(|v| vals[v].clone()))
                        .collect();
                    let outs = eval(g, n, &ins, &self.device)?;
                    for (&o, v) in n.outputs.iter().zip(outs) {
                        watch(o, &v.t)?;
                        vals[o] = Some(v);
                    }
                }
                Step::Compiled {
                    program,
                    inputs,
                    outputs,
                    ..
                } => {
                    let host: Vec<Vec<f32>> = inputs
                        .iter()
                        .map(|&v| vals[v].as_ref().unwrap().t.to_vec())
                        .collect();
                    let mut outs: Vec<Vec<f32>> = outputs
                        .iter()
                        .map(|&v| vec![0.0; g.shape(v).iter().product()])
                        .collect();
                    {
                        let ins: Vec<&[f32]> = host.iter().map(Vec::as_slice).collect();
                        let mut o: Vec<&mut [f32]> =
                            outs.iter_mut().map(Vec::as_mut_slice).collect();
                        program.lock().unwrap().run(&ins, &mut o)?;
                    }
                    for (&v, data) in outputs.iter().zip(outs) {
                        vals[v] = Some(Val {
                            t: Tensor::from_vec(data, g.shape(v), &self.device),
                            ints: None,
                        });
                    }
                }
            }
        }
        g.outputs
            .iter()
            .map(|&o| {
                vals[o].as_ref().map(|v| v.t.clone()).ok_or_else(|| {
                    Error::Format(format!("output {} not computed", g.values[o].name))
                })
            })
            .collect()
    }

    /// One line per step, for logs.
    pub fn describe(&self) -> String {
        let g = &self.graph;
        let mut out = String::new();
        for s in &self.steps {
            match s {
                Step::Node(i) => out += &format!("host: {} {}\n", g.nodes[*i].op, g.nodes[*i].name),
                Step::Compiled {
                    nodes,
                    inputs,
                    outputs,
                    ..
                } => {
                    out += &format!(
                        "{}: {} nodes, {} inputs, {} outputs\n",
                        self.device.name(),
                        nodes.len(),
                        inputs.len(),
                        outputs.len()
                    )
                }
            }
        }
        out
    }
}

impl Graph {
    /// Runs the graph on each of `samples`, on their device, and keeps the range of every value
    /// in [`Value::range`]. Devices that compute in 8 bits (the Edge TPU) take their scales from
    /// it, so the samples have to look like the real inputs: values outside the ranges seen here
    /// saturate. Call it after [`Graph::optimize`]; further calls widen the ranges.
    pub fn calibrate(&mut self, samples: &[Vec<Tensor>]) -> Result<()> {
        let Some(first) = samples.iter().flatten().next() else {
            return Err(Error::Format("no samples to calibrate with".into()));
        };
        let session = Session::node_by_node(self, first.device())?;
        for s in samples {
            session.run_watched(s, &mut |v, t| {
                let value = &mut self.values[v];
                if value.kind != Kind::Float || t.is_empty() {
                    return Ok(());
                }
                let data = t.to_vec();
                if let Some(bad) = data.iter().find(|x| !x.is_finite()) {
                    return Err(Error::Format(format!("{} contains {bad}", value.name)));
                }
                let start = value.range.unwrap_or((f32::INFINITY, f32::NEG_INFINITY));
                let range = data
                    .iter()
                    .fold(start, |(lo, hi), &x| (lo.min(x), hi.max(x)));
                value.range = Some(range);
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// Compiles `run`. Vendor compilers refuse some graphs that their operator lists allow, and it
/// varies with the SDK and the chip; then the run is split in halves until each part compiles or
/// is a single node, which runs through forja. `FORJA_GRAPH_LOG=1` prints the refusals.
fn compile_or_split(g: &Graph, e: &dyn Engine, run: Vec<usize>, steps: &mut Vec<Step>) {
    match compile_run(g, e, run.clone()) {
        Ok(step) => steps.push(step),
        Err(err) => {
            if std::env::var_os("FORJA_GRAPH_LOG").is_some() {
                let first = &g.nodes[run[0]];
                eprintln!(
                    "{}: {} nodes from {} {} refused: {err}",
                    e.name(),
                    run.len(),
                    first.op,
                    first.name
                );
            }
            if run.len() == 1 {
                steps.push(Step::Node(run[0]));
            } else {
                let (a, b) = run.split_at(run.len() / 2);
                compile_or_split(g, e, a.to_vec(), steps);
                compile_or_split(g, e, b.to_vec(), steps);
            }
        }
    }
}

/// Compiles consecutive nodes `run` of `g`.
fn compile_run(g: &Graph, e: &dyn Engine, run: Vec<usize>) -> Result<Step> {
    let mut made = vec![false; g.values.len()];
    for &i in &run {
        for &o in &g.nodes[i].outputs {
            made[o] = true;
        }
    }
    let mut inputs = Vec::new();
    for &i in &run {
        for &v in g.nodes[i].inputs.iter().flatten() {
            if !made[v] && g.constant(v).is_none() && !inputs.contains(&v) {
                inputs.push(v);
            }
        }
    }
    let inside: std::collections::HashSet<usize> = run.iter().copied().collect();
    let mut outputs = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if inside.contains(&i) {
            continue;
        }
        for &v in n.inputs.iter().flatten() {
            if made[v] && !outputs.contains(&v) {
                outputs.push(v);
            }
        }
    }
    for &o in &g.outputs {
        if made[o] && !outputs.contains(&o) {
            outputs.push(o);
        }
    }
    let program = e.compile(g, &run, &inputs, &outputs)?;
    Ok(Step::Compiled {
        program: Mutex::new(program),
        nodes: run,
        inputs,
        outputs,
    })
}
