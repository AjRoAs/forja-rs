//! Running a specialized graph on a device.

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
use super::blocked::{self, Blocked};
use super::control::Slot;
use super::ops::{Val, upload, working};
use super::run::eval;
use super::split::{self, GraphBlock, Times};
use super::*;
use crate::placement::Devices;
use crate::{Calibration, QuantScheme};
use std::ops::Range;
use std::sync::Mutex;

/// An input or an output of a graph. Most are tensors; see [`Session::run_items`].
#[derive(Clone)]
pub enum Item {
    /// A tensor.
    Tensor(Tensor),
    /// A sequence of ONNX.
    Sequence(Vec<Item>),
    /// An optional value that is not there.
    Empty,
}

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
    /// Consecutive nodes that the CPU computes with the channels in blocks.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
    Blocked(Blocked),
}

/// A graph ready to run on one device, or cut in several parts to run on more. On devices with a
/// graph [`Engine`] (the NPUs reached through QNN and OpenVINO), runs of supported nodes are compiled
/// into one program each; the rest runs node by node, on the CPU for those devices.
pub struct Session {
    /// The one given, if it is cut.
    whole: Option<Graph>,
    pieces: Vec<Piece>,
    parts: Vec<Part>,
    measured: Vec<Times>,
}

/// The part of a graph that a device runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// The device that runs it.
    pub device: Device,
    /// Which of [`Graph::blocks`].
    pub blocks: Range<usize>,
    /// Which of the nodes of the graph given.
    pub nodes: Range<usize>,
}

/// A graph on one device.
pub(super) struct Piece {
    graph: Graph,
    device: Device,
    consts: Vec<Option<Slot>>,
    steps: Vec<Step>,
    /// Values that no step after each one reads, whose memory goes back at once.
    done: Vec<Vec<usize>>,
}

impl Session {
    /// `graph` must come from [`Graph::specialize`].
    pub fn new(graph: &Graph, device: &Device) -> Result<Session> {
        Session::whole(graph, device, true)
    }

    /// Cuts the graph to run on several devices, as [`Setup::place`](crate::Setup::place) does with
    /// models written in Rust: only the values that nodes on both sides of a cut use are copied from
    /// one to the next. What is dealt out are the [`Graph::blocks`], by the text that
    /// [`Devices::parse`] reads:
    ///
    /// - `cuda:0+cpu` fills the first device from the end of the graph, until its memory is full, and
    ///   goes on in the next. `20@cuda:0+cpu` puts there the last 20 blocks.
    /// - `auto` times every block and the whole graph on each device, with made-up inputs, and may also
    ///   put the start of the graph on the fast one. A graph that fits in one device is cut only if
    ///   that turns out faster. When it cannot run with such inputs, because it takes sequences or
    ///   refuses zeros, the devices are filled from the fastest one on.
    ///
    /// Cutting a graph that fits in the fast device makes it slower. It is for those that do not.
    ///
    /// ```
    /// use forja::graph::{Graph, Session};
    /// use forja::{Device, Tensor, placement::Devices};
    /// # let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mnist-12/model.onnx");
    /// let graph = Graph::load_onnx(model)?.specialize(&[&[1, 1, 28, 28]])?.optimized();
    /// let session = Session::split(&graph, &Devices::parse("cpu")?)?;
    /// let y = session.run(&[Tensor::zeros(&[1, 1, 28, 28], &Device::cpu())])?;
    /// assert_eq!(y[0].shape(), [1, 10]);
    /// # Ok::<(), forja::Error>(())
    /// ```
    pub fn split(graph: &Graph, devices: &Devices) -> Result<Session> {
        let blocks = graph.blocks();
        let (runs, measured) = split::place(graph, &blocks, devices)?;
        let mut session = Session::on(graph, &blocks, &runs, true)?;
        session.measured = measured;
        Ok(session)
    }

    /// Each run of blocks on its device.
    pub(super) fn on(
        graph: &Graph,
        blocks: &[GraphBlock],
        runs: &[(Device, Range<usize>)],
        compile: bool,
    ) -> Result<Session> {
        if let [(device, _)] = runs {
            return Session::whole(graph, device, compile);
        }
        let mut session = Session {
            whole: Some(graph.clone()),
            pieces: Vec::new(),
            parts: Vec::new(),
            measured: Vec::new(),
        };
        for (device, run) in runs {
            let nodes = blocks[run.start].nodes.start..blocks[run.end - 1].nodes.end;
            let section = graph.section(nodes.clone());
            session.pieces.push(Piece::new(&section, device, compile)?);
            session.parts.push(Part {
                device: device.clone(),
                blocks: run.clone(),
                nodes,
            });
        }
        Ok(session)
    }

    fn whole(graph: &Graph, device: &Device, compile: bool) -> Result<Session> {
        Ok(Session {
            whole: None,
            pieces: vec![Piece::new(graph, device, compile)?],
            parts: vec![Part {
                device: device.clone(),
                blocks: 0..graph.blocks().len(),
                nodes: 0..graph.nodes.len(),
            }],
            measured: Vec::new(),
        })
    }

    /// The device of each part of the graph, in the order they run.
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// The times that `auto` chose by in [`Session::split`]. Empty otherwise.
    pub fn measured(&self) -> &[Times] {
        &self.measured
    }

    /// The same without the device's graph engine nor blocks of channels: every node on its own, as
    /// on a GPU.
    pub fn node_by_node(graph: &Graph, device: &Device) -> Result<Session> {
        Session::whole(graph, device, false)
    }

    /// Number of compiled programs. With 1 and [`Session::host_nodes`] 0, the whole model runs on
    /// the device in one go.
    pub fn programs(&self) -> usize {
        self.steps()
            .filter(|(_, s)| matches!(s, Step::Compiled { .. }))
            .count()
    }

    /// Nodes that run one at a time through forja's operations.
    pub fn host_nodes(&self) -> usize {
        self.steps()
            .filter(|(_, s)| matches!(s, Step::Node(_)))
            .count()
    }

    /// Operators of the nodes left out of compiled programs.
    pub fn host_ops(&self) -> Vec<String> {
        self.steps()
            .filter_map(|(p, s)| match s {
                Step::Node(i) => Some(p.graph.nodes[*i].op.clone()),
                _ => None,
            })
            .collect()
    }

    fn steps(&self) -> impl Iterator<Item = (&Piece, &Step)> {
        self.pieces
            .iter()
            .flat_map(|p| p.steps.iter().map(move |s| (p, s)))
    }

    /// The graph that runs: with what was fused for the device, unless it is cut.
    pub fn graph(&self) -> &Graph {
        self.whole.as_ref().unwrap_or(&self.pieces[0].graph)
    }

    /// Runs the graph. Inputs may be on any device; outputs are on the session's device, that of
    /// the last part if there are several. Those that the file declares in a type of 16 bits or
    /// fewer have it; the others are `F32` or `I32`.
    pub fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let items: Vec<Item> = inputs.iter().cloned().map(Item::Tensor).collect();
        let out = self.run_items(&items)?.into_iter().map(|i| match i {
            Item::Tensor(t) => Ok(t),
            _ => Err(Error::Format(
                "an output is not a tensor: use Session::run_items".into(),
            )),
        });
        out.collect()
    }

    /// [`Session::run`] for models with inputs or outputs that are sequences or optional values.
    pub fn run_items(&self, inputs: &[Item]) -> Result<Vec<Item>> {
        self.run_watched(inputs, &mut |_, _| Ok(()))
    }

    /// [`Session::run_items`], showing each input and each tensor computed to `watch`.
    fn run_watched(
        &self,
        inputs: &[Item],
        watch: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Vec<Item>> {
        let g = self.graph();
        if inputs.len() != g.inputs.len() {
            return Err(Error::Format(format!(
                "{} inputs given, the graph takes {}",
                inputs.len(),
                g.inputs.len()
            )));
        }
        // What goes from one part to another, or is an output.
        let mut vals: Vec<Option<Slot>> = vec![None; g.values.len()];
        let input = |v: usize| g.inputs.iter().position(|&i| i == v);
        for (at, p) in self.pieces.iter().enumerate() {
            let mut ins = Vec::with_capacity(p.graph.inputs.len());
            for &v in &p.graph.inputs {
                let slot = match input(v) {
                    Some(i) => p.start(v, &inputs[i])?,
                    None => {
                        let later = self.pieces[at + 1..].iter();
                        let mut later = later.flat_map(|p| &p.graph.inputs).chain(&g.outputs);
                        // What nobody else reads is not held while the part runs.
                        let slot = if later.any(|&o| o == v) {
                            vals[v].clone()
                        } else {
                            vals[v].take()
                        };
                        slot.ok_or_else(|| not_computed(g, v))?.to_device(&p.device)
                    }
                };
                if let Some(x) = slot.val() {
                    watch(v, &x.t)?;
                }
                ins.push(slot);
            }
            let outs = p.run_watched(ins, watch)?;
            for (&v, slot) in p.graph.outputs.iter().zip(outs) {
                vals[v] = Some(slot);
            }
        }
        let last = &self.pieces[self.pieces.len() - 1];
        let out = g.outputs.iter().enumerate().map(|(i, &o)| {
            let slot = match (&vals[o], g.constant(o), input(o)) {
                (Some(slot), ..) => slot.to_device(&last.device),
                (None, Some(c), _) => Slot::Tensor(upload(c, &last.device)),
                (None, None, Some(i)) => last.start(o, &inputs[i])?,
                _ => return Err(not_computed(g, o)),
            };
            Ok(leave(&slot, g.declared.get(i).and_then(|d| d.dtype)))
        });
        out.collect()
    }

    /// One line per step, for logs.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        for (part, p) in self.parts.iter().zip(&self.pieces) {
            if self.parts.len() > 1 {
                let Part {
                    device,
                    blocks,
                    nodes,
                } = part;
                out += &format!("{}: blocks {blocks:?}, nodes {nodes:?}\n", device.name());
            }
            p.describe(&mut out);
        }
        out
    }
}

impl Piece {
    /// With `compile`, through the device's graph engine; and where values are in host memory, a
    /// graph in 8 bits computes on the codes and convolutions work with their channels in blocks.
    pub(super) fn new(graph: &Graph, device: &Device, compile: bool) -> Result<Piece> {
        let unknown = |v: &&usize| graph.values[**v].shape.is_none();
        let mut inputs = graph.inputs.iter();
        if let Some(&v) = inputs.find(|v| unknown(v) && !graph.sequences.contains(v)) {
            return Err(Error::Format(format!(
                "shape of {} unknown: specialize the graph first",
                graph.values[v].name
            )));
        }
        let mut g = graph.clone();
        let engine = if compile {
            device.0.graph_engine()
        } else {
            None
        };
        if let Some(e) = engine {
            e.check(&g)?;
        }
        let host = engine.is_none() && compile && Tensor::zeros(&[], device).as_slice().is_some();
        if host {
            g.fuse_integer();
        }
        let blocked = if host { in_blocks() } else { None };
        let mut steps = Vec::new();
        let mut run: Vec<usize> = Vec::new();
        let float = |v: usize| g.values[v].kind() == Kind::Float;
        let end = |run: Vec<usize>, steps: &mut Vec<Step>| match engine {
            _ if run.is_empty() => {}
            Some(e) => compile_or_split(&g, e, run, steps),
            None => block_or_not(&g, blocked, run, steps),
        };
        for (i, n) in g.nodes.iter().enumerate() {
            let ok = blocked.is_some_and(|b| fits_blocks(&g, n, b)) || engine.is_some_and(|e| {
                g.has_shapes(n)
                    && n.inputs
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
            end(std::mem::take(&mut run), &mut steps);
            steps.push(Step::Node(i));
        }
        end(run, &mut steps);
        // Constants that nodes run by forja read, uploaded once.
        let mut consts = vec![None; g.values.len()];
        for s in &steps {
            if let Step::Node(i) = s {
                for &v in g.nodes[*i].inputs.iter().flatten() {
                    if let (Some(c), None) = (g.constant(v), &consts[v]) {
                        consts[v] = Some(Slot::Tensor(upload(c, device)));
                    }
                }
            }
        }
        for &o in &g.outputs {
            if let (Some(c), None) = (g.constant(o), &consts[o]) {
                consts[o] = Some(Slot::Tensor(upload(c, device)));
            }
        }
        let mut done = vec![Vec::new(); steps.len()];
        let mut kept = vec![false; g.values.len()];
        g.outputs.iter().for_each(|&o| kept[o] = true);
        for (step, done) in steps.iter().zip(&mut done).rev() {
            let used: Vec<usize> = match step {
                Step::Node(i) => {
                    let n = &g.nodes[*i];
                    n.inputs
                        .iter()
                        .flatten()
                        .chain(&n.outputs)
                        .copied()
                        .collect()
                }
                Step::Compiled {
                    inputs, outputs, ..
                } => inputs.iter().chain(outputs).copied().collect(),
                #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
                Step::Blocked(b) => b.inputs.iter().chain(&b.outputs).copied().collect(),
            };
            for v in used {
                if !std::mem::replace(&mut kept[v], true) {
                    done.push(v);
                }
            }
        }
        Ok(Piece {
            graph: g,
            device: device.clone(),
            consts,
            steps,
            done,
        })
    }

    /// An input as its value while running.
    fn enter(&self, item: &Item, dtype: Option<DType>) -> Slot {
        match item {
            Item::Empty => Slot::Empty,
            Item::Sequence(v) => Slot::Sequence(v.iter().map(|i| self.enter(i, None)).collect()),
            Item::Tensor(t) => {
                let dtype = dtype.unwrap_or(t.dtype());
                // Exact values of small tensors of integers that are already on the host.
                let small = t.len() <= 1 << 16 && t.device() == &Device::cpu();
                let ints = Kind::of(t.dtype()) != Kind::Float && Kind::of(dtype) != Kind::Float;
                let ints = (small && ints).then(|| {
                    if t.dtype().bits() >= Some(32) {
                        let c = onnx::decode(t.dtype(), &t.to_bytes(), t.shape());
                        if let Data::I64(v) = c {
                            return Arc::new(v);
                        }
                    }
                    Arc::new(t.to_vec_i32().into_iter().map(i64::from).collect())
                });
                Slot::Tensor(Val {
                    t: t.to_device(&self.device).to_dtype(working(dtype)),
                    ints,
                })
            }
        }
    }

    pub(super) fn inputs(&self) -> &[usize] {
        &self.graph.inputs
    }
    pub(super) fn outputs(&self) -> &[usize] {
        &self.graph.outputs
    }

    /// Input `v` as its value while running, if its shape is right.
    fn start(&self, v: usize, item: &Item) -> Result<Slot> {
        let value = &self.graph.values[v];
        let dtype = match (item, &value.shape) {
            (Item::Tensor(t), Some(shape)) if t.shape() != shape => {
                return Err(Error::Format(format!(
                    "input {} has shape {:?}, the graph was specialized for {shape:?}",
                    value.name,
                    t.shape(),
                )));
            }
            (_, Some(_)) => Some(value.dtype),
            _ => None,
        };
        Ok(self.enter(item, dtype))
    }

    pub(super) fn run(&self, inputs: Vec<Slot>) -> Result<Vec<Slot>> {
        self.run_watched(inputs, &mut |_, _| Ok(()))
    }

    /// Takes its inputs on the device, in their order, and gives the outputs there.
    fn run_watched(
        &self,
        inputs: Vec<Slot>,
        watch: &mut dyn FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Vec<Slot>> {
        let g = &self.graph;
        let mut vals: Vec<Option<Slot>> = self.consts.clone();
        for (&v, slot) in g.inputs.iter().zip(inputs) {
            vals[v] = Some(slot);
        }
        for (s, done) in self.steps.iter().zip(&self.done) {
            match s {
                Step::Node(i) => {
                    let n = &g.nodes[*i];
                    let ins: Vec<Option<Slot>> = n
                        .inputs
                        .iter()
                        .map(|v| v.and_then(|v| vals[v].clone()))
                        .collect();
                    let outs = eval(n, &ins, g.opset, &self.device)?;
                    for (&o, s) in n.outputs.iter().zip(outs) {
                        if let Some(x) = s.val() {
                            watch(o, &x.t)?;
                        }
                        vals[o] = Some(s);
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
                        .map(|&v| match vals[v].as_ref().and_then(Slot::val) {
                            Some(x) => Ok(x.t.to_vec()),
                            None => Err(Error::Format(format!(
                                "{} is not a tensor",
                                g.values[v].name
                            ))),
                        })
                        .collect::<Result<_>>()?;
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
                        let t = Tensor::from_vec(data, g.shape(v), &self.device);
                        vals[v] = Some(Slot::Tensor(Val::new(t)));
                    }
                }
                #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
                Step::Blocked(b) => {
                    let host = b.inputs.iter().map(|&v| {
                        let x = vals[v].as_ref().and_then(Slot::val);
                        let x = x.and_then(|x| x.t.as_slice());
                        x.ok_or_else(|| {
                            let name = &g.values[v].name;
                            Error::Format(format!("{name} is not a tensor of floats"))
                        })
                    });
                    let outs = b.run(&host.collect::<Result<Vec<_>>>()?);
                    for (&v, data) in b.outputs.iter().zip(outs) {
                        let t = Tensor::from_vec(data, g.shape(v), &self.device);
                        vals[v] = Some(Slot::Tensor(Val::new(t)));
                    }
                }
            }
            done.iter().for_each(|&v| vals[v] = None);
        }
        let out = g.outputs.iter();
        out.map(|&o| vals[o].clone().ok_or_else(|| not_computed(g, o)))
            .collect()
    }

    fn describe(&self, out: &mut String) {
        let g = &self.graph;
        for s in &self.steps {
            match s {
                Step::Node(i) => {
                    *out += &format!("host: {} {}\n", g.nodes[*i].op, g.nodes[*i].name)
                }
                Step::Compiled {
                    nodes,
                    inputs,
                    outputs,
                    ..
                } => {
                    *out += &format!(
                        "{}: {} nodes, {} inputs, {} outputs\n",
                        self.device.name(),
                        nodes.len(),
                        inputs.len(),
                        outputs.len()
                    )
                }
                #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
                Step::Blocked(b) => *out += &format!("{}: {}\n", self.device.name(), b.describe()),
            }
        }
    }
}

fn not_computed(g: &Graph, v: usize) -> Error {
    Error::Format(format!("{} not computed", g.values[v].name))
}

impl Graph {
    /// Runs the graph on each of `samples`, on their device, and keeps the range of every value
    /// in [`Value::range`]. Devices that compute in 8 bits (the Edge TPU) take their scales from
    /// it, so the samples have to look like the real inputs: values outside the ranges seen here
    /// saturate. Call it after [`Graph::optimize`]; further calls widen the ranges.
    pub fn calibrate(&mut self, samples: &[Vec<Tensor>]) -> Result<()> {
        self.calibrate_by(samples, Calibration::MinMax)
    }

    /// [`Graph::calibrate`] with [`Calibration::Outliers`]: values far from the others are left out
    /// of the range of each sample, and the mean of the ranges is kept. It costs a sort of every
    /// value. Of further calls the last one counts.
    pub fn calibrate_by(&mut self, samples: &[Vec<Tensor>], how: Calibration) -> Result<()> {
        if how == Calibration::AbsMean {
            return Err(Error::Format(
                "AbsMean is for ternary weights, not for the values of a graph".into(),
            ));
        }
        // How many samples the mean holds, for each value.
        let mut seen = vec![0; self.values.len()];
        let Some(first) = samples.iter().flatten().next() else {
            return Err(Error::Format("no samples to calibrate with".into()));
        };
        let session = Session::node_by_node(self, first.device())?;
        for s in samples {
            let items: Vec<Item> = s.iter().cloned().map(Item::Tensor).collect();
            session.run_watched(&items, &mut |v, t| {
                let value = &mut self.values[v];
                if value.kind() != Kind::Float || t.is_empty() {
                    return Ok(());
                }
                let data = t.to_vec();
                if let Some(bad) = data.iter().find(|x| !x.is_finite()) {
                    return Err(Error::Format(format!("{} contains {bad}", value.name)));
                }
                if how != Calibration::MinMax {
                    let r = QuantScheme::affine(DType::U8).range(t, how);
                    let new = (r.min.item(), r.max.item());
                    let old = value.range.filter(|_| seen[v] > 0).unwrap_or(new);
                    seen[v] += 1;
                    let mean = |a: f32, b: f32| a + (b - a) / seen[v] as f32;
                    value.range = Some((mean(old.0, new.0), mean(old.1, new.1)));
                    return Ok(());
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

/// A value as an output that the file declares of type `dtype`.
fn leave(s: &Slot, dtype: Option<DType>) -> Item {
    match s {
        Slot::Empty => Item::Empty,
        Slot::Sequence(v) => Item::Sequence(v.iter().map(|s| leave(s, None)).collect()),
        Slot::Tensor(v) => Item::Tensor(match dtype {
            Some(d) if d.bits() <= Some(16) => v.t.to_dtype(d),
            _ => v.t.clone(),
        }),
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

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
use crate::backend::cpu_blocked::Isa as Blocks;
/// There are none here.
#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std")))]
#[derive(Clone, Copy)]
enum Blocks {}

/// The blocks of channels that this CPU computes best with. `FORJA_BLOCKS` is the most channels that
/// they may have: 8, or 0 for none.
fn in_blocks() -> Option<Blocks> {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
    {
        let most = std::env::var("FORJA_BLOCKS").ok().and_then(|v| v.parse().ok());
        Blocks::best(most.unwrap_or(usize::MAX))
    }
    #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std")))]
    None
}

fn fits_blocks(_g: &Graph, _n: &Node, blocks: Blocks) -> bool {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
    return blocked::supports(_g, _n, blocks);
    #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std")))]
    match blocks {}
}

/// Consecutive nodes that fit in blocks as one step, if it is worth it, or else one by one.
fn block_or_not(_g: &Graph, _blocks: Option<Blocks>, run: Vec<usize>, steps: &mut Vec<Step>) {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
    if let Some(isa) = _blocks {
        let (inputs, outputs) = boundary(_g, &run);
        if let Some(b) = Blocked::new(_g, isa, run.clone(), inputs, outputs) {
            return steps.push(Step::Blocked(b));
        }
    }
    steps.extend(run.into_iter().map(Step::Node));
}

/// The values that nodes `run` take from the others, and those that they give them.
fn boundary(g: &Graph, run: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut made = vec![false; g.values.len()];
    for &i in run {
        for &o in &g.nodes[i].outputs {
            made[o] = true;
        }
    }
    let mut inputs = Vec::new();
    for &i in run {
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
    (inputs, outputs)
}

/// Compiles consecutive nodes `run` of `g`.
fn compile_run(g: &Graph, e: &dyn Engine, run: Vec<usize>) -> Result<Step> {
    let (inputs, outputs) = boundary(g, &run);
    let program = e.compile(g, &run, &inputs, &outputs)?;
    Ok(Step::Compiled {
        program: Mutex::new(program),
        nodes: run,
        inputs,
        outputs,
    })
}
