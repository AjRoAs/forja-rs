//! A graph on several devices: where to cut it, and which device takes each part.
//!
//! The rules are those of [`crate::placement`]. What a model written in Rust tells by the names of
//! its weights, a graph tells by what crosses between its nodes: see [`Graph::blocks`].

use super::control::Slot;
use super::ops::{Val, working};
use super::session::Piece;
use super::*;
use crate::flow::{Flow, FlowBlock, finish};
use crate::links::wake;
use crate::placement::{Devices, Seating, Shared, Size, Sizes};
use crate::placement::{as_told, fill, no_room, rank, seats, shortest, worth};
use std::ops::Range;
use std::time::{Duration, Instant};

/// No block has more than this part of the weights, unless a single node does.
const PARTS: usize = 32;

/// Consecutive nodes of a graph that go to the same device. See [`Graph::blocks`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphBlock {
    /// Which nodes of the graph.
    pub nodes: Range<usize>,
    /// Bytes of the constants its nodes read, those shared with other blocks included.
    pub weights: usize,
    /// Bytes that a device needs from the one before it if the graph is cut here. 0 in the first.
    pub crosses: usize,
}

/// What `auto` measured on a device, to split a graph.
#[derive(Clone, Debug)]
pub struct Times {
    /// The device that was measured.
    pub device: Device,
    /// Each block on its own. `None` for one with no room there.
    pub blocks: Vec<Option<Duration>>,
    /// The whole graph and reading its outputs, if it fits.
    pub whole: Option<Duration>,
}

/// Bytes of a tensor while running.
fn bytes(dtype: DType, shape: &[usize]) -> usize {
    let bits = working(dtype).bits().unwrap_or(32);
    (shape.iter().product::<usize>() * bits).div_ceil(8)
}

impl Graph {
    /// The nodes that read each value first and last, and the one that makes it.
    fn spans(&self) -> Spans {
        let mut u = Spans {
            made: vec![None; self.values.len()],
            last: vec![None; self.values.len()],
        };
        for (i, n) in self.nodes.iter().enumerate() {
            n.outputs.iter().for_each(|&v| u.made[v] = Some(i));
            n.inputs.iter().flatten().for_each(|&v| u.last[v] = Some(i));
        }
        // Outputs are read after the end.
        for &v in &self.outputs {
            u.last[v] = Some(self.nodes.len());
        }
        u
    }

    /// Bytes of the values that nodes before `p` make and those from `p` on read, for every `p`.
    /// `None` where one of them is a sequence or has a size known only when running.
    fn crossings(&self) -> Vec<Option<usize>> {
        let (n, uses) = (self.nodes.len(), self.spans());
        let mut out = vec![Some(0); n + 1];
        for (v, value) in self.values.iter().enumerate() {
            if let (Some(made), Some(last)) = (uses.made[v], uses.last[v])
                && value.data.is_none()
            {
                let size = value.shape.as_ref().map(|s| bytes(value.dtype, s));
                for at in &mut out[made + 1..=last] {
                    *at = at.zip(size).map(|(a, b)| a + b);
                }
            }
        }
        out
    }

    /// The constants that a node reads, each once.
    fn weights(&self, node: usize) -> Vec<usize> {
        let mut all: Vec<usize> = self.nodes[node].inputs.iter().flatten().copied().collect();
        all.sort_unstable();
        all.dedup();
        all.retain(|&v| self.constant(v).is_some());
        all
    }

    fn weight(&self, v: usize) -> usize {
        self.constant(v).map_or(0, |c| bytes(c.dtype, &c.shape))
    }

    /// The blocks that [`Session::split`] deals out among devices: runs of nodes with up to 1/32 of
    /// the weights each, or with a single node that has more, cut where the fewest bytes cross. In
    /// `20@cuda:0+cpu`, the 20 are these. The graph must come from [`Graph::specialize`], and the
    /// numbers change with [`Graph::optimize`].
    pub fn blocks(&self) -> Vec<GraphBlock> {
        let n = self.nodes.len();
        let cross = self.crossings();
        // Each constant counts where it is first read.
        let mut seen = vec![false; self.values.len()];
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let new = self.weights(i);
            let new = new
                .iter()
                .filter(|&&v| !std::mem::replace(&mut seen[v], true));
            weights.push(new.map(|&v| self.weight(v)).sum::<usize>());
        }
        let most = weights.iter().sum::<usize>().div_ceil(PARTS);
        // The fewest bytes over all the cuts of the nodes before each one, and the cut before it.
        let mut best: Vec<Option<(usize, usize)>> = vec![None; n + 1];
        best[0] = Some((0, 0));
        for end in 1..=n {
            let Some(here) = (if end == n { Some(0) } else { cross[end] }) else {
                continue;
            };
            let (mut total, mut heavy) = (0, 0);
            let mut found: Option<(usize, usize)> = None;
            for start in (0..end).rev() {
                total += weights[start];
                heavy += usize::from(weights[start] > 0);
                // Where nothing can be cut in time, the block grows.
                if total > most && heavy > 1 && found.is_some() {
                    break;
                }
                if let Some((cost, _)) = best[start]
                    && found.is_none_or(|(least, _)| cost < least)
                {
                    found = Some((cost, start));
                }
            }
            // One more so that a cut that nothing crosses is not free.
            best[end] = found.map(|(cost, start)| (cost + here + 1, start));
        }
        let mut out = Vec::new();
        let mut end = n;
        while end > 0 {
            let (_, start) = best[end].expect("the whole graph is a block at worst");
            let mut read: Vec<usize> = (start..end).flat_map(|i| self.weights(i)).collect();
            read.sort_unstable();
            read.dedup();
            out.push(GraphBlock {
                nodes: start..end,
                weights: read.iter().map(|&v| self.weight(v)).sum(),
                crosses: cross[start].unwrap_or(0),
            });
            end = start;
        }
        out.reverse();
        out
    }

    /// The largest sum of the values alive at once, as they are computed: in 32 bits.
    fn alive(&self) -> usize {
        let uses = self.spans();
        let mut change = vec![0i64; self.nodes.len() + 2];
        for (v, value) in self.values.iter().enumerate() {
            let input = self.inputs.contains(&v);
            let (Some(shape), None) = (&value.shape, &value.data) else {
                continue;
            };
            let Some(made) = uses.made[v].or(input.then_some(0)) else {
                continue;
            };
            let size = 4 * shape.iter().product::<usize>() as i64;
            change[made] += size;
            change[uses.last[v].unwrap_or(made) + 1] -= size;
        }
        let mut now = 0;
        let peak = change.iter().map(|c| {
            now += c;
            now
        });
        peak.max().unwrap_or(0) as usize
    }

    fn sizes(&self, blocks: &[GraphBlock]) -> Sizes {
        let mut readers: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (b, block) in blocks.iter().enumerate() {
            for v in block.nodes.clone().flat_map(|i| self.weights(i)) {
                let r = readers.entry(v).or_default();
                if r.last() != Some(&b) {
                    r.push(b);
                }
            }
        }
        let mut made = self.nodes.iter().flat_map(|n| &n.outputs);
        let unknown = made.any(|&v| self.values[v].shape.is_none());
        let mut s = Sizes {
            blocks: vec![Size::default(); blocks.len()],
            work: WORK + 3 * self.alive() + if unknown { UNKNOWN } else { 0 },
            ..Sizes::default()
        };
        for (v, blocks) in readers {
            let size = Size::of(self.weight(v));
            match blocks[..] {
                [b] => s.blocks[b].add(size),
                _ => s.shared.push(Shared {
                    size,
                    parts: blocks.iter().map(|b| b + 1).collect(),
                }),
            }
        }
        s
    }

    /// The nodes of `run` as a graph with the same values: it takes what they read from outside and
    /// gives what is read after them.
    pub(super) fn section(&self, run: Range<usize>) -> Graph {
        let uses = self.spans();
        let nodes = self.nodes[run.clone()].to_vec();
        let mut inputs = Vec::new();
        for &v in nodes.iter().flat_map(|n| n.inputs.iter().flatten()) {
            let outside = uses.made[v].is_none_or(|m| m < run.start);
            if outside && self.constant(v).is_none() && !inputs.contains(&v) {
                inputs.push(v);
            }
        }
        let made = nodes.iter().flat_map(|n| &n.outputs).copied();
        let outputs = made.filter(|&v| uses.last[v] >= Some(run.end)).collect();
        Graph {
            nodes,
            values: self.values.clone(),
            sequences: self.sequences.clone(),
            input_dims: Vec::new(),
            declared: Vec::new(),
            unshaped: Vec::new(),
            domains: self.domains.clone(),
            inputs,
            outputs,
            opset: self.opset,
        }
    }
}

/// Memory to compute in, besides three times that of the values. With this, 14 models of the ONNX
/// model zoo run on GPUs that have no more than what is counted for them.
const WORK: usize = 64 << 20;
/// For values whose size depends on the data: what FasterRCNN and MaskRCNN need for their regions.
const UNKNOWN: usize = 1 << 30;

struct Spans {
    made: Vec<Option<usize>>,
    last: Vec<Option<usize>>,
}

/// Consecutive blocks on one device.
pub(super) type Run = (Device, Range<usize>);

fn runs(list: &[Device], seats: &[usize]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for (b, &at) in seats.iter().enumerate() {
        match out.last_mut() {
            Some((d, run)) if *d == list[at] => run.end = b + 1,
            _ => out.push((list[at].clone(), b..b + 1)),
        }
    }
    out
}

/// Decides which device takes each block. The times are those that `auto` took.
pub(super) fn place(
    g: &Graph,
    blocks: &[GraphBlock],
    devices: &Devices,
) -> Result<(Vec<Run>, Vec<Times>)> {
    let list: Vec<Device> = devices.iter().cloned().collect();
    if !devices.is_split() || blocks.is_empty() {
        return Ok((vec![(devices.main().clone(), 0..blocks.len())], Vec::new()));
    }
    let sizes = g.sizes(blocks);
    let seats = seats(devices);
    if !devices.is_auto() {
        let seating = as_told(&sizes, devices, &seats)?;
        return Ok((runs(&list, &seating.blocks), Vec::new()));
    }
    let Some(samples) = Samples::new(g, blocks) else {
        // Without times, the devices are filled from the one with the fastest products.
        let seating = fill(&sizes, &seats).map_err(|_| no_room(&sizes))?;
        return Ok((runs(&list, &seating.blocks), Vec::new()));
    };
    let mut times: Vec<Times> = Vec::new();
    let mut copies = Vec::new();
    let mut usable = Vec::new();
    for (device, seat) in list.iter().zip(&seats) {
        let room = seat.room.map(|room| room.saturating_sub(sizes.work));
        let alone = fill(&sizes, std::slice::from_ref(seat)).is_ok();
        let measured = crate::attempt(|| -> Result<_> {
            let blocks = samples.blocks(device, &sizes, room, seat.exact)?;
            Ok((blocks, copy_times(device)))
        });
        // One that fails, for lack of memory say, is left out.
        if let Ok(Ok((blocks, copy))) = measured {
            let whole = alone.then(|| samples.time(&[(device.clone(), 0..blocks.len())]));
            times.push(Times {
                device: device.clone(),
                blocks,
                whole: whole.and_then(Result::ok),
            });
            copies.push(copy);
            usable.push(seat.clone());
        }
        device.release_memory()?;
    }
    // Another program can hold a device for as long as it was timed: the ones that may be the fastest
    // are timed again, some time later.
    let best = times.iter().filter_map(|t| t.whole).min();
    for t in &mut times {
        if let Some(whole) = t.whole.filter(|&w| best.is_some_and(|b| w < 3 * b)) {
            let again = samples.time(&[(t.device.clone(), 0..blocks.len())]);
            t.whole = Some(again.map_or(whole, |again| again.min(whole)));
            t.device.release_memory()?;
        }
    }
    let taken = choose(&sizes, blocks, &usable, &times, &copies);
    let list: Vec<Device> = times.iter().map(|t| t.device.clone()).collect();
    let chosen = match taken {
        (Some(one), Some((expected, two))) if worth(expected, one.0) => {
            // The blocks were timed apart: only the split at work shows that it is faster.
            let split = samples.time(&runs(&list, &two.blocks));
            list.iter().try_for_each(Device::release_memory)?;
            match split {
                Ok(split) if worth(split.as_secs_f64(), one.0) => two,
                _ => one.1,
            }
        }
        (Some(one), _) => one.1,
        (None, Some(two)) => two.1,
        (None, None) => return Err(no_room(&sizes)),
    };
    Ok((runs(&list, &chosen.blocks), times))
}

/// Seconds of each block. Waiting for each one adds time that the whole graph does not take, so they
/// add up to that of the whole.
fn scaled(t: &Times) -> Vec<f64> {
    let secs = |t: &Option<Duration>| t.map_or(f64::INFINITY, |t| t.as_secs_f64());
    let all: Vec<f64> = t.blocks.iter().map(secs).collect();
    let sum: f64 = all.iter().sum();
    let scale = match t.whole {
        Some(whole) if sum.is_finite() && sum > 0.0 => whole.as_secs_f64() / sum,
        _ => 1.0,
    };
    all.iter().map(|s| s * scale).collect()
}

impl Flow {
    /// The blocks that [`Graph::blocks`] finds in a graph, timed on each device with made-up inputs,
    /// which come from the first one and whose results go back there. The graph must come from
    /// [`Graph::specialize`]. [`Session::split`] takes the [`Plan::devices`](crate::flow::Plan::devices)
    /// of its plans.
    ///
    /// A block that fails on a device, or has no room there, cannot go there. An error if one has
    /// nowhere to go, or if the graph does not run with made-up inputs: if it takes sequences, say.
    pub fn graph(graph: &Graph, devices: &[Device]) -> Result<Flow> {
        let fail = |why: &str| Err(Error::Device(why.into()));
        let blocks = graph.blocks();
        let sizes = graph.sizes(&blocks);
        let mut flow = Flow::on(devices, sizes.work)?;
        flow.home = Some(0);
        let Some(samples) = Samples::new(graph, &blocks) else {
            return fail("the graph does not run with made-up inputs, so it cannot be timed");
        };
        flow.crosses = blocks.iter().map(|b| b.crosses).collect();
        flow.crosses.push(samples.leaves);
        let input = |t: &Item| match t {
            Item::Tensor(t) => bytes(t.dtype(), t.shape()),
            _ => 0,
        };
        flow.crosses[0] = samples.inputs.iter().map(input).sum();
        let none = vec![None; blocks.len()];
        let mut seconds: Vec<Vec<Option<f64>>> = Vec::new();
        let list = Devices::new(devices.iter().map(|d| (d.clone(), None)))?;
        for (device, seat) in devices.iter().zip(seats(&list)) {
            let room = seat.room.map(|room| room.saturating_sub(sizes.work));
            let alone = fill(&sizes, std::slice::from_ref(&seat)).is_ok();
            let timed = crate::attempt(|| samples.blocks(device, &sizes, room, seat.exact));
            seconds.push(match timed.and_then(|r| r) {
                Ok(times) => {
                    let whole = alone.then(|| samples.time(&[(device.clone(), 0..blocks.len())]));
                    let all = scaled(&Times {
                        device: device.clone(),
                        blocks: times,
                        whole: whole.and_then(Result::ok),
                    });
                    all.iter().map(|&s| s.is_finite().then_some(s)).collect()
                }
                Err(_) => none.clone(),
            });
            device.release_memory()?;
        }
        for (i, block) in blocks.iter().enumerate() {
            let seconds: Vec<Option<f64>> = seconds.iter().map(|s| s[i]).collect();
            if seconds.iter().all(Option::is_none) {
                return fail(&format!("block {i} runs on none of the devices"));
            }
            flow.blocks.push(FlowBlock {
                weights: block.weights,
                memory: sizes.of_blocks(i..i + 1, false).max(block.weights),
                seconds,
            });
        }
        Ok(flow)
    }
}

type Chosen = (
    Option<crate::placement::Timed>,
    Option<crate::placement::Timed>,
);

/// The fastest device alone and the fastest split, from what was measured. `copies` has the seconds
/// that a copy takes on each device, and those of each byte.
fn choose(
    sizes: &Sizes,
    blocks: &[GraphBlock],
    seats: &[crate::placement::Seat],
    times: &[Times],
    copies: &[(f64, f64)],
) -> Chosen {
    let table: Vec<Vec<f64>> = times.iter().map(scaled).collect();
    // A block with no room counts as on the slowest device, to compare the others.
    let slowest = |b: usize| {
        let all = table.iter().map(|t| t[b]).filter(|s| s.is_finite());
        all.fold(0.0, f64::max)
    };
    let speed = |i: usize| -> f64 {
        let one = |(b, &s): (usize, &f64)| if s.is_finite() { s } else { slowest(b) };
        table[i].iter().enumerate().map(one).sum()
    };
    let mut order: Vec<usize> = (0..table.len()).collect();
    order.sort_by(|&a, &b| speed(a).total_cmp(&speed(b)));
    let time = |t: &Seating| {
        if let Some(&first) = t.blocks.first()
            && t.blocks.iter().all(|&d| d == first)
        {
            return times[first]
                .whole
                .map_or(f64::INFINITY, |t| t.as_secs_f64());
        }
        let mut total: f64 = t.blocks.iter().enumerate().map(|(b, &d)| table[d][b]).sum();
        for (b, pair) in t.blocks.windows(2).enumerate() {
            if pair[0] != pair[1] {
                let size = blocks[b + 1].crosses as f64;
                let cost = |d: usize| copies[d].0 + copies[d].1 * size;
                total += cost(pair[0]) + cost(pair[1]);
            }
        }
        total
    };
    let (single, split) = rank(sizes, seats, &order, true, time);
    let finite = |t: &crate::placement::Timed| t.0.is_finite();
    (single.filter(finite), split.filter(finite))
}

/// Seconds to copy something between a device and the host, and those of each byte.
fn copy_times(device: &Device) -> (f64, f64) {
    const LARGE: usize = 1 << 20;
    if *device == Device::cpu() {
        return (0.0, 0.0);
    }
    let there_and_back = |len: usize| {
        let host = Tensor::zeros(&[len], &Device::cpu());
        shortest(3, || {
            host.to_device(device).to_vec();
        })
    };
    let (small, large) = (there_and_back(1), there_and_back(LARGE));
    (small / 2.0, (large - small).max(0.0) / (8 * LARGE) as f64)
}

/// Values to run each block with.
struct Samples<'a> {
    graph: &'a Graph,
    blocks: &'a [GraphBlock],
    inputs: Vec<Item>,
    /// What enters each block, on the CPU.
    enter: Vec<Vec<Slot>>,
    /// Bytes of the outputs of the graph.
    leaves: usize,
}

impl<'a> Samples<'a> {
    /// Runs the graph once on the CPU, a block at a time. `None` if it cannot run with made-up
    /// inputs: it takes sequences, or fails with zeros.
    fn new(graph: &'a Graph, blocks: &'a [GraphBlock]) -> Option<Samples<'a>> {
        let cpu = Device::cpu();
        let input = |v: &usize| {
            let value = &graph.values[*v];
            let shape = value
                .shape
                .as_ref()
                .filter(|_| !graph.sequences.contains(v))?;
            let fill = if value.kind() == Kind::Float {
                0.01
            } else {
                0.0
            };
            let t = Tensor::full(fill, shape, &cpu);
            Some(t.to_dtype(working(value.dtype)))
        };
        let inputs: Vec<Tensor> = graph.inputs.iter().map(input).collect::<Option<_>>()?;
        let mut now: Vec<Option<Slot>> = vec![None; graph.values.len()];
        for (&v, t) in graph.inputs.iter().zip(&inputs) {
            now[v] = Some(Slot::Tensor(Val::new(t.clone())));
        }
        let mut enter = Vec::new();
        for block in blocks {
            let piece = Piece::new(&graph.section(block.nodes.clone()), &cpu, false).ok()?;
            let ins: Vec<Slot> = piece
                .inputs()
                .iter()
                .map(|&v| now[v].clone())
                .collect::<Option<_>>()?;
            let outs = piece.run(ins.clone()).ok()?;
            for (&v, slot) in piece.outputs().iter().zip(outs) {
                now[v] = Some(slot);
            }
            enter.push(ins);
        }
        let output = |&v: &usize| now[v].as_ref().map_or(0, stored);
        Some(Samples {
            leaves: graph.outputs.iter().map(output).sum(),
            graph,
            blocks,
            inputs: inputs.into_iter().map(Item::Tensor).collect(),
            enter,
        })
    }

    /// The time of each block on a device with `room` for weights, loading as many as fit at once.
    fn blocks(
        &self,
        device: &Device,
        sizes: &Sizes,
        room: Option<usize>,
        exact: bool,
    ) -> Result<Vec<Option<Duration>>> {
        const ROUNDS: usize = 4;
        const LEAST: Duration = Duration::from_millis(50);
        let n = self.blocks.len();
        let mut best = vec![None; n];
        let mut start = 0;
        while start < n {
            let mut end = start + 1;
            let fits = |run: Range<usize>| {
                let need = sizes.of_blocks(run, exact);
                room.is_none_or(|room| need <= room)
            };
            if !fits(start..end) {
                start = end;
                continue;
            }
            while end < n && fits(start..end + 1) {
                end += 1;
            }
            let mut loaded = Vec::new();
            for b in start..end {
                let nodes = self.blocks[b].nodes.clone();
                let piece = Piece::new(&self.graph.section(nodes), device, true)?;
                let ins: Vec<Slot> = self.enter[b].iter().map(|s| s.to_device(device)).collect();
                loaded.push((b, piece, ins));
            }
            wake(&[device])?;
            let (all, mut round) = (Instant::now(), 0);
            while round < ROUNDS || all.elapsed() < LEAST {
                for (b, piece, ins) in &loaded {
                    let begin = Instant::now();
                    let outs = piece.run(ins.clone())?;
                    finish(device, outs.iter().filter_map(|o| Some(&o.val()?.t)))?;
                    let time = begin.elapsed();
                    // What nobody holds may never be computed.
                    drop(outs);
                    // The first round compiles kernels.
                    if round > 0 {
                        best[*b] = Some(best[*b].map_or(time, |t: Duration| t.min(time)));
                    }
                }
                round += 1;
            }
            start = end;
        }
        Ok(best)
    }

    /// The time of a pass of the whole graph, with reading the outputs.
    fn time(&self, runs: &[Run]) -> Result<Duration> {
        crate::attempt(|| {
            let session = Session::on(self.graph, self.blocks, runs, true)?;
            let run = || session.run_items(&self.inputs).map(|out| out.iter().for_each(read));
            // They rest while the weights are loaded and the kernels are compiled. Without room to wake them, they
            // are timed as they are.
            run()?;
            let _ = wake(&runs.iter().map(|(d, _)| d).collect::<Vec<_>>());
            let mut result = Ok(());
            let time = shortest(5, || {
                if result.is_ok() {
                    result = run();
                }
            });
            result.map(|()| Duration::from_secs_f64(time))
        })?
    }
}

/// Bytes of the tensors in a slot.
fn stored(slot: &Slot) -> usize {
    match slot {
        Slot::Tensor(v) => bytes(v.t.dtype(), v.t.shape()),
        Slot::Sequence(all) => all.iter().map(stored).sum(),
        Slot::Empty => 0,
    }
}

fn read(item: &Item) {
    match item {
        Item::Tensor(t) => drop(t.to_bytes()),
        Item::Sequence(v) => v.iter().for_each(read),
        Item::Empty => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chain of products `x = x w`, with a branch around each pair of them.
    fn chain(products: usize, width: usize) -> Graph {
        let mut g = Graph {
            opset: 17,
            ..Graph::default()
        };
        let shape = Some(vec![4, width]);
        let node = |op: &str, inputs: &[usize], out: usize| Node {
            op: op.into(),
            name: String::new(),
            inputs: inputs.iter().copied().map(Some).collect(),
            outputs: vec![out],
            attrs: BTreeMap::new(),
        };
        let mut x = g.add_value("x".into(), DType::F32, shape.clone());
        g.inputs = vec![x];
        g.input_dims = vec![Vec::new()];
        for i in 0..products {
            let from = x;
            for _ in 0..2 {
                let w = Const::float(vec![width, width], vec![0.5 / width as f32; width * width]);
                let w = g.add_const(format!("w{i}"), w);
                let y = g.add_value(String::new(), DType::F32, shape.clone());
                g.nodes.push(node("MatMul", &[x, w], y));
                x = y;
            }
            let sum = g.add_value(String::new(), DType::F32, shape.clone());
            g.nodes.push(node("Add", &[from, x], sum));
            x = sum;
        }
        g.outputs = vec![x];
        g
    }

    #[test]
    fn cuts_go_where_the_least_crosses() {
        // 16 pairs: each has 1/16 of the weights, and half of it is as much as a block may have.
        let g = chain(16, 8);
        let blocks = g.blocks();
        assert_eq!(blocks.len(), 32);
        assert_eq!(blocks.last().unwrap().nodes.end, g.nodes.len());
        let ends = blocks
            .windows(2)
            .all(|w| w[0].nodes.end == w[1].nodes.start);
        assert!(ends && blocks[0].nodes.start == 0);
        let state = 4 * 8 * 4;
        for (b, block) in blocks.iter().enumerate() {
            assert_eq!(block.weights, 8 * 8 * 4);
            // Around the sums, one tensor. In the middle of a pair, two; but not for the first,
            // whose branch is the input of the graph.
            let right = match b {
                0 => 0,
                1 => state,
                b if b % 2 == 0 => state,
                _ => 2 * state,
            };
            assert_eq!(block.crosses, right, "block {b}");
        }
        // With 64 pairs a block has two of them, and no cut splits a pair.
        let blocks = chain(64, 8).blocks();
        assert_eq!(blocks.len(), 32);
        assert!(blocks[1..].iter().all(|b| b.crosses == state));
    }

    #[test]
    fn nothing_is_cut_across_unknown_sizes() {
        let mut g = chain(4, 8);
        // The sum of the second pair.
        let v = g.nodes[5].outputs[0];
        g.values[v].shape = None;
        let blocks = g.blocks();
        // Nodes 6 and 7 are the products of the third pair, which read it or go around with it.
        for cut in [6, 7, 8] {
            assert!(blocks.iter().all(|b| b.nodes.start != cut), "{cut}");
        }
        assert!(blocks.iter().any(|b| b.nodes.start == 9));
    }

    #[test]
    fn weights_read_by_two_blocks_are_shared() {
        let mut g = chain(4, 8);
        let first = g.nodes[0].inputs[1];
        g.nodes[9].inputs[1] = first;
        let blocks = g.blocks();
        let s = g.sizes(&blocks);
        assert_eq!(s.shared.len(), 1);
        let of = |node: usize| blocks.iter().position(|b| b.nodes.contains(&node)).unwrap() + 1;
        assert_eq!(s.shared[0].parts, [of(0), of(9)]);
        assert_eq!(s.total().host, 7 * 8 * 8 * 4);
    }

    #[test]
    fn values_alive_at_once() {
        // Two of a pair and what goes around them, but the last two of the last pair are read
        // by its sum when it makes the output.
        assert_eq!(chain(4, 8).alive(), 3 * 4 * 8 * 4);
    }

    fn times(device: &Device, blocks: &[u64], whole: Option<u64>) -> Times {
        let ms = Duration::from_millis;
        Times {
            device: device.clone(),
            blocks: blocks.iter().map(|&t| (t > 0).then(|| ms(t))).collect(),
            whole: whole.map(ms),
        }
    }

    #[test]
    fn copies_count_by_what_crosses() {
        let cpu = Device::cpu();
        let block = |crosses| GraphBlock {
            nodes: 0..1,
            weights: 10,
            crosses,
        };
        let blocks = [0, 1000, 10, 1000].map(block);
        let size = |n| {
            let mut s = Size::default();
            s.add(Size::of(n));
            s
        };
        let sizes = Sizes {
            blocks: vec![size(1 << 20); 4],
            ..Sizes::default()
        };
        let seat = |room: usize| crate::placement::Seat {
            room: Some(room << 20),
            host: false,
            exact: true,
            count: None,
        };
        let copies = [(0.001, 0.0001), (0.0, 0.0)];
        // Two of the four fit in the fast one, and a cut in the middle costs 2 ms.
        let t = [
            times(&cpu, &[1, 1, 1, 1], None),
            times(&cpu, &[10; 4], Some(40)),
        ];
        let (one, two) = choose(&sizes, &blocks, &[seat(2), seat(100)], &t, &copies);
        assert_eq!(one.unwrap().1.blocks, [1; 4]);
        let (time, two) = two.unwrap();
        assert!((time - 0.024).abs() < 1e-9, "{time}");
        assert!(two.blocks == [1, 1, 0, 0] || two.blocks == [0, 0, 1, 1]);
        // The first block is the slow one in the other: the fast one goes first.
        let first = [
            times(&cpu, &[1, 1, 1, 1], None),
            times(&cpu, &[40, 10, 10, 10], Some(70)),
        ];
        let (_, two) = choose(&sizes, &blocks, &[seat(2), seat(100)], &first, &copies);
        assert_eq!(two.unwrap().1.blocks, [0, 0, 1, 1]);
        // With three, the copy of 1000 bytes costs 101 ms.
        let (_, two) = choose(&sizes, &blocks, &[seat(3), seat(100)], &t, &copies);
        assert!((two.unwrap().0 - 0.114).abs() < 1e-9);
        // The first block has no room in the fast one, which goes first all the same.
        let t = [
            times(&cpu, &[0, 1, 1, 1], None),
            times(&cpu, &[10; 4], Some(40)),
        ];
        let (_, two) = choose(&sizes, &blocks, &[seat(2), seat(100)], &t, &copies);
        assert_eq!(two.unwrap().1.blocks, [1, 1, 0, 0]);
    }
}
