//! Runs of convolutions on the CPU with the channels in blocks of 16 or 8, as onnxruntime computes them.
//!
//! [`Session`](super::Session) knows what a tensor does not: which weights are constant and which
//! operations follow each other. So consecutive nodes that can work on blocks become one step, which
//! packs the weights once, reorders the image when it enters and leaves, and computes the sums and
//! activations after a convolution inside it. Its memory is its own, in whole cache lines, and is
//! kept from one run to the next.
//!
//! Nodes that only choose channels (`Concat`, `Split` and the `Reshape`, `Transpose`, `Reshape` that
//! shuffles them) do not run: their results are lists of where each channel is. A convolution over
//! all the channels reads them from there, and only the other operations need them put together.

use super::ops::pool_windows;
use super::*;
use crate::backend::cpu_blocked::{self as cpu, Conv, Each, Input, Isa, Limits, Line, MOST, Pooled, Taken, Windows};
use crate::backend::threads;
use crate::profile;
use std::collections::HashMap;
use std::sync::Mutex;

/// Products for each value that enters or leaves, counting whole blocks, that make up for its
/// reordering. Single convolutions with 13 to 16 took 1.3 to 2.3 times as long in blocks, and those
/// with 25 or more, 0.3 to 0.85.
const WORTH: usize = 24;
/// Values of an elementwise operation or a copy that are worth a task.
const TASK: usize = 1 << 14;

/// Where an image is while running.
#[derive(Clone, Copy)]
enum Source {
    /// An input of the step, as `[n, c, h, w]`.
    Input(usize),
    /// The planes from `first` on, of the `blocks` that a buffer has for each image.
    Buffer { buffer: usize, blocks: usize, first: usize },
}

/// Where a channel is.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Spot {
    buffer: usize,
    /// Blocks that the buffer has for each image.
    blocks: usize,
    channel: usize,
}

impl Spot {
    /// Where the block with its first pixel starts in an image, for blocks of `l` channels.
    fn block(&self, image: usize, plane: usize, l: usize) -> usize {
        (image * self.blocks + self.channel / l) * plane * l
    }
}

/// A convolution over all the inputs of an operation, or over those of one group.
struct Part {
    conv: Conv,
    x: Source,
    /// The channels of the input, if they are not together. Then nothing else is read.
    listed: Vec<Spot>,
    /// Values before its own in the result of an image.
    at: usize,
}

enum Work {
    Enter {
        input: usize,
        channels: usize,
        plane: usize,
        y: usize,
    },
    Conv {
        parts: Vec<Part>,
        images: usize,
        from: Option<usize>,
        y: usize,
    },
    Pool {
        windows: Windows,
        how: Pooled,
        planes: usize,
        x: usize,
        y: usize,
    },
    Mean {
        planes: usize,
        plane: usize,
        x: usize,
        y: usize,
    },
    Each {
        op: Each,
        a: usize,
        b: usize,
        y: usize,
    },
    /// Channels put together: for each block, what it takes from where.
    Collect {
        images: usize,
        plane: usize,
        blocks: Vec<Vec<(Taken, Spot)>>,
        y: usize,
    },
}

/// What each block of `l` channels takes to hold these in order.
fn collected(spots: &[Spot], l: usize) -> Vec<Vec<(Taken, Spot)>> {
    let block = |spots: &[Spot]| {
        let mut parts: Vec<(Taken, Spot)> = Vec::new();
        for (c, &s) in spots.iter().enumerate() {
            let start = Spot {
                channel: s.channel / l * l,
                ..s
            };
            let at = parts.iter().position(|p| p.1 == start).unwrap_or_else(|| {
                let none = Taken {
                    which: 0,
                    from: [0; MOST],
                };
                parts.push((none, start));
                parts.len() - 1
            });
            parts[at].0.which |= 1 << c;
            parts[at].0.from[c] = (s.channel % l) as u32;
        }
        parts
    };
    spots.chunks(l).map(block).collect()
}

/// A run of nodes that works on blocks.
pub(super) struct Blocked {
    isa: Isa,
    pub nodes: Vec<usize>,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// Each with the values it covers, counting whole blocks.
    works: Vec<(Work, usize)>,
    /// Values of each buffer.
    sizes: Vec<usize>,
    /// The buffer of each output and its shape.
    results: Vec<(usize, [usize; 4])>,
    /// Buffers of the runs that ended.
    idle: Mutex<Vec<Vec<Vec<Line>>>>,
}

fn image(g: &Graph, v: usize) -> Option<[usize; 4]> {
    planes(g, v).filter(|_| g.shape(v).len() == 4)
}

/// The same, also with the channels along two axes, which count as one here.
fn planes(g: &Graph, v: usize) -> Option<[usize; 4]> {
    let value = &g.values[v];
    let shape = match *value.shape.as_deref()? {
        [n, c, h, w] => [n, c, h, w],
        [n, a, b, h, w] => [n, a * b, h, w],
        _ => return None,
    };
    (value.kind() == Kind::Float && !shape.contains(&0)).then_some(shape)
}

/// Values of an image in blocks of `l`.
fn size([n, c, h, w]: [usize; 4], l: usize) -> usize {
    n * c.next_multiple_of(l) * h * w
}

/// The windows of a convolution or a pooling with this kernel, if its attributes make sense.
fn windows(n: &Node, x: [usize; 4], y: [usize; 4], kernel: [usize; 2], pads: &[(usize, usize)]) -> Option<Windows> {
    let axes = |name| <[usize; 2]>::try_from(per_axis(n, name, 2)).ok();
    let (stride, dilation) = (axes("strides")?, axes("dilations")?);
    let &[(top, bottom), (left, right)] = pads else {
        return None;
    };
    let small = |v: usize| v <= 1 << 16;
    let sizes = [kernel, stride, dilation].concat();
    if sizes.contains(&0) || !sizes.into_iter().chain([top, bottom, left, right]).all(small) {
        return None;
    }
    let w = Windows {
        image: [x[2], x[3]],
        out: [y[2], y[3]],
        kernel,
        stride,
        dilation,
        before: [top, left],
    };
    let fits = |d: usize, after: usize| {
        let len = w.image[d] + w.before[d] + after;
        let reach = (kernel[d] - 1) * dilation[d] + 1;
        len >= reach && (len - reach) / stride[d] + 1 == w.out[d]
    };
    (fits(0, bottom) && fits(1, right)).then_some(w)
}

fn conv_windows(g: &Graph, n: &Node) -> Option<Windows> {
    let (x, y) = (image(g, n.input(0)?)?, image(g, *n.outputs.first()?)?);
    let &[.., kh, kw] = g.constant(n.input(1)?)?.shape.as_slice() else {
        return None;
    };
    let (stride, dilation) = (per_axis(n, "strides", 2), per_axis(n, "dilations", 2));
    if stride.len() != 2 || dilation.len() != 2 || stride.contains(&0) {
        return None;
    }
    let pads = window_pads(n, &x[2..], &[kh, kw], &stride, &dilation);
    windows(n, x, y, [kh, kw], &pads)
}

fn pooling(g: &Graph, n: &Node) -> Option<(Windows, Pooled)> {
    let (x, y) = (image(g, n.input(0)?)?, image(g, *n.outputs.first()?)?);
    let kernel = <[i64; 2]>::try_from(n.ints("kernel_shape")?).ok()?;
    if !kernel.iter().all(|k| (1..=1 << 16).contains(k)) || n.outputs.len() != 1 {
        return None;
    }
    let kernel = kernel.map(|k| k as usize);
    let pads = pool_windows(n, &x[2..], &kernel)?;
    let how = match n.op.as_str() {
        "MaxPool" => Pooled::Largest,
        _ if n.int("count_include_pad", 0) == 1 => Pooled::MeanOfAll,
        _ => Pooled::Mean,
    };
    // Every window has something of the image.
    let w = windows(n, x, y, kernel, &pads)?;
    w.covers().then_some((w, how))
}

/// The limits that an activation sets, if that is all it does.
fn limits(g: &Graph, n: &Node) -> Option<Limits> {
    let (low, high) = g.bounds(n)?;
    match n.op.as_str() {
        "Relu" => Some(Limits::Relu),
        _ => (!low.is_nan() && !high.is_nan()).then_some(Limits::Between(low, high)),
    }
}

/// Whether node `n` only chooses channels.
fn chooses(g: &Graph, n: &Node) -> bool {
    let computed = |v: Option<usize>| v.filter(|&v| g.constant(v).is_none());
    let Some(first) = computed(n.input(0)) else {
        return false;
    };
    let along = |axis: i64| matches!(axis, 1 | -3);
    match n.op.as_str() {
        "Reshape" => planes(g, first).is_some_and(|x| planes(g, n.outputs[0]) == Some(x)),
        "Transpose" => {
            let swaps = n.ints("perm").is_some_and(|p| p == [0, 2, 1, 3, 4]);
            swaps && planes(g, first).is_some() && planes(g, n.outputs[0]).is_some()
        }
        "Split" => {
            let parts: Option<Vec<_>> = n.outputs.iter().map(|&v| image(g, v)).collect();
            let all = parts.map_or(0, |p| p.iter().map(|s| s[1]).sum());
            along(n.int("axis", 0)) && image(g, first).is_some_and(|x| x[1] == all)
        }
        "Concat" => {
            let fits = |&v: &Option<usize>| computed(v).is_some_and(|v| image(g, v).is_some());
            along(n.int("axis", 1)) && n.inputs.iter().all(fits) && image(g, n.outputs[0]).is_some()
        }
        _ => false,
    }
}

/// Whether node `n` can work on blocks.
pub(super) fn supports(g: &Graph, n: &Node, isa: Isa) -> bool {
    if chooses(g, n) {
        return true;
    }
    let Some(y) = n.outputs.first().and_then(|&v| image(g, v)) else {
        return false;
    };
    let computed = |i: usize| {
        let v = n.input(i).filter(|&v| g.constant(v).is_none())?;
        image(g, v)
    };
    let Some(x) = computed(0) else { return false };
    match n.op.as_str() {
        "Conv" => {
            let weights = n
                .input(1)
                .and_then(|v| g.constant(v))
                .filter(|w| w.kind() == Kind::Float);
            let Some(&[o, i, ..]) = weights.map(|w| w.shape.as_slice()) else {
                return false;
            };
            let groups = n.int("group", 1).max(1) as usize;
            let fits = i * groups == x[1] && o.is_multiple_of(groups) && groups_fit(groups, i, o / groups, isa);
            let bias = n
                .input(2)
                .is_none_or(|b| g.constant(b).is_some_and(|b| b.len() == o && b.kind() == Kind::Float));
            fits && bias && o == y[1] && x[0] == y[0] && conv_windows(g, n).is_some()
        }
        "MaxPool" | "AveragePool" => pooling(g, n).is_some(),
        "GlobalAveragePool" => true,
        "Relu" | "Clip" => limits(g, n).is_some(),
        "LeakyRelu" => true,
        "Add" | "Mul" => x == y && computed(1) == Some(y),
        _ => false,
    }
}

/// Whether groups of `i` inputs and `o` outputs fill enough of their blocks.
fn groups_fit(groups: usize, i: usize, o: usize, isa: Isa) -> bool {
    groups == 1 || cpu::groups_share_blocks(isa, i, o) || 2 * o >= o.next_multiple_of(isa.lanes())
}

/// Gives a buffer to every value.
struct Plan<'a> {
    /// Channels of a block.
    l: usize,
    g: &'a Graph,
    inputs: &'a [usize],
    /// Where the channels are of each value that is somewhere now.
    held: HashMap<usize, Vec<Spot>>,
    /// Values that have channels in each buffer.
    users: Vec<usize>,
    /// Reads of each value that are still to come.
    left: HashMap<usize, usize>,
    free: Vec<usize>,
    sizes: Vec<usize>,
    works: Vec<(Work, usize)>,
}

impl Plan<'_> {
    fn take(&mut self, values: usize) -> usize {
        // The smallest that is large enough, or else the largest one, grown.
        let size = |&&b: &&usize| self.sizes[b];
        let enough = self.free.iter().filter(|b| size(b) >= values).min_by_key(size);
        match enough.or(self.free.iter().max_by_key(size)).copied() {
            Some(b) => {
                self.free.retain(|&f| f != b);
                self.sizes[b] = self.sizes[b].max(values);
                b
            }
            None => {
                self.sizes.push(values);
                self.users.push(0);
                self.sizes.len() - 1
            }
        }
    }

    /// Says where the channels of `v` are.
    fn hold(&mut self, v: usize, spots: Vec<Spot>) {
        buffers(&spots).for_each(|b| self.users[b] += 1);
        if let Some(old) = self.held.insert(v, spots) {
            self.release(&old);
        }
    }

    fn release(&mut self, spots: &[Spot]) {
        for b in buffers(spots) {
            self.users[b] -= 1;
            if self.users[b] == 0 {
                self.free.push(b);
            }
        }
    }

    /// `v` has all of `buffer`, in order.
    fn fill(&mut self, v: usize, buffer: usize) {
        let channels = planes(self.g, v).unwrap()[1];
        let blocks = channels.div_ceil(self.l);
        let spot = |channel| Spot {
            buffer,
            blocks,
            channel,
        };
        self.hold(v, (0..channels).map(spot).collect());
    }

    /// The buffer that has all of `v` in order, if there is one.
    fn whole(&self, v: usize) -> Option<usize> {
        let spots = self.held.get(&v)?;
        let blocks = spots.len().div_ceil(self.l);
        let first = Spot {
            channel: 0,
            blocks,
            ..spots[0]
        };
        let mut all = spots.iter().enumerate();
        all.all(|(channel, &s)| s == Spot { channel, ..first })
            .then_some(first.buffer)
    }

    /// A buffer for `v`: that of `reuse`, if this is the last time that it is read.
    fn place(&mut self, v: usize, reuse: &[usize]) -> usize {
        let last = reuse.iter().filter(|r| self.left[r] == 1);
        let mut last = last.filter_map(|r| self.whole(*r)).filter(|&b| self.users[b] == 1);
        let b = match last.next() {
            Some(b) => b,
            None => self.take(size(image(self.g, v).unwrap(), self.l)),
        };
        // If the buffer had an owner already, it has two until the read of the first ends.
        self.fill(v, b);
        b
    }

    /// Where the channels of `v` are, which may have to come in.
    fn spots(&mut self, v: usize) -> Vec<Spot> {
        if !self.held.contains_key(&v) {
            self.buffer(v);
        }
        self.held[&v].clone()
    }

    /// The buffer of `v`, which may have to come in or be put together.
    fn buffer(&mut self, v: usize) -> usize {
        if let Some(b) = self.whole(v) {
            return b;
        }
        let shape = planes(self.g, v).unwrap();
        let values = size(shape, self.l);
        let y = self.take(values);
        if let Some(spots) = self.held.get(&v) {
            let collect = Work::Collect {
                images: shape[0],
                plane: shape[2] * shape[3],
                blocks: collected(spots, self.l),
                y,
            };
            self.works.push((collect, values));
            self.fill(v, y);
            return y;
        }
        self.fill(v, y);
        let enter = Work::Enter {
            input: self.inputs.iter().position(|&i| i == v).expect("an input"),
            channels: shape[1],
            plane: shape[2] * shape[3],
            y,
        };
        self.works.push((enter, values));
        y
    }

    fn read(&mut self, v: usize) {
        let left = self.left.get_mut(&v).unwrap();
        *left -= 1;
        if *left == 0
            && let Some(spots) = self.held.remove(&v)
        {
            self.release(&spots);
        }
    }

    /// The planes of `v`, as a convolution reads them.
    fn source(&mut self, v: usize) -> Source {
        Source::Buffer {
            buffer: self.buffer(v),
            blocks: self.held[&v].len().div_ceil(self.l),
            first: 0,
        }
    }

    /// The inputs of each of `groups` convolutions over the channels of `v`, and a buffer that is only
    /// for them, if they had to be put together.
    fn grouped(&mut self, v: usize, groups: usize, stride: usize) -> (Vec<(Source, Vec<Spot>)>, Option<usize>) {
        let l = self.l;
        let spots = self.spots(v);
        let each = spots.len() / groups;
        let planes = each.div_ceil(l);
        let part = |buffer: usize, blocks: usize| {
            let first = move |k: usize| Source::Buffer {
                buffer,
                blocks,
                first: k * planes,
            };
            (0..groups).map(move |k| (first(k), Vec::new())).collect()
        };
        if let Some(b) = self.whole(v).filter(|_| each.is_multiple_of(l)) {
            return (part(b, groups * planes), None);
        }
        if stride == 1 {
            let all = spots.chunks(each).map(|s| {
                let anywhere = Source::Buffer {
                    buffer: s[0].buffer,
                    blocks: s[0].blocks,
                    first: 0,
                };
                (anywhere, s.to_vec())
            });
            return (all.collect(), None);
        }
        // Each group from a block on.
        let [n, _, h, w] = image(self.g, v).unwrap();
        let values = n * groups * planes * l * h * w;
        let y = self.take(values);
        let collect = Work::Collect {
            images: n,
            plane: h * w,
            blocks: spots.chunks(each).flat_map(|s| collected(s, l)).collect(),
            y,
        };
        self.works.push((collect, values));
        (part(y, groups * planes), Some(y))
    }

    /// The results of a node that [`chooses`] channels.
    fn choose(&mut self, n: &Node) {
        let mut all = Vec::new();
        for &v in n.inputs.iter().flatten().filter(|&&v| self.g.constant(v).is_none()) {
            all.extend(self.spots(v));
        }
        if n.op == "Transpose" {
            let across = self.g.shape(n.inputs[0].unwrap())[2];
            all = (0..across)
                .flat_map(|b| all.iter().skip(b).step_by(across).copied())
                .collect();
        }
        for &v in &n.outputs {
            let rest = all.split_off(planes(self.g, v).unwrap()[1]);
            let own = std::mem::replace(&mut all, rest);
            // Nobody may want one of the parts.
            if self.left.contains_key(&v) {
                self.hold(v, own);
            }
        }
    }
}

/// The buffers of some channels, once each.
fn buffers(spots: &[Spot]) -> impl Iterator<Item = usize> {
    let mut all: Vec<usize> = spots.iter().map(|s| s.buffer).collect();
    all.sort_unstable();
    all.dedup();
    all.into_iter()
}

impl Blocked {
    /// `None` if the reordering would cost more than it saves. Every node is one that this
    /// [`supports`].
    pub fn new(g: &Graph, isa: Isa, nodes: Vec<usize>, inputs: Vec<usize>, outputs: Vec<usize>) -> Option<Blocked> {
        let l = isa.lanes();
        let crossing = |&v: &usize| planes(g, v).map(|s| size(s, l));
        let moved: usize = inputs.iter().chain(&outputs).filter_map(crossing).sum();
        let products = |&i: &usize| {
            let n = &g.nodes[i];
            let weights = g.constant(n.input(1)?).filter(|_| n.op == "Conv")?;
            let [_, _, h, w] = image(g, n.outputs[0])?;
            Some(weights.len() * h * w)
        };
        if nodes.iter().filter_map(products).sum::<usize>() < WORTH * moved {
            return None;
        }
        let mut readers: HashMap<usize, Vec<usize>> = HashMap::new();
        for (k, &i) in nodes.iter().enumerate() {
            for v in reads(g, i) {
                readers.entry(v).or_default().push(k);
            }
        }
        let left = readers.iter().map(|(&v, r)| (v, r.len()));
        let mut plan = Plan {
            l,
            g,
            inputs: &inputs,
            held: HashMap::new(),
            users: Vec::new(),
            left: left.collect(),
            free: Vec::new(),
            sizes: Vec::new(),
            works: Vec::new(),
        };
        for &o in &outputs {
            *plan.left.entry(o).or_default() += 1;
        }
        // The node that alone reads a value.
        let only = |v: usize| match readers.get(&v).map(Vec::as_slice) {
            Some(&[k]) if !outputs.contains(&v) => Some(k),
            _ => None,
        };
        let mut fused = vec![false; nodes.len()];
        for k in 0..nodes.len() {
            if fused[k] {
                continue;
            }
            let n = &g.nodes[nodes[k]];
            if chooses(g, n) {
                plan.choose(n);
                reads(g, nodes[k]).for_each(|v| plan.read(v));
                continue;
            }
            let mut out = n.outputs[0];
            let mut sum = None;
            // For a convolution: its groups, whether each needs one of its own, and whether their results
            // are blocks one after another.
            let groups = if n.op == "Conv" { n.int("group", 1) as usize } else { 1 };
            let each = planes(g, out)?[1] / groups;
            let apart = groups > 1 && !cpu::groups_share_blocks(isa, planes(g, n.input(0)?)?[1] / groups, each);
            let together = !apart || each.is_multiple_of(l);
            if n.op == "Conv"
                && together
                && let Some(j) = only(out)
                && g.nodes[nodes[j]].op == "Add"
            {
                // Added to what is there already, if it is.
                let add = &g.nodes[nodes[j]];
                let other = reads(g, nodes[j]).find(|&v| v != out);
                sum = other.filter(|v| plan.held.contains_key(v) || inputs.contains(v));
                if sum.is_some() {
                    fused[j] = true;
                    out = add.outputs[0];
                }
            }
            let mut within = Limits::None;
            if matches!(n.op.as_str(), "Conv" | "Add")
                && let Some(j) = only(out)
                && let Some(l) = limits(g, &g.nodes[nodes[j]])
            {
                fused[j] = true;
                out = g.nodes[nodes[j]].outputs[0];
                within = l;
            }
            let x = n.input(0)?;
            let shape = image(g, x)?;
            let total = size(image(g, out)?, l);
            let work = match n.op.as_str() {
                "Conv" => {
                    let windows = conv_windows(g, n)?;
                    let stride = windows.stride[1];
                    let from = sum.map(|v| plan.buffer(v));
                    let bare = !plan.held.contains_key(&x) && shape[1] <= 4 && groups == 1;
                    let mut own = None;
                    let sources = match inputs.iter().position(|&i| i == x) {
                        Some(i) if bare => vec![(Source::Input(i), Vec::new())],
                        _ if apart => {
                            let (all, buffer) = plan.grouped(x, groups, stride);
                            own = buffer;
                            all
                        }
                        _ if groups == 1 && stride == 1 && plan.held.contains_key(&x) && plan.whole(x).is_none() => {
                            plan.grouped(x, 1, stride).0
                        }
                        _ => vec![(plan.source(x), Vec::new())],
                    };
                    let count = sources.len();
                    let channels = [shape[1] / count, image(g, out)?[1] / count];
                    let weights = g.constant(n.input(1)?)?.floats();
                    let bias = n.input(2).and_then(|b| g.constant(b)).map(Const::floats);
                    let taps = weights.len() / count;
                    let parts = sources.into_iter().enumerate().map(|(k, (source, listed))| {
                        let conv = Conv::new(
                            isa,
                            windows.clone(),
                            channels,
                            groups / count,
                            matches!(source, Source::Input(_)),
                            &weights[k * taps..][..taps],
                            bias.as_deref().map(|b| &b[k * channels[1]..][..channels[1]]),
                            within,
                        );
                        Part {
                            at: k * conv.len(),
                            conv,
                            x: source,
                            listed,
                        }
                    });
                    let parts: Vec<Part> = parts.collect();
                    let y = if together {
                        plan.place(out, sum.as_slice())
                    } else {
                        // Each group fills its blocks only in part.
                        let blocks = count * channels[1].div_ceil(l);
                        let buffer = plan.take(shape[0] * blocks * l * windows.out[0] * windows.out[1]);
                        let spot = |c: usize| Spot {
                            buffer,
                            blocks,
                            channel: c / channels[1] * channels[1].next_multiple_of(l) + c % channels[1],
                        };
                        plan.hold(out, (0..count * channels[1]).map(spot).collect());
                        buffer
                    };
                    plan.free.extend(own);
                    Work::Conv {
                        parts,
                        images: shape[0],
                        from,
                        y,
                    }
                }
                "MaxPool" | "AveragePool" => {
                    let (windows, how) = pooling(g, n)?;
                    Work::Pool {
                        windows,
                        how,
                        planes: shape[0] * shape[1].div_ceil(l),
                        x: plan.buffer(x),
                        y: plan.place(out, &[]),
                    }
                }
                "GlobalAveragePool" => Work::Mean {
                    planes: total / l,
                    plane: shape[2] * shape[3],
                    x: plan.buffer(x),
                    y: plan.place(out, &[]),
                },
                op => {
                    let second = if matches!(op, "Add" | "Mul") { n.input(1)? } else { x };
                    let (a, b) = (plan.buffer(x), plan.buffer(second));
                    Work::Each {
                        op: match op {
                            "Add" => Each::Add(within),
                            "Mul" => Each::Mul,
                            "LeakyRelu" => Each::Leaky(n.float("alpha", 0.01)),
                            _ => Each::Limits(limits(g, n)?),
                        },
                        a,
                        b,
                        y: plan.place(out, &[x, second]),
                    }
                }
            };
            plan.works.push((work, total));
            reads(g, nodes[k]).chain(sum).for_each(|v| plan.read(v));
        }
        let results = outputs.iter().map(|&o| (plan.buffer(o), planes(g, o).unwrap()));
        let results = results.collect();
        let Plan { sizes, works, .. } = plan;
        Some(Blocked {
            isa,
            nodes,
            inputs,
            outputs,
            works,
            sizes,
            results,
            idle: Mutex::new(Vec::new()),
        })
    }

    /// The outputs, from the values of the inputs in the shapes of the graph.
    pub fn run(&self, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
        let (isa, l) = (self.isa, self.isa.lanes());
        let idle = self.idle.lock().unwrap().pop();
        let mut memory = idle.unwrap_or_else(|| self.sizes.iter().map(|&n| cpu::lines(n)).collect());
        for (work, total) in &self.works {
            work.run(isa, *total, inputs, &mut memory);
        }
        let _span = profile::host("reorder");
        let results = self.results.iter().map(|&(b, [n, c, h, w])| {
            let plane = h * w;
            let mut out = crate::backend::cpu::scratch(n * c * plane);
            let x = Shared::new(&mut memory[b]);
            let y = Shared(out.as_mut_ptr(), out.len());
            let blocks = c.div_ceil(l);
            each_plane(n * blocks, plane * l, |i| {
                let (image, block) = (i / blocks, i % blocks);
                let from = (image * c + block * l) * plane;
                let count = l.min(c - block * l) * plane;
                // SAFETY: each task has a plane of its own.
                unsafe { cpu::exit(isa, x.part(i * plane * l, plane * l), y.part_mut(from, count)) }
            });
            out
        });
        let results = results.collect();
        self.idle.lock().unwrap().push(memory);
        results
    }

    /// One line for logs.
    pub fn describe(&self) -> String {
        format!(
            "blocks of {}: {} nodes in {} operations, {} inputs, {} outputs",
            self.isa.lanes(),
            self.nodes.len(),
            self.works.len(),
            self.inputs.len(),
            self.outputs.len()
        )
    }
}

/// The images that node `i` reads, as often as it does.
fn reads(g: &Graph, i: usize) -> impl Iterator<Item = usize> + '_ {
    let all = g.nodes[i].inputs.iter().flatten().copied();
    all.filter(|&v| g.constant(v).is_none())
}

/// Runs `f` for each of `planes` planes that cost `each` values, in threads if there is enough to do.
fn each_plane(planes: usize, each: usize, f: impl Fn(usize) + Sync) {
    let each = TASK.div_ceil(each.max(1));
    threads::run(planes.div_ceil(each), |t| {
        (t * each..((t + 1) * each).min(planes)).for_each(&f);
    });
}

/// Values that several threads use, each its own part.
#[derive(Clone, Copy)]
struct Shared(*mut f32, usize);
// SAFETY: each user promises to write values that nobody else uses.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn new(b: &mut [Line]) -> Shared {
        Shared(b.as_mut_ptr().cast(), b.len() * Line::VALUES)
    }
    /// From value `at` on, where there are `count`.
    fn at(&self, at: usize, count: usize) -> *mut f32 {
        assert!(at + count <= self.1);
        self.0.wrapping_add(at)
    }
    /// # Safety
    /// Nobody writes these values meanwhile.
    unsafe fn part(&self, at: usize, count: usize) -> &[f32] {
        // SAFETY: `at` checks that they are there.
        unsafe { std::slice::from_raw_parts(self.at(at, count), count) }
    }
    /// # Safety
    /// Nobody else uses these values meanwhile.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part_mut(&self, at: usize, count: usize) -> &mut [f32] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.at(at, count), count) }
    }
}

/// The first pixel of a channel.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Channel(*const f32);
// SAFETY: they are only read, while nobody writes there.
unsafe impl Sync for Channel {}

impl Channel {
    fn pointers(all: &[Channel]) -> &[*const f32] {
        // SAFETY: it is nothing but the pointer.
        unsafe { std::slice::from_raw_parts(all.as_ptr().cast(), all.len()) }
    }
}

impl Work {
    /// Writes the `total` values of the result.
    fn run(&self, isa: Isa, total: usize, inputs: &[&[f32]], memory: &mut [Vec<Line>]) {
        let l = isa.lanes();
        let buffers: Vec<Shared> = memory.iter_mut().map(|b| Shared::new(b)).collect();
        // The buffers of a work are of the sizes that its plan gave them; a result shares one only with
        // an operand that is read pixel by pixel.
        match self {
            &Work::Enter {
                input,
                channels,
                plane,
                y,
            } => {
                let _span = profile::host("reorder");
                let (x, y) = (inputs[input], buffers[y]);
                let blocks = channels.div_ceil(l);
                each_plane(total / (plane * l), plane * l, |i| {
                    let (image, block) = (i / blocks, i % blocks);
                    let from = (image * channels + block * l) * plane;
                    let count = l.min(channels - block * l) * plane;
                    // SAFETY: each task has a plane of its own.
                    unsafe { cpu::enter(isa, &x[from..][..count], y.part_mut(i * plane * l, plane * l)) }
                });
            }
            Work::Conv { parts, images, from, y } => {
                let _span = profile::host("convolution");
                let work: usize = parts.iter().map(|p| p.conv.work()).sum();
                profile::work(2 * images * work, 4 * total);
                let threads = threads::count();
                // Where the tasks of each part start.
                let mut starts = vec![0];
                for p in parts {
                    starts.push(starts[starts.len() - 1] + p.conv.tasks(threads));
                }
                let tasks = starts[parts.len()];
                let own: usize = parts.iter().map(|p| p.conv.len()).sum();
                let pointers = |p: &Part| {
                    let plane = p.conv.plane();
                    let spots = (0..*images).flat_map(|i| p.listed.iter().map(move |s| (i, s)));
                    let first = spots.map(|(i, s)| {
                        let block = buffers[s.buffer].at(s.block(i, plane, l), plane * l);
                        Channel(block.wrapping_add(s.channel % l))
                    });
                    first.collect::<Vec<Channel>>()
                };
                let spots: Vec<Vec<Channel>> = parts.iter().map(pointers).collect();
                threads::run(images * tasks, |t| {
                    let (image, task) = (t / tasks, t % tasks);
                    let k = starts.partition_point(|&s| s <= task) - 1;
                    let (part, conv) = (&parts[k], &parts[k].conv);
                    let read = conv.read();
                    let x = match part.x {
                        _ if !part.listed.is_empty() => {
                            let listed = part.listed.len();
                            Input::Listed(Channel::pointers(&spots[k][image * listed..][..listed]))
                        }
                        Source::Input(i) => Input::Whole(inputs[i][image * read..][..read].as_ptr()),
                        Source::Buffer { buffer, blocks, first } => {
                            let at = (image * blocks + first) * conv.plane() * l;
                            Input::Whole(buffers[buffer].at(at, read))
                        }
                    };
                    let at = image * own + part.at;
                    let from = from.map_or(std::ptr::null(), |b| buffers[b].at(at, conv.len()).cast_const());
                    let y = buffers[*y].at(at, conv.len());
                    // SAFETY: the buffers hold what the convolution reads and writes, and each task
                    // writes its own outputs.
                    unsafe { conv.run(task - starts[k], threads, x, from, y) }
                });
            }
            Work::Pool {
                windows,
                how,
                planes,
                x,
                y,
            } => {
                let _span = profile::host("pool");
                let ([h, w], [oh, ow]) = (windows.image, windows.out);
                each_plane(*planes, oh * ow * windows.kernel[0] * l, |i| {
                    let x = buffers[*x].at(i * h * w * l, h * w * l);
                    let y = buffers[*y].at(i * oh * ow * l, oh * ow * l);
                    for r in 0..oh {
                        // SAFETY: the plane is there, and the row of the result is of this task.
                        unsafe { cpu::pool_row(isa, windows, *how, r, x, y.add(r * ow * l)) }
                    }
                });
            }
            &Work::Mean { planes, plane, x, y } => {
                let _span = profile::host("aggregate");
                each_plane(planes, plane * l, |i| {
                    // SAFETY: each task has a block of its own.
                    unsafe {
                        cpu::mean(
                            isa,
                            buffers[x].part(i * plane * l, plane * l),
                            buffers[y].part_mut(i * l, l),
                        )
                    }
                });
            }
            &Work::Each { op, a, b, y } => {
                let _span = profile::host("elementwise");
                threads::run(total.div_ceil(TASK), |t| {
                    let (at, n) = (t * TASK, TASK.min(total - t * TASK));
                    let [a, b, y] = [a, b, y].map(|i| buffers[i].at(at, n));
                    // SAFETY: each task has values of its own.
                    unsafe { cpu::elementwise(isa, op, n / l, a, b, y) }
                });
            }
            Work::Collect {
                images,
                plane,
                blocks,
                y,
            } => {
                let _span = profile::host("concat");
                let size = plane * l;
                each_plane(images * blocks.len(), size, |i| {
                    let (image, block) = (i / blocks.len(), i % blocks.len());
                    let part = |&(t, s): &(Taken, Spot)| {
                        (t, buffers[s.buffer].at(s.block(image, *plane, l), size).cast_const())
                    };
                    let parts: Vec<_> = blocks[block].iter().map(part).collect();
                    // SAFETY: each task has a plane of its own, in a buffer that has none of these channels.
                    unsafe { cpu::collect(isa, &parts, buffers[*y].part_mut(i * size, size)) }
                });
            }
        }
    }
}
