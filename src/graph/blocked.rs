//! Runs of convolutions on the CPU with the channels in blocks of 16, as onnxruntime computes them.
//!
//! [`Session`](super::Session) knows what a tensor does not: which weights are constant and which
//! operations follow each other. So consecutive nodes that can work on blocks become one step, which
//! packs the weights once, reorders the image when it enters and leaves, and computes the sums and
//! activations after a convolution inside it. Its memory is its own, in whole cache lines, and is
//! kept from one run to the next.

use super::ops::pool_windows;
use super::*;
use crate::backend::cpu_blocked::{self as cpu, Conv, Each, LANES, Limits, Line, Pooled, Windows};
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
    /// A buffer with blocks.
    Buffer(usize),
}

enum Work {
    Enter {
        input: usize,
        channels: usize,
        plane: usize,
        y: usize,
    },
    Conv {
        conv: Box<Conv>,
        images: usize,
        x: Source,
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
    /// Buffers with their lines for each image.
    Concat {
        images: usize,
        parts: Vec<(usize, usize)>,
        y: usize,
    },
}

/// A run of nodes that works on blocks.
pub(super) struct Blocked {
    pub nodes: Vec<usize>,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// Each with the lines it covers.
    works: Vec<(Work, usize)>,
    /// Lines of each buffer.
    sizes: Vec<usize>,
    /// The buffer of each output and its shape.
    results: Vec<(usize, [usize; 4])>,
    /// Buffers of the runs that ended.
    idle: Mutex<Vec<Vec<Vec<Line>>>>,
}

fn image(g: &Graph, v: usize) -> Option<[usize; 4]> {
    let value = &g.values[v];
    let shape: [usize; 4] = value.shape.as_deref()?.try_into().ok()?;
    (value.kind() == Kind::Float && !shape.contains(&0)).then_some(shape)
}

/// Lines of an image in blocks.
fn lines([n, c, h, w]: [usize; 4]) -> usize {
    n * c.div_ceil(LANES) * h * w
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

/// Whether node `n` can work on blocks.
pub(super) fn supports(g: &Graph, n: &Node) -> bool {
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
            let weights = n.input(1).and_then(|v| g.constant(v)).filter(|w| w.kind() == Kind::Float);
            let Some(&[o, i, ..]) = weights.map(|w| w.shape.as_slice()) else {
                return false;
            };
            let groups = n.int("group", 1);
            let fits = if groups == 1 { i == x[1] } else { groups == x[1] as i64 && i == 1 && o == x[1] };
            let bias = n.input(2).is_none_or(|b| g.constant(b).is_some_and(|b| b.len() == o && b.kind() == Kind::Float));
            fits && bias && o == y[1] && x[0] == y[0] && conv_windows(g, n).is_some()
        }
        "MaxPool" | "AveragePool" => pooling(g, n).is_some(),
        "GlobalAveragePool" => true,
        "Relu" | "Clip" => limits(g, n).is_some(),
        "LeakyRelu" => true,
        "Add" | "Mul" => x == y && computed(1) == Some(y),
        "Concat" => {
            // Each one starts at a block.
            let all: Option<Vec<_>> = (0..n.inputs.len()).map(computed).collect();
            let whole = |all: &[[usize; 4]]| all.iter().rev().skip(1).all(|s| s[1].is_multiple_of(LANES));
            matches!(n.int("axis", 1), 1 | -3) && all.is_some_and(|all| whole(&all))
        }
        _ => false,
    }
}

/// Gives a buffer to every value.
struct Plan<'a> {
    g: &'a Graph,
    inputs: &'a [usize],
    /// The buffer of each value that has one now.
    held: HashMap<usize, usize>,
    /// Reads of each value that are still to come.
    left: HashMap<usize, usize>,
    free: Vec<usize>,
    sizes: Vec<usize>,
    works: Vec<(Work, usize)>,
}

impl Plan<'_> {
    fn take(&mut self, lines: usize) -> usize {
        // The smallest that is large enough, or else the largest one, grown.
        let size = |&&b: &&usize| self.sizes[b];
        let enough = self.free.iter().filter(|b| size(b) >= lines).min_by_key(size);
        match enough.or(self.free.iter().max_by_key(size)).copied() {
            Some(b) => {
                self.free.retain(|&f| f != b);
                self.sizes[b] = self.sizes[b].max(lines);
                b
            }
            None => {
                self.sizes.push(lines);
                self.sizes.len() - 1
            }
        }
    }

    /// A buffer for `v`: that of `reuse`, if this is the last time that it is read.
    fn place(&mut self, v: usize, reuse: &[usize]) -> usize {
        let last = reuse.iter().find(|r| self.left[r] == 1).copied();
        let b = match last {
            // Its own read comes later, and must not give the buffer back.
            Some(r) => self.held.remove(&r).expect("a value that is read has a buffer"),
            None => self.take(lines(image(self.g, v).unwrap())),
        };
        self.held.insert(v, b);
        b
    }

    /// The buffer of `v`, which may have to come in.
    fn buffer(&mut self, v: usize) -> usize {
        if let Some(&b) = self.held.get(&v) {
            return b;
        }
        let shape = image(self.g, v).unwrap();
        let y = self.take(lines(shape));
        self.held.insert(v, y);
        let enter = Work::Enter {
            input: self.inputs.iter().position(|&i| i == v).expect("an input"),
            channels: shape[1],
            plane: shape[2] * shape[3],
            y,
        };
        self.works.push((enter, lines(shape)));
        y
    }

    fn read(&mut self, v: usize) {
        let left = self.left.get_mut(&v).unwrap();
        *left -= 1;
        if *left == 0
            && let Some(b) = self.held.remove(&v)
        {
            self.free.push(b);
        }
    }
}

impl Blocked {
    /// `None` if the reordering would cost more than it saves. Every node is one that this
    /// [`supports`].
    pub fn new(g: &Graph, nodes: Vec<usize>, inputs: Vec<usize>, outputs: Vec<usize>) -> Option<Blocked> {
        let size = |&v: &usize| image(g, v).map(|s| lines(s) * LANES);
        let moved: usize = inputs.iter().chain(&outputs).filter_map(size).sum();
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
            g,
            inputs: &inputs,
            held: HashMap::new(),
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
            let mut out = n.outputs[0];
            let mut sum = None;
            if n.op == "Conv"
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
            let total = lines(image(g, out)?);
            let work = match n.op.as_str() {
                "Conv" => {
                    let each = n.int("group", 1) != 1;
                    let from = sum.map(|v| plan.buffer(v));
                    let bare = !plan.held.contains_key(&x) && shape[1] <= 4 && !each;
                    let source = match inputs.iter().position(|&i| i == x) {
                        Some(i) if bare => Source::Input(i),
                        _ => Source::Buffer(plan.buffer(x)),
                    };
                    let bias = n.input(2).and_then(|b| g.constant(b)).map(Const::floats);
                    let conv = Conv::new(
                        conv_windows(g, n)?,
                        [shape[1], image(g, out)?[1]],
                        each,
                        matches!(source, Source::Input(_)),
                        &g.constant(n.input(1)?)?.floats(),
                        bias.as_deref(),
                        within,
                    );
                    Work::Conv {
                        conv: Box::new(conv),
                        images: shape[0],
                        x: source,
                        from,
                        y: plan.place(out, sum.as_slice()),
                    }
                }
                "MaxPool" | "AveragePool" => {
                    let (windows, how) = pooling(g, n)?;
                    Work::Pool {
                        windows,
                        how,
                        planes: shape[0] * shape[1].div_ceil(LANES),
                        x: plan.buffer(x),
                        y: plan.place(out, &[]),
                    }
                }
                "GlobalAveragePool" => Work::Mean {
                    planes: total,
                    plane: shape[2] * shape[3],
                    x: plan.buffer(x),
                    y: plan.place(out, &[]),
                },
                "Concat" => {
                    let parts = reads(g, nodes[k]).map(|v| {
                        let size = lines(image(g, v).unwrap()) / shape[0];
                        (plan.buffer(v), size)
                    });
                    Work::Concat {
                        images: shape[0],
                        parts: parts.collect(),
                        y: plan.place(out, &[]),
                    }
                }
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
        let results = outputs.iter().map(|&o| (plan.held[&o], image(g, o).unwrap()));
        let results = results.collect();
        let Plan { sizes, works, .. } = plan;
        Some(Blocked {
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
        let idle = self.idle.lock().unwrap().pop();
        let mut memory = idle.unwrap_or_else(|| self.sizes.iter().map(|&n| cpu::lines(n)).collect());
        for (work, total) in &self.works {
            work.run(*total, inputs, &mut memory);
        }
        let _span = profile::host("reorder");
        let results = self.results.iter().map(|&(b, [n, c, h, w])| {
            let plane = h * w;
            let mut out = crate::backend::cpu::scratch(n * c * plane);
            let x = Shared::new(&mut memory[b]);
            let y = SharedValues(out.as_mut_ptr(), out.len());
            let blocks = c.div_ceil(LANES);
            each_plane(n * blocks, plane, |i| {
                let (image, block) = (i / blocks, i % blocks);
                let from = (image * c + block * LANES) * plane;
                let count = LANES.min(c - block * LANES) * plane;
                // SAFETY: each task has a plane of its own.
                unsafe { cpu::exit(x.lines(i * plane, plane), y.part(from, count)) }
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
            "blocks of {LANES}: {} nodes in {} operations, {} inputs, {} outputs",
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

/// Runs `f` for each of `planes` planes of `plane` pixels, in threads if there is enough to do.
fn each_plane(planes: usize, plane: usize, f: impl Fn(usize) + Sync) {
    let each = TASK.div_ceil((plane * LANES).max(1));
    threads::run(planes.div_ceil(each), |t| {
        (t * each..((t + 1) * each).min(planes)).for_each(&f);
    });
}

/// A buffer whose parts go to several threads.
#[derive(Clone, Copy)]
struct Shared(*mut Line, usize);
// SAFETY: each user promises to write lines that nobody else uses.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    fn new(b: &mut [Line]) -> Shared {
        Shared(b.as_mut_ptr(), b.len())
    }
    /// From line `at` on, where there are `count`.
    fn at(&self, at: usize, count: usize) -> *mut Line {
        assert!(at + count <= self.1);
        self.0.wrapping_add(at)
    }
    /// # Safety
    /// Nobody writes these lines meanwhile.
    unsafe fn lines(&self, at: usize, count: usize) -> &[Line] {
        // SAFETY: `at` checks that they are there.
        unsafe { std::slice::from_raw_parts(self.at(at, count), count) }
    }
    /// # Safety
    /// Nobody else uses these lines meanwhile.
    #[allow(clippy::mut_from_ref)]
    unsafe fn lines_mut(&self, at: usize, count: usize) -> &mut [Line] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.at(at, count), count) }
    }
}

struct SharedValues(*mut f32, usize);
// SAFETY: as for `Shared`.
unsafe impl Sync for SharedValues {}

impl SharedValues {
    /// # Safety
    /// Nobody else uses these values meanwhile.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, at: usize, count: usize) -> &mut [f32] {
        assert!(at + count <= self.1);
        // SAFETY: they are there.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(at), count) }
    }
}

impl Work {
    /// Writes the `total` lines of the result.
    fn run(&self, total: usize, inputs: &[&[f32]], memory: &mut [Vec<Line>]) {
        let buffers: Vec<Shared> = memory.iter_mut().map(|b| Shared::new(b)).collect();
        // A `Session` with blocks exists only where AVX-512 does, and the buffers of a work are of
        // the sizes that its plan gave them; a result shares one only with an operand that is read
        // line by line.
        match self {
            &Work::Enter {
                input,
                channels,
                plane,
                y,
            } => {
                let _span = profile::host("reorder");
                let (x, y) = (inputs[input], buffers[y]);
                let blocks = channels.div_ceil(LANES);
                each_plane(total / plane, plane, |i| {
                    let (image, block) = (i / blocks, i % blocks);
                    let from = (image * channels + block * LANES) * plane;
                    let count = LANES.min(channels - block * LANES) * plane;
                    // SAFETY: each task has a plane of its own.
                    unsafe { cpu::enter(&x[from..][..count], y.lines_mut(i * plane, plane)) }
                });
            }
            Work::Conv {
                conv,
                images,
                x,
                from,
                y,
            } => {
                let _span = profile::host("convolution");
                profile::work(2 * images * conv.work(), 4 * LANES * total);
                let threads = threads::count();
                let tasks = conv.tasks(threads);
                threads::run(images * tasks, |t| {
                    let (image, task) = (t / tasks, t % tasks);
                    let read = image * conv.read();
                    let x: *const f32 = match *x {
                        Source::Input(i) => inputs[i][read..][..conv.read()].as_ptr(),
                        Source::Buffer(b) => buffers[b].at(read / LANES, conv.read() / LANES).cast(),
                    };
                    let from = from.map_or(std::ptr::null(), |b| buffers[b].at(image * conv.len(), conv.len()).cast_const());
                    let y = buffers[*y].at(image * conv.len(), conv.len());
                    // SAFETY: the buffers hold what the convolution reads and writes, and each task
                    // writes its own outputs.
                    unsafe { conv.run(task, threads, x, from, y) }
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
                each_plane(*planes, oh * ow * windows.kernel[0], |i| {
                    let x = buffers[*x].at(i * h * w, h * w);
                    let y = buffers[*y].at(i * oh * ow, oh * ow);
                    for r in 0..oh {
                        // SAFETY: the plane is there, and the row of the result is of this task.
                        unsafe { cpu::pool_row(windows, *how, r, x, y.add(r * ow)) }
                    }
                });
            }
            &Work::Mean { planes, plane, x, y } => {
                let _span = profile::host("aggregate");
                each_plane(planes, plane, |i| {
                    // SAFETY: each task has a line of its own.
                    unsafe { buffers[y].lines_mut(i, 1)[0] = cpu::mean(buffers[x].lines(i * plane, plane)) }
                });
            }
            &Work::Each { op, a, b, y } => {
                let _span = profile::host("elementwise");
                let part = TASK / LANES;
                threads::run(total.div_ceil(part), |t| {
                    let (at, n) = (t * part, part.min(total - t * part));
                    let [a, b, y] = [a, b, y].map(|i| buffers[i].at(at, n));
                    // SAFETY: each task has lines of its own.
                    unsafe { cpu::elementwise(op, n, a, b, y) }
                });
            }
            Work::Concat { images, parts, y } => {
                let _span = profile::host("concat");
                let row = total / images;
                threads::run(images * parts.len(), |t| {
                    let (image, part) = (t / parts.len(), t % parts.len());
                    let before: usize = parts[..part].iter().map(|p| p.1).sum();
                    let (b, n) = parts[part];
                    // SAFETY: each task has lines of its own, in a buffer that is no part.
                    unsafe {
                        let y = buffers[*y].lines_mut(image * row + before, n);
                        y.copy_from_slice(buffers[b].lines(image * n, n));
                    }
                });
            }
        }
    }
}
