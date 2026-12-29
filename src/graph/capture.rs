//! Graphs out of tensor code: a [`Backend`] that computes on the CPU and writes down, as ONNX nodes,
//! every operation that depends on the inputs. The rest (weights, tables, shapes) are constants.
//!
//! Backends see flat buffers read through strides, so [`Recording::view`] turns those back into the
//! `Reshape`, `Slice` and `Transpose` that engines know. An operation without a counterpart, or a
//! model that reads values in the middle, is an error: the graph would not be the model.

use super::*;
use crate::nn::Param;
use crate::backend::cpu::Cpu;
use crate::backend::*;
use std::collections::HashMap;
use std::sync::Mutex;

type Step<T> = std::result::Result<T, String>;

/// Elements that a view without a simpler form may pick one by one.
const MAX_PICKED: usize = 1 << 24;

struct Taped {
    buf: Buf,
    /// The capture that recorded it and its value there. `None` if it does not depend on inputs.
    live: Option<(u64, usize)>,
}

/// The backend of [`Device::capture`].
#[derive(Default)]
pub struct Tape(Mutex<State>);

#[derive(Default)]
struct State {
    /// Number of the current capture, or of the last one.
    round: u64,
    recording: Option<Recording>,
}

#[derive(Default)]
struct Recording {
    graph: Graph,
    /// The node that computes each value.
    producer: HashMap<usize, usize>,
    /// Constants made so far. The buffer stays alive, so that its address is its own.
    consts: HashMap<Part, (Buf, usize)>,
    /// Names for the constants read from the buffers at these addresses.
    names: HashMap<usize, String>,
    error: Option<String>,
}

/// Address of a buffer, type, and the view that reads it: offset, sizes and strides.
type Part = (usize, DType, usize, Vec<usize>, Vec<usize>);

fn taped(b: &Buf) -> &Taped {
    b.downcast_ref().expect("a buffer of the capturing device")
}

fn dense(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for d in (1..shape.len()).rev() {
        strides[d - 1] = strides[d] * shape[d];
    }
    strides
}

fn onnx_code(t: DType) -> Step<i64> {
    super::save::code_of(t).map_err(|_| format!("a conversion of computed values to {t:?}"))
}

/// How a strided window lies in a dense buffer: the shape to give the buffer, and for each of its
/// axes where the window starts, how far it goes and which axis of the window it is (`None`: an
/// axis of the buffer that the window crosses at one place).
struct Layout {
    dims: Vec<usize>,
    start: Vec<usize>,
    size: Vec<usize>,
    axis: Vec<Option<usize>>,
}

impl Layout {
    /// `None` if the window is no box in any shape of the buffer, as when it overlaps itself.
    fn new(len: usize, offset: usize, sizes: &[usize], strides: &[usize]) -> Option<Layout> {
        Layout::with(len, offset, sizes, strides, true).or_else(|| Layout::with(len, offset, sizes, strides, false))
    }

    fn with(len: usize, mut offset: usize, sizes: &[usize], strides: &[usize], ones: bool) -> Option<Layout> {
        let mut axes: Vec<usize> = (0..sizes.len()).filter(|&d| strides[d] > 0 && (ones || sizes[d] > 1)).collect();
        axes.sort_by_key(|&d| std::cmp::Reverse(strides[d]));
        let mut l = Layout { dims: Vec::new(), start: Vec::new(), size: Vec::new(), axis: Vec::new() };
        let mut above = len;
        let mut add = |stride: usize, size: usize, axis: Option<usize>| {
            if !above.is_multiple_of(stride) {
                return None;
            }
            let dim = above / stride;
            let start = offset / stride;
            above = stride;
            offset %= stride;
            l.dims.push(dim);
            l.start.push(start);
            l.size.push(size);
            l.axis.push(axis);
            (start + size <= dim).then_some(())
        };
        for &d in &axes {
            add(strides[d], sizes[d], Some(d))?;
        }
        if axes.last().is_none_or(|&d| strides[d] > 1) {
            add(1, 1, None)?;
        }
        Some(l)
    }

    fn is_all(&self) -> bool {
        self.size == self.dims
    }
}

impl Recording {
    fn node(&mut self, op: &str, inputs: &[usize], attrs: &[(&str, Attr)], dtype: DType, shape: &[usize]) -> usize {
        let name = format!("{op}_{}", self.graph.nodes.len());
        let out = self.graph.add_value(name.clone(), dtype, Some(shape.to_vec()));
        self.producer.insert(out, self.graph.nodes.len());
        self.graph.nodes.push(Node {
            op: op.into(),
            name,
            inputs: inputs.iter().map(|&v| Some(v)).collect(),
            outputs: vec![out],
            attrs: attrs.iter().map(|(k, a)| (k.to_string(), a.clone())).collect(),
        });
        out
    }

    fn constant(&mut self, c: Const) -> usize {
        self.graph.add_const(format!("const_{}", self.graph.values.len()), c)
    }
    fn ints(&mut self, v: impl IntoIterator<Item = usize>) -> usize {
        let v: Vec<i64> = v.into_iter().map(|x| x as i64).collect();
        self.constant(Const::int(vec![v.len()], v))
    }
    fn scalar(&mut self, ty: DType, x: f32) -> usize {
        let data = if ty == DType::I32 { Data::I64(vec![x as i64]) } else { Data::F32(vec![x]) };
        self.constant(Const { dtype: ty, shape: Vec::new(), data })
    }

    fn shape(&self, v: usize) -> Vec<usize> {
        self.graph.shape(v).to_vec()
    }
    fn dtype(&self, v: usize) -> DType {
        self.graph.values[v].dtype
    }
    fn producer(&self, v: usize) -> Option<&Node> {
        self.producer.get(&v).map(|&n| &self.graph.nodes[n])
    }

    fn reshape(&mut self, v: usize, shape: &[usize]) -> usize {
        if self.graph.shape(v) == shape {
            return v;
        }
        // Of the original, not of another reshape.
        let source = self.producer(v).filter(|n| n.op == "Reshape").and_then(|n| n.input(0));
        if let Some(source) = source {
            return self.reshape(source, shape);
        }
        let to = self.ints(shape.iter().copied());
        self.node("Reshape", &[v, to], &[], self.dtype(v), shape)
    }

    fn transpose(&mut self, v: usize, perm: &[usize]) -> usize {
        if perm.is_sorted() {
            return v;
        }
        let shape: Vec<usize> = perm.iter().map(|&p| self.graph.shape(v)[p]).collect();
        let perm = Attr::Ints(perm.iter().map(|&p| p as i64).collect());
        self.node("Transpose", &[v], &[("perm", perm)], self.dtype(v), &shape)
    }

    /// Value `v` read through strides. Axes of stride 0 come out with size 1, to broadcast.
    fn view(&mut self, v: usize, offset: usize, sizes: &[usize], strides: &[usize]) -> Step<usize> {
        let kept: Vec<usize> = sizes.iter().zip(strides).map(|(&n, &s)| if s == 0 { 1 } else { n }).collect();
        let len: usize = self.graph.shape(v).iter().product();
        if offset == 0 && kept.iter().product::<usize>() == len {
            let packed = dense(&kept);
            if (0..kept.len()).all(|d| kept[d] == 1 || strides[d] == packed[d]) {
                return Ok(self.reshape(v, &kept));
            }
        }
        if !matches!(self.dtype(v), DType::F32 | DType::I32) {
            return Err(format!("parts of computed {:?} values", self.dtype(v)));
        }
        let Some(l) = Layout::new(len, offset, &kept, strides) else {
            // Windows that overlap, or steps that do not divide their axis.
            let count: usize = kept.iter().product();
            if count > MAX_PICKED {
                return Err(format!("a view of {count} elements through strides {strides:?}"));
            }
            let mut picked = vec![offset];
            for (&n, &s) in kept.iter().zip(strides) {
                picked = picked.iter().flat_map(|&at| (0..n).map(move |i| at + i * s)).collect();
            }
            let flat = self.reshape(v, &[len]);
            let picked = self.ints(picked);
            let y = self.node("Gather", &[flat, picked], &[("axis", Attr::Int(0))], self.dtype(v), &[count]);
            return Ok(self.reshape(y, &kept));
        };
        let mut y = self.reshape(v, &l.dims);
        if !l.is_all() {
            let cut: Vec<usize> = (0..l.dims.len()).filter(|&d| l.size[d] < l.dims[d]).collect();
            let from = self.ints(cut.iter().map(|&d| l.start[d]));
            let to = self.ints(cut.iter().map(|&d| l.start[d] + l.size[d]));
            let axes = self.ints(cut.iter().copied());
            y = self.node("Slice", &[y, from, to, axes], &[], self.dtype(v), &l.size);
        }
        // Without the axis the window crosses, in the order of the window.
        let axes: Vec<usize> = l.axis.iter().flatten().copied().collect();
        let sorted: Vec<usize> = axes.iter().map(|&d| kept[d]).collect();
        let mut perm: Vec<usize> = (0..axes.len()).collect();
        perm.sort_by_key(|&i| axes[i]);
        if !perm.is_sorted() {
            y = self.reshape(y, &sorted);
            y = self.transpose(y, &perm);
        }
        Ok(self.reshape(y, &kept))
    }

    /// An operand of type `ty` read through strides, as [`Recording::view`] gives it.
    fn operand(&mut self, round: u64, b: &Buf, ty: DType, offset: usize, sizes: &[usize], strides: &[usize]) -> Step<usize> {
        let t = taped(b);
        if let Some((r, v)) = t.live
            && r == round
        {
            if self.dtype(v) != ty {
                return Err(format!("computed {:?} values read as {ty:?}", self.dtype(v)));
            }
            return self.view(v, offset, sizes, strides);
        }
        let kept: Vec<usize> = sizes.iter().zip(strides).map(|(&n, &s)| if s == 0 { 1 } else { n }).collect();
        let key = (Arc::as_ptr(&t.buf) as *const u8 as usize, ty, offset, kept.clone(), strides.to_vec());
        if let Some(&(_, v)) = self.consts.get(&key) {
            return Ok(v);
        }
        let len: usize = kept.iter().product();
        let part = Cpu.gather(&t.buf, &View { offset, sizes: kept.clone(), strides: strides.to_vec() });
        let words = Cpu.download(&part, len);
        let data = if ty == DType::I32 {
            Data::I64(words.iter().map(|&w| w as i32 as i64).collect())
        } else {
            Data::F32(words.into_iter().map(f32::from_bits).collect())
        };
        let v = self.constant(Const { dtype: ty, shape: kept, data });
        // Several parts of one weight share the name, which the file then tells apart.
        if let Some(name) = self.names.get(&key.0) {
            self.graph.values[v].name = name.clone();
        }
        self.consts.insert(key, (t.buf.clone(), v));
        Ok(v)
    }

    /// `x` of `[n, c, *size]` as input of a convolution. Zeros around it that a `Pad` just before
    /// adds are given as padding instead.
    fn unpadded(&mut self, x: usize, padding: &[usize]) -> (usize, Vec<i64>) {
        let shape = self.shape(x);
        let spatial = shape.len() - 2;
        let mut pads: Vec<i64> = [padding, padding].concat().iter().map(|&p| p as i64).collect();
        let mut at = x;
        if let Some(n) = self.producer(at).filter(|n| n.op == "Reshape") {
            at = n.input(0).expect("a reshape has an input");
        }
        let pad = self.producer(at).filter(|n| n.op == "Pad");
        let Some((source, more)) = pad.and_then(|n| Some((n.input(0)?, self.graph.ints_of(n, "pads", 1)?))) else {
            return (x, pads);
        };
        let around = self.shape(at);
        let rank = around.len();
        let outside = |d: usize| more[d] == 0 && more[rank + d] == 0;
        if rank < spatial || around[rank - spatial..] != shape[2..] || !(0..rank - spatial).all(outside) {
            return (x, pads);
        }
        let mut inner = shape;
        for d in 0..spatial {
            let (before, after) = (more[rank - spatial + d], more[2 * rank - spatial + d]);
            pads[d] += before;
            pads[spatial + d] += after;
            inner[2 + d] -= (before + after) as usize;
        }
        (self.reshape(source, &inner), pads)
    }
}

/// `shape` and both strides cut or joined at the axes of `like`, if they are the same elements.
fn aligned(shape: &[usize], sa: &[usize], sb: &[usize], like: &[usize]) -> Option<[Vec<usize>; 3]> {
    let mut coarse = shape.iter().zip(sa).zip(sb).rev().filter(|((n, _), _)| **n > 1);
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    let (mut left, mut a, mut b) = (1, 0, 0);
    for &n in like.iter().rev() {
        if n > 1 && left == 1 {
            let ((&size, &ta), &tb) = coarse.next()?;
            (left, a, b) = (size, ta, tb);
        }
        if n > 1 && left % n != 0 {
            return None;
        }
        out[0].push(n);
        out[1].push(if n > 1 { a } else { 0 });
        out[2].push(if n > 1 { b } else { 0 });
        if n > 1 {
            left /= n;
            a *= n;
            b *= n;
        }
    }
    if left > 1 || coarse.next().is_some() {
        return None;
    }
    out.iter_mut().for_each(|v| v.reverse());
    Some(out)
}

impl Tape {
    /// Wraps a result, recorded with `f` if any of `args` depends on the inputs.
    fn record(&self, buf: Buf, args: &[&Buf], f: impl FnOnce(&mut Recording, u64) -> Step<usize>) -> Buf {
        let mut state = self.0.lock().unwrap();
        let round = state.round;
        let live = args.iter().any(|b| taped(b).live.is_some_and(|(r, _)| r == round));
        let live = match &mut state.recording {
            Some(r) if live && r.error.is_none() => match f(r, round) {
                Ok(v) => Some((round, v)),
                Err(e) => {
                    r.error = Some(e);
                    None
                }
            },
            _ => None,
        };
        Arc::new(Taped { buf, live })
    }

    /// The current value of a buffer, if it depends on the inputs.
    fn unsupported(&self, buf: Buf, args: &[&Buf], what: &str) -> Buf {
        self.record(buf, args, |_, _| Err(what.into()))
    }

    /// Notes that the program looks at the values of `b`.
    fn read<'a>(&self, b: &'a Buf) -> &'a Buf {
        let t = taped(b);
        let mut state = self.0.lock().unwrap();
        let round = state.round;
        if let Some(r) = &mut state.recording
            && t.live.is_some_and(|(at, _)| at == round)
        {
            r.error.get_or_insert("reading computed values on the host".into());
        }
        &t.buf
    }

    fn start(&self, inputs: &[Tensor], how: &Capture) -> Result<Vec<Tensor>> {
        let mut state = self.0.lock().unwrap();
        if state.recording.is_some() {
            return Err(Error::Format("this device is already capturing a graph".into()));
        }
        state.round += 1;
        let mut r = Recording::default();
        r.graph.opset = 21;
        // A quantized one is opened to a new buffer in every use, which has no address to know it by.
        for (name, p) in how.weights.iter().filter(|(_, p)| p.quantized().is_none()) {
            // Those on other devices are no part of what is captured.
            let t = p.get();
            if let Some(t) = t.buffer().downcast_ref::<Taped>() {
                r.names.insert(Arc::as_ptr(&t.buf) as *const u8 as usize, name.clone());
            }
        }
        let mut live = Vec::new();
        for (i, x) in inputs.iter().enumerate() {
            if onnx_code(x.dtype()).is_err() || x.dtype().bits() < Some(8) {
                return Err(Error::Format(format!("input {i} is {:?}, which a graph cannot take", x.dtype())));
            }
            let name = how.inputs.get(i).cloned().unwrap_or_else(|| format!("input_{i}"));
            let v = r.graph.add_value(name, x.dtype(), Some(x.shape().to_vec()));
            r.graph.inputs.push(v);
            r.graph.input_dims.push(x.shape().iter().map(|&n| Some(n)).collect());
            let buf: Buf = Arc::new(Taped { buf: taped(x.buffer()).buf.clone(), live: Some((state.round, v)) });
            live.push(x.with_buffer(buf));
        }
        state.recording = Some(r);
        Ok(live)
    }

    fn finish(&self, outputs: &[Tensor]) -> Result<Graph> {
        let mut state = self.0.lock().unwrap();
        let round = state.round;
        let mut r = state.recording.take().expect("a capture under way");
        for t in outputs {
            if r.error.is_some() {
                break;
            }
            let v = match taped(t.buffer()).live.filter(|l| l.0 == round) {
                Some((_, v)) => Ok(r.reshape(v, t.shape())),
                None if !matches!(t.dtype(), DType::F32 | DType::I32) => Err(format!("a constant {:?} output", t.dtype())),
                None => r.operand(round, t.buffer(), t.dtype(), 0, t.shape(), &dense(t.shape())),
            };
            match v {
                Ok(v) => r.graph.outputs.push(v),
                Err(e) => r.error = Some(e),
            }
        }
        if let Some(e) = r.error {
            return Err(Error::Format(format!("the model cannot be captured: {e}")));
        }
        r.graph.remove_dead();
        Ok(r.graph)
    }
}

impl Graph {
    /// The graph of what `f` computes from `inputs`, for their shapes. They and whatever else `f`
    /// uses, such as the weights of a model, must be on one device made by [`Device::capture`].
    /// Everything that does not depend on the inputs becomes a constant. The result needs no
    /// [`Graph::specialize`]; [`Graph::optimize`] still helps.
    ///
    /// Fails if `f` reads computed values, for example to decide what to do next, or uses an
    /// operation without an ONNX counterpart, as most gradients are.
    ///
    /// ```
    /// use forja::{Device, Rng, Tensor, graph::{Graph, Session}, nn::{Linear, Module}};
    /// let d = Device::capture();
    /// let model = Linear::new(4, 2, true, &mut Rng::new(1), &d);
    /// let x = Tensor::ones(&[3, 4], &d);
    /// let graph = Graph::capture(&[x.clone()], |x| vec![model.forward(&x[0])])?.optimized();
    /// // On an NPU, `Device::open("qnn")?`.
    /// let session = Session::new(&graph, &Device::cpu())?;
    /// assert_eq!(session.run(&[x.clone()])?[0].to_vec(), model.forward(&x).to_vec());
    /// # Ok::<(), forja::Error>(())
    /// ```
    pub fn capture(inputs: &[Tensor], f: impl FnOnce(&[Tensor]) -> Vec<Tensor>) -> Result<Graph> {
        Capture::new().once(inputs, f)
    }
}

/// [`Graph::capture`] with names, for a graph that others will read ([`Graph::save_onnx`]), and
/// for batches of any size.
#[derive(Clone, Default)]
pub struct Capture {
    inputs: Vec<String>,
    outputs: Vec<String>,
    weights: Vec<(String, Param)>,
    any_batch: bool,
}

impl Capture {
    /// A capture without inputs or outputs.
    pub fn new() -> Capture {
        Capture::default()
    }
    /// Names of the inputs, in order. Without them they are `input_0`, `input_1`...
    pub fn inputs(mut self, names: &[&str]) -> Capture {
        self.inputs = names.iter().map(|s| s.to_string()).collect();
        self
    }
    /// Names of the outputs, in order. Without them each has the name of its operator.
    pub fn outputs(mut self, names: &[&str]) -> Capture {
        self.outputs = names.iter().map(|s| s.to_string()).collect();
        self
    }
    /// The weights of the model, as [`Module::params`](crate::nn::Module::params) gives them, so
    /// that they keep their names. One from which something else is computed first has none.
    pub fn weights(mut self, params: &[(String, Param)]) -> Capture {
        self.weights = params.to_vec();
        self
    }
    /// The first axis of every input is the batch, and the graph takes one of any size. It needs
    /// [`Graph::specialize`] before running in forja.
    ///
    /// The model is captured with several batches, made by repeating the rows given, and what
    /// changes from one to another is computed from the size. It is an error if something else than
    /// sizes changes, as in the mean over a batch.
    pub fn any_batch(mut self) -> Capture {
        self.any_batch = true;
        self
    }

    /// The graph of what `f` computes from `inputs`. See [`Graph::capture`].
    pub fn run(&self, inputs: &[Tensor], f: impl Fn(&[Tensor]) -> Vec<Tensor>) -> Result<Graph> {
        if !self.any_batch {
            return self.once(inputs, f);
        }
        if inputs.iter().any(|x| x.shape().first().is_none_or(|&n| n == 0)) {
            return Err(Error::Format("any_batch: every input needs a first axis with some row".into()));
        }
        let with = |sizes: [usize; 3]| -> Result<Graph> {
            let mut graphs = Vec::new();
            for n in sizes {
                let inputs: Vec<Tensor> = inputs.iter().map(|x| rows(x, n)).collect();
                graphs.push(self.once(&inputs, &f)?);
            }
            join(&graphs, sizes)
        };
        // A size that equals another one of the model may give a graph of a different form.
        with([3, 5, 7]).or_else(|_| with([11, 13, 17]))
    }

    fn once(&self, inputs: &[Tensor], f: impl FnOnce(&[Tensor]) -> Vec<Tensor>) -> Result<Graph> {
        let elsewhere = || Error::Format("the inputs of a capture must be on a device from Device::capture".into());
        let device = inputs.first().ok_or_else(elsewhere)?.device().clone();
        let tape = device.0.tape().ok_or_else(elsewhere)?;
        if inputs.iter().any(|x| *x.device() != device) {
            return Err(elsewhere());
        }
        if !self.inputs.is_empty() && self.inputs.len() != inputs.len() {
            return Err(Error::Format(format!("{} names for {} inputs", self.inputs.len(), inputs.len())));
        }
        /// Ends the capture if `f` panics.
        struct Stop<'a>(&'a Tape);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.0.lock().unwrap_or_else(|e| e.into_inner()).recording = None;
            }
        }
        let live = tape.start(inputs, self)?;
        let _stop = Stop(tape);
        let outputs = crate::no_grad(|| f(&live));
        if outputs.iter().any(|x| *x.device() != device) {
            return Err(elsewhere());
        }
        if !self.outputs.is_empty() && self.outputs.len() != outputs.len() {
            return Err(Error::Format(format!("{} names for {} outputs", self.outputs.len(), outputs.len())));
        }
        let mut g = tape.finish(&outputs)?;
        for (i, name) in self.outputs.iter().enumerate() {
            let v = g.outputs[i];
            // An input or a weight that is also an output keeps its own name.
            if g.nodes.iter().any(|n| n.outputs.contains(&v)) {
                g.values[v].name = name.clone();
            }
        }
        Ok(g)
    }
}

/// `n` rows of `x`, starting again when they end.
fn rows(x: &Tensor, n: usize) -> Tensor {
    let mut shape = x.shape().to_vec();
    let bytes = x.to_bytes();
    let row = bytes.len() / shape[0];
    let bytes: Vec<u8> = bytes.iter().copied().cycle().take(n * row).collect();
    shape[0] = n;
    Tensor::from_bytes(&bytes, &shape, x.dtype(), x.device())
}

/// `k` and `p` for each number, if it is `k * size + p` in the three captures.
fn growth(numbers: &[Vec<i64>; 3], sizes: [usize; 3]) -> Option<(Vec<i64>, Vec<i64>)> {
    let [n0, n1, n2] = sizes.map(|n| n as i64);
    let [a, b, c] = numbers;
    if a.len() != b.len() || a.len() != c.len() {
        return None;
    }
    let one = |((&x, &y), &z): ((&i64, &i64), &i64)| {
        let k = y.checked_sub(x)? / (n1 - n0);
        let p = x.checked_sub(k.checked_mul(n0)?)?;
        let at = |n: i64| k.checked_mul(n)?.checked_add(p);
        (at(n1)? == y && at(n2)? == z).then_some((k, p))
    };
    a.iter().zip(b).zip(c).map(one).collect::<Option<Vec<_>>>().map(|v| v.into_iter().unzip())
}

/// `c` with size 1 in the axes where the shapes `a` and `b` differ, if it repeats along them.
fn unit(c: &Const, a: &[usize], b: &[usize]) -> Option<Const> {
    if a.len() != b.len() || c.shape.len() != a.len() {
        return None;
    }
    let shape: Vec<usize> = c.shape.iter().zip(a.iter().zip(b)).map(|(&n, (x, y))| if x == y { n } else { 1 }).collect();
    let (from, to) = (dense(&c.shape), dense(&shape));
    // Where the element that each one must equal is, in the whole and in the unit.
    let at = |i: usize, strides: &[usize]| -> usize {
        (0..shape.len()).map(|d| (i / from[d] % c.shape[d]) * strides[d] * (shape[d] == c.shape[d]) as usize).sum()
    };
    let (len, small) = (c.len(), shape.iter().product::<usize>());
    macro_rules! pick {
        ($v:expr, $same:expr, $kind:path) => {{
            if !(0..len).all(|i| $same(&$v[i], &$v[at(i, &from)])) {
                return None;
            }
            let mut out = vec![Default::default(); small];
            (0..len).for_each(|i| out[at(i, &to)] = $v[i]);
            $kind(out)
        }};
    }
    let data = match &c.data {
        Data::F32(v) => pick!(v, |a: &f32, b: &f32| a.to_bits() == b.to_bits(), Data::F32),
        Data::I64(v) => pick!(v, |a: &i64, b: &i64| a == b, Data::I64),
    };
    Some(Const { dtype: c.dtype, shape, data })
}

/// Makes the nodes that compute sizes from the batch, which go before the others.
struct Sizer {
    first: Vec<Node>,
    /// The sizes computed so far, by what multiplies the batch and what is added to it.
    known: HashMap<(Vec<i64>, Vec<i64>), usize>,
    batch: Option<usize>,
}

impl Sizer {
    fn node(&mut self, g: &mut Graph, op: &str, inputs: Vec<usize>, attrs: &[(&str, i64)], dtype: DType, shape: Option<Vec<usize>>) -> usize {
        let name = format!("batch_{op}_{}", self.first.len());
        let out = g.add_value(name.clone(), dtype, shape);
        self.first.push(Node {
            op: op.into(),
            name,
            inputs: inputs.into_iter().map(Some).collect(),
            outputs: vec![out],
            attrs: attrs.iter().map(|&(k, a)| (k.into(), Attr::Int(a))).collect(),
        });
        out
    }

    /// `times * batch + plus`.
    fn size(&mut self, g: &mut Graph, times: Vec<i64>, plus: Vec<i64>) -> usize {
        let key = (times, plus);
        if let Some(&v) = self.known.get(&key) {
            return v;
        }
        let batch = match self.batch {
            Some(v) => v,
            None => self.node(g, "Shape", vec![g.inputs[0]], &[("start", 0), ("end", 1)], DType::I64, Some(vec![1])),
        };
        self.batch = Some(batch);
        let len = vec![key.0.len()];
        let times = g.add_const("batch_times".into(), Const::int(len.clone(), key.0.clone()));
        let y = self.node(g, "Mul", vec![batch, times], &[], DType::I64, Some(len.clone()));
        let plus = g.add_const("batch_plus".into(), Const::int(len.clone(), key.1.clone()));
        let y = self.node(g, "Add", vec![y, plus], &[], DType::I64, Some(len));
        self.known.insert(key, y);
        y
    }
}

/// One graph for any batch out of the ones captured with `sizes`, equal but for numbers that grow
/// with the batch: those are computed from the size of the first input.
fn join(graphs: &[Graph], sizes: [usize; 3]) -> Result<Graph> {
    let fails = |what: String| Err(Error::Format(format!("the model cannot take any batch: {what}")));
    let mut g = graphs[0].clone();
    for other in &graphs[1..] {
        let same = |(a, b): (&Node, &Node)| a.op == b.op && a.inputs == b.inputs && a.outputs == b.outputs;
        let form = g.nodes.len() == other.nodes.len() && g.values.len() == other.values.len() && g.outputs == other.outputs;
        if !form || !g.nodes.iter().zip(&other.nodes).all(same) {
            return fails("what it does depends on the size".into());
        }
        if let Some((n, _)) = g.nodes.iter().zip(&other.nodes).find(|(a, b)| a.attrs != b.attrs) {
            return fails(format!("the attributes of {} depend on it", n.name));
        }
    }
    let read: std::collections::BTreeSet<usize> = g.nodes.iter().flat_map(|n| n.inputs.iter().flatten()).chain(&g.outputs).copied().collect();
    let mut sizer = Sizer { first: Vec::new(), known: HashMap::new(), batch: None };
    for v in read {
        let Some(c) = g.values[v].data.clone() else { continue };
        let others = [1, 2].map(|i| graphs[i].constant(v));
        if others.iter().all(|o| *o == Some(&*c)) {
            continue;
        }
        let users: Vec<(usize, usize)> = (g.nodes.iter().enumerate())
            .flat_map(|(i, n)| (0..n.inputs.len()).filter(move |&k| n.inputs[k] == Some(v)).map(move |k| (i, k)))
            .collect();
        let whose = users.first().map_or("an output".into(), |u| format!("a constant of {}", g.nodes[u.0].name));
        let depends = || fails(format!("{whose} depends on the size"));
        let [Some(b), Some(d)] = others else { return depends() };
        let y = if b.shape != c.shape || d.shape != c.shape {
            // The same value all along the batch, such as the first state of a recurrent layer.
            let shapes = [&*c, b, d].map(|c| c.shape.iter().map(|&n| n as i64).collect::<Vec<_>>());
            let units = [&*c, b, d].map(|x| unit(x, &c.shape, &b.shape));
            let (Some((times, plus)), [Some(one), Some(two), Some(three)]) = (growth(&shapes, sizes), units) else {
                return depends();
            };
            if one != two || one != three {
                return depends();
            }
            let one = g.add_const(g.values[v].name.clone(), one);
            let to = sizer.size(&mut g, times, plus);
            sizer.node(&mut g, "Expand", vec![one, to], &[], c.dtype, None)
        } else {
            let numbers = [&*c, b, d].map(Const::ints);
            let Some((times, plus)) = growth(&numbers, sizes).filter(|_| c.dtype == DType::I64) else {
                return depends();
            };
            // A reshape works out one size by itself.
            let grows = times.iter().filter(|&&k| k != 0).count();
            let zeros = times.iter().zip(&plus).any(|(&k, &p)| k == 0 && p == 0);
            if grows == 1 && !zeros && users.iter().all(|&(i, k)| g.nodes[i].op == "Reshape" && k == 1) {
                let to = times.iter().zip(&plus).map(|(&k, &p)| if k == 0 { p } else { -1 }).collect();
                g.values[v].data = Some(Arc::new(Const::int(c.shape.clone(), to)));
                continue;
            }
            sizer.size(&mut g, times, plus)
        };
        for (i, k) in users {
            g.nodes[i].inputs[k] = Some(y);
        }
        for o in g.outputs.iter_mut().filter(|o| **o == v) {
            *o = y;
        }
    }
    g.nodes.splice(0..0, sizer.first);
    // Sizes are known where the three agree.
    let dims = |v: usize| -> Vec<Option<usize>> {
        let at = |i: usize| graphs[i].shape(v);
        (0..at(0).len()).map(|d| Some(at(0)[d]).filter(|&n| at(1)[d] == n && at(2)[d] == n)).collect()
    };
    g.input_dims = g.inputs.iter().map(|&v| dims(v)).collect();
    // By the outputs as they were captured: some may be computed now.
    g.declared = graphs[0].outputs.iter().map(|&v| Declared { dtype: Some(graphs[0].values[v].dtype), dims: dims(v) }).collect();
    for v in 0..graphs[0].values.len() {
        if g.values[v].data.is_none() && graphs[1..].iter().any(|o| o.values[v].shape != g.values[v].shape) {
            g.values[v].shape = None;
        }
    }
    Ok(g)
}

impl Backend for Tape {
    fn name(&self) -> String {
        "graph capture".into()
    }
    fn tape(&self) -> Option<&Tape> {
        Some(self)
    }
    fn upload(&self, words: Vec<u32>) -> Buf {
        Arc::new(Taped { buf: Cpu.upload(words), live: None })
    }
    fn download(&self, a: &Buf, words: usize) -> Vec<u32> {
        Cpu.download(self.read(a), words)
    }

    fn cast(&self, a: &Buf, from: DType, to: DType, len: usize) -> Buf {
        self.record(Cpu.cast(&taped(a).buf, from, to, len), &[a], |r, _| {
            let v = taped(a).live.expect("the only operand").1;
            if r.dtype(v) != from {
                return Err(format!("computed {:?} values read as {from:?}", r.dtype(v)));
            }
            let shape = r.shape(v);
            Ok(r.node("Cast", &[v], &[("to", Attr::Int(onnx_code(to)?))], to, &shape))
        })
    }

    fn unary(&self, op: Unary, a: &Buf, len: usize) -> Buf {
        self.record(Cpu.unary(op, &taped(a).buf, len), &[a], |r, _| {
            let v = taped(a).live.expect("the only operand").1;
            let shape = r.shape(v);
            let f = DType::F32;
            if r.dtype(v) != f || shape.iter().product::<usize>() != len {
                return Err(format!("{op:?} of part of a value or of {:?}", r.dtype(v)));
            }
            let (name, constant) = match op {
                Unary::Neg => ("Neg", None),
                Unary::Exp => ("Exp", None),
                Unary::Ln => ("Log", None),
                Unary::Sqrt => ("Sqrt", None),
                Unary::Abs => ("Abs", None),
                Unary::Tanh => ("Tanh", None),
                Unary::Sigmoid => ("Sigmoid", None),
                Unary::Relu => ("Relu", None),
                Unary::Sin => ("Sin", None),
                Unary::Cos => ("Cos", None),
                Unary::Erf => ("Erf", None),
                Unary::Floor => ("Floor", None),
                Unary::AddScalar(c) => ("Add", Some(c)),
                Unary::PowScalar(c) => ("Pow", Some(c)),
                Unary::MulScalar(c) => {
                    // A sum divided by the number of its elements.
                    if let Some(n) = r.producer(v).filter(|n| n.op == "ReduceSum") {
                        let (x, axes) = (n.input(0).unwrap(), n.input(1).unwrap());
                        let axis = r.graph.constant(axes).unwrap().ints()[0] as usize;
                        if c == 1.0 / r.graph.shape(x)[axis] as f32 {
                            return Ok(r.node("ReduceMean", &[x, axes], &[("keepdims", Attr::Int(0))], f, &shape));
                        }
                    }
                    ("Mul", Some(c))
                }
                Unary::Step => {
                    let zero = r.scalar(f, 0.0);
                    let y = r.node("Greater", &[v, zero], &[], DType::Bool, &shape);
                    return Ok(r.node("Cast", &[y], &[("to", Attr::Int(1))], f, &shape));
                }
                Unary::Gelu => {
                    let how = ("approximate", Attr::Str("tanh".into()));
                    return Ok(r.node("Gelu", &[v], &[how], f, &shape));
                }
                Unary::GeluGrad | Unary::Erfc => return Err(format!("ONNX has no {op:?}")),
            };
            let mut inputs = vec![v];
            inputs.extend(constant.map(|c| r.scalar(f, c)));
            Ok(r.node(name, &inputs, &[], f, &shape))
        })
    }

    fn binary(&self, ty: DType, op: Binary, a: &Buf, b: &Buf, shape: &[usize], sa: &[usize], sb: &[usize]) -> Buf {
        let out = Cpu.binary(ty, op, &taped(a).buf, &taped(b).buf, shape, sa, sb);
        self.record(out, &[a, b], |r, round| {
            // In the shape one of the operands already has, if possible: an operation on whole
            // channels then looks like one.
            let len: usize = shape.iter().product();
            let known = [a, b].into_iter().filter_map(|x| taped(x).live.filter(|l| l.0 == round));
            let likes: Vec<Vec<usize>> = known.map(|(_, v)| r.shape(v)).filter(|s| s.iter().product::<usize>() == len).collect();
            let found = likes.iter().find_map(|like| aligned(shape, sa, sb, like));
            let [shape, sa, sb] = found.unwrap_or([shape.to_vec(), sa.to_vec(), sb.to_vec()]);
            // `Tensor::where_` joins the bits of two floats of which one is 0. ONNX has no way to
            // read those bits, and the sum is the same number.
            let kept = |r: &Recording, b: &Buf| match taped(b).live.filter(|l| l.0 == round) {
                Some((_, v)) => r.dtype(v) == DType::F32 && r.producer(v).is_some_and(|n| n.op == "Where"),
                None => true,
            };
            let floats = [a, b].iter().any(|x| taped(x).live.is_some_and(|l| l.0 == round && r.dtype(l.1) == DType::F32));
            let (ty, op) = match op {
                Binary::Or if ty == DType::I32 && floats && kept(r, a) && kept(r, b) => (DType::F32, Binary::Add),
                _ => (ty, op),
            };
            let x = r.operand(round, a, ty, 0, &shape, &sa)?;
            let y = r.operand(round, b, ty, 0, &shape, &sb)?;
            let name = match op {
                Binary::Add => "Add",
                Binary::Sub => "Sub",
                Binary::Mul => "Mul",
                Binary::Div => "Div",
                Binary::Max => "Max",
                Binary::Min => "Min",
                Binary::Pow => "Pow",
                Binary::And => "BitwiseAnd",
                Binary::Or => "BitwiseOr",
                Binary::Xor => "BitwiseXor",
                Binary::Quotient => "Div",
                Binary::Modulo => return Ok(r.node("Mod", &[x, y], &[("fmod", Attr::Int(0))], ty, &shape)),
                Binary::Rem => {
                    let y = r.node("Mod", &[x, y], &[("fmod", Attr::Int(1))], ty, &shape);
                    return Ok(y);
                }
                Binary::Eq | Binary::Lt | Binary::Le => {
                    let name = match op {
                        Binary::Eq => "Equal",
                        Binary::Lt => "Less",
                        _ => "LessOrEqual",
                    };
                    let y = r.node(name, &[x, y], &[], DType::Bool, &shape);
                    return Ok(r.node("Cast", &[y], &[("to", Attr::Int(onnx_code(ty)?))], ty, &shape));
                }
                Binary::Keep => {
                    let mask = r.shape(y);
                    let mask = r.node("Cast", &[y], &[("to", Attr::Int(9))], DType::Bool, &mask);
                    let zero = r.scalar(ty, 0.0);
                    return Ok(r.node("Where", &[mask, x, zero], &[], ty, &shape));
                }
                Binary::Atan2 | Binary::Shl | Binary::Shr => return Err(format!("ONNX has no {op:?}")),
            };
            Ok(r.node(name, &[x, y], &[], ty, &shape))
        })
    }

    fn reduce(&self, ty: DType, op: Reduce, a: &Buf, outer: usize, n: usize, inner: usize) -> Buf {
        self.record(Cpu.reduce(ty, op, &taped(a).buf, outer, n, inner), &[a], |r, round| {
            let shape = [outer, n, inner];
            let x = r.operand(round, a, ty, 0, &shape, &dense(&shape))?;
            let axes = r.ints([1]);
            let name = match op {
                Reduce::Sum => "ReduceSum",
                Reduce::Max => "ReduceMax",
                Reduce::Min => "ReduceMin",
                Reduce::Prod => "ReduceProd",
            };
            Ok(r.node(name, &[x, axes], &[("keepdims", Attr::Int(0))], ty, &[outer, inner]))
        })
    }

    fn gather(&self, a: &Buf, view: &View) -> Buf {
        self.record(Cpu.gather(&taped(a).buf, view), &[a], |r, _| {
            let v = taped(a).live.expect("the only operand").1;
            let y = r.view(v, view.offset, &view.sizes, &view.strides)?;
            if r.graph.shape(y) == view.sizes {
                return Ok(y);
            }
            let to = r.ints(view.sizes.iter().copied());
            Ok(r.node("Expand", &[y, to], &[], r.dtype(y), &view.sizes))
        })
    }

    fn scatter(&self, a: &Buf, view: &View, len: usize) -> Buf {
        self.record(Cpu.scatter(&taped(a).buf, view, len), &[a], |r, _| {
            let v = taped(a).live.expect("the only operand").1;
            let l = Layout::new(len, view.offset, &view.sizes, &view.strides)
                .ok_or("values spread through strides that are no box")?;
            let axes: Vec<usize> = l.axis.iter().flatten().copied().collect();
            // Axes that `l` leaves out have size 1.
            let mut order = axes.clone();
            order.sort();
            let own: Vec<usize> = order.iter().map(|&d| view.sizes[d]).collect();
            let perm: Vec<usize> = axes.iter().map(|d| order.binary_search(d).unwrap()).collect();
            let y = r.reshape(v, &own);
            let y = r.transpose(y, &perm);
            let y = r.reshape(y, &l.size);
            let after = (0..l.dims.len()).map(|d| l.dims[d] - l.start[d] - l.size[d]);
            let pads: Vec<usize> = l.start.iter().copied().chain(after).collect();
            let pads = r.ints(pads);
            Ok(r.node("Pad", &[y, pads], &[], r.dtype(v), &l.dims))
        })
    }

    fn matmul(&self, a: &Buf, b: &Buf, d: MatMul) -> Buf {
        self.record(Cpu.matmul(&taped(a).buf, &taped(b).buf, d), &[a, b], |r, round| {
            let f = DType::F32;
            let (m, k, n) = (d.m, d.k, d.n);
            let turned = |rows: usize, columns: usize, t: bool| if t { [1, rows] } else { [columns, 1] };
            if d.batch == 1 && taped(b).live.is_none_or(|l| l.0 != round) {
                let x = r.operand(round, a, f, 0, &[m, k], &turned(m, k, d.ta))?;
                // The weights as `[n, k]`, the layout of a linear layer.
                let w = r.operand(round, b, f, 0, &[n, k], &turned(n, k, !d.tb))?;
                return Ok(r.node("Gemm", &[x, w], &[("transB", Attr::Int(1))], f, &[m, n]));
            }
            let mut side = |b: &Buf, rows: usize, columns: usize, t: bool| {
                let [sr, sc] = turned(rows, columns, t);
                if d.batch == 1 {
                    r.operand(round, b, f, 0, &[rows, columns], &[sr, sc])
                } else {
                    r.operand(round, b, f, 0, &[d.batch, rows, columns], &[rows * columns, sr, sc])
                }
            };
            let (x, y) = (side(a, m, k, d.ta)?, side(b, k, n, d.tb)?);
            let shape = [d.batch, m, n];
            Ok(r.node("MatMul", &[x, y], &[], f, &shape[(d.batch == 1) as usize..]))
        })
    }

    fn select(&self, a: &Buf, idx: &[u32], width: usize) -> Buf {
        self.record(Cpu.select(&taped(a).buf, idx, width), &[a], |r, _| {
            let v = taped(a).live.expect("the only operand").1;
            let rows = r.graph.shape(v).iter().product::<usize>() / width;
            let x = r.view(v, 0, &[rows, width], &[width, 1])?;
            let i = r.ints(idx.iter().map(|&i| i as usize));
            Ok(r.node("Gather", &[x, i], &[("axis", Attr::Int(0))], r.dtype(v), &[idx.len(), width]))
        })
    }
    fn select_indexed(&self, a: &Buf, idx: &Buf, count: usize, width: usize) -> Option<Buf> {
        let table = &taped(a).buf;
        let picked = Cpu.select(table, &Cpu.download(&taped(idx).buf, count), width);
        Some(self.record(picked, &[a, idx], |r, round| {
            let words = Cpu.host(table).map_or(0, <[u32]>::len);
            let live = taped(a).live.filter(|l| l.0 == round);
            // The words of a constant table do not tell their type, but rows are only copied.
            let ty = live.map_or(DType::F32, |(_, v)| r.dtype(v));
            let rows = live.map_or(words, |(_, v)| r.graph.shape(v).iter().product()) / width;
            let x = r.operand(round, a, ty, 0, &[rows, width], &[width, 1])?;
            let i = r.operand(round, idx, DType::I32, 0, &[count], &[1])?;
            Ok(r.node("Gather", &[x, i], &[("axis", Attr::Int(0))], ty, &[count, width]))
        }))
    }
    fn select_reduce(&self, op: Reduce, a: &Buf, idx: &[u32], rows: usize, width: usize) -> Buf {
        let out = Cpu.select_reduce(op, &taped(a).buf, idx, rows, width);
        self.unsupported(out, &[a], "adding rows by index")
    }
    fn fold(&self, a: &Buf, f: Fold) -> Buf {
        self.unsupported(Cpu.fold(&taped(a).buf, f), &[a], "adding overlapping windows")
    }

    fn softmax(&self, a: &Buf, outer: usize, n: usize, inner: usize, log: bool) -> Option<Buf> {
        let out = Cpu.softmax(&taped(a).buf, outer, n, inner, log)?;
        Some(self.record(out, &[a], |r, round| {
            let shape = if inner == 1 { vec![outer, n] } else { vec![outer, n, inner] };
            let x = r.operand(round, a, DType::F32, 0, &shape, &dense(&shape))?;
            let name = if log { "LogSoftmax" } else { "Softmax" };
            Ok(r.node(name, &[x], &[("axis", Attr::Int(1))], DType::F32, &shape))
        }))
    }

    fn conv2d(&self, x: &Buf, weight: &Buf, c: Conv) -> Option<Buf> {
        let out = Cpu.conv2d(&taped(x).buf, &taped(weight).buf, c)?;
        Some(self.record(out, &[x, weight], |r, round| {
            let (image, kernel) = ([c.n, c.c, c.h, c.w], [c.out, c.c, c.kh, c.kw]);
            let x = r.operand(round, x, DType::F32, 0, &image, &dense(&image))?;
            let w = r.operand(round, weight, DType::F32, 0, &kernel, &dense(&kernel))?;
            let (x, pads) = r.unpadded(x, &[c.padding; 2]);
            let attrs = [
                ("kernel_shape", Attr::Ints(vec![c.kh as i64, c.kw as i64])),
                ("strides", Attr::Ints(vec![c.stride as i64; 2])),
                ("pads", Attr::Ints(pads)),
            ];
            Ok(r.node("Conv", &[x, w], &attrs, DType::F32, &[c.n, c.out, c.lh(), c.lw()]))
        }))
    }

    fn max_pool2d(&self, x: &Buf, w: Windows) -> Option<Buf> {
        let out = Cpu.max_pool2d(&taped(x).buf, w)?;
        Some(self.record(out, &[x], |r, round| {
            let image = [w.n, w.c, w.h, w.w];
            let x = r.operand(round, x, DType::F32, 0, &image, &dense(&image))?;
            let attrs = [
                ("kernel_shape", Attr::Ints(vec![w.kh as i64, w.kw as i64])),
                ("strides", Attr::Ints(vec![w.stride as i64; 2])),
            ];
            Ok(r.node("MaxPool", &[x], &attrs, DType::F32, &[w.n, w.c, w.lh(), w.lw()]))
        }))
    }

    fn depthwise(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Option<Buf> {
        let out = Cpu.depthwise(&taped(a).buf, &taped(b).buf, f, pass)?;
        if pass != Pass::Forward {
            return Some(self.unsupported(out, &[a, b], "gradients of convolutions"));
        }
        Some(self.record(out, &[a, b], |r, round| {
            // Engines take two spatial axes; forja puts unused ones first.
            let from = (f.size[0] == 1 && f.kernel[0] == 1) as usize;
            let shape = |head: [usize; 2], tail: [usize; 3]| [&head[..], &tail[from..]].concat();
            let (image, kernel) = (shape([f.n, f.c], f.size), shape([f.c, 1], f.kernel));
            let x = r.operand(round, a, DType::F32, 0, &image, &dense(&image))?;
            let w = r.operand(round, b, DType::F32, 0, &kernel, &dense(&kernel))?;
            let (x, pads) = r.unpadded(x, &[0, 0, 0][from..]);
            let ints = |v: [usize; 3]| Attr::Ints(v[from..].iter().map(|&x| x as i64).collect());
            let attrs = [
                ("group", Attr::Int(f.c as i64)),
                ("kernel_shape", ints(f.kernel)),
                ("strides", ints(f.stride)),
                ("dilations", ints(f.dilation)),
                ("pads", Attr::Ints(pads)),
            ];
            Ok(r.node("Conv", &[x, w], &attrs, DType::F32, &shape([f.n, f.c], f.windows())))
        }))
    }

    fn concat(&self, a: &Buf, b: &Buf, outer: usize, na: usize, nb: usize) -> Option<Buf> {
        let out = Cpu.concat(&taped(a).buf, &taped(b).buf, outer, na, nb)?;
        Some(self.record(out, &[a, b], |r, round| {
            let known = [a, b].into_iter().find_map(|x| taped(x).live.filter(|l| l.0 == round));
            let ty = known.map_or(DType::F32, |(_, v)| r.dtype(v));
            let x = r.operand(round, a, ty, 0, &[outer, na], &[na, 1])?;
            let y = r.operand(round, b, ty, 0, &[outer, nb], &[nb, 1])?;
            Ok(r.node("Concat", &[x, y], &[("axis", Attr::Int(1))], ty, &[outer, na + nb]))
        }))
    }

    fn normalize(&self, a: &Buf, rows: usize, n: usize, eps: f32) -> Option<Buf> {
        let out = Cpu.normalize(&taped(a).buf, rows, n, eps)?;
        Some(self.record(out, &[a], |r, round| {
            let x = r.operand(round, a, DType::F32, 0, &[rows, n], &[n, 1])?;
            let ones = r.constant(Const::float(vec![n], vec![1.0; n]));
            let attrs = [("axis", Attr::Int(-1)), ("epsilon", Attr::Float(eps))];
            Ok(r.node("LayerNormalization", &[x, ones], &attrs, DType::F32, &[rows, n]))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_align_with_the_ones_operands_have() {
        // [n, c, h * w] with a value per channel, against [n, c, h, w].
        let got = aligned(&[2, 3, 20], &[60, 20, 1], &[0, 1, 0], &[2, 3, 4, 5]).unwrap();
        assert_eq!(got, [vec![2, 3, 4, 5], vec![60, 20, 5, 1], vec![0, 1, 0, 0]]);
        // Units go where the other shape has them.
        let got = aligned(&[3, 20], &[20, 1], &[1, 0], &[1, 3, 4, 5]).unwrap();
        assert_eq!(got, [vec![1, 3, 4, 5], vec![0, 20, 5, 1], vec![0, 1, 0, 0]]);
        assert!(aligned(&[4, 5], &[5, 1], &[5, 1], &[2, 10]).is_none());
        assert!(aligned(&[4, 5], &[5, 1], &[5, 1], &[5]).is_none());
    }

    #[test]
    fn windows_are_boxes_or_nothing() {
        // Rows 1..3 of every one of 2 blocks of [4, 5], blocks last.
        let l = Layout::new(40, 5, &[2, 5, 2], &[5, 1, 20]).unwrap();
        assert_eq!((l.dims, l.start, l.size), (vec![2, 4, 5], vec![0, 1, 0], vec![2, 2, 5]));
        assert_eq!(l.axis, [Some(2), Some(0), Some(1)]);
        // Every second element, from the second.
        let l = Layout::new(10, 1, &[5], &[2]).unwrap();
        assert_eq!((l.dims, l.start, l.size), (vec![5, 2], vec![0, 1], vec![5, 1]));
        // Overlapping windows, and one that crosses the end of a row.
        assert!(Layout::new(10, 0, &[8, 3], &[1, 1]).is_none());
        assert!(Layout::new(20, 3, &[4, 3], &[5, 1]).is_none());
    }
}
