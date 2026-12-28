//! [`Graph`] to ONNX files, the way back of `onnx.rs`: field numbers follow `onnx.proto` of onnx 1.24.

use super::onnx::dtype_of;
use super::proto::Message;
use super::*;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

/// Protobuf messages end at 2 GiB. The rest of the model gets a share of that.
const MOST: usize = (1 << 31) - (64 << 20);

/// Weights smaller than this stay in the model when the others go to their own file.
const SMALL: usize = 1024;

/// Weights in their own file start at a multiple of this, so that they can be mapped to memory.
const PAGE: usize = 4096;

fn err(what: String) -> Error {
    Error::Format(what)
}

/// The number of a type in `TensorProto.DataType`, if ONNX has it.
pub(super) fn code_of(t: DType) -> Result<i64> {
    let code = (1..=26).find(|&c| dtype_of(c).is_ok_and(|d| d == t));
    code.ok_or_else(|| err(format!("ONNX has no type {t:?}")))
}

/// First version of the file format with a type.
fn format_of(t: DType) -> i64 {
    match t {
        DType::I2 | DType::U2 => 13,
        DType::F4E2M1 => 11,
        DType::I4 | DType::U4 => 10,
        t if t.is_small_float() => 9,
        _ => 8,
    }
}

fn sizes(g: &Graph, v: usize) -> Option<Vec<Option<usize>>> {
    let shape = g.values[v].shape.as_ref()?;
    Some(shape.iter().map(|&n| Some(n)).collect())
}

/// The file with the large weights.
struct Weights {
    name: String,
    file: std::io::BufWriter<std::fs::File>,
    at: usize,
}

struct Writer {
    /// Names taken anywhere in the file: those of a subgraph may not hide others.
    used: HashSet<String>,
    domains: Vec<String>,
    format: i64,
    weights: Option<Weights>,
}

impl Graph {
    /// Writes the graph as an ONNX model. Weights that do not fit in it, because the format ends at
    /// 2 GiB, go to a second file next to it with `.data` added to the name.
    ///
    /// Takes graphs from [`Graph::capture`] and [`Capture`], also optimized, and from
    /// [`Graph::load_onnx`]. The latter only before [`Graph::specialize`], which changes the types of
    /// its integers. `F64` weights are written with the digits of `F32`, the ones they are read with.
    ///
    /// ```
    /// use forja::{Device, Rng, Tensor, graph::Capture, nn::{Linear, Module}};
    /// let d = Device::capture();
    /// let model = Linear::new(4, 2, true, &mut Rng::new(1), &d);
    /// let x = Tensor::ones(&[1, 4], &d);
    /// let graph = Capture::new()
    ///     .inputs(&["features"])
    ///     .outputs(&["scores"])
    ///     .weights(&model.params())
    ///     .any_batch()
    ///     .run(&[x], |x| vec![model.forward(&x[0])])?;
    /// let path = std::env::temp_dir().join("forja-doc-linear.onnx");
    /// graph.save_onnx(&path)?;
    /// # std::fs::remove_file(path)?;
    /// # Ok::<(), forja::Error>(())
    /// ```
    pub fn save_onnx(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_onnx_with(path, MOST)
    }

    /// [`Graph::save_onnx`] with the weights in their own file if they take more than `most` bytes.
    pub fn save_onnx_with(&self, path: impl AsRef<Path>, most: usize) -> Result<()> {
        let path = path.as_ref();
        self.check_types()?;
        let apart = self.stored_bytes() > most.min(MOST);
        let weights = if apart {
            let name = path.file_name().and_then(|n| n.to_str());
            let name = name.ok_or_else(|| err(format!("{}: the name of a file is needed", path.display())))?;
            let name = format!("{name}.data");
            let file = std::io::BufWriter::new(std::fs::File::create(path.with_file_name(&name))?);
            Some(Weights { name, file, at: 0 })
        } else {
            None
        };
        crate::io::write_atomically(path, &self.write(weights)?)
    }

    /// The bytes of the file that [`Graph::save_onnx`] writes. The weights must fit in it.
    pub fn to_onnx_bytes(&self) -> Result<Vec<u8>> {
        self.check_types()?;
        if self.stored_bytes() > MOST {
            return Err(err("the weights do not fit in one ONNX file: use save_onnx".into()));
        }
        self.write(None)
    }

    /// Constants that something reads.
    fn stored(&self) -> Vec<usize> {
        let read = self.nodes.iter().flat_map(|n| n.inputs.iter().flatten()).chain(&self.outputs);
        let read: HashSet<usize> = read.copied().filter(|&v| self.values[v].data.is_some()).collect();
        let mut read: Vec<usize> = read.into_iter().collect();
        read.sort();
        read
    }

    fn stored_bytes(&self) -> usize {
        self.stored().iter().filter_map(|&v| self.constant(v)).map(|c| c.dtype.bytes(c.len())).sum()
    }

    fn check_types(&self) -> Result<()> {
        let fixed = self.inputs.iter().any(|&v| self.values[v].shape.is_some());
        if !self.declared.is_empty() && fixed {
            return Err(err("save the graph before Graph::specialize, which changes the types of integers".into()));
        }
        if !self.sequences.is_empty() {
            return Err(err("graphs with sequences or text as inputs cannot be saved".into()));
        }
        if self.declared.iter().any(|d| d.dtype.is_none()) {
            return Err(err("graphs with sequences or text as outputs cannot be saved".into()));
        }
        Ok(())
    }

    fn write(&self, weights: Option<Weights>) -> Result<Vec<u8>> {
        let mut w = Writer { used: HashSet::new(), domains: Vec::new(), format: 8, weights };
        // The names that the user sees first, so that they are the ones that stay as they are.
        let mut names = vec![String::new(); self.values.len()];
        for &v in self.inputs.iter().chain(&self.outputs) {
            if names[v].is_empty() {
                names[v] = w.unique(&self.values[v].name, v);
            }
        }
        let graph = w.graph(self, names, "forja")?;
        if let Some(mut weights) = w.weights {
            weights.file.flush()?;
        }
        let mut model = Message::default();
        let newer = match self.opset {
            ..=18 => 8,
            19 | 20 => 9,
            21 | 22 => 10,
            23 => 11,
            24 => 12,
            25..=27 => 13,
            _ => 14,
        };
        model.int(1, w.format.max(newer));
        model.string(2, "forja-rs");
        model.string(3, env!("CARGO_PKG_VERSION"));
        model.message(7, graph);
        for domain in std::iter::once(String::new()).chain(w.domains) {
            let version = match domain.as_str() {
                "" => self.opset,
                other => self.domains.get(other).copied().unwrap_or(1),
            };
            let mut set = Message::default();
            set.string(1, &domain);
            set.int(2, version);
            model.message(8, set);
        }
        Ok(model.0)
    }
}

impl Writer {
    fn unique(&mut self, name: &str, v: usize) -> String {
        let name = if name.is_empty() { format!("value_{v}") } else { name.into() };
        let mut free = name.clone();
        let mut i = 0;
        while self.used.contains(&free) {
            i += 1;
            free = format!("{name}_{i}");
        }
        self.used.insert(free.clone());
        free
    }

    /// `names` holds the names already decided: those of the outermost graph that the user sees, and
    /// in a subgraph the ones of the values it takes from outside.
    fn graph(&mut self, g: &Graph, mut names: Vec<String>, name: &str) -> Result<Message> {
        let mut out = Message::default();
        let stored = g.stored();
        let read: HashSet<usize> = g.nodes.iter().flat_map(|n| n.inputs.iter().flatten()).chain(&g.outputs).copied().collect();
        for v in 0..g.values.len() {
            if names[v].is_empty() && (read.contains(&v) || g.inputs.contains(&v) || !g.values[v].name.is_empty()) {
                names[v] = self.unique(&g.values[v].name, v);
            }
        }
        for n in &g.nodes {
            let node = self.node(n, &names)?;
            out.message(1, node);
        }
        // Outputs must come from a node of this graph, each from its own.
        let made: HashSet<usize> = g.nodes.iter().flat_map(|n| &n.outputs).copied().collect();
        let mut ends: Vec<String> = Vec::new();
        for &o in &g.outputs {
            let mut end = names[o].clone();
            if !made.contains(&o) || ends.contains(&end) {
                end = self.unique(&format!("{end}_out"), o);
                let mut same = Message::default();
                same.string(1, &names[o]);
                same.string(2, &end);
                same.string(4, "Identity");
                out.message(1, same);
            }
            ends.push(end);
        }
        out.string(2, name);
        for v in stored {
            let c = g.constant(v).expect("a stored value");
            let t = self.tensor(&names[v], c, true)?;
            out.message(5, t);
        }
        for (i, &v) in g.inputs.iter().enumerate() {
            let dims = g.input_dims.get(i).cloned().or_else(|| sizes(g, v)).filter(|_| !g.unshaped.contains(&v));
            out.message(11, self.info(&names[v], Some(g.values[v].dtype).filter(|_| !g.sequences.contains(&v)), dims.as_deref())?);
        }
        for (i, (&v, end)) in g.outputs.iter().zip(&ends).enumerate() {
            let (dtype, dims) = match g.declared.get(i) {
                Some(d) => (d.dtype, Some(d.dims.clone())),
                None => (Some(g.values[v].dtype), sizes(g, v)),
            };
            out.message(12, self.info(end, dtype, dims.filter(|_| !g.unshaped.contains(&v)).as_deref())?);
        }
        Ok(out)
    }

    /// A `ValueInfoProto`. Without a type it is one of a subgraph, where it follows from the rest.
    fn info(&mut self, name: &str, dtype: Option<DType>, dims: Option<&[Option<usize>]>) -> Result<Message> {
        let mut info = Message::default();
        info.string(1, name);
        let Some(dtype) = dtype else { return Ok(info) };
        self.format = self.format.max(format_of(dtype));
        let mut tensor = Message::default();
        tensor.int(1, code_of(dtype)?);
        if let Some(dims) = dims {
            let mut shape = Message::default();
            for d in dims {
                let mut dim = Message::default();
                if let Some(n) = d {
                    dim.int(1, *n as i64);
                }
                shape.message(1, dim);
            }
            tensor.message(2, shape);
        }
        let mut of = Message::default();
        of.message(1, tensor);
        info.message(2, of);
        Ok(info)
    }

    fn node(&mut self, n: &Node, names: &[String]) -> Result<Message> {
        let mut out = Message::default();
        // What subgraphs take from outside are inputs only here: in the file they go by name.
        let taken: HashSet<usize> = n.bodies().flat_map(|b| &b.captures).map(|c| c.0).collect();
        let own = n.inputs.iter().enumerate().filter(|(i, _)| !taken.contains(i));
        for (_, v) in own {
            out.string(1, v.map_or("", |v| &names[v]));
        }
        for &v in &n.outputs {
            out.string(2, &names[v]);
        }
        out.string(3, &n.name);
        let was = n.custom().map_or(n, |c| &c.node);
        let (domain, op) = was.op.rsplit_once('.').unwrap_or(("", &was.op));
        out.string(4, op);
        for (name, a) in &n.attrs {
            if let Some(a) = self.attribute(name, a, n, names)? {
                out.message(5, a);
            }
        }
        if !domain.is_empty() {
            out.string(7, domain);
            if !self.domains.iter().any(|d| d == domain) {
                self.domains.push(domain.into());
            }
        }
        Ok(out)
    }

    fn attribute(&mut self, name: &str, a: &Attr, n: &Node, names: &[String]) -> Result<Option<Message>> {
        let mut out = Message::default();
        out.string(1, name);
        let kind = match a {
            Attr::Float(v) => {
                out.float(2, *v);
                1
            }
            Attr::Int(v) => {
                out.int(3, *v);
                2
            }
            Attr::Str(v) => {
                out.string(4, v);
                3
            }
            Attr::Tensor(c) => {
                let t = self.tensor("", c, false)?;
                out.message(5, t);
                4
            }
            Attr::Graph(body) => {
                let mut inner = vec![String::new(); body.graph.values.len()];
                for &(outer, v) in &body.captures {
                    let outer = n.inputs[outer].ok_or_else(|| err(format!("{}: a value left out", n.name)))?;
                    inner[v] = names[outer].clone();
                }
                let g = self.graph(&body.graph, inner, name)?;
                out.message(6, g);
                5
            }
            Attr::Floats(v) => {
                out.floats(7, v);
                6
            }
            Attr::Ints(v) => {
                out.ints(8, v.iter().copied());
                7
            }
            Attr::Strs(v) => {
                v.iter().for_each(|s| out.string(9, s));
                8
            }
            Attr::Custom(_) => return Ok(None),
        };
        out.int(20, kind);
        Ok(Some(out))
    }

    fn tensor(&mut self, name: &str, c: &Const, may_go_apart: bool) -> Result<Message> {
        let mut out = Message::default();
        out.ints(1, c.shape.iter().map(|&n| n as i64));
        out.int(2, code_of(c.dtype)?);
        self.format = self.format.max(format_of(c.dtype));
        if !name.is_empty() {
            out.string(8, name);
        }
        let bytes = match (&c.data, c.dtype) {
            (Data::F32(v), DType::F32) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            _ => c.to_tensor().to_bytes(),
        };
        let Some(w) = self.weights.as_mut().filter(|_| may_go_apart && bytes.len() >= SMALL) else {
            out.bytes(9, &bytes);
            return Ok(out);
        };
        let start = w.at.next_multiple_of(PAGE);
        w.file.write_all(&vec![0; start - w.at])?;
        w.file.write_all(&bytes)?;
        w.at = start + bytes.len();
        for (key, value) in [("location", w.name.clone()), ("offset", start.to_string()), ("length", bytes.len().to_string())] {
            let mut entry = Message::default();
            entry.string(1, key);
            entry.string(2, &value);
            out.message(13, entry);
        }
        out.int(14, 1);
        Ok(out)
    }
}
