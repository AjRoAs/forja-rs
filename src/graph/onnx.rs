//! ONNX files (`ModelProto`) to [`Graph`]. Field numbers follow `onnx.proto` of onnx 1.24.
//!
//! Subgraphs become [`Body`]s that take the outer values they read as inputs of their node, and
//! calls to functions defined in the file are replaced by the nodes of the function.

use super::proto::fields;
use super::*;
use half::{bf16, f16};
use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// `TensorProto.DataType` as forja stores it.
pub(crate) fn dtype_of(data_type: i64) -> Result<DType> {
    Ok(match data_type {
        1 => DType::F32,
        2 => DType::U8,
        3 => DType::I8,
        4 => DType::U16,
        5 => DType::I16,
        6 => DType::I32,
        7 => DType::I64,
        8 => return Err(err("strings are not supported".into())),
        9 => DType::Bool,
        10 => DType::F16,
        11 => DType::F64,
        12 => DType::U32,
        13 => DType::U64,
        16 => DType::BF16,
        17 => DType::F8E4M3FN,
        18 => DType::F8E4M3FNUZ,
        19 => DType::F8E5M2,
        20 => DType::F8E5M2FNUZ,
        21 => DType::U4,
        22 => DType::I4,
        23 => DType::F4E2M1,
        25 => DType::U2,
        26 => DType::I2,
        t => return Err(err(format!("ONNX data type {t} is not supported"))),
    })
}

fn err(what: String) -> Error {
    Error::Format(what)
}

/// The elements of a tensor from its stored bytes.
pub(crate) fn decode(dtype: DType, raw: &[u8], shape: &[usize]) -> Data {
    macro_rules! each {
        ($t:ty) => {
            raw.as_chunks::<{ size_of::<$t>() }>()
                .0
                .iter()
                .map(|&b| <$t>::from_le_bytes(b))
        };
    }
    match dtype {
        DType::F32 => Data::F32(each!(f32).collect()),
        DType::F64 => Data::F32(each!(f64).map(|x| x as f32).collect()),
        DType::F16 => Data::F32(each!(f16).map(f16::to_f32).collect()),
        DType::BF16 => Data::F32(each!(bf16).map(bf16::to_f32).collect()),
        DType::U8 | DType::Bool => Data::I64(raw.iter().map(|&b| b.into()).collect()),
        DType::I8 => Data::I64(raw.iter().map(|&b| (b as i8).into()).collect()),
        DType::U16 => Data::I64(each!(u16).map(i64::from).collect()),
        DType::I16 => Data::I64(each!(i16).map(i64::from).collect()),
        DType::I32 => Data::I64(each!(i32).map(i64::from).collect()),
        DType::U32 => Data::I64(each!(u32).map(i64::from).collect()),
        DType::I64 | DType::U64 => Data::I64(each!(i64).collect()),
        small => {
            let t = Tensor::from_bytes(raw, shape, small, &Device::cpu());
            if small.is_small_float() {
                Data::F32(t.to_vec())
            } else {
                Data::I64(t.to_vec_i32().into_iter().map(i64::from).collect())
            }
        }
    }
}

/// A `TensorProto`, with its data. `dir` is where external data files are.
pub(crate) fn tensor(msg: &[u8], dir: Option<&Path>) -> Result<(String, Const)> {
    let (mut name, mut dims, mut data_type) = (String::new(), Vec::new(), 1);
    let (mut raw, mut floats, mut ints) = (None, Vec::new(), Vec::new());
    let mut external = HashMap::new();
    fields(msg, |n, f| {
        match n {
            1 => f.ints(&mut dims)?,
            2 => data_type = f.int(),
            4 => f.floats(&mut floats),
            5 | 7 | 11 => f.ints(&mut ints)?,
            8 => name = f.string(),
            9 => raw = Some(Cow::Borrowed(f.bytes())),
            10 => f.doubles(&mut floats),
            13 => {
                let (mut k, mut v) = (String::new(), String::new());
                fields(f.bytes(), |n, f| {
                    match n {
                        1 => k = f.string(),
                        2 => v = f.string(),
                        _ => {}
                    }
                    Ok(())
                })?;
                external.insert(k, v);
            }
            _ => {}
        }
        Ok(())
    })?;
    if let Some(file) = external.get("location") {
        let dir = dir.ok_or_else(|| err(format!("{name}: weights in another file")))?;
        let number = |key: &str| external.get(key).and_then(|s| s.parse::<u64>().ok());
        let mut file = std::fs::File::open(dir.join(file))?;
        file.seek(SeekFrom::Start(number("offset").unwrap_or(0)))?;
        let length = number("length").unwrap_or(u64::MAX);
        let mut part = Vec::new();
        file.take(length).read_to_end(&mut part)?;
        raw = Some(Cow::Owned(part));
    }
    let dtype = dtype_of(data_type).map_err(|e| err(format!("{name}: {e}")))?;
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
    let len: usize = shape.iter().product();
    let stored = |bytes: usize| {
        if bytes == dtype.bytes(len) {
            return Ok(());
        }
        Err(err(format!(
            "{name}: {bytes} bytes for shape {shape:?} of {dtype:?}"
        )))
    };
    let data = match raw {
        Some(raw) => {
            stored(raw.len())?;
            decode(dtype, &raw, &shape)
        }
        None => match dtype {
            DType::F32 | DType::F64 => Data::F32(floats),
            // int32_data also carries the bits of 16-bit floats, and the bytes of smaller types.
            DType::F16 => Data::F32(
                ints.iter()
                    .map(|&b| f16::from_bits(b as u16).to_f32())
                    .collect(),
            ),
            DType::BF16 => Data::F32(
                ints.iter()
                    .map(|&b| bf16::from_bits(b as u16).to_f32())
                    .collect(),
            ),
            d if d.is_small_float() || d.bits() < Some(8) => {
                let bytes: Vec<u8> = ints.iter().map(|&b| b as u8).collect();
                stored(bytes.len())?;
                decode(d, &bytes, &shape)
            }
            _ => Data::I64(ints),
        },
    };
    let got = match &data {
        Data::F32(v) => v.len(),
        Data::I64(v) => v.len(),
    };
    if got != len {
        return Err(err(format!("{name}: {got} values for shape {shape:?}")));
    }
    Ok((name, Const { dtype, shape, data }))
}

/// A `ValueInfoProto`.
struct Info {
    name: String,
    declared: Declared,
    is_tensor: bool,
    has_shape: bool,
}

fn value_info(msg: &[u8]) -> Result<Info> {
    let (mut name, mut elem, mut dims) = (String::new(), None, Vec::new());
    let mut has_shape = false;
    fields(msg, |n, f| {
        match n {
            1 => name = f.string(),
            2 => fields(f.bytes(), |n, f| {
                if n == 1 {
                    // TypeProto.tensor_type
                    fields(f.bytes(), |n, f| {
                        match n {
                            1 => elem = Some(f.int()),
                            2 => {
                                has_shape = true;
                                fields(f.bytes(), |n, f| {
                                    if n == 1 {
                                        let mut d = None;
                                        fields(f.bytes(), |n, f| {
                                            if n == 1 {
                                                d = Some(f.int() as usize);
                                            }
                                            Ok(())
                                        })?;
                                        dims.push(d);
                                    }
                                    Ok(())
                                })?
                            }
                            _ => {}
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            })?,
            _ => {}
        }
        Ok(())
    })?;
    let dtype = elem.and_then(|t| dtype_of(t).ok());
    Ok(Info {
        name,
        declared: Declared { dtype, dims },
        is_tensor: dtype.is_some(),
        has_shape,
    })
}

/// A function of the model: `FunctionProto`.
#[derive(Default)]
struct Function<'a> {
    inputs: Vec<String>,
    outputs: Vec<String>,
    nodes: Vec<&'a [u8]>,
    /// Attributes with their defaults.
    defaults: Vec<&'a [u8]>,
}

struct Model<'a> {
    dir: Option<&'a Path>,
    opset: i64,
    domains: BTreeMap<String, i64>,
    functions: HashMap<String, Function<'a>>,
}

type Attrs = BTreeMap<String, Attr>;

/// A value that a subgraph takes from outside.
struct Free {
    inner: usize,
    name: String,
    /// The value itself, if it is a constant of the subgraph.
    data: Option<Arc<Const>>,
}

/// The names visible at some point of the file.
#[derive(Default)]
struct Names {
    /// `None` for an input that a call to a function leaves out.
    ids: HashMap<String, Option<usize>>,
    /// Whether unknown names belong to a graph around this one.
    open: bool,
}

struct Builder<'m, 'a> {
    model: &'m Model<'a>,
    g: Graph,
    free: Vec<Free>,
}

pub(crate) fn parse(bytes: &[u8], dir: Option<&Path>) -> Result<Graph> {
    let mut graph_msg = None;
    let mut model = Model {
        dir,
        opset: 1,
        domains: BTreeMap::new(),
        functions: HashMap::new(),
    };
    fields(bytes, |n, f| {
        match n {
            7 => graph_msg = Some(f.bytes()),
            8 => {
                let (mut domain, mut version) = (String::new(), 0);
                fields(f.bytes(), |n, f| {
                    match n {
                        1 => domain = f.string(),
                        2 => version = f.int(),
                        _ => {}
                    }
                    Ok(())
                })?;
                if domain.is_empty() || domain == "ai.onnx" {
                    model.opset = version;
                } else {
                    model.domains.insert(domain, version);
                }
            }
            25 => {
                let (mut name, mut domain) = (String::new(), String::new());
                let mut func = Function::default();
                fields(f.bytes(), |n, f| {
                    match n {
                        1 => name = f.string(),
                        4 => func.inputs.push(f.string()),
                        5 => func.outputs.push(f.string()),
                        7 => func.nodes.push(f.bytes()),
                        10 => domain = f.string(),
                        11 => func.defaults.push(f.bytes()),
                        _ => {}
                    }
                    Ok(())
                })?;
                model.functions.insert(full_name(&domain, name), func);
            }
            _ => {}
        }
        Ok(())
    })?;
    let graph_msg = graph_msg.ok_or_else(|| err("not an ONNX model: no graph".into()))?;
    let mut g = model.graph(graph_msg, false, &Attrs::new())?.0;
    g.domains = model.domains;
    Ok(g)
}

/// The operator name as [`Node::op`] holds it.
fn full_name(domain: &str, op: String) -> String {
    if domain.is_empty() || domain == "ai.onnx" {
        op
    } else {
        format!("{domain}.{op}")
    }
}

impl<'a> Model<'a> {
    /// A `GraphProto`, and what it takes from outside if it is `nested`. `given` holds the
    /// attributes of the function call it is in.
    fn graph(&self, msg: &'a [u8], nested: bool, given: &Attrs) -> Result<(Graph, Vec<Free>)> {
        let mut b = Builder {
            model: self,
            g: Graph {
                opset: self.opset,
                ..Default::default()
            },
            free: Vec::new(),
        };
        let mut names = Names {
            open: nested,
            ..Default::default()
        };
        let (mut nodes, mut inputs, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        fields(msg, |n, f| {
            match n {
                1 => nodes.push(f.bytes()),
                5 => {
                    let (name, c) = tensor(f.bytes(), self.dir)?;
                    let v = b.g.add_const(name.clone(), c);
                    names.ids.insert(name, Some(v));
                }
                11 => inputs.push(f.bytes()),
                12 => outputs.push(f.bytes()),
                15 => return Err(err("sparse weights are not supported".into())),
                _ => {}
            }
            Ok(())
        })?;
        for m in inputs {
            let Info {
                name,
                declared: d,
                is_tensor,
                has_shape,
            } = value_info(m)?;
            // Old exporters also list the weights as inputs.
            if names.ids.contains_key(&name) {
                continue;
            }
            let dtype = d.dtype.unwrap_or(DType::F32);
            let v = b.g.add_value(name.clone(), dtype, None);
            names.ids.insert(name, Some(v));
            b.g.inputs.push(v);
            if !is_tensor {
                b.g.sequences.push(v);
            }
            if !has_shape {
                b.g.unshaped.push(v);
            }
            b.g.input_dims.push(d.dims);
        }
        for m in nodes {
            b.node(m, &mut names, given)?;
        }
        for m in outputs {
            let Info {
                name,
                declared: d,
                has_shape,
                ..
            } = value_info(m)?;
            let v = b.present(&name, &names)?;
            if !has_shape {
                b.g.unshaped.push(v);
            }
            b.g.outputs.push(v);
            b.g.declared.push(d);
        }
        if nested {
            for (inner, v) in b.g.values.iter_mut().enumerate() {
                if let Some(data) = v.data.take() {
                    b.free.push(Free {
                        inner,
                        name: v.name.clone(),
                        data: Some(data),
                    });
                }
            }
        }
        Ok((b.g, b.free))
    }
}

impl<'a> Builder<'_, 'a> {
    fn present(&mut self, name: &str, names: &Names) -> Result<usize> {
        let v = self.resolve(name, names)?;
        v.ok_or_else(|| err(format!("{name:?} was left out")))
    }

    fn resolve(&mut self, name: &str, names: &Names) -> Result<Option<usize>> {
        if let Some(&v) = names.ids.get(name) {
            return Ok(v);
        }
        if !names.open {
            return Err(err(format!("unknown value {name:?}")));
        }
        if let Some(f) = self.free.iter().find(|f| f.name == name) {
            return Ok(Some(f.inner));
        }
        let inner = self.g.add_value(name.into(), DType::F32, None);
        self.free.push(Free {
            inner,
            name: name.into(),
            data: None,
        });
        Ok(Some(inner))
    }

    /// Adds a `NodeProto`. `given` holds the attributes of the function call it is in.
    fn node(&mut self, msg: &'a [u8], names: &mut Names, given: &Attrs) -> Result<()> {
        let (mut op, mut name, mut domain) = (String::new(), String::new(), String::new());
        let (mut ins, mut outs, mut attr_msgs) = (Vec::new(), Vec::new(), Vec::new());
        fields(msg, |n, f| {
            match n {
                1 => ins.push(f.string()),
                2 => outs.push(f.string()),
                3 => name = f.string(),
                4 => op = f.string(),
                5 => attr_msgs.push(f.bytes()),
                7 => domain = f.string(),
                _ => {}
            }
            Ok(())
        })?;
        let op = full_name(&domain, op);
        let mut inputs = Vec::with_capacity(ins.len());
        for s in &ins {
            inputs.push(if s.is_empty() {
                None
            } else {
                let v = self.resolve(s, names);
                v.map_err(|e| err(format!("{op} {name}: {e}")))?
            });
        }
        let mut attrs = Attrs::new();
        for m in attr_msgs {
            self.attribute(m, names, given, &mut inputs, &mut attrs)?;
        }

        let model = self.model;
        if let Some(func) = model.functions.get(&op) {
            let mut local = Names::default();
            for (i, formal) in func.inputs.iter().enumerate() {
                let v = inputs.get(i).copied().flatten();
                local.ids.insert(formal.clone(), v);
            }
            for &m in &func.defaults {
                let mut default = Attrs::new();
                self.attribute(m, &local, &Attrs::new(), &mut inputs, &mut default)?;
                for (k, a) in default {
                    attrs.entry(k).or_insert(a);
                }
            }
            for &m in &func.nodes {
                self.node(m, &mut local, &attrs)?;
            }
            for (formal, out) in func.outputs.iter().zip(outs) {
                let v = self.resolve(formal, &local)?;
                names.ids.insert(out, v);
            }
            return Ok(());
        }

        if op == "Constant"
            && let Some(c) = constant(&attrs)
        {
            let out = outs.first().cloned().unwrap_or_default();
            let v = self.g.add_shared(out.clone(), c);
            names.ids.insert(out, Some(v));
            return Ok(());
        }
        let outputs = outs
            .into_iter()
            .map(|s| {
                let v = self.g.add_value(s.clone(), DType::F32, None);
                if !s.is_empty() {
                    names.ids.insert(s, Some(v));
                }
                v
            })
            .collect();
        if name.is_empty() {
            name = format!("{op}_{}", self.g.nodes.len());
        }
        self.g.nodes.push(Node {
            op,
            name,
            inputs,
            outputs,
            attrs,
        });
        Ok(())
    }

    /// Reads an `AttributeProto` into `attrs`. What a subgraph takes from outside is added to
    /// `inputs`, those of its node.
    fn attribute(
        &mut self,
        msg: &'a [u8],
        names: &Names,
        given: &Attrs,
        inputs: &mut Vec<Option<usize>>,
        attrs: &mut Attrs,
    ) -> Result<()> {
        let (mut name, mut kind, mut from) = (String::new(), 0, String::new());
        let (mut f1, mut i1, mut s1, mut t1, mut g1) = (0.0, 0, String::new(), None, None);
        let (mut floats, mut ints, mut strings) = (Vec::new(), Vec::new(), Vec::new());
        fields(msg, |n, f| {
            match n {
                1 => name = f.string(),
                20 => kind = f.int(),
                21 => from = f.string(),
                2 => f1 = f.float(),
                3 => i1 = f.int(),
                4 => s1 = f.string(),
                5 => t1 = Some(f.bytes()),
                6 => g1 = Some(f.bytes()),
                7 => f.floats(&mut floats),
                8 => f.ints(&mut ints)?,
                9 => strings.push(f.string()),
                _ => {}
            }
            Ok(())
        })?;
        if !from.is_empty() {
            // Inside a function: an attribute of the call, absent if the call leaves it out.
            if let Some(a) = given.get(&from) {
                attrs.insert(name, a.clone());
            }
            return Ok(());
        }
        let a = match (kind, t1, g1) {
            (1, ..) => Attr::Float(f1),
            (2, ..) => Attr::Int(i1),
            (3, ..) => Attr::Str(s1),
            (4, Some(t), _) => Attr::Tensor(Arc::new(tensor(t, self.model.dir)?.1)),
            (5, _, Some(g)) => {
                let (graph, free) = self.model.graph(g, true, given)?;
                let mut captures = Vec::with_capacity(free.len());
                for f in free {
                    let v = match f.data {
                        Some(c) => self.g.add_shared(f.name, c),
                        None => self.present(&f.name, names)?,
                    };
                    captures.push((inputs.len(), f.inner));
                    inputs.push(Some(v));
                }
                Attr::Graph(Arc::new(Body { graph, captures }))
            }
            (6, ..) => Attr::Floats(floats),
            (7, ..) => Attr::Ints(ints),
            (8, ..) => Attr::Strs(strings),
            // Types and sparse tensors: only operators that forja lacks need them.
            _ => return Ok(()),
        };
        attrs.insert(name, a);
        Ok(())
    }
}

/// The value of a `Constant` node, unless it is a string or sparse.
fn constant(attrs: &Attrs) -> Option<Arc<Const>> {
    let (name, a) = attrs.iter().next()?;
    Some(match (name.as_str(), a) {
        ("value", Attr::Tensor(c)) => c.clone(),
        ("value_float", Attr::Float(v)) => Arc::new(Const::float(vec![], vec![*v])),
        ("value_floats", Attr::Floats(v)) => Arc::new(Const::float(vec![v.len()], v.clone())),
        ("value_int", Attr::Int(v)) => Arc::new(Const::int(vec![], vec![*v])),
        ("value_ints", Attr::Ints(v)) => Arc::new(Const::int(vec![v.len()], v.clone())),
        _ => return None,
    })
}
