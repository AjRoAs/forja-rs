//! ONNX files (`ModelProto`) to [`Graph`]. Field numbers follow `onnx.proto` of onnx 1.24.

use super::proto::fields;
use super::*;
use half::{bf16, f16};
use std::collections::HashMap;
use std::path::Path;

/// `TensorProto.DataType`.
mod ty {
    pub const FLOAT: i64 = 1;
    pub const UINT8: i64 = 2;
    pub const INT8: i64 = 3;
    pub const UINT16: i64 = 4;
    pub const INT16: i64 = 5;
    pub const INT32: i64 = 6;
    pub const INT64: i64 = 7;
    pub const BOOL: i64 = 9;
    pub const FLOAT16: i64 = 10;
    pub const DOUBLE: i64 = 11;
    pub const UINT32: i64 = 12;
    pub const UINT64: i64 = 13;
    pub const BFLOAT16: i64 = 16;
}

pub(crate) fn kind_of(data_type: i64) -> Result<Kind> {
    use ty::*;
    Ok(match data_type {
        FLOAT | FLOAT16 | DOUBLE | BFLOAT16 => Kind::Float,
        UINT8 | INT8 | UINT16 | INT16 | INT32 | INT64 | UINT32 | UINT64 => Kind::Int,
        BOOL => Kind::Bool,
        t => {
            return Err(Error::Format(format!(
                "ONNX data type {t} is not supported"
            )));
        }
    })
}

fn err(what: String) -> Error {
    Error::Format(what)
}

/// A `TensorProto`, with its data. `dir` is where external data files are.
pub(crate) fn tensor(msg: &[u8], dir: Option<&Path>) -> Result<(String, Const)> {
    let (mut name, mut dims, mut data_type) = (String::new(), Vec::new(), ty::FLOAT);
    let (mut raw, mut floats, mut ints) = (None, Vec::new(), Vec::new());
    let mut external = HashMap::new();
    fields(msg, |n, f| {
        match n {
            1 => f.ints(&mut dims)?,
            2 => data_type = f.int(),
            4 => f.floats(&mut floats),
            5 | 7 | 11 => f.ints(&mut ints)?,
            8 => name = f.string(),
            9 => raw = Some(f.bytes().to_vec()),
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
        let bytes = std::fs::read(dir.join(file))?;
        let offset = external
            .get("offset")
            .map_or(Ok(0), |s| s.parse())
            .unwrap_or(0);
        let length = external
            .get("length")
            .and_then(|s| s.parse().ok())
            .unwrap_or(bytes.len().saturating_sub(offset));
        let part = bytes
            .get(offset..offset + length)
            .ok_or_else(|| err(format!("{name}: external data out of range")))?;
        raw = Some(part.to_vec());
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
    let len: usize = shape.iter().product();
    let kind = kind_of(data_type)?;
    let data = match raw {
        Some(raw) => {
            let le = |n: usize| raw.chunks_exact(n);
            use ty::*;
            match data_type {
                FLOAT => Data::F32(
                    le(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                ),
                DOUBLE => Data::F32(
                    le(8)
                        .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                        .collect(),
                ),
                FLOAT16 => Data::F32(
                    le(2)
                        .map(|b| f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                        .collect(),
                ),
                BFLOAT16 => Data::F32(
                    le(2)
                        .map(|b| bf16::from_le_bytes(b.try_into().unwrap()).to_f32())
                        .collect(),
                ),
                UINT8 | BOOL => Data::I64(raw.iter().map(|&b| b as i64).collect()),
                INT8 => Data::I64(raw.iter().map(|&b| b as i8 as i64).collect()),
                UINT16 => Data::I64(
                    le(2)
                        .map(|b| u16::from_le_bytes(b.try_into().unwrap()) as i64)
                        .collect(),
                ),
                INT16 => Data::I64(
                    le(2)
                        .map(|b| i16::from_le_bytes(b.try_into().unwrap()) as i64)
                        .collect(),
                ),
                INT32 => Data::I64(
                    le(4)
                        .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64)
                        .collect(),
                ),
                UINT32 => Data::I64(
                    le(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as i64)
                        .collect(),
                ),
                INT64 | UINT64 => Data::I64(
                    le(8)
                        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                ),
                t => return Err(err(format!("{name}: data type {t} is not supported"))),
            }
        }
        None => match data_type {
            ty::FLOAT | ty::DOUBLE => Data::F32(floats),
            // int32_data also carries 16-bit floats as their bits.
            ty::FLOAT16 => Data::F32(
                ints.iter()
                    .map(|&b| f16::from_bits(b as u16).to_f32())
                    .collect(),
            ),
            ty::BFLOAT16 => Data::F32(
                ints.iter()
                    .map(|&b| bf16::from_bits(b as u16).to_f32())
                    .collect(),
            ),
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
    Ok((name, Const { kind, shape, data }))
}

fn attribute(msg: &[u8], dir: Option<&Path>) -> Result<(String, Option<Attr>)> {
    let (mut name, mut kind) = (String::new(), 0);
    let (mut f1, mut i1, mut s1, mut t1) = (None, None, None, None);
    let (mut floats, mut ints) = (Vec::new(), Vec::new());
    fields(msg, |n, f| {
        match n {
            1 => name = f.string(),
            20 => kind = f.int(),
            2 => f1 = Some(f.float()),
            3 => i1 = Some(f.int()),
            4 => s1 = Some(f.string()),
            5 => t1 = Some(tensor(f.bytes(), dir)?.1),
            7 => f.floats(&mut floats),
            8 => f.ints(&mut ints)?,
            _ => {}
        }
        Ok(())
    })?;
    let a = match kind {
        1 => f1.map(Attr::Float),
        2 => i1.map(Attr::Int),
        3 => s1.map(Attr::Str),
        4 => t1.map(Attr::Tensor),
        6 => Some(Attr::Floats(floats)),
        7 => Some(Attr::Ints(ints)),
        // Graphs, strings lists and the rest: operators that need them are not supported.
        _ => None,
    };
    Ok((name, a))
}

/// A `ValueInfoProto`: name, element type and sizes (`None` for a named size).
fn value_info(msg: &[u8]) -> Result<(String, Kind, Vec<Option<usize>>)> {
    let (mut name, mut elem, mut dims) = (String::new(), ty::FLOAT, Vec::new());
    fields(msg, |n, f| {
        match n {
            1 => name = f.string(),
            2 => fields(f.bytes(), |n, f| {
                if n == 1 {
                    // TypeProto.tensor_type
                    fields(f.bytes(), |n, f| {
                        match n {
                            1 => elem = f.int(),
                            2 => fields(f.bytes(), |n, f| {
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
                            })?,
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
    Ok((name, kind_of(elem).unwrap_or(Kind::Float), dims))
}

pub fn parse(bytes: &[u8], dir: Option<&Path>) -> Result<Graph> {
    let (mut graph_msg, mut opset) = (None, 1);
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
                    opset = version;
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    let graph_msg = graph_msg.ok_or_else(|| err("not an ONNX model: no graph".into()))?;
    let mut g = Graph {
        nodes: Vec::new(),
        values: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        input_dims: Vec::new(),
        opset,
    };
    let mut ids: HashMap<String, usize> = HashMap::new();
    let (mut node_msgs, mut input_msgs, mut output_msgs) = (Vec::new(), Vec::new(), Vec::new());
    fields(graph_msg, |n, f| {
        match n {
            1 => node_msgs.push(f.bytes()),
            5 => {
                let (name, c) = tensor(f.bytes(), dir)?;
                let v = g.add_const(name.clone(), c);
                ids.insert(name, v);
            }
            11 => input_msgs.push(f.bytes()),
            12 => output_msgs.push(f.bytes()),
            15 => return Err(err("sparse weights are not supported".into())),
            _ => {}
        }
        Ok(())
    })?;
    for m in input_msgs {
        let (name, kind, dims) = value_info(m)?;
        // Old exporters also list the weights as inputs.
        if ids.contains_key(&name) {
            continue;
        }
        let v = g.add_value(name.clone(), kind, None);
        ids.insert(name, v);
        g.inputs.push(v);
        g.input_dims.push(dims);
    }
    for (i, m) in node_msgs.into_iter().enumerate() {
        let (mut op, mut name, mut domain) = (String::new(), String::new(), String::new());
        let (mut ins, mut outs, mut attrs) = (Vec::new(), Vec::new(), BTreeMap::new());
        fields(m, |n, f| {
            match n {
                1 => ins.push(f.string()),
                2 => outs.push(f.string()),
                3 => name = f.string(),
                4 => op = f.string(),
                5 => {
                    if let (k, Some(a)) = attribute(f.bytes(), dir)? {
                        attrs.insert(k, a);
                    }
                }
                7 => domain = f.string(),
                _ => {}
            }
            Ok(())
        })?;
        if !(domain.is_empty() || domain == "ai.onnx") {
            return Err(err(format!("operator {domain}.{op} is not supported")));
        }
        let inputs = ins
            .iter()
            .map(|s| match s.as_str() {
                "" => Ok(None),
                s => ids
                    .get(s)
                    .copied()
                    .map(Some)
                    .ok_or_else(|| err(format!("{op} {name}: unknown input {s:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = outs
            .into_iter()
            .map(|s| {
                let v = g.add_value(s.clone(), Kind::Float, None);
                if !s.is_empty() {
                    ids.insert(s, v);
                }
                v
            })
            .collect();
        if name.is_empty() {
            name = format!("{op}_{i}");
        }
        g.nodes.push(Node {
            op,
            name,
            inputs,
            outputs,
            attrs,
        });
    }
    for m in output_msgs {
        let (name, _, _) = value_info(m)?;
        let v = *ids
            .get(&name)
            .ok_or_else(|| err(format!("unknown graph output {name:?}")))?;
        g.outputs.push(v);
    }
    Ok(g)
}
