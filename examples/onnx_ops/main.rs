//! Runs the ONNX operator tests and reports how many pass: the coverage of forja.
//!
//! ```text
//! python scripts/onnx_node_tests.py DIR
//! cargo run --release --example onnx_ops -- DIR [--device ID] [--only TEXT] [--report FILE]
//!     [--passing FILE] [--check FILE]
//! ```
//!
//! Every test is a small ONNX graph with its inputs and expected outputs. `ops.rs` maps each ONNX
//! operator to forja's public API, the way a product would. A test passes when every output has
//! the shape and the kind of type expected (float, integer or bool) and its values are within the
//! test's tolerances. forja has no 64-bit types: `double` runs as `F32` and the integer types as
//! `I32`, so a test whose values do not fit fails. `--check` exits with an error when a test listed
//! in FILE does not pass; `--passing` writes that list.

mod more;
mod ops;

use forja::{DType, Device, Tensor};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

/// A value of the graph: a tensor and, for integers read from a file, their exact values, which
/// operators that take shapes and indices read on the host.
#[derive(Clone)]
pub struct V {
    pub t: Tensor,
    pub ints: Option<Vec<i64>>,
}

impl V {
    pub fn new(t: Tensor) -> V {
        V { t, ints: None }
    }
    pub fn ints(&self) -> Vec<i64> {
        match &self.ints {
            Some(v) => v.clone(),
            None => self.t.to_vec_i32().into_iter().map(i64::from).collect(),
        }
    }
}

/// What an output has to be.
struct Want {
    dtype: Kind,
    shape: Vec<usize>,
    values: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Float(DType),
    Int,
    Bool,
}

fn kind_of(t: &Tensor) -> Kind {
    match t.dtype() {
        DType::Bool => Kind::Bool,
        DType::I32 | DType::U8 => Kind::Int,
        d => Kind::Float(d),
    }
}

/// A tensor of the file as a value and as the expected result.
fn read(view: &safetensors::tensor::TensorView, bf16: bool, dev: &Device) -> Result<(V, Want), String> {
    let (raw, shape) = (view.data(), view.shape().to_vec());
    let le = |n: usize| raw.chunks_exact(n);
    let ints = |v: Vec<i64>| -> (V, Want) {
        let t = v.iter().map(|&x| x.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
        let values = v.iter().map(|&x| x as f64).collect();
        let t = V {
            t: Tensor::from_i32(t, &shape, dev),
            ints: Some(v),
        };
        (t, Want { dtype: Kind::Int, shape: shape.clone(), values })
    };
    let floats = |t: Tensor, values: Vec<f64>| {
        let dtype = Kind::Float(t.dtype());
        (V::new(t), Want { dtype, shape: shape.clone(), values })
    };
    Ok(match view.dtype() {
        Dtype::U16 if bf16 => {
            let t = Tensor::from_bytes(raw, &shape, DType::BF16, dev);
            let values = t.to_vec().into_iter().map(f64::from).collect();
            floats(t, values)
        }
        Dtype::F32 => {
            let t = Tensor::from_bytes(raw, &shape, DType::F32, dev);
            let v = le(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64);
            floats(t, v.collect())
        }
        Dtype::F16 => {
            let t = Tensor::from_bytes(raw, &shape, DType::F16, dev);
            let values = t.to_vec().into_iter().map(f64::from).collect();
            floats(t, values)
        }
        Dtype::F64 => {
            let v: Vec<f64> = le(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
            let t = Tensor::from_vec(v.iter().map(|&x| x as f32).collect(), &shape, dev);
            floats(t, v)
        }
        Dtype::BOOL => {
            let t = Tensor::from_bytes(raw, &shape, DType::Bool, dev);
            let values = raw.iter().map(|&b| (b != 0) as u8 as f64).collect();
            let ints = Some(raw.iter().map(|&b| (b != 0) as i64).collect());
            (V { t, ints }, Want { dtype: Kind::Bool, shape, values })
        }
        Dtype::U8 => {
            let t = Tensor::from_bytes(raw, &shape, DType::U8, dev);
            let v: Vec<i64> = raw.iter().map(|&b| b as i64).collect();
            let values = v.iter().map(|&x| x as f64).collect();
            (V { t, ints: Some(v) }, Want { dtype: Kind::Int, shape, values })
        }
        Dtype::I8 => ints(raw.iter().map(|&b| b as i8 as i64).collect()),
        Dtype::I16 => ints(le(2).map(|b| i16::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
        Dtype::U16 => ints(le(2).map(|b| u16::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
        Dtype::I32 => ints(le(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
        Dtype::U32 => ints(le(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
        Dtype::I64 => ints(le(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()),
        Dtype::U64 => ints(le(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
        other => return Err(format!("{other:?} tensor")),
    })
}

/// A node of the graph with its attributes.
pub struct Node<'a> {
    pub op: &'a str,
    pub opset: i64,
    attrs: &'a serde_json::Map<String, Json>,
    tensors: &'a HashMap<String, V>,
    pub outputs: usize,
    pub dev: &'a Device,
}

impl Node<'_> {
    fn attr(&self, name: &str) -> Option<&Json> {
        self.attrs.get(name).map(|a| &a["value"])
    }
    pub fn has(&self, name: &str) -> bool {
        self.attrs.contains_key(name)
    }
    pub fn int(&self, name: &str, default: i64) -> i64 {
        self.attr(name).and_then(Json::as_i64).unwrap_or(default)
    }
    pub fn float(&self, name: &str, default: f32) -> f32 {
        self.attr(name).and_then(Json::as_f64).map_or(default, |v| v as f32)
    }
    pub fn string(&self, name: &str, default: &str) -> String {
        self.attr(name).and_then(Json::as_str).unwrap_or(default).to_string()
    }
    pub fn ints(&self, name: &str) -> Option<Vec<i64>> {
        let list = self.attr(name)?.as_array()?;
        Some(list.iter().filter_map(Json::as_i64).collect())
    }
    pub fn floats(&self, name: &str) -> Option<Vec<f32>> {
        let list = self.attr(name)?.as_array()?;
        Some(list.iter().filter_map(Json::as_f64).map(|v| v as f32).collect())
    }
    pub fn strings(&self, name: &str) -> Option<Vec<String>> {
        let list = self.attr(name)?.as_array()?;
        Some(list.iter().filter_map(Json::as_str).map(String::from).collect())
    }
    pub fn tensor(&self, name: &str) -> Option<V> {
        let key = self.attr(name)?.as_str()?;
        self.tensors.get(key).cloned()
    }
}

/// Runs one test: `Ok` if it passes, otherwise why not.
fn run(bytes: &[u8], dev: &Device) -> Result<(), String> {
    let file = SafeTensors::deserialize(bytes).map_err(|e| e.to_string())?;
    let (_, meta) = SafeTensors::read_metadata(bytes).map_err(|e| e.to_string())?;
    let graph: Json = serde_json::from_str(&meta.metadata().as_ref().unwrap()["graph"]).unwrap();
    if let Some(why) = graph["unsupported"].as_str() {
        return Err(format!("not stored: {why}"));
    }
    let bf16: Vec<&str> = graph["bf16"].as_array().unwrap().iter().filter_map(Json::as_str).collect();
    let opset = graph["opset"]["ai.onnx"].as_i64().unwrap_or(1);
    let mut env: HashMap<String, V> = HashMap::new();
    let mut tensors: HashMap<String, V> = HashMap::new();
    let mut wants: HashMap<String, Want> = HashMap::new();
    for (name, view) in file.tensors() {
        let (v, want) = read(&view, bf16.contains(&name.as_str()), dev)?;
        if let Some(n) = name.strip_prefix("input.").or(name.strip_prefix("init.")) {
            env.insert(n.to_string(), v);
        } else if let Some(n) = name.strip_prefix("output.") {
            wants.insert(n.to_string(), want);
        } else {
            tensors.insert(name, v);
        }
    }
    for node in graph["nodes"].as_array().unwrap() {
        let inputs: Vec<Option<V>> = node["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().filter(|n| !n.is_empty()).map(|n| env[n].clone()))
            .collect();
        let names: Vec<&str> = node["outputs"].as_array().unwrap().iter().filter_map(Json::as_str).collect();
        let n = Node {
            op: node["op"].as_str().unwrap(),
            opset,
            attrs: node["attrs"].as_object().unwrap(),
            tensors: &tensors,
            outputs: names.len(),
            dev,
        };
        if !["", "ai.onnx"].contains(&node["domain"].as_str().unwrap_or("")) {
            return Err(format!("domain {}", node["domain"]));
        }
        let out = ops::run(&n, &inputs)?;
        for (name, v) in names.iter().zip(out) {
            if !name.is_empty() {
                env.insert(name.to_string(), v);
            }
        }
    }
    let (rtol, atol) = (graph["rtol"].as_f64().unwrap(), graph["atol"].as_f64().unwrap());
    for name in graph["outputs"].as_array().unwrap().iter().filter_map(Json::as_str) {
        let want = &wants[name];
        let got = env.get(name).ok_or(format!("no output {name}"))?;
        compare(name, &got.t, want, rtol, atol)?;
    }
    Ok(())
}

fn compare(name: &str, got: &Tensor, want: &Want, rtol: f64, atol: f64) -> Result<(), String> {
    // As in ONNX's own runner, a scalar matches a one-element tensor: some tests store one so.
    let scalar = got.len() == 1 && want.values.len() == 1 && (got.rank() == 0 || want.shape.is_empty());
    if got.shape() != want.shape && !scalar {
        return Err(format!("{name}: shape {:?}, want {:?}", got.shape(), want.shape));
    }
    let kind = kind_of(got);
    let ok = match want.dtype {
        Kind::Float(DType::F32) => matches!(kind, Kind::Float(DType::F32)),
        k => k == kind,
    };
    if !ok {
        return Err(format!("{name}: type {kind:?}, want {:?}", want.dtype));
    }
    let values: Vec<f64> = match kind {
        Kind::Float(_) => got.to_vec().into_iter().map(f64::from).collect(),
        _ => got.to_vec_i32().into_iter().map(f64::from).collect(),
    };
    for (i, (&g, &w)) in values.iter().zip(&want.values).enumerate() {
        let same = (g.is_nan() && w.is_nan()) || g == w || (g - w).abs() <= atol + rtol * w.abs();
        if !same {
            return Err(format!("{name}[{i}]: got {g}, want {w}"));
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().position(|a| a == f).map(|i| args[i + 1].clone());
    let dir = PathBuf::from(args.first().expect("usage: onnx_ops DIR [--device ID] ..."));
    let dev = Device::open(&flag("--device").unwrap_or("cpu".into())).unwrap();
    let only = flag("--only");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .filter(|p| only.as_ref().is_none_or(|o| p.to_string_lossy().contains(o.as_str())))
        .collect();
    files.sort();
    std::panic::set_hook(Box::new(|_| {}));
    // Per operator: (tests, passed), and the reasons of the failures.
    let mut by_op: BTreeMap<String, (usize, usize, Vec<String>)> = BTreeMap::new();
    let mut passing = Vec::new();
    for path in &files {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(path).unwrap();
        let op = op_of(&bytes);
        let result = catch_unwind(AssertUnwindSafe(|| run(&bytes, &dev))).unwrap_or_else(|e| {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or(e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            Err(format!("panic: {msg}"))
        });
        let entry = by_op.entry(op).or_default();
        entry.0 += 1;
        match result {
            Ok(()) => {
                entry.1 += 1;
                passing.push(name);
            }
            Err(why) => {
                let why: String = why.lines().next().unwrap_or("").chars().take(150).collect();
                if args.iter().any(|a| a == "-v") {
                    println!("FAIL {name}: {why}");
                }
                entry.2.push(format!("{name}: {why}"));
            }
        }
    }
    let total = files.len();
    let pass = passing.len();
    let ops_full = by_op.values().filter(|(t, p, _)| t == p).count();
    let summary = format!(
        "{pass} of {total} tests pass ({:.1} %) on {}; {ops_full} of {} operators pass all their tests",
        100.0 * pass as f64 / total.max(1) as f64,
        dev.name(),
        by_op.len()
    );
    println!("{summary}");
    if let Some(path) = flag("--report") {
        write_report(Path::new(&path), &summary, &by_op);
    }
    if let Some(path) = flag("--passing") {
        std::fs::write(path, passing.join("\n") + "\n").unwrap();
    }
    if let Some(path) = flag("--check") {
        let listed = std::fs::read_to_string(path).unwrap();
        let failed: Vec<&str> = listed.lines().filter(|l| !l.is_empty() && !passing.iter().any(|p| p == l)).collect();
        if !failed.is_empty() {
            eprintln!("{} listed tests fail: {}", failed.len(), failed.join(", "));
            std::process::exit(1);
        }
    }
}

fn op_of(bytes: &[u8]) -> String {
    let (_, meta) = SafeTensors::read_metadata(bytes).unwrap();
    let graph: Json = serde_json::from_str(&meta.metadata().as_ref().unwrap()["graph"]).unwrap();
    graph["op"].as_str().unwrap().to_string()
}

fn write_report(path: &Path, summary: &str, by_op: &BTreeMap<String, (usize, usize, Vec<String>)>) {
    // In Spanish, as the rest of docs/.
    let mut out = format!(
        "# Tests de operadores de ONNX\n\n\
         Generado por `examples/onnx_ops`; el resumen está en [COMPARATIVA.md](COMPARATIVA.md#operadores-de-onnx).\n\n\
         ```sh\n\
         python -W ignore scripts/onnx_node_tests.py onnx-node   # onnx, numpy y safetensors\n\
         cargo run --release --example onnx_ops -- onnx-node --report docs/ONNX.md\n\
         ```\n\n\
         {summary}.\n\n\
         | Operador | Pasan | Tests | Primer fallo |\n|---|---|---|---|\n"
    );
    for (op, (total, pass, fails)) in by_op {
        let first = fails.first().map(|f| f.replace('|', "\\|")).unwrap_or_default();
        out += &format!("| {op} | {pass} | {total} | {first} |\n");
    }
    std::fs::write(path, out).unwrap();
}
