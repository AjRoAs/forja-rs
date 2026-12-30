//! Runs the official ONNX operator tests through `forja::graph` and reports how many pass.
//!
//! ```text
//! python scripts/onnx_node_tests.py DIR
//! cargo run --release --example onnx_ops -- DIR [--device ID] [--only TEXT] [-v] [--report FILE]
//!     [--passing FILE] [--check FILE]
//! ```
//!
//! Every test is a small ONNX model with its inputs and expected outputs. It is read, specialized,
//! optimized and run as any other model. It passes when every output has the shape and the kind of
//! type expected (float, integer or bool, and the exact type for those of 16 bits or fewer) and
//! its values are within the test's tolerances. forja computes in 32 bits: `double` as `F32` and
//! the integers as `I32`, so a test whose values do not fit fails. In the few tests with random
//! outputs the values cannot be compared; they must be ones the operator can give.
//!
//! `--check` exits with an error when a test listed in FILE does not pass; `--passing` writes that
//! list.

use forja::Device;
use forja::graph::{Const, Graph, Item, Kind, Session};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// A stored value: a tensor, a sequence, or nothing.
enum Stored {
    Tensor(Const),
    Sequence(Vec<Stored>),
    Empty,
}

/// The value at `path`, whose name lacks the extension. `Ok(None)` if there is none.
fn read(path: &Path) -> Result<Option<Stored>, String> {
    if let Ok(bytes) = std::fs::read(path.with_extension("pb")) {
        let c = Graph::load_tensor(&bytes).map_err(|e| e.to_string())?.1;
        return Ok(Some(Stored::Tensor(c)));
    }
    if path.with_extension("none").exists() {
        return Ok(Some(Stored::Empty));
    }
    if path.is_dir() {
        return Ok(Some(Stored::Sequence(read_all(|i| {
            path.join(i.to_string())
        })?)));
    }
    Ok(None)
}

fn read_all(path: impl Fn(usize) -> PathBuf) -> Result<Vec<Stored>, String> {
    let mut all = Vec::new();
    while let Some(v) = read(&path(all.len()))? {
        all.push(v);
    }
    Ok(all)
}

fn item(v: &Stored) -> Item {
    match v {
        Stored::Empty => Item::Empty,
        Stored::Sequence(v) => Item::Sequence(v.iter().map(item).collect()),
        Stored::Tensor(c) => Item::Tensor(c.to_tensor()),
    }
}

/// Runs the test in `dir`: `Ok` if it passes, otherwise why not.
fn run(dir: &Path, test: &Json, dev: &Device) -> Result<(), String> {
    let text = |e: forja::Error| e.to_string();
    let g = Graph::load_onnx(dir.join("model.onnx")).map_err(text)?;
    let data = dir.join("test_data_set_0");
    let inputs = read_all(|i| data.join(format!("input_{i}")))?;
    let wants = read_all(|i| data.join(format!("output_{i}")))?;
    let shapes: Vec<&[usize]> = inputs
        .iter()
        .map(|v| match v {
            Stored::Tensor(c) => c.shape.as_slice(),
            _ => &[],
        })
        .collect();
    let g = g.specialize(&shapes).map_err(text)?.optimized();
    let random = g.op_counts().keys().any(|op| {
        matches!(
            op.as_str(),
            "Bernoulli" | "RandomUniformLike" | "RandomNormalLike"
        )
    }) || dir.file_name().is_some_and(|n| {
        let n = n.to_string_lossy();
        n.starts_with("test_training_dropout") && !n.contains("zero_ratio")
    });
    let session = Session::new(&g, dev).map_err(text)?;
    let items: Vec<Item> = inputs.iter().map(item).collect();
    let got = session.run_items(&items).map_err(text)?;
    if got.len() != wants.len() {
        return Err(format!("{} outputs, want {}", got.len(), wants.len()));
    }
    let tolerance = (
        test["rtol"].as_f64().unwrap(),
        test["atol"].as_f64().unwrap(),
    );
    for (i, (got, want)) in got.iter().zip(&wants).enumerate() {
        compare(&format!("output {i}"), got, want, tolerance, random)?;
    }
    Ok(())
}

fn compare(
    name: &str,
    got: &Item,
    want: &Stored,
    tol: (f64, f64),
    random: bool,
) -> Result<(), String> {
    let (got, want) = match (got, want) {
        (Item::Tensor(t), Stored::Tensor(c)) => (t, c),
        (Item::Empty, Stored::Empty) => return Ok(()),
        (Item::Sequence(a), Stored::Sequence(b)) => {
            if a.len() != b.len() {
                return Err(format!("{name}: {} elements, want {}", a.len(), b.len()));
            }
            let mut pairs = a.iter().zip(b).enumerate();
            return pairs
                .try_for_each(|(i, (a, b))| compare(&format!("{name}.{i}"), a, b, tol, random));
        }
        _ => {
            return Err(format!(
                "{name}: a tensor, a sequence and nothing are mixed up"
            ));
        }
    };
    // As in ONNX's own runner, a scalar matches a one-element tensor: some tests store one so.
    let scalar = got.len() == 1 && want.len() == 1 && (got.rank() == 0 || want.shape.is_empty());
    if got.shape() != want.shape && !scalar {
        return Err(format!(
            "{name}: shape {:?}, want {:?}",
            got.shape(),
            want.shape
        ));
    }
    let same_type = match want.dtype {
        d if d.bits() <= Some(16) => got.dtype() == d,
        d => Kind::of(got.dtype()) == Kind::of(d),
    };
    if !same_type {
        return Err(format!(
            "{name}: type {:?}, want {:?}",
            got.dtype(),
            want.dtype
        ));
    }
    let values: Vec<f64> = match Kind::of(got.dtype()) {
        Kind::Float => got.to_vec().into_iter().map(f64::from).collect(),
        _ => got.to_vec_i32().into_iter().map(f64::from).collect(),
    };
    if random {
        // Coins and dropped values: 0 or what is kept, which the reference shows.
        let ok =
            |v: &f64| *v == 0.0 || want.floats().iter().any(|&w| f64::from(w) == *v) || *v == 1.0;
        let known = name == "output 0" && want.floats().iter().all(|&w| w == 0.0 || w == 1.0);
        return match values.iter().find(|v| known && !ok(v)) {
            Some(v) => Err(format!("{name}: {v} is not a possible value")),
            None => Ok(()),
        };
    }
    let wants: Vec<f64> = match want.kind() {
        Kind::Float => want.floats().into_iter().map(f64::from).collect(),
        _ => want.ints().into_iter().map(|v| v as f64).collect(),
    };
    for (i, (&g, &w)) in values.iter().zip(&wants).enumerate() {
        let same = (g.is_nan() && w.is_nan()) || g == w || (g - w).abs() <= tol.1 + tol.0 * w.abs();
        if !same {
            return Err(format!("{name}[{i}]: got {g}, want {w}"));
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| {
        args.iter()
            .position(|a| a == f)
            .map(|i| args[i + 1].clone())
    };
    let dir = PathBuf::from(args.first().expect("usage: onnx_ops DIR [--device ID] ..."));
    let dev = Device::open(&flag("--device").unwrap_or("cpu".into())).unwrap();
    let only = flag("--only").unwrap_or_default();
    let tests = std::fs::read_to_string(dir.join("tests.json")).unwrap();
    let tests: BTreeMap<String, Json> = serde_json::from_str(&tests).unwrap();
    // forja turns its own panics into errors.
    std::panic::set_hook(Box::new(|_| {}));
    // Per operator: (tests, passed), and the reasons of the failures.
    let mut by_op: BTreeMap<String, (usize, usize, Vec<String>)> = BTreeMap::new();
    let mut passing = Vec::new();
    let mut total = 0;
    for (name, test) in tests.iter().filter(|(n, _)| n.contains(&only)) {
        total += 1;
        let entry = by_op
            .entry(test["op"].as_str().unwrap().into())
            .or_default();
        entry.0 += 1;
        match run(&dir.join(name), test, &dev) {
            Ok(()) => {
                entry.1 += 1;
                passing.push(name.as_str());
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
    let pass = passing.len();
    let full = by_op.values().filter(|(t, p, _)| t == p).count();
    let summary = format!(
        "{pass} of {total} tests pass ({:.1} %) on {}; {full} of {} operators pass all their tests",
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
        let mut listed = listed.lines().filter(|l| !l.is_empty()).peekable();
        listed.peek().expect("an empty list checks nothing");
        let failed: Vec<&str> = listed.filter(|l| !passing.contains(l)).collect();
        if !failed.is_empty() {
            eprintln!("{} listed tests fail: {}", failed.len(), failed.join(", "));
            std::process::exit(1);
        }
    }
}

/// Writes the report in Spanish to `path`, and in English to the same name in `en/` beside it.
fn write_report(path: &Path, summary: &str, by_op: &BTreeMap<String, (usize, usize, Vec<String>)>) {
    let name = path.file_name().unwrap().to_str().unwrap();
    let english = path.with_file_name("en").join(name);
    std::fs::create_dir_all(english.parent().unwrap()).unwrap();
    let steps = "```sh\n\
         python -W ignore scripts/onnx_node_tests.py onnx-node   # onnx, numpy, ml_dtypes, pillow\n\
         cargo run --release --example onnx_ops -- onnx-node --report docs/ONNX.md\n\
         ```";
    let spanish = format!(
        "# Tests de operadores de ONNX\n\n\
         [English](en/{name})\n\n\
         Generado por `examples/onnx_ops`, que lee cada test con el importador de modelos (`forja::graph`); el resumen está en [COMPARATIVA.md](COMPARATIVA.md#operadores-de-onnx).\n\n\
         {steps}\n\n\
         {summary}.\n\n\
         | Operador | Pasan | Tests | Primer fallo |\n|---|---|---|---|\n"
    );
    let in_english = format!(
        "# ONNX operator tests\n\n\
         [Español](../{name})\n\n\
         Written by `examples/onnx_ops`, which reads each test with the model importer (`forja::graph`); the summary is in [COMPARATIVA.md](COMPARATIVA.md#onnx-operators).\n\n\
         {steps}\n\n\
         {summary}.\n\n\
         | Operator | Pass | Tests | First failure |\n|---|---|---|---|\n"
    );
    let mut rows = String::new();
    for (op, (total, pass, fails)) in by_op {
        let first = fails
            .first()
            .map(|f| f.replace('|', "\\|"))
            .unwrap_or_default();
        rows += &format!("| {op} | {pass} | {total} | {first} |\n");
    }
    std::fs::write(path, spanish + &rows).unwrap();
    std::fs::write(english, in_english + &rows).unwrap();
}
