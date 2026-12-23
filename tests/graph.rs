//! Whole ONNX models: imported, specialized, optimized and run on every device against
//! onnxruntime's outputs. Devices with a graph engine (QNN, OpenVINO) must run each model as one
//! compiled program, with no node left to the CPU.
//!
//! tests/data/graph_ops.onnx comes from scripts/gen_graph_fixtures.py; tests/data/mnist-12 is
//! mnist-12 of the ONNX model zoo with its test set.

use forja::graph::{Const, Graph, Report, Session};
use forja::{Device, Status, Tensor};
use std::path::Path;

/// Devices with their ids, the CPU first.
fn devices() -> Vec<(String, Device)> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids.into_iter().filter(|id| id != "cpu").map(|id| {
        let d = Device::open(&id).unwrap();
        (id, d)
    });
    std::iter::once(("cpu".to_string(), Device::cpu()))
        .chain(others)
        .collect()
}

fn tensors(dir: &Path, prefix: &str) -> Vec<Const> {
    (0..)
        .map_while(|i| std::fs::read(dir.join(format!("{prefix}_{i}.pb"))).ok())
        .map(|b| Graph::load_tensor(&b).unwrap().1)
        .collect()
}

/// Largest difference relative to the largest expected value.
fn error(got: &Tensor, want: &Const) -> f32 {
    assert_eq!(got.shape(), want.shape.as_slice());
    let want = want.floats();
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = got
        .to_vec()
        .iter()
        .zip(&want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    diff / scale
}

/// Devices that compute in lower precision: NPUs round to 16 bits.
fn tolerance(id: &str) -> f32 {
    match id.split(':').next().unwrap() {
        "xdna" => 2e-2,
        // 8 bits, with ranges taken from one input.
        "coral" | "tflite" => 5e-2,
        "qnn" | "openvino" if !id.ends_with("CPU") => 2e-2,
        _ => 1e-4,
    }
}

/// The distance between two values of a `Softmax` in 8 bits, whatever its range.
const SOFTMAX_STEP: f32 = 1.0 / 256.0;

/// Runs `model` on every device and checks it against the outputs stored in `data`. With
/// `one_program`, devices with a graph engine must compile the whole model as one program;
/// otherwise as several, but still with no node left out.
fn check_model(model: &str, data: &str, one_program: bool) -> Report {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let graph = Graph::load_onnx(dir.join(model)).unwrap();
    let inputs = tensors(&dir.join(data), "input");
    let want = tensors(&dir.join(data), "output");
    let shapes: Vec<&[usize]> = inputs.iter().map(|c| c.shape.as_slice()).collect();
    let raw = graph.specialize(&shapes).unwrap();
    let mut g = raw.clone();
    let report = g.optimize();
    let x = inputs
        .iter()
        .map(|c| Tensor::from_vec(c.floats(), &c.shape, &Device::cpu()));
    g.calibrate(&[x.collect()]).unwrap();
    for (id, dev) in devices() {
        let x: Vec<Tensor> = inputs
            .iter()
            .map(|c| Tensor::from_vec(c.floats(), &c.shape, &dev))
            .collect();
        // The graph as read, node by node, and the optimized one through the device's engine.
        let runs = [
            ("raw", Session::node_by_node(&raw, &dev).unwrap()),
            ("optimized", Session::new(&g, &dev).unwrap()),
        ];
        for (what, s) in runs {
            if what == "optimized" && (id.starts_with("qnn") || id.starts_with("openvino")) {
                assert_eq!(
                    s.host_nodes(),
                    0,
                    "{model} on {id} left {:?} out",
                    s.host_ops()
                );
                // The x86 QNN emulator refuses parts of the synthetic graph that it allows one
                // at a time (see scripts/gen_graph_fixtures.py), so there it is cut in several.
                if one_program || !id.starts_with("qnn") {
                    assert_eq!(s.programs(), 1, "{model} on {id}:\n{}", s.describe());
                }
            }
            if what == "optimized" && (id.starts_with("coral") || id == "tflite") {
                assert_eq!(
                    s.programs() == 1 && s.host_nodes() == 0,
                    one_program,
                    "{model} on {id}:\n{}",
                    s.describe()
                );
            }
            let out = s.run(&x).unwrap();
            assert_eq!(out.len(), want.len());
            for (i, (o, w)) in out.iter().zip(&want).enumerate() {
                let e = error(o, w);
                let largest = w.floats().iter().fold(0f32, |m, v| m.max(v.abs()));
                let one_step = (id.starts_with("coral") || id == "tflite") && e * largest <= SOFTMAX_STEP;
                assert!(
                    e < tolerance(&id) || one_step,
                    "{model} {what} output {i} on {id}: relative error {e}"
                );
            }
        }
    }
    report
}

#[test]
fn synthetic_model_with_every_lowered_operator() {
    let r = check_model("graph_ops.onnx", "graph_ops", false);
    // The batch normalization and the Mul/Add after convolutions fold; the MatMul and Add fuse;
    // the transpose goes into the product; the batch normalization after a sum splits.
    assert_eq!(
        (
            r.folded_into_weights,
            r.fused_linear,
            r.fused_transposes,
            r.batch_norms_split
        ),
        (3, 1, 1, 1),
        "{r:?}"
    );
}

#[test]
fn mnist_from_the_model_zoo() {
    let r = check_model("mnist-12/model.onnx", "mnist-12", true);
    assert_eq!((r.nodes_before, r.nodes_after), (11, 8), "{r:?}");
}

#[test]
fn constants_fold_when_shapes_are_fixed() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let g = Graph::load_onnx(dir.join("graph_ops.onnx")).unwrap();
    assert_eq!(
        g.input_dims,
        [[Some(1), Some(3), Some(16), Some(16)].to_vec()]
    );
    let s = g.specialize(&[&[1, 3, 16, 16]]).unwrap();
    // Shape, Gather, Unsqueeze and the Concat of the target shape become one constant.
    let ops = s.op_counts();
    for op in ["Shape", "Gather"] {
        assert!(!ops.contains_key(op), "{op} left after folding: {ops:?}");
    }
    assert_eq!(g.nodes.len() - s.nodes.len(), 4);
    assert!(
        g.specialize(&[&[2, 3, 16, 16]]).is_err(),
        "a shape the file rules out"
    );
}
