//! Whole ONNX models: imported, specialized, optimized and run on every device against
//! onnxruntime's outputs. Devices with a graph engine (QNN, OpenVINO) must run each model as one
//! compiled program, with no node left to the CPU.
//!
//! tests/data/graph_ops.onnx comes from scripts/gen_graph_fixtures.py and graph_control.onnx, with
//! subgraphs, from scripts/gen_control_fixtures.py; graph_extra.onnx and graph_random.onnx, from
//! scripts/gen_extra_fixtures.py; tests/data/mnist-12 is mnist-12 of the ONNX
//! model zoo with its test set.

use forja::graph::{Attr, Const, Data, Graph, Kind, Node, Report, Session, TrainingSession, Value};
use forja::optim::Sgd;
use forja::{DType, Device, Status, Tensor};
use std::collections::BTreeMap;
use std::path::Path;

#[test]
fn graph_parameters_round_trip_by_name() {
    let mut graph = Graph::default();
    graph.add_const(
        "weight".into(),
        Const {
            dtype: DType::F32,
            shape: vec![2],
            data: Data::F32(vec![1.0, 2.0]),
        },
    );
    let dev = Device::cpu();
    let parameters = graph.parameters(&dev);
    assert_eq!(parameters[0].0, "weight");
    let mut updated = BTreeMap::new();
    updated.insert(
        "weight".into(),
        Tensor::from_vec(vec![3.0, 4.0], &[2], &dev),
    );
    graph.set_parameters(&updated).unwrap();
    assert_eq!(graph.parameters(&dev)[0].1.to_vec(), [3.0, 4.0]);
}

#[test]
fn train_imported_onnx_and_export_updated_weights() {
    let mut g = Graph { opset: 17, ..Default::default() };
    let x = g.add_value("input".into(), DType::F32, Some(vec![1, 2]));
    let w = g.add_const(
        "weight".into(),
        Const {
            dtype: DType::F32,
            shape: vec![2, 1],
            data: Data::F32(vec![3.0, 4.0]),
        },
    );
    let b = g.add_const(
        "bias".into(),
        Const {
            dtype: DType::F32,
            shape: vec![1],
            data: Data::F32(vec![1.0]),
        },
    );
    let mid = g.add_value("product".into(), DType::F32, Some(vec![1, 1]));
    let out = g.add_value("output".into(), DType::F32, Some(vec![1, 1]));
    g.inputs = vec![x];
    g.input_dims = vec![vec![Some(1), Some(2)]];
    g.outputs = vec![out];
    g.nodes = vec![
        Node {
            op: "MatMul".into(),
            name: "matmul".into(),
            inputs: vec![Some(x), Some(w)],
            outputs: vec![mid],
            attrs: BTreeMap::new(),
        },
        Node {
            op: "Add".into(),
            name: "add".into(),
            inputs: vec![Some(mid), Some(b)],
            outputs: vec![out],
            attrs: BTreeMap::new(),
        },
    ];
    let graph = Graph::from_onnx_bytes(&g.to_onnx_bytes().unwrap()).unwrap();
    let dev = Device::cpu();
    let train = TrainingSession::new(&graph, &["weight", "bias"], &dev).unwrap();
    let input = Tensor::from_vec(vec![1.0, 2.0], &[1, 2], &dev);
    let mut opt = Sgd::new(train.params(), 0.1, 0.0);
    let loss = train.run(std::slice::from_ref(&input)).unwrap()[0].square().sum();
    assert!((loss.item() - 144.0).abs() < 1e-5);
    opt.step(&loss.backward());
    let y = train.run(&[input]).unwrap()[0].item();
    assert!((y + 2.4).abs() < 1e-5, "{y}");
    let saved = train.graph().to_onnx_bytes().unwrap();
    let loaded = Graph::from_onnx_bytes(&saved).unwrap();
    let again = TrainingSession::new(&loaded, &["weight", "bias"], &dev).unwrap();
    let x = Tensor::from_vec(vec![1.0, 2.0], &[1, 2], &dev);
    assert!((again.run(&[x]).unwrap()[0].item() - y).abs() < 1e-6);
}

#[test]
fn training_initializers_use_the_same_working_precision() {
    for (_, dev) in devices() {
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            let values = Tensor::from_vec(vec![0.1234, -0.5678], &[2], &dev)
                .to_dtype(dtype)
                .to_vec();
            let mut g = Graph::default();
            let w = g.add_const(
                "weight".into(),
                Const {
                    dtype,
                    shape: vec![2],
                    data: Data::F32(values),
                },
            );
            let out = g.add_value("output".into(), dtype, Some(vec![2]));
            g.outputs = vec![out];
            g.nodes.push(Node {
                op: "Sigmoid".into(),
                name: "sigmoid".into(),
                inputs: vec![Some(w)],
                outputs: vec![out],
                attrs: BTreeMap::new(),
            });
            let frozen = TrainingSession::new(&g, &[], &dev).unwrap();
            let train = TrainingSession::new(&g, &["weight"], &dev).unwrap();
            let expected = frozen.run(&[]).unwrap().remove(0);
            let output = train.run(&[]).unwrap().remove(0);
            assert_eq!(output.dtype(), DType::F32);
            assert_eq!(output.to_vec(), expected.to_vec(), "{dtype:?}");
            let weight = train.params()[0].1.get();
            let grads = output.sum().backward();
            let gradient = grads.get(&weight).unwrap();
            let want = (&expected * &(expected.neg() + 1.0)).to_dtype(dtype);
            assert_eq!(gradient.dtype(), dtype);
            for (got, want) in gradient.to_vec().iter().zip(want.to_vec()) {
                assert!((got - want).abs() < 1e-6, "{dtype:?}: {got} != {want}");
            }
        }
    }
}

#[test]
fn training_rejects_unsupported_nodes_and_parameter_inputs() {
    let dev = Device::cpu();
    let mut g = Graph::default();
    let w = g.add_const(
        "weight".into(),
        Const {
            dtype: DType::F32,
            shape: vec![1],
            data: Data::F32(vec![1.0]),
        },
    );
    g.inputs.push(w);
    assert!(TrainingSession::new(&g, &["weight"], &dev).is_err());
    g.inputs.clear();
    g.nodes.push(Node {
        op: "Softmax".into(),
        name: "unsupported".into(),
        inputs: vec![Some(w)],
        outputs: vec![],
        attrs: BTreeMap::new(),
    });
    assert!(TrainingSession::new(&g, &["weight"], &dev).is_err());
}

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
        // `f32::max` would skip a NaN.
        .fold(0f32, |m, (a, b)| {
            if (a - b).is_nan() || m.is_nan() {
                f32::NAN
            } else {
                m.max((a - b).abs())
            }
        });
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
                let one_step =
                    (id.starts_with("coral") || id == "tflite") && e * largest <= SOFTMAX_STEP;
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

/// `If`, `Loop` and `Scan` that depend on data, sequences and a function of the file.
#[test]
fn subgraphs_run_on_every_device() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let graph = Graph::load_onnx(dir.join("graph_control.onnx")).unwrap();
    let g = graph.specialize(&[&[2, 4]]).unwrap().optimized();
    for (id, dev) in devices() {
        let s = Session::new(&g, &dev).unwrap();
        let mut iterations = Vec::new();
        for case in ["0", "1", "2"] {
            let data = dir.join("graph_control").join(case);
            let x: Vec<Tensor> = tensors(&data, "input")
                .iter()
                .map(Const::to_tensor)
                .collect();
            let want = tensors(&data, "output");
            let out = s.run(&x).unwrap();
            assert_eq!(out.len(), want.len());
            for (i, (o, w)) in out.iter().zip(&want).enumerate() {
                assert_eq!(o.shape(), w.shape, "case {case}, output {i} on {id}");
                assert!(
                    w.is_empty() || error(o, w) < tolerance(&id),
                    "case {case}, output {i} on {id}: relative error {}",
                    error(o, w)
                );
            }
            iterations.push(want[1].len());
        }
        iterations.dedup();
        assert!(iterations.len() > 1, "every case runs the loop as often");
    }
}

#[test]
fn unknown_operators_are_refused_before_running() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let mut g = Graph::load_onnx(dir.join("graph_control.onnx")).unwrap();
    // After the loop, where nothing is known until it runs.
    let n = g.nodes.iter_mut().find(|n| n.op == "Concat").unwrap();
    n.op = "com.example.Concat".into();
    let e = g.specialize(&[&[2, 4]]).unwrap_err().to_string();
    assert!(e.contains("com.example.Concat"), "{e}");
}

/// Classic machine learning, unusual recurrent layers and integer products, one output per case.
#[test]
fn operators_that_the_node_tests_leave_out() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let graph = Graph::load_onnx(dir.join("graph_extra.onnx")).unwrap();
    let g = graph.specialize(&[&[5, 4]]).unwrap().optimized();
    let x = tensors(&dir.join("graph_extra"), "input");
    let want = tensors(&dir.join("graph_extra"), "output");
    for (id, dev) in devices() {
        let out = Session::new(&g, &dev)
            .unwrap()
            .run(&[x[0].to_tensor()])
            .unwrap();
        assert_eq!(out.len(), want.len());
        let mut wrong = Vec::new();
        for ((o, w), &v) in out.iter().zip(&want).zip(&g.outputs) {
            // Integers are exact.
            let most = if w.kind() == Kind::Float {
                tolerance(&id)
            } else {
                0.0
            };
            let name = &g.values[v].name;
            if o.shape() != w.shape {
                wrong.push(format!("{name}: shape {:?}, want {:?}", o.shape(), w.shape));
            } else if error(o, w) > most || error(o, w).is_nan() {
                wrong.push(format!("{name}: relative error {}", error(o, w)));
            }
        }
        assert!(wrong.is_empty(), "on {id}: {wrong:#?}");
    }
}

#[test]
fn random_operators_follow_their_distribution() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    const N: usize = 20000;
    let graph = Graph::load_onnx(dir.join("graph_random.onnx")).unwrap();
    let g = graph.specialize(&[&[N]]).unwrap().optimized();
    for (id, dev) in devices() {
        let s = Session::new(&g, &dev).unwrap();
        let x = [Tensor::full(0.3, &[N], &Device::cpu())];
        let run = || -> Vec<Vec<f32>> { s.run(&x).unwrap().iter().map(Tensor::to_vec).collect() };
        let (a, b) = (run(), run());
        let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
        let deviation = |v: &[f32]| {
            let m = mean(v);
            (v.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
        };
        // Mean and deviation of each output; the bounds are over 5 standard errors.
        let expected = [
            ("normal", 3.0, 2.0),
            ("normal like", -1.0, 0.5),
            ("uniform", 4.0, 4.0 / 12f64.sqrt()),
            ("uniform like", -0.5, 1.0 / 12f64.sqrt()),
            ("bernoulli", 0.3, 0.21f64.sqrt()),
            ("multinomial", 1.6, 0.44f64.sqrt()),
        ];
        for (i, (name, m, d)) in expected.into_iter().enumerate() {
            assert_eq!(a[i].len(), N);
            assert!(
                (mean(&a[i]) - m).abs() < 0.04 * d,
                "{name} on {id}: mean {}",
                mean(&a[i])
            );
            assert!(
                (deviation(&a[i]) - d).abs() < 0.04 * d,
                "{name} on {id}: {}",
                deviation(&a[i])
            );
            assert_ne!(a[i], b[i], "{name} on {id} repeats itself");
        }
        assert!(a[2].iter().all(|v| (2.0..6.0).contains(v)));
        assert_eq!(a[6], b[6], "a seed gives the same values");
    }
}

/// One node with the attributes `attrs`, run on `x`.
fn one_node(op: &str, attrs: &[(&str, Attr)], x: &[Tensor], outputs: usize) -> Vec<Tensor> {
    let count = x.len() + outputs;
    let value = |i: usize| Value {
        name: format!("v{i}"),
        dtype: DType::F32,
        shape: None,
        data: None,
        range: None,
        quant: None,
    };
    let g = Graph {
        nodes: vec![Node {
            op: op.into(),
            name: op.into(),
            inputs: (0..x.len()).map(Some).collect(),
            outputs: (x.len()..count).collect(),
            attrs: attrs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
        }],
        values: (0..count).map(value).collect(),
        inputs: (0..x.len()).collect(),
        outputs: (x.len()..count).collect(),
        input_dims: x.iter().map(|x| x.shape().iter().map(|&n| Some(n)).collect()).collect(),
        ..Default::default()
    };
    let shapes: Vec<&[usize]> = x.iter().map(|x| x.shape()).collect();
    let g = g.specialize(&shapes).unwrap();
    Session::new(&g, x[0].device()).unwrap().run(x).unwrap()
}

/// What older and rarer forms of a few operators ask for; the results come from the definitions.
#[test]
fn attributes_of_other_versions() {
    for (id, dev) in devices() {
        let near = |what: &str, got: &Tensor, want: &[f32]| {
            for (g, w) in got.to_vec().iter().zip(want) {
                assert!((g - w).abs() < 3e-3 * w.abs().max(1.0), "{what} on {id}: {got:?}, not {want:?}");
            }
            assert_eq!(got.len(), want.len(), "{what} on {id}");
        };
        // Before opset 2, `p` was a real number.
        let x = Tensor::from_vec(vec![3.0, -4.0, 1.0, 2.0], &[1, 1, 4], &dev);
        let y = one_node("GlobalLpPool", &[("p", Attr::Float(1.0))], &[x], 1);
        near("GlobalLpPool", &y[0], &[10.0]);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], &dev);
        let scales = [("height_scale", Attr::Float(1.0)), ("width_scale", Attr::Float(2.0))];
        let y = one_node("Upsample", &scales, &[x], 1);
        near("Upsample", &y[0], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
        // The scores as they are, and after the cap.
        let q = Tensor::from_vec(vec![3.0], &[1, 1, 1, 1], &dev);
        for (mode, want) in [(0, 9.0), (1, 2.0 * 4.5f32.tanh())] {
            let attrs = [("softcap", Attr::Float(2.0)), ("qk_matmul_output_mode", Attr::Int(mode))];
            let y = one_node("Attention", &attrs, &[q.clone(), q.clone(), q.clone()], 4);
            near(&format!("Attention, mode {mode}"), &y[3], &[want]);
        }
    }
}
