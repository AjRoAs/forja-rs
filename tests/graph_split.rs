//! Graphs cut to run on several devices: the same results wherever the cut goes, and memory for them.
//! Models and data are those of tests/graph.rs.

use forja::graph::{Const, Data, Declared, Graph, Node, Session};
use forja::placement::Devices;
use forja::{DType, Device, Error, Rng, Setup, Status, Tensor, attempt};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// A limit of memory is for the whole program: one test at a time.
fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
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

fn split(g: &Graph, devices: &str) -> forja::Result<Session> {
    Session::split(g, &Devices::parse(devices)?)
}

/// Largest absolute difference.
fn apart(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!((a.shape(), a.dtype()), (b.shape(), b.dtype()));
    let (a, b) = (a.to_vec(), b.to_vec());
    let all = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
    all.fold(0.0, |m, d| if d > m || d.is_nan() { d } else { m })
}

#[test]
fn a_graph_cut_anywhere_computes_the_same() {
    let _turn = turn();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    for (model, data) in [
        ("mnist-12/model.onnx", "mnist-12"),
        ("graph_ops.onnx", "graph_ops"),
        ("graph_extra.onnx", "graph_extra"),
    ] {
        let inputs = tensors(&dir.join(data), "input");
        let shapes: Vec<&[usize]> = inputs.iter().map(|c| c.shape.as_slice()).collect();
        let graph = Graph::load_onnx(dir.join(model)).unwrap();
        let mut g = graph.specialize(&shapes).unwrap().optimized();
        let x: Vec<Tensor> = inputs.iter().map(Const::to_tensor).collect();
        g.calibrate(std::slice::from_ref(&x)).unwrap();
        let blocks = g.blocks();
        assert!(blocks.len() > 1, "{model}");
        let want = Session::new(&g, &Device::cpu()).unwrap().run(&x).unwrap();
        for (id, dev) in devices().into_iter().skip(1) {
            // The synthetic graphs have dozens of blocks: a few cuts are enough on each device.
            for n in (1..blocks.len()).step_by(blocks.len().div_ceil(6)) {
                for (text, order) in [
                    (format!("{n}@{id}+cpu"), [Device::cpu(), dev.clone()]),
                    (format!("{n}@cpu+{id}"), [dev.clone(), Device::cpu()]),
                ] {
                    let s = split(&g, &text).unwrap();
                    let cut = blocks.len() - n;
                    let at: Vec<_> = s.parts().iter().map(|p| p.blocks.clone()).collect();
                    assert_eq!(at, [0..cut, cut..blocks.len()], "{model} {text}");
                    assert_eq!(s.parts()[1].nodes.start, blocks[cut].nodes.start);
                    let on: Vec<_> = s.parts().iter().map(|p| p.device.clone()).collect();
                    assert_eq!(on, order);
                    for (i, (o, w)) in s.run(&x).unwrap().iter().zip(&want).enumerate() {
                        assert_eq!(o.device(), &order[1], "{model} {text}");
                        let largest = w.to_vec().iter().fold(0f32, |m, v| m.max(v.abs()));
                        let most = tolerance(&id) * largest.max(SOFTMAX_STEP);
                        let most = if w.is_empty() { 0.0 } else { most };
                        let e = apart(&o.to_device(&Device::cpu()), w);
                        assert!(e <= most, "{model} output {i} with {text}: {e}");
                    }
                }
            }
        }
    }
}

/// Six products with 1 MiB of weights each, in a chain with sums around pairs of them, and a weight
/// that the first and the last share.
fn products() -> (Graph, Tensor) {
    const WIDTH: usize = 512;
    let mut rng = Rng::new(7);
    let cpu = Device::cpu();
    let mut g = Graph {
        opset: 17,
        ..Graph::default()
    };
    let shape = Some(vec![2, WIDTH]);
    let mut x = g.add_value("x".into(), DType::F32, shape.clone());
    (g.inputs, g.input_dims) = (vec![x], vec![vec![Some(2), Some(WIDTH)]]);
    let mut weight = |g: &mut Graph| {
        let data = Tensor::randn(&[WIDTH, WIDTH], &mut rng, &cpu) * (1.0 / WIDTH as f32).sqrt();
        let c = Const {
            dtype: DType::F32,
            shape: vec![WIDTH, WIDTH],
            data: Data::F32(data.to_vec()),
        };
        g.add_const("w".into(), c)
    };
    let shared = weight(&mut g);
    for i in 0..6 {
        let w = if i % 5 == 0 { shared } else { weight(&mut g) };
        for (op, other) in [("MatMul", w), ("Tanh", x), ("Add", x)] {
            let from = *g.nodes.last().map_or(&x, |n| &n.outputs[0]);
            let y = g.add_value(format!("{op}.{i}"), DType::F32, shape.clone());
            let inputs = [Some(from), (op != "Tanh").then_some(other)];
            g.nodes.push(Node {
                op: op.into(),
                name: format!("{op}.{i}"),
                inputs: inputs.into_iter().flatten().map(Some).collect(),
                outputs: vec![y],
                attrs: BTreeMap::new(),
            });
        }
        x = g.nodes.last().unwrap().outputs[0];
    }
    g.outputs = vec![x];
    let g = g.specialize(&[&[2, WIDTH]]).unwrap();
    (g, Tensor::randn(&[2, WIDTH], &mut rng, &cpu))
}

#[test]
fn a_graph_that_does_not_fit_runs_in_parts() {
    let _turn = turn();
    let (g, x) = products();
    let x = [x];
    let blocks = g.blocks();
    // The last one has two products: its second weight is counted in the first.
    let weights: Vec<usize> = blocks.iter().map(|b| b.weights >> 20).collect();
    assert_eq!(weights, [1, 1, 1, 1, 2]);
    let want = Session::new(&g, &Device::cpu()).unwrap().run(&x).unwrap();
    for (id, dev) in devices().into_iter().skip(1) {
        if dev.free_memory().is_none() || dev.memory_usage().is_none() {
            continue;
        }
        let s = split(&g, &format!("{id}+cpu")).unwrap();
        assert!(s.parts().len() == 1 && s.parts()[0].device == dev, "{id}");
        drop(s);
        // Room for three of the weights, of a mebibyte, and what computing keeps: 64 MiB and a bit.
        // The weights are five, since one is shared.
        let used = || dev.memory_usage().unwrap().used;
        let before = used();
        assert!(dev.limit_memory(Some(before + (64 << 20) + (3 << 20) + (512 << 10))));
        let hand = split(&g, &format!("{id}+cpu"));
        let auto = split(&g, "auto");
        dev.limit_memory(Some(before + (4 << 20)));
        let whole = attempt(|| Session::new(&g, &dev)?.run(&x)).and_then(|r| r);
        let s = hand.unwrap();
        let parts: Vec<_> = s.parts().iter().map(|p| p.blocks.clone()).collect();
        let out = s.run(&x);
        let held = used() - before;
        dev.limit_memory(None);
        assert!(matches!(whole, Err(Error::OutOfMemory(_))), "{id}: it fits");
        assert_eq!(parts, [0..3, 3..5], "{id}");
        // Three weights, give or take the small buffers.
        assert!((95 << 15..4 << 20).contains(&held), "{id} holds {held}");
        let e = apart(&out.unwrap()[0].to_device(&Device::cpu()), &want[0]);
        assert!(e <= 3e-5, "{id}: {e}");
        let e = apart(
            &auto.unwrap().run(&x).unwrap()[0].to_device(&Device::cpu()),
            &want[0],
        );
        assert!(e <= 3e-5, "auto with {id} limited: {e}");
    }
}

#[test]
fn auto_measures_every_block() {
    let _turn = turn();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let (g, x) = products();
    let auto = Devices::parse("auto").unwrap();
    let s = Session::split(&g, &auto).unwrap();
    let want = Session::new(&g, &Device::cpu())
        .unwrap()
        .run(std::slice::from_ref(&x))
        .unwrap();
    let out = s.run(&[x]).unwrap();
    assert!(apart(&out[0].to_device(&Device::cpu()), &want[0]) <= 3e-5);
    // With a single device there is nothing to choose.
    assert_eq!(s.measured().is_empty(), !auto.is_split());
    for t in s.measured() {
        assert_eq!(t.blocks.len(), g.blocks().len());
        assert!(t.blocks.iter().flatten().all(|t| !t.is_zero()));
    }
    // With loops and sequences, whose sizes depend on data.
    let control = Graph::load_onnx(dir.join("graph_control.onnx")).unwrap();
    let g = control.specialize(&[&[2, 4]]).unwrap().optimized();
    let x = tensors(&dir.join("graph_control/0"), "input");
    let x: Vec<Tensor> = x.iter().map(Const::to_tensor).collect();
    let want = tensors(&dir.join("graph_control/0"), "output");
    let out = Session::split(&g, &auto).unwrap().run(&x).unwrap();
    for (o, w) in out.iter().zip(&want) {
        let (o, w) = (o.to_device(&Device::cpu()), w.to_tensor());
        assert_eq!(o.shape(), w.shape());
        let far = o
            .to_vec()
            .iter()
            .zip(w.to_vec())
            .any(|(a, b)| (a - b).abs() > 1e-4 || a.is_nan());
        assert!(!far);
    }
}

#[test]
fn a_split_that_leaves_blocks_out_is_an_error() {
    let _turn = turn();
    let (g, _) = products();
    for (id, _) in devices().into_iter().skip(1) {
        let e = split(&g, &format!("1@{id}+2@cpu"))
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("5 blocks"), "{e}");
        // More than there are: all go there.
        assert_eq!(split(&g, &format!("99@{id}+cpu")).unwrap().parts().len(), 1);
    }
    let mut args = ["--device", "cpu"].map(String::from).to_vec();
    let setup = Setup::from_args(&mut args).unwrap();
    assert_eq!(setup.session(&g).unwrap().parts()[0].blocks, 0..5);
}

#[test]
fn outputs_have_the_type_that_the_file_declares() {
    let _turn = turn();
    let (mut g, x) = products();
    g.declared = vec![Declared {
        dtype: Some(DType::F16),
        dims: Vec::new(),
    }];
    for (id, _) in devices().into_iter().skip(1) {
        let s = split(&g, &format!("2@{id}+cpu")).unwrap();
        let out = s.run(std::slice::from_ref(&x)).unwrap();
        assert_eq!(out[0].dtype(), DType::F16, "{id}");
    }
}

#[test]
fn a_node_without_memory_is_that_error() {
    let _turn = turn();
    let (g, x) = products();
    for (id, dev) in devices().into_iter().skip(1) {
        let s = Session::new(&g, &dev).unwrap();
        let x = [x.to_device(&dev)];
        // Vulkan reuses released buffers whatever the limit.
        dev.release_memory().unwrap();
        if !dev.limit_memory(Some(1)) {
            continue;
        }
        let out = attempt(|| s.run(&x));
        dev.limit_memory(None);
        assert!(matches!(out, Ok(Err(Error::OutOfMemory(_)))), "{id}");
        assert!(s.run(&x).is_ok(), "{id} works again");
    }
}
