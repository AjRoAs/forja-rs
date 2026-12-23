//! Runs a whole ONNX model and compares it with the expected outputs stored next to it, in the
//! layout of the ONNX model zoo (`test_data_set_N/input_K.pb`, `output_K.pb`).
//!
//! ```text
//! cargo run --release --example onnx_model -- MODEL.onnx [--device ID] [--data DIR]
//!     [--runs N] [--raw] [--node-by-node] [--calibrate] [--tflite FILE]
//! ```
//!
//! `--raw` skips [`Graph::optimize`]; `--node-by-node` keeps the device's graph engine out, so an
//! NPU computes only the products and the rest runs on the CPU. `--calibrate` takes the ranges for
//! 8 bits, which `coral:N` and `tflite` need, from the test input itself: enough to check the
//! arithmetic, not to measure a model. `--tflite` also writes the model in 8 bits to a file.

use forja::graph::{Const, Graph, Session};
use forja::{Device, Tensor};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn tensors(dir: &Path, prefix: &str) -> Vec<Const> {
    let mut found = Vec::new();
    for i in 0.. {
        let path = dir.join(format!("{prefix}_{i}.pb"));
        let Ok(bytes) = std::fs::read(&path) else {
            break;
        };
        found.push(Graph::load_tensor(&bytes).unwrap().1);
    }
    found
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let model = PathBuf::from(
        args.first()
            .expect("usage: onnx_model MODEL.onnx [options]"),
    );
    let device = Device::open(&flag("--device").unwrap_or("cpu".into())).unwrap();
    let data = flag("--data")
        .map(PathBuf::from)
        .unwrap_or_else(|| model.parent().unwrap().join("test_data_set_0"));
    let runs: usize = flag("--runs").map_or(5, |r| r.parse().unwrap());

    let t = Instant::now();
    let graph = Graph::load_onnx(&model).unwrap();
    let inputs = tensors(&data, "input");
    let expected = tensors(&data, "output");
    let shapes: Vec<&[usize]> = inputs.iter().map(|c| c.shape.as_slice()).collect();
    let mut g = graph.specialize(&shapes).unwrap();
    println!(
        "{}: opset {}, {} nodes, {} after folding constants ({:.0} ms)",
        model.display(),
        graph.opset,
        graph.nodes.len(),
        g.nodes.len(),
        t.elapsed().as_secs_f64() * 1e3
    );
    if !args.iter().any(|a| a == "--raw") {
        let r = g.optimize();
        println!("optimized: {r:?}");
    }
    println!("operators: {:?}", g.op_counts());
    let file = flag("--tflite");
    if file.is_some() || args.iter().any(|a| a == "--calibrate") {
        let xs = inputs.iter().map(Const::to_tensor);
        g.calibrate(&[xs.collect()]).unwrap();
    }
    if let Some(file) = file {
        std::fs::write(&file, g.to_tflite().unwrap()).unwrap();
        println!("{file} written");
    }

    let t = Instant::now();
    let session = if args.iter().any(|a| a == "--node-by-node") {
        Session::node_by_node(&g, &device)
    } else {
        Session::new(&g, &device)
    }
    .unwrap();
    println!(
        "{}: {} compiled programs, {} nodes outside them {:?} (prepared in {:.0} ms)",
        device.name(),
        session.programs(),
        session.host_nodes(),
        session.host_ops(),
        t.elapsed().as_secs_f64() * 1e3
    );
    let xs: Vec<Tensor> = inputs.iter().map(Const::to_tensor).collect();
    let mut times = Vec::new();
    let mut outs = Vec::new();
    for _ in 0..runs.max(1) {
        let t = Instant::now();
        outs = session.run(&xs).unwrap();
        let _ = outs[0].to_vec();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let first = times[0];
    times.sort_by(f64::total_cmp);
    println!(
        "run: first {first:.2} ms, median {:.2} ms over {} runs",
        times[times.len() / 2],
        times.len()
    );
    for (i, (o, want)) in outs.iter().zip(&expected).enumerate() {
        let (got, want_v) = (o.to_vec(), want.floats());
        assert_eq!(o.shape(), want.shape.as_slice(), "output {i} shape");
        let max_err = got
            .iter()
            .zip(&want_v)
            .map(|(a, b)| (a - b).abs())
            // `f32::max` would skip a NaN.
            .fold(0f32, |m, e| {
                if e.is_nan() || m.is_nan() {
                    f32::NAN
                } else {
                    m.max(e)
                }
            });
        let scale = want_v.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|p| p.0)
        };
        println!(
            "output {i} {:?}: max error {max_err:.3e} (values up to {scale:.3}), argmax {:?} vs {:?}",
            o.shape(),
            argmax(&got),
            argmax(&want_v)
        );
    }
}
