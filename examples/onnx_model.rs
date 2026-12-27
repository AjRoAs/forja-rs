//! Runs a whole ONNX model and compares it with the expected outputs stored next to it, in the
//! layout of the ONNX model zoo (`test_data_set_N/input_K.pb`, `output_K.pb`).
//!
//! ```text
//! cargo run --release --example onnx_model -- MODEL.onnx [--device ID] [--data DIR]
//!     [--runs N] [--raw] [--node-by-node] [--calibrate] [--tflite FILE]
//!     [--blocks] [--limit MIB] [--compare ROUNDS]
//! ```
//!
//! `--device` also takes several: `cuda:0+cpu`, `20@cuda:0+cpu` or `auto` ([`Session::split`]).
//! `--blocks` lists the blocks that those 20 are, and `--limit` is the memory that the program may
//! use in each GPU ([`Device::limit_memory`]). `--compare` times it by turns with each of the
//! devices alone, and with a second copy of itself, which shows the noise.
//!
//! `--raw` skips [`Graph::optimize`]; `--node-by-node` keeps the device's graph engine out, so an
//! NPU computes only the products and the rest runs on the CPU. `--calibrate` takes the ranges for
//! 8 bits, which `coral:N` and `tflite` need, from the test input itself: enough to check the
//! arithmetic, not to measure a model. `--tflite` also writes the model in 8 bits to a file.

use forja::graph::{Const, Graph, Session};
use forja::placement::Devices;
use forja::{Error, Rng, Tensor, attempt};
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
    let devices = Devices::parse(&flag("--device").unwrap_or("cpu".into())).unwrap();
    let limit = flag("--limit").map(|mib| mib.parse::<u64>().unwrap() << 20);
    devices.iter().for_each(|d| {
        d.limit_memory(limit);
    });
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

    if args.iter().any(|a| a == "--blocks") {
        for (i, b) in g.blocks().iter().enumerate() {
            let first = &g.nodes[b.nodes.start];
            println!(
                "block {i}: nodes {:?} from {} {}, {:.2} MiB of weights, {:.1} KiB from the one before",
                b.nodes,
                first.op,
                first.name,
                b.weights as f64 / (1 << 20) as f64,
                b.crosses as f64 / 1024.0
            );
        }
    }

    let t = Instant::now();
    let session = if args.iter().any(|a| a == "--node-by-node") {
        Session::node_by_node(&g, devices.main())
    } else {
        Session::split(&g, &devices)
    }
    .unwrap();
    for t in session.measured() {
        println!(
            "{}: whole {:?}, blocks {:?}",
            t.device.name(),
            t.whole,
            t.blocks
        );
    }
    for p in session.parts() {
        println!(
            "blocks {:?}, nodes {:?} on {}",
            p.blocks,
            p.nodes,
            p.device.name()
        );
    }
    println!(
        "{} compiled programs, {} nodes outside them {:?} (prepared in {:.0} ms)",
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
        "run: first {first:.2} ms, best {:.3}, median {:.3} ms over {} runs",
        times[0],
        times[times.len() / 2],
        times.len()
    );
    if let Some(rounds) = flag("--compare") {
        compare(&g, &devices, &session, &xs, rounds.parse().unwrap());
    }
    for d in devices.iter() {
        if let Some(m) = d.memory_usage() {
            let mib = |b: u64| b as f64 / (1 << 20) as f64;
            println!(
                "{}: {:.1} MiB in use, {:.1} at most",
                d.name(),
                mib(m.used),
                mib(m.peak)
            );
        }
    }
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

fn compare(g: &Graph, devices: &Devices, session: &Session, xs: &[Tensor], rounds: usize) {
    let mut all = Vec::new();
    for d in devices.iter() {
        // One without room is left out.
        let alone = attempt(|| {
            let s = Session::new(g, d)?;
            s.run(xs)?.iter().for_each(|o| drop(o.to_bytes()));
            Ok::<_, Error>(s)
        });
        match alone.and_then(|r| r) {
            Ok(s) => all.push((format!("{} alone", d.name()), s)),
            Err(e) => println!("{} alone: {e}", d.name()),
        }
    }
    let one = session.parts().len() == 1;
    let copy = one.then(|| Session::new(g, &session.parts()[0].device).unwrap());
    let mut turns: Vec<(&str, &Session, Vec<f64>)> = vec![("chosen", session, Vec::new())];
    turns.extend(copy.iter().map(|s| ("the same again", s, Vec::new())));
    turns.extend(all.iter().map(|(n, s)| (n.as_str(), s, Vec::new())));
    // In a random order: what ran just before changes the time of the next.
    let mut rng = Rng::new(1);
    let mut order: Vec<usize> = (0..turns.len()).collect();
    for _ in 0..rounds {
        rng.shuffle(&mut order);
        for &i in &order {
            let (_, s, times) = &mut turns[i];
            let t = Instant::now();
            s.run(xs).unwrap().iter().for_each(|o| drop(o.to_bytes()));
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let first = turns[0].2.clone();
    for (name, _, times) in &turns {
        let median = |v: &[f64]| {
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let ratios: Vec<f64> = first.iter().zip(times).map(|(a, b)| a / b).collect();
        println!(
            "{name}: {:.2} ms at best, median {:.2}; the chosen one takes {:.3} of it",
            times.iter().copied().fold(f64::INFINITY, f64::min),
            median(times),
            median(&ratios)
        );
    }
}
