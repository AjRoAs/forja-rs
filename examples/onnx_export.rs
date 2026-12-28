//! Writes models made with forja's layers as ONNX files, with inputs and the outputs that forja gives, for
//! `scripts/check_onnx_export.py` to run them in onnxruntime:
//!
//! ```text
//! cargo run --release --example onnx_export -- DIR
//! cargo run --release --example onnx_export -- --again MODELS DIR
//! python scripts/check_onnx_export.py DIR [MODELS]
//! ```
//!
//! With `--again` it reads every `NAME/model.onnx` of MODELS, such as the operator tests of
//! `scripts/onnx_node_tests.py`, and saves it as `DIR/NAME/model.onnx`.

use forja::graph::{Capture, Graph};
use forja::nn::{BatchNorm, Conv2d, Embedding, LayerNorm, Linear, Lstm, Module, Param, TransformerBlock};
use forja::{DType, Device, Rng, Tensor, io, no_grad};
use std::path::Path;

/// Weights of a layer with the name it has in the model.
fn named(name: &str, m: &dyn Module) -> Vec<(String, Param)> {
    m.params().into_iter().map(|(n, p)| (format!("{name}.{n}"), p)).collect()
}

/// Saves the model for any batch, and its results with batches of 1, 3 and 4 rows.
fn export(dir: &Path, name: &str, x: &dyn Fn(usize) -> Tensor, weights: &[(String, Param)], f: &dyn Fn(&Tensor) -> Tensor) {
    let dir = dir.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let capture = Capture::new().inputs(&["x"]).outputs(&["y"]).weights(weights);
    let run = |x: &[Tensor]| vec![f(&x[0])];
    let any = capture.clone().any_batch().run(&[x(2)], run).unwrap();
    any.save_onnx(dir.join("model.onnx")).unwrap();
    // The other ways to write it: for one size, simplified, and with the weights apart.
    let fixed = capture.run(&[x(4)], run).unwrap();
    fixed.optimized().save_onnx(dir.join("fixed.onnx")).unwrap();
    any.save_onnx_with(dir.join("apart.onnx"), 0).unwrap();
    for rows in [1, 3, 4] {
        let x = x(rows);
        let y = no_grad(|| f(&x));
        let tensors = [("x".to_string(), x), ("y".to_string(), y)].into();
        io::save(dir.join(format!("{rows}.safetensors")), &tensors).unwrap();
    }
    println!("{name}: {:?}", any.op_counts());
}

fn again(from: &Path, to: &Path) {
    let (mut saved, mut refused) = (0, 0);
    let mut names: Vec<_> = std::fs::read_dir(from).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    for name in names {
        let model = from.join(&name).join("model.onnx");
        if !model.exists() {
            continue;
        }
        let bytes = Graph::load_onnx(&model).and_then(|g| g.to_onnx_bytes());
        match bytes {
            Ok(bytes) => {
                std::fs::create_dir_all(to.join(&name)).unwrap();
                std::fs::write(to.join(&name).join("model.onnx"), bytes).unwrap();
                saved += 1;
            }
            Err(e) => {
                println!("{}: {e}", name.display());
                refused += 1;
            }
        }
    }
    println!("saved {saved}, refused {refused}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args[0] == "--again" {
        return again(Path::new(&args[1]), Path::new(&args[2]));
    }
    let dir = Path::new(&args[0]);
    let (d, mut rng) = (Device::capture(), Rng::new(1));
    let noise = |shape: &[usize]| Tensor::randn(shape, &mut Rng::new(shape[0] as u64), &d);

    let conv: Vec<_> = [(3, 8), (8, 8), (8, 8)].iter().map(|&(i, o)| Conv2d::new(i, o, 3, true, &mut rng, &d)).collect();
    let mut norm = BatchNorm::new(8, &d);
    norm.training = false;
    norm.running_var.set(&Tensor::full(2.0, &[8], &d));
    let head = Linear::new(8, 4, true, &mut rng, &d);
    let mut weights = [named("norm", &norm), named("head", &head)].concat();
    for (i, c) in conv.iter().enumerate() {
        weights.extend(named(&format!("conv{i}"), c));
    }
    export(dir, "convolutions", &|n| noise(&[n, 3, 16, 16]), &weights, &|x| {
        let around = [(0, 0), (0, 0), (1, 1), (1, 1)];
        let y = conv[0].forward(&x.pad(&around)).relu();
        let z = norm.forward(&conv[1].forward(&y.pad(&around)));
        let z = (&z + &y).relu().max_pool2d(2, 2);
        let z = conv[2].forward(&z).sigmoid();
        head.forward(&z.reshape(&[x.shape()[0], 8, 36]).mean_axis(2).reshape(&[x.shape()[0], 8]))
    });

    let table = Embedding::new(50, 32, &mut rng, &d);
    let blocks: Vec<_> = (0..2).map(|_| TransformerBlock::new(32, 4, true, &mut rng, &d)).collect();
    let (norm, head) = (LayerNorm::new(32, &d), Linear::new(32, 50, true, &mut rng, &d));
    let mut weights = [named("table", &table), named("norm", &norm), named("head", &head)].concat();
    for (i, b) in blocks.iter().enumerate() {
        weights.extend(named(&format!("block{i}"), b));
    }
    // Text comes as 64-bit integers in the models of others.
    let text = |n: usize| {
        let ids = (0..n * 6).map(|i| (i * i * 7 + n) as i64 % 50).collect();
        Tensor::from_i64(ids, &[n, 6], &d)
    };
    export(dir, "transformer", &text, &weights, &|x| {
        let y = blocks.iter().fold(table.lookup(&x.to_dtype(DType::I32)), |y, b| b.forward(&y));
        head.forward(&norm.forward(&y))
    });

    let lstm = Lstm::new(5, 12, 2, true, &mut rng, &d);
    let head = Linear::new(24, 3, true, &mut rng, &d);
    let weights = [named("lstm", &lstm), named("head", &head)].concat();
    export(dir, "lstm", &|n| noise(&[n, 7, 5]), &weights, &|x| head.forward(&lstm.run(x).0));
}
