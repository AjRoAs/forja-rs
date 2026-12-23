//! Runs a digit classifier in 8 bits on a Coral Edge TPU and compares it with the `f32` model on
//! the CPU: the check to run on a machine with the accelerator.
//!
//! ```text
//! cargo run --release --example coral -- [--device coral:0] [--images 1000] [--mnist DIR]
//!     [--export FILE.tflite] [--compiled FILE_edgetpu.tflite]
//! ```
//!
//! The model is mnist-12 of the ONNX model zoo, from `tests/data`. The MNIST folder (default
//! `data/mnist`) holds the decompressed idx files: training images set the ranges of every value
//! and test images measure the result. `--device tflite` runs the same model in 8 bits on the CPU.
//!
//! Where Google's compiler does not run, such as a Raspberry Pi, `--export` writes the model to
//! compile on a PC with `edgetpu_compiler`, and `--compiled` runs the file it returns.

use forja::backend::coral::{Model, devices};
use forja::graph::{Graph, Session};
use forja::{Device, Tensor};
use std::path::Path;
use std::time::Instant;

const SIZE: usize = 28 * 28;

/// From an image to its ten scores.
type Classify = Box<dyn FnMut(&Tensor) -> forja::Result<Vec<f32>>>;

fn read(dir: &Path, name: &str, header: usize) -> Result<Vec<u8>, String> {
    let path = dir.join(name);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes.get(header..).ok_or("file too short")?.to_vec())
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let dir = flag("--mnist").unwrap_or("data/mnist".into());
    let count: usize = flag("--images").map_or(Ok(1000), |n| n.parse())?;
    let train = read(Path::new(&dir), "train-images-idx3-ubyte", 16)?;
    let test = read(Path::new(&dir), "t10k-images-idx3-ubyte", 16)?;
    let labels = read(Path::new(&dir), "t10k-labels-idx1-ubyte", 8)?;
    let cpu = Device::cpu();
    let image = |pixels: &[u8]| {
        Tensor::from_vec(
            pixels.iter().map(|&p| p as f32).collect(),
            &[1, 1, 28, 28],
            &cpu,
        )
    };

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/mnist-12/model.onnx");
    let mut g = Graph::load_onnx(path)?
        .specialize(&[&[1, 1, 28, 28]])?
        .optimized();
    let samples: Vec<Vec<Tensor>> = train
        .chunks(SIZE)
        .take(200)
        .map(|p| vec![image(p)])
        .collect();
    g.calibrate(&samples)?;
    if let Some(file) = flag("--export") {
        std::fs::write(&file, g.to_tflite()?)?;
        println!("{file} written: compile it with edgetpu_compiler {file}");
        return Ok(());
    }

    let mut run: Classify = match flag("--compiled") {
        Some(file) => {
            let found = devices();
            let tpu = found.first().ok_or("no Edge TPU found")?;
            println!("{file} on {}", tpu.name());
            let mut m = Model::load(std::fs::read(file)?, Some(tpu))?;
            Box::new(move |x| Ok(m.run(&[&x.to_vec()])?.remove(0)))
        }
        None => {
            let device = Device::open(&flag("--device").unwrap_or("coral:0".into()))?;
            let t = Instant::now();
            let s = Session::new(&g, &device)?;
            println!(
                "{}: {} programs, {} nodes left out {:?}, prepared in {:.0} ms",
                device.name(),
                s.programs(),
                s.host_nodes(),
                s.host_ops(),
                t.elapsed().as_secs_f64() * 1e3
            );
            Box::new(move |x| Ok(s.run(std::slice::from_ref(x))?[0].to_vec()))
        }
    };
    let float = Session::new(&g, &cpu)?;
    let (mut hits, mut agree, mut worst, mut largest) = ([0; 2], 0, 0f32, 0f32);
    let mut times = Vec::new();
    let count = count.min(labels.len());
    for (p, &label) in test.chunks(SIZE).zip(&labels).take(count) {
        let x = image(p);
        let want = float.run(std::slice::from_ref(&x))?[0].to_vec();
        let t = Instant::now();
        let got = run(&x)?;
        times.push(t.elapsed().as_secs_f64() * 1e3);
        hits[0] += (argmax(&want) == label as usize) as usize;
        hits[1] += (argmax(&got) == label as usize) as usize;
        agree += (argmax(&want) == argmax(&got)) as usize;
        for (a, b) in got.iter().zip(&want) {
            worst = worst.max((a - b).abs());
            largest = largest.max(b.abs());
        }
    }
    times.sort_by(f64::total_cmp);
    let share = |n: usize| 100.0 * n as f64 / count as f64;
    println!(
        "accuracy over {count} images: {:.2} % in f32, {:.2} % in 8 bits",
        share(hits[0]),
        share(hits[1])
    );
    println!(
        "same digit in {:.2} %; largest error {:.2} % of the largest score",
        share(agree),
        100.0 * worst / largest
    );
    println!("median time per image: {:.3} ms", times[times.len() / 2]);
    Ok(())
}
