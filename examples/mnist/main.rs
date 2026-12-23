//! Trains a small CNN on MNIST and reports test accuracy.
//!
//! cargo run --release --example mnist -- [devices] [epochs] [data dir] [--checkpoint FILE]
//!
//! The data dir (default `data/mnist`) holds the four decompressed idx files.
//!
//! Several devices, separated by commas, train together, each on a share of every batch:
//! `cuda:0=3,hip:0=1` gives the first three quarters. With `--checkpoint`, the run saves the
//! model, the optimizer and the generator there after every epoch, and continues from that file
//! if it exists.

use forja::nn::Module;
use forja::optim::AdamW;
use forja::parallel::DataParallel;
use forja::{Device, Rng, io, no_grad};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

mod model;
use model::{Cnn, Split};

fn read(dir: &Path, name: &str) -> Result<Split, Box<dyn std::error::Error>> {
    let open = |file: String| {
        std::fs::read(dir.join(&file)).map_err(|e| format!("{}: {e}", dir.join(file).display()))
    };
    let images = open(format!("{name}-images-idx3-ubyte"))?;
    let labels = open(format!("{name}-labels-idx1-ubyte"))?;
    Split::new(&images, &labels).map_err(|e| format!("{name}: {e}").into())
}

fn accuracy(model: &Cnn, data: &Split, d: &Device) -> f64 {
    let all: Vec<usize> = (0..data.labels.len()).collect();
    let hits: usize = no_grad(|| {
        all.chunks(500)
            .map(|idx| {
                let (x, y) = data.batch(idx, d);
                model
                    .forward(&x)
                    .argmax()
                    .iter()
                    .zip(&y)
                    .filter(|(p, y)| **p == **y as usize)
                    .count()
            })
            .sum()
    });
    hits as f64 / all.len() as f64
}

/// Splits `n` samples in proportion to `weights`.
fn shares(n: usize, weights: &[usize]) -> Vec<(usize, usize)> {
    let total: usize = weights.iter().sum();
    let mut start = 0;
    (weights.iter().enumerate())
        .map(|(i, w)| {
            let end = if i + 1 == weights.len() {
                n
            } else {
                start + n * w / total
            };
            let share = (start, end - start);
            start = end;
            share
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let checkpoint = match args.iter().position(|a| a == "--checkpoint") {
        Some(i) => {
            let path = args.get(i + 1).ok_or("--checkpoint needs a file")?.clone();
            args.drain(i..i + 2);
            Some(path)
        }
        None => None,
    };
    let arg =
        |i: usize, default: &'static str| args.get(i).map_or(default, String::as_str).to_string();
    let mut devices = Vec::new();
    let mut weights = Vec::new();
    for part in arg(0, "best").split(',') {
        let (id, weight) = part.split_once('=').unwrap_or((part, "1"));
        devices.push(Device::open(id)?);
        weights.push(weight.parse::<usize>()?);
    }
    let epochs: usize = arg(1, "2").parse()?;
    let dir = arg(2, "data/mnist");
    let (train, test) = (
        read(Path::new(&dir), "train")?,
        read(Path::new(&dir), "t10k")?,
    );

    let rng = Mutex::new(Rng::new(42));
    let dp = DataParallel::new(&devices, |d| Cnn::new(&mut rng.lock().unwrap(), d));
    let mut rng = rng.into_inner().unwrap();
    let mut opt = AdamW::new(dp.params(), 1e-3, 1e-2);
    let mut first_epoch = 1;
    if let Some(path) = checkpoint.as_ref().filter(|p| Path::new(p).exists()) {
        let meta = io::load_checkpoint(path, &dp.params(), &mut opt)?;
        dp.sync();
        rng = Rng::new(meta["rng"].parse()?);
        first_epoch = meta["epoch"].parse::<usize>()? + 1;
        println!("resuming {path} after epoch {}", first_epoch - 1);
    }
    println!("{devices:?}, {} training images", train.labels.len());
    for epoch in first_epoch..=epochs {
        let start = Instant::now();
        let mut order: Vec<usize> = (0..train.labels.len()).collect();
        rng.shuffle(&mut order);
        let mut last = 0.0;
        for (i, idx) in order.chunks(128).enumerate() {
            let parts = shares(idx.len(), &weights);
            let (loss, grads) = dp.backward(|r, model, d| {
                let (start, len) = parts[r];
                let (x, y) = train.batch(&idx[start..start + len], d);
                (model.forward(&x).cross_entropy(&y), len)
            });
            opt.step(&grads);
            dp.sync();
            if i % 100 == 0 {
                last = loss.item();
            }
        }
        let secs = start.elapsed().as_secs_f64();
        println!(
            "epoch {epoch}: loss {last:.4}, test accuracy {:.2}%, {secs:.1} s",
            100.0 * accuracy(dp.model(), &test, &devices[0])
        );
        if let Some(path) = &checkpoint {
            let meta = BTreeMap::from([
                ("epoch".to_string(), epoch.to_string()),
                ("rng".to_string(), rng.state().to_string()),
            ]);
            io::save_checkpoint(path, &dp.params(), &opt, &meta)?;
        }
    }
    io::save_params("data/mnist.safetensors", &dp.params())?;
    Ok(())
}
