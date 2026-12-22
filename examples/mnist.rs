//! Trains a small CNN on MNIST and reports test accuracy.
//!
//! cargo run --release --example mnist -- [device] [epochs] [data dir]
//!
//! The data dir (default `data/mnist`) holds the four decompressed idx files.

use forja::nn::{Conv2d, Linear, Module, Param, scoped};
use forja::optim::AdamW;
use forja::{Device, Rng, Tensor, io, no_grad};
use std::path::Path;
use std::time::Instant;

struct Cnn {
    conv1: Conv2d,
    conv2: Conv2d,
    fc1: Linear,
    fc2: Linear,
}

impl Cnn {
    fn new(rng: &mut Rng, d: &Device) -> Cnn {
        Cnn {
            conv1: Conv2d::new(1, 16, 5, true, rng, d),
            conv2: Conv2d::new(16, 32, 5, true, rng, d),
            fc1: Linear::new(32 * 4 * 4, 128, true, rng, d),
            fc2: Linear::new(128, 10, true, rng, d),
        }
    }
}

impl Module for Cnn {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.conv1.forward(x).relu().max_pool2d(2, 2);
        let x = self.conv2.forward(&x).relu().max_pool2d(2, 2);
        let x = x.reshape(&[x.shape()[0], 32 * 4 * 4]);
        self.fc2.forward(&self.fc1.forward(&x).relu())
    }
    fn params(&self) -> Vec<(String, Param)> {
        [
            scoped("conv1", &self.conv1),
            scoped("conv2", &self.conv2),
            scoped("fc1", &self.fc1),
            scoped("fc2", &self.fc2),
        ]
        .concat()
    }
}

struct Split {
    images: Vec<u8>,
    labels: Vec<u8>,
}

impl Split {
    fn read(dir: &Path, name: &str) -> Result<Split, Box<dyn std::error::Error>> {
        let open = |file: String| {
            std::fs::read(dir.join(&file)).map_err(|e| format!("{}: {e}", dir.join(file).display()))
        };
        let images = open(format!("{name}-images-idx3-ubyte"))?;
        let labels = open(format!("{name}-labels-idx1-ubyte"))?;
        if images.len() != 16 + (labels.len().saturating_sub(8)) * 784 {
            return Err(format!("{name}: image and label files do not match").into());
        }
        Ok(Split {
            images: images[16..].to_vec(),
            labels: labels[8..].to_vec(),
        })
    }

    fn batch(&self, idx: &[usize], d: &Device) -> (Tensor, Vec<u32>) {
        let px = idx
            .iter()
            .flat_map(|&i| &self.images[i * 784..][..784])
            .map(|&p| (p as f32 / 255.0 - 0.1307) / 0.3081);
        let x = Tensor::from_vec(px.collect(), &[idx.len(), 1, 28, 28], d);
        (x, idx.iter().map(|&i| self.labels[i] as u32).collect())
    }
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg =
        |i: usize, default: &'static str| args.get(i).map_or(default, String::as_str).to_string();
    let device = Device::parse(&arg(0, "best"))?;
    let epochs: usize = arg(1, "2").parse()?;
    let dir = arg(2, "data/mnist");
    let (train, test) = (
        Split::read(Path::new(&dir), "train")?,
        Split::read(Path::new(&dir), "t10k")?,
    );

    let mut rng = Rng::new(42);
    let model = Cnn::new(&mut rng, &device);
    let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);
    println!("{device:?}, {} training images", train.labels.len());
    for epoch in 1..=epochs {
        let start = Instant::now();
        let mut order: Vec<usize> = (0..train.labels.len()).collect();
        rng.shuffle(&mut order);
        let mut last = 0.0;
        for (i, idx) in order.chunks(128).enumerate() {
            let (x, y) = train.batch(idx, &device);
            let loss = model.forward(&x).cross_entropy(&y);
            opt.step(&loss.backward());
            if i % 100 == 0 {
                last = loss.item();
            }
        }
        let secs = start.elapsed().as_secs_f64();
        println!(
            "epoch {epoch}: loss {last:.4}, test accuracy {:.2}%, {secs:.1} s",
            100.0 * accuracy(&model, &test, &device)
        );
    }
    io::save_params("data/mnist.safetensors", &model.params())?;
    Ok(())
}
