//! Trains the network of examples/embedded, small enough for a microcontroller.
//!
//! cargo run --release --example mnist_small -- [data dir] [weights file]
//!
//! It writes `tests/data/mnist_small.safetensors`; `scripts/gen_embedded_fixtures.py` then computes
//! what PyTorch gets with those weights.

use forja::nn::Module;
use forja::optim::AdamW;
use forja::{Device, Rng, io, no_grad};
use std::path::Path;

#[allow(dead_code)]
#[path = "embedded/src/mnist.rs"]
mod mnist;
use mnist::{PIXELS, Small, input, largest};

fn read(dir: &Path, name: &str) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
    let images = std::fs::read(dir.join(format!("{name}-images-idx3-ubyte")))?;
    let labels = std::fs::read(dir.join(format!("{name}-labels-idx1-ubyte")))?;
    Ok((images[16..].to_vec(), labels[8..].to_vec()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = |i: usize, default: &str| std::env::args().nth(i).unwrap_or(default.into());
    let dir = arg(1, "data/mnist");
    let ((images, labels), (test_images, test_labels)) =
        (read(dir.as_ref(), "train")?, read(dir.as_ref(), "t10k")?);
    let d = Device::cpu();
    let mut rng = Rng::new(42);
    let model = Small::new(&mut rng, &d);
    let mut opt = AdamW::new(model.params(), 2e-3, 1e-2);
    let mut order: Vec<usize> = (0..labels.len()).collect();
    for epoch in 1..=6 {
        if epoch == 5 {
            opt.lr /= 5.0;
        }
        rng.shuffle(&mut order);
        for batch in order.chunks(128) {
            let x: Vec<u8> = batch
                .iter()
                .flat_map(|&i| &images[i * PIXELS..][..PIXELS])
                .copied()
                .collect();
            let y: Vec<u32> = batch.iter().map(|&i| labels[i] as u32).collect();
            let loss = model.forward(&input(&x, &d)).cross_entropy(&y);
            opt.step(&loss.backward());
        }
        let logits = no_grad(|| model.forward(&input(&test_images, &d))).to_vec();
        let right = logits
            .chunks(mnist::CLASSES)
            .zip(&test_labels)
            .filter(|(l, y)| largest(l) == **y as usize)
            .count();
        println!(
            "epoch {epoch}: test accuracy {:.2}%",
            100.0 * right as f64 / test_labels.len() as f64
        );
    }
    io::save_params(
        arg(2, "tests/data/mnist_small.safetensors"),
        &model.params(),
    )?;
    Ok(())
}
