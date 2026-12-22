//! A kernel of a product's own, registered from outside forja and trained through.
//!
//! Usage: cargo run --release --example custom_kernel -- [DEVICE]   (default cpu)

mod swish;

use forja::custom;
use forja::{Device, Tensor};
use std::sync::Arc;
use swish::Swish;

fn main() {
    let id = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let dev = Device::open(&id).expect("device");
    // Registered once; anything that looks operators up by name, such as a graph importer, finds
    // it there.
    custom::register(Arc::new(Swish::new(1.702)));
    let op = custom::lookup("swish_beta").expect("registered");

    let x = Tensor::from_vec((0..12).map(|i| i as f32 / 3.0 - 2.0).collect(), &[3, 4], &dev).requires_grad();
    let y = Tensor::custom(op.clone(), &[&x]);
    let grads = y.sum().backward();

    let swish = Swish::new(1.702);
    let own = Tensor::launch(&swish.kernel, &[&x], &[1.702f32.to_bits()], x.shape(), forja::DType::F32);
    let reference = swish.composed(&x.detach());
    let diff = |a: &Tensor, b: &Tensor| {
        a.to_vec().iter().zip(b.to_vec()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
    };
    println!("device: {}", dev.name());
    println!("kernel ran on the device: {}", own.is_some());
    println!("max difference to the composed version: {:e}", diff(&y, &reference));
    let x2 = x.detach().requires_grad();
    let g2 = swish.composed(&x2).sum().backward();
    println!("max gradient difference: {:e}", diff(grads.get(&x).unwrap(), g2.get(&x2).unwrap()));
    println!("{} as {:?}", op.name(), y.to_vec().iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>());
}
