//! Times single operations. Usage: cargo run --release --example bench -- [device]...

use forja::{DType, Device, Rng, Tensor};
use std::time::Instant;

/// Best of 7 in milliseconds after two warm-up runs. Reading one element back waits for the device.
fn time(f: impl Fn() -> Tensor) -> f64 {
    let run = || {
        let start = Instant::now();
        let y = f();
        y.reshape(&[y.len()]).narrow(0, 0, 1).item();
        start.elapsed().as_secs_f64() * 1e3
    };
    (0..2).for_each(|_| {
        run();
    });
    (0..7).map(|_| run()).fold(f64::MAX, f64::min)
}

fn main() -> Result<(), forja::Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let names = if args.is_empty() {
        vec!["cpu".to_string()]
    } else {
        args
    };
    for name in names {
        let d = Device::open(&name)?;
        let mut rng = Rng::new(0);
        println!("{d:?}");
        for n in [256, 1024, 2048] {
            let (a, b) = (
                Tensor::randn(&[n, n], &mut rng, &d),
                Tensor::randn(&[n, n], &mut rng, &d),
            );
            let ms = time(|| a.matmul(&b));
            println!(
                "  matmul {n}x{n}: {ms:.2} ms, {:.0} GFLOP/s",
                2.0 * (n as f64).powi(3) / ms / 1e6
            );
        }
        let (a, b) = (
            Tensor::randn(&[25, 73728], &mut rng, &d),
            Tensor::randn(&[73728, 16], &mut rng, &d),
        );
        println!("  matmul 25x73728x16: {:.2} ms", time(|| a.matmul(&b)));
        let (a, b) = (
            Tensor::randn(&[4_000_000], &mut rng, &d),
            Tensor::randn(&[4_000_000], &mut rng, &d),
        );
        println!("  add 4M: {:.2} ms", time(|| &a + &b));
        println!("  exp 4M: {:.2} ms", time(|| a.exp()));
        let (x, w) = (
            Tensor::randn(&[16, 32, 56, 56], &mut rng, &d),
            Tensor::randn(&[64, 32, 3, 3], &mut rng, &d),
        );
        println!(
            "  conv2d 16x32x56x56, 64 3x3 filters: {:.2} ms",
            time(|| x.conv2d(&w, 1, 1))
        );
        let (x, w) = (x.requires_grad(), w.requires_grad());
        println!(
            "  conv2d with both gradients: {:.2} ms",
            time(|| x.conv2d(&w, 1, 1).sum().backward().get(&x).unwrap().clone())
        );
        println!(
            "  max_pool2d 2x2 with gradient: {:.2} ms",
            time(|| x.max_pool2d(2, 2).sum().backward().get(&x).unwrap().clone())
        );
        let x = Tensor::randn(&[64, 256, 256], &mut rng, &d);
        println!("  softmax 64x256x256: {:.2} ms", time(|| x.softmax(-1)));
        // A layer of a large model: one token at a time, and a prompt of 256.
        let w = Tensor::randn(&[4096, 4096], &mut rng, &d);
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Q2K,
            DType::Q3K,
            DType::IQ4_NL,
            DType::IQ4_XS,
            DType::MXFP4,
            DType::TQ1_0,
            DType::TQ2_0,
        ] {
            let w = w.to_dtype(dtype);
            let ms = [1, 4, 16, 32, 64, 256].map(|m| {
                let x = Tensor::randn(&[m, 4096], &mut rng, &d);
                format!("{:.2}", time(|| x.matmul_t(&w)))
            });
            let ms = ms.join(", ");
            println!("  4096x4096 {dtype:?} weights by 1, 4, 16, 32, 64, 256 rows: {ms} ms");
        }
    }
    Ok(())
}
