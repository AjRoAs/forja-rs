//! Where the time of a training step goes, by layer and by kernel.
//!
//! cargo run --release --example profile -- [mnist|transformer] [device] [--save FILE] [--against FILE]
//!
//! `mnist` is the network of examples/mnist and `transformer` four encoder layers of width 256 over
//! 128 positions. Both train on random data, which takes the same time as real data. `--save`
//! keeps the report as JSON, and `--against` compares with one kept before.

#[allow(dead_code)]
#[path = "mnist/model.rs"]
mod model;

use forja::nn::{Module, TransformerConfig, TransformerEncoder};
use forja::optim::AdamW;
use forja::profile::{Profile, Report};
use forja::{Device, Rng, Tensor};

const STEPS: usize = 10;

/// The report of some training steps.
fn train(
    model: &dyn Module,
    device: &Device,
    loss: impl Fn(&Tensor) -> Tensor,
    x: &[usize],
) -> forja::Result<Report> {
    let x = Tensor::randn(x, &mut Rng::new(1), device);
    let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);
    let mut report = Profile::new(device).model(model).measure(|| {
        for _ in 0..STEPS {
            let grads = loss(&model.forward(&x)).backward();
            opt.step(&grads);
        }
    })?;
    report.device += &format!(", {STEPS} steps");
    Ok(report)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut file = |name: &str| {
        let i = args.iter().position(|a| a == name)?;
        let path = args.get(i + 1).cloned();
        args.drain(i..(i + 2).min(args.len()));
        path
    };
    let (save, against) = (file("--save"), file("--against"));
    let what = args.first().map_or("mnist", String::as_str);
    let device = Device::open(args.get(1).map_or("best", String::as_str))?;
    let mut rng = Rng::new(0);
    let report = match what {
        "mnist" => {
            let labels: Vec<u32> = (0..128).map(|i| i % 10).collect();
            let loss = |y: &Tensor| y.cross_entropy(&labels);
            train(
                &model::Cnn::new(&mut rng, &device),
                &device,
                loss,
                &[128, 1, 28, 28],
            )?
        }
        "transformer" => {
            let config = TransformerConfig::new(256, 8, 4, 1024);
            let model = TransformerEncoder::new(&config, &mut rng, &device);
            train(&model, &device, |y| y.square().mean(), &[16, 128, 256])?
        }
        other => return Err(format!("no model {other:?}: mnist or transformer").into()),
    };
    println!("{report}");
    if let Some(path) = against {
        println!("{}", report.compare(&Report::load(path)?));
    }
    if let Some(path) = save {
        report.save(path)?;
    }
    Ok(())
}
