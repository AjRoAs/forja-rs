//! Trains the CNN of `examples/mnist`, which writes its loop by hand, with a [`Training`].
//!
//! cargo run --release -p forja-train --features tui --example mnist -- [devices] [epochs]
//!     [data dir] [--run DIR]
//!
//! The data dir (default `data/mnist`) holds the four decompressed idx files. Several devices train
//! together: `cuda:0=3,hip:0=1` gives the first three quarters of each batch. The run folder
//! (default `runs/mnist`) gets logs and checkpoints; the same command continues a run that was
//! stopped with Ctrl-C or with `q` in the panel, or that has fewer epochs than asked.

use forja::nn::Module;
use forja::optim::AdamW;
use forja::parallel::DataParallel;
use forja::{Device, Rng, Tensor, io, loss};
use forja_data::DataLoader;
use forja_data::datasets::{MnistItem, read_mnist};
use forja_train::{
    Accuracy, ClassificationOutput, Evaluator, KeepBest, KeepLast, Learner, LearningRate, Loss,
    NoImprovement, Split, Start, Step, Training,
};
use std::path::Path;
use std::sync::Mutex;

#[allow(dead_code)]
#[path = "../../../examples/mnist/model.rs"]
mod model;
use model::Cnn;

/// A batch.
struct Digits {
    images: Tensor,
    labels: Tensor,
}

impl Step<Digits> for Cnn {
    type Output = ClassificationOutput;
    fn step(&self, batch: Digits) -> ClassificationOutput {
        let logits = self.forward(&batch.images);
        ClassificationOutput {
            loss: loss::CrossEntropy::default().forward(&logits, &batch.labels),
            logits,
            targets: batch.labels,
        }
    }
}

fn collate(items: Vec<MnistItem>, d: &Device) -> Digits {
    let n = items.len();
    let pixels = items.iter().flat_map(|i| &i.image);
    let pixels = pixels
        .map(|&p| (p as f32 / 255.0 - 0.1307) / 0.3081)
        .collect();
    let labels = items.iter().map(|i| i.label.into()).collect();
    Digits {
        images: Tensor::from_vec(pixels, &[n, 1, 28, 28], d),
        labels: Tensor::from_i32(labels, &[n], d),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let folder = match args.iter().position(|a| a == "--run") {
        Some(i) => {
            let folder = args.get(i + 1).ok_or("--run needs a folder")?.clone();
            args.drain(i..i + 2);
            folder
        }
        None => "runs/mnist".into(),
    };
    let arg = |i: usize, default: &'static str| args.get(i).map_or(default, String::as_str);
    let (mut devices, mut shares) = (Vec::new(), Vec::new());
    for part in arg(0, "best").split(',') {
        let (id, share) = part.split_once('=').unwrap_or((part, "1"));
        devices.push(Device::open(id)?);
        shares.push(share.parse()?);
    }
    let epochs = arg(1, "2").parse()?;
    let data = Path::new(arg(2, "data/mnist"));
    let read = |name: &str| {
        let file = |kind: &str| data.join(format!("{name}-{kind}-ubyte"));
        read_mnist(&file("images-idx3"), &file("labels-idx1"))
    };
    let loader = || DataLoader::builder(collate).batch_size(128).num_workers(2);

    let rng = Mutex::new(Rng::new(42));
    let model = DataParallel::new(&devices, |d| Cnn::new(&mut rng.lock().unwrap(), d));
    let optimizer = AdamW::new(model.params(), 1e-3, 1e-2);
    let mut learner = Learner::new(model, optimizer).shares(&shares);

    let training = Training::new(
        &folder,
        loader().shuffle(42).build(read("train")?),
        loader().build(read("t10k")?),
    )
    .label("MNIST")
    .epochs(epochs)
    .start(Start::Last)
    .metric(Loss::new())
    .metric(Accuracy::new())
    .metric_train(LearningRate::new())
    .checkpoints((KeepLast(2), KeepBest::new("Accuracy", Split::Valid)))
    .stop_when(NoImprovement::new("Loss", Split::Valid, 5));
    training.interrupter().on_ctrl_c()?;
    if training.run(&mut learner)?.stopped.is_none() {
        Evaluator::new()
            .directory(&folder)
            .metric(Accuracy::new())
            .run(
                learner.parallel_mut(),
                vec![("t10k", loader().build(read("t10k")?))],
            )?;
    }
    io::save_params(
        Path::new(&folder).join("model.safetensors"),
        &learner.model().params(),
    )?;
    Ok(())
}
