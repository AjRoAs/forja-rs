//! What a [`Training`] costs over the loop by hand, with the same model, data and steps.
//!
//! cargo run --release -p forja-train --example overhead -- [device] [rounds] [data dir]
//!
//! For each model it times an epoch of four loops, one after another in every round, so that other
//! programs disturb them all alike:
//!
//! - `by hand`: loader, forward, backward and optimizer, reading the loss every 100 batches.
//! - `learner`: the same through [`Learner::step`].
//! - `training`: a [`Training`] without metrics, with its logs.
//! - `metrics`: with the loss, the accuracy and the rate of every batch.
//!
//! It prints the best time of each loop, what each batch costs over the loop by hand from those
//! times (other programs can only add time), and the median over the rounds of its time divided by
//! that of the loop by hand in the same round. On a loaded machine ask for many rounds.

use forja::nn::{Linear, Module, ModuleExt};
use forja::optim::AdamW;
use forja::{Device, Rng, Tensor, loss};
use forja_data::datasets::{MnistItem, read_mnist};
use forja_data::{DataLoader, InMemory};
use forja_train::{
    Accuracy, ClassificationOutput, Learner, LearningRate, Loss, Start, Step, Training,
};
use std::path::Path;
use std::time::Instant;

#[allow(dead_code)]
#[path = "../../../examples/mnist/model.rs"]
mod model;

struct Digits {
    images: Tensor,
    labels: Tensor,
}

/// Any model of images, so that both take the same path.
struct Net<M> {
    model: M,
}

impl<M: Module> Module for Net<M> {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.model.forward(x)
    }
    forja::submodules!(model);
}

impl<M: Module> Step<Digits> for Net<M> {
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

/// So small that nearly all its time is overhead.
struct Tiny {
    linear: Linear,
}

impl Module for Tiny {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.linear.forward(&x.reshape(&[x.shape()[0], 784]))
    }
    forja::submodules!(linear);
}

type Loader = DataLoader<MnistItem, Digits>;

fn loader(items: &[MnistItem], batch: usize, device: &Device) -> Loader {
    let collate = |items: Vec<MnistItem>, d: &Device| {
        let n = items.len();
        let pixels = items
            .iter()
            .flat_map(|i| &i.image)
            .map(|&p| p as f32 / 255.0);
        let labels = items.iter().map(|i| i.label.into()).collect();
        Digits {
            images: Tensor::from_vec(pixels.collect(), &[n, 1, 28, 28], d),
            labels: Tensor::from_i32(labels, &[n], d),
        }
    };
    let loader = DataLoader::builder(collate)
        .batch_size(batch)
        .shuffle(1)
        .num_workers(2);
    loader.device(device).build(InMemory::new(items.to_vec()))
}

const LOOPS: [&str; 4] = ["by hand", "learner", "training", "metrics"];

fn epoch<M: Module + Sync>(
    kind: usize,
    build: &dyn Fn() -> M,
    items: &[MnistItem],
    batch: usize,
    d: &Device,
) -> f64 {
    let mut model = Net { model: build() };
    model.train();
    let optimizer = AdamW::new(model.params(), 1e-3, 1e-2);
    let data = loader(items, batch, d);
    if kind == 0 {
        let mut optimizer = optimizer;
        let start = Instant::now();
        for (i, batch) in data.iter().enumerate() {
            let output = model.step(batch.unwrap());
            optimizer.step(&output.loss.backward());
            if i % 100 == 0 {
                output.loss.item();
            }
        }
        model.params()[0].1.get().sum().item();
        return start.elapsed().as_secs_f64();
    }
    let mut learner = Learner::new(model, optimizer);
    if kind == 1 {
        let start = Instant::now();
        for (i, batch) in data.iter().enumerate() {
            let output = learner.step(batch.unwrap()).unwrap();
            if i % 100 == 0 {
                output.loss.item();
            }
        }
        learner.model().params()[0].1.get().sum().item();
        return start.elapsed().as_secs_f64();
    }
    let folder = std::env::temp_dir().join(format!("forja-overhead-{}", std::process::id()));
    let mut run = Training::new(&folder, data, loader(&[], batch, d))
        .start(Start::Overwrite)
        .quiet();
    if kind == 3 {
        run = run
            .metric(Loss::new())
            .metric(Accuracy::new())
            .metric_train(LearningRate::new());
    }
    let start = Instant::now();
    run.run(&mut learner).unwrap();
    learner.model().params()[0].1.get().sum().item();
    let seconds = start.elapsed().as_secs_f64();
    std::fs::remove_dir_all(folder).unwrap();
    seconds
}

fn compare<M: Module + Sync>(
    name: &str,
    build: &dyn Fn() -> M,
    items: &[MnistItem],
    batch: usize,
    rounds: usize,
    d: &Device,
) {
    let mut times = vec![Vec::new(); LOOPS.len()];
    // The first round compiles kernels and fills caches.
    for round in 0..=rounds {
        for i in 0..LOOPS.len() {
            // Another order each time: going first is not the same as going last.
            let kind = (i + round) % LOOPS.len();
            let seconds = epoch(kind, build, items, batch, d);
            if round > 0 {
                times[kind].push(seconds);
            }
        }
    }
    let batches = items.len().div_ceil(batch);
    println!("{name}, {batches} batches of {batch} on {d:?}");
    let median = |mut t: Vec<f64>| {
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    };
    let best = |t: &[f64]| t.iter().copied().fold(f64::INFINITY, f64::min);
    let base = best(&times[0]);
    for (kind, t) in LOOPS.iter().zip(&times) {
        let ratios = t.iter().zip(&times[0]).map(|(t, by_hand)| t / by_hand);
        println!(
            "  {kind:<9} {:.3} s (median {:.3})  {:+7.1} us per batch  x{:.3} in a round",
            best(t),
            median(t.clone()),
            1e6 * (best(t) - base) / batches as f64,
            median(ratios.collect()),
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, default: &'static str| args.get(i).map_or(default, String::as_str);
    let device = Device::open(arg(0, "best"))?;
    let rounds = arg(1, "5").parse()?;
    let data = Path::new(arg(2, "data/mnist"));
    let file = |name: &str| data.join(name);
    let items = read_mnist(
        &file("train-images-idx3-ubyte"),
        &file("train-labels-idx1-ubyte"),
    )?;
    let items: Vec<MnistItem> = forja_data::Dataset::iter(&items).collect::<Result<_, _>>()?;
    let cnn = || model::Cnn::new(&mut Rng::new(1), &device);
    compare(
        "CNN of the mnist example",
        &cnn,
        &items,
        128,
        rounds,
        &device,
    );
    let tiny = || Tiny {
        linear: Linear::new(784, 10, true, &mut Rng::new(1), &device),
    };
    compare("one linear layer", &tiny, &items, 32, rounds, &device);
    Ok(())
}
