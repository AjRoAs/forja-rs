//! The same small language model trained in every way that uses several devices, which all have to
//! give the same losses:
//!
//!     cargo run --release --example parallel -- MODE DEVICE,DEVICE.. [--steps N] [--width N]
//!                                               [--blocks N] [--batch N] [--time N]
//!
//! | Mode | What each device has |
//! |---|---|
//! | `one` | everything, on the first |
//! | `data` | a copy of the model and a piece of the batch |
//! | `spread` | the same, and the state of the optimizer of some parameters |
//! | `layers` | some blocks, one device at a time |
//! | `pipeline` | some blocks, all of them at work on pieces of the batch |
//! | `tensors` | a part of every large matrix |
//! | `processes` | `data`, in a process for each device |
//!
//! It prints the loss of the first and last steps, milliseconds per step without the first ones, and
//! the most memory that each device held.

use forja::nn::{Embedding, LayerNorm, Linear, Module, MultiHeadAttention, Param};
use forja::optim::AdamW;
use forja::parallel::{DataParallel, Order, Pipeline};
use forja::process::{self, Group};
use forja::{Device, Grads, Rng, Sharding, Tensor};
use std::time::Instant;

const WORDS: usize = 256;

struct Block {
    norm1: LayerNorm,
    attention: MultiHeadAttention,
    norm2: LayerNorm,
    up: Linear,
    down: Linear,
}

impl Block {
    fn new(width: usize, rng: &mut Rng, d: &Device) -> Block {
        Block {
            norm1: LayerNorm::new(width, d),
            attention: MultiHeadAttention::new(width, 8, rng, d),
            norm2: LayerNorm::new(width, d),
            up: Linear::new(width, 4 * width, true, rng, d),
            down: Linear::new(4 * width, width, true, rng, d),
        }
    }
}

impl Module for Block {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = x + &self.attention.forward(&self.norm1.forward(x));
        &x + &self
            .down
            .forward(&self.up.forward(&self.norm2.forward(&x)).gelu())
    }
    forja::submodules!(norm1, attention, norm2, up, down);
}

struct Model {
    table: Embedding,
    blocks: Vec<Block>,
    norm: LayerNorm,
    head: Linear,
}

impl Model {
    /// `on(i)` is the device of block `i`.
    fn new(size: &Size, on: impl Fn(usize) -> Device) -> Model {
        let mut rng = Rng::new(0);
        let last = on(size.blocks - 1);
        Model {
            table: Embedding::new(WORDS, size.width, &mut rng, &on(0)),
            blocks: (0..size.blocks)
                .map(|i| Block::new(size.width, &mut rng, &on(i)))
                .collect(),
            norm: LayerNorm::new(size.width, &last),
            head: Linear::new(size.width, WORDS, false, &mut rng, &last),
        }
    }

    fn embed(&self, tokens: &Tensor) -> Tensor {
        self.table.weight.get().take_axis(0, tokens)
    }

    fn output(&self, x: &Tensor) -> Tensor {
        self.head.forward(&self.norm.forward(x))
    }

    fn params(&self) -> Vec<(String, Param)> {
        Module::params(self)
    }
}

impl Module for Model {
    fn forward(&self, tokens: &Tensor) -> Tensor {
        let run = |x: Tensor, b: &Block| b.forward(&x.to_device(b.up.weight.get().device()));
        self.output(&self.blocks.iter().fold(self.embed(tokens), run))
    }
    forja::submodules!(table, blocks, norm, head);
}

fn loss(logits: &Tensor, targets: &[u32]) -> Tensor {
    logits
        .reshape(&[targets.len(), WORDS])
        .cross_entropy(targets)
}

struct Size {
    width: usize,
    blocks: usize,
    batch: usize,
    time: usize,
    steps: usize,
}

/// Lines of a sequence in which each word follows from the two before.
fn lines(size: &Size, step: usize) -> Vec<Vec<u32>> {
    let mut rng = Rng::new(1000 + step as u64);
    let line = |_| {
        let mut words = vec![rng.next_u64() as u32 % 256, rng.next_u64() as u32 % 256];
        for i in 2..=size.time {
            words.push((3 * words[i - 1] + words[i - 2] + 7) % 256);
        }
        words
    };
    (0..size.batch).map(line).collect()
}

/// The words of some lines, and those that follow each.
fn batch(lines: &[Vec<u32>], d: &Device) -> (Tensor, Vec<u32>) {
    let time = lines[0].len() - 1;
    let x = lines
        .iter()
        .flat_map(|l| l[..time].iter().map(|&w| w as i32))
        .collect();
    let y = lines.iter().flat_map(|l| l[1..].iter().copied()).collect();
    (Tensor::from_i32(x, &[lines.len(), time], d), y)
}

type Step<'a> = Box<dyn FnMut(&[Vec<u32>]) -> (Tensor, Grads) + 'a>;

fn train(
    size: &Size,
    params: Vec<(String, Param)>,
    mut step: Step,
    mut after: impl FnMut(),
) -> Result {
    let mut optimizer = AdamW::new(params, 3e-4, 0.01);
    let (mut losses, mut times) = (Vec::new(), Vec::new());
    for i in 0..size.steps {
        let start = Instant::now();
        let (loss, grads) = step(&lines(size, i));
        optimizer.step(&grads);
        drop(grads);
        after();
        losses.push(loss.item());
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let mut times = times.split_off((size.steps / 4).min(5));
    times.sort_by(f64::total_cmp);
    println!(
        "loss {:.5} -> {:.5}, {:.1} ms per step (from {:.1})",
        losses[0],
        losses[size.steps - 1],
        times[times.len() / 2],
        times[0]
    );
    Ok(())
}

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result {
    let mut size = Size {
        width: 256,
        blocks: 4,
        batch: 16,
        time: 64,
        steps: 20,
    };
    let mut args = Vec::new();
    let mut all = std::env::args().skip(1);
    while let Some(a) = all.next() {
        let slot = match a.as_str() {
            "--width" => &mut size.width,
            "--blocks" => &mut size.blocks,
            "--batch" => &mut size.batch,
            "--time" => &mut size.time,
            "--steps" => &mut size.steps,
            _ => {
                args.push(a);
                continue;
            }
        };
        *slot = all.next().ok_or("a number is missing")?.parse()?;
    }
    let [mode, ids] = &args[..] else {
        return Err("give a mode and the devices, such as `pipeline cuda:0,cuda:1`".into());
    };
    let ids: Vec<&str> = ids.split(',').collect();
    if mode == "processes" {
        return match process::launch(ids.len())? {
            Some(group) => member(&size, &group, &Device::open(ids[group.rank()])?),
            None => Ok(()),
        };
    }
    let devices: Vec<Device> = ids
        .iter()
        .map(|id| Device::open(id))
        .collect::<std::result::Result<_, _>>()?;
    let first = devices[0].clone();
    // The device of each block when they are split.
    let on = |i: usize| devices[i * devices.len() / size.blocks].clone();
    match mode.as_str() {
        "one" | "layers" => {
            let model = Model::new(&size, |i| if mode == "one" { first.clone() } else { on(i) });
            let step = |lines: &[Vec<u32>]| {
                let (x, y) = batch(lines, &first);
                let loss = loss(&model.forward(&x), &y);
                (loss.detach(), loss.backward())
            };
            train(&size, model.params(), Box::new(step), || ())?;
        }
        "data" | "spread" => {
            let mut model = DataParallel::new(&devices, |d| Model::new(&size, |_| d.clone()));
            if mode == "spread" {
                model = model.spread();
            }
            let step = |lines: &[Vec<u32>]| {
                model.backward(|i, m, d| {
                    let own = &lines[forja::collective::piece(lines.len(), devices.len(), i)];
                    let (x, y) = batch(own, d);
                    (loss(&m.forward(&x), &y), own.len())
                })
            };
            train(&size, model.params(), Box::new(step), || model.sync())?;
        }
        "pipeline" => {
            let model = Model::new(&size, on);
            let mut pipeline = Pipeline::new();
            let last = devices.len() - 1;
            for (at, d) in devices.iter().enumerate() {
                let blocks: Vec<&Block> = (0..size.blocks)
                    .filter(|i| i * devices.len() / size.blocks == at)
                    .map(|i| &model.blocks[i])
                    .collect();
                let model = &model;
                pipeline = pipeline.then(d, move |x| {
                    let x = if at == 0 {
                        model.embed(&x[0])
                    } else {
                        x[0].clone()
                    };
                    let x = blocks.iter().fold(x, |x, b| b.forward(&x));
                    vec![if at == last { model.output(&x) } else { x }]
                });
            }
            // Twice as many pieces as devices.
            let count = (2 * devices.len()).min(size.batch);
            let step = |lines: &[Vec<u32>]| {
                let pieces: Vec<_> = lines.chunks(lines.len().div_ceil(count)).collect();
                let (inputs, targets): (Vec<_>, Vec<_>) = (pieces.iter())
                    .map(|p| (batch(p, &first), p.len()))
                    .map(|((x, y), n)| ((vec![x], n), y))
                    .unzip();
                pipeline.backward(Order::Alternate, inputs, |i, y| loss(&y[0], &targets[i]))
            };
            train(&size, model.params(), Box::new(step), || ())?;
        }
        "tensors" => {
            let all = Device::sharded(&devices)?;
            let model = Model::new(&size, |_| all.clone());
            for (name, p) in model.params() {
                // The matrices that give what is split, by outputs; those that take it, by inputs.
                let gives = ["query.", "key.", "value.", "up."]
                    .iter()
                    .any(|l| name.contains(l));
                match (
                    gives,
                    name.contains("down.weight") || name.contains("attention.output.weight"),
                ) {
                    (true, _) => p.shard(Sharding::Split { axis: 0 })?,
                    (_, true) => p.shard(Sharding::Split { axis: 1 })?,
                    _ => {}
                }
            }
            let step = |lines: &[Vec<u32>]| {
                let (x, y) = batch(lines, &all);
                let loss = loss(&model.forward(&x), &y);
                (loss.detach(), loss.backward())
            };
            train(&size, model.params(), Box::new(step), || ())?;
            println!("exchanged per step:");
            for e in all.exchanged() {
                let kind = if e.split { "gathered" } else { "added up" };
                let mib = e.bytes as f64 / size.steps as f64 / f64::from(1 << 20);
                println!(
                    "  {} {kind}: {:.1} times, {mib:.2} MiB",
                    e.operation,
                    e.count as f64 / size.steps as f64
                );
            }
        }
        _ => return Err(format!("no mode {mode:?}").into()),
    }
    for d in &devices {
        report(d);
    }
    Ok(())
}

fn report(d: &Device) {
    if let Some(m) = d.memory_usage() {
        println!(
            "{}: {:.0} MiB at most",
            d.name(),
            m.peak as f64 / f64::from(1 << 20)
        );
    }
}

/// One of the processes of `processes`.
fn member(size: &Size, group: &Group, d: &Device) -> Result {
    let model = Model::new(size, |_| d.clone());
    group.sync(&model.params())?;
    let step = |lines: &[Vec<u32>]| {
        let own = &lines[forja::collective::piece(lines.len(), group.size(), group.rank())];
        let (x, y) = batch(own, d);
        let loss = loss(&model.forward(&x), &y);
        let mut grads = loss.backward();
        let reduced = group.reduce(&model.params(), &mut grads, own.len());
        reduced.unwrap_or_else(|e| panic!("{e}"));
        let share = own.len() as f32 / lines.len() as f32;
        let mean = group.all_reduce(&(&loss.detach() * share), forja::collective::Combine::Sum);
        (mean.unwrap_or_else(|e| panic!("{e}")), grads)
    };
    train(size, model.params(), Box::new(step), || ())?;
    report(d);
    Ok(())
}
