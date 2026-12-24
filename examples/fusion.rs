//! Times networks with and without the fusion of operations, in turns within one process, and
//! compares their results.
//!
//! cargo run --release --example fusion -- [rounds] [device]... [--only TEXT]

use forja::nn::{BatchNorm, Conv2d, LayerNorm, Linear, Module, Param, TransformerBlock, scoped};
use forja::optim::AdamW;
use forja::{Device, Fusion, Rng, Tensor, no_grad};
use std::time::Instant;

/// Steps of a sample. A sample is one point of a turn.
const STEPS: usize = 5;

struct Transformer {
    input: Linear,
    blocks: Vec<TransformerBlock>,
    norm: LayerNorm,
    head: Linear,
}

impl Transformer {
    fn new(size: usize, layers: usize, rng: &mut Rng, d: &Device) -> Transformer {
        Transformer {
            input: Linear::new(32, size, true, rng, d),
            blocks: (0..layers).map(|_| TransformerBlock::new(size, 4, true, rng, d)).collect(),
            norm: LayerNorm::new(size, d),
            head: Linear::new(size, 64, true, rng, d),
        }
    }
}

impl Module for Transformer {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut x = self.input.forward(x);
        for b in &self.blocks {
            x = b.forward(&x);
        }
        let x = self.head.forward(&self.norm.forward(&x));
        x.reshape(&[x.len() / 64, 64])
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut all = vec![scoped("input", &self.input), scoped("norm", &self.norm), scoped("head", &self.head)];
        all.extend(self.blocks.iter().enumerate().map(|(i, b)| scoped(format!("blocks.{i}"), b)));
        all.concat()
    }
}

/// Residual blocks of two convolutions with batch normalization.
struct Residual {
    stem: Conv2d,
    blocks: Vec<[(Conv2d, BatchNorm); 2]>,
    head: Linear,
    channels: usize,
}

impl Residual {
    fn new(channels: usize, blocks: usize, rng: &mut Rng, d: &Device) -> Residual {
        let mut layer = || (Conv2d::new(channels, channels, 3, true, rng, d), BatchNorm::new(channels, d));
        let blocks = (0..blocks).map(|_| [layer(), layer()]).collect();
        Residual {
            stem: Conv2d::new(3, channels, 3, true, rng, d),
            blocks,
            head: Linear::new(channels, 64, true, rng, d),
            channels,
        }
    }
}

impl Module for Residual {
    fn forward(&self, x: &Tensor) -> Tensor {
        let p = [(0, 0), (0, 0), (1, 1), (1, 1)];
        let mut x = self.stem.forward(&x.pad(&p)).relu();
        for [(c1, n1), (c2, n2)] in &self.blocks {
            let y = n1.forward(&c1.forward(&x.pad(&p))).relu();
            let y = n2.forward(&c2.forward(&y.pad(&p)));
            x = (&x + &y).relu();
        }
        let (n, area) = (x.shape()[0], x.shape()[2] * x.shape()[3]);
        self.head.forward(&x.reshape(&[n, self.channels, area]).mean_axis(2).reshape(&[n, self.channels]))
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut all = vec![scoped("stem", &self.stem), scoped("head", &self.head)];
        for (i, block) in self.blocks.iter().enumerate() {
            for (j, (c, n)) in block.iter().enumerate() {
                all.push(scoped(format!("{i}.{j}.conv"), c));
                all.push(scoped(format!("{i}.{j}.norm"), n));
            }
        }
        all.concat()
    }
}

/// Waits for everything that `params` are made of.
fn settle(params: &[(String, Param)]) {
    let first = params.iter().map(|(_, p)| {
        let p = p.get();
        p.reshape(&[p.len()]).narrow(0, 0, 1)
    });
    first.reduce(|a, b| &a + &b).unwrap().item();
}

struct Job<'a> {
    name: String,
    /// With fusion and without: a model of its own each, from the same seed.
    run: [Box<dyn FnMut() -> f32 + 'a>; 2],
}

fn job<'a, M: Module + 'a>(name: &str, make: impl Fn() -> M, x: Tensor, targets: usize, train: bool) -> Job<'a> {
    let side = || -> Box<dyn FnMut() -> f32 + 'a> {
        let (model, x) = (make(), x.clone());
        let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);
        let y: Vec<u32> = (0..targets).map(|i| (i * 7 % 64) as u32).collect();
        
        Box::new(move || {
            let mut last = 0.0;
            for _ in 0..STEPS {
                last = if train {
                    let loss = model.forward(&x).cross_entropy(&y);
                    opt.step(&loss.backward());
                    loss.item()
                } else {
                    no_grad(|| model.forward(&x)).sum().item()
                };
            }
            settle(&model.params());
            last
        })
    };
    Job { name: name.into(), run: [side(), side()] }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() -> Result<(), forja::Error> {
    // `FORJA_FUSION=wait` builds the kernels in the first round, which does not count.
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let only = args.iter().position(|a| a == "--only").map(|i| args.drain(i..i + 2).nth(1).unwrap());
    let mut args = args.into_iter();
    let rounds: usize = args.next().map_or(7, |a| a.parse().expect("a number of rounds"));
    let mut names: Vec<String> = args.collect();
    if names.is_empty() {
        names.push("best".into());
    }
    for name in names {
        let d = Device::open(&name)?;
        let mode = d.set_fusion(Fusion::Off);
        println!("{d:?}, {mode:?}");
        let noise = |shape: &[usize]| Tensor::randn(shape, &mut Rng::new(3), &d);
        let mut jobs = Vec::new();
        for train in [false, true] {
            let what = if train { "training" } else { "inference" };
            for (size, layers, batch, time) in [(128, 3, 1, 16), (128, 3, 32, 64), (384, 6, 16, 256)] {
                jobs.push(job(
                    &format!("transformer {size}x{layers}, {batch}x{time}, {what}"),
                    || Transformer::new(size, layers, &mut Rng::new(1), &d),
                    noise(&[batch, time, 32]),
                    batch * time,
                    train,
                ));
            }
            for (channels, blocks, batch, side) in [(16, 3, 1, 32), (64, 4, 32, 32)] {
                jobs.push(job(
                    &format!("residual CNN {channels}x{blocks}, {batch}x{side}x{side}, {what}"),
                    || Residual::new(channels, blocks, &mut Rng::new(1), &d),
                    noise(&[batch, 3, side, side]),
                    batch,
                    train,
                ));
            }
        }
        jobs.retain(|j| only.as_ref().is_none_or(|o| j.name.contains(o)));
        for Job { name, run } in &mut jobs {
            let mut times = [Vec::new(), Vec::new()];
            let mut last = [0.0; 2];
            let mut first = 0.0;
            let counts = |d: &Device| d.fusion_counts().unwrap_or_default();
            let before = counts(&d);
            for round in 0..=rounds {
                for turn in 0..2 {
                    // Each side goes first every other round.
                    let side = (round + turn) % 2;
                    d.set_fusion([mode, Fusion::Off][side]);
                    let start = Instant::now();
                    last[side] = run[side]();
                    let ms = start.elapsed().as_secs_f64() * 1e3 / STEPS as f64;
                    if round > 0 {
                        times[side].push(ms);
                    } else if side == 0 {
                        first = ms * STEPS as f64;
                    }
                }
            }
            let after = counts(&d);
            let per_step = |a: usize, b: usize| (a - b) as f64 / ((rounds + 1) * STEPS) as f64;
            let ratio = median(times[0].iter().zip(&times[1]).map(|(a, b)| a / b).collect());
            let [on, off] = times.map(median);
            println!(
                "  {name}: {off:.2} ms -> {on:.2} ms, x{ratio:.2}; a step fuses {:.0} operations in {:.0} kernels, \
                 {:.0} alone; first sample {first:.0} ms; results differ by {:.1e}",
                per_step(after.fused, before.fused),
                per_step(after.kernels, before.kernels),
                per_step(after.single, before.single),
                ((last[0] - last[1]) / last[1]).abs()
            );
        }
    }
    Ok(())
}
