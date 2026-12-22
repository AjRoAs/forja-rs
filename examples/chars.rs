//! Trains a character-level transformer on a text file, then samples from it.
//!
//! cargo run --release --example chars -- FILE [device] [steps]

use forja::nn::{Embedding, LayerNorm, Linear, Module, Param, TransformerBlock, scoped};
use forja::optim::AdamW;
use forja::{Device, Rng, Tensor, no_grad};
use std::time::Instant;

const CONTEXT: usize = 64;
const SIZE: usize = 128;
const BATCH: usize = 32;

struct Model {
    tokens: Embedding,
    positions: Embedding,
    blocks: Vec<TransformerBlock>,
    norm: LayerNorm,
    head: Linear,
}

impl Model {
    fn new(vocab: usize, rng: &mut Rng, d: &Device) -> Model {
        Model {
            tokens: Embedding::new(vocab, SIZE, rng, d),
            positions: Embedding::new(CONTEXT, SIZE, rng, d),
            blocks: (0..3)
                .map(|_| TransformerBlock::new(SIZE, 4, true, rng, d))
                .collect(),
            norm: LayerNorm::new(SIZE, d),
            head: Linear::new(SIZE, vocab, false, rng, d),
        }
    }

    /// Logits `[batch * time, vocab]`.
    fn forward(&self, ids: &[u32], batch: usize) -> Tensor {
        let time = ids.len() / batch;
        let positions: Vec<u32> = (0..time as u32).collect();
        let x = self.tokens.forward(ids).reshape(&[batch, time, SIZE]);
        let mut x = &x + &self.positions.forward(&positions);
        for b in &self.blocks {
            x = b.forward(&x);
        }
        self.head
            .forward(&self.norm.forward(&x).reshape(&[batch * time, SIZE]))
    }

    fn params(&self) -> Vec<(String, Param)> {
        let named = |name: &str, p: Vec<(String, Param)>| {
            p.into_iter()
                .map(|(n, p)| (format!("{name}.{n}"), p))
                .collect()
        };
        let mut all: Vec<Vec<(String, Param)>> = vec![
            named("tokens", self.tokens.params()),
            named("positions", self.positions.params()),
        ];
        all.extend(
            self.blocks
                .iter()
                .enumerate()
                .map(|(i, b)| scoped(format!("blocks.{i}"), b)),
        );
        all.extend([scoped("norm", &self.norm), scoped("head", &self.head)]);
        all.concat()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let file = args.first().ok_or("usage: chars FILE [device] [steps]")?;
    let device = Device::parse(args.get(1).map_or("best", String::as_str))?;
    let steps: usize = args.get(2).map_or("1000", String::as_str).parse()?;

    let text: Vec<char> = std::fs::read_to_string(file)?.chars().collect();
    let mut vocab = text.clone();
    vocab.sort_unstable();
    vocab.dedup();
    let ids: Vec<u32> = text
        .iter()
        .map(|c| vocab.binary_search(c).unwrap() as u32)
        .collect();
    let (train, held_out) = ids.split_at(ids.len() * 9 / 10);
    if held_out.len() <= CONTEXT + 1 {
        return Err("the text is too short".into());
    }
    let sample = |data: &[u32], rng: &mut Rng| {
        let starts: Vec<usize> = (0..BATCH)
            .map(|_| rng.below(data.len() - CONTEXT))
            .collect();
        let cut = |shift: usize| {
            starts
                .iter()
                .flat_map(|s| data[s + shift..][..CONTEXT].to_vec())
                .collect::<Vec<u32>>()
        };
        (cut(0), cut(1))
    };

    let mut rng = Rng::new(7);
    let model = Model::new(vocab.len(), &mut rng, &device);
    let count: usize = model.params().iter().map(|p| p.1.get().len()).sum();
    println!("{device:?}, {count} parameters, {} symbols", vocab.len());
    let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);
    let start = Instant::now();
    for step in 1..=steps {
        let (x, y) = sample(train, &mut rng);
        opt.step(&model.forward(&x, BATCH).cross_entropy(&y).backward());
        if step % 200 == 0 || step == steps {
            let mut check = Rng::new(1);
            let loss: f32 = no_grad(|| {
                (0..8)
                    .map(|_| sample(held_out, &mut check))
                    .map(|(x, y)| model.forward(&x, BATCH).cross_entropy(&y).item())
                    .sum()
            });
            println!(
                "step {step}: held-out loss {:.3}, {:.1} s",
                loss / 8.0,
                start.elapsed().as_secs_f64()
            );
        }
    }

    let mut out: Vec<u32> = held_out[..16].to_vec();
    no_grad(|| {
        for _ in 0..300 {
            let window = &out[out.len().saturating_sub(CONTEXT)..];
            let logits = model.forward(window, 1).narrow(0, window.len() - 1, 1);
            let mut r = rng.uniform();
            let probs = (logits * 1.25).softmax(-1).to_vec();
            let pick = probs.iter().position(|p| {
                r -= p;
                r < 0.0
            });
            out.push(pick.unwrap_or(0) as u32);
        }
    });
    println!(
        "---\n{}",
        out.iter().map(|&i| vocab[i as usize]).collect::<String>()
    );
    Ok(())
}
