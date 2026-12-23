//! Random values, drawn on the host. The sequences are forja's own: the same seed gives other
//! numbers than onnxruntime.

use super::*;
use crate::Rng;
use std::sync::atomic::{AtomicU64, Ordering};

pub fn run(c: &Call) -> Out {
    let (low, high) = (c.float("low", 0.0), c.float("high", 1.0));
    let (mean, scale) = (c.float("mean", 0.0), c.float("scale", 1.0));
    let shape = || usizes(&c.ints("shape").unwrap_or_default());
    match c.op.as_str() {
        "RandomUniform" => one(uniform(c, &shape(), low, high)),
        "RandomUniformLike" => one(uniform(c, c.t(0)?.shape(), low, high)),
        "RandomNormal" => one(normal(c, &shape(), mean, scale)),
        "RandomNormalLike" => one(normal(c, c.t(0)?.shape(), mean, scale)),
        "Bernoulli" => {
            let p = c.t(0)?;
            let hit = uniform(c, p.shape(), 0.0, 1.0).lt(p);
            let to = c.dtype("dtype", p.dtype())?;
            one(hit.to_dtype(working(to)))
        }
        "Multinomial" => {
            // Logarithms of unnormalized probabilities, one row per draw.
            let t = c.t(0)?;
            let &[rows, classes] = t.shape() else {
                return Err(c.fail("a matrix is expected"));
            };
            let n = c.int("sample_size", 1) as usize;
            let mut rng = generator(c);
            let v = t.softmax(1).to_vec();
            let mut out = Vec::with_capacity(rows * n);
            for p in v.chunks_exact(classes.max(1)) {
                for _ in 0..n {
                    let mut left = rng.uniform();
                    let hit = p.iter().position(|&p| {
                        left -= p;
                        left < 0.0
                    });
                    out.push(hit.unwrap_or(classes - 1) as i64);
                }
            }
            integers(out, &[rows, n], c.dev)
        }
        _ => Ok(None),
    }
}

/// Whether the node, or one inside its subgraphs, gives something else each time it runs.
pub(crate) fn is_random(n: &Node) -> bool {
    let random = matches!(
        n.op.as_str(),
        "RandomNormal"
            | "RandomNormalLike"
            | "RandomUniform"
            | "RandomUniformLike"
            | "Multinomial"
            | "Bernoulli"
    );
    // With a third input `Dropout` may be training.
    random
        || (n.op == "Dropout" && n.input(2).is_some())
        || n.bodies().any(|b| b.graph.nodes.iter().any(is_random))
}

pub fn uniform(c: &Call, shape: &[usize], low: f32, high: f32) -> Tensor {
    Tensor::uniform(shape, low, high, &mut generator(c), c.dev)
}

fn normal(c: &Call, shape: &[usize], mean: f32, scale: f32) -> Tensor {
    &(&Tensor::randn(shape, &mut generator(c), c.dev) * scale) + mean
}

/// Seeded by the `seed` attribute, which gives the same values in every run, or by a counter.
fn generator(c: &Call) -> Rng {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    Rng::new(match c.attrs.get("seed") {
        Some(Attr::Float(s)) => s.to_bits().into(),
        Some(Attr::Int(s)) => *s as u64,
        _ => NEXT.fetch_add(1, Ordering::Relaxed) << 32,
    })
}
