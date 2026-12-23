//! Optimizer steps as operators (`ai.onnx.preview.training`): inputs are the learning rate, the
//! step count and then all the parameters, all their gradients and all of each state.

use super::*;

pub fn run(c: &Call) -> Out {
    let Some(op) = c.op.strip_prefix("ai.onnx.preview.training.") else {
        return Ok(None);
    };
    let kinds = match op {
        "Adagrad" | "Momentum" => 3,
        "Adam" => 4,
        _ => return Ok(None),
    };
    let rate = c.arg(0)?.float()?;
    let step = c.arg(1)?.int()?;
    let n = (c.ins.len() - 2) / kinds;
    let decay = c.float("norm_coefficient", 0.0);
    let (alpha, beta) = (c.float("alpha", 0.9), c.float("beta", 0.999));
    let eps = c.float("epsilon", 1e-6);
    let mut out = vec![Vec::new(); kinds - 1];
    for i in 0..n {
        let at = |kind: usize| c.t(2 + kind * n + i);
        let x = at(0)?;
        let g = &(x * decay) + at(1)?;
        let new = match op {
            "Adagrad" => {
                let rate = rate / (1.0 + step as f32 * c.float("decay_factor", 0.0));
                let h = at(2)? + &g.square();
                let x = x - &(&(&g * rate) / &(h.sqrt() + eps));
                vec![x, h]
            }
            "Momentum" => {
                // The first gradient counts whole.
                let beta = if step > 0 { beta } else { 1.0 };
                let v = &(at(2)? * alpha) + &(&g * beta);
                let d = if c.str("mode", "standard") == "nesterov" {
                    &g + &(&v * alpha)
                } else {
                    v.clone()
                };
                vec![x - &(&d * rate), v]
            }
            _ => {
                let v = &(at(2)? * alpha) + &(&g * (1.0 - alpha));
                let h = &(at(3)? * beta) + &(&g.square() * (1.0 - beta));
                let mut rate = rate;
                if step > 0 {
                    let left = |b: f32| 1.0 - b.powi(step as i32);
                    rate *= left(beta).sqrt() / left(alpha);
                }
                let x = x - &(&(&v / &(h.sqrt() + eps)) * rate);
                vec![&x * (1.0 - c.float("norm_coefficient_post", 0.0)), v, h]
            }
        };
        out.iter_mut().zip(new).for_each(|(o, t)| o.push(t));
    }
    many(out.into_iter().flatten())
}
