//! Optimizers. `step` takes the gradients returned by [`crate::Tensor::backward`]. They compute and
//! keep their state in `F32`, whatever the type of the parameters.

use crate::nn::Param;
use crate::{DType, Grads, Tensor, no_grad};

pub struct Sgd {
    pub lr: f32,
    pub momentum: f32,
    params: Vec<(Param, Option<Tensor>)>,
}

impl Sgd {
    pub fn new(params: Vec<(String, Param)>, lr: f32, momentum: f32) -> Sgd {
        Sgd {
            lr,
            momentum,
            params: params.into_iter().map(|(_, p)| (p, None)).collect(),
        }
    }

    pub fn step(&mut self, grads: &Grads) {
        no_grad(|| {
            for (param, velocity) in &mut self.params {
                let p = param.get();
                let Some(g) = grads.get(&p) else { continue };
                let (p, g) = (p.to_dtype(DType::F32), &g.to_dtype(DType::F32));
                let v = match velocity {
                    Some(v) => &(&*v * self.momentum) + g,
                    None => g.clone(),
                };
                param.set(&(&p - &(&v * self.lr)));
                *velocity = (self.momentum != 0.0).then_some(v);
            }
        })
    }
}

/// Adam with decoupled weight decay.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    params: Vec<(Param, Option<(Tensor, Tensor)>)>,
    t: i32,
}

impl AdamW {
    pub fn new(params: Vec<(String, Param)>, lr: f32, weight_decay: f32) -> AdamW {
        let params = params.into_iter().map(|(_, p)| (p, None)).collect();
        AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            params,
            t: 0,
        }
    }

    pub fn step(&mut self, grads: &Grads) {
        self.t += 1;
        let c1 = 1.0 - self.beta1.powi(self.t);
        let c2 = (1.0 - self.beta2.powi(self.t)).sqrt();
        no_grad(|| {
            for (param, state) in &mut self.params {
                let p = param.get();
                let Some(g) = grads.get(&p) else { continue };
                let (p, g) = (p.to_dtype(DType::F32), &g.to_dtype(DType::F32));
                let (m, v) = match state {
                    Some((m, v)) => (
                        &(&*m * self.beta1) + &(g * (1.0 - self.beta1)),
                        &(&*v * self.beta2) + &(g.square() * (1.0 - self.beta2)),
                    ),
                    None => (g * (1.0 - self.beta1), g.square() * (1.0 - self.beta2)),
                };
                let update = &m / &(v.sqrt() * (1.0 / c2) + self.eps);
                let decayed = &p * (1.0 - self.lr * self.weight_decay);
                param.set(&(decayed - update * (self.lr / c1)));
                *state = Some((m, v));
            }
        })
    }
}
