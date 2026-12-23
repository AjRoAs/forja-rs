//! Optimizers, gradient clipping and learning rate schedules.
//!
//! `step` takes the gradients returned by [`crate::Tensor::backward`]. Optimizers compute and keep
//! their state in `F32`, whatever the type of the parameters. Their state, read with
//! [`Optimizer::state`], uses PyTorch's names, and [`crate::io::save_checkpoint`] stores it with the
//! model, so an interrupted run continues with the same weights.

use crate::nn::Param;
use crate::{DType, Error, Grads, Result, Tensor, no_grad};
use std::collections::BTreeMap;

#[path = "optim/schedule.rs"]
mod schedule;
pub use schedule::Schedule;

pub trait Optimizer {
    fn step(&mut self, grads: &Grads);
    fn lr(&self) -> f32;
    fn set_lr(&mut self, lr: f32);
    /// Everything needed to continue: buffers named `{param}.{buffer}` and the step count as
    /// `step`, an `I32` of shape `[1]`.
    fn state(&self) -> BTreeMap<String, Tensor>;
    /// Restores [`Optimizer::state`] on the device of each parameter. A name it does not know or a
    /// wrong shape is an error, and then nothing changes. A parameter missing from `state` starts
    /// afresh, as one never stepped.
    fn load_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()>;
}

/// The parameters with their optimizer buffers.
struct Slots {
    params: Vec<(String, Param, Option<Vec<Tensor>>)>,
    names: &'static [&'static str],
}

impl Slots {
    fn new(params: Vec<(String, Param)>, names: &'static [&'static str]) -> Slots {
        let params = params.into_iter().map(|(n, p)| (n, p, None)).collect();
        Slots { params, names }
    }

    fn save(&self, step: i32) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        if let Some((_, p, _)) = self.params.first() {
            let step = Tensor::from_i32(vec![step], &[1], p.get().device());
            out.insert("step".into(), step);
        }
        for (name, _, bufs) in &self.params {
            for (buf, t) in self.names.iter().zip(bufs.iter().flatten()) {
                out.insert(format!("{name}.{buf}"), t.clone());
            }
        }
        out
    }

    /// Returns the step count.
    fn load(&mut self, state: &BTreeMap<String, Tensor>) -> Result<i32> {
        let err = |m: String| Err(Error::Format(m));
        let mut found = Vec::with_capacity(self.params.len());
        let mut used = usize::from(state.contains_key("step"));
        for (name, p, _) in &self.params {
            let p = p.get();
            let keys = self.names.iter().map(|b| format!("{name}.{b}"));
            let bufs: Vec<&Tensor> = keys.filter_map(|k| state.get(&k)).collect();
            if let Some(t) = bufs.iter().find(|t| t.shape() != p.shape()) {
                let (s, ps) = (t.shape(), p.shape());
                return err(format!("{name}: optimizer state {s:?}, parameter {ps:?}"));
            }
            used += bufs.len();
            found.push(match bufs.len() {
                0 => None,
                n if n == self.names.len() => Some(
                    bufs.iter()
                        .map(|t| t.to_device(p.device()).to_dtype(DType::F32))
                        .collect(),
                ),
                _ => return err(format!("{name}: optimizer state incomplete")),
            });
        }
        if used != state.len() {
            let known = |k: &String| {
                k == "step"
                    || self.params.iter().any(|(n, ..)| {
                        let buf = k.strip_prefix(n.as_str()).and_then(|b| b.strip_prefix('.'));
                        buf.is_some_and(|b| self.names.contains(&b))
                    })
            };
            let unknown = state
                .keys()
                .find(|k| !known(k))
                .cloned()
                .unwrap_or_default();
            return err(format!("optimizer state has unknown tensor {unknown}"));
        }
        let step = match state.get("step") {
            Some(t) if t.len() == 1 => t.to_vec_i32()[0],
            Some(_) => return err("optimizer step is not a scalar".into()),
            None => 0,
        };
        for ((.., slot), bufs) in self.params.iter_mut().zip(found) {
            *slot = bufs;
        }
        Ok(step)
    }
}

pub struct Sgd {
    pub lr: f32,
    pub momentum: f32,
    slots: Slots,
}

impl Sgd {
    pub fn new(params: Vec<(String, Param)>, lr: f32, momentum: f32) -> Sgd {
        Sgd {
            lr,
            momentum,
            slots: Slots::new(params, &["momentum_buffer"]),
        }
    }

    pub fn step(&mut self, grads: &Grads) {
        no_grad(|| {
            for (_, param, velocity) in &mut self.slots.params {
                let p = param.get();
                let Some(g) = grads.get(&p) else { continue };
                let (p, g) = (p.to_dtype(DType::F32), &g.to_dtype(DType::F32));
                let v = match velocity.as_deref() {
                    Some([v]) => &(v * self.momentum) + g,
                    _ => g.clone(),
                };
                param.set(&(&p - &(&v * self.lr)));
                *velocity = (self.momentum != 0.0).then(|| vec![v]);
            }
        })
    }
}

impl Optimizer for Sgd {
    fn step(&mut self, grads: &Grads) {
        Sgd::step(self, grads)
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn state(&self) -> BTreeMap<String, Tensor> {
        self.slots.save(0)
    }
    fn load_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.slots.load(state).map(drop)
    }
}

/// Adam with decoupled weight decay.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    slots: Slots,
    t: i32,
}

impl AdamW {
    pub fn new(params: Vec<(String, Param)>, lr: f32, weight_decay: f32) -> AdamW {
        AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            slots: Slots::new(params, &["exp_avg", "exp_avg_sq"]),
            t: 0,
        }
    }

    pub fn step(&mut self, grads: &Grads) {
        self.t += 1;
        let c1 = 1.0 - self.beta1.powi(self.t);
        let c2 = (1.0 - self.beta2.powi(self.t)).sqrt();
        no_grad(|| {
            for (_, param, state) in &mut self.slots.params {
                let p = param.get();
                let Some(g) = grads.get(&p) else { continue };
                let (p, g) = (p.to_dtype(DType::F32), &g.to_dtype(DType::F32));
                let (m, v) = match state.as_deref() {
                    Some([m, v]) => (
                        &(m * self.beta1) + &(g * (1.0 - self.beta1)),
                        &(v * self.beta2) + &(g.square() * (1.0 - self.beta2)),
                    ),
                    _ => (g * (1.0 - self.beta1), g.square() * (1.0 - self.beta2)),
                };
                let update = &m / &(v.sqrt() * (1.0 / c2) + self.eps);
                let decayed = &p * (1.0 - self.lr * self.weight_decay);
                param.set(&(decayed - update * (self.lr / c1)));
                *state = Some(vec![m, v]);
            }
        })
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, grads: &Grads) {
        AdamW::step(self, grads)
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn state(&self) -> BTreeMap<String, Tensor> {
        self.slots.save(self.t)
    }
    fn load_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.t = self.slots.load(state)?;
        Ok(())
    }
}

/// Scales the gradients of `params` so that their joint L2 norm is at most `max_norm`, as
/// `torch.nn.utils.clip_grad_norm_` does. Returns the norm before clipping.
pub fn clip_grad_norm(params: &[(String, Param)], grads: &mut Grads, max_norm: f32) -> f32 {
    let leaves: Vec<Tensor> = params.iter().map(|(_, p)| p.get()).collect();
    let total = no_grad(|| {
        let squares = leaves.iter().filter_map(|p| grads.get(p));
        let squares = squares.map(|g| g.to_dtype(DType::F32).square().sum().item() as f64);
        squares.sum::<f64>().sqrt() as f32
    });
    let coef = max_norm / (total + 1e-6);
    if coef < 1.0 {
        no_grad(|| {
            for p in &leaves {
                if let Some(g) = grads.get(p) {
                    let scaled = (&g.to_dtype(DType::F32) * coef).to_dtype(g.dtype());
                    grads.insert(p, scaled);
                }
            }
        })
    }
    total
}

/// Clamps every gradient of `params` to `[-limit, limit]`, as `torch.nn.utils.clip_grad_value_`.
pub fn clip_grad_value(params: &[(String, Param)], grads: &mut Grads, limit: f32) {
    no_grad(|| {
        for (_, p) in params {
            let p = p.get();
            if let Some(g) = grads.get(&p) {
                let clamped = g.clamp(-limit, limit).to_dtype(g.dtype());
                grads.insert(&p, clamped);
            }
        }
    })
}
