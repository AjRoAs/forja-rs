//! Optimizers, gradient clipping and learning rate schedules.
//!
//! `step` takes the gradients returned by [`crate::Tensor::backward`]. Optimizers compute in
//! `F32`, whatever the type of the parameters, except that `F64` ones stay in it where the device
//! [computes in it](crate::Device::computes); rates and coefficients are always `f32`. Their state, read with [`Optimizer::state`], uses
//! PyTorch's names, and [`crate::io::save_checkpoint`] stores it with the model, so an
//! interrupted run continues with the same weights.
//!
//! Mixed precision: with parameters in `F16` or `BF16`, `master_weights()` keeps an `F32` copy of
//! each so that steps smaller than the parameter's precision still add up, `state_dtype()` stores
//! the optimizer's statistics in a narrower type, and [`LossScaler`] scales the loss so that small
//! `F16` gradients do not underflow.

use std::prelude::v1::*;
use crate::nn::Param;
use crate::backend::Step;
use crate::{DType, Error, Grads, Result, Tensor, no_grad};
use std::collections::{BTreeMap, BTreeSet};

#[path = "optim/adaptive.rs"]
mod adaptive;
#[path = "optim/groups.rs"]
mod groups;
#[path = "optim/lbfgs.rs"]
mod lbfgs;
#[path = "optim/scale.rs"]
mod scale;
#[path = "optim/schedule.rs"]
mod schedule;
pub use adaptive::{
    ASGD, AdaGrad, Adadelta, Adafactor, Adam8, Adamax, Adan, Lamb, Lars, Lion, Muon, MuonLr, NAdam,
    RAdam, RmsProp, Rprop,
};
pub use groups::{Groups, GroupsBuilder};
pub use lbfgs::Lbfgs;
pub use scale::LossScaler;
pub use schedule::{Plateau, Schedule};

/// What changes parameters from their gradients. Models read the new values at once: a [`Param`] is
/// shared.
pub trait Optimizer {
    /// One update from the gradients of [`Tensor::backward`]. A parameter without one stays as it
    /// is.
    fn step(&mut self, grads: &Grads);
    /// The learning rate.
    fn lr(&self) -> f32;
    /// Changes the learning rate, as a [`Schedule`] asks before each step.
    fn set_lr(&mut self, lr: f32);
    /// The rate of every group of parameters: one, except in [`Groups`].
    fn rates(&self) -> Vec<f32> {
        vec![self.lr()]
    }
    /// Sets what [`Optimizer::rates`] gives, in its order.
    fn set_rates(&mut self, rates: &[f32]) {
        assert_eq!(rates.len(), 1, "{} rates for one group", rates.len());
        self.set_lr(rates[0]);
    }
    /// Everything needed to continue: buffers named `{param}.{buffer}`, and each parameter's step
    /// count as `{param}.step`, an `I32` of shape `[1]`.
    fn state(&self) -> BTreeMap<String, Tensor>;
    /// Restores [`Optimizer::state`] on the device of each parameter. A name it does not know or a
    /// wrong shape is an error, and then nothing changes. A parameter missing from `state` starts
    /// afresh, as one never stepped.
    fn load_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()>;
}

/// An optimizer whose update and state for each parameter do not depend on other parameters.
///
/// Implementors must preserve this property when given only a subset of the original parameters.
/// Optimizers with global state or updates, such as L-BFGS, must not implement this trait.
pub trait ParameterWiseOptimizer: Optimizer {}

/// The update of an optimizer that treats each parameter on its own.
trait Rule {
    /// Names and shapes of the buffers kept for a parameter of `shape`, in the order that
    /// [`Rule::update`] takes and returns them.
    fn buffers(&self, shape: &[usize]) -> Vec<(&'static str, Vec<usize>)> {
        let names = self.names();
        names.iter().map(|&n| (n, shape.to_vec())).collect()
    }
    /// The buffer names, when all have the parameter's shape.
    fn names(&self) -> &'static [&'static str] {
        &[]
    }
    /// An exact type required for a buffer, if it has one.
    fn buffer_dtype(&self, _name: &str, _lane: DType) -> Option<DType> {
        None
    }
    /// The new weight from weight `p` and gradient `g`, both `F32` or both
    /// `F64`. `t` counts this parameter's
    /// steps, this one included. `bufs` is empty on the first step.
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>);
    /// How many parameters of this shape are worth updating together with [`Rule::update_all`].
    fn together(&self, _shape: &[usize]) -> usize {
        1
    }
    /// [`Rule::update`] of several parameters of one shape, type and device.
    fn update_all(&self, all: &[Given]) -> Vec<(Tensor, Vec<Tensor>)> {
        all.iter().map(|x| self.update(&x.p, &x.g, x.t, &x.bufs)).collect()
    }
    /// The same update after the first step, for backends that do it in place, if they have it.
    fn in_place(&self, _t: i32) -> Option<Step> {
        None
    }
}

/// The parameters of an optimizer with what it keeps for each, and how it keeps it.
#[derive(Default)]
struct Slots {
    params: Vec<Slot>,
    /// `None` is the type the optimizer computes in.
    state_dtype: Option<DType>,
    master: bool,
    /// I8 or other non-float buffer values stay encoded between steps instead of being cast.
    quantized: bool,
}

struct Slot {
    name: String,
    param: Param,
    step: i32,
    bufs: Vec<Tensor>,
    /// The `F32` weight, when the parameter is narrower and master weights are on.
    master: Option<Tensor>,
}

/// What [`Rule::update`] takes.
struct Given {
    p: Tensor,
    g: Tensor,
    t: i32,
    bufs: Vec<Tensor>,
}

impl Slots {
    fn new(params: Vec<(String, Param)>) -> Slots {
        let params = params.into_iter().map(|(name, param)| Slot {
            name,
            param,
            step: 0,
            bufs: Vec::new(),
            master: None,
        });
        Slots {
            params: params.collect(),
            ..Slots::default()
        }
    }

    fn step(&mut self, rule: &dyn Rule, grads: &Grads) {
        let _part = crate::profile::named("optimizer");
        no_grad(|| {
            // Parameters that wait for others of their shape.
            let mut waiting: Vec<(Vec<usize>, Vec<Given>)> = Vec::new();
            for i in 0..self.params.len() {
                let s = &mut self.params[i];
                let p = s.param.get();
                let Some(g) = grads.get(&p) else { continue };
                let (lane, device) = (p.float_lane(), p.device());
                // On its device, and split as it is: then everything below is too.
                let g = g.to_device(device).split_as(&p).to_dtype(lane);
                if s.step > 0
                    && s.master.is_none()
                    && let Some(step) = rule.in_place(s.step + 1)
                {
                    let device = device.clone();
                    // The last handle but that of the parameter, unless a graph still has one.
                    drop(p);
                    if s.param.optimize(&step, &mut s.bufs, &g) {
                        s.step += 1;
                        continue;
                    }
                    debug_assert!(s.param.get().device() == &device);
                }
                let p = s.param.get();
                let device = p.device();
                let w = match &s.master {
                    Some(m) => m.to_device(device),
                    None => p.to_dtype(lane),
                };
                let fresh = s.bufs.len() != rule.buffers(p.shape()).len();
                let bufs: Vec<Tensor> = match fresh {
                    true => Vec::new(),
                    false if self.quantized => s.bufs.iter().map(|b| b.to_device(device)).collect(),
                    false => s.bufs.iter().map(|b| b.to_device(device).to_dtype(lane)).collect(),
                };
                s.step += 1;
                let given = Given { p: w, g, t: s.step, bufs };
                let most = rule.together(p.shape());
                if most <= 1 {
                    let (w, bufs) = rule.update(&given.p, &given.g, given.t, &given.bufs);
                    self.keep(i, w, &bufs);
                    continue;
                }
                let like = |x: &Given| {
                    x.p.shape() == given.p.shape() && x.p.dtype() == lane && x.p.device() == given.p.device()
                };
                let at = waiting.iter().position(|(_, all)| like(&all[0])).unwrap_or_else(|| {
                    waiting.push(Default::default());
                    waiting.len() - 1
                });
                waiting[at].0.push(i);
                waiting[at].1.push(given);
                if waiting[at].0.len() == most {
                    let (ids, all) = waiting.swap_remove(at);
                    self.update_all(rule, &ids, &all);
                }
            }
            for (ids, all) in waiting {
                self.update_all(rule, &ids, &all);
            }
        })
    }

    fn update_all(&mut self, rule: &dyn Rule, ids: &[usize], all: &[Given]) {
        for (&i, (w, bufs)) in ids.iter().zip(rule.update_all(all)) {
            self.keep(i, w, &bufs);
        }
    }

    /// Stores the new value of parameter `i` and its state.
    fn keep(&mut self, i: usize, w: Tensor, bufs: &[Tensor]) {
        let s = &mut self.params[i];
        s.bufs = if self.quantized {
            bufs.to_vec()
        } else {
            let kept = self.state_dtype.unwrap_or(w.dtype());
            bufs.iter().map(|b| b.to_dtype(kept)).collect()
        };
        s.master = (self.master && s.param.get().dtype() != w.dtype()).then(|| w.clone());
        s.param.set(&w);
    }

    fn save(&self, rule: &dyn Rule) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        for s in self.params.iter().filter(|s| s.step > 0) {
            let p = s.param.get();
            let step = Tensor::from_i32(vec![s.step], &[1], p.device());
            out.insert(format!("{}.step", s.name), step);
            for ((buf, _), t) in rule.buffers(p.shape()).iter().zip(&s.bufs) {
                out.insert(format!("{}.{buf}", s.name), t.clone());
            }
            if let Some(m) = &s.master {
                out.insert(format!("{}.master", s.name), m.clone());
            }
        }
        out
    }

    fn load(&mut self, rule: &dyn Rule, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let err = |m: String| Err(Error::Format(m));
        let mut known = BTreeSet::new();
        let mut found = Vec::with_capacity(self.params.len());
        for s in &self.params {
            let (name, p) = (&s.name, s.param.get());
            let lane = p.float_lane();
            let master = self.master && p.dtype() != lane;
            let mut want = rule.buffers(p.shape());
            if master {
                want.push(("master", p.shape().to_vec()));
            }
            let step_key = format!("{name}.step");
            known.insert(step_key.clone());
            let mut bufs = Vec::with_capacity(want.len());
            for (buf, shape) in &want {
                let key = format!("{name}.{buf}");
                if let Some(t) = state.get(&key) {
                    if t.shape() != shape.as_slice() {
                        return err(format!("{key}: shape {:?}, expected {shape:?}", t.shape()));
                    }
                    if let Some(dtype) = rule.buffer_dtype(buf, lane)
                        && t.dtype() != dtype
                    {
                        return err(format!("{key}: type {:?}, expected {dtype:?}", t.dtype()));
                    }
                    bufs.push(t);
                }
                known.insert(key);
            }
            let step = state.get(&step_key);
            if step.is_none() && bufs.is_empty() {
                found.push(None);
                continue;
            }
            let step = match step.map(|t| t.to_vec_i32()) {
                Some(v) if v.len() == 1 && v[0] > 0 => v[0],
                Some(_) => return err(format!("{step_key} is not a positive count")),
                None => return err(format!("{name}: optimizer state without its step")),
            };
            if bufs.len() != want.len() {
                return err(format!("{name}: optimizer state incomplete"));
            }
            let device = p.device();
            let mut bufs: Vec<Tensor> = if self.quantized {
                bufs.iter().map(|t| t.to_device(device)).collect()
            } else {
                let here = |t: &&Tensor| t.to_device(device).split_as(&p.to_dtype(t.dtype()));
                bufs.iter().map(here).collect()
            };
            let master = master.then(|| bufs.pop().unwrap().to_dtype(lane));
            let bufs = if self.quantized {
                bufs
            } else {
                let kept = self.state_dtype.unwrap_or(lane);
                bufs.iter().map(|t| t.to_dtype(kept)).collect()
            };
            found.push(Some((step, bufs, master)));
        }
        if let Some(k) = state.keys().find(|k| !known.contains(*k)) {
            return err(format!("optimizer state has unknown tensor {k}"));
        }
        for (s, f) in self.params.iter_mut().zip(found) {
            (s.step, s.bufs, s.master) = f.unwrap_or((0, Vec::new(), None));
        }
        Ok(())
    }
}

/// Implements [`Optimizer`] and the precision settings for optimizers built on [`Slots`].
macro_rules! per_parameter {
    ($($t:ty),*) => {$(
        impl $t {
            /// One update: see `Optimizer::step`.
            pub fn step(&mut self, grads: &$crate::Grads) {
                let mut slots = std::mem::take(&mut self.slots);
                slots.step(self, grads);
                self.slots = slots;
            }
            /// Keeps an `F32` copy of every parameter of another type and updates that, so steps
            /// smaller than the parameter's precision are not lost. The copies are saved in
            /// `Optimizer::state` as `{param}.master`.
            pub fn master_weights(mut self) -> Self {
                self.slots.master = true;
                self
            }
            /// Stores the optimizer's buffers in `dtype` between steps (for example `BF16`, to
            /// halve their memory); they are still computed in `F32`.
            pub fn state_dtype(mut self, dtype: $crate::DType) -> Self {
                assert!(!self.slots.quantized, "quantized optimizer state has fixed types");
                assert!(
                    dtype.is_float() || dtype.is_small_float(),
                    "optimizer state in {dtype:?}: only float types"
                );
                self.slots.state_dtype = Some(dtype);
                self
            }
        }
        impl $crate::optim::Optimizer for $t {
            fn step(&mut self, grads: &$crate::Grads) {
                <$t>::step(self, grads)
            }
            fn lr(&self) -> f32 {
                self.lr
            }
            fn set_lr(&mut self, lr: f32) {
                self.lr = lr;
            }
            fn state(&self) -> std::collections::BTreeMap<String, $crate::Tensor> {
                self.slots.save(self)
            }
            fn load_state(
                &mut self,
                state: &std::collections::BTreeMap<String, $crate::Tensor>,
            ) -> $crate::Result<()> {
                let mut slots = std::mem::take(&mut self.slots);
                let done = slots.load(self, state);
                self.slots = slots;
                done
            }
        }
        impl $crate::optim::ParameterWiseOptimizer for $t {}
    )*};
}
pub(crate) use per_parameter;

per_parameter!(Sgd, Adam, AdamW);

/// Stochastic gradient descent, with `torch.optim.SGD`'s momentum, dampening, Nesterov momentum
/// and L2 weight decay.
pub struct Sgd {
    /// The learning rate.
    pub lr: f32,
    /// How much of the last update each step keeps. 0 is plain gradient descent.
    pub momentum: f32,
    /// How much of the gradient is left out of the momentum. PyTorch's default is 0.
    pub dampening: f32,
    /// Looks ahead along the momentum.
    pub nesterov: bool,
    /// Added to the gradient as `weight_decay * p`.
    pub weight_decay: f32,
    slots: Slots,
}

impl Sgd {
    /// Without dampening, Nesterov momentum or weight decay: change the fields for them.
    pub fn new(params: Vec<(String, Param)>, lr: f32, momentum: f32) -> Sgd {
        Sgd {
            lr,
            momentum,
            dampening: 0.0,
            nesterov: false,
            weight_decay: 0.0,
            slots: Slots::new(params),
        }
    }
}

/// `g + weight_decay * p`, the L2 penalty of PyTorch's optimizers.
fn l2(g: &Tensor, p: &Tensor, weight_decay: f32) -> Tensor {
    match weight_decay {
        0.0 => g.clone(),
        wd => g + &(p * wd),
    }
}

impl Rule for Sgd {
    fn names(&self) -> &'static [&'static str] {
        match self.momentum {
            0.0 => &[],
            _ => &["momentum_buffer"],
        }
    }
    fn update(&self, p: &Tensor, g: &Tensor, _: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        if self.momentum == 0.0 {
            return (p - &(&g * self.lr), Vec::new());
        }
        let v = match bufs {
            [v] if self.dampening == 0.0 => &(v * self.momentum) + &g,
            [v] => &(v * self.momentum) + &(&g * (1.0 - self.dampening)),
            _ => g.clone(),
        };
        let d = match self.nesterov {
            true => &g + &(&v * self.momentum),
            false => v.clone(),
        };
        (p - &(&d * self.lr), vec![v])
    }
    fn in_place(&self, _: i32) -> Option<Step> {
        let (lr, decay, momentum) = (self.lr, self.weight_decay, self.momentum);
        Some(match momentum {
            0.0 => Step::Plain { lr, decay },
            _ => Step::Momentum {
                lr,
                decay,
                momentum,
                gain: 1.0 - self.dampening,
                nesterov: self.nesterov,
            },
        })
    }
}

/// The moments of Adam and AdamW.
struct Moments {
    beta1: f32,
    beta2: f32,
    eps: f32,
    amsgrad: bool,
}

impl Moments {
    fn names(&self) -> &'static [&'static str] {
        match self.amsgrad {
            false => &["exp_avg", "exp_avg_sq"],
            true => &["exp_avg", "exp_avg_sq", "max_exp_avg_sq"],
        }
    }
    fn in_place(&self, t: i32, lr: f32, decay: f32, keep: f32) -> Option<Step> {
        let (beta1, beta2, eps) = (self.beta1, self.beta2, self.eps);
        let root = 1.0 / (1.0 - beta2.powi(t)).sqrt();
        let lr = lr / (1.0 - beta1.powi(t));
        (!self.amsgrad).then_some(Step::Adam { lr, decay, beta1, beta2, root, eps, keep })
    }
    /// `m / (√v̂ + eps)`, the divisor `1 - beta1^t` that joins the rate as in PyTorch, and the new
    /// buffers.
    fn update(&self, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, f32, Vec<Tensor>) {
        let (b1, b2) = (self.beta1, self.beta2);
        let (m, v) = match bufs {
            [m, v, ..] => (
                &(m * b1) + &(g * (1.0 - b1)),
                &(v * b2) + &(g.square() * (1.0 - b2)),
            ),
            _ => (g * (1.0 - b1), g.square() * (1.0 - b2)),
        };
        let mut out = vec![m.clone(), v.clone()];
        let v = match bufs {
            [_, _, max] if self.amsgrad => max.maximum(&v),
            _ => v,
        };
        if self.amsgrad {
            out.push(v.clone());
        }
        let c2 = (1.0 - b2.powi(t)).sqrt();
        (
            &m / &(v.sqrt() * (1.0 / c2) + self.eps),
            1.0 - b1.powi(t),
            out,
        )
    }
}

/// Adam with an L2 penalty, as `torch.optim.Adam`; `amsgrad` keeps the largest second moment.
pub struct Adam {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Smoothing of its square.
    pub beta2: f32,
    /// Added to the root of the second moment.
    pub eps: f32,
    /// Added to the gradient as `weight_decay * p`. See [`AdamW`] for the decoupled kind.
    pub weight_decay: f32,
    /// Divides by the largest second moment seen, not by the last one.
    pub amsgrad: bool,
    slots: Slots,
}

impl Adam {
    /// PyTorch's defaults: betas of 0.9 and 0.999, `eps = 1e-8` and no weight decay.
    pub fn new(params: Vec<(String, Param)>, lr: f32) -> Adam {
        Adam {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            amsgrad: false,
            slots: Slots::new(params),
        }
    }
    fn moments(&self) -> Moments {
        Moments {
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            amsgrad: self.amsgrad,
        }
    }
}

impl Rule for Adam {
    fn names(&self) -> &'static [&'static str] {
        self.moments().names()
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let g = l2(g, p, self.weight_decay);
        let (u, c1, bufs) = self.moments().update(&g, t, bufs);
        (p - &(u * (self.lr / c1)), bufs)
    }
    fn in_place(&self, t: i32) -> Option<Step> {
        self.moments().in_place(t, self.lr, self.weight_decay, 1.0)
    }
}

/// Adam with decoupled weight decay, as `torch.optim.AdamW`.
pub struct AdamW {
    /// The learning rate.
    pub lr: f32,
    /// Smoothing of the gradient.
    pub beta1: f32,
    /// Smoothing of its square.
    pub beta2: f32,
    /// Added to the root of the second moment.
    pub eps: f32,
    /// Each step first multiplies the parameter by `1 - lr * weight_decay`.
    pub weight_decay: f32,
    /// Divides by the largest second moment seen, not by the last one.
    pub amsgrad: bool,
    /// Cautious weight decay (Chen et al. 2025, arXiv:2510.12402): decays only the entries where
    /// the step and the weight have the same sign, `u * p >= 0`.
    pub cautious: bool,
    slots: Slots,
}

impl AdamW {
    /// PyTorch's defaults for the rest: betas of 0.9 and 0.999, and `eps = 1e-8`.
    pub fn new(params: Vec<(String, Param)>, lr: f32, weight_decay: f32) -> AdamW {
        AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            amsgrad: false,
            cautious: false,
            slots: Slots::new(params),
        }
    }
    fn moments(&self) -> Moments {
        Moments {
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            amsgrad: self.amsgrad,
        }
    }
}

impl Rule for AdamW {
    fn names(&self) -> &'static [&'static str] {
        self.moments().names()
    }
    fn update(&self, p: &Tensor, g: &Tensor, t: i32, bufs: &[Tensor]) -> (Tensor, Vec<Tensor>) {
        let (u, c1, bufs) = self.moments().update(g, t, bufs);
        let decay = self.lr * self.weight_decay;
        let decayed = match self.cautious {
            false => p * (1.0 - decay),
            true => {
                let same = (&u * p).ge(&Tensor::zeros(&[], p.device()));
                p - &(&(p * &same.to_dtype(DType::F32)) * decay)
            }
        };
        (decayed - u * (self.lr / c1), bufs)
    }
    fn in_place(&self, t: i32) -> Option<Step> {
        let keep = 1.0 - self.lr * self.weight_decay;
        (!self.cautious)
            .then(|| self.moments().in_place(t, self.lr, 0.0, keep))
            .flatten()
    }
}

/// Scales the gradients of `params` so that their joint L2 norm is at most `max_norm`, as
/// `torch.nn.utils.clip_grad_norm_` does. Returns the norm before clipping, the only thing it reads
/// from the device.
pub fn clip_grad_norm(params: &[(String, Param)], grads: &mut Grads, max_norm: f32) -> f32 {
    clip_grad_norm_unread(params, grads, max_norm).map_or(0.0, |norm| norm.item())
}

/// [`clip_grad_norm`] for browsers: the gradients are scaled by the call, and the future only reads
/// the norm.
pub fn clip_grad_norm_async(
    params: &[(String, Param)],
    grads: &mut Grads,
    max_norm: f32,
) -> impl Future<Output = f32> + Send + use<> {
    let norm = clip_grad_norm_unread(params, grads, max_norm).map(|norm| norm.item_async());
    async {
        match norm {
            Some(norm) => norm.await,
            None => 0.0,
        }
    }
}

/// The parameters without repeating those that two layers share, as PyTorch's `parameters()`.
fn distinct(params: &[(String, Param)]) -> Vec<Param> {
    let mut out: Vec<Param> = Vec::with_capacity(params.len());
    for (_, p) in params {
        if !out.iter().any(|q| q.same(p)) {
            out.push(p.clone());
        }
    }
    out
}

/// [`clip_grad_norm`] without waiting for the device: the norm before clipping stays there. `None`
/// without gradients.
pub fn clip_grad_norm_unread(
    params: &[(String, Param)],
    grads: &mut Grads,
    max_norm: f32,
) -> Option<Tensor> {
    let leaves: Vec<Tensor> = distinct(params).iter().map(|p| p.get()).collect();
    no_grad(|| {
        let squares = leaves.iter().filter_map(|p| grads.get(p));
        let squares = squares.map(|g| g.to_float().square().sum());
        let total = squares.reduce(|a, b| &a + &b.to_device(a.device()))?.sqrt();
        let coef = (&Tensor::full(max_norm, &[], total.device()) / &(&total + 1e-6)).minimum(1.0);
        for p in &leaves {
            if let Some(g) = grads.get(p) {
                let scaled = &g.to_float() * &coef.to_device(g.device());
                let scaled = scaled.to_dtype(g.dtype());
                grads.insert(p, scaled);
            }
        }
        Some(total)
    })
}

/// Scales the gradient of each parameter of `params` on its own so that its L2 norm is at most
/// `max_norm`: [`clip_grad_norm`] applied to every parameter alone. Nothing is read back from the
/// device.
pub fn clip_grad_norm_each(params: &[(String, Param)], grads: &mut Grads, max_norm: f32) {
    no_grad(|| {
        for (_, p) in params {
            let p = p.get();
            let Some(g) = grads.get(&p) else { continue };
            let wide = g.to_float();
            let norm = wide.square().sum().sqrt();
            let coef = (&Tensor::full(max_norm, &[], g.device()) / &(norm + 1e-6))
                .minimum(&Tensor::ones(&[], g.device()));
            let clipped = (&wide * &coef).to_dtype(g.dtype());
            grads.insert(&p, clipped);
        }
    })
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

/// Exponential moving average of model parameters.
pub struct Ema {
    decay: f32,
    params: Vec<(String, Param)>,
    shadow: BTreeMap<String, Tensor>,
    updates: i64,
}

impl Ema {
    /// Starts from the values the parameters have now. Each update keeps `decay` of the average.
    pub fn new(params: Vec<(String, Param)>, decay: f32) -> Ema {
        let shadow = params
            .iter()
            .map(|(name, p)| (name.clone(), p.get()))
            .collect();
        Ema {
            decay,
            params,
            shadow,
            updates: 0,
        }
    }

    /// Takes the current values into the average. To be called after each step.
    pub fn update(&mut self) {
        self.updates += 1;
        no_grad(|| {
            for (name, p) in &self.params {
                let current = p.get();
                let old = self.shadow.get(name).unwrap_or(&current);
                let next = &(old * self.decay) + &(&current * (1.0 - self.decay));
                self.shadow.insert(name.clone(), next);
            }
        });
    }

    /// Writes the average into the parameters. The values they had are lost: keep a copy to go on training.
    pub fn apply(&self) {
        no_grad(|| {
            for (name, p) in &self.params {
                if let Some(value) = self.shadow.get(name) {
                    p.set(value);
                }
            }
        });
    }

    /// The average of each parameter, by name.
    pub fn shadow(&self) -> &BTreeMap<String, Tensor> {
        &self.shadow
    }

    /// How many times [`Ema::update`] has run.
    pub fn updates(&self) -> i64 {
        self.updates
    }
}

/// Stochastic weight averaging: maintains the arithmetic mean of parameter snapshots.
pub struct Swa {
    params: Vec<(String, Param)>,
    shadow: BTreeMap<String, Tensor>,
    snapshots: i64,
}

impl Swa {
    /// The values the parameters have now are the first snapshot.
    pub fn new(params: Vec<(String, Param)>) -> Swa {
        let shadow = params
            .iter()
            .map(|(name, p)| (name.clone(), p.get()))
            .collect();
        Swa {
            params,
            shadow,
            snapshots: 1,
        }
    }

    /// Takes the current values as one more snapshot.
    pub fn update(&mut self) {
        self.snapshots += 1;
        let n = self.snapshots as f32;
        no_grad(|| {
            for (name, p) in &self.params {
                let current = p.get();
                let old = self.shadow.get(name).unwrap_or(&current);
                let next = &(old * ((n - 1.0) / n)) + &(&current * (1.0 / n));
                self.shadow.insert(name.clone(), next);
            }
        });
    }

    /// Writes the average into the parameters. The values they had are lost: keep a copy to go on training.
    pub fn apply(&self) {
        no_grad(|| {
            for (name, p) in &self.params {
                if let Some(value) = self.shadow.get(name) {
                    p.set(value);
                }
            }
        });
    }

    /// The average of each parameter, by name.
    pub fn shadow(&self) -> &BTreeMap<String, Tensor> {
        &self.shadow
    }

    /// How many snapshots the average has, the first one included.
    pub fn snapshots(&self) -> i64 {
        self.snapshots
    }
}
