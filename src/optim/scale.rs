//! Loss scaling for training in `F16`.

use std::prelude::v1::*;
use super::Optimizer;
use crate::{DType, Device, Error, Grads, Result, Tensor};
use std::collections::BTreeMap;

/// Dynamic loss scaling, as `torch.amp.GradScaler`, around an optimizer. In `F16` small gradients
/// round to 0; multiplying the loss by a large scale keeps them, and the gradients are divided by
/// it again before the step. A step whose gradients overflowed is skipped and the scale halves;
/// after `growth_interval` good steps in a row it doubles.
///
/// ```no_run
/// # use forja::{optim::{AdamW, LossScaler, Optimizer}, nn::{Linear, Module}, Device, Rng, Tensor};
/// # let (model, x) = (Linear::new(4, 4, true, &mut Rng::new(0), &Device::cpu()), Tensor::ones(&[1, 4], &Device::cpu()));
/// let mut opt = LossScaler::new(AdamW::new(model.params(), 1e-3, 0.01));
/// let loss = model.forward(&x).square().mean();
/// let grads = opt.scale_loss(&loss).backward();
/// opt.step(&grads); // divides by the scale; skipped on overflow
/// ```
///
/// Its scale and counter go into [`Optimizer::state`] as `grad_scaler.scale` and
/// `grad_scaler.growth_tracker`, with the optimizer's own state.
pub struct LossScaler<O> {
    /// The optimizer that gets the gradients without the scale.
    pub optimizer: O,
    /// What the scale is multiplied by after `growth_interval` good steps.
    pub growth_factor: f32,
    /// What the scale is multiplied by after an overflow.
    pub backoff_factor: f32,
    /// Good steps in a row before the scale grows.
    pub growth_interval: i32,
    scale: f32,
    growth_tracker: i32,
    /// Set by [`LossScaler::unscale`]: whether this step's gradients were finite.
    unscaled: Option<bool>,
    skipped: bool,
}

const SCALE: &str = "grad_scaler.scale";
const TRACKER: &str = "grad_scaler.growth_tracker";

impl<O: Optimizer> LossScaler<O> {
    /// PyTorch's defaults: scale 2^16, doubled after 2000 good steps, halved on overflow.
    pub fn new(optimizer: O) -> LossScaler<O> {
        LossScaler {
            optimizer,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            scale: 65536.0,
            growth_tracker: 0,
            unscaled: None,
            skipped: false,
        }
    }
    /// Starts from this scale instead of 2^16.
    pub fn with_scale(mut self, scale: f32) -> LossScaler<O> {
        self.scale = scale;
        self
    }
    /// What the loss is multiplied by now.
    pub fn scale(&self) -> f32 {
        self.scale
    }
    /// `loss` times the scale: call `backward` on this.
    pub fn scale_loss(&self, loss: &Tensor) -> Tensor {
        loss * self.scale
    }
    /// Divides `grads` by the scale now, for clipping or inspecting them before
    /// [`Optimizer::step`], which then uses them as they are. Returns whether all are finite.
    /// The gradients come back in `F32`: dividing `F16` ones in `F16` would lose the small values
    /// again.
    pub fn unscale(&mut self, grads: &mut Grads) -> bool {
        assert!(self.unscaled.is_none(), "unscale called twice before step");
        *grads = self.unscaled(grads);
        let finite = grads.is_finite();
        self.unscaled = Some(finite);
        finite
    }
    fn unscaled(&self, grads: &Grads) -> Grads {
        let inv = 1.0 / self.scale;
        grads.map(|g| &g.to_float() * inv)
    }
    /// Whether the last step was skipped because its gradients overflowed.
    pub fn skipped(&self) -> bool {
        self.skipped
    }
}

impl<O: Optimizer> Optimizer for LossScaler<O> {
    fn step(&mut self, grads: &Grads) {
        let finite = match self.unscaled.take() {
            Some(finite) => {
                if finite {
                    self.optimizer.step(grads);
                }
                finite
            }
            None => {
                let grads = self.unscaled(grads);
                let finite = grads.is_finite();
                if finite {
                    self.optimizer.step(&grads);
                }
                finite
            }
        };
        self.skipped = !finite;
        if finite {
            self.growth_tracker += 1;
            if self.growth_tracker == self.growth_interval {
                self.scale *= self.growth_factor;
                self.growth_tracker = 0;
            }
        } else {
            self.scale *= self.backoff_factor;
            self.growth_tracker = 0;
        }
    }
    fn lr(&self) -> f32 {
        self.optimizer.lr()
    }
    fn set_lr(&mut self, lr: f32) {
        self.optimizer.set_lr(lr);
    }
    fn rates(&self) -> Vec<f32> {
        self.optimizer.rates()
    }
    fn set_rates(&mut self, rates: &[f32]) {
        self.optimizer.set_rates(rates);
    }
    fn state(&self) -> BTreeMap<String, Tensor> {
        let mut out = self.optimizer.state();
        let cpu = Device::cpu();
        out.insert(SCALE.into(), Tensor::from_vec(vec![self.scale], &[1], &cpu));
        let tracker = Tensor::from_i32(vec![self.growth_tracker], &[1], &cpu);
        out.insert(TRACKER.into(), tracker);
        out
    }
    fn load_state(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let mut inner = state.clone();
        let (scale, tracker) = (inner.remove(SCALE), inner.remove(TRACKER));
        let (scale, tracker) = match (scale, tracker) {
            (Some(s), Some(t)) if s.len() == 1 && t.len() == 1 => {
                (s.to_dtype(DType::F32).to_vec()[0], t.to_vec_i32()[0])
            }
            (None, None) => (self.scale, self.growth_tracker),
            _ => return Err(Error::Format("loss scaler state incomplete".into())),
        };
        self.optimizer.load_state(&inner)?;
        (self.scale, self.growth_tracker) = (scale, tracker);
        Ok(())
    }
}
