//! Learning rate as a function of the step: nothing to save, a resumed run only needs its step.

/// A learning rate schedule, with the formulas of `torch.optim.lr_scheduler`. `step` counts the
/// optimizer steps already taken, as PyTorch's `last_epoch` when stepping the scheduler once per
/// optimizer step.
#[derive(Clone, Debug)]
pub enum Schedule {
    Constant,
    /// `StepLR`: multiplied by `gamma` every `every` steps.
    Step {
        every: usize,
        gamma: f32,
    },
    /// `ExponentialLR`: multiplied by `gamma` every step.
    Exponential {
        gamma: f32,
    },
    /// `CosineAnnealingLR`: half a cosine from the base rate down to `min_lr` in `steps` steps.
    Cosine {
        steps: usize,
        min_lr: f32,
    },
    /// `LinearLR`: the base rate times a factor going from `from` to `to` in `steps` steps, then
    /// staying at `to`. Warmup is `from: 0.0, to: 1.0`.
    Linear {
        from: f32,
        to: f32,
        steps: usize,
    },
    /// `SequentialLR`: `first` for `steps` steps, then `then` counting from 0.
    Then {
        first: Box<Schedule>,
        steps: usize,
        then: Box<Schedule>,
    },
}

impl Schedule {
    /// Linear warmup from 0 for `warmup` steps, then a cosine down to `min_lr` at step `total`.
    pub fn warmup_cosine(warmup: usize, total: usize, min_lr: f32) -> Schedule {
        Schedule::Then {
            first: Box::new(Schedule::Linear {
                from: 0.0,
                to: 1.0,
                steps: warmup,
            }),
            steps: warmup,
            then: Box::new(Schedule::Cosine {
                steps: total.saturating_sub(warmup),
                min_lr,
            }),
        }
    }

    /// The rate after `step` steps, for a base rate `base`.
    pub fn lr(&self, base: f32, step: usize) -> f32 {
        self.at(base as f64, step) as f32
    }

    fn at(&self, base: f64, step: usize) -> f64 {
        let t = step as f64;
        match self {
            Schedule::Constant => base,
            Schedule::Step { every, gamma } => base * (*gamma as f64).powi((step / every) as i32),
            Schedule::Exponential { gamma } => base * (*gamma as f64).powf(t),
            Schedule::Cosine { steps, min_lr } => {
                let min = *min_lr as f64;
                let phase = std::f64::consts::PI * t / (*steps).max(1) as f64;
                min + (base - min) * (1.0 + phase.cos()) / 2.0
            }
            Schedule::Linear { from, to, steps } => {
                let (from, to) = (*from as f64, *to as f64);
                let done = if *steps == 0 {
                    1.0
                } else {
                    t.min(*steps as f64) / *steps as f64
                };
                base * (from + (to - from) * done)
            }
            Schedule::Then { first, steps, then } => match step.checked_sub(*steps) {
                Some(after) => then.at(base, after),
                None => first.at(base, step),
            },
        }
    }
}
