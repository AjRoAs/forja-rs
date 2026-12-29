//! Learning rate as a function of the step, and [`Plateau`], which follows a metric instead.

use std::prelude::v1::*;
use crate::{Error, Result};
use std::f64::consts::PI;

/// A learning rate schedule, with the formulas of `torch.optim.lr_scheduler`. `step` counts the
/// optimizer steps already taken, as PyTorch's `last_epoch` when stepping the scheduler once per
/// optimizer step. Nothing to save: a resumed run only needs its step.
#[derive(Clone, Debug)]
pub enum Schedule {
    /// The base rate, always.
    Constant,
    /// `StepLR`: multiplied by `gamma` every `every` steps.
    Step {
        /// Steps between two changes.
        every: usize,
        /// What the rate is multiplied by.
        gamma: f32,
    },
    /// `ExponentialLR`: multiplied by `gamma` every step.
    Exponential {
        /// What the rate is multiplied by.
        gamma: f32,
    },
    /// `CosineAnnealingLR`: half a cosine from the base rate down to `min_lr` in `steps` steps.
    Cosine {
        /// How many steps it takes to come down.
        steps: usize,
        /// The rate at the end, which stays.
        min_lr: f32,
    },
    /// `LinearLR`: the base rate times a factor going from `from` to `to` in `steps` steps, then
    /// staying at `to`. Warmup is `from: 0.0, to: 1.0`.
    Linear {
        /// The factor at the start.
        from: f32,
        /// The factor at the end, which stays.
        to: f32,
        /// How many steps it takes from one to the other.
        steps: usize,
    },
    /// `SequentialLR`: `first` for `steps` steps, then `then` counting from 0.
    Then {
        /// The first schedule.
        first: Box<Schedule>,
        /// How many steps it lasts.
        steps: usize,
        /// What follows, which counts its steps from 0.
        then: Box<Schedule>,
    },
    /// The schedule of "Attention is all you need", as Burn's `NoamLrScheduler` with the base
    /// rate as its factor: `base / √size * min(1 / √s, s / warmup^1.5)` with `s = step + 1`.
    Noam {
        /// Steps in which the rate rises.
        warmup: usize,
        /// The size of the model.
        size: usize,
    },
    /// The base rate times the product of the factors of the schedules (each one's rate for a
    /// base of 1): a warmup times a decay, say.
    Product(Vec<Schedule>),
    /// The sum of the rates of the schedules.
    Sum(Vec<Schedule>),
    /// The mean of the rates of the schedules.
    Mean(Vec<Schedule>),
    /// `OneCycleLR`, with the base rate as `max_lr`: from `max_lr / div_factor` up to `max_lr` in
    /// the first `pct_start` of `total` steps, then down to `max_lr / div_factor /
    /// final_div_factor`, by half cosines or straight lines. `three_phase` comes back to the
    /// initial rate before the final descent. The momentum goes the other way: see
    /// [`Schedule::momentum`].
    OneCycle {
        /// How many steps the cycle has.
        total: usize,
        /// The part of them in which the rate rises.
        pct_start: f32,
        /// How many times lower the first rate is than the largest.
        div_factor: f32,
        /// How many times lower the last rate is than the first.
        final_div_factor: f32,
        /// In straight lines instead of half cosines.
        linear: bool,
        /// Whether to come back to the first rate before the final descent.
        three_phase: bool,
    },
}

/// The phases of `OneCycleLR`: last step and the start and end values of each, as factors of
/// `(initial, max, min)` for the rate and of `(max momentum, base momentum)` for the momentum.
struct Phase {
    end: f64,
    lr: (usize, usize),
    momentum: (usize, usize),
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

    /// `OneCycleLR` with PyTorch's defaults: 30 % up, division by 25 and then by 10^4, cosines.
    pub fn one_cycle(total: usize) -> Schedule {
        Schedule::OneCycle {
            total,
            pct_start: 0.3,
            div_factor: 25.0,
            final_div_factor: 1e4,
            linear: false,
            three_phase: false,
        }
    }

    /// The rate after `step` steps, for a base rate `base`.
    pub fn lr(&self, base: f32, step: usize) -> f32 {
        self.at(base as f64, step) as f32
    }

    /// The momentum of a [`Schedule::OneCycle`] after `step` steps (SGD's `momentum` or Adam's
    /// `beta1`): from `max` down to `base` while the rate rises, and back. PyTorch's defaults are
    /// 0.85 and 0.95. `None` for other schedules.
    pub fn momentum(&self, step: usize, base: f32, max: f32) -> Option<f32> {
        let values = [max as f64, base as f64];
        self.cycle_phase(step, |phase, pct| {
            let (a, b) = (values[phase.momentum.0], values[phase.momentum.1]);
            self.anneal(a, b, pct)
        })
        .map(|m| m as f32)
    }

    fn anneal(&self, start: f64, end: f64, pct: f64) -> f64 {
        match self {
            Schedule::OneCycle { linear: true, .. } => (end - start) * pct + start,
            _ => end + (start - end) / 2.0 * ((PI * pct).cos() + 1.0),
        }
    }

    /// Finds the phase of `step` and its progress, as PyTorch's `OneCycleLR.get_lr`.
    fn cycle_phase(&self, step: usize, value: impl Fn(&Phase, f64) -> f64) -> Option<f64> {
        let &Schedule::OneCycle {
            total,
            pct_start,
            three_phase,
            ..
        } = self
        else {
            return None;
        };
        let (total, pct) = (total as f64, pct_start as f64);
        let phases = match three_phase {
            false => vec![
                Phase {
                    end: pct * total - 1.0,
                    lr: (0, 1),
                    momentum: (0, 1),
                },
                Phase {
                    end: total - 1.0,
                    lr: (1, 2),
                    momentum: (1, 0),
                },
            ],
            true => vec![
                Phase {
                    end: pct * total - 1.0,
                    lr: (0, 1),
                    momentum: (0, 1),
                },
                Phase {
                    end: 2.0 * pct * total - 2.0,
                    lr: (1, 0),
                    momentum: (1, 0),
                },
                Phase {
                    end: total - 1.0,
                    lr: (0, 2),
                    momentum: (0, 0),
                },
            ],
        };
        let step = step as f64;
        let mut start = 0.0;
        for (i, phase) in phases.iter().enumerate() {
            if step <= phase.end || i == phases.len() - 1 {
                return Some(value(phase, (step - start) / (phase.end - start)));
            }
            start = phase.end;
        }
        unreachable!()
    }

    fn at(&self, base: f64, step: usize) -> f64 {
        let t = step as f64;
        match self {
            Schedule::Constant => base,
            Schedule::Step { every, gamma } => base * (*gamma as f64).powi((step / every) as i32),
            Schedule::Exponential { gamma } => base * (*gamma as f64).powf(t),
            Schedule::Cosine { steps, min_lr } => {
                let min = *min_lr as f64;
                let phase = PI * t / (*steps).max(1) as f64;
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
            Schedule::Noam { warmup, size } => {
                let s = t + 1.0;
                let (warmup, size) = (*warmup as f64, *size as f64);
                base * size.powf(-0.5) * s.powf(-0.5).min(s * warmup.powf(-1.5))
            }
            Schedule::Product(all) => base * all.iter().map(|s| s.at(1.0, step)).product::<f64>(),
            Schedule::Sum(all) => all.iter().map(|s| s.at(base, step)).sum(),
            Schedule::Mean(all) => {
                all.iter().map(|s| s.at(base, step)).sum::<f64>() / all.len().max(1) as f64
            }
            Schedule::OneCycle {
                div_factor,
                final_div_factor,
                ..
            } => {
                let initial = base / *div_factor as f64;
                let rates = [initial, base, initial / *final_div_factor as f64];
                let value =
                    |phase: &Phase, pct| self.anneal(rates[phase.lr.0], rates[phase.lr.1], pct);
                self.cycle_phase(step, value).unwrap()
            }
        }
    }
}

/// `ReduceLROnPlateau`: divides the rate when a metric stops improving. Unlike a [`Schedule`] it
/// has state, which [`Plateau::state`] gives as text for the metadata of
/// [`crate::io::save_checkpoint`].
#[derive(Clone, Debug)]
pub struct Plateau {
    /// Whether larger values of the metric are better (accuracy) instead of smaller (loss).
    pub maximize: bool,
    /// The rate is multiplied by this when the metric stalls.
    pub factor: f64,
    /// Evaluations without improvement tolerated before reducing.
    pub patience: usize,
    /// How much better a value must be to count as an improvement.
    pub threshold: f64,
    /// Whether `threshold` is relative to the best value (`true`) or absolute.
    pub relative: bool,
    /// Evaluations to wait after a reduction before counting again.
    pub cooldown: usize,
    /// The rate never goes below this.
    pub min_lr: f64,
    /// Reductions smaller than this are skipped.
    pub eps: f64,
    lr: f64,
    best: f64,
    bad: usize,
    cooling: usize,
}

impl Plateau {
    /// PyTorch's defaults for a metric to minimize: factor 0.1, patience 10, relative threshold
    /// 1e-4, no cooldown, no minimum.
    pub fn new(lr: f32) -> Plateau {
        Plateau {
            maximize: false,
            factor: 0.1,
            patience: 10,
            threshold: 1e-4,
            relative: true,
            cooldown: 0,
            min_lr: 0.0,
            eps: 1e-8,
            lr: lr as f64,
            best: f64::INFINITY,
            bad: 0,
            cooling: 0,
        }
    }
    /// For a metric where larger is better.
    pub fn maximizing(mut self) -> Plateau {
        self.maximize = true;
        self.best = f64::NEG_INFINITY;
        self
    }

    /// The rate to use now.
    pub fn lr(&self) -> f32 {
        self.lr as f32
    }

    fn better(&self, value: f64) -> bool {
        match (self.maximize, self.relative) {
            (false, true) => value < self.best * (1.0 - self.threshold),
            (false, false) => value < self.best - self.threshold,
            (true, true) => value > self.best * (1.0 + self.threshold),
            (true, false) => value > self.best + self.threshold,
        }
    }

    /// Records one evaluation of the metric and returns the rate to use from now on.
    pub fn step(&mut self, metric: f32) -> f32 {
        let value = metric as f64;
        if self.better(value) {
            self.best = value;
            self.bad = 0;
        } else {
            self.bad += 1;
        }
        if self.cooling > 0 {
            self.cooling -= 1;
            self.bad = 0;
        }
        if self.bad > self.patience {
            let new = (self.lr * self.factor).max(self.min_lr);
            if self.lr - new > self.eps {
                self.lr = new;
            }
            self.cooling = self.cooldown;
            self.bad = 0;
        }
        self.lr as f32
    }

    /// The rate, the best value and the counters, exactly.
    pub fn state(&self) -> String {
        let (lr, best) = (self.lr.to_bits(), self.best.to_bits());
        format!("{lr:016x} {best:016x} {} {}", self.bad, self.cooling)
    }

    /// Goes on from what [`Plateau::state`] gave. An error if the text is something else.
    pub fn load_state(&mut self, state: &str) -> Result<()> {
        let bad = || Error::Format(format!("plateau state {state:?}"));
        let parts: Vec<&str> = state.split(' ').collect();
        let [lr, best, count, cooling] = parts[..] else {
            return Err(bad());
        };
        let float = |s| {
            u64::from_str_radix(s, 16)
                .map(f64::from_bits)
                .map_err(|_| bad())
        };
        let (lr, best) = (float(lr)?, float(best)?);
        let (count, cooling) = (
            count.parse().map_err(|_| bad())?,
            cooling.parse().map_err(|_| bad())?,
        );
        (self.lr, self.best, self.bad, self.cooling) = (lr, best, count, cooling);
        Ok(())
    }
}
