//! Deep Q-learning with a target network and epsilon-greedy exploration.

use crate::{
    ActionContext, Batchable, ExplorationRateInput, Policy, PolicyLearner, PolicyState,
    TransitionBatch, load_state, state_of,
};
use forja::nn::{Module, Param};
use forja::optim::{Optimizer, clip_grad_value};
use forja::{Device, Rng, Tensor, loss, no_grad};
use forja_train::{Adaptor, LossInput};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// A probability of exploring that falls from `start` to `end` as
/// `end + (start - end) e^(-step / decay)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Epsilon {
    /// The probability in the first step.
    pub start: f64,
    /// What it tends to.
    pub end: f64,
    /// Steps in which the distance to `end` falls to `1 / e`.
    pub decay: f64,
}

impl Epsilon {
    /// The probability in `step`, counted from 0.
    pub fn at(&self, step: usize) -> f64 {
        self.end + (self.start - self.end) * (-(step as f64) / self.decay).exp()
    }
}

impl Default for Epsilon {
    fn default() -> Epsilon {
        Epsilon {
            start: 0.9,
            end: 0.01,
            decay: 2500.0,
        }
    }
}

/// How likely the action was to be a random one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exploration {
    /// The probability of a random action.
    pub epsilon: f64,
}

impl Adaptor<ExplorationRateInput> for Exploration {
    fn adapt(&self) -> ExplorationRateInput {
        ExplorationRateInput {
            exploration_rate: self.epsilon,
        }
    }
}

/// Acts with the action of largest value, or at random with probability epsilon.
pub struct EpsilonGreedy<M, O> {
    model: M,
    epsilon: Epsilon,
    /// Explored actions so far.
    step: usize,
    rng: Rng,
    device: Device,
    observation: std::marker::PhantomData<fn() -> O>,
}

impl<M, O> EpsilonGreedy<M, O>
where
    M: Module + Send + 'static,
    O: Batchable<Batch = Tensor>,
{
    /// `model` gives `[n, actions]` for a batch of `n` observations, and is on `device`.
    pub fn new(mut model: M, epsilon: Epsilon, seed: u64, device: &Device) -> Self {
        model.set_training(false);
        EpsilonGreedy {
            model,
            epsilon,
            step: 0,
            rng: Rng::new(seed),
            device: device.clone(),
            observation: std::marker::PhantomData,
        }
    }

    /// The network that values the actions.
    pub fn model(&self) -> &M {
        &self.model
    }
}

impl<M, O> Policy for EpsilonGreedy<M, O>
where
    M: Module + Send + 'static,
    O: Batchable<Batch = Tensor>,
{
    type Observation = O;
    type Action = usize;
    type Context = Exploration;

    fn forward(&mut self, observations: &[O]) -> Tensor {
        let items: Vec<&O> = observations.iter().collect();
        no_grad(|| self.model.forward(&O::batch(&items, &self.device)))
    }

    fn act(
        &mut self,
        observations: &[O],
        deterministic: bool,
    ) -> Vec<ActionContext<usize, Exploration>> {
        let values = self.forward(observations);
        let actions = *values.shape().last().expect("values of the actions");
        let best = values.argmax();
        best.into_iter()
            .map(|best| {
                let mut epsilon = 0.0;
                let mut action = best;
                if !deterministic {
                    epsilon = self.epsilon.at(self.step);
                    self.step += 1;
                    if (self.rng.uniform() as f64) < epsilon {
                        action = self.rng.below(actions);
                    }
                }
                ActionContext {
                    action,
                    context: Exploration { epsilon },
                }
            })
            .collect()
    }

    fn update(&mut self, state: PolicyState) {
        load_state(&self.model.params(), &state).expect("the state of the same network");
    }

    fn state(&self) -> PolicyState {
        state_of(&self.model.params())
    }

    fn to_device(&mut self, device: &Device) {
        self.model
            .params()
            .iter()
            .for_each(|(_, p)| p.to_device(device));
        self.device = device.clone();
    }

    fn resume(&mut self, steps: usize) {
        self.step = steps;
    }
}

/// The loss between the value of the action taken and its target.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum DqnLoss {
    /// Mean squared error.
    #[default]
    Mse,
    /// Quadratic up to an error of 1 and linear beyond, as in the paper's clipping of the error.
    Huber,
}

/// The settings of [`Dqn`].
#[derive(Clone, Debug, PartialEq)]
pub struct DqnConfig {
    /// How much the next step counts.
    pub gamma: f64,
    /// How much of the network goes into the target network after each training step.
    pub tau: f64,
    /// How exploration falls with the steps.
    pub epsilon: Epsilon,
    /// How the error of a value becomes a loss.
    pub loss: DqnLoss,
    /// Chooses the next action with the network and values it with the target one (van Hasselt et
    /// al. 2015), which overestimates less than taking the largest value of the target.
    pub double: bool,
    /// Clamps each gradient to `[-v, v]`.
    pub clip_grad_value: Option<f32>,
    /// Of the exploration of the policies.
    pub seed: u64,
}

impl Default for DqnConfig {
    fn default() -> DqnConfig {
        DqnConfig {
            gamma: 0.99,
            tau: 0.005,
            epsilon: Epsilon::default(),
            loss: DqnLoss::default(),
            double: false,
            clip_grad_value: Some(100.0),
            seed: 0,
        }
    }
}

/// What a training step of [`Dqn`] tells. It adapts to the `Loss` metric.
pub struct DqnOutput {
    /// The mean loss, a scalar.
    pub loss: Tensor,
    /// How many transitions it is the mean of.
    pub count: usize,
}

impl Adaptor<LossInput> for DqnOutput {
    fn adapt(&self) -> LossInput {
        LossInput {
            loss: self.loss.clone(),
            count: self.count,
        }
    }
}

type Build<M> = Arc<dyn Fn(&Device) -> M + Send + Sync>;

/// A network that learns the value of each action, and the slower copy of it that gives the
/// targets. See the [crate] for an example.
pub struct Dqn<M, Opt, O> {
    build: Build<M>,
    model: M,
    target: M,
    optimizer: Opt,
    /// The settings.
    pub config: DqnConfig,
    device: Device,
    /// Policies made, so that each explores in its own way.
    copies: AtomicU64,
    observation: std::marker::PhantomData<fn() -> O>,
}

impl<M, Opt, O> Dqn<M, Opt, O>
where
    M: Module + Send + 'static,
    Opt: Optimizer,
    O: Batchable<Batch = Tensor>,
{
    /// `build` makes the network on a device, `[n, ..]` to `[n, actions]`; it is called again for
    /// the target and for each policy, which then get the weights of the first. `optimizer` gets
    /// the parameters to train.
    pub fn new(
        device: &Device,
        build: impl Fn(&Device) -> M + Send + Sync + 'static,
        optimizer: impl FnOnce(Vec<(String, Param)>) -> Opt,
        config: DqnConfig,
    ) -> Self {
        let model = build(device);
        let target = build(device);
        load_state(&target.params(), &state_of(&model.params()))
            .expect("two networks of one builder");
        target
            .params()
            .iter()
            .for_each(|(_, p)| p.set_require_grad(false));
        let optimizer = optimizer(model.params());
        Dqn {
            build: Arc::new(build),
            model,
            target,
            optimizer,
            config,
            device: device.clone(),
            copies: AtomicU64::new(0),
            observation: std::marker::PhantomData,
        }
    }

    /// The network that learns.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// The slower copy that gives the targets.
    pub fn target(&self) -> &M {
        &self.target
    }

    /// The optimizer, to change its rate.
    pub fn optimizer(&mut self) -> &mut Opt {
        &mut self.optimizer
    }

    /// The loss of a batch, with its history.
    pub fn loss(&mut self, batch: &TransitionBatch<O, usize>) -> Tensor {
        let actions = batch.actions.reshape(&[batch.len, 1]);
        let value = self
            .model
            .forward(&batch.states)
            .take_along_axis(1, &actions)
            .reshape(&[batch.len]);
        let target = no_grad(|| {
            let next = self.target.forward(&batch.next_states);
            let next = if self.config.double {
                let chosen = self.model.forward(&batch.next_states).argmax_axis(1);
                next.take_along_axis(1, &chosen.reshape(&[batch.len, 1]))
            } else {
                next.max_axis(1)
            };
            let alive = &(&batch.dones * -1.0) + 1.0;
            let next = &(&next.reshape(&[batch.len]) * &alive) * self.config.gamma as f32;
            &batch.rewards + &next
        });
        match self.config.loss {
            DqnLoss::Mse => loss::mse(&value, &target, loss::Reduction::Mean),
            DqnLoss::Huber => loss::huber(&value, &target, 1.0, loss::Reduction::Mean),
        }
    }

    /// Moves the target network a fraction `tau` of the way to the network.
    pub fn soft_update(&mut self) {
        let tau = self.config.tau as f32;
        no_grad(|| {
            for ((_, target), (_, model)) in
                self.target.params().iter().zip(self.model.params().iter())
            {
                let (old, new) = (target.get(), model.get());
                // Counters and the like are copied: there is no mean of them.
                if old.dtype().is_float() {
                    target.set(&(&(&old * (1.0 - tau)) + &(&new * tau)));
                } else {
                    target.set(&new);
                }
            }
        })
    }
}

impl<M, Opt, O> PolicyLearner for Dqn<M, Opt, O>
where
    M: Module + Send + 'static,
    Opt: Optimizer,
    O: Batchable<Batch = Tensor>,
{
    type Policy = EpsilonGreedy<M, O>;
    type Output = DqnOutput;

    fn train(&mut self, batch: TransitionBatch<O, usize>) -> DqnOutput {
        self.model.set_training(true);
        let loss = self.loss(&batch);
        let mut grads = loss.backward();
        if let Some(limit) = self.config.clip_grad_value {
            clip_grad_value(&self.model.params(), &mut grads, limit);
        }
        self.optimizer.step(&grads);
        self.soft_update();
        DqnOutput {
            loss: loss.detach(),
            count: batch.len,
        }
    }

    fn policy(&self) -> EpsilonGreedy<M, O> {
        let model = (self.build)(&self.device);
        load_state(&model.params(), &self.state()).expect("two networks of one builder");
        let copy = self.copies.fetch_add(1, Ordering::Relaxed);
        let seed = crate::runner::mix(self.config.seed, copy);
        EpsilonGreedy::new(model, self.config.epsilon, seed, &self.device)
    }

    fn state(&self) -> PolicyState {
        state_of(&self.model.params())
    }

    fn save(&self) -> BTreeMap<String, Tensor> {
        let model = self.state().into_iter();
        let model = model.map(|(n, t)| (format!("model.{n}"), t));
        let target = state_of(&self.target.params()).into_iter();
        let target = target.map(|(n, t)| (format!("target.{n}"), t));
        let optimizer = self.optimizer.state().into_iter();
        let optimizer = optimizer.map(|(n, t)| (format!("optim.{n}"), t));
        model.chain(target).chain(optimizer).collect()
    }

    fn load(&mut self, tensors: &BTreeMap<String, Tensor>) -> forja::Result<()> {
        let part = |prefix: &str| -> BTreeMap<String, Tensor> {
            tensors
                .iter()
                .filter_map(|(n, t)| Some((n.strip_prefix(prefix)?.to_string(), t.clone())))
                .collect()
        };
        let (model, target) = (part("model."), part("target."));
        let before = self.state();
        load_state(&self.model.params(), &model)?;
        let old_target = state_of(&self.target.params());
        let done = load_state(&self.target.params(), &target)
            .and_then(|()| self.optimizer.load_state(&part("optim.")));
        if done.is_err() {
            load_state(&self.model.params(), &before)?;
            load_state(&self.target.params(), &old_target)?;
        }
        done
    }

    fn device(&self) -> Device {
        self.device.clone()
    }
}
