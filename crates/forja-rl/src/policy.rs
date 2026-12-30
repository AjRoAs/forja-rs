//! Who decides the actions, and who improves it.

use crate::{Batchable, StepOf, TransitionBatch};
use forja::nn::{Module, Param};
use forja::{Device, Tensor, no_grad};
use std::collections::BTreeMap;

/// The parameters of a policy by name: what a learner hands to the copies that act, and what goes
/// into a checkpoint.
pub type PolicyState = BTreeMap<String, Tensor>;

/// The values of `params` as they are now; later steps do not change them.
pub fn state_of(params: &[(String, Param)]) -> PolicyState {
    params
        .iter()
        .map(|(name, p)| (name.clone(), p.get().detach()))
        .collect()
}

/// Copies `state` into `params`, each on the device where it already is. Every parameter must be in
/// it with its shape, and on an error nothing changes.
pub fn load_state(params: &[(String, Param)], state: &PolicyState) -> forja::Result<()> {
    let mut found = Vec::with_capacity(params.len());
    for (name, p) in params {
        let value = state
            .get(name)
            .ok_or_else(|| forja::Error::Format(format!("the state has no {name}")))?;
        let current = p.get();
        if value.shape() != current.shape() {
            return Err(forja::Error::Format(format!(
                "{name} has shape {:?}, and the state {:?}",
                current.shape(),
                value.shape()
            )));
        }
        found.push((p, value.to_device(current.device())));
    }
    no_grad(|| found.into_iter().for_each(|(p, value)| p.set(&value)));
    Ok(())
}

/// The parameters of `net` with `prefix` before their names.
pub(crate) fn prefixed_params(prefix: &str, net: &impl Module) -> Vec<(String, Param)> {
    let params = net.params().into_iter();
    params.map(|(n, p)| (format!("{prefix}{n}"), p)).collect()
}

/// `state` with `prefix` before its names.
pub(crate) fn prefixed(prefix: &str, state: PolicyState) -> PolicyState {
    let state = state.into_iter();
    state.map(|(n, t)| (format!("{prefix}{n}"), t)).collect()
}

/// What [`prefixed`] put in `state`, with its names.
pub(crate) fn part(state: &PolicyState, prefix: &str) -> PolicyState {
    state
        .iter()
        .filter_map(|(n, t)| Some((n.strip_prefix(prefix)?.to_string(), t.clone())))
        .collect()
}

/// Moves `target` a fraction `tau` of the way to `model`.
pub(crate) fn soft_update<M: Module>(target: &M, model: &M, tau: f32) {
    no_grad(|| {
        for ((_, target), (_, model)) in target.params().iter().zip(model.params().iter()) {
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

/// An action with what there is to say about the decision, such as the exploration rate.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionContext<A, C> {
    /// What to do.
    pub action: A,
    /// What there is to say about it.
    pub context: C,
}

/// Maps a batch of observations to actions.
pub trait Policy: Send + 'static {
    /// What the policy sees.
    type Observation: Clone + Send + 'static;
    /// What it decides.
    type Action: Clone + Send + 'static;
    /// What it tells about each decision; `()` for nothing.
    type Context: Clone + Send + 'static;

    /// The parameters of the distribution of the actions of each observation, `[n, ..]`: values,
    /// logits, means.
    fn forward(&mut self, observations: &[Self::Observation]) -> Tensor;

    /// One action for each observation, in order. With `deterministic`, the best one, without
    /// exploring.
    fn act(
        &mut self,
        observations: &[Self::Observation],
        deterministic: bool,
    ) -> Vec<ActionContext<Self::Action, Self::Context>>;

    /// Takes new parameters. What is not a parameter, such as how far the exploration has gone,
    /// stays.
    fn update(&mut self, state: PolicyState);

    /// The parameters, for [`Policy::update`] of a copy.
    fn state(&self) -> PolicyState;

    /// Moves to the device where it will act.
    fn to_device(&mut self, device: &Device);

    /// Continues a run that had taken `steps` steps, for schedules that depend on them.
    fn resume(&mut self, _steps: usize) {}
}

/// Trains a policy from batches of past transitions.
pub trait PolicyLearner {
    /// The policy that it trains.
    type Policy: Policy<Observation: Batchable<Batch: Send>, Action: Batchable<Batch: Send>>;
    /// What a training step tells the metrics.
    type Output;

    /// One training step.
    fn train(
        &mut self,
        batch: TransitionBatch<
            <Self::Policy as Policy>::Observation,
            <Self::Policy as Policy>::Action,
        >,
    ) -> Self::Output;

    /// How far off the value of each transition of the batch was, `[n]`, for a memory with a
    /// [`Priority`](crate::Priority). `None`, the default, if the learner does not tell.
    fn errors(_output: &Self::Output) -> Option<Tensor> {
        None
    }

    /// A new copy of the policy as it is now, for acting: training does not change it until it is
    /// given [`PolicyLearner::state`].
    fn policy(&self) -> Self::Policy;

    /// The parameters of the policy as they are now.
    fn state(&self) -> PolicyState;

    /// Everything needed to go on training: parameters and optimizer.
    fn save(&self) -> BTreeMap<String, Tensor>;

    /// Restores [`PolicyLearner::save`]. On an error nothing changes.
    fn load(&mut self, tensors: &BTreeMap<String, Tensor>) -> forja::Result<()>;

    /// Where the batches must be.
    fn device(&self) -> Device;
}

/// A learner that takes only what its policy has just done, such as [`ActorCritic`](crate::ActorCritic).
pub trait OnPolicyLearner: PolicyLearner {
    /// Learns from a rollout: steps that the policy took with the parameters of
    /// [`PolicyLearner::state`] as they are now, those of each environment in order. Gives what
    /// each optimizer step tells.
    fn learn(&mut self, rollout: &[StepOf<Self::Policy>]) -> Vec<Self::Output>;

    /// How many environment steps one optimizer step was made from.
    fn count(output: &Self::Output) -> usize;
}
