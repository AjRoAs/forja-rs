//! Who decides the actions, and who improves it.

use crate::{Batchable, TransitionBatch};
use forja::nn::Param;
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
