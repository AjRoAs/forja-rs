//! PPO and A2C: a network that decides, and another that values the states.

use crate::policy::{part, prefixed, prefixed_params};
use crate::runner::mix;
use crate::sac::halves;
use crate::{
    ActionContext, Batchable, OnPolicyLearner, Policy, PolicyLearner, PolicyState, StepOf,
    TimeStep, TransitionBatch, load_state, state_of,
};
use forja::distribution::{Categorical, Distribution, Normal};
use forja::nn::{Module, Param};
use forja::optim::{Optimizer, clip_grad_norm_unread};
use forja::{Device, Rng, Tensor, loss, no_grad};
use forja_train::{Adaptor, LossInput};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// What the numbers of the actor mean, [`Discrete`] or [`Continuous`]. Another distribution is another implementation.
pub trait ActionHead: Send + 'static {
    /// What the environment takes.
    type Action: Batchable<Batch = Tensor>;
    /// An action for each row of `output`, drawn with `rng` or, without it, the best one.
    fn act(output: &Tensor, rng: Option<&mut Rng>) -> Vec<Self::Action>;
    /// The logarithm of the probability of `actions`, `[n]`, and the entropy of each row, `[n]`.
    fn judge(output: &Tensor, actions: &Tensor) -> (Tensor, Tensor);
}

/// One action of several: the network gives their logits, `[n, actions]`.
pub struct Discrete;

impl ActionHead for Discrete {
    type Action = usize;
    fn act(logits: &Tensor, rng: Option<&mut Rng>) -> Vec<usize> {
        match rng {
            None => logits.argmax(),
            Some(rng) => {
                let drawn = Categorical::new(logits).sample(&[], rng);
                drawn.to_vec_i32().into_iter().map(|a| a as usize).collect()
            }
        }
    }
    fn judge(logits: &Tensor, actions: &Tensor) -> (Tensor, Tensor) {
        let policy = Categorical::new(logits);
        (policy.log_prob(actions), policy.entropy())
    }
}

/// `k` numbers, each normal: the network gives `[n, 2 k]`, their means and then the logarithms of their deviations, held
/// between -20 and 2.
///
/// They have no limits, and the environment cuts what is past its own, as with Stable-Baselines3. There the deviations
/// do not depend on what is seen: for that, give the network a parameter `[k]` and join it to the means of every row.
pub struct Continuous;

impl ActionHead for Continuous {
    type Action = Vec<f32>;
    fn act(output: &Tensor, rng: Option<&mut Rng>) -> Vec<Vec<f32>> {
        let (mut x, log_std) = halves(output);
        if let Some(rng) = rng {
            let noise = Tensor::randn(x.shape(), rng, x.device());
            x = &x + &(&log_std.exp() * &noise);
        }
        x.to_vec().chunks(x.shape()[1]).map(<[f32]>::to_vec).collect()
    }
    fn judge(output: &Tensor, actions: &Tensor) -> (Tensor, Tensor) {
        let (mean, log_std) = halves(output);
        assert_eq!(actions.shape(), mean.shape(), "actions for a network of {} numbers", output.shape()[1]);
        let policy = Normal::new(mean, log_std.exp());
        let rows = |t: Tensor| t.sum_axis(1).reshape(&[actions.shape()[0]]);
        (rows(policy.log_prob(actions)), rows(policy.entropy()))
    }
}

/// Draws each action from the distribution that a network gives; the best one when deterministic.
pub struct ActorPolicy<M, O, H> {
    model: M,
    rng: Rng,
    device: Device,
    kinds: std::marker::PhantomData<fn() -> (O, H)>,
}

/// Draws each action with the probabilities that a network gives; the most likely one when deterministic.
pub type CategoricalPolicy<M, O> = ActorPolicy<M, O, Discrete>;

/// Draws the numbers of each action around the means that a network gives; the means when deterministic.
pub type GaussianPolicy<M, O> = ActorPolicy<M, O, Continuous>;

impl<M, O, H> ActorPolicy<M, O, H>
where
    M: Module + Send + 'static,
    O: Batchable<Batch = Tensor>,
    H: ActionHead,
{
    /// `model` gives what [`Discrete`] or [`Continuous`] take for a batch of `n` observations, and is on `device`.
    pub fn new(mut model: M, seed: u64, device: &Device) -> Self {
        model.set_training(false);
        ActorPolicy {
            model,
            rng: Rng::new(seed),
            device: device.clone(),
            kinds: std::marker::PhantomData,
        }
    }
}

impl<M, O, H> Policy for ActorPolicy<M, O, H>
where
    M: Module + Send + 'static,
    O: Batchable<Batch = Tensor>,
    H: ActionHead,
{
    type Observation = O;
    type Action = H::Action;
    type Context = ();

    fn forward(&mut self, observations: &[O]) -> Tensor {
        let items: Vec<&O> = observations.iter().collect();
        no_grad(|| self.model.forward(&O::batch(&items, &self.device)))
    }

    fn act(&mut self, observations: &[O], deterministic: bool) -> Vec<ActionContext<H::Action, ()>> {
        let output = self.forward(observations);
        let actions = H::act(&output, (!deterministic).then_some(&mut self.rng));
        let act = |action| ActionContext {
            action,
            context: (),
        };
        actions.into_iter().map(act).collect()
    }

    fn update(&mut self, state: PolicyState) {
        load_state(&self.model.params(), &state).expect("the state of the same network");
    }

    fn state(&self) -> PolicyState {
        state_of(&self.model.params())
    }

    fn to_device(&mut self, device: &Device) {
        let params = self.model.params();
        params.iter().for_each(|(_, p)| p.to_device(device));
        self.device = device.clone();
    }
}

/// The settings of [`ActorCritic`]. [`ActorCriticConfig::ppo`] and [`ActorCriticConfig::a2c`] have
/// the defaults of Stable-Baselines3.
#[derive(Clone, Debug, PartialEq)]
pub struct ActorCriticConfig {
    /// How much the next step counts.
    pub gamma: f64,
    /// From 0, where an advantage looks one step ahead, to 1, where it adds up all the rewards that
    /// were seen (generalized advantage estimation, Schulman et al. 2015).
    pub gae_lambda: f64,
    /// PPO's limit to how far the probability of an action may move, as a ratio, before it stops
    /// pushing. `None` for the plain policy gradient of A2C.
    pub clip: Option<f32>,
    /// Passes over each rollout. More than one needs [`ActorCriticConfig::clip`].
    pub epochs: usize,
    /// Steps in each batch; the whole rollout if it has fewer.
    pub batch_size: usize,
    /// Gives the advantages of each batch mean 0 and deviation 1.
    pub normalize_advantages: bool,
    /// How much the mean squared error of the values counts in the loss.
    pub value_coef: f32,
    /// How much the entropy of the actions is rewarded.
    pub entropy_coef: f32,
    /// Limits the joint norm of the gradients of both networks.
    pub clip_grad_norm: Option<f32>,
    /// Of the actions of the policies and the order of the batches.
    pub seed: u64,
}

impl ActorCriticConfig {
    /// Proximal policy optimization (Schulman et al. 2017).
    pub fn ppo() -> ActorCriticConfig {
        ActorCriticConfig {
            gamma: 0.99,
            gae_lambda: 0.95,
            clip: Some(0.2),
            epochs: 10,
            batch_size: 64,
            normalize_advantages: true,
            value_coef: 0.5,
            entropy_coef: 0.0,
            clip_grad_norm: Some(0.5),
            seed: 0,
        }
    }

    /// Advantage actor-critic (Mnih et al. 2016): one step with the whole rollout. It goes with
    /// short rollouts, of 5 steps or so.
    pub fn a2c() -> ActorCriticConfig {
        ActorCriticConfig {
            gae_lambda: 1.0,
            clip: None,
            epochs: 1,
            batch_size: usize::MAX,
            normalize_advantages: false,
            ..ActorCriticConfig::ppo()
        }
    }
}

/// What a training step of [`ActorCritic`] tells. It adapts to the `Loss` metric.
pub struct ActorCriticOutput {
    /// What is minimized, a scalar: the three that follow with their coefficients.
    pub loss: Tensor,
    /// The part of the policy.
    pub policy_loss: Tensor,
    /// The mean squared error of the values.
    pub value_loss: Tensor,
    /// The mean entropy of the actions, in nats.
    pub entropy: Tensor,
    /// How many steps they are the mean of.
    pub count: usize,
}

impl Adaptor<LossInput> for ActorCriticOutput {
    fn adapt(&self) -> LossInput {
        LossInput {
            loss: self.loss.clone(),
            count: self.count,
        }
    }
}

/// The advantage of each step. Those of one environment must be in order. An episode that is cut
/// counts the value of where it was left; one that is done does not.
fn advantages<O, A, C>(
    steps: &[TimeStep<O, A, C>],
    values: &[f64],
    next_values: &[f64],
    gamma: f64,
    lambda: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; steps.len()];
    // The advantage of the step that follows, in each environment.
    let mut after: BTreeMap<usize, f64> = BTreeMap::new();
    for (i, step) in steps.iter().enumerate().rev() {
        let next = if step.transition.done {
            0.0
        } else {
            next_values[i]
        };
        let delta = step.transition.reward as f64 + gamma * next - values[i];
        let after = after.entry(step.env_id).or_insert(0.0);
        let rest = if step.is_last() { 0.0 } else { *after };
        out[i] = delta + gamma * lambda * rest;
        *after = out[i];
    }
    out
}

/// Mean 0 and deviation 1, as Stable-Baselines3. A single one stays as it is.
fn normalize(x: &mut [f64]) {
    if x.len() < 2 {
        return;
    }
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (x.len() - 1) as f64;
    x.iter_mut()
        .for_each(|v| *v = (*v - mean) / (variance.sqrt() + 1e-8));
}

/// A network that decides (the actor) and one that values the states (the critic), trained by PPO
/// or A2C from what the policy has just done. It goes with
/// [`RlTraining::on_policy`](crate::RlTraining::on_policy).
///
/// The actions are one of several, or numbers with `ActorCritic<_, _, _, _, Continuous>`: see [`ActionHead`].
///
/// ```no_run
/// use forja::nn::{Linear, Module, Param};
/// use forja::optim::AdamW;
/// use forja::{Device, Rng, Tensor};
/// use forja_rl::{ActorCritic, ActorCriticConfig, CartPole, OnPolicyConfig, RlTraining};
///
/// # struct Net(Linear, Linear);
/// # impl Module for Net {
/// #     fn forward(&self, x: &Tensor) -> Tensor {
/// #         self.1.forward(&self.0.forward(x).tanh())
/// #     }
/// #     fn params(&self) -> Vec<(String, Param)> {
/// #         let first = self.0.params().into_iter().map(|(n, p)| (format!("0.{n}"), p));
/// #         let second = self.1.params().into_iter().map(|(n, p)| (format!("1.{n}"), p));
/// #         first.chain(second).collect()
/// #     }
/// # }
/// // `Net` has two layers, with 64 numbers between them.
/// let net = |inputs: usize, outputs: usize, seed: u64, d: &Device| {
///     let mut rng = Rng::new(seed);
///     let first = Linear::new(inputs, 64, true, &mut rng, d);
///     Net(first, Linear::new(64, outputs, true, &mut rng, d))
/// };
/// let device = Device::cpu();
/// let mut learner: ActorCritic<_, _, AdamW, [f32; 4]> = ActorCritic::new(
///     &device,
///     move |d| net(4, 2, 0, d),
///     net(4, 1, 1, &device),
///     |params| AdamW::new(params, 3e-4, 0.0),
///     ActorCriticConfig::ppo(),
/// );
/// RlTraining::new("runs/ppo", CartPole::new, &mut learner)
///     .on_policy(OnPolicyConfig::default())
///     .run()?;
/// # Ok::<(), forja_train::Error>(())
/// ```
pub struct ActorCritic<A, C, Opt, O, H = Discrete> {
    build: Arc<dyn Fn(&Device) -> A + Send + Sync>,
    actor: A,
    critic: C,
    optimizer: Opt,
    /// The settings.
    pub config: ActorCriticConfig,
    device: Device,
    rng: Rng,
    /// Policies made, so that each draws its own actions.
    copies: AtomicU64,
    kinds: std::marker::PhantomData<fn() -> (O, H)>,
}

impl<A, C, Opt, O, H> ActorCritic<A, C, Opt, O, H>
where
    A: Module + Send + 'static,
    C: Module,
    Opt: Optimizer,
    O: Batchable<Batch = Tensor>,
    H: ActionHead,
{
    /// `actor` makes on a device the network from `[n, ..]` to what [`Discrete`] or [`Continuous`] take; it is
    /// called again for each policy, which then gets the weights of the first. `critic`, on `device`, goes
    /// to `[n, 1]`. `optimizer` gets the parameters of both, named `actor.` and `critic.`.
    ///
    /// Panics with no passes or empty batches, or with several passes and no
    /// [`ActorCriticConfig::clip`]: past the first one the plain gradient is no longer that of the
    /// policy that acted.
    pub fn new(
        device: &Device,
        actor: impl Fn(&Device) -> A + Send + Sync + 'static,
        critic: C,
        optimizer: impl FnOnce(Vec<(String, Param)>) -> Opt,
        config: ActorCriticConfig,
    ) -> Self {
        assert!(config.epochs > 0, "no passes over a rollout");
        assert!(config.batch_size > 0, "batches of no steps");
        assert!(
            config.epochs == 1 || config.clip.is_some(),
            "several passes over a rollout need `clip`"
        );
        let build = Arc::new(actor);
        let actor = build(device);
        let optimizer = optimizer(both(&actor, &critic));
        ActorCritic {
            build,
            actor,
            critic,
            optimizer,
            device: device.clone(),
            rng: Rng::new(mix(config.seed, u64::MAX)),
            config,
            copies: AtomicU64::new(0),
            kinds: std::marker::PhantomData,
        }
    }

    /// The network that decides.
    pub fn actor(&self) -> &A {
        &self.actor
    }

    /// The network that values the states.
    pub fn critic(&self) -> &C {
        &self.critic
    }

    /// The optimizer, to change its rate.
    pub fn optimizer(&mut self) -> &mut Opt {
        &mut self.optimizer
    }

    /// The logarithm of the probability of `actions`, and the entropy of each row.
    fn decide(&self, states: &Tensor, actions: &Tensor) -> (Tensor, Tensor) {
        H::judge(&self.actor.forward(states), actions)
    }

    fn values(&self, states: &Tensor) -> Tensor {
        let n = states.shape()[0];
        self.critic.forward(states).reshape(&[n])
    }

    /// One optimizer step. `old` has the logarithms of the probabilities before the first one.
    fn step(
        &mut self,
        states: &Tensor,
        actions: &Tensor,
        old: &Tensor,
        advantages: &Tensor,
        returns: &Tensor,
    ) -> ActorCriticOutput {
        let c = &self.config;
        let (log_prob, entropy) = self.decide(states, actions);
        let gain = match c.clip {
            Some(clip) => {
                let ratio = (&log_prob - old).exp();
                let limited = ratio.clamp(1.0 - clip, 1.0 + clip);
                (&ratio * advantages).minimum(&(&limited * advantages))
            }
            None => &log_prob * advantages,
        };
        let policy_loss = gain.mean().neg();
        let value_loss = loss::mse(&self.values(states), returns, loss::Reduction::Mean);
        let entropy = entropy.mean();
        let loss =
            &(&policy_loss + &(&value_loss * c.value_coef)) - &(&entropy * c.entropy_coef);
        let mut grads = loss.backward();
        if let Some(limit) = c.clip_grad_norm {
            clip_grad_norm_unread(&both(&self.actor, &self.critic), &mut grads, limit);
        }
        self.optimizer.step(&grads);
        ActorCriticOutput {
            loss: loss.detach(),
            policy_loss: policy_loss.detach(),
            value_loss: value_loss.detach(),
            entropy: entropy.detach(),
            count: advantages.len(),
        }
    }
}

fn both(actor: &impl Module, critic: &impl Module) -> Vec<(String, Param)> {
    let mut all = prefixed_params("actor.", actor);
    all.extend(prefixed_params("critic.", critic));
    all
}

impl<A, C, Opt, O, H> OnPolicyLearner for ActorCritic<A, C, Opt, O, H>
where
    A: Module + Send + 'static,
    C: Module,
    Opt: Optimizer,
    O: Batchable<Batch = Tensor>,
    H: ActionHead,
{
    fn learn(&mut self, rollout: &[StepOf<Self::Policy>]) -> Vec<ActorCriticOutput> {
        assert!(!rollout.is_empty(), "learning from no steps");
        let (n, device) = (rollout.len(), self.device.clone());
        let column = |v: &[f64]| {
            let v: Vec<f32> = v.iter().map(|&v| v as f32).collect();
            Tensor::from_vec(v, &[n], &device)
        };
        let transitions: Vec<_> = rollout.iter().map(|s| &s.transition).collect();
        let all = TransitionBatch::new(&transitions, &device);

        // Before learning, and so with the parameters that acted.
        self.actor.set_training(false);
        self.critic.set_training(false);
        let (old, values, next) = no_grad(|| {
            let (old, _) = self.decide(&all.states, &all.actions);
            let values = self.values(&all.states).to_vec_f64();
            (old, values, self.values(&all.next_states).to_vec_f64())
        });
        let c = self.config.clone();
        let gains = advantages(rollout, &values, &next, c.gamma, c.gae_lambda);
        let returns: Vec<f64> = gains.iter().zip(&values).map(|(a, v)| a + v).collect();
        let returns = column(&returns);

        self.actor.set_training(true);
        self.critic.set_training(true);
        let mut order: Vec<usize> = (0..n).collect();
        let mut outputs = Vec::new();
        for _ in 0..c.epochs {
            self.rng.shuffle(&mut order);
            for rows in order.chunks(c.batch_size) {
                let mut gains: Vec<f64> = rows.iter().map(|&i| gains[i]).collect();
                if c.normalize_advantages {
                    normalize(&mut gains);
                }
                let gains = gains.into_iter().map(|v| v as f32).collect();
                let gains = Tensor::from_vec(gains, &[rows.len()], &device);
                let rows: Vec<u32> = rows.iter().map(|&i| i as u32).collect();
                let pick = |t: &Tensor| t.index_select(0, &rows);
                outputs.push(self.step(
                    &pick(&all.states),
                    &pick(&all.actions),
                    &pick(&old),
                    &gains,
                    &pick(&returns),
                ));
            }
        }
        outputs
    }

    fn count(output: &ActorCriticOutput) -> usize {
        output.count
    }
}

impl<A, C, Opt, O, H> PolicyLearner for ActorCritic<A, C, Opt, O, H>
where
    A: Module + Send + 'static,
    C: Module,
    Opt: Optimizer,
    O: Batchable<Batch = Tensor>,
    H: ActionHead,
{
    type Policy = ActorPolicy<A, O, H>;
    type Output = ActorCriticOutput;

    /// Panics: transitions out of a memory are not those of the current policy. See
    /// [`OnPolicyLearner::learn`].
    fn train(&mut self, _: TransitionBatch<O, H::Action>) -> ActorCriticOutput {
        panic!("PPO and A2C do not learn from a memory: use RlTraining::on_policy");
    }

    fn policy(&self) -> ActorPolicy<A, O, H> {
        let model = (self.build)(&self.device);
        load_state(&model.params(), &self.state()).expect("two networks of one builder");
        let copy = self.copies.fetch_add(1, Ordering::Relaxed);
        ActorPolicy::new(model, mix(self.config.seed, copy), &self.device)
    }

    fn state(&self) -> PolicyState {
        state_of(&self.actor.params())
    }

    fn save(&self) -> BTreeMap<String, Tensor> {
        let mut all = state_of(&both(&self.actor, &self.critic));
        all.extend(prefixed("optim.", self.optimizer.state()));
        all
    }

    fn load(&mut self, tensors: &BTreeMap<String, Tensor>) -> forja::Result<()> {
        let params = both(&self.actor, &self.critic);
        let before = state_of(&params);
        load_state(&params, tensors)?;
        let done = self.optimizer.load_state(&part(tensors, "optim."));
        if done.is_err() {
            load_state(&params, &before)?;
        }
        done
    }

    fn device(&self) -> Device {
        self.device.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Transition;

    /// By hand, with gamma 0.5 and lambda 0.5: two environments mixed, one that ends and one cut.
    #[test]
    fn advantages_stop_where_episodes_do() {
        let step = |env_id, reward, done, truncated| TimeStep {
            env_id,
            transition: Transition {
                state: (),
                next_state: (),
                action: (),
                reward,
                done,
            },
            truncated,
            ep_len: 1,
            cum_reward: 0.0,
            context: (),
        };
        let steps = [
            step(0, 1.0, false, false),
            step(1, 2.0, false, true),
            step(0, 3.0, true, false),
            step(1, 4.0, false, false),
            step(0, 5.0, false, false),
        ];
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        let next = [10.0, 20.0, f64::NAN, 40.0, 50.0];
        let got = advantages(&steps, &values, &next, 0.5, 0.5);
        // The last ones first: 5 + 25 - 5; 4 + 20 - 4; 3 - 3, whose next value is not read;
        // 2 + 10 - 2, cut; 1 + 5 - 1 + 0.25 * 0.
        assert_eq!(got, [5.0, 10.0, 0.0, 20.0, 25.0]);
        // Without an end between them they add up.
        let steps = [step(0, 1.0, false, false), step(0, 1.0, false, false)];
        assert_eq!(advantages(&steps, &[0.0; 2], &[0.0; 2], 0.5, 0.5), [1.25, 1.0]);
    }
}
