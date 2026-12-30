//! Soft actor-critic: continuous actions, learned from a memory.

use crate::dqn::weighted;
use crate::policy::{part, prefixed, prefixed_params, soft_update};
use crate::runner::mix;
use crate::{
    ActionContext, Batchable, Policy, PolicyLearner, PolicyState, TransitionBatch, load_state,
    state_of,
};
use forja::nn::{Module, Param};
use forja::optim::Optimizer;
use forja::{Device, Rng, Tensor, loss, no_grad};
use forja_train::{Adaptor, LossInput};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The mean and the logarithm of the deviation, before the squashing: the halves of `[n, 2 k]`.
pub(crate) fn halves(output: &Tensor) -> (Tensor, Tensor) {
    let width = output.shape()[1];
    assert!(
        width > 0 && width.is_multiple_of(2),
        "the actor gives a mean and a deviation for each action, not {width} numbers"
    );
    let k = width / 2;
    // The limits of the paper's code.
    let log_std = output.narrow(1, k, k).clamp(-20.0, 2.0);
    (output.narrow(1, 0, k), log_std)
}

/// `tanh` of a normal number for each action: any value in [-1, 1]. When deterministic, `tanh` of
/// the mean.
pub struct SquashedGaussian<M, O> {
    model: M,
    rng: Rng,
    device: Device,
    observation: std::marker::PhantomData<fn() -> O>,
}

impl<M, O> SquashedGaussian<M, O>
where
    M: Module + Send + 'static,
    O: Batchable<Batch = Tensor>,
{
    /// `model` gives `[n, 2 k]` for `k` actions, the means and then the logarithms of the
    /// deviations, and is on `device`.
    pub fn new(mut model: M, seed: u64, device: &Device) -> Self {
        model.set_training(false);
        SquashedGaussian {
            model,
            rng: Rng::new(seed),
            device: device.clone(),
            observation: std::marker::PhantomData,
        }
    }
}

impl<M, O> Policy for SquashedGaussian<M, O>
where
    M: Module + Send + 'static,
    O: Batchable<Batch = Tensor>,
{
    type Observation = O;
    type Action = Vec<f32>;
    type Context = ();

    fn forward(&mut self, observations: &[O]) -> Tensor {
        let items: Vec<&O> = observations.iter().collect();
        no_grad(|| self.model.forward(&O::batch(&items, &self.device)))
    }

    fn act(&mut self, observations: &[O], deterministic: bool) -> Vec<ActionContext<Vec<f32>, ()>> {
        let (mut x, log_std) = halves(&self.forward(observations));
        if !deterministic {
            let noise = Tensor::randn(x.shape(), &mut self.rng, &self.device);
            x = &x + &(&log_std.exp() * &noise);
        }
        let act = |action: &[f32]| ActionContext {
            action: action.to_vec(),
            context: (),
        };
        let k = x.shape()[1];
        x.tanh().to_vec().chunks(k).map(act).collect()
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

/// The settings of [`Sac`].
#[derive(Clone, Debug, PartialEq)]
pub struct SacConfig {
    /// How much the next step counts.
    pub gamma: f64,
    /// How much of the critics goes into their targets after each training step.
    pub tau: f64,
    /// What entropy is worth at the start, against reward. It is learned.
    pub alpha: f64,
    /// The entropy that `alpha` is moved to reach, in nats; minus the number of actions if `None`.
    pub target_entropy: Option<f64>,
    /// Of the actions of the policies and of those drawn while training.
    pub seed: u64,
}

impl Default for SacConfig {
    fn default() -> SacConfig {
        SacConfig {
            gamma: 0.99,
            tau: 0.005,
            alpha: 1.0,
            target_entropy: None,
            seed: 0,
        }
    }
}

/// What a training step of [`Sac`] tells. Its `Loss` metric is that of the critics.
pub struct SacOutput {
    /// Half the sum of the mean squared errors of the two critics.
    pub critic_loss: Tensor,
    /// The mean of `alpha ln p - Q` for new actions.
    pub actor_loss: Tensor,
    /// What entropy was worth in this step, `[1]`.
    pub alpha: Tensor,
    /// The mean of the distances of the two critics to their target, `[n]`.
    pub errors: Tensor,
    /// How many transitions they are the mean of.
    pub count: usize,
}

impl Adaptor<LossInput> for SacOutput {
    fn adapt(&self) -> LossInput {
        LossInput {
            loss: self.critic_loss.clone(),
            count: self.count,
        }
    }
}

/// Soft actor-critic (Haarnoja et al. 2018) with two critics, their slower copies and a learned
/// price for entropy, in the order of Stable-Baselines3. It goes with
/// [`RlTraining::off_policy`](crate::RlTraining::off_policy).
///
/// Actions are in `[-1, 1]`: the environment scales them. Observations are one row of numbers each,
/// because the critics take them joined to the actions.
///
/// ```no_run
/// use forja::nn::{Linear, Module, Param};
/// use forja::optim::AdamW;
/// use forja::{Device, Rng, Tensor};
/// use forja_rl::{OffPolicyConfig, Pendulum, RlTraining, Sac, SacConfig};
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
/// // Three numbers seen, one action: a mean and a deviation.
/// let mut learner: Sac<_, _, AdamW, [f32; 3]> = Sac::new(
///     &Device::cpu(),
///     move |d| net(3, 2, 0, d),
///     move |d| [net(4, 1, 1, d), net(4, 1, 2, d)],
///     |params| AdamW::new(params, 1e-3, 0.0),
///     SacConfig::default(),
/// );
/// RlTraining::new("runs/sac", Pendulum::new, &mut learner)
///     .off_policy(OffPolicyConfig { warmup_steps: 1000, ..OffPolicyConfig::default() })
///     .run()?;
/// # Ok::<(), forja_train::Error>(())
/// ```
pub struct Sac<A, C, Opt, O> {
    build: Arc<dyn Fn(&Device) -> A + Send + Sync>,
    actor: A,
    critics: [C; 2],
    targets: [C; 2],
    log_alpha: Param,
    /// Of the actor, of the critics and of `log_alpha`.
    optimizers: [Opt; 3],
    /// The settings.
    pub config: SacConfig,
    device: Device,
    rng: Rng,
    /// Policies made, so that each draws its own actions.
    copies: AtomicU64,
    observation: std::marker::PhantomData<fn() -> O>,
}

/// What the parameters of each optimizer are called, in their order.
const PARTS: [&str; 3] = ["actor.", "critic.", "log_alpha"];

fn pair(name: &str, nets: &[impl Module; 2]) -> Vec<(String, Param)> {
    let mut all = prefixed_params(&format!("{name}.0."), &nets[0]);
    all.extend(prefixed_params(&format!("{name}.1."), &nets[1]));
    all
}

impl<A, C, Opt, O> Sac<A, C, Opt, O>
where
    A: Module + Send + 'static,
    C: Module,
    Opt: Optimizer,
    O: Batchable<Batch = Tensor>,
{
    /// `actor` makes on a device the network from `[n, d]` to `[n, 2 k]`, the means of `k` actions
    /// and then the logarithms of their deviations; it is called again for each policy, which then
    /// gets the weights of the first. `critics` makes two networks from `[n, d + k]` to `[n, 1]`,
    /// which should start different; it is called again for the targets. `optimizer` is called three
    /// times: with the parameters `actor.*`, with `critic.*` and with `log_alpha`.
    pub fn new(
        device: &Device,
        actor: impl Fn(&Device) -> A + Send + Sync + 'static,
        critics: impl Fn(&Device) -> [C; 2],
        optimizer: impl Fn(Vec<(String, Param)>) -> Opt,
        config: SacConfig,
    ) -> Self {
        assert!(config.alpha > 0.0, "alpha is {}, not above 0", config.alpha);
        let build = Arc::new(actor);
        let actor = build(device);
        let (critics, targets) = (critics(device), critics(device));
        let frozen = pair("", &targets);
        load_state(&frozen, &state_of(&pair("", &critics))).expect("networks of one builder");
        frozen.iter().for_each(|(_, p)| p.set_require_grad(false));
        let log_alpha = Param::new(&Tensor::full(config.alpha.ln() as f32, &[1], device));
        let optimizers = [
            optimizer(prefixed_params("actor.", &actor)),
            optimizer(pair("critic", &critics)),
            optimizer(vec![("log_alpha".to_string(), log_alpha.clone())]),
        ];
        Sac {
            build,
            actor,
            critics,
            targets,
            log_alpha,
            optimizers,
            device: device.clone(),
            rng: Rng::new(mix(config.seed, u64::MAX)),
            config,
            copies: AtomicU64::new(0),
            observation: std::marker::PhantomData,
        }
    }

    /// The network that decides.
    pub fn actor(&self) -> &A {
        &self.actor
    }

    /// The networks that value an action in a state.
    pub fn critics(&self) -> &[C; 2] {
        &self.critics
    }

    /// The optimizers of the actor, of the critics and of the price of entropy, to change their
    /// rates.
    pub fn optimizers(&mut self) -> &mut [Opt; 3] {
        &mut self.optimizers
    }

    /// Every parameter by its name in a checkpoint.
    fn params(&self) -> Vec<(String, Param)> {
        let mut all = prefixed_params("actor.", &self.actor);
        all.extend(pair("critic", &self.critics));
        all.extend(pair("target", &self.targets));
        all.push(("log_alpha".to_string(), self.log_alpha.clone()));
        all
    }

    /// The actions that `noise` gives, `[n, k]`, and the logarithms of their densities, `[n]`.
    fn draw(&self, states: &Tensor, noise: &Tensor) -> (Tensor, Tensor) {
        let (mean, log_std) = halves(&self.actor.forward(states));
        let x = &mean + &(&log_std.exp() * noise);
        let normal = &(&noise.square() * -0.5) - &log_std;
        let normal = normal - 0.5 * std::f32::consts::TAU.ln();
        // ln(1 - tanh(x)^2), which does not lose its digits where tanh is almost 1.
        let slope = (&(&x + &(&x * -2.0).softplus()) * -2.0) + 2.0 * std::f32::consts::LN_2;
        let log_prob = (&normal - &slope).sum_axis(1).reshape(&[x.shape()[0]]);
        (x.tanh(), log_prob)
    }

    /// The smallest of the values of two critics, `[n]`.
    fn value(critics: &[C; 2], states: &Tensor, actions: &Tensor) -> Tensor {
        let [a, b] = Self::both(critics, states, actions);
        a.minimum(&b)
    }

    fn both(critics: &[C; 2], states: &Tensor, actions: &Tensor) -> [Tensor; 2] {
        let input = Tensor::cat(&[states, actions], 1);
        let n = states.shape()[0];
        [0, 1].map(|i| critics[i].forward(&input).reshape(&[n]))
    }

    /// A training step with the standard normal numbers given instead of drawn, `[n, k]` each:
    /// `noise` for the actions in the states of the batch and `next_noise` for those in the next
    /// ones. It is what [`PolicyLearner::train`] does, for comparing with another implementation.
    pub fn train_with(
        &mut self,
        batch: &TransitionBatch<O, Vec<f32>>,
        noise: &Tensor,
        next_noise: &Tensor,
    ) -> SacOutput {
        self.actor.set_training(true);
        self.critics.iter_mut().for_each(|c| c.set_training(true));
        let c = self.config.clone();
        let alpha = self.log_alpha.get().detach().exp();
        let (actions, log_prob) = self.draw(&batch.states, noise);

        let wanted = c.target_entropy.unwrap_or(-(noise.shape()[1] as f64)) as f32;
        let lack = (log_prob.detach() + wanted).mean();
        let grads = (&self.log_alpha.get() * &lack).neg().sum().backward();
        self.optimizers[2].step(&grads);

        let target = no_grad(|| {
            let (actions, log_prob) = self.draw(&batch.next_states, next_noise);
            let next = Self::value(&self.targets, &batch.next_states, &actions);
            let next = &next - &(&log_prob * &alpha);
            let alive = &(&batch.dones * -1.0) + 1.0;
            &batch.rewards + &(&(&next * &alive) * c.gamma as f32)
        });
        let losses = Self::both(&self.critics, &batch.states, &batch.actions)
            .map(|value| loss::mse(&value, &target, loss::Reduction::None));
        let critic_loss = &weighted(&(&losses[0] + &losses[1]), batch.weights.as_ref()) * 0.5;
        let errors = no_grad(|| &(&losses[0].sqrt() + &losses[1].sqrt()) * 0.5);
        self.optimizers[1].step(&critic_loss.backward());

        // With the critics as they are now. Their gradients are not used.
        let value = Self::value(&self.critics, &batch.states, &actions);
        let actor_loss = (&(&log_prob * &alpha) - &value).mean();
        self.optimizers[0].step(&actor_loss.backward());

        for (target, critic) in self.targets.iter().zip(&self.critics) {
            soft_update(target, critic, c.tau as f32);
        }
        SacOutput {
            critic_loss: critic_loss.detach(),
            actor_loss: actor_loss.detach(),
            alpha,
            errors,
            count: batch.len,
        }
    }
}

impl<A, C, Opt, O> PolicyLearner for Sac<A, C, Opt, O>
where
    A: Module + Send + 'static,
    C: Module,
    Opt: Optimizer,
    O: Batchable<Batch = Tensor>,
{
    type Policy = SquashedGaussian<A, O>;
    type Output = SacOutput;

    fn train(&mut self, batch: TransitionBatch<O, Vec<f32>>) -> SacOutput {
        let shape = batch.actions.shape().to_vec();
        let noise = Tensor::randn(&shape, &mut self.rng, &self.device);
        let next_noise = Tensor::randn(&shape, &mut self.rng, &self.device);
        self.train_with(&batch, &noise, &next_noise)
    }

    fn errors(output: &SacOutput) -> Option<Tensor> {
        Some(output.errors.clone())
    }

    fn policy(&self) -> SquashedGaussian<A, O> {
        let model = (self.build)(&self.device);
        load_state(&model.params(), &self.state()).expect("two networks of one builder");
        let copy = self.copies.fetch_add(1, Ordering::Relaxed);
        SquashedGaussian::new(model, mix(self.config.seed, copy), &self.device)
    }

    fn state(&self) -> PolicyState {
        state_of(&self.actor.params())
    }

    fn save(&self) -> BTreeMap<String, Tensor> {
        let mut all = state_of(&self.params());
        for optimizer in &self.optimizers {
            all.extend(prefixed("optim.", optimizer.state()));
        }
        all
    }

    fn load(&mut self, tensors: &BTreeMap<String, Tensor>) -> forja::Result<()> {
        let params = self.params();
        let before = state_of(&params);
        let old: Vec<_> = self.optimizers.iter().map(|o| o.state()).collect();
        load_state(&params, tensors)?;
        let saved = part(tensors, "optim.");
        for (i, name) in PARTS.iter().enumerate() {
            let own = saved.iter().filter(|(n, _)| n.starts_with(name));
            let own = own.map(|(n, t)| (n.clone(), t.clone())).collect();
            if let Err(e) = self.optimizers[i].load_state(&own) {
                load_state(&params, &before)?;
                for (optimizer, old) in self.optimizers.iter_mut().zip(&old) {
                    optimizer.load_state(old)?;
                }
                return Err(e);
            }
        }
        Ok(())
    }

    fn device(&self) -> Device {
        self.device.clone()
    }
}
