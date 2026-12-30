//! Reinforcement learning for forja-rs, optional: nothing in forja-rs needs this crate.
//!
//! - [`Environment`]: what an agent acts in. [`CartPole`] and [`Pendulum`] are two.
//! - [`Policy`] decides the actions and [`PolicyLearner`] improves it: [`Dqn`] and [`Sac`] from a
//!   memory, and [`ActorCritic`] (PPO and A2C) from what the policy has just done.
//! - [`TransitionBuffer`]: the memory of past steps, from which batches are drawn.
//! - [`LockstepLoop`] and [`AsyncEnvLoop`] run environments in parallel; [`AsyncPolicy`] serves
//!   many of them from one thread, batching what they ask.
//! - [`RlTraining`]: the whole run, off-policy or on-policy, with the metrics, checkpoints, stopping rules, logs
//!   and panel of `forja-train`.
//!
//! ```
//! use forja::nn::{Linear, Module, Param};
//! use forja::optim::AdamW;
//! use forja::{Device, Rng, Tensor};
//! use forja_rl::{CartPole, CumulativeRewardMetric, Dqn, DqnConfig, OffPolicyConfig, RlTraining};
//! use forja_train::{Loss, Split};
//!
//! struct Net(Linear, Linear);
//!
//! impl Module for Net {
//!     fn forward(&self, x: &Tensor) -> Tensor {
//!         self.1.forward(&self.0.forward(x).relu())
//!     }
//!     fn params(&self) -> Vec<(String, Param)> {
//!         let first = self.0.params().into_iter().map(|(n, p)| (format!("0.{n}"), p));
//!         let second = self.1.params().into_iter().map(|(n, p)| (format!("1.{n}"), p));
//!         first.chain(second).collect()
//!     }
//! }
//!
//! # fn main() -> forja_train::Result<()> {
//! let build = |d: &Device| {
//!     let mut rng = Rng::new(0);
//!     Net(Linear::new(4, 32, true, &mut rng, d), Linear::new(32, 2, true, &mut rng, d))
//! };
//! let mut learner: Dqn<Net, AdamW, [f32; 4]> = Dqn::new(
//!     &Device::cpu(),
//!     build,
//!     |params| AdamW::new(params, 1e-3, 0.0),
//!     DqnConfig::default(),
//! );
//! # let dir = std::env::temp_dir().join(format!("forja-rl-doc-{}", std::process::id()));
//! let report = RlTraining::new(&dir, CartPole::new, &mut learner)
//!     .off_policy(OffPolicyConfig { num_envs: 4, ..OffPolicyConfig::default() })
//!     .steps(400)
//!     .epoch_steps(200)
//!     .metric_train(Loss::new())
//!     .metric_episode(CumulativeRewardMetric::new())
//!     .quiet()
//!     .run()?;
//! assert!(report.history.last("Reward", &Split::Valid).unwrap() > 0.0);
//! # std::fs::remove_dir_all(dir)?;
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

mod actor_critic;
mod async_policy;
mod buffer;
mod cartpole;
mod dqn;
mod env;
mod metrics;
mod pendulum;
mod policy;
mod runner;
mod sac;
mod training;

pub use actor_critic::{
    ActionHead, ActorCritic, ActorCriticConfig, ActorCriticOutput, ActorPolicy, CategoricalPolicy, Continuous, Discrete,
    GaussianPolicy,
};
pub use async_policy::AsyncPolicy;
pub use buffer::{Batchable, Priority, Transition, TransitionBatch, TransitionBuffer};
pub use cartpole::CartPole;
pub use dqn::{Dqn, DqnConfig, DqnLoss, DqnOutput, Epsilon, EpsilonGreedy, Exploration};
pub use env::{Environment, EnvironmentInit, StepResult};
pub use metrics::{
    CumulativeRewardInput, CumulativeRewardMetric, EpisodeLengthInput, EpisodeLengthMetric,
    ExplorationRateInput, ExplorationRateMetric,
};
pub use pendulum::Pendulum;
pub use policy::{
    ActionContext, OnPolicyLearner, Policy, PolicyLearner, PolicyState, load_state, state_of,
};
pub use runner::{
    AsyncEnvLoop, EnvLoop, EpisodeSummary, LockstepLoop, StepOf, TimeStep, Trajectory, TrajectoryOf,
};
pub use sac::{Sac, SacConfig, SacOutput, SquashedGaussian};
pub use training::{Monitor, OffPolicyConfig, OnPolicyConfig, Report, RlTraining, Strategy};
