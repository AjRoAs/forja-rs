//! The loops that make agents and environments meet.

use crate::{AsyncPolicy, Environment, EnvironmentInit, Policy, PolicyState, Transition};
use forja::no_grad;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, sync_channel};
use std::thread::{self, JoinHandle};

/// A step of one environment, with where it stands in its episode.
#[derive(Clone, Debug)]
pub struct TimeStep<O, A, C> {
    /// Which environment of the loop.
    pub env_id: usize,
    /// What happened.
    pub transition: Transition<O, A>,
    /// The episode was cut; with [`Transition::done`](crate::Transition::done), either ends it.
    pub truncated: bool,
    /// Steps of the episode so far, this one included.
    pub ep_len: usize,
    /// Sum of the rewards of the episode so far.
    pub cum_reward: f64,
    /// What the policy told about the decision.
    pub context: C,
}

impl<O, A, C> TimeStep<O, A, C> {
    /// Whether the episode ends here.
    pub fn is_last(&self) -> bool {
        self.transition.done || self.truncated
    }

    /// The totals of the episode, if it ends here.
    pub fn summary(&self) -> Option<EpisodeSummary> {
        self.is_last().then_some(EpisodeSummary {
            episode_length: self.ep_len,
            cum_reward: self.cum_reward,
        })
    }
}

/// The time steps of one whole episode, in order.
#[derive(Clone, Debug)]
pub struct Trajectory<O, A, C> {
    /// The steps, from the first one on.
    pub timesteps: Vec<TimeStep<O, A, C>>,
}

impl<O, A, C> Trajectory<O, A, C> {
    /// The totals of the episode. `None` if it is not whole.
    pub fn summary(&self) -> Option<EpisodeSummary> {
        self.timesteps.last()?.summary()
    }
}

/// The totals of an episode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpisodeSummary {
    /// How many steps it had.
    pub episode_length: usize,
    /// The sum of its rewards.
    pub cum_reward: f64,
}

/// The time step of a policy.
pub type StepOf<P> =
    TimeStep<<P as Policy>::Observation, <P as Policy>::Action, <P as Policy>::Context>;
/// The trajectory of a policy.
pub type TrajectoryOf<P> =
    Trajectory<<P as Policy>::Observation, <P as Policy>::Action, <P as Policy>::Context>;

/// Environments that a policy acts in. The policy sees the state of the environment through `From`,
/// and the environment gets its action through `From` too.
pub trait EnvLoop<P: Policy> {
    /// The next `count` time steps, of all the environments together. Episodes that end start
    /// again by themselves.
    fn run_steps(&mut self, count: usize) -> Vec<StepOf<P>>;
    /// `count` whole episodes, shared evenly among the environments, because taking the first ones
    /// to finish would favour the short ones.
    fn run_episodes(&mut self, count: usize) -> Vec<TrajectoryOf<P>>;
    /// Gives new parameters to the policy that acts.
    fn update_policy(&mut self, state: PolicyState);
    /// The parameters of the policy that acts.
    fn policy_state(&self) -> PolicyState;
}

/// The seed of environment `index` of a loop with seed `seed`.
pub(crate) fn mix(seed: u64, index: u64) -> u64 {
    forja::Rng::new(seed ^ index.wrapping_mul(0xD6E8_FEB8_6659_FD93)).next_u64()
}

/// One environment and where its episode stands.
struct Running<E> {
    env: E,
    id: usize,
    ep_len: usize,
    cum_reward: f64,
}

impl<E: Environment> Running<E> {
    fn new(env_init: &impl EnvironmentInit<E>, seed: u64, id: usize) -> Running<E> {
        let mut env = env_init.init(mix(seed, id as u64));
        env.reset();
        Running {
            env,
            id,
            ep_len: 0,
            cum_reward: 0.0,
        }
    }

    fn reset(&mut self) {
        self.env.reset();
        self.ep_len = 0;
        self.cum_reward = 0.0;
    }

    fn step<O, A, C>(&mut self, state: O, action: A, context: C) -> TimeStep<O, A, C>
    where
        O: Clone + From<E::State>,
        A: Clone,
        E::Action: From<A>,
    {
        let result = self.env.step(E::Action::from(action.clone()));
        self.ep_len += 1;
        self.cum_reward += result.reward;
        let step = TimeStep {
            env_id: self.id,
            transition: Transition {
                state,
                next_state: O::from(result.next_state),
                action,
                reward: result.reward as f32,
                done: result.done,
            },
            truncated: result.truncated,
            ep_len: self.ep_len,
            cum_reward: self.cum_reward,
            context,
        };
        if step.is_last() {
            self.reset();
        }
        step
    }
}

/// Environments stepped in turns on this thread, with one pass of the policy for all of them.
/// The same seeds give the same time steps.
pub struct LockstepLoop<E: Environment, P: Policy> {
    envs: Vec<Running<E>>,
    policy: P,
    deterministic: bool,
    ready: VecDeque<StepOf<P>>,
}

impl<E, P> LockstepLoop<E, P>
where
    E: Environment,
    P: Policy,
    P::Observation: From<E::State>,
    E::Action: From<P::Action>,
{
    /// `count` environments, each with a seed that comes from `seed`. With `deterministic` the
    /// policy does not explore. Panics if `count` is 0.
    pub fn new(
        count: usize,
        env_init: &impl EnvironmentInit<E>,
        policy: P,
        seed: u64,
        deterministic: bool,
    ) -> Self {
        assert!(count > 0, "a loop with no environment");
        LockstepLoop {
            envs: (0..count)
                .map(|id| Running::new(env_init, seed, id))
                .collect(),
            policy,
            deterministic,
            ready: VecDeque::new(),
        }
    }

    /// The policy that acts.
    pub fn policy(&mut self) -> &mut P {
        &mut self.policy
    }

    /// One step of each environment in `which`.
    fn advance(&mut self, which: &[usize]) -> Vec<StepOf<P>> {
        let states: Vec<P::Observation> = which
            .iter()
            .map(|&i| P::Observation::from(self.envs[i].env.state()))
            .collect();
        let decisions = no_grad(|| self.policy.act(&states, self.deterministic));
        assert_eq!(
            decisions.len(),
            states.len(),
            "a policy gives one action for each observation"
        );
        which
            .iter()
            .zip(states)
            .zip(decisions)
            .map(|((&i, state), d)| self.envs[i].step(state, d.action, d.context))
            .collect()
    }
}

impl<E, P> EnvLoop<P> for LockstepLoop<E, P>
where
    E: Environment,
    P: Policy,
    P::Observation: From<E::State>,
    E::Action: From<P::Action>,
{
    fn run_steps(&mut self, count: usize) -> Vec<StepOf<P>> {
        let all: Vec<usize> = (0..self.envs.len()).collect();
        while self.ready.len() < count {
            let steps = self.advance(&all);
            self.ready.extend(steps);
        }
        self.ready.drain(..count).collect()
    }

    fn run_episodes(&mut self, count: usize) -> Vec<TrajectoryOf<P>> {
        self.ready.clear();
        self.envs.iter_mut().for_each(Running::reset);
        let n = self.envs.len();
        let mut left: Vec<usize> = (0..n)
            .map(|i| count / n + usize::from(i < count % n))
            .collect();
        let mut current: Vec<Vec<StepOf<P>>> = (0..n).map(|_| Vec::new()).collect();
        let mut done = Vec::with_capacity(count);
        while done.len() < count {
            let which: Vec<usize> = (0..n).filter(|&i| left[i] > 0).collect();
            for step in self.advance(&which) {
                let id = step.env_id;
                let last = step.is_last();
                current[id].push(step);
                if last {
                    left[id] -= 1;
                    done.push(Trajectory {
                        timesteps: std::mem::take(&mut current[id]),
                    });
                }
            }
        }
        done
    }

    fn update_policy(&mut self, state: PolicyState) {
        self.policy.update(state);
    }

    fn policy_state(&self) -> PolicyState {
        self.policy.state()
    }
}

/// Environments on a thread each, which ask a shared [`AsyncPolicy`] for their actions and do not
/// wait for each other. For environments that take long to step. The order of the time steps
/// depends on the threads, so two runs differ.
///
/// The threads run ahead of the reader by at most about two steps for each environment.
pub struct AsyncEnvLoop<P: Policy> {
    agent: AsyncPolicy<P>,
    /// `None` only while it is dropped.
    steps: Option<Receiver<Result<StepOf<P>, String>>>,
    threads: Vec<JoinHandle<()>>,
}

impl<P: Policy> AsyncEnvLoop<P> {
    /// `count` environments, each in a thread of its own, which share `agent`.
    pub fn new<E, EI>(
        count: usize,
        env_init: &EI,
        agent: AsyncPolicy<P>,
        seed: u64,
        deterministic: bool,
    ) -> AsyncEnvLoop<P>
    where
        E: Environment,
        EI: EnvironmentInit<E>,
        P::Observation: From<E::State>,
        E::Action: From<P::Action>,
    {
        assert!(count > 0, "a loop with no environment");
        let (sender, receiver) = sync_channel(count);
        let threads = (0..count)
            .map(|id| {
                let (env_init, sender, mut agent) =
                    (env_init.clone(), sender.clone(), agent.clone());
                let run = move || {
                    let run = || {
                        let mut running = Running::new(&env_init, seed, id);
                        loop {
                            let state = P::Observation::from(running.env.state());
                            let decision = agent
                                .act(std::slice::from_ref(&state), deterministic)
                                .pop()
                                .expect("a policy gives one action for each observation");
                            let step = running.step(state, decision.action, decision.context);
                            // The loop was dropped.
                            if sender.send(Ok(step)).is_err() {
                                return;
                            }
                        }
                    };
                    if let Err(panic) = catch_unwind(AssertUnwindSafe(run)) {
                        let text = panic.downcast_ref::<&str>().map(|s| s.to_string());
                        let text = text.or_else(|| panic.downcast_ref::<String>().cloned());
                        let why = format!("environment {id} failed: {}", text.unwrap_or_default());
                        let _ = sender.send(Err(why));
                    }
                };
                thread::Builder::new()
                    .name(format!("forja-env-{id}"))
                    .spawn(run)
                    .expect("cannot start a thread")
            })
            .collect();
        AsyncEnvLoop {
            agent,
            steps: Some(receiver),
            threads,
        }
    }

    fn next(&mut self) -> StepOf<P> {
        let steps = self.steps.as_ref().expect("not dropped");
        match steps.recv() {
            Ok(Ok(step)) => step,
            Ok(Err(why)) => panic!("{why}"),
            Err(_) => panic!("every environment stopped"),
        }
    }
}

impl<P: Policy> EnvLoop<P> for AsyncEnvLoop<P> {
    fn run_steps(&mut self, count: usize) -> Vec<StepOf<P>> {
        (0..count).map(|_| self.next()).collect()
    }

    /// Episodes that begin from now on, or that had begun and whose steps were not read yet.
    fn run_episodes(&mut self, count: usize) -> Vec<TrajectoryOf<P>> {
        let n = self.threads.len();
        let mut left: Vec<usize> = (0..n)
            .map(|i| count / n + usize::from(i < count % n))
            .collect();
        let mut current: Vec<Vec<StepOf<P>>> = (0..n).map(|_| Vec::new()).collect();
        let mut done = Vec::with_capacity(count);
        while done.len() < count {
            let step = self.next();
            let id = step.env_id;
            // Half an episode, read in part by an earlier call, is not one.
            if left[id] == 0 || (current[id].is_empty() && step.ep_len != 1) {
                continue;
            }
            let last = step.is_last();
            current[id].push(step);
            if last {
                left[id] -= 1;
                done.push(Trajectory {
                    timesteps: std::mem::take(&mut current[id]),
                });
            }
        }
        done
    }

    fn update_policy(&mut self, state: PolicyState) {
        self.agent.update(state);
    }

    fn policy_state(&self) -> PolicyState {
        self.agent.state()
    }
}

impl<P: Policy> Drop for AsyncEnvLoop<P> {
    fn drop(&mut self) {
        // With the reader gone, every thread ends at its next send.
        self.steps = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
