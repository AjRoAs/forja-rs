//! What an agent acts in.

/// The result of one action.
#[derive(Clone, Debug, PartialEq)]
pub struct StepResult<S> {
    /// The state after the action.
    pub next_state: S,
    /// What the action got.
    pub reward: f64,
    /// The environment reached an end of its own: nothing comes after `next_state`.
    pub done: bool,
    /// The episode was cut, by a limit of length for example. It is over too, but `next_state` has
    /// a value, and a learner that estimates returns must count it.
    pub truncated: bool,
}

/// A simulation that answers each action with a [`StepResult`].
///
/// An episode is over after a step with `done` or `truncated`, and the caller then calls
/// [`Environment::reset`]. A length limit is the environment's own business: it sets `truncated`.
pub trait Environment: 'static {
    /// What the environment shows.
    type State: Clone + Send + 'static;
    /// What can be done in it.
    type Action: Clone + Send + 'static;

    /// The current state.
    fn state(&self) -> Self::State;
    /// Does `action` and tells what came of it.
    fn step(&mut self, action: Self::Action) -> StepResult<Self::State>;
    /// Starts a new episode.
    fn reset(&mut self);
}

/// How to make environments, each with a seed of its own. Any `Fn(u64) -> E` that can be cloned
/// and sent to a thread implements it. The environment itself never leaves the thread that made it.
pub trait EnvironmentInit<E: Environment>: Clone + Send + 'static {
    /// An environment whose random numbers come from `seed`.
    fn init(&self, seed: u64) -> E;
}

impl<F, E> EnvironmentInit<E> for F
where
    F: Fn(u64) -> E + Clone + Send + 'static,
    E: Environment,
{
    fn init(&self, seed: u64) -> E {
        self(seed)
    }
}
