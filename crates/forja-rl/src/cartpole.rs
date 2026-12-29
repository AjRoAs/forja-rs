//! The pole on a cart of Barto, Sutton and Anderson, with the numbers of Gymnasium's
//! `CartPole-v1`: the same physics, reward, limits and length.

use crate::{Environment, StepResult};
use forja::Rng;

const GRAVITY: f64 = 9.8;
const CART_MASS: f64 = 1.0;
const POLE_MASS: f64 = 0.1;
/// Half the length of the pole.
const LENGTH: f64 = 0.5;
const FORCE: f64 = 10.0;
/// Seconds between steps.
const TAU: f64 = 0.02;
/// 12 degrees.
const THETA_LIMIT: f64 = 12.0 * 2.0 * std::f64::consts::PI / 360.0;
const X_LIMIT: f64 = 2.4;

/// Keep a pole upright by pushing its cart left (action 0) or right (action 1). Every step gives
/// reward 1, the one that ends the episode included. It ends when the pole leans more than 12
/// degrees or the cart leaves the track, and is cut after [`CartPole::MAX_STEPS`].
#[derive(Clone, Debug)]
pub struct CartPole {
    /// Position, velocity, angle and angular velocity.
    state: [f64; 4],
    steps: usize,
    rng: Rng,
}

impl CartPole {
    /// Steps after which an episode is cut, as in Gymnasium's `CartPole-v1`.
    pub const MAX_STEPS: usize = 500;

    /// An environment at the start of an episode, whose random numbers come from `seed`.
    pub fn new(seed: u64) -> CartPole {
        let mut env = CartPole {
            state: [0.0; 4],
            steps: 0,
            rng: Rng::new(seed),
        };
        env.reset();
        env
    }

    /// The state in the precision it is computed in.
    pub fn exact(&self) -> [f64; 4] {
        self.state
    }

    /// Starts an episode from `state`.
    pub fn set(&mut self, state: [f64; 4]) {
        self.state = state;
        self.steps = 0;
    }
}

impl Environment for CartPole {
    type State = [f32; 4];
    type Action = usize;

    fn state(&self) -> [f32; 4] {
        self.state.map(|v| v as f32)
    }

    fn step(&mut self, action: usize) -> StepResult<[f32; 4]> {
        assert!(action < 2, "CartPole has actions 0 and 1, not {action}");
        let [x, x_dot, theta, theta_dot] = self.state;
        let force = if action == 1 { FORCE } else { -FORCE };
        let (sin, cos) = theta.sin_cos();
        let total = CART_MASS + POLE_MASS;
        let moment = POLE_MASS * LENGTH;
        // In the order of Gymnasium, to round as it does.
        let temp = (force + moment * (theta_dot * theta_dot) * sin) / total;
        let theta_acc =
            (GRAVITY * sin - cos * temp) / (LENGTH * (4.0 / 3.0 - POLE_MASS * (cos * cos) / total));
        let x_acc = temp - moment * theta_acc * cos / total;
        self.state = [
            x + TAU * x_dot,
            x_dot + TAU * x_acc,
            theta + TAU * theta_dot,
            theta_dot + TAU * theta_acc,
        ];
        self.steps += 1;
        let done = self.state[0].abs() > X_LIMIT || self.state[2].abs() > THETA_LIMIT;
        StepResult {
            next_state: self.state(),
            reward: 1.0,
            done,
            truncated: self.steps >= CartPole::MAX_STEPS,
        }
    }

    /// Each of the four numbers uniform in [-0.05, 0.05).
    fn reset(&mut self) {
        self.state = std::array::from_fn(|_| self.rng.uniform() as f64 * 0.1 - 0.05);
        self.steps = 0;
    }
}
