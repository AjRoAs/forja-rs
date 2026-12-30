//! The pendulum to swing up, with the numbers of Gymnasium's `Pendulum-v1`: the same physics,
//! reward, limits and length.

use crate::{Environment, StepResult};
use forja::Rng;
use std::f64::consts::{PI, TAU};

const GRAVITY: f64 = 10.0;
/// Seconds between steps.
const DT: f64 = 0.05;
const MAX_SPEED: f64 = 8.0;
const MAX_TORQUE: f64 = 2.0;

/// Swing a pendulum up and keep it there with a motor too weak to do it in one go. The action is
/// one number, the torque as a part of the largest one: from -1 to 1, and clamped to it, where
/// Gymnasium takes it from -2 to 2. The reward is 0 upright and still, and negative elsewhere. An
/// episode never ends by itself, and is cut after [`Pendulum::MAX_STEPS`].
#[derive(Clone, Debug)]
pub struct Pendulum {
    /// Angle from upright and angular velocity.
    state: [f64; 2],
    steps: usize,
    rng: Rng,
}

impl Pendulum {
    /// Steps after which an episode is cut.
    pub const MAX_STEPS: usize = 200;

    /// An environment at the start of an episode, whose random numbers come from `seed`.
    pub fn new(seed: u64) -> Pendulum {
        let mut env = Pendulum {
            state: [0.0; 2],
            steps: 0,
            rng: Rng::new(seed),
        };
        env.reset();
        env
    }

    /// The angle from upright, in radians, and the angular velocity.
    pub fn exact(&self) -> [f64; 2] {
        self.state
    }

    /// Starts an episode from an angle and an angular velocity.
    pub fn set(&mut self, state: [f64; 2]) {
        self.state = state;
        self.steps = 0;
    }
}

impl Environment for Pendulum {
    /// Cosine and sine of the angle, and angular velocity.
    type State = [f32; 3];
    type Action = Vec<f32>;

    fn state(&self) -> [f32; 3] {
        let [angle, speed] = self.state;
        [angle.cos() as f32, angle.sin() as f32, speed as f32]
    }

    fn step(&mut self, action: Vec<f32>) -> StepResult<[f32; 3]> {
        assert!(
            action.len() == 1 && !action[0].is_nan(),
            "Pendulum takes one number, not {action:?}"
        );
        let torque = MAX_TORQUE * f64::from(action[0]).clamp(-1.0, 1.0);
        let [angle, speed] = self.state;
        let lean = (angle + PI).rem_euclid(TAU) - PI;
        let cost = lean * lean + 0.1 * (speed * speed) + 0.001 * (torque * torque);
        // For a rod of mass 1 and length 1.
        let speed = speed + (1.5 * GRAVITY * angle.sin() + 3.0 * torque) * DT;
        let speed = speed.clamp(-MAX_SPEED, MAX_SPEED);
        self.state = [angle + speed * DT, speed];
        self.steps += 1;
        StepResult {
            next_state: self.state(),
            reward: -cost,
            done: false,
            truncated: self.steps >= Pendulum::MAX_STEPS,
        }
    }

    /// Any angle, and a velocity uniform in [-1, 1).
    fn reset(&mut self) {
        let mut draw = |limit: f64| (self.rng.uniform() as f64 * 2.0 - 1.0) * limit;
        self.state = [draw(PI), draw(1.0)];
        self.steps = 0;
    }
}
