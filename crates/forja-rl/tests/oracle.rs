//! CartPole against Gymnasium, and DQN training steps against PyTorch, on every device or those of
//! `FORJA_TEST_DEVICES`. Fixtures from `scripts/gen_rl_fixtures.py`.

use forja::nn::{Linear, Module, Param};
use forja::optim::AdamW;
use forja::{Device, Rng, Status, Tensor, io};
use forja_rl::{
    CartPole, Dqn, DqnConfig, DqnLoss, Environment, PolicyLearner, TransitionBatch, load_state,
    state_of,
};
use std::collections::BTreeMap;

fn devices() -> Vec<(String, Device)> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter();
            let usable = usable.filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let open = |id: String| (id.clone(), Device::open(&id).unwrap());
    ids.into_iter().map(open).collect()
}

fn fixtures() -> BTreeMap<String, Tensor> {
    io::from_bytes(include_bytes!("data/torch_rl.safetensors"), &Device::cpu()).unwrap()
}

#[test]
fn cartpole_is_that_of_gymnasium() {
    let f = fixtures();
    let mut lengths = 0;
    for case in 0..6 {
        let get = |name: &str| &f[&format!("cartpole.{case}.{name}")];
        let start: [f64; 4] = get("start").to_vec_f64().try_into().unwrap();
        let states = get("states").to_vec_f64();
        let actions = get("actions").to_vec_i32();
        let flags = get("flags").to_vec_i32();
        let mut env = CartPole::new(0);
        env.set(start);
        // Each step is also taken from Gymnasium's own state: the pole is unstable, so a run of its
        // own drifts by much more than its rounding.
        let mut one = CartPole::new(0);
        let mut before = start;
        for (i, &action) in actions.iter().enumerate() {
            let want: [f64; 4] = states[4 * i..4 * i + 4].try_into().unwrap();
            one.set(before);
            one.step(action as usize);
            for (a, b) in one.exact().iter().zip(&want) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "case {case}, step {i}: {a} against {b}"
                );
            }
            before = want;
            let step = env.step(action as usize);
            for (a, b) in env.exact().iter().zip(&want) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "case {case}, step {i}: {a} against {b}"
                );
            }
            assert_eq!(step.reward, 1.0);
            let want = (flags[2 * i] != 0, flags[2 * i + 1] != 0);
            assert_eq!((step.done, step.truncated), want, "case {case}, step {i}");
        }
        lengths += actions.len();
    }
    // Some cases fall early and others reach the limit of length.
    assert!(lengths > 1500);
}

struct Net(Linear, Linear);

impl Net {
    fn new(seed: u64, device: &Device) -> Net {
        let mut rng = Rng::new(seed);
        Net(
            Linear::new(4, 16, true, &mut rng, device),
            Linear::new(16, 3, true, &mut rng, device),
        )
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.1.forward(&self.0.forward(x).relu())
    }
    /// The names of `torch.nn.Sequential`.
    fn params(&self) -> Vec<(String, Param)> {
        let first = self.0.params().into_iter();
        let second = self.1.params().into_iter();
        first
            .map(|(n, p)| (format!("0.{n}"), p))
            .chain(second.map(|(n, p)| (format!("2.{n}"), p)))
            .collect()
    }
}

fn close(id: &str, name: &str, got: &Tensor, want: &Tensor, tolerance: f32) {
    assert_eq!(got.shape(), want.shape(), "{id} {name}");
    let pairs = got.to_vec().into_iter().zip(want.to_vec());
    let worst = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, |m: f32, e| {
        // A NaN must not pass for a small error.
        if e.is_nan() { f32::INFINITY } else { m.max(e) }
    });
    assert!(worst <= tolerance, "{id} {name}: off by {worst}");
}

#[test]
fn dqn_steps_are_those_of_pytorch() {
    let f = fixtures();
    let cases = [
        ("mse", DqnLoss::Mse, false, None),
        ("huber", DqnLoss::Huber, false, Some(0.05)),
        ("double", DqnLoss::Mse, true, Some(100.0)),
    ];
    for (id, device) in devices() {
        for (name, loss, double, clip) in cases {
            let mut learner: Dqn<Net, AdamW, [f32; 4]> = Dqn::new(
                &device,
                |d| Net::new(1, d),
                |params| AdamW::new(params, 0.01, 0.01),
                DqnConfig {
                    gamma: 0.95,
                    tau: 0.1,
                    loss,
                    double,
                    clip_grad_value: clip,
                    ..DqnConfig::default()
                },
            );
            let init: BTreeMap<String, Tensor> = state_of(&learner.model().params())
                .into_keys()
                .map(|k| {
                    let value = f[&format!("dqn.{name}.init.{k}")].clone();
                    (k, value)
                })
                .collect();
            load_state(&learner.model().params(), &init).unwrap();
            load_state(&learner.target().params(), &init).unwrap();
            let losses = f[&format!("dqn.{name}.losses")].to_vec();
            for (step, want) in losses.iter().enumerate() {
                let get = |key: &str| f[&format!("dqn.{name}.{step}.{key}")].to_device(&device);
                let batch: TransitionBatch<[f32; 4], usize> = TransitionBatch {
                    states: get("states"),
                    next_states: get("next_states"),
                    actions: get("actions"),
                    rewards: get("rewards"),
                    dones: get("dones"),
                    len: 12,
                };
                let got = learner.train(batch).loss.item();
                let tolerance = 1e-4 * want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= tolerance,
                    "{id} {name}: loss of step {step} is {got}, not {want}"
                );
            }
            for (kind, params) in [
                ("model", learner.model().params()),
                ("target", learner.target().params()),
            ] {
                for (key, value) in state_of(&params) {
                    let want = &f[&format!("dqn.{name}.{kind}.{key}")];
                    close(&id, &format!("{name} {kind} {key}"), &value, want, 2e-4);
                }
            }
        }
    }
}
