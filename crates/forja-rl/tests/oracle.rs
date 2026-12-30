//! CartPole and Pendulum against Gymnasium, and training steps of DQN, PPO, A2C and SAC against PyTorch, on every device or those of
//! `FORJA_TEST_DEVICES`. Fixtures from `scripts/gen_rl_fixtures.py`.

use forja::nn::{Linear, Module, Param};
use forja::optim::AdamW;
use forja::{Device, Rng, Status, Tensor, io};
use forja_rl::{
    ActionHead, ActorCritic, ActorCriticConfig, CartPole, Continuous, Discrete, Dqn, DqnConfig, DqnLoss, Environment,
    OnPolicyLearner, Pendulum, PolicyLearner, Sac, SacConfig, TimeStep, Transition,
    TransitionBatch, load_state, state_of,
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

#[test]
fn pendulum_is_that_of_gymnasium() {
    let f = fixtures();
    let mut fastest = 0.0f64;
    for case in 0..4 {
        let get = |name: &str| &f[&format!("pendulum.{case}.{name}")];
        let start: [f64; 2] = get("start").to_vec_f64().try_into().unwrap();
        let states = get("states").to_vec_f64();
        let rewards = get("rewards").to_vec_f64();
        let flags = get("flags").to_vec_i32();
        let mut env = Pendulum::new(0);
        let mut one = Pendulum::new(0);
        env.set(start);
        let mut before = start;
        for (i, &action) in get("actions").to_vec().iter().enumerate() {
            let want: [f64; 2] = states[2 * i..2 * i + 2].try_into().unwrap();
            // From Gymnasium's own state, as with CartPole.
            one.set(before);
            let got = one.step(vec![action]).reward;
            for (a, b) in one.exact().iter().zip(&want).chain([(&got, &rewards[i])]) {
                assert!(
                    (a - b).abs() < 1e-12 * b.abs().max(1.0),
                    "case {case}, step {i}: {a} against {b}"
                );
            }
            before = want;
            fastest = fastest.max(want[1].abs());
            let step = env.step(vec![action]);
            let want = (flags[2 * i] != 0, flags[2 * i + 1] != 0);
            assert_eq!((step.done, step.truncated), want, "case {case}, step {i}");
        }
    }
    assert_eq!(fastest, 8.0, "no case reaches the limit of speed");
}

struct Net(Linear, Linear);

impl Net {
    fn new(seed: u64, device: &Device) -> Net {
        Net::sized(4, 3, seed, device)
    }

    fn sized(inputs: usize, outputs: usize, seed: u64, device: &Device) -> Net {
        let mut rng = Rng::new(seed);
        Net(
            Linear::new(inputs, 16, true, &mut rng, device),
            Linear::new(16, outputs, true, &mut rng, device),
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
                    weights: None,
                    rows: vec![],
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

/// The parameters of `net` get the values that the fixture calls `prefix`.
fn start(f: &BTreeMap<String, Tensor>, net: &Net, prefix: &str) {
    let named = |(k, _)| {
        let value = f[&format!("{prefix}.{k}")].clone();
        (k, value)
    };
    let state = state_of(&net.params()).into_iter().map(named).collect();
    load_state(&net.params(), &state).unwrap();
}

fn number(what: &str, got: &Tensor, want: f32) {
    let got = got.to_vec()[0];
    assert!(
        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
        "{what} is {got}, not {want}"
    );
}

#[test]
fn ppo_and_a2c_steps_are_those_of_pytorch() {
    learns::<Discrete>("", 3, |t| t.to_vec_i32().iter().map(|&a| a as usize).collect());
}

#[test]
fn ppo_and_a2c_steps_with_continuous_actions_are_those_of_pytorch() {
    learns::<Continuous>("_continuous", 4, |t| t.to_vec().chunks(2).map(<[f32]>::to_vec).collect());
}

/// `numbers` for each row from the actor, and `read` for the actions of a rollout.
fn learns<H: ActionHead>(suffix: &str, numbers: usize, read: impl Fn(&Tensor) -> Vec<H::Action>) {
    let f = fixtures();
    let cases = [
        (
            "ppo",
            ActorCriticConfig {
                gae_lambda: 0.9,
                clip: Some(0.1),
                epochs: 4,
                // The whole rollout, so that the order does not matter.
                batch_size: 24,
                ..ActorCriticConfig::ppo()
            },
        ),
        ("a2c", ActorCriticConfig::a2c()),
    ];
    for (id, device) in devices() {
        for (name, config) in &cases {
            let name = &format!("{name}{suffix}");
            let mut learner: ActorCritic<Net, Net, AdamW, [f32; 4], H> = ActorCritic::new(
                &device,
                move |d| Net::sized(4, numbers, 1, d),
                Net::sized(4, 1, 2, &device),
                |params| AdamW::new(params, 0.02, 0.01),
                ActorCriticConfig {
                    gamma: 0.95,
                    entropy_coef: 0.02,
                    ..config.clone()
                },
            );
            start(&f, learner.actor(), &format!("{name}.init.actor"));
            start(&f, learner.critic(), &format!("{name}.init.critic"));
            let told = f[&format!("{name}.told")].to_vec();
            let mut told = told.chunks(4);
            for rollout in 0..3 {
                let get = |key: &str| &f[&format!("{name}.{rollout}.{key}")];
                let rows = |key: &str| -> Vec<[f32; 4]> {
                    let values = get(key).to_vec();
                    values.chunks(4).map(|r| r.try_into().unwrap()).collect()
                };
                let (states, next_states) = (rows("states"), rows("next_states"));
                let (actions, rewards) = (read(get("actions")), get("rewards").to_vec());
                let (dones, cuts) = (get("dones").to_vec_i32(), get("cuts").to_vec_i32());
                let steps: Vec<_> = (0..states.len())
                    .map(|i| TimeStep {
                        env_id: i % 3,
                        transition: Transition {
                            state: states[i],
                            next_state: next_states[i],
                            action: actions[i].clone(),
                            reward: rewards[i],
                            done: dones[i] != 0,
                        },
                        truncated: cuts[i] != 0,
                        ep_len: 1,
                        cum_reward: 0.0,
                        context: (),
                    })
                    .collect();
                let outputs = learner.learn(&steps);
                assert_eq!(outputs.len(), config.epochs);
                for (i, o) in outputs.iter().enumerate() {
                    let want = told.next().unwrap();
                    let got = [&o.loss, &o.policy_loss, &o.value_loss, &o.entropy];
                    for (j, got) in got.into_iter().enumerate() {
                        let what = format!("{id} {name}: number {j} of step {i} of {rollout}");
                        number(&what, got, want[j]);
                    }
                    assert_eq!(o.count, 24);
                }
            }
            assert!(told.next().is_none());
            for (kind, net) in [("actor", learner.actor()), ("critic", learner.critic())] {
                for (key, value) in state_of(&net.params()) {
                    let want = &f[&format!("{name}.end.{kind}.{key}")];
                    close(&id, &format!("{name} {kind} {key}"), &value, want, 2e-4);
                }
            }
        }
    }
}

#[test]
fn sac_steps_are_those_of_pytorch() {
    let f = fixtures();
    for (id, device) in devices() {
        // The targets start as the critics, so the fixture is there before the learner is.
        let critics = |d: &Device| {
            [0, 1].map(|i| {
                let net = Net::sized(5, 1, i, d);
                start(&f, &net, &format!("sac.init.critic.{i}"));
                net
            })
        };
        let mut learner: Sac<Net, Net, AdamW, [f32; 3]> = Sac::new(
            &device,
            |d| Net::sized(3, 4, 1, d),
            critics,
            |params| AdamW::new(params, 0.01, 0.01),
            SacConfig {
                gamma: 0.95,
                tau: 0.1,
                alpha: 0.5,
                ..SacConfig::default()
            },
        );
        start(&f, learner.actor(), "sac.init.actor");
        for (step, want) in f["sac.told"].to_vec().chunks(3).enumerate() {
            let get = |key: &str| f[&format!("sac.{step}.{key}")].to_device(&device);
            let batch: TransitionBatch<[f32; 3], Vec<f32>> = TransitionBatch {
                states: get("states"),
                next_states: get("next_states"),
                actions: get("actions"),
                rewards: get("rewards"),
                dones: get("dones"),
                weights: None,
                rows: vec![],
                len: 12,
            };
            let got = learner.train_with(&batch, &get("noise"), &get("next_noise"));
            number(&format!("{id}: critic loss {step}"), &got.critic_loss, want[0]);
            number(&format!("{id}: actor loss {step}"), &got.actor_loss, want[1]);
            number(&format!("{id}: alpha {step}"), &got.alpha, want[2]);
        }
        let mut compared = 0;
        for (key, value) in learner.save() {
            if !key.starts_with("optim.") {
                close(&id, &key, &value, &f[&format!("sac.end.{key}")], 2e-4);
                compared += 1;
            }
        }
        assert_eq!(compared, 5 * 4 + 1);
    }
}
