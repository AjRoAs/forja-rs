//! A DQN that learns CartPole, as Burn's `examples/dqn-agent`.
//!
//! `cargo run --release -p forja-rl --example cartpole -- [--seeds 1,2,3] [--device cpu]
//! [--steps 200000] [--async] [--priority] [--dir DIR]`
//!
//! Each seed trains until an evaluation says it has solved the task, and then the best checkpoint
//! plays 100 episodes from starts that neither training nor the evaluations saw. CartPole-v1
//! counts as solved with a mean reward of 475 over 100 episodes.

use forja::nn::{Linear, Module, Param};
use forja::optim::AdamW;
use forja::{Device, Rng, Tensor, io};
use forja_rl::{
    CartPole, CumulativeRewardMetric, Dqn, DqnConfig, DqnLoss, EnvLoop, EpisodeLengthMetric,
    Epsilon, ExplorationRateMetric, LockstepLoop, OffPolicyConfig, PolicyLearner, Priority, RlTraining,
};
use forja_train::{History, KeepBest, Loss, Split, Start, checkpoint_path};
use std::path::PathBuf;

/// 4 -> 64 -> 64 -> 2.
struct Net([Linear; 3]);

impl Net {
    fn new(seed: u64, device: &Device) -> Net {
        let mut rng = Rng::new(seed);
        let mut layer = |i, o| Linear::new(i, o, true, &mut rng, device);
        Net([layer(4, 64), layer(64, 64), layer(64, 2)])
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.0[0].forward(x).relu();
        let x = self.0[1].forward(&x).relu();
        self.0[2].forward(&x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let layers = self.0.iter().enumerate();
        layers
            .flat_map(|(i, l)| {
                let own = l.params().into_iter();
                own.map(move |(n, p)| (format!("{i}.{n}"), p))
            })
            .collect()
    }
}

struct Options {
    seeds: Vec<u64>,
    device: String,
    steps: usize,
    asynchronous: bool,
    priority: bool,
    directory: PathBuf,
}

fn options() -> Options {
    let mut o = Options {
        seeds: vec![1, 2, 3, 4, 5],
        device: "cpu".into(),
        steps: 200_000,
        asynchronous: false,
        priority: false,
        directory: std::env::temp_dir().join("forja-rl-cartpole"),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().expect("a value after the option");
        match arg.as_str() {
            "--seeds" => {
                o.seeds = value()
                    .split(',')
                    .map(|s| s.parse().expect("a number"))
                    .collect()
            }
            "--device" => o.device = value(),
            "--steps" => o.steps = value().parse().expect("a number"),
            "--async" => o.asynchronous = true,
            "--priority" => o.priority = true,
            "--dir" => o.directory = value().into(),
            other => panic!("unknown option {other}"),
        }
    }
    o
}

fn main() -> forja_train::Result<()> {
    let o = options();
    let device = Device::open(&o.device)?;
    println!("DQN on CartPole, device {}", o.device);
    let mut solved = 0;
    for &seed in &o.seeds {
        let mut learner: Dqn<Net, AdamW, [f32; 4]> = Dqn::new(
            &device,
            move |d| Net::new(seed, d),
            |params| AdamW::new(params, 1e-3, 0.0),
            DqnConfig {
                gamma: 0.99,
                tau: 0.01,
                epsilon: Epsilon {
                    start: 0.99,
                    end: 0.02,
                    decay: 4_000.0,
                },
                loss: DqnLoss::Huber,
                double: true,
                clip_grad_value: Some(10.0),
                seed,
            },
        );
        let directory = o.directory.join(format!("seed-{seed}"));
        let report = RlTraining::new(&directory, CartPole::new, &mut learner)
            .off_policy(OffPolicyConfig {
                num_envs: 8,
                autobatch_size: 8,
                asynchronous: o.asynchronous,
                replay_buffer_size: 50_000,
                train_interval: 8,
                train_steps: 4,
                train_batch_size: 128,
                warmup_steps: 1_000,
                priority: o.priority.then(Priority::default),
                ..OffPolicyConfig::default()
            })
            .steps(o.steps)
            .epoch_steps(2_000)
            .eval_episodes(20)
            .seed(seed)
            .start(Start::Overwrite)
            .metric_train(Loss::new())
            .metric_agent(ExplorationRateMetric::new())
            .metric_episode(EpisodeLengthMetric::new())
            .metric_episode(CumulativeRewardMetric::new())
            .checkpoints(KeepBest::new("Reward", Split::Valid))
            .stop_when(|history: &History| {
                let reward = history.last("Reward", &Split::Valid)?;
                (reward >= 495.0).then(|| format!("evaluation reward {reward:.1}"))
            })
            .quiet()
            .run()?;

        let (epoch, best) = report
            .history
            .best("Reward", &Split::Valid)
            .expect("an evaluation");
        learner.load(&io::load(checkpoint_path(&directory, epoch), &device)?)?;
        let mut judge = LockstepLoop::new(
            10,
            &CartPole::new,
            learner.policy(),
            0x5EED_0000 + seed,
            true,
        );
        let rewards: Vec<f64> = judge
            .run_episodes(100)
            .iter()
            .map(|t| t.summary().expect("a whole episode").cum_reward)
            .collect();
        let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
        let worst = rewards.iter().copied().fold(f64::INFINITY, f64::min);
        solved += usize::from(mean >= 475.0);
        println!(
            "seed {seed}: {} steps, {} updates, {:.1} s; best evaluation {best:.1} (epoch {epoch}); \
             100 episodes: mean {mean:.1}, worst {worst:.0} -> {}",
            report.steps,
            report.updates,
            report.seconds,
            if mean >= 475.0 {
                "solved"
            } else {
                "NOT solved"
            },
        );
    }
    println!("{solved}/{} seeds solved", o.seeds.len());
    if solved < o.seeds.len() {
        std::process::exit(1);
    }
    Ok(())
}
