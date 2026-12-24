//! The memory, the loops, the inference thread and whole runs. Those that compute with a network
//! run on every device, or those of `FORJA_TEST_DEVICES`.

use forja::nn::{Linear, Module, Param};
use forja::optim::AdamW;
use forja::{Device, Rng, Status, Tensor, io};
use forja_rl::*;
use forja_train::{
    Error, Event, History, Interrupter, KeepAll, KeepBest, KeepEvery, KeepLast, Loss, MemoryLogger,
    Observer, Split, Start, checkpoint_path, saved_epochs,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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

/// A folder of its own, deleted at the end.
struct Folder(PathBuf);

impl Folder {
    fn new() -> Folder {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("forja-rl-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Folder(path)
    }
}

impl AsRef<Path> for Folder {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Net(Linear, Linear);

impl Net {
    fn new(seed: u64, device: &Device) -> Net {
        let mut rng = Rng::new(seed);
        Net(
            Linear::new(4, 32, true, &mut rng, device),
            Linear::new(32, 2, true, &mut rng, device),
        )
    }
}

impl Module for Net {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.1.forward(&self.0.forward(x).relu())
    }
    fn params(&self) -> Vec<(String, Param)> {
        let first = self.0.params().into_iter();
        let second = self.1.params().into_iter();
        first
            .map(|(n, p)| (format!("0.{n}"), p))
            .chain(second.map(|(n, p)| (format!("1.{n}"), p)))
            .collect()
    }
}

type Learner = Dqn<Net, AdamW, [f32; 4]>;

fn dqn(device: &Device, seed: u64) -> Learner {
    Dqn::new(
        device,
        move |d| Net::new(seed, d),
        |params| AdamW::new(params, 1e-3, 0.0),
        DqnConfig {
            seed,
            epsilon: Epsilon {
                start: 0.9,
                end: 0.05,
                decay: 100.0,
            },
            ..DqnConfig::default()
        },
    )
}

/// Counts up: the state is the step of the episode and the environment's number, and it ends after
/// `length` steps, cut or done.
struct Count {
    id: f32,
    length: usize,
    cut: bool,
    at: usize,
}

impl Environment for Count {
    type State = Vec<f32>;
    type Action = usize;
    fn state(&self) -> Vec<f32> {
        vec![self.at as f32, self.id]
    }
    fn step(&mut self, action: usize) -> StepResult<Vec<f32>> {
        self.at += 1;
        let over = self.at == self.length;
        StepResult {
            next_state: self.state(),
            reward: action as f64,
            done: over && !self.cut,
            truncated: over && self.cut,
        }
    }
    fn reset(&mut self) {
        self.at = 0;
    }
}

/// Environments of lengths 2 to 6, told apart by their seeds.
fn count(seed: u64) -> Count {
    Count {
        id: (seed % 1000) as f32,
        length: 2 + (seed % 5) as usize,
        cut: seed.is_multiple_of(2),
        at: 0,
    }
}

/// Answers with the step it was given, and records the size of every pass.
struct Echo {
    passes: Arc<Mutex<Vec<(usize, bool)>>>,
    offset: usize,
}

impl Echo {
    fn new() -> Echo {
        Echo {
            passes: Arc::default(),
            offset: 0,
        }
    }
}

impl Policy for Echo {
    type Observation = Vec<f32>;
    type Action = usize;
    type Context = ();
    fn forward(&mut self, observations: &[Vec<f32>]) -> Tensor {
        self.passes
            .lock()
            .unwrap()
            .push((observations.len(), false));
        let data = observations.concat();
        Tensor::from_vec(data, &[observations.len(), 2], &Device::cpu())
    }
    fn act(
        &mut self,
        observations: &[Vec<f32>],
        deterministic: bool,
    ) -> Vec<ActionContext<usize, ()>> {
        self.passes
            .lock()
            .unwrap()
            .push((observations.len(), deterministic));
        let act = |o: &Vec<f32>| ActionContext {
            action: o[0] as usize + self.offset + usize::from(deterministic) * 1000,
            context: (),
        };
        observations.iter().map(act).collect()
    }
    fn update(&mut self, state: PolicyState) {
        self.offset = state["offset"].item() as usize;
    }
    fn state(&self) -> PolicyState {
        let offset = Tensor::from_vec(vec![self.offset as f32], &[1], &Device::cpu());
        [("offset".to_string(), offset)].into()
    }
    fn to_device(&mut self, _: &Device) {}
}

fn offset(value: usize) -> PolicyState {
    let value = Tensor::from_vec(vec![value as f32], &[1], &Device::cpu());
    [("offset".to_string(), value)].into()
}

fn transition(i: usize) -> Transition<Vec<f32>, usize> {
    Transition {
        state: vec![i as f32, 0.0],
        next_state: vec![i as f32 + 1.0, 0.0],
        action: i,
        reward: i as f32,
        done: i % 2 == 1,
    }
}

#[test]
fn the_memory_keeps_the_last_ones_and_draws_among_them() {
    let cpu = Device::cpu();
    let mut memory = TransitionBuffer::new(5);
    assert!(memory.is_empty());
    for i in 0..13 {
        memory.push(transition(i));
        assert_eq!(memory.len(), (i + 1).min(5));
        let held: Vec<usize> = memory.iter().map(|t| t.action).collect();
        assert_eq!(held, (i.saturating_sub(4)..=i).collect::<Vec<_>>());
    }
    let batch = memory.sample(200, &mut Rng::new(3), &cpu);
    assert_eq!(batch.states.shape(), [200, 2]);
    assert_eq!(batch.actions.shape(), [200]);
    assert_eq!((batch.rewards.shape(), batch.len), (&[200][..], 200));
    let actions = batch.actions.to_vec_i32();
    let mut seen = actions.clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen, [8, 9, 10, 11, 12]);
    // Each row is one transition, whole.
    for (row, &a) in actions.iter().enumerate() {
        assert_eq!(batch.states.to_vec()[2 * row], a as f32);
        assert_eq!(batch.next_states.to_vec()[2 * row], a as f32 + 1.0);
        assert_eq!(batch.rewards.to_vec()[row], a as f32);
        assert_eq!(batch.dones.to_vec()[row], (a % 2) as f32);
    }
}

#[test]
fn batches_of_tensors_and_of_pairs() {
    for (id, device) in devices() {
        let a = Tensor::from_vec(vec![1.0, 2.0], &[2], &Device::cpu());
        let b = Tensor::from_vec(vec![3.0, 4.0], &[2], &device);
        let stacked = <Tensor as Batchable>::batch(&[&a, &b], &device);
        assert_eq!(stacked.shape(), [2, 2], "{id}");
        assert_eq!(stacked.to_vec(), [1.0, 2.0, 3.0, 4.0], "{id}");
        let pairs = [(vec![1.0f32], 4usize), (vec![2.0], 5)];
        let (x, y) = <(Vec<f32>, usize)>::batch(&[&pairs[0], &pairs[1]], &device);
        assert_eq!(
            (x.to_vec(), y.to_vec_i32()),
            (vec![1.0, 2.0], vec![4, 5]),
            "{id}"
        );
    }
}

/// The action of `Echo` is the step of the state: every transition must carry the action that
/// answered its own state.
fn check_steps(steps: &[StepOf<Echo>], envs: usize) {
    for s in steps {
        let t = &s.transition;
        assert_eq!(t.action, t.state[0] as usize);
        assert_eq!(t.next_state[0], t.state[0] + 1.0);
        assert_eq!(t.state[1], t.next_state[1]);
        assert_eq!(s.ep_len, t.next_state[0] as usize);
        // 0 + 1 + .. + (n - 1).
        let n = s.ep_len;
        assert_eq!(s.cum_reward, (n * (n - 1) / 2) as f64);
        assert_eq!(t.reward, (n - 1) as f32);
        assert!(s.env_id < envs);
        assert!(!(t.done && s.truncated));
        assert_eq!(s.summary().is_some(), t.done || s.truncated);
    }
}

#[test]
fn the_lockstep_loop_gives_what_is_asked_and_repeats_it() {
    let make = || LockstepLoop::new(3, &count, Echo::new(), 5, false);
    let mut envs = make();
    let mut all = Vec::new();
    for n in [1, 0, 7, 2, 30] {
        let steps = envs.run_steps(n);
        assert_eq!(steps.len(), n);
        all.extend(steps);
    }
    check_steps(&all, 3);
    let again = make().run_steps(all.len());
    for (a, b) in all.iter().zip(&again) {
        assert_eq!(a.transition, b.transition);
    }
    // One pass of the policy for the three environments.
    let passes = envs.policy().passes.lock().unwrap().clone();
    assert!(passes.iter().all(|&p| p == (3, false)));
    // A cut is not an end of the environment, so learners go on estimating past it.
    assert!(all.iter().any(|s| s.truncated && !s.transition.done));
    assert!(all.iter().any(|s| s.transition.done));
}

#[test]
fn episodes_are_shared_among_the_environments() {
    for (envs, episodes) in [(1, 1), (3, 1), (3, 7), (4, 8), (5, 0), (2, 9)] {
        let mut run = LockstepLoop::new(envs, &count, Echo::new(), 1, false);
        run.run_steps(3);
        let got = run.run_episodes(episodes);
        assert_eq!(got.len(), episodes);
        let mut each = vec![0; envs];
        for t in &got {
            check_steps(&t.timesteps, envs);
            let id = t.timesteps[0].env_id;
            assert!(t.timesteps.iter().all(|s| s.env_id == id));
            let summary = t.summary().unwrap();
            assert_eq!(summary.episode_length, t.timesteps.len());
            each[id] += 1;
        }
        let (min, max) = (each.iter().min().unwrap(), each.iter().max().unwrap());
        assert!(max - min <= 1, "{each:?}");
    }
}

#[test]
fn the_asynchronous_loop_gives_every_step_of_every_environment() {
    for (envs, autobatch) in [(1, 1), (1, 3), (4, 4), (2, 4), (8, 3), (5, 19), (3, 1)] {
        let echo = Echo::new();
        let passes = echo.passes.clone();
        let agent = AsyncPolicy::new(autobatch, echo);
        let mut run: AsyncEnvLoop<Echo> = AsyncEnvLoop::new(envs, &count, agent, 2, false);
        let steps = run.run_steps(60);
        assert_eq!(steps.len(), 60);
        check_steps(&steps, envs);
        // Each environment's steps arrive in order.
        for id in 0..envs {
            let lengths: Vec<usize> = steps
                .iter()
                .filter(|s| s.env_id == id)
                .map(|s| s.ep_len)
                .collect();
            assert!(lengths.windows(2).all(|w| w[1] == w[0] + 1 || w[1] == 1));
        }
        for n in [1, envs, 2 * envs + 1] {
            let got = run.run_episodes(n);
            assert_eq!(got.len(), n);
            for t in got {
                check_steps(&t.timesteps, envs);
                assert_eq!(t.timesteps[0].ep_len, 1);
                assert!(t.summary().is_some());
            }
        }
        // New parameters reach the policy that acts.
        run.update_policy(offset(100));
        assert_eq!(run.policy_state()["offset"].item(), 100.0);
        let later = run.run_steps(100);
        let last = later.last().unwrap();
        assert_eq!(
            last.transition.action,
            last.transition.state[0] as usize + 100
        );
        assert!(
            passes
                .lock()
                .unwrap()
                .iter()
                .all(|p| p.0 <= autobatch.max(1))
        );
        // Ends every thread; a hang here is a failure.
        drop(run);
    }
}

#[test]
fn requests_that_arrive_together_share_a_pass() {
    let echo = Echo::new();
    let passes = echo.passes.clone();
    let agent = AsyncPolicy::new(8, echo);
    let barrier = Arc::new(std::sync::Barrier::new(8));
    // One round may be split on a busy machine, not all of them.
    let threads: Vec<_> = (0..8)
        .map(|i| {
            let (mut agent, barrier) = (agent.clone(), barrier.clone());
            std::thread::spawn(move || {
                for round in 0..50 {
                    barrier.wait();
                    let deterministic = i % 2 == 0;
                    let observation = vec![(10 * i + round) as f32, 0.0];
                    let got = agent.act(std::slice::from_ref(&observation), deterministic);
                    let want = 10 * i + round + usize::from(deterministic) * 1000;
                    assert_eq!(got[0].action, want);
                    let scores = agent.forward(&[observation.clone(), vec![0.5, i as f32]]);
                    assert_eq!(scores.shape(), [2, 2]);
                    assert_eq!(scores.to_vec(), [observation[0], 0.0, 0.5, i as f32]);
                }
            })
        })
        .collect();
    threads.into_iter().for_each(|t| t.join().unwrap());
    let passes = passes.lock().unwrap();
    assert!(passes.iter().any(|p| p.0 > 2), "nothing was batched");
}

#[test]
#[should_panic(expected = "environment 0 failed: broken on purpose")]
fn a_failure_in_an_environment_reaches_the_reader() {
    struct Broken;
    impl Environment for Broken {
        type State = Vec<f32>;
        type Action = usize;
        fn state(&self) -> Vec<f32> {
            vec![0.0, 0.0]
        }
        fn step(&mut self, _: usize) -> StepResult<Vec<f32>> {
            panic!("broken on purpose")
        }
        fn reset(&mut self) {}
    }
    let agent = AsyncPolicy::new(1, Echo::new());
    let mut run: AsyncEnvLoop<Echo> = AsyncEnvLoop::new(1, &|_| Broken, agent, 0, false);
    run.run_steps(1);
}

#[test]
fn exploration_follows_its_schedule_and_not_when_deterministic() {
    let epsilon = Epsilon {
        start: 0.9,
        end: 0.1,
        decay: 200.0,
    };
    assert_eq!(epsilon.at(0), 0.9);
    assert!((epsilon.at(200) - (0.1 + 0.8 / std::f64::consts::E)).abs() < 1e-12);
    for (id, device) in devices() {
        let mut policy: EpsilonGreedy<Net, [f32; 4]> =
            EpsilonGreedy::new(Net::new(0, &device), epsilon, 4, &device);
        let observations = vec![[0.1, 0.2, -0.1, 0.0]; 2000];
        let best = policy.act(&observations, true);
        assert!(best.iter().all(|d| d.action == best[0].action), "{id}");
        assert!(best.iter().all(|d| d.context.epsilon == 0.0), "{id}");
        let explored = policy.act(&observations, false);
        for (i, d) in explored.iter().enumerate() {
            assert_eq!(d.context.epsilon, epsilon.at(i), "{id}");
        }
        // Half of the random actions are the other one.
        let others = |from: usize| {
            let part = explored[from..from + 500].iter();
            part.filter(|d| d.action != best[0].action).count()
        };
        assert!(others(0) > 60, "{id}: {}", others(0));
        assert!((5..70).contains(&others(1500)), "{id}: {}", others(1500));
        policy.resume(7);
        assert_eq!(
            policy.act(&observations[..1], false)[0].context.epsilon,
            epsilon.at(7)
        );
        // Deterministic actions do not move the schedule.
        policy.act(&observations, true);
        assert_eq!(
            policy.act(&observations[..1], false)[0].context.epsilon,
            epsilon.at(8)
        );
    }
}

fn config() -> OffPolicyConfig {
    OffPolicyConfig {
        num_envs: 4,
        autobatch_size: 4,
        replay_buffer_size: 1000,
        train_interval: 8,
        train_steps: 2,
        train_batch_size: 16,
        warmup_steps: 64,
        asynchronous: false,
    }
}

fn run<'a>(
    directory: &Folder,
    learner: &'a mut Learner,
) -> RlTraining<'a, Learner, CartPole, fn(u64) -> CartPole> {
    RlTraining::new(directory, CartPole::new as fn(u64) -> CartPole, learner)
        .off_policy(config())
        .steps(600)
        .epoch_steps(200)
        .eval_episodes(3)
        .metric_train(Loss::new())
        .metric_agent(ExplorationRateMetric::new())
        .metric_episode(CumulativeRewardMetric::new())
        .metric_episode(EpisodeLengthMetric::new())
        .quiet()
}

/// Every epoch has its values, for both splits.
#[test]
fn a_run_records_evaluates_saves_and_resumes() {
    for (id, device) in devices() {
        let folder = Folder::new();
        let mut learner = dqn(&device, 1);
        let start = learner.state();
        let log = MemoryLogger::new();
        let report = run(&folder, &mut learner)
            .checkpoints(KeepAll)
            .observer(log.clone())
            .run()
            .unwrap();
        assert_eq!(
            (report.steps, report.stopped.as_deref()),
            (600, None),
            "{id}"
        );
        // Steps 64, 72, .. 600, two each.
        assert_eq!(report.updates, 2 * 68, "{id}");
        let changed = learner.state();
        assert_ne!(
            changed["0.weight"].to_vec(),
            start["0.weight"].to_vec(),
            "{id}"
        );
        let history = &report.history;
        for epoch in 1..=3 {
            for split in [Split::Train, Split::Valid] {
                let value = |m: &str| history.value(m, &split, epoch);
                // Reward 1 per step.
                assert_eq!(
                    value("Reward"),
                    value("Episode length"),
                    "{id} {epoch} {split}"
                );
                assert!(value("Reward").unwrap() >= 8.0);
                let explored = value("Exploration rate").unwrap();
                match split {
                    Split::Valid => assert_eq!(explored, 0.0),
                    _ => assert!(explored > 0.0 && explored < 0.9),
                }
                assert_eq!(value("Loss").is_some(), split == Split::Train);
            }
        }
        let exploration = log.values("Exploration rate", &Split::Train);
        assert_eq!(exploration.len(), 600, "{id}");
        assert!((exploration[0] - 0.9).abs() < 1e-6);
        assert!(exploration.windows(2).all(|w| w[1] <= w[0]));
        assert_eq!(
            log.values("Loss", &Split::Train).len(),
            report.updates,
            "{id}"
        );
        assert_eq!(saved_epochs(&folder).unwrap(), [1, 2, 3]);
        assert_eq!(&History::read(&folder).unwrap(), history);

        // The checkpoint of the last epoch is the learner as it was left.
        let file = io::load(checkpoint_path(&folder, 3), &Device::cpu()).unwrap();
        assert_eq!(
            file["model.0.weight"].to_vec(),
            changed["0.weight"].to_vec()
        );
        assert!(file.contains_key("target.0.weight"), "{id}");
        assert!(file.contains_key("optim.0.weight.step"), "{id}");

        // Another learner goes on from there, with its steps and history.
        let mut other = dqn(&device, 2);
        let log = MemoryLogger::new();
        let resumed = run(&folder, &mut other)
            .steps(800)
            .start(Start::Last)
            .checkpoints(KeepLast(1))
            .observer(log.clone())
            .run()
            .unwrap();
        assert_eq!(resumed.steps, 800, "{id}");
        assert_eq!(
            resumed.history.value("Reward", &Split::Valid, 2),
            history.value("Reward", &Split::Valid, 2)
        );
        assert!(resumed.history.value("Reward", &Split::Valid, 4).is_some());
        // The schedule of the exploration goes on, and the memory starts empty.
        let exploration = log.values("Exploration rate", &Split::Train);
        assert!(exploration[0] < 0.06, "{id}: {}", exploration[0]);
        assert_eq!(resumed.updates, 2 * 24, "{id}");
        assert_eq!(saved_epochs(&folder).unwrap(), [4]);

        // A run there is not written over by mistake.
        let again = run(&folder, &mut other).run();
        assert!(matches!(again, Err(Error::Config(_))), "{id}");
        let none = run(&folder, &mut other).start(Start::Epoch(9)).run();
        assert!(matches!(none, Err(Error::Checkpoint(_))), "{id}");
    }
}

#[test]
fn the_asynchronous_run_and_the_inference_device() {
    for (id, device) in devices() {
        let folder = Folder::new();
        let mut learner = dqn(&device, 3);
        let report = run(&folder, &mut learner)
            .off_policy(OffPolicyConfig {
                asynchronous: true,
                ..config()
            })
            .inference_device(&Device::cpu())
            .run()
            .unwrap();
        assert_eq!((report.steps, report.updates), (600, 136), "{id}");
        assert!(report.history.last("Reward", &Split::Valid).is_some());
    }
}

/// Stops the run when it has been told of so many batches.
struct StopAt(Interrupter, Split);

impl Observer for StopAt {
    fn event(&mut self, event: &Event) -> std::io::Result<()> {
        if let Event::SplitStart(at) = event
            && at.split == self.1
            && at.epoch == 2
        {
            self.0.stop("enough");
        }
        Ok(())
    }
}

#[test]
fn rules_and_interruptions_stop_a_run_and_leave_a_checkpoint() {
    let device = Device::cpu();
    // A rule, after the first epoch that satisfies it.
    let folder = Folder::new();
    let mut learner = dqn(&device, 1);
    let report = run(&folder, &mut learner)
        .checkpoints(KeepBest::new("Reward", Split::Valid))
        .stop_when(|h: &History| (h.rows().iter().any(|r| r.epoch == 2)).then(|| "two".into()))
        .run()
        .unwrap();
    assert_eq!(
        (report.steps, report.stopped.as_deref()),
        (400, Some("two"))
    );

    // While collecting: the run stops in the middle of epoch 2; while evaluating it: after it.
    for (split, steps) in [(Split::Train, 200), (Split::Valid, 400)] {
        let folder = Folder::new();
        let interrupter = Interrupter::new();
        let mut learner = dqn(&device, 1);
        let report = run(&folder, &mut learner)
            .checkpoints(KeepLast(1))
            .with_interrupter(interrupter.clone())
            .observer(StopAt(interrupter, split.clone()))
            .run()
            .unwrap();
        assert_eq!(report.stopped.as_deref(), Some("enough"), "{split}");
        assert_eq!(report.steps, steps, "{split}");
        assert_eq!(saved_epochs(&folder).unwrap(), [2], "{split}");
        let resumed = run(&folder, &mut learner)
            .start(Start::Last)
            .checkpoints(KeepLast(1))
            .run()
            .unwrap();
        assert_eq!((resumed.steps, resumed.stopped), (600, None), "{split}");
    }
}

#[test]
fn a_strategy_of_ones_own_keeps_the_rest() {
    /// Collects without learning.
    struct Watch(Option<LockstepLoop<CartPole, EpsilonGreedy<Net, [f32; 4]>>>);
    impl Strategy<Learner> for Watch {
        fn train(
            &mut self,
            learner: &mut Learner,
            until: usize,
            monitor: &mut Monitor<'_, Learner>,
        ) -> forja_train::Result<()> {
            let envs = self.0.get_or_insert_with(|| {
                LockstepLoop::new(1, &CartPole::new, learner.policy(), 0, false)
            });
            while monitor.steps() < until {
                for step in envs.run_steps(1) {
                    monitor.env_step(&step)?;
                }
            }
            Ok(())
        }
    }
    let folder = Folder::new();
    let mut learner = dqn(&Device::cpu(), 1);
    let start = learner.state()["0.weight"].to_vec();
    let report = run(&folder, &mut learner)
        .strategy(Watch(None))
        .run()
        .unwrap();
    assert_eq!((report.steps, report.updates), (600, 0));
    assert!(report.history.last("Reward", &Split::Train).is_some());
    assert_eq!(report.history.last("Loss", &Split::Train), None);
    assert_eq!(learner.state()["0.weight"].to_vec(), start);
}

#[test]
fn settings_that_cannot_work_are_errors_before_the_run() {
    let mut learner = dqn(&Device::cpu(), 1);
    let folder = Folder::new();
    let unknown = run(&folder, &mut learner)
        .checkpoints(KeepBest::new("Accuracy", Split::Valid))
        .run();
    assert!(matches!(unknown, Err(Error::Config(_))));
    let no_eval = run(&folder, &mut learner)
        .eval_episodes(0)
        .checkpoints(KeepBest::new("Reward", Split::Valid))
        .run();
    assert!(matches!(no_eval, Err(Error::Config(_))));
    let twice = run(&folder, &mut learner)
        .metric_episode(CumulativeRewardMetric::new())
        .run();
    assert!(matches!(twice, Err(Error::Config(_))));
    assert!(!folder.as_ref().exists());
}

/// What the card asks: a DQN that solves CartPole, a mean reward of 475 over 100 episodes. The
/// same seed repeats the run, so this does not fail by chance. `examples/cartpole` does it with
/// many seeds.
#[test]
fn a_dqn_solves_cartpole() {
    // With this small network about one seed in four does not get there in 100,000 steps, whatever
    // the generator of the first weights: 156 seeds with this one, 163 with the one before.
    const SEED: u64 = 6;
    let device = Device::cpu();
    let folder = Folder::new();
    let mut learner: Learner = Dqn::new(
        &device,
        |d| Net::new(SEED, d),
        |params| AdamW::new(params, 2e-3, 0.0),
        DqnConfig {
            tau: 0.01,
            epsilon: Epsilon {
                start: 0.99,
                end: 0.02,
                decay: 4000.0,
            },
            loss: DqnLoss::Huber,
            double: true,
            clip_grad_value: Some(10.0),
            seed: SEED,
            ..DqnConfig::default()
        },
    );
    let report = RlTraining::new(&folder, CartPole::new, &mut learner)
        .off_policy(OffPolicyConfig {
            num_envs: 8,
            replay_buffer_size: 50_000,
            train_interval: 8,
            train_steps: 4,
            train_batch_size: 64,
            warmup_steps: 1000,
            ..OffPolicyConfig::default()
        })
        .steps(100_000)
        .epoch_steps(2000)
        .eval_episodes(20)
        .seed(SEED)
        .metric_episode(CumulativeRewardMetric::new())
        .checkpoints(KeepBest::new("Reward", Split::Valid))
        .stop_when(|h: &History| {
            (h.last("Reward", &Split::Valid)? >= 495.0).then(|| "solved".into())
        })
        .quiet()
        .run()
        .unwrap();
    let (epoch, best) = report.history.best("Reward", &Split::Valid).unwrap();
    learner
        .load(&io::load(checkpoint_path(&folder, epoch), &device).unwrap())
        .unwrap();
    let mut judge = LockstepLoop::new(10, &CartPole::new, learner.policy(), 0x5EED, true);
    let episodes = judge.run_episodes(100);
    let total: f64 = episodes
        .iter()
        .map(|t| t.summary().unwrap().cum_reward)
        .sum();
    assert!(
        total / 100.0 >= 475.0,
        "mean {} after {} steps; best evaluation {best}",
        total / 100.0,
        report.steps
    );
}

/// Going back to an earlier checkpoint deletes what came after it, and a run that a rule stopped
/// stays stopped.
#[test]
fn resuming_leaves_no_checkpoint_of_the_abandoned_run() {
    let device = Device::cpu();
    let folder = Folder::new();
    let mut learner = dqn(&device, 1);
    run(&folder, &mut learner)
        .checkpoints(KeepAll)
        .run()
        .unwrap();
    let report = run(&folder, &mut learner)
        .steps(400)
        .start(Start::Epoch(1))
        .checkpoints(KeepAll)
        .run()
        .unwrap();
    assert_eq!(report.steps, 400);
    assert_eq!(saved_epochs(&folder).unwrap(), [1, 2]);

    let enough = |h: &History| (h.rows().iter().any(|r| r.epoch == 2)).then(|| "two".into());
    let report = run(&folder, &mut learner)
        .start(Start::Last)
        .stop_when(enough)
        .run()
        .unwrap();
    assert_eq!((report.steps, report.updates), (400, 0));
    assert_eq!(report.stopped.as_deref(), Some("two"));

    // Interrupted in epoch 2 and resumed with a rule that does not keep it: its partial checkpoint
    // goes away.
    let folder = Folder::new();
    let interrupter = Interrupter::new();
    run(&folder, &mut learner)
        .checkpoints(KeepEvery(3))
        .with_interrupter(interrupter.clone())
        .observer(StopAt(interrupter, Split::Train))
        .run()
        .unwrap();
    assert_eq!(saved_epochs(&folder).unwrap(), [2]);
    run(&folder, &mut learner)
        .start(Start::Last)
        .checkpoints(KeepEvery(3))
        .run()
        .unwrap();
    assert_eq!(saved_epochs(&folder).unwrap(), [3]);
}
