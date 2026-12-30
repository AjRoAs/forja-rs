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
        Net::sized(4, 32, 2, seed, device)
    }

    fn sized(inputs: usize, width: usize, outputs: usize, seed: u64, device: &Device) -> Net {
        let mut rng = Rng::new(seed);
        Net(
            Linear::new(inputs, width, true, &mut rng, device),
            Linear::new(width, outputs, true, &mut rng, device),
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

/// The memory draws as the formulas of the paper say, calculated here one by one.
#[test]
fn a_memory_with_priorities_draws_the_errors() {
    let priority = Priority { alpha: 0.7, beta: 0.4, beta_steps: 20, epsilon: 0.01 };
    let mut memory: TransitionBuffer<[f32; 1], usize> = TransitionBuffer::prioritized(5, priority);
    let step = |i: usize| Transition {
        state: [i as f32],
        next_state: [i as f32 + 1.0],
        action: i,
        reward: i as f32,
        done: i.is_multiple_of(2),
    };
    (0..8).for_each(|i| memory.push(step(i)));
    // It has 5, 6 and 7 where 0, 1 and 2 were, and then 3 and 4.
    let errors = [0.5, -2.0, 0.0, 0.1];
    memory.set_errors(&[0, 1, 2, 4], &errors);
    let p: Vec<f64> = [0.5f64, 2.0, 0.0, f64::NAN, 0.1]
        .iter()
        // The one at 3 still has the largest, which was 1 when it came.
        .map(|e| if e.is_nan() { 1.0 } else { (e + 0.01).powf(0.7) })
        .collect();
    let total: f64 = p.iter().sum();
    let smallest = p.iter().copied().fold(f64::MAX, f64::min);
    let beta = 0.4 + 0.6 * 8.0 / 20.0;
    let mut rng = Rng::new(3);
    let (rounds, size) = (4000, 8);
    let mut seen = [0usize; 5];
    for _ in 0..rounds {
        let batch = memory.sample(size, &mut rng, &Device::cpu());
        let weights = batch.weights.unwrap().to_vec();
        for (i, &row) in batch.rows.iter().enumerate() {
            seen[row] += 1;
            assert!((weights[i] as f64 - (p[row] / smallest).powf(-beta)).abs() < 1e-6);
        }
        let held = [5, 6, 7, 3, 4];
        let want: Vec<i32> = batch.rows.iter().map(|&r| held[r]).collect();
        assert_eq!(batch.actions.to_vec_i32(), want);
    }
    let n = (rounds * size) as f64;
    for (row, &seen) in seen.iter().enumerate() {
        let want = p[row] / total;
        // Five standard errors of independent draws; one from each part of the sum varies less.
        let error = 5.0 * (want * (1.0 - want) / n).sqrt();
        assert!((seen as f64 / n - want).abs() < error, "row {row}: {} for {want}", seen as f64 / n);
    }

    // Saved and loaded it goes on the same, though each is in another place, and also in a smaller one.
    let saved = memory.save().unwrap();
    let mut other = TransitionBuffer::prioritized(5, priority);
    other.load(&saved).unwrap();
    assert!(other.iter().eq(memory.iter()));
    let again = other.save().unwrap();
    assert!(again.keys().eq(saved.keys()));
    assert!(again.iter().all(|(n, t)| t.to_bytes() == saved[n].to_bytes()));
    let mut small: TransitionBuffer<[f32; 1], usize> = TransitionBuffer::new(2);
    small.load(&saved).unwrap();
    assert!(small.iter().eq(memory.iter().skip(3)));
    let mut wrong: TransitionBuffer<[f32; 2], usize> = TransitionBuffer::new(2);
    assert!(wrong.load(&saved).is_err());
}

/// The errors that a learner tells are those of its loss, where each counts by its weight.
#[test]
fn weights_multiply_the_losses() {
    for (id, device) in devices() {
        let all: Vec<Transition<[f32; 4], usize>> = (0..6)
            .map(|i| Transition { state: [i as f32; 4], next_state: [1.0; 4], action: i % 2, reward: i as f32, done: i == 3 })
            .collect();
        let mut batch = TransitionBatch::new(&all.iter().collect::<Vec<_>>(), &device);
        let weights = [1.0, 0.5, 0.0, 2.0, 0.1, 1.0];
        batch.weights = Some(Tensor::from_vec(weights.to_vec(), &[6], &device));
        let output = dqn(&device, 1).train(batch);
        let errors = output.errors.to_vec();
        let want = errors.iter().zip(weights).map(|(e, w)| w * e * e).sum::<f32>() / 6.0;
        assert!((output.loss.item() - want).abs() < 1e-5 * want, "{id}: {} for {want}", output.loss.item());
    }
}

#[test]
#[should_panic(expected = "the error of a transition is NaN")]
fn a_memory_does_not_take_errors_that_are_not_numbers() {
    let mut memory: TransitionBuffer<[f32; 1], usize> = TransitionBuffer::prioritized(5, Priority::default());
    memory.push(Transition { state: [0.0], next_state: [0.0], action: 0, reward: 0.0, done: false });
    memory.set_errors(&[0], &[f64::NAN]);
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
        priority: None,
        save_memory: false,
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

/// The memory of the checkpoint comes back: the resumed run learns from its first round on, where another would wait to
/// have enough.
#[test]
fn a_run_with_priorities_resumes_with_its_memory() {
    for (id, device) in devices() {
        for save_memory in [true, false] {
            let folder = Folder::new();
            let config = OffPolicyConfig {
                priority: Some(Priority::default()),
                save_memory,
                train_batch_size: 64,
                ..config()
            };
            let mut learner = dqn(&device, 1);
            run(&folder, &mut learner).off_policy(config.clone()).checkpoints(KeepAll).run().unwrap();
            let file = io::load(checkpoint_path(&folder, 3), &Device::cpu()).unwrap();
            assert_eq!(file.contains_key("strategy.states"), save_memory, "{id}");
            if save_memory {
                assert_eq!(file["strategy.states"].shape(), [600, 4], "{id}");
                let priorities = file["strategy.priorities"].to_vec_f64();
                assert!(priorities.iter().any(|&p| p != priorities[0]), "{id}");
            }
            let mut other = dqn(&device, 2);
            let again = run(&folder, &mut other).off_policy(config).steps(640).start(Start::Last);
            // 40 steps in rounds of 8, with 2 optimizer steps each, or not enough for a batch.
            assert_eq!(again.run().unwrap().updates, if save_memory { 10 } else { 0 }, "{id}");
        }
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

type Critic = ActorCritic<Net, Net, AdamW, [f32; 4]>;

fn actor_critic(device: &Device, seed: u64, lr: f32, config: ActorCriticConfig) -> Critic {
    ActorCritic::new(
        device,
        move |d| Net::sized(4, 64, 2, seed, d),
        Net::sized(4, 64, 1, seed + 1000, device),
        |params| AdamW::new(params, lr, 0.0),
        ActorCriticConfig { seed, ..config },
    )
}

type Soft = Sac<Net, Net, AdamW, [f32; 3]>;

fn sac(device: &Device, seed: u64) -> Soft {
    Sac::new(
        device,
        move |d| Net::sized(3, 64, 2, seed, d),
        move |d| [1, 2].map(|i| Net::sized(4, 64, 1, seed + 1000 * i, d)),
        |params| AdamW::new(params, 3e-3, 0.0),
        SacConfig {
            seed,
            ..SacConfig::default()
        },
    )
}

/// The parameters and the state of the optimizers, to compare bit by bit.
fn bits(learner: &impl PolicyLearner) -> Vec<(String, Vec<f32>)> {
    let saved = learner.save().into_iter();
    saved
        .map(|(n, t)| (n, t.to_dtype(forja::DType::F32).to_vec()))
        .collect()
}

#[test]
fn on_policy_runs_learn_from_whole_rollouts_and_resume() {
    for (id, device) in devices() {
        let config = || ActorCriticConfig {
            epochs: 2,
            batch_size: 24,
            ..ActorCriticConfig::ppo()
        };
        let folder = Folder::new();
        let go = |learner: &mut Critic, steps: usize, start: Start| {
            RlTraining::new(&folder, CartPole::new, learner)
                .on_policy(OnPolicyConfig {
                    num_envs: 4,
                    rollout_steps: 16,
                })
                .steps(steps)
                // An epoch ends in the middle of a rollout, and of a turn of the environments.
                .epoch_steps(150)
                .start(start)
                .metric_train(Loss::new())
                .metric_episode(CumulativeRewardMetric::new())
                .checkpoints(KeepAll)
                .quiet()
                .run()
                .unwrap()
        };
        let mut learner = actor_critic(&device, 1, 1e-3, config());
        let before = bits(&learner);
        let report = go(&mut learner, 300, Start::New);
        // Four rollouts of 64 in 300 steps, two passes each with batches of 24, 24 and 16.
        assert_eq!((report.steps, report.updates), (300, 4 * 2 * 3), "{id}");
        assert!(report.history.last("Loss", &Split::Train).unwrap().is_finite());
        assert_ne!(bits(&learner)[0], before[0], "{id}");

        // A run of no more steps leaves what the checkpoint had, optimizer included.
        let mut other = actor_critic(&device, 2, 1e-3, config());
        go(&mut other, 300, Start::Last);
        assert_eq!(bits(&other), bits(&learner), "{id}");
        assert_eq!(go(&mut other, 450, Start::Last).updates, 2 * 2 * 3, "{id}");
    }
}

#[test]
#[should_panic(expected = "RlTraining::on_policy")]
fn ppo_does_not_learn_from_a_memory() {
    let folder = Folder::new();
    let mut learner = actor_critic(&Device::cpu(), 1, 1e-3, ActorCriticConfig::ppo());
    let _ = RlTraining::new(&folder, CartPole::new, &mut learner)
        .steps(100)
        .quiet()
        .run();
}

/// Loads a checkpoint, and then broken ones, which must change nothing.
fn check_loading<L: PolicyLearner>(trained: &L, fresh: &mut L) {
    let saved = trained.save();
    assert_ne!(bits(fresh), bits(trained));
    fresh.load(&saved).unwrap();
    assert_eq!(bits(fresh), bits(trained));
    // Every parameter and buffer is different, and one of them is wrong.
    let other: PolicyState = saved
        .iter()
        .map(|(n, t)| (n.clone(), (t + &Tensor::ones(&[], t.device())).to_dtype(t.dtype())))
        .collect();
    let wrong = Tensor::zeros(&[7, 7, 7], &Device::cpu());
    for name in saved.keys() {
        let mut broken = other.clone();
        broken.insert(name.clone(), wrong.clone());
        assert!(fresh.load(&broken).is_err(), "{name}");
        assert_eq!(bits(fresh), bits(trained), "{name}");
    }
}

#[test]
fn a_wrong_checkpoint_changes_nothing() {
    for (_, device) in devices() {
        let transitions: Vec<Transition<[f32; 3], Vec<f32>>> = (0..8)
            .map(|i| Transition {
                state: [i as f32, 1.0, 0.0],
                next_state: [i as f32 + 1.0, 1.0, 0.0],
                action: vec![0.1 * i as f32],
                reward: 1.0,
                done: i % 3 == 0,
            })
            .collect();
        let mut soft = sac(&device, 1);
        let all: Vec<_> = transitions.iter().collect();
        soft.train(TransitionBatch::new(&all, &device));
        check_loading(&soft, &mut sac(&device, 2));

        let config = ActorCriticConfig::a2c;
        let mut learner = actor_critic(&device, 1, 1e-3, config());
        let mut envs = LockstepLoop::new(2, &CartPole::new, learner.policy(), 1, false);
        learner.learn(&envs.run_steps(10));
        check_loading(&learner, &mut actor_critic(&device, 2, 1e-3, config()));
    }
}

#[test]
fn policies_draw_from_their_distributions() {
    for (id, device) in devices() {
        // Without weights the networks give their biases.
        let fixed = |bias: [f32; 2], d: &Device| {
            let net = Net::sized(4, 8, 2, 0, d);
            for (name, p) in net.params() {
                let value = match name.as_str() {
                    "1.bias" => Tensor::from_vec(bias.to_vec(), &[2], d),
                    _ => Tensor::zeros(p.get().shape(), d),
                };
                p.set(&value);
            }
            net
        };
        let seen = vec![[0.0f32; 4]; 20_000];
        let n = seen.len() as f64;
        // Probabilities 1/4 and 3/4.
        let net = fixed([0.0, 3f32.ln()], &device);
        let mut policy = CategoricalPolicy::new(net, 1, &device);
        assert!(policy.act(&seen[..3], true).iter().all(|a| a.action == 1));
        let ones = policy.act(&seen, false).iter().map(|a| a.action).sum::<usize>();
        // Five standard errors.
        let error = 5.0 * (0.25 * 0.75 / n).sqrt();
        assert!((ones as f64 / n - 0.75).abs() < error, "{id}: {ones}");

        // Mean 0.3 and deviation 0.5 before the squashing.
        let net = fixed([0.3, 0.5f32.ln()], &device);
        let mut policy = SquashedGaussian::new(net, 1, &device);
        let best = policy.act(&seen[..3], true);
        assert!(best.iter().all(|a| (a.action[0] - 0.3f32.tanh()).abs() < 1e-6));
        let drawn: Vec<f64> = policy
            .act(&seen, false)
            .iter()
            .map(|a| (a.action[0] as f64).atanh())
            .collect();
        let mean = drawn.iter().sum::<f64>() / n;
        let std = (drawn.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        assert!((mean - 0.3).abs() < 5.0 * 0.5 / n.sqrt(), "{id}: mean {mean}");
        assert!((std - 0.5).abs() < 5.0 * 0.5 / (2.0 * n).sqrt(), "{id}: std {std}");
    }
}

#[test]
fn a_gaussian_policy_draws_without_limits() {
    for (id, device) in devices() {
        let net = Net::sized(4, 8, 4, 0, &device);
        for (name, p) in net.params() {
            let value = match name.as_str() {
                "1.bias" => Tensor::from_vec(vec![3.0, -1.0, 0.5f32.ln(), 0.0], &[4], &device),
                _ => Tensor::zeros(p.get().shape(), &device),
            };
            p.set(&value);
        }
        let mut policy = GaussianPolicy::new(net, 1, &device);
        let seen = vec![[0.0f32; 4]; 20_000];
        assert!(policy.act(&seen[..3], true).iter().all(|a| a.action == [3.0, -1.0]), "{id}");
        let drawn = policy.act(&seen, false);
        for (i, mean, std) in [(0, 3.0, 0.5), (1, -1.0, 1.0)] {
            let n = drawn.len() as f64;
            let values: Vec<f64> = drawn.iter().map(|a| a.action[i] as f64).collect();
            let got = values.iter().sum::<f64>() / n;
            let spread = (values.iter().map(|v| (v - got).powi(2)).sum::<f64>() / n).sqrt();
            assert!((got - mean).abs() < 5.0 * std / n.sqrt(), "{id}: mean {got}");
            assert!((spread - std).abs() < 5.0 * std / (2.0 * n).sqrt(), "{id}: deviation {spread}");
        }
    }
}

/// The mean reward of 100 episodes that training did not see, with the best policy.
fn judge<E: Environment<State = [f32; N]>, L: PolicyLearner, const N: usize>(
    learner: &L,
    make: fn(u64) -> E,
) -> f64
where
    <L::Policy as Policy>::Observation: From<[f32; N]>,
    E::Action: From<<L::Policy as Policy>::Action>,
{
    let mut envs = LockstepLoop::new(10, &make, learner.policy(), 0x5EED, true);
    let episodes = envs.run_episodes(100);
    let total: f64 = episodes.iter().map(|t| t.summary().unwrap().cum_reward).sum();
    total / 100.0
}

/// Trains until an evaluation solves CartPole and gives the mean reward of [`judge`]. The same seed
/// repeats the run, as in `a_dqn_solves_cartpole`.
fn cartpole(seed: u64, lr: f32, config: ActorCriticConfig, rollout_steps: usize) -> f64 {
    let folder = Folder::new();
    let mut learner = actor_critic(&Device::cpu(), seed, lr, config);
    RlTraining::new(&folder, CartPole::new, &mut learner)
        .on_policy(OnPolicyConfig {
            num_envs: 8,
            rollout_steps,
        })
        .steps(200_000)
        .epoch_steps(8192)
        .eval_episodes(20)
        .seed(seed)
        .metric_episode(CumulativeRewardMetric::new())
        .stop_when(|h: &History| {
            (h.last("Reward", &Split::Valid)? >= 495.0).then(|| "solved".into())
        })
        .quiet()
        .run()
        .unwrap();
    judge(&learner, CartPole::new)
}

#[test]
fn ppo_solves_cartpole() {
    let mean = cartpole(1, 1e-3, ActorCriticConfig::ppo(), 128);
    assert!(mean >= 475.0, "mean {mean}");
}

#[test]
fn a2c_solves_cartpole() {
    let mean = cartpole(5, 2e-3, ActorCriticConfig::a2c(), 16);
    assert!(mean >= 475.0, "mean {mean}");
}

/// The network gives the mean, and the deviation is a parameter that does not depend on what it sees, as in
/// Stable-Baselines3.
struct Free(Net, Param);

impl Module for Free {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mean = self.0.forward(x);
        Tensor::cat(&[&mean, &self.1.get().expand(mean.shape())], 1)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut all = self.0.params();
        all.push(("log_std".into(), self.1.clone()));
        all
    }
}

#[test]
fn ppo_swings_the_pendulum_up() {
    let folder = Folder::new();
    let cpu = Device::cpu();
    let mut learner: ActorCritic<Free, Net, AdamW, [f32; 3], Continuous> = ActorCritic::new(
        &cpu,
        |d| Free(Net::sized(3, 64, 1, 1, d), Param::new(&Tensor::zeros(&[1, 1], d))),
        Net::sized(3, 64, 1, 2, &cpu),
        |params| AdamW::new(params, 3e-3, 0.0),
        ActorCriticConfig { gamma: 0.9, seed: 1, ..ActorCriticConfig::ppo() },
    );
    let before = judge(&learner, Pendulum::new);
    RlTraining::new(&folder, Pendulum::new, &mut learner)
        .on_policy(OnPolicyConfig { num_envs: 8, rollout_steps: 256 })
        .steps(300_000)
        .epoch_steps(8 * 256 * 4)
        .eval_episodes(20)
        .seed(1)
        .metric_episode(CumulativeRewardMetric::new())
        .stop_when(|h: &History| (h.last("Reward", &Split::Valid)? >= -180.0).then(|| "up".into()))
        .quiet()
        .run()
        .unwrap();
    let after = judge(&learner, Pendulum::new);
    assert!(before < -900.0 && after > -250.0, "from {before} to {after}");
}

#[test]
fn sac_swings_the_pendulum_up() {
    let folder = Folder::new();
    let mut learner = sac(&Device::cpu(), 1);
    let before = judge(&learner, Pendulum::new);
    RlTraining::new(&folder, Pendulum::new, &mut learner)
        .off_policy(OffPolicyConfig {
            num_envs: 4,
            replay_buffer_size: 50_000,
            train_interval: 4,
            train_steps: 4,
            train_batch_size: 128,
            warmup_steps: 1000,
            ..OffPolicyConfig::default()
        })
        .steps(20_000)
        .epoch_steps(2000)
        .eval_episodes(20)
        .seed(1)
        .metric_episode(CumulativeRewardMetric::new())
        .stop_when(|h: &History| {
            (h.last("Reward", &Split::Valid)? >= -180.0).then(|| "up".into())
        })
        .quiet()
        .run()
        .unwrap();
    let after = judge(&learner, Pendulum::new);
    // About -1300 without learning; swinging up from any angle costs about 150.
    assert!(before < -900.0 && after > -250.0, "from {before} to {after}");
}
