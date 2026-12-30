//! The whole run: collect experience, learn from it, evaluate, save and decide whether to go on.

use crate::policy::prefixed;
use crate::runner::mix;
use crate::{
    AsyncEnvLoop, AsyncPolicy, EnvLoop, Environment, EnvironmentInit, EpisodeSummary, LockstepLoop,
    OnPolicyLearner, Policy, PolicyLearner, PolicyState, Priority, StepOf, TransitionBuffer,
};
use forja::{Device, Rng, io};
use forja_train::{
    Adaptor, Context, Error, Event, FileLogger, History, Info, Interrupter, Keep, Metric,
    MetricSet, Observer, Observers, Position, Result, Saver, Split, Start, StopRule,
    checkpoint_path, display, saved_epochs,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The settings of the off-policy loop.
#[derive(Clone, Debug, PartialEq)]
pub struct OffPolicyConfig {
    /// Environments collecting experience at once.
    pub num_envs: usize,
    /// Observations in one pass of the policy, with [`OffPolicyConfig::asynchronous`].
    pub autobatch_size: usize,
    /// Each environment on a thread of its own, with [`AsyncEnvLoop`]. Otherwise they are stepped
    /// in turns, with [`LockstepLoop`], and a seed repeats a run.
    pub asynchronous: bool,
    /// Transitions kept in memory.
    pub replay_buffer_size: usize,
    /// Environment steps between rounds of training.
    pub train_interval: usize,
    /// Optimizer steps in each round.
    pub train_steps: usize,
    /// Transitions in each batch.
    pub train_batch_size: usize,
    /// Environment steps before the first round.
    pub warmup_steps: usize,
    /// Draws more often the transitions that the learner predicts worse. It must tell how much:
    /// [`PolicyLearner::errors`], as [`Dqn`](crate::Dqn) and [`Sac`](crate::Sac) do.
    pub priority: Option<Priority>,
    /// Puts the memory in the checkpoints too, for a resumed run not to start filling another. Every one of them has it
    /// whole.
    pub save_memory: bool,
}

impl Default for OffPolicyConfig {
    fn default() -> OffPolicyConfig {
        OffPolicyConfig {
            num_envs: 1,
            autobatch_size: 1,
            asynchronous: false,
            replay_buffer_size: 1024,
            train_interval: 1,
            train_steps: 1,
            train_batch_size: 32,
            warmup_steps: 0,
            priority: None,
            save_memory: false,
        }
    }
}

/// The settings of the on-policy loop.
#[derive(Clone, Debug, PartialEq)]
pub struct OnPolicyConfig {
    /// Environments collecting experience, in turns.
    pub num_envs: usize,
    /// Steps of each environment before learning from them and forgetting them.
    pub rollout_steps: usize,
}

impl Default for OnPolicyConfig {
    fn default() -> OnPolicyConfig {
        OnPolicyConfig {
            num_envs: 8,
            rollout_steps: 128,
        }
    }
}

/// The train-step, agent and episode metrics of one split.
struct Metrics<L: PolicyLearner> {
    train: MetricSet<L::Output>,
    agent: MetricSet<<L::Policy as Policy>::Context>,
    episode: MetricSet<EpisodeSummary>,
}

impl<L: PolicyLearner> Default for Metrics<L> {
    fn default() -> Self {
        Metrics {
            train: MetricSet::new(),
            agent: MetricSet::new(),
            episode: MetricSet::new(),
        }
    }
}

/// What a [`Strategy`] reports to: it counts the environment steps, feeds the metrics and says
/// when to stop.
pub struct Monitor<'a, L: PolicyLearner> {
    metrics: &'a mut Metrics<L>,
    observers: &'a mut Observers,
    interrupter: &'a Interrupter,
    at: Position,
    began: Instant,
    /// Environment steps of the whole run.
    steps: usize,
    /// Optimizer steps of the whole run.
    updates: &'a mut usize,
}

impl<L: PolicyLearner> Monitor<'_, L> {
    /// Environment steps reported so far in the whole run.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Whether somebody asked the run to stop.
    pub fn should_stop(&self) -> bool {
        self.interrupter.should_stop()
    }

    fn context(&self, items: usize) -> Context {
        Context {
            split: self.at.split.clone(),
            epoch: self.at.epoch,
            iteration: self.at.iteration,
            step: *self.updates,
            items,
            lr: None,
            seconds: self.began.elapsed().as_secs_f64(),
        }
    }

    /// One environment step, and its episode if it ends there.
    pub fn env_step(&mut self, step: &StepOf<L::Policy>) -> Result<()> {
        self.steps += 1;
        self.at.iteration += 1;
        self.at.items += 1;
        let ctx = self.context(1);
        let context = step.context.clone();
        self.metrics
            .agent
            .measure(self.at.clone(), &[(context, ctx.clone())]);
        if let Some(episode) = step.summary() {
            self.metrics
                .episode
                .measure(self.at.clone(), &[(episode, ctx)]);
        }
        self.poll()
    }

    /// One optimizer step.
    pub fn train_step(&mut self, output: L::Output, items: usize) -> Result<()> {
        *self.updates += 1;
        let ctx = self.context(items);
        self.metrics
            .train
            .measure(self.at.clone(), &[(output, ctx)]);
        self.metrics.train.poll(self.observers)
    }

    fn poll(&mut self) -> Result<()> {
        self.metrics.agent.poll(self.observers)?;
        self.metrics.episode.poll(self.observers)
    }
}

/// How experience is collected and learned from. [`RlTraining::off_policy`] and
/// [`RlTraining::on_policy`] are those provided; another goes in [`RlTraining::strategy`] and keeps the metrics, evaluations and checkpoints.
pub trait Strategy<L: PolicyLearner> {
    /// Acts and learns, reporting every step to `monitor`, until [`Monitor::steps`] reaches
    /// `until` or [`Monitor::should_stop`].
    fn train(&mut self, learner: &mut L, until: usize, monitor: &mut Monitor<'_, L>) -> Result<()>;

    /// What a checkpoint must have, besides the learner, to go on. By default nothing.
    fn save(&self) -> Result<PolicyState> {
        Ok(PolicyState::new())
    }

    /// Takes what [`Strategy::save`] gave when the run starts from a checkpoint that has something of it, in the memory
    /// of the host.
    fn load(&mut self, _state: &PolicyState) -> Result<()> {
        Ok(())
    }
}

type Experience<L> = TransitionBuffer<
    <<L as PolicyLearner>::Policy as Policy>::Observation,
    <<L as PolicyLearner>::Policy as Policy>::Action,
>;

/// Gives the loop its environments once the learner is there.
type MakeLoop<L> = Box<dyn Fn(&L, usize) -> Box<dyn EnvLoop<<L as PolicyLearner>::Policy>>>;

struct OffPolicy<L: PolicyLearner> {
    config: OffPolicyConfig,
    make: MakeLoop<L>,
    envs: Option<Box<dyn EnvLoop<L::Policy>>>,
    memory: Experience<L>,
    rng: Rng,
    /// Steps since the last round of training.
    since: usize,
}

impl<L: PolicyLearner> Strategy<L> for OffPolicy<L> {
    fn train(&mut self, learner: &mut L, until: usize, monitor: &mut Monitor<'_, L>) -> Result<()> {
        let c = &self.config;
        let envs = self
            .envs
            .get_or_insert_with(|| (self.make)(learner, monitor.steps()));
        while monitor.steps() < until && !monitor.should_stop() {
            let count = (c.train_interval - self.since).min(until - monitor.steps());
            for step in envs.run_steps(count) {
                monitor.env_step(&step)?;
                self.memory.push(step.transition);
            }
            self.since += count;
            if self.since < c.train_interval {
                continue;
            }
            self.since = 0;
            if self.memory.len() < c.train_batch_size || monitor.steps() < c.warmup_steps {
                continue;
            }
            for _ in 0..c.train_steps {
                let batch =
                    self.memory
                        .sample(c.train_batch_size, &mut self.rng, &learner.device());
                let rows = batch.rows.clone();
                let output = learner.train(batch);
                if c.priority.is_some() {
                    let Some(errors) = L::errors(&output) else {
                        return Err(Error::Config("priorities, and a learner that does not tell its errors".into()));
                    };
                    self.memory.set_errors(&rows, &errors.to_vec_f64());
                }
                monitor.train_step(output, c.train_batch_size)?;
            }
            envs.update_policy(learner.state());
        }
        Ok(())
    }

    fn save(&self) -> Result<PolicyState> {
        if !self.config.save_memory {
            return Ok(PolicyState::new());
        }
        let why = "`save_memory`, and observations or actions without `Batchable::save`";
        self.memory.save().ok_or_else(|| Error::Config(why.into()))
    }

    fn load(&mut self, state: &PolicyState) -> Result<()> {
        Ok(self.memory.load(state)?)
    }
}

struct OnPolicy<L: PolicyLearner> {
    config: OnPolicyConfig,
    make: MakeLoop<L>,
    envs: Option<Box<dyn EnvLoop<L::Policy>>>,
    /// Steps not learned from yet: a rollout may go on in the next epoch.
    rollout: Vec<StepOf<L::Policy>>,
}

impl<L: OnPolicyLearner> Strategy<L> for OnPolicy<L> {
    fn train(&mut self, learner: &mut L, until: usize, monitor: &mut Monitor<'_, L>) -> Result<()> {
        // Whole turns of the environments, so none has acted ahead when the policy changes.
        let size = self.config.num_envs * self.config.rollout_steps;
        let envs = self
            .envs
            .get_or_insert_with(|| (self.make)(learner, monitor.steps()));
        while monitor.steps() < until && !monitor.should_stop() {
            let count = (size - self.rollout.len()).min(until - monitor.steps());
            for step in envs.run_steps(count) {
                monitor.env_step(&step)?;
                self.rollout.push(step);
            }
            if self.rollout.len() < size {
                continue;
            }
            for output in learner.learn(&self.rollout) {
                let items = L::count(&output);
                monitor.train_step(output, items)?;
            }
            self.rollout.clear();
            envs.update_policy(learner.state());
        }
        Ok(())
    }
}

/// Makes the on-policy loop. It is chosen where the learner is known to be an [`OnPolicyLearner`].
type MakeOnPolicy<L> = fn(OnPolicyConfig, MakeLoop<L>) -> Box<dyn Strategy<L>>;

/// What a run leaves, apart from the trained learner.
#[derive(Clone, Debug)]
pub struct Report {
    /// Every metric in every epoch: `Split::Train` while collecting, `Split::Valid` in the
    /// evaluations.
    pub history: History,
    /// Why it ended, if it was before the last step.
    pub stopped: Option<String>,
    /// Environment steps of the whole run.
    pub steps: usize,
    /// Optimizer steps of this process.
    pub updates: usize,
    /// How long it took.
    pub seconds: f64,
}

const STEPS: &str = "rl.steps";
const HISTORY: &str = "rl.history";
/// Before the names of what [`Strategy::save`] gives.
const STRATEGY: &str = "strategy.";

type Acting<L> = Box<dyn EnvLoop<<L as PolicyLearner>::Policy>>;

/// A reinforcement learning run. It goes in epochs of a fixed number of environment steps; after
/// each one the policy is evaluated without exploring, a checkpoint is saved if asked for, and the
/// stopping rules are asked.
///
/// A checkpoint holds what the learner saves, the steps and the history, and the memory of transitions with
/// [`OffPolicyConfig::save_memory`]. The environments are not in it: a resumed run starts other episodes, so it does not
/// repeat the run that was not stopped.
pub struct RlTraining<'a, L: PolicyLearner, E: Environment, EI> {
    directory: PathBuf,
    learner: &'a mut L,
    env_init: EI,
    off_policy: OffPolicyConfig,
    on_policy: Option<(OnPolicyConfig, MakeOnPolicy<L>)>,
    custom: Option<Box<dyn Strategy<L>>>,
    steps: usize,
    epoch_steps: usize,
    eval_episodes: usize,
    seed: u64,
    inference: Option<Device>,
    label: Option<String>,
    start: Start,
    train_metrics: Metrics<L>,
    valid_metrics: Metrics<L>,
    keep: Option<Box<dyn Keep>>,
    stop: Vec<Box<dyn StopRule>>,
    observers: Observers,
    interrupter: Interrupter,
    quiet: bool,
    /// Checkpoints after the one the run starts from, of a run that will not go on.
    abandoned: Vec<PathBuf>,
    environment: std::marker::PhantomData<fn() -> E>,
}

impl<'a, L, E, EI> RlTraining<'a, L, E, EI>
where
    L: PolicyLearner + 'static,
    E: Environment,
    EI: EnvironmentInit<E>,
    <L::Policy as Policy>::Observation: From<E::State>,
    E::Action: From<<L::Policy as Policy>::Action>,
{
    /// `directory` gets the logs and the checkpoints.
    pub fn new(directory: impl AsRef<Path>, env_init: EI, learner: &'a mut L) -> Self {
        RlTraining {
            directory: directory.as_ref().into(),
            learner,
            env_init,
            off_policy: OffPolicyConfig::default(),
            on_policy: None,
            custom: None,
            steps: 10_000,
            epoch_steps: 1_000,
            eval_episodes: 1,
            seed: 0,
            inference: None,
            label: None,
            start: Start::New,
            train_metrics: Metrics::default(),
            valid_metrics: Metrics::default(),
            keep: None,
            stop: Vec::new(),
            observers: Observers::default(),
            interrupter: Interrupter::new(),
            quiet: false,
            abandoned: Vec::new(),
            environment: std::marker::PhantomData,
        }
    }

    /// Environment steps of the whole run.
    pub fn steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    /// Environment steps between evaluations, and length of an epoch in logs and checkpoints.
    pub fn epoch_steps(mut self, steps: usize) -> Self {
        assert!(steps > 0, "an epoch of no steps");
        self.epoch_steps = steps;
        self
    }

    /// Episodes of each evaluation; 0 for none.
    pub fn eval_episodes(mut self, episodes: usize) -> Self {
        self.eval_episodes = episodes;
        self
    }

    /// Of the environments and of the batches drawn from memory. That of the exploration belongs
    /// to the learner.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// How many steps to take between trainings, and with how many transitions. Panics if either is
    /// 0.
    pub fn off_policy(mut self, config: OffPolicyConfig) -> Self {
        assert!(config.train_interval > 0, "training every 0 steps");
        assert!(config.train_batch_size > 0, "batches of no transitions");
        self.off_policy = config;
        self.on_policy = None;
        self
    }

    /// Learns from each rollout once it is complete, and then forgets it, in place of the
    /// off-policy loop. Steps after the last whole rollout of the run are not learned from. Panics
    /// if a setting is 0.
    pub fn on_policy(mut self, config: OnPolicyConfig) -> Self
    where
        L: OnPolicyLearner,
    {
        assert!(config.num_envs > 0, "a loop with no environment");
        assert!(config.rollout_steps > 0, "rollouts of no steps");
        let make: MakeOnPolicy<L> = |config, make| {
            Box::new(OnPolicy {
                config,
                make,
                envs: None,
                rollout: Vec::new(),
            })
        };
        self.on_policy = Some((config, make));
        self
    }

    /// Replaces the loop, whichever was chosen.
    pub fn strategy(mut self, strategy: impl Strategy<L> + 'static) -> Self {
        self.custom = Some(Box::new(strategy));
        self
    }

    /// Where the policy acts, if not where the learner trains: small networks act faster on the
    /// CPU.
    pub fn inference_device(mut self, device: &Device) -> Self {
        self.inference = Some(device.clone());
        self
    }

    /// A name for the run in the screen and the log.
    pub fn label(mut self, label: &str) -> Self {
        self.label = Some(label.into());
        self
    }

    /// [`Start::Epoch`] and [`Start::Last`] continue from a checkpoint.
    pub fn start(mut self, start: Start) -> Self {
        self.start = start;
        self
    }

    /// Follows a metric of each optimizer step, such as the loss.
    pub fn metric_train<Me: Metric>(mut self, metric: Me) -> Self
    where
        L::Output: Adaptor<Me::Input> + 'static,
    {
        self.train_metrics.train.add(metric);
        self
    }

    /// Follows a metric of each environment step, such as the exploration rate.
    pub fn metric_agent<Me: Metric>(mut self, metric: Me) -> Self
    where
        <L::Policy as Policy>::Context: Adaptor<Me::Input>,
    {
        self.train_metrics.agent.add(metric.clone());
        self.valid_metrics.agent.add(metric);
        self
    }

    /// Follows a metric of each finished episode, while collecting and in the evaluations.
    pub fn metric_episode<Me: Metric>(mut self, metric: Me) -> Self
    where
        EpisodeSummary: Adaptor<Me::Input>,
    {
        self.train_metrics.episode.add(metric.clone());
        self.valid_metrics.episode.add(metric);
        self
    }

    /// Saves a checkpoint after each epoch that `keep` wants, and deletes those it no longer wants.
    pub fn checkpoints(mut self, keep: impl Keep + 'static) -> Self {
        self.keep = Some(Box::new(keep));
        self
    }

    /// Adds a rule to stop early; the first that says so wins.
    pub fn stop_when(mut self, rule: impl StopRule + 'static) -> Self {
        self.stop.push(Box::new(rule));
        self
    }

    /// Adds something that follows the run.
    pub fn observer(mut self, observer: impl Observer + 'static) -> Self {
        self.observers.0.push(Box::new(observer));
        self
    }

    /// Shows nothing on the screen.
    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// The handle to stop the run from elsewhere.
    pub fn interrupter(&self) -> Interrupter {
        self.interrupter.clone()
    }

    /// Uses a handle that already exists, to stop several runs at once.
    pub fn with_interrupter(mut self, interrupter: Interrupter) -> Self {
        self.interrupter = interrupter;
        self
    }

    fn infos(&self) -> Vec<Info> {
        let mut infos: Vec<Info> = Vec::new();
        for m in [&self.train_metrics, &self.valid_metrics] {
            let all = m.train.infos().into_iter();
            for info in all.chain(m.agent.infos()).chain(m.episode.infos()) {
                if infos.iter().all(|i| i.name != info.name) {
                    infos.push(info);
                }
            }
        }
        infos
    }

    /// Finds mistakes in the settings before hours of training.
    fn check(&self) -> Result<()> {
        let names = |m: &Metrics<L>| -> Result<Vec<String>> {
            m.train.check()?;
            m.agent.check()?;
            m.episode.check()?;
            let all = m.train.infos().into_iter();
            let all = all.chain(m.agent.infos()).chain(m.episode.infos());
            let names: Vec<String> = all.map(|i| i.name).collect();
            for (i, name) in names.iter().enumerate() {
                if names[..i].contains(name) {
                    return Err(Error::Config(format!("two metrics are called {name:?}")));
                }
            }
            Ok(names)
        };
        let (train, valid) = (names(&self.train_metrics)?, names(&self.valid_metrics)?);
        let rules = self.stop.iter().flat_map(|r| r.needs());
        let keep = self.keep.iter().flat_map(|k| k.needs());
        for (metric, split) in rules.chain(keep) {
            let found = match split {
                Split::Train => train.contains(&metric),
                Split::Valid => self.eval_episodes > 0 && valid.contains(&metric),
                Split::Test(_) => false,
            };
            if !found {
                let why = format!("a rule reads the metric {metric:?} of {split}, which has none");
                return Err(Error::Config(why));
            }
        }
        Ok(())
    }

    /// Prepares the folder and loads the checkpoint to start from, if any: its steps and history.
    /// And what the strategy had left there.
    fn begin(&mut self) -> Result<(usize, History, Vec<usize>, PolicyState)> {
        let directory = &self.directory;
        let mut epochs = saved_epochs(directory)?;
        let logs = ["epochs.tsv", "batches.tsv", "run.log"].map(|f| directory.join(f));
        let from = match self.start {
            Start::New => {
                if !epochs.is_empty() || logs[0].exists() {
                    return Err(Error::Config(format!(
                        "{} already has a run: continue it with Start::Last, delete it with \
                         Start::Overwrite or choose another folder",
                        directory.display()
                    )));
                }
                None
            }
            Start::Overwrite => {
                for e in epochs.drain(..) {
                    std::fs::remove_file(checkpoint_path(directory, e))?;
                }
                for log in logs.iter().filter(|p| p.exists()) {
                    std::fs::remove_file(log)?;
                }
                None
            }
            Start::Last => epochs.last().copied(),
            Start::Epoch(e) => {
                if !epochs.contains(&e) {
                    return Err(Error::Checkpoint(format!(
                        "there is none of epoch {e} in {}, only of {epochs:?}",
                        directory.display()
                    )));
                }
                Some(e)
            }
        };
        let Some(epoch) = from else {
            return Ok((0, History::new(), Vec::new(), PolicyState::new()));
        };
        let path = checkpoint_path(directory, epoch);
        let meta = io::read_metadata(&path)?;
        let field = |name: &str| {
            let missing =
                || Error::Checkpoint(format!("{}: not of a reinforcement run", path.display()));
            meta.get(name).ok_or_else(missing)
        };
        let steps = field(STEPS)?
            .parse()
            .map_err(|_| Error::Checkpoint(format!("{}: wrong steps", path.display())))?;
        let history = field(HISTORY)?.parse()?;
        // A memory may not fit where the learner is.
        let (mut learner, mut strategy) = (PolicyState::new(), PolicyState::new());
        let (file, device) = (io::SafeFile::open(&path)?, self.learner.device());
        for name in file.names() {
            match name.strip_prefix(STRATEGY) {
                Some(own) => strategy.insert(own.into(), file.tensor(name, &Device::cpu())?),
                None => learner.insert(name.into(), file.tensor(name, &device)?),
            };
        }
        self.learner.load(&learner)?;
        let later = epochs.iter().filter(|&&e| e > epoch);
        self.abandoned = later.map(|&e| checkpoint_path(directory, e)).collect();
        epochs.retain(|&e| e <= epoch);
        Ok((steps, history, epochs, strategy))
    }

    /// The environments with a policy that explores. With `autobatch`, each on its thread.
    fn make_loop(&self, num_envs: usize, autobatch: Option<usize>) -> MakeLoop<L> {
        let (env_init, seed) = (self.env_init.clone(), self.seed);
        let inference = self.inference.clone();
        Box::new(move |learner: &L, steps: usize| {
            let mut policy = learner.policy();
            if let Some(d) = &inference {
                policy.to_device(d);
            }
            policy.resume(steps);
            // A resumed run sees other episodes, not the first ones again.
            let seed = mix(seed, steps as u64);
            let envs: Acting<L> = match autobatch {
                Some(size) => {
                    let agent = AsyncPolicy::new(size, policy);
                    Box::new(AsyncEnvLoop::new(num_envs, &env_init, agent, seed, false))
                }
                None => Box::new(LockstepLoop::new(num_envs, &env_init, policy, seed, false)),
            };
            envs
        })
    }

    /// The loop chosen, with its environments.
    fn default_strategy(&self) -> Box<dyn Strategy<L>> {
        if let Some((config, make)) = &self.on_policy {
            return make(config.clone(), self.make_loop(config.num_envs, None));
        }
        let c = self.off_policy.clone();
        Box::new(OffPolicy {
            memory: match c.priority {
                Some(priority) => TransitionBuffer::prioritized(c.replay_buffer_size, priority),
                None => TransitionBuffer::new(c.replay_buffer_size),
            },
            rng: Rng::new(mix(self.seed, u64::MAX)),
            make: self.make_loop(c.num_envs, c.asynchronous.then_some(c.autobatch_size)),
            config: c,
            envs: None,
            since: 0,
        })
    }

    /// Trains. After an error, the checkpoints written so far are whole.
    pub fn run(mut self) -> Result<Report> {
        self.check()?;
        let began = Instant::now();
        let (mut steps, mut history, mut saved, left) = self.begin()?;
        if !self.quiet {
            self.observers.0.push(display(&self.interrupter));
        }
        self.observers
            .0
            .push(Box::new(FileLogger::new(&self.directory)));
        let mut saver = Saver::new(&self.directory, self.interrupter.clone())?;
        let mut strategy: Box<dyn Strategy<L>> = match self.custom.take() {
            Some(custom) => custom,
            None => self.default_strategy(),
        };
        if !left.is_empty() {
            strategy.load(&left)?;
        }

        let infos = self.infos();
        infos.iter().for_each(|m| history.declare(m.clone()));
        let epoch_steps = self.epoch_steps;
        let epochs = self.steps.div_ceil(epoch_steps);
        let device = self.learner.device();
        let parameters = self.learner.state().values().map(|t| t.len()).sum();
        let at = Position::new(Split::Train, steps / epoch_steps + 1, epochs, epoch_steps);
        self.observers.emit(&Event::Start {
            label: self.label.as_deref(),
            at: &at,
            metrics: &infos,
            devices: std::slice::from_ref(&device),
            parameters,
            history: &history,
        })?;

        let mut updates = 0;
        // A run resumed after it stopped by a rule has nothing left to do.
        let mut stopped = match steps > 0 && steps % epoch_steps == 0 {
            true => self.stop.iter().find_map(|r| r.stop(&history)),
            false => None,
        };
        while stopped.is_none() && steps < self.steps {
            let epoch = steps / epoch_steps + 1;
            let until = (epoch * epoch_steps).min(self.steps);
            let clock = Instant::now();
            let at = Position::new(Split::Train, epoch, epochs, until - steps);
            self.observers.emit(&Event::SplitStart(&at))?;
            let mut monitor = Monitor {
                metrics: &mut self.train_metrics,
                observers: &mut self.observers,
                interrupter: &self.interrupter,
                at,
                began: clock,
                steps,
                updates: &mut updates,
            };
            strategy.train(self.learner, until, &mut monitor)?;
            steps = monitor.steps;
            let at = monitor.at.clone();
            close(
                &mut self.train_metrics,
                &mut self.observers,
                &at,
                &mut history,
                clock,
            )?;
            if self.interrupter.should_stop() {
                stopped = self.interrupter.reason();
            } else if steps < until {
                return Err(Error::Config(format!(
                    "the strategy stopped at step {steps}, before {until}"
                )));
            }

            if stopped.is_none() && self.eval_episodes > 0 {
                let clock = Instant::now();
                let at = Position::new(Split::Valid, epoch, epochs, self.eval_episodes);
                self.observers.emit(&Event::SplitStart(&at))?;
                let mut policy = self.learner.policy();
                if let Some(d) = &self.inference {
                    policy.to_device(d);
                }
                // Made anew, so that every evaluation starts from the same states and they compare.
                let mut judge = LockstepLoop::new(
                    self.eval_episodes.min(16),
                    &self.env_init,
                    policy,
                    mix(self.seed, u64::MAX - 1),
                    true,
                );
                let mut at = at;
                let ctx = |at: &Position| Context {
                    split: Split::Valid,
                    epoch,
                    iteration: at.iteration,
                    step: updates,
                    items: 1,
                    lr: None,
                    seconds: clock.elapsed().as_secs_f64(),
                };
                for trajectory in judge.run_episodes(self.eval_episodes) {
                    at.iteration += 1;
                    at.items += 1;
                    for step in &trajectory.timesteps {
                        self.valid_metrics
                            .agent
                            .measure(at.clone(), &[(step.context.clone(), ctx(&at))]);
                        self.valid_metrics.agent.poll(&mut self.observers)?;
                    }
                    if let Some(episode) = trajectory.summary() {
                        self.valid_metrics
                            .episode
                            .measure(at.clone(), &[(episode, ctx(&at))]);
                    }
                }
                close(
                    &mut self.valid_metrics,
                    &mut self.observers,
                    &at,
                    &mut history,
                    clock,
                )?;
            }

            // Asked again: the request may have come during the evaluation.
            if stopped.is_none() && steps < self.steps {
                stopped = self.interrupter.reason();
            }

            // An interrupted epoch is saved too, as the one it is in: the run continues from it.
            if let Some(keep) = &self.keep {
                let wanted = stopped.is_some() || keep.keep(epoch, epoch, &history);
                // One left by an interruption in this same epoch.
                let stale = !wanted && saved.contains(&epoch);
                let (kept, dropped): (Vec<usize>, Vec<usize>) = saved
                    .iter()
                    .filter(|&&e| e != epoch)
                    .partition(|&&e| keep.keep(e, epoch, &history));
                saved = kept;
                let path = checkpoint_path(&self.directory, epoch);
                let mut old: Vec<PathBuf> = dropped
                    .into_iter()
                    .chain(stale.then_some(epoch))
                    .map(|e| checkpoint_path(&self.directory, e))
                    .collect();
                old.append(&mut self.abandoned);
                // The new one is written first: what it replaces must not be deleted after.
                old.retain(|p| !wanted || *p != path);
                let left = if wanted { strategy.save()? } else { PolicyState::new() };
                let new = wanted.then(|| {
                    saved.push(epoch);
                    let meta = [
                        (STEPS.to_string(), steps.to_string()),
                        (HISTORY.to_string(), history.to_tsv()),
                    ];
                    let mut all = self.learner.save();
                    all.extend(prefixed(STRATEGY, left));
                    (path, (all, meta.into_iter().collect()))
                });
                if let Some((path, _)) = &new {
                    self.observers.emit(&Event::Checkpoint(path))?;
                }
                saver.save(new, old)?;
            }
            if stopped.is_none() {
                stopped = self.stop.iter().find_map(|r| r.stop(&history));
            }
        }
        saver.wait()?;
        let seconds = began.elapsed().as_secs_f64();
        self.observers.emit(&Event::End {
            history: &history,
            seconds,
            stopped: stopped.as_deref(),
        })?;
        Ok(Report {
            history,
            stopped,
            steps,
            updates,
            seconds,
        })
    }
}

/// Ends a split: reads what is left and records the values of every metric.
fn close<L: PolicyLearner>(
    metrics: &mut Metrics<L>,
    observers: &mut Observers,
    at: &Position,
    history: &mut History,
    clock: Instant,
) -> Result<()> {
    metrics.train.flush(observers)?;
    metrics.agent.flush(observers)?;
    metrics.episode.flush(observers)?;
    let mut rows = metrics.train.finish(at.epoch, &at.split);
    rows.extend(metrics.agent.finish(at.epoch, &at.split));
    rows.extend(metrics.episode.finish(at.epoch, &at.split));
    observers.emit(&Event::SplitEnd {
        at,
        values: &rows,
        seconds: clock.elapsed().as_secs_f64(),
    })?;
    rows.into_iter().for_each(|r| history.push(r));
    Ok(())
}
