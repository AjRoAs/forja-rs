//! The whole run.

use crate::checkpoint::{Saver, Snapshot, partial_path, remove};
use crate::evaluator::{agree, evaluate};
use crate::metric::MetricSet;
use crate::observer::{Observers, Plain};
use crate::{
    Adaptor, Context, Error, Event, FileLogger, History, Info, Interrupter, Keep, Learner,
    LossInput, Metric, Observer, Position, Result, Split, Step, StopRule, checkpoint_path,
    saved_epochs,
};
use forja::nn::{Module, ModuleExt};
use forja::optim::Optimizer;
use forja::process::Group;
use forja::{Device, io};
use forja_data::{DataLoader, LoaderState, Shards};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// A loader whose batches are already cut for the devices.
pub(crate) trait Source<B> {
    /// What is left of the epoch: each batch, and the items of the epoch up to it.
    fn epoch(&self) -> Box<dyn Iterator<Item = Result<(Shards<B>, usize)>> + '_>;
    /// Items in the epoch.
    fn total(&self) -> usize;
    fn state(&self) -> LoaderState;
    fn set_state(&self, state: &LoaderState) -> Result<()>;
}

impl<I: Send + 'static, B: Send + 'static> Source<B> for DataLoader<I, Shards<B>> {
    fn epoch(&self) -> Box<dyn Iterator<Item = Result<(Shards<B>, usize)>> + '_> {
        let mut batches = self.iter();
        Box::new(std::iter::from_fn(move || {
            let batch = batches.next()?;
            let items = batches.progress().items;
            Some(batch.map(|b| (b, items)).map_err(Error::from))
        }))
    }
    fn total(&self) -> usize {
        self.epoch_items()
    }
    fn state(&self) -> LoaderState {
        DataLoader::state(self)
    }
    fn set_state(&self, state: &LoaderState) -> Result<()> {
        Ok(DataLoader::set_state(self, state)?)
    }
}

/// Cuts a loader for the devices of a learner, which are not known until the run, with the shares
/// of the processes before this one and those of all.
type Cut<B> = Box<dyn Fn(&[(Device, usize)], (usize, usize)) -> Box<dyn Source<B>>>;

fn cut<I: Send + 'static, B: Send + 'static>(loader: DataLoader<I, B>) -> Cut<B> {
    Box::new(move |parts, (before, total)| Box::new(loader.shard_among(parts, before, total)))
}

/// What shows a run by default: the panel, if it was compiled and there is a terminal, or lines.
pub fn display(_interrupter: &Interrupter) -> Box<dyn Observer> {
    #[cfg(feature = "tui")]
    if std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        return Box::new(crate::Tui::new(_interrupter.clone()));
    }
    Box::new(Plain::new())
}

/// Where a run begins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Start {
    /// At epoch 1. An error if the folder already has a run.
    #[default]
    New,
    /// At epoch 1, deleting the checkpoints and logs of the run in the folder.
    Overwrite,
    /// Where the last checkpoint left it, or at epoch 1 if there is none.
    Last,
    /// After the checkpoint of an epoch. Later ones are deleted when the first new one is written.
    Epoch(usize),
}

/// What a run leaves, apart from the trained model.
#[derive(Clone, Debug)]
pub struct Report {
    /// The value of every metric in every epoch, those before resuming included. Print it for a
    /// summary.
    pub history: History,
    /// Why it ended, if it was before the last epoch.
    pub stopped: Option<String>,
    /// How long it took.
    pub seconds: f64,
}

/// A supervised training: for each epoch, a pass over the training data, another over the
/// validation data, the checkpoint and the decision to go on. See the [crate] for an example.
///
/// Everything that decides the weights is in a checkpoint: they, the optimizer, the step, the
/// position in the data, the plateau, the generators of dropout and the history of the metrics. A
/// run that stops, by itself or through its [`Interrupter`], and is resumed on the same devices
/// ends with the same weights bit by bit. What a model keeps elsewhere is not saved.
///
/// `T` and `V` are the batches of training and validation.
pub struct Training<M, T, V>
where
    M: Step<T> + Step<V>,
{
    directory: PathBuf,
    train: Cut<T>,
    valid: Cut<V>,
    epochs: usize,
    label: Option<String>,
    start: Start,
    train_metrics: MetricSet<<M as Step<T>>::Output>,
    valid_metrics: MetricSet<<M as Step<V>>::Output>,
    keep: Option<Box<dyn Keep>>,
    save_every: Option<usize>,
    stop: Vec<Box<dyn StopRule>>,
    observers: Observers,
    interrupter: Interrupter,
    quiet: bool,
}

/// The point where a run is between two optimizer steps.
#[derive(Clone, Debug, PartialEq)]
struct Point {
    /// The split to do next: the batches left of the training one, or the whole validation.
    split: Split,
    epoch: usize,
    iteration: usize,
}

const FIRST: Point = Point {
    split: Split::Train,
    epoch: 1,
    iteration: 0,
};

const EPOCH: &str = "training.epoch";
const SPLIT: &str = "training.split";
const ITERATION: &str = "training.iteration";
const TRAIN_DATA: &str = "training.train-data";
const VALID_DATA: &str = "training.valid-data";
const HISTORY: &str = "training.history";
const METRICS: &str = "training.metrics";

impl<M, T, V> Training<M, T, V>
where
    M: Step<T> + Step<V> + Module + Sync,
    <M as Step<T>>::Output: Adaptor<LossInput> + Send + 'static,
    <M as Step<V>>::Output: Send + 'static,
    T: Send + 'static,
    V: Send + 'static,
{
    /// `directory` gets the logs and the checkpoints. The batches are built on the devices of the
    /// [`Learner`], whatever those of the loaders are.
    pub fn new<I: Send + 'static, J: Send + 'static>(
        directory: impl AsRef<Path>,
        train: DataLoader<I, T>,
        valid: DataLoader<J, V>,
    ) -> Self {
        Training {
            directory: directory.as_ref().into(),
            train: cut(train),
            valid: cut(valid),
            epochs: 1,
            label: None,
            start: Start::New,
            train_metrics: MetricSet::new(),
            valid_metrics: MetricSet::new(),
            keep: None,
            save_every: None,
            stop: Vec::new(),
            observers: Observers::default(),
            interrupter: Interrupter::new(),
            quiet: false,
        }
    }

    /// Epochs of the whole training, counting those before resuming.
    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// A name for the run in the screen and the log.
    pub fn label(mut self, label: &str) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Whether to begin again or to go on from a checkpoint.
    pub fn start(mut self, start: Start) -> Self {
        self.start = start;
        self
    }

    /// Follows a metric in training and in validation.
    pub fn metric<Me: Metric>(self, metric: Me) -> Self
    where
        <M as Step<T>>::Output: Adaptor<Me::Input>,
        <M as Step<V>>::Output: Adaptor<Me::Input>,
    {
        self.metric_train(metric.clone()).metric_valid(metric)
    }

    /// Follows a metric only in training.
    pub fn metric_train<Me: Metric>(mut self, metric: Me) -> Self
    where
        <M as Step<T>>::Output: Adaptor<Me::Input>,
    {
        self.train_metrics.add(metric);
        self
    }

    /// Follows a metric only in validation.
    pub fn metric_valid<Me: Metric>(mut self, metric: Me) -> Self
    where
        <M as Step<V>>::Output: Adaptor<Me::Input>,
    {
        self.valid_metrics.add(metric);
        self
    }

    /// Saves a checkpoint after each epoch that `keep` wants, and deletes those that it no longer
    /// wants: `(KeepLast(2), KeepBest::new("Loss", Split::Valid))`. An interrupted run also leaves
    /// one from where it stopped. Without this call, none is written.
    pub fn checkpoints(mut self, keep: impl Keep + 'static) -> Self {
        self.keep = Some(Box::new(keep));
        self
    }

    /// With [`Training::checkpoints`], also saves in the middle of an epoch, every so many
    /// optimizer steps. Each one replaces the one before.
    pub fn save_every(mut self, steps: usize) -> Self {
        assert!(steps > 0, "a checkpoint every 0 steps");
        self.save_every = Some(steps);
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

    /// Shows nothing on the screen. The logs in the folder and the observers added stay: for lines
    /// where there would be a panel, `quiet().observer(Plain::new())`.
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

    /// Trains, and leaves the model in evaluation mode. After an error, the checkpoints written so
    /// far are whole.
    pub fn run<O: Optimizer>(mut self, learner: &mut Learner<M, O>) -> Result<Report> {
        self.check(learner)?;
        let group = learner.group().cloned();
        if group.as_ref().is_some_and(|g| g.rank() > 0) {
            // Process 0 shows and writes for all.
            self.observers.0.clear();
        } else {
            if !self.quiet {
                self.observers.0.push(display(&self.interrupter));
            }
            self.observers
                .0
                .push(Box::new(FileLogger::new(&self.directory)));
        }
        if let Some(group) = &group {
            self.train_metrics.processes(group);
            self.valid_metrics.processes(group);
        }
        let (parts, among) = (learner.parts(), learner.among());
        let (train, valid) = ((self.train)(&parts, among), (self.valid)(&parts, among));
        let mut run = Run {
            saver: Saver::new(&self.directory, self.interrupter.clone())?,
            saved: Vec::new(),
            old: Vec::new(),
            history: History::new(),
            train,
            valid,
            setup: self,
            group: group.clone(),
            from: None,
        };
        let result = run.go(learner);
        if let Err(e) = &result {
            // The others would wait for this process.
            group.inspect(|g| g.abandon());
            // The panel leaves the screen when it is dropped.
            let _ = run
                .setup
                .observers
                .emit(&Event::Message(&format!("error: {e}")));
        }
        learner.parallel_mut().set_training(false);
        result
    }

    /// Finds mistakes in the settings before hours of training.
    fn check<O: Optimizer>(&self, learner: &Learner<M, O>) -> Result<()> {
        self.train_metrics.check()?;
        self.valid_metrics.check()?;
        let rules = self.stop.iter().flat_map(|r| r.needs());
        let keep = self.keep.iter().flat_map(|k| k.needs());
        for (metric, split) in rules.chain(keep).chain(learner.needs()) {
            let found = match split {
                Split::Train => self.train_metrics.has(&metric),
                Split::Valid => self.valid_metrics.has(&metric),
                Split::Test(_) => false,
            };
            if !found {
                let why = format!("a rule reads the metric {metric:?} of {split}, which has none");
                return Err(Error::Config(why));
            }
        }
        Ok(())
    }
}

/// A training under way.
struct Run<M, T, V>
where
    M: Step<T> + Step<V>,
{
    setup: Training<M, T, V>,
    train: Box<dyn Source<T>>,
    valid: Box<dyn Source<V>>,
    history: History,
    saver: Saver,
    /// Epochs with a checkpoint.
    saved: Vec<usize>,
    /// Files to delete with the next checkpoint.
    old: Vec<PathBuf>,
    group: Option<Arc<Group>>,
    /// The checkpoint that it continues.
    from: Option<PathBuf>,
}

impl<M, T, V> Run<M, T, V>
where
    M: Step<T> + Step<V> + Module + Sync,
    <M as Step<T>>::Output: Adaptor<LossInput> + Send + 'static,
    <M as Step<V>>::Output: Send + 'static,
    T: Send + 'static,
    V: Send + 'static,
{
    fn go<O: Optimizer>(&mut self, learner: &mut Learner<M, O>) -> Result<Report> {
        let began = Instant::now();
        let mut point = self.begin(learner)?;
        let infos = self.infos();
        infos.iter().for_each(|m| self.history.declare(m.clone()));
        let at = self.position(&point);
        self.setup.observers.emit(&Event::Start {
            label: self.setup.label.as_deref(),
            at: &at,
            metrics: &infos,
            devices: &learner.parallel().devices(),
            parameters: learner.model().num_params(),
            history: &self.history,
        })?;
        // A run resumed after it stopped by a rule has nothing left to do.
        let mut stopped =
            match point.epoch > 1 && point.split == Split::Train && point.iteration == 0 {
                true => self.rule()?,
                false => None,
            };
        while stopped.is_none() && point.epoch <= self.setup.epochs {
            if !self.epoch(learner, &mut point)? {
                self.save_partial(learner, &point)?;
                self.saver.wait()?;
                stopped = self.setup.interrupter.reason();
                break;
            }
            stopped = self.rule()?;
        }
        self.saver.wait()?;
        let seconds = began.elapsed().as_secs_f64();
        self.setup.observers.emit(&Event::End {
            history: &self.history,
            seconds,
            stopped: stopped.as_deref(),
        })?;
        Ok(Report {
            history: self.history.clone(),
            stopped,
            seconds,
        })
    }

    fn infos(&self) -> Vec<Info> {
        let mut infos = self.setup.train_metrics.infos();
        for m in self.setup.valid_metrics.infos() {
            if infos.iter().all(|i| i.name != m.name) {
                infos.push(m);
            }
        }
        infos
    }

    /// Why a rule stops the run here. All the processes do if one does, since a rule may look at
    /// something else than the history.
    fn rule(&self) -> Result<Option<String>> {
        let own = self.setup.stop.iter().find_map(|r| r.stop(&self.history));
        Ok(match &self.group {
            Some(g) if g.any(own.is_some())? => {
                own.or_else(|| Some("a rule of another process".into()))
            }
            _ => own,
        })
    }

    /// Whether this process writes the files.
    fn writes(&self) -> bool {
        self.group.as_ref().is_none_or(|g| g.rank() == 0)
    }

    fn position(&self, point: &Point) -> Position {
        let total = match point.split {
            Split::Train => self.train.total(),
            _ => self.valid.total(),
        };
        let mut at = Position::new(point.split.clone(), point.epoch, self.setup.epochs, total);
        at.iteration = point.iteration;
        at
    }

    /// The rest of an epoch from `point`, which moves along. `false` if it was interrupted.
    fn epoch<O: Optimizer>(
        &mut self,
        learner: &mut Learner<M, O>,
        point: &mut Point,
    ) -> Result<bool> {
        if point.split == Split::Train {
            if !self.train(learner, point)? {
                return Ok(false);
            }
            point.split = Split::Valid;
            point.iteration = 0;
        }
        let (data, at, steps) = (self.valid.state(), self.position(point), learner.steps());
        let rows = evaluate(
            learner.parallel_mut(),
            &*self.valid,
            &mut self.setup.valid_metrics,
            at,
            steps,
            &self.setup.interrupter,
            &mut self.setup.observers,
            self.group.as_deref(),
        )?;
        let Some(rows) = rows else {
            // It is repeated whole, with the same data.
            self.valid.set_state(&data)?;
            return Ok(false);
        };
        rows.into_iter().for_each(|r| self.history.push(r));
        learner.epoch_ended(point.epoch, &self.history);
        if let Some(group) = &self.group {
            // Devices of different kinds round their steps differently, and would drift apart.
            group.sync(&learner.parallel().params())?;
            learner.parallel().sync();
        }
        *point = Point {
            split: Split::Train,
            epoch: point.epoch + 1,
            iteration: 0,
        };
        self.save_epoch(learner, point)?;
        Ok(true)
    }

    /// The batches left of the training split. `false` if it was interrupted.
    fn train<O: Optimizer>(
        &mut self,
        learner: &mut Learner<M, O>,
        point: &mut Point,
    ) -> Result<bool> {
        learner.parallel_mut().set_training(true);
        let began = Instant::now();
        let mut at = self.position(point);
        self.setup.observers.emit(&Event::SplitStart(&at))?;
        // Apart, because the iterator borrows the loader while the rest of `self` changes.
        let source = std::mem::replace(&mut self.train, Box::new(Nothing));
        let mut result = Ok(true);
        for batch in source.epoch() {
            let step = batch.and_then(|(shards, items)| {
                at.iteration += 1;
                at.items = items;
                self.batch(learner, shards, &at, began)
            });
            if let Err(e) = step {
                result = Err(e);
                break;
            }
            // Only where a checkpoint can continue: with no gradients waiting, and with batches
            // left, because after the last one the loader is already in the next epoch.
            if learner.is_accumulating() || at.items >= at.total {
                continue;
            }
            point.iteration = at.iteration;
            match agree(&self.setup.interrupter, self.group.as_deref()) {
                Ok(false) => {}
                stop => {
                    result = stop.map(|_| false);
                    break;
                }
            }
            let every = self.setup.save_every;
            if every.is_some_and(|n| learner.steps().is_multiple_of(n)) {
                let saved = self.partial(learner, point, &*source);
                if let Err(e) = saved {
                    result = Err(e);
                    break;
                }
            }
        }
        self.train = source;
        let whole = result?;
        self.setup.train_metrics.flush(&mut self.setup.observers)?;
        if !whole {
            return Ok(false);
        }
        learner.finish_update()?;
        let rows = self.setup.train_metrics.finish(at.epoch, &at.split);
        self.setup.observers.emit(&Event::SplitEnd {
            at: &at,
            values: &rows,
            seconds: began.elapsed().as_secs_f64(),
        })?;
        rows.into_iter().for_each(|r| self.history.push(r));
        Ok(true)
    }

    fn batch<O: Optimizer>(
        &mut self,
        learner: &mut Learner<M, O>,
        shards: Shards<T>,
        at: &Position,
        began: Instant,
    ) -> Result<()> {
        let pieces = learner.backward(shards)?;
        let metrics = &mut self.setup.train_metrics;
        // The outputs hold the graph of the batch: they go before the optimizer needs memory.
        let lr = learner.set_rate();
        let step = learner.steps() + 1;
        let pieces = pieces.into_iter().map(|(output, items)| {
            let ctx = Context {
                split: Split::Train,
                epoch: at.epoch,
                iteration: at.iteration,
                step,
                items,
                lr: Some(lr),
                seconds: began.elapsed().as_secs_f64(),
            };
            (output, ctx)
        });
        metrics.measure(at.clone(), &pieces.collect::<Vec<_>>());
        learner.update()?;
        metrics.poll(&mut self.setup.observers)
    }

    // ---- checkpoints ----

    fn snapshot<O: Optimizer>(
        &self,
        learner: &Learner<M, O>,
        point: &Point,
        train: &dyn Source<T>,
    ) -> Result<Snapshot> {
        let (tensors, mut meta) = learner.snapshot()?;
        let own = [
            (EPOCH, point.epoch.to_string()),
            (SPLIT, point.split.to_string()),
            (ITERATION, point.iteration.to_string()),
            (TRAIN_DATA, train.state().to_string()),
            (VALID_DATA, self.valid.state().to_string()),
            (HISTORY, self.history.to_tsv()),
            (METRICS, self.setup.train_metrics.state()),
        ];
        meta.extend(own.map(|(k, v)| (k.to_string(), v)));
        Ok((tensors, meta))
    }

    /// Saves in the middle of an epoch.
    fn partial<O: Optimizer>(
        &mut self,
        learner: &Learner<M, O>,
        point: &Point,
        train: &dyn Source<T>,
    ) -> Result<()> {
        if self.setup.keep.is_none() {
            return Ok(());
        }
        // The state of the metrics is that of the batches already read.
        self.setup.train_metrics.flush(&mut self.setup.observers)?;
        let path = partial_path(&self.setup.directory);
        self.setup.observers.emit(&Event::Checkpoint(&path))?;
        let snapshot = self.snapshot(learner, point, train)?;
        if !self.writes() {
            return Ok(());
        }
        let mut old = std::mem::take(&mut self.old);
        old.retain(|p| *p != path);
        self.saver.save(Some((path, snapshot)), old)
    }

    fn save_partial<O: Optimizer>(&mut self, learner: &Learner<M, O>, point: &Point) -> Result<()> {
        let source = std::mem::replace(&mut self.train, Box::new(Nothing));
        let result = self.partial(learner, point, &*source);
        self.train = source;
        result
    }

    /// Saves after an epoch, if the rule wants it, and deletes what it no longer wants. `point` is
    /// already the start of the next epoch.
    fn save_epoch<O: Optimizer>(&mut self, learner: &Learner<M, O>, point: &Point) -> Result<()> {
        let Some(keep) = &self.setup.keep else {
            return Ok(());
        };
        let (last, directory) = (point.epoch - 1, &self.setup.directory);
        let mut wanted = keep.keep(last, last, &self.history);
        if let Some(group) = &self.group {
            // The snapshot takes all of them.
            wanted = group.any(wanted)?;
        }
        let (kept, dropped): (Vec<usize>, Vec<usize>) =
            (self.saved.iter()).partition(|&&e| keep.keep(e, last, &self.history));
        let mut old = Vec::new();
        let mut new = None;
        self.saved = kept;
        if wanted {
            let path = checkpoint_path(directory, last);
            self.setup.observers.emit(&Event::Checkpoint(&path))?;
            self.saved.push(last);
            old.append(&mut self.old);
            old.retain(|p| *p != path);
            old.push(partial_path(directory));
            new = Some((path, self.snapshot(learner, point, &*self.train)?));
        }
        if !self.writes() {
            return Ok(());
        }
        old.extend(dropped.into_iter().map(|e| checkpoint_path(directory, e)));
        self.saver.save(new, old)
    }

    /// Prepares the folder and goes to where the run starts.
    fn begin<O: Optimizer>(&mut self, learner: &mut Learner<M, O>) -> Result<Point> {
        let Some(group) = self.group.clone() else {
            return self.begin_here(learner);
        };
        // Process 0 decides, and names the checkpoint that it has loaded.
        if group.rank() == 0 {
            let point = self.begin_here(learner)?;
            let from = self.from.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy());
            group.gather_bytes(from.as_deref().unwrap_or("").as_bytes())?;
            return Ok(point);
        }
        let all = group.gather_bytes(&[])?;
        match all[0].is_empty() {
            true => Ok(FIRST),
            false => {
                let name = String::from_utf8_lossy(&all[0]).into_owned();
                self.load(learner, &partial_path(&self.setup.directory).with_file_name(name))
            }
        }
    }

    fn begin_here<O: Optimizer>(&mut self, learner: &mut Learner<M, O>) -> Result<Point> {
        let directory = self.setup.directory.clone();
        let mut epochs = saved_epochs(&directory)?;
        let partial = partial_path(&directory);
        let logs = ["epochs.tsv", "batches.tsv", "run.log"].map(|f| directory.join(f));
        let from = match self.setup.start {
            Start::New => {
                if !epochs.is_empty() || partial.exists() || logs[0].exists() {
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
                    remove(&checkpoint_path(&directory, e))?;
                }
                remove(&partial)?;
                logs.iter().try_for_each(|p| remove(p))?;
                None
            }
            Start::Last => {
                let last = epochs.last().map(|&e| checkpoint_path(&directory, e));
                match (partial.exists(), last) {
                    // A crash between writing one and deleting the other leaves both.
                    (true, Some(last)) => {
                        let ahead = read_point(&partial)?.epoch > epochs[epochs.len() - 1];
                        Some(if ahead { partial.clone() } else { last })
                    }
                    (true, None) => Some(partial.clone()),
                    (false, last) => last,
                }
            }
            Start::Epoch(e) => {
                let path = checkpoint_path(&directory, e);
                if !path.exists() {
                    return Err(Error::Checkpoint(format!(
                        "there is none of epoch {e} in {}, only of {epochs:?}",
                        directory.display()
                    )));
                }
                Some(path)
            }
        };
        let Some(path) = from else {
            return Ok(FIRST);
        };
        let point = self.load(learner, &path)?;
        self.from = Some(path);
        // What comes after this point is of a run that will not go on.
        let (kept, abandoned) = epochs.into_iter().partition(|&e| e < point.epoch);
        self.saved = kept;
        self.old = Vec::<usize>::into_iter(abandoned)
            .map(|e| checkpoint_path(&directory, e))
            .collect();
        if self.setup.start != Start::Last {
            self.old.push(partial);
        }
        Ok(point)
    }

    fn load<O: Optimizer>(&mut self, learner: &mut Learner<M, O>, path: &Path) -> Result<Point> {
        let meta = io::read_metadata(path)?;
        let point = read_point(path)?;
        let field = |name: &str| {
            let missing = || Error::Checkpoint(format!("{}: no {name}", path.display()));
            meta.get(name).ok_or_else(missing)
        };
        let history: History = field(HISTORY)?.parse()?;
        let metrics = field(METRICS)?.clone();
        let (train, valid) = (field(TRAIN_DATA)?.parse()?, field(VALID_DATA)?.parse()?);
        self.train.set_state(&train)?;
        self.valid.set_state(&valid)?;
        self.setup.train_metrics.load_state(&metrics)?;
        learner.load(path)?;
        self.history = history;
        Ok(point)
    }
}

fn read_point(path: &Path) -> Result<Point> {
    let meta = io::read_metadata(path)?;
    let bad = || Error::Checkpoint(format!("{}: not of a training", path.display()));
    let number = |name: &str| meta.get(name).and_then(|v| v.parse().ok()).ok_or_else(bad);
    Ok(Point {
        split: meta.get(SPLIT).ok_or_else(bad)?.parse()?,
        epoch: number(EPOCH)?,
        iteration: number(ITERATION)?,
    })
}

/// Stands for the training data while they are being read.
struct Nothing;

impl<B: 'static> Source<B> for Nothing {
    fn epoch(&self) -> Box<dyn Iterator<Item = Result<(Shards<B>, usize)>> + '_> {
        Box::new(std::iter::empty())
    }
    fn total(&self) -> usize {
        0
    }
    fn state(&self) -> LoaderState {
        unreachable!("no one asks while the data are being read")
    }
    fn set_state(&self, _: &LoaderState) -> Result<()> {
        unreachable!("no one asks while the data are being read")
    }
}
