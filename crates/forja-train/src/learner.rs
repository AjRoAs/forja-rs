//! One step of training: everything between a batch and the new weights.

use crate::{Adaptor, Error, History, LossInput, Result, Snapshot, Split};
use forja::nn::{Module, ModuleExt, Param};
use forja::optim::{Optimizer, ParameterWiseOptimizer, Plateau, Schedule, clip_grad_norm_unread};
use forja::parallel::DataParallel;
use forja::process::Group;
use forja::{Device, Grads, Tensor, io};
use forja_data::Shards;
use std::any::Any;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// What a model does with a batch. To train, `Output` must give the loss through
/// `Adaptor<LossInput>`, as [`ClassificationOutput`](crate::ClassificationOutput) and the other
/// ready-made ones do; the metrics take from it what they need. The training runs the backward
/// pass, and turns dropout on and gradients off where due.
///
/// A model whose validation is not like its training implements it for two types of batch.
pub trait Step<B>: Module {
    /// What the metrics and, to train, the backward pass read.
    type Output;
    /// The output for a batch, with its loss.
    fn step(&self, batch: B) -> Self::Output;
}

/// A device whose step panicked.
#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    /// `None` if it was not in the work of one device, but in the optimizer.
    pub device: Option<String>,
    /// The message of the panic.
    pub message: String,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.device {
            Some(device) => write!(f, "the step failed on {device}: {}", self.message),
            None => write!(f, "the optimizer failed: {}", self.message),
        }
    }
}

fn message(panic: Box<dyn Any + Send>) -> String {
    let text = panic.downcast_ref::<&str>().map(|s| s.to_string());
    text.or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic without a message".into())
}

/// The results of [`DataParallel::run`], or every failure.
pub(crate) fn all_devices<M: Module + Sync, T>(
    model: &DataParallel<M>,
    results: Vec<std::thread::Result<T>>,
) -> Result<Vec<T>> {
    let (mut out, mut failures) = (Vec::with_capacity(results.len()), Vec::new());
    for (result, device) in results.into_iter().zip(model.devices()) {
        match result {
            Ok(v) => out.push(v),
            Err(panic) => failures.push(Failure {
                device: Some(device.name()),
                message: message(panic),
            }),
        }
    }
    match failures.is_empty() {
        true => Ok(out),
        false => Err(Error::Step(failures)),
    }
}

/// A batch for each device, to be taken by its thread.
pub(crate) type Slots<B> = Vec<Mutex<Option<(B, usize)>>>;

pub(crate) fn slots<B>(shards: Shards<B>) -> Slots<B> {
    shards.into_iter().map(Mutex::new).collect()
}

type Edit = Box<dyn FnMut(&[(String, Param)], &mut Grads)>;
type Rates<O> = Box<dyn FnMut(usize, &mut O)>;

/// A model with its optimizer and the rate it follows. [`Training`](crate::Training) drives it, and
/// a loop by hand can too:
///
/// ```no_run
/// # use forja_train::{Learner, Step, ClassificationOutput};
/// # use forja::optim::AdamW;
/// # fn f<M: Step<u32, Output = ClassificationOutput> + Sync>(
/// #     learner: &mut Learner<M, AdamW>, batches: Vec<u32>) -> forja_train::Result<()> {
/// for batch in batches {
///     let output = learner.step(batch)?;
/// }
/// # Ok(())
/// # }
/// ```
///
/// After an error of a step, weights and optimizer may be half updated: load a checkpoint.
pub struct Learner<M, O> {
    model: DataParallel<M>,
    params: Vec<(String, Param)>,
    optimizer: O,
    /// Of the work of each device in a batch.
    shares: Vec<usize>,
    /// The rate of each group of the optimizer when the learner was made.
    base_rates: Vec<f32>,
    schedule: Schedule,
    plateau: Option<(Plateau, String, Split)>,
    rates: Option<Rates<O>>,
    edits: Vec<Edit>,
    accumulate: usize,
    steps: usize,
    /// The mean gradient of the batches since the last update, over how many samples, and batches.
    pending: Option<(Grads, usize, usize)>,
    /// Whether they are already those of all the processes.
    reduced: bool,
    processes: Option<Processes>,
}

/// The other processes that train the same model.
pub(crate) struct Processes {
    pub group: Arc<Group>,
    /// The copies of the model in the processes before this one, and the shares that they take.
    copies: usize,
    before: usize,
    /// The copies in all of them.
    total_copies: usize,
    /// The shares of all.
    total: usize,
    /// The process that steps each parameter, after [`Learner::shard_optimizer`].
    owners: Option<Vec<usize>>,
}

/// The parameter that an entry of an optimizer's state is about: that of the longest name that fits,
/// since one may be called `a` and another `a.b`.
fn param_of(params: &[(String, Param)], key: &str) -> Option<usize> {
    let fits = |name: &str| key.strip_prefix(name).is_some_and(|r| r.starts_with('.'));
    let found = params
        .iter()
        .enumerate()
        .filter(|(_, (name, _))| fits(name));
    found
        .max_by_key(|(_, (name, _))| name.len())
        .map(|(i, _)| i)
}

const STEP: &str = "learner.step";
const PLATEAU: &str = "learner.plateau";
const RNG: &str = "learner.rng";

impl<M: Module + Sync, O: Optimizer> Learner<M, O> {
    /// `model` is a model, or a [`DataParallel`] to train on several devices at once, and
    /// `optimizer` has its parameters. The rate stays at the optimizer's unless another method
    /// says otherwise.
    pub fn new(model: impl Into<DataParallel<M>>, optimizer: O) -> Learner<M, O> {
        let model = model.into();
        Learner {
            params: model.params(),
            shares: vec![1; model.devices().len()],
            model,
            base_rates: optimizer.rates(),
            optimizer,
            schedule: Schedule::Constant,
            plateau: None,
            rates: None,
            edits: Vec::new(),
            accumulate: 1,
            steps: 0,
            pending: None,
            reduced: false,
            processes: None,
        }
    }

    /// Trains with the other processes of `group`, each with its share of every batch: the
    /// gradients, and so the weights, are those of all. The model starts with the weights of
    /// process 0. Call it after [`Learner::shares`], which here compare with those of every
    /// process, and in all of them, with the same settings and the same loaders.
    ///
    /// [`Training`](crate::Training) then shares out the data, joins the metrics and writes from
    /// process 0 alone; the folder of the run must be one that all can read. Build the model with
    /// another seed in each process if it has dropout, or they all drop the same.
    ///
    /// With one copy of the model in every process and a step for each batch, the gradients travel while the rest are
    /// calculated: [`Group::backward`].
    pub fn processes(mut self, group: impl Into<Arc<Group>>) -> Result<Self> {
        let group = group.into();
        let own: usize = self.shares.iter().sum();
        let own = [self.shares.len() as u64, own as u64];
        let all = group.gather_bytes(&own.map(u64::to_le_bytes).concat())?;
        let sum = |to: usize, i: usize| -> usize {
            let number = |b: &Vec<u8>| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
            all[..to].iter().map(number).sum::<u64>() as usize
        };
        let (copies, before) = (sum(group.rank(), 0), sum(group.rank(), 1));
        let total = sum(all.len(), 1);
        group.sync(&self.params)?;
        self.model.sync();
        self.processes = Some(Processes {
            group,
            copies,
            before,
            total_copies: sum(all.len(), 0),
            total,
            owners: None,
        });
        Ok(self)
    }

    /// Shares out the optimizer among the processes (ZeRO-1): each one steps some whole parameters,
    /// keeps the state of those alone and sends their new values to the others. With Adam and `n`
    /// processes the state takes about `1/n` of the memory, if no parameter is most of the model.
    /// The weights are the same as without it.
    ///
    /// Call it after [`Learner::processes`], in all of them. Checkpoints are those of the whole
    /// optimizer: they load with or without this, and with another number of processes.
    pub fn shard_optimizer(mut self) -> Result<Self>
    where
        O: ParameterWiseOptimizer,
    {
        let Some(p) = &mut self.processes else {
            let why = "shard_optimizer goes after Learner::processes";
            return Err(Error::Config(why.into()));
        };
        p.owners = Some(p.group.share_out(&self.params)?);
        self.drop_state_of_others()?;
        Ok(self)
    }

    /// The group and the process that steps each parameter, after [`Learner::shard_optimizer`].
    fn sharded(&self) -> Option<(&Group, &[usize])> {
        let p = self.processes.as_ref()?;
        Some((&p.group, p.owners.as_deref()?))
    }

    /// Leaves in the optimizer the state of the parameters that this process steps.
    fn drop_state_of_others(&mut self) -> Result<()> {
        if let Some((group, owners)) = self.sharded() {
            let mut state = self.optimizer.state();
            let owner = |key: &str| param_of(&self.params, key).map(|i| owners[i]);
            state.retain(|key, _| owner(key).is_none_or(|o| o == group.rank()));
            self.optimizer.load_state(&state)?;
        }
        Ok(())
    }

    /// The group of [`Learner::processes`].
    pub fn group(&self) -> Option<&Arc<Group>> {
        self.processes.as_ref().map(|p| &p.group)
    }

    /// The shares of the processes before this one, and those of all.
    pub(crate) fn among(&self) -> (usize, usize) {
        let own = self.shares.iter().sum();
        self.processes.as_ref().map_or((0, own), |p| (p.before, p.total))
    }

    /// The rate of each step, from the one that the optimizer had when the learner was made. Each
    /// group of a [`Groups`](forja::optim::Groups) starts from its own, as in PyTorch.
    pub fn schedule(mut self, schedule: Schedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// Lowers the rate when a metric of [`Training`](crate::Training) stalls, once per epoch. The
    /// direction of `plateau` must be that of the metric. A [`Learner::schedule`] starts from the
    /// rate that this gives. It is that of the first group; the others keep their proportion to it.
    pub fn plateau(mut self, plateau: Plateau, metric: &str, split: Split) -> Self {
        self.plateau = Some((plateau, metric.into(), split));
        self
    }

    /// Calls `f(step, optimizer)` before each step, counting from 0, after the schedule: to change
    /// the momentum too, or the rate of each group of a [`Groups`](forja::optim::Groups). It must
    /// depend on the step alone: it may be called more than once for each.
    pub fn rates(mut self, f: impl FnMut(usize, &mut O) + 'static) -> Self {
        self.rates = Some(Box::new(f));
        self
    }

    /// Clips the joint norm of the gradients, as
    /// [`clip_grad_norm`](forja::optim::clip_grad_norm).
    pub fn clip_grad_norm(self, max_norm: f32) -> Self {
        self.edit_grads(move |params, grads| {
            clip_grad_norm_unread(params, grads, max_norm);
        })
    }

    /// Calls `f` on the gradients before each step, in the order in which they were added.
    pub fn edit_grads(mut self, f: impl FnMut(&[(String, Param)], &mut Grads) + 'static) -> Self {
        self.edits.push(Box::new(f));
        self
    }

    /// Takes an optimizer step every `batches`, with the gradient of all their samples: as one
    /// large batch, but for what depends on the batch, such as `BatchNorm`.
    pub fn accumulate(mut self, batches: usize) -> Self {
        assert!(batches > 0, "accumulating 0 batches");
        self.accumulate = batches;
        self
    }

    /// The share of each batch that each device takes, for devices of different speed: `[3, 1]`
    /// gives the first three quarters.
    pub fn shares(mut self, shares: &[usize]) -> Self {
        assert_eq!(shares.len(), self.shares.len(), "a share for each device");
        assert!(shares.iter().any(|&s| s > 0), "some device needs work");
        self.shares = shares.to_vec();
        self
    }

    /// The model on the first device.
    pub fn model(&self) -> &M {
        self.model.model()
    }
    /// All the copies of the model.
    pub fn parallel(&self) -> &DataParallel<M> {
        &self.model
    }
    /// All the copies of the model, to change them.
    pub fn parallel_mut(&mut self) -> &mut DataParallel<M> {
        &mut self.model
    }
    /// The model on the first device, without the rest.
    pub fn into_model(self) -> M {
        self.model.into_model()
    }
    /// The optimizer.
    /// After [`Learner::shard_optimizer`], it has the state of this process alone.
    pub fn optimizer(&self) -> &O {
        &self.optimizer
    }
    /// The optimizer, to change it.
    pub fn optimizer_mut(&mut self) -> &mut O {
        &mut self.optimizer
    }
    /// Optimizer steps taken.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// The number of the first copy of the model here, among those of all the processes.
    fn first_copy(&self) -> usize {
        self.processes.as_ref().map_or(0, |p| p.copies)
    }

    /// The devices and their shares, for [`DataLoader::shard`](forja_data::DataLoader::shard).
    pub fn parts(&self) -> Vec<(Device, usize)> {
        let devices = self.model.devices().into_iter();
        devices.zip(self.shares.iter().copied()).collect()
    }

    /// The gradients of a batch, given in one piece per device (`None` for a device without
    /// work), kept for [`Learner::update`]. Returns the output of each piece and its items.
    pub fn backward<B: Send>(&mut self, shards: Shards<B>) -> Result<Vec<(M::Output, usize)>>
    where
        M: Step<B>,
        M::Output: Adaptor<LossInput> + Send,
    {
        assert_eq!(shards.len(), self.shares.len(), "a piece for each device");
        let slots = slots(shards);
        if let Some(p) = self.processes.as_ref().filter(|p| self.accumulate == 1 && p.total_copies == p.group.size()) {
            // The gradients leave while the rest are calculated.
            let results = self.model.run(|_, model, _| {
                let work = slots[0].lock().unwrap().take().map(|(batch, items)| {
                    let output = model.step(batch);
                    let LossInput { loss, count } = output.adapt();
                    (loss, count, output, items)
                });
                let (loss, count) = work.as_ref().map_or((None, 0), |w| (Some(&w.0), w.1));
                let (grads, total) = p.group.backward(&self.params, loss, count)?;
                Ok((grads, total, work.map(|(_, _, output, items)| (output, items))))
            });
            let mut results = all_devices(&self.model, results)?;
            let (grads, total, output) = results.remove(0).map_err(Error::Forja)?;
            self.pending = Some((grads, total, 1));
            self.reduced = true;
            return Ok(output.into_iter().collect());
        }
        let results = self.model.run(|i, model, _| {
            let (batch, items) = slots[i].lock().unwrap().take()?;
            let output = model.step(batch);
            let LossInput { loss, count } = output.adapt();
            Some((loss.backward(), count, output, items))
        });
        let results = all_devices(&self.model, results)?;
        let (mut parts, mut outputs) = (Vec::new(), Vec::new());
        for (i, r) in results.into_iter().enumerate() {
            if let Some((grads, count, output, items)) = r {
                parts.push((i, grads, count));
                outputs.push((output, items));
            }
        }
        let count: usize = parts.iter().map(|p| p.2).sum();
        if count == 0 && self.processes.is_none() {
            return Err(Error::Config("a batch whose loss is over 0 samples".into()));
        }
        let mut grads = match count {
            0 => Grads::new(),
            _ => self.model.reduce(&parts),
        };
        self.pending = Some(match self.pending.take() {
            None => (grads, count, 1),
            Some((mut old, n, batches)) => {
                let total = (n + count).max(1);
                old.scale(n as f32 / total as f32);
                grads.scale(count as f32 / total as f32);
                old.add(&grads);
                (old, n + count, batches + 1)
            }
        });
        Ok(outputs)
    }

    /// Takes the optimizer step if enough batches have accumulated, and says whether it did.
    pub fn update(&mut self) -> Result<bool> {
        match &self.pending {
            Some((_, _, batches)) if *batches >= self.accumulate => self.finish_update(),
            _ => Ok(false),
        }
    }

    /// Takes the optimizer step with what has accumulated, at the end of an epoch.
    pub fn finish_update(&mut self) -> Result<bool> {
        let Some((mut grads, count, _)) = self.pending.take() else {
            return Ok(false);
        };
        if let Some(p) = self.processes.as_ref().filter(|_| !std::mem::take(&mut self.reduced)) {
            p.group.reduce(&self.params, &mut grads, count)?;
        }
        let step = catch_unwind(AssertUnwindSafe(|| {
            for edit in &mut self.edits {
                edit(&self.params, &mut grads);
            }
            self.set_rate();
            // Not through `sharded`, which would borrow the optimizer too.
            let sharded = self.processes.as_ref();
            let sharded = sharded.and_then(|p| Some((&p.group, p.owners.as_ref()?)));
            // Those that some process steps: without a gradient, a parameter stays as it is.
            let mut stepped = Vec::new();
            if let Some((group, owners)) = sharded {
                for ((_, param), &owner) in self.params.iter().zip(owners) {
                    let leaf = param.get();
                    if grads.get(&leaf).is_some() {
                        stepped.push((param, owner));
                    }
                    if owner != group.rank() {
                        grads.remove(&leaf);
                    }
                }
            }
            self.optimizer.step(&grads);
            if let Some((group, _)) = sharded {
                for (param, owner) in stepped {
                    let value = group.broadcast(&param.get(), owner)?;
                    if owner != group.rank() {
                        param.set(&value);
                    }
                }
            }
            self.model.sync();
            Ok::<_, forja::Error>(())
        }));
        step.map_err(|panic| {
            Error::Step(vec![Failure {
                device: None,
                message: message(panic),
            }])
        })??;
        self.steps += 1;
        Ok(true)
    }

    /// Gives the optimizer the rate of the next step, and returns it.
    pub(crate) fn set_rate(&mut self) -> f32 {
        let first = self.base_rates.first().copied().unwrap_or(0.0);
        let rates = self.base_rates.iter().map(|&base| {
            let base = match &self.plateau {
                Some((p, ..)) if base == first => p.lr(),
                Some((p, ..)) => p.lr() * (base / first),
                None => base,
            };
            self.schedule.lr(base, self.steps)
        });
        let rates: Vec<f32> = rates.collect();
        self.optimizer.set_rates(&rates);
        if let Some(rates) = &mut self.rates {
            rates(self.steps, &mut self.optimizer);
        }
        self.optimizer.lr()
    }

    /// Whether batches have accumulated that no step has used.
    pub fn is_accumulating(&self) -> bool {
        self.pending.is_some()
    }

    /// Trains on a batch that is on the learner's only device.
    pub fn step<B: Send>(&mut self, batch: B) -> Result<M::Output>
    where
        M: Step<B>,
        M::Output: Adaptor<LossInput> + Send,
    {
        let mut outputs = self.backward(vec![Some((batch, 1))])?;
        self.update()?;
        Ok(outputs.swap_remove(0).0)
    }

    /// The metric that the plateau follows.
    pub(crate) fn needs(&self) -> Option<(String, Split)> {
        let (_, metric, split) = self.plateau.as_ref()?;
        Some((metric.clone(), split.clone()))
    }

    pub(crate) fn epoch_ended(&mut self, epoch: usize, history: &History) {
        if let Some((plateau, metric, split)) = &mut self.plateau
            && let Some(v) = history.value(metric, split, epoch)
        {
            plateau.step(v as f32);
        }
    }

    /// The tensors and the metadata of a checkpoint, as they are now: training can go on while
    /// [`io::save_with_metadata`] writes them. Batches that have accumulated without a step are
    /// not part of it. With [`Learner::processes`], all of them have to call it, and get the same;
    /// but after [`Learner::shard_optimizer`] only process 0 gets the state of the whole optimizer.
    pub fn snapshot(&self) -> Result<Snapshot> {
        let mut meta = BTreeMap::from([(STEP.to_string(), self.steps.to_string())]);
        if let Some((plateau, ..)) = &self.plateau {
            meta.insert(PLATEAU.into(), plateau.state());
        }
        for (i, model) in self.model.models().enumerate() {
            let states = model.rng_states();
            if !states.is_empty() {
                let lines = states.iter().map(|(path, s)| format!("{s:x} {path}\n"));
                meta.insert(format!("{RNG}.{}", self.first_copy() + i), lines.collect());
            }
        }
        if let Some(p) = &self.processes {
            let own = meta.iter().filter(|(k, _)| k.starts_with(RNG));
            let entry = |(k, v): (&String, &String)| format!("{k}\n{}\n{v}", v.lines().count());
            let own: String = own.map(entry).collect();
            for text in p.group.gather_bytes(own.as_bytes())? {
                let text = String::from_utf8_lossy(&text).into_owned();
                let mut lines = text.lines();
                while let (Some(key), Some(count)) = (lines.next(), lines.next()) {
                    let count = count.parse().expect("written above");
                    let value = lines.by_ref().take(count).map(|l| format!("{l}\n")).collect();
                    meta.insert(key.into(), value);
                }
            }
        }
        let mut tensors = io::checkpoint_tensors(&self.params, &self.optimizer);
        self.gather_state(&mut tensors)?;
        Ok((tensors, meta))
    }

    /// Adds to the tensors of process 0 the optimizer state of the others.
    fn gather_state(&self, tensors: &mut BTreeMap<String, Tensor>) -> Result<()> {
        let Some((group, owners)) = self.sharded() else {
            return Ok(());
        };
        let mut own = vec![BTreeMap::new(); owners.len()];
        for (key, t) in self.optimizer.state() {
            if let Some(i) = param_of(&self.params, &key) {
                own[i].insert(key, t);
            }
        }
        // shortcut: every process receives the state of each parameter, one at a time, though only
        // process 0 keeps it. When saving takes too long, give Group a gather to one process.
        for (state, &owner) in own.iter().zip(owners) {
            let bytes = match owner == group.rank() {
                true => io::to_bytes(state)?,
                false => Vec::new(),
            };
            let all = group.gather_bytes(&bytes)?;
            if group.rank() == 0 && owner != 0 {
                let state = io::from_bytes(&all[owner], &Device::cpu())?;
                // The names of `io::save_checkpoint`.
                tensors.extend(state.into_iter().map(|(k, t)| (format!("optim.{k}"), t)));
            }
        }
        Ok(())
    }

    /// Saves the weights, the optimizer, the step, the plateau and the generators of dropout, with
    /// `meta` for whatever else the loop needs. The file also loads with
    /// [`io::load_params`], which takes the weights alone. With [`Learner::processes`], all of them
    /// have to call it, and process 0 writes.
    pub fn save(&self, path: impl AsRef<Path>, meta: &BTreeMap<String, String>) -> Result<()> {
        let (tensors, mut own) = self.snapshot()?;
        if self.group().is_some_and(|g| g.rank() > 0) {
            return Ok(());
        }
        own.extend(meta.iter().map(|(k, v)| (k.clone(), v.clone())));
        Ok(io::save_with_metadata(path, &tensors, &own)?)
    }

    /// Continues from what [`Learner::save`] wrote, and returns the metadata. With another number
    /// of devices, a model with dropout draws other numbers.
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<BTreeMap<String, String>> {
        let path = path.as_ref();
        let bad = |what: &str| Error::Checkpoint(format!("{}: {what}", path.display()));
        // Everything that can fail goes before the first change.
        let meta = io::read_metadata(path)?;
        let steps = meta
            .get(STEP)
            .ok_or_else(|| bad("a learner did not write it"))?;
        let steps = steps.parse().map_err(|_| bad("wrong step"))?;
        let plateau = match (&self.plateau, meta.get(PLATEAU)) {
            (Some((plateau, ..)), Some(state)) => {
                let mut plateau = plateau.clone();
                plateau.load_state(state)?;
                Some(plateau)
            }
            _ => None,
        };
        let mut generators = Vec::new();
        for i in 0..self.shares.len() {
            let Some(lines) = meta.get(&format!("{RNG}.{}", self.first_copy() + i)) else {
                break;
            };
            let states: Option<Vec<(String, u64)>> = lines
                .lines()
                .map(|l| {
                    let (state, path) = l.split_once(' ')?;
                    Some((path.to_string(), u64::from_str_radix(state, 16).ok()?))
                })
                .collect();
            generators.push(states.ok_or_else(|| bad("wrong generators"))?);
        }
        let before: Vec<_> = self.model.models().map(ModuleExt::rng_states).collect();
        for (model, states) in self.model.models().zip(&generators) {
            if let Err(e) = model.set_rng_states(states) {
                self.restore_generators(&before);
                return Err(e.into());
            }
        }
        if let Err(e) = io::load_checkpoint(path, &self.params, &mut self.optimizer) {
            self.restore_generators(&before);
            return Err(e.into());
        }
        // Without talking to the others: `Training` loads in process 0 first.
        self.drop_state_of_others()?;
        self.model.sync();
        self.steps = steps;
        self.pending = None;
        self.reduced = false;
        if let (Some(old), Some(new)) = (&mut self.plateau, plateau) {
            old.0 = new;
        }
        Ok(meta)
    }

    fn restore_generators(&self, states: &[Vec<(String, u64)>]) {
        for (model, states) in self.model.models().zip(states) {
            model
                .set_rng_states(states)
                .expect("restoring its own state");
        }
    }
}
