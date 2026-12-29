//! Batches from a dataset.
//!
//! The indices of an epoch, and how they are cut into batches, are a function of the seed and the
//! epoch alone. Worker `w` of `n` builds batches `w`, `w + n`, ... into its own bounded queue and
//! the consumer takes them in turn, so threads change neither the order nor the contents.

use std::fmt;
use std::ops::Range;
use std::str::FromStr;
use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use forja::{Device, Rng};

use crate::transform::{sample_indices, shuffled_indices};
use crate::{Dataset, Error, Result, SizeConfig, Transform};

/// Builds a batch, on `device`, from items. Closures `Fn(Vec<I>, &Device) -> O` implement it.
pub trait Batcher<I, O>: Send + Sync {
    /// The batch of `items`, which come in the order of the epoch.
    fn batch(&self, items: Vec<I>, device: &Device) -> O;
}

impl<I, O, F: Fn(Vec<I>, &Device) -> O + Send + Sync> Batcher<I, O> for F {
    fn batch(&self, items: Vec<I>, device: &Device) -> O {
        self(items, device)
    }
}

/// The pieces of a batch, one per device, with their numbers of items: see [`DataLoader::shard`].
pub type Shards<O> = Vec<Option<(O, usize)>>;

/// Cuts the order of an epoch into batches.
type Strategy = dyn Fn(&[usize]) -> Vec<Vec<usize>> + Send + Sync;

/// How far an iteration has got, in items.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    /// Items given so far.
    pub items: usize,
    /// Items of the whole epoch.
    pub total: usize,
}

impl fmt::Display for Progress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.items, self.total)
    }
}

/// Where a loader is: what it takes to continue with the same batches in the same order.
/// Its `Display` form can go into the metadata of `forja::io::save_checkpoint`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoaderState {
    /// The seed of the order, or `None` if the items go in their own.
    pub seed: Option<u64>,
    /// How many epochs came before.
    pub epoch: u64,
    /// The next batch of the epoch.
    pub batch: usize,
    /// Items in an epoch, to reject the state of another configuration.
    pub items: usize,
    /// Batches in an epoch.
    pub batches: usize,
}

impl fmt::Display for LoaderState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let seed = self.seed.map_or("none".into(), |s| s.to_string());
        write!(
            f,
            "seed={seed};epoch={};batch={};items={};batches={}",
            self.epoch, self.batch, self.items, self.batches
        )
    }
}

impl FromStr for LoaderState {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let bad = || Error::Format(format!("not a loader state: {s:?}"));
        let mut fields = s.split(';');
        let mut field = |name: &str| {
            fields
                .next()
                .and_then(|f| f.strip_prefix(name)?.strip_prefix('='))
                .ok_or_else(bad)
        };
        let seed = match field("seed")? {
            "none" => None,
            s => Some(s.parse().map_err(|_| bad())?),
        };
        Ok(LoaderState {
            seed,
            epoch: field("epoch")?.parse().map_err(|_| bad())?,
            batch: field("batch")?.parse().map_err(|_| bad())?,
            items: field("items")?.parse().map_err(|_| bad())?,
            batches: field("batches")?.parse().map_err(|_| bad())?,
        })
    }
}

/// Settings of a [`DataLoader`]; start with [`DataLoader::builder`].
pub struct DataLoaderBuilder<I, O> {
    batcher: Arc<dyn Batcher<I, O>>,
    batch_size: usize,
    drop_last: bool,
    strategy: Option<Arc<Strategy>>,
    seed: Option<u64>,
    sample: Option<(SizeConfig, bool)>,
    workers: usize,
    prefetch: Option<usize>,
    device: Device,
}

impl<I: Send + 'static, O: Send + 'static> DataLoaderBuilder<I, O> {
    /// How many items each batch has. 1 unless set.
    pub fn batch_size(mut self, size: usize) -> Self {
        assert!(size > 0, "the batch size must not be 0");
        self.batch_size = size;
        self
    }

    /// Leaves out a last batch smaller than the batch size.
    pub fn drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    /// Cuts each epoch's order into batches in place of `batch_size` and `drop_last`, for example
    /// to group items of similar length. It must depend on nothing but its argument, or resuming
    /// gives other batches.
    pub fn strategy(
        mut self,
        strategy: impl Fn(&[usize]) -> Vec<Vec<usize>> + Send + Sync + 'static,
    ) -> Self {
        self.strategy = Some(Arc::new(strategy));
        self
    }

    /// Shuffles each epoch differently; the same seed gives the same epochs.
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Draws a new sample of the dataset each epoch, from the seed of [`Self::shuffle`] (0 if
    /// none was set).
    pub fn sample(mut self, size: SizeConfig, replacement: bool) -> Self {
        self.sample = Some((size, replacement));
        self
    }

    /// Threads that read items and build batches; 0 builds them on the calling thread.
    pub fn num_workers(mut self, workers: usize) -> Self {
        self.workers = workers;
        self
    }

    /// Finished batches the workers may hold ahead of the consumer, two per worker by default,
    /// shared out evenly (rounded up). Lower it when device memory is tight.
    pub fn prefetch(mut self, batches: usize) -> Self {
        self.prefetch = Some(batches);
        self
    }

    /// Where the batcher is asked to build batches; the CPU by default.
    pub fn device(mut self, device: &Device) -> Self {
        self.device = device.clone();
        self
    }

    /// The loader of `dataset`, at the start of its first epoch.
    pub fn build(self, dataset: impl Dataset<Item = I> + 'static) -> DataLoader<I, O> {
        let dataset: Arc<dyn Dataset<Item = I>> = Arc::new(dataset);
        let sampled = self.sample.is_some();
        DataLoader {
            seed: self.seed.or(sampled.then_some(0)),
            batch_size: self.batch_size,
            drop_last: self.drop_last,
            strategy: self.strategy,
            sample: self.sample,
            workers: self.workers,
            prefetch: self.prefetch.unwrap_or(2 * self.workers),
            device: self.device,
            batcher: self.batcher,
            dataset,
            own: (0..1, 1),
            position: Mutex::new((0, 0)),
        }
    }
}

/// Batches of a dataset, epoch after epoch.
pub struct DataLoader<I, O> {
    dataset: Arc<dyn Dataset<Item = I>>,
    batcher: Arc<dyn Batcher<I, O>>,
    batch_size: usize,
    drop_last: bool,
    strategy: Option<Arc<Strategy>>,
    seed: Option<u64>,
    sample: Option<(SizeConfig, bool)>,
    workers: usize,
    prefetch: usize,
    device: Device,
    /// The range of each batch that this one reads, of so many parts.
    own: (Range<usize>, usize),
    /// Epoch and next batch.
    position: Mutex<(u64, usize)>,
}

impl<I: Send + 'static, O: Send + 'static> DataLoader<I, O> {
    /// Starts a loader whose batches are made by `batcher`.
    pub fn builder(batcher: impl Batcher<I, O> + 'static) -> DataLoaderBuilder<I, O> {
        DataLoaderBuilder {
            batcher: Arc::new(batcher),
            batch_size: 1,
            drop_last: false,
            strategy: None,
            seed: None,
            sample: None,
            workers: 0,
            prefetch: None,
            device: Device::cpu(),
        }
    }

    /// Items in the dataset. An epoch may yield fewer or more; see [`Self::epoch_items`].
    pub fn num_items(&self) -> usize {
        self.dataset.len()
    }

    /// The batches of an epoch, as dataset indices.
    fn plan(&self, epoch: u64) -> Vec<Vec<usize>> {
        let len = self.dataset.len();
        // Each epoch gets its own stream: nearby seeds and epochs must not repeat one another.
        let mut rng = Rng::new(self.seed.unwrap_or(0));
        let mut rng = Rng::new(rng.next_u64() ^ epoch);
        let order = match (self.sample, self.seed) {
            (Some((size, replacement)), _) => {
                sample_indices(len, size.resolve(len), replacement, &mut rng)
            }
            (None, Some(_)) => shuffled_indices(len, &mut rng),
            (None, None) => (0..len).collect(),
        };
        match &self.strategy {
            Some(strategy) => strategy(&order),
            None => order
                .chunks(self.batch_size)
                .filter(|c| !self.drop_last || c.len() == self.batch_size)
                .map(<[usize]>::to_vec)
                .collect(),
        }
    }

    /// Batches in the current epoch.
    pub fn num_batches(&self) -> usize {
        self.plan(self.position().0).len()
    }

    /// Items that the batches of the current epoch hold.
    pub fn epoch_items(&self) -> usize {
        self.plan(self.position().0).iter().map(Vec::len).sum()
    }

    fn position(&self) -> (u64, usize) {
        *self.position.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_position(&self, position: (u64, usize)) {
        *self.position.lock().unwrap_or_else(PoisonError::into_inner) = position;
    }

    /// Where it is, to continue from there with the state in another run.
    pub fn state(&self) -> LoaderState {
        let (epoch, batch) = self.position();
        let plan = self.plan(epoch);
        LoaderState {
            seed: self.seed,
            epoch,
            batch,
            items: plan.iter().map(Vec::len).sum(),
            batches: plan.len(),
        }
    }

    /// Continues from `state`. Fails, changing nothing, if a loader set up differently wrote it.
    pub fn set_state(&self, state: &LoaderState) -> Result<()> {
        let plan = self.plan(state.epoch);
        let items: usize = plan.iter().map(Vec::len).sum();
        if state.seed != self.seed
            || state.batches != plan.len()
            || state.items != items
            || state.batch > plan.len()
        {
            return Err(Error::Format(format!(
                "the loader state ({state}) is for another configuration: this one has seed {:?}, \
                 {items} items and {} batches",
                self.seed,
                plan.len()
            )));
        }
        self.set_position((state.epoch, state.batch));
        Ok(())
    }

    /// The rest of the current epoch. Taking the last batch moves the loader to the next epoch,
    /// so `for` over `iter()` once per epoch shuffles each one differently. A loader tracks one
    /// iteration at a time.
    pub fn iter(&self) -> Batches<'_, I, O> {
        let (epoch, start) = self.position();
        let mut plan = self.plan(epoch);
        let total: usize = plan.iter().map(Vec::len).sum();
        let count = plan.len();
        let done: usize = plan.drain(..start.min(count)).map(|b| b.len()).sum();
        if plan.is_empty() {
            // Resumed past the last batch, or an empty dataset.
            self.set_position((epoch + 1, 0));
        }
        let source = if self.workers == 0 {
            Source::Here(plan.into_iter())
        } else {
            Source::Threads(self.spawn(plan))
        };
        Batches {
            loader: self,
            source,
            epoch,
            next: start,
            count,
            progress: Progress { items: done, total },
        }
    }

    fn spawn(&self, plan: Vec<Vec<usize>>) -> Threads<O> {
        let n = self.workers.min(plan.len());
        let mut shares: Vec<Vec<Vec<usize>>> = (0..n).map(|_| Vec::new()).collect();
        let sizes: Vec<usize> = plan.iter().map(Vec::len).collect();
        for (i, batch) in plan.into_iter().enumerate() {
            shares[i % n].push(batch);
        }
        let mut queues = Vec::with_capacity(n);
        let mut handles = Vec::with_capacity(n);
        for (w, share) in shares.into_iter().enumerate() {
            let (send, receive) = sync_channel(self.prefetch.div_ceil(n));
            let (dataset, batcher) = (self.dataset.clone(), self.batcher.clone());
            let (device, own) = (self.device.clone(), self.own.clone());
            let worker = move || {
                for indices in share {
                    let batch = dataset
                        .get_many(own_items(&indices, &own))
                        .map(|items| batcher.batch(items, &device));
                    let failed = batch.is_err();
                    // The consumer is gone, or nothing sound can follow an error.
                    if send.send(batch).is_err() || failed {
                        break;
                    }
                }
            };
            let thread = std::thread::Builder::new().name(format!("forja-data-{w}"));
            handles.push(thread.spawn(worker).expect("cannot start a loader thread"));
            queues.push(receive);
        }
        Threads {
            queues,
            handles,
            sizes: sizes.into_iter(),
            turn: 0,
        }
    }

    fn with(&self, dataset: Arc<dyn Dataset<Item = I>>, device: &Device) -> Self {
        DataLoader {
            dataset,
            batcher: self.batcher.clone(),
            batch_size: self.batch_size,
            drop_last: self.drop_last,
            strategy: self.strategy.clone(),
            seed: self.seed,
            sample: self.sample,
            workers: self.workers,
            prefetch: self.prefetch,
            device: device.clone(),
            own: self.own.clone(),
            position: Mutex::new((0, 0)),
        }
    }

    /// The same loader building its batches on `device`, from the first epoch.
    pub fn to_device(&self, device: &Device) -> Self {
        self.with(self.dataset.clone(), device)
    }

    /// The same batches in the same order, from the same position, each cut into one piece per
    /// device in proportion to its weight: `[(cuda, 3), (cpu, 1)]` builds the first three quarters
    /// of the items on `cuda`. With each piece comes its number of items; it is `None` if the batch
    /// has too few items for that device. The state of the two loaders is interchangeable.
    pub fn shard(&self, parts: &[(Device, usize)]) -> DataLoader<I, Shards<O>> {
        self.shard_among(parts, 0, parts.iter().map(|p| p.1).sum())
    }

    /// [`DataLoader::shard`] for one of several processes that share each batch, which only reads
    /// its own items: `before` is the weight of the devices of the processes before this one, and
    /// `total` that of all. The batches, their number and the state are the same in every process,
    /// and [`Batches::progress`] counts whole batches.
    pub fn shard_among(&self, parts: &[(Device, usize)], before: usize, total: usize) -> DataLoader<I, Shards<O>> {
        let own: usize = parts.iter().map(|p| p.1).sum();
        assert!(total > 0, "a loader needs a device with some weight");
        assert!(before + own <= total, "more weight than that of all the processes");
        let (parts, batcher) = (parts.to_vec(), self.batcher.clone());
        let cut = move |items: Vec<I>, _: &Device| {
            let (count, mut items) = (items.len(), items.into_iter());
            let (mut seen, mut start) = (0, 0);
            let pieces = parts.iter().map(|(device, weight)| {
                seen += weight;
                let end = count * seen / own.max(1);
                let own: Vec<I> = items.by_ref().take(end - start).collect();
                start = end;
                let n = own.len();
                (n > 0).then(|| (batcher.batch(own, device), n))
            });
            pieces.collect()
        };
        DataLoader {
            dataset: self.dataset.clone(),
            batcher: Arc::new(cut),
            batch_size: self.batch_size,
            drop_last: self.drop_last,
            strategy: self.strategy.clone(),
            seed: self.seed,
            sample: self.sample,
            workers: self.workers,
            prefetch: self.prefetch,
            device: self.device.clone(),
            own: (before..before + own, total),
            position: Mutex::new(self.position()),
        }
    }

    /// The same loader over part of the dataset, from the first epoch.
    pub fn slice(&self, range: Range<usize>) -> Self {
        self.with(Arc::new(self.dataset.clone().slice(range)), &self.device)
    }
}

/// One loader per device, each over its own part of the dataset.
pub fn split_loader<I: Send + 'static, O: Send + 'static>(
    loader: &DataLoader<I, O>,
    devices: &[Device],
) -> Vec<DataLoader<I, O>> {
    let (len, n) = (loader.num_items(), devices.len());
    devices
        .iter()
        .enumerate()
        .map(|(i, d)| loader.slice(len * i / n..len * (i + 1) / n).to_device(d))
        .collect()
}

struct Threads<O> {
    queues: Vec<Receiver<Result<O>>>,
    handles: Vec<JoinHandle<()>>,
    /// Items of each batch still to come.
    sizes: std::vec::IntoIter<usize>,
    turn: usize,
}

impl<O> Drop for Threads<O> {
    fn drop(&mut self) {
        // Workers blocked on a full queue see it close, and end.
        self.queues.clear();
        for handle in self.handles.drain(..) {
            // A panic has already been reported as an error of the iteration.
            let _ = handle.join();
        }
    }
}

enum Source<O> {
    Here(std::vec::IntoIter<Vec<usize>>),
    Threads(Threads<O>),
    Failed,
}

/// The items of a batch that one process reads.
fn own_items<'a>(batch: &'a [usize], (own, total): &(Range<usize>, usize)) -> &'a [usize] {
    let at = |weight: usize| batch.len() * weight / total;
    &batch[at(own.start)..at(own.end)]
}

/// The batches left in an epoch; see [`DataLoader::iter`].
pub struct Batches<'a, I, O> {
    loader: &'a DataLoader<I, O>,
    source: Source<O>,
    epoch: u64,
    next: usize,
    count: usize,
    progress: Progress,
}

impl<I, O> Batches<'_, I, O> {
    /// How far this epoch has got.
    pub fn progress(&self) -> Progress {
        self.progress
    }
}

impl<I: Send + 'static, O: Send + 'static> Iterator for Batches<'_, I, O> {
    type Item = Result<O>;

    fn next(&mut self) -> Option<Result<O>> {
        let (batch, size) = match &mut self.source {
            Source::Here(plan) => {
                let indices = plan.next()?;
                let loader = self.loader;
                let batch = loader
                    .dataset
                    .get_many(own_items(&indices, &loader.own))
                    .map(|items| loader.batcher.batch(items, &loader.device));
                (batch, indices.len())
            }
            Source::Threads(t) => {
                let size = t.sizes.next()?;
                let batch = t.queues[t.turn].recv().unwrap_or_else(|_| {
                    Err(Error::Format(
                        "a loader thread stopped early (it panicked)".into(),
                    ))
                });
                t.turn = (t.turn + 1) % t.queues.len();
                (batch, size)
            }
            Source::Failed => return None,
        };
        match &batch {
            Ok(_) => {
                self.next += 1;
                self.progress.items += size;
                self.loader.set_position(match self.next == self.count {
                    true => (self.epoch + 1, 0),
                    false => (self.epoch, self.next),
                });
            }
            // The position stays on the failed batch.
            Err(_) => self.source = Source::Failed,
        }
        Some(batch)
    }
}
