//! The interface of metrics, and the basic ones.
//!
//! A metric works in two halves so that it does not stop the device after every batch. `measure`
//! reduces the output of a batch to a few small tensors, there where the output is. The loop reads
//! those of many batches at once, a few times per second, and hands them to `update`.

use crate::observer::{BatchRow, Event, Observers, Position, Running};
use crate::{Error, Info, Result, Row, Split};
use forja::process::Group;
use forja::{DType, Device, Tensor, io, no_grad};
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Where the loop was when it measured a batch.
#[derive(Clone, Debug)]
pub struct Context {
    /// Which data the batch comes from.
    pub split: Split,
    /// From 1; 0 in an evaluation.
    pub epoch: usize,
    /// Batches of this split so far, this one included.
    pub iteration: usize,
    /// Optimizer steps since the training began, that of this batch included.
    pub step: usize,
    /// Items in the batch, or in this device's piece of it.
    pub items: usize,
    /// The rate of the optimizer; `None` outside training.
    pub lr: Option<f32>,
    /// Since the split began.
    pub seconds: f64,
}

/// The value of a metric in one batch, and how much it counts in a mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// The value.
    pub value: f64,
    /// How much it counts, usually the items of the batch.
    pub weight: f64,
}

/// Something to follow during a training. Its values over an epoch go to the
/// [`History`](crate::History), from which the rules on checkpoints and stopping decide.
///
/// ```
/// use forja::Tensor;
/// use forja_train::{Context, LossInput, Mean, Metric, Reading};
///
/// /// `e^loss`.
/// #[derive(Clone, Default)]
/// struct Perplexity(Mean);
///
/// impl Metric for Perplexity {
///     type Input = LossInput;
///     fn name(&self) -> String {
///         "Perplexity".into()
///     }
///     fn higher_is_better(&self) -> bool {
///         false
///     }
///     fn measure(&self, input: LossInput, _: &Context) -> Vec<Tensor> {
///         vec![input.loss]
///     }
///     fn update(&mut self, values: &[Tensor], ctx: &Context) -> Option<Reading> {
///         let loss = self.0.update(values[0].item_f64(), ctx.items as f64);
///         Some(Reading { value: loss.value.exp(), ..loss })
///     }
///     fn value(&self) -> Option<f64> {
///         self.0.value().map(f64::exp)
///     }
///     fn reset(&mut self) {
///         self.0 = Mean::default();
///     }
/// }
/// ```
pub trait Metric: Clone + 'static {
    /// What it needs from the output of a [`Step`](crate::Step), which gives it with [`Adaptor`].
    /// `()` for a metric that looks at the [`Context`] alone.
    type Input;
    /// The name in tables, logs and rules. It must not have tabs or line breaks.
    fn name(&self) -> String;
    /// The unit of the value, if it has one.
    fn unit(&self) -> Option<String> {
        None
    }
    /// Whether a higher value is better.
    fn higher_is_better(&self) -> bool {
        true
    }
    /// The tensors to read from the device for a batch, as small as possible: nothing must be read
    /// here. Called right after the batch, without recording gradients.
    fn measure(&self, input: Self::Input, ctx: &Context) -> Vec<Tensor>;
    /// Adds a batch, from the tensors of `measure`, now on the CPU, and returns its value, if a
    /// batch alone has one. With several devices, it is called for each piece of the batch.
    fn update(&mut self, values: &[Tensor], ctx: &Context) -> Option<Reading>;
    /// The value over the batches since the last reset; `None` if there is nothing to tell, which
    /// is not the same as NaN.
    fn value(&self) -> Option<f64>;
    /// [`Metric::value`] to show in the middle of an epoch; `None` if that would be too slow.
    fn running(&self) -> Option<f64> {
        self.value()
    }
    /// To show in place of the number.
    fn text(&self) -> Option<String> {
        None
    }
    /// Forgets every batch: an epoch starts.
    fn reset(&mut self);
    /// What `value` depends on, to continue in the middle of an epoch. A metric that leaves it
    /// empty counts, in the epoch of an interruption, only the batches after it.
    fn state(&self) -> Vec<f64> {
        Vec::new()
    }
    /// Goes on from what [`Metric::state`] gave.
    fn load_state(&mut self, _state: &[f64]) {}
}

/// Gives a metric its input from the output of a [`Step`](crate::Step).
pub trait Adaptor<T> {
    /// The input of the metric.
    fn adapt(&self) -> T;
}

impl<T> Adaptor<()> for T {
    fn adapt(&self) {}
}

/// A weighted mean, which most metrics are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mean {
    sum: f64,
    weight: f64,
}

impl Mean {
    /// Adds a value that is already a mean over `weight` things.
    pub fn update(&mut self, value: f64, weight: f64) -> Reading {
        if weight > 0.0 {
            self.sum += value * weight;
            self.weight += weight;
        }
        Reading { value, weight }
    }
    /// `None` if nothing was added.
    pub fn value(&self) -> Option<f64> {
        (self.weight > 0.0).then(|| self.sum / self.weight)
    }
    /// The sum and the weight, for [`Metric::state`].
    pub fn state(&self) -> Vec<f64> {
        vec![self.sum, self.weight]
    }
    /// Goes on from what [`Mean::state`] gave.
    pub fn load_state(&mut self, state: &[f64]) {
        if let [sum, weight] = *state {
            *self = Mean { sum, weight };
        }
    }
}

/// The loss that a training minimizes: a scalar, the mean over `count` samples (or tokens, or
/// whatever the model averages over). The gradients of the pieces of a batch on several devices and
/// of accumulated batches are averaged with those counts as weights.
#[derive(Clone)]
pub struct LossInput {
    /// The mean loss of the batch, a scalar.
    pub loss: Tensor,
    /// How many items it is the mean of.
    pub count: usize,
}

/// The mean loss. Its name is `Loss`.
#[derive(Clone, Debug, Default)]
pub struct Loss(Mean);

impl Loss {
    /// Called `Loss`. Lower is better.
    pub fn new() -> Loss {
        Loss::default()
    }
}

impl Metric for Loss {
    type Input = LossInput;
    fn name(&self) -> String {
        "Loss".into()
    }
    fn higher_is_better(&self) -> bool {
        false
    }
    fn measure(&self, input: LossInput, _: &Context) -> Vec<Tensor> {
        let count = Tensor::from_i32(vec![input.count as i32], &[], &Device::cpu());
        vec![input.loss, count]
    }
    fn update(&mut self, values: &[Tensor], _: &Context) -> Option<Reading> {
        Some(self.0.update(values[0].item_f64(), values[1].item_f64()))
    }
    fn value(&self) -> Option<f64> {
        self.0.value()
    }
    fn reset(&mut self) {
        self.0 = Mean::default();
    }
    fn state(&self) -> Vec<f64> {
        self.0.state()
    }
    fn load_state(&mut self, state: &[f64]) {
        self.0.load_state(state);
    }
}

/// Scores of the classes, in the last axis, and the index of the right one: `[n, classes]` and
/// `[n]`, with as many axes in front as needed.
#[derive(Clone)]
pub struct AccuracyInput {
    /// `[n, classes]`.
    pub logits: Tensor,
    /// The index of the class, `[n]`.
    pub targets: Tensor,
}

/// The percentage of samples whose highest score is that of the right class. Its name is
/// `Accuracy`.
#[derive(Clone, Debug, Default)]
pub struct Accuracy(Mean);

impl Accuracy {
    /// Called `Accuracy`, in percent. Every sample counts.
    pub fn new() -> Accuracy {
        Accuracy::default()
    }
}

/// Up to this many scores, reading them whole costs less than finding the highest ones on the
/// device and counting the hits there (docs/COMPARATIVA.md, "`argmax_axis` en una pasada").
const READ_WHOLE: usize = 1 << 14;

/// As [`Tensor::argmax_axis`]: the first of the highest, and a NaN is higher than anything.
fn argmax(row: &[f32]) -> usize {
    let higher = |best: usize, i: usize| {
        let (a, b) = (row[best], row[i]);
        if !a.is_nan() && (b > a || b.is_nan()) {
            i
        } else {
            best
        }
    };
    (0..row.len()).reduce(higher).unwrap_or(0)
}

impl Metric for Accuracy {
    type Input = AccuracyInput;
    fn name(&self) -> String {
        "Accuracy".into()
    }
    fn unit(&self) -> Option<String> {
        Some("%".into())
    }
    fn measure(&self, input: AccuracyInput, _: &Context) -> Vec<Tensor> {
        let AccuracyInput { logits, targets } = input;
        let (rows, classes) = logits.shape().split_at(logits.rank() - 1);
        assert_eq!(rows, targets.shape(), "one target for each row of scores");
        let (n, classes) = (targets.len(), classes[0]);
        let logits = logits.reshape(&[n, classes]);
        if n * classes <= READ_WHOLE {
            return vec![logits.to_dtype(DType::F32), targets.reshape(&[n])];
        }
        let best = logits.argmax_axis(-1);
        let hits = best.eq(&targets.reshape(&[n, 1]).to_dtype(DType::I32));
        let count = Tensor::from_i32(vec![n as i32], &[], &Device::cpu());
        vec![hits.to_dtype(DType::F32).sum(), count]
    }
    fn update(&mut self, values: &[Tensor], _: &Context) -> Option<Reading> {
        let [first, second] = values else {
            unreachable!("measure gives two tensors")
        };
        let (hits, n) = match first.shape() {
            &[n, classes] => {
                let (scores, targets) = (first.to_vec(), second.to_vec_i32());
                let rows = scores.chunks(classes).zip(targets);
                let hits = rows
                    .filter(|(row, target)| argmax(row) as i32 == *target)
                    .count();
                (hits as f64, n as f64)
            }
            _ => (first.item_f64(), second.item_f64()),
        };
        Some(self.0.update(100.0 * hits / n, n))
    }
    fn value(&self) -> Option<f64> {
        self.0.value()
    }
    fn reset(&mut self) {
        self.0 = Mean::default();
    }
    fn state(&self) -> Vec<f64> {
        self.0.state()
    }
    fn load_state(&mut self, state: &[f64]) {
        self.0.load_state(state);
    }
}

/// The rate of the last optimizer step, which is its value over an epoch too. Only the training
/// has one. Its name is `Learning rate`.
#[derive(Clone, Debug, Default)]
pub struct LearningRate(Option<f64>);

impl LearningRate {
    /// Called `Learning rate`.
    pub fn new() -> LearningRate {
        LearningRate::default()
    }
}

impl Metric for LearningRate {
    type Input = ();
    fn name(&self) -> String {
        "Learning rate".into()
    }
    fn measure(&self, _: (), _: &Context) -> Vec<Tensor> {
        Vec::new()
    }
    fn update(&mut self, _: &[Tensor], ctx: &Context) -> Option<Reading> {
        self.0 = ctx.lr.map(f64::from).or(self.0);
        self.0.map(|value| Reading { value, weight: 1.0 })
    }
    fn value(&self) -> Option<f64> {
        self.0
    }
    fn reset(&mut self) {
        self.0 = None;
    }
    fn state(&self) -> Vec<f64> {
        self.0.into_iter().collect()
    }
    fn load_state(&mut self, state: &[f64]) {
        self.0 = state.first().copied();
    }
}

/// `value` with `digits` decimals, or in scientific notation if that would lose most of them.
pub fn format_float(value: f64, digits: usize) -> String {
    let size = value.abs();
    let small = size > 0.0 && size < 0.1f64.powi(digits as i32 - 1);
    match small || (size >= 1e7 && size.is_finite()) {
        true => format!("{value:.digits$e}"),
        false => format!("{value:.digits$}"),
    }
}

// ---- the metrics of a split ----

/// A metric over outputs of type `O`.
trait Erased<O> {
    fn info(&self) -> Info;
    fn measure(&self, output: &O, ctx: &Context) -> Vec<Tensor>;
    fn update(&mut self, values: &[Tensor], ctx: &Context) -> Option<Reading>;
    fn value(&self) -> Option<f64>;
    fn running(&self) -> Option<f64>;
    fn text(&self) -> Option<String>;
    fn reset(&mut self);
    fn state(&self) -> Vec<f64>;
    fn load_state(&mut self, state: &[f64]);
}

struct Adapted<Me, O>(Me, PhantomData<fn(&O)>);

impl<Me: Metric, O: Adaptor<Me::Input>> Erased<O> for Adapted<Me, O> {
    fn info(&self) -> Info {
        Info {
            name: self.0.name(),
            unit: self.0.unit(),
            higher_is_better: self.0.higher_is_better(),
        }
    }
    fn measure(&self, output: &O, ctx: &Context) -> Vec<Tensor> {
        self.0.measure(output.adapt(), ctx)
    }
    fn update(&mut self, values: &[Tensor], ctx: &Context) -> Option<Reading> {
        self.0.update(values, ctx)
    }
    fn value(&self) -> Option<f64> {
        self.0.value()
    }
    fn running(&self) -> Option<f64> {
        self.0.running()
    }
    fn text(&self) -> Option<String> {
        self.0.text()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn state(&self) -> Vec<f64> {
        self.0.state()
    }
    fn load_state(&mut self, state: &[f64]) {
        self.0.load_state(state);
    }
}

/// A piece of a batch, measured: its context and the tensors of each metric.
type Measured = (Context, Vec<Vec<Tensor>>);
/// The batches measured but not read yet.
type Pending = Vec<(Position, Vec<Measured>)>;

/// The metrics that follow one kind of output, for loops other than [`Training`](crate::Training):
/// [`MetricSet::measure`] after each batch, [`MetricSet::poll`] to report them a few times per
/// second, and at the end of a split [`MetricSet::flush`] and [`MetricSet::finish`].
pub struct MetricSet<O> {
    metrics: Vec<(Arc<str>, Box<dyn Erased<O>>)>,
    pending: Pending,
    read: Instant,
    group: Option<Arc<Group>>,
}

/// Reading makes the device and the program wait for each other, so it is done this often. Short
/// enough for a panel to look alive.
const READ_EVERY: Duration = Duration::from_millis(250);
/// Bounds what stays on the device when batches are very short.
const MAX_PENDING: usize = 512;
/// Among processes, which cannot agree by looking at the clock.
const SHARED_PENDING: usize = 16;

impl<O> Default for MetricSet<O> {
    fn default() -> MetricSet<O> {
        MetricSet::new()
    }
}

impl<O> MetricSet<O> {
    /// Without metrics.
    pub fn new() -> MetricSet<O> {
        MetricSet {
            metrics: Vec::new(),
            pending: Vec::new(),
            read: Instant::now(),
            group: None,
        }
    }

    /// Follows the outputs of all the processes of `group`: each measures its own, and every one
    /// has the same values. They have to call the same methods, after each batch.
    pub fn processes(&mut self, group: &Arc<Group>) {
        self.group = Some(group.clone());
    }

    /// Adds a metric, which takes its input from the output `O`.
    pub fn add<Me: Metric>(&mut self, metric: Me)
    where
        O: Adaptor<Me::Input> + 'static,
    {
        let name = metric.name();
        self.metrics
            .push((name.into(), Box::new(Adapted(metric, PhantomData))));
    }

    /// What each metric is called and how to read it, in the order they were added.
    pub fn infos(&self) -> Vec<Info> {
        self.metrics.iter().map(|m| m.1.info()).collect()
    }

    /// Whether there is a metric of that name.
    pub fn has(&self, name: &str) -> bool {
        self.metrics.iter().any(|m| &*m.0 == name)
    }

    /// Two metrics with one name would share a line of the logs and of the history.
    pub fn check(&self) -> Result<()> {
        for (i, (name, _)) in self.metrics.iter().enumerate() {
            if name.is_empty() || name.contains(['\t', '\n', '\r']) {
                return Err(Error::Config(format!("a metric cannot be called {name:?}")));
            }
            if self.metrics[..i].iter().any(|m| m.0 == *name) {
                return Err(Error::Config(format!("two metrics are called {name:?}")));
            }
        }
        Ok(())
    }

    /// Measures a batch on its devices.
    pub fn measure(&mut self, at: Position, pieces: &[(O, Context)]) {
        if self.metrics.is_empty() {
            return;
        }
        let measured = no_grad(|| {
            let pieces = pieces.iter().map(|(output, ctx)| {
                let of = |m: &(_, Box<dyn Erased<O>>)| -> Vec<Tensor> {
                    // Without their history, which would keep the whole graph of the batch.
                    let tensors = m.1.measure(output, ctx);
                    tensors.iter().map(Tensor::detach).collect()
                };
                (ctx.clone(), self.metrics.iter().map(of).collect())
            });
            pieces.collect()
        });
        self.pending.push((at, measured));
    }

    /// Reads the pending batches if it is time to.
    pub fn poll(&mut self, observers: &mut Observers) -> Result<()> {
        let due = match self.group {
            Some(_) => self.pending.len() >= SHARED_PENDING,
            None => self.read.elapsed() >= READ_EVERY || self.pending.len() >= MAX_PENDING,
        };
        match due {
            true => self.flush(observers),
            false => Ok(()),
        }
    }

    /// Reads every pending batch, updates the metrics and reports them.
    pub fn flush(&mut self, observers: &mut Observers) -> Result<()> {
        let pending = std::mem::take(&mut self.pending);
        let Some((last, _)) = pending.last() else {
            return Ok(());
        };
        let last = last.clone();
        let values = read(&pending);
        let (pending, values) = match &self.group {
            Some(group) => exchange(group, pending, values)?,
            None => (pending, values),
        };
        let mut values = values.into_iter();
        for (at, pieces) in &pending {
            let mut readings: Vec<Vec<Reading>> = vec![Vec::new(); self.metrics.len()];
            for (ctx, tensors) in pieces {
                for (i, own) in tensors.iter().enumerate() {
                    let own: Vec<Tensor> = values.by_ref().take(own.len()).collect();
                    readings[i].extend(self.metrics[i].1.update(&own, ctx));
                }
            }
            let rows = self.metrics.iter().zip(readings);
            let rows = rows.filter_map(|((name, _), readings)| {
                let reading = join(&readings)?;
                Some(BatchRow {
                    epoch: at.epoch,
                    split: at.split.clone(),
                    iteration: at.iteration,
                    step: pieces[0].0.step,
                    metric: name.clone(),
                    value: reading.value,
                    weight: reading.weight,
                })
            });
            observers.emit(&Event::Batch(&rows.collect::<Vec<_>>()))?;
        }
        let running = self.metrics.iter().map(|(name, m)| Running {
            metric: name.clone(),
            value: m.running(),
            text: m.text(),
        });
        let values: Vec<Running> = running.collect();
        self.read = Instant::now();
        observers.emit(&Event::Running {
            at: &last,
            values: &values,
        })
    }

    /// The values over the split, after a [`MetricSet::flush`], and starts again.
    pub fn finish(&mut self, epoch: usize, split: &Split) -> Vec<Row> {
        debug_assert!(self.pending.is_empty());
        let rows = self.metrics.iter_mut().filter_map(|(name, m)| {
            let value = m.value();
            m.reset();
            Some(Row {
                epoch,
                split: split.clone(),
                metric: name.to_string(),
                value: value?,
            })
        });
        rows.collect()
    }

    /// Forgets every batch: an epoch starts.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.metrics.iter_mut().for_each(|m| m.1.reset());
    }

    /// The state of each metric in a line, bit by bit.
    pub fn state(&self) -> String {
        let lines = self.metrics.iter().map(|(name, m)| {
            let bits = m.state();
            let bits: Vec<String> = bits.iter().map(|v| format!("{:x}", v.to_bits())).collect();
            format!("{name}\t{}\n", bits.join(" "))
        });
        lines.collect()
    }

    /// Metrics that the state lacks start afresh, and those that are no longer here are ignored.
    pub fn load_state(&mut self, state: &str) -> Result<()> {
        for line in state.lines() {
            let bad = || Error::Checkpoint(format!("not the state of a metric: {line:?}"));
            let (name, bits) = line.split_once('\t').ok_or_else(bad)?;
            let bits = bits.split_whitespace().map(|b| u64::from_str_radix(b, 16));
            let values: Vec<f64> = bits
                .map(|b| b.map(f64::from_bits))
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| bad())?;
            if let Some((_, m)) = self.metrics.iter_mut().find(|m| &*m.0 == name) {
                m.reset();
                if !values.is_empty() {
                    m.load_state(&values);
                }
            }
        }
        Ok(())
    }
}

/// One reading for a batch, from those of its pieces.
fn join(readings: &[Reading]) -> Option<Reading> {
    if let [one] = readings {
        return Some(*one);
    }
    let mut mean = Mean::default();
    for r in readings {
        mean.update(r.value, r.weight);
    }
    mean.value().map(|value| Reading {
        value,
        weight: mean.weight,
    })
}

/// The pieces of every process for each batch, in order, with their values.
fn exchange(
    group: &Group,
    mut pending: Pending,
    values: Vec<Tensor>,
) -> Result<(Pending, Vec<Tensor>)> {
    let (mut own, mut tensors) = (Vec::new(), BTreeMap::new());
    let mut values = values.into_iter();
    for (b, (_, pieces)) in pending.iter().enumerate() {
        for (ctx, metrics) in pieces {
            let Context { split, epoch, iteration, step, items, lr, seconds } = ctx;
            let lr = lr.map_or("-".into(), |v| v.to_bits().to_string());
            let counts: Vec<String> = metrics.iter().map(|m| m.len().to_string()).collect();
            let seconds = seconds.to_bits();
            let counts = counts.join(",");
            own.push(format!("{b} {epoch} {iteration} {step} {items} {lr} {seconds} {counts} {split}"));
            for t in values.by_ref().take(metrics.iter().map(Vec::len).sum()) {
                tensors.insert(format!("{:08}", tensors.len()), t);
            }
        }
    }
    let lines = group.gather_bytes(own.join("\n").as_bytes())?;
    let all = group.gather_bytes(&io::to_bytes(&tensors)?)?;
    let mut pieces: Vec<Vec<(Measured, Vec<Tensor>)>> = pending.iter().map(|_| Vec::new()).collect();
    for (bytes, lines) in all.iter().zip(&lines) {
        let bad = || Error::Config("the processes of a group follow other metrics or batches".into());
        let mut tensors = io::from_bytes(bytes, &Device::cpu())?.into_values();
        for line in String::from_utf8_lossy(lines).lines() {
            let fields: Vec<&str> = line.splitn(9, ' ').collect();
            let number = |i: usize| fields.get(i).and_then(|f| f.parse::<u64>().ok()).ok_or_else(bad);
            let ctx = Context {
                split: fields.get(8).ok_or_else(bad)?.parse()?,
                epoch: number(1)? as usize,
                iteration: number(2)? as usize,
                step: number(3)? as usize,
                items: number(4)? as usize,
                lr: (fields[5] != "-").then(|| number(5)).transpose()?.map(|v| f32::from_bits(v as u32)),
                seconds: f64::from_bits(number(6)?),
            };
            let of = |count: &str| -> Option<Vec<Tensor>> {
                (0..count.parse().ok()?).map(|_| tensors.next()).collect()
            };
            let metrics: Option<Vec<Vec<Tensor>>> =
                fields[7].split(',').filter(|c| !c.is_empty()).map(of).collect();
            let metrics = metrics.ok_or_else(bad)?;
            let values = metrics.iter().flatten().cloned().collect();
            let batch = pieces.get_mut(number(0)? as usize).ok_or_else(bad)?;
            batch.push(((ctx, metrics), values));
        }
    }
    let mut values = Vec::new();
    for ((_, old), new) in pending.iter_mut().zip(pieces) {
        old.clear();
        for (measured, own) in new {
            old.push(measured);
            values.extend(own);
        }
    }
    Ok((pending, values))
}

/// Every tensor on the CPU, in order.
fn read(pending: &[(Position, Vec<Measured>)]) -> Vec<Tensor> {
    let pieces = pending.iter().flat_map(|p| &p.1);
    let all: Vec<&Tensor> = pieces
        .flat_map(|(_, metrics)| metrics.iter().flatten())
        .collect();
    let mut out: Vec<Tensor> = all.iter().map(|&t| t.clone()).collect();
    let cpu = Device::cpu();
    let mut groups: Vec<(&Device, DType, Vec<usize>)> = Vec::new();
    for (i, t) in all.iter().enumerate().filter(|(_, t)| *t.device() != cpu) {
        match groups
            .iter_mut()
            .find(|g| (g.0, g.1) == (t.device(), t.dtype()))
        {
            Some(group) => group.2.push(i),
            None => groups.push((t.device(), t.dtype(), vec![i])),
        }
    }
    for (_, dtype, own) in groups {
        if !matches!(dtype, DType::F32 | DType::I32) {
            let tensors: Vec<&Tensor> = own.iter().map(|&i| all[i]).collect();
            for (i, t) in own.into_iter().zip(Tensor::read_all(&tensors)) {
                out[i] = t;
            }
            continue;
        }
        // As a single tensor, which takes one copy to the host instead of one for each.
        let flat: Vec<Tensor> = own
            .iter()
            .map(|&i| all[i].reshape(&[all[i].len()]))
            .collect();
        let flat = Tensor::cat(&flat.iter().collect::<Vec<_>>(), 0).to_device(&cpu);
        let mut start = 0;
        for i in own {
            out[i] = flat.narrow(0, start, all[i].len()).reshape(all[i].shape());
            start += all[i].len();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ClassificationOutput;

    #[test]
    fn floats() {
        for (value, want) in [
            (0.0, "0.0000"),
            (0.25, "0.2500"),
            (-3.0, "-3.0000"),
            (0.0001, "1.0000e-4"),
            (-0.0001, "-1.0000e-4"),
            (0.002, "0.0020"),
            (1e9, "1.0000e9"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "inf"),
        ] {
            assert_eq!(format_float(value, 4), want);
        }
    }

    /// A batch read whole and the same one, repeated until it is reduced on the device.
    #[test]
    fn accuracy_is_the_same_by_both_paths() {
        let ctx = Context {
            split: Split::Valid,
            epoch: 1,
            iteration: 1,
            step: 0,
            items: 0,
            lr: None,
            seconds: 0.0,
        };
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        let rows = [
            ([0.0, 1.0, 2.0], 2),
            ([1.0, 1.0, 0.0], 0),
            ([1.0, 1.0, 0.0], 1),
            ([5.0, nan, nan], 1),
            ([nan, 7.0, inf], 0),
            ([-inf, -inf, -inf], 0),
            ([3.0, inf, nan], 1),
        ];
        let accuracy = |copies: usize| {
            let all = || (0..copies).flat_map(|_| rows);
            let n = copies * rows.len();
            let scores = all().flat_map(|r| r.0).collect();
            let input = AccuracyInput {
                logits: Tensor::from_vec(scores, &[copies, rows.len(), 3], &Device::cpu()),
                targets: Tensor::from_i32(
                    all().map(|r| r.1).collect(),
                    &[copies, rows.len()],
                    &Device::cpu(),
                ),
            };
            let mut metric = Accuracy::new();
            let values = metric.measure(input, &ctx);
            assert_eq!(values[0].rank() == 2, 3 * n <= READ_WHOLE);
            metric.update(&values, &ctx).unwrap().value
        };
        assert!((accuracy(1) - 100.0 * 5.0 / 7.0).abs() < 1e-9);
        assert!((accuracy(1000) - accuracy(1)).abs() < 1e-3);
    }

    #[test]
    fn state_continues_the_mean_and_a_metric_without_state_starts_afresh() {
        #[derive(Clone)]
        struct Forgetful(Mean);
        impl Metric for Forgetful {
            type Input = ();
            fn name(&self) -> String {
                "Forgetful".into()
            }
            fn measure(&self, _: (), _: &Context) -> Vec<Tensor> {
                Vec::new()
            }
            fn update(&mut self, _: &[Tensor], ctx: &Context) -> Option<Reading> {
                Some(self.0.update(ctx.iteration as f64, 1.0))
            }
            fn value(&self) -> Option<f64> {
                self.0.value()
            }
            fn reset(&mut self) {
                self.0 = Mean::default();
            }
        }
        let cpu = Device::cpu();
        let make = || {
            let mut set = MetricSet::<ClassificationOutput>::new();
            set.add(Loss::new());
            set.add(Accuracy::new());
            set.add(Forgetful(Mean::default()));
            set
        };
        let batch = |set: &mut MetricSet<ClassificationOutput>, i: usize| {
            let out = ClassificationOutput {
                loss: Tensor::from_vec(vec![0.1 * i as f32], &[], &cpu),
                logits: Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0, 5.0, 5.0], &[3, 2], &cpu),
                targets: Tensor::from_i32(vec![1, i as i32 % 2, 0], &[3], &cpu),
            };
            let at = Position::new(Split::Train, 1, 1, 9);
            let ctx = Context {
                split: Split::Train,
                epoch: 1,
                iteration: i,
                step: i,
                items: 3,
                lr: Some(0.5),
                seconds: 0.0,
            };
            set.measure(at, &[(out, ctx)]);
            set.flush(&mut Observers::default()).unwrap();
        };
        let mut whole = make();
        (1..=3).for_each(|i| batch(&mut whole, i));
        let mut first = make();
        batch(&mut first, 1);
        let mut second = make();
        batch(&mut second, 9);
        second.load_state(&first.state()).unwrap();
        (2..=3).for_each(|i| batch(&mut second, i));
        let want = whole.finish(1, &Split::Train);
        let got = second.finish(1, &Split::Train);
        assert_eq!(got[..2], want[..2]);
        // 1 + 1/3 of the second row hit in even iterations; ties go to the first class.
        assert!((want[1].value - 100.0 * 7.0 / 9.0).abs() < 1e-9, "{want:?}");
        assert_eq!((want[2].value, got[2].value), (2.0, 2.5));
        assert!(second.load_state("Loss\tzz").is_err());
    }
}
