//! Measuring a model on data that it does not train on.

use crate::learner::{all_devices, slots};
use crate::metric::MetricSet;
use crate::observer::Observers;
use crate::training::{Source, display};
use crate::{
    Adaptor, Context, Event, FileLogger, History, Interrupter, Metric, Observer, Position, Report,
    Result, Split, Step,
};
use forja::nn::{Module, ModuleExt};
use forja::parallel::DataParallel;
use forja::process::Group;
use forja::{Device, no_grad};
use forja_data::{DataLoader, Shards};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Whether to stop: all the processes do if one was asked to.
pub(crate) fn agree(interrupter: &Interrupter, group: Option<&Group>) -> Result<bool> {
    let own = interrupter.should_stop();
    let Some(group) = group else {
        return Ok(own);
    };
    let any = group.any(own)?;
    if any && !own {
        interrupter.stop("another process of the group stopped");
    }
    Ok(any)
}

/// Runs a split without training. `None` if it was interrupted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate<M, B>(
    model: &mut DataParallel<M>,
    data: &dyn Source<B>,
    metrics: &mut MetricSet<M::Output>,
    mut at: Position,
    step: usize,
    interrupter: &Interrupter,
    observers: &mut Observers,
    group: Option<&Group>,
) -> Result<Option<Vec<crate::Row>>>
where
    M: Step<B> + Sync,
    M::Output: Send,
    B: Send,
{
    model.set_training(false);
    let began = Instant::now();
    observers.emit(&Event::SplitStart(&at))?;
    for batch in data.epoch() {
        if agree(interrupter, group)? {
            metrics.flush(observers)?;
            metrics.reset();
            return Ok(None);
        }
        let (shards, items): (Shards<B>, usize) = batch?;
        let slots = slots(shards);
        let results = model.run(|i, model, _| {
            let (batch, items) = slots[i].lock().unwrap().take()?;
            Some((no_grad(|| model.step(batch)), items))
        });
        at.iteration += 1;
        at.items = items;
        let pieces = all_devices(model, results)?.into_iter().flatten();
        let pieces = pieces.map(|(output, items)| {
            let ctx = Context {
                split: at.split.clone(),
                epoch: at.epoch,
                iteration: at.iteration,
                step,
                items,
                lr: None,
                seconds: began.elapsed().as_secs_f64(),
            };
            (output, ctx)
        });
        metrics.measure(at.clone(), &pieces.collect::<Vec<_>>());
        metrics.poll(observers)?;
    }
    metrics.flush(observers)?;
    let rows = metrics.finish(at.epoch, &at.split);
    observers.emit(&Event::SplitEnd {
        at: &at,
        values: &rows,
        seconds: began.elapsed().as_secs_f64(),
    })?;
    Ok(Some(rows))
}

/// Measures a model on one or several test sets.
///
/// ```no_run
/// # use forja_train::{Evaluator, Learner, Loss, Step, ClassificationOutput};
/// # fn f<M: Step<u32, Output = ClassificationOutput> + Sync>(
/// #     mut learner: Learner<M, forja::optim::AdamW>, easy: forja_data::DataLoader<u8, u32>,
/// #     hard: forja_data::DataLoader<u8, u32>) -> forja_train::Result<()> {
/// let report = Evaluator::new()
///     .directory("runs/mnist")
///     .metric(Loss::new())
///     .run(learner.parallel_mut(), vec![("easy", easy), ("hard", hard)])?;
/// println!("{}", report.history);
/// # Ok(())
/// # }
/// ```
pub struct Evaluator<O> {
    metrics: MetricSet<O>,
    directory: Option<PathBuf>,
    observers: Observers,
    interrupter: Interrupter,
    quiet: bool,
}

impl<O> Default for Evaluator<O> {
    fn default() -> Evaluator<O> {
        Evaluator {
            metrics: MetricSet::new(),
            directory: None,
            observers: Observers::default(),
            interrupter: Interrupter::new(),
            quiet: false,
        }
    }
}

impl<O: Send + 'static> Evaluator<O> {
    /// Without metrics or observers.
    pub fn new() -> Evaluator<O> {
        Evaluator::default()
    }

    /// Writes `tests.tsv` and `test-batches.tsv` there, replacing those of another evaluation.
    pub fn directory(mut self, directory: impl AsRef<Path>) -> Self {
        self.directory = Some(directory.as_ref().into());
        self
    }

    /// Follows a metric.
    pub fn metric<Me: Metric>(mut self, metric: Me) -> Self
    where
        O: Adaptor<Me::Input>,
    {
        self.metrics.add(metric);
        self
    }

    /// Adds something that follows the evaluation.
    pub fn observer(mut self, observer: impl Observer + 'static) -> Self {
        self.observers.0.push(Box::new(observer));
        self
    }

    /// Prints nothing.
    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// The handle to stop the evaluation from elsewhere.
    pub fn interrupter(&self) -> Interrupter {
        self.interrupter.clone()
    }

    /// Runs the test sets, given with their names, and leaves the model in evaluation mode. The
    /// values are those of [`Split::Test`] with epoch 0.
    pub fn run<M, I, B>(
        mut self,
        model: &mut DataParallel<M>,
        tests: Vec<(&str, DataLoader<I, B>)>,
    ) -> Result<Report>
    where
        M: Step<B, Output = O> + Module + Sync,
        I: Send + 'static,
        B: Send + 'static,
    {
        self.metrics.check()?;
        let began = Instant::now();
        let infos = self.metrics.infos();
        let mut history = History::new();
        infos.iter().for_each(|m| history.declare(m.clone()));
        if let Some(directory) = &self.directory {
            self.observers
                .0
                .push(Box::new(FileLogger::tests(directory)));
        }
        if !self.quiet {
            self.observers.0.push(display(&self.interrupter));
        }
        let devices: Vec<Device> = model.devices();
        let parts: Vec<(Device, usize)> = devices.iter().map(|d| (d.clone(), 1)).collect();
        let nowhere = Position::new(Split::Test("".into()), 0, 0, 0);
        self.observers.emit(&Event::Start {
            label: Some("evaluation"),
            at: &nowhere,
            metrics: &infos,
            devices: &devices,
            parameters: model.model().num_params(),
            history: &history,
        })?;
        for (name, loader) in tests {
            let data = loader.shard(&parts);
            let at = Position::new(Split::Test(name.into()), 0, 0, data.epoch_items());
            let rows = evaluate(
                model,
                &data,
                &mut self.metrics,
                at,
                0,
                &self.interrupter,
                &mut self.observers,
                None,
            )?;
            let Some(rows) = rows else { break };
            rows.into_iter().for_each(|r| history.push(r));
        }
        let stopped = self.interrupter.reason();
        let seconds = began.elapsed().as_secs_f64();
        self.observers.emit(&Event::End {
            history: &history,
            seconds,
            stopped: stopped.as_deref(),
        })?;
        Ok(Report {
            history,
            stopped,
            seconds,
        })
    }
}
