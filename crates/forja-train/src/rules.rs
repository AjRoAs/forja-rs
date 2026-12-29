//! Which checkpoints to keep and when to stop. Rules read the [`History`] and have no state of
//! their own, so a resumed run decides as one that never stopped.

use crate::{History, Split};

/// Which checkpoints to keep. A tuple of rules keeps what any of them keeps.
pub trait Keep: Send {
    /// Whether to keep the checkpoint of `epoch`, now that `last` is the epoch that ended: it is
    /// asked about `last` before saving it, and about each saved epoch before deleting it.
    fn keep(&self, epoch: usize, last: usize, history: &History) -> bool;
    /// The metrics it reads, so that a wrong name is an error before training.
    fn needs(&self) -> Vec<(String, Split)> {
        Vec::new()
    }
}

/// The last `n` epochs.
#[derive(Clone, Copy, Debug)]
pub struct KeepLast(pub usize);

impl Keep for KeepLast {
    fn keep(&self, epoch: usize, last: usize, _: &History) -> bool {
        epoch + self.0 > last
    }
}

/// Every epoch.
#[derive(Clone, Copy, Debug)]
pub struct KeepAll;

impl Keep for KeepAll {
    fn keep(&self, _: usize, _: usize, _: &History) -> bool {
        true
    }
}

/// One epoch out of `n`: `n`, `2n` and so on.
#[derive(Clone, Copy, Debug)]
pub struct KeepEvery(pub usize);

impl Keep for KeepEvery {
    fn keep(&self, epoch: usize, _: usize, _: &History) -> bool {
        epoch.is_multiple_of(self.0.max(1))
    }
}

/// The epoch with the best value of a metric, which itself says whether higher is better.
#[derive(Clone, Debug)]
pub struct KeepBest {
    metric: String,
    split: Split,
}

impl KeepBest {
    /// The best epoch by `metric` on `split`: `KeepBest::new("Loss", Split::Valid)`.
    pub fn new(metric: &str, split: Split) -> KeepBest {
        KeepBest {
            metric: metric.into(),
            split,
        }
    }
}

impl Keep for KeepBest {
    fn keep(&self, epoch: usize, _: usize, history: &History) -> bool {
        history
            .best(&self.metric, &self.split)
            .is_some_and(|b| b.0 == epoch)
    }
    fn needs(&self) -> Vec<(String, Split)> {
        vec![(self.metric.clone(), self.split.clone())]
    }
}

macro_rules! any_of {
    ($($rule:ident)+) => {
        #[allow(non_snake_case)]
        impl<$($rule: Keep),+> Keep for ($($rule,)+) {
            fn keep(&self, epoch: usize, last: usize, history: &History) -> bool {
                let ($($rule,)+) = self;
                $($rule.keep(epoch, last, history))||+
            }
            fn needs(&self) -> Vec<(String, Split)> {
                let ($($rule,)+) = self;
                [$($rule.needs()),+].concat()
            }
        }
    };
}
any_of!(A);
any_of!(A B);
any_of!(A B C);
any_of!(A B C D);

/// When to end the training before its last epoch. Closures `Fn(&History) -> Option<String>`
/// implement it.
pub trait StopRule: Send {
    /// Asked after every epoch: the reason to stop, if there is one.
    fn stop(&self, history: &History) -> Option<String>;
    /// The metrics it reads, so that a wrong name is an error before training.
    fn needs(&self) -> Vec<(String, Split)> {
        Vec::new()
    }
}

impl<F: Fn(&History) -> Option<String> + Send> StopRule for F {
    fn stop(&self, history: &History) -> Option<String> {
        self(history)
    }
}

/// Stops when a metric has not improved on its best value for some epochs.
#[derive(Clone, Debug)]
pub struct NoImprovement {
    metric: String,
    split: Split,
    epochs: usize,
    warmup: usize,
}

impl NoImprovement {
    /// Stops after `epochs` epochs in a row without a better `metric` on `split`.
    pub fn new(metric: &str, split: Split, epochs: usize) -> NoImprovement {
        NoImprovement {
            metric: metric.into(),
            split,
            epochs,
            warmup: 0,
        }
    }
    /// Never stops in the first `epochs`.
    pub fn warmup(mut self, epochs: usize) -> NoImprovement {
        self.warmup = epochs;
        self
    }
}

impl StopRule for NoImprovement {
    fn stop(&self, history: &History) -> Option<String> {
        let (last, _) = history.values(&self.metric, &self.split).next_back()?;
        let best = history.best(&self.metric, &self.split);
        // Only NaN so far: as if the first epoch were the best.
        let since = last - best.map_or(1, |b| b.0);
        if last <= self.warmup || since < self.epochs {
            return None;
        }
        let NoImprovement { metric, split, .. } = self;
        Some(match best {
            Some((epoch, v)) => {
                format!("{metric} ({split}) has not improved on {v} since epoch {epoch}")
            }
            None => format!("{metric} ({split}) is NaN"),
        })
    }
    fn needs(&self) -> Vec<(String, Split)> {
        vec![(self.metric.clone(), self.split.clone())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Info, Row};

    fn histories(values: &[f64]) -> Vec<History> {
        let mut h = History::new();
        h.declare(Info {
            name: "Loss".into(),
            unit: None,
            higher_is_better: false,
        });
        let epochs = values.iter().enumerate();
        let grow = epochs.map(|(i, &value)| {
            h.push(Row {
                epoch: i + 1,
                split: Split::Train,
                metric: "Loss".into(),
                value,
            });
            h.clone()
        });
        grow.collect()
    }

    /// The epochs on disk after each epoch.
    fn saved(rule: impl Keep, values: &[f64]) -> Vec<Vec<usize>> {
        let mut disk: Vec<usize> = Vec::new();
        let steps = histories(values).into_iter().enumerate();
        let steps = steps.map(|(i, h)| {
            disk.push(i + 1);
            disk.retain(|&e| rule.keep(e, i + 1, &h));
            disk.clone()
        });
        steps.collect()
    }

    /// The cases of the tests of Burn's strategies.
    #[test]
    fn keeps_what_burn_keeps() {
        assert_eq!(
            saved(KeepLast(2), &[0.0; 4]),
            [vec![1], vec![1, 2], vec![2, 3], vec![3, 4]]
        );
        let both = (KeepLast(1), KeepLast(2));
        assert_eq!(saved(both, &[0.0; 3]), [vec![1], vec![1, 2], vec![2, 3]]);
        let best = || KeepBest::new("Loss", Split::Train);
        assert_eq!(saved(best(), &[0.75, 0.4, 2.0]), [[1], [2], [2]]);
        let mixed = (KeepLast(1), best());
        assert_eq!(
            saved(mixed, &[0.3, 0.5, 0.4, 0.2]),
            [vec![1], vec![1, 2], vec![1, 3], vec![4]]
        );
        assert_eq!(
            saved(KeepEvery(2), &[0.0; 4]),
            [vec![], vec![2], vec![2], vec![2, 4]]
        );
        assert_eq!(saved(KeepAll, &[0.0; 2]), [vec![1], vec![1, 2]]);
    }

    #[test]
    fn stops_when_burn_stops() {
        let stops = |rule: &NoImprovement, values: &[f64]| -> Vec<bool> {
            histories(values)
                .iter()
                .map(|h| rule.stop(h).is_some())
                .collect()
        };
        let rule = |n| NoImprovement::new("Loss", Split::Train, n);
        assert_eq!(stops(&rule(1), &[0.4, 0.35, 0.3, 0.25]), [false; 4]);
        assert_eq!(
            stops(&rule(2), &[0.75, 0.4, 2.0, 1.5]),
            [false, false, false, true]
        );
        assert_eq!(
            stops(&rule(2).warmup(3), &[0.75; 4]),
            [false, false, false, true]
        );
        assert_eq!(stops(&rule(2), &[0.4; 3]), [false, false, true]);
        assert_eq!(stops(&rule(2), &[f64::NAN; 3]), [false, false, true]);
    }
}
