//! The value of every metric in every epoch.

use crate::{Error, Result, format_float};
use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

/// Which data a value comes from.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Split {
    /// The data that the model learns from.
    Train,
    /// The data that it is checked with after each epoch.
    Valid,
    /// A test set, by name: see [`Evaluator`](crate::Evaluator).
    Test(Arc<str>),
}

/// `train`, `valid` or `test:name`.
impl fmt::Display for Split {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Split::Train => f.pad("train"),
            Split::Valid => f.pad("valid"),
            Split::Test(name) => f.pad(&format!("test:{name}")),
        }
    }
}

impl FromStr for Split {
    type Err = Error;
    fn from_str(s: &str) -> Result<Split> {
        match (s, s.strip_prefix("test:")) {
            ("train", _) => Ok(Split::Train),
            ("valid", _) => Ok(Split::Valid),
            (_, Some(name)) => Ok(Split::Test(name.into())),
            _ => Err(Error::Checkpoint(format!("not a split: {s:?}"))),
        }
    }
}

/// What a metric is called and how to read its values.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    /// The name in tables, logs and rules.
    pub name: String,
    /// The unit of its values, if they have one.
    pub unit: Option<String>,
    /// Whether a higher value is better.
    pub higher_is_better: bool,
}

impl Info {
    /// A value with its unit.
    pub fn format(&self, value: f64) -> String {
        let value = format_float(value, 4);
        match &self.unit {
            Some(unit) => format!("{value} {unit}"),
            None => value,
        }
    }
}

/// The value of a metric over an epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// From 1.
    pub epoch: usize,
    /// Which data it comes from.
    pub split: Split,
    /// The name of the metric.
    pub metric: String,
    /// Its value.
    pub value: f64,
}

/// The value of every metric in every epoch, which [`Training`](crate::Training) keeps, saves with
/// each checkpoint and writes to `epochs.tsv`. Checkpoint and stopping rules decide from it alone,
/// so they decide the same in a resumed run.
///
/// Its `Display` is the summary of the run: a table with the best and last values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct History {
    metrics: Vec<Info>,
    rows: Vec<Row>,
}

const HEADER: &str = "epoch\tsplit\tmetric\tvalue";

impl History {
    /// Without values.
    pub fn new() -> History {
        History::default()
    }

    /// Declares a metric, replacing what was known of one of the same name.
    pub fn declare(&mut self, info: Info) {
        match self.metrics.iter_mut().find(|m| m.name == info.name) {
            Some(old) => *old = info,
            None => self.metrics.push(info),
        }
    }

    /// The metrics, in the order they were added.
    pub fn metrics(&self) -> &[Info] {
        &self.metrics
    }

    /// Every value, in the order they were measured.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Records a value, replacing that of the same epoch, split and metric.
    pub fn push(&mut self, row: Row) {
        let same = |r: &Row| (r.epoch, &r.split, &r.metric) == (row.epoch, &row.split, &row.metric);
        match self.rows.iter().rposition(same) {
            Some(i) => self.rows[i] = row,
            None => self.rows.push(row),
        }
    }

    /// The values of a metric, by epoch.
    pub fn values<'a>(
        &'a self,
        metric: &'a str,
        split: &'a Split,
    ) -> impl DoubleEndedIterator<Item = (usize, f64)> + 'a {
        let own = move |r: &&Row| r.metric == metric && r.split == *split;
        self.rows.iter().filter(own).map(|r| (r.epoch, r.value))
    }

    /// The value of a metric in one epoch, if it was measured.
    pub fn value(&self, metric: &str, split: &Split, epoch: usize) -> Option<f64> {
        let mut values = self.values(metric, split);
        values.find(|v| v.0 == epoch).map(|v| v.1)
    }

    /// The latest value.
    pub fn last(&self, metric: &str, split: &Split) -> Option<f64> {
        self.values(metric, split).next_back().map(|v| v.1)
    }

    /// The epoch with the best value, the first of them if several share it, and the value. NaN is
    /// never the best.
    pub fn best(&self, metric: &str, split: &Split) -> Option<(usize, f64)> {
        let higher = self
            .metrics
            .iter()
            .find(|m| m.name == metric)?
            .higher_is_better;
        self.extreme(metric, split, higher)
    }

    fn extreme(&self, metric: &str, split: &Split, highest: bool) -> Option<(usize, f64)> {
        let values = self.values(metric, split).filter(|v| !v.1.is_nan());
        values.reduce(|best, v| match highest {
            true if v.1 > best.1 => v,
            false if v.1 < best.1 => v,
            _ => best,
        })
    }

    /// Epochs with some value.
    pub fn epochs(&self) -> usize {
        self.rows.iter().map(|r| r.epoch).max().unwrap_or(0)
    }

    /// The text of `epochs.tsv`, which [`str::parse`] reads back exactly.
    pub fn to_tsv(&self) -> String {
        use fmt::Write;
        let mut out = String::new();
        for m in &self.metrics {
            let best = if m.higher_is_better {
                "higher"
            } else {
                "lower"
            };
            let unit = m.unit.as_deref().unwrap_or("");
            let _ = writeln!(out, "# {}\t{best}\t{unit}", m.name);
        }
        let _ = writeln!(out, "{HEADER}");
        for r in &self.rows {
            let _ = writeln!(out, "{}", r.to_tsv());
        }
        out
    }

    /// Reads the history that a run left in its folder. Fails if there is none.
    pub fn read(directory: impl AsRef<Path>) -> Result<History> {
        std::fs::read_to_string(directory.as_ref().join("epochs.tsv"))?.parse()
    }
}

impl Row {
    pub(crate) fn to_tsv(&self) -> String {
        let Row {
            epoch,
            split,
            metric,
            value,
        } = self;
        format!("{epoch}\t{split}\t{metric}\t{value}")
    }
}

impl FromStr for History {
    type Err = Error;
    fn from_str(s: &str) -> Result<History> {
        let mut out = History::new();
        for line in s.lines().filter(|l| *l != HEADER) {
            let bad = || Error::Checkpoint(format!("not a line of a history: {line:?}"));
            if let Some(metric) = line.strip_prefix("# ") {
                let fields: Vec<&str> = metric.split('\t').collect();
                let [name, best @ ("higher" | "lower"), unit] = fields[..] else {
                    return Err(bad());
                };
                out.declare(Info {
                    name: name.into(),
                    unit: (!unit.is_empty()).then(|| unit.into()),
                    higher_is_better: best == "higher",
                });
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            let [epoch, split, metric, value] = fields[..] else {
                return Err(bad());
            };
            out.push(Row {
                epoch: epoch.parse().map_err(|_| bad())?,
                split: split.parse()?,
                metric: metric.into(),
                value: value.parse().map_err(|_| bad())?,
            });
        }
        Ok(out)
    }
}

impl fmt::Display for History {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut splits: Vec<&Split> = Vec::new();
        for r in &self.rows {
            if !splits.contains(&&r.split) {
                splits.push(&r.split);
            }
        }
        let head = [
            "Split", "Metric", "Lowest", "Epoch", "Highest", "Epoch", "Last",
        ];
        let mut table = vec![head.map(String::from)];
        for split in splits {
            for m in &self.metrics {
                let Some(last) = self.last(&m.name, split) else {
                    continue;
                };
                let cell = |highest| match self.extreme(&m.name, split, highest) {
                    Some((epoch, v)) => [m.format(v), epoch.to_string()],
                    None => ["NaN".into(), "-".into()],
                };
                let ([low, low_at], [high, high_at]) = (cell(false), cell(true));
                let (split, name) = (split.to_string(), m.name.clone());
                table.push([split, name, low, low_at, high, high_at, m.format(last)]);
            }
        }
        let widths: Vec<usize> = (0..head.len())
            .map(|c| {
                table
                    .iter()
                    .map(|r| r[c].chars().count())
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        for (i, row) in table.iter().enumerate() {
            let cells = row
                .iter()
                .zip(&widths)
                .enumerate()
                .map(|(c, (cell, &w))| match c {
                    0 | 1 => format!("{cell:<w$}"),
                    _ => format!("{cell:>w$}"),
                });
            writeln!(f, "{}", cells.collect::<Vec<_>>().join("  ").trim_end())?;
            if i == 0 {
                writeln!(
                    f,
                    "{}",
                    "-".repeat(widths.iter().sum::<usize>() + 2 * (head.len() - 1))
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(epoch: usize, split: Split, value: f64) -> Row {
        Row {
            epoch,
            split,
            metric: "Loss".into(),
            value,
        }
    }

    fn history(values: &[f64]) -> History {
        let mut h = History::new();
        h.declare(Info {
            name: "Loss".into(),
            unit: None,
            higher_is_better: false,
        });
        for (i, v) in values.iter().enumerate() {
            h.push(row(i + 1, Split::Valid, *v));
        }
        h
    }

    #[test]
    fn best_is_the_first_of_the_lowest_and_never_nan() {
        let h = history(&[f64::NAN, 0.5, 0.1 + 0.2, 0.3, 0.3, f64::NAN]);
        assert_eq!(h.best("Loss", &Split::Valid), Some((4, 0.3)));
        assert!(h.last("Loss", &Split::Valid).unwrap().is_nan());
        assert_eq!(h.best("Loss", &Split::Train), None);
        assert_eq!(history(&[f64::NAN]).best("Loss", &Split::Valid), None);
        assert_eq!(
            history(&[f64::INFINITY]).best("Loss", &Split::Valid),
            Some((1, f64::INFINITY))
        );
    }

    #[test]
    fn text_keeps_every_bit() {
        let mut h = history(&[0.1 + 0.2, 1e-300, f64::MIN_POSITIVE / 4.0, f64::INFINITY]);
        h.declare(Info {
            name: "Acierto top 5".into(),
            unit: Some("%".into()),
            higher_is_better: true,
        });
        h.push(row(4, Split::Test("fuera de casa".into()), -0.0));
        assert_eq!(h.to_tsv().parse::<History>().unwrap(), h);
        assert!("1\tvalid\tLoss".parse::<History>().is_err());
        assert!("1\tother\tLoss\t3".parse::<History>().is_err());
    }

    #[test]
    fn a_repeated_value_replaces_the_old_one() {
        let mut h = history(&[3.0, 2.0]);
        h.push(row(1, Split::Valid, 1.0));
        assert_eq!(h.rows().len(), 2);
        assert_eq!(h.value("Loss", &Split::Valid, 1), Some(1.0));
    }
}
