//! MAE, MSE, R² and perplexity.

use crate::{Pair, Statistic, Sum};
use forja::{DType, Tensor};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Error {
    Absolute,
    Squared,
}

/// Mean absolute and mean squared error over every element.
#[derive(Clone, Debug)]
pub struct MeanError {
    error: Error,
    sum: Sum,
}

impl MeanError {
    /// The mean absolute error.
    pub fn mae() -> MeanError {
        MeanError {
            error: Error::Absolute,
            sum: Sum::default(),
        }
    }
    /// The mean squared error.
    pub fn mse() -> MeanError {
        MeanError {
            error: Error::Squared,
            sum: Sum::default(),
        }
    }
}

impl Statistic for MeanError {
    type Input = Pair;
    fn label(&self) -> String {
        match self.error {
            Error::Absolute => "MAE".into(),
            Error::Squared => "MSE".into(),
        }
    }
    fn bigger_is_better(&self) -> bool {
        false
    }
    fn reduce(&self, input: Pair) -> Vec<Tensor> {
        input.check();
        let difference =
            &input.predictions.to_dtype(DType::F32) - &input.targets.to_dtype(DType::F32);
        let error = match self.error {
            Error::Absolute => difference.abs(),
            Error::Squared => &difference * &difference,
        };
        let n = difference.len() as i32;
        let n = Tensor::from_i32(vec![n], &[1], error.device());
        vec![error.sum().reshape(&[1]), n]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let sum = values[0].to_vec_f64()[0];
        let n = values[1].to_vec_i32()[0] as f64;
        self.sum.add(sum, n);
        ((n > 0.0).then(|| sum / n), n)
    }
    fn result(&self) -> Option<f64> {
        self.sum.mean()
    }
    fn clear(&mut self) {
        self.sum = Sum::default();
    }
    fn save(&self) -> Vec<f64> {
        self.sum.save()
    }
    fn restore(&mut self, state: &[f64]) {
        self.sum.restore(state);
    }
}

/// Mean, total sum of squares and residual sum of squares of one output.
#[derive(Clone, Copy, Debug, Default)]
struct Column {
    mean: f64,
    total: f64,
    residual: f64,
}

/// Coefficient of determination, the mean over the outputs (`uniform_average` in scikit-learn): a
/// vector is one output, and in `[n, ..]` every position past the first axis is one. A constant
/// output scores 1 if it is predicted exactly and 0 if not. `None` with fewer than two samples.
///
/// The sums are made on the host in `f64`, so that an offset in the data costs no digits.
#[derive(Clone, Debug, Default)]
pub struct R2Score {
    rows: f64,
    columns: Vec<Column>,
}

impl R2Score {
    /// The coefficient of determination: 1 is perfect, and 0 what always giving the mean gets.
    pub fn new() -> R2Score {
        R2Score::default()
    }

    fn of(rows: f64, columns: &[Column]) -> Option<f64> {
        let one = |c: &Column| match (c.total == 0.0, c.residual == 0.0) {
            (false, _) => 1.0 - c.residual / c.total,
            (true, exact) => f64::from(u8::from(exact)),
        };
        (rows >= 2.0).then(|| columns.iter().map(one).sum::<f64>() / columns.len() as f64)
    }

    fn merge(&mut self, rows: f64, columns: &[Column]) {
        if self.columns.is_empty() {
            (self.rows, self.columns) = (rows, columns.to_vec());
            return;
        }
        assert_eq!(
            self.columns.len(),
            columns.len(),
            "the number of outputs changed"
        );
        let all = self.rows + rows;
        for (sum, batch) in self.columns.iter_mut().zip(columns) {
            let delta = batch.mean - sum.mean;
            sum.mean += delta * rows / all;
            sum.total += batch.total + delta * delta * self.rows * rows / all;
            sum.residual += batch.residual;
        }
        self.rows = all;
    }
}

impl Statistic for R2Score {
    type Input = Pair;
    fn label(&self) -> String {
        "R2".into()
    }
    fn reduce(&self, input: Pair) -> Vec<Tensor> {
        input.check();
        vec![input.predictions, input.targets]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let rows = values[1].shape().first().copied().unwrap_or(1);
        if rows == 0 {
            return (None, 0.0);
        }
        let outputs = values[1].len() / rows;
        let (predicted, truth) = (values[0].to_vec_f64(), values[1].to_vec_f64());
        let columns: Vec<Column> = (0..outputs)
            .map(|c| {
                let truth = || truth.iter().skip(c).step_by(outputs);
                let mean = truth().sum::<f64>() / rows as f64;
                let predicted = predicted.iter().skip(c).step_by(outputs);
                Column {
                    mean,
                    total: truth().map(|t| (t - mean) * (t - mean)).sum(),
                    residual: truth().zip(predicted).map(|(t, p)| (t - p) * (t - p)).sum(),
                }
            })
            .collect();
        let rows = rows as f64;
        self.merge(rows, &columns);
        (R2Score::of(rows, &columns), rows)
    }
    fn result(&self) -> Option<f64> {
        R2Score::of(self.rows, &self.columns)
    }
    fn clear(&mut self) {
        *self = R2Score::default();
    }
    fn save(&self) -> Vec<f64> {
        let columns = self
            .columns
            .iter()
            .flat_map(|c| [c.mean, c.total, c.residual]);
        [self.rows].into_iter().chain(columns).collect()
    }
    fn restore(&mut self, state: &[f64]) {
        self.clear();
        if let Some((&rows, rest)) = state.split_first() {
            self.rows = rows;
            self.columns = rest
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| Column {
                    mean: c[0],
                    total: c[1],
                    residual: c[2],
                })
                .collect();
        }
    }
}

/// Logits, `[.., vocabulary]`, and the index of the right token, without their last axis.
#[derive(Clone)]
pub struct Logits {
    /// `[.., vocabulary]`.
    pub logits: Tensor,
    /// The index of the right token, `[..]`.
    pub targets: Tensor,
}

/// `exp` of the mean negative log-likelihood of the targets.
#[derive(Clone, Debug, Default)]
pub struct Perplexity {
    ignore: Option<i32>,
    /// Sum of the negative log-likelihood and number of tokens.
    sum: Sum,
}

impl Perplexity {
    /// Every token counts.
    pub fn new() -> Perplexity {
        Perplexity::default()
    }
    /// Tokens whose target is this index, such as padding, do not count.
    pub fn ignore_index(mut self, index: i32) -> Perplexity {
        self.ignore = Some(index);
        self
    }
}

impl Statistic for Perplexity {
    type Input = Logits;
    fn label(&self) -> String {
        "Perplexity".into()
    }
    fn bigger_is_better(&self) -> bool {
        false
    }
    fn reduce(&self, input: Logits) -> Vec<Tensor> {
        let Logits {
            logits: scores,
            targets,
        } = input;
        let classes = *scores
            .shape()
            .last()
            .expect("scores with an axis of classes");
        let n = targets.len();
        assert_eq!(
            scores.len(),
            n * classes,
            "one target for each row of scores"
        );
        let log = scores
            .reshape(&[n, classes])
            .to_dtype(DType::F32)
            .log_softmax(-1);
        let mut targets = targets.reshape(&[n, 1]).to_dtype(DType::I32);
        let keep = self.ignore.map(|ignore| targets.ne(ignore));
        if let Some(keep) = &keep {
            targets = targets.masked_fill(&keep.eq(0), 0.0);
        }
        let mut picked = log.take_along_axis(1, &targets);
        let tokens = match &keep {
            // Not a product with 0, which a log of -inf would turn into NaN.
            Some(keep) => {
                picked = picked.masked_fill(&keep.eq(0), 0.0);
                keep.to_dtype(DType::I32).sum().reshape(&[1])
            }
            None => Tensor::from_i32(vec![n as i32], &[1], picked.device()),
        };
        vec![picked.sum().reshape(&[1]), tokens]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let nll = -values[0].to_vec_f64()[0];
        let tokens = values[1].to_vec_i32()[0] as f64;
        self.sum.add(nll, tokens);
        ((tokens > 0.0).then(|| (nll / tokens).exp()), tokens)
    }
    fn result(&self) -> Option<f64> {
        self.sum.mean().map(f64::exp)
    }
    fn clear(&mut self) {
        self.sum = Sum::default();
    }
    fn save(&self) -> Vec<f64> {
        self.sum.save()
    }
    fn restore(&mut self, state: &[f64]) {
        self.sum.restore(state);
    }
}
