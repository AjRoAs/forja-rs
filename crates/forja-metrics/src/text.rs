//! WER and CER (as jiwer), BLEU (as sacrebleu) and ROUGE-L (as rouge-score).
//!
//! All of them take token ids, `[batch, length]`, or texts through their `add_text`.

use crate::{Statistic, Sum};
use forja::{DType, Tensor};
use std::collections::HashMap;
use std::hash::Hash;

/// Token ids of predictions and references, `[batch, length]`. The lengths may differ.
#[derive(Clone)]
pub struct Tokens {
    /// What the model gives, `[batch, length]`.
    pub predictions: Tensor,
    /// The references, `[batch, length]`.
    pub targets: Tensor,
}

fn reduce(input: Tokens) -> Vec<Tensor> {
    vec![
        input.predictions.to_dtype(DType::I32),
        input.targets.to_dtype(DType::I32),
    ]
}

/// The rows of predictions and references without padding.
fn rows(values: &[Tensor], pad: Option<i32>) -> Vec<(Vec<i32>, Vec<i32>)> {
    let read = |t: &Tensor| -> Vec<Vec<i32>> {
        assert_eq!(t.rank(), 2, "tokens are [batch, length]");
        let (data, length) = (t.to_vec_i32(), t.shape()[1]);
        (0..t.shape()[0])
            .map(|i| {
                let row = data[i * length..][..length].iter();
                row.copied().filter(|&t| Some(t) != pad).collect()
            })
            .collect()
    };
    let (predictions, targets) = (read(&values[0]), read(&values[1]));
    assert_eq!(predictions.len(), targets.len(), "different batch sizes");
    predictions.into_iter().zip(targets).collect()
}

/// Insertions, deletions and substitutions to turn one sequence into the other.
fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let swap = diagonal + usize::from(x != y);
            diagonal = row[j + 1];
            row[j + 1] = swap.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row[b.len()]
}

fn common_subsequence<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row = vec![0; b.len() + 1];
    for x in a {
        let mut diagonal = 0;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = if x == y { diagonal + 1 } else { up.max(row[j]) };
            diagonal = up;
        }
    }
    row[b.len()]
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Unit {
    Word,
    Character,
}

/// Word and character error rate in percent: all the edits over all the units of the references.
/// With tokens, each token is one unit, whatever it stands for.
#[derive(Clone, Debug)]
pub struct ErrorRate {
    unit: Unit,
    pad: Option<i32>,
    /// Edits and length of the references.
    sum: Sum,
}

impl ErrorRate {
    fn new(unit: Unit) -> ErrorRate {
        ErrorRate {
            unit,
            pad: None,
            sum: Sum::default(),
        }
    }
    /// By words.
    pub fn wer() -> ErrorRate {
        ErrorRate::new(Unit::Word)
    }
    /// By characters.
    pub fn cer() -> ErrorRate {
        ErrorRate::new(Unit::Character)
    }
    /// A token to leave out of predictions and references.
    pub fn pad_token(mut self, pad: i32) -> ErrorRate {
        self.pad = Some(pad);
        self
    }

    /// Without any reference unit, the percentage of the insertions, as jiwer.
    fn of(sum: Sum) -> f64 {
        100.0 * sum.sum / sum.weight.max(1.0)
    }

    fn pairs<T: PartialEq>(&mut self, pairs: impl Iterator<Item = (Vec<T>, Vec<T>)>) -> (f64, f64) {
        let mut batch = Sum::default();
        for (prediction, reference) in pairs {
            batch.add(
                edit_distance(&reference, &prediction) as f64,
                reference.len() as f64,
            );
        }
        self.sum.add(batch.sum, batch.weight);
        (ErrorRate::of(batch), batch.weight)
    }

    /// Adds texts, split into words or characters, and returns the value of these.
    pub fn add_text<S: AsRef<str>>(&mut self, predictions: &[S], references: &[S]) -> f64 {
        assert_eq!(predictions.len(), references.len(), "different batch sizes");
        let unit = self.unit;
        let split = |s: &S| -> Vec<String> {
            match unit {
                Unit::Word => s.as_ref().split_whitespace().map(String::from).collect(),
                Unit::Character => s.as_ref().trim().chars().map(String::from).collect(),
            }
        };
        let pairs = predictions.iter().zip(references);
        self.pairs(pairs.map(|(p, r)| (split(p), split(r)))).0
    }
}

impl Statistic for ErrorRate {
    type Input = Tokens;
    fn label(&self) -> String {
        match self.unit {
            Unit::Word => "WER".into(),
            Unit::Character => "CER".into(),
        }
    }
    fn unit_label(&self) -> Option<&'static str> {
        Some("%")
    }
    fn bigger_is_better(&self) -> bool {
        false
    }
    fn reduce(&self, input: Tokens) -> Vec<Tensor> {
        reduce(input)
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let (value, weight) = self.pairs(rows(values, self.pad).into_iter());
        (Some(value), weight)
    }
    fn result(&self) -> Option<f64> {
        (self.sum != Sum::default()).then(|| ErrorRate::of(self.sum))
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

/// What BLEU does with an order of n-grams that has no match.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Smoothing {
    /// The score is 0.
    #[default]
    None,
    /// This count instead of 0: `floor` in sacrebleu.
    Floor(f64),
    /// Half a count for the first such order, a quarter for the next: `exp` in sacrebleu.
    Exponential,
}

#[derive(Clone, Debug, Default)]
struct NGrams {
    matched: Vec<f64>,
    total: Vec<f64>,
    predicted: f64,
    reference: f64,
}

/// Corpus BLEU with one reference per prediction, from 0 to 100.
#[derive(Clone, Debug)]
pub struct Bleu {
    order: usize,
    smoothing: Smoothing,
    pad: Option<i32>,
    counts: NGrams,
}

impl Default for Bleu {
    fn default() -> Bleu {
        Bleu::new(4)
    }
}

impl Bleu {
    /// N-grams of up to `order` tokens; 4 is the usual BLEU.
    pub fn new(order: usize) -> Bleu {
        assert!(order > 0, "BLEU needs n-grams of at least one token");
        Bleu {
            order,
            smoothing: Smoothing::None,
            pad: None,
            counts: NGrams::default(),
        }
    }
    /// What to do when no n-gram of some length matches.
    pub fn smoothing(mut self, smoothing: Smoothing) -> Bleu {
        self.smoothing = smoothing;
        self
    }
    /// A token to leave out of predictions and references.
    pub fn pad_token(mut self, pad: i32) -> Bleu {
        self.pad = Some(pad);
        self
    }

    fn of(&self, counts: &NGrams) -> f64 {
        if counts.predicted == 0.0 || counts.matched.iter().all(|&m| m == 0.0) {
            return 0.0;
        }
        let (mut log, mut halves) = (0.0, 1.0);
        for (&matched, &total) in counts.matched.iter().zip(&counts.total) {
            if total == 0.0 {
                return 0.0;
            }
            let precision = if matched > 0.0 {
                matched / total
            } else {
                match self.smoothing {
                    Smoothing::None => return 0.0,
                    Smoothing::Floor(floor) => floor / total,
                    Smoothing::Exponential => {
                        halves *= 2.0;
                        1.0 / (halves * total)
                    }
                }
            };
            log += precision.ln();
        }
        let brevity = (1.0 - counts.reference / counts.predicted).min(0.0).exp();
        100.0 * brevity * (log / self.order as f64).exp()
    }

    fn pairs<T: Eq + Hash>(&mut self, pairs: impl Iterator<Item = (Vec<T>, Vec<T>)>) -> (f64, f64) {
        let order = self.order;
        let empty = || NGrams {
            matched: vec![0.0; order],
            total: vec![0.0; order],
            ..Default::default()
        };
        let (mut batch, mut sentences) = (empty(), 0.0);
        for (prediction, reference) in pairs {
            sentences += 1.0;
            batch.predicted += prediction.len() as f64;
            batch.reference += reference.len() as f64;
            for n in 1..=order {
                let mut left: HashMap<&[T], usize> = HashMap::new();
                for gram in reference.windows(n) {
                    *left.entry(gram).or_default() += 1;
                }
                for gram in prediction.windows(n) {
                    batch.total[n - 1] += 1.0;
                    if let Some(count) = left.get_mut(gram).filter(|c| **c > 0) {
                        *count -= 1;
                        batch.matched[n - 1] += 1.0;
                    }
                }
            }
        }
        if self.counts.total.is_empty() {
            self.counts = empty();
        }
        let sum = &mut self.counts;
        sum.matched
            .iter_mut()
            .zip(&batch.matched)
            .for_each(|(a, b)| *a += b);
        sum.total
            .iter_mut()
            .zip(&batch.total)
            .for_each(|(a, b)| *a += b);
        sum.predicted += batch.predicted;
        sum.reference += batch.reference;
        (self.of(&batch), sentences)
    }

    /// Adds texts whose words are separated by spaces (`tokenize="none"` in sacrebleu), and returns
    /// the value of these.
    pub fn add_text<S: AsRef<str>>(&mut self, predictions: &[S], references: &[S]) -> f64 {
        assert_eq!(predictions.len(), references.len(), "different batch sizes");
        let pairs = predictions.iter().zip(references);
        let split =
            |s: &S| -> Vec<String> { s.as_ref().split_whitespace().map(String::from).collect() };
        self.pairs(pairs.map(|(p, r)| (split(p), split(r)))).0
    }
}

impl Statistic for Bleu {
    type Input = Tokens;
    fn label(&self) -> String {
        format!("BLEU-{}", self.order)
    }
    fn unit_label(&self) -> Option<&'static str> {
        Some("%")
    }
    fn reduce(&self, input: Tokens) -> Vec<Tensor> {
        reduce(input)
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let (value, weight) = self.pairs(rows(values, self.pad).into_iter());
        (Some(value), weight)
    }
    fn result(&self) -> Option<f64> {
        (!self.counts.total.is_empty()).then(|| self.of(&self.counts))
    }
    fn clear(&mut self) {
        self.counts = NGrams::default();
    }
    fn save(&self) -> Vec<f64> {
        let c = &self.counts;
        let lengths = [c.predicted, c.reference];
        lengths
            .iter()
            .chain(&c.matched)
            .chain(&c.total)
            .copied()
            .collect()
    }
    fn restore(&mut self, state: &[f64]) {
        self.clear();
        if let [predicted, reference, rest @ ..] = state
            && rest.len() == 2 * self.order
        {
            let (matched, total) = rest.split_at(self.order);
            self.counts = NGrams {
                matched: matched.to_vec(),
                total: total.to_vec(),
                predicted: *predicted,
                reference: *reference,
            };
        }
    }
}

/// ROUGE-L: the F-measure of the longest common subsequence of each prediction and its reference,
/// averaged over the sentences, in percent. An empty side scores 0.
#[derive(Clone, Debug, Default)]
pub struct RougeL {
    pad: Option<i32>,
    sum: Sum,
}

impl RougeL {
    /// Every token counts.
    pub fn new() -> RougeL {
        RougeL::default()
    }
    /// A token to leave out of predictions and references.
    pub fn pad_token(mut self, pad: i32) -> RougeL {
        self.pad = Some(pad);
        self
    }

    fn pairs<T: PartialEq>(&mut self, pairs: impl Iterator<Item = (Vec<T>, Vec<T>)>) -> Sum {
        let mut batch = Sum::default();
        for (prediction, reference) in pairs {
            let common = common_subsequence(&prediction, &reference) as f64;
            let units = (prediction.len() + reference.len()) as f64;
            // 2PR / (P + R) with P and R the shares of `common`.
            batch.add(200.0 * common / units.max(1.0), 1.0);
        }
        self.sum.add(batch.sum, batch.weight);
        batch
    }

    /// Adds texts whose words are separated by spaces, and returns the value of these. rouge-score
    /// also lowercases and drops punctuation: do that first if wanted.
    pub fn add_text<S: AsRef<str>>(&mut self, predictions: &[S], references: &[S]) -> Option<f64> {
        assert_eq!(predictions.len(), references.len(), "different batch sizes");
        let pairs = predictions.iter().zip(references);
        let split =
            |s: &S| -> Vec<String> { s.as_ref().split_whitespace().map(String::from).collect() };
        self.pairs(pairs.map(|(p, r)| (split(p), split(r)))).mean()
    }
}

impl Statistic for RougeL {
    type Input = Tokens;
    fn label(&self) -> String {
        "ROUGE-L".into()
    }
    fn unit_label(&self) -> Option<&'static str> {
        Some("%")
    }
    fn reduce(&self, input: Tokens) -> Vec<Tensor> {
        reduce(input)
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let batch = self.pairs(rows(values, self.pad).into_iter());
        (batch.mean(), batch.weight)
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
