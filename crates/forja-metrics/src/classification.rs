//! Metrics of classes, with the definitions of scikit-learn.

use crate::Statistic;
use forja::{DType, Device, Tensor};

/// Scores of the classes and the truth.
///
/// `targets` is either the index of the class, with the shape of `scores` without its last axis, or
/// a matrix of 0 and 1 of the same shape as `scores`, one column per label. A vector of scores
/// with a vector of 0 and 1 is a single label, and so is a single column of scores.
#[derive(Clone)]
pub struct ClassInput {
    /// `[n, classes]`, or `[n]` for a single label.
    pub scores: Tensor,
    /// Indices `[n]`, or 0 and 1 with the shape of `scores`.
    pub targets: Tensor,
}

/// Which classes count as predicted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Decision {
    /// The highest score when targets are indices, and above 0.5 when they are a matrix.
    #[default]
    Auto,
    /// Every score above this.
    Threshold(f32),
    /// The `k` highest scores; ties keep the lower class.
    TopK(usize),
}

/// How the classes become one number.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Average {
    /// The mean of the value of each class.
    #[default]
    Macro,
    /// The value of the counts of all classes together.
    Micro,
}

/// `[n, classes]` scores and `[n, classes]` targets of 0 and 1, plus the rows that count.
struct Prepared {
    scores: Tensor,
    targets: Tensor,
    /// `[n]` of class indices, if the targets were given that way.
    indices: Option<Tensor>,
    /// `[n, 1]` of 0 for the rows to ignore.
    keep: Option<Tensor>,
}

fn prepare(input: ClassInput, ignore: Option<i32>) -> Prepared {
    let ClassInput { scores, targets } = input;
    let scores = scores.to_dtype(DType::F32);
    let shape = scores.shape().to_vec();
    if targets.shape() == shape {
        let classes = if shape.len() < 2 {
            1
        } else {
            shape[shape.len() - 1]
        };
        let n = scores.len() / classes.max(1);
        return Prepared {
            scores: scores.reshape(&[n, classes]),
            targets: targets.reshape(&[n, classes]).to_dtype(DType::F32),
            indices: None,
            keep: None,
        };
    }
    assert!(
        !shape.is_empty() && targets.shape() == &shape[..shape.len() - 1],
        "targets of shape {:?} for scores of shape {shape:?}",
        targets.shape()
    );
    let classes = shape[shape.len() - 1];
    let n = targets.len();
    let mut indices = targets.reshape(&[n]).to_dtype(DType::I32);
    let keep = ignore.map(|ignore| indices.ne(ignore).to_dtype(DType::F32).reshape(&[n, 1]));
    if let Some(keep) = &keep {
        // An ignored index may be out of range, such as -100.
        indices = indices.masked_fill(&keep.reshape(&[n]).eq(0.0), 0.0);
    }
    if classes == 1 {
        // The score of the positive class alone: a target is 0 or 1, not the index of a column.
        return Prepared {
            scores: scores.reshape(&[n, 1]),
            targets: indices.reshape(&[n, 1]).to_dtype(DType::F32),
            indices: None,
            keep,
        };
    }
    Prepared {
        scores: scores.reshape(&[n, classes]),
        targets: indices.one_hot(classes).to_dtype(DType::F32),
        indices: Some(indices),
        keep,
    }
}

/// The `[n, classes]` of 0 and 1 that the decision makes of the scores.
fn predicted(p: &Prepared, decision: Decision) -> Tensor {
    let classes = p.scores.shape()[1];
    let top = |k: usize| {
        assert!(k <= classes, "top {k} of {classes} classes");
        let (_, best) = p.scores.topk(k, -1, true);
        let rows = p.scores.shape()[0];
        let marks = best.one_hot(classes).to_dtype(DType::F32);
        marks.sum_axis(1).reshape(&[rows, classes])
    };
    let above = |t: f32| p.scores.gt(t).to_dtype(DType::F32);
    match decision {
        Decision::Auto if p.indices.is_some() => top(1),
        Decision::Auto => above(0.5),
        Decision::Threshold(t) => above(t),
        Decision::TopK(k) => top(k),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Score {
    Precision,
    Recall,
    FBeta(f64),
    Hamming,
}

/// Precision, recall, F-beta and Hamming score, in percent. A class without predictions (for
/// precision) or without targets (for recall) counts as 0, as `zero_division=0` in scikit-learn.
#[derive(Clone, Debug)]
pub struct ClassScore {
    score: Score,
    decision: Decision,
    average: Average,
    ignore: Option<i32>,
    /// True positives, false positives, false negatives and true negatives of each class.
    counts: Vec<[f64; 4]>,
}

impl ClassScore {
    fn new(score: Score) -> ClassScore {
        ClassScore {
            score,
            decision: Decision::Auto,
            average: Average::Macro,
            ignore: None,
            counts: Vec::new(),
        }
    }
    /// Of what was predicted as a class, the share that is of that class.
    pub fn precision() -> ClassScore {
        ClassScore::new(Score::Precision)
    }
    /// Also called sensitivity.
    pub fn recall() -> ClassScore {
        ClassScore::new(Score::Recall)
    }
    /// The harmonic mean of precision and recall.
    pub fn f1() -> ClassScore {
        ClassScore::f_beta(1.0)
    }
    /// Recall weighs `beta` times as much as precision.
    pub fn f_beta(beta: f64) -> ClassScore {
        assert!(beta >= 0.0, "beta must not be negative");
        ClassScore::new(Score::FBeta(beta))
    }
    /// The share of labels, over all samples and classes, that are right. It takes no average.
    pub fn hamming() -> ClassScore {
        ClassScore::new(Score::Hamming)
    }
    /// Which classes count as predicted.
    pub fn decision(mut self, decision: Decision) -> ClassScore {
        self.decision = decision;
        self
    }
    /// How the values of the classes are joined.
    pub fn average(mut self, average: Average) -> ClassScore {
        self.average = average;
        self
    }
    /// Samples whose target index is this one do not count.
    pub fn ignore_index(mut self, index: i32) -> ClassScore {
        self.ignore = Some(index);
        self
    }

    fn of(&self, counts: &[[f64; 4]]) -> Option<f64> {
        let total: f64 = counts.iter().flatten().sum();
        if total == 0.0 {
            return None;
        }
        let ratio = |a: f64, b: f64| if b == 0.0 { 0.0 } else { a / b };
        let one = |[tp, fp, fn_, _]: [f64; 4]| match self.score {
            Score::Precision => ratio(tp, tp + fp),
            Score::Recall => ratio(tp, tp + fn_),
            Score::FBeta(beta) => {
                let b = beta * beta;
                ratio((1.0 + b) * tp, (1.0 + b) * tp + b * fn_ + fp)
            }
            Score::Hamming => unreachable!("counted over all classes"),
        };
        let sum = counts.iter().fold([0.0; 4], |mut sum, c| {
            (0..4).for_each(|i| sum[i] += c[i]);
            sum
        });
        let value = match (self.score, self.average) {
            (Score::Hamming, _) => (sum[0] + sum[3]) / total,
            (_, Average::Micro) => one(sum),
            (_, Average::Macro) => {
                counts.iter().map(|&c| one(c)).sum::<f64>() / counts.len() as f64
            }
        };
        Some(100.0 * value)
    }
}

impl Statistic for ClassScore {
    type Input = ClassInput;
    fn label(&self) -> String {
        match self.score {
            Score::Precision => "Precision".into(),
            Score::Recall => "Recall".into(),
            Score::FBeta(beta) => format!("F{beta}"),
            Score::Hamming => "Hamming score".into(),
        }
    }
    fn unit_label(&self) -> Option<&'static str> {
        Some("%")
    }
    fn reduce(&self, input: ClassInput) -> Vec<Tensor> {
        let p = prepare(input, self.ignore);
        let mut predicted = predicted(&p, self.decision);
        let mut targets = p.targets.clone();
        if let Some(keep) = &p.keep {
            predicted = &predicted * keep;
            targets = &targets * keep;
        }
        let n = p.scores.shape()[0];
        let classes = p.scores.shape()[1];
        let count = |t: &Tensor| t.to_dtype(DType::I32).sum_axis(0).reshape(&[classes]);
        let tp = count(&(&predicted * &targets));
        let predicted = count(&predicted);
        let positives = count(&targets);
        let rows = match &p.keep {
            Some(keep) => keep.to_dtype(DType::I32).sum().reshape(&[1]),
            None => Tensor::from_i32(vec![n as i32], &[1], tp.device()),
        };
        vec![tp, predicted, positives, rows]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let [tp, predicted, positives] = [0, 1, 2].map(|i| values[i].to_vec_i32());
        let rows = values[3].to_vec_i32()[0] as f64;
        let batch: Vec<[f64; 4]> = (0..tp.len())
            .map(|i| {
                let [tp, pp, p] = [tp[i], predicted[i], positives[i]].map(f64::from);
                [tp, pp - tp, p - tp, rows - pp - p + tp]
            })
            .collect();
        if self.counts.is_empty() {
            self.counts = vec![[0.0; 4]; batch.len()];
        }
        assert_eq!(
            self.counts.len(),
            batch.len(),
            "the number of classes changed"
        );
        for (sum, batch) in self.counts.iter_mut().zip(&batch) {
            (0..4).for_each(|i| sum[i] += batch[i]);
        }
        (self.of(&batch), rows)
    }
    fn result(&self) -> Option<f64> {
        self.of(&self.counts)
    }
    fn clear(&mut self) {
        self.counts.clear();
    }
    fn save(&self) -> Vec<f64> {
        self.counts.iter().flatten().copied().collect()
    }
    fn restore(&mut self, state: &[f64]) {
        self.counts = state
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
    }
}

/// The share of samples whose class is among the `k` highest scores, in percent. Targets are
/// indices. Ties keep the lower class, so `k = 1` is the accuracy of the first highest score.
#[derive(Clone, Debug)]
pub struct TopKAccuracy {
    k: usize,
    ignore: Option<i32>,
    sum: crate::Sum,
}

impl TopKAccuracy {
    /// The share of samples whose class is among the `k` highest scores. Panics if `k` is 0.
    pub fn new(k: usize) -> TopKAccuracy {
        assert!(k > 0, "k must be at least 1");
        TopKAccuracy {
            k,
            ignore: None,
            sum: Default::default(),
        }
    }
    /// Samples whose target is this index do not count.
    pub fn ignore_index(mut self, index: i32) -> TopKAccuracy {
        self.ignore = Some(index);
        self
    }
}

impl Statistic for TopKAccuracy {
    type Input = ClassInput;
    fn label(&self) -> String {
        format!("Top-{} accuracy", self.k)
    }
    fn unit_label(&self) -> Option<&'static str> {
        Some("%")
    }
    fn reduce(&self, input: ClassInput) -> Vec<Tensor> {
        let p = prepare(input, self.ignore);
        assert!(p.indices.is_some(), "top-k accuracy takes class indices");
        let mut hits = &predicted(&p, Decision::TopK(self.k)) * &p.targets;
        let n = p.scores.shape()[0];
        let rows = match &p.keep {
            Some(keep) => {
                hits = &hits * keep;
                keep.to_dtype(DType::I32).sum().reshape(&[1])
            }
            None => Tensor::from_i32(vec![n as i32], &[1], hits.device()),
        };
        vec![hits.to_dtype(DType::I32).sum().reshape(&[1]), rows]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let hits = 100.0 * values[0].to_vec_i32()[0] as f64;
        let rows = values[1].to_vec_i32()[0] as f64;
        self.sum.add(hits, rows);
        ((rows > 0.0).then(|| hits / rows), rows)
    }
    fn result(&self) -> Option<f64> {
        self.sum.mean()
    }
    fn clear(&mut self) {
        self.sum = Default::default();
    }
    fn save(&self) -> Vec<f64> {
        self.sum.save()
    }
    fn restore(&mut self, state: &[f64]) {
        self.sum.restore(state);
    }
}

/// Matthews correlation coefficient. With several columns of scores and indices for targets, the
/// multiclass one; with a single column or a matrix of labels, the binary one over every label.
#[derive(Clone, Debug, Default)]
pub struct Mcc {
    threshold: Option<f32>,
    ignore: Option<i32>,
    /// `confusion[truth * classes + predicted]`.
    confusion: Vec<f64>,
}

impl Mcc {
    /// Matthews' correlation coefficient, over all the classes.
    pub fn new() -> Mcc {
        Mcc::default()
    }
    /// For a binary decision; 0.5 if not given.
    pub fn threshold(mut self, threshold: f32) -> Mcc {
        self.threshold = Some(threshold);
        self
    }
    /// Samples whose target is this index do not count.
    pub fn ignore_index(mut self, index: i32) -> Mcc {
        self.ignore = Some(index);
        self
    }

    fn of(confusion: &[f64]) -> Option<f64> {
        let k = confusion.len().isqrt();
        let n: f64 = confusion.iter().sum();
        if n == 0.0 {
            return None;
        }
        let trace: f64 = (0..k).map(|i| confusion[i * k + i]).sum();
        let truth: Vec<f64> = (0..k)
            .map(|i| confusion[i * k..][..k].iter().sum())
            .collect();
        let predicted: Vec<f64> = (0..k)
            .map(|j| (0..k).map(|i| confusion[i * k + j]).sum())
            .collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let ty = trace * n - dot(&truth, &predicted);
        let yy = n * n - dot(&predicted, &predicted);
        let tt = n * n - dot(&truth, &truth);
        Some(if yy * tt == 0.0 {
            0.0
        } else {
            ty / (yy.sqrt() * tt.sqrt())
        })
    }
}

impl Statistic for Mcc {
    type Input = ClassInput;
    fn label(&self) -> String {
        "MCC".into()
    }
    fn reduce(&self, input: ClassInput) -> Vec<Tensor> {
        let p = prepare(input, self.ignore);
        let classes = p.scores.shape()[1];
        let (truth, predicted, classes) = match &p.indices {
            Some(indices) if classes > 1 => (indices.clone(), p.scores.argmax_axis(-1), classes),
            _ => {
                let decision = Decision::Threshold(self.threshold.unwrap_or(0.5));
                let predicted = predicted(&p, decision);
                (p.targets.clone(), predicted, 2)
            }
        };
        let flat = |t: &Tensor| t.reshape(&[t.len()]).to_dtype(DType::I32);
        let keep = match &p.keep {
            Some(keep) => flat(keep),
            None => Tensor::from_i32(Vec::new(), &[0], p.scores.device()),
        };
        let classes = Tensor::from_i32(vec![classes as i32], &[1], &Device::cpu());
        vec![flat(&truth), flat(&predicted), keep, classes]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let [truth, predicted, keep, classes] = [0, 1, 2, 3].map(|i| values[i].to_vec_i32());
        let k = classes[0] as usize;
        let mut batch = vec![0.0; k * k];
        for (i, (&t, &p)) in truth.iter().zip(&predicted).enumerate() {
            if keep.get(i) != Some(&0) {
                assert!((t as usize) < k, "a target of {t} with {k} classes");
                batch[t as usize * k + p as usize] += 1.0;
            }
        }
        if self.confusion.is_empty() {
            self.confusion = vec![0.0; k * k];
        }
        assert_eq!(self.confusion.len(), k * k, "the number of classes changed");
        self.confusion
            .iter_mut()
            .zip(&batch)
            .for_each(|(a, b)| *a += b);
        (Mcc::of(&batch), batch.iter().sum())
    }
    fn result(&self) -> Option<f64> {
        Mcc::of(&self.confusion)
    }
    fn clear(&mut self) {
        self.confusion.clear();
    }
    fn save(&self) -> Vec<f64> {
        self.confusion.clone()
    }
    fn restore(&mut self, state: &[f64]) {
        self.confusion = state.to_vec();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Area {
    Roc,
    PrecisionRecall,
}

/// Areas under the ROC curve (AUROC) and under the precision-recall curve (average precision, as
/// `average_precision_score` in scikit-learn), in percent. Every score is kept until
/// [`Statistic::clear`]. A class without positives (or, for ROC, without negatives) does not enter
/// the macro average; NaN scores make the result NaN.
#[derive(Clone, Debug)]
pub struct Curve {
    area: Area,
    average: Average,
    ignore: Option<i32>,
    classes: usize,
    /// Row by row.
    scores: Vec<f32>,
    truth: Vec<bool>,
}

impl Curve {
    fn new(area: Area) -> Curve {
        Curve {
            area,
            average: Average::Macro,
            ignore: None,
            classes: 0,
            scores: Vec::new(),
            truth: Vec::new(),
        }
    }
    /// The area under the ROC curve.
    pub fn auroc() -> Curve {
        Curve::new(Area::Roc)
    }
    /// The area under the curve of precision and recall.
    pub fn auc_pr() -> Curve {
        Curve::new(Area::PrecisionRecall)
    }
    /// How the values of the classes are joined.
    pub fn average(mut self, average: Average) -> Curve {
        self.average = average;
        self
    }
    /// Samples whose target is this index do not count.
    pub fn ignore_index(mut self, index: i32) -> Curve {
        self.ignore = Some(index);
        self
    }

    fn area(&self, mut samples: Vec<(f32, bool)>) -> Option<f64> {
        let positives = samples.iter().filter(|s| s.1).count() as f64;
        let negatives = samples.len() as f64 - positives;
        if positives == 0.0 || (self.area == Area::Roc && negatives == 0.0) {
            return None;
        }
        if samples.iter().any(|s| s.0.is_nan()) {
            return Some(f64::NAN);
        }
        // Highest first; -0 and 0 are one threshold.
        samples.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).expect("no NaN"));
        let (mut tp, mut fp, mut area) = (0.0, 0.0, 0.0);
        for group in samples.chunk_by(|a, b| a.0 == b.0) {
            let hits = group.iter().filter(|s| s.1).count() as f64;
            let misses = group.len() as f64 - hits;
            match self.area {
                Area::Roc => area += misses * (tp + 0.5 * hits),
                Area::PrecisionRecall => {
                    area += hits * (tp + hits) / (tp + fp + group.len() as f64);
                }
            }
            tp += hits;
            fp += misses;
        }
        Some(match self.area {
            Area::Roc => area / (positives * negatives),
            Area::PrecisionRecall => area / positives,
        })
    }

    fn of(&self, scores: &[f32], truth: &[bool], classes: usize) -> Option<f64> {
        let all = scores.iter().copied().zip(truth.iter().copied());
        let value = match self.average {
            Average::Micro => self.area(all.collect()),
            Average::Macro => {
                let areas = (0..classes)
                    .filter_map(|c| self.area(all.clone().skip(c).step_by(classes).collect()));
                let (sum, n) = areas.fold((0.0, 0), |(s, n), a| (s + a, n + 1));
                (n > 0).then(|| sum / n as f64)
            }
        };
        value.map(|v| 100.0 * v)
    }
}

impl Statistic for Curve {
    type Input = ClassInput;
    fn label(&self) -> String {
        match self.area {
            Area::Roc => "AUROC".into(),
            Area::PrecisionRecall => "AUC-PR".into(),
        }
    }
    fn unit_label(&self) -> Option<&'static str> {
        Some("%")
    }
    fn reduce(&self, input: ClassInput) -> Vec<Tensor> {
        let p = prepare(input, self.ignore);
        let keep = match &p.keep {
            Some(keep) => keep.reshape(&[keep.len()]).to_dtype(DType::I32),
            None => Tensor::from_i32(Vec::new(), &[0], p.scores.device()),
        };
        vec![p.scores, p.targets.to_dtype(DType::I32), keep]
    }
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64) {
        let [rows, classes] = [values[0].shape()[0], values[0].shape()[1]];
        assert!(
            self.classes == 0 || self.classes == classes,
            "the number of classes changed"
        );
        self.classes = classes;
        let (mut scores, truth, keep) = (
            values[0].to_vec(),
            values[1].to_vec_i32(),
            values[2].to_vec_i32(),
        );
        let mut truth: Vec<bool> = truth.iter().map(|&t| t != 0).collect();
        let mut kept = rows;
        if !keep.is_empty() {
            let mut at = 0;
            scores.retain(|_| {
                at += 1;
                keep[(at - 1) / classes] != 0
            });
            at = 0;
            truth.retain(|_| {
                at += 1;
                keep[(at - 1) / classes] != 0
            });
            kept = scores.len() / classes;
        }
        let batch = self.of(&scores, &truth, classes);
        self.scores.extend(scores);
        self.truth.extend(truth);
        (batch, kept as f64)
    }
    fn result(&self) -> Option<f64> {
        self.of(&self.scores, &self.truth, self.classes)
    }
    fn clear(&mut self) {
        self.classes = 0;
        self.scores.clear();
        self.truth.clear();
    }
    fn slow(&self) -> bool {
        true
    }
    fn save(&self) -> Vec<f64> {
        let mut out = vec![self.classes as f64];
        out.extend(self.scores.iter().map(|&s| f64::from(s)));
        out.extend(self.truth.iter().map(|&t| f64::from(u8::from(t))));
        out
    }
    fn restore(&mut self, state: &[f64]) {
        self.clear();
        if let Some((&classes, rest)) = state.split_first() {
            let (scores, truth) = rest.split_at(rest.len() / 2);
            self.classes = classes as usize;
            self.scores = scores.iter().map(|&s| s as f32).collect();
            self.truth = truth.iter().map(|&t| t != 0.0).collect();
        }
    }
}
