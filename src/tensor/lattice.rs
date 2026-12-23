//! CTC and RNN-T: minus the logarithm of the summed probability of every alignment.
//!
//! Only a few of the probabilities matter, those of the labels and of the blank. The device picks
//! them, and the recurrences run on the host, in `f64` and one thread per sequence: they are chains
//! of small dependent steps, which a GPU would have to launch one by one. The same pass finds the
//! gradient, so the graph holds one operation instead of one for every time step.

use super::*;
use rayon::prelude::*;

/// A probability `m * 2^(512 k)`, with `m` between 2^-256 and 2^256, or 0 with `k = -inf`. The
/// product of thousands of them does not underflow, as it would in `f64`, and adding two takes no
/// `exp` and `ln`, as it would with their logarithms.
#[derive(Clone, Copy)]
struct Wide {
    m: f64,
    k: f64,
}

/// 2^512, 2^256 and their inverses.
const UP: f64 = f64::from_bits((1023 + 512) << 52);
const HIGH: f64 = f64::from_bits((1023 + 256) << 52);
const DOWN: f64 = 1.0 / UP;
const LOW: f64 = 1.0 / HIGH;
/// `ln(2^512)`.
const STEP: f64 = 512.0 * std::f64::consts::LN_2;

impl Wide {
    const ZERO: Wide = Wide {
        m: 0.0,
        k: f64::NEG_INFINITY,
    };
    const ONE: Wide = Wide { m: 1.0, k: 0.0 };

    /// `e^v`. NaN and infinity give NaN, which every operation keeps.
    fn exp(v: f64) -> Wide {
        // Nearly always, and rounding is a call to a function.
        if v.abs() < 0.5 * STEP {
            return Wide { m: v.exp(), k: 0.0 };
        }
        if v == f64::NEG_INFINITY {
            return Wide::ZERO;
        }
        let k = (v / STEP).round();
        Wide {
            m: (v - k * STEP).exp(),
            k,
        }
    }
    fn ln(self) -> f64 {
        self.k * STEP + self.m.ln()
    }
    #[inline(always)]
    fn plus(self, other: Wide) -> Wide {
        let (a, b) = if self.k >= other.k {
            (self, other)
        } else {
            (other, self)
        };
        let scale = if b.k == a.k {
            1.0
        } else if b.k == a.k - 1.0 {
            DOWN
        } else {
            0.0
        };
        Wide {
            m: a.m + b.m * scale,
            k: a.k,
        }
    }
    #[inline(always)]
    fn times(self, other: Wide) -> Wide {
        let (m, k) = (self.m * other.m, self.k + other.k);
        if m < LOW {
            Wide {
                m: m * UP,
                k: k - 1.0,
            }
        } else if m >= HIGH {
            Wide {
                m: m * DOWN,
                k: k + 1.0,
            }
        } else {
            Wide { m, k }
        }
    }
    /// `self * other / total`, which is at most 1.
    #[inline(always)]
    fn share(self, other: Wide, total: Wide) -> f64 {
        let ratio = self.m * other.m / total.m;
        let k = self.k + other.k - total.k;
        if k == 0.0 {
            ratio
        } else if k == -1.0 {
            ratio * DOWN
        } else if k == 1.0 {
            ratio * UP
        } else {
            0.0
        }
    }
}

/// The labels of a batch, checked.
fn check(
    targets: &[&[u32]],
    lengths: &[usize],
    batch: usize,
    time: usize,
    classes: usize,
    blank: usize,
) {
    assert!(
        blank < classes,
        "blank {blank} is not one of {classes} classes"
    );
    assert_eq!(
        (lengths.len(), targets.len()),
        (batch, batch),
        "a length and a target per sequence"
    );
    for (i, (&n, labels)) in lengths.iter().zip(targets).enumerate() {
        assert!(n <= time, "sequence {i} has {n} steps of {time}");
        for &l in *labels {
            assert!(
                (l as usize) < classes,
                "label {l} of sequence {i} is not one of {classes} classes"
            );
            assert!(
                l as usize != blank,
                "sequence {i} has the blank among its labels"
            );
        }
    }
}

/// The losses `[batch]` of `x`, of which `at` picks the values that matter, as many for each
/// sequence. `solve` gives the loss of one sequence from its values and, if there is somewhere to
/// write it, the gradient of each, which stays 0 if the loss is infinite. `spread` makes the
/// gradient of `x` from those of the values, a row per sequence.
fn losses(
    x: &Tensor,
    batch: usize,
    at: Vec<u32>,
    zero_infinity: bool,
    solve: impl Fn(usize, &[f64], Option<&mut [f64]>) -> f64 + Sync,
    spread: impl Fn(&Tensor) -> Tensor + Send + Sync + 'static,
) -> Tensor {
    assert!(
        u32::try_from(x.len()).is_ok(),
        "{:?} has too many elements",
        x.shape()
    );
    if batch == 0 {
        return Tensor::zeros(&[0], x.device()).to_dtype(x.dtype());
    }
    let each = at.len() / batch;
    let values = match x.as_slice() {
        Some(x) => at.iter().map(|&i| f64::from(x[i as usize])).collect(),
        None => x.detach().take(&at).to_vec_f64(),
    };
    drop(at);
    let tracked = x.0.requires_grad && !NO_GRAD.get();
    let mut grads = vec![0.0; if tracked { values.len() } else { 0 }];
    let mut found = vec![0.0; batch];
    let row = |i: usize| &values[i * each..][..each];
    let solve = |i: usize, mut grad: Option<&mut [f64]>| {
        let loss = solve(i, row(i), grad.as_deref_mut());
        let lost = !loss.is_finite() && !(zero_infinity && loss == f64::INFINITY);
        if let Some(grad) = grad.filter(|_| lost) {
            grad.fill(f64::NAN);
        }
        if lost || loss.is_finite() { loss } else { 0.0 }
    };
    if tracked && each > 0 {
        let rows = found
            .par_iter_mut()
            .zip(grads.par_chunks_mut(each))
            .enumerate();
        rows.for_each(|(i, (loss, grad))| *loss = solve(i, Some(grad)));
    } else {
        let rows = found.par_iter_mut().enumerate();
        rows.for_each(|(i, loss)| *loss = solve(i, None));
    }
    let y = x.constants(&found, &[batch]);
    Tensor::typed_op(
        y.0.buf.clone(),
        vec![batch],
        y.dtype(),
        &[x],
        move |_, _, g| {
            let grads = g.constants(&grads, &[batch, each]);
            vec![Some(spread(&(&grads * &g.reshape(&[batch, 1]))))]
        },
    )
}

/// Connectionist temporal classification (Graves and others, 2006): for each step a label or a
/// blank, where repeated labels merge unless a blank separates them.
///
/// ```
/// use forja::{Device, Tensor, loss::Ctc};
/// // Two steps, one sequence, three classes, of which 0 is the blank.
/// let log_p = Tensor::zeros(&[2, 1, 3], &Device::cpu()).requires_grad().log_softmax(2);
/// // "11", "01" and "10" of the 9 alignments give the label 1.
/// let loss = Ctc::default().forward(&log_p, &[2], &[&[1]]);
/// assert!((loss.item() - 3f32.ln()).abs() < 1e-6);
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Ctc {
    /// The class that stands for no label.
    pub blank: usize,
    /// Gives loss and gradient 0 to sequences too short for their labels, instead of infinity and
    /// NaN.
    pub zero_infinity: bool,
    /// The mean divides every loss by the number of its labels first, as PyTorch does.
    pub reduction: Reduction,
}

impl Ctc {
    /// Of the logarithms of probabilities `[time, batch, classes]`, of which sequence `i` has
    /// `lengths[i]` steps, against its labels `targets[i]`. The host reads the values it needs.
    pub fn forward<L: AsRef<[u32]>>(
        &self,
        log_p: &Tensor,
        lengths: &[usize],
        targets: &[L],
    ) -> Tensor {
        let &[time, batch, classes] = log_p.shape() else {
            panic!("expected [time, batch, classes], got {:?}", log_p.shape())
        };
        let targets: Vec<&[u32]> = targets.iter().map(AsRef::as_ref).collect();
        check(&targets, lengths, batch, time, classes, self.blank);
        // The blank and then the labels, with blanks up to the longest.
        let width = 1 + targets.iter().map(|t| t.len()).max().unwrap_or(0);
        let class = |i: usize, k: usize| match k {
            0 => self.blank as u32,
            _ => targets[i].get(k - 1).copied().unwrap_or(self.blank as u32),
        };
        let rows: Vec<u32> = (0..batch)
            .flat_map(|i| (0..width).map(move |k| (i, k)))
            .map(|(i, k)| (i * classes) as u32 + class(i, k))
            .collect();
        let at = rows
            .iter()
            .flat_map(|&r| (0..time).map(move |t| (t * batch * classes) as u32 + r))
            .collect();
        let solve = |i: usize, v: &[f64], grad: Option<&mut [f64]>| {
            ctc(v, time, lengths[i], targets[i], grad)
        };
        let spread = move |g: &Tensor| {
            g.reshape(&[batch * width, time])
                .select_add_rows(&rows, batch * classes)
                .reshape(&[batch, classes, time])
                .permute(&[2, 0, 1])
        };
        let loss = losses(
            &log_p.to_float(),
            batch,
            at,
            self.zero_infinity,
            solve,
            spread,
        );
        if self.reduction != Reduction::Mean {
            return self.reduction.apply(&loss);
        }
        let share: Vec<f64> = targets
            .iter()
            .map(|t| 1.0 / t.len().max(1) as f64)
            .collect();
        (&loss * &loss.constants(&share, &[batch])).mean()
    }
}

/// The loss of one sequence of `steps`. `v` holds a row of `time` values for the blank and one for
/// each label; `grad` has its shape and comes with zeros.
fn ctc(v: &[f64], time: usize, steps: usize, labels: &[u32], grad: Option<&mut [f64]>) -> f64 {
    if steps == 0 {
        return if labels.is_empty() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    // State 2k is the blank before label k, and 2k + 1 is label k.
    let states = 2 * labels.len() + 1;
    let row = |s: usize| if s.is_multiple_of(2) { 0 } else { s / 2 + 1 };
    // Whether the blank between two labels can be left out, coming from state s - 2 to s.
    let skips: Vec<bool> = (0..states)
        .map(|s| s % 2 == 1 && s >= 3 && labels[s / 2] != labels[s / 2 - 1])
        .collect();
    // The states that the start reaches in t steps and from which the end can still be reached.
    let alive = |t: usize| {
        (
            states.saturating_sub(2 * (steps - t)),
            states.min(2 * t + 2),
        )
    };

    // Without a gradient two rows are enough.
    let kept = if grad.is_some() { steps } else { 2 };
    let width = labels.len() + 1;
    let mut p = vec![Wide::ZERO; kept * width];
    let mut alpha = vec![Wide::ZERO; kept * states];
    let mut before = vec![Wide::ZERO; states];
    for t in 0..steps {
        let p = &mut p[t % kept * width..][..width];
        p.iter_mut()
            .enumerate()
            .for_each(|(k, p)| *p = Wide::exp(v[k * time + t]));
        let now = &mut alpha[t % kept * states..][..states];
        now.fill(Wide::ZERO);
        let (from, to) = alive(t);
        for s in from..to {
            let mut sum = if t == 0 { Wide::ONE } else { before[s] };
            if t > 0 && s >= 1 {
                sum = sum.plus(before[s - 1]);
            }
            if t > 0 && skips[s] {
                sum = sum.plus(before[s - 2]);
            }
            now[s] = sum.times(p[row(s)]);
        }
        before.copy_from_slice(now);
    }
    let ends = &before[states.saturating_sub(2)..];
    let total = ends.iter().fold(Wide::ZERO, |sum, &end| sum.plus(end));
    let loss = -total.ln();
    let Some(grad) = grad.filter(|_| loss != f64::INFINITY) else {
        return loss;
    };

    // `beta` is what follows a state, without its own probability.
    let mut beta = vec![Wide::ZERO; states];
    beta[states.saturating_sub(2)..].fill(Wide::ONE);
    let mut after = vec![Wide::ZERO; states];
    for t in (0..steps).rev() {
        let (from, to) = alive(t);
        for s in from..to {
            grad[row(s) * time + t] -= alpha[t * states + s].share(beta[s], total);
        }
        if t == 0 {
            break;
        }
        // `after` counts the probability of step t.
        let p = &p[t * width..][..width];
        after.fill(Wide::ZERO);
        for s in from..to {
            after[s] = beta[s].times(p[row(s)]);
        }
        beta.fill(Wide::ZERO);
        let (from, to) = alive(t - 1);
        for s in from..to {
            let mut sum = after[s];
            if s + 1 < states {
                sum = sum.plus(after[s + 1]);
            }
            if s + 2 < states && skips[s + 2] {
                sum = sum.plus(after[s + 2]);
            }
            beta[s] = sum;
        }
    }
    loss
}

/// The transducer loss (Graves, 2012): at each step any number of labels and then a blank, which
/// moves on to the next step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rnnt {
    /// The class that moves on to the next step.
    pub blank: usize,
    /// Whether the input already is the logarithm of probabilities, instead of logits.
    pub log_probs: bool,
    pub reduction: Reduction,
}

impl Rnnt {
    /// Of the output of the joiner `[batch, time, labels + 1, classes]`, of which sequence `i` has
    /// `lengths[i]` steps, against its labels `targets[i]`. The host reads the values it needs.
    pub fn forward<L: AsRef<[u32]>>(&self, x: &Tensor, lengths: &[usize], targets: &[L]) -> Tensor {
        let &[batch, time, width, classes] = x.shape() else {
            panic!(
                "expected [batch, time, labels + 1, classes], got {:?}",
                x.shape()
            )
        };
        let targets: Vec<&[u32]> = targets.iter().map(AsRef::as_ref).collect();
        check(&targets, lengths, batch, time, classes, self.blank);
        for (i, (labels, &n)) in targets.iter().zip(lengths).enumerate() {
            assert!(
                labels.len() < width,
                "sequence {i} has {} labels, for {:?}",
                labels.len(),
                x.shape()
            );
            assert!(n > 0, "sequence {i} is empty");
        }
        let x = x.to_float();
        let x = if self.log_probs { x } else { x.log_softmax(3) };
        // The blank and the next label at every point; after the last label, any class does.
        let blank = self.blank as u32;
        let next: Vec<u32> = targets
            .iter()
            .flat_map(|t| (0..width).map(|u| t.get(u).copied().unwrap_or(blank)))
            .collect();
        let mut at = Vec::with_capacity(2 * batch * time * width);
        for i in 0..batch {
            for p in 0..time * width {
                let start = ((i * time * width + p) * classes) as u32;
                at.extend([start + blank, start + next[i * width + p % width]]);
            }
        }
        let solve = |i: usize, v: &[f64], grad: Option<&mut [f64]>| {
            rnnt(v, width, lengths[i], targets[i].len(), grad)
        };
        let spread = move |g: &Tensor| {
            let g = g.reshape(&[batch, time, width, 2]);
            let next: Vec<i32> = next.iter().map(|&c| c as i32).collect();
            let next = Tensor::from_i32(next, &[batch, 1, width], g.device()).one_hot(classes);
            let blank = Tensor::from_i32(vec![blank as i32], &[], g.device()).one_hot(classes);
            &(&g.narrow(3, 0, 1) * &blank) + &(&g.narrow(3, 1, 1) * &next)
        };
        self.reduction
            .apply(&losses(&x, batch, at, false, solve, spread))
    }
}

/// The loss of one sequence of `steps`. `v` holds, for every step and number of labels already
/// given, up to `width`, the values of the blank and of the next label; `grad` has its shape and
/// comes with zeros.
fn rnnt(v: &[f64], width: usize, steps: usize, labels: usize, grad: Option<&mut [f64]>) -> f64 {
    let points = labels + 1;
    // Without a gradient one row is enough: each step only needs the one before.
    let kept = if grad.is_some() { steps } else { 1 };
    let mut alpha = vec![Wide::ZERO; kept * points];
    // The probabilities of the blank and of the next label.
    let mut p = vec![[Wide::ZERO; 2]; kept * points];
    // What reaches each point, first from the step before and then also from the label before.
    let mut row = vec![Wide::ZERO; points];
    row[0] = Wide::ONE;
    for t in 0..steps {
        let p = &mut p[t % kept * points..][..points];
        let values = v[t * width * 2..].as_chunks::<2>().0;
        p.iter_mut()
            .zip(values)
            .for_each(|(p, v)| *p = [Wide::exp(v[0]), Wide::exp(v[1])]);
        for u in 1..points {
            row[u] = row[u].plus(row[u - 1].times(p[u - 1][1]));
        }
        alpha[t % kept * points..][..points].copy_from_slice(&row);
        row.iter_mut().zip(p).for_each(|(a, p)| *a = a.times(p[0]));
    }
    let total = row[labels];
    let loss = -total.ln();
    let Some(grad) = grad.filter(|_| loss != f64::INFINITY) else {
        return loss;
    };

    // `beta[u]` is what follows point u of the next step, and then of this one.
    let mut beta = vec![Wide::ZERO; points];
    beta[labels] = Wide::ONE;
    for t in (0..steps).rev() {
        let p = &p[t * points..][..points];
        for u in (0..points).rev() {
            let (at, i) = (alpha[t * points + u], (t * width + u) * 2);
            beta[u] = beta[u].times(p[u][0]);
            grad[i] = -at.share(beta[u], total);
            if u < labels {
                let give = beta[u + 1].times(p[u][1]);
                grad[i + 1] = -at.share(give, total);
                beta[u] = beta[u].plus(give);
            }
        }
    }
    loss
}
