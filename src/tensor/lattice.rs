//! CTC and RNN-T: minus the logarithm of the summed probability of every alignment.
//!
//! Only a few of the probabilities matter, those of the labels and of the blank. A GPU runs all the
//! steps of a sequence in one group of a kernel (`native/lattice.c`). Without one, or with more labels
//! than a group has items, the device picks the values and the recurrences run on the host, in `f64` and
//! one thread per sequence. The same pass finds the gradient, so the graph holds one operation instead
//! of one for every time step.

use super::*;
use crate::backend::sequences;
use crate::rayon::prelude::*;
use std::pin::Pin;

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
    len: usize,
    targets: &[Vec<u32>],
    lengths: &[usize],
    batch: usize,
    time: usize,
    classes: usize,
    blank: usize,
) {
    assert!(u32::try_from(len).is_ok(), "{len} elements are too many");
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
        for &l in labels {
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

/// Steps, numbers of labels and the labels, `most` for each sequence.
fn info(lengths: &[usize], targets: &[Vec<u32>], most: usize) -> Vec<u32> {
    let sizes = lengths.iter().copied().chain(targets.iter().map(Vec::len));
    let labels = targets.iter().flat_map(|t| (0..most).map(|k| t.get(k).copied().unwrap_or(0)));
    sizes.map(|v| v as u32).chain(labels).collect()
}

/// The loss of one sequence, given its number and the values picked for it, and the gradient of each
/// value if there is somewhere to write it, which stays 0 if the loss is infinite.
type Solve = dyn Fn(usize, &[f64], Option<&mut [f64]>) -> f64 + Send + Sync;

/// What remains to be done once the arguments are checked.
struct Job {
    /// What a kernel needs to do it on the device.
    lattice: Option<Lattice>,
    /// In the type the loss computes in.
    x: Tensor,
    batch: usize,
    /// The elements of `x` that matter, as many for each sequence. Only the host needs the list, which
    /// takes it longer than a GPU all the rest.
    at: Box<dyn Fn() -> Vec<u32> + Send + Sync>,
    zero_infinity: bool,
    solve: Box<Solve>,
    /// The gradient of `x` from those of the values, a row per sequence.
    spread: Box<dyn Fn(&Tensor) -> Tensor + Send + Sync>,
    /// From the losses `[batch]` to the result.
    reduce: Box<dyn FnOnce(&Tensor) -> Tensor + Send>,
}

/// A [`Job`] for a kernel of `native/lattice.c`.
struct Lattice {
    name: &'static str,
    /// The parameters between the number of sequences and whether to give the gradient, and after it.
    params: Vec<u32>,
    /// Steps and labels of each sequence, and the classes of the labels.
    info: Vec<u32>,
    /// Values with a gradient per sequence, and words of a state per sequence.
    each: usize,
    states: usize,
}

/// Writes out what a shader does with eight steps: the lines from `//each` to `//end` eight times, with the number of the step
/// for `_E`, or from the last to the first after `//back`. Compilers leave such loops as they are, and arrays of eight values
/// then go through memory: the steps took twice as long.
fn in_eights(source: &str) -> String {
    let mut parts = source.split("//");
    let mut code = String::from(parts.next().unwrap_or_default());
    for part in parts {
        let line = part.split_once('\n').unwrap_or((part, ""));
        let mut eight = |order: &mut dyn Iterator<Item = usize>| order.for_each(|e| code += &line.1.replace("_E", &format!("{e}")));
        match line.0 {
            "each" => eight(&mut (0..8)),
            "back" => eight(&mut (0..8).rev()),
            // The end of a block, or a comment.
            _ => code += line.1,
        }
    }
    code
}

impl Lattice {
    /// The losses `[batch]` of `x` and, if it is tracked, the gradients of the values `[batch, each]`.
    fn run(self, x: &Tensor, batch: usize) -> Option<(Tensor, Option<Tensor>)> {
        let Lattice { name, params, info, each, states } = self;
        let keep = x.0.requires_grad && !NO_GRAD.get();
        let values = if keep { batch * each } else { 0 };
        // The states start at a multiple of 4.
        let len = batch + values + if keep { batch * states + 3 } else { 0 };
        if x.dtype() != DType::F32 || batch == 0 || u32::try_from(len).is_err() {
            return None;
        }
        let device = x.device();
        // The host has its own way, in `f64`.
        if device.0.host(&x.0.buf).is_some() {
            return None;
        }
        let info: Vec<i32> = info.into_iter().map(|v| v as i32).collect();
        let info = Tensor::from_i32(info.clone(), &[info.len()], device);
        let mut p = vec![batch as u32];
        p.extend(&params[..4]);
        p.push(keep as u32);
        p.extend(&params[4..]);
        let shader = custom::Shader {
            name,
            output: "u32",
            inputs: &["f32", "u32"],
            source: &|| match name {
                "ctc_lattice" => in_eights(include_str!("../backend/gpu/ctc_lattice.wgsl")),
                _ => in_eights(include_str!("../backend/gpu/rnnt_lattice.wgsl")),
            },
        };
        let inputs = [&x.detach(), &info];
        let all = Tensor::launch(sequences::lattice(name), &inputs, &p, &[len], DType::F32);
        let fits = batch <= 65535;
        let shaded = || Tensor::dispatch_own(&shader, &inputs, &p, [batch as u32, 1, 1], &[len], DType::F32);
        let all = all.or_else(|| fits.then(shaded).flatten())?;
        let grads = keep.then(|| all.narrow(0, batch, values).reshape(&[batch, each]));
        Some((all.narrow(0, 0, batch), grads))
    }
}

type Pending = Pin<Box<dyn Future<Output = Tensor> + Send>>;

impl Job {
    /// The values that matter, if reading them does not need the device.
    fn on_host(&self, at: &[u32]) -> Option<Vec<f64>> {
        if let Some(x) = self.x.as_slice() {
            return Some(at.iter().map(|&i| f64::from(x[i as usize])).collect());
        }
        let host = self.x.device().0.host(&self.x.0.buf).is_some();
        (host || at.is_empty()).then(|| self.x.detach().take(at).to_vec_f64())
    }
    /// All of it on the device, or the job back.
    fn on_device(mut self) -> std::result::Result<Tensor, Box<Job>> {
        let found = self.lattice.take().and_then(|l| l.run(&self.x, self.batch));
        let Some((losses, grads)) = found else { return Err(Box::new(self)) };
        let Job { x, batch, spread, reduce, .. } = self;
        let Some(grads) = grads else { return Ok(reduce(&losses)) };
        let backward = move |_: &[Tensor], _: &Tensor, g: &Tensor| {
            vec![Some(spread(&(&grads * &g.reshape(&[batch, 1]))))]
        };
        let buf = losses.0.buf.clone();
        Ok(reduce(&Tensor::typed_op(buf, vec![batch], DType::F32, &[&x], backward)))
    }
    fn run(self) -> Tensor {
        let job = match self.on_device() {
            Ok(y) => return y,
            Err(job) => job,
        };
        job.run_on_host()
    }
    fn run_on_host(self) -> Tensor {
        let at = (self.at)();
        let values = self.on_host(&at);
        let values = values.unwrap_or_else(|| self.x.detach().take(&at).to_vec_f64());
        self.finish(values)
    }
    fn run_async(self) -> Pending {
        let job = match self.on_device() {
            Ok(y) => return Box::pin(std::future::ready(y)),
            Err(job) => job,
        };
        job.run_on_host_async()
    }
    fn run_on_host_async(self) -> Pending {
        let at = (self.at)();
        if let Some(values) = self.on_host(&at) {
            return Box::pin(std::future::ready(self.finish(values)));
        }
        // Whether to record a graph is decided now, not when the values arrive.
        let recording = !NO_GRAD.get();
        let values = self.x.detach().take(&at).to_vec_async();
        Box::pin(async move {
            let values = values.await.into_iter().map(f64::from).collect();
            if recording {
                self.finish(values)
            } else {
                no_grad(|| self.finish(values))
            }
        })
    }

    fn finish(self, values: Vec<f64>) -> Tensor {
        let Job {
            x,
            batch,
            zero_infinity,
            solve,
            spread,
            reduce,
            ..
        } = self;
        if batch == 0 {
            return reduce(&Tensor::zeros(&[0], x.device()).to_dtype(x.dtype()));
        }
        let each = values.len() / batch;
        let tracked = x.0.requires_grad && !NO_GRAD.get();
        let mut grads = vec![0.0; if tracked { values.len() } else { 0 }];
        let mut found = vec![0.0; batch];
        let solve = |i: usize, mut grad: Option<&mut [f64]>| {
            let loss = solve(i, &values[i * each..][..each], grad.as_deref_mut());
            let lost = !loss.is_finite() && !(zero_infinity && loss == f64::INFINITY);
            if let Some(grad) = grad.filter(|_| lost) {
                grad.fill(f64::NAN);
            }
            if lost || loss.is_finite() { loss } else { 0.0 }
        };
        if tracked && each > 0 {
            let rows = found.par_iter_mut().zip(grads.par_chunks_mut(each));
            rows.enumerate()
                .for_each(|(i, (loss, grad))| *loss = solve(i, Some(grad)));
        } else {
            let rows = found.par_iter_mut().enumerate();
            rows.for_each(|(i, loss)| *loss = solve(i, None));
        }
        let y = x.constants(&found, &[batch]);
        let backward = move |_: &[Tensor], _: &Tensor, g: &Tensor| {
            let grads = g.constants(&grads, &[batch, each]);
            vec![Some(spread(&(&grads * &g.reshape(&[batch, 1]))))]
        };
        reduce(&Tensor::typed_op(
            y.0.buf.clone(),
            vec![batch],
            y.dtype(),
            &[&x],
            backward,
        ))
    }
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
    /// `lengths[i]` steps, against its labels `targets[i]`. A GPU takes those below -1e30 for
    /// probabilities of 0. With more than 255 labels the host reads the values it needs.
    pub fn forward<L: AsRef<[u32]>>(
        &self,
        log_p: &Tensor,
        lengths: &[usize],
        targets: &[L],
    ) -> Tensor {
        self.job(log_p, lengths, targets).run()
    }
    /// [`Ctc::forward`] for browsers, as [`Tensor::to_vec_async`]. The gradient does not wait.
    pub fn forward_async<L: AsRef<[u32]>>(
        &self,
        log_p: &Tensor,
        lengths: &[usize],
        targets: &[L],
    ) -> Pin<Box<dyn Future<Output = Tensor> + Send>> {
        self.job(log_p, lengths, targets).run_async()
    }

    fn job<L: AsRef<[u32]>>(&self, log_p: &Tensor, lengths: &[usize], targets: &[L]) -> Job {
        let &[time, batch, classes] = log_p.shape() else {
            panic!("expected [time, batch, classes], got {:?}", log_p.shape())
        };
        let targets: Vec<Vec<u32>> = targets.iter().map(|t| t.as_ref().to_vec()).collect();
        check(
            log_p.len(),
            &targets,
            lengths,
            batch,
            time,
            classes,
            self.blank,
        );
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
        let places = rows.clone();
        let at = move || {
            let every = |&r: &u32| (0..time).map(move |t| (t * batch * classes) as u32 + r);
            places.iter().flat_map(every).collect()
        };
        let spread = move |g: &Tensor| {
            g.reshape(&[batch * width, time])
                .sum_rows(&rows[..].into(), batch * classes)
                .reshape(&[batch, classes, time])
                .permute(&[2, 0, 1])
        };
        let share: Vec<f64> = targets
            .iter()
            .map(|t| 1.0 / t.len().max(1) as f64)
            .collect();
        let (reduction, lengths) = (self.reduction, lengths.to_vec());
        let lattice = (width <= sequences::ROWS).then(|| Lattice {
            name: "ctc_lattice",
            params: [time, classes, width, self.blank, self.zero_infinity as usize].map(|v| v as u32).to_vec(),
            info: info(&lengths, &targets, width - 1),
            each: width * time,
            states: width * time * 4,
        });
        Job {
            lattice,
            x: log_p.to_float(),
            batch,
            at: Box::new(at),
            zero_infinity: self.zero_infinity,
            solve: Box::new(move |i, v, grad| ctc(v, time, lengths[i], &targets[i], grad)),
            spread: Box::new(spread),
            reduce: Box::new(move |loss| match reduction {
                Reduction::Mean => (loss * &loss.constants(&share, &[batch])).mean(),
                _ => reduction.apply(loss),
            }),
        }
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
    /// Whether to give the loss of each sequence or to join them.
    pub reduction: Reduction,
}

impl Rnnt {
    /// Of the output of the joiner `[batch, time, labels + 1, classes]`, of which sequence `i` has
    /// `lengths[i]` steps, against its labels `targets[i]`. As for [`Ctc::forward`], with more than 255
    /// labels the host reads the values it needs.
    pub fn forward<L: AsRef<[u32]>>(&self, x: &Tensor, lengths: &[usize], targets: &[L]) -> Tensor {
        self.job(x, lengths, targets).run()
    }
    /// [`Rnnt::forward`] for browsers, as [`Tensor::to_vec_async`]. The gradient does not wait.
    pub fn forward_async<L: AsRef<[u32]>>(
        &self,
        x: &Tensor,
        lengths: &[usize],
        targets: &[L],
    ) -> Pin<Box<dyn Future<Output = Tensor> + Send>> {
        self.job(x, lengths, targets).run_async()
    }

    fn job<L: AsRef<[u32]>>(&self, x: &Tensor, lengths: &[usize], targets: &[L]) -> Job {
        let &[batch, time, width, classes] = x.shape() else {
            panic!(
                "expected [batch, time, labels + 1, classes], got {:?}",
                x.shape()
            )
        };
        let targets: Vec<Vec<u32>> = targets.iter().map(|t| t.as_ref().to_vec()).collect();
        check(x.len(), &targets, lengths, batch, time, classes, self.blank);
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
        let labels = next.clone();
        let at = move || {
            let mut at = Vec::with_capacity(2 * batch * time * width);
            for i in 0..batch {
                for p in 0..time * width {
                    let start = ((i * time * width + p) * classes) as u32;
                    at.extend([start + blank, start + labels[i * width + p % width]]);
                }
            }
            at
        };
        let spread = move |g: &Tensor| {
            let g = g.reshape(&[batch, time, width, 2]);
            let next: Vec<i32> = next.iter().map(|&c| c as i32).collect();
            let next = Tensor::from_i32(next, &[batch, 1, width], g.device()).one_hot(classes);
            let blank = Tensor::from_i32(vec![blank as i32], &[], g.device()).one_hot(classes);
            &(&g.narrow(3, 0, 1) * &blank) + &(&g.narrow(3, 1, 1) * &next)
        };
        let (reduction, lengths) = (self.reduction, lengths.to_vec());
        let labels: Vec<usize> = targets.iter().map(Vec::len).collect();
        let lattice = (width <= sequences::ROWS).then(|| Lattice {
            name: "rnnt_lattice",
            params: [time, width, classes, self.blank].map(|v| v as u32).to_vec(),
            info: info(&lengths, &targets, width - 1),
            each: time * width * 2,
            states: time * width * 2,
        });
        Job {
            lattice,
            x,
            batch,
            at: Box::new(at),
            zero_infinity: false,
            solve: Box::new(move |i, v, grad| rnnt(v, width, lengths[i], labels[i], grad)),
            spread: Box::new(spread),
            reduce: Box::new(move |loss| reduction.apply(loss)),
        }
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
