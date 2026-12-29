//! Loss functions, with the formulas and the argument order of `torch.nn.functional`.
//!
//! Predictions go first and targets second, both of the same shape: a loss does not broadcast,
//! since a forgotten axis would train on the wrong pairs without an error. The result is in `F32`,
//! or in `F64` where that type [computes in itself](Device::computes), and [`Reduction`] says how
//! the losses of the elements become a number.
//!
//! [`Ctc`] and [`Rnnt`] add up every alignment between a sequence and its labels.

use super::*;
use std::f64::consts::PI;

use super::paired::{self, Guard, Kind};

#[path = "class_loss.rs"]
mod class_loss;
#[path = "lattice.rs"]
mod lattice;
pub use lattice::{Ctc, Rnnt};

/// What a loss returns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reduction {
    /// The loss of every element.
    None,
    /// The mean over the elements, with shape `[]`.
    #[default]
    Mean,
    /// Their sum, with shape `[]`.
    Sum,
    /// The sum divided by the size of the first axis, with shape `[]`.
    BatchMean,
}

impl Reduction {
    /// Reduces the losses of the elements. For the mean over some axes, ask a loss for
    /// [`Reduction::None`] and use [`Tensor::mean_axes`].
    pub fn apply(self, loss: &Tensor) -> Tensor {
        match self {
            Reduction::None => loss.clone(),
            Reduction::Mean => loss.mean(),
            Reduction::Sum => loss.sum(),
            Reduction::BatchMean => loss.sum().mul_f64(1.0 / loss.shape()[0] as f64),
        }
    }
}

/// Both sides in the type the loss computes in.
fn pair(x: &Tensor, y: &Tensor) -> (Tensor, Tensor) {
    assert_eq!(x.shape(), y.shape(), "a loss needs equal shapes");
    let lane = x.float_lane_with(y);
    (x.to_dtype(lane), y.to_dtype(lane))
}

/// `value`, computed apart, as a function of `x` with the gradient `grad(x, g)`.
fn with_grad(
    x: &Tensor,
    value: impl FnOnce(&Tensor) -> Tensor,
    grad: impl Fn(&Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
) -> Tensor {
    let y = no_grad(|| value(x));
    Tensor::rule::<TWICE>(
        y.0.buf.clone(),
        y.shape().to_vec(),
        y.dtype(),
        &[x],
        move |x, _, g| vec![Some(grad(&x[0], g))],
    )
}

/// `|x|` with gradient 0 at 0, where [`Tensor::abs`] has -1: a perfect prediction must not move.
fn magnitude(x: &Tensor) -> Tensor {
    with_grad(x, Tensor::abs, |x, g| g * &x.sign())
}

/// `ln(1 + e^x)` with its digits also where it is small, which [`Tensor::softplus`] rounds to 0.
fn softplus(x: &Tensor) -> Tensor {
    let value = |x: &Tensor| &x.relu() + &x.abs().neg().exp().log1p();
    with_grad(x, value, |x, g| g * &x.sigmoid())
}

// ---- regression ----

/// `|x - y|^p`: the absolute error with `p = 1`, the squared one with `p = 2`.
pub fn lp(x: &Tensor, y: &Tensor, p: f64, reduction: Reduction) -> Tensor {
    assert!(p > 0.0, "the exponent of a loss is positive, not {p}");
    let (x, y) = pair(x, y);
    let kind = if p == 1.0 { Some(Kind::Absolute) } else { (p == 2.0).then_some(Kind::Square) };
    if let Some(l) = kind.and_then(|k| paired::loss(k, [&x, &y], None, [0.0; 2], reduction)) {
        return l;
    }
    let error = &x - &y;
    reduction.apply(&if p == 1.0 {
        magnitude(&error)
    } else if p == 2.0 {
        error.square()
    } else {
        magnitude(&error).pow(p)
    })
}

/// `(x - y)^2`. [`Tensor::mse`] is its mean.
pub fn mse(x: &Tensor, y: &Tensor, reduction: Reduction) -> Tensor {
    lp(x, y, 2.0, reduction)
}

/// `(x - y)^2 / 2` for errors up to `delta`, and `delta * (|x - y| - delta / 2)` beyond.
pub fn huber(x: &Tensor, y: &Tensor, delta: f64, reduction: Reduction) -> Tensor {
    assert!(delta > 0.0, "delta is positive, not {delta}");
    let (x, y) = pair(x, y);
    if let Some(l) = paired::loss(Kind::Huber, [&x, &y], None, [delta, 0.0], reduction) {
        return l;
    }
    let error = &x - &y;
    let size = magnitude(&error);
    let far = size.add_f64(-0.5 * delta).mul_f64(delta);
    reduction.apply(&Tensor::where_(
        &size.le(delta),
        &(error.square() * 0.5),
        &far,
    ))
}

/// [`huber`] divided by `beta`, so that large errors have slope 1. With `beta = 0` it is the
/// absolute error.
pub fn smooth_l1(x: &Tensor, y: &Tensor, beta: f64, reduction: Reduction) -> Tensor {
    assert!(beta >= 0.0, "beta is not negative, but it is {beta}");
    if beta == 0.0 {
        return lp(x, y, 1.0, reduction);
    }
    let (x, y) = pair(x, y);
    if let Some(l) = paired::loss(Kind::SmoothL1, [&x, &y], None, [beta, 0.0], reduction) {
        return l;
    }
    let error = &x - &y;
    let size = magnitude(&error);
    let near = error.square().mul_f64(0.5 / beta);
    reduction.apply(&Tensor::where_(
        &size.lt(beta),
        &near,
        &size.add_f64(-0.5 * beta),
    ))
}

/// Minus the logarithm of the density of `y` in normal distributions of mean `x` and variance
/// `var`, which is at least `eps`. Without `full` it leaves out the constant `ln(2 pi) / 2`.
/// As in PyTorch, a variance below `eps` still gets the gradient of one of `eps`.
pub fn gaussian_nll(
    x: &Tensor,
    y: &Tensor,
    var: &Tensor,
    full: bool,
    eps: f64,
    reduction: Reduction,
) -> Tensor {
    let (x, y) = pair(x, y);
    assert_eq!(x.shape(), var.shape(), "a variance per element");
    let var = var.to_dtype(x.dtype());
    let constant = if full { 0.5 * (2.0 * PI).ln() } else { 0.0 };
    let k = [eps, constant];
    if let Some(l) = paired::loss(Kind::Gaussian, [&x, &y], Some(&var), k, reduction) {
        return l;
    }
    let var = with_grad(&var, |v| v.maximum(eps), |_, g| g.clone());
    let loss = (&var.ln() + &(&(&x - &y).square() / &var)) * 0.5;
    reduction.apply(&if full {
        loss.add_f64(constant)
    } else {
        loss
    })
}

/// Minus the logarithm of the probability of the counts `y` in Poisson distributions of rate `x`,
/// or `e^x` if `log_input`. Without it, `eps` is added to `x` inside the logarithm. `full` adds
/// Stirling's approximation of `ln(y!)` for counts over 1, which does not depend on `x`.
pub fn poisson_nll(
    x: &Tensor,
    y: &Tensor,
    log_input: bool,
    full: bool,
    eps: f64,
    reduction: Reduction,
) -> Tensor {
    let (x, y) = pair(x, y);
    let kind = if log_input { Kind::PoissonLog } else { Kind::Poisson };
    let k = [eps, if full { 1.0 } else { 0.0 }];
    if let Some(l) = paired::loss(kind, [&x, &y], None, k, reduction) {
        return l;
    }
    let loss = if log_input {
        &x.exp() - &(&y * &x)
    } else {
        &x - &(&y * &x.add_f64(eps).ln())
    };
    if !full {
        return reduction.apply(&loss);
    }
    let stirling = &(&(&y * &y.ln()) - &y) + &(y.mul_f64(2.0 * PI).ln() * 0.5);
    reduction.apply(&(&loss + &stirling.keep(&y.gt(1.0))))
}

// ---- probabilities ----

/// Hard labels turned into softer ones, `y (1 - amount) + amount / classes`. For the two classes
/// of [`bce`], `classes` is 2.
pub fn smooth_labels(y: &Tensor, amount: f64, classes: usize) -> Tensor {
    assert!((0.0..=1.0).contains(&amount), "label smoothing of {amount}");
    y.to_float()
        .mul_f64(1.0 - amount)
        .add_f64(amount / classes as f64)
}

/// Binary cross-entropy of the probabilities `p`, `-(y ln p + (1 - y) ln(1 - p))`, for targets
/// from 0 to 1. Logarithms stop at -100, as in PyTorch, so that a wrong certainty has a finite
/// loss. `weight`, which broadcasts, multiplies the losses. [`bce_with_logits`] is more precise.
pub fn bce(p: &Tensor, y: &Tensor, weight: Option<&Tensor>, reduction: Reduction) -> Tensor {
    let (p, y) = pair(p, y);
    if weight.is_none()
        && let Some(l) = paired::loss(Kind::Bce, [&p, &y], None, [0.0; 2], reduction)
    {
        return l;
    }
    // The gradient has the bound of PyTorch too.
    let log = |x: &Tensor, ln: &dyn Fn() -> Tensor| {
        with_grad(x, |_| ln().maximum(-100.0), |x, g| g / &x.maximum(1e-12))
    };
    let q = &p.neg() + 1.0;
    let (ln_p, ln_q) = (log(&p, &|| p.ln()), log(&q, &|| p.neg().log1p()));
    let loss = (&(&y * &ln_p) + &(&(y.neg() + 1.0) * &ln_q)).neg();
    reduction.apply(&weighted(loss, weight))
}

/// [`bce`] of `sigmoid(x)`, without overflowing or losing digits. `pos_weight`, which broadcasts,
/// multiplies the part of the positive targets: over 1 it favours recall, under 1 precision.
pub fn bce_with_logits(
    x: &Tensor,
    y: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: Reduction,
) -> Tensor {
    let (x, y) = pair(x, y);
    if weight.is_none()
        && pos_weight.is_none()
        && let Some(l) = paired::loss(Kind::BceLogits, [&x, &y], None, [0.0; 2], reduction)
    {
        return l;
    }
    let miss = softplus(&x.neg());
    let miss = match pos_weight {
        Some(w) => &miss * &(&(&(&w.to_dtype(x.dtype()) - 1.0) * &y) + 1.0),
        None => miss,
    };
    let loss = &(&(y.neg() + 1.0) * &x) + &miss;
    reduction.apply(&weighted(loss, weight))
}

/// Multi-label soft-margin loss, averaged over the last (class) axis before reduction.
/// `weight`, if supplied, broadcasts over the class losses.
pub fn multilabel_soft_margin(
    x: &Tensor,
    y: &Tensor,
    weight: Option<&Tensor>,
    reduction: Reduction,
) -> Tensor {
    let (x, y) = pair(x, y);
    assert!(x.rank() > 0, "multi-label loss needs a class axis");
    let positive = &y * &x.log_sigmoid();
    let negative = &(&y.neg() + 1.0) * &x.neg().log_sigmoid();
    let loss = weighted((&positive + &negative).neg(), weight);
    reduction.apply(&loss.mean_axis(-1).squeeze(&[-1]))
}

fn weighted(loss: Tensor, weight: Option<&Tensor>) -> Tensor {
    let Some(w) = weight else { return loss };
    let y = &loss * &w.to_dtype(loss.dtype());
    assert_eq!(
        y.shape(),
        loss.shape(),
        "weights {:?} for losses {:?}",
        w.shape(),
        loss.shape()
    );
    y
}

/// Kullback-Leibler divergence `y (ln y - x)` of the probabilities `y` from those whose logarithm
/// is `x`. With `log_target` also `y` is given as a logarithm. The divergence of a batch of
/// distributions is [`Reduction::BatchMean`], not the mean.
pub fn kl_div(x: &Tensor, y: &Tensor, log_target: bool, reduction: Reduction) -> Tensor {
    let (x, y) = pair(x, y);
    let kind = if log_target { Kind::KlLog } else { Kind::Kl };
    if let Some(l) = paired::loss(kind, [&x, &y], None, [0.0; 2], reduction) {
        return l;
    }
    reduction.apply(&if log_target {
        &y.exp() * &(&y - &x)
    } else {
        // A class of probability 0 adds nothing, whatever `x` says.
        (&y * &(&y.ln() - &x)).keep(&y.ne(0.0))
    })
}

/// Cross-entropy between classes, which are axis 1 of `[n, classes, ..]`, and its options.
/// [`Tensor::cross_entropy`] is the short form for the usual case.
///
/// ```
/// use forja::{Device, Tensor, loss::CrossEntropy};
/// let logits = Tensor::zeros(&[3, 4], &Device::cpu()).requires_grad();
/// let targets = Tensor::from_i32(vec![2, -100, 0], &[3], &Device::cpu());
/// let options = CrossEntropy { smoothing: 0.1, ignore: vec![-100], ..Default::default() };
/// assert!((options.forward(&logits, &targets).item() - 4f32.ln()).abs() < 1e-6);
/// ```
#[derive(Clone, Default)]
pub struct CrossEntropy {
    /// `[classes]`: what the loss of each class counts.
    pub weight: Option<Tensor>,
    /// From 0 to 1, the part of every target that is spread evenly among all the classes.
    pub smoothing: f64,
    /// Targets that do not count, such as padding. They need not be classes: PyTorch uses -100.
    pub ignore: Vec<i64>,
    /// The mean divides by the weights of the targets that count, so it is NaN when none does.
    pub reduction: Reduction,
}

impl CrossEntropy {
    /// Of logits, against the integer tensor `targets` of the class of each element, `[n, ..]`.
    pub fn forward(&self, logits: &Tensor, targets: &Tensor) -> Tensor {
        self.reduced(logits, targets, true)
    }

    /// The same of logarithms of probabilities: `nll_loss` in PyTorch.
    ///
    /// A target that is not a class panics where the values are in host memory. A GPU counts it
    /// with loss 0, since checking would mean waiting for it.
    pub fn nll(&self, log_p: &Tensor, targets: &Tensor) -> Tensor {
        self.reduced(log_p, targets, false)
    }

    fn reduced(&self, x: &Tensor, targets: &Tensor, logits: bool) -> Tensor {
        let (x, classes, weight) = self.prepare(x);
        assert!(
            targets.is_integer(),
            "classes are integers, not {:?}",
            targets.dtype()
        );
        let shape = [&x.shape()[..1], &x.shape()[2..]].concat();
        assert_eq!(targets.shape(), shape, "targets for {:?}", x.shape());
        if targets.device().0.host(&targets.0.buf).is_some() {
            let bad = targets
                .to_vec_i64()
                .into_iter()
                .find(|t| !(0..classes as i64).contains(t) && !self.ignore.contains(t));
            assert!(
                bad.is_none(),
                "target {} is not one of {classes} classes",
                bad.unwrap()
            );
        }
        // The mean divides by the number of targets if each counts one.
        let weighted = self.reduction == Reduction::Mean && !(weight.is_none() && self.ignore.is_empty());
        let options = class_loss::Options {
            weight: weight.as_ref(),
            smoothing: self.smoothing,
            ignore: &self.ignore,
        };
        if let Some((loss, shares)) = class_loss::losses(&x, targets, &options, logits, weighted) {
            return match shares {
                Some(shares) => &loss.sum() / &shares.sum(),
                None => self.reduction.apply(&loss),
            };
        }
        let x = if logits { x.log_softmax(1) } else { x };
        let hot = class_mask(targets, classes);
        // Not a product with 0 and 1: a class of probability 0 would give NaN.
        let mut loss = weigh(&x.keep(&hot), &weight)
            .sum_axis(1)
            .mul_f64(self.smoothing - 1.0);
        if self.smoothing > 0.0 {
            let all = weigh(&x, &weight).sum_axis(1);
            loss = &loss - &all.mul_f64(self.smoothing / classes as f64);
        }
        let ignored = self
            .ignore
            .iter()
            .map(|&i| targets.eq(i))
            .reduce(|a, b| &a | &b);
        let count = |t: Tensor| match &ignored {
            Some(ignored) => t.reshape(&shape).keep(&!ignored),
            None => t.reshape(&shape),
        };
        let loss = count(loss);
        if !weighted {
            return self.reduction.apply(&loss);
        }
        let share = no_grad(|| count(weigh(&hot.to_dtype(x.dtype()), &weight).sum_axis(1)));
        &loss.sum() / &share.sum()
    }

    /// Of logits, against probabilities of the same shape. The mean divides by the number of
    /// elements, whatever the weights, as in PyTorch, and nothing is ignored.
    pub fn forward_soft(&self, logits: &Tensor, p: &Tensor) -> Tensor {
        assert!(
            self.ignore.is_empty(),
            "with probabilities there is no class to ignore"
        );
        if self.weight.is_none()
            && (0.0..=1.0).contains(&self.smoothing)
            && let Some(loss) = class_loss::soft(logits, p, self.smoothing)
        {
            return self.reduction.apply(&loss);
        }
        let (x, classes, weight) = self.prepare(&logits.log_softmax(1));
        let (x, mut p) = pair(&x, p);
        if self.smoothing > 0.0 {
            p = smooth_labels(&p, self.smoothing, classes);
        }
        let loss = weigh(&(&x * &p).keep(&p.ne(0.0)), &weight)
            .sum_axis(1)
            .neg();
        self.reduction.apply(&loss.squeeze(&[1]))
    }

    /// The input in the type the loss computes in, its classes, and the weights shaped to
    /// multiply it.
    fn prepare(&self, x: &Tensor) -> (Tensor, usize, Option<Tensor>) {
        assert!(
            x.rank() >= 2,
            "expected [n, classes, ..], got {:?}",
            x.shape()
        );
        let smoothing = self.smoothing;
        assert!(
            (0.0..=1.0).contains(&smoothing),
            "label smoothing of {smoothing}"
        );
        let (x, classes) = (x.to_float(), x.shape()[1]);
        let weight = self.weight.as_ref().map(|w| {
            assert_eq!(w.shape(), [classes], "a weight per class");
            w.detach()
                .to_dtype(x.dtype())
                .reshape(&class_axis(classes, x.rank()))
        });
        (x, classes, weight)
    }
}

/// `[classes, 1, ..]`, to broadcast along axis 1 of a tensor of `rank`.
fn class_axis(classes: usize, rank: usize) -> Vec<usize> {
    let mut shape = vec![1; rank - 1];
    shape[0] = classes;
    shape
}

fn weigh(x: &Tensor, weight: &Option<Tensor>) -> Tensor {
    weight.as_ref().map_or_else(|| x.clone(), |w| x * w)
}

/// `[n, classes, ..]`, true at the class of each element of `[n, ..]`.
pub(super) fn class_mask(targets: &Tensor, classes: usize) -> Tensor {
    let iota = Tensor::arange(0, classes as i32, 1, targets.device());
    let targets = targets.unsqueeze(1);
    targets.eq(&iota.reshape(&class_axis(classes, targets.rank())))
}

// ---- margins ----

/// `x` for pairs that are alike (`y = 1`), and `max(0, margin - x)` for those that are not
/// (`y = -1`), where `x` is a distance.
pub fn hinge_embedding(x: &Tensor, y: &Tensor, margin: f64, reduction: Reduction) -> Tensor {
    let (x, y) = pair(x, y);
    if let Some(l) = paired::loss(Kind::Hinge, [&x, &y], None, [margin, 0.0], reduction) {
        return l;
    }
    let apart = x.neg().add_f64(margin).relu();
    reduction.apply(&Tensor::where_(&y.gt(0.0), &x, &apart))
}

/// `max(0, margin - y (a - b))`: `a` should exceed `b` by `margin` where `y = 1`, and the other
/// way around where `y = -1`.
pub fn margin_ranking(
    a: &Tensor,
    b: &Tensor,
    y: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> Tensor {
    let (a, b) = pair(a, b);
    let sign = y.to_float();
    if let Some(l) = paired::loss(Kind::Ranking, [&a, &b], Some(&sign), [margin, 0.0], reduction) {
        return l;
    }
    let (gap, y) = pair(&(&a - &b), y);
    reduction.apply(&(&gap * &y).neg().add_f64(margin).relu())
}

/// `ln(1 + e^(-y x))`, for targets 1 and -1.
pub fn soft_margin(x: &Tensor, y: &Tensor, reduction: Reduction) -> Tensor {
    let (x, y) = pair(x, y);
    if let Some(l) = paired::loss(Kind::SoftMargin, [&x, &y], None, [0.0; 2], reduction) {
        return l;
    }
    reduction.apply(&softplus(&(&x * &y).neg()))
}

/// Of the scores `[n, classes]`, the mean over the classes of `max(0, margin - x[y] + x[i])^p`
/// for each `i` that is not the class `y`, given by the integer tensor `targets` `[n]`. `p` is 1
/// or 2, and `weight`, `[classes]`, multiplies the loss of the rows of each class.
pub fn multi_margin(
    x: &Tensor,
    targets: &Tensor,
    p: u32,
    margin: f64,
    weight: Option<&Tensor>,
    reduction: Reduction,
) -> Tensor {
    assert!(p == 1 || p == 2, "the exponent is 1 or 2, not {p}");
    let &[n, classes] = x.shape() else {
        panic!("expected [n, classes], got {:?}", x.shape())
    };
    assert_eq!(targets.shape(), [n], "a class per row");
    let x = x.to_float();
    if weight.is_none()
        && let Some(l) = paired::margin(&x, targets, p, margin, reduction)
    {
        return l;
    }
    let hot = class_mask(targets, classes);
    let right = x.keep(&hot).sum_axis(1);
    let over = (&x - &right).add_f64(margin).relu().keep(&!&hot);
    let over = if p == 2 { over.square() } else { over };
    let mut loss = over.sum_axis(1).mul_f64(1.0 / classes as f64);
    if let Some(w) = weight {
        assert_eq!(w.shape(), [classes], "a weight per class");
        let w = w.to_dtype(x.dtype()).expand(&[n, classes]);
        loss = &loss * &w.keep(&hot).sum_axis(1);
    }
    reduction.apply(&loss.reshape(&[n]))
}

/// Multi-label margin loss for scores `[classes]` or `[batch, classes]`. Each row of `targets`
/// contains class indices followed by `-1` padding; entries after the first `-1` are ignored.
/// Duplicate labels contribute repeatedly. Targets must be `I32` or `I64`, on the same device as
/// the scores. This composed implementation reads the target indices on the host.
pub fn multilabel_margin(x: &Tensor, targets: &Tensor, reduction: Reduction) -> Tensor {
    let (batch, classes, unbatched) = match x.shape() {
        &[classes] => (1, classes, true),
        &[batch, classes] => (batch, classes, false),
        shape => panic!("expected [classes] or [batch, classes], got {shape:?}"),
    };
    assert!(
        classes > 0 && i32::try_from(classes).is_ok(),
        "invalid class count {classes}"
    );
    assert!(x.dtype().is_float(), "scores must be floating point");
    assert_eq!(targets.shape(), x.shape(), "one target row per score row");
    assert!(
        matches!(targets.dtype(), DType::I32 | DType::I64),
        "targets must be I32 or I64"
    );
    assert_eq!(
        targets.device(),
        x.device(),
        "scores and targets must share a device"
    );
    let labels = targets.to_vec_i64();
    assert!(
        labels.iter().all(|&i| i >= -1 && i < classes as i64),
        "target class is out of range"
    );
    let x = x.to_float().reshape(&[batch, classes]);
    if batch == 0 {
        let empty = x.sum_axis(1).reshape(&[0]);
        return match reduction {
            Reduction::None => empty,
            Reduction::Mean | Reduction::Sum => empty.sum(),
            Reduction::BatchMean => empty.sum().mul_f64(f64::INFINITY),
        };
    }
    let mut negative = vec![1i32; batch * classes];
    let mut lengths = vec![0usize; batch];
    for row in 0..batch {
        for &label in &labels[row * classes..(row + 1) * classes] {
            if label == -1 {
                break;
            }
            negative[row * classes + label as usize] = 0;
            lengths[row] += 1;
        }
    }
    let negative = Tensor::from_i32(negative, &[batch, classes], x.device());
    let mut loss = x.keep(&Tensor::zeros(&[], x.device())).sum_axis(1);
    for slot in 0..*lengths.iter().max().unwrap() {
        let indices: Vec<i32> = (0..batch)
            .map(|row| {
                if slot < lengths[row] {
                    labels[row * classes + slot] as i32
                } else {
                    0
                }
            })
            .collect();
        let active: Vec<i32> = lengths.iter().map(|&len| i32::from(slot < len)).collect();
        let indices = Tensor::from_i32(indices, &[batch, 1], x.device());
        let active = Tensor::from_i32(active, &[batch, 1], x.device());
        let margin = (&x - &x.take_along_axis(1, &indices)).add_f64(1.0);
        let eligible = &(&negative * &active) * &margin.gt(0.0).to_dtype(DType::I32);
        loss = &loss + &margin.keep(&eligible).sum_axis(1);
    }
    let loss = loss.mul_f64(1.0 / classes as f64).reshape(&[batch]);
    let loss = if unbatched { loss.reshape(&[]) } else { loss };
    if matches!(reduction, Reduction::BatchMean) {
        loss.sum().mul_f64(1.0 / batch as f64)
    } else {
        reduction.apply(&loss)
    }
}

/// `||a - b + 1e-6||_p` over the last axis, as `torch.pairwise_distance`: the shift keeps the
/// gradient finite where both are equal.
fn distance(a: &Tensor, b: &Tensor, p: f64) -> Tensor {
    if p == 2.0
        && let Some((&n, outer)) = a.shape().split_last()
        && let Some(d) = paired::distance(a, b, n, 1e-6)
    {
        return d.reshape(outer);
    }
    let gap = magnitude(&(a - b).add_f64(1e-6));
    let d = if p == f64::INFINITY {
        gap.max_axis(-1)
    } else if p == 1.0 {
        gap.sum_axis(-1)
    } else if p == 2.0 {
        gap.square().sum_axis(-1).sqrt()
    } else {
        gap.pow(p).sum_axis(-1).pow(1.0 / p)
    };
    d.squeeze(&[-1])
}

/// `max(0, |anchor - positive| - |anchor - negative| + margin)`, with distances of norm `p` over
/// the last axis. `swap` takes the distance from the positive to the negative when that is the
/// shorter one.
pub fn triplet_margin(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    margin: f64,
    p: f64,
    swap: bool,
    reduction: Reduction,
) -> Tensor {
    assert!(p > 0.0, "the degree of a norm is positive, not {p}");
    let (a, near) = pair(anchor, positive);
    let (a, far) = pair(&a, negative);
    if p == 2.0
        && !swap
        && let Some((&n, outer)) = a.shape().split_last()
        && let Some(l) = paired::triplet([&a, &near, &far], n, margin, 1e-6)
    {
        return reduction.apply(&l.reshape(outer));
    }
    let mut apart = distance(&a, &far, p);
    if swap {
        apart = apart.minimum(&distance(&near, &far, p));
    }
    reduction.apply(&(&distance(&a, &near, p) - &apart).add_f64(margin).relu())
}

/// Triplet margin loss with a caller-provided differentiable distance function.
/// The three inputs have equal shapes; the distance function returns one loss per pair.
pub fn triplet_margin_with_distance(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    distance: impl Fn(&Tensor, &Tensor) -> Tensor,
    margin: f64,
    swap: bool,
    reduction: Reduction,
) -> Tensor {
    assert!(margin >= 0.0, "margin is not negative, but it is {margin}");
    let (anchor, positive) = pair(anchor, positive);
    let (anchor, negative) = pair(&anchor, negative);
    let near = distance(&anchor, &positive);
    let mut far = distance(&anchor, &negative);
    assert_eq!(near.shape(), far.shape(), "distance shapes differ");
    if swap {
        let other = distance(&positive, &negative);
        assert_eq!(far.shape(), other.shape(), "distance shapes differ");
        far = far.minimum(&other);
    }
    reduction.apply(&(&near - &far).add_f64(margin).relu())
}

/// `1 - cos(a, b)` for pairs that are alike (`y = 1`), and `max(0, cos(a, b) - margin)` for those
/// that are not (`y = -1`). Vectors run along the last axis, and `y` has the other ones.
pub fn cosine_embedding(
    a: &Tensor,
    b: &Tensor,
    y: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> Tensor {
    let (a, b) = pair(a, b);
    let (n, outer) = a.shape().split_last().expect("vectors along the last axis");
    let cos = match paired::cosine(&a, &b, *n, Guard::Square(1e-12)) {
        Some(cos) => cos.reshape(outer),
        None => {
            let dot = |a: &Tensor, b: &Tensor| (a * b).sum_axis(-1).squeeze(&[-1]);
            let size = |x: &Tensor| dot(x, x).add_f64(1e-12);
            &dot(&a, &b) / &(&size(&a) * &size(&b)).sqrt()
        }
    };
    let (cos, y) = pair(&cos, y);
    let apart = cos.add_f64(-margin).relu();
    reduction.apply(&Tensor::where_(&y.gt(0.0), &(cos.neg() + 1.0), &apart))
}

// ---- style ----

/// The products between the channels of `[n, channels, ..]` added over all positions, `[n,
/// channels, channels]`: what a layer sees of the texture of an image, without where it is.
pub fn gram(features: &Tensor) -> Tensor {
    let &[n, c, ..] = features.shape() else {
        panic!("expected [n, channels, ..], got {:?}", features.shape())
    };
    let x = features.reshape(&[n, c, features.len() / (n * c).max(1)]);
    x.mm(&x, false, true)
}

/// Style loss of one layer (Gatys and others, 2016): the squared differences between the
/// [`gram`] matrices of two feature maps `[n, channels, ..]`, added and divided by
/// `4 channels^2 positions^2`. One loss per image.
///
/// The network that makes the features, usually VGG-19, belongs to the caller, who adds up the
/// losses of its layers with the weights of choice.
pub fn gram_matrix(x: &Tensor, y: &Tensor, reduction: Reduction) -> Tensor {
    let (x, y) = pair(x, y);
    let loss = (&gram(&x) - &gram(&y))
        .square()
        .sum_axes(&[1, 2])
        .squeeze(&[1, 2]);
    let size = (x.len() / x.shape()[0].max(1)) as f64;
    reduction.apply(&loss.mul_f64(0.25 / (size * size)))
}
