//! Probability distributions with their parameters in tensors: draws, logarithms of the density,
//! entropies, and divergences between two of a kind.
//!
//! ```
//! use forja::{Device, Rng, Tensor, distribution::{Distribution, Normal, divergence}};
//! let d = Device::cpu();
//! let prior = Normal::new(Tensor::zeros(&[3], &d), Tensor::ones(&[3], &d));
//! let own = Normal::new(Tensor::ones(&[3], &d), Tensor::ones(&[3], &d));
//! let x = own.sample(&[100], &mut Rng::new(1));
//! assert_eq!(x.shape(), [100, 3]);
//! assert_eq!(own.log_prob(&x).shape(), [100, 3]);
//! assert_eq!(divergence(&own, &prior).to_vec(), [0.5; 3]);
//! ```
//!
//! The parameters of one distribution broadcast. Draws of [`Normal`] and [`Uniform`] carry the gradient of
//! their parameters; the others do not, and those of [`Gamma`], [`Beta`] and [`Dirichlet`] are made on the
//! host.

use std::prelude::v1::*;

use crate::{DType, Rng, Tensor};
use std::f64::consts::{E, PI};

/// What every distribution can do. Results have the shape of the parameters.
pub trait Distribution {
    /// Independent draws of `shape` for each set of parameters: `[shape.., parameters..]`.
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor;
    /// The logarithm of the probability of `x`, or of its density. Minus infinity out of the range.
    fn log_prob(&self, x: &Tensor) -> Tensor;
    /// The entropy, in nats. For a continuous distribution, that of its density.
    fn entropy(&self) -> Tensor;
    /// The expected value.
    fn mean(&self) -> Tensor;
    /// The variance.
    fn variance(&self) -> Tensor;
}

/// Kullback and Leibler's divergence of `p` from `q`, two distributions of a kind.
pub fn divergence<D: Kindred>(p: &D, q: &D) -> Tensor {
    p.divergence_from(q)
}

/// Distributions whose [`divergence`] is known.
pub trait Kindred: Distribution {
    /// The divergence of `self` from `q`, in nats: see [`divergence`].
    fn divergence_from(&self, q: &Self) -> Tensor;
}

/// Both with the shape they broadcast to.
fn together(a: Tensor, b: Tensor) -> (Tensor, Tensor) {
    let shape = (&a.detach() + &b.detach()).shape().to_vec();
    (a.expand(&shape), b.expand(&shape))
}
fn whole(shape: &[usize], of: &Tensor) -> Vec<usize> {
    [shape, of.shape()].concat()
}
/// `ln B(a, b)`.
fn log_beta(a: &Tensor, b: &Tensor) -> Tensor {
    &(&a.lgamma() + &b.lgamma()) - &(a + b).lgamma()
}
/// `x` where `inside`, else minus infinity.
fn only(x: Tensor, inside: &Tensor) -> Tensor {
    x.masked_fill(&!inside, f32::NEG_INFINITY)
}
/// Without the axis of the classes.
fn total(x: &Tensor) -> Tensor {
    x.sum_axis(-1).squeeze(&[-1])
}

/// The normal distribution.
#[derive(Clone)]
pub struct Normal {
    /// The mean.
    pub mean: Tensor,
    /// The standard deviation.
    pub std: Tensor,
}

impl Normal {
    /// The parameters broadcast to one shape.
    pub fn new(mean: Tensor, std: Tensor) -> Normal {
        let (mean, std) = together(mean, std);
        Normal { mean, std }
    }
}

impl Distribution for Normal {
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor {
        let z = Tensor::randn(&whole(shape, &self.mean), rng, self.mean.device()).to_dtype(self.mean.dtype());
        &self.mean + &(&self.std * &z)
    }
    fn log_prob(&self, x: &Tensor) -> Tensor {
        let z = &(x - &self.mean) / &self.std;
        (&z.square().mul_f64(-0.5) - &self.std.ln()).add_f64(-0.5 * (2.0 * PI).ln())
    }
    fn entropy(&self) -> Tensor {
        self.std.ln().add_f64(0.5 * (2.0 * PI * E).ln())
    }
    fn mean(&self) -> Tensor {
        self.mean.clone()
    }
    fn variance(&self) -> Tensor {
        self.std.square()
    }
}

impl Kindred for Normal {
    fn divergence_from(&self, q: &Normal) -> Tensor {
        let ratio = (&self.std / &q.std).square();
        let apart = (&(&self.mean - &q.mean) / &q.std).square();
        (&(&ratio + &apart).add_f64(-1.0) - &ratio.ln()).mul_f64(0.5)
    }
}

/// Any number from `lo` up to but without `hi`.
#[derive(Clone)]
pub struct Uniform {
    /// The smallest value.
    pub lo: Tensor,
    /// The end of the range.
    pub hi: Tensor,
}

impl Uniform {
    /// The parameters broadcast to one shape.
    pub fn new(lo: Tensor, hi: Tensor) -> Uniform {
        let (lo, hi) = together(lo, hi);
        Uniform { lo, hi }
    }
}

impl Distribution for Uniform {
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor {
        let u = Tensor::uniform(&whole(shape, &self.lo), 0.0, 1.0, rng, self.lo.device()).to_dtype(self.lo.dtype());
        &self.lo + &(&(&self.hi - &self.lo) * &u)
    }
    fn log_prob(&self, x: &Tensor) -> Tensor {
        let y = (&self.hi - &self.lo).ln().neg();
        let inside = &x.ge(&self.lo) & &x.lt(&self.hi);
        only(y.expand(inside.shape()), &inside)
    }
    fn entropy(&self) -> Tensor {
        (&self.hi - &self.lo).ln()
    }
    fn mean(&self) -> Tensor {
        (&self.lo + &self.hi).mul_f64(0.5)
    }
    fn variance(&self) -> Tensor {
        (&self.hi - &self.lo).square().mul_f64(1.0 / 12.0)
    }
}

impl Kindred for Uniform {
    /// Infinite if `q` does not reach everywhere that `self` does.
    fn divergence_from(&self, q: &Uniform) -> Tensor {
        let y = (&(&q.hi - &q.lo) / &(&self.hi - &self.lo)).ln();
        y.masked_fill(&(&q.lo.gt(&self.lo) | &q.hi.lt(&self.hi)), f32::INFINITY)
    }
}

/// A class out of those of the last axis, with probabilities in proportion to `exp(logits)`.
#[derive(Clone)]
pub struct Categorical {
    /// Logarithms of the probabilities, which add up to 1.
    pub logits: Tensor,
}

impl Categorical {
    /// From logits `[.., classes]`, which need not be normalized.
    pub fn new(logits: &Tensor) -> Categorical {
        Categorical { logits: logits.log_softmax(-1) }
    }
    /// From probabilities `[.., classes]`, which are divided by their sum.
    pub fn from_probabilities(p: &Tensor) -> Categorical {
        Categorical { logits: (p / &p.sum_axis(-1)).ln() }
    }
    /// `-sum p ln q`, where a probability of 0 adds nothing.
    fn against(&self, logits: &Tensor) -> Tensor {
        let p = self.logits.exp();
        total(&(&p * &logits.masked_fill(&p.eq(0.0), 0.0))).neg()
    }
    fn moment(&self, power: f32) -> Tensor {
        let n = self.logits.shape()[self.logits.rank() - 1];
        let classes = Tensor::arange(0, n as i32, 1, self.logits.device()).to_dtype(self.logits.dtype());
        total(&(&self.logits.exp() * &classes.powf(power)))
    }
}

impl Distribution for Categorical {
    /// Classes, as `I32`.
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor {
        let logits = &self.logits;
        let rows = &logits.shape()[..logits.rank() - 1];
        let count: usize = shape.iter().product();
        // Each row has its draws together, and they go first in the result.
        let drawn = logits.detach().exp().categorical(count, rng);
        let last = drawn.rank() - 1;
        let order: Vec<usize> = std::iter::once(last).chain(0..last).collect();
        drawn.permute(&order).reshape(&[shape, rows].concat())
    }
    fn log_prob(&self, x: &Tensor) -> Tensor {
        let n = self.logits.shape()[self.logits.rank() - 1];
        let x = x.to_dtype(DType::I32).unsqueeze(-1);
        let y = self.logits.expand(&[&x.shape()[..x.rank() - 1], &[n]].concat());
        y.take_along_axis(-1, &x).squeeze(&[-1])
    }
    fn entropy(&self) -> Tensor {
        self.against(&self.logits)
    }
    /// Of the number of the class.
    fn mean(&self) -> Tensor {
        self.moment(1.0)
    }
    fn variance(&self) -> Tensor {
        &self.moment(2.0) - &self.moment(1.0).square()
    }
}

impl Kindred for Categorical {
    fn divergence_from(&self, q: &Categorical) -> Tensor {
        &self.against(&q.logits) - &self.entropy()
    }
}

/// 1 with a probability of `sigmoid(logits)`, else 0.
#[derive(Clone)]
pub struct Bernoulli {
    /// `ln(p / (1 - p))`, with `p` the probability of 1.
    pub logits: Tensor,
}

impl Bernoulli {
    /// From logits.
    pub fn new(logits: Tensor) -> Bernoulli {
        Bernoulli { logits }
    }
    /// From the probability of 1.
    pub fn from_probabilities(p: &Tensor) -> Bernoulli {
        Bernoulli { logits: &p.ln() - &(&p.neg() + 1.0).ln() }
    }
}

impl Distribution for Bernoulli {
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor {
        let p = self.logits.detach().sigmoid();
        let u = Tensor::uniform(&whole(shape, &p), 0.0, 1.0, rng, p.device());
        u.lt(&p).to_dtype(p.dtype())
    }
    fn log_prob(&self, x: &Tensor) -> Tensor {
        // x ln p + (1 - x) ln(1 - p), without subtracting near numbers.
        &(x * &self.logits) - &self.logits.softplus()
    }
    fn entropy(&self) -> Tensor {
        &self.logits.softplus() - &(&self.logits * &self.logits.sigmoid())
    }
    fn mean(&self) -> Tensor {
        self.logits.sigmoid()
    }
    fn variance(&self) -> Tensor {
        &self.logits.sigmoid() * &self.logits.neg().sigmoid()
    }
}

impl Kindred for Bernoulli {
    fn divergence_from(&self, q: &Bernoulli) -> Tensor {
        let p = self.logits.sigmoid();
        let both = &q.logits.softplus() - &self.logits.softplus();
        &both + &(&p * &(&self.logits - &q.logits))
    }
}

/// The gamma distribution.
#[derive(Clone)]
pub struct Gamma {
    /// The shape parameter, `alpha`.
    pub concentration: Tensor,
    /// The rate, `beta`: the inverse of the scale.
    pub rate: Tensor,
}

impl Gamma {
    /// The parameters broadcast to one shape.
    pub fn new(concentration: Tensor, rate: Tensor) -> Gamma {
        let (concentration, rate) = together(concentration, rate);
        Gamma { concentration, rate }
    }
}

impl Distribution for Gamma {
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor {
        let a = self.concentration.detach();
        &a.expand(&whole(shape, &a)).standard_gamma(rng) / &self.rate.detach()
    }
    fn log_prob(&self, x: &Tensor) -> Tensor {
        let (a, b) = (&self.concentration, &self.rate);
        let y = &(&a.xlogy(b) + &(a - 1.0).xlogy(x)) - &(&(b * x) + &a.lgamma());
        let inside = x.ge(0.0).expand(y.shape());
        only(y, &inside)
    }
    fn entropy(&self) -> Tensor {
        let a = &self.concentration;
        let rest = &(&a.neg() + 1.0) * &a.digamma();
        &(&(a - &self.rate.ln()) + &a.lgamma()) + &rest
    }
    fn mean(&self) -> Tensor {
        &self.concentration / &self.rate
    }
    fn variance(&self) -> Tensor {
        &self.concentration / &self.rate.square()
    }
}

impl Kindred for Gamma {
    fn divergence_from(&self, q: &Gamma) -> Tensor {
        let (a, b) = (&self.concentration, &self.rate);
        let logs = &(&q.concentration * &(b / &q.rate).ln()) + &(&q.concentration.lgamma() - &a.lgamma());
        let slope = &(a - &q.concentration) * &a.digamma();
        &(&logs + &slope) + &(&(&q.rate - b) * &(a / b))
    }
}

/// The beta distribution, on `[0, 1]`.
#[derive(Clone)]
pub struct Beta {
    /// The first concentration, `alpha`.
    pub a: Tensor,
    /// The second concentration, `beta`.
    pub b: Tensor,
}

impl Beta {
    /// The parameters broadcast to one shape.
    pub fn new(a: Tensor, b: Tensor) -> Beta {
        let (a, b) = together(a, b);
        Beta { a, b }
    }
}

impl Distribution for Beta {
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor {
        let mut draw = |x: &Tensor| x.detach().expand(&whole(shape, x)).standard_gamma(rng);
        let (x, y) = (draw(&self.a), draw(&self.b));
        &x / &(&x + &y)
    }
    fn log_prob(&self, x: &Tensor) -> Tensor {
        let y = &(&self.a - 1.0).xlogy(x) + &(&self.b - 1.0).xlogy(&(&x.neg() + 1.0));
        let y = &y - &log_beta(&self.a, &self.b);
        let inside = (&x.ge(0.0) & &x.le(1.0)).expand(y.shape());
        only(y, &inside)
    }
    fn entropy(&self) -> Tensor {
        let (a, b) = (&self.a, &self.b);
        let sum = a + b;
        let each = &(&(a - 1.0) * &a.digamma()) + &(&(b - 1.0) * &b.digamma());
        &(&log_beta(a, b) - &each) + &(&(&sum - 2.0) * &sum.digamma())
    }
    fn mean(&self) -> Tensor {
        &self.a / &(&self.a + &self.b)
    }
    fn variance(&self) -> Tensor {
        let sum = &self.a + &self.b;
        &(&self.a * &self.b) / &(&sum.square() * &(&sum + 1.0))
    }
}

impl Kindred for Beta {
    fn divergence_from(&self, q: &Beta) -> Tensor {
        let (a, b) = (&self.a, &self.b);
        let logs = &log_beta(&q.a, &q.b) - &log_beta(a, b);
        let each = &(&(a - &q.a) * &a.digamma()) + &(&(b - &q.b) * &b.digamma());
        let more = &(&q.a - a) + &(&q.b - b);
        &(&logs + &each) + &(&more * &(a + b).digamma())
    }
}

/// Probabilities of several classes, those of the last axis, that add up to 1.
#[derive(Clone)]
pub struct Dirichlet {
    /// `[.., classes]`, one concentration per class.
    pub concentration: Tensor,
}

impl Dirichlet {
    /// From concentrations `[.., classes]`.
    pub fn new(concentration: Tensor) -> Dirichlet {
        Dirichlet { concentration }
    }
    /// `ln B` of the concentrations.
    fn log_norm(&self) -> Tensor {
        &total(&self.concentration.lgamma()) - &total(&self.concentration).lgamma()
    }
}

impl Distribution for Dirichlet {
    fn sample(&self, shape: &[usize], rng: &mut Rng) -> Tensor {
        let a = self.concentration.detach();
        let x = a.expand(&whole(shape, &a)).standard_gamma(rng);
        &x / &x.sum_axis(-1)
    }
    fn log_prob(&self, x: &Tensor) -> Tensor {
        &total(&(&self.concentration - 1.0).xlogy(x)) - &self.log_norm()
    }
    fn entropy(&self) -> Tensor {
        let a = &self.concentration;
        let classes = a.shape()[a.rank() - 1] as f64;
        let sum = total(a);
        let each = total(&(&(a - 1.0) * &a.digamma()));
        &(&self.log_norm() + &(&sum.add_f64(-classes) * &sum.digamma())) - &each
    }
    fn mean(&self) -> Tensor {
        &self.concentration / &self.concentration.sum_axis(-1)
    }
    fn variance(&self) -> Tensor {
        let mean = self.mean();
        &(&mean * &(&mean.neg() + 1.0)) / &(&self.concentration.sum_axis(-1) + 1.0)
    }
}

impl Kindred for Dirichlet {
    fn divergence_from(&self, q: &Dirichlet) -> Tensor {
        let a = &self.concentration;
        let slopes = &a.digamma() - &a.sum_axis(-1).digamma();
        &(&q.log_norm() - &self.log_norm()) + &total(&(&(a - &q.concentration) * &slopes))
    }
}
