//! Layers around activation functions, regularization, and the choice of an activation or a norm
//! as a value.

use std::prelude::v1::*;
use super::{BatchNorm, GroupNorm, LayerNorm, Linear, Module, Param, RmsNorm, dropout};
use crate::{Device, Rng, Tensor};
use std::sync::Mutex;

/// An activation chosen as a value, usable as a layer. Its functions are methods of [`Tensor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    /// `x`.
    Identity,
    /// `max(x, 0)`.
    Relu,
    /// `x` limited to `[0, 6]`.
    Relu6,
    /// `x` where it is positive, else `slope * x`.
    LeakyRelu(f32),
    /// `x` where it is positive, else `alpha * (e^x - 1)`.
    Elu(f32),
    /// `x` where it is positive, else `alpha * (e^(x / alpha) - 1)`.
    Celu(f32),
    /// `Elu` with the two constants of self-normalizing networks.
    Selu,
    /// The exact GELU, `x * Phi(x)`: PyTorch's default.
    Gelu,
    /// The `tanh` approximation, [`Tensor::gelu`].
    GeluTanh,
    /// `x * sigmoid(x)`, also called swish.
    Silu,
    /// `x * tanh(softplus(x))`.
    Mish,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// The hyperbolic tangent.
    Tanh,
    /// `x` limited to `[min, max]`.
    HardTanh {
        /// The lower limit.
        min: f32,
        /// The upper limit.
        max: f32,
    },
    /// `alpha * x + beta`, limited to `[0, 1]`.
    HardSigmoid {
        /// The slope. PyTorch's is 1/6, and ONNX's default 0.2.
        alpha: f32,
        /// The value at 0.
        beta: f32,
    },
    /// `x * clamp(x / 6 + 0.5, 0, 1)`.
    HardSwish,
    /// `ln(1 + e^(beta x)) / beta`.
    Softplus {
        /// How sharply it bends.
        beta: f32,
        /// Above this `beta * x` it is `x`.
        threshold: f32,
    },
    /// `x / (1 + |x|)`.
    Softsign,
    /// The logarithm of the sigmoid.
    LogSigmoid,
    /// `x - tanh(x)`.
    Tanhshrink,
    /// `x` moved by `bias` towards 0, and 0 where `|x| <= lambda`: ONNX's `Shrink`.
    Shrink {
        /// Half the width of the gap.
        lambda: f32,
        /// How far values move.
        bias: f32,
    },
    /// `x`, or 0 where `|x|` is at most this.
    HardShrink(f32),
    /// `x` moved towards 0 by this, and 0 where it would cross it.
    SoftShrink(f32),
    /// `x` above `threshold`, else `value`.
    Threshold {
        /// The largest value that is replaced.
        threshold: f32,
        /// What replaces it.
        value: f32,
    },
    /// `x` above this, else 0.
    ThresholdedRelu(f32),
    /// [`Tensor::softmax`] along this axis.
    Softmax(isize),
    /// [`Tensor::log_softmax`] along this axis.
    LogSoftmax(isize),
    /// Halves the axis: the first half gated by the sigmoid of the second.
    Glu(isize),
}

impl Activation {
    /// The function of `x`. The same as [`Module::forward`], without a place in profiles.
    pub fn apply(&self, x: &Tensor) -> Tensor {
        match *self {
            Activation::Identity => x.clone(),
            Activation::Relu => x.relu(),
            Activation::Relu6 => x.clamp(0.0, 6.0),
            Activation::LeakyRelu(slope) => x.leaky_relu(slope),
            Activation::Elu(alpha) => x.elu(alpha),
            Activation::Celu(alpha) => x.celu(alpha),
            Activation::Selu => x.selu(),
            Activation::Gelu => x.gelu_erf(),
            Activation::GeluTanh => x.gelu(),
            Activation::Silu => x.silu(),
            Activation::Mish => x.mish(),
            Activation::Sigmoid => x.sigmoid(),
            Activation::Tanh => x.tanh(),
            Activation::HardTanh { min, max } => x.clamp(min, max),
            Activation::HardSigmoid { alpha, beta } => x.hard_sigmoid(alpha, beta),
            Activation::HardSwish => x.hard_swish(),
            Activation::Softplus { beta, threshold } => x.softplus_with(beta, threshold),
            Activation::Softsign => x.softsign(),
            Activation::LogSigmoid => x.log_sigmoid(),
            Activation::Tanhshrink => x.tanhshrink(),
            Activation::Shrink { lambda, bias } => x.shrink(lambda, bias),
            Activation::HardShrink(lambda) => x.hard_shrink(lambda),
            Activation::SoftShrink(lambda) => x.soft_shrink(lambda),
            Activation::Threshold { threshold, value } => x.threshold(threshold, value),
            Activation::ThresholdedRelu(alpha) => x.thresholded_relu(alpha),
            Activation::Softmax(axis) => x.softmax(axis),
            Activation::LogSoftmax(axis) => x.log_softmax(axis),
            Activation::Glu(axis) => x.glu(axis),
        }
    }
}

impl Module for Activation {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.apply(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        Vec::new()
    }
    fn settings(&self) -> String {
        format!("{self:?}")
    }
}

/// ReLU with a learned slope for negative values: [`Tensor::prelu`].
pub struct PRelu {
    /// One value, or one per channel (axis 1).
    pub weight: Param,
}

impl PRelu {
    /// Slopes that start at 0.25, as PyTorch's: `count` is 1 or the number of channels.
    pub fn new(count: usize, device: &Device) -> PRelu {
        PRelu {
            weight: Param::new(&Tensor::full(0.25, &[count], device)),
        }
    }
}

impl Module for PRelu {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        x.prelu(&self.weight.get())
    }
    fn params(&self) -> Vec<(String, Param)> {
        vec![("weight".into(), self.weight.clone())]
    }
}

/// A leaky ReLU whose slope is drawn from `[lower, upper]` for every value while training, and is
/// their mean otherwise.
pub struct RRelu {
    /// The smallest slope.
    pub lower: f32,
    /// The largest slope.
    pub upper: f32,
    /// Whether slopes are drawn. It starts as true; [`super::ModuleExt::eval`] turns it off.
    pub training: bool,
    rng: Mutex<Rng>,
}

impl RRelu {
    /// PyTorch's defaults are `1/8` and `1/3`.
    pub fn new(lower: f32, upper: f32, rng: &mut Rng) -> RRelu {
        assert!(lower <= upper, "rrelu from {lower} to {upper}");
        RRelu {
            lower,
            upper,
            training: true,
            rng: Mutex::new(Rng::new(rng.next_u64())),
        }
    }
}

impl Module for RRelu {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        if !self.training {
            return x.leaky_relu((self.lower + self.upper) / 2.0);
        }
        let slopes = Tensor::uniform(
            x.shape(),
            self.lower,
            self.upper,
            &mut self.rng.lock().unwrap(),
            x.device(),
        );
        let positive = x.gt(0.0);
        let negative = &x.masked_fill(&positive, 0.0) * &slopes.to_dtype(x.dtype());
        Tensor::where_(&positive, x, &negative)
    }
    fn params(&self) -> Vec<(String, Param)> {
        Vec::new()
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        Some(&self.rng)
    }
    fn settings(&self) -> String {
        format!("lower={}, upper={}", self.lower, self.upper)
    }
}

/// [`dropout`] as a layer, which knows whether the model is training.
pub struct Dropout {
    /// The probability of dropping each value.
    pub p: f32,
    /// Whether it drops any. It starts as true; [`super::ModuleExt::eval`] turns it off.
    pub training: bool,
    rng: Mutex<Rng>,
}

impl Dropout {
    pub(crate) fn draw(&self) -> std::sync::MutexGuard<'_, Rng> {
        self.rng.lock().unwrap()
    }

    /// Panics unless `p` is in `[0, 1)`. It takes one number of `rng`, to seed a generator of its
    /// own.
    pub fn new(p: f32, rng: &mut Rng) -> Dropout {
        assert!((0.0..1.0).contains(&p), "dropout probability {p}");
        Dropout {
            p,
            training: true,
            rng: Mutex::new(Rng::new(rng.next_u64())),
        }
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        if !self.training || self.p == 0.0 {
            return x.clone();
        }
        dropout(x, self.p, &mut self.rng.lock().unwrap())
    }
    fn params(&self) -> Vec<(String, Param)> {
        Vec::new()
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        Some(&self.rng)
    }
    fn settings(&self) -> String {
        format!("p={}", self.p)
    }
}

/// Alpha dropout preserves the mean and variance of self-normalizing activations.
pub struct AlphaDropout {
    /// The probability of dropping an element.
    pub p: f32,
    /// Whether it drops anything: without it the input passes unchanged.
    pub training: bool,
    rng: Mutex<Rng>,
}

impl AlphaDropout {
    /// Starts in training mode, with a generator seeded from `rng`. Panics if `p` is not in `0..=1`.
    pub fn new(p: f32, rng: &mut Rng) -> AlphaDropout {
        assert!((0.0..=1.0).contains(&p), "alpha dropout probability {p}");
        AlphaDropout {
            p,
            training: true,
            rng: Mutex::new(Rng::new(rng.next_u64())),
        }
    }
}

impl Module for AlphaDropout {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        assert!(
            (0.0..=1.0).contains(&self.p),
            "alpha dropout probability {}",
            self.p
        );
        if !self.training || self.p == 0.0 {
            return x.clone();
        }
        if self.p == 1.0 {
            return x.mul_f64(0.0);
        }
        let mask = Tensor::uniform(
            x.shape(),
            0.0,
            1.0,
            &mut self.rng.lock().unwrap(),
            x.device(),
        )
        .ge(self.p)
        .to_dtype(x.dtype());
        let alpha = -1.7580993408473766f64;
        let p = self.p as f64;
        let scale = ((1.0 - p) * (1.0 + p * alpha * alpha)).sqrt().recip();
        let bias = -scale * alpha * p;
        let dropped = (&mask * -1.0).add_f64(1.0).mul_f64(alpha);
        (&(x * &mask) + &dropped).mul_f64(scale).add_f64(bias)
    }
    fn params(&self) -> Vec<(String, Param)> {
        Vec::new()
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        Some(&self.rng)
    }
    fn settings(&self) -> String {
        format!("p={}", self.p)
    }
}

/// Adds normal noise of deviation `std` while training.
pub struct GaussianNoise {
    /// The deviation of the noise.
    pub std: f32,
    /// Whether it adds any. It starts as true; [`super::ModuleExt::eval`] turns it off.
    pub training: bool,
    rng: Mutex<Rng>,
}

impl GaussianNoise {
    /// Panics if `std` is negative or not finite. It takes one number of `rng`, to seed its own.
    pub fn new(std: f32, rng: &mut Rng) -> GaussianNoise {
        assert!(std.is_finite() && std >= 0.0, "noise of deviation {std}");
        GaussianNoise {
            std,
            training: true,
            rng: Mutex::new(Rng::new(rng.next_u64())),
        }
    }
}

impl Module for GaussianNoise {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        if !self.training || self.std == 0.0 {
            return x.clone();
        }
        let noise = Tensor::normal(
            x.shape(),
            0.0,
            self.std,
            &mut self.rng.lock().unwrap(),
            x.device(),
        );
        x + &noise.to_dtype(x.dtype())
    }
    fn params(&self) -> Vec<(String, Param)> {
        Vec::new()
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        Some(&self.rng)
    }
    fn settings(&self) -> String {
        format!("std={}", self.std)
    }
}

/// `silu(x W1^T) * (x W2^T)`: the gated layer of LLaMA-like feed-forward blocks.
pub struct SwiGlu {
    /// `W1`, the gate.
    pub linear_inner: Linear,
    /// `W2`, what is gated.
    pub linear_outer: Linear,
}

impl SwiGlu {
    /// Two linear layers from `input` to `output`.
    pub fn new(input: usize, output: usize, bias: bool, rng: &mut Rng, device: &Device) -> SwiGlu {
        SwiGlu {
            linear_inner: Linear::new(input, output, bias, rng, device),
            linear_outer: Linear::new(input, output, bias, rng, device),
        }
    }
}

impl Module for SwiGlu {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.linear_inner
            .forward(x)
            .swiglu(&self.linear_outer.forward(x))
    }
    crate::submodules!(linear_inner, linear_outer);
}

/// A normalization chosen as a value: see [`Normalization::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// [`BatchNorm`].
    Batch,
    /// [`LayerNorm`].
    Layer,
    /// [`RmsNorm`].
    Rms,
    /// Over this many groups of channels.
    Group(usize),
    /// Every channel on its own.
    Instance,
}

/// One of the normalization layers.
pub enum Normalization {
    /// Over the batch, by channel.
    Batch(BatchNorm),
    /// Over the last axis.
    Layer(LayerNorm),
    /// Over the last axis, without a mean.
    Rms(RmsNorm),
    /// Over groups of channels.
    Group(GroupNorm),
}

impl Normalization {
    /// `size` is the number of channels (axis 1), or the last axis for `Layer` and `Rms`.
    pub fn new(kind: NormKind, size: usize, device: &Device) -> Normalization {
        match kind {
            NormKind::Batch => Normalization::Batch(BatchNorm::new(size, device)),
            NormKind::Layer => Normalization::Layer(LayerNorm::new(size, device)),
            NormKind::Rms => Normalization::Rms(RmsNorm::new(size, device)),
            NormKind::Group(groups) => Normalization::Group(GroupNorm::new(groups, size, device)),
            NormKind::Instance => Normalization::Group(GroupNorm::new(size, size, device)),
        }
    }

    fn inner(&self) -> &dyn Module {
        match self {
            Normalization::Batch(m) => m,
            Normalization::Layer(m) => m,
            Normalization::Rms(m) => m,
            Normalization::Group(m) => m,
        }
    }
}

impl Module for Normalization {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.inner().forward(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        self.inner().params()
    }
    fn set_training(&mut self, training: bool) {
        if let Normalization::Batch(m) = self {
            m.set_training(training);
        }
    }
    fn kind(&self) -> String {
        self.inner().kind()
    }
}
