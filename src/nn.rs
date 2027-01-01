//! Layers. Parameter names and layouts follow PyTorch, so its state dicts load directly.

use std::prelude::v1::*;
use crate::{ConvOptions, DType, Device, Rng, Tensor};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[path = "nn/activations.rs"]
mod activations;
#[path = "nn/adaptive_softmax.rs"]
mod adaptive_softmax;
#[path = "nn/attention.rs"]
mod attention_layers;
#[path = "nn/config.rs"]
mod config;
#[path = "nn/fractional_pool.rs"]
mod fractional_pool;
#[path = "nn/group.rs"]
mod group;
#[path = "nn/init.rs"]
mod initializer;
#[path = "nn/latent.rs"]
mod latent;
#[path = "nn/layers.rs"]
mod layers;
#[path = "nn/lora.rs"]
mod lora;
#[path = "nn/mamba.rs"]
mod mamba;
#[path = "nn/mamba2.rs"]
mod mamba2;
#[path = "nn/moe.rs"]
mod moe;
#[path = "nn/module.rs"]
mod module;
#[path = "nn/more.rs"]
mod more;
#[path = "nn/quant_linear.rs"]
mod quant_linear;
#[path = "nn/quantizer.rs"]
mod quantizer;
#[path = "nn/recurrent.rs"]
mod recurrent;
#[path = "nn/rwkv.rs"]
mod rwkv;
#[path = "nn/rwkv7.rs"]
mod rwkv7;
#[path = "nn/pool.rs"]
mod pool;
#[path = "nn/sequence.rs"]
mod sequence;
#[path = "nn/spectral.rs"]
mod spectral;
#[cfg(feature = "std")]
#[path = "nn/sync_batch_norm.rs"]
mod sync_batch_norm;
#[path = "nn/transformer.rs"]
mod transformer;
pub use activations::*;
pub use adaptive_softmax::*;
pub use attention_layers::*;
pub use config::*;
pub use fractional_pool::*;
pub use group::ParamGroup;
pub use initializer::*;
pub use latent::*;
pub use layers::*;
pub use lora::*;
#[cfg(feature = "std")]
pub(crate) use lora::each_adapter;
pub use mamba::*;
pub use mamba2::*;
pub use moe::*;
pub use module::*;
pub use more::*;
pub use quant_linear::*;
use quantizer::Observer;
pub use quantizer::{QuantWeight, Quantizer};
pub use recurrent::*;
pub use rwkv::*;
pub use rwkv7::*;
pub use pool::*;
pub use sequence::*;
#[doc(hidden)]
pub use serde_json::{Map as JsonMap, Value as JsonValue};
pub use spectral::*;
#[cfg(feature = "std")]
pub use sync_batch_norm::*;
pub use transformer::*;

/// A tensor shared between a layer and its optimizer. It is trainable if its type is a float one
/// and it is not frozen. A [`Quantizer`] can leave a [`QuantWeight`] in its place.
#[derive(Clone)]
pub struct Param(Arc<ParamState>);

struct ParamState {
    value: RwLock<Held>,
    frozen: AtomicBool,
    /// Records the inputs of the layer during a calibration. The flag says that there is one, to
    /// look without the lock.
    watched: AtomicBool,
    observer: Mutex<Option<Arc<Observer>>>,
}

enum Held {
    Tensor(Tensor),
    Quantized(Arc<QuantWeight>),
}

impl Param {
    /// A parameter that trains, with the value of `t` and without its history.
    pub fn new(t: &Tensor) -> Param {
        Param(Arc::new(ParamState {
            value: RwLock::new(Held::Tensor(trainable(t))),
            frozen: AtomicBool::new(false),
            watched: AtomicBool::new(false),
            observer: Mutex::new(None),
        }))
    }
    /// The value. That of a [`QuantWeight`] is opened to `F32` in every call.
    pub fn get(&self) -> Tensor {
        match &*self.0.value.read().unwrap() {
            Held::Tensor(t) => t.clone(),
            Held::Quantized(q) => q.dequantize(),
        }
    }
    /// What a [`Quantizer`] left here, if it did.
    pub fn quantized(&self) -> Option<Arc<QuantWeight>> {
        match &*self.0.value.read().unwrap() {
            Held::Tensor(_) => None,
            Held::Quantized(q) => Some(q.clone()),
        }
    }
    fn put_quantized(&self, w: QuantWeight) {
        *self.0.value.write().unwrap() = Held::Quantized(Arc::new(w));
    }
    /// Whether it holds a tensor of floats.
    fn holds_floats(&self) -> bool {
        match &*self.0.value.read().unwrap() {
            Held::Tensor(t) => t.dtype().is_float(),
            // It can be quantized again.
            Held::Quantized(_) => true,
        }
    }
    fn shape(&self) -> Vec<usize> {
        match &*self.0.value.read().unwrap() {
            Held::Tensor(t) => t.shape().to_vec(),
            Held::Quantized(q) => q.shape(),
        }
    }
    fn observe(&self, observer: Option<Arc<Observer>>) {
        self.0.watched.store(observer.is_some(), Ordering::Release);
        *self.0.observer.lock().unwrap() = observer;
    }
    fn record(&self, x: &Tensor) {
        if self.0.watched.load(Ordering::Acquire) {
            let observer = self.0.observer.lock().unwrap().clone();
            observer.inspect(|o| o.record(x));
        }
    }
    /// `x W^T`, reading a quantized weight as it is. With `frozen`, without gradient for `W`.
    fn product(&self, x: &Tensor, frozen: bool) -> Tensor {
        self.record(x);
        match self.quantized() {
            Some(q) => q.product(x),
            None if frozen => x.matmul_t(&self.get().detach()),
            None => x.matmul_t(&self.get()),
        }
    }
    /// The convolution of `x` with a quantized weight; `None` if it is not.
    fn quantized_conv(&self, x: &Tensor, o: impl FnOnce() -> ConvOptions) -> Option<Tensor> {
        self.record(x);
        Some(self.quantized()?.convolve(x, &o()))
    }
    /// Stores the value `f` makes from the current one, tracked unless frozen.
    fn change(&self, f: impl FnOnce(&Tensor) -> Tensor) {
        let mut cur = self.0.value.write().unwrap();
        let new = match &*cur {
            Held::Tensor(t) => f(t),
            Held::Quantized(q) => f(&q.dequantize()),
        };
        *cur = Held::Tensor(if self.0.frozen.load(Ordering::Relaxed) {
            new.detach()
        } else {
            trainable(&new)
        });
    }
    /// Changes the value. The type stays, and a quantized one is quantized again.
    pub fn set(&self, t: &Tensor) {
        if let Some(q) = self.quantized() {
            assert_eq!(q.shape(), t.shape(), "parameter shape changed");
            return self.put_quantized(q.with_values(&t.detach()));
        }
        self.change(|cur| {
            assert_eq!(cur.shape(), t.shape(), "parameter shape changed");
            t.detach().to_dtype(cur.dtype()).split_as(cur)
        });
    }
    /// One step of an optimizer in place, as [`Tensor::optimize`].
    pub(crate) fn optimize(&self, s: &crate::backend::Step, states: &mut [Tensor], g: &Tensor) -> bool {
        match &mut *self.0.value.write().unwrap() {
            Held::Tensor(t) => t.optimize(s, states, g),
            Held::Quantized(_) => false,
        }
    }
    /// Changes the value and takes its type.
    pub(crate) fn replace(&self, t: &Tensor) {
        self.change(|cur| {
            assert_eq!(cur.shape(), t.shape(), "parameter shape changed");
            t.split_as(cur)
        });
    }
    /// [`Param::replace`] that also takes how the new value is [split](crate::shard).
    pub(crate) fn replace_whole(&self, t: &Tensor) {
        self.change(|_| t.detach());
    }
    /// Holds a computed value with its history, for [`Reparameterized`].
    pub(crate) fn assign(&self, t: Tensor) {
        assert_eq!(self.shape(), t.shape(), "parameter shape changed");
        *self.0.value.write().unwrap() = Held::Tensor(t);
    }
    /// With `false` the parameter gets no gradient, so optimizers leave it alone and
    /// [`Tensor::backward`] skips the work that only led to it.
    pub fn set_require_grad(&self, require_grad: bool) {
        self.0.frozen.store(!require_grad, Ordering::Relaxed);
        if self.quantized().is_none() {
            self.change(Tensor::detach);
        }
    }
    /// Whether training changes it: false if it is frozen, quantized or not of a float type.
    pub fn requires_grad(&self) -> bool {
        let trains = self.quantized().is_none() && self.get().dtype().is_float();
        trains && !self.0.frozen.load(Ordering::Relaxed)
    }
    /// Moves the value to `device`. Every holder of this parameter sees the move.
    pub fn to_device(&self, device: &Device) {
        if let Some(q) = self.quantized() {
            return self.put_quantized(q.to_device(device));
        }
        self.change(|cur| cur.detach().to_device(device));
    }
    /// Changes the type, for example to quantize the weight of a [`Linear`] or [`Embedding`].
    pub fn convert(&self, dtype: DType) {
        self.change(|cur| cur.detach().to_dtype(dtype));
    }
    /// Quantizes with an importance matrix: see [`Tensor::quantize`].
    pub fn quantize(&self, dtype: DType, importance: Option<&[f32]>) {
        let new = self.get().detach().quantize(dtype, importance);
        *self.0.value.write().unwrap() = Held::Tensor(new);
    }
    /// Whether both are the same parameter, not merely equal values.
    pub fn same(&self, other: &Param) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

fn trainable(t: &Tensor) -> Tensor {
    if t.dtype().is_float() {
        t.requires_grad()
    } else {
        t.detach()
    }
}

fn init(shape: &[usize], fan_in: usize, rng: &mut Rng, device: &Device) -> Param {
    let bound = 1.0 / (fan_in as f32).sqrt();
    Param::new(&Tensor::uniform(shape, -bound, bound, rng, device))
}

/// `x W^T + b` over the last axis, as `torch.nn.Linear`.
pub struct Linear {
    /// `[output, input]`, as in PyTorch.
    pub weight: Param,
    /// `[output]`.
    pub bias: Option<Param>,
    /// With an adapter, `weight` and `bias` are frozen: see [`Linear::add_lora`].
    pub lora: Option<Lora>,
}

impl Linear {
    /// Weights drawn as PyTorch does, uniform in `±1 / sqrt(input)`.
    pub fn new(input: usize, output: usize, bias: bool, rng: &mut Rng, device: &Device) -> Linear {
        Linear {
            weight: init(&[output, input], input, rng, device),
            bias: bias.then(|| init(&[output], input, rng, device)),
            lora: None,
        }
    }
}

fn weight_bias(weight: &Param, bias: &Option<Param>) -> Vec<(String, Param)> {
    let bias = bias.iter().map(|b| ("bias".to_string(), b.clone()));
    std::iter::once(("weight".to_string(), weight.clone()))
        .chain(bias)
        .collect()
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let Some(lora) = &self.lora else {
            let y = self.weight.product(x, false);
            return self.bias.as_ref().map_or(y.clone(), |b| &y + &b.get());
        };
        let y = self.weight.product(x, true);
        let y = self
            .bias
            .as_ref()
            .map_or(y.clone(), |b| &y + &b.get().detach());
        &y + &lora.forward(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut params = weight_bias(&self.weight, &self.bias);
        if let Some(lora) = &self.lora {
            params.extend(lora.params());
        }
        params
    }
    fn set_training(&mut self, training: bool) {
        if let Some(l) = &mut self.lora {
            l.set_training(training);
        }
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        self.lora.as_ref()?.rng()
    }
    fn lora_slot(&mut self) -> Option<&mut dyn LoraTarget> {
        Some(self)
    }
}

/// 2-D convolution of `[n, c, h, w]`, with one stride and one padding for both axes. [`Conv`] has
/// the rest of the options.
pub struct Conv2d {
    /// `[output, input, kernel, kernel]`.
    pub weight: Param,
    /// `[output]`.
    pub bias: Option<Param>,
    /// From one output to the next, on both axes.
    pub stride: usize,
    /// Zeros on each of the four sides.
    pub padding: usize,
    /// With an adapter, `weight` and `bias` are frozen: see [`Conv2d::add_lora`].
    pub lora: Option<Lora>,
}

impl Conv2d {
    /// Square kernel, one group. Set `stride` and `padding` on the returned value.
    pub fn new(
        input: usize,
        output: usize,
        kernel: usize,
        bias: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> Conv2d {
        let fan_in = input * kernel * kernel;
        Conv2d {
            weight: init(&[output, input, kernel, kernel], fan_in, rng, device),
            bias: bias.then(|| init(&[output], fan_in, rng, device)),
            stride: 1,
            padding: 0,
            lora: None,
        }
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let options = || {
            ConvOptions::default()
                .stride(&[self.stride; 2])
                .padding(&[self.padding; 2])
        };
        // An adapter needs the values of the weight.
        let quantized = self
            .lora
            .is_none()
            .then(|| self.weight.quantized_conv(x, options));
        let y = quantized.flatten().unwrap_or_else(|| {
            adapted_conv(x, &self.weight, self.lora.as_ref(), |x, w| x.conv2d(w, self.stride, self.padding))
        });
        self.bias.as_ref().map_or(y.clone(), |b| {
            let b = b.get();
            let b = if self.lora.is_some() { b.detach() } else { b };
            &y + &b.reshape(&[b.len(), 1, 1])
        })
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut params = weight_bias(&self.weight, &self.bias);
        params.extend(self.lora.iter().flat_map(Lora::params));
        params
    }
    fn set_training(&mut self, training: bool) {
        if let Some(l) = &mut self.lora {
            l.set_training(training);
        }
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        self.lora.as_ref()?.rng()
    }
    fn lora_slot(&mut self) -> Option<&mut dyn LoraTarget> {
        Some(self)
    }
}

/// Normalizes the last axis.
pub struct LayerNorm {
    /// One multiplier per element of the last axis.
    pub weight: Param,
    /// What is added afterwards.
    pub bias: Option<Param>,
    /// Added to the variance.
    pub eps: f32,
}

impl LayerNorm {
    /// The identity after normalizing, with a bias and `eps = 1e-5`.
    pub fn new(size: usize, device: &Device) -> LayerNorm {
        LayerNorm {
            weight: Param::new(&Tensor::ones(&[size], device)),
            bias: Some(Param::new(&Tensor::zeros(&[size], device))),
            eps: 1e-5,
        }
    }
    /// A scale alone, as PyTorch's `bias=False`.
    pub fn without_bias(size: usize, device: &Device) -> LayerNorm {
        LayerNorm {
            bias: None,
            ..LayerNorm::new(size, device)
        }
    }
}

/// The last axis of `x` normalized and then scaled and shifted, both as long as that axis: what
/// [`LayerNorm`] computes, for weights that are not parameters.
pub fn layer_norm_scaled(x: &Tensor, eps: f32, scale: &Tensor, shift: Option<&Tensor>) -> Tensor {
    let n = x.shape().last().copied().unwrap_or(1);
    assert!(
        scale.len() == n && shift.is_none_or(|s| s.len() == n),
        "a scale of {:?} for {:?}",
        scale.shape(),
        x.shape()
    );
    if let Some(y) = x.normalize_scaled(x.len() / n.max(1), eps, scale, shift, 1) {
        return y;
    }
    if let Some(y) = x.normalize_tracked(eps, scale, shift) {
        return y;
    }
    if scale.dtype() == x.dtype()
        && let Some(y) = x.narrow_norm(crate::backend::NormKind::Layer, eps, Some(&scale.reshape(&[n])), shift)
    {
        return y;
    }
    let same = scale.dtype() == x.dtype() && shift.is_none_or(|s| s.dtype() == x.dtype());
    if same && x.dtype().is_float() && x.dtype() != x.float_lane() {
        // Rounded once, not after each step.
        let [x32, scale] = [x, scale].map(|t| t.to_dtype(DType::F32));
        let shift = shift.map(|t| t.to_dtype(DType::F32));
        return layer_norm_scaled(&x32, eps, &scale, shift.as_ref()).to_dtype(x.dtype());
    }
    let y = &x.normalize(&[-1], eps) * scale;
    match shift {
        Some(shift) => &y + shift,
        None => y,
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        if x.dtype().is_float() && x.dtype() != x.float_lane() {
            let (w, b) = (self.weight.get(), self.bias.as_ref().map(Param::get));
            if let Some(y) = x.narrow_norm(crate::backend::NormKind::Layer, self.eps, Some(&w), b.as_ref()) {
                return y;
            }
            // The squares of ordinary activations overflow in `F16`.
            return self.forward(&x.to_dtype(DType::F32)).to_dtype(x.dtype());
        }
        let (w, b) = (self.weight.get(), self.bias.as_ref().map(Param::get));
        layer_norm_scaled(x, self.eps, &w, b.as_ref())
    }
    fn params(&self) -> Vec<(String, Param)> {
        weight_bias(&self.weight, &self.bias)
    }
}

/// A table of vectors that is read by index, as `torch.nn.Embedding`.
pub struct Embedding {
    /// `[count, size]`.
    pub weight: Param,
    /// With an adapter, `weight` is frozen: see [`Embedding::add_lora`].
    pub lora: Option<Lora>,
}

impl Embedding {
    /// Values drawn from a normal distribution of deviation 0.02, as GPT-2. PyTorch's is 1.
    pub fn new(count: usize, size: usize, rng: &mut Rng, device: &Device) -> Embedding {
        Embedding {
            weight: Param::new(&(Tensor::randn(&[count, size], rng, device) * 0.02)),
            lora: None,
        }
    }
    /// `[idx.len(), size]`.
    pub fn forward(&self, idx: &[u32]) -> Tensor {
        let _layer = crate::profile::layer(self);
        if let (Some(q), None) = (self.weight.quantized(), &self.lora) {
            return q.rows(|t| t.select(idx));
        }
        let w = self.weight.get();
        let Some(l) = &self.lora else {
            return w.select(idx);
        };
        let a = l.a.get().transpose(0, 1).select(idx);
        &w.detach().select(idx) + &(a.matmul_t(&l.b.get()) * l.scale)
    }
    /// `[..idx.shape(), size]` for an integer tensor of any shape, which stays on the device: see
    /// [`Tensor::take_axis`].
    pub fn lookup(&self, idx: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        if let (Some(q), None) = (self.weight.quantized(), &self.lora) {
            return q.rows(|t| t.take_axis(0, idx));
        }
        let w = self.weight.get();
        let Some(l) = &self.lora else {
            return w.take_axis(0, idx);
        };
        let a = l.a.get().transpose(0, 1).take_axis(0, idx);
        &w.detach().take_axis(0, idx) + &(a.matmul_t(&l.b.get()) * l.scale)
    }
    /// The table and, with an adapter, its two matrices under PEFT's names.
    pub fn params(&self) -> Vec<(String, Param)> {
        let mut params = vec![("weight".to_string(), self.weight.clone())];
        if let Some(l) = &self.lora {
            params.push(("lora_embedding_A".into(), l.a.clone()));
            params.push(("lora_embedding_B".into(), l.b.clone()));
        }
        params
    }
}

impl Module for Embedding {
    /// [`Embedding::lookup`].
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.lookup(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        Embedding::params(self)
    }
    fn lora_slot(&mut self) -> Option<&mut dyn LoraTarget> {
        Some(self)
    }
}

/// Zeroes entries with probability `p` and rescales the rest: [`Tensor::dropout_seeded`] with a seed
/// drawn from `rng`. Call it only while training.
pub fn dropout(x: &Tensor, p: f32, rng: &mut Rng) -> Tensor {
    x.dropout_seeded(p, rng.next_u64())
}

/// Multi-head self-attention on `[batch, time, size]`.
pub struct SelfAttention {
    /// Queries, keys and values in one layer of `3 * size` outputs.
    pub qkv: Linear,
    /// What joins the heads.
    pub out: Linear,
    /// How many heads `size` is split over.
    pub heads: usize,
    /// Whether each position only sees itself and those before it.
    pub causal: bool,
}

impl SelfAttention {
    /// Panics unless `heads` divides `size`.
    pub fn new(
        size: usize,
        heads: usize,
        causal: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> SelfAttention {
        assert_eq!(size % heads, 0, "{size} is not divisible by {heads} heads");
        SelfAttention {
            qkv: Linear::new(size, 3 * size, true, rng, device),
            out: Linear::new(size, size, true, rng, device),
            heads,
            causal,
        }
    }
}

impl Module for SelfAttention {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let &[b, t, size] = x.shape() else {
            panic!("expected [batch, time, size], got {:?}", x.shape())
        };
        let (h, hd) = (self.heads, size / self.heads);
        let qkv = self.qkv.forward(x);
        let part = |i: usize, axes: [usize; 4]| {
            qkv.narrow(-1, i * size, size)
                .reshape(&[b, t, h, hd])
                .permute(&axes)
        };
        let (q, k, v) = (
            part(0, [0, 2, 1, 3]),
            part(1, [0, 2, 3, 1]),
            part(2, [0, 2, 1, 3]),
        );
        let mut scores = q.matmul(&k).mul_f64(1.0 / (hd as f64).sqrt());
        if self.causal {
            let mask = (0..t * t)
                .map(|i| if i % t > i / t { -1e9 } else { 0.0 })
                .collect();
            let mask = Tensor::from_vec(mask, &[t, t], x.device());
            scores = &scores + &mask.to_dtype(scores.dtype());
        }
        let y = scores.softmax(-1).matmul(&v);
        self.out
            .forward(&y.permute(&[0, 2, 1, 3]).reshape(&[b, t, size]))
    }
    crate::submodules!(qkv, out);
}

/// Pre-norm transformer block with a 4x GELU feed-forward.
pub struct TransformerBlock {
    /// Before the attention.
    pub norm1: LayerNorm,
    /// The attention, added to its input.
    pub attn: SelfAttention,
    /// Before the feed-forward layers.
    pub norm2: LayerNorm,
    /// From `size` to `4 * size`.
    pub fc1: Linear,
    /// From `4 * size` back to `size`.
    pub fc2: Linear,
}

impl TransformerBlock {
    /// Panics unless `heads` divides `size`.
    pub fn new(
        size: usize,
        heads: usize,
        causal: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> TransformerBlock {
        TransformerBlock {
            norm1: LayerNorm::new(size, device),
            attn: SelfAttention::new(size, heads, causal, rng, device),
            norm2: LayerNorm::new(size, device),
            fc1: Linear::new(size, 4 * size, true, rng, device),
            fc2: Linear::new(4 * size, size, true, rng, device),
        }
    }
}

impl Module for TransformerBlock {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let x = x + &self.attn.forward(&self.norm1.forward(x));
        &x + &self
            .fc2
            .forward(&self.fc1.forward(&self.norm2.forward(&x)).gelu())
    }
    crate::submodules!(norm1, attn, norm2, fc1, fc2);
}
