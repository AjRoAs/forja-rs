//! Layers. Parameter names and layouts follow PyTorch, so its state dicts load directly.

use crate::{DType, Device, Rng, Tensor};
use std::sync::{Arc, RwLock};

#[path = "nn/group.rs"]
mod group;
#[path = "nn/lora.rs"]
mod lora;
pub use group::ParamGroup;
#[path = "nn/more.rs"]
mod more;
#[path = "nn/quant_linear.rs"]
mod quant_linear;
pub use lora::*;
pub use more::*;
pub use quant_linear::*;
#[path = "nn/sequence.rs"]
mod sequence;
pub use sequence::*;

/// A tensor shared between a layer and its optimizer. It is trainable if its type is a float one.
#[derive(Clone)]
pub struct Param(Arc<RwLock<Tensor>>);

impl Param {
    pub fn new(t: &Tensor) -> Param {
        Param(Arc::new(RwLock::new(trainable(t))))
    }
    pub fn get(&self) -> Tensor {
        self.0.read().unwrap().clone()
    }
    /// Changes the value. The type stays.
    pub fn set(&self, t: &Tensor) {
        let mut cur = self.0.write().unwrap();
        assert_eq!(cur.shape(), t.shape(), "parameter shape changed");
        *cur = trainable(&t.detach().to_dtype(cur.dtype()));
    }
    /// Changes the value and takes its type.
    pub(crate) fn replace(&self, t: &Tensor) {
        let mut cur = self.0.write().unwrap();
        assert_eq!(cur.shape(), t.shape(), "parameter shape changed");
        *cur = trainable(&t.detach());
    }
    /// Changes the type, for example to quantize the weight of a [`Linear`] or [`Embedding`].
    pub fn convert(&self, dtype: DType) {
        let mut cur = self.0.write().unwrap();
        *cur = trainable(&cur.detach().to_dtype(dtype));
    }
    /// Quantizes with an importance matrix: see [`Tensor::quantize`].
    pub fn quantize(&self, dtype: DType, importance: Option<&[f32]>) {
        let mut cur = self.0.write().unwrap();
        *cur = cur.detach().quantize(dtype, importance);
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

pub trait Module {
    fn forward(&self, x: &Tensor) -> Tensor;
    /// Parameters with dotted names.
    fn params(&self) -> Vec<(String, Param)>;
}

/// Prefixes the parameter names of a submodule.
pub fn scoped(name: impl std::fmt::Display, m: &dyn Module) -> Vec<(String, Param)> {
    m.params()
        .into_iter()
        .map(|(n, p)| (format!("{name}.{n}"), p))
        .collect()
}

fn init(shape: &[usize], fan_in: usize, rng: &mut Rng, device: &Device) -> Param {
    let bound = 1.0 / (fan_in as f32).sqrt();
    Param::new(&Tensor::uniform(shape, -bound, bound, rng, device))
}

pub struct Linear {
    pub weight: Param,
    pub bias: Option<Param>,
    /// With an adapter, `weight` and `bias` are frozen: see [`Linear::add_lora`].
    pub lora: Option<Lora>,
}

impl Linear {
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
        let Some(lora) = &self.lora else {
            let y = x.matmul_t(&self.weight.get());
            return self.bias.as_ref().map_or(y.clone(), |b| &y + &b.get());
        };
        let y = x.matmul_t(&self.weight.get().detach());
        let y = self.bias.as_ref().map_or(y.clone(), |b| &y + &b.get().detach());
        &y + &lora.forward(x)
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut params = weight_bias(&self.weight, &self.bias);
        if let Some(lora) = &self.lora {
            params.extend(lora.params());
        }
        params
    }
}

pub struct Conv2d {
    pub weight: Param,
    pub bias: Option<Param>,
    pub stride: usize,
    pub padding: usize,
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
        }
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        let y = x.conv2d(&self.weight.get(), self.stride, self.padding);
        self.bias.as_ref().map_or(y.clone(), |b| {
            let b = b.get();
            &y + &b.reshape(&[b.len(), 1, 1])
        })
    }
    fn params(&self) -> Vec<(String, Param)> {
        weight_bias(&self.weight, &self.bias)
    }
}

/// Normalizes the last axis.
pub struct LayerNorm {
    pub weight: Param,
    pub bias: Param,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(size: usize, device: &Device) -> LayerNorm {
        LayerNorm {
            weight: Param::new(&Tensor::ones(&[size], device)),
            bias: Param::new(&Tensor::zeros(&[size], device)),
            eps: 1e-5,
        }
    }
}

impl Module for LayerNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        if x.dtype().is_float() && x.dtype() != x.float_lane() {
            // The squares of ordinary activations overflow in `F16`.
            return self.forward(&x.to_dtype(DType::F32)).to_dtype(x.dtype());
        }
        let x = x - &x.mean_axis(-1);
        let std = (x.square().mean_axis(-1) + self.eps).sqrt();
        &(&(&x / &std) * &self.weight.get()) + &self.bias.get()
    }
    fn params(&self) -> Vec<(String, Param)> {
        vec![
            ("weight".into(), self.weight.clone()),
            ("bias".into(), self.bias.clone()),
        ]
    }
}

pub struct Embedding {
    pub weight: Param,
}

impl Embedding {
    pub fn new(count: usize, size: usize, rng: &mut Rng, device: &Device) -> Embedding {
        Embedding {
            weight: Param::new(&(Tensor::randn(&[count, size], rng, device) * 0.02)),
        }
    }
    /// `[idx.len(), size]`.
    pub fn forward(&self, idx: &[u32]) -> Tensor {
        self.weight.get().select(idx)
    }
    /// `[..idx.shape(), size]` for an integer tensor of any shape, which stays on the device: see
    /// [`Tensor::take_axis`].
    pub fn lookup(&self, idx: &Tensor) -> Tensor {
        self.weight.get().take_axis(0, idx)
    }
    pub fn params(&self) -> Vec<(String, Param)> {
        vec![("weight".into(), self.weight.clone())]
    }
}

/// Zeroes entries with probability `p` and rescales the rest. Call it only while training.
pub fn dropout(x: &Tensor, p: f32, rng: &mut Rng) -> Tensor {
    assert!((0.0..1.0).contains(&p), "dropout probability {p}");
    let keep = 1.0 / (1.0 - p);
    let mask = (0..x.len())
        .map(|_| if rng.uniform() < p { 0.0 } else { keep })
        .collect();
    x * &Tensor::from_vec(mask, x.shape(), x.device()).to_dtype(x.dtype())
}

/// Multi-head self-attention on `[batch, time, size]`.
pub struct SelfAttention {
    pub qkv: Linear,
    pub out: Linear,
    pub heads: usize,
    pub causal: bool,
}

impl SelfAttention {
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
    fn params(&self) -> Vec<(String, Param)> {
        [scoped("qkv", &self.qkv), scoped("out", &self.out)].concat()
    }
}

/// Pre-norm transformer block with a 4x GELU feed-forward.
pub struct TransformerBlock {
    pub norm1: LayerNorm,
    pub attn: SelfAttention,
    pub norm2: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl TransformerBlock {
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
        let x = x + &self.attn.forward(&self.norm1.forward(x));
        &x + &self
            .fc2
            .forward(&self.fc1.forward(&self.norm2.forward(&x)).gelu())
    }
    fn params(&self) -> Vec<(String, Param)> {
        [
            scoped("norm1", &self.norm1),
            scoped("attn", &self.attn),
            scoped("norm2", &self.norm2),
            scoped("fc1", &self.fc1),
            scoped("fc2", &self.fc2),
        ]
        .concat()
    }
}
