//! Transformer encoders and decoders, in training and step by step.
//!
//! Parameter names are PyTorch's `TransformerEncoderLayer` and `TransformerDecoderLayer` ones,
//! except that attention keeps `query`, `key` and `value` apart (PyTorch joins them in
//! `in_proj_weight`) and calls `out_proj` `output`.

use std::prelude::v1::*;
use super::{
    Activation, CrossCache, Dropout, KvCache, LayerNorm, Linear, Masks, Module, MultiHeadAttention,
    Param, scoped,
};
use crate::{Device, Rng, Tensor};

crate::config! {
    /// The shape of a [`TransformerEncoder`] or [`TransformerDecoder`].
    pub struct TransformerConfig {
        /// Values of a position.
        pub size: usize,
        /// Attention heads. Divides `size`.
        pub heads: usize,
        /// How many layers, one on the output of the other.
        pub layers: usize,
        /// The inner size of the feed-forward layers.
        pub feed_forward: usize,
        /// The probability of dropping a value while training.
        pub dropout: f32 = 0.0,
        /// Normalizes before each sublayer instead of after the residual sum.
        pub norm_first: bool = false,
        /// Between the two feed-forward layers.
        pub activation: Activation = Activation::Gelu,
        /// The epsilon of the layer norms.
        pub norm_eps: f32 = 1e-5,
        /// Lets a query attend to nothing: [`Tensor::quiet_softmax`].
        pub quiet_softmax: bool = false,
    }
}

/// `linear2(dropout(activation(linear1(x))))`: Burn's `PositionWiseFeedForward`.
pub struct FeedForward {
    /// From `size` to `inner`.
    pub linear1: Linear,
    /// From `inner` back to `size`.
    pub linear2: Linear,
    /// Between the two layers.
    pub activation: Activation,
    /// After the activation.
    pub dropout: Dropout,
}

impl FeedForward {
    /// With the exact GELU and without dropout.
    pub fn new(size: usize, inner: usize, rng: &mut Rng, device: &Device) -> FeedForward {
        FeedForward {
            linear1: Linear::new(size, inner, true, rng, device),
            linear2: Linear::new(inner, size, true, rng, device),
            activation: Activation::Gelu,
            dropout: Dropout::new(0.0, rng),
        }
    }
}

impl Module for FeedForward {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let x = self.activation.apply(&self.linear1.forward(x));
        self.linear2.forward(&self.dropout.forward(&x))
    }
    crate::submodules!(linear1, linear2, dropout);
}

impl TransformerConfig {
    fn attention(&self, rng: &mut Rng, device: &Device) -> MultiHeadAttention {
        let mut a = MultiHeadAttention::new(self.size, self.heads, rng, device);
        a.dropout.p = self.dropout;
        a.quiet_softmax = self.quiet_softmax;
        a
    }

    fn norm(&self, device: &Device) -> LayerNorm {
        let mut n = LayerNorm::new(self.size, device);
        n.eps = self.norm_eps;
        n
    }

    fn feed(&self, rng: &mut Rng, device: &Device) -> FeedForward {
        let mut f = FeedForward::new(self.size, self.feed_forward, rng, device);
        f.activation = self.activation;
        f.dropout.p = self.dropout;
        f
    }
}

/// One residual sublayer, with the norm before or after the sum.
fn residual(
    x: &Tensor,
    norm: &LayerNorm,
    norm_first: bool,
    drop: &Dropout,
    sublayer: impl FnOnce(&Tensor) -> Tensor,
) -> Tensor {
    if norm_first {
        x + &drop.forward(&sublayer(&norm.forward(x)))
    } else {
        norm.forward(&(x + &drop.forward(&sublayer(x))))
    }
}

/// One layer of a [`TransformerEncoder`]: attention and feed-forward layers, each added to its
/// input.
pub struct TransformerEncoderLayer {
    /// Of the sequence on itself.
    pub self_attn: MultiHeadAttention,
    /// Applied to each position.
    pub feed_forward: FeedForward,
    /// Of the attention.
    pub norm1: LayerNorm,
    /// Of the feed-forward layers.
    pub norm2: LayerNorm,
    /// Of the output of each sublayer.
    pub dropout: Dropout,
    /// Normalizes before each sublayer instead of after the sum.
    pub norm_first: bool,
}

impl TransformerEncoderLayer {
    /// A layer of the shape that `c` says.
    pub fn new(c: &TransformerConfig, rng: &mut Rng, device: &Device) -> TransformerEncoderLayer {
        TransformerEncoderLayer {
            self_attn: c.attention(rng, device),
            feed_forward: c.feed(rng, device),
            norm1: c.norm(device),
            norm2: c.norm(device),
            dropout: Dropout::new(c.dropout, rng),
            norm_first: c.norm_first,
        }
    }

    fn run(&self, x: &Tensor, attention: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        let (first, drop) = (self.norm_first, &self.dropout);
        let x = residual(x, &self.norm1, first, drop, attention);
        residual(&x, &self.norm2, first, drop, |x| {
            self.feed_forward.forward(x)
        })
    }

    /// The output for `x` `[batch, time, size]`, attending as `masks` allow.
    pub fn forward_masked(&self, x: &Tensor, masks: Masks) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, |x| self.self_attn.attend(x, x, x, masks))
    }

    /// The new positions `x`, causally after those in `cache`.
    pub fn step(&self, x: &Tensor, cache: &mut KvCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, |x| self.self_attn.step(x, cache))
    }
}

impl Module for TransformerEncoderLayer {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.forward_masked(x, Masks::default())
    }
    fn params(&self) -> Vec<(String, Param)> {
        [
            scoped("self_attn", &self.self_attn),
            self.feed_forward.params(),
            scoped("norm1", &self.norm1),
            scoped("norm2", &self.norm2),
        ]
        .concat()
    }
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("self_attn".into(), &self.self_attn),
            (String::new(), &self.feed_forward),
            ("norm1".into(), &self.norm1),
            ("norm2".into(), &self.norm2),
            ("dropout".into(), &self.dropout),
        ]
    }
    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("self_attn".into(), &mut self.self_attn),
            (String::new(), &mut self.feed_forward),
            ("norm1".into(), &mut self.norm1),
            ("norm2".into(), &mut self.norm2),
            ("dropout".into(), &mut self.dropout),
        ]
    }
}

/// A stack of [`TransformerEncoderLayer`], as `torch.nn.TransformerEncoder` with
/// `batch_first=True`.
pub struct TransformerEncoder {
    /// The layers, from the input on.
    pub layers: Vec<TransformerEncoderLayer>,
}

impl TransformerEncoder {
    /// `c.layers` layers.
    pub fn new(c: &TransformerConfig, rng: &mut Rng, device: &Device) -> TransformerEncoder {
        TransformerEncoder {
            layers: (0..c.layers)
                .map(|_| TransformerEncoderLayer::new(c, rng, device))
                .collect(),
        }
    }

    /// The output for `x` `[batch, time, size]`, with the same masks in every layer.
    pub fn forward_masked(&self, x: &Tensor, masks: Masks) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.layers
            .iter()
            .fold(x.clone(), |x, l| l.forward_masked(&x, masks))
    }

    /// One [`KvCache`] per layer, for [`TransformerEncoder::step`].
    pub fn cache(&self) -> Vec<KvCache> {
        self.layers.iter().map(|_| KvCache::new()).collect()
    }

    /// Generates step by step: the outputs for the new positions `x` alone.
    pub fn step(&self, x: &Tensor, cache: &mut [KvCache]) -> Tensor {
        let _layer = crate::profile::layer(self);
        assert_eq!(cache.len(), self.layers.len(), "one cache per layer");
        self.layers
            .iter()
            .zip(cache)
            .fold(x.clone(), |x, (l, c)| l.step(&x, c))
    }
}

impl Module for TransformerEncoder {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.forward_masked(x, Masks::default())
    }
    crate::submodules!(layers);
}

/// Masks of a decoder: over the target itself and over the memory of the encoder.
#[derive(Clone, Copy, Default)]
pub struct DecoderMasks<'a> {
    /// Over the target. Give it [`autoregressive_mask`](super::autoregressive_mask): nothing is
    /// causal without one.
    pub target: Masks<'a>,
    /// Over the memory, to hide its padding.
    pub memory: Masks<'a>,
}

/// What one decoder layer keeps between steps.
#[derive(Default)]
pub struct DecoderCache {
    /// The keys and values of the target so far.
    pub self_attn: KvCache,
    /// The keys and values of the memory, computed once.
    pub cross: CrossCache,
}

/// One layer of a [`TransformerDecoder`]: attention to the target, attention to the memory, and
/// feed-forward layers, each added to its input.
pub struct TransformerDecoderLayer {
    /// Of the target on itself.
    pub self_attn: MultiHeadAttention,
    /// Of the target on the memory.
    pub multihead_attn: MultiHeadAttention,
    /// Applied to each position.
    pub feed_forward: FeedForward,
    /// Of the attention to the target.
    pub norm1: LayerNorm,
    /// Of the attention to the memory.
    pub norm2: LayerNorm,
    /// Of the feed-forward layers.
    pub norm3: LayerNorm,
    /// Of the output of each sublayer.
    pub dropout: Dropout,
    /// Normalizes before each sublayer instead of after the sum.
    pub norm_first: bool,
}

impl TransformerDecoderLayer {
    /// A layer of the shape that `c` says.
    pub fn new(c: &TransformerConfig, rng: &mut Rng, device: &Device) -> TransformerDecoderLayer {
        TransformerDecoderLayer {
            self_attn: c.attention(rng, device),
            multihead_attn: c.attention(rng, device),
            feed_forward: c.feed(rng, device),
            norm1: c.norm(device),
            norm2: c.norm(device),
            norm3: c.norm(device),
            dropout: Dropout::new(c.dropout, rng),
            norm_first: c.norm_first,
        }
    }

    fn run(
        &self,
        x: &Tensor,
        own: impl FnOnce(&Tensor) -> Tensor,
        cross: impl FnOnce(&Tensor) -> Tensor,
    ) -> Tensor {
        let (first, drop) = (self.norm_first, &self.dropout);
        let x = residual(x, &self.norm1, first, drop, own);
        let x = residual(&x, &self.norm2, first, drop, cross);
        residual(&x, &self.norm3, first, drop, |x| {
            self.feed_forward.forward(x)
        })
    }

    /// `masks.target.attention` is usually [`autoregressive_mask`](super::autoregressive_mask);
    /// nothing is causal without it.
    pub fn decode(&self, x: &Tensor, memory: &Tensor, masks: DecoderMasks) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(
            x,
            |x| self.self_attn.attend(x, x, x, masks.target),
            |x| self.multihead_attn.attend(x, memory, memory, masks.memory),
        )
    }

    /// The new positions `x`, causally after those in `cache`. `memory` is read on the first call
    /// only.
    pub fn step(
        &self,
        x: &Tensor,
        memory: &Tensor,
        padding: Masks,
        cache: &mut DecoderCache,
    ) -> Tensor {
        let _layer = crate::profile::layer(self);
        let DecoderCache { self_attn, cross } = cache;
        self.run(
            x,
            |x| self.self_attn.step(x, self_attn),
            |x| self.multihead_attn.cross(x, memory, cross, padding),
        )
    }
}

impl Module for TransformerDecoderLayer {
    /// The layer on `x` with itself as memory.
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.decode(x, x, DecoderMasks::default())
    }
    fn params(&self) -> Vec<(String, Param)> {
        [
            scoped("self_attn", &self.self_attn),
            scoped("multihead_attn", &self.multihead_attn),
            self.feed_forward.params(),
            scoped("norm1", &self.norm1),
            scoped("norm2", &self.norm2),
            scoped("norm3", &self.norm3),
        ]
        .concat()
    }
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("self_attn".into(), &self.self_attn),
            ("multihead_attn".into(), &self.multihead_attn),
            (String::new(), &self.feed_forward),
            ("norm1".into(), &self.norm1),
            ("norm2".into(), &self.norm2),
            ("norm3".into(), &self.norm3),
            ("dropout".into(), &self.dropout),
        ]
    }
    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("self_attn".into(), &mut self.self_attn),
            ("multihead_attn".into(), &mut self.multihead_attn),
            (String::new(), &mut self.feed_forward),
            ("norm1".into(), &mut self.norm1),
            ("norm2".into(), &mut self.norm2),
            ("norm3".into(), &mut self.norm3),
            ("dropout".into(), &mut self.dropout),
        ]
    }
}

/// A stack of [`TransformerDecoderLayer`], as `torch.nn.TransformerDecoder` with
/// `batch_first=True`.
pub struct TransformerDecoder {
    /// The layers, from the target on.
    pub layers: Vec<TransformerDecoderLayer>,
}

impl TransformerDecoder {
    /// `c.layers` layers.
    pub fn new(c: &TransformerConfig, rng: &mut Rng, device: &Device) -> TransformerDecoder {
        TransformerDecoder {
            layers: (0..c.layers)
                .map(|_| TransformerDecoderLayer::new(c, rng, device))
                .collect(),
        }
    }

    /// The output for a whole `target` `[batch, time, size]` given the `memory` of the encoder. It
    /// is causal only if `masks` say so. [`TransformerDecoder::step`] goes position by position.
    pub fn decode(&self, target: &Tensor, memory: &Tensor, masks: DecoderMasks) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.layers
            .iter()
            .fold(target.clone(), |x, l| l.decode(&x, memory, masks))
    }

    /// One [`DecoderCache`] per layer, for [`TransformerDecoder::step`].
    pub fn cache(&self) -> Vec<DecoderCache> {
        self.layers
            .iter()
            .map(|_| DecoderCache::default())
            .collect()
    }

    /// Generates step by step: the outputs for the new positions `x` alone.
    pub fn step(
        &self,
        x: &Tensor,
        memory: &Tensor,
        padding: Masks,
        cache: &mut [DecoderCache],
    ) -> Tensor {
        let _layer = crate::profile::layer(self);
        assert_eq!(cache.len(), self.layers.len(), "one cache per layer");
        self.layers
            .iter()
            .zip(cache)
            .fold(x.clone(), |x, (l, c)| l.step(&x, memory, padding, c))
    }
}

impl Module for TransformerDecoder {
    /// The layers on `x` with itself as memory.
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.decode(x, x, DecoderMasks::default())
    }
    crate::submodules!(layers);
}
