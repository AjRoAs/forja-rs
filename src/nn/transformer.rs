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
        pub size: usize,
        pub heads: usize,
        pub layers: usize,
        pub feed_forward: usize,
        pub dropout: f32 = 0.0,
        /// Normalizes before each sublayer instead of after the residual sum.
        pub norm_first: bool = false,
        pub activation: Activation = Activation::Gelu,
        pub norm_eps: f32 = 1e-5,
        pub quiet_softmax: bool = false,
    }
}

/// `linear2(dropout(activation(linear1(x))))`: Burn's `PositionWiseFeedForward`.
pub struct FeedForward {
    pub linear1: Linear,
    pub linear2: Linear,
    pub activation: Activation,
    pub dropout: Dropout,
}

impl FeedForward {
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

pub struct TransformerEncoderLayer {
    pub self_attn: MultiHeadAttention,
    pub feed_forward: FeedForward,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub dropout: Dropout,
    pub norm_first: bool,
}

impl TransformerEncoderLayer {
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

pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
}

impl TransformerEncoder {
    pub fn new(c: &TransformerConfig, rng: &mut Rng, device: &Device) -> TransformerEncoder {
        TransformerEncoder {
            layers: (0..c.layers)
                .map(|_| TransformerEncoderLayer::new(c, rng, device))
                .collect(),
        }
    }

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
    pub target: Masks<'a>,
    pub memory: Masks<'a>,
}

/// What one decoder layer keeps between steps.
#[derive(Default)]
pub struct DecoderCache {
    pub self_attn: KvCache,
    pub cross: CrossCache,
}

pub struct TransformerDecoderLayer {
    pub self_attn: MultiHeadAttention,
    pub multihead_attn: MultiHeadAttention,
    pub feed_forward: FeedForward,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub norm3: LayerNorm,
    pub dropout: Dropout,
    pub norm_first: bool,
}

impl TransformerDecoderLayer {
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

pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
}

impl TransformerDecoder {
    pub fn new(c: &TransformerConfig, rng: &mut Rng, device: &Device) -> TransformerDecoder {
        TransformerDecoder {
            layers: (0..c.layers)
                .map(|_| TransformerDecoderLayer::new(c, rng, device))
                .collect(),
        }
    }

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
