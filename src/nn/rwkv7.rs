//! RWKV-v7 (Goose) sequence layers built on [`Tensor::wkv7`]: [`Rwkv7TimeMix`], [`Rwkv7ChannelMix`], [`Rwkv7Block`] and
//! [`Rwkv7Config`].

use std::prelude::v1::*;
use super::rwkv::{mix, shift};
use super::{GroupNorm, LayerNorm, Linear, Module, Param, RwkvCache};
use crate::{Device, Rng, Tensor};

crate::config! {
    /// The shape of an [`Rwkv7Block`].
    pub struct Rwkv7Config {
        /// Model hidden dimension.
        pub size: usize,
        /// Number of heads (must divide `size`). Published models have 64 values in each.
        pub heads: usize,
        /// Hidden dimension of the channel-mixing sublayer.
        pub feed_forward: usize,
        /// Rank of `w1` and `w2`; `0` takes that of the published models for this `size`, as in the next three.
        pub decay_rank: usize = 0,
        /// Rank of `a1` and `a2`.
        pub rate_rank: usize = 0,
        /// Rank of `v1` and `v2`.
        pub value_rank: usize = 0,
        /// Rank of `g1` and `g2`.
        pub gate_rank: usize = 0,
        /// Epsilon of the layer norms. That of the heads is 64 times larger.
        pub norm_eps: f32 = 1e-5,
    }
}

impl Rwkv7Config {
    /// The ranks of the decay, the learning rate, the mix with the first layer and the gate.
    fn ranks(&self) -> [usize; 4] {
        let published = |power: f64, factor: f64| {
            32 * (libm::round(libm::pow(self.size as f64, power) * factor / 32.0) as usize).max(1)
        };
        [
            (self.decay_rank, 0.5, 1.8),
            (self.rate_rank, 0.5, 1.8),
            (self.value_rank, 0.5, 1.3),
            (self.gate_rank, 0.8, 0.6),
        ]
        .map(|(rank, power, factor)| if rank == 0 { published(power, factor) } else { rank })
    }
}

/// RWKV-v7 time-mixing sublayer.
///
/// Parameter names and layouts are those of the published `.pth` files (`blocks.N.att`).
pub struct Rwkv7TimeMix {
    /// Token-shift weight of the receptance, `[1, 1, size]` as the other five.
    pub x_r: Param,
    /// Token-shift weight of the decay.
    pub x_w: Param,
    /// Token-shift weight of the key.
    pub x_k: Param,
    /// Token-shift weight of the value.
    pub x_v: Param,
    /// Token-shift weight of the learning rate.
    pub x_a: Param,
    /// Token-shift weight of the gate.
    pub x_g: Param,
    /// Base of the decay, `[1, 1, size]`.
    pub w0: Param,
    /// `[size, rank]`; with `w2`, what the input adds to the decay.
    pub w1: Param,
    /// `[rank, size]`.
    pub w2: Param,
    /// Base of the learning rate, `[1, 1, size]`.
    pub a0: Param,
    /// `[size, rank]`; with `a2`, what the input adds to the learning rate.
    pub a1: Param,
    /// `[rank, size]`.
    pub a2: Param,
    /// How much of the value is that of the first layer, `[1, 1, size]`. The first layer has no `v0`, `v1` or `v2`.
    pub v0: Option<Param>,
    /// `[size, rank]`; with `v2`, what the input adds to `v0`.
    pub v1: Option<Param>,
    /// `[rank, size]`.
    pub v2: Option<Param>,
    /// `[size, rank]`; with `g2`, the gate.
    pub g1: Param,
    /// `[rank, size]`.
    pub g2: Param,
    /// Scales the key that the state forgets, `[1, 1, size]`.
    pub k_k: Param,
    /// How much the learning rate scales the key, `[1, 1, size]`.
    pub k_a: Param,
    /// Weight of the current token in its own output, `[heads, size / heads]`.
    pub r_k: Param,
    /// Receptance projection `[size, size]`.
    pub receptance: Linear,
    /// Key projection `[size, size]`.
    pub key: Linear,
    /// Value projection `[size, size]`.
    pub value: Linear,
    /// Output projection `[size, size]`.
    pub output: Linear,
    /// Normalizes the output of each head.
    pub ln_x: GroupNorm,
}

impl Rwkv7TimeMix {
    /// Creates an [`Rwkv7TimeMix`] sublayer, of the `first` layer of a model or of another.
    pub fn new(c: &Rwkv7Config, first: bool, rng: &mut Rng, device: &Device) -> Rwkv7TimeMix {
        let (size, heads) = (c.size, c.heads);
        assert!(heads > 0 && size.is_multiple_of(heads), "size {size} must be divisible by {heads} heads");
        let [decay, rate, value, gate] = c.ranks();
        let all = |value: f32| Param::new(&Tensor::full(value, &[1, 1, size], device));
        // The product starts at zero, and trains through the first matrix.
        let down = |rank: usize| Param::new(&Tensor::zeros(&[size, rank], device));
        let scale = 0.1 / (size as f32).sqrt();
        let mut up = |rank: usize| Param::new(&(Tensor::randn(&[rank, size], rng, device) * scale));
        let (w2, a2, g2) = (up(decay), up(rate), up(gate));
        let v2 = (!first).then(|| up(value));
        let mut ln_x = GroupNorm::new(heads, size, device);
        ln_x.eps = 64.0 * c.norm_eps;
        let mut linear = || Linear::new(size, size, false, rng, device);
        Rwkv7TimeMix {
            x_r: all(0.5),
            x_w: all(0.5),
            x_k: all(0.5),
            x_v: all(0.5),
            x_a: all(0.5),
            x_g: all(0.5),
            w0: Param::new(&Tensor::linspace(-6.5, -1.5, size, device).reshape(&[1, 1, size])),
            w1: down(decay),
            w2,
            a0: all(0.0),
            a1: down(rate),
            a2,
            v0: (!first).then(|| all(1.0)),
            v1: (!first).then(|| down(value)),
            v2,
            g1: down(gate),
            g2,
            k_k: all(0.85),
            k_a: all(1.0),
            r_k: Param::new(&Tensor::zeros(&[heads, size / heads], device)),
            receptance: linear(),
            key: linear(),
            value: linear(),
            output: linear(),
            ln_x,
        }
    }

    /// The sublayer on `[batch, time, size]`. The layer without `v0` leaves its values in `first`, where those after it
    /// find them: start each call to a model with `None`. With `cache`, goes on from the positions that it has seen,
    /// without gradients through them.
    ///
    /// Panics in a layer with `v0` if `first` is `None`.
    pub fn forward_with(&self, x: &Tensor, first: &mut Option<Tensor>, cache: Option<&mut RwkvCache>) -> Tensor {
        let _layer = crate::profile::layer(self);
        let &[batch, time, size] = x.shape() else {
            panic!("Rwkv7TimeMix expects [batch, time, size], got {:?}", x.shape());
        };
        if x.is_empty() {
            return x.clone();
        }
        let (shifted, last_x) = shift(x, cache.as_ref().and_then(|c| c.time_prev.as_ref()));
        let at = |weight: &Param| mix(x, &shifted, weight);
        let through = |x: &Tensor, down: &Param, up: &Param| x.matmul(&down.get()).matmul(&up.get());

        let x_v = at(&self.x_v);
        let mut v = self.value.forward(&x_v);
        if let (Some(v0), Some(v1), Some(v2)) = (&self.v0, &self.v1, &self.v2) {
            let first = first.as_ref().expect("the values of the first layer, which goes before with the same `first`");
            let part = (&through(&x_v, v1, v2) + &v0.get()).sigmoid();
            v = &v + &(&(first - &v) * &part);
        } else {
            *first = Some(v.clone());
        }
        let r = self.receptance.forward(&at(&self.x_r));
        let w = &at(&self.x_w).matmul(&self.w1.get()).tanh().matmul(&self.w2.get()) + &self.w0.get();
        // exp(-exp(-0.5) * sigmoid(w))
        let w = w.sigmoid().mul_f64(-0.606_530_659_712_633_4).exp();
        let a = (&through(&at(&self.x_a), &self.a1, &self.a2) + &self.a0.get()).sigmoid();
        let g = at(&self.x_g).matmul(&self.g1.get()).sigmoid().matmul(&self.g2.get());

        let weight = self.r_k.get();
        let heads = weight.shape()[0];
        let split = |t: &Tensor| t.reshape(&[batch, time, heads, size / heads]);
        let k = self.key.forward(&at(&self.x_k));
        let erased = split(&(&k * &self.k_k.get()));
        // Divided by its length, of 1e-12 or more. Under the root, so that a key of zeros has a gradient.
        let erased = &erased / &erased.square().sum_axis(-1).maximum(1e-24).sqrt();
        let k = split(&(&k * &(&(&(&a - 1.0) * &self.k_a.get()) + 1.0)));
        let (r, w, v, a) = (split(&r), split(&w), split(&v), split(&a));
        let state = cache.as_ref().and_then(|c| c.wkv_state.as_ref());
        let (y, next) = Tensor::wkv7(&r, &k, &v, &w, &erased.neg(), &(&erased * &a), state);
        if let Some(cache) = cache {
            cache.time_prev = Some(last_x.detach());
            cache.wkv_state = Some(next.detach());
        }
        let y = self.ln_x.forward(&y.reshape(&[batch * time, size])).reshape(&[batch, time, size]);
        let own = &(&(&k * &r) * &weight).sum_axis(-1) * &v;
        self.output.forward(&(&(&y + &own.reshape(&[batch, time, size])) * &g))
    }
}

impl Module for Rwkv7TimeMix {
    /// Only for the first layer: the others need [`Rwkv7TimeMix::forward_with`].
    fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_with(x, &mut None, None)
    }
    crate::submodules!(
        x_r, x_w, x_k, x_v, x_a, x_g, w0, w1, w2, a0, a1, a2, v0, v1, v2, g1, g2, k_k, k_a, r_k, receptance, key, value,
        output, ln_x
    );
}

/// RWKV-v7 channel-mixing sublayer: token shift and a squared-ReLU feed-forward, without the gate of v6.
pub struct Rwkv7ChannelMix {
    /// Token-shift weight, `[1, 1, size]`.
    pub x_k: Param,
    /// Key projection `[feed_forward, size]`.
    pub key: Linear,
    /// Value projection `[size, feed_forward]`.
    pub value: Linear,
}

impl Rwkv7ChannelMix {
    /// Creates an [`Rwkv7ChannelMix`] sublayer.
    pub fn new(size: usize, feed_forward: usize, rng: &mut Rng, device: &Device) -> Rwkv7ChannelMix {
        Rwkv7ChannelMix {
            x_k: Param::new(&Tensor::full(0.5, &[1, 1, size], device)),
            key: Linear::new(size, feed_forward, false, rng, device),
            value: Linear::new(feed_forward, size, false, rng, device),
        }
    }

    fn run(&self, x: &Tensor, cache: Option<&mut RwkvCache>) -> Tensor {
        if x.is_empty() {
            return x.clone();
        }
        let (shifted, last_x) = shift(x, cache.as_ref().and_then(|c| c.channel_prev.as_ref()));
        if let Some(cache) = cache {
            cache.channel_prev = Some(last_x.detach());
        }
        self.value.forward(&self.key.forward(&mix(x, &shifted, &self.x_k)).relu().square())
    }

    /// Runs one or more new positions causally after `cache.channel_prev`.
    pub fn step(&self, x: &Tensor, cache: &mut RwkvCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, Some(cache))
    }
}

impl Module for Rwkv7ChannelMix {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, None)
    }
    crate::submodules!(x_k, key, value);
}

/// One RWKV-v7 block: pre-norm [`Rwkv7TimeMix`] residual followed by pre-norm [`Rwkv7ChannelMix`]. Parameter names are
/// those of the published `.pth` files (`blocks.N`), but for the `ln0` that the first block has there.
pub struct Rwkv7Block {
    /// Pre-norm before [`Self::att`].
    pub ln1: LayerNorm,
    /// Pre-norm before [`Self::ffn`].
    pub ln2: LayerNorm,
    /// Time-mixing sublayer.
    pub att: Rwkv7TimeMix,
    /// Channel-mixing sublayer.
    pub ffn: Rwkv7ChannelMix,
}

impl Rwkv7Block {
    /// Creates an [`Rwkv7Block`], the `first` of a model or another.
    pub fn new(c: &Rwkv7Config, first: bool, rng: &mut Rng, device: &Device) -> Rwkv7Block {
        let norm = || LayerNorm { eps: c.norm_eps, ..LayerNorm::new(c.size, device) };
        Rwkv7Block {
            ln1: norm(),
            ln2: norm(),
            att: Rwkv7TimeMix::new(c, first, rng, device),
            ffn: Rwkv7ChannelMix::new(c.size, c.feed_forward, rng, device),
        }
    }

    /// The block on `[batch, time, size]`, with what [`Rwkv7TimeMix::forward_with`] takes. Each block has its cache, and
    /// all of them share `first`.
    ///
    /// ```
    /// use forja::{Device, Rng, Tensor, nn::{Rwkv7Block, Rwkv7Config, RwkvCache}};
    /// let (cpu, mut rng) = (Device::cpu(), Rng::new(0));
    /// let config = Rwkv7Config::new(8, 2, 16);
    /// let blocks: Vec<_> = (0..3).map(|i| Rwkv7Block::new(&config, i == 0, &mut rng, &cpu)).collect();
    /// let mut caches = vec![RwkvCache::new(); 3];
    /// for _ in 0..2 {
    ///     let (mut x, mut first) = (Tensor::randn(&[1, 4, 8], &mut rng, &cpu), None);
    ///     for (block, cache) in blocks.iter().zip(&mut caches) {
    ///         x = block.forward_with(&x, &mut first, Some(cache));
    ///     }
    ///     assert_eq!(x.shape(), [1, 4, 8]);
    /// }
    /// ```
    pub fn forward_with(&self, x: &Tensor, first: &mut Option<Tensor>, mut cache: Option<&mut RwkvCache>) -> Tensor {
        let _layer = crate::profile::layer(self);
        let x = x + &self.att.forward_with(&self.ln1.forward(x), first, cache.as_deref_mut());
        let y = self.ln2.forward(&x);
        &x + &match cache {
            Some(cache) => self.ffn.step(&y, cache),
            None => self.ffn.forward(&y),
        }
    }
}

impl Module for Rwkv7Block {
    /// Only for the first block: the others need [`Rwkv7Block::forward_with`].
    fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_with(x, &mut None, None)
    }
    crate::submodules!(ln1, ln2, att, ffn);
}
