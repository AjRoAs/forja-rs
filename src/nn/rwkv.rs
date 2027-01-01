//! RWKV-v6 (Finch) sequence layers built on [`Tensor::wkv`]: [`RwkvTimeMix`], [`RwkvChannelMix`],
//! [`RwkvBlock`], [`RwkvConfig`] and [`RwkvCache`].

use std::prelude::v1::*;
use super::{GroupNorm, LayerNorm, Linear, Module, Param};
use crate::{Device, Rng, Tensor};

crate::config! {
    /// The shape of an [`RwkvBlock`].
    pub struct RwkvConfig {
        /// Model hidden dimension.
        pub size: usize,
        /// Number of WKV attention heads (must divide `size`).
        pub heads: usize,
        /// Hidden dimension of the channel-mixing feed-forward sublayer.
        pub feed_forward: usize,
        /// Normalization epsilon for layer and group norms.
        pub norm_eps: f32 = 1e-5,
    }
}

/// Recurrent state carried between calls to [`RwkvBlock::step`] or [`Rwkv7Block::forward_with`](super::Rwkv7Block::forward_with).
#[derive(Clone, Default)]
pub struct RwkvCache {
    /// Last token input to `time_mix`, `[batch, 1, size]`.
    pub time_prev: Option<Tensor>,
    /// Last WKV matrix state, `[batch, heads, head_dim, head_dim]`.
    pub wkv_state: Option<Tensor>,
    /// Last token input to `channel_mix`, `[batch, 1, size]`.
    pub channel_prev: Option<Tensor>,
}

impl RwkvCache {
    /// Creates an empty [`RwkvCache`].
    pub fn new() -> RwkvCache {
        RwkvCache::default()
    }
    /// Clears all cached token-shift and WKV states.
    pub fn clear(&mut self) {
        self.time_prev = None;
        self.wkv_state = None;
        self.channel_prev = None;
    }
}

/// Shifts `x` `[batch, time, size]` right by one step along `time`, prepending `prev` (or zeros).
pub(super) fn shift(x: &Tensor, prev: Option<&Tensor>) -> (Tensor, Tensor) {
    let &[batch, time, size] = x.shape() else {
        panic!("RWKV expects [batch, time, size], got {:?}", x.shape());
    };
    let head = match prev {
        Some(p) => p.clone(),
        None => Tensor::zeros(&[batch, 1, size], x.device()).to_dtype(x.dtype()),
    };
    let shifted = if time == 1 {
        head
    } else {
        Tensor::cat(&[&head, &x.narrow(1, 0, time - 1)], 1)
    };
    let last = x.narrow(1, time - 1, 1);
    (shifted, last)
}

pub(super) fn mix(x: &Tensor, shifted: &Tensor, weight: &Param) -> Tensor {
    let w = weight.get().reshape(&[1, 1, x.shape()[2]]);
    x + &(&(shifted - x) * &w)
}

/// RWKV time-mixing sublayer: token shift, data-dependent decay, multi-head [`Tensor::wkv`],
/// per-head [`GroupNorm`] and SiLU output gate.
pub struct RwkvTimeMix {
    /// Token-shift interpolation weight for receptance, `[size]`.
    pub time_maa_r: Param,
    /// Token-shift interpolation weight for key, `[size]`.
    pub time_maa_k: Param,
    /// Token-shift interpolation weight for value, `[size]`.
    pub time_maa_v: Param,
    /// Token-shift interpolation weight for decay, `[size]`.
    pub time_maa_w: Param,
    /// Token-shift interpolation weight for output gate, `[size]`.
    pub time_maa_g: Param,
    /// Base log-decay parameter `[heads, head_dim]`.
    pub time_decay: Param,
    /// Current-token bonus `u` `[heads, head_dim]`.
    pub time_first: Param,
    /// Receptance projection `[size, size]`.
    pub receptance: Linear,
    /// Key projection `[size, size]`.
    pub key: Linear,
    /// Value projection `[size, size]`.
    pub value: Linear,
    /// Data-dependent decay projection `[size, size]`.
    pub decay: Linear,
    /// Output gate projection `[size, size]`.
    pub gate: Linear,
    /// Per-head group normalization applied to WKV output.
    pub ln_x: GroupNorm,
    /// Output projection `[size, size]`.
    pub output: Linear,
    /// Number of WKV heads.
    pub heads: usize,
}

impl RwkvTimeMix {
    /// Creates an [`RwkvTimeMix`] sublayer.
    pub fn new(size: usize, heads: usize, eps: f32, rng: &mut Rng, device: &Device) -> RwkvTimeMix {
        assert!(
            heads > 0 && size.is_multiple_of(heads),
            "size {size} must be divisible by {heads} heads"
        );
        let head_dim = size / heads;
        let maa = || Param::new(&Tensor::full(0.5, &[size], device));
        let mut ln_x = GroupNorm::new(heads, size, device);
        ln_x.eps = eps;
        RwkvTimeMix {
            time_maa_r: maa(),
            time_maa_k: maa(),
            time_maa_v: maa(),
            time_maa_w: maa(),
            time_maa_g: maa(),
            time_decay: Param::new(&Tensor::full(-1.0, &[heads, head_dim], device)),
            time_first: Param::new(&Tensor::zeros(&[heads, head_dim], device)),
            receptance: Linear::new(size, size, false, rng, device),
            key: Linear::new(size, size, false, rng, device),
            value: Linear::new(size, size, false, rng, device),
            decay: Linear::new(size, size, false, rng, device),
            gate: Linear::new(size, size, false, rng, device),
            ln_x,
            output: Linear::new(size, size, false, rng, device),
            heads,
        }
    }

    fn run(
        &self,
        x: &Tensor,
        prev: Option<&Tensor>,
        state: Option<&Tensor>,
    ) -> (Tensor, Tensor, Tensor) {
        let &[batch, time, size] = x.shape() else {
            panic!("RwkvTimeMix expects [batch, time, size], got {:?}", x.shape());
        };
        let head_dim = size / self.heads;
        let (shifted, last_x) = shift(x, prev);
        let r = self
            .receptance
            .forward(&mix(x, &shifted, &self.time_maa_r))
            .reshape(&[batch, time, self.heads, head_dim]);
        let k = self
            .key
            .forward(&mix(x, &shifted, &self.time_maa_k))
            .reshape(&[batch, time, self.heads, head_dim]);
        let v = self
            .value
            .forward(&mix(x, &shifted, &self.time_maa_v))
            .reshape(&[batch, time, self.heads, head_dim]);
        let w_raw = &self.time_decay.get().reshape(&[1, 1, self.heads, head_dim])
            + &self
                .decay
                .forward(&mix(x, &shifted, &self.time_maa_w))
                .reshape(&[batch, time, self.heads, head_dim]);
        let w = w_raw.exp().neg().exp();
        let g = self.gate.forward(&mix(x, &shifted, &self.time_maa_g)).silu();
        let u = self.time_first.get();
        let (y, next_state) = Tensor::wkv(&r, &k, &v, &w, Some(&u), state);
        let y = self
            .ln_x
            .forward(&y.reshape(&[batch * time, size]))
            .reshape(&[batch, time, size]);
        let out = self.output.forward(&(&y * &g));
        (out, last_x, next_state)
    }

    /// Runs one or more new positions causally after those stored in `cache`.
    pub fn step(&self, x: &Tensor, cache: &mut RwkvCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        let &[batch, time, size] = x.shape() else {
            panic!("RwkvTimeMix expects [batch, time, size], got {:?}", x.shape());
        };
        if time == 0 {
            return Tensor::zeros(&[batch, 0, size], x.device()).to_dtype(x.dtype());
        }
        let (y, last_x, next_state) =
            self.run(x, cache.time_prev.as_ref(), cache.wkv_state.as_ref());
        cache.time_prev = Some(last_x.detach());
        cache.wkv_state = Some(next_state.detach());
        y
    }
}

impl Module for RwkvTimeMix {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let &[batch, time, size] = x.shape() else {
            panic!("RwkvTimeMix expects [batch, time, size], got {:?}", x.shape());
        };
        if time == 0 {
            return Tensor::zeros(&[batch, 0, size], x.device()).to_dtype(x.dtype());
        }
        self.run(x, None, None).0
    }
    crate::submodules!(
        time_maa_r,
        time_maa_k,
        time_maa_v,
        time_maa_w,
        time_maa_g,
        time_decay,
        time_first,
        receptance,
        key,
        value,
        decay,
        gate,
        ln_x,
        output
    );
}

/// RWKV channel-mixing sublayer: token shift and squared-ReLU gated feed-forward.
pub struct RwkvChannelMix {
    /// Token-shift interpolation weight for key, `[size]`.
    pub time_maa_k: Param,
    /// Token-shift interpolation weight for receptance, `[size]`.
    pub time_maa_r: Param,
    /// Key projection `[feed_forward, size]`.
    pub key: Linear,
    /// Value projection `[size, feed_forward]`.
    pub value: Linear,
    /// Receptance gate projection `[size, size]`.
    pub receptance: Linear,
}

impl RwkvChannelMix {
    /// Creates an [`RwkvChannelMix`] sublayer.
    pub fn new(size: usize, feed_forward: usize, rng: &mut Rng, device: &Device) -> RwkvChannelMix {
        let maa = || Param::new(&Tensor::full(0.5, &[size], device));
        RwkvChannelMix {
            time_maa_k: maa(),
            time_maa_r: maa(),
            key: Linear::new(size, feed_forward, false, rng, device),
            value: Linear::new(feed_forward, size, false, rng, device),
            receptance: Linear::new(size, size, false, rng, device),
        }
    }

    fn run(&self, x: &Tensor, prev: Option<&Tensor>) -> (Tensor, Tensor) {
        let (shifted, last_x) = shift(x, prev);
        let k = self.key.forward(&mix(x, &shifted, &self.time_maa_k)).relu().square();
        let r = self
            .receptance
            .forward(&mix(x, &shifted, &self.time_maa_r))
            .sigmoid();
        (&r * &self.value.forward(&k), last_x)
    }

    /// Runs one or more new positions causally after `cache.channel_prev`.
    pub fn step(&self, x: &Tensor, cache: &mut RwkvCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        let &[batch, time, size] = x.shape() else {
            panic!("RwkvChannelMix expects [batch, time, size], got {:?}", x.shape());
        };
        if time == 0 {
            return Tensor::zeros(&[batch, 0, size], x.device()).to_dtype(x.dtype());
        }
        let (y, last_x) = self.run(x, cache.channel_prev.as_ref());
        cache.channel_prev = Some(last_x.detach());
        y
    }
}

impl Module for RwkvChannelMix {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let &[batch, time, size] = x.shape() else {
            panic!("RwkvChannelMix expects [batch, time, size], got {:?}", x.shape());
        };
        if time == 0 {
            return Tensor::zeros(&[batch, 0, size], x.device()).to_dtype(x.dtype());
        }
        self.run(x, None).0
    }
    crate::submodules!(time_maa_k, time_maa_r, key, value, receptance);
}

/// One RWKV block: pre-norm [`RwkvTimeMix`] residual followed by pre-norm [`RwkvChannelMix`].
pub struct RwkvBlock {
    /// Pre-norm before [`Self::time_mix`].
    pub ln1: LayerNorm,
    /// Pre-norm before [`Self::channel_mix`].
    pub ln2: LayerNorm,
    /// Time-mixing sublayer.
    pub time_mix: RwkvTimeMix,
    /// Channel-mixing sublayer.
    pub channel_mix: RwkvChannelMix,
}

impl RwkvBlock {
    /// Creates an [`RwkvBlock`] from `c`.
    pub fn new(c: &RwkvConfig, rng: &mut Rng, device: &Device) -> RwkvBlock {
        let mut ln1 = LayerNorm::new(c.size, device);
        let mut ln2 = LayerNorm::new(c.size, device);
        ln1.eps = c.norm_eps;
        ln2.eps = c.norm_eps;
        RwkvBlock {
            ln1,
            ln2,
            time_mix: RwkvTimeMix::new(c.size, c.heads, c.norm_eps, rng, device),
            channel_mix: RwkvChannelMix::new(c.size, c.feed_forward, rng, device),
        }
    }

    /// Runs one or more new positions causally after those stored in `cache`.
    pub fn step(&self, x: &Tensor, cache: &mut RwkvCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        let x = x + &self.time_mix.step(&self.ln1.forward(x), cache);
        &x + &self.channel_mix.step(&self.ln2.forward(&x), cache)
    }
}

impl Module for RwkvBlock {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let x = x + &self.time_mix.forward(&self.ln1.forward(x));
        &x + &self.channel_mix.forward(&self.ln2.forward(&x))
    }
    crate::submodules!(ln1, ln2, time_mix, channel_mix);
}
