//! Mamba selective state space layer (Gu & Dao 2023): [`Mamba`], [`MambaConfig`] and
//! [`MambaCache`].

use std::prelude::v1::*;
use super::{Conv, Linear, Module, Param};
use crate::{ConvOptions, Device, Rng, Tensor};

crate::config! {
    /// The shape of a [`Mamba`] layer.
    pub struct MambaConfig {
        /// Model hidden dimension.
        pub size: usize,
        /// State space dimension `N`.
        pub state: usize = 16,
        /// Depthwise causal convolution kernel width.
        pub conv: usize = 4,
        /// Expansion factor for the inner channel width (`inner = size * expand`).
        pub expand: usize = 2,
        /// Rank of the step-size projection; `0` uses `size.div_ceil(16)`.
        pub dt_rank: usize = 0,
        /// Whether input and output projections include a bias.
        pub bias: bool = false,
        /// Whether the depthwise 1-D convolution includes a bias.
        pub conv_bias: bool = true,
    }
}

impl MambaConfig {
    /// Expanded inner dimension `size * expand`.
    pub fn inner(&self) -> usize {
        self.size * self.expand
    }
    /// Resolved rank of the step-size projection (`size.div_ceil(16)` when `dt_rank == 0`).
    pub fn resolved_dt_rank(&self) -> usize {
        if self.dt_rank == 0 {
            self.size.div_ceil(16)
        } else {
            self.dt_rank
        }
    }
}

/// Recurrent state carried between calls to [`Mamba::step`] or [`Mamba2::step`](super::Mamba2::step).
#[derive(Clone, Default)]
pub struct MambaCache {
    /// Last `conv - 1` inputs before the depthwise convolution, `[batch, channels, conv - 1]`.
    pub conv_state: Option<Tensor>,
    /// Last SSM state: `[batch, inner, state]`, or `[batch, heads, head_dim, state]` in Mamba-2.
    pub ssm_state: Option<Tensor>,
}

impl MambaCache {
    /// Creates an empty [`MambaCache`].
    pub fn new() -> MambaCache {
        MambaCache::default()
    }
    /// Resets both convolution and SSM states to empty.
    pub fn clear(&mut self) {
        self.conv_state = None;
        self.ssm_state = None;
    }
}

/// The depthwise `conv`, which pads `kernel - 1` zeros on the left, over `x` `[batch, channels, time]`. With `state`, the
/// inputs of the last call take the place of the zeros, and those of this one are kept.
pub(super) fn causal_conv(conv: &Conv, x: &Tensor, state: Option<&mut Option<Tensor>>) -> Tensor {
    let Some(state) = state else {
        return conv.forward(x);
    };
    let keep = conv.options.padding[0].0;
    if keep == 0 {
        return conv.forward(x);
    }
    let shape = [x.shape()[0], x.shape()[1], keep];
    let prev = state.clone().unwrap_or_else(|| Tensor::zeros(&shape, x.device()).to_dtype(x.dtype()));
    let joined = Tensor::cat(&[&prev, x], 2);
    *state = Some(joined.narrow(2, x.shape()[2], keep).detach());
    let mut without_padding = conv.options.clone();
    without_padding.padding = Vec::new();
    conv.run(&joined, &without_padding)
}

/// Mamba-1 selective state space mixer over `[batch, time, size]`.
///
/// Parameter names follow Hugging Face's `MambaMixer` (`in_proj`, `conv1d`, `x_proj`, `dt_proj`,
/// `a_log`, `d`, `out_proj`).
pub struct Mamba {
    /// Input projection `[2 * inner, size]` producing `(x, z)`.
    pub in_proj: Linear,
    /// Depthwise causal 1-D convolution over `inner` channels.
    pub conv1d: Conv,
    /// Projection `[dt_rank + 2 * state, inner]` producing `(dt_raw, B, C)`.
    pub x_proj: Linear,
    /// Step-size projection `[inner, dt_rank]` with bias.
    pub dt_proj: Linear,
    /// Log of `-A`, shape `[inner, state]`.
    pub a_log: Param,
    /// Skip connection `D`, shape `[inner]`.
    pub d: Param,
    /// Output projection `[size, inner]`.
    pub out_proj: Linear,
    /// Expanded inner dimension.
    pub inner: usize,
    /// State space dimension `N`.
    pub state: usize,
    /// Causal convolution kernel width.
    pub conv: usize,
    /// Step-size projection rank.
    pub dt_rank: usize,
}

impl Mamba {
    /// Creates a [`Mamba`] layer initialized with S4D-Real `a_log` and unit skip `d`.
    pub fn new(c: &MambaConfig, rng: &mut Rng, device: &Device) -> Mamba {
        assert!(c.conv >= 1, "conv kernel must be at least 1");
        let inner = c.inner();
        let dt_rank = c.resolved_dt_rank();
        let mut conv1d = Conv::new(inner, inner, &[c.conv], inner, c.conv_bias, rng, device);
        conv1d.options = ConvOptions::default().groups(inner);
        conv1d.options.padding = vec![(c.conv - 1, 0)];
        // S4D-Real initialization: A_log[d, n] = ln(n + 1).
        let a_vals: Vec<f32> = (0..inner)
            .flat_map(|_| (1..=c.state).map(|n| libm::logf(n as f32)))
            .collect();
        Mamba {
            in_proj: Linear::new(c.size, 2 * inner, c.bias, rng, device),
            conv1d,
            x_proj: Linear::new(inner, dt_rank + 2 * c.state, false, rng, device),
            dt_proj: Linear::new(dt_rank, inner, true, rng, device),
            a_log: Param::new(&Tensor::from_vec(a_vals, &[inner, c.state], device)),
            d: Param::new(&Tensor::ones(&[inner], device)),
            out_proj: Linear::new(inner, c.size, c.bias, rng, device),
            inner,
            state: c.state,
            conv: c.conv,
            dt_rank,
        }
    }

    fn run(&self, x: &Tensor, mut cache: Option<&mut MambaCache>) -> Tensor {
        let &[batch, time, size] = x.shape() else {
            panic!("Mamba expects [batch, time, size], got {:?}", x.shape());
        };
        if time == 0 {
            return Tensor::zeros(&[batch, 0, size], x.device()).to_dtype(x.dtype());
        }
        let xz = self.in_proj.forward(x);
        let x_part = xz.narrow(2, 0, self.inner);
        let z_part = xz.narrow(2, self.inner, self.inner);
        let x_ch = x_part.permute(&[0, 2, 1]);

        let conv_state = cache.as_deref_mut().map(|c| &mut c.conv_state);
        let x_conv = causal_conv(&self.conv1d, &x_ch, conv_state).permute(&[0, 2, 1]);

        let x_act = x_conv.silu();
        let dbl = self.x_proj.forward(&x_act);
        let dt_raw = dbl.narrow(2, 0, self.dt_rank);
        let b = dbl.narrow(2, self.dt_rank, self.state);
        let c = dbl.narrow(2, self.dt_rank + self.state, self.state);
        let delta = self.dt_proj.forward(&dt_raw).softplus();
        let a = self.a_log.get().exp().neg();
        let d = self.d.get();
        let init_ssm = cache.as_deref().and_then(|c| c.ssm_state.as_ref());
        let (y, last_ssm) =
            Tensor::selective_scan(&x_act, &delta, &a, &b, &c, Some(&d), Some(&z_part), init_ssm);
        if let Some(cache) = cache {
            cache.ssm_state = Some(last_ssm.detach());
        }
        self.out_proj.forward(&y)
    }

    /// Runs one or more new positions causally after those already seen in `cache`.
    pub fn step(&self, x: &Tensor, cache: &mut MambaCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, Some(cache))
    }
}

impl Module for Mamba {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, None)
    }
    crate::submodules!(in_proj, conv1d, x_proj, dt_proj, a_log, d, out_proj);
}
