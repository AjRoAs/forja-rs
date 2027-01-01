//! Mamba-2 state space layer (Dao & Gu 2024): [`Mamba2`] and [`Mamba2Config`].

use std::prelude::v1::*;
use super::{Conv, Linear, MambaCache, Module, Param, RmsNorm, mamba};
use crate::{ConvOptions, Device, Rng, Tensor};

crate::config! {
    /// The shape of a [`Mamba2`] layer.
    pub struct Mamba2Config {
        /// Model hidden dimension.
        pub size: usize,
        /// State space dimension `N`.
        pub state: usize = 128,
        /// Depthwise causal convolution kernel width.
        pub conv: usize = 4,
        /// Expansion factor for the inner channel width (`inner = size * expand`).
        pub expand: usize = 2,
        /// Channels in one head; divides `size * expand`.
        pub head_dim: usize = 64,
        /// Groups of heads, each with its own `B` and `C` and its own normalization: `n_groups`. Divides the heads.
        pub groups: usize = 1,
        /// Whether input and output projections include a bias.
        pub bias: bool = false,
        /// Whether the depthwise 1-D convolution includes a bias.
        pub conv_bias: bool = true,
        /// Positions computed at once, in memory that grows with its square: `chunk_size`. It does not change the
        /// result.
        pub chunk: usize = 256,
    }
}

/// Mamba-2 mixer over `[batch, time, size]`. Its state decays at one rate per head, so the positions of a chunk are
/// computed with products of matrices.
///
/// Parameter names are those of Hugging Face's `Mamba2Mixer`. [`MambaCache`] carries its state.
#[allow(non_snake_case)]
pub struct Mamba2 {
    /// Input projection producing the gate, what the convolution takes (`x`, `B`, `C`) and a step per head.
    pub in_proj: Linear,
    /// Depthwise causal 1-D convolution over `inner + 2 * groups * state` channels.
    pub conv1d: Conv,
    /// Added to the steps before their softplus, `[heads]`.
    pub dt_bias: Param,
    /// Log of `-A`, `[heads]`.
    pub A_log: Param,
    /// Skip connection, `[heads]`.
    pub D: Param,
    /// Normalizes the gated output of each group. Its `eps` is 1e-5.
    pub norm: RmsNorm,
    /// Output projection `[size, inner]`.
    pub out_proj: Linear,
    /// State space dimension `N`.
    pub state: usize,
    /// Groups of heads.
    pub groups: usize,
    /// Positions computed at once.
    pub chunk: usize,
}

impl Mamba2 {
    /// Creates a [`Mamba2`] layer with the initial decays, steps and skips of the paper.
    pub fn new(c: &Mamba2Config, rng: &mut Rng, device: &Device) -> Mamba2 {
        let inner = c.size * c.expand;
        assert!(c.conv >= 1, "conv kernel must be at least 1");
        assert!(c.head_dim > 0 && inner.is_multiple_of(c.head_dim), "{inner} channels in heads of {}", c.head_dim);
        let heads = inner / c.head_dim;
        assert!(c.groups > 0 && heads.is_multiple_of(c.groups), "{heads} heads in {} groups", c.groups);
        let mixed = inner + 2 * c.groups * c.state;
        let mut conv1d = Conv::new(mixed, mixed, &[c.conv], mixed, c.conv_bias, rng, device);
        conv1d.options = ConvOptions::default().groups(mixed);
        conv1d.options.padding = vec![(c.conv - 1, 0)];
        // Steps from 0.001 to 0.1, evenly in logarithms, through the inverse of softplus.
        let steps = Tensor::uniform(&[heads], 0.001f32.ln(), 0.1f32.ln(), rng, device).exp();
        let decays = (1..=heads).map(|n| libm::logf(n as f32)).collect();
        Mamba2 {
            in_proj: Linear::new(c.size, inner + mixed + heads, c.bias, rng, device),
            conv1d,
            dt_bias: Param::new(&steps.expm1().ln()),
            A_log: Param::new(&Tensor::from_vec(decays, &[heads], device)),
            D: Param::new(&Tensor::ones(&[heads], device)),
            norm: RmsNorm { eps: 1e-5, ..RmsNorm::new(inner, device) },
            out_proj: Linear::new(inner, c.size, c.bias, rng, device),
            state: c.state,
            groups: c.groups,
            chunk: c.chunk,
        }
    }

    fn run(&self, x: &Tensor, mut cache: Option<&mut MambaCache>) -> Tensor {
        let &[batch, time, size] = x.shape() else {
            panic!("Mamba2 expects [batch, time, size], got {:?}", x.shape());
        };
        if x.is_empty() {
            return Tensor::zeros(&[batch, time, size], x.device()).to_dtype(x.dtype());
        }
        let (inner, heads) = (self.norm.weight.get().len(), self.D.get().len());
        let (groups, head_dim) = (self.groups, inner / heads);
        let bc = groups * self.state;
        let parts = self.in_proj.forward(x).split_sizes(&[inner, inner + 2 * bc, heads], 2);
        let conv_state = cache.as_deref_mut().map(|c| &mut c.conv_state);
        let mixed = mamba::causal_conv(&self.conv1d, &parts[1].permute(&[0, 2, 1]), conv_state);
        let mixed = mixed.silu().permute(&[0, 2, 1]).split_sizes(&[inner, bc, bc], 2);
        let u = mixed[0].reshape(&[batch, time, heads, head_dim]);
        let [b, c] = [1, 2].map(|i| mixed[i].reshape(&[batch, time, groups, self.state]));
        let delta = (&parts[2] + &self.dt_bias.get()).softplus();
        let decay = self.A_log.get().exp().neg();
        let state = cache.as_ref().and_then(|c| c.ssm_state.as_ref());
        let (y, last) = Tensor::mamba2_scan(&u, &delta, &decay, &b, &c, state, self.chunk);
        if let Some(cache) = cache {
            cache.ssm_state = Some(last.detach());
        }
        let y = &y + &(&u * &self.D.get().unsqueeze(-1));
        let y = &y.reshape(&[batch, time, inner]) * &parts[0].silu();
        let y = y.reshape(&[batch, time, groups, inner / groups]).rms_normalize(&[-1], self.norm.eps);
        self.out_proj.forward(&(&y.reshape(&[batch, time, inner]) * &self.norm.weight.get()))
    }

    /// Runs one or more new positions causally after those already seen in `cache`, without gradients through these.
    pub fn step(&self, x: &Tensor, cache: &mut MambaCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, Some(cache))
    }
}

impl Module for Mamba2 {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, None)
    }
    crate::submodules!(in_proj, conv1d, dt_bias, A_log, D, norm, out_proj);
}
