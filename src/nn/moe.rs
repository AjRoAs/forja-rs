//! Mixture of Experts: sparse token routing ([`route`], [`Routing`]), [`GatedFeedForward`]
//! experts and [`Moe`].

use std::prelude::v1::*;
use super::{FeedForward, Linear, Module};
use crate::{Device, Rng, Tensor};

crate::config! {
    /// The shape of a [`Moe`] layer.
    pub struct MoeConfig {
        /// Input and output hidden dimension.
        pub size: usize,
        /// Hidden dimension inside each expert.
        pub intermediate: usize,
        /// Number of routed experts.
        pub experts: usize,
        /// Experts selected per token.
        pub top_k: usize = 2,
        /// Renormalizes the `top_k` probabilities so they sum to 1 (Mixtral, Qwen3-MoE, DeepSeek).
        pub normalize: bool = true,
        /// Whether linear projections include a bias term.
        pub bias: bool = false,
        /// Adds a dense expert that processes every token alongside the routed ones (Qwen2-MoE, DeepSeek).
        pub shared_expert: bool = false,
    }
}

/// Gated feed-forward block `down_proj(silu(gate_proj(x)) * up_proj(x))`, as in LLaMA, Mixtral,
/// Qwen and DeepSeek.
pub struct GatedFeedForward {
    /// Gate projection `[intermediate, size]`.
    pub gate_proj: Linear,
    /// Up projection `[intermediate, size]`.
    pub up_proj: Linear,
    /// Down projection `[size, intermediate]`.
    pub down_proj: Linear,
}

impl GatedFeedForward {
    /// Creates a randomly initialized [`GatedFeedForward`] block.
    pub fn new(
        size: usize,
        intermediate: usize,
        bias: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> GatedFeedForward {
        GatedFeedForward {
            gate_proj: Linear::new(size, intermediate, bias, rng, device),
            up_proj: Linear::new(size, intermediate, bias, rng, device),
            down_proj: Linear::new(intermediate, size, bias, rng, device),
        }
    }
}

impl Module for GatedFeedForward {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let h = self.gate_proj.forward(x).swiglu(&self.up_proj.forward(x));
        self.down_proj.forward(&h)
    }
    crate::submodules!(gate_proj, up_proj, down_proj);
}

/// The experts chosen for each token by [`route`], their weights and the gate logits.
pub struct Routing {
    /// Expert id for each slot: `I32`, shape `[tokens, top_k]`.
    pub indices: Tensor,
    /// Routing weight for each slot: shape `[tokens, top_k]`.
    pub weights: Tensor,
    /// Gate logits before softmax: shape `[tokens, experts]`.
    pub logits: Tensor,
}

impl Routing {
    /// Switch Transformer / Mixtral load-balancing loss `E * sum_e (f_e * P_e)`, where `f_e` is the
    /// fraction of routed assignments sent to expert `e` and `P_e` is its mean router probability.
    /// Equal to `1.0` under a uniform split, and `0.0` for an empty batch.
    pub fn balance_loss(&self) -> Tensor {
        let &[tokens, experts] = self.logits.shape() else {
            unreachable!("routing logits are 2-D");
        };
        if tokens == 0 || experts == 0 {
            return Tensor::zeros(&[], self.logits.device()).to_dtype(self.logits.dtype());
        }
        let probs = self.logits.softmax(-1);
        let p = probs.mean_axis(0).reshape(&[experts]);
        let slots = tokens * self.indices.shape()[1];
        let f = self
            .indices
            .detach()
            .one_hot_fill(experts, 1.0, 0.0, -1)
            .to_dtype(self.logits.dtype())
            .reshape(&[slots, experts])
            .mean_axis(0)
            .reshape(&[experts]);
        &(&f * &p).sum() * (experts as f32)
    }
}

/// Chooses the `top_k` experts with the highest softmax probability for each token in `logits`
/// (`[..., experts]`). With `normalize`, scales the chosen probabilities so each token's weights
/// sum to 1.
pub fn route(logits: &Tensor, top_k: usize, normalize: bool) -> Routing {
    assert!(
        logits.rank() >= 2,
        "router logits need at least [tokens, experts], got {:?}",
        logits.shape()
    );
    let experts = *logits.shape().last().unwrap();
    assert!(
        top_k >= 1 && top_k <= experts,
        "top_k {top_k} out of range for {experts} experts"
    );
    let tokens: usize = logits.shape()[..logits.rank() - 1].iter().product();
    let flat = logits.reshape(&[tokens, experts]);
    if tokens == 0 {
        return Routing {
            indices: Tensor::from_i32(Vec::new(), &[0, top_k], logits.device()),
            weights: Tensor::zeros(&[0, top_k], logits.device()).to_dtype(logits.dtype()),
            logits: flat,
        };
    }
    let probs = flat.softmax(-1);
    let (mut weights, indices) = probs.topk(top_k, -1, true);
    if normalize {
        let denom = weights.sum_axis(-1);
        weights = &weights / &denom;
    }
    Routing {
        indices,
        weights,
        logits: flat,
    }
}

/// Sparse Mixture of Experts layer: a linear router sends each token to its `top_k` experts,
/// combines their outputs with the router weights, and optionally adds a dense `shared_expert`.
///
/// Only experts that receive at least one token are evaluated. Parameter names follow Hugging Face
/// (`gate`, `experts.{i}`, `shared_expert`).
pub struct Moe<E> {
    /// Linear router producing `[tokens, experts]` logits.
    pub gate: Linear,
    /// Routed expert modules.
    pub experts: Vec<E>,
    /// Optional dense expert applied to every token.
    pub shared_expert: Option<E>,
    /// Number of experts selected per token.
    pub top_k: usize,
    /// Whether the `top_k` router weights are renormalized to sum to 1.
    pub normalize: bool,
}

impl<E> Moe<E> {
    /// Creates an [`Moe`] layer from an existing router `gate` and list of `experts`.
    pub fn new(gate: Linear, experts: Vec<E>, top_k: usize) -> Moe<E> {
        let count = experts.len();
        assert!(
            top_k >= 1 && top_k <= count,
            "top_k {top_k} out of range for {count} experts"
        );
        assert_eq!(
            gate.weight.get().shape()[0],
            count,
            "gate outputs {} != {} experts",
            gate.weight.get().shape()[0],
            count
        );
        Moe {
            gate,
            experts,
            shared_expert: None,
            top_k,
            normalize: true,
        }
    }
}

impl Moe<GatedFeedForward> {
    /// MoE with [`GatedFeedForward`] (SwiGLU) experts, as in Mixtral, Qwen-MoE and DeepSeek.
    pub fn swiglu(c: &MoeConfig, rng: &mut Rng, device: &Device) -> Moe<GatedFeedForward> {
        let gate = Linear::new(c.size, c.experts, c.bias, rng, device);
        let experts = (0..c.experts)
            .map(|_| GatedFeedForward::new(c.size, c.intermediate, c.bias, rng, device))
            .collect();
        let shared_expert = c
            .shared_expert
            .then(|| GatedFeedForward::new(c.size, c.intermediate, c.bias, rng, device));
        Moe {
            gate,
            experts,
            shared_expert,
            top_k: c.top_k,
            normalize: c.normalize,
        }
    }
}

impl Moe<FeedForward> {
    /// MoE with [`FeedForward`] experts (GELU activation).
    pub fn feed_forward(c: &MoeConfig, rng: &mut Rng, device: &Device) -> Moe<FeedForward> {
        let gate = Linear::new(c.size, c.experts, c.bias, rng, device);
        let experts = (0..c.experts)
            .map(|_| FeedForward::new(c.size, c.intermediate, rng, device))
            .collect();
        let shared_expert = c
            .shared_expert
            .then(|| FeedForward::new(c.size, c.intermediate, rng, device));
        Moe {
            gate,
            experts,
            shared_expert,
            top_k: c.top_k,
            normalize: c.normalize,
        }
    }
}

impl<E: Module> Moe<E> {
    /// Forward pass returning both the combined output (same shape as `x`) and the [`Routing`]
    /// information (for [`Routing::balance_loss`] or diagnostics).
    pub fn forward_routed(&self, x: &Tensor) -> (Tensor, Routing) {
        let _layer = crate::profile::layer(self);
        assert!(
            x.rank() >= 2,
            "Moe expects at least [tokens, size], got {:?}",
            x.shape()
        );
        let orig = x.shape().to_vec();
        let size = *orig.last().unwrap();
        let tokens: usize = orig[..orig.len() - 1].iter().product();
        let flat = x.reshape(&[tokens, size]);
        let logits = self.gate.forward(&flat);
        let routing = route(&logits, self.top_k, self.normalize);
        if tokens == 0 {
            return (x * 0.0, routing);
        }
        let n_experts = self.experts.len();
        let k = self.top_k;
        let assigned = routing.indices.to_vec_i32();
        let mut buckets: Vec<(Vec<u32>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); n_experts];
        for (slot, &expert) in assigned.iter().enumerate() {
            let e = usize::try_from(expert).expect("negative expert index");
            buckets[e].0.push((slot / k) as u32);
            buckets[e].1.push(slot as u32);
        }
        let flat_weights = routing.weights.reshape(&[tokens * k]);
        let mut out = Tensor::zeros(&[tokens, size], x.device()).to_dtype(x.dtype());
        for (e, (toks, slots)) in buckets.into_iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let x_e = flat.index_select(0, &toks);
            let y_e = self.experts[e].forward(&x_e);
            let w_e = flat_weights.index_select(0, &slots).unsqueeze(-1);
            let weighted = &y_e * &w_e;
            let idx = Tensor::from_i32(
                toks.iter().map(|&t| t as i32).collect(),
                &[toks.len(), 1],
                x.device(),
            )
            .expand(&[toks.len(), size]);
            out = out.scatter_along_axis(0, &idx, &weighted, true);
        }
        if let Some(shared) = &self.shared_expert {
            out = &out + &shared.forward(&flat);
        }
        (out.reshape(&orig), routing)
    }
}

impl<E: Module> Module for Moe<E> {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_routed(x).0
    }
    crate::submodules!(gate, experts, shared_expert);
}
