//! Mixture of Experts: sparse token routing ([`route`], [`SigmoidRouter`], [`Routing`]),
//! [`GatedFeedForward`] experts and [`Moe`].

use std::prelude::v1::*;
use super::{FeedForward, Linear, Module, Param, Submodule};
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

/// The experts chosen for each token by [`route`] or a [`SigmoidRouter`], their weights and the gate logits.
pub struct Routing {
    /// Expert id for each slot: `I32`, shape `[tokens, top_k]`.
    pub indices: Tensor,
    /// Routing weight for each slot: shape `[tokens, top_k]`.
    pub weights: Tensor,
    /// Gate logits before softmax or sigmoid: shape `[tokens, experts]`.
    pub logits: Tensor,
    /// The logits are not of a softmax, so they give no probabilities.
    sigmoid: bool,
}

impl Routing {
    /// Switch Transformer / Mixtral load-balancing loss `E * sum_e (f_e * P_e)`, where `f_e` is the
    /// fraction of routed assignments sent to expert `e` and `P_e` is its mean router probability.
    /// Equal to `1.0` under a uniform split, and `0.0` for an empty batch.
    ///
    /// Panics with the experts of a [`SigmoidRouter`], whose scores are not probabilities: those models
    /// balance them with the bias.
    #[track_caller]
    pub fn balance_loss(&self) -> Tensor {
        assert!(!self.sigmoid, "the scores of a SigmoidRouter have no balance loss");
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
    let flat = by_token(logits, top_k);
    if flat.shape()[0] == 0 {
        return Routing {
            indices: Tensor::from_i32(Vec::new(), &[0, top_k], logits.device()),
            weights: Tensor::zeros(&[0, top_k], logits.device()).to_dtype(logits.dtype()),
            logits: flat,
            sigmoid: false,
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
        sigmoid: false,
    }
}

/// The router of DeepSeek V3 and GLM-4.5: the score of an expert is the sigmoid of its logit, on its own, and a
/// bias that training adjusts to balance the load decides who is chosen without changing the weights.
///
/// ```
/// use forja::{Device, Tensor, nn::SigmoidRouter};
/// let cpu = Device::cpu();
/// let logits = Tensor::from_vec(vec![0.0, 2.0, 1.0], &[1, 3], &cpu);
/// // The bias brings in the first expert, with the weight it had.
/// let bias = Tensor::from_vec(vec![1.0, 0.0, 0.0], &[3], &cpu);
/// let routing = SigmoidRouter { normalize: false, ..SigmoidRouter::new(1) }.with_bias(&bias).route(&logits);
/// assert_eq!((routing.indices.to_vec_i32(), routing.weights.to_vec()), (vec![0], vec![0.5]));
/// ```
#[derive(Clone)]
pub struct SigmoidRouter {
    /// Experts selected per token: `num_experts_per_tok`.
    pub top_k: usize,
    /// `[experts]`, added to the scores to choose: `e_score_correction_bias`. It never gets a gradient.
    pub bias: Option<Param>,
    /// How many groups of consecutive experts there are and how many of them a token can use, those whose two
    /// best scores add up to the most: `n_group` and `topk_group`.
    pub groups: (usize, usize),
    /// Scales the chosen scores of each token to add up to 1: `norm_topk_prob`.
    pub normalize: bool,
    /// What the weights are multiplied by at the end: `routed_scaling_factor`.
    pub scale: f32,
}

impl SigmoidRouter {
    /// Without bias, with all the experts in one group, normalized and with a scale of 1.
    pub fn new(top_k: usize) -> SigmoidRouter {
        SigmoidRouter { top_k, bias: None, groups: (1, 1), normalize: true, scale: 1.0 }
    }

    /// The same with a bias, `[experts]`.
    pub fn with_bias(mut self, bias: &Tensor) -> SigmoidRouter {
        let bias = Param::new(bias);
        bias.set_require_grad(false);
        self.bias = Some(bias);
        self
    }

    /// Chooses the experts of each token in `logits` (`[..., experts]`), as [`route`].
    ///
    /// Panics if the bias is not `[experts]`, or if the groups are not equal, have a single expert or cannot give
    /// `top_k` of them.
    #[track_caller]
    pub fn route(&self, logits: &Tensor) -> Routing {
        let flat = by_token(logits, self.top_k);
        let &[tokens, experts] = flat.shape() else { unreachable!("made by token") };
        let scores = flat.sigmoid();
        let mut choice = scores.detach();
        if let Some(bias) = self.bias.as_ref().map(Param::get) {
            assert_eq!(bias.shape(), [experts], "the bias of {experts} experts");
            choice = &choice + &bias.detach().to_dtype(choice.dtype());
        }
        let (groups, open) = self.groups;
        assert!(groups > 0 && (1..=groups).contains(&open), "{open} of {groups} groups");
        if open < groups {
            let each = experts / groups;
            assert!(
                experts % groups == 0 && each > 1 && self.top_k <= open * each,
                "{} of {experts} experts from {open} of {groups} groups",
                self.top_k
            );
            if tokens > 0 {
                let grouped = choice.reshape(&[tokens, groups, each]);
                let best = grouped.topk(2, -1, true).0.sum_axis(-1).reshape(&[tokens, groups]);
                let chosen = best.topk(open, -1, true).1.one_hot_fill(groups, 1.0, 0.0, -1).max_axis(1);
                let closed = chosen.reshape(&[tokens, groups, 1]).lt(0.5).expand(&[tokens, groups, each]);
                choice = grouped.masked_fill(&closed, f32::NEG_INFINITY).reshape(&[tokens, experts]);
            }
        }
        if tokens == 0 {
            return Routing { sigmoid: true, ..route(&flat, self.top_k, false) };
        }
        let indices = choice.topk(self.top_k, -1, true).1;
        let mut weights = scores.take_along_axis(-1, &indices);
        if self.normalize {
            weights = &weights / &weights.sum_axis(-1);
        }
        Routing { indices, weights: weights * self.scale, logits: flat, sigmoid: true }
    }
}

/// `[tokens, experts]`.
#[track_caller]
fn by_token(logits: &Tensor, top_k: usize) -> Tensor {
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
    logits.reshape(&[tokens, experts])
}

/// Sparse Mixture of Experts layer: a linear router sends each token to its `top_k` experts,
/// combines their outputs with the router weights, and optionally adds a dense `shared_expert`.
///
/// Only experts that receive at least one token are evaluated. Parameter names follow Hugging Face
/// (`gate`, `experts.{i}`, `shared_expert`, and `gate.e_score_correction_bias` with a [`SigmoidRouter`] that has one).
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
    /// Chooses the experts in place of [`route`], as in DeepSeek V3 and GLM-4.5: then `top_k` and `normalize` are its own,
    /// and there is no [`Routing::balance_loss`].
    pub router: Option<SigmoidRouter>,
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
            router: None,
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
            router: None,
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
            router: None,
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
        let routing = match &self.router {
            Some(router) => router.route(&logits),
            None => route(&logits, self.top_k, self.normalize),
        };
        if tokens == 0 {
            return (x * 0.0, routing);
        }
        let n_experts = self.experts.len();
        let k = routing.indices.shape()[1];
        let assigned = routing.indices.to_vec_i32();
        let mut buckets: Vec<(Vec<u32>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); n_experts];
        for (slot, &expert) in assigned.iter().enumerate() {
            let e = usize::try_from(expert).expect("negative expert index");
            buckets[e].0.push((slot / k) as u32);
            buckets[e].1.push(slot as u32);
        }
        // All the tokens are gathered at once, and put back at once: adding those of each expert to the output copies it.
        let gathered: Vec<u32> = buckets.iter().flat_map(|b| b.0.iter().copied()).collect();
        let gathered = flat.index_select(0, &gathered);
        let mut at = 0;
        let mut parts = Vec::new();
        let mut back = vec![0; tokens * k];
        for (expert, (toks, slots)) in self.experts.iter().zip(&buckets) {
            if toks.is_empty() {
                continue;
            }
            parts.push(expert.forward(&gathered.narrow(0, at, toks.len())));
            slots.iter().zip(at..).for_each(|(&slot, i)| back[slot as usize] = i as u32);
            at += toks.len();
        }
        let parts = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0);
        let each = parts.index_select(0, &back).reshape(&[tokens, k, size]);
        let mut out = (&each * &routing.weights.unsqueeze(-1)).sum_axis(1).reshape(&[tokens, size]);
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
    fn params(&self) -> Vec<(String, Param)> {
        let mut out = super::scoped("gate", &self.gate);
        if let Some(bias) = self.router.as_ref().and_then(|r| r.bias.clone()) {
            out.push(("gate.e_score_correction_bias".into(), bias));
        }
        self.experts.named_params("experts", &mut out);
        self.shared_expert.named_params("shared_expert", &mut out);
        out
    }
    fn children(&self) -> Vec<(String, &dyn Module)> {
        let mut out = Vec::new();
        self.gate.named_children("gate", &mut out);
        self.experts.named_children("experts", &mut out);
        self.shared_expert.named_children("shared_expert", &mut out);
        out
    }
    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        let mut out = Vec::new();
        self.gate.named_children_mut("gate", &mut out);
        self.experts.named_children_mut("experts", &mut out);
        self.shared_expert.named_children_mut("shared_expert", &mut out);
        out
    }
}
