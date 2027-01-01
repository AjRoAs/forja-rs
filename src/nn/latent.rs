//! Multi-head latent attention, that of DeepSeek V2 and V3: [`LatentAttention`] and [`LatentAttentionConfig`].

use std::prelude::v1::*;
use super::{KvCache, Linear, Module, RmsNorm, Rope, attention};
use crate::{Device, Rng, Tensor};

crate::config! {
    /// The shape of a [`LatentAttention`].
    pub struct LatentAttentionConfig {
        /// Model hidden dimension.
        pub size: usize,
        /// How many heads there are.
        pub heads: usize,
        /// Values of the latent that keys and values of all the heads come from: `kv_lora_rank`.
        pub kv_rank: usize,
        /// Values of a key in one head that do not know its position: `qk_nope_head_dim`.
        pub plain_head: usize,
        /// Values of a key that are rotated, the same for all the heads: `qk_rope_head_dim`.
        pub rope_head: usize,
        /// Values of a value in one head: `v_head_dim`.
        pub value_head: usize,
        /// Values of the latent that the queries come from, `q_lora_rank`; `0` makes them straight from the input.
        pub q_rank: usize = 0,
        /// Whether `q_a_proj`, `kv_a_proj_with_mqa` and `o_proj` have a bias.
        pub bias: bool = false,
    }
}

/// Causal self-attention on `[batch, time, size]` whose keys and values are made from a small latent, shared by all the
/// heads, so that the cache only holds the latent.
///
/// Parameter names follow Hugging Face's `DeepseekV2Attention` and `DeepseekV3Attention`.
pub struct LatentAttention {
    /// Makes the queries, without `q_rank`.
    pub q_proj: Option<Linear>,
    /// Makes the latent of the queries, with `q_rank`.
    pub q_a_proj: Option<Linear>,
    /// Normalizes the latent of the queries.
    pub q_a_layernorm: Option<RmsNorm>,
    /// Makes the queries from their latent.
    pub q_b_proj: Option<Linear>,
    /// Makes the latent of keys and values, and the part of the keys that is rotated.
    pub kv_a_proj_with_mqa: Linear,
    /// Normalizes the latent of keys and values.
    pub kv_a_layernorm: RmsNorm,
    /// Makes, for each head, the rest of the keys and the values from the latent.
    pub kv_b_proj: Linear,
    /// Joins the heads.
    pub o_proj: Linear,
    /// Rotates `rope_head` values of queries and keys. [`LatentAttention::new`] sets a base of 10000 that turns
    /// neighbouring pairs; change it for another base or for YaRN. With `rope_interleave = false` in the configuration
    /// of the model, it is not `interleaved`.
    pub rope: Rope,
    /// Multiplies the scores; `1 / sqrt(plain_head + rope_head)` by default. With YaRN's `mscale_all_dim`, it is that by
    /// the square of [`Yarn::magnitude`](super::Yarn::magnitude).
    pub scale: f32,
    /// How many heads there are.
    pub heads: usize,
    /// Values of a key in one head that are not rotated.
    pub plain_head: usize,
}

impl LatentAttention {
    /// Creates a [`LatentAttention`] from `c`.
    pub fn new(c: &LatentAttentionConfig, rng: &mut Rng, device: &Device) -> LatentAttention {
        let queries = c.heads * (c.plain_head + c.rope_head);
        let latent = c.q_rank > 0;
        LatentAttention {
            q_proj: (!latent).then(|| Linear::new(c.size, queries, false, rng, device)),
            q_a_proj: latent.then(|| Linear::new(c.size, c.q_rank, c.bias, rng, device)),
            q_a_layernorm: latent.then(|| RmsNorm::new(c.q_rank, device)),
            q_b_proj: latent.then(|| Linear::new(c.q_rank, queries, false, rng, device)),
            kv_a_proj_with_mqa: Linear::new(c.size, c.kv_rank + c.rope_head, c.bias, rng, device),
            kv_a_layernorm: RmsNorm::new(c.kv_rank, device),
            kv_b_proj: Linear::new(c.kv_rank, c.heads * (c.plain_head + c.value_head), false, rng, device),
            o_proj: Linear::new(c.heads * c.value_head, c.size, c.bias, rng, device),
            rope: Rope { interleaved: true, ..Rope::new(c.rope_head, 10_000.0) },
            scale: 1.0 / ((c.plain_head + c.rope_head) as f32).sqrt(),
            heads: c.heads,
            plain_head: c.plain_head,
        }
    }

    fn run(&self, x: &Tensor, cache: Option<&mut KvCache>) -> Tensor {
        let &[batch, time, _] = x.shape() else {
            panic!("LatentAttention expects [batch, time, size], got {:?}", x.shape());
        };
        if x.is_empty() {
            return x.clone();
        }
        let start = cache.as_ref().map_or(0, |c| c.len());
        let (plain, rotated) = (self.plain_head, self.rope.dims);
        let q = match (&self.q_proj, &self.q_a_proj, &self.q_a_layernorm, &self.q_b_proj) {
            (Some(q), ..) => q.forward(x),
            (None, Some(a), Some(norm), Some(b)) => b.forward(&norm.forward(&a.forward(x))),
            _ => panic!("LatentAttention needs q_proj, or q_a_proj, q_a_layernorm and q_b_proj"),
        };
        let q = q.reshape(&[batch, time, self.heads, plain + rotated]).permute(&[0, 2, 1, 3]);
        let compressed = self.kv_a_proj_with_mqa.forward(x).unsqueeze(1);
        let rank = compressed.shape()[3] - rotated;
        let positions: Vec<usize> = (start..start + time).collect();
        let (cos, sin) = self.rope.tables(&positions, x.device());
        let (cos, sin) = (cos.to_dtype(x.dtype()), sin.to_dtype(x.dtype()));
        let q_plain = q.narrow(3, 0, plain);
        let q_rotated = self.rope.rotate(&q.narrow(3, plain, rotated), &cos, &sin);
        let mut latent = self.kv_a_layernorm.forward(&compressed.narrow(3, 0, rank));
        let mut k_rotated = self.rope.rotate(&compressed.narrow(3, rank, rotated), &cos, &sin);
        if let Some(cache) = cache {
            let (l, k) = cache.append(&latent, &k_rotated);
            // What the cache gives has no history, and may be stored in another type.
            if start > 0 {
                (latent, k_rotated) = (l.to_dtype(x.dtype()), k.to_dtype(x.dtype()));
            }
        }
        let up = (start > 0).then(|| self.up()).flatten();
        let y = if let Some(up) = up {
            // `q . (up latent) = (q up) . latent`: a few queries go down to the latent, in place of every position held
            // going up to the heads.
            let up = up.to_dtype(x.dtype()).reshape(&[self.heads, up.shape()[0] / self.heads, rank]);
            let value = up.shape()[1] - plain;
            let q = Tensor::cat(&[&q_plain.matmul(&up.narrow(1, 0, plain)), &q_rotated], 3);
            let k = Tensor::cat(&[&latent, &k_rotated], 3);
            let y = attention(&q, &k, &latent, None, true, Some(self.scale));
            y.matmul(&up.narrow(1, plain, value).transpose(-1, -2))
        } else {
            let held = start + time;
            let kv = self.kv_b_proj.forward(&latent.reshape(&[batch, held, rank]));
            let value = kv.shape()[2] / self.heads - plain;
            let kv = kv.reshape(&[batch, held, self.heads, plain + value]).permute(&[0, 2, 1, 3]);
            let k_rotated = k_rotated.expand(&[batch, self.heads, held, rotated]);
            let q = Tensor::cat(&[&q_plain, &q_rotated], 3);
            let k = Tensor::cat(&[&kv.narrow(3, 0, plain), &k_rotated], 3);
            attention(&q, &k, &kv.narrow(3, plain, value), None, true, Some(self.scale))
        };
        self.o_proj.forward(&y.permute(&[0, 2, 1, 3]).reshape(&[batch, time, y.shape()[1] * y.shape()[3]]))
    }

    /// The weight of `kv_b_proj`, if it is all that the layer does and it can be read as numbers.
    fn up(&self) -> Option<Tensor> {
        let layer = &self.kv_b_proj;
        let whole = layer.lora.is_none() && layer.bias.is_none() && layer.weight.quantized().is_none();
        whole.then(|| layer.weight.get()).filter(|w| w.dtype().is_float())
    }

    /// Attention of the new positions `x` over those in `cache` and themselves, which are added to it. Causal, and
    /// without gradients through the cached positions. The cache holds `[batch, 1, time, kv_rank]` latents as keys and
    /// `[batch, 1, time, rope_head]` rotated parts as values, far less than the keys and values of all the heads.
    pub fn step(&self, x: &Tensor, cache: &mut KvCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, Some(cache))
    }
}

impl Module for LatentAttention {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.run(x, None)
    }
    crate::submodules!(
        q_proj,
        q_a_proj,
        q_a_layernorm,
        q_b_proj,
        kv_a_proj_with_mqa,
        kv_a_layernorm,
        kv_b_proj,
        o_proj
    );
    fn settings(&self) -> String {
        format!("heads={}", self.heads)
    }
}
