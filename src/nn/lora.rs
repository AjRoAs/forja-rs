//! Low-rank adapters (LoRA): fine-tuning that trains two small matrices per layer and leaves the
//! weights frozen, even when they are quantized.

use super::{Linear, Param, init};
use crate::{DType, Rng, Tensor, no_grad};

/// The adapter of a [`Linear`]: it adds `scale * B (A x)` to the layer's output, with `A` of shape
/// `[rank, input]` and `B` of `[output, rank]`. Names, initialization and scale follow PEFT:
/// `lora_A.weight` as a PyTorch `Linear`, `lora_B.weight` zero, so training starts from the frozen
/// layer, and `scale = alpha / rank`.
pub struct Lora {
    pub a: Param,
    pub b: Param,
    pub scale: f32,
}

impl Lora {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let x = x.matmul_t(&self.a.get()).matmul_t(&self.b.get());
        x * self.scale
    }
    pub fn params(&self) -> Vec<(String, Param)> {
        vec![
            ("lora_A.weight".into(), self.a.clone()),
            ("lora_B.weight".into(), self.b.clone()),
        ]
    }
}

impl Linear {
    /// Freezes the layer and adds a [`Lora`] adapter of the given rank. Train only
    /// [`lora_params`] of the model.
    pub fn add_lora(&mut self, rank: usize, alpha: f32, rng: &mut Rng) {
        let w = self.weight.get();
        let &[output, input] = w.shape() else {
            unreachable!("Linear weight of shape {:?}", w.shape())
        };
        let device = w.device();
        self.lora = Some(Lora {
            a: init(&[rank, input], input, rng, device),
            b: Param::new(&Tensor::zeros(&[output, rank], device)),
            scale: alpha / rank as f32,
        });
    }

    /// Folds the adapter into the weight, `W + scale * B A`, and removes it. A quantized weight is
    /// quantized again, which rounds the sum.
    pub fn merge_lora(&mut self) {
        let Some(lora) = self.lora.take() else { return };
        no_grad(|| {
            let w = self.weight.get().to_dtype(DType::F32);
            let delta = lora.b.get().matmul(&lora.a.get()) * lora.scale;
            self.weight.set(&(&w + &delta.to_dtype(DType::F32)));
        })
    }
}

/// The adapter parameters among `params`, those an optimizer trains in a LoRA fine-tune.
pub fn lora_params(params: Vec<(String, Param)>) -> Vec<(String, Param)> {
    let is_lora = |n: &str| {
        n.split('.')
            .any(|part| part == "lora_A" || part == "lora_B")
    };
    params.into_iter().filter(|(n, _)| is_lora(n)).collect()
}
