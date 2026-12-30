//! Low-rank adapters (LoRA): fine-tuning that trains two small matrices per layer and leaves the
//! weights frozen, even when they are quantized. Linear, convolution, embedding and recurrent layers
//! take them, one at a time or by name with [`apply_lora`].

use std::prelude::v1::*;
use super::{Conv, Conv2d, Dropout, Embedding, Init, Linear, Module, Param, ParamGroup};
use crate::{DType, Rng, Tensor, no_grad};

/// The adapter of a layer: it adds `scale * B A` to the weight, with `A` of shape
/// `[rank, input, ..]` and `B` of `[output, rank]` (`[output, rank, 1, ..]` for convolutions).
/// Names, initialization and scale follow PEFT: `A` as a PyTorch layer, `B` zero, so training
/// starts from the frozen layer, and `scale = alpha / rank`.
pub struct Lora {
    /// `A`, `[rank, input, ..]`.
    pub a: Param,
    /// `B`, `[output, rank]` or `[output, rank, 1, ..]`.
    pub b: Param,
    /// `alpha / rank`.
    pub scale: f32,
    /// Drops values of what `A` multiplies, and not of what the frozen weight does. An embedding ignores it, as in PEFT,
    /// and a recurrent layer cannot have it.
    pub dropout: Option<Dropout>,
}

impl Lora {
    /// An adapter for a weight of `shape`, `[output, input, ..]`.
    pub(super) fn new(shape: &[usize], rank: usize, alpha: f32, rng: &mut Rng, like: &Tensor) -> Lora {
        assert!(rank > 0, "a LoRA adapter of rank 0");
        let mut a = shape.to_vec();
        a[0] = rank;
        let mut b = vec![1; shape.len()];
        (b[0], b[1]) = (shape[0], rank);
        let fan_in: usize = shape[1..].iter().product();
        Lora {
            a: super::init(&a, fan_in, rng, like.device()),
            b: Param::new(&Tensor::zeros(&b, like.device())),
            scale: alpha / rank as f32,
            dropout: None,
        }
    }

    /// `scale * B (A x)` for the adapter of a linear layer, with its dropout.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.dropped(x).matmul_t(&self.a.get()).matmul_t(&self.b.get());
        x * self.scale
    }

    fn dropped(&self, x: &Tensor) -> Tensor {
        self.dropout.as_ref().map_or_else(|| x.clone(), |d| d.forward(x))
    }

    pub(super) fn set_training(&mut self, training: bool) {
        if let Some(d) = &mut self.dropout {
            d.training = training;
        }
    }

    pub(super) fn rng(&self) -> Option<&std::sync::Mutex<Rng>> {
        self.dropout.as_ref().and_then(|d| d.rng())
    }

    /// `scale * B A` in the shape of the weight.
    pub(super) fn delta(&self, shape: &[usize]) -> Tensor {
        let (a, b) = (self.a.get(), self.b.get());
        let rank = a.shape()[0];
        let b = b.reshape(&[shape[0], rank]);
        let a = a.reshape(&[rank, a.len() / rank]);
        (b.matmul(&a) * self.scale).reshape(shape)
    }

    /// Both matrices, under PEFT's names.
    pub fn params(&self) -> Vec<(String, Param)> {
        vec![
            ("lora_A.weight".into(), self.a.clone()),
            ("lora_B.weight".into(), self.b.clone()),
        ]
    }
}

/// The weight a layer with an adapter computes with: frozen, plus the adapter.
pub(super) fn adapted(weight: &Param, lora: Option<&Lora>) -> Tensor {
    let w = weight.get();
    match lora {
        Some(l) => {
            let w = w.detach().to_float();
            &w + &l.delta(w.shape()).to_dtype(w.dtype())
        }
        None => w,
    }
}

/// `conv(x, weight)` with the adapter of a convolution.
pub(super) fn adapted_conv(
    x: &Tensor,
    weight: &Param,
    lora: Option<&Lora>,
    conv: impl Fn(&Tensor, &Tensor) -> Tensor,
) -> Tensor {
    let drops = |l: &&Lora| l.dropout.as_ref().is_some_and(|d| d.training && d.p > 0.0);
    let Some(l) = lora.filter(drops) else {
        return conv(x, &adapted(weight, lora));
    };
    // The frozen weight sees the whole input.
    let w = weight.get().detach().to_float();
    let delta = l.delta(w.shape()).to_dtype(w.dtype());
    &conv(x, &w) + &conv(&l.dropped(x), &delta)
}

/// Adds `delta` to a weight and keeps its type: a quantized one is quantized again.
pub(super) fn fold(weight: &Param, delta: impl FnOnce(&[usize]) -> Tensor) {
    no_grad(|| {
        let w = weight.get().to_float();
        let delta = delta(w.shape()).to_dtype(w.dtype());
        weight.set(&(&w + &delta));
    })
}

/// A layer that takes a [`Lora`] adapter.
pub trait LoraTarget {
    /// The weight that the adapter adds to.
    fn weight_param(&self) -> &Param;
    /// The adapter, if it has one.
    fn adapter(&self) -> Option<&Lora>;
    /// The adapter, to change it.
    fn adapter_mut(&mut self) -> Option<&mut Lora>;
    /// Whether [`Lora::dropout`] can be used.
    fn takes_dropout(&self) -> bool {
        true
    }
    /// Freezes the layer's own parameters and adds an adapter.
    fn add_lora(&mut self, rank: usize, alpha: f32, rng: &mut Rng);
    /// Folds the adapter into the weight and removes it.
    fn merge_lora(&mut self);
}

macro_rules! target {
    ($($layer:ty),+) => {$(
        impl LoraTarget for $layer {
            fn weight_param(&self) -> &Param {
                &self.weight
            }
            fn adapter(&self) -> Option<&Lora> {
                self.lora.as_ref()
            }
            fn adapter_mut(&mut self) -> Option<&mut Lora> {
                self.lora.as_mut()
            }
            fn add_lora(&mut self, rank: usize, alpha: f32, rng: &mut Rng) {
                <$layer>::add_lora(self, rank, alpha, rng);
            }
            fn merge_lora(&mut self) {
                <$layer>::merge_lora(self);
            }
        }
    )+};
}
target!(Linear, Conv2d, Conv, Embedding);

macro_rules! dense {
    ($($layer:ty),+) => {$(
        impl $layer {
            /// Freezes the layer and adds a [`Lora`] adapter of the given rank. Train only
            /// [`lora_params`] of the model.
            pub fn add_lora(&mut self, rank: usize, alpha: f32, rng: &mut Rng) {
                let w = self.weight.get();
                self.lora = Some(Lora::new(w.shape(), rank, alpha, rng, &w));
            }

            /// Folds the adapter into the weight, `W + scale * B A`, and removes it. A quantized
            /// weight is quantized again, which rounds the sum.
            pub fn merge_lora(&mut self) {
                if let Some(lora) = self.lora.take() {
                    fold(&self.weight, |shape| lora.delta(shape));
                }
            }
        }
    )+};
}
dense!(Linear, Conv2d, Conv);

impl Embedding {
    /// As [`Linear::add_lora`]; `A` is `[rank, count]` and `B` `[size, rank]`, as PEFT's
    /// `lora_embedding_A` and `B`.
    pub fn add_lora(&mut self, rank: usize, alpha: f32, rng: &mut Rng) {
        assert!(rank > 0, "a LoRA adapter of rank 0");
        let w = self.weight.get();
        let (count, size) = (w.shape()[0], w.shape()[1]);
        self.lora = Some(Lora {
            a: Param::new(&Tensor::randn(&[rank, count], rng, w.device())),
            b: Param::new(&Tensor::zeros(&[size, rank], w.device())),
            scale: alpha / rank as f32,
            dropout: None,
        });
    }

    /// Adds the adapter to the weight and removes it. Does nothing without one.
    pub fn merge_lora(&mut self) {
        if let Some(l) = self.lora.take() {
            fold(&self.weight, |_| {
                l.a.get().transpose(0, 1).matmul_t(&l.b.get()) * l.scale
            });
        }
    }
}

/// Which layers [`apply_lora`] adapts, and how.
#[derive(Clone)]
pub struct LoraConfig {
    /// The inner size of the two matrices.
    pub rank: usize,
    /// The scale is `alpha / rank`.
    pub alpha: f32,
    /// Draws `A` from a normal distribution of this deviation instead of PyTorch's default.
    pub std: Option<f32>,
    /// Matched against the full name of each layer's weight, such as `layers.0.linear1.weight`.
    pub target: ParamGroup,
    /// Quantizes each adapted weight first: QLoRA.
    pub quantize: Option<DType>,
    /// The probability of dropping each value that enters an adapter: see [`Lora::dropout`]. 0 is none.
    pub dropout: f32,
}

impl LoraConfig {
    /// Every layer that takes an adapter, without quantizing. Narrow it with `target`.
    pub fn new(rank: usize, alpha: f32) -> LoraConfig {
        LoraConfig {
            rank,
            alpha,
            std: None,
            target: ParamGroup::all(),
            quantize: None,
            dropout: 0.0,
        }
    }
}

/// Gets the name of a slot, the slot, whether it can be quantized and merged, and the aliases of parameters.
type OnSlot<'a> = dyn FnMut(&str, &mut dyn LoraTarget, (bool, bool), &[(Param, Param)]) + 'a;

fn each_slot(
    m: &mut dyn Module,
    path: &str,
    supported: (bool, bool),
    aliases: &mut Vec<(Param, Param)>,
    f: &mut OnSlot,
) {
    let supported = (
        supported.0 && m.lora_quantization_supported(),
        supported.1 && m.lora_merge_supported(),
    );
    let before = aliases.len();
    aliases.extend(m.lora_parameter_aliases());
    m.lora_slots(&mut |weight, slot| {
        let name = if path.is_empty() {
            weight.to_string()
        } else {
            format!("{path}.{weight}")
        };
        f(&name, slot, supported, aliases);
    });
    for (name, child) in m.children_mut() {
        let path = match (path.is_empty(), name.is_empty()) {
            (_, true) => path.to_string(),
            (true, false) => name,
            (false, false) => format!("{path}.{name}"),
        };
        each_slot(child, &path, supported, aliases, f);
    }
    aliases.truncate(before);
}

/// Adds an adapter to every layer of `model` that takes one and is chosen by `config.target`, and
/// freezes every parameter that is not an adapter. Returns how many layers got one. Train
/// [`lora_params`]. Panics before changing the model if a selected layer cannot be quantized, or cannot have dropout.
pub fn apply_lora(model: &mut dyn Module, config: &LoraConfig, rng: &mut Rng) -> usize {
    let mut selected = Vec::new();
    each_slot(
        model,
        "",
        (true, true),
        &mut Vec::new(),
        &mut |name, layer, supported, aliases| {
            let mut weight = layer.weight_param().clone();
            let mut matches = config.target.matches(name, &weight);
            for (target, original) in aliases.iter().rev() {
                if target.same(&weight) {
                    weight = original.clone();
                    matches = matches || config.target.matches(name, &weight);
                }
            }
            if matches {
                assert!(
                    config.quantize.is_none() || supported.0,
                    "LoRA quantization is not supported for {name}"
                );
                assert!(
                    config.dropout == 0.0 || layer.takes_dropout(),
                    "LoRA dropout is not supported for {name}"
                );
                selected.push((name.to_string(), layer.weight_param().clone()));
            }
        },
    );
    let mut count = 0;
    each_slot(
        model,
        "",
        (true, true),
        &mut Vec::new(),
        &mut |name, layer, _, _| {
            if !selected
                .iter()
                .any(|(n, p)| n == name && p.same(layer.weight_param()))
            {
                return;
            }
            if let Some(dtype) = config.quantize {
                layer.weight_param().convert(dtype);
            }
            layer.add_lora(config.rank, config.alpha, rng);
            if let (Some(std), Some(l)) = (config.std, layer.adapter()) {
                Init::Normal { mean: 0.0, std }.apply(&l.a, rng);
            }
            if let (true, Some(l)) = (config.dropout != 0.0, layer.adapter_mut()) {
                l.dropout = Some(Dropout::new(config.dropout, rng));
            }
            count += 1;
        },
    );
    for (name, p) in model.params() {
        if !is_adapter(&name) {
            p.set_require_grad(false);
        }
    }
    count
}

/// Folds every adapter of `model` into its weight. Parameters stay frozen. Panics before changing
/// the model if an adapter cannot be merged in place.
pub fn merge_lora(model: &mut dyn Module) {
    each_slot(
        model,
        "",
        (true, true),
        &mut Vec::new(),
        &mut |name, layer, supported, _| {
            assert!(
                supported.1 || layer.adapter().is_none(),
                "LoRA cannot be merged in place for {name}"
            );
        },
    );
    each_slot(
        model,
        "",
        (true, true),
        &mut Vec::new(),
        &mut |_, layer, _, _| layer.merge_lora(),
    );
}

/// Every adapter of `model`, with the name of its weight.
#[cfg(feature = "std")]
pub(crate) fn each_adapter(model: &mut dyn Module, f: &mut dyn FnMut(&str, &Lora)) {
    each_slot(model, "", (true, true), &mut Vec::new(), &mut |name, layer, _, _| {
        if let Some(l) = layer.adapter() {
            f(name, l);
        }
    });
}

fn is_adapter(name: &str) -> bool {
    name.split('.').any(|part| {
        matches!(
            part,
            "lora_A" | "lora_B" | "lora_embedding_A" | "lora_embedding_B"
        )
    })
}

/// The adapter parameters among `params`, those an optimizer trains in a LoRA fine-tune.
pub fn lora_params(params: Vec<(String, Param)>) -> Vec<(String, Param)> {
    params.into_iter().filter(|(n, _)| is_adapter(n)).collect()
}
