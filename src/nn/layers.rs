//! Pooling, shuffling, local response normalization, distances and deformable convolution as
//! layers. The operations are methods of [`Tensor`].

use std::prelude::v1::*;
use super::{Module, Param, init};
use crate::{ConvOptions, Device, PoolOptions, Rng, Tensor};

/// A layer without parameters.
macro_rules! stateless {
    ($type:ty, |$layer:ident, $x:ident| $body:expr) => {
        impl Module for $type {
            fn forward(&self, $x: &Tensor) -> Tensor {
                let _layer = crate::profile::layer(self);
                let $layer = self;
                $body
            }
            fn params(&self) -> Vec<(String, Param)> {
                Vec::new()
            }
            fn settings(&self) -> String {
                let debug = format!("{self:?}");
                let inner = debug.split_once(['{', '(']).map_or("", |(_, rest)| rest);
                inner.trim_end_matches(['}', ')']).trim().to_string()
            }
        }
    };
}

/// [`Tensor::adaptive_avg_pool`] to these output sizes, one per spatial axis.
#[derive(Clone, Debug)]
pub struct AdaptiveAvgPool(pub Vec<usize>);
stateless!(AdaptiveAvgPool, |l, x| x.adaptive_avg_pool(&l.0));

/// [`Tensor::lp_pool`].
#[derive(Clone, Debug)]
pub struct LpPool {
    /// The exponent of the norm.
    pub p: f32,
    /// The windows.
    pub options: PoolOptions,
}
stateless!(LpPool, |l, x| x.lp_pool(l.p, &l.options));

/// [`Tensor::pixel_shuffle`] by this factor.
#[derive(Clone, Copy, Debug)]
pub struct PixelShuffle(pub usize);
stateless!(PixelShuffle, |l, x| x.pixel_shuffle(l.0));

/// [`Tensor::pixel_unshuffle`] by this factor.
#[derive(Clone, Copy, Debug)]
pub struct PixelUnshuffle(pub usize);
stateless!(PixelUnshuffle, |l, x| x.pixel_unshuffle(l.0));

/// Interleaves `groups` of channels of `[batch, channels, ...]`, as PyTorch's ChannelShuffle.
#[derive(Clone, Copy, Debug)]
pub struct ChannelShuffle(pub usize);
stateless!(ChannelShuffle, |l, x| {
    assert!(x.rank() > 2, "channel shuffle needs at least three axes");
    let channels = x.shape()[1];
    assert!(
        l.0 > 0 && channels.is_multiple_of(l.0),
        "invalid channel groups {}",
        l.0
    );
    let mut shape = vec![x.shape()[0], l.0, channels / l.0];
    shape.extend_from_slice(&x.shape()[2..]);
    x.reshape(&shape).transpose(1, 2).reshape(x.shape())
});

/// Takes the maximum of each consecutive group of channels in `[batch, channels, ...]`.
/// On ties, the first channel receives the gradient.
#[derive(Clone, Copy, Debug)]
pub struct Maxout(pub usize);
stateless!(Maxout, |l, x| {
    assert!(x.rank() >= 2, "maxout needs a channel axis");
    let channels = x.shape()[1];
    assert!(
        l.0 > 0 && channels > 0 && channels.is_multiple_of(l.0),
        "invalid maxout group size {}",
        l.0
    );
    let mut grouped = vec![x.shape()[0], channels / l.0, l.0];
    grouped.extend_from_slice(&x.shape()[2..]);
    let values = x.reshape(&grouped);
    let indices = values.argmax_axis(2);
    let mut output = x.shape().to_vec();
    output[1] = channels / l.0;
    values.take_along_axis(2, &indices).reshape(&output)
});

/// How an [`EmbeddingBag`] combines the rows in each bag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbeddingBagMode {
    /// The sum of the rows.
    Sum,
    #[default]
    /// The mean of the rows.
    Mean,
    /// The largest value of each column.
    Max,
}

/// Embedding rows reduced into bags. Ragged offsets are on the host. Indices are read on the host
/// to validate their range, then looked up on their device. This composed implementation processes
/// bags separately and requires a nonempty vocabulary and embedding dimension. It does not
/// support zero bags, per-sample weights for an empty index tensor, `max_norm`, sparse gradients,
/// or frequency-scaled gradients. Setting `padding_idx` does not change the initialized weight.
pub struct EmbeddingBag {
    /// The rows, `[count, size]`.
    pub weight: Param,
    /// How the rows of a bag are combined.
    pub mode: EmbeddingBagMode,
    /// A row to exclude from every reduction and from the weight gradient.
    pub padding_idx: Option<usize>,
}

impl EmbeddingBag {
    /// `count` rows of `size` normal values, without `padding_idx`. Panics if either is 0.
    pub fn new(
        count: usize,
        size: usize,
        mode: EmbeddingBagMode,
        rng: &mut Rng,
        device: &Device,
    ) -> EmbeddingBag {
        assert!(
            count > 0 && size > 0,
            "embedding dimensions must be nonzero"
        );
        EmbeddingBag {
            weight: Param::new(&Tensor::randn(&[count, size], rng, device)),
            mode,
            padding_idx: None,
        }
    }

    /// Reduces one-dimensional `indices` into bags whose starts are `offsets`. The last bag ends
    /// at `indices.len()`; repeated offsets make empty bags. Optional per-sample weights are
    /// differentiable and are supported for [`EmbeddingBagMode::Sum`] only.
    pub fn forward_bags(
        &self,
        indices: &Tensor,
        offsets: &[usize],
        per_sample_weights: Option<&Tensor>,
    ) -> Tensor {
        let _layer = crate::profile::layer(self);
        assert!(
            indices.rank() == 1 && matches!(indices.dtype(), crate::DType::I32 | crate::DType::I64),
            "bag indices must be a 1D I32 or I64 tensor"
        );
        let weight = self.weight.get();
        assert!(
            indices.device() == weight.device(),
            "indices and weight must share a device"
        );
        let count = weight.shape()[0];
        let count_i64 = i64::try_from(count).expect("embedding vocabulary too large");
        if let Some(bad) = indices
            .to_vec_i64()
            .into_iter()
            .find(|&index| index < 0 || index >= count_i64 || index > i32::MAX as i64)
        {
            panic!("embedding index {bad} is out of range");
        }
        if let Some(pad) = self.padding_idx {
            assert!(
                pad < count && i32::try_from(pad).is_ok(),
                "padding index {pad} is out of range"
            );
        }
        assert!(
            offsets.first().copied().unwrap_or(0) == 0,
            "offsets must start at zero"
        );
        assert!(
            offsets.windows(2).all(|p| p[0] <= p[1]),
            "offsets must be nondecreasing"
        );
        assert!(
            offsets.last().copied().unwrap_or(0) <= indices.len(),
            "offset beyond indices"
        );
        assert!(!offsets.is_empty(), "zero bags are not supported");
        if let Some(sample) = per_sample_weights {
            assert!(
                self.mode == EmbeddingBagMode::Sum,
                "per-sample weights require sum mode"
            );
            assert!(
                !indices.is_empty(),
                "empty per-sample weights are not supported"
            );
            assert_eq!(sample.shape(), indices.shape(), "one weight per index");
            assert!(
                sample.device() == weight.device() && sample.dtype() == weight.dtype(),
                "sample weights must match weight type and device"
            );
        }
        // Keep empty bags connected to the parameter so their gradient is zero, not absent.
        let zero = weight
            .narrow(0, 0, 1)
            .keep(&Tensor::zeros(&[1, 1], weight.device()));
        let rows = weight.take_axis(0, indices);
        let mut bags = Vec::with_capacity(offsets.len());
        for (i, &start) in offsets.iter().enumerate() {
            let end = offsets.get(i + 1).copied().unwrap_or(indices.len());
            if start == end {
                bags.push(zero.clone());
                continue;
            }
            let len = end - start;
            let mut bag = rows.narrow(0, start, len);
            let valid = self
                .padding_idx
                .map(|pad| indices.narrow(0, start, len).ne(pad as i32));
            let mask = valid.as_ref().map(|m| m.reshape(&[len, 1]));
            if let Some(m) = &mask {
                bag = bag.keep(m);
            }
            if let Some(sample) = per_sample_weights {
                let mut sample = sample.narrow(0, start, len).reshape(&[len, 1]);
                if let Some(m) = &mask {
                    sample = sample.keep(m);
                }
                bag = &bag * &sample;
            }
            let reduced = match self.mode {
                EmbeddingBagMode::Sum => bag.sum_axis(0),
                EmbeddingBagMode::Mean => {
                    let divisor = valid.as_ref().map_or_else(
                        || Tensor::full(len as f32, &[], weight.device()),
                        |m| m.to_dtype(weight.dtype()).sum().maximum(1.0),
                    );
                    &bag.sum_axis(0) / &divisor
                }
                EmbeddingBagMode::Max => {
                    let mut maximum = zero.clone();
                    let mut present =
                        Tensor::zeros(&[], weight.device()).to_dtype(crate::DType::Bool);
                    let yes = Tensor::full(1.0, &[], weight.device()).to_dtype(crate::DType::Bool);
                    for j in 0..len {
                        let row = bag.narrow(0, j, 1);
                        let active = valid
                            .as_ref()
                            .map_or_else(|| yes.clone(), |m| m.narrow(0, j, 1).reshape(&[]));
                        let take = &active & &(&!&present | &row.gt(&maximum));
                        maximum = Tensor::where_(&take, &row, &maximum);
                        present = &present | &active;
                    }
                    maximum
                }
            };
            bags.push(reduced);
        }
        Tensor::cat(&bags.iter().collect::<Vec<_>>(), 0)
    }
}

impl Module for EmbeddingBag {
    /// A dense `[bags, entries]` index tensor, with the same number of entries in each bag.
    fn forward(&self, indices: &Tensor) -> Tensor {
        assert!(indices.rank() == 2, "dense bag indices must have two axes");
        let offsets: Vec<_> = (0..indices.shape()[0])
            .map(|i| i * indices.shape()[1])
            .collect();
        self.forward_bags(&indices.reshape(&[indices.len()]), &offsets, None)
    }
    fn params(&self) -> Vec<(String, Param)> {
        vec![("weight".into(), self.weight.clone())]
    }
    fn settings(&self) -> String {
        format!("mode={:?}, padding_idx={:?}", self.mode, self.padding_idx)
    }
}

/// [`Tensor::local_response_norm`].
#[derive(Clone, Copy, Debug)]
pub struct LocalResponseNorm {
    /// How many neighbouring channels count.
    pub size: usize,
    /// The weight of the sum of squares.
    pub alpha: f32,
    /// The exponent.
    pub beta: f32,
    /// What the sum is added to.
    pub k: f32,
}

impl LocalResponseNorm {
    /// PyTorch's defaults: `alpha = 1e-4`, `beta = 0.75`, `k = 1`.
    pub fn new(size: usize) -> LocalResponseNorm {
        LocalResponseNorm {
            size,
            alpha: 1e-4,
            beta: 0.75,
            k: 1.0,
        }
    }
}
stateless!(LocalResponseNorm, |l, x| x
    .local_response_norm(l.size, l.alpha, l.beta, l.k));

/// [`Tensor::cosine_similarity`] with its settings.
#[derive(Clone, Copy, Debug)]
pub struct CosineSimilarity {
    /// The axis of the vectors, 1 by default. The result does not have it.
    pub axis: isize,
    /// The least that a norm counts as, 1e-8 by default.
    pub eps: f32,
}

impl Default for CosineSimilarity {
    fn default() -> CosineSimilarity {
        CosineSimilarity { axis: 1, eps: 1e-8 }
    }
}

impl CosineSimilarity {
    /// The similarity of each pair of vectors.
    pub fn forward(&self, a: &Tensor, b: &Tensor) -> Tensor {
        a.cosine_similarity(b, self.axis, self.eps)
    }
}

/// [`Tensor::pairwise_distance`] with its settings.
#[derive(Clone, Copy, Debug)]
pub struct PairwiseDistance {
    /// The exponent of the norm, 2 by default.
    pub p: f32,
    /// Added to each difference, 1e-6 by default.
    pub eps: f32,
}

impl Default for PairwiseDistance {
    fn default() -> PairwiseDistance {
        PairwiseDistance { p: 2.0, eps: 1e-6 }
    }
}

impl PairwiseDistance {
    /// The distance of each pair of vectors.
    pub fn forward(&self, a: &Tensor, b: &Tensor) -> Tensor {
        a.pairwise_distance(b, self.p, self.eps)
    }
}

/// The weights of a [`Tensor::deform_conv`], torchvision's `DeformConv2d`. The offsets (and mask)
/// are inputs: a model usually gets them from a convolution of its own.
pub struct DeformConv2d {
    /// `[output, input / groups, kh, kw]`.
    pub weight: Param,
    /// `[output]`.
    pub bias: Option<Param>,
    /// Stride, padding, dilation and groups.
    pub options: ConvOptions,
}

impl DeformConv2d {
    /// `groups` divides both `input` and `output`. Set the other options in `options`.
    pub fn new(
        input: usize,
        output: usize,
        kernel: [usize; 2],
        groups: usize,
        bias: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> DeformConv2d {
        let fan_in = input / groups * kernel[0] * kernel[1];
        let shape = [output, input / groups, kernel[0], kernel[1]];
        DeformConv2d {
            weight: init(&shape, fan_in, rng, device),
            bias: bias.then(|| init(&[output], fan_in, rng, device)),
            options: ConvOptions::default().groups(groups),
        }
    }

    /// The offsets and the mask have the shapes that [`Tensor::deform_conv`] says.
    pub fn forward(&self, x: &Tensor, offset: &Tensor, mask: Option<&Tensor>) -> Tensor {
        let _layer = crate::profile::named("DeformConv2d");
        let y = x.deform_conv(&self.weight.get(), offset, mask, &self.options);
        match &self.bias {
            Some(b) => {
                let b = b.get();
                &y + &b.reshape(&[b.len(), 1, 1])
            }
            None => y,
        }
    }

    /// `weight` and, if there is one, `bias`.
    pub fn params(&self) -> Vec<(String, Param)> {
        super::weight_bias(&self.weight, &self.bias)
    }
}
