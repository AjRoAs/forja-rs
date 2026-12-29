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
