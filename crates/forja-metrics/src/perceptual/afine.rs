//! A-FINE (Chen et al., CVPR 2025): fidelity to a reference and naturalness of both images, over
//! a fine-tuned CLIP ViT-B/32.
//!
//! Written after the authors' code (<https://github.com/ChrisDud0257/AFINE>, Apache-2.0). The
//! published weights are for non-commercial use only: [`Afine::download`] asks to say so.

use super::layers::{Conv, File, Linear, normalize};
use super::{AFINE, Result};
use crate::PerImage;
use forja::{Coordinates, DType, Device, Interpolation, Resize, Tensor};
use std::path::Path;

const WIDTH: usize = 768;
const HEADS: usize = 12;
const BLOCKS: usize = 12;
const PATCH: usize = 32;
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Says that the weights of A-FINE are used on their terms, CC BY-NC-SA 4.0: not commercially.
#[derive(Clone, Copy, Debug)]
pub struct NonCommercial;

#[derive(Clone)]
struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn load(file: &File, name: &str) -> Result<Norm> {
        Ok(Norm {
            weight: file.tensor(&format!("{name}.weight"))?,
            bias: file.tensor(&format!("{name}.bias"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let mean = x.mean_axis(-1);
        let centered = x - &mean;
        let variance = (&centered * &centered).mean_axis(-1);
        &(&(&centered / &(variance + 1e-5).sqrt()) * &self.weight) + &self.bias
    }
}

#[derive(Clone)]
struct Block {
    qkv: Linear,
    out: Linear,
    first: Norm,
    second: Norm,
    wide: Linear,
    narrow: Linear,
}

impl Block {
    fn load(file: &File, name: &str) -> Result<Block> {
        let linear = |part: &str| Linear::load(file, &format!("{name}.{part}"));
        Ok(Block {
            qkv: Linear {
                weight: file.tensor(&format!("{name}.attn.in_proj_weight"))?,
                bias: file.tensor(&format!("{name}.attn.in_proj_bias"))?,
            },
            out: linear("attn.out_proj")?,
            first: Norm::load(file, &format!("{name}.ln_1"))?,
            second: Norm::load(file, &format!("{name}.ln_2"))?,
            wide: linear("mlp.c_fc")?,
            narrow: linear("mlp.c_proj")?,
        })
    }

    /// `[n, tokens, width]`.
    fn forward(&self, x: &Tensor) -> Tensor {
        let &[n, tokens, width] = x.shape() else {
            unreachable!("three axes")
        };
        let head = width / HEADS;
        let qkv = self
            .qkv
            .forward(&self.first.forward(x))
            .reshape(&[n, tokens, 3, HEADS, head])
            .permute(&[2, 0, 3, 1, 4]);
        let [q, k, v] = [0, 1, 2].map(|i| qkv.narrow(0, i, 1).reshape(&[n * HEADS, tokens, head]));
        let scale = (head as f32).sqrt().recip();
        let weights = (q.matmul_transposed(&k, false, true) * scale).softmax(-1);
        let mixed = weights
            .matmul(&v)
            .reshape(&[n, HEADS, tokens, head])
            .permute(&[0, 2, 1, 3])
            .reshape(&[n, tokens, width]);
        let x = x + &self.out.forward(&mixed);
        let wide = self.wide.forward(&self.second.forward(&x));
        let wide = &wide * &(&wide * 1.702).sigmoid();
        &x + &self.narrow.forward(&wide)
    }
}

#[derive(Clone)]
struct Vit {
    patches: Conv,
    class: Tensor,
    positions: Tensor,
    before: Norm,
    blocks: Vec<Block>,
}

impl Vit {
    fn load(file: &File) -> Result<Vit> {
        let name = |part: &str| format!("finetuned_clip.visual.{part}");
        let blocks =
            (0..BLOCKS).map(|i| Block::load(file, &name(&format!("transformer.resblocks.{i}"))));
        Ok(Vit {
            patches: Conv::new(file.tensor(&name("conv1.weight"))?, None, PATCH, (0, 0)),
            class: file.tensor(&name("class_embedding"))?,
            positions: file.tensor(&name("positional_embedding"))?,
            before: Norm::load(file, &name("ln_pre"))?,
            blocks: blocks.collect::<Result<_>>()?,
        })
    }

    /// The patch tokens after each block, `[n, patches, width]`.
    fn features(&self, x: &Tensor) -> Vec<Tensor> {
        let n = x.shape()[0];
        let patches = self.patches.forward(x);
        let count = patches.len() / (n * WIDTH);
        let patches = patches.reshape(&[n, WIDTH, count]).transpose(1, 2);
        let class = self.class.reshape(&[1, 1, WIDTH]).expand(&[n, 1, WIDTH]);
        let tokens = Tensor::cat(&[&class, &patches], 1);
        // Resampled along the tokens to the size of this image; the same for 224x224.
        let mut positions = self.positions.clone();
        if positions.shape()[0] != count + 1 {
            let cubic = Resize::new(Interpolation::Cubic(-0.75), Coordinates::PytorchHalfPixel);
            positions = positions.resize(0, count + 1, None, &cubic);
        }
        let mut x = self.before.forward(&(&tokens + &positions));
        let mut out = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            x = block.forward(&x);
            out.push(x.narrow(1, 1, count));
        }
        out
    }
}

/// The pixels and the rectified features as `[n, positions, channels]`, whose statistics over the
/// positions both heads use.
fn levels(x: &Tensor, features: &[Tensor]) -> Vec<Tensor> {
    let (n, each) = (x.shape()[0], x.len() / (x.shape()[0] * 3));
    let pixels = x.reshape(&[n, 3, each]).transpose(1, 2);
    [pixels]
        .into_iter()
        .chain(features.iter().map(Tensor::relu))
        .collect()
}

fn mean_and_variance(x: &Tensor) -> (Tensor, Tensor, Tensor) {
    let mean = x.mean_axis(1);
    let centered = x - &mean;
    let variance = (&centered * &centered).mean_axis(1);
    let squeeze = |t: &Tensor| t.reshape(&[t.shape()[0], t.shape()[2]]);
    (squeeze(&mean), squeeze(&variance), centered)
}

/// The terms of A-FINE for each image, `[n]`. In all of them lower is better.
pub struct AfineScores {
    /// `afine` mapped to 0..100.
    pub scaled: Tensor,
    /// The fidelity of the image to the reference, weighted by the naturalness of both.
    pub afine: Tensor,
    /// How much the image departs from the reference.
    pub fidelity: Tensor,
    /// How unnatural the image looks.
    pub natural: Tensor,
    /// How unnatural the reference looks.
    pub natural_reference: Tensor,
}

/// Full-reference quality that does not take the reference to be perfect: a lower score is a
/// better image, and it may be better than the reference. Not symmetric.
#[derive(Clone)]
pub struct Afine {
    vit: Vit,
    project: Linear,
    head: (Linear, Linear),
    alpha: Vec<Tensor>,
    beta: Vec<Tensor>,
    /// Midpoint and slope of the logistics of naturalness and fidelity, and the adapter's `k`.
    natural: (f32, f32),
    fidelity: (f32, f32),
    k: f32,
}

impl Afine {
    /// From a file that is already here. `NonCommercial` says that the caller accepts its terms.
    pub fn from_files(
        weights: impl AsRef<Path>,
        _terms: NonCommercial,
        device: &Device,
    ) -> Result<Afine> {
        let file = File::open(weights.as_ref(), device)?;
        let scalar = |name: &str| -> Result<f32> {
            Ok(file
                .tensor(name)?
                .to_vec()
                .first()
                .copied()
                .ok_or("an empty scalar")?)
        };
        let softplus = |name: &str| -> Result<Tensor> {
            let t = file.tensor(name)?;
            Ok(t.reshape(&[t.len()]).softplus())
        };
        let (alpha, beta) = (softplus("fidelity.alpha")?, softplus("fidelity.beta")?);
        let sum = &alpha.sum() + &(&beta.sum() + 1e-10);
        let split = |t: &Tensor| {
            let t = t / &sum;
            let mut start = 0;
            (0..=BLOCKS)
                .map(|level| {
                    let c = if level == 0 { 3 } else { WIDTH };
                    start += c;
                    t.narrow(0, start - c, c).reshape(&[1, c])
                })
                .collect::<Vec<_>>()
        };
        Ok(Afine {
            vit: Vit::load(&file)?,
            project: Linear::load(&file, "natural.proj_feat")?,
            head: (
                Linear::load(&file, "natural.proj_head.0")?,
                Linear::load(&file, "natural.proj_head.2")?,
            ),
            alpha: split(&alpha),
            beta: split(&beta),
            natural: (
                scalar("natural_scale.yita3")?,
                scalar("natural_scale.yita4")?,
            ),
            fidelity: (
                scalar("fidelity_scale.yita3")?.clamp(0.05, 0.95),
                scalar("fidelity_scale.yita4")?.clamp(0.01, 0.70),
            ),
            k: scalar("adapter.k")?,
        })
    }

    /// The weights from the cache, downloaded if they are not there.
    #[cfg(feature = "download")]
    pub fn download(terms: NonCommercial, device: &Device) -> Result<Afine> {
        Afine::from_files(super::fetch(&AFINE)?, terms, device)
    }

    /// The file that [`Afine::download`] fetches.
    pub fn weights() -> super::Weights {
        AFINE
    }

    /// The pixels, resized so that both sides are multiples of 32, and their levels.
    fn levels(&self, x: &Tensor) -> Vec<Tensor> {
        let mut x = normalize(&x.to_dtype(DType::F32), MEAN, STD);
        let cubic = Resize::new(Interpolation::Cubic(-0.75), Coordinates::PytorchHalfPixel);
        for axis in [2, 3] {
            let size = x.shape()[axis];
            if !size.is_multiple_of(PATCH) {
                x = x.resize(axis as isize, size.next_multiple_of(PATCH), None, &cubic);
            }
        }
        let features = self.vit.features(&x);
        let constant = |v: [f32; 3]| Tensor::from_vec(v.to_vec(), &[1, 3, 1, 1], x.device());
        levels(&(&(&x * &constant(STD)) + &constant(MEAN)), &features)
    }

    fn naturalness(&self, levels: &[Tensor]) -> Tensor {
        let parts: Vec<Tensor> = levels
            .iter()
            .enumerate()
            .map(|(level, x)| {
                let (mean, variance, _) = mean_and_variance(x);
                let both = Tensor::cat(&[&mean, &variance], 1);
                if level == 0 {
                    both
                } else {
                    self.project.forward(&both)
                }
            })
            .collect();
        let all = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 1);
        let hidden = self.head.0.forward(&all).gelu_erf();
        let raw = self.head.1.forward(&hidden);
        logistic(&raw.reshape(&[raw.len()]), self.natural)
    }

    fn distance(&self, a: &[Tensor], b: &[Tensor]) -> Tensor {
        const C: f32 = 1e-10;
        let mut similarity: Option<Tensor> = None;
        for (level, (x, y)) in a.iter().zip(b).enumerate() {
            let (mx, vx, cx) = mean_and_variance(x);
            let (my, vy, cy) = mean_and_variance(y);
            let cov = (&cx * &cy).mean_axis(1).reshape(mx.shape());
            let s1 = &(&(&mx * &my) * 2.0 + C) / &(&(&(&mx * &mx) + &(&my * &my)) + C);
            let s2 = &(&cov * 2.0 + C) / &(&(&vx + &vy) + C);
            let part = &(&s1 * &self.alpha[level]) + &(&s2 * &self.beta[level]);
            let part = part.sum_axis(1).reshape(&[x.shape()[0]]);
            similarity = Some(match similarity {
                Some(sum) => &sum + &part,
                None => part,
            });
        }
        similarity.expect("levels") * -1.0 + 1.0
    }

    /// Every term for the images against their references, both `[n, 3, h, w]` from 0 to 1.
    pub fn forward(&self, images: &Tensor, references: &Tensor) -> AfineScores {
        let (a, b) = (self.levels(images), self.levels(references));
        let (natural, natural_reference) = (self.naturalness(&a), self.naturalness(&b));
        let fidelity = logistic(&self.distance(&a, &b), self.fidelity);
        // softplus of `k`.
        let k = self.k.exp().ln_1p();
        let weight = (&(&natural_reference - &natural) * k).exp();
        let afine = &(&weight * &natural) + &fidelity;
        let scaled = (&(&afine + 1.9710) * (1.0 / 2.3734)).sigmoid() * 100.0;
        AfineScores {
            scaled,
            afine,
            fidelity,
            natural,
            natural_reference,
        }
    }
}

/// From -2 to 2 around `middle`.
fn logistic(x: &Tensor, (middle, slope): (f32, f32)) -> Tensor {
    ((x - middle) * (slope.abs() + 1e-10).recip()).sigmoid() * 4.0 - 2.0
}

impl PerImage for Afine {
    fn title(&self) -> String {
        "A-FINE".into()
    }
    fn higher(&self) -> bool {
        false
    }
    fn scores(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        self.forward(predictions, targets).scaled
    }
}
