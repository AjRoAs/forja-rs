//! DISTS (Ding et al. 2020), as the `DISTS-pytorch` package: structure and texture over the
//! activations of VGG16, with L2 pooling instead of max pooling.

use super::layers::{File, Vgg16, normalize};
use super::{DISTS, Result, VGG16};
use crate::PerImage;
use forja::{ConvOptions, DType, Device, Tensor};
use std::path::Path;

const CHANNELS: [usize; 6] = [3, 64, 128, 256, 512, 512];
const EPSILON: f32 = 1e-6;

/// Deep image structure and texture similarity: 0 for equal images, more is worse. It keeps
/// gradients, so it also serves as a loss.
#[derive(Clone)]
pub struct Dists {
    vgg: Vgg16,
    /// The weights of the means and of the covariances of each level, divided by their sum.
    alpha: Vec<Tensor>,
    beta: Vec<Tensor>,
}

impl Dists {
    /// From files that are already here: those of [`VGG16`] and [`DISTS`].
    pub fn from_files(
        vgg16: impl AsRef<Path>,
        weights: impl AsRef<Path>,
        device: &Device,
    ) -> Result<Dists> {
        let vgg = Vgg16::load(&File::open(vgg16.as_ref(), device)?)?;
        let file = File::open(weights.as_ref(), device)?;
        let (alpha, beta) = (file.tensor("alpha")?, file.tensor("beta")?);
        let sum = &alpha.sum() + &beta.sum();
        let split = |t: &Tensor| {
            let t = t / &sum;
            let mut start = 0;
            let levels = CHANNELS.map(|c| {
                start += c;
                t.narrow(1, start - c, c).reshape(&[1, c])
            });
            levels.to_vec()
        };
        Ok(Dists {
            vgg,
            alpha: split(&alpha),
            beta: split(&beta),
        })
    }

    /// The weights from the cache, downloaded if they are not there.
    #[cfg(feature = "download")]
    pub fn download(device: &Device) -> Result<Dists> {
        Dists::from_files(super::fetch(&VGG16)?, super::fetch(&DISTS)?, device)
    }

    /// The files that [`Dists::download`] fetches.
    pub fn weights() -> [super::Weights; 2] {
        [VGG16, DISTS]
    }

    /// The images and the five activations.
    fn features(&self, x: &Tensor) -> Vec<Tensor> {
        let normal = normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
        let mut out = vec![x.clone()];
        out.extend(self.vgg.features(&normal, |_, x| l2_pool(x)));
        out
    }

    /// The distance of each image, `[n]`.
    pub fn forward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let n = predictions.shape()[0];
        let (a, b) = (
            predictions.to_dtype(DType::F32),
            targets.to_dtype(DType::F32),
        );
        let (a, b) = (self.features(&a), self.features(&b));
        let mut similarity: Option<Tensor> = None;
        for (level, (x, y)) in a.iter().zip(&b).enumerate() {
            let c = CHANNELS[level];
            // `[n, c, positions]`, so that means over the image are over the last axis.
            let flat = |t: &Tensor| t.reshape(&[n, c, t.len() / (n * c)]);
            let (x, y) = (flat(x), flat(y));
            let mean = |t: &Tensor| t.mean_axis(2).reshape(&[n, c]);
            let (mx, my) = (mean(&x), mean(&y));
            let center = |t: &Tensor, m: &Tensor| t - &m.reshape(&[n, c, 1]);
            let (cx, cy) = (center(&x, &mx), center(&y, &my));
            let (vx, vy, cov) = (mean(&(&cx * &cx)), mean(&(&cy * &cy)), mean(&(&cx * &cy)));
            let s1 = &(&(&mx * &my) * 2.0 + EPSILON) / &(&(&(&mx * &mx) + &(&my * &my)) + EPSILON);
            let s2 = &(&cov * 2.0 + EPSILON) / &(&(&vx + &vy) + EPSILON);
            let part = &(&s1 * &self.alpha[level]) + &(&s2 * &self.beta[level]);
            let part = part.sum_axis(1).reshape(&[n]);
            similarity = Some(match similarity {
                Some(sum) => &sum + &part,
                None => part,
            });
        }
        similarity.expect("six levels") * -1.0 + 1.0
    }
}

/// The root of a Hann-weighted mean of squares, every other position.
fn l2_pool(x: &Tensor) -> Tensor {
    let c = x.shape()[1];
    // `numpy.hanning(5)[1:-1]`, times itself and divided by the sum.
    let line = [0.5, 1.0, 0.5];
    let window: Vec<f32> = (0..c * 9)
        .map(|i| line[i % 9 / 3] * line[i % 3] / 4.0)
        .collect();
    let window = Tensor::from_vec(window, &[c, 1, 3, 3], x.device());
    let mut options = ConvOptions::default().stride(&[2, 2]).padding(&[1, 1]);
    options.groups = c;
    ((x * x).conv(&window, &options) + 1e-12).sqrt()
}

impl PerImage for Dists {
    fn title(&self) -> String {
        "DISTS".into()
    }
    fn higher(&self) -> bool {
        false
    }
    fn scores(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        self.forward(predictions, targets)
    }
}
