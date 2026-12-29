//! LPIPS v0.1 (Zhang et al. 2018), as the `lpips` package.

use super::layers::{AlexNet, Conv, File, SqueezeNet, Vgg16, max_pool, normalize};
use super::{ALEXNET, LPIPS_ALEX, LPIPS_SQUEEZE, LPIPS_VGG, Result, SQUEEZENET, VGG16, Weights};
use crate::PerImage;
use forja::{DType, Device, Tensor};
use std::path::Path;

/// The network whose activations are compared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LpipsNet {
    /// AlexNet, the fastest and the one to compare models with.
    Alex,
    /// VGG-16, the usual one for a loss.
    Vgg,
    /// SqueezeNet, the smallest.
    Squeeze,
}

impl LpipsNet {
    /// The weights of the network and those of the linear layers over it.
    pub fn weights(self) -> [Weights; 2] {
        match self {
            LpipsNet::Alex => [ALEXNET, LPIPS_ALEX],
            LpipsNet::Vgg => [VGG16, LPIPS_VGG],
            LpipsNet::Squeeze => [SQUEEZENET, LPIPS_SQUEEZE],
        }
    }
}

#[derive(Clone)]
enum Backbone {
    Alex(AlexNet),
    Vgg(Vgg16),
    Squeeze(SqueezeNet),
}

/// Learned perceptual image patch similarity: 0 for equal images, more is worse. It keeps
/// gradients, so it also serves as a loss.
#[derive(Clone)]
pub struct Lpips {
    backbone: Backbone,
    linear: Vec<Conv>,
}

impl Lpips {
    /// From files that are already here: the network, and the linear layers over it.
    pub fn from_files(
        net: LpipsNet,
        backbone: impl AsRef<Path>,
        linear: impl AsRef<Path>,
        device: &Device,
    ) -> Result<Lpips> {
        let file = File::open(backbone.as_ref(), device)?;
        let backbone = match net {
            LpipsNet::Alex => Backbone::Alex(AlexNet::load(&file)?),
            LpipsNet::Vgg => Backbone::Vgg(Vgg16::load(&file)?),
            LpipsNet::Squeeze => Backbone::Squeeze(SqueezeNet::load(&file)?),
        };
        let file = File::open(linear.as_ref(), device)?;
        let layers = match net {
            LpipsNet::Squeeze => 7,
            _ => 5,
        };
        let linear = (0..layers).map(|i| {
            let weight = file.tensor(&format!("lin{i}.model.1.weight"))?;
            Ok(Conv::new(weight, None, 1, (0, 0)))
        });
        Ok(Lpips {
            backbone,
            linear: linear.collect::<Result<_>>()?,
        })
    }

    /// The weights from the cache, downloaded if they are not there.
    #[cfg(feature = "download")]
    pub fn download(net: LpipsNet, device: &Device) -> Result<Lpips> {
        let [backbone, linear] = net.weights();
        Lpips::from_files(
            net,
            super::fetch(&backbone)?,
            super::fetch(&linear)?,
            device,
        )
    }

    fn features(&self, x: &Tensor) -> Vec<Tensor> {
        // From [0, 1] to [-1, 1] and then the scaling layer of the package.
        let x = normalize(
            &(x * 2.0 - 1.0),
            [-0.030, -0.088, -0.188],
            [0.458, 0.448, 0.450],
        );
        match &self.backbone {
            Backbone::Alex(net) => net.features(&x),
            Backbone::Vgg(net) => net.features(&x, |_, x| max_pool(x, 2, 2, false)),
            Backbone::Squeeze(net) => net.features(&x),
        }
    }

    /// The distance of each image, `[n]`.
    pub fn forward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let n = predictions.shape()[0];
        let (a, b) = (
            predictions.to_dtype(DType::F32),
            targets.to_dtype(DType::F32),
        );
        let (a, b) = (self.features(&a), self.features(&b));
        let mut total: Option<Tensor> = None;
        for ((a, b), linear) in a.iter().zip(&b).zip(&self.linear) {
            let difference = &unit_length(a) - &unit_length(b);
            let map = linear.forward(&(&difference * &difference));
            let each = map.len() / n;
            let mean = map.reshape(&[n, each]).mean_axis(1).reshape(&[n]);
            total = Some(match total {
                Some(total) => &total + &mean,
                None => mean,
            });
        }
        total.expect("at least one layer")
    }
}

/// Each position divided by the length of its vector of channels.
fn unit_length(x: &Tensor) -> Tensor {
    let square = (x * x).sum_axis(1);
    // The derivative of the root at 0 is infinite; where every channel is 0 it does not matter.
    let zero = square.eq(0.0);
    let length = square
        .masked_fill(&zero, 1.0)
        .sqrt()
        .masked_fill(&zero, 0.0);
    x / &(&length + 1e-10)
}

impl PerImage for Lpips {
    fn title(&self) -> String {
        "LPIPS".into()
    }
    fn higher(&self) -> bool {
        false
    }
    fn scores(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        self.forward(predictions, targets)
    }
}
