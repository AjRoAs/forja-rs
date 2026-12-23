//! The CNN and the data of the mnist example, which examples/web shares.

use forja::nn::{Conv2d, Linear, Module, Param, scoped};
use forja::{Device, Rng, Tensor};

pub struct Cnn {
    conv1: Conv2d,
    conv2: Conv2d,
    fc1: Linear,
    fc2: Linear,
}

impl Cnn {
    pub fn new(rng: &mut Rng, d: &Device) -> Cnn {
        Cnn {
            conv1: Conv2d::new(1, 16, 5, true, rng, d),
            conv2: Conv2d::new(16, 32, 5, true, rng, d),
            fc1: Linear::new(32 * 4 * 4, 128, true, rng, d),
            fc2: Linear::new(128, 10, true, rng, d),
        }
    }
}

impl Module for Cnn {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.conv1.forward(x).relu().max_pool2d(2, 2);
        let x = self.conv2.forward(&x).relu().max_pool2d(2, 2);
        let x = x.reshape(&[x.shape()[0], 32 * 4 * 4]);
        self.fc2.forward(&self.fc1.forward(&x).relu())
    }
    fn params(&self) -> Vec<(String, Param)> {
        [
            scoped("conv1", &self.conv1),
            scoped("conv2", &self.conv2),
            scoped("fc1", &self.fc1),
            scoped("fc2", &self.fc2),
        ]
        .concat()
    }
}

pub struct Split {
    images: Vec<u8>,
    pub labels: Vec<u8>,
}

impl Split {
    /// From the contents of the decompressed idx files.
    pub fn new(images: &[u8], labels: &[u8]) -> Result<Split, String> {
        if labels.len() < 8 || images.len() != 16 + (labels.len() - 8) * 784 {
            return Err("image and label files do not match".into());
        }
        Ok(Split {
            images: images[16..].to_vec(),
            labels: labels[8..].to_vec(),
        })
    }

    pub fn batch(&self, idx: &[usize], d: &Device) -> (Tensor, Vec<u32>) {
        let px = idx
            .iter()
            .flat_map(|&i| &self.images[i * 784..][..784])
            .map(|&p| (p as f32 / 255.0 - 0.1307) / 0.3081);
        let x = Tensor::from_vec(px.collect(), &[idx.len(), 1, 28, 28], d);
        (x, idx.iter().map(|&i| self.labels[i] as u32).collect())
    }
}
