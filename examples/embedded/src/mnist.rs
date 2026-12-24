//! The model and its test cases, which the program for the board, `examples/mnist_small.rs` and
//! `tests/embedded.rs` share. It works with and without `std`.

extern crate alloc;

use alloc::{string::String, vec::Vec};
use forja::nn::{Conv2d, Linear, Module};
use forja::{Device, Result, Rng, Tensor, io, no_grad};

pub const PIXELS: usize = 28 * 28;
pub const CLASSES: usize = 10;

/// 6 thousand parameters, trained by `examples/mnist_small.rs`.
pub struct Small {
    conv1: Conv2d,
    conv2: Conv2d,
    fc: Linear,
}

impl Small {
    pub fn new(rng: &mut Rng, d: &Device) -> Small {
        Small {
            conv1: Conv2d::new(1, 8, 5, true, rng, d),
            conv2: Conv2d::new(8, 16, 5, true, rng, d),
            fc: Linear::new(16 * 4 * 4, CLASSES, true, rng, d),
        }
    }

    /// With the weights of a safetensors file in memory.
    pub fn load(weights: &[u8], d: &Device) -> Result<Small> {
        let model = Small::new(&mut Rng::new(0), d);
        io::load_params_from_bytes(weights, &model.params())?;
        Ok(model)
    }
}

impl Module for Small {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.conv1.forward(x).relu().max_pool2d(2, 2);
        let x = self.conv2.forward(&x).relu().max_pool2d(2, 2);
        self.fc.forward(&x.reshape(&[x.shape()[0], 16 * 4 * 4]))
    }
    forja::submodules!(conv1, conv2, fc);
}

/// Grey levels as the network takes them.
pub fn input(images: &[u8], d: &Device) -> Tensor {
    let x = images.iter().map(|&p| (p as f32 / 255.0 - 0.1307) / 0.3081);
    Tensor::from_vec(x.collect(), &[images.len() / PIXELS, 1, 28, 28], d)
}

pub struct Case {
    pub image: &'static [u8],
    pub label: usize,
    /// PyTorch's.
    pub logits: [f32; CLASSES],
}

/// The cases in a file of `scripts/gen_embedded_fixtures.py`: all the images, then all the labels, then
/// all the outputs.
pub fn cases(file: &'static [u8]) -> impl Iterator<Item = Case> {
    let n = file.len() / (PIXELS + 1 + 4 * CLASSES);
    let (images, rest) = file.split_at(n * PIXELS);
    let (labels, logits) = rest.split_at(n);
    (0..n).map(move |i| Case {
        image: &images[i * PIXELS..][..PIXELS],
        label: labels[i] as usize,
        logits: core::array::from_fn(|c| {
            let at = 4 * (i * CLASSES + c);
            f32::from_le_bytes([logits[at], logits[at + 1], logits[at + 2], logits[at + 3]])
        }),
    })
}

/// What a machine got on some cases.
#[derive(Debug, PartialEq)]
pub struct Outcome {
    pub images: usize,
    /// Images whose class is the label.
    pub right: usize,
    /// Images whose class is PyTorch's.
    pub as_pytorch: usize,
    /// The largest difference between an output and PyTorch's.
    pub worst: f32,
    /// A hash of the bits of every output, to compare machines.
    pub bits: u32,
}

pub fn run(model: &Small, cases: impl Iterator<Item = Case>, d: &Device) -> Outcome {
    let mut out = Outcome {
        images: 0,
        right: 0,
        as_pytorch: 0,
        worst: 0.0,
        bits: 0x811c_9dc5,
    };
    for case in cases {
        let logits = no_grad(|| model.forward(&input(case.image, d))).to_vec();
        let class = largest(&logits);
        out.images += 1;
        out.right += usize::from(class == case.label);
        out.as_pytorch += usize::from(class == largest(&case.logits));
        for (got, want) in logits.iter().zip(case.logits) {
            let off = (got - want).abs();
            // Unlike `f32::max`, keeps NaN.
            out.worst = if off <= out.worst { out.worst } else { off };
            for b in got.to_le_bytes() {
                // FNV-1a.
                out.bits = (out.bits ^ u32::from(b)).wrapping_mul(0x0100_0193);
            }
        }
    }
    out
}

pub fn largest(logits: &[f32]) -> usize {
    (1..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best })
}
