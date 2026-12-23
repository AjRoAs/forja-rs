//! ResNet-18 and MobileNetV2 with the weight names of timm.

use forja::{ConvOptions, Device, Error, PoolOptions, Result, Tensor, io};
use std::collections::BTreeMap;

pub const SIDE: usize = 224;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// A convolution with its batch normalization folded into the kernel and the bias.
struct Conv {
    weight: Tensor,
    bias: Tensor,
    options: ConvOptions,
}

struct Weights(BTreeMap<String, Tensor>);

impl Weights {
    fn get(&self, name: &str) -> Result<&Tensor> {
        self.0.get(name).ok_or_else(|| Error::Format(format!("missing tensor {name}")))
    }

    fn conv(&self, conv: &str, norm: &str, stride: usize) -> Result<Conv> {
        let w = self.get(&format!("{conv}.weight"))?;
        let p = |name: &str| self.get(&format!("{norm}.{name}"));
        let scale = p("weight")? / &(p("running_var")? + 1e-5).sqrt();
        let out = w.shape()[0];
        // Every depthwise kernel here has one input channel.
        let groups = if w.shape()[1] == 1 { out } else { 1 };
        Ok(Conv {
            weight: w * &scale.reshape(&[out, 1, 1, 1]),
            bias: (p("bias")? - &(p("running_mean")? * &scale)).reshape(&[out, 1, 1]),
            options: ConvOptions::default().stride(&[stride]).padding(&[w.shape()[2] / 2]).groups(groups),
        })
    }
}

impl Conv {
    fn run(&self, x: &Tensor) -> Tensor {
        &x.conv(&self.weight, &self.options) + &self.bias
    }
}

/// Convolutions with an activation after each but the last, and what is added to their result.
struct Block {
    convs: Vec<Conv>,
    shortcut: Shortcut,
}

enum Shortcut {
    None,
    Input,
    Conv(Conv),
}

pub struct Model {
    resnet: bool,
    stem: Conv,
    blocks: Vec<Block>,
    head: Option<Conv>,
    weight: Tensor,
    bias: Tensor,
}

impl Model {
    /// From the contents of a safetensors file; its tensor names tell which model it is.
    pub fn new(file: &[u8], device: &Device) -> Result<Model> {
        // The folding runs on the CPU, so that every device gets the same weights.
        let w = Weights(io::from_bytes(file, &Device::cpu())?);
        let resnet = w.get("conv_stem.weight").is_err();
        let mut blocks = Vec::new();
        for s in 0.. {
            let stage = if resnet { format!("layer{}", s + 1) } else { format!("blocks.{s}") };
            let inside = if resnet { "conv1" } else { "conv_dw" };
            if w.get(&format!("{stage}.0.{inside}.weight")).is_err() {
                break;
            }
            for b in 0.. {
                let at = |name: &str| format!("{stage}.{b}.{name}");
                if w.get(&at(&format!("{inside}.weight"))).is_err() {
                    break;
                }
                let down = if resnet { s > 0 } else { [1, 2, 3, 5].contains(&s) };
                let stride = if down && b == 0 { 2 } else { 1 };
                let names: &[(&str, usize)] = match (resnet, s) {
                    (true, _) => &[("conv1", stride), ("conv2", 1)],
                    (false, 0) => &[("conv_dw", stride), ("conv_pw", 1)],
                    _ => &[("conv_pw", 1), ("conv_dw", stride), ("conv_pwl", 1)],
                };
                let convs = names.iter().enumerate();
                let convs = convs.map(|(i, &(name, stride))| w.conv(&at(name), &at(&format!("bn{}", i + 1)), stride));
                let shortcut = if w.get(&at("downsample.0.weight")).is_ok() {
                    Shortcut::Conv(w.conv(&at("downsample.0"), &at("downsample.1"), stride)?)
                } else if resnet || b > 0 {
                    Shortcut::Input
                } else {
                    Shortcut::None
                };
                blocks.push(Block { convs: convs.collect::<Result<_>>()?, shortcut });
            }
        }
        let classifier = if resnet { "fc" } else { "classifier" };
        let mut model = Model {
            resnet,
            stem: w.conv(if resnet { "conv1" } else { "conv_stem" }, "bn1", 2)?,
            blocks,
            head: if resnet { None } else { Some(w.conv("conv_head", "bn2", 1)?) },
            weight: w.get(&format!("{classifier}.weight"))?.to_device(device),
            bias: w.get(&format!("{classifier}.bias"))?.to_device(device),
        };
        let blocks = model.blocks.iter_mut().flat_map(|b| {
            let shortcut = match &mut b.shortcut {
                Shortcut::Conv(c) => Some(c),
                _ => None,
            };
            b.convs.iter_mut().chain(shortcut)
        });
        for c in blocks.chain([&mut model.stem]).chain(&mut model.head) {
            c.weight = c.weight.to_device(device);
            c.bias = c.bias.to_device(device);
        }
        Ok(model)
    }

    fn activation(&self, x: &Tensor) -> Tensor {
        if self.resnet { x.relu() } else { x.clamp(0.0, 6.0) }
    }

    /// Logits of the 1000 ImageNet classes for a `SIDE x SIDE` image, 3 bytes per pixel.
    pub fn run(&self, rgb: &[u8]) -> Tensor {
        assert_eq!(rgb.len(), SIDE * SIDE * 3, "expected a {SIDE}x{SIDE} RGB image");
        let plane = |c: usize| rgb[c..].iter().step_by(3).map(move |&v| (v as f32 / 255.0 - MEAN[c]) / STD[c]);
        let x = Tensor::from_vec((0..3).flat_map(plane).collect(), &[1, 3, SIDE, SIDE], self.weight.device());
        let mut x = self.activation(&self.stem.run(&x));
        if self.resnet {
            x = x.max_pool(&PoolOptions::new(&[3, 3]).stride(&[2, 2]).padding(&[1, 1]));
        }
        for b in &self.blocks {
            let mut y = b.convs[0].run(&x);
            for c in &b.convs[1..] {
                y = c.run(&self.activation(&y));
            }
            y = match &b.shortcut {
                Shortcut::None => y,
                Shortcut::Input => &y + &x,
                Shortcut::Conv(c) => &y + &c.run(&x),
            };
            x = if self.resnet { y.relu() } else { y };
        }
        if let Some(head) = &self.head {
            x = self.activation(&head.run(&x));
        }
        let channels = x.shape()[1];
        let x = x.reshape(&[1, channels, x.len() / channels]).mean_axis(-1).reshape(&[1, channels]);
        &x.matmul_t(&self.weight) + &self.bias
    }
}
