//! Frozen convolutions and linear layers read from `.pth` files, and the backbones.

use super::Result;
use forja::io::PtFile;
use forja::{ConvOptions, DType, Device, PoolOptions, Tensor};

/// An opened file and the device its tensors go to.
pub struct File<'a> {
    pub pt: PtFile,
    pub device: &'a Device,
}

impl<'a> File<'a> {
    pub fn open(path: &std::path::Path, device: &'a Device) -> Result<File<'a>> {
        Ok(File {
            pt: PtFile::open(path)?,
            device,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        Ok(self.pt.tensor(name, self.device)?.to_dtype(DType::F32))
    }
}

#[derive(Clone)]
pub struct Conv {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub options: ConvOptions,
}

impl Conv {
    pub fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        stride: usize,
        padding: (usize, usize),
    ) -> Conv {
        let options = ConvOptions::default()
            .stride(&[stride, stride])
            .padding(&[padding.0, padding.1]);
        Conv {
            weight,
            bias,
            options,
        }
    }

    /// `{name}.weight` and `{name}.bias`.
    pub fn load(file: &File, name: &str, stride: usize, padding: usize) -> Result<Conv> {
        Ok(Conv::new(
            file.tensor(&format!("{name}.weight"))?,
            Some(file.tensor(&format!("{name}.bias"))?),
            stride,
            (padding, padding),
        ))
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let y = x.conv(&self.weight, &self.options);
        match &self.bias {
            Some(bias) => &y + &bias.reshape(&[1, bias.len(), 1, 1]),
            None => y,
        }
    }

    pub fn relu(&self, x: &Tensor) -> Tensor {
        self.forward(x).relu()
    }
}

/// `x @ weight^T + bias`, the weight as PyTorch keeps it: `[out, in]`.
#[derive(Clone)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl Linear {
    pub fn load(file: &File, name: &str) -> Result<Linear> {
        Ok(Linear {
            weight: file.tensor(&format!("{name}.weight"))?,
            bias: file.tensor(&format!("{name}.bias"))?,
        })
    }

    /// `[.., in]` to `[.., out]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let mut shape = x.shape().to_vec();
        let inputs = shape.pop().expect("an axis of features");
        let rows: usize = shape.iter().product();
        let y = x
            .reshape(&[rows, inputs])
            .matmul_transposed(&self.weight, false, true);
        shape.push(self.bias.len());
        (&y + &self.bias).reshape(&shape)
    }
}

pub fn max_pool(x: &Tensor, size: usize, stride: usize, ceil: bool) -> Tensor {
    let mut options = PoolOptions::new(&[size, size]).stride(&[stride, stride]);
    options.ceil_mode = ceil;
    x.max_pool(&options)
}

/// The thirteen convolutions of VGG16, in the groups that its poolings separate.
#[derive(Clone)]
pub struct Vgg16(pub Vec<Vec<Conv>>);

impl Vgg16 {
    pub fn load(file: &File) -> Result<Vgg16> {
        let groups: [&[usize]; 5] = [
            &[0, 2],
            &[5, 7],
            &[10, 12, 14],
            &[17, 19, 21],
            &[24, 26, 28],
        ];
        let groups = groups.iter().map(|group| {
            group
                .iter()
                .map(|i| Conv::load(file, &format!("features.{i}"), 1, 1))
                .collect()
        });
        Ok(Vgg16(groups.collect::<Result<_>>()?))
    }

    /// The last activation of each group; `pool` goes between them.
    pub fn features(&self, x: &Tensor, pool: impl Fn(usize, &Tensor) -> Tensor) -> Vec<Tensor> {
        let mut out: Vec<Tensor> = Vec::new();
        for (i, group) in self.0.iter().enumerate() {
            let input = match out.last() {
                Some(last) => pool(i - 1, last),
                None => x.clone(),
            };
            out.push(group.iter().fold(input, |x, conv| conv.relu(&x)));
        }
        out
    }
}

/// The five convolutions of AlexNet.
#[derive(Clone)]
pub struct AlexNet(Vec<Conv>);

impl AlexNet {
    pub fn load(file: &File) -> Result<AlexNet> {
        let layers = [(0, 4, 2), (3, 1, 2), (6, 1, 1), (8, 1, 1), (10, 1, 1)];
        let layers = layers.iter().map(|&(i, stride, padding)| {
            Conv::load(file, &format!("features.{i}"), stride, padding)
        });
        Ok(AlexNet(layers.collect::<Result<_>>()?))
    }

    pub fn features(&self, x: &Tensor) -> Vec<Tensor> {
        let mut out: Vec<Tensor> = Vec::new();
        for (i, conv) in self.0.iter().enumerate() {
            let input = match out.last() {
                Some(last) if i < 3 => max_pool(last, 3, 2, false),
                Some(last) => last.clone(),
                None => x.clone(),
            };
            out.push(conv.relu(&input));
        }
        out
    }
}

#[derive(Clone)]
struct Fire {
    squeeze: Conv,
    one: Conv,
    three: Conv,
}

impl Fire {
    fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.squeeze.relu(x);
        Tensor::cat(&[&self.one.relu(&x), &self.three.relu(&x)], 1)
    }
}

/// SqueezeNet 1.1.
#[derive(Clone)]
pub struct SqueezeNet {
    first: Conv,
    fires: Vec<Fire>,
}

impl SqueezeNet {
    pub fn load(file: &File) -> Result<SqueezeNet> {
        let fire = |i: usize| -> Result<Fire> {
            let part =
                |name, padding| Conv::load(file, &format!("features.{i}.{name}"), 1, padding);
            Ok(Fire {
                squeeze: part("squeeze", 0)?,
                one: part("expand1x1", 0)?,
                three: part("expand3x3", 1)?,
            })
        };
        let fires = [3, 4, 6, 7, 9, 10, 11, 12].map(fire);
        Ok(SqueezeNet {
            first: Conv::load(file, "features.0", 2, 0)?,
            fires: fires.into_iter().collect::<Result<_>>()?,
        })
    }

    /// The seven activations that LPIPS looks at.
    pub fn features(&self, x: &Tensor) -> Vec<Tensor> {
        let fire = |i: usize, x: &Tensor| self.fires[i].forward(x);
        let pool = |x: &Tensor| max_pool(x, 3, 2, true);
        let a = self.first.relu(x);
        let b = fire(1, &fire(0, &pool(&a)));
        let c = fire(3, &fire(2, &pool(&b)));
        let d = fire(4, &pool(&c));
        let e = fire(5, &d);
        let f = fire(6, &e);
        let g = fire(7, &f);
        vec![a, b, c, d, e, f, g]
    }
}

/// `(x - mean) / std` for each of the three channels.
pub fn normalize(x: &Tensor, mean: [f32; 3], std: [f32; 3]) -> Tensor {
    assert!(
        x.rank() == 4 && x.shape()[1] == 3,
        "images are [n, 3, h, w], not {:?}",
        x.shape()
    );
    let constant = |v: [f32; 3]| Tensor::from_vec(v.to_vec(), &[1, 3, 1, 1], x.device());
    &(x - &constant(mean)) / &constant(std)
}
