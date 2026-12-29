//! Initial values of weights. Layers start as PyTorch's do; to choose otherwise, apply an [`Init`]
//! to a layer once built:
//!
//! ```
//! use forja::nn::{Init, Linear, Module};
//! use forja::{Device, Rng};
//!
//! let (mut rng, dev) = (Rng::new(0), Device::cpu());
//! let layer = Linear::new(64, 64, true, &mut rng, &dev);
//! Init::Orthogonal { gain: 1.0 }.apply(&layer.weight, &mut rng);
//! Init::XavierNormal { gain: 1.0 }.apply_to(&layer.params(), &mut rng);
//! ```

use std::prelude::v1::*;
use super::Param;
use crate::{Device, Rng, Tensor};

/// A distribution to draw weights from. Fans are those of
/// `torch.nn.init`: for `[out, in, *kernel]`, `fan_in = in * kernel` and
/// `fan_out = out * kernel`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Init {
    /// This value everywhere.
    Constant(f32),
    /// 0 everywhere.
    Zeros,
    /// 1 everywhere.
    Ones,
    /// Uniform in `[min, max)`.
    Uniform {
        /// The smallest value.
        min: f32,
        /// What no value reaches.
        max: f32,
    },
    /// A normal distribution.
    Normal {
        /// Its mean.
        mean: f32,
        /// Its standard deviation.
        std: f32,
    },
    /// A normal distribution cut to `[min, max]` (absolute values, as `trunc_normal_`).
    TruncatedNormal {
        /// The mean before cutting.
        mean: f32,
        /// The standard deviation before cutting.
        std: f32,
        /// The smallest value.
        min: f32,
        /// The largest value.
        max: f32,
    },
    /// Uniform with `std = gain / sqrt(fan)`, `fan` being `fan_in` unless `fan_out_only`.
    KaimingUniform {
        /// What the activation needs: `sqrt(2)` for ReLU.
        gain: f32,
        /// Divides by `fan_out` instead of `fan_in`.
        fan_out_only: bool,
    },
    /// Normal, with the same deviation as `KaimingUniform`.
    KaimingNormal {
        /// What the activation needs: `sqrt(2)` for ReLU.
        gain: f32,
        /// Divides by `fan_out` instead of `fan_in`.
        fan_out_only: bool,
    },
    /// Glorot: uniform with `std = gain * sqrt(2 / (fan_in + fan_out))`.
    XavierUniform {
        /// Multiplies the deviation.
        gain: f32,
    },
    /// Normal, with the same deviation as `XavierUniform`.
    XavierNormal {
        /// Multiplies the deviation.
        gain: f32,
    },
    /// Orthonormal rows or columns, whichever are fewer, of `[shape[0], rest]`, times `gain`,
    /// uniformly distributed among such matrices.
    Orthogonal {
        /// Multiplies the matrix.
        gain: f32,
    },
}

/// `(fan_in, fan_out)` of a weight of `shape`; a vector counts its length for both.
pub fn fans(shape: &[usize]) -> (usize, usize) {
    match shape {
        [] => (1, 1),
        [n] => (*n, *n),
        [out, input, kernel @ ..] => {
            let k: usize = kernel.iter().product();
            (input * k, out * k)
        }
    }
}

impl Init {
    /// PyTorch's default for linear and convolution layers.
    pub fn pytorch_default() -> Init {
        Init::KaimingUniform {
            gain: 1.0 / 3f32.sqrt(),
            fan_out_only: false,
        }
    }

    /// The values of a weight of `shape` in row-major order, given its fans.
    pub fn values(
        &self,
        shape: &[usize],
        fan_in: usize,
        fan_out: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let n: usize = shape.iter().product();
        let uniform = |min: f32, max: f32, rng: &mut Rng| -> Vec<f32> {
            assert!(min <= max, "uniform from {min} to {max}");
            (0..n).map(|_| min + (max - min) * rng.uniform()).collect()
        };
        let normal = |mean: f32, std: f32, rng: &mut Rng| -> Vec<f32> {
            (0..n).map(|_| mean + std * rng.normal()).collect()
        };
        let fan = |out: bool| (if out { fan_out } else { fan_in }).max(1) as f32;
        let xavier = |gain: f32| gain * (2.0 / (fan_in + fan_out).max(1) as f32).sqrt();
        match *self {
            Init::Constant(v) => vec![v; n],
            Init::Zeros => vec![0.0; n],
            Init::Ones => vec![1.0; n],
            Init::Uniform { min, max } => uniform(min, max, rng),
            Init::Normal { mean, std } => normal(mean, std, rng),
            Init::TruncatedNormal {
                mean,
                std,
                min,
                max,
            } => truncated(n, mean, std, (min, max), rng),
            Init::KaimingUniform { gain, fan_out_only } => {
                let a = 3f32.sqrt() * gain / fan(fan_out_only).sqrt();
                uniform(-a, a, rng)
            }
            Init::KaimingNormal { gain, fan_out_only } => {
                normal(0.0, gain / fan(fan_out_only).sqrt(), rng)
            }
            Init::XavierUniform { gain } => {
                let a = 3f32.sqrt() * xavier(gain);
                uniform(-a, a, rng)
            }
            Init::XavierNormal { gain } => normal(0.0, xavier(gain), rng),
            Init::Orthogonal { gain } => orthogonal(shape, gain, rng),
        }
    }

    /// A tensor of `shape`, with the fans [`fans`] gives it.
    pub fn tensor(&self, shape: &[usize], rng: &mut Rng, device: &Device) -> Tensor {
        let (fan_in, fan_out) = fans(shape);
        Tensor::from_vec(self.values(shape, fan_in, fan_out, rng), shape, device)
    }

    /// Draws new values for `param`, which keeps its type and device.
    pub fn apply(&self, param: &Param, rng: &mut Rng) {
        let t = param.get();
        let new = self.tensor(t.shape(), rng, t.device());
        param.replace(&new.to_dtype(t.dtype()));
    }

    /// Applies to the weights among `params`: those of rank 2 or more. Biases and norm scales
    /// stay.
    pub fn apply_to(&self, params: &[(String, Param)], rng: &mut Rng) {
        for (_, p) in params {
            let t = p.get();
            // Quantized weights have no gradients to start a training from.
            if t.rank() >= 2 && t.dtype().is_float() {
                self.apply(p, rng);
            }
        }
    }
}

fn truncated(n: usize, mean: f32, std: f32, (min, max): (f32, f32), rng: &mut Rng) -> Vec<f32> {
    assert!(
        min < max && std > 0.0,
        "truncated normal of std {std} in [{min}, {max}]"
    );
    let (a, b) = ((min - mean) / std, (max - mean) / std);
    assert!(
        a < 4.0 && b > -4.0,
        "[{min}, {max}] lies in the far tail of the distribution"
    );
    // A narrow interval is sampled uniformly and thinned by the density, so that the number of
    // rejections stays small either way.
    let narrow = b - a < 2.0;
    let peak = 0.0f32.clamp(a, b);
    (0..n)
        .map(|_| {
            loop {
                let z = if narrow {
                    a + (b - a) * rng.uniform()
                } else {
                    rng.normal()
                };
                let keep = if narrow {
                    rng.uniform() < (0.5 * (peak * peak - z * z)).exp()
                } else {
                    z >= a && z <= b
                };
                if keep {
                    break (mean + std * z).clamp(min, max);
                }
            }
        })
        .collect()
}

/// Gram-Schmidt on Gaussian vectors, twice for accuracy. Its triangular factor has a positive
/// diagonal, which makes the result uniform among orthogonal matrices.
fn orthogonal(shape: &[usize], gain: f32, rng: &mut Rng) -> Vec<f32> {
    assert!(
        shape.len() >= 2,
        "orthogonal weights need two axes, got {shape:?}"
    );
    let rows = shape[0];
    let cols: usize = shape[1..].iter().product();
    let (count, len) = (rows.min(cols), rows.max(cols));
    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(count);
    for _ in 0..count {
        let mut v: Vec<f64> = (0..len).map(|_| f64::from(rng.normal())).collect();
        for _ in 0..2 {
            for q in &vectors {
                let dot: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
                for (v, q) in v.iter_mut().zip(q) {
                    *v -= dot * q;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(norm > 0.0, "degenerate random vector");
            for v in &mut v {
                *v /= norm;
            }
        }
        vectors.push(v);
    }
    let gain = f64::from(gain);
    (0..rows * cols)
        .map(|i| {
            let (r, c) = (i / cols, i % cols);
            let x = if rows <= cols {
                vectors[r][c]
            } else {
                vectors[c][r]
            };
            (x * gain) as f32
        })
        .collect()
}
