//! Resampling along an axis: nearest, linear, cubic and Lanczos interpolation.
//!
//! Each axis is a product with a `[out, in]` matrix built on the host, so it runs on every device
//! and has gradients. The modes are those of ONNX `Resize`, which covers PyTorch's `interpolate`:
//! `align_corners=True` is [`Coordinates::AlignCorners`], the default is
//! [`Coordinates::PytorchHalfPixel`], and its `nearest` is [`Nearest::Floor`] with
//! [`Coordinates::Asymmetric`].

use super::*;
use std::f64::consts::PI;

/// How a fractional source position picks its pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nearest {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Interpolation {
    Nearest(Nearest),
    Linear,
    /// Keys' cubic convolution with parameter `a`: -0.75 in ONNX and PyTorch, -0.5 in PIL.
    Cubic(f32),
    /// A sinc windowed by another one three pixels wide on each side: PIL's `LANCZOS` and, with
    /// antialias, PyTorch's `lanczos`. Both leave out the positions outside the input.
    Lanczos,
}

/// Where output position `x` samples the input, for `in` input and `out` output positions with
/// scale `s`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coordinates {
    /// `(x + 0.5) / s - 0.5`.
    HalfPixel,
    /// As `HalfPixel`, centred when `out` was rounded from `in * s`.
    HalfPixelSymmetric,
    /// As `HalfPixel`, but 0 when `out` is 1.
    PytorchHalfPixel,
    /// `x * (in - 1) / (out - 1)`.
    AlignCorners,
    /// `x / s`.
    Asymmetric,
    /// Samples `[start, end]` of the input, as fractions of `in - 1`. Positions outside the input
    /// take [`Resize::extrapolation`].
    TfCropAndResize(f32, f32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resize {
    pub mode: Interpolation,
    pub coordinates: Coordinates,
    /// Widens every filter but the nearest one when shrinking, so every input counts.
    pub antialias: bool,
    /// Gives no weight to positions outside the input; otherwise the edge repeats.
    pub exclude_outside: bool,
    pub extrapolation: f32,
}

impl Resize {
    pub fn new(mode: Interpolation, coordinates: Coordinates) -> Resize {
        Resize { mode, coordinates, antialias: false, exclude_outside: false, extrapolation: 0.0 }
    }

    /// Weights of the `[out, in]` matrix and the output positions that extrapolate.
    fn matrix(&self, input: usize, out: usize, scale: f64) -> (Vec<f32>, Vec<bool>) {
        let (n_in, n_out) = (input as f64, out as f64);
        let mut m = vec![0.0f64; out * input];
        let mut outside = vec![false; out];
        for x in 0..out {
            let xf = x as f64;
            let src = match self.coordinates {
                Coordinates::HalfPixel => (xf + 0.5) / scale - 0.5,
                Coordinates::HalfPixelSymmetric => {
                    let adjustment = n_out / (scale * n_in);
                    let offset = n_in / 2.0 * (1.0 - adjustment);
                    offset + (xf + 0.5) / scale - 0.5
                }
                Coordinates::PytorchHalfPixel if out == 1 => 0.0,
                Coordinates::PytorchHalfPixel => (xf + 0.5) / scale - 0.5,
                Coordinates::AlignCorners if out == 1 => 0.0,
                Coordinates::AlignCorners => xf * (n_in - 1.0) / (n_out - 1.0),
                Coordinates::Asymmetric => xf / scale,
                Coordinates::TfCropAndResize(a, b) => {
                    let (a, b) = (a as f64, b as f64);
                    let s = if out == 1 {
                        (b - a) * (n_in - 1.0) / 2.0
                    } else {
                        xf * (b - a) * (n_in - 1.0) / (n_out - 1.0)
                    };
                    let s = s + a * (n_in - 1.0);
                    if s < 0.0 || s > n_in - 1.0 {
                        outside[x] = true;
                        continue;
                    }
                    s
                }
            };
            // Neighbours `base - m + 1 ..= base + m`, with the fraction past `base` in (0, 1].
            let (base, ratio) = if src.fract() == 0.0 { (src - 1.0, 1.0) } else { (src.floor(), src - src.floor()) };
            let shrink = (scale.min(1.0), self.antialias && scale < 1.0);
            let coeffs = self.coefficients(ratio, shrink);
            let half = coeffs.len() as i64 / 2;
            let mut taps: Vec<(i64, f64)> = coeffs
                .iter()
                .enumerate()
                .map(|(j, &c)| (base as i64 - half + 1 + j as i64, c))
                .collect();
            if self.exclude_outside {
                taps.iter_mut().filter(|(i, _)| *i < 0 || *i >= input as i64).for_each(|t| t.1 = 0.0);
                let sum: f64 = taps.iter().map(|t| t.1).sum();
                taps.iter_mut().for_each(|t| t.1 /= sum);
            }
            for (i, c) in taps {
                m[x * input + i.clamp(0, input as i64 - 1) as usize] += c;
            }
        }
        (m.into_iter().map(|v| v as f32).collect(), outside)
    }

    fn coefficients(&self, r: f64, (scale, antialias): (f64, bool)) -> Vec<f64> {
        match self.mode {
            Interpolation::Nearest(mode) => {
                let up = match mode {
                    _ if r == 1.0 => true,
                    Nearest::RoundPreferFloor => r > 0.5,
                    Nearest::RoundPreferCeil => r >= 0.5,
                    Nearest::Floor => false,
                    Nearest::Ceil => true,
                };
                vec![(!up) as u8 as f64, up as u8 as f64]
            }
            Interpolation::Linear if antialias => {
                let start = (-1.0 / scale).floor() as i64 + 1;
                let c: Vec<f64> = (start..2 - start)
                    .map(|i| (1.0 - ((i as f64 - r) * scale).abs()).clamp(0.0, 1.0))
                    .collect();
                let sum: f64 = c.iter().sum();
                c.iter().map(|v| v / sum).collect()
            }
            Interpolation::Linear => vec![1.0 - r, r],
            Interpolation::Cubic(a) => {
                let a = a as f64;
                let k = |x: f64| {
                    let x = x.abs();
                    if x <= 1.0 {
                        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                    } else if x < 2.0 {
                        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
                    } else {
                        0.0
                    }
                };
                if antialias {
                    let start = (-2.0 / scale).floor() as i64 + 1;
                    let c: Vec<f64> = (start..2 - start).map(|i| k(scale * (i as f64 - r))).collect();
                    let sum: f64 = c.iter().sum();
                    c.iter().map(|v| v / sum).collect()
                } else {
                    vec![k(r + 1.0), k(r), k(1.0 - r), k(2.0 - r)]
                }
            }
            Interpolation::Lanczos => {
                let sinc = |x: f64| if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
                let k = |x: f64| if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 };
                let scale = if antialias { scale } else { 1.0 };
                let start = (-3.0 / scale).floor() as i64 + 1;
                let c: Vec<f64> = (start..2 - start).map(|i| k(scale * (i as f64 - r))).collect();
                // Unlike the others, the weights do not add up to 1 by themselves.
                let sum: f64 = c.iter().sum();
                c.iter().map(|v| v / sum).collect()
            }
        }
    }
}

impl Tensor {
    /// Resamples `axis` to `size` positions. `scale` is the one the coordinates use, by default
    /// `size / len`; ONNX passes its own when it gives scales instead of sizes.
    pub fn resize(&self, axis: isize, size: usize, scale: Option<f32>, r: &Resize) -> Tensor {
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.resize(axis, size, scale, r));
        }
        let d = self.axis(axis);
        let input = self.shape()[d];
        let scale = scale.map_or(size as f64 / input as f64, f64::from);
        let (m, outside) = r.matrix(input, size, scale);
        let last = self.rank() - 1;
        let x = if d == last { self.clone() } else { self.transpose(d as isize, -1) };
        let m = Tensor::from_vec(m, &[size, input], self.device());
        let mut y = x.matmul_t(&m);
        if outside.contains(&true) {
            let mask = Tensor::from_i32(outside.iter().map(|&o| o as i32).collect(), &[size], self.device());
            y = y.masked_fill(&mask, r.extrapolation);
        }
        if d == last { y } else { y.transpose(d as isize, -1) }
    }
}
