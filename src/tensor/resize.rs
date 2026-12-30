//! Resampling along an axis: nearest, linear, cubic and Lanczos interpolation.
//!
//! Each output adds up a few positions of the input, whose weights are worked out on the host. Backends
//! without [`Backend::resample`](crate::backend::Backend::resample) multiply by them as a matrix. The modes are those of ONNX `Resize`, which covers PyTorch's `interpolate`:
//! `align_corners=True` is [`Coordinates::AlignCorners`], the default is
//! [`Coordinates::PytorchHalfPixel`], and its `nearest` is [`Nearest::Floor`] with
//! [`Coordinates::Asymmetric`].

use super::*;
use crate::backend::Taps;
use std::f64::consts::PI;

/// How a fractional source position picks its pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nearest {
    /// To the nearest one; halfway, down.
    RoundPreferFloor,
    /// To the nearest one; halfway, up.
    RoundPreferCeil,
    /// To the one before.
    Floor,
    /// To the one after.
    Ceil,
}

/// How [`Tensor::resize`] makes a value from its neighbours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Interpolation {
    /// Takes one of them.
    Nearest(Nearest),
    /// In proportion to how near each of the two neighbours of an axis is: bilinear on images.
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

/// Options of [`Tensor::resize`], with the names of ONNX `Resize`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resize {
    /// How a value comes from its neighbours.
    pub mode: Interpolation,
    /// Where each output samples the input.
    pub coordinates: Coordinates,
    /// Widens every filter but the nearest one when shrinking, so every input counts.
    pub antialias: bool,
    /// Gives no weight to positions outside the input; otherwise the edge repeats.
    pub exclude_outside: bool,
    /// What [`Coordinates::TfCropAndResize`] gives outside the input.
    pub extrapolation: f32,
}

impl Resize {
    /// Without antialias, and repeating the edge.
    pub fn new(mode: Interpolation, coordinates: Coordinates) -> Resize {
        Resize { mode, coordinates, antialias: false, exclude_outside: false, extrapolation: 0.0 }
    }

    /// Positions of the input and their weights for each output, and the outputs that extrapolate.
    fn taps(&self, input: usize, out: usize, scale: f64) -> (Vec<Vec<(usize, f64)>>, Vec<bool>) {
        let (n_in, n_out) = (input as f64, out as f64);
        let mut lists = vec![Vec::new(); out];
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
            lists[x] = taps.into_iter().map(|(i, c)| (i.clamp(0, input as i64 - 1) as usize, c)).collect();
        }
        (lists, outside)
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
        if self.dtype() != self.float_lane() {
            return self.as_float(|x| x.resize(axis, size, scale, r));
        }
        let d = self.axis(axis);
        let input = self.shape()[d];
        let scale = scale.map_or(size as f64 / input as f64, f64::from);
        let (lists, outside) = r.taps(input, size, scale);
        let y = self.resampled(d, vec![Taps::new(input, &lists)], 1.0).unwrap_or_else(|| self.gathered(d, &lists));
        y.extrapolated(d, &outside, r)
    }

    /// [`Tensor::resize`] of several axes, each to a size and with a scale, or `None`. Two neighbours
    /// go in a single pass where the device can, as in PyTorch's `interpolate`.
    pub fn resize_axes(&self, axes: &[(isize, usize, Option<f32>)], r: &Resize) -> Tensor {
        if self.dtype() != self.float_lane() {
            return self.as_float(|x| x.resize_axes(axes, r));
        }
        let (mut y, mut rest) = (self.clone(), axes);
        while let [.., (a, h, sh), (b, w, sw)] = *rest {
            let (d, e) = (y.axis(a), y.axis(b));
            let sizes = [(d, h, sh), (e, w, sw)].map(|(d, size, scale)| {
                let input = y.shape()[d];
                let scale = scale.map_or(size as f64 / input as f64, f64::from);
                (input, r.taps(input, size, scale))
            });
            // Only the two last axes: what follows them would be a third one.
            let both = (e == d + 1 && e == y.rank() - 1)
                .then(|| y.resampled(d, sizes.iter().map(|(n, t)| Taps::new(*n, &t.0)).collect(), 1.0));
            let Some(joint) = both.flatten() else {
                y = y.resize(b, w, sw, r);
                rest = &rest[..rest.len() - 1];
                continue;
            };
            let [(_, (_, down)), (_, (_, across))] = &sizes;
            y = joint.extrapolated(d, down, r).extrapolated(e, across, r);
            rest = &rest[..rest.len() - 2];
        }
        match *rest {
            [(d, size, scale)] => y.resize(d, size, scale, r),
            _ => y,
        }
    }

    /// For each output along `d`, the sum of its `(position, weight)`, where the backend does not resample. Unlike the
    /// product with a matrix of weights, it does not read the other positions, whose NaN and infinities a zero spreads.
    pub(super) fn gathered(&self, d: usize, lists: &[Vec<(usize, f64)>]) -> Tensor {
        let used: Vec<Vec<_>> = lists.iter().map(|l| l.iter().filter(|t| t.1 != 0.0).copied().collect()).collect();
        let taps = used.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let (mut at, mut weights) = (Vec::new(), Vec::new());
        for list in &used {
            let (&(last, w), others) = list.split_last().unwrap_or((&(0, 0.0), &[]));
            at.extend(others.iter().map(|t| t.0 as i32));
            weights.extend(others.iter().map(|t| t.1));
            // The last one fills the row, by parts: with a weight of 0 an infinity would give NaN.
            let times = taps - others.len();
            at.resize(at.len() + times, last as i32);
            weights.resize(weights.len() + times, w / times as f64);
        }
        let at = Tensor::from_i32(at, &[lists.len(), taps], self.device());
        let mut shape = vec![1; self.rank() - d - 1];
        shape.splice(0..0, [lists.len(), taps]);
        let weights = self.constants(&weights, &shape);
        let mut out = self.shape().to_vec();
        out[d] = lists.len();
        (&self.take_axis(d as isize, &at) * &weights).sum_axis(d as isize + 1).reshape(&out)
    }

    /// With the value of the positions of axis `d` that are outside of the input.
    fn extrapolated(self, d: usize, outside: &[bool], r: &Resize) -> Tensor {
        if !outside.contains(&true) {
            return self;
        }
        let mut shape = vec![1; self.rank()];
        shape[d] = outside.len();
        let mask = Tensor::from_i32(outside.iter().map(|&o| o as i32).collect(), &shape, self.device());
        self.masked_fill(&mask, r.extrapolation)
    }
}
