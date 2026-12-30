//! Resizing 8-bit images bit for bit as Pillow and torchvision do: [`resize_bytes`].

use crate::sizes;
use forja::{DType, Tensor};
use rayon::prelude::*;

/// The filter of [`resize_bytes`], with the names of Pillow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The mean of the pixels that fall in each one.
    Box,
    /// A triangle: two pixels when it enlarges.
    Bilinear,
    /// Sharper than [`Kernel::Bilinear`] when it shrinks.
    Hamming,
    /// A cubic: four pixels when it enlarges.
    Bicubic,
    /// A windowed sinc: six pixels when it enlarges.
    Lanczos,
}

/// The library that [`resize_bytes`] is equal to. They round in different ways.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Like {
    /// `Image.resize` of Pillow 13, which widens the filter when it shrinks. Earlier versions always begin with the
    /// width, and give other values where both sizes change and the height shrinks more than twice what the width does.
    Pillow,
    /// `resize` of torchvision on a tensor of bytes, only [`Kernel::Bilinear`] and [`Kernel::Bicubic`].
    Torch {
        /// Widens the filter when it shrinks, as Pillow does. It is the default of torchvision.
        antialias: bool,
    },
}

impl Kernel {
    /// Half its width.
    fn support(self) -> f64 {
        match self {
            Kernel::Box => 0.5,
            Kernel::Bilinear | Kernel::Hamming => 1.0,
            Kernel::Bicubic => 2.0,
            Kernel::Lanczos => 3.0,
        }
    }

    /// `a` is the parameter of the cubic.
    fn at(self, x: f64, a: f64) -> f64 {
        use std::f64::consts::PI;
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * PI).sin() / (x * PI) };
        match self {
            Kernel::Box => f64::from(x > -0.5 && x <= 0.5),
            Kernel::Bilinear => (1.0 - x.abs()).max(0.0),
            Kernel::Hamming if x == 0.0 => 1.0,
            Kernel::Hamming if x.abs() >= 1.0 => 0.0,
            Kernel::Hamming => sinc(x.abs()) * (0.54 + 0.46 * (x.abs() * PI).cos()),
            Kernel::Bicubic => match x.abs() {
                x if x < 1.0 => ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
                x if x < 2.0 => (((x - 5.0) * x + 8.0) * x - 4.0) * a,
                _ => 0.0,
            },
            Kernel::Lanczos if (-3.0..3.0).contains(&x) => sinc(x) * sinc(x / 3.0),
            Kernel::Lanczos => 0.0,
        }
    }
}

/// The pixels that each position mixes, with weights in fixed point.
struct Taps {
    /// The first pixel and the first weight of each position, and one more at the end.
    outputs: Vec<(usize, usize)>,
    weights: Vec<i64>,
    bits: u32,
}

impl Taps {
    fn new(input: usize, output: usize, kernel: Kernel, like: Like) -> Taps {
        let scale = input as f64 / output as f64;
        let (mut outputs, mut weights) = (Vec::with_capacity(output + 1), Vec::new());
        for i in 0..output {
            let centre = (i as f64 + 0.5) * scale;
            let (first, each) = match like {
                Like::Torch { antialias: false } => beside(input, centre - 0.5, kernel),
                _ => widened(input, centre, scale.max(1.0), kernel),
            };
            outputs.push((first, weights.len()));
            weights.extend(each);
        }
        outputs.push((0, weights.len()));
        let bits = match like {
            Like::Pillow => 22,
            // As many as leave the largest weight in 16 bits.
            Like::Torch { .. } => {
                let largest = weights.iter().copied().fold(0.0, f64::max);
                let fits = |bits: &u32| ((0.5 + largest * (1u64 << (bits + 1)) as f64) as u64) < 1 << 15;
                (0..22).take_while(fits).count() as u32
            }
        };
        let one = (1i64 << bits) as f64;
        let round = |w: f64| (w * one + if w < 0.0 { -0.5 } else { 0.5 }) as i64;
        Taps { outputs, weights: weights.into_iter().map(round).collect(), bits }
    }

    /// The first pixel and the weights of position `i`.
    fn of(&self, i: usize) -> (usize, &[i64]) {
        let (first, start) = self.outputs[i];
        (first, &self.weights[start..self.outputs[i + 1].1])
    }

    fn round(&self, sum: i64) -> u8 {
        ((sum + (1 << (self.bits - 1))) >> self.bits).clamp(0, 255) as u8
    }
}

/// The filter `stretch` times as wide. What falls outside does not count.
fn widened(input: usize, centre: f64, stretch: f64, kernel: Kernel) -> (usize, Vec<f64>) {
    let support = kernel.support() * stretch;
    let first = (centre - support + 0.5).max(0.0) as usize;
    let last = ((centre + support + 0.5) as usize).min(input);
    let at = |x: usize| kernel.at((x as f64 - centre + 0.5) * (1.0 / stretch), -0.5);
    let mut each: Vec<f64> = (first..last).map(at).collect();
    let sum: f64 = each.iter().sum();
    if sum != 0.0 {
        each.iter_mut().for_each(|w| *w /= sum);
    }
    (first, each)
}

/// The filter as it is, two pixels or four around `at`. Those past the edge repeat the last one.
fn beside(input: usize, at: f64, kernel: Kernel) -> (usize, Vec<f64>) {
    let (floor, half) = (at.floor() as isize, kernel.support() as isize);
    let inside = |k: isize| (floor + k).clamp(0, input as isize - 1) as usize;
    let first = inside(1 - half);
    let mut each = vec![0.0; inside(half) - first + 1];
    for k in 1 - half..=half {
        each[inside(k) - first] += kernel.at(at - (floor + k) as f64, -0.75);
    }
    (first, each)
}

/// Planes of `width` with lines of another width.
fn across(planes: &[u8], width: usize, taps: &Taps) -> Vec<u8> {
    let new = taps.outputs.len() - 1;
    let mut out = vec![0; planes.len() / width * new];
    out.par_chunks_exact_mut(new).zip(planes.par_chunks_exact(width)).for_each(|(row, line)| {
        for (i, pixel) in row.iter_mut().enumerate() {
            let (first, weights) = taps.of(i);
            let sum = weights.iter().zip(&line[first..]).map(|(w, &v)| w * i64::from(v)).sum();
            *pixel = taps.round(sum);
        }
    });
    out
}

/// Planes of `height` lines of `width` with another number of lines.
fn down(planes: &[u8], [height, width]: [usize; 2], taps: &Taps) -> Vec<u8> {
    let new = taps.outputs.len() - 1;
    let mut out = vec![0; planes.len() / height * new];
    out.par_chunks_exact_mut(width).enumerate().for_each(|(line, row)| {
        let plane = &planes[line / new * height * width..][..height * width];
        let (first, weights) = taps.of(line % new);
        let mut sums = vec![0i64; width];
        for (w, line) in weights.iter().zip(plane[first * width..].chunks_exact(width)) {
            sums.iter_mut().zip(line).for_each(|(s, &v)| *s += w * i64::from(v));
        }
        row.iter_mut().zip(sums).for_each(|(v, s)| *v = taps.round(s));
    });
    out
}

/// Resizes `[n, c, h, w]` images of `U8` to `[height, width]`, bit for bit as Pillow or torchvision, whose rounding the
/// networks that read documents or screens notice. For values that are not bytes there is
/// [`Tensor::resize_axes`](forja::Tensor::resize_axes).
///
/// Each channel is resized on its own. Pillow does the same with `L` and `RGB`, but multiplies the colours of `RGBA` by
/// their opacity first. It always computes on the CPU, and the result goes to the device of `x`.
///
/// ```
/// use forja::{DType, Device, Tensor};
/// use forja_vision::{Kernel, Like, resize_bytes};
/// let x = Tensor::from_bytes(&[0, 100, 200, 255], &[1, 1, 2, 2], DType::U8, &Device::cpu());
/// let y = resize_bytes(&x, [1, 1], Kernel::Bilinear, Like::Pillow);
/// assert_eq!(y.to_bytes(), [139]);
/// ```
///
/// Panics if `x` is not `U8`, if a size is 0, or with a filter that torchvision lacks.
#[track_caller]
pub fn resize_bytes(x: &Tensor, [height, width]: [usize; 2], kernel: Kernel, like: Like) -> Tensor {
    let [n, c, h, w] = sizes(x);
    assert_eq!(x.dtype(), DType::U8, "resize_bytes takes U8 images");
    assert!(h > 0 && w > 0 && height > 0 && width > 0, "an image of {h}x{w} to {height}x{width}");
    assert!(
        like == Like::Pillow || matches!(kernel, Kernel::Bilinear | Kernel::Bicubic),
        "torchvision has no {kernel:?} for tensors"
    );
    let taps = |from, to| Taps::new(from, to, kernel, like);
    // The order matters: each pass rounds to whole levels.
    let less = |from: usize, to: usize| from as i64 - to as i64;
    let down_first = like == Like::Pillow && less(h, height) > 0 && less(h, height) > 2 * less(w, width);
    let mut planes = x.to_bytes();
    let mut lines = h;
    if height != h && (down_first || width == w) {
        planes = down(&planes, [h, w], &taps(h, height));
        lines = height;
    }
    if width != w {
        planes = across(&planes, w, &taps(w, width));
    }
    if lines != height {
        planes = down(&planes, [h, width], &taps(h, height));
    }
    Tensor::from_bytes(&planes, &[n, c, height, width], DType::U8, x.device())
}
