//! The geometry of convolutions over at most two spatial axes, which GPUs compute without copying
//! their windows.

use super::{Conv, Fold};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Planar {
    pub n: usize,
    pub c: usize,
    pub out: usize,
    pub groups: usize,
    pub size: [usize; 2],
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// On all four sides.
    pub padding: usize,
}

/// Pixels of an axis at the same position modulo the stride: in the gradient of the image they use
/// the same taps of the kernel, on consecutive outputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Class {
    pub pixels: usize,
    pub taps: usize,
    /// The first tap, in the kernel turned around. The next ones are a stride apart.
    pub tap: usize,
    /// The output that the first pixel meets with it, counted from the start of the margin.
    pub output: usize,
}

impl From<Conv> for Planar {
    fn from(c: Conv) -> Planar {
        Planar {
            n: c.n,
            c: c.c,
            out: c.out,
            groups: 1,
            size: [c.h, c.w],
            kernel: [c.kh, c.kw],
            stride: [c.stride; 2],
            dilation: [1; 2],
            padding: c.padding,
        }
    }
}

impl Planar {
    /// `None` with three spatial axes.
    pub fn from_fold(f: Fold, out: usize, groups: usize) -> Option<Planar> {
        let last = |v: [usize; 3]| [v[1], v[2]];
        (f.size[0] == 1).then(|| Planar {
            n: f.n,
            c: f.c,
            out,
            groups,
            size: last(f.size),
            kernel: last(f.kernel),
            stride: last(f.stride),
            dilation: last(f.dilation),
            padding: 0,
        })
    }
    pub fn padded_size(&self) -> [usize; 2] {
        self.size.map(|s| s + 2 * self.padding)
    }
    /// Elements of a padded channel.
    pub fn plane(&self) -> usize {
        self.padded_size().iter().product()
    }
    pub fn windows(&self) -> [usize; 2] {
        let size = self.padded_size();
        std::array::from_fn(|i| (size[i] - self.dilation[i] * (self.kernel[i] - 1) - 1) / self.stride[i] + 1)
    }
    /// Weights of a filter.
    pub fn taps(&self) -> usize {
        self.c / self.groups * self.kernel[0] * self.kernel[1]
    }
    /// Whether the gradient of the image is worth a product for each [`Class`]. With a large stride
    /// there are many classes and windows overlap little, so that copying them is cheap.
    pub fn has_classes(&self) -> bool {
        (0..2).all(|i| self.stride[i] == 1 || (self.stride[i] == 2 && self.dilation[i] == 1))
    }
    /// Zeros that the gradient of the output needs around it for every tap to land inside.
    pub fn margin(&self) -> [usize; 2] {
        let windows = self.windows();
        std::array::from_fn(|i| {
            let need = |r: usize| {
                let (pixels, taps) = self.reach(i, r)?;
                let at = (r + self.padding) / self.stride[i];
                let before = (self.dilation[i] * (taps - 1)).saturating_sub(at);
                Some(before.max((at + pixels).saturating_sub(windows[i])))
            };
            (0..self.stride[i]).filter_map(need).max().unwrap_or(0)
        })
    }
    /// Pixels `r`, `r + stride`... of axis `i` and taps that reach them, if there are any.
    fn reach(&self, i: usize, r: usize) -> Option<(usize, usize)> {
        let (s, k) = (self.stride[i], self.kernel[i]);
        let taps = k.saturating_sub((r + self.padding) % s).div_ceil(s);
        let pixels = self.size[i].saturating_sub(r).div_ceil(s);
        (pixels * taps > 0).then_some((pixels, taps))
    }
    /// The pixels `r`, `r + stride`... of axis `i`, if there are any and a tap reaches them.
    pub fn class(&self, i: usize, r: usize) -> Option<Class> {
        let (s, k) = (self.stride[i], self.kernel[i]);
        let first = (r + self.padding) % s;
        self.reach(i, r).map(|(pixels, taps)| {
            let span = taps - 1;
            Class {
                pixels,
                taps,
                tap: k - 1 - first - s * span,
                output: (r + self.padding) / s + self.margin()[i] - self.dilation[i] * span,
            }
        })
    }
    /// The classes of axis `i`, as the first pixel and how many follow it that only differ in their
    /// first tap, each one before that of the last. None follow with `apart`.
    #[cfg(feature = "native")]
    pub fn runs(&self, i: usize, apart: bool) -> Vec<(usize, usize, Class)> {
        let mut runs: Vec<(usize, usize, Class)> = vec![];
        for r in 0..self.stride[i] {
            let Some(c) = self.class(i, r) else { continue };
            let next = |&&mut (first, count, d): &&mut (usize, usize, Class)| {
                let same = (d.pixels, d.taps, d.output) == (c.pixels, c.taps, c.output);
                !apart && same && first + count == r && d.tap == c.tap + count
            };
            match runs.last_mut().filter(next) {
                Some(run) => run.1 += 1,
                None => runs.push((r, 1, c)),
            }
        }
        runs
    }
    /// The convolution, or the gradient of its image if `back`, for kernels of 3x3 without strides,
    /// dilation or groups.
    pub fn winograd(&self, back: bool) -> Option<Winograd> {
        let plain = self.kernel == [3; 2] && self.stride == [1; 2] && self.dilation == [1; 2] && self.groups == 1;
        plain.then(|| {
            let [mut from, mut to] = [(self.c, self.size), (self.out, self.windows())];
            let mut padding = self.padding;
            if back {
                // The padding that undoes the first one is negative above 2.
                (from, to, padding) = (to, from, 2usize.wrapping_sub(padding));
            }
            Winograd { n: self.n, from: from.0, to: to.0, size: from.1, into: to.1, padding }
        })
    }
}

/// A 3x3 convolution of stride 1, from `[n, from, size]` to `[n, to, into]`, by the method of
/// Winograd: 4x4 outputs with 36 products instead of 144, after transforming image and kernels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Winograd {
    pub n: usize,
    pub from: usize,
    pub to: usize,
    pub size: [usize; 2],
    pub into: [usize; 2],
    /// Wraps around below 0.
    pub padding: usize,
}

impl Winograd {
    /// Tiles of 4x4 outputs down and across.
    pub fn tiles(&self) -> [usize; 2] {
        self.into.map(|v| v.div_ceil(4))
    }
}
