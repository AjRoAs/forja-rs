//! What each way of a convolution in TF32 takes on a large NVIDIA card, to choose among them. A bound for each size of
//! the kernel does not do: the same 5x5 wins on the tensor cores with 64 channels and loses with 320.
//!
//! The numbers are microseconds on an RTX 5060 Ti, fitted to 2700 shapes: strides 1 to 16, kernels of 1 to 31, one to
//! three axes, from 1 to 512 channels and from 1 to 32 images. Nine of every ten estimates of the tensor cores are
//! within 17 % of the measured time, and of the others within 40 %.

use super::conv::BUSY_GROUPS;
use super::units::{TENSOR, inner_part};
use super::units_conv::Geometry;
use super::*;
use crate::backend::winograd::Winograd;

/// Tiles that the tensor cores of that card multiply at once.
const TILES: f64 = 144.0;
/// Elements that the cache holds while a kernel goes over them again.
const CACHED: usize = 4 << 20;
/// How much sooner the other way has to end than the exact one: what the estimates miss.
const SOONER: f64 = 0.9;
/// The same for windows that do not overlap: little to multiply for each element that is copied.
const SOONER_APART: f64 = 0.8;
/// How much longer the tensor cores may take where Winograd rounds too much: see [`Costs::limit`].
const UNEVEN: f64 = 1.3;
/// The same as [`SOONER`] for windows with a stride over an image that does not fit in the cache, without Winograd. The
/// exact way takes longer there than estimated: in 156 measured, the tensor cores never lost by more than 4 %.
const STRIDED: f64 = 1.15;
/// Microseconds that a way of more launches has to win.
const LEAST: f64 = 10.0;
/// The same as [`SOONER`] against cuDNN, whose algorithms nobody can foresee.
const SOONER_THAN_LIBRARY: f64 = 0.5;

/// Microseconds for each one of some things.
fn sum(parts: &[(usize, f64)]) -> f64 {
    parts.iter().map(|&(count, each)| count as f64 * each).sum()
}

/// Those past what stays in the cache.
fn far(elements: usize) -> usize {
    elements.saturating_sub(CACHED)
}

/// Whether no element of the image is in two windows.
fn apart(c: &Convolution) -> bool {
    c.kernel.iter().product::<usize>() <= c.stride.iter().product()
}

/// The estimates for a card.
pub(super) struct Costs {
    /// Tiles that its tensor cores multiply at once.
    at_once: usize,
}

impl Native {
    pub(super) fn costs(&self) -> Costs {
        Costs {
            at_once: self.at_once(),
        }
    }
}

impl Costs {
    /// Products that go on at once, against those of the card of the numbers.
    fn slower(&self) -> f64 {
        TILES / self.at_once as f64
    }

    /// In exact `F32`, by the method of Winograd or not: `conv.rs`.
    fn exact_cost(&self, c: &Convolution) -> f64 {
        match conv::transforms(c, false) {
            Some(w) => self.transforms_cost(&w),
            None => self.direct_cost(c),
        }
    }

    fn transforms_cost(&self, w: &Winograd) -> f64 {
        let tiles = w.n * w.tiles(false).iter().product::<usize>() * w.depth[2];
        let (points, from, taps) = (w.points(), w.c * w.phases(), w.depth[3]);
        let kernels = points * from * w.out * taps;
        let groups =
            points * tiles.next_multiple_of(64).div_ceil(128) * w.out.div_ceil(64) * from * taps;
        let image = w.n * w.c * w.depth[0] * w.axes[0].size * w.axes[1].size;
        let result = w.n * w.out * w.depth[2] * w.axes[0].outs * w.axes[1].outs;
        let products = (kernels * tiles) as f64 * 8.2e-8 * self.slower();
        let moved = [
            (points * tiles * from, 3.7e-6),
            (points * tiles * w.out, 7.5e-6),
            (kernels, 5.3e-6),
        ];
        16.1 + products
            + sum(&moved)
            + sum(&[
                (groups, 7.6e-4),
                (far(image), 9.2e-6),
                (far(result), 7.3e-6),
            ])
    }

    fn direct_cost(&self, c: &Convolution) -> f64 {
        let [image, _, result] = c.lens();
        let (k, tiles) = (
            c.taps(),
            c.n * c.out.div_ceil(128) * c.plane().div_ceil(128),
        );
        let parts = (BUSY_GROUPS / tiles.max(1)).clamp(1, k.div_ceil(MIN_PART));
        let turns = (tiles * parts).div_ceil(self.at_once.div_ceil(2));
        // Three axes read the image from places further apart.
        let each = if c.kernel[0] > 1 { 3.3e-7 } else { 1.08e-7 };
        let products = c.products() as f64 * each * self.slower();
        let all = 17.5
            + products
            + sum(&[
                (turns * k.div_ceil(parts), 0.0592),
                (result * parts, 1.22e-5),
                (far(image), 1e-6),
            ]);
        // Measured, not explained: it took longer than others with as many products.
        let half = c.kernel == [1, 3, 3] && c.stride == [1, 2, 2];
        all * if !half {
            1.0
        } else if c.out <= 128 {
            1.25
        } else {
            1.1
        }
    }

    /// On the tensor cores, from an image with its channels together: `units_conv.rs`.
    fn units_cost(&self, c: &Convolution, g: &Geometry) -> f64 {
        let k = g.inner();
        let tiles = TENSOR.count(c.n, c.out, c.plane());
        let part = inner_part(self.at_once, tiles, k);
        let tiles = tiles * k.div_ceil(part);
        let image = c.n * g.volume() * g.stored;
        let read = image * (1 + g.apart[2]);
        let [.., result] = c.lens();
        let turns = [
            (tiles.div_ceil(self.at_once) * part, 0.048),
            (if part < k { tiles } else { 0 }, 0.03),
        ];
        let moved = [(read, 2.75e-6), (c.out * k, 8.6e-6), (result, 3.3e-6)];
        // The kernels are there twice, as they come and in the order of the product.
        let all = 16.7
            + sum(&turns)
            + sum(&moved)
            + sum(&[
                (far(image), 2.6e-5),
                (far(2 * c.out * k), 1.5e-5),
                (far(result), 6.5e-6),
            ]);
        // Measured too: windows that do not overlap, with few filters for each copied value.
        all * if apart(c) && c.out <= 128 { 1.35 } else { 1.0 }
    }

    /// The same for kernels of one element, from the image as it is.
    fn whole_cost(&self, c: &Convolution) -> f64 {
        let tiles = TENSOR.count(c.n, c.out, c.plane());
        let part = inner_part(self.at_once, tiles, c.c);
        let all = tiles * c.c.div_ceil(part);
        let [image, _, result] = c.lens();
        let turns = [
            (all.div_ceil(self.at_once) * part, 0.041),
            (if part < c.c { all } else { 0 }, 0.036),
        ];
        let moved = [
            (image, 8.4e-7),
            (result, 4e-6),
            (far(image), 4.1e-6),
            (far(result), 6.1e-6),
        ];
        14.7 + sum(&turns) + sum(&moved)
    }

    /// Through cuBLAS, from windows copied some at a time: `Native::conv_windows`.
    fn windows_cost(&self, c: &Convolution) -> f64 {
        let (k, plane) = (c.taps(), c.plane());
        let launches = c.n * plane.div_ceil(half::columns(4, k));
        let products = c.products() as f64 * 9.3e-8 * self.slower();
        6.0 + products
            + sum(&[
                (launches, 7.3),
                (c.n * plane * k, 1.12e-5),
                (c.out * k, 8.4e-6),
            ])
    }

    /// Through cuDNN.
    fn dnn_cost(&self, c: &Convolution) -> f64 {
        let ([image, kernels, result], k) = (c.lens(), c.taps());
        let turns = TENSOR.count(c.n, c.out, c.plane()).div_ceil(self.at_once) * k;
        let each = if c.kernel[0] > 1 { 1.5e-7 } else { 8.2e-8 };
        let products = c.products() as f64 * each * self.slower();
        let moved = [
            (image, 6.8e-6),
            (result, 1e-5),
            (far(image), 1e-5),
            (far(kernels), 9.2e-6),
        ];
        14.8 + products + 0.0117 * turns as f64 + sum(&moved)
    }

    /// Microseconds that a convolution may take in TF32 to be worth it.
    fn limit(&self, c: &Convolution) -> f64 {
        let exact = self.exact_cost(c);
        // Not for speed: `tests/half.rs` allows an error of 1e-4 with TF32 on, and Winograd made one of 1.07e-4 with
        // strides of 2 and 1. The tensor cores took 35 us there instead of 30.
        let transforms = conv::transforms(c, false).is_some();
        if transforms && c.stride[1] != c.stride[2] {
            return UNEVEN * exact;
        }
        if !transforms && !apart(c) && c.stride != [1; 3] && c.lens()[0] > CACHED {
            return STRIDED * exact;
        }
        exact * if apart(c) { SOONER_APART } else { SOONER } - LEAST
    }

    /// Whether the tensor cores end sooner than the exact convolution.
    pub(super) fn units_win(&self, c: &Convolution, g: &Geometry) -> bool {
        c.plane() >= TENSOR.cols && self.units_cost(c, g) < self.limit(c)
    }

    /// Whether they do with a kernel of one element. Rows that do not fill whole words would have to be copied, and with
    /// few channels there is little to multiply: with 16 no size was faster.
    pub(super) fn whole_wins(&self, c: &Convolution) -> bool {
        let fits = c.c >= 32 && c.plane().is_multiple_of(4) && c.plane() >= TENSOR.cols;
        fits && self.whole_cost(c) < self.limit(c)
    }

    /// Whether copied windows do.
    pub(super) fn windows_win(&self, c: &Convolution) -> bool {
        self.windows_cost(c) < self.limit(c)
    }

    /// Whether the kernels of forja surely end before cuDNN: up to twice as soon where it copies more or leaves cores
    /// idle. For kernels of one element its times could not be foreseen.
    pub(super) fn beats_dnn(&self, c: &Convolution, g: Option<&Geometry>) -> bool {
        let units = g
            .filter(|g| self.units_win(c, g))
            .map(|g| self.units_cost(c, g));
        c.kernel != [1; 3]
            && units.unwrap_or_else(|| self.exact_cost(c)) < SOONER_THAN_LIBRARY * self.dnn_cost(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Images, channels, filters, side of the image and of the kernel, and stride, each with what measured faster on an
    /// RTX 5060 Ti, by more than a tenth.
    #[test]
    fn the_faster_way_is_taken() {
        let card = Costs { at_once: 144 };
        for ([n, c, out, side, k, stride], units) in [
            ([2, 320, 320, 64, 3, 2], true),
            ([8, 256, 256, 64, 3, 2], true),
            ([32, 64, 64, 64, 3, 2], true),
            ([1, 512, 512, 32, 3, 2], true),
            ([8, 128, 128, 128, 3, 2], true),
            ([2, 256, 256, 128, 1, 2], true),
            // Images that do not fit in the cache.
            ([32, 64, 64, 128, 3, 2], true),
            ([32, 32, 32, 128, 5, 2], true),
            ([8, 64, 64, 128, 5, 1], true),
            ([8, 64, 64, 64, 7, 1], true),
            // Winograd in `F32`.
            ([2, 320, 320, 64, 3, 1], false),
            ([8, 320, 320, 32, 5, 1], false),
            ([8, 64, 64, 128, 5, 2], false),
            // Kernels that do not fit in the cache.
            ([2, 320, 320, 16, 7, 2], false),
            // A copy of the image for little to multiply.
            ([32, 128, 128, 128, 1, 2], false),
            // One window for each image.
            ([16, 192, 192, 31, 16, 16], false),
        ] {
            let pad = if k == stride { 0 } else { k / 2 };
            let c = Convolution {
                n,
                c,
                out,
                groups: 1,
                size: [1, side, side],
                kernel: [1, k, k],
                stride: [1, stride, stride],
                dilation: [1; 3],
                padding: [(0, 0), (pad, pad), (pad, pad)],
            };
            let g = Geometry::new(&c, 4, true).unwrap();
            assert_eq!(card.units_win(&c, &g), units, "{c:?}");
        }
    }
}
