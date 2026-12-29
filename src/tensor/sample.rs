//! Sampling at fractional positions: `grid_sample`, `affine_grid`, deformable convolution and
//! RoiAlign.
//!
//! The neighbours of every sample and their interpolation weights are computed on the device from
//! the positions, so nothing is read and gradients reach both the input and the positions. All
//! neighbours of all samples are gathered at once and weighted in one product. RoiAlign is the
//! exception: how many samples it takes depends on the size of the boxes, so it reads them.

use super::conv::per_axis;
use super::*;

/// How [`Tensor::grid_sample`] interpolates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridMode {
    /// The nearest element; halves round to even, as in PyTorch.
    Nearest,
    /// From the two neighbours of each axis: bilinear on images.
    Linear,
    /// Keys' cubic convolution with `a = -0.75`, over 4 elements per axis.
    Cubic,
}

/// What [`Tensor::grid_sample`] reads outside the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPadding {
    /// Zeros.
    Zeros,
    /// The nearest edge element.
    Border,
    /// The input mirrored at its edges.
    Reflection,
}

/// Options of [`Tensor::roi_align`], as torchvision's `roi_align` and ONNX `RoiAlign`. The weights
/// of the samples are computed in `f32` for every type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoiAlign {
    /// `(height, width)` of every output.
    pub output: (usize, usize),
    /// Multiplies the box coordinates, which are in the units of the original image.
    pub spatial_scale: f32,
    /// Samples per bin and axis; 0 takes `ceil(box size / output size)`.
    pub sampling_ratio: usize,
    /// Shifts boxes by half a pixel (ONNX `half_pixel`). Without it, boxes are at least 1 pixel.
    pub aligned: bool,
    /// ONNX `mode="max"`: the largest of the weighted neighbours of every sample, instead of the
    /// average of the samples.
    pub max: bool,
}

impl RoiAlign {
    /// Bins of this size with torchvision's defaults, but `aligned`.
    pub fn new(output: (usize, usize)) -> RoiAlign {
        RoiAlign {
            output,
            spatial_scale: 1.0,
            sampling_ratio: 0,
            aligned: true,
            max: false,
        }
    }
}

/// The neighbours of the samples along one axis, each `[taps, points]`.
struct Taps {
    /// The element of the axis to read, `I32` and always one that exists.
    idx: Tensor,
    /// Whether it counts, or else it reads 0.
    inside: Tensor,
    /// `None` is 1.
    weight: Option<Tensor>,
}

/// Cubic convolution weights of the taps at -1, 0, 1 and 2 for a fraction `t`, as PyTorch's
/// `get_cubic_upsampling_coefficients`.
fn cubic_weights(t: &Tensor) -> [Tensor; 4] {
    const A: f32 = -0.75;
    // |x| <= 1: (A + 2)|x|^3 - (A + 3)|x|^2 + 1; 1 < |x| < 2: A|x|^3 - 5A|x|^2 + 8A|x| - 4A.
    let near = |x: &Tensor| &(&(&(x * (A + 2.0)) - (A + 3.0)) * &x.square()) + 1.0;
    let far = |x: &Tensor| &(&(&(&(x * A) - 5.0 * A) * x) + 8.0 * A) * x - 4.0 * A;
    let one_minus = &(t * -1.0) + 1.0;
    [
        far(&(t + 1.0)),
        near(t),
        near(&one_minus),
        far(&(&one_minus + 1.0)),
    ]
}

/// Taps along one axis of `size` elements for positions `pos` (`[points]`, in elements).
/// `fix` maps the numbers of the elements to those it reads instead.
fn taps(pos: &Tensor, size: usize, mode: GridMode, fix: impl Fn(&Tensor) -> Tensor) -> Taps {
    let points = pos.len();
    let from = pos.detach();
    let finite = from.is_finite();
    let base = match mode {
        GridMode::Nearest => from.round(),
        _ => from.floor(),
    }
    .keep(&finite);
    let (first, count) = match mode {
        GridMode::Nearest => (0, 1),
        GridMode::Linear => (0, 2),
        GridMode::Cubic => (-1, 4),
    };
    let offsets = Tensor::arange(first, first + count as i32, 1, pos.device());
    let offsets = offsets.to_dtype(DType::F32).reshape(&[count, 1]);
    let at = fix(&(&base.reshape(&[1, points]) + &offsets));
    let last = size as f32 - 1.0;
    let row = |t: &Tensor| t.reshape(&[1, points]);
    let weight = || {
        let t = pos - &base;
        let each = match mode {
            GridMode::Nearest => return None,
            GridMode::Linear => vec![row(&(&(&t * -1.0) + 1.0)), row(&t)],
            GridMode::Cubic => cubic_weights(&t).iter().map(row).collect(),
        };
        Some(Tensor::cat(&each.iter().collect::<Vec<_>>(), 0))
    };
    Taps {
        inside: &(&at.ge(0.0) & &at.le(last)) & &row(&finite),
        idx: at.clamp(0.0, last).to_dtype(DType::I32),
        weight: weight(),
    }
}

/// `x` `[n, c, l]` read at the taps of every axis (positions `[n, p]` flattened, axes of `size`,
/// the last one fastest), summed with their weights: `[n, c, p]`.
fn gather_taps(x: &Tensor, axes: &[Taps], size: &[usize]) -> Tensor {
    let (n, c, l) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let points = axes[0].idx.shape()[1];
    let p = points / n.max(1);
    let (rows, weights) = rows_of_taps(x, axes, size);
    let combos = rows.len() / points.max(1);
    let rows_of_x = x.permute(&[0, 2, 1]).reshape(&[n * l, c]);
    let picked = rows_of_x.pick(&rows.into()).reshape(&[combos, points, c]);
    (&picked * &weights.reshape(&[combos, points, 1]))
        .sum_axis(0)
        .reshape(&[n, p, c])
        .permute(&[0, 2, 1])
}

/// The gradient of the image in [`gather_taps`], from that of the result.
fn spread_taps(g: &Tensor, x: &Tensor, axes: &[Taps], size: &[usize]) -> Tensor {
    let (n, c, l) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let points = axes[0].idx.shape()[1];
    let (rows, weights) = rows_of_taps(x, axes, size);
    let combos = rows.len() / points.max(1);
    let g = g.permute(&[0, 2, 1]).reshape(&[1, points, c]);
    let each = (&g * &weights.reshape(&[combos, points, 1])).reshape(&[combos * points, c]);
    each.sum_rows(&rows.into(), n * l).reshape(&[n, l, c]).permute(&[0, 2, 1])
}

/// The row of `x`, as `[n * l, c]`, that every combination of taps reads for each point, and its weight.
fn rows_of_taps(x: &Tensor, axes: &[Taps], size: &[usize]) -> (Tensor, Tensor) {
    let (n, l) = (x.shape()[0], x.shape()[2]);
    let points = axes[0].idx.shape()[1];
    let p = points / n.max(1);
    let st = strides(size);
    // Every combination of a tap per axis: an axis for each, and one for the points.
    let spread = |d: usize, t: &Tensor| {
        let mut shape = vec![1; axes.len() + 1];
        shape[d] = t.shape()[0];
        shape[axes.len()] = points;
        t.reshape(&shape)
    };
    let image: Vec<i32> = (0..points).map(|i| i32::try_from(i / p * l).unwrap()).collect();
    let mut rows = Tensor::from_i32(image, &[points], x.device());
    let mut weights = Tensor::ones(&[], x.device());
    for (d, a) in axes.iter().enumerate() {
        rows = &rows + &spread(d, &(&a.idx * &a.idx.int(st[d])));
        let w = match &a.weight {
            Some(w) => w.keep(&a.inside),
            None => a.inside.to_dtype(x.dtype()),
        };
        weights = &weights * &spread(d, &w);
    }
    (rows, weights)
}


/// [`gather_taps`] for two axes read bilinearly at rows `ys` and columns `xs`, in one pass where the
/// backend can and nothing tracks gradients.
/// Times `weights`, one for each point, if there are.
fn bilinear(x: &Tensor, [ys, xs]: [&Tensor; 2], [h, w]: [usize; 2], weights: Option<&Tensor>) -> Option<Tensor> {
    let all: Vec<&Tensor> = [x, ys, xs].into_iter().chain(weights).collect();
    let (n, c) = (x.shape()[0], x.shape()[1]);
    if x.is_empty() || ys.is_empty() || all.iter().any(|t| t.dtype() != DType::F32 || t.0.requires_grad) {
        return None;
    }
    let p = ys.len() / n;
    let params = [h as u32, w as u32, c as u32, p as u32];
    u32::try_from(x.len().max(n * c * p)).ok()?;
    let device = &x.device().0;
    let kernel = if weights.is_some() { crate::backend::window::weighed() } else { crate::backend::window::sample() };
    let bufs: Vec<&Buf> = all.iter().map(|t| &t.0.buf).collect();
    let buf = device.custom(kernel, &bufs, &params, n * c * p)?;
    Some(Tensor::leaf(x.device(), buf, vec![n, c, p], false))
}

/// Where points `[points, axes]` of a grid are along axis `d`, in elements.
fn place(grid: &Tensor, size: &[usize], d: usize, align_corners: bool) -> Tensor {
    let (s, r) = (size[d] as f32, size.len());
    let coord = grid.narrow(1, r - 1 - d, 1).reshape(&[grid.shape()[0]]);
    if align_corners {
        &(&coord + 1.0) * ((s - 1.0) / 2.0)
    } else {
        &(&(&coord + 1.0) * (s / 2.0)) - 0.5
    }
}

/// Positions along an axis of `size` moved into it as `padding` says.
fn padded(pos: Tensor, size: usize, padding: GridPadding, align_corners: bool) -> Tensor {
    match padding {
        GridPadding::Zeros => pos,
        GridPadding::Border => pos.clamp(0.0, size as f32 - 1.0),
        GridPadding::Reflection => reflect(&pos, size, align_corners),
    }
}

/// The taps along every axis of points `[points, axes]` of a grid.
fn taps_of_grid(grid: &Tensor, size: &[usize], mode: GridMode, padding: GridPadding, align_corners: bool) -> Vec<Taps> {
    let along = |d: usize| {
        let pos = place(grid, size, d, align_corners);
        if mode == GridMode::Cubic {
            // Cubic pads every tap, not the position.
            return taps(&pos, size[d], mode, |at| padded(at.clone(), size[d], padding, align_corners));
        }
        taps(&padded(pos, size[d], padding, align_corners), size[d], mode, Tensor::clone)
    };
    (0..size.len()).map(along).collect()
}

/// [`Tensor::grid_sample`] of an image of two axes in one pass, as `[n, c, points]`.
fn grid_direct(x: &Tensor, grid: &Tensor, mode: GridMode, padding: GridPadding, align: bool) -> Option<Tensor> {
    let &[n, c, h, w] = x.shape() else { return None };
    let p = grid.len() / 2 / n.max(1);
    let plain = |t: &Tensor| t.dtype() == DType::F32 && !t.is_empty();
    if !(plain(x) && plain(grid)) || grid.0.requires_grad || u32::try_from(x.len().max(grid.len()).max(n * c * p)).is_err() {
        return None;
    }
    let way = crate::backend::window::way(mode == GridMode::Linear, padding as usize, align);
    let kernel = match mode {
        GridMode::Cubic => crate::backend::window::cubic(),
        _ => crate::backend::window::grid(),
    };
    let params = [h as u32, w as u32, c as u32, p as u32, way];
    let buf = x.device().0.custom(kernel, &[&x.0.buf, &grid.0.buf], &params, n * c * p)?;
    if !x.0.requires_grad {
        return Some(Tensor::leaf(x.device(), buf, vec![n, c, p], false));
    }
    let grid = grid.detach();
    Some(Tensor::second(buf, vec![n, c, p], &[x], move |x, _, g| {
        if !NO_GRAD.get() {
            let axes = taps_of_grid(&grid.reshape(&[n * p, 2]), &[h, w], mode, padding, align);
            let flat = x[0].detach().reshape(&[n, c, h * w]);
            return vec![Some(spread_taps(g, &flat, &axes, &[h, w]).reshape(x[0].shape()))];
        }
        let (x, g) = (&x[0], g.to_dtype(DType::F32));
        let on_host = g.device().0.host(&g.0.buf).is_some();
        if on_host && mode != GridMode::Cubic {
            let spread = crate::backend::window::spread();
            if let Some(buf) = g.device().0.custom(spread, &[&g.0.buf, &grid.0.buf], &params, x.len()) {
                return vec![Some(Tensor::leaf(g.device(), buf, x.shape().to_vec(), false))];
            }
        }
        // Several points add to a pixel: rows added in order, for the same bits every time.
        if mode != GridMode::Cubic && i32::try_from(n * h * w).is_ok()
            && (n * p) <= (u32::MAX as usize - n * h * w - 2) / 4 {
            let combos = if mode == GridMode::Linear { 4 } else { 1 };
            let taps = |what: u32| {
                let params = [h as u32, w as u32, (n * p) as u32, p as u32, way, what];
                g.device().0.custom(crate::backend::window::taps(), &[&grid.0.buf], &params, combos * n * p)
            };
            if let (Some(rows), Some(shares)) = (taps(1), taps(2)) {
                // One more for those out of the image.
                let (device, count, all) = (&g.device().0, combos * n * p, n * h * w + 1);
                // A server keeps the groups in a form of its own.
                let local = matches!(g.device().id().split(':').next(), Some("gpu" | "cuda" | "hip" | "opencl"));
                let groups = if local { device.group(&rows, count, all) } else { None };
                let params = [h * w, c, p, n * p, all, count].map(|v| v as u32);
                let sum = groups.and_then(|groups| {
                    device.custom(crate::backend::window::untap(), &[&g.0.buf, &groups, &shares], &params, x.len())
                });
                if let Some(sum) = sum {
                    return vec![Some(Tensor::leaf(g.device(), sum, x.shape().to_vec(), false))];
                }
                let rows = Tensor::typed_leaf(g.device(), rows, vec![combos * n * p], DType::I32, false);
                let shares = Tensor::leaf(g.device(), shares, vec![combos, n * p, 1], false);
                let g = g.reshape(&[n, c, p]).permute(&[0, 2, 1]).reshape(&[1, n * p, c]);
                let each = (&g * &shares).reshape(&[combos * n * p, c]);
                let sum = each.sum_rows(&rows.into(), all).narrow(0, 0, n * h * w);
                let sum = sum.reshape(&[n, h * w, c]).permute(&[0, 2, 1]);
                return vec![Some(sum.reshape(x.shape()))];
            }
        }
        let axes = taps_of_grid(&grid.reshape(&[n * p, 2]), &[h, w], mode, padding, align);
        let flat = x.detach().reshape(&[n, c, h * w]);
        vec![Some(spread_taps(&g.reshape(&[n, c, p]), &flat, &axes, &[h, w]).reshape(x.shape()))]
    }))
}

/// Bounds of the reflection of a coordinate: `(min, span)`, as PyTorch's `reflect_coordinates`.
fn reflection_bounds(size: usize, align_corners: bool) -> (f32, f32) {
    let (lo, hi) = if align_corners {
        (0.0, 2.0 * (size as f32 - 1.0))
    } else {
        (-1.0, 2.0 * size as f32 - 1.0)
    };
    (lo / 2.0, (hi - lo) / 2.0)
}

/// Reflects positions into the input and clips them to its elements, with gradients.
fn reflect(pos: &Tensor, size: usize, align_corners: bool) -> Tensor {
    let (min, span) = reflection_bounds(size, align_corners);
    if span <= 0.0 {
        return pos.clamp(0.0, 0.0);
    }
    // Beyond 2^22 no fraction is left to mirror; below, `flips * span` is exact.
    let a = (pos.clamp(-4194304.0, 4194304.0) - min).abs();
    let flips = (&a.detach() / span).floor();
    let extra = &a - &(&flips * span);
    let even = (&(&flips * 0.5).floor() * 2.0).eq(&flips);
    let back = &(&(&extra * -1.0) + span) + min;
    Tensor::where_(&even, &(&extra + min), &back).clamp(0.0, size as f32 - 1.0)
}


impl Tensor {
    /// Values of `[n, c, *size]` at the positions of `grid` `[n, *out, r]`, as
    /// `torch.nn.functional.grid_sample` and ONNX `GridSample`, for `r` spatial axes. The grid
    /// holds coordinates in `[-1, 1]`, the last spatial axis first (`x`, then `y`, then `z`); with
    /// `align_corners` -1 and 1 are the centres of the edge elements, otherwise their outer edges.
    /// Returns `[n, c, *out]`, with gradients for the input and the grid.
    pub fn grid_sample(
        &self,
        grid: &Tensor,
        mode: GridMode,
        padding: GridPadding,
        align_corners: bool,
    ) -> Tensor {
        let r = self.rank() - 2;
        let (n, c) = (self.shape()[0], self.shape()[1]);
        assert!(
            r >= 1 && grid.rank() == r + 2 && grid.shape()[0] == n && grid.shape()[r + 1] == r,
            "grid_sample of {:?} at {:?}",
            self.shape(),
            grid.shape()
        );
        let size = self.shape()[2..].to_vec();
        let out = grid.shape()[1..=r].to_vec();
        let p: usize = out.iter().product();
        if let Some(y) = grid_direct(self, grid, mode, padding, align_corners) {
            return y.reshape(&[&[n, c][..], &out].concat());
        }
        let lane = self.float_lane_with(grid);
        let g = grid.to_dtype(lane).reshape(&[n * p, r]);
        let l: usize = size.iter().product();
        let shape = [&[n, c][..], &out].concat();
        let finish = |y: Tensor| {
            let y = y.reshape(&shape);
            if self.dtype().is_float() { y.to_dtype(self.dtype()) } else { y }
        };
        let plain = !self.0.requires_grad && !grid.0.requires_grad && !self.is_empty();
        if let (true, GridMode::Linear, &[h, w]) = (plain, mode, &size[..]) {
            let x = self.to_dtype(lane).reshape(&[n, c, l]);
            let at = |d: usize| padded(place(&g, &size, d, align_corners), size[d], padding, align_corners);
            if let Some(y) = bilinear(&x, [&at(0), &at(1)], [h, w], None) {
                return finish(y);
            }
        }
        let axes = taps_of_grid(&g, &size, mode, padding, align_corners);
        finish(gather_taps(&self.to_dtype(lane).reshape(&[n, c, l]), &axes, &size))
    }

    /// The sampling grid of an affine transform `theta` `[n, r, r + 1]` for an output of `size`
    /// `[n, c, *spatial]`: `[n, *spatial, r]`, as `torch.nn.functional.affine_grid` and ONNX
    /// `AffineGrid`. Differentiable with respect to `theta`.
    pub fn affine_grid(theta: &Tensor, size: &[usize], align_corners: bool) -> Tensor {
        let r = size.len() - 2;
        assert!(
            r >= 1 && theta.shape() == [size[0], r, r + 1],
            "affine_grid of {:?} for {size:?}",
            theta.shape()
        );
        let spatial = &size[2..];
        let plain = theta.dtype() == DType::F32 && !theta.0.requires_grad;
        if let (true, &[h, w]) = (plain, spatial) {
            let (len, how) = (size[0] * h * w * 2, 1 + u32::from(align_corners));
            if len > 0 && u32::try_from(len).is_ok() {
                let kernel = crate::backend::window::affine();
                let buf = theta.device().0.custom(kernel, &[&theta.0.buf], &[h as u32, w as u32, how], len);
                if let Some(buf) = buf {
                    return Tensor::leaf(theta.device(), buf, vec![size[0], h, w, 2], false);
                }
            }
        }
        let line = |s: usize| -> Vec<f64> {
            if s <= 1 {
                return vec![0.0; s];
            }
            let scale = if align_corners {
                1.0
            } else {
                (s - 1) as f64 / s as f64
            };
            (0..s)
                .map(|i| (-1.0 + 2.0 * i as f64 / (s - 1) as f64) * scale)
                .collect()
        };
        let lines: Vec<Vec<f64>> = spatial.iter().map(|&s| line(s)).collect();
        let st = strides(spatial);
        let p: usize = spatial.iter().product();
        let mut base = Vec::with_capacity(p * (r + 1));
        for i in 0..p {
            // x is the last spatial axis, then y, then z; and a 1 for the translation.
            base.extend((0..r).map(|k| lines[r - 1 - k][i / st[r - 1 - k] % spatial[r - 1 - k]]));
            base.push(1.0);
        }
        let base = theta.constants(&base, &[p, r + 1]);
        let grid = base.matmul(&theta.to_float().transpose(-1, -2));
        let grid = grid.reshape(&[&[size[0]][..], spatial, &[r]].concat());
        if theta.dtype().is_float() {
            grid.to_dtype(theta.dtype())
        } else {
            grid
        }
    }

    /// Deformable 2-D convolution of `[n, c, h, w]` with a `[out, c / groups, kh, kw]` kernel, as
    /// torchvision's `deform_conv2d` and ONNX `DeformConv`. Every tap of every window moves by
    /// `offset` `[n, 2 * offset_groups * kh * kw, oh, ow]` (`(dy, dx)` pairs per group and tap) and
    /// reads bilinearly, zero outside; `mask` `[n, offset_groups * kh * kw, oh, ow]` scales it.
    /// Channels split evenly into the offset groups. Gradients reach the input, the kernel, the
    /// offsets and the mask.
    pub fn deform_conv(
        &self,
        weight: &Tensor,
        offset: &Tensor,
        mask: Option<&Tensor>,
        o: &ConvOptions,
    ) -> Tensor {
        assert!(
            self.rank() == 4 && weight.rank() == 4,
            "deform_conv of {:?} with {:?}",
            self.shape(),
            weight.shape()
        );
        let (n, c, h, w) = (
            self.shape()[0],
            self.shape()[1],
            self.shape()[2],
            self.shape()[3],
        );
        let (out, kh, kw) = (weight.shape()[0], weight.shape()[2], weight.shape()[3]);
        let groups = o.groups.max(1);
        let stride = per_axis(&o.stride, 2, 1, "stride");
        let dilation = per_axis(&o.dilation, 2, 1, "dilation");
        let padding = per_axis(&o.padding, 2, (0, 0), "padding");
        let k = kh * kw;
        let windows = |d: usize, size: usize, kernel: usize| {
            (size + padding[d].0 + padding[d].1 - (dilation[d] * (kernel - 1) + 1)) / stride[d] + 1
        };
        let (oh, ow) = (windows(0, h, kh), windows(1, w, kw));
        let og = offset.shape()[1] / (2 * k);
        assert!(
            weight.shape()[1] * groups == c
                && offset.shape() == [n, 2 * og * k, oh, ow]
                && og > 0
                && c.is_multiple_of(og)
                && mask.is_none_or(|m| m.shape() == [n, og * k, oh, ow]),
            "deform_conv of {:?} with kernel {:?}, offset {:?} and mask {:?}",
            self.shape(),
            weight.shape(),
            offset.shape(),
            mask.map(|m| m.shape())
        );
        let (dev, lane) = (self.device(), self.float_lane_with(weight));
        // Where every tap of every window starts: [k, oh] rows and [k, ow] columns.
        let base_y: Vec<f32> = (0..k * oh)
            .map(|i| {
                ((i % oh) * stride[0] + (i / oh / kw) * dilation[0]) as f32 - padding[0].0 as f32
            })
            .collect();
        let base_x: Vec<f32> = (0..k * ow)
            .map(|i| {
                ((i % ow) * stride[1] + (i / ow % kw) * dilation[1]) as f32 - padding[1].0 as f32
            })
            .collect();
        let base_y = Tensor::from_vec(base_y, &[1, 1, k, oh, 1], dev);
        let base_x = Tensor::from_vec(base_x, &[1, 1, k, 1, ow], dev);
        let off = offset.to_dtype(lane).reshape(&[n, og, k, 2, oh, ow]);
        let part = |i: usize| off.narrow(3, i, 1).reshape(&[n, og, k, oh, ow]);
        let points = n * og * k * oh * ow;
        let ys = (&part(0) + &base_y).reshape(&[points]);
        let xs = (&part(1) + &base_x).reshape(&[points]);
        let cg = c / og;
        let x = self.to_dtype(lane).reshape(&[n * og, cg, h * w]);
        let mask = mask.map(|m| m.to_dtype(lane));
        let cols = bilinear(&x, [&ys, &xs], [h, w], mask.as_ref()).unwrap_or_else(|| {
            let axes = [(&ys, h), (&xs, w)].map(|(pos, size)| taps(pos, size, GridMode::Linear, Tensor::clone));
            let cols = gather_taps(&x, &axes, &[h, w]).reshape(&[n, og, cg, k, oh * ow]);
            match &mask {
                Some(m) => &cols * &m.reshape(&[n, og, 1, k, oh * ow]),
                None => cols,
            }
        });
        let cols = cols.reshape(&[n, groups, c / groups * k, oh * ow]);
        let wg = weight
            .to_dtype(lane)
            .reshape(&[groups, out / groups, c / groups * k]);
        let y = wg.matmul(&cols).reshape(&[n, out, oh, ow]);
        if self.dtype().is_float() {
            y.to_dtype(self.dtype())
        } else {
            y
        }
    }

    /// RoiAlign of `[n, c, h, w]`: for every box `[x1, y1, x2, y2]` of `boxes` `[r, 4]` and its
    /// image `batch[i]`, the box cut into `output` bins, each the average of bilinear samples on
    /// a regular grid. Returns `[r, c, oh, ow]`, with gradients for the input (not the boxes), as
    /// torchvision's `roi_align`; [`RoiAlign::max`] gives ONNX's max mode. The boxes are read on the
    /// host, and may be there already.
    pub fn roi_align(&self, boxes: &Tensor, batch: &[usize], o: &RoiAlign) -> Tensor {
        self.check_rois(boxes, batch);
        if let Some(y) = self.boxes_there(boxes, batch, o) {
            return y;
        }
        self.roi_align_at(&boxes.to_vec(), batch, o)
    }
    /// [`Tensor::roi_align`] for browsers, as [`Tensor::to_vec_async`].
    pub fn roi_align_async(
        &self,
        boxes: &Tensor,
        batch: &[usize],
        o: &RoiAlign,
    ) -> impl Future<Output = Tensor> + Send + use<> {
        self.check_rois(boxes, batch);
        let there = self.boxes_there(boxes, batch, o);
        let (x, boxes, batch, o) = (self.clone(), there.is_none().then(|| boxes.to_vec_async()), batch.to_vec(), *o);
        async move {
            match (there, boxes) {
                (Some(y), _) => y,
                (None, Some(boxes)) => x.roi_align_at(&boxes.await, &batch, &o),
                (None, None) => unreachable!(),
            }
        }
    }
    fn check_rois(&self, boxes: &Tensor, batch: &[usize]) {
        assert!(self.rank() == 4, "roi_align of {:?}", self.shape());
        assert!(
            boxes.shape() == [batch.len(), 4] && batch.iter().all(|&b| b < self.shape()[0]),
            "roi_align boxes {:?} for images {batch:?} of {:?}",
            boxes.shape(),
            self.shape()
        );
    }
    /// [`Tensor::roi_align_at`] without reading the boxes, where the backend can.
    fn boxes_there(&self, boxes: &Tensor, batch: &[usize], o: &RoiAlign) -> Option<Tensor> {
        let &[n, c, h, w] = self.shape() else { return None };
        let (ph, pw) = o.output;
        let len = batch.len() * c * ph * pw;
        let plain = self.dtype() == DType::F32 && boxes.dtype() == DType::F32 && self.device() == boxes.device();
        let tracked = self.0.requires_grad || boxes.0.requires_grad;
        if o.max || tracked || !plain || o.sampling_ratio == 0 || self.is_empty() || len == 0 {
            return None;
        }
        if o.sampling_ratio > crate::backend::window::MOST || u32::try_from(self.len().max(len)).is_err() {
            return None;
        }
        let device = &self.device().0;
        if !self.device().id().starts_with("gpu") {
            return None;
        }
        let mut params = [n, c, h, w, ph, pw, o.sampling_ratio].map(|v| v as u32).to_vec();
        params.extend([o.spatial_scale, if o.aligned { 0.5 } else { 0.0 }].map(f32::to_bits));
        params.extend(batch.iter().map(|&b| b as u32));
        let buf = device.custom(crate::backend::window::rois(), &[&self.0.buf, &boxes.0.buf], &params, len)?;
        Some(Tensor::leaf(self.device(), buf, vec![batch.len(), c, ph, pw], false))
    }
    /// [`Tensor::roi_align_at`] in one pass, where the backend can and nothing tracks gradients.
    fn boxes_direct(&self, coords: &[f32], batch: &[usize], o: &RoiAlign) -> Option<Tensor> {
        let &[n, c, h, w] = self.shape() else { return None };
        let (ph, pw) = o.output;
        let len = batch.len() * c * ph * pw;
        if o.max || self.0.requires_grad || self.dtype() != DType::F32 || self.is_empty() || len == 0 {
            return None;
        }
        let shift = if o.aligned { 0.5 } else { 0.0 };
        let (mut words, mut most) = (Vec::with_capacity(7 * batch.len()), 1);
        for (at, &b) in coords.as_chunks::<4>().0.iter().zip(batch) {
            let [x0, y0, x1, y1] = [0, 1, 2, 3].map(|k| at[k] * o.spatial_scale - shift);
            let least = if o.aligned { f32::NEG_INFINITY } else { 1.0 };
            let (rh, rw) = ((y1 - y0).max(least), (x1 - x0).max(least));
            let count = |len: f32, bins: usize| match o.sampling_ratio {
                0 => (len / bins as f32).ceil() as usize,
                some => some,
            };
            let (gh, gw) = (count(rh, ph), count(rw, pw));
            most = most.max(gh).max(gw);
            words.extend([b, gh, gw].map(|v| v as u32));
            words.extend([y0, x0, rh / ph as f32, rw / pw as f32].map(f32::to_bits));
        }
        if most > crate::backend::window::MOST || u32::try_from(self.len().max(len)).is_err() {
            return None;
        }
        let device = &self.device().0;
        let params = [n, c, h, w, ph, pw, most].map(|v| v as u32);
        let words = device.upload(words);
        let buf = device.custom(crate::backend::window::boxes(), &[&self.0.buf, &words], &params, len)?;
        Some(Tensor::leaf(self.device(), buf, vec![batch.len(), c, ph, pw], false))
    }
    fn roi_align_at(&self, coords: &[f32], batch: &[usize], o: &RoiAlign) -> Tensor {
        let (c, h, w) = (self.shape()[1], self.shape()[2], self.shape()[3]);
        let rois = batch.len();
        let (ph, pw) = o.output;
        let bins = rois * ph * pw;
        if let Some(y) = self.boxes_direct(coords, batch, o) {
            return y;
        }
        // Per bin, its neighbours: (row of the input, weight); a sample has 4.
        let mut per_bin: Vec<Vec<(usize, f32)>> = Vec::with_capacity(bins);
        for (r, &b) in batch.iter().enumerate() {
            let shift = if o.aligned { 0.5 } else { 0.0 };
            let at = |i: usize| coords[r * 4 + i] * o.spatial_scale - shift;
            let (x0, y0) = (at(0), at(1));
            let (mut rw, mut rh) = (at(2) - x0, at(3) - y0);
            if !o.aligned {
                rw = rw.max(1.0);
                rh = rh.max(1.0);
            }
            let (bh, bw) = (rh / ph as f32, rw / pw as f32);
            let grid = |len: f32, bins: usize| {
                if o.sampling_ratio > 0 {
                    o.sampling_ratio
                } else {
                    (len / bins as f32).ceil() as usize
                }
            };
            let (gh, gw) = (grid(rh, ph), grid(rw, pw));
            let count = (gh * gw).max(1) as f32;
            for i in 0..ph {
                for j in 0..pw {
                    let mut taps = Vec::with_capacity(4 * gh * gw);
                    for iy in 0..gh {
                        let y = y0 + i as f32 * bh + (iy as f32 + 0.5) * bh / gh as f32;
                        for ix in 0..gw {
                            let x = x0 + j as f32 * bw + (ix as f32 + 0.5) * bw / gw as f32;
                            for (pos, wt) in bilinear_corners(y, x, h, w) {
                                let wt = if o.max { wt } else { wt / count };
                                taps.push(((b * h + pos / w) * w + pos % w, wt));
                            }
                        }
                    }
                    if taps.is_empty() {
                        // No samples: the bin is 0.
                        taps.push((0, 0.0));
                    }
                    per_bin.push(taps);
                }
            }
        }
        let width = per_bin.iter().map(Vec::len).max().unwrap_or(1);
        let mut rows = Vec::with_capacity(bins * width);
        let mut weights = Vec::with_capacity(bins * width);
        let mut filler = Vec::with_capacity(bins * width);
        for taps in &per_bin {
            for i in 0..width {
                let (row, wt) = taps.get(i).copied().unwrap_or((0, 0.0));
                rows.push(row as u32);
                weights.push(wt);
                filler.push(if i < taps.len() {
                    0.0
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
        let dev = self.device();
        let x = self
            .to_float()
            .permute(&[0, 2, 3, 1])
            .reshape(&[self.len() / c.max(1), c]);
        let picked = x.select(&rows).reshape(&[bins, width, c]);
        let weighted = &picked * &Tensor::from_vec(weights, &[bins, width, 1], dev);
        let y = if o.max {
            (&weighted + &Tensor::from_vec(filler, &[bins, width, 1], dev)).max_axis(1)
        } else {
            weighted.sum_axis(1)
        };
        let y = y.reshape(&[rois, ph, pw, c]).permute(&[0, 3, 1, 2]);
        if self.dtype().is_float() {
            y.to_dtype(self.dtype())
        } else {
            y
        }
    }
}

/// The 4 neighbours of `(y, x)` in an `h` by `w` plane and their weights, as torchvision's
/// `bilinear_interpolate`: weights 0 more than one element outside (which still count as 0 in
/// ONNX's max mode), edges repeated.
fn bilinear_corners(y: f32, x: f32, h: usize, w: usize) -> [(usize, f32); 4] {
    if y < -1.0 || y > h as f32 || x < -1.0 || x > w as f32 {
        return [(0, 0.0); 4];
    }
    let (y, x) = (y.max(0.0), x.max(0.0));
    let edge = |v: f32, n: usize| {
        let low = v as usize;
        if low >= n - 1 {
            (n - 1, n - 1, (n - 1) as f32)
        } else {
            (low, low + 1, v)
        }
    };
    let (y0, y1, y) = edge(y, h);
    let (x0, x1, x) = edge(x, w);
    let (ly, lx) = (y - y0 as f32, x - x0 as f32);
    let (hy, hx) = (1.0 - ly, 1.0 - lx);
    [
        (y0 * w + x0, hy * hx),
        (y0 * w + x1, hy * lx),
        (y1 * w + x0, ly * hx),
        (y1 * w + x1, ly * lx),
    ]
}
