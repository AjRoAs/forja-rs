//! Sampling at fractional positions: `grid_sample`, `affine_grid`, deformable convolution and
//! RoiAlign.
//!
//! Positions are read on the host to pick the neighbours of every sample, as indices are elsewhere
//! (one download). The interpolation weights are computed on the device from the positions, so
//! gradients reach both the input and the positions. All neighbours of all samples are gathered
//! in one [`Tensor::select`] and weighted in one product.

use super::conv::per_axis;
use super::*;

/// How [`Tensor::grid_sample`] interpolates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridMode {
    /// The nearest element; halves round to even, as in PyTorch.
    Nearest,
    Linear,
    /// Keys' cubic convolution with `a = -0.75`, over 4 elements per axis.
    Cubic,
}

/// What [`Tensor::grid_sample`] reads outside the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridPadding {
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

/// The neighbours of the samples along one axis: per tap, the index of every sample (`None` reads
/// 0) and its weight (`None` is 1).
struct Taps {
    idx: Vec<Vec<Option<usize>>>,
    weight: Vec<Option<Tensor>>,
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
/// `fix` maps a tap index to the element it reads, or `None` for zero.
fn taps(
    pos: &Tensor,
    size: usize,
    mode: GridMode,
    fix: &dyn Fn(i64, usize) -> Option<usize>,
) -> Taps {
    let values = pos.to_vec_f64();
    let base: Vec<f64> = values
        .iter()
        .map(|&v| match mode {
            GridMode::Nearest => v.round_ties_even(),
            _ => v.floor(),
        })
        .collect();
    let idx = |k: i64| -> Vec<Option<usize>> {
        base.iter()
            .map(|&b| {
                if b.is_finite() && b.abs() < 1e15 {
                    fix(b as i64 + k, size)
                } else {
                    None
                }
            })
            .collect()
    };
    if mode == GridMode::Nearest {
        return Taps {
            idx: vec![idx(0)],
            weight: vec![None],
        };
    }
    let finite: Vec<f64> = base
        .iter()
        .map(|&b| if b.is_finite() { b } else { 0.0 })
        .collect();
    let t = pos - &pos.constants(&finite, pos.shape());
    if mode == GridMode::Linear {
        let w0 = &(&t * -1.0) + 1.0;
        return Taps {
            idx: vec![idx(0), idx(1)],
            weight: vec![Some(w0), Some(t)],
        };
    }
    Taps {
        idx: (-1..3).map(idx).collect(),
        weight: cubic_weights(&t).into_iter().map(Some).collect(),
    }
}

/// `x` `[n, c, l]` read at the taps of every axis (positions `[n, p]` flattened, axes of `size`,
/// the last one fastest), summed with their weights: `[n, c, p]`.
fn gather_taps(x: &Tensor, axes: &[Taps], size: &[usize]) -> Tensor {
    let (n, c, l) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let points = axes[0].idx[0].len();
    let p = points / n.max(1);
    let st = strides(size);
    let counts: Vec<usize> = axes.iter().map(|a| a.idx.len()).collect();
    let combos: usize = counts.iter().product();
    let mut rows = Vec::with_capacity(combos * points);
    let mut keep = Vec::with_capacity(combos * points);
    let mut weights: Vec<Tensor> = Vec::new();
    let mut weighted = false;
    for combo in 0..combos {
        // Mixed radix: the tap of every axis, the last axis fastest.
        let mut rest = combo;
        let mut tap = vec![0; axes.len()];
        for d in (0..axes.len()).rev() {
            tap[d] = rest % counts[d];
            rest /= counts[d];
        }
        for i in 0..points {
            let mut flat = Some(0);
            for (d, a) in axes.iter().enumerate() {
                flat = flat.zip(a.idx[tap[d]][i]).map(|(f, k)| f + k * st[d]);
            }
            rows.push(((i / p) * l + flat.unwrap_or(0)) as u32);
            keep.push(flat.is_some() as i32);
        }
        let w = axes.iter().enumerate().fold(None::<Tensor>, |acc, (d, a)| {
            match (acc, &a.weight[tap[d]]) {
                (Some(acc), Some(w)) => Some(&acc * w),
                (acc, w) => acc.or(w.clone()),
            }
        });
        weighted |= w.is_some();
        weights.push(
            w.unwrap_or_else(|| Tensor::ones(&[points], x.device()))
                .reshape(&[1, points]),
        );
    }
    let keep = Tensor::from_i32(keep, &[combos, points, 1], x.device());
    let w = if weighted {
        let refs: Vec<&Tensor> = weights.iter().collect();
        Tensor::cat(&refs, 0)
            .reshape(&[combos, points, 1])
            .keep(&keep)
    } else {
        keep.to_dtype(x.dtype())
    };
    let rows_of_x = x.permute(&[0, 2, 1]).reshape(&[n * l, c]);
    let picked = rows_of_x.select(&rows).reshape(&[combos, points, c]);
    (&picked * &w)
        .sum_axis(0)
        .reshape(&[n, p, c])
        .permute(&[0, 2, 1])
}

/// `0 <= i < size`.
fn inside(i: i64, size: usize) -> Option<usize> {
    (0..size as i64).contains(&i).then_some(i as usize)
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
        return pos * 0.0;
    }
    let a = (pos - min).abs();
    let flips = (&a.detach() / span).floor();
    let extra = &a - &(&flips * span);
    let even = (&(&flips * 0.5).floor() * 2.0).eq(&flips);
    let back = &(&(&extra * -1.0) + span) + min;
    Tensor::where_(&even, &(&extra + min), &back).clamp(0.0, size as f32 - 1.0)
}

/// The element a cubic tap at `i` reads under `padding`.
fn pad_index(i: i64, size: usize, padding: GridPadding, align_corners: bool) -> Option<usize> {
    let last = size as f32 - 1.0;
    match padding {
        GridPadding::Zeros => inside(i, size),
        GridPadding::Border => Some(i.clamp(0, size as i64 - 1) as usize),
        GridPadding::Reflection => {
            let (min, span) = reflection_bounds(size, align_corners);
            if span <= 0.0 {
                return Some(0);
            }
            let a = (i as f32 - min).abs();
            let flips = (a / span).floor();
            let extra = a - flips * span;
            let v = if flips as i64 % 2 == 0 {
                extra + min
            } else {
                span - extra + min
            };
            Some(v.clamp(0.0, last) as usize)
        }
    }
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
        let lane = self.float_lane_with(grid);
        let g = grid.to_dtype(lane).reshape(&[n * p, r]);
        let axes: Vec<Taps> = (0..r)
            .map(|d| {
                let s = size[d] as f32;
                let coord = g.narrow(1, r - 1 - d, 1).reshape(&[n * p]);
                let pos = if align_corners {
                    &(&coord + 1.0) * ((s - 1.0) / 2.0)
                } else {
                    &(&(&coord + 1.0) * (s / 2.0)) - 0.5
                };
                if mode == GridMode::Cubic {
                    // Cubic pads every tap, not the position.
                    return taps(&pos, size[d], mode, &|i, s| {
                        pad_index(i, s, padding, align_corners)
                    });
                }
                let pos = match padding {
                    GridPadding::Zeros => pos,
                    GridPadding::Border => pos.clamp(0.0, s - 1.0),
                    GridPadding::Reflection => reflect(&pos, size[d], align_corners),
                };
                taps(&pos, size[d], mode, &inside)
            })
            .collect();
        let l: usize = size.iter().product();
        let y = gather_taps(&self.to_dtype(lane).reshape(&[n, c, l]), &axes, &size);
        let y = y.reshape(&[&[n, c][..], &out].concat());
        if self.dtype().is_float() {
            y.to_dtype(self.dtype())
        } else {
            y
        }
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
        let axes = [
            taps(&ys, h, GridMode::Linear, &inside),
            taps(&xs, w, GridMode::Linear, &inside),
        ];
        let cg = c / og;
        let x = self.to_dtype(lane).reshape(&[n * og, cg, h * w]);
        let mut cols = gather_taps(&x, &axes, &[h, w]).reshape(&[n, og, cg, k, oh * ow]);
        if let Some(m) = mask {
            cols = &cols * &m.to_dtype(lane).reshape(&[n, og, 1, k, oh * ow]);
        }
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
    /// torchvision's `roi_align`; [`RoiAlign::max`] gives ONNX's max mode.
    pub fn roi_align(&self, boxes: &Tensor, batch: &[usize], o: &RoiAlign) -> Tensor {
        assert!(self.rank() == 4, "roi_align of {:?}", self.shape());
        let (c, h, w) = (self.shape()[1], self.shape()[2], self.shape()[3]);
        let rois = boxes.shape()[0];
        assert!(
            boxes.shape() == [rois, 4]
                && batch.len() == rois
                && batch.iter().all(|&b| b < self.shape()[0]),
            "roi_align boxes {:?} for images {batch:?} of {:?}",
            boxes.shape(),
            self.shape()
        );
        let (ph, pw) = o.output;
        let coords = boxes.to_vec();
        let bins = rois * ph * pw;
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
