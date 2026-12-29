//! Convolutions and pooling over 1 to 3 spatial axes.
//!
//! Everything is built on sliding windows: a strided view of the input whose gradient is
//! [`Backend::fold`](crate::backend::Backend::fold). 2-D convolutions without groups or dilation
//! use the fused [`Tensor::conv2d`] path, and 1-D ones run as 2-D ones of height 1.

use super::*;
use crate::backend::{Convolution, Fold, Pass, Taps};

/// Options of [`Tensor::conv`] and [`Tensor::conv_transpose`]. A list of one value applies to every
/// spatial axis; an empty one takes the default.
#[derive(Clone, Debug, Default)]
pub struct ConvOptions {
    /// Default 1.
    pub stride: Vec<usize>,
    /// `(before, after)` per axis, default none. For a transposed convolution, what is cut from
    /// the output.
    pub padding: Vec<(usize, usize)>,
    /// Default 1.
    pub dilation: Vec<usize>,
    /// Default 1. Input and output channels are split into this many groups.
    pub groups: usize,
    /// Transposed convolution only: extra size at the end of each axis.
    pub output_padding: Vec<usize>,
}

impl ConvOptions {
    /// From one window to the next along each axis.
    pub fn stride(mut self, s: &[usize]) -> Self {
        self.stride = s.to_vec();
        self
    }
    /// The same padding on both sides of every axis listed.
    pub fn padding(mut self, p: &[usize]) -> Self {
        self.padding = p.iter().map(|&p| (p, p)).collect();
        self
    }
    /// From one element of the kernel to the next along each axis.
    pub fn dilation(mut self, d: &[usize]) -> Self {
        self.dilation = d.to_vec();
        self
    }
    /// "Same" padding for inputs of spatial `size` and kernels of `kernel`: every axis of the
    /// output is `ceil(size / stride)` long, with the odd cell of padding at the end. Set the
    /// stride and dilation first.
    pub fn same(mut self, size: &[usize], kernel: &[usize]) -> Self {
        let r = size.len();
        assert_eq!(kernel.len(), r, "kernel of {kernel:?} for an input of {size:?}");
        let stride = per_axis(&self.stride, r, 1, "stride");
        let dilation = per_axis(&self.dilation, r, 1, "dilation");
        self.padding = (0..r)
            .map(|d| {
                let span = dilation[d] * (kernel[d] - 1) + 1;
                let out = size[d].div_ceil(stride[d]);
                let total = (out.saturating_sub(1) * stride[d] + span).saturating_sub(size[d]);
                (total / 2, total - total / 2)
            })
            .collect();
        self
    }
    /// Splits the channels into `g` groups that do not see each other.
    pub fn groups(mut self, g: usize) -> Self {
        self.groups = g;
        self
    }
    /// Adds this much to the end of each axis of a transposed convolution.
    pub fn output_padding(mut self, p: &[usize]) -> Self {
        self.output_padding = p.to_vec();
        self
    }
}

/// Options of the pooling functions. [`PoolOptions::new`] sets the stride to the kernel size, as
/// PyTorch does.
#[derive(Clone, Debug, Default)]
pub struct PoolOptions {
    /// The size of the windows, one per spatial axis.
    pub kernel: Vec<usize>,
    /// From one window to the next. Default 1 if left empty.
    pub stride: Vec<usize>,
    /// `(before, after)` per axis, default none.
    pub padding: Vec<(usize, usize)>,
    /// From one element of a window to the next. Default 1.
    pub dilation: Vec<usize>,
    /// Rounds the number of windows up: the last one may then run past the end.
    pub ceil_mode: bool,
    /// Average pooling only: whether padded elements count in the divisor.
    pub count_include_pad: bool,
}

impl PoolOptions {
    /// Windows of this size that do not overlap, without padding.
    pub fn new(kernel: &[usize]) -> Self {
        PoolOptions {
            kernel: kernel.to_vec(),
            stride: kernel.to_vec(),
            ..Default::default()
        }
    }
    /// From one window to the next along each axis.
    pub fn stride(mut self, s: &[usize]) -> Self {
        self.stride = s.to_vec();
        self
    }
    /// The same padding on both sides of every axis listed.
    pub fn padding(mut self, p: &[usize]) -> Self {
        self.padding = p.iter().map(|&p| (p, p)).collect();
        self
    }
    /// From one element of a window to the next along each axis.
    pub fn dilation(mut self, d: &[usize]) -> Self {
        self.dilation = d.to_vec();
        self
    }
    /// Whether to round the number of windows up.
    pub fn ceil_mode(mut self, on: bool) -> Self {
        self.ceil_mode = on;
        self
    }
    /// Whether padded elements count in the divisor of an average.
    pub fn count_include_pad(mut self, on: bool) -> Self {
        self.count_include_pad = on;
        self
    }
}

/// [`PoolOptions`] resolved per spatial axis.
pub(super) struct Pool {
    pub(super) kernel: Vec<usize>,
    pub(super) stride: Vec<usize>,
    pub(super) dilation: Vec<usize>,
    padding: Vec<(usize, usize)>,
    /// End padding that `ceil_mode` adds, never counted in averages.
    extra: Vec<usize>,
}

impl Pool {
    /// For an input with spatial axes `size`, with the extra end padding that `ceil_mode` needs.
    pub(super) fn new(size: &[usize], o: &PoolOptions) -> Pool {
        let r = size.len();
        let kernel = per_axis(&o.kernel, r, 1, "kernel");
        let stride = per_axis(&o.stride, r, 1, "stride");
        let dilation = per_axis(&o.dilation, r, 1, "dilation");
        let padding = per_axis(&o.padding, r, (0, 0), "padding");
        let extra: Vec<usize> = (0..r)
            .map(|d| {
                if !o.ceil_mode {
                    return 0;
                }
                let span = dilation[d] * (kernel[d] - 1) + 1;
                let padded = size[d] + padding[d].0 + padding[d].1;
                // A window larger than the padded input still counts once.
                let room = padded.saturating_sub(span);
                let mut windows = room.div_ceil(stride[d]) + 1;
                // The last window must start inside the input or the leading padding.
                if (windows - 1) * stride[d] >= size[d] + padding[d].0 {
                    windows -= 1;
                }
                ((windows - 1) * stride[d] + span).saturating_sub(padded)
            })
            .collect();
        Pool { kernel, stride, dilation, padding, extra }
    }
    /// Padding of every axis of `[n, c, ...]`, the extra included.
    pub(super) fn pads(&self) -> Vec<(usize, usize)> {
        let mut pads = vec![(0, 0); 2];
        pads.extend(self.padding.iter().zip(&self.extra).map(|(&(b, e), &x)| (b, e + x)));
        pads
    }
    /// The positions of axis `d`, of `size`, in each window, without those of the padding.
    fn taps(&self, size: usize, d: usize) -> Taps {
        let (k, s, dilation, (before, after)) = (self.kernel[d], self.stride[d], self.dilation[d], self.padding[d]);
        let span = dilation * (k - 1) + 1;
        let full = size + before + after + self.extra[d];
        assert!(s > 0 && span <= full, "window of {k}, dilation {dilation}, on an axis of {full}");
        let window = |l: usize| {
            let at = (0..k).filter_map(move |u| (l * s + u * dilation).checked_sub(before));
            at.filter(|&i| i < size).map(|i| (i, 1.0)).collect()
        };
        Taps::new(size, &(0..=(full - span) / s).map(window).collect::<Vec<_>>())
    }
    /// How many positions of axis `d`, of `size`, count in the average of each window: those of the input, and
    /// those of the explicit padding if `padded`.
    fn counted(&self, size: usize, d: usize, padded: bool) -> Vec<usize> {
        let (k, s, dilation, (before, after)) = (self.kernel[d], self.stride[d], self.dilation[d], self.padding[d]);
        let full = size + before + after + self.extra[d];
        let real = if padded { 0..size + before + after } else { before..before + size };
        let window = |l: usize| (0..k).filter(|u| real.contains(&(l * s + u * dilation))).count();
        (0..=full.saturating_sub(dilation * (k - 1) + 1) / s).map(window).collect()
    }
    /// Where every window starts in the flattened plane of `size`, as `I32` `[1, *windows, 1]`, and
    /// how far from there each of its elements is, `[kernel]`. A start inside the leading padding
    /// only makes sense added to the offset of an element that is not.
    pub(super) fn positions(&self, size: &[usize], windows: &[usize], device: &Device) -> (Tensor, Tensor) {
        let st = strides(size);
        let flat = |dims: &[usize], along: &dyn Fn(usize, usize) -> i64| -> Vec<i32> {
            let steps = strides(dims);
            let at = |i: usize| (0..dims.len()).map(|d| along(d, i / steps[d] % dims[d]) * st[d] as i64).sum::<i64>();
            (0..numel(dims)).map(|i| at(i) as i32).collect()
        };
        let starts = flat(windows, &|d, l| (l * self.stride[d]) as i64 - self.padding[d].0 as i64);
        let offsets = flat(&self.kernel, &|d, k| (k * self.dilation[d]) as i64);
        let shape = [&[1][..], windows, &[1]].concat();
        let k = offsets.len();
        (Tensor::from_i32(starts, &shape, device), Tensor::from_i32(offsets, &[k], device))
    }
}

/// `v` for `rank` axes: empty is `default`, one value is repeated.
pub(super) fn per_axis<T: Copy>(v: &[T], rank: usize, default: T, what: &str) -> Vec<T> {
    match v.len() {
        0 => vec![default; rank],
        1 => vec![v[0]; rank],
        n => {
            assert_eq!(n, rank, "{what} has {n} values for {rank} spatial axes");
            v.to_vec()
        }
    }
}

/// Three entries with leading `fill`s.
pub(super) fn three(v: &[usize], fill: usize) -> [usize; 3] {
    three_of(v, fill)
}
pub(super) fn three_of<T: Copy>(v: &[T], fill: T) -> [T; 3] {
    let mut out = [fill; 3];
    out[3 - v.len()..].copy_from_slice(v);
    out
}

impl Tensor {
    /// Like [`Tensor::max_pool_with_indices`], but indices span all batches and channels.
    /// `column` makes the first spatial axis fastest within each plane (ONNX storage order 1).
    pub fn max_pool_global_indices(&self, o: &PoolOptions, column: bool) -> (Tensor, Tensor) {
        let (y, indices) = self.max_pool_with_indices(o);
        let size = &self.shape()[2..];
        let plane: usize = size.iter().product();
        let per_plane: usize = y.shape()[2..].iter().product();
        let mut indices = indices.reshape(&[y.len() / per_plane.max(1), per_plane]);
        if column {
            // Where each position of a plane goes when the first axis is the fastest.
            let turned = |p: usize| {
                let (mut to, mut rest) = (0, p);
                for &len in size.iter().rev() {
                    to = to * len + rest % len;
                    rest /= len;
                }
                to as i32
            };
            let turned = Tensor::from_i32((0..plane).map(turned).collect(), &[plane], self.device());
            indices = turned.take_axis(0, &indices);
        }
        let indices = (&indices + &self.plane_starts(plane)).reshape(y.shape());
        (y, indices)
    }

    /// Where each of the `n * c` planes of `[n, c, ...]` starts in a tensor of planes of `plane`
    /// elements, as `[n * c, 1]`.
    fn plane_starts(&self, plane: usize) -> Tensor {
        let planes = self.shape()[0] * self.shape()[1];
        let starts = (0..planes).map(|p| i32::try_from(p * plane).unwrap()).collect();
        Tensor::from_i32(starts, &[planes, 1], self.device())
    }

    /// Spatial axes of `[n, c, ...]`, checked.
    fn spatial(&self, what: &str) -> usize {
        let r = self.rank();
        assert!((3..=5).contains(&r), "{what} needs [n, c] and 1 to 3 spatial axes, got {:?}", self.shape());
        r - 2
    }

    /// Sliding windows of `[n, c, *size]` as `[n, *windows, c, *kernel]`.
    pub(crate) fn windows_nd(&self, kernel: &[usize], stride: &[usize], dilation: &[usize]) -> Tensor {
        let r = self.spatial("windows");
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let size = &self.shape()[2..];
        for d in 0..r {
            let span = dilation[d] * (kernel[d] - 1) + 1;
            assert!(
                stride[d] > 0 && kernel[d] > 0 && span <= size[d],
                "window {kernel:?}, stride {stride:?}, dilation {dilation:?} on {:?}",
                self.shape()
            );
        }
        let fold = Fold {
            n,
            c,
            size: three(size, 1),
            kernel: three(kernel, 1),
            stride: three(stride, 1),
            dilation: three(dilation, 1),
        };
        let windows = &fold.windows()[3 - r..];
        let st = strides(self.shape());
        let mut sizes = vec![n];
        let mut steps = vec![st[0]];
        sizes.extend(windows);
        steps.extend((0..r).map(|d| stride[d] * st[2 + d]));
        sizes.push(c);
        steps.push(st[1]);
        sizes.extend(kernel);
        steps.extend((0..r).map(|d| dilation[d] * st[2 + d]));
        let view = View { offset: 0, sizes, strides: steps };
        self.gather_rule::<TWICE>(view, move |x, g| {
            if NO_GRAD.get() { g.fold_buffer(fold, x.shape()) } else { g.fold_nd(fold, x.shape().to_vec()) }
        })
    }

    /// Adjoint of [`Tensor::windows_nd`]: sums `[n, *windows, c, *kernel]` back into an image.
    pub(super) fn fold_nd(&self, fold: Fold, shape: Vec<usize>) -> Tensor {
        assert_eq!(self.len(), fold.unfolded_len(), "fold of {:?} into {shape:?}", self.shape());
        let x = self.to_float();
        let y = x.fold_buffer(fold, &shape);
        let r = shape.len() - 2;
        let [k0, k1, k2] = fold.kernel;
        let (kernel, stride, dilation) = (
            [k0, k1, k2][3 - r..].to_vec(),
            fold.stride[3 - r..].to_vec(),
            fold.dilation[3 - r..].to_vec(),
        );
        let unfolded = x.shape().to_vec();
        Tensor::rule::<TWICE>(y.0.buf.clone(), shape, x.dtype(), &[&x], move |_, _, g| {
            vec![Some(g.windows_nd(&kernel, &stride, &dilation).reshape(&unfolded))]
        })
    }

    /// Sliding windows of `[n, c, *size]` as columns `[n, c * kernel, windows]`, as
    /// `torch.nn.functional.unfold` (im2col), for 1 to 3 spatial axes.
    pub fn unfold(&self, kernel: &[usize], stride: &[usize], padding: &[(usize, usize)], dilation: &[usize]) -> Tensor {
        let r = self.spatial("unfold");
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let mut pads = vec![(0, 0); 2];
        pads.extend(per_axis(padding, r, (0, 0), "padding"));
        let (stride, dilation) = (per_axis(stride, r, 1, "stride"), per_axis(dilation, r, 1, "dilation"));
        if let Some(y) = self.direct_unfold(kernel, &stride, &pads[2..], &dilation) {
            return y;
        }
        let win = self.pad(&pads).windows_nd(kernel, &stride, &dilation);
        let (l, k): (usize, usize) = (win.shape()[1..=r].iter().product(), kernel.iter().product());
        win.reshape(&[n, l, c * k]).permute(&[0, 2, 1])
    }

    /// Adjoint of [`Tensor::unfold`]: sums columns `[n, c * kernel, windows]` into
    /// `[n, c, *size]`, as `torch.nn.functional.fold` (col2im).
    pub fn fold(&self, size: &[usize], kernel: &[usize], stride: &[usize], padding: &[(usize, usize)], dilation: &[usize]) -> Tensor {
        let r = size.len();
        assert!((1..=3).contains(&r) && self.rank() == 3, "fold of {:?} into {size:?}", self.shape());
        let (stride, dilation) = (per_axis(stride, r, 1, "stride"), per_axis(dilation, r, 1, "dilation"));
        let padding = per_axis(padding, r, (0, 0), "padding");
        let k: usize = kernel.iter().product();
        let (n, ck, l) = (self.shape()[0], self.shape()[1], self.shape()[2]);
        let c = ck / k;
        let full: Vec<usize> = (0..r).map(|d| size[d] + padding[d].0 + padding[d].1).collect();
        let fold = Fold {
            n,
            c,
            size: three(&full, 1),
            kernel: three(kernel, 1),
            stride: three(&stride, 1),
            dilation: three(&dilation, 1),
        };
        assert_eq!(fold.windows().iter().product::<usize>(), l, "{l} columns do not tile {size:?}");
        if let Some(y) = self.direct_fold(size, kernel, &stride, &padding, &dilation) {
            return y;
        }
        let cols = self.permute(&[0, 2, 1]).reshape(&[n * l, ck]);
        let mut y = cols.fold_nd(fold, [&[n, c][..], &full].concat());
        for d in 0..r {
            if padding[d] != (0, 0) {
                y = y.narrow(2 + d as isize, padding[d].0, size[d]);
            }
        }
        y
    }

    /// [`Backend::fold`](crate::backend::Backend::fold) of a tensor in its float lane, without
    /// history.
    fn fold_buffer(&self, fold: Fold, shape: &[usize]) -> Tensor {
        let buf = if self.dtype() == DType::F64 {
            wide::fold(&self.0.buf, fold)
        } else {
            self.device().0.fold(&self.0.buf, fold)
        };
        Tensor::typed_leaf(self.device(), buf, shape.to_vec(), self.dtype(), false)
    }

    /// Pads every axis, `(before, after)`, with `value` instead of zeros.
    pub fn pad_value(&self, pads: &[(usize, usize)], value: f32) -> Tensor {
        if value == 0.0 || pads.iter().all(|&p| p == (0, 0)) {
            return self.pad(pads);
        }
        // The border is the same along the axes without one: a line of each is enough.
        let one = self.shape().iter().zip(pads).map(|(&n, &p)| if p == (0, 0) { n.min(1) } else { n });
        let inside = Tensor::ones(&one.collect::<Vec<_>>(), self.device()).to_dtype(DType::I32).pad(pads);
        let border = inside.eq(&Tensor::zeros(&[], self.device()));
        let fill = Tensor::full(value, &[], self.device()).to_dtype(self.result());
        &self.pad(pads) + &fill.keep(&border)
    }

    /// Cross-correlation of `[n, c, *size]` with a `[out, c / groups, *kernel]` kernel, for 1 to 3
    /// spatial axes: `torch.nn.functional.conv1d`, `conv2d` and `conv3d`.
    pub fn conv(&self, weight: &Tensor, o: &ConvOptions) -> Tensor {
        self.same_device(weight);
        if let Some(y) = self.conv_whole(weight, o) {
            return y;
        }
        if let Some((x, weight, dtype)) = self.float_pair(weight) {
            return x.conv(&weight, o).to_dtype(dtype);
        }
        let r = self.spatial("conv");
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let groups = o.groups.max(1);
        let out = weight.shape()[0];
        assert!(
            weight.rank() == r + 2 && weight.shape()[1] * groups == c && out.is_multiple_of(groups),
            "conv of {:?} with {:?} in {groups} groups",
            self.shape(),
            weight.shape()
        );
        let kernel = weight.shape()[2..].to_vec();
        let stride = per_axis(&o.stride, r, 1, "stride");
        let dilation = per_axis(&o.dilation, r, 1, "dilation");
        let padding = per_axis(&o.padding, r, (0, 0), "padding");
        let whole = Convolution {
            n,
            c,
            out,
            groups,
            size: three(&self.shape()[2..], 1),
            kernel: three(&kernel, 1),
            stride: three(&stride, 1),
            dilation: three(&dilation, 1),
            padding: three_of(&padding, (0, 0)),
        };
        if let Some(y) = self.convolution(weight, whole, r) {
            return y;
        }
        let depthwise = groups == c && out == c && self.dtype() == DType::F32;
        if r == 3 && !depthwise {
            return self.conv_slices(weight, &whole);
        }
        let mut pads = vec![(0, 0); 2];
        pads.extend(&padding);
        let x = self.pad(&pads);
        // The CPU has a faster way without dilation, for which GPUs would only copy more.
        let spread = kernel.iter().zip(&dilation).all(|(&k, &d)| k == 3 && d > 1) && stride.iter().all(|&s| s == 1);
        if spread && r == 2 && groups == 1 && self.device().0.host(&self.0.buf).is_some() {
            return x.conv_phases(weight, [dilation[0], dilation[1]]);
        }
        let plain = groups == 1 && dilation.iter().all(|&d| d == 1);
        if plain && r == 1 {
            let x = x.reshape(&[n, c, 1, x.shape()[2]]);
            let w = weight.reshape(&[out, c, 1, kernel[0]]);
            let y = x.conv2d(&w, stride[0], 0);
            return y.reshape(&[n, out, y.shape()[3]]);
        }
        if plain && r == 2 && stride[0] == stride[1] {
            return x.conv2d(weight, stride[0], 0);
        }
        if depthwise && let Some(y) = x.depthwise(weight, &kernel, &stride, &dilation) {
            return y;
        }
        if let Some(y) = x.convolve(weight, &stride, &dilation, groups) {
            return y;
        }
        let win = x.windows_nd(&kernel, &stride, &dilation);
        let windows: Vec<usize> = win.shape()[1..=r].to_vec();
        let (l, k): (usize, usize) = (windows.iter().product(), kernel.iter().product());
        let rows = n * l;
        let y = if groups == 1 {
            win.reshape(&[rows, c * k]).mm(&weight.reshape(&[out, c * k]), false, true)
        } else if groups == c && out == c {
            // Pass: one kernel per channel.
            (&win.reshape(&[rows, c, k]) * &weight.reshape(&[c, k])).sum_axis(-1).reshape(&[rows, c])
        } else {
            let (cg, og) = (c / groups, out / groups);
            let cols = win.reshape(&[rows, groups, cg * k]).permute(&[1, 0, 2]);
            let w = weight.reshape(&[groups, og, cg * k]);
            cols.mm(&w, false, true).permute(&[1, 0, 2]).reshape(&[rows, out])
        };
        let mut shape = vec![n];
        shape.extend(&windows);
        shape.push(out);
        let mut axes = vec![0, r + 1];
        axes.extend(1..=r);
        y.reshape(&shape).permute(&axes)
    }

    /// A convolution over three axes as one over the last two, where the taps along the first one are
    /// more channels: it copies the image that many times, and not all of its windows.
    fn conv_slices(&self, weight: &Tensor, c: &Convolution) -> Tensor {
        let ([_, h, w], [k0, kh, kw]) = (c.size, c.kernel);
        let x = self.pad(&[(0, 0), (0, 0), c.padding[0], (0, 0), (0, 0)]);
        let deep = x.shape()[2];
        // Every slice with those that its taps reach: `[n, l0, c, k0, h, w]`.
        let fold = Fold {
            n: c.n,
            c: c.c,
            size: [deep, h, w],
            kernel: [k0, 1, 1],
            stride: [c.stride[0], 1, 1],
            dilation: [c.dilation[0], 1, 1],
        };
        let span = c.dilation[0] * (k0 - 1) + 1;
        assert!(c.stride[0] > 0 && span <= deep, "kernel of {k0} slices on {deep}");
        let l0 = fold.windows()[0];
        let area = h * w;
        let view = View {
            offset: 0,
            sizes: vec![c.n, l0, c.c, k0, h, w],
            strides: vec![c.c * deep * area, c.stride[0] * area, deep * area, c.dilation[0] * area, w, 1],
        };
        // Back, only the taps of the depth land on each pixel.
        let windows = x.gather_rule::<TWICE>(view, move |x, g| {
            let g = g.permute(&[0, 1, 4, 5, 2, 3]);
            if NO_GRAD.get() { g.fold_buffer(fold, x.shape()) } else { g.fold_nd(fold, x.shape().to_vec()) }
        });
        let o = ConvOptions::default().stride(&c.stride[1..]).dilation(&c.dilation[1..]).groups(c.groups);
        let o = ConvOptions { padding: c.padding[1..].to_vec(), ..o };
        let weight = weight.reshape(&[c.out, c.c / c.groups * k0, kh, kw]);
        let y = windows.reshape(&[c.n * l0, c.c * k0, h, w]).conv(&weight, &o);
        let (lh, lw) = (y.shape()[2], y.shape()[3]);
        y.reshape(&[c.n, l0, c.out, lh, lw]).permute(&[0, 2, 1, 3, 4])
    }

    /// A convolution of two axes with dilation as one without it: pixels at the same position modulo
    /// the dilation make images of their own.
    fn conv_phases(&self, weight: &Tensor, [dh, dw]: [usize; 2]) -> Tensor {
        let [n, c, h, w] = [0, 1, 2, 3].map(|d| self.shape()[d]);
        let (th, tw) = (h.div_ceil(dh), w.div_ceil(dw));
        let x = self.pad(&[(0, 0), (0, 0), (0, th * dh - h), (0, tw * dw - w)]);
        let x = x.reshape(&[n, c, th, dh, tw, dw]).permute(&[0, 3, 5, 1, 2, 4]);
        let y = x.reshape(&[n * dh * dw, c, th, tw]).conv2d(weight, 1, 0);
        let [_, out, lh, lw] = [0, 1, 2, 3].map(|d| y.shape()[d]);
        let y = y.reshape(&[n, dh, dw, out, lh, lw]).permute(&[0, 3, 4, 1, 5, 2]);
        let taps = [weight.shape()[2], weight.shape()[3]];
        y.reshape(&[n, out, lh * dh, lw * dw])
            .narrow(2, 0, h - dh * (taps[0] - 1))
            .narrow(3, 0, w - dw * (taps[1] - 1))
    }

    /// A convolution over `r` axes in one pass of the backend, padding included, with its gradients.
    /// `None` if it has none for this one, or if products are in half precision.
    pub(super) fn convolution(&self, weight: &Tensor, c: Convolution, r: usize) -> Option<Tensor> {
        let single = self.dtype() == DType::F32 && weight.dtype() == DType::F32;
        let windows = c.windows().filter(|_| single && autocast::active(self.device()).is_none())?;
        let buf = self.device().0.convolution(&self.0.buf, &weight.0.buf, &c, Pass::Forward)?;
        let shape = [&[c.n, c.out][..], &windows[3 - r..]].concat();
        let work = c.work();
        crate::profile::work(work[0], work[1]);
        Some(Tensor::second(buf, shape, &[self, weight], move |x, _, g| {
            if !NO_GRAD.get() {
                return conv_grad::gradients(x, g, &conv_grad::options(&c, g.rank()));
            }
            let g = g.to_dtype(DType::F32);
            vec![
                x[0].0.requires_grad.then(|| g.convolution_pass(&x[1], &c, Pass::InputGrad, x[0].shape())),
                x[1].0.requires_grad.then(|| g.convolution_pass(&x[0], &c, Pass::WeightGrad, x[1].shape())),
            ]
        }))
    }

    /// One pass of a convolution that the backend has, without history.
    fn convolution_pass(&self, other: &Tensor, c: &Convolution, pass: Pass, shape: &[usize]) -> Tensor {
        let buf = self.device().0.convolution(&self.0.buf, &other.0.buf, c, pass);
        let work = c.work();
        crate::profile::work(work[0], work[1]);
        Tensor::leaf(self.device(), buf.expect("a backend that convolves has all the passes"), shape.to_vec(), false)
    }

    /// A pass of a convolution in `F32` by [`Backend::conv`]: libraries of the device, and its matrix
    /// units if TF32 is on.
    ///
    /// [`Backend::conv`]: crate::backend::Backend::conv
    fn library_pass(&self, other: &Tensor, c: &Convolution, pass: Pass) -> Option<Buf> {
        self.device().0.conv(&self.0.buf, &other.0.buf, [DType::F32; 2], c, pass)
    }

    /// [`Tensor::convolution_pass`], by a library where that is faster.
    fn fastest_pass(&self, other: &Tensor, c: &Convolution, pass: Pass, shape: &[usize]) -> Tensor {
        let Some(buf) = self.library_pass(other, c, pass) else {
            return self.convolution_pass(other, c, pass, shape);
        };
        let work = c.work();
        crate::profile::work(work[0], work[1]);
        Tensor::leaf(self.device(), buf, shape.to_vec(), false)
    }

    /// Pass convolution of the padded `[n, c, *size]` by `[c, 1, *kernel]` in one pass of the
    /// backend, with its gradients; `None` if the backend has no such pass.
    fn depthwise(&self, weight: &Tensor, kernel: &[usize], stride: &[usize], dilation: &[usize]) -> Option<Tensor> {
        let (n, c) = (self.shape()[0], self.shape()[1]);
        for (d, &size) in self.shape()[2..].iter().enumerate() {
            let span = dilation[d] * (kernel[d] - 1) + 1;
            assert!(stride[d] > 0 && kernel[d] > 0 && span <= size, "depthwise window {kernel:?} on {:?}", self.shape());
        }
        let f = Fold {
            n,
            c,
            size: three(&self.shape()[2..], 1),
            kernel: three(kernel, 1),
            stride: three(stride, 1),
            dilation: three(dilation, 1),
        };
        let buf = self.device().0.depthwise(&self.0.buf, &weight.0.buf, f, Pass::Forward)?;
        let r = kernel.len();
        let shape = [&[n, c][..], &f.windows()[3 - r..]].concat();
        let results = shape.iter().product::<usize>();
        // Each gradient takes as much as the convolution.
        let work = [2 * results * (weight.len() / c), 4 * (self.len() + weight.len() + results)];
        crate::profile::work(work[0], work[1]);
        Some(Tensor::second(buf, shape, &[self, weight], move |x, _, g| {
            if !NO_GRAD.get() {
                let i = 5 - g.rank();
                let o = ConvOptions::default().stride(&f.stride[i..]).dilation(&f.dilation[i..]).groups(f.c);
                return conv_grad::gradients(x, g, &o);
            }
            let g = g.to_dtype(DType::F32);
            let pass = |t: &Tensor, p: Pass, like: &Tensor| {
                let buf = g.device().0.depthwise(&g.0.buf, &t.0.buf, f, p);
                crate::profile::work(work[0], work[1]);
                Tensor::leaf(g.device(), buf.expect("depthwise gradient"), like.shape().to_vec(), false)
            };
            vec![
                x[0].0.requires_grad.then(|| pass(&x[1], Pass::InputGrad, &x[0])),
                x[1].0.requires_grad.then(|| pass(&x[0], Pass::WeightGrad, &x[1])),
            ]
        }))
    }

    /// Convolution of the padded `[n, c, *size]` in groups in one pass of the backend, with its
    /// gradients; `None` if the backend has no such pass.
    fn convolve(&self, weight: &Tensor, stride: &[usize], dilation: &[usize], groups: usize) -> Option<Tensor> {
        let (n, c, out) = (self.shape()[0], self.shape()[1], weight.shape()[0]);
        let kernel = &weight.shape()[2..];
        let fits = (0..kernel.len()).all(|d| {
            stride[d] > 0 && kernel[d] > 0 && dilation[d] * (kernel[d] - 1) < self.shape()[2 + d]
        });
        // The windows report what does not fit.
        if self.dtype() != DType::F32 || self.is_empty() || weight.is_empty() || !fits {
            return None;
        }
        let f = Fold {
            n,
            c,
            size: three(&self.shape()[2..], 1),
            kernel: three(kernel, 1),
            stride: three(stride, 1),
            dilation: three(dilation, 1),
        };
        let buf = self.device().0.convolve(&self.0.buf, &weight.0.buf, f, [out, groups], Pass::Forward)?;
        let shape = [&[n, out][..], &f.windows()[3 - kernel.len()..]].concat();
        let results = shape.iter().product::<usize>();
        // Each gradient takes as much as the convolution.
        let work = [2 * results * (weight.len() / out), 4 * (self.len() + weight.len() + results)];
        crate::profile::work(work[0], work[1]);
        Some(Tensor::second(buf, shape, &[self, weight], move |x, _, g| {
            if !NO_GRAD.get() {
                let i = 5 - g.rank();
                let o = ConvOptions::default().stride(&f.stride[i..]).dilation(&f.dilation[i..]).groups(groups);
                return conv_grad::gradients(x, g, &o);
            }
            let g = g.to_dtype(DType::F32);
            let pass = |t: &Tensor, p: Pass, like: &Tensor| {
                let buf = g.device().0.convolve(&g.0.buf, &t.0.buf, f, [out, groups], p)?;
                crate::profile::work(work[0], work[1]);
                Some(Tensor::leaf(g.device(), buf, like.shape().to_vec(), false))
            };
            // The gradient of the copied windows, `[groups, rows, channels]`, for a pass that the
            // backend does not have.
            let (l, k): (usize, usize) = (f.windows().iter().product(), f.kernel.iter().product());
            let (cg, og) = (c / groups, out / groups);
            let rows = || g.reshape(&[n, groups, og, l]).permute(&[1, 0, 3, 2]).reshape(&[groups, n * l, og]);
            vec![
                x[0].0.requires_grad.then(|| {
                    pass(&x[1], Pass::InputGrad, &x[0]).unwrap_or_else(|| {
                        let cols = rows().mm(&x[1].detach().reshape(&[groups, og, cg * k]), false, false);
                        let cols = cols.permute(&[1, 0, 2]).reshape(&[n * l, c * k]);
                        cols.fold_buffer(f, x[0].shape())
                    })
                }),
                x[1].0.requires_grad.then(|| {
                    pass(&x[0], Pass::WeightGrad, &x[1]).expect("a backend that convolves must have the kernel gradient")
                }),
            ]
        }))
    }

    /// Transposed convolution of `[n, c, *size]` with a `[c, out / groups, *kernel]` kernel: the
    /// gradient of [`Tensor::conv`] with respect to its input, as `conv_transpose1d` to `3d`.
    pub fn conv_transpose(&self, weight: &Tensor, o: &ConvOptions) -> Tensor {
        self.same_device(weight);
        if let Some((x, weight, dtype)) = self.float_pair(weight) {
            return x.conv_transpose(&weight, o).to_dtype(dtype);
        }
        let r = self.spatial("conv_transpose");
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let groups = o.groups.max(1);
        assert!(
            weight.rank() == r + 2 && weight.shape()[0] == c && c % groups == 0,
            "conv_transpose of {:?} with {:?} in {groups} groups",
            self.shape(),
            weight.shape()
        );
        let out = weight.shape()[1] * groups;
        let kernel = weight.shape()[2..].to_vec();
        let stride = per_axis(&o.stride, r, 1, "stride");
        let dilation = per_axis(&o.dilation, r, 1, "dilation");
        let padding = per_axis(&o.padding, r, (0, 0), "padding");
        let extra = per_axis(&o.output_padding, r, 0, "output_padding");
        let size = &self.shape()[2..];
        let full: Vec<usize> = (0..r)
            .map(|d| {
                (size[d] - 1) * stride[d] + dilation[d] * (kernel[d] - 1) + 1
            })
            .collect();
        if let Some(y) = self.transposed(weight, [&stride, &dilation], &padding, &extra, groups) {
            return y;
        }
        let (s, k): (usize, usize) = (size.iter().product(), kernel.iter().product());
        let mut axes = vec![0];
        axes.extend(2..r + 2);
        axes.push(1);
        let cols = self.permute(&axes).reshape(&[n * s, c]);
        let m = if groups == 1 {
            cols.mm(&weight.reshape(&[c, out * k]), false, false)
        } else {
            let (cg, og) = (c / groups, out / groups);
            let w = weight.reshape(&[groups, cg, og * k]);
            let cols = cols.reshape(&[n * s, groups, cg]).permute(&[1, 0, 2]);
            cols.mm(&w, false, false).permute(&[1, 0, 2]).reshape(&[n * s, out * k])
        };
        let fold = Fold {
            n,
            c: out,
            size: three(&full, 1),
            kernel: three(&kernel, 1),
            stride: three(&stride, 1),
            dilation: three(&dilation, 1),
        };
        let mut shape = vec![n, out];
        shape.extend(&full);
        let mut y = m.fold_nd(fold, shape);
        // What the output padding adds takes from the cut at the end first, and is 0 past it.
        let mut zeros = vec![(0, 0); r + 2];
        for d in 0..r {
            let (b, e) = padding[d];
            assert!(b + e < full[d] + extra[d], "padding {padding:?} removes the whole output");
            let end = full[d] - e.saturating_sub(extra[d]);
            let start = b.min(end);
            if start > 0 || end < full[d] {
                y = y.narrow(2 + d as isize, start, end - start);
            }
            zeros[2 + d].1 = full[d] + extra[d] - b - e - (end - start);
        }
        if zeros.iter().any(|z| z.1 > 0) { y.pad(&zeros) } else { y }
    }

    /// [`Tensor::conv_transpose`] as the gradient that it is, in one pass of the backend. Its own
    /// gradients are the other two passes.
    fn transposed(
        &self,
        weight: &Tensor,
        [stride, dilation]: [&[usize]; 2],
        padding: &[(usize, usize)],
        extra: &[usize],
        groups: usize,
    ) -> Option<Tensor> {
        let r = stride.len();
        let (n, out, kernel) = (self.shape()[0], weight.shape()[1] * groups, &weight.shape()[2..]);
        let mut size = Vec::new();
        for d in 0..r {
            let full = (self.shape()[2 + d].checked_sub(1)?) * stride[d] + dilation[d] * (kernel[d] - 1) + 1 + extra[d];
            size.push(full.checked_sub(padding[d].0 + padding[d].1).filter(|&s| s > 0)?);
        }
        let c = Convolution {
            n,
            c: out,
            out: self.shape()[1],
            groups,
            size: three(&size, 1),
            kernel: three(kernel, 1),
            stride: three(stride, 1),
            dilation: three(dilation, 1),
            padding: three_of(padding, (0, 0)),
        };
        let single = self.dtype() == DType::F32 && weight.dtype() == DType::F32;
        if !single || autocast::active(self.device()).is_some() || c.windows() != Some(three(&self.shape()[2..], 1)) {
            return None;
        }
        let buf = self.library_pass(weight, &c, Pass::InputGrad);
        let buf = buf.or_else(|| self.device().0.convolution(&self.0.buf, &weight.0.buf, &c, Pass::InputGrad))?;
        let work = c.work();
        crate::profile::work(work[0], work[1]);
        let shape = [&[n, out][..], &size].concat();
        Some(Tensor::second(buf, shape, &[self, weight], move |x, _, g| {
            if !NO_GRAD.get() {
                let o = conv_grad::options(&c, g.rank());
                return vec![
                    x[0].is_tracked().then(|| g.conv(&x[1], &o)),
                    x[1].is_tracked().then(|| g.weight_pass(&x[0], &x[1].shape()[2..], &o)),
                ];
            }
            let g = g.to_dtype(DType::F32);
            vec![
                x[0].0.requires_grad.then(|| g.fastest_pass(&x[1], &c, Pass::Forward, x[0].shape())),
                x[1].0.requires_grad.then(|| x[0].detach().fastest_pass(&g, &c, Pass::WeightGrad, x[1].shape())),
            ]
        }))
    }

    fn pool_geometry(&self, o: &PoolOptions) -> Pool {
        self.spatial("pooling");
        Pool::new(&self.shape()[2..], o)
    }

    /// Windows reduced by `f` over their elements: `[n, c, *windows]`.
    fn pool(&self, x: &Tensor, kernel: &[usize], stride: &[usize], dilation: &[usize], f: impl Fn(&Tensor) -> Tensor) -> Tensor {
        let r = kernel.len();
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let win = x.windows_nd(kernel, stride, dilation);
        let windows = win.shape()[1..=r].to_vec();
        let l: usize = windows.iter().product();
        let y = f(&win.reshape(&[n * l * c, kernel.iter().product()]));
        let mut shape = vec![n];
        shape.extend(&windows);
        shape.push(c);
        let mut axes = vec![0, r + 1];
        axes.extend(1..=r);
        y.reshape(&shape).permute(&axes)
    }

    /// Max pooling of `[n, c, *size]` over 1 to 3 spatial axes. Padding never wins. Elements tied
    /// for the maximum share the gradient evenly.
    pub fn max_pool(&self, o: &PoolOptions) -> Tensor {
        if self.dtype() != self.float_lane() {
            return self.as_float(|x| x.max_pool(o));
        }
        let p = self.pool_geometry(o);
        let pads = p.pads();
        let (k, s) = (&p.kernel, &p.stride);
        let square = k.len() == 2 && k[0] == k[1] && s[0] == s[1];
        if pads.iter().all(|&p| p == (0, 0)) && square && p.dilation.iter().all(|&d| d == 1) {
            return self.max_pool2d(k[0], s[0]);
        }
        if let Some(y) = self.max_direct(&p) {
            return y;
        }
        let x = self.pad_value(&pads, f32::NEG_INFINITY);
        if square && p.dilation.iter().all(|&d| d == 1) {
            return x.max_pool2d(k[0], s[0]);
        }
        // One axis is an image of one row.
        let apart = p.dilation.iter().any(|&d| d != 1) || s.iter().any(|&d| d != s[0]);
        let size = &x.shape()[2..];
        if let (false, [.., w], [.., kw]) = (apart || k.len() > 2 || x.is_empty(), size, &k[..])
            && k.iter().zip(size).all(|(k, n)| k <= n)
        {
            let [h, kh] = if k.len() == 2 { [size[0], k[0]] } else { [1, 1] };
            let w = Windows { n: x.shape()[0] * x.shape()[1], c: 1, h, w: *w, kh, kw: *kw, stride: s[0] };
            let rows = if k.len() == 2 { vec![w.lh()] } else { vec![] };
            let shape = [&x.shape()[..2], &rows, &[w.lw()]].concat();
            if let Some(y) = x.max_windows(w, shape) {
                return y;
            }
        }
        self.pool(&x, k, s, &p.dilation, |w| w.maximum_along::<false, true>(-1))
    }

    /// Max pooling and, as `I32`, the position of each maximum in its `[n, c]` plane, flattened:
    /// PyTorch's `return_indices=True`. Ties take the first position.
    pub fn max_pool_with_indices(&self, o: &PoolOptions) -> (Tensor, Tensor) {
        let p = self.pool_geometry(o);
        let (kernel, stride, dilation, pads) = (&p.kernel, &p.stride, &p.dilation, p.pads());
        let r = kernel.len();
        if let Some(both) = self.max_with_positions(&p) {
            return both;
        }
        if let Some(at) = self.max_positions(&p) {
            let (planes, plane) = (self.shape()[0] * self.shape()[1], numel(&self.shape()[2..]));
            let y = self.reshape(&[planes, plane]).take_along_axis(-1, &at.reshape(&[planes, at.len() / planes]));
            return (y.reshape(at.shape()), at);
        }
        let x = self.to_float().pad_value(&pads, f32::NEG_INFINITY);
        let win = x.windows_nd(kernel, stride, dilation);
        let windows = win.shape()[1..=r].to_vec();
        let k: usize = kernel.iter().product();
        let win = win.reshape(&[win.len() / k, k]);
        let best = win.argmax_axis(-1);
        let values = if win.0.requires_grad { win.take_along_axis(-1, &best) } else { win.max_axis(-1) };
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let mut shape = vec![n];
        shape.extend(&windows);
        shape.push(c);
        let mut axes = vec![0, r + 1];
        axes.extend(1..=r);
        let (starts, offsets) = p.positions(&self.shape()[2..], &windows, self.device());
        let index = &offsets.take_axis(0, &best).reshape(&shape) + &starts;
        (values.reshape(&shape).permute(&axes).to_dtype(self.dtype()), index.permute(&axes))
    }

    /// The positions of [`Tensor::max_pool_with_indices`] in one pass, over one or two axes.
    fn max_positions(&self, p: &Pool) -> Option<Tensor> {
        let (params, shape) = self.pooled_params(p)?;
        let device = &self.device().0;
        let buf = device.custom(crate::backend::window::arg(), &[&self.0.buf], &params, numel(&shape))?;
        Some(Tensor::typed_leaf(self.device(), buf, shape, DType::I32, false))
    }

    /// The same with the values, where nothing tracks gradients.
    fn max_with_positions(&self, p: &Pool) -> Option<(Tensor, Tensor)> {
        if self.0.requires_grad {
            return None;
        }
        let (params, shape) = self.pooled_params(p)?;
        let [y, at] = self.device().0.max_positions(&self.0.buf, &params, numel(&shape))?;
        let y = Tensor::leaf(self.device(), y, shape.clone(), false);
        Some((y, Tensor::typed_leaf(self.device(), at, shape, DType::I32, false)))
    }

    /// Max pooling on a GPU that skips the padding instead of writing it, where nothing tracks
    /// gradients. A window of many values that overlaps the next goes down, and then across what
    /// that left.
    fn max_direct(&self, p: &Pool) -> Option<Tensor> {
        if self.0.requires_grad || self.device().0.host(&self.0.buf).is_some() {
            return None;
        }
        let (params, shape) = self.pooled_params(p)?;
        let run = |x: &Buf, params: [u32; 12], len: usize| {
            self.device().0.custom(crate::backend::window::max(), &[x], &params, len)
        };
        let [h, w, kh, kw, sh, sw, dh, dw, ph, pw, lh, lw] = params;
        let len = numel(&shape);
        // Vulkan has a pass for both, which gives several lines at a time.
        let whole = self.device().id().starts_with("gpu") && kh * kw <= 36 && dh == 1;
        let buf = if kh.min(kw) > 1 && kh * kw >= 16 && sh == 1 && !whole {
            let lines = len / lw as usize * w as usize;
            let down = run(&self.0.buf, [h, w, kh, 1, sh, 1, dh, 1, ph, 0, lh, w], lines)?;
            run(&down, [lh, w, 1, kw, 1, sw, 1, dw, 0, pw, lh, lw], len)?
        } else {
            run(&self.0.buf, params, len)?
        };
        Some(Tensor::leaf(self.device(), buf, shape, false))
    }

    /// What the kernels of `native/window.c` ask for, and the shape of the result, for `F32` over one
    /// or two axes. A window that only sees padding has none.
    fn pooled_params(&self, p: &Pool) -> Option<([u32; 12], Vec<usize>)> {
        let (size, r) = (&self.shape()[2..], p.kernel.len());
        if self.dtype() != DType::F32 || r > 2 || self.is_empty() || u32::try_from(self.len()).is_err() {
            return None;
        }
        let pads = p.pads();
        let mut windows = vec![];
        for d in 0..r {
            let ((b, e), k, s, step) = (pads[2 + d], p.kernel[d], p.stride[d], p.dilation[d]);
            let l = (size[d] + b + e).checked_sub(step * (k - 1) + 1)? / s + 1;
            // A window that only sees padding has no position.
            let sees = |l: usize| (0..k).any(|t| (b..b + size[d]).contains(&(l * s + t * step)));
            if !(0..l).all(sees) {
                return None;
            }
            windows.push(l);
        }
        let two = |v: &[usize], fill: usize| three(v, fill)[1..].iter().map(|&v| v as u32).collect::<Vec<_>>();
        let before: Vec<usize> = pads[2..].iter().map(|p| p.0).collect();
        let lists = [(size, 1), (&p.kernel, 1), (&p.stride, 1), (&p.dilation, 1), (&before, 0), (&windows, 1)];
        let params: Vec<u32> = lists.iter().flat_map(|&(v, fill)| two(v, fill)).collect();
        Some((params.try_into().ok()?, [&self.shape()[..2], &windows].concat()))
    }

    /// Inverse of [`Tensor::max_pool_with_indices`]: every value of `[n, c, *windows]` written at
    /// its position `indices` (`I32`, flattened within its `[n, c]` plane) of a zero tensor
    /// `[n, c, *size]`, as `max_unpool1d` to `3d`. Where positions repeat, the last value wins.
    pub fn max_unpool(&self, indices: &Tensor, size: &[usize]) -> Tensor {
        assert!(
            indices.shape() == self.shape() && self.rank() == size.len() + 2,
            "max_unpool of {:?} with indices {:?} into {size:?}",
            self.shape(),
            indices.shape()
        );
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let plane: usize = size.iter().product();
        let shape = [&[n, c][..], size].concat();
        let mut indices = indices.to_device(self.device()).to_dtype(DType::I32);
        let on_host = self.device().0.host(&self.0.buf).is_some();
        if on_host && !self.is_empty() {
            indices = indices.in_range(&[plane], || format!("planes of {size:?}"));
        }
        if !self.is_empty() && matches!(self.dtype(), DType::F32 | DType::I32) && !self.0.requires_grad
            && let (Ok(plane), Ok(_)) = (u32::try_from(plane), u32::try_from(n * c * plane))
        {
            let params = [(self.len() / (n * c)) as u32, plane];
            let unpool = crate::backend::window::unpool();
            if let Some(buf) = self.device().0.custom(unpool, &[&indices.0.buf, &self.0.buf], &params, numel(&shape)) {
                return Tensor::typed_leaf(self.device(), buf, shape, self.dtype(), false);
            }
        }
        let y = Tensor::zeros(&shape, self.device()).to_dtype(self.result());
        if self.is_empty() {
            return y;
        }
        if !on_host {
            indices = indices.in_range(&[plane], || format!("planes of {size:?}"));
        }
        let lines = [n * c, self.len() / (n * c)];
        // A GPU has too few planes for an item each to write its own: 55 ms instead of 41 for 1024
        // of them on a Radeon 880M.
        if !on_host {
            let pos = &indices.reshape(&lines) + &self.plane_starts(plane);
            let (pos, rows) = (Index::from(pos), n * c * plane);
            let words = matches!(self.dtype(), DType::F32 | DType::I32) && y.dtype() == self.dtype();
            if words && !self.0.requires_grad {
                let from = pos.last_writer(self.device(), rows);
                let (params, bufs) = ([rows as u32, self.len() as u32], [&from.0.buf, &self.0.buf]);
                let land = crate::backend::window::land();
                if let Some(buf) = self.device().0.custom(land, &bufs, &params, rows) {
                    return Tensor::typed_leaf(self.device(), buf, y.shape().to_vec(), self.dtype(), false);
                }
            }
            return y.put_at(&pos, self, false);
        }
        let y = y.reshape(&[n * c, plane]).scatter_along_axis(1, &indices.reshape(&lines), &self.reshape(&lines), false);
        y.reshape(&[&[n, c][..], size].concat()).to_dtype(self.result())
    }

    /// Average pooling. With `count_include_pad` the explicit padding counts in the divisor; the
    /// extra padding of `ceil_mode` never does.
    pub fn avg_pool(&self, o: &PoolOptions) -> Tensor {
        if self.dtype() != self.float_lane() {
            return self.as_float(|x| x.avg_pool(o));
        }
        let p = self.pool_geometry(o);
        let (kernel, stride, dilation, pads) = (&p.kernel, &p.stride, &p.dilation, p.pads());
        let bare = pads.iter().all(|&p| p == (0, 0));
        let scale = 1.0 / kernel.iter().product::<usize>() as f64;
        // The divisor is a product of one count for each axis, so it goes in the same pass: as the factor if
        // every window counts whole, or in the weights.
        let counts: Vec<Vec<usize>> =
            (0..kernel.len()).map(|d| p.counted(self.shape()[2 + d], d, o.count_include_pad)).collect();
        let whole = counts.iter().zip(kernel).all(|(c, k)| c.iter().all(|n| n == k));
        let taps = |d: usize| {
            let mut t = p.taps(self.shape()[2 + d], d);
            if !whole {
                for (w, &n) in t.weights.chunks_mut(t.taps).zip(&counts[d]) {
                    w.iter_mut().for_each(|w| *w /= n as f32);
                }
            }
            t
        };
        // A window without an element that counts is 0 / 0, which no weights give.
        let some = counts.iter().flatten().all(|&n| n > 0);
        let direct = some.then(|| self.by_axes(kernel.len(), taps, if whole { scale as f32 } else { 1.0 }));
        if let Some(y) = direct.flatten() {
            return y;
        }
        let sums = self.pool(&self.pad(&pads), kernel, stride, dilation, |w| w.sum_axis(-1));
        if bare {
            return sums.mul_f64(scale);
        }
        // Elements that count, as an image of one channel: the input, plus the explicit padding
        // with `count_include_pad`; the extra of `ceil_mode` is zeros either way.
        let (mut shape, mut zeros) = (vec![1, 1], vec![(0, 0); 2]);
        for (d, (&(b, e), &x)) in p.padding.iter().zip(&p.extra).enumerate() {
            let n = self.shape()[2 + d];
            if o.count_include_pad {
                shape.push(n + b + e);
                zeros.push((0, x));
            } else {
                shape.push(n);
                zeros.push((b, e + x));
            }
        }
        let count = Tensor::ones(&shape, self.device()).pad(&zeros);
        let divisor = count.pool(&count, kernel, stride, dilation, |w| w.sum_axis(-1));
        &sums / &divisor
    }
}
