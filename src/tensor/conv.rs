//! Convolutions and pooling over 1 to 3 spatial axes.
//!
//! Everything is built on sliding windows: a strided view of the input whose gradient is
//! [`Backend::fold`](crate::backend::Backend::fold). 2-D convolutions without groups or dilation
//! use the fused [`Tensor::conv2d`] path, and 1-D ones run as 2-D ones of height 1.

use super::*;
use crate::backend::{Depthwise, Fold};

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
    /// Transposed convolution only: extra size at the end of each axis, below the stride.
    pub output_padding: Vec<usize>,
}

impl ConvOptions {
    pub fn stride(mut self, s: &[usize]) -> Self {
        self.stride = s.to_vec();
        self
    }
    /// The same padding on both sides of every axis listed.
    pub fn padding(mut self, p: &[usize]) -> Self {
        self.padding = p.iter().map(|&p| (p, p)).collect();
        self
    }
    pub fn dilation(mut self, d: &[usize]) -> Self {
        self.dilation = d.to_vec();
        self
    }
    pub fn groups(mut self, g: usize) -> Self {
        self.groups = g;
        self
    }
    pub fn output_padding(mut self, p: &[usize]) -> Self {
        self.output_padding = p.to_vec();
        self
    }
}

/// Options of the pooling functions. [`PoolOptions::new`] sets the stride to the kernel size, as
/// PyTorch does.
#[derive(Clone, Debug, Default)]
pub struct PoolOptions {
    pub kernel: Vec<usize>,
    pub stride: Vec<usize>,
    pub padding: Vec<(usize, usize)>,
    pub dilation: Vec<usize>,
    /// Rounds the number of windows up: the last one may then run past the end.
    pub ceil_mode: bool,
    /// Average pooling only: whether padded elements count in the divisor.
    pub count_include_pad: bool,
}

impl PoolOptions {
    pub fn new(kernel: &[usize]) -> Self {
        PoolOptions {
            kernel: kernel.to_vec(),
            stride: kernel.to_vec(),
            ..Default::default()
        }
    }
    pub fn stride(mut self, s: &[usize]) -> Self {
        self.stride = s.to_vec();
        self
    }
    pub fn padding(mut self, p: &[usize]) -> Self {
        self.padding = p.iter().map(|&p| (p, p)).collect();
        self
    }
    pub fn dilation(mut self, d: &[usize]) -> Self {
        self.dilation = d.to_vec();
        self
    }
    pub fn ceil_mode(mut self, on: bool) -> Self {
        self.ceil_mode = on;
        self
    }
    pub fn count_include_pad(mut self, on: bool) -> Self {
        self.count_include_pad = on;
        self
    }
}

/// [`PoolOptions`] resolved per spatial axis.
struct Pool {
    kernel: Vec<usize>,
    stride: Vec<usize>,
    dilation: Vec<usize>,
    padding: Vec<(usize, usize)>,
    /// End padding that `ceil_mode` adds, never counted in averages.
    extra: Vec<usize>,
}

impl Pool {
    /// Padding of every axis of `[n, c, ...]`, the extra included.
    fn pads(&self) -> Vec<(usize, usize)> {
        let mut pads = vec![(0, 0); 2];
        pads.extend(self.padding.iter().zip(&self.extra).map(|(&(b, e), &x)| (b, e + x)));
        pads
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
fn three(v: &[usize], fill: usize) -> [usize; 3] {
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
        let mut indices = indices.to_vec_i32();
        for (k, index) in indices.iter_mut().enumerate() {
            let mut p = *index as usize;
            if column {
                let mut rest = p;
                p = 0;
                for &len in size.iter().rev() {
                    p = p * len + rest % len;
                    rest /= len;
                }
            }
            *index = i32::try_from(k / per_plane * plane + p).unwrap();
        }
        let indices = Tensor::from_i32(indices, y.shape(), self.device());
        (y, indices)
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
        self.gather(view, move |x, g| {
            let buf = g.device().0.fold(&g.contiguous_f32().0.buf, fold);
            Tensor::leaf(g.device(), buf, x.shape().to_vec(), false)
        })
    }

    /// Adjoint of [`Tensor::windows_nd`]: sums `[n, *windows, c, *kernel]` back into an image.
    fn fold_nd(&self, fold: Fold, shape: Vec<usize>) -> Tensor {
        assert_eq!(self.len(), fold.unfolded_len(), "fold of {:?} into {shape:?}", self.shape());
        let x = self.to_dtype(DType::F32);
        let buf = x.device().0.fold(&x.0.buf, fold);
        let r = shape.len() - 2;
        let [k0, k1, k2] = fold.kernel;
        let (kernel, stride, dilation) = (
            [k0, k1, k2][3 - r..].to_vec(),
            fold.stride[3 - r..].to_vec(),
            fold.dilation[3 - r..].to_vec(),
        );
        let unfolded = x.shape().to_vec();
        Tensor::op(buf, shape, &[&x], move |_, _, g| {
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
        let cols = self.permute(&[0, 2, 1]).reshape(&[n * l, ck]);
        let mut y = cols.fold_nd(fold, [&[n, c][..], &full].concat());
        for d in 0..r {
            if padding[d] != (0, 0) {
                y = y.narrow(2 + d as isize, padding[d].0, size[d]);
            }
        }
        y
    }

    /// The buffer of a dense `F32` tensor, as the backend's own operations expect.
    fn contiguous_f32(&self) -> Tensor {
        self.to_dtype(DType::F32)
    }

    /// Pads every axis, `(before, after)`, with `value` instead of zeros.
    pub fn pad_value(&self, pads: &[(usize, usize)], value: f32) -> Tensor {
        if value == 0.0 || pads.iter().all(|&p| p == (0, 0)) {
            return self.pad(pads);
        }
        let inside = Tensor::ones(self.shape(), self.device()).to_dtype(DType::I32).pad(pads);
        let border = inside.eq(&Tensor::zeros(&[], self.device()));
        let fill = Tensor::full(value, &[], self.device()).to_dtype(self.dtype().result());
        &self.pad(pads) + &fill.keep(&border)
    }

    /// Cross-correlation of `[n, c, *size]` with a `[out, c / groups, *kernel]` kernel, for 1 to 3
    /// spatial axes: `torch.nn.functional.conv1d`, `conv2d` and `conv3d`.
    pub fn conv(&self, weight: &Tensor, o: &ConvOptions) -> Tensor {
        self.same_device(weight);
        if self.dtype() != DType::F32 || weight.dtype() != DType::F32 {
            let dtype = self.dtype().promote(weight.dtype());
            let dtype = if dtype.is_float() { dtype } else { DType::F32 };
            let y = self.to_dtype(DType::F32).conv(&weight.to_dtype(DType::F32), o);
            return y.to_dtype(dtype);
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
        let mut pads = vec![(0, 0); 2];
        pads.extend(&padding);
        let x = self.pad(&pads);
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
        let depthwise = groups == c && out == c;
        if depthwise && let Some(y) = x.depthwise(weight, &kernel, &stride, &dilation) {
            return y;
        }
        let win = x.windows_nd(&kernel, &stride, &dilation);
        let windows: Vec<usize> = win.shape()[1..=r].to_vec();
        let (l, k): (usize, usize) = (windows.iter().product(), kernel.iter().product());
        let rows = n * l;
        let y = if groups == 1 {
            win.reshape(&[rows, c * k]).mm(&weight.reshape(&[out, c * k]), false, true)
        } else if groups == c && out == c {
            // Depthwise: one kernel per channel.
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

    /// Depthwise convolution of the padded `[n, c, *size]` by `[c, 1, *kernel]` in one pass of the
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
        let buf = self.device().0.depthwise(&self.0.buf, &weight.0.buf, f, Depthwise::Forward)?;
        let r = kernel.len();
        let shape = [&[n, c][..], &f.windows()[3 - r..]].concat();
        Some(Tensor::op(buf, shape, &[self, weight], move |x, _, g| {
            let g = g.to_dtype(DType::F32);
            let pass = |t: &Tensor, p: Depthwise, like: &Tensor| {
                let buf = g.device().0.depthwise(&g.0.buf, &t.0.buf, f, p);
                Tensor::leaf(g.device(), buf.expect("depthwise gradient"), like.shape().to_vec(), false)
            };
            vec![
                x[0].0.requires_grad.then(|| pass(&x[1], Depthwise::InputGrad, &x[0])),
                x[1].0.requires_grad.then(|| pass(&x[0], Depthwise::WeightGrad, &x[1])),
            ]
        }))
    }

    /// Transposed convolution of `[n, c, *size]` with a `[c, out / groups, *kernel]` kernel: the
    /// gradient of [`Tensor::conv`] with respect to its input, as `conv_transpose1d` to `3d`.
    pub fn conv_transpose(&self, weight: &Tensor, o: &ConvOptions) -> Tensor {
        self.same_device(weight);
        if self.dtype() != DType::F32 || weight.dtype() != DType::F32 {
            let dtype = self.dtype().promote(weight.dtype());
            let dtype = if dtype.is_float() { dtype } else { DType::F32 };
            let y = self.to_dtype(DType::F32).conv_transpose(&weight.to_dtype(DType::F32), o);
            return y.to_dtype(dtype);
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
                assert!(extra[d] < stride[d].max(dilation[d]), "output padding {extra:?} with stride {stride:?}");
                (size[d] - 1) * stride[d] + dilation[d] * (kernel[d] - 1) + 1 + extra[d]
            })
            .collect();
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
        for d in 0..r {
            let (b, e) = padding[d];
            assert!(b + e < full[d], "padding {padding:?} removes the whole output");
            if b + e > 0 {
                y = y.narrow(2 + d as isize, b, full[d] - b - e);
            }
        }
        y
    }

    /// Pooling options per axis, with the extra end padding that `ceil_mode` needs.
    fn pool_geometry(&self, o: &PoolOptions) -> Pool {
        let r = self.spatial("pooling");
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
                let room = self.shape()[2 + d] + padding[d].0 + padding[d].1 - span;
                let mut windows = room.div_ceil(stride[d]) + 1;
                // The last window must start inside the input or the leading padding.
                if (windows - 1) * stride[d] >= self.shape()[2 + d] + padding[d].0 {
                    windows -= 1;
                }
                ((windows - 1) * stride[d] + span).saturating_sub(room + span)
            })
            .collect();
        Pool { kernel, stride, dilation, padding, extra }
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
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.max_pool(o));
        }
        let p = self.pool_geometry(o);
        let pads = p.pads();
        let (k, s) = (&p.kernel, &p.stride);
        let square = k.len() == 2 && k[0] == k[1] && s[0] == s[1];
        if pads.iter().all(|&p| p == (0, 0)) && square && p.dilation.iter().all(|&d| d == 1) {
            return self.max_pool2d(k[0], s[0]);
        }
        let x = self.pad_value(&pads, f32::NEG_INFINITY);
        self.pool(&x, k, s, &p.dilation, |w| w.max_axis(-1))
    }

    /// Max pooling and, as `I32`, the position of each maximum in its `[n, c]` plane, flattened:
    /// PyTorch's `return_indices=True`. Ties take the first position.
    pub fn max_pool_with_indices(&self, o: &PoolOptions) -> (Tensor, Tensor) {
        let p = self.pool_geometry(o);
        let (kernel, stride, dilation, pads) = (&p.kernel, &p.stride, &p.dilation, p.pads());
        let r = kernel.len();
        let x = self.to_dtype(DType::F32).pad_value(&pads, f32::NEG_INFINITY);
        let plane: usize = self.shape()[2..].iter().product();
        let iota = Tensor::from_vec((0..plane).map(|i| i as f32).collect(), &[1, 1, plane], self.device())
            .expand(&[self.shape()[0], self.shape()[1], plane])
            .reshape(self.shape())
            .pad_value(&pads, -1.0);
        let k: usize = kernel.iter().product();
        let rows = |t: &Tensor| {
            let w = t.windows_nd(kernel, stride, dilation);
            let windows = w.shape()[1..=r].to_vec();
            (w.reshape(&[w.len() / k, k]), windows)
        };
        let ((wx, windows), (wi, _)) = (rows(&x), rows(&iota));
        let best = wx.argmax_axis(-1);
        let values = wx.take_along_axis(-1, &best);
        let index = wi.detach().take_along_axis(-1, &best).to_dtype(DType::I32);
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let mut shape = vec![n];
        shape.extend(&windows);
        shape.push(c);
        let mut axes = vec![0, r + 1];
        axes.extend(1..=r);
        let back = |t: Tensor| t.reshape(&shape).permute(&axes);
        (back(values).to_dtype(self.dtype()), back(index))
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
        let per_plane = self.len() / (n * c).max(1);
        let pos: Vec<u32> = indices
            .to_vec_i32()
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                assert!((0..plane as i32).contains(&k), "max_unpool index {k} outside a plane of {plane}");
                ((i / per_plane.max(1)) * plane + k as usize) as u32
            })
            .collect();
        let shape = [&[n, c][..], size].concat();
        Tensor::zeros(&shape, self.device()).to_dtype(self.dtype().result()).put(&pos, self, false)
    }

    /// Average pooling. With `count_include_pad` the explicit padding counts in the divisor; the
    /// extra padding of `ceil_mode` never does.
    pub fn avg_pool(&self, o: &PoolOptions) -> Tensor {
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.avg_pool(o));
        }
        let p = self.pool_geometry(o);
        let (kernel, stride, dilation, pads) = (&p.kernel, &p.stride, &p.dilation, p.pads());
        let sums = self.pool(&self.pad(&pads), kernel, stride, dilation, |w| w.sum_axis(-1));
        if pads.iter().all(|&p| p == (0, 0)) {
            return &sums * (1.0 / kernel.iter().product::<usize>() as f32);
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
