//! Gradients of convolutions and max pooling by themselves, from the gradient of the output and
//! without the forward pass: for whoever keeps a graph of its own, as `torch.nn.grad` does.

use super::autocast::conv_geometry;
use super::conv::{Pool, per_axis, three};
use super::*;
use crate::backend::{Convolution, Fold, Pass};

/// [`ConvOptions`] resolved for an input of some size.
struct Geometry {
    kernel: Vec<usize>,
    stride: Vec<usize>,
    dilation: Vec<usize>,
    padding: Vec<(usize, usize)>,
    /// The input with its padding.
    full: Vec<usize>,
    groups: usize,
}

impl Geometry {
    fn new(kernel: &[usize], size: &[usize], o: &ConvOptions) -> Geometry {
        let r = kernel.len();
        assert!(
            (1..=3).contains(&r) && size.len() == r,
            "kernel {kernel:?} on {size:?}"
        );
        let padding = per_axis(&o.padding, r, (0, 0), "padding");
        Geometry {
            kernel: kernel.to_vec(),
            stride: per_axis(&o.stride, r, 1, "stride"),
            dilation: per_axis(&o.dilation, r, 1, "dilation"),
            full: (0..r)
                .map(|d| size[d] + padding[d].0 + padding[d].1)
                .collect(),
            padding,
            groups: o.groups.max(1),
        }
    }
    /// The convolution as the backend's fused one, over the padded input, if it is one of those.
    fn fused(&self, n: usize, c: usize, out: usize) -> Option<Conv> {
        let r = self.kernel.len();
        let stride = *self.stride.last().unwrap();
        let plain = self.groups == 1 && self.dilation.iter().all(|&d| d == 1);
        if !plain || r == 3 || self.stride[0] != stride {
            return None;
        }
        let ([_, h, w], [_, kh, kw]) = (three(&self.full, 1), three(&self.kernel, 1));
        Some(Conv {
            n,
            c,
            h,
            w,
            out,
            kh,
            kw,
            stride,
            padding: 0,
        })
    }
    fn fold(&self, n: usize, c: usize) -> Fold {
        Fold {
            n,
            c,
            size: three(&self.full, 1),
            kernel: three(&self.kernel, 1),
            stride: three(&self.stride, 1),
            dilation: three(&self.dilation, 1),
        }
    }
}

/// Cuts the padding off a gradient of the padded input `[n, c, ...]`.
fn crop(padded: Tensor, padding: &[(usize, usize)], size: &[usize]) -> Tensor {
    padding.iter().enumerate().fold(padded, |t, (d, &pad)| {
        if pad == (0, 0) {
            t
        } else {
            t.narrow(2 + d as isize, pad.0, size[d])
        }
    })
}

/// Both without history in the type that the operation computes in, and the type of the result.
fn floats(a: &Tensor, b: &Tensor) -> (Tensor, Tensor, DType) {
    a.same_device(b);
    let (a, b) = (a.detach(), b.detach());
    let dtype = a.dtype();
    a.float_pair(&b).unwrap_or((a, b, dtype))
}

// The three passes form a trilinear pairing <conv(x,w), g>. Differentiating
// any one of them gives the other two, without saving im2col windows.
pub(super) fn options(c: &Convolution, rank: usize) -> ConvOptions {
    let i = 5 - rank;
    ConvOptions {
        stride: c.stride[i..].to_vec(), padding: c.padding[i..].to_vec(),
        dilation: c.dilation[i..].to_vec(), groups: c.groups, ..Default::default()
    }
}

pub(super) fn gradients(x: &[Tensor], g: &Tensor, o: &ConvOptions) -> Vec<Option<Tensor>> {
    vec![
        x[0].is_tracked().then(|| g.input_pass(&x[1], &x[0].shape()[2..], o)),
        x[1].is_tracked().then(|| x[0].weight_pass(g, &x[1].shape()[2..], o)),
    ]
}

impl Tensor {
    fn input_pass(&self, w: &Tensor, size: &[usize], o: &ConvOptions) -> Tensor {
        let y = no_grad(|| self.conv_input_grad(w, size, o));
        let o = o.clone();
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), y.dtype(), &[self, w], move |x, _, h| {
            vec![
                x[0].is_tracked().then(|| h.conv(&x[1], &o)),
                x[1].is_tracked().then(|| h.weight_pass(&x[0], &x[1].shape()[2..], &o)),
            ]
        })
    }

    pub(super) fn weight_pass(&self, g: &Tensor, kernel: &[usize], o: &ConvOptions) -> Tensor {
        if NO_GRAD.get() { return self.conv_weight_grad(g, kernel, o); }
        let y = no_grad(|| self.conv_weight_grad(g, kernel, o));
        let o = o.clone();
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), y.dtype(), &[self, g], move |x, _, h| {
            vec![
                x[0].is_tracked().then(|| x[1].input_pass(h, &x[0].shape()[2..], &o)),
                x[1].is_tracked().then(|| x[0].conv(h, &o)),
            ]
        })
    }

    /// A gradient through [`Backend::convolution`](crate::backend::Backend::convolution), from
    /// `self`, that of the result, and the operand that stays. `None` if the backend has none.
    fn pass_alone(&self, other: &Tensor, c: &Convolution, pass: Pass) -> Option<Tensor> {
        let [image, kernel, result] = c.lens();
        let [stays, len] = if pass == Pass::WeightGrad { [image, kernel] } else { [kernel, image] };
        if self.dtype() != DType::F32 || self.len() != result || other.len() != stays {
            return None;
        }
        let buf = self.device().0.convolution(&self.0.buf, &other.0.buf, c, pass)?;
        let work = c.work();
        crate::profile::work(work[0], work[1]);
        Some(Tensor::leaf(self.device(), buf, vec![len], false))
    }

    /// The gradient of `x.conv(weight, o)` with respect to `x`, of spatial axes `size`, where
    /// `self` is the gradient of the result: `torch.nn.grad.conv2d_input`, for 1 to 3 axes. Not
    /// differentiable.
    pub fn conv_input_grad(&self, weight: &Tensor, size: &[usize], o: &ConvOptions) -> Tensor {
        assert!(
            weight.rank() >= 3 && self.rank() == weight.rank() && self.shape()[1] == weight.shape()[0],
            "conv_input_grad of {:?} with {:?}",
            self.shape(),
            weight.shape()
        );
        let sizes = [self.shape()[0], weight.shape()[1] * o.groups.max(1), weight.shape()[0]];
        let whole = conv_geometry(sizes, size, &weight.shape()[2..], o);
        if let Some(y) = self.conv_whole_grad(weight, whole, Pass::InputGrad) {
            return y.reshape(&[&sizes[..2], size].concat());
        }
        let (g, w, dtype) = floats(self, weight);
        if let Some(y) = whole.and_then(|c| g.pass_alone(&w, &c, Pass::InputGrad)) {
            return y.reshape(&[&sizes[..2], size].concat()).to_dtype(dtype);
        }
        let geo = Geometry::new(&w.shape()[2..], size, o);
        let (n, out) = (g.shape()[0], w.shape()[0]);
        let c = w.shape()[1] * geo.groups;
        let backend = &g.device().0;
        let narrow = g.dtype() == DType::F32;
        let mut buf = geo
            .fused(n, c, out)
            .filter(|_| narrow)
            .and_then(|conv| backend.conv2d_input_grad(&g.0.buf, &w.0.buf, conv));
        if narrow && buf.is_none() && geo.groups == c && out == c {
            buf = backend.depthwise(&g.0.buf, &w.0.buf, geo.fold(n, c), Pass::InputGrad);
        }
        if narrow && buf.is_none() && !g.is_empty() && !w.is_empty() {
            let (f, to) = (geo.fold(n, c), [out, geo.groups]);
            buf = backend.convolve(&g.0.buf, &w.0.buf, f, to, Pass::InputGrad);
        }
        let padded = match buf {
            Some(buf) => {
                let shape = [&[n, c][..], &geo.full].concat();
                Tensor::leaf(g.device(), buf, shape, false)
            }
            None => {
                // What the last window leaves over at the end.
                let rest = |d: usize| {
                    let span = geo.dilation[d] * (geo.kernel[d] - 1) + 1;
                    geo.full[d] - (g.shape()[2 + d] - 1) * geo.stride[d] - span
                };
                let back = ConvOptions::default()
                    .stride(&geo.stride)
                    .dilation(&geo.dilation)
                    .groups(geo.groups)
                    .output_padding(&(0..size.len()).map(rest).collect::<Vec<_>>());
                g.conv_transpose(&w, &back)
            }
        };
        crop(padded, &geo.padding, size).to_dtype(dtype)
    }

    /// The gradient of `self.conv(weight, o)` with respect to `weight`, of spatial axes `kernel`,
    /// where `grad` is the gradient of the result: `torch.nn.grad.conv2d_weight`, for 1 to 3 axes.
    /// Not differentiable.
    pub fn conv_weight_grad(&self, grad: &Tensor, kernel: &[usize], o: &ConvOptions) -> Tensor {
        let r = kernel.len();
        assert!(
            self.rank() == r + 2 && grad.rank() == r + 2,
            "conv_weight_grad of {:?} and {:?}",
            self.shape(),
            grad.shape()
        );
        let sizes = [self.shape()[0], self.shape()[1], grad.shape()[1]];
        let whole = conv_geometry(sizes, &self.shape()[2..], kernel, o);
        if let Some(y) = grad.conv_whole_grad(self, whole, Pass::WeightGrad) {
            return y.reshape(&[&[sizes[2], sizes[1] / o.groups.max(1)][..], kernel].concat());
        }
        let (mut x, g, dtype) = floats(self, grad);
        if let Some(y) = whole.and_then(|c| g.pass_alone(&x, &c, Pass::WeightGrad)) {
            return y.reshape(&[&[sizes[2], sizes[1] / o.groups.max(1)][..], kernel].concat()).to_dtype(dtype);
        }
        let geo = Geometry::new(kernel, &self.shape()[2..], o);
        let mut pads = vec![(0, 0); 2];
        pads.extend(&geo.padding);
        if pads.iter().any(|&p| p != (0, 0)) {
            x = x.pad(&pads);
        }
        let (n, c, out, groups) = (x.shape()[0], x.shape()[1], g.shape()[1], geo.groups);
        let shape = [&[out, c / groups][..], kernel].concat();
        let backend = &x.device().0;
        let narrow = g.dtype() == DType::F32;
        let mut buf = geo
            .fused(n, c, out)
            .filter(|_| narrow)
            .and_then(|conv| backend.conv2d_weight_grad(&g.0.buf, &x.0.buf, conv));
        if narrow && buf.is_none() && groups == c && out == c {
            buf = backend.depthwise(&g.0.buf, &x.0.buf, geo.fold(n, c), Pass::WeightGrad);
        }
        if narrow && buf.is_none() && !g.is_empty() && !x.is_empty() {
            let (f, to) = (geo.fold(n, c), [out, groups]);
            buf = backend.convolve(&g.0.buf, &x.0.buf, f, to, Pass::WeightGrad);
        }
        if let Some(buf) = buf {
            return Tensor::leaf(x.device(), buf, shape, false).to_dtype(dtype);
        }
        let k: usize = kernel.iter().product();
        let rows = g.len() / out;
        let mut axes = vec![0];
        axes.extend(2..r + 2);
        axes.push(1);
        // One row per position of the output, against the window it came from.
        let g = g.permute(&axes);
        let win = x.windows_nd(kernel, &geo.stride, &geo.dilation);
        let (cg, og) = (c / groups, out / groups);
        let y = if groups == 1 {
            g.reshape(&[rows, out])
                .mm(&win.reshape(&[rows, c * k]), true, false)
        } else {
            let g = g.reshape(&[rows, groups, og]).permute(&[1, 0, 2]);
            let win = win.reshape(&[rows, groups, cg * k]).permute(&[1, 0, 2]);
            g.mm(&win, true, false)
        };
        y.reshape(&shape).to_dtype(dtype)
    }

    /// The gradient of [`Tensor::max_pool_with_indices`] with respect to its input, of spatial axes
    /// `size`, where `self` is the gradient of the values: each one goes to the position that
    /// `indices` tells. Unlike in [`Tensor::max_unpool`], those that several windows picked add up.
    /// Not differentiable.
    pub fn max_pool_input_grad(&self, indices: &Tensor, size: &[usize], o: &PoolOptions) -> Tensor {
        self.same_device(indices);
        assert_eq!(
            self.shape(),
            indices.shape(),
            "one index per value that the pooling returned"
        );
        let r = size.len();
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let g = self.detach().to_float();
        let picked = indices.detach().to_dtype(DType::I32);
        if picked.device().0.host(&picked.0.buf).is_some() {
            let rows = [n * c, numel(&self.shape()[2..])];
            return Tensor::zeros(&[n * c, numel(size)], self.device())
                .to_dtype(g.dtype())
                .scatter_along_axis(1, &picked.reshape(&rows), &g.reshape(&rows), true)
                .reshape(&[&[n, c][..], size].concat())
                .to_dtype(self.dtype());
        }
        // On a GPU this takes up to 9 times less than scattering: every window writes its gradient
        // where its element is the one picked, and the windows are summed.
        let p = Pool::new(size, o);
        let (starts, offsets) = p.positions(size, &self.shape()[2..], self.device());
        let mut last = vec![0];
        last.extend(2..r + 2);
        last.push(1);
        let from_start = (&picked.permute(&last) - &starts).reshape(&[g.len(), 1]);
        // As floats, which hold them, the comparison needs no conversion of its large result.
        let ty = if numel(size) < 1 << 24 {
            DType::F32
        } else {
            DType::I32
        };
        let hit = from_start.to_dtype(ty).eq(&offsets.to_dtype(ty));
        let windows = g.permute(&last).reshape(&[g.len(), 1]).keep(&hit);
        let pads = &p.pads()[2..];
        let full: Vec<usize> = (0..r).map(|d| size[d] + pads[d].0 + pads[d].1).collect();
        let fold = Fold {
            n,
            c,
            size: three(&full, 1),
            kernel: three(&p.kernel, 1),
            stride: three(&p.stride, 1),
            dilation: three(&p.dilation, 1),
        };
        let y = windows.fold_nd(fold, [&[n, c][..], &full].concat());
        crop(y, pads, size).to_dtype(self.dtype())
    }
}
