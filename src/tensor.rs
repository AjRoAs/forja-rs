use crate::backend::{Binary, Buf, Conv, MatMul, Reduce, Unary, View, Windows};
use crate::{Device, Rng};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// `(inputs, output, output gradient) -> input gradients`.
type BackwardFn = dyn Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync;

struct Node {
    id: u64,
    shape: Vec<usize>,
    buf: Buf,
    device: Device,
    requires_grad: bool,
    parents: Vec<Tensor>,
    backward: Option<Box<BackwardFn>>,
}

impl Drop for Node {
    /// Frees long graphs with a loop: the default recursive drop overflows the stack.
    fn drop(&mut self) {
        let mut stack = std::mem::take(&mut self.parents);
        while let Some(t) = stack.pop() {
            if let Some(mut node) = Arc::into_inner(t.0) {
                stack.append(&mut node.parents);
            }
        }
    }
}

/// An immutable, dense, row-major `f32` tensor. Cloning shares the data.
#[derive(Clone)]
pub struct Tensor(Arc<Node>);

/// Gradients by leaf tensor, as returned by [`Tensor::backward`].
pub struct Grads(HashMap<u64, Tensor>);

impl Grads {
    pub fn get(&self, t: &Tensor) -> Option<&Tensor> {
        self.0.get(&t.0.id)
    }
}

thread_local!(static NO_GRAD: Cell<bool> = const { Cell::new(false) });

/// Runs `f` without recording a graph.
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            NO_GRAD.set(self.0);
        }
    }
    let _restore = Restore(NO_GRAD.replace(true));
    f()
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let at = |s: &[usize], d: usize| {
        if d + s.len() < rank {
            1
        } else {
            s[d + s.len() - rank]
        }
    };
    (0..rank)
        .map(|d| match (at(a, d), at(b, d)) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => panic!("shapes {a:?} and {b:?} do not broadcast"),
        })
        .collect()
}

/// Strides that read a tensor of shape `from` as if it had shape `to`.
fn broadcast_strides(from: &[usize], to: &[usize]) -> Vec<usize> {
    let lead = to.len() - from.len();
    let st = strides(from);
    (0..to.len())
        .map(|d| {
            if d < lead || from[d - lead] == 1 {
                0
            } else {
                st[d - lead]
            }
        })
        .collect()
}

impl Tensor {
    fn leaf(device: &Device, buf: Buf, shape: Vec<usize>, requires_grad: bool) -> Tensor {
        Tensor(Arc::new(Node {
            id: next_id(),
            shape,
            buf,
            device: device.clone(),
            requires_grad,
            parents: Vec::new(),
            backward: None,
        }))
    }

    fn op(
        buf: Buf,
        shape: Vec<usize>,
        parents: &[&Tensor],
        backward: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        let device = parents[0].device();
        if NO_GRAD.get() || parents.iter().all(|p| !p.0.requires_grad) {
            return Tensor::leaf(device, buf, shape, false);
        }
        Tensor(Arc::new(Node {
            id: next_id(),
            shape,
            buf,
            device: device.clone(),
            requires_grad: true,
            parents: parents.iter().map(|&p| p.clone()).collect(),
            backward: Some(Box::new(backward)),
        }))
    }

    // ---- creation ----

    pub fn from_vec(data: Vec<f32>, shape: &[usize], device: &Device) -> Tensor {
        assert_eq!(
            data.len(),
            numel(shape),
            "{} values do not fill shape {shape:?}",
            data.len()
        );
        Tensor::leaf(device, device.0.upload(data), shape.to_vec(), false)
    }
    pub fn full(value: f32, shape: &[usize], device: &Device) -> Tensor {
        Tensor::from_vec(vec![value; numel(shape)], shape, device)
    }
    pub fn zeros(shape: &[usize], device: &Device) -> Tensor {
        Tensor::full(0.0, shape, device)
    }
    pub fn ones(shape: &[usize], device: &Device) -> Tensor {
        Tensor::full(1.0, shape, device)
    }
    pub fn randn(shape: &[usize], rng: &mut Rng, device: &Device) -> Tensor {
        Tensor::from_vec(
            (0..numel(shape)).map(|_| rng.normal()).collect(),
            shape,
            device,
        )
    }
    /// Uniform in [lo, hi).
    pub fn uniform(shape: &[usize], lo: f32, hi: f32, rng: &mut Rng, device: &Device) -> Tensor {
        Tensor::from_vec(
            (0..numel(shape))
                .map(|_| lo + (hi - lo) * rng.uniform())
                .collect(),
            shape,
            device,
        )
    }

    // ---- access ----

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn rank(&self) -> usize {
        self.0.shape.len()
    }
    pub fn len(&self) -> usize {
        numel(&self.0.shape)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn device(&self) -> &Device {
        &self.0.device
    }
    pub fn to_vec(&self) -> Vec<f32> {
        self.device().0.download(&self.0.buf, self.len())
    }
    pub fn item(&self) -> f32 {
        assert_eq!(self.len(), 1, "item() on shape {:?}", self.shape());
        self.to_vec()[0]
    }
    /// Copies to another device. The result is detached.
    pub fn to_device(&self, device: &Device) -> Tensor {
        if self.device() == device {
            self.detach()
        } else {
            Tensor::from_vec(self.to_vec(), self.shape(), device)
        }
    }

    // ---- autograd ----

    /// Same data without history.
    pub fn detach(&self) -> Tensor {
        Tensor::leaf(
            self.device(),
            self.0.buf.clone(),
            self.0.shape.clone(),
            false,
        )
    }
    /// Same data as a leaf that [`Tensor::backward`] differentiates with respect to.
    pub fn requires_grad(&self) -> Tensor {
        Tensor::leaf(
            self.device(),
            self.0.buf.clone(),
            self.0.shape.clone(),
            true,
        )
    }

    /// Gradients of this scalar with respect to every leaf that requires them.
    pub fn backward(&self) -> Grads {
        assert_eq!(
            self.len(),
            1,
            "backward() needs a scalar, got shape {:?}",
            self.shape()
        );
        let mut leaves = HashMap::new();
        if !self.0.requires_grad {
            return Grads(leaves);
        }
        no_grad(|| {
            // Ids grow with creation, so the largest pending id has no unvisited consumers.
            let mut pending = BTreeMap::new();
            pending.insert(
                self.0.id,
                (self.clone(), Tensor::ones(self.shape(), self.device())),
            );
            while let Some((id, (t, grad))) = pending.pop_last() {
                let Some(backward) = &t.0.backward else {
                    leaves.insert(id, grad);
                    continue;
                };
                for (parent, g) in t.0.parents.iter().zip(backward(&t.0.parents, &t, &grad)) {
                    let Some(g) = g.filter(|_| parent.0.requires_grad) else {
                        continue;
                    };
                    debug_assert_eq!(g.shape(), parent.shape());
                    let sum = match pending.remove(&parent.0.id) {
                        Some((_, old)) => &old + &g,
                        None => g,
                    };
                    pending.insert(parent.0.id, (parent.clone(), sum));
                }
            }
        });
        Grads(leaves)
    }

    // ---- elementwise ----

    fn unary(
        &self,
        op: Unary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        let buf = self.device().0.unary(op, &self.0.buf, self.len());
        Tensor::op(buf, self.0.shape.clone(), &[self], move |x, y, g| {
            vec![Some(grad(&x[0], y, g))]
        })
    }
    pub fn neg(&self) -> Tensor {
        self.unary(Unary::Neg, |_, _, g| g.neg())
    }
    pub fn exp(&self) -> Tensor {
        self.unary(Unary::Exp, |_, y, g| g * y)
    }
    pub fn ln(&self) -> Tensor {
        self.unary(Unary::Ln, |x, _, g| g / x)
    }
    pub fn sqrt(&self) -> Tensor {
        self.unary(Unary::Sqrt, |_, y, g| &(g * 0.5) / y)
    }
    pub fn abs(&self) -> Tensor {
        self.unary(Unary::Abs, |x, _, g| &(g * &(&x.step() * 2.0)) - g)
    }
    pub fn tanh(&self) -> Tensor {
        self.unary(Unary::Tanh, |_, y, g| g - &(g * &y.square()))
    }
    pub fn sigmoid(&self) -> Tensor {
        self.unary(Unary::Sigmoid, |_, y, g| g * &(y - &y.square()))
    }
    pub fn relu(&self) -> Tensor {
        self.unary(Unary::Relu, |x, _, g| g * &x.step())
    }
    /// GELU, tanh approximation (`approximate="tanh"` in PyTorch).
    pub fn gelu(&self) -> Tensor {
        self.unary(Unary::Gelu, |x, _, g| {
            g * &x.unary(Unary::GeluGrad, |_, _, _| {
                unreachable!("runs under no_grad")
            })
        })
    }
    /// 1 where x > 0, else 0. Not differentiable.
    pub fn step(&self) -> Tensor {
        let x = self.detach();
        x.unary(Unary::Step, |_, _, _| unreachable!("detached input"))
    }
    pub fn square(&self) -> Tensor {
        self * self
    }
    /// x^c for non-negative x.
    pub fn powf(&self, c: f32) -> Tensor {
        self.unary(Unary::PowScalar(c), move |x, _, g| {
            g * &(&x.powf(c - 1.0) * c)
        })
    }
    fn add_scalar(&self, c: f32) -> Tensor {
        self.unary(Unary::AddScalar(c), |_, _, g| g.clone())
    }
    fn mul_scalar(&self, c: f32) -> Tensor {
        self.unary(Unary::MulScalar(c), move |_, _, g| g * c)
    }

    fn binary(
        &self,
        rhs: &Tensor,
        op: Binary,
        grad: impl Fn(&Tensor, &Tensor, &Tensor, &Tensor) -> [Option<Tensor>; 2] + Send + Sync + 'static,
    ) -> Tensor {
        self.same_device(rhs);
        let shape = broadcast_shape(self.shape(), rhs.shape());
        let (sa, sb) = (
            broadcast_strides(self.shape(), &shape),
            broadcast_strides(rhs.shape(), &shape),
        );
        let buf = self
            .device()
            .0
            .binary(op, &self.0.buf, &rhs.0.buf, &shape, &sa, &sb);
        Tensor::op(buf, shape, &[self, rhs], move |x, y, g| {
            let grads = grad(&x[0], &x[1], y, g);
            grads
                .into_iter()
                .zip(x)
                .map(|(g, x)| g.map(|g| g.sum_to(x.shape())))
                .collect()
        })
    }

    /// 1 where equal, else 0. Not differentiable.
    pub fn eq(&self, rhs: &Tensor) -> Tensor {
        self.detach()
            .binary(&rhs.detach(), Binary::Eq, |_, _, _, _| [None, None])
    }

    fn same_device(&self, rhs: &Tensor) {
        assert!(
            self.device() == rhs.device(),
            "tensors are on {:?} and {:?}",
            self.device(),
            rhs.device()
        );
    }

    // ---- shape ----

    fn axis(&self, axis: isize) -> usize {
        let d = if axis < 0 {
            axis + self.rank() as isize
        } else {
            axis
        };
        assert!(
            (0..self.rank() as isize).contains(&d),
            "axis {axis} out of range for shape {:?}",
            self.shape()
        );
        d as usize
    }

    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            self.len(),
            numel(shape),
            "cannot reshape {:?} to {shape:?}",
            self.shape()
        );
        Tensor::op(self.0.buf.clone(), shape.to_vec(), &[self], |x, _, g| {
            vec![Some(g.reshape(x[0].shape()))]
        })
    }

    fn gather(
        &self,
        view: View,
        grad: impl Fn(&Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        let buf = self.device().0.gather(&self.0.buf, &view);
        Tensor::op(buf, view.sizes, &[self], move |x, _, g| {
            vec![Some(grad(&x[0], g))]
        })
    }

    pub fn permute(&self, axes: &[usize]) -> Tensor {
        let mut inverse = vec![usize::MAX; self.rank()];
        assert_eq!(
            axes.len(),
            self.rank(),
            "permute {axes:?} on shape {:?}",
            self.shape()
        );
        for (i, &a) in axes.iter().enumerate() {
            inverse[a] = i;
        }
        assert!(
            !inverse.contains(&usize::MAX),
            "{axes:?} is not a permutation"
        );
        let st = strides(self.shape());
        let view = View {
            offset: 0,
            sizes: axes.iter().map(|&a| self.shape()[a]).collect(),
            strides: axes.iter().map(|&a| st[a]).collect(),
        };
        self.gather(view, move |_, g| g.permute(&inverse))
    }

    pub fn transpose(&self, a: isize, b: isize) -> Tensor {
        let mut axes: Vec<usize> = (0..self.rank()).collect();
        axes.swap(self.axis(a), self.axis(b));
        self.permute(&axes)
    }

    pub fn expand(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            broadcast_shape(self.shape(), shape),
            shape,
            "cannot expand {:?} to {shape:?}",
            self.shape()
        );
        if self.shape() == shape {
            return self.clone();
        }
        let view = View {
            offset: 0,
            sizes: shape.to_vec(),
            strides: broadcast_strides(self.shape(), shape),
        };
        self.gather(view, |x, g| g.sum_to(x.shape()))
    }

    /// `len` entries of `axis` starting at `start`.
    pub fn narrow(&self, axis: isize, start: usize, len: usize) -> Tensor {
        let d = self.axis(axis);
        assert!(
            start + len <= self.shape()[d],
            "narrow {start}+{len} on axis {d} of {:?}",
            self.shape()
        );
        let st = strides(self.shape());
        let mut sizes = self.0.shape.clone();
        sizes[d] = len;
        let view = View {
            offset: start * st[d],
            sizes,
            strides: st,
        };
        self.gather(view, move |x, g| {
            let mut pads = vec![(0, 0); x.rank()];
            pads[d] = (start, x.shape()[d] - start - len);
            g.pad(&pads)
        })
    }

    /// Zero padding, `(before, after)` per axis.
    pub fn pad(&self, pads: &[(usize, usize)]) -> Tensor {
        assert_eq!(
            pads.len(),
            self.rank(),
            "pad needs one pair per axis of {:?}",
            self.shape()
        );
        let shape: Vec<usize> = self
            .shape()
            .iter()
            .zip(pads)
            .map(|(s, p)| p.0 + s + p.1)
            .collect();
        let st = strides(&shape);
        let offset = pads.iter().zip(&st).map(|(p, s)| p.0 * s).sum();
        let view = View {
            offset,
            sizes: self.0.shape.clone(),
            strides: st,
        };
        let buf = self.device().0.scatter(&self.0.buf, &view, numel(&shape));
        Tensor::op(buf, shape, &[self], move |_, _, g| {
            let buf = g.device().0.gather(&g.0.buf, &view);
            vec![Some(Tensor::leaf(
                g.device(),
                buf,
                view.sizes.clone(),
                false,
            ))]
        })
    }

    pub fn cat(parts: &[&Tensor], axis: isize) -> Tensor {
        let d = parts[0].axis(axis);
        let total: usize = parts.iter().map(|p| p.shape()[d]).sum();
        let mut start = 0;
        let mut out: Option<Tensor> = None;
        for p in parts {
            let mut pads = vec![(0, 0); p.rank()];
            pads[d] = (start, total - start - p.shape()[d]);
            start += p.shape()[d];
            let padded = p.pad(&pads);
            out = Some(out.map_or(padded.clone(), |o| &o + &padded));
        }
        out.unwrap()
    }

    // ---- reductions ----

    fn split_at_axis(&self, d: usize) -> (usize, usize, usize) {
        (
            numel(&self.shape()[..d]),
            self.shape()[d],
            numel(&self.shape()[d + 1..]),
        )
    }

    /// Sum over one axis, kept with size 1.
    pub fn sum_axis(&self, axis: isize) -> Tensor {
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        let buf = self
            .device()
            .0
            .reduce(Reduce::Sum, &self.0.buf, outer, n, inner);
        Tensor::op(buf, shape, &[self], |x, _, g| {
            vec![Some(g.expand(x[0].shape()))]
        })
    }
    pub fn mean_axis(&self, axis: isize) -> Tensor {
        &self.sum_axis(axis) * (1.0 / self.shape()[self.axis(axis)] as f32)
    }
    /// Maximum over one axis, kept with size 1. Ties share the gradient evenly.
    pub fn max_axis(&self, axis: isize) -> Tensor {
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        assert!(n > 0, "max over an empty axis");
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        let buf = self
            .device()
            .0
            .reduce(Reduce::Max, &self.0.buf, outer, n, inner);
        Tensor::op(buf, shape, &[self], move |x, y, g| {
            let mask = x[0].eq(y);
            vec![Some(&mask * &(g / &mask.sum_axis(d as isize)))]
        })
    }
    /// Sum of all elements, with shape `[]`.
    pub fn sum(&self) -> Tensor {
        self.reshape(&[self.len()]).sum_axis(0).reshape(&[])
    }
    pub fn mean(&self) -> Tensor {
        &self.sum() * (1.0 / self.len() as f32)
    }
    /// Adjoint of broadcasting: sums down to `shape`.
    fn sum_to(&self, shape: &[usize]) -> Tensor {
        if self.shape() == shape {
            return self.clone();
        }
        let lead = self.rank() - shape.len();
        let mut t = self.clone();
        for d in 0..self.rank() {
            if t.shape()[d] != 1 && (d < lead || shape[d - lead] == 1) {
                t = t.sum_axis(d as isize);
            }
        }
        t.reshape(shape)
    }
    /// Index of the maximum along the last axis. Runs on the host.
    pub fn argmax(&self) -> Vec<usize> {
        let n = *self.shape().last().expect("argmax of a scalar");
        self.to_vec()
            .chunks(n)
            .map(|r| {
                r.iter()
                    .enumerate()
                    .fold(0, |best, (i, v)| if *v > r[best] { i } else { best })
            })
            .collect()
    }

    // ---- products ----

    /// Matrix product over the last two axes; leading axes broadcast.
    pub fn matmul(&self, rhs: &Tensor) -> Tensor {
        self.same_device(rhs);
        let (ra, rb) = (self.rank(), rhs.rank());
        assert!(
            ra >= 2 && rb >= 2 && self.shape()[ra - 1] == rhs.shape()[rb - 2],
            "matmul shapes {:?} and {:?}",
            self.shape(),
            rhs.shape()
        );
        if rb == 2 && ra > 2 {
            // One shared right-hand matrix: a single large product instead of a batch.
            let k = self.shape()[ra - 1];
            let mut shape = self.0.shape.clone();
            shape[ra - 1] = rhs.shape()[1];
            return self
                .reshape(&[self.len() / k.max(1), k])
                .mm(rhs, false, false)
                .reshape(&shape);
        }
        let batch = broadcast_shape(&self.shape()[..ra - 2], &rhs.shape()[..rb - 2]);
        let full = |t: &Tensor| t.expand(&[&batch[..], &t.shape()[t.rank() - 2..]].concat());
        full(self).mm(&full(rhs), false, false)
    }

    /// `op(self) op(rhs)` with equal batch axes, where `op` optionally transposes the last two.
    fn mm(&self, rhs: &Tensor, ta: bool, tb: bool) -> Tensor {
        let r = self.rank();
        let (mut m, mut k) = (self.shape()[r - 2], self.shape()[r - 1]);
        if ta {
            (m, k) = (k, m);
        }
        let n = rhs.shape()[if tb { r - 2 } else { r - 1 }];
        let batch = &self.shape()[..r - 2];
        let shape = [batch, &[m, n]].concat();
        let d = MatMul {
            batch: numel(batch),
            m,
            k,
            n,
            ta,
            tb,
        };
        let buf = self.device().0.matmul(&self.0.buf, &rhs.0.buf, d);
        Tensor::op(buf, shape, &[self, rhs], move |x, _, g| {
            let (a, b) = (&x[0], &x[1]);
            let ga = a.0.requires_grad.then(|| {
                if ta {
                    b.mm(g, tb, true)
                } else {
                    g.mm(b, false, !tb)
                }
            });
            let gb = b.0.requires_grad.then(|| {
                if tb {
                    g.mm(a, true, ta)
                } else {
                    a.mm(g, !ta, false)
                }
            });
            vec![ga, gb]
        })
    }

    /// Rows `idx` of a `[rows, width]` matrix.
    pub fn select(&self, idx: &[u32]) -> Tensor {
        assert_eq!(
            self.rank(),
            2,
            "select needs a matrix, got {:?}",
            self.shape()
        );
        let (rows, width) = (self.shape()[0], self.shape()[1]);
        assert!(
            idx.iter().all(|&i| (i as usize) < rows),
            "row index out of range for {:?}",
            self.shape()
        );
        let buf = self.device().0.select(&self.0.buf, idx, width);
        let idx = idx.to_vec();
        Tensor::op(buf, vec![idx.len(), width], &[self], move |_, _, g| {
            let buf = g.device().0.select_add(&g.0.buf, &idx, rows, width);
            vec![Some(Tensor::leaf(
                g.device(),
                buf,
                vec![rows, width],
                false,
            ))]
        })
    }

    /// Sliding windows of `[n, c, h, w]` as `[n, lh, lw, c, kh, kw]`.
    fn windows(&self, kh: usize, kw: usize, stride: usize) -> Tensor {
        let &[n, c, h, w] = self.shape() else {
            panic!("expected [n, c, h, w], got {:?}", self.shape())
        };
        assert!(
            stride > 0 && kh <= h && kw <= w,
            "{kh}x{kw} window, stride {stride}, on {:?}",
            self.shape()
        );
        let win = Windows {
            n,
            c,
            h,
            w,
            kh,
            kw,
            stride,
        };
        let view = View {
            offset: 0,
            sizes: vec![n, win.lh(), win.lw(), c, kh, kw],
            strides: vec![c * h * w, stride * w, stride, h * w, w, 1],
        };
        self.gather(view, move |x, g| {
            Tensor::leaf(
                g.device(),
                g.device().0.fold(&g.0.buf, win),
                x.shape().to_vec(),
                false,
            )
        })
    }

    /// 2-D cross-correlation of `[n, c, h, w]` with a `[out, c, kh, kw]` kernel.
    pub fn conv2d(&self, weight: &Tensor, stride: usize, padding: usize) -> Tensor {
        self.same_device(weight);
        let &[out, c, kh, kw] = weight.shape() else {
            panic!("expected a 4-D kernel, got {:?}", weight.shape())
        };
        assert!(
            self.rank() == 4 && self.shape()[1] == c,
            "conv2d of {:?} with {:?}",
            self.shape(),
            weight.shape()
        );
        let (n, h, w) = (self.shape()[0], self.shape()[2], self.shape()[3]);
        assert!(
            stride > 0 && kh <= h + 2 * padding && kw <= w + 2 * padding,
            "{kh}x{kw} kernel, stride {stride}, padding {padding}, on {:?}",
            self.shape()
        );
        let conv = Conv {
            n,
            c,
            h,
            w,
            out,
            kh,
            kw,
            stride,
            padding,
        };
        let (lh, lw, k) = (conv.lh(), conv.lw(), c * kh * kw);
        // `[n * lh * lw, k]`: one row per output position.
        let windows = move |x: &Tensor| {
            let p = (padding, padding);
            let x = if padding > 0 {
                x.pad(&[(0, 0), (0, 0), p, p])
            } else {
                x.clone()
            };
            x.windows(kh, kw, stride).reshape(&[n * lh * lw, k])
        };
        let Some(buf) = self.device().0.conv2d(&self.0.buf, &weight.0.buf, conv) else {
            return windows(self)
                .mm(&weight.reshape(&[out, k]), false, true)
                .reshape(&[n, lh, lw, out])
                .permute(&[0, 3, 1, 2]);
        };
        Tensor::op(
            buf,
            vec![n, out, lh, lw],
            &[self, weight],
            move |x, _, g| {
                let (dev, gb) = (&g.device().0, &g.0.buf);
                let leaf =
                    |b: Buf, t: &Tensor| Tensor::leaf(g.device(), b, t.shape().to_vec(), false);
                // `[n * lh * lw, out]`, for the gradients that the backend does not fuse.
                let rows = || g.permute(&[0, 2, 3, 1]).reshape(&[n * lh * lw, out]);
                let gx = x[0].0.requires_grad.then(|| {
                    if let Some(b) = dev.conv2d_input_grad(gb, &x[1].0.buf, conv) {
                        return leaf(b, &x[0]);
                    }
                    let cols = rows().mm(&x[1].reshape(&[out, k]), false, false);
                    let win = Windows {
                        n,
                        c,
                        h: h + 2 * padding,
                        w: w + 2 * padding,
                        kh,
                        kw,
                        stride,
                    };
                    let buf = g.device().0.fold(&cols.0.buf, win);
                    let gx = Tensor::leaf(g.device(), buf, vec![n, c, win.h, win.w], false);
                    if padding > 0 {
                        gx.narrow(2, padding, h).narrow(3, padding, w)
                    } else {
                        gx
                    }
                });
                let gw = x[1].0.requires_grad.then(|| {
                    match dev.conv2d_weight_grad(gb, &x[0].0.buf, conv) {
                        Some(b) => leaf(b, &x[1]),
                        None => rows()
                            .mm(&windows(&x[0]), true, false)
                            .reshape(x[1].shape()),
                    }
                });
                vec![gx, gw]
            },
        )
    }

    /// Max pooling with square windows. Elements tied for the maximum share the gradient evenly.
    pub fn max_pool2d(&self, size: usize, stride: usize) -> Tensor {
        let &[n, c, h, w] = self.shape() else {
            panic!("expected [n, c, h, w], got {:?}", self.shape())
        };
        assert!(
            stride > 0 && size <= h && size <= w,
            "{size}x{size} window, stride {stride}, on {:?}",
            self.shape()
        );
        // Every channel as an image of its own.
        let planes = Windows {
            n: n * c,
            c: 1,
            h,
            w,
            kh: size,
            kw: size,
            stride,
        };
        let (lh, lw) = (planes.lh(), planes.lw());
        if let Some(buf) = self.device().0.max_pool2d(&self.0.buf, planes) {
            return Tensor::op(buf, vec![n, c, lh, lw], &[self], move |x, y, g| {
                let gx = g
                    .device()
                    .0
                    .max_pool2d_grad(&x[0].0.buf, &y.0.buf, &g.0.buf, planes)
                    .expect("a backend that pools must also return the gradient");
                vec![Some(Tensor::leaf(
                    g.device(),
                    gx,
                    x[0].shape().to_vec(),
                    false,
                ))]
            });
        }
        let win = self.reshape(&[n * c, 1, h, w]).windows(size, size, stride);
        let (lh, lw) = (win.shape()[1], win.shape()[2]);
        win.reshape(&[n, c, lh, lw, size * size])
            .max_axis(-1)
            .reshape(&[n, c, lh, lw])
    }

    // ---- losses ----

    pub fn log_softmax(&self, axis: isize) -> Tensor {
        self.fused_softmax(axis, true).unwrap_or_else(|| {
            // The shift cancels out, so it needs no gradient.
            let x = self - &self.detach().max_axis(axis);
            &x - &x.exp().sum_axis(axis).ln()
        })
    }
    pub fn softmax(&self, axis: isize) -> Tensor {
        self.fused_softmax(axis, false).unwrap_or_else(|| {
            let e = (self - &self.detach().max_axis(axis)).exp();
            &e / &e.sum_axis(axis)
        })
    }
    /// Softmax in one backend call, where the backend has one.
    fn fused_softmax(&self, axis: isize, log: bool) -> Option<Tensor> {
        let axis = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(axis);
        let buf = self.device().0.softmax(&self.0.buf, outer, n, inner, log)?;
        let axis = axis as isize;
        let shape = self.0.shape.clone();
        Some(Tensor::op(buf, shape, &[self], move |_, y, g| {
            vec![Some(if log {
                g - &(&y.exp() * &g.sum_axis(axis))
            } else {
                let gy = g * y;
                &gy - &(y * &gy.sum_axis(axis))
            })]
        }))
    }
    /// Mean cross-entropy of `[n, classes]` logits against class indices.
    pub fn cross_entropy(&self, targets: &[u32]) -> Tensor {
        let &[n, classes] = self.shape() else {
            panic!("expected [n, classes], got {:?}", self.shape())
        };
        assert_eq!(n, targets.len(), "one target per row");
        let mut hot = vec![0.0; n * classes];
        for (row, &t) in hot.chunks_mut(classes).zip(targets) {
            row[t as usize] = -1.0 / n as f32;
        }
        (&self.log_softmax(1) * &Tensor::from_vec(hot, &[n, classes], self.device())).sum()
    }
    pub fn mse(&self, target: &Tensor) -> Tensor {
        assert_eq!(self.shape(), target.shape(), "mse needs equal shapes");
        (self - target).square().mean()
    }
}

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor{:?} on {:?}", self.shape(), self.device())
    }
}

macro_rules! operator {
    ($trait:ident, $method:ident, $op:expr, $grad:expr, $scalar:expr) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                self.binary(rhs, $op, $grad)
            }
        }
        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor {
                std::ops::$trait::$method(&self, &rhs)
            }
        }
        impl std::ops::$trait<f32> for &Tensor {
            type Output = Tensor;
            fn $method(self, c: f32) -> Tensor {
                let scalar: fn(&Tensor, f32) -> Tensor = $scalar;
                scalar(self, c)
            }
        }
        impl std::ops::$trait<f32> for Tensor {
            type Output = Tensor;
            fn $method(self, c: f32) -> Tensor {
                std::ops::$trait::$method(&self, c)
            }
        }
    };
}

operator!(
    Add,
    add,
    Binary::Add,
    |_, _, _, g| [Some(g.clone()), Some(g.clone())],
    |a, c| a.add_scalar(c)
);
operator!(
    Sub,
    sub,
    Binary::Sub,
    |_, _, _, g| [Some(g.clone()), Some(g.neg())],
    |a, c| a.add_scalar(-c)
);
operator!(
    Mul,
    mul,
    Binary::Mul,
    |a, b, _, g| [
        a.0.requires_grad.then(|| g * b),
        b.0.requires_grad.then(|| g * a)
    ],
    |a, c| a.mul_scalar(c)
);
operator!(
    Div,
    div,
    Binary::Div,
    |a, b, y, g| [
        a.0.requires_grad.then(|| g / b),
        b.0.requires_grad.then(|| (g * y).neg() / b.clone())
    ],
    |a, c| a.mul_scalar(1.0 / c)
);
