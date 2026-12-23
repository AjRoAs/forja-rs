//! Elementwise functions, selection by masks and reductions beyond sums and maxima.

use super::*;

impl Tensor {
    pub fn sin(&self) -> Tensor {
        self.unary(Unary::Sin, |x, _, g| g * &x.cos())
    }
    pub fn cos(&self) -> Tensor {
        self.unary(Unary::Cos, |x, _, g| (g * &x.sin()).neg())
    }
    /// The error function.
    pub fn erf(&self) -> Tensor {
        self.unary(Unary::Erf, |x, _, g| {
            g * &(&x.square().neg().exp() * std::f32::consts::FRAC_2_SQRT_PI)
        })
    }
    /// `1 - erf(x)`, precise where it is small.
    pub fn erfc(&self) -> Tensor {
        self.unary(Unary::Erfc, |x, _, g| {
            (g * &(&x.square().neg().exp() * std::f32::consts::FRAC_2_SQRT_PI)).neg()
        })
    }
    /// Rounds down. The gradient is 0, as in PyTorch. Integers stay as they are.
    pub fn floor(&self) -> Tensor {
        if !self.dtype().is_float() {
            return self.clone();
        }
        self.unary(Unary::Floor, |_, _, g| g * 0.0)
    }
    pub fn ceil(&self) -> Tensor {
        self.neg().floor().neg()
    }
    /// Rounds to the nearest integer, halves to even, as `torch.round`.
    pub fn round(&self) -> Tensor {
        if !self.dtype().is_float() {
            return self.clone();
        }
        let x = self.detach();
        let r = (&x + 0.5).floor();
        // A tie rounded up to an odd number goes back down.
        let tie = (&r - &x).eq(&Tensor::full(0.5, &[], self.device()));
        let odd = (&r - &(&(&r * 0.5).floor() * 2.0)).ne(&Tensor::zeros(&[], self.device()));
        let fix = tie.to_dtype(DType::I32) * odd.to_dtype(DType::I32);
        let y = &r - &fix.to_dtype(r.dtype());
        Tensor::typed_op(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[self], |_, _, g| {
            vec![Some(g * 0.0)]
        })
    }
    /// Rounds toward zero.
    pub fn trunc(&self) -> Tensor {
        let down = self.floor();
        let negative = self.lt(&Tensor::zeros(&[], self.device()));
        Tensor::where_(&negative, &self.ceil(), &down)
    }
    /// -1, 0 or 1. Not differentiable.
    pub fn sign(&self) -> Tensor {
        let x = self.detach();
        let zero = Tensor::zeros(&[], self.device()).to_dtype(self.dtype().result());
        let pos = x.gt(&zero).to_dtype(DType::I32);
        let neg = x.lt(&zero).to_dtype(DType::I32);
        let s = &pos - &neg;
        if self.dtype().is_float() { s.to_dtype(self.dtype()) } else { s }
    }
    pub fn recip(&self) -> Tensor {
        &Tensor::full(1.0, &[], self.device()).to_dtype(self.dtype().result()) / self
    }

    // ---- activations ----

    /// `x * sigmoid(x)`, also called swish.
    pub fn silu(&self) -> Tensor {
        self * &self.sigmoid()
    }
    /// GELU with the error function, PyTorch's default (`approximate="none"`).
    /// Written with `erfc`, so that it keeps its digits for negative `x`, where `1 + erf` cancels.
    pub fn gelu_erf(&self) -> Tensor {
        &(self * 0.5) * &(self * -std::f32::consts::FRAC_1_SQRT_2).erfc()
    }
    /// `ln(1 + e^x)`, without overflowing for large `x`.
    pub fn softplus(&self) -> Tensor {
        &self.relu() + &(self.abs().neg().exp() + 1.0).ln()
    }
    pub fn leaky_relu(&self, slope: f32) -> Tensor {
        &self.relu() - &(&self.neg().relu() * slope)
    }
    /// `x` for positive `x`, else `alpha * (e^x - 1)`.
    pub fn elu(&self, alpha: f32) -> Tensor {
        let neg = self.neg().relu().neg();
        &self.relu() + &(&(neg.exp() - 1.0) * alpha)
    }
    /// `clamp(alpha * x + beta, 0, 1)`; PyTorch's `hardsigmoid` has `alpha = 1/6`, `beta = 0.5`.
    pub fn hard_sigmoid(&self, alpha: f32, beta: f32) -> Tensor {
        (&(self * alpha) + beta).clamp(0.0, 1.0)
    }
    pub fn hard_swish(&self) -> Tensor {
        self * &self.hard_sigmoid(1.0 / 6.0, 0.5)
    }
    pub fn mish(&self) -> Tensor {
        self * &self.softplus().tanh()
    }
    /// Gated linear unit: the first half of `axis` times the sigmoid of the second.
    pub fn glu(&self, axis: isize) -> Tensor {
        let d = self.axis(axis);
        let half = self.shape()[d] / 2;
        &self.narrow(d as isize, 0, half) * &self.narrow(d as isize, half, half).sigmoid()
    }

    // ---- two inputs ----

    /// Elementwise maximum, NaN if either side is. Ties share the gradient evenly, as in PyTorch.
    pub fn maximum(&self, rhs: impl Operand) -> Tensor {
        self.extremum(&rhs.operand(self), Binary::Max)
    }
    pub fn minimum(&self, rhs: impl Operand) -> Tensor {
        self.extremum(&rhs.operand(self), Binary::Min)
    }
    fn extremum(&self, rhs: &Tensor, op: Binary) -> Tensor {
        self.binary(rhs, op, move |a, b, _, g| {
            let ty = g.dtype();
            let half_ties = &a.mask(Binary::Eq, b).to_dtype(ty) * 0.5;
            let (lt, gt) = (a.mask(Binary::Lt, b).to_dtype(ty), b.mask(Binary::Lt, a).to_dtype(ty));
            let (wins_a, wins_b) = if op == Binary::Max { (gt, lt) } else { (lt, gt) };
            [
                a.0.requires_grad.then(|| g * &(&wins_a + &half_ties)),
                b.0.requires_grad.then(|| g * &(&wins_b + &half_ties)),
            ]
        })
    }
    /// `self^rhs`. A negative base needs a whole exponent, else the result is NaN. Integers are
    /// exact and wrap around; a negative exponent truncates them, and gives 0 for a base of 0.
    pub fn pow(&self, rhs: impl Operand) -> Tensor {
        self.binary(&rhs.operand(self), Binary::Pow, |a, b, y, g| {
            [
                // `x^0` and `0^y` are constant, where the formulas give 0 * inf.
                a.0.requires_grad.then(|| g * &(b * &a.pow(&(b - 1.0))).keep(&b.ne(0.0))),
                b.0.requires_grad.then(|| g * &(y * &a.ln()).keep(&!(&a.eq(0.0) & &b.ge(0.0)))),
            ]
        })
    }
    /// `self` where `mask` is not 0, else 0, even where `self` is infinite or NaN.
    pub(crate) fn keep(&self, mask: &Tensor) -> Tensor {
        let mask = mask.detach();
        self.binary(&mask, Binary::Keep, |_, m, _, g| [Some(g.keep(m)), None])
    }
    /// `a` where `cond` holds, else `b`, as `torch.where`. Infinities and NaN on the side not taken
    /// do not leak into the result or the gradients.
    pub fn where_(cond: &Tensor, a: &Tensor, b: &Tensor) -> Tensor {
        let dtype = a.dtype().promote(b.dtype());
        let (a, b) = (a.to_dtype(dtype.lane()), b.to_dtype(dtype.lane()));
        let yes = cond.to_dtype(DType::Bool);
        let no = cond.eq(&Tensor::zeros(&[], cond.device()));
        let y = &a.keep(&yes) + &b.keep(&no);
        if dtype.is_float() { y.to_dtype(dtype) } else { y }
    }
    /// `value` where `mask` holds.
    pub fn masked_fill(&self, mask: &Tensor, value: f32) -> Tensor {
        let v = Tensor::full(value, &[], self.device()).to_dtype(self.dtype().result());
        Tensor::where_(mask, &v, self)
    }
    /// Limits every value to `[lo, hi]`. As in PyTorch, values on a bound get no gradient.
    pub fn clamp(&self, lo: f32, hi: f32) -> Tensor {
        let lo_t = Tensor::full(lo, &[], self.device()).to_dtype(self.dtype().result());
        let hi_t = Tensor::full(hi, &[], self.device()).to_dtype(self.dtype().result());
        let y = no_grad(|| self.maximum(&lo_t).minimum(&hi_t));
        Tensor::typed_op(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[self], move |x, _, g| {
            let (lo, hi) = (Tensor::full(lo, &[], g.device()), Tensor::full(hi, &[], g.device()));
            let inside = &x[0].mask(Binary::Lt, &hi).to_dtype(DType::I32)
                * &lo.mask(Binary::Lt, &x[0]).to_dtype(DType::I32);
            vec![Some(g * &inside.to_dtype(g.dtype()))]
        })
    }

    // ---- reductions ----

    /// Minimum over one axis, kept with size 1. Ties share the gradient evenly.
    pub fn min_axis(&self, axis: isize) -> Tensor {
        self.extreme_axis(axis, Reduce::Min)
    }
    fn extreme_axis(&self, axis: isize, op: Reduce) -> Tensor {
        if op == Reduce::Max {
            return self.max_axis(axis);
        }
        if !self.is_wide() {
            return self.as_words(|x| x.extreme_axis(axis, op));
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        assert!(n > 0, "minimum over an empty axis");
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        let buf = self.device().0.reduce(self.dtype(), op, &self.0.buf, outer, n, inner);
        Tensor::typed_op(buf, shape, self.dtype(), &[self], move |x, y, g| {
            let mask = x[0].mask(Binary::Eq, y);
            vec![Some(&mask * &(g / &mask.sum_axis(d as isize)))]
        })
    }
    /// Product over one axis, kept with size 1.
    pub fn prod_axis(&self, axis: isize) -> Tensor {
        if !self.is_wide() {
            let y = self.to_dtype(self.dtype().lane()).prod_axis(axis);
            return y.to_dtype(self.dtype().result());
        }
        let d = self.axis(axis);
        let (outer, n, inner) = self.split_at_axis(d);
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        if n == 0 {
            return Tensor::full(1.0, &shape, self.device()).to_dtype(self.dtype());
        }
        let buf = self.device().0.reduce(self.dtype(), Reduce::Prod, &self.0.buf, outer, n, inner);
        Tensor::typed_op(buf, shape, self.dtype(), &[self], move |x, _, g| {
            // The product of the others: dividing works if zeros are left out of it. With one zero
            // only that element has a gradient, and with more none has.
            let zero = x[0].eq(0.0);
            let zeros = zero.to_dtype(DType::I32).sum_axis(axis);
            let x = x[0].masked_fill(&zero, 1.0);
            let counts = &zeros.eq(0) | &(&zeros.eq(1) & &zero);
            vec![Some((&(g * &x.prod_axis(axis)) / &x).keep(&counts))]
        })
    }
    /// Sum over several axes, each kept with size 1.
    pub fn sum_axes(&self, axes: &[isize]) -> Tensor {
        axes.iter().fold(self.clone(), |t, &a| t.sum_axis(a))
    }
    pub fn mean_axes(&self, axes: &[isize]) -> Tensor {
        self.as_float(|x| {
            let count: usize = axes.iter().map(|&a| x.shape()[x.axis(a)]).product();
            &x.sum_axes(axes) * (1.0 / count as f32)
        })
    }
    /// Biased variance (divided by the count) over several axes, kept with size 1.
    pub fn var_axes(&self, axes: &[isize]) -> Tensor {
        self.as_float(|x| (x - &x.mean_axes(axes)).square().mean_axes(axes))
    }
    /// `ln(sum(exp(x)))` over one axis, kept with size 1, without overflowing. The maxima stay out
    /// of the sum, `m + ln_1p(rest + maxima - 1)`, so that a sum of 1 plus tiny terms keeps them.
    pub fn logsumexp_axis(&self, axis: isize) -> Tensor {
        self.as_float(|x| {
            let m = x.max_axis(axis);
            // An axis of infinities would give NaN; their shift is 0 instead.
            let finite = m.detach().abs().lt(&Tensor::full(f32::INFINITY, &[], x.device()));
            let m = m.keep(&finite);
            let top = x.detach().mask(Binary::Eq, &m.detach()).to_dtype(DType::I32);
            let below = top.eq(&Tensor::zeros(&[], x.device()));
            let rest = (x - &m).exp().keep(&below).sum_axis(axis);
            let ties = top.sum_axis(axis).to_dtype(DType::F32);
            // The gradient of `m` gives the maxima their share: 1 - rest / sum.
            &m + &(&rest + &(ties - 1.0)).log1p()
        })
    }
    /// `ln(1 + x)`, precise for small `x`.
    pub fn log1p(&self) -> Tensor {
        let y = no_grad(|| {
            self.as_float(|x| {
                // Near 0, as `2 atanh(s)`. WGSL bounds the error of `log` near 1 by an absolute
                // 2^-21, so no formula with `ln(1 + x)` is precise there.
                let s = x / &(x + 2.0);
                let z = s.square();
                let mut p = &z * (1.0 / 7.0) + 1.0 / 5.0;
                for c in [1.0 / 3.0, 1.0] {
                    p = &p * &z + c;
                }
                Tensor::where_(&x.abs().lt(0.25), &(&(&s * 2.0) * &p), &(x + 1.0).ln())
            })
        });
        Tensor::typed_op(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[self], |x, _, g| {
            vec![Some(g / &(&x[0] + 1.0))]
        })
    }
    /// `e^x - 1`, precise for small `x`.
    pub fn expm1(&self) -> Tensor {
        let y = no_grad(|| self.as_float(|x| &(x * 0.5).tanh() * &(x.exp() + 1.0)));
        Tensor::typed_op(y.0.buf.clone(), y.shape().to_vec(), y.dtype(), &[self], |_, y, g| {
            vec![Some(g * &(y + 1.0))]
        })
    }
    /// Index of the first maximum along `axis`, as `I32` of the same rank with size 1 there.
    pub fn argmax_axis(&self, axis: isize) -> Tensor {
        self.arg_extreme(axis, false)
    }
    pub fn argmin_axis(&self, axis: isize) -> Tensor {
        self.arg_extreme(axis, true)
    }
    fn arg_extreme(&self, axis: isize, min: bool) -> Tensor {
        let x = self.detach();
        let d = x.axis(axis);
        let n = x.shape()[d];
        let best = if min { x.min_axis(axis) } else { x.max_axis(axis) };
        // NaN is never equal to itself: a NaN maximum takes the first NaN, as PyTorch does.
        let hit = x.mask(Binary::Eq, &best).to_dtype(DType::I32)
            + (x.ne(&x).to_dtype(DType::I32) * best.ne(&best).to_dtype(DType::I32));
        let mut shape = vec![1; x.rank()];
        shape[d] = n;
        let iota = Tensor::from_i32((0..n as i32).collect(), &shape, x.device());
        // The smallest index that hits: n - max(hit * (n - i)).
        let score = &hit.to_dtype(DType::Bool).to_dtype(DType::I32) * &(&iota * -1.0 + n as f32);
        &(&score.max_axis(axis) * -1.0) + n as f32
    }
    /// Running sum along `axis`. `exclusive` leaves each element out of its own sum; `reverse`
    /// sums from the end.
    pub fn cumsum(&self, axis: isize, exclusive: bool, reverse: bool) -> Tensor {
        self.scan(axis, exclusive, reverse, 0.0, |a, b| a + b)
    }
    /// Running product along `axis`, as [`Tensor::cumsum`]. The gradient is exact where the input
    /// has zeros: it never divides.
    pub fn cumprod(&self, axis: isize, exclusive: bool, reverse: bool) -> Tensor {
        self.scan(axis, exclusive, reverse, 1.0, |a, b| a * b)
    }
    /// `ln(cumsum(exp(x)))` along `axis` without overflowing, as `torch.logcumsumexp` and ONNX
    /// `LogCumSumExp`. An exclusive scan starts at `-inf`.
    pub fn logcumsumexp(&self, axis: isize, exclusive: bool, reverse: bool) -> Tensor {
        self.as_float(|x| x.scan(axis, exclusive, reverse, f32::NEG_INFINITY, Tensor::logaddexp))
    }
    /// `ln(e^self + e^rhs)` without overflowing, as `torch.logaddexp`.
    pub fn logaddexp(&self, rhs: &Tensor) -> Tensor {
        self.as_float(|a| {
            let b = rhs.to_dtype(a.dtype());
            // The larger one is factored out; infinities and NaN shift by 0 instead.
            let m = a.detach().maximum(&b.detach());
            let finite = m.abs().lt(&Tensor::full(f32::INFINITY, &[], a.device()));
            let m = m.keep(&finite);
            &m + &(&(a - &m).exp() + &(&b - &m).exp()).ln()
        })
    }
    /// One LSTM step in one pass of the backend, `(h, c)` from the gates and the cell state, when
    /// no gradient is wanted: [`crate::nn::lstm`] composes it otherwise.
    pub(crate) fn lstm_cell(gates: &Tensor, c: &Tensor, peephole: Option<&Tensor>) -> Option<(Tensor, Tensor)> {
        let inputs = [Some(gates), Some(c), peephole];
        let inputs = inputs.iter().flatten();
        let tracked = !NO_GRAD.get() && inputs.clone().any(|t| t.0.requires_grad);
        if tracked || inputs.clone().any(|t| t.dtype() != DType::F32) {
            return None;
        }
        let (batch, hidden) = (c.shape()[0], c.shape()[1]);
        let buf = gates.device().0.lstm_cell(&gates.0.buf, &c.0.buf, peephole.map(|p| &p.0.buf), batch, hidden)?;
        let both = Tensor::leaf(gates.device(), buf, vec![batch, 2 * hidden], false);
        Some((both.narrow(1, 0, hidden), both.narrow(1, hidden, hidden)))
    }
    /// An inclusive scan with `op`, an associative operation whose identity is `identity`, in
    /// `log2(n)` doubling steps: after step `s` each element holds the `2^s` up to it.
    fn scan(&self, axis: isize, exclusive: bool, reverse: bool, identity: f32, op: impl Fn(&Tensor, &Tensor) -> Tensor) -> Tensor {
        let d = self.axis(axis);
        let mut x = if reverse { self.flip(&[d as isize]) } else { self.clone() };
        let n = x.shape()[d];
        let shift = |t: &Tensor, by: usize| {
            let mut pads = vec![(0, 0); t.rank()];
            pads[d] = (by, 0);
            t.narrow(d as isize, 0, n - by).pad_value(&pads, identity)
        };
        if exclusive && n > 0 {
            x = shift(&x, 1);
        }
        let mut step = 1;
        while step < n {
            x = op(&x, &shift(&x, step));
            step *= 2;
        }
        if reverse { x.flip(&[d as isize]) } else { x }
    }
}
