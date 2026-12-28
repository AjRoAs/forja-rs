//! Statistics of lines in one pass of the backend, with their gradients. Every caller has a
//! composition of basic operations for the devices and types without one.

use super::*;
use crate::backend::{Aggregate, Statistic};

impl Tensor {
    /// `op` over axis `d`, kept with size 1, without history.
    pub(super) fn aggregated(&self, op: Statistic, d: usize, by: f32) -> Option<Tensor> {
        let (buf, shape, dtype) = self.aggregate_buffer(op, d, by, false)?;
        Some(Tensor::typed_leaf(self.device(), buf, shape, dtype, false))
    }

    /// The same with what [`Aggregate::both`] adds: the result and the other one.
    pub(super) fn aggregated_both(&self, op: Statistic, d: usize, by: f32) -> Option<[Tensor; 2]> {
        let (buf, shape, _) = self.aggregate_buffer(op, d, by, true)?;
        let len = numel(&shape);
        let part = |i: usize, dtype: DType| {
            let view = View { offset: i * len, sizes: vec![len], strides: vec![1] };
            let buf = self.device().0.gather(&buf, &view);
            Tensor::typed_leaf(self.device(), buf, shape.clone(), dtype, false)
        };
        let second = if op.is_position() { DType::I32 } else { self.dtype() };
        Some([part(0, self.dtype()), part(1, second)])
    }

    /// Both results of [`Tensor::aggregated_both`] one after the other, for statistics in the type of this tensor.
    pub(super) fn aggregated_together(&self, op: Statistic, d: usize, by: f32) -> Option<Tensor> {
        let (buf, shape, dtype) = self.aggregate_buffer(op, d, by, true)?;
        Some(Tensor::typed_leaf(self.device(), buf, vec![2 * numel(&shape)], dtype, false))
    }

    fn aggregate_buffer(&self, op: Statistic, d: usize, by: f32, both: bool) -> Option<(Buf, Vec<usize>, DType)> {
        let (outer, n, inner) = self.split_at_axis(d);
        let from = self.dtype();
        let bytes = matches!(from, DType::U8 | DType::Bool);
        let to = match op {
            Statistic::Any | Statistic::All => DType::Bool,
            Statistic::Sum if bytes && self.result() == DType::I32 => DType::I32,
            _ => from,
        };
        let s = Aggregate { op, from, to, outer, n, inner, by, both };
        if !s.is_defined() {
            return None;
        }
        let buf = self.device().0.aggregate(&self.0.buf, &s)?;
        profile::work(0, from.words(self.len()) * 4);
        let mut shape = self.0.shape.clone();
        shape[d] = 1;
        Some((buf, shape, if op.is_position() { DType::I32 } else { to }))
    }

    /// A result of [`Tensor::aggregated`] recorded as an operation on this tensor.
    pub(super) fn with_gradient<const SECOND: bool>(
        &self,
        y: Tensor,
        grad: impl Fn(&Tensor, &Tensor, &Tensor) -> Tensor + Send + Sync + 'static,
    ) -> Tensor {
        let (buf, shape, dtype) = (y.0.buf.clone(), y.0.shape.clone(), y.dtype());
        Tensor::rule::<SECOND>(buf, shape, dtype, &[self], move |x, y, g| {
            // Halves are opened once, here, and not by each operation of the gradient.
            let lane = |t: &Tensor| t.to_dtype(t.lane());
            vec![Some(grad(&lane(&x[0]), &lane(y), &lane(g)).to_dtype(x[0].dtype()))]
        })
    }

    /// The sum times `by` of a float type narrower than what operations compute in, or of anything
    /// where `by` is not 1.
    pub(super) fn scaled_sum(&self, d: usize, by: f32) -> Option<Tensor> {
        let y = self.aggregated(Statistic::Sum, d, by)?;
        Some(self.with_gradient::<TWICE>(y, move |x, _, g| (g * by).expand(x.shape())))
    }

    /// The extreme over an axis of a narrow float type. Ties share the gradient evenly.
    pub(super) fn narrow_extreme(&self, op: Statistic, d: usize) -> Option<Tensor> {
        Some(self.with_extreme_gradient(self.aggregated(op, d, 1.0)?, d))
    }
    pub(super) fn with_extreme_gradient(&self, y: Tensor, d: usize) -> Tensor {
        self.with_gradient::<TWICE>(y, move |x, y, g| {
            let mask = x.mask(Binary::Eq, y);
            &mask * &(g / &mask.sum_axis(d as isize))
        })
    }
    /// The extreme of what is not NaN. A line of only NaN gives no gradient.
    pub(super) fn extreme_but_nan(&self, op: Statistic, d: usize) -> Option<Tensor> {
        let y = self.aggregated(op, d, 1.0)?;
        Some(self.with_gradient::<TWICE>(y, move |x, y, g| {
            let mask = x.mask(Binary::Eq, y);
            (g / &mask.sum_axis(d as isize)).keep(&mask)
        }))
    }

    /// `sum((x - mean)^2) / by`.
    pub(super) fn variance(&self, d: usize, by: f64) -> Option<Tensor> {
        let y = self.aggregated(Statistic::Var, d, by as f32)?;
        Some(self.with_gradient::<TWICE>(y, move |x, _, g| {
            let centered = x - &x.mean_axis(d as isize);
            &centered * &g.mul_f64(2.0 / by)
        }))
    }

    pub(super) fn log_sum_exp(&self, d: usize) -> Option<Tensor> {
        let y = self.aggregated(Statistic::LogSumExp, d, 1.0)?;
        Some(self.with_gradient::<TWICE>(y, |x, y, g| {
            if NO_GRAD.get() {
                return &(x - y).exp() * g;
            }
            // The rounded y can equal the maximum even for several maxima.
            // Treat it as a common shift and keep the normalization in the graph.
            let weights = (x - &y.detach()).exp();
            &(&weights / &weights.sum_to(y.shape())) * g
        }))
    }

    /// The norm `p` over axis `d`, for a finite `p` from 1 on.
    pub(super) fn norm_of(&self, p: f32, d: usize) -> Option<Tensor> {
        let (op, by) = match p {
            1.0 => (Statistic::Norm1, 1.0),
            2.0 => (Statistic::Norm2, 1.0),
            // Below 1 the slope is infinite at 0.
            p if p > 1.0 && p.is_finite() => (Statistic::NormP, p),
            _ => return None,
        };
        let y = self.aggregated(op, d, by)?;
        Some(self.with_gradient::<TWICE>(y, move |x, y, g| {
            // 0 at 0.
            let sign = &x.step() - &x.neg().step();
            if p == 1.0 {
                return &sign * g;
            }
            // sign(x) (|x| / y)^(p - 1), and 0 for a line of zeros.
            let part = if NO_GRAD.get() { x / y } else { x / &y.masked_fill(&y.eq(0.0), 1.0) };
            let slope = if p == 2.0 { part } else { &sign * &part.abs().powf(p - 1.0) };
            (g * &slope).keep(&y.ne(0.0))
        }))
    }

    /// Adjacent axes as one: this tensor with them joined, and the axis they became.
    pub(super) fn joined_axes(&self, axes: &[isize]) -> Option<(Tensor, usize)> {
        let mut dims: Vec<usize> = axes.iter().map(|&a| self.axis(a)).collect();
        dims.sort_unstable();
        dims.dedup();
        let (&first, &last) = (dims.first()?, dims.last()?);
        // Axes of size 1 between them change nothing.
        if (first..=last).any(|d| !dims.contains(&d) && self.shape()[d] != 1) {
            return None;
        }
        if first == last {
            return Some((self.clone(), first));
        }
        let mut shape = self.shape()[..first].to_vec();
        shape.push(numel(&self.shape()[first..=last]));
        shape.extend(&self.shape()[last + 1..]);
        Some((self.reshape(&shape), first))
    }
}
