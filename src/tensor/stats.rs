//! Extremes and products over several axes or the whole tensor, running extremes and statistics.

use super::*;

impl Tensor {
    /// Runs `f`, a reduction of the last axis, over all of `axes` at once, each kept with size 1.
    /// One reduction after another would share the gradient of ties unevenly.
    /// The shape that reducing these axes leaves.
    pub(super) fn reduced(&self, axes: &[isize]) -> Vec<usize> {
        let mut shape = self.0.shape.clone();
        axes.iter().for_each(|&a| shape[self.axis(a)] = 1);
        shape
    }
    fn over_axes(&self, axes: &[isize], f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        if self.dtype().is_quantized() {
            return self.to_dtype(DType::F32).over_axes(axes, f);
        }
        let mut dims: Vec<usize> = axes.iter().map(|&a| self.axis(a)).collect();
        dims.sort_unstable();
        dims.dedup();
        let mut order: Vec<usize> = (0..self.rank()).filter(|d| !dims.contains(d)).collect();
        let size = |dims: &[usize]| dims.iter().map(|&d| self.shape()[d]).product::<usize>();
        let flat = [size(&order), size(&dims)];
        order.extend(&dims);
        let mut shape = self.0.shape.clone();
        dims.iter().for_each(|&d| shape[d] = 1);
        let x = if order.is_sorted() {
            self.clone()
        } else {
            self.permute(&order)
        };
        f(&x.reshape(&flat)).reshape(&shape)
    }
    fn whole(&self, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        f(&self.reshape(&[self.len()])).reshape(&[])
    }

    /// The largest element, with shape `[]`. NaN if there is one, as every maximum and minimum
    /// here but the `nan_` ones. Ties share the gradient evenly.
    pub fn max(&self) -> Tensor {
        self.whole(|x| x.max_axis(0))
    }
    /// The smallest element, with shape `[]`.
    pub fn min(&self) -> Tensor {
        self.whole(|x| x.min_axis(0))
    }
    /// The product of all elements, with shape `[]`.
    pub fn prod(&self) -> Tensor {
        self.whole(|x| x.prod_axis(0))
    }
    /// Maximum over several axes, each kept with size 1: `torch.amax`.
    pub fn max_axes(&self, axes: &[isize]) -> Tensor {
        self.over_axes(axes, |x| x.max_axis(-1))
    }
    /// Minimum over several axes, each kept with size 1: `torch.amin`.
    pub fn min_axes(&self, axes: &[isize]) -> Tensor {
        self.over_axes(axes, |x| x.min_axis(-1))
    }
    /// Product over several axes, each kept with size 1.
    pub fn prod_axes(&self, axes: &[isize]) -> Tensor {
        self.over_axes(axes, |x| x.prod_axis(-1))
    }
    /// The largest element that is not NaN; NaN if all are.
    pub fn nan_max(&self) -> Tensor {
        self.whole(|x| x.nan_max_axis(0))
    }
    /// The smallest element that is not NaN; NaN if all are.
    pub fn nan_min(&self) -> Tensor {
        self.whole(|x| x.nan_min_axis(0))
    }
    /// [`Tensor::nan_max`] over one axis, kept with size 1.
    pub fn nan_max_axis(&self, axis: isize) -> Tensor {
        self.skip_nan(axis, f32::NEG_INFINITY, |x| x.max_axis(axis))
    }
    /// [`Tensor::nan_min`] over one axis, kept with size 1.
    pub fn nan_min_axis(&self, axis: isize) -> Tensor {
        self.skip_nan(axis, f32::INFINITY, |x| x.min_axis(axis))
    }
    fn skip_nan(&self, axis: isize, identity: f32, f: impl FnOnce(&Tensor) -> Tensor) -> Tensor {
        if !self.dtype().is_float() {
            return f(self);
        }
        let op = if identity < 0.0 { Statistic::NanMax } else { Statistic::NanMin };
        if let Some(y) = self.extreme_but_nan(op, self.axis(axis)) {
            return y;
        }
        let nan = self.is_nan();
        f(&self.masked_fill(&nan, identity)).masked_fill(&nan.all_axis(axis), f32::NAN)
    }
    /// [`Tensor::max_axis`] and [`Tensor::argmax_axis`]: the values and the index of the first
    /// maximum.
    pub fn max_with_indices(&self, axis: isize) -> (Tensor, Tensor) {
        self.extreme_with_indices(axis, false)
    }
    /// [`Tensor::min_axis`] and [`Tensor::argmin_axis`]: the values and the index of the first
    /// minimum.
    pub fn min_with_indices(&self, axis: isize) -> (Tensor, Tensor) {
        self.extreme_with_indices(axis, true)
    }
    fn extreme_with_indices(&self, axis: isize, min: bool) -> (Tensor, Tensor) {
        let op = if min { Statistic::ArgMin } else { Statistic::ArgMax };
        let d = self.axis(axis);
        if let Some([y, at]) = self.aggregated_both(op, d, 1.0) {
            return (self.with_extreme_gradient(y, d), at);
        }
        if min {
            (self.min_axis(axis), self.argmin_axis(axis))
        } else {
            (self.max_axis(axis), self.argmax_axis(axis))
        }
    }

    // ---- running extremes ----

    /// The maximum so far along `axis` and its index, the last one if it repeats, as
    /// `torch.cummax`. From the first NaN on, it is NaN.
    pub fn cummax(&self, axis: isize) -> (Tensor, Tensor) {
        self.running(axis, false)
    }
    /// The minimum so far along `axis` and its index, as `torch.cummin`: see [`Tensor::cummax`].
    pub fn cummin(&self, axis: isize) -> (Tensor, Tensor) {
        self.running(axis, true)
    }
    fn running(&self, axis: isize, min: bool) -> (Tensor, Tensor) {
        if self.dtype().is_quantized() {
            return self.to_dtype(DType::F32).running(axis, min);
        }
        let d = self.axis(axis);
        if let Some(both) = self.running_with(d, min) {
            return both;
        }
        let op = if min { |a: &Tensor, b: &Tensor| a.minimum(b) } else { |a: &Tensor, b: &Tensor| a.maximum(b) };
        let (axis, n) = (d as isize, self.shape()[d]);
        // Doubling: after step `s` each element covers the `2^s` up to it.
        let scan = |x: Tensor, op: fn(&Tensor, &Tensor) -> Tensor| {
            let (mut x, mut step) = (x, 1);
            while step < n {
                let rest = op(
                    &x.narrow(axis, step, n - step),
                    &x.narrow(axis, 0, n - step),
                );
                x = Tensor::cat(&[&x.narrow(axis, 0, step), &rest], axis);
                step *= 2;
            }
            x
        };
        let (best, idx) = no_grad(|| {
            let x = self.detach();
            let best = scan(x.clone(), op);
            let hit = &x.eq(&best) | &x.is_nan();
            let mut line = vec![1; self.rank()];
            line[d] = n;
            let positions = Tensor::from_i32((0..n as i32).collect(), &line, self.device());
            let idx = scan(positions.expand(self.shape()).keep(&hit), |a, b| {
                a.maximum(b)
            });
            (best, idx)
        });
        (self.picked(&best, d, &idx), idx)
    }
    /// [`Tensor::running`] in one operation of the backend, if it has it.
    fn running_with(&self, d: usize, min: bool) -> Option<(Tensor, Tensor)> {
        if self.is_empty() {
            return None;
        }
        let x = self.detach().to_dtype(self.lane());
        let (outer, n, inner) = self.split_at_axis(d);
        profile::work(x.len(), 4 * x.len());
        let both = self.device().0.running_extreme(x.dtype(), &x.0.buf, [outer, n, inner], min)?;
        let [best, idx] = both;
        let shape = || self.shape().to_vec();
        let best = Tensor::typed_leaf(self.device(), best, shape(), x.dtype(), false);
        let idx = Tensor::typed_leaf(self.device(), idx, shape(), DType::I32, false);
        // The type of `maximum`.
        Some((self.picked(&best.to_dtype(self.result()), d, &idx), idx))
    }

    // ---- statistics ----

    /// The median over one axis, kept with size 1, and its index: the lower one of an even count,
    /// as `torch.median`. NaN if there is one, with its first index.
    pub fn median(&self, axis: isize) -> (Tensor, Tensor) {
        let d = self.axis(axis);
        let n = self.shape()[d];
        assert!(n > 0, "median over an empty axis");
        let (value, idx) = self.sorted_part(d, (n - 1) / 2, 1, false);
        if !self.dtype().is_float() {
            return (value, idx);
        }
        // The first NaN counts as the maximum.
        let top = self.argmax_axis(axis);
        let nan = self.detach().take_along_axis(axis, &top).is_nan();
        let idx = Tensor::where_(&nan, &top, &idx);
        (self.take_along_axis(axis, &idx), idx)
    }
    /// Variance over one axis, kept with size 1, dividing by the count minus `correction`: 1 for a
    /// sample, as PyTorch does by default, or 0 for the whole population.
    pub fn var(&self, axis: isize, correction: usize) -> Tensor {
        let d = self.axis(axis);
        if let Some(y) = self.variance(d, self.shape()[d] as f64 - correction as f64) {
            return y;
        }
        self.var_mean(axis, correction).0
    }
    /// [`Tensor::var`] and the mean.
    pub fn var_mean(&self, axis: isize, correction: usize) -> (Tensor, Tensor) {
        let mean = self.mean_axis(axis);
        let n = self.shape()[self.axis(axis)] as f64;
        if let Some(var) = self.variance(self.axis(axis), n - correction as f64) {
            return (var, mean);
        }
        let var = self.as_float(|x| {
            let centered = x - &mean.to_dtype(x.dtype());
            centered
                .square()
                .sum_axis(axis)
                .mul_f64(1.0 / (n - correction as f64))
        });
        (var, mean)
    }
    /// Covariance matrix of the columns of `[.., observations, variables]`, or of the rows of
    /// `[.., variables, observations]`: `axis`, one of the last two, runs over the observations.
    /// Divides as [`Tensor::var`] does.
    pub fn cov(&self, axis: isize, correction: usize) -> Tensor {
        let (d, r) = (self.axis(axis), self.rank());
        assert!(
            r >= 2 && d + 2 >= r,
            "cov over axis {axis} of {:?}: it is not one of the last two",
            self.shape()
        );
        self.as_float(|x| {
            let centered = x - &x.mean_axis(axis);
            let n = x.shape()[d] as f64 - correction as f64;
            // Read transposed where it is: a copy takes as long as a third of the product.
            let rows = d + 1 == r;
            centered.matmul_transposed(&centered, !rows, rows).mul_f64(1.0 / n)
        })
    }
}
