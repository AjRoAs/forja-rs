//! Places in a sorted order: quantiles, searches, counts by value, runs of equal values; and distances
//! between all pairs of points.

use super::*;

/// What a quantile that falls between two values is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Between {
    /// In proportion to how near each one is.
    #[default]
    Linear,
    /// The lower of the two.
    Lower,
    /// The higher of the two.
    Higher,
    /// The nearest one, and halfway the one in an even place.
    Nearest,
    /// Their mean.
    Midpoint,
}

impl Between {
    /// The two places and the weight of the second one.
    fn at(self, place: f64) -> (f64, f64, f64) {
        let (lo, hi) = (libm::floor(place), libm::ceil(place));
        match self {
            Between::Linear => (lo, hi, place - lo),
            Between::Lower => (lo, lo, 0.0),
            Between::Higher => (hi, hi, 0.0),
            Between::Nearest => (libm::rint(place), libm::rint(place), 0.0),
            Between::Midpoint => (lo, hi, if lo == hi { 0.0 } else { 0.5 }),
        }
    }
}

/// Elements of a table of distances computed at once, by the coordinates that go into them.
const PART: usize = 1 << 24;

impl Tensor {
    // ---- quantiles ----

    /// The quantiles `q`, from 0 to 1, of the values along `axis`, which has one entry for each in the
    /// result. NaN where there is any NaN. `torch.quantile` puts that axis first.
    pub fn quantile(&self, q: &[f64], axis: isize, between: Between) -> Tensor {
        check_quantiles(q);
        self.as_float(|x| {
            let d = x.axis(axis);
            let n = x.shape()[d];
            assert!(n > 0, "quantiles of nothing: {:?}", x.shape());
            let sorted = x.sort(axis, false).0;
            let places: Vec<_> = q.iter().map(|q| between.at(q * (n - 1) as f64)).collect();
            let pick = |f: fn(&(f64, f64, f64)) -> f64| {
                let idx: Vec<u32> = places.iter().map(|p| f(p) as u32).collect();
                sorted.index_select(axis, &idx)
            };
            let mut line = vec![1; x.rank()];
            line[d] = q.len();
            let weight = Tensor::from_f64(places.iter().map(|p| p.2).collect(), &line, &Device::cpu());
            let weight = weight.to_dtype(x.dtype()).to_device(x.device());
            let y = mix(&pick(|p| p.0), &pick(|p| p.1), &weight);
            y.masked_fill(&sorted.narrow(axis, n - 1, 1).is_nan(), f32::NAN)
        })
    }
    /// [`Tensor::quantile`] of the values that are not NaN.
    pub fn nan_quantile(&self, q: &[f64], axis: isize) -> Tensor {
        check_quantiles(q);
        self.as_float(|x| {
            let d = x.axis(axis);
            assert!(x.shape()[d] > 0, "quantiles of nothing: {:?}", x.shape());
            let sorted = x.sort(axis, false).0;
            // NaN are last, so the places are those among the others.
            let last = (&(!&x.is_nan()).to_dtype(DType::I32).sum_axis(axis) - 1.0).maximum(0);
            let mut line = vec![1; x.rank()];
            line[d] = q.len();
            let q = Tensor::from_f64(q.to_vec(), &line, &Device::cpu()).to_dtype(x.dtype()).to_device(x.device());
            let place = &last.to_dtype(x.dtype()) * &q;
            let lo = place.floor();
            let at = |i: &Tensor| sorted.take_along_axis(axis, &i.to_dtype(DType::I32));
            mix(&at(&lo), &at(&place.ceil()), &(&place - &lo))
        })
    }

    /// The `k`-th smallest value along `axis`, counted from 1, and its index. The axis stays with size
    /// 1. NaN count as the largest.
    pub fn kthvalue(&self, k: usize, axis: isize) -> (Tensor, Tensor) {
        let d = self.axis(axis);
        assert!((1..=self.shape()[d]).contains(&k), "value {k} of axis {axis} of {:?}", self.shape());
        self.sorted_part(d, k - 1, 1, false)
    }
    /// The value that is there the most times along `axis`, the smallest one if there are several, and
    /// the index of one of them. The axis stays with size 1.
    pub fn mode(&self, axis: isize) -> (Tensor, Tensor) {
        let d = self.axis(axis);
        let n = self.shape()[d];
        assert!(n > 0, "mode of nothing: {:?}", self.shape());
        let (sorted, order) = self.sort(axis, false);
        let mut line = vec![1; self.rank()];
        line[d] = n;
        let place = Tensor::arange(0, n as i32, 1, self.device()).reshape(&line).expand(self.shape());
        let changes = sorted.narrow(axis, 1, n - 1).ne(&sorted.narrow(axis, 0, n - 1));
        let starts = place.narrow(axis, 1, n - 1).masked_fill(&!&changes, 0);
        let starts = Tensor::cat(&[&place.narrow(axis, 0, 1), &starts], axis);
        // How many equal ones there are up to each place: the end of the longest run has the most.
        let run = if n > 1 { &place - &starts.cummax(axis).0 } else { place };
        let at = run.argmax_axis(axis);
        (sorted.take_along_axis(axis, &at), order.take_along_axis(axis, &at))
    }

    /// The sum over `axes` of what is not NaN. They stay with size 1.
    pub fn nan_sum_axes(&self, axes: &[isize]) -> Tensor {
        if !self.dtype().is_float() {
            return self.sum_axes(axes);
        }
        self.masked_fill(&self.is_nan(), 0.0).sum_axes(axes)
    }
    /// The mean over `axes` of what is not NaN, and NaN where all is.
    pub fn nan_mean_axes(&self, axes: &[isize]) -> Tensor {
        if !self.dtype().is_float() {
            return self.mean_axes(axes);
        }
        let count = (!&self.is_nan()).to_dtype(DType::I32).sum_axes(axes);
        &self.nan_sum_axes(axes) / &count.to_dtype(self.float_lane())
    }

    // ---- searches ----

    /// Where each of `values` goes in `self`, sorted along its last axis, so that it stays sorted:
    /// before the ones equal to it, or with `right` after them. As `I32`. `self` has one axis, or those
    /// of `values` but for the size of the last. NaN goes at the end.
    pub fn searchsorted(&self, values: &Tensor, right: bool) -> Tensor {
        self.same_device(values);
        let shape = values.shape();
        if self.rank() != 1 {
            let same = self.rank() == values.rank() && self.shape()[..self.rank() - 1] == shape[..self.rank() - 1];
            assert!(same, "searchsorted of {shape:?} in {:?}", self.shape());
        }
        let n = self.shape()[self.rank() - 1];
        let common = self.device().lane(self.promote(values));
        let (sorted, values) = (self.detach().to_dtype(common), values.detach().to_dtype(common));
        let zeros = Tensor::zeros(shape, self.device()).to_dtype(DType::I32);
        if n == 0 || values.is_empty() {
            return zeros;
        }
        let (sorted, values) = if self.rank() == 1 { (sorted.unsqueeze(0), values.reshape(&[1, values.len()])) } else { (sorted, values) };
        let mut lo = zeros.reshape(values.shape());
        let mut hi = &lo + n as f32;
        for _ in 0..=n.ilog2() {
            let middle = &(&lo + &hi) >> 1;
            let there = sorted.take_along_axis(-1, &middle.minimum(n as i32 - 1));
            let stop = if right { there.gt(&values) } else { there.ge(&values) };
            // NaN are last in the order, after every number.
            let stop = if common.is_float() { &stop | &(&there.is_nan() & &!&values.is_nan()) } else { stop };
            let on = &lo.lt(&hi) & &!&stop;
            hi = Tensor::where_(&on, &hi, &middle);
            lo = Tensor::where_(&on, &(&middle + 1.0), &lo);
        }
        lo.reshape(shape)
    }
    /// The number of the interval between the sorted `edges` that each element is in: 0 is below the
    /// first one. An element on an edge is in the interval below it, or with `right` above it.
    pub fn bucketize(&self, edges: &Tensor, right: bool) -> Tensor {
        assert_eq!(edges.rank(), 1, "the edges have one axis");
        edges.searchsorted(self, right)
    }
    /// True for the elements that are somewhere in `of`.
    pub fn isin(&self, of: &Tensor) -> Tensor {
        if of.is_empty() || self.is_empty() {
            return Tensor::zeros(self.shape(), self.device()).to_dtype(DType::Bool);
        }
        let common = self.device().lane(self.promote(of));
        let (x, of) = (self.detach().to_dtype(common), of.detach().to_dtype(common));
        let sorted = of.reshape(&[of.len()]).sort(0, false).0;
        let at = sorted.searchsorted(&x, false).minimum(of.len() as i32 - 1);
        sorted.take_axis(0, &at).eq(&x)
    }

    // ---- counts ----

    /// How many times each integer from 0 on is there, or with `weights`, of the same shape, their sums.
    /// The result has an entry for each up to the largest one, and at least `least`. Reads the largest
    /// one on the host.
    pub fn bincount(&self, weights: Option<&Tensor>, least: usize) -> Tensor {
        assert!(self.is_integer(), "bincount of {:?}", self.dtype());
        let x = self.detach().to_dtype(DType::I32).reshape(&[self.len()]);
        let mut count = least;
        if !x.is_empty() {
            let ends = Tensor::stack(&[&x.min(), &x.max()], 0).to_vec_i32();
            assert!(ends[0] >= 0, "bincount of {}, which is negative", ends[0]);
            count = count.max(ends[1] as usize + 1);
        }
        x.sums_by(weights, count)
    }
    /// How many elements are between each two of the sorted `edges`, the last interval with both its
    /// ends, or with `weights`, of the same shape, their sums. The others and NaN do not count.
    pub fn histogram(&self, edges: &Tensor, weights: Option<&Tensor>) -> Tensor {
        let bins = edges.len().checked_sub(1).filter(|&n| n > 0).expect("a histogram needs two edges");
        let x = self.detach().reshape(&[self.len()]);
        let at = &x.bucketize(edges, true) - 1.0;
        let end = x.eq(&edges.narrow(0, bins, 1));
        let at = at.masked_fill(&end, bins as i32 - 1);
        // One more place takes what is outside.
        let at = at.masked_fill(&at.lt(0), bins as i32);
        at.sums_by(weights, bins + 1).narrow(0, 0, bins)
    }
    /// [`Tensor::histogram`] of `bins` equal intervals from `lo` to `hi`, and their edges.
    pub fn histogram_of(&self, bins: usize, lo: f32, hi: f32) -> (Tensor, Tensor) {
        assert!(lo < hi, "a histogram from {lo} to {hi}");
        let edges = Tensor::linspace(lo, hi, bins + 1, self.device());
        (self.histogram(&edges, None), edges)
    }
    /// The sums of the `weights` with each number, or how many there are, for numbers below `count`.
    fn sums_by(&self, weights: Option<&Tensor>, count: usize) -> Tensor {
        let ones = || Tensor::from_i32(vec![1], &[1, 1], self.device()).expand(&[self.len(), 1]);
        let weights = weights.map_or_else(ones, |w| {
            assert_eq!(w.len(), self.len(), "one weight for each element");
            w.reshape(&[w.len(), 1])
        });
        if self.is_empty() {
            return Tensor::zeros(&[count], self.device()).to_dtype(weights.result());
        }
        weights.sum_rows(&self.clone().into(), count).reshape(&[count])
    }

    /// [`Tensor::unique`] of neighbours only: a value that comes back later counts again. NaN is
    /// always different. Reads on the host where values change.
    pub fn unique_consecutive(&self, axis: Option<isize>) -> Unique {
        let (x, d) = match axis {
            Some(a) => (self.clone(), self.axis(a)),
            None => (self.reshape(&[self.len()]), 0),
        };
        let n = x.shape()[d];
        let ints = |v: Vec<i32>| {
            let len = v.len();
            Tensor::from_i32(v, &[len], self.device())
        };
        if n == 0 {
            return Unique { values: x, indices: ints(vec![]), inverse: ints(vec![]), counts: ints(vec![]) };
        }
        let along = d as isize;
        let changes = x.narrow(along, 1, n - 1).ne(&x.narrow(along, 0, n - 1));
        let others: Vec<isize> = (0..x.rank() as isize).filter(|&a| a != along).collect();
        let changes = others.iter().fold(changes, |c, &a| c.any_axis(a)).reshape(&[n - 1]).to_vec_i32();
        let starts: Vec<i32> = std::iter::once(0).chain((1..n as i32).filter(|&i| changes[i as usize - 1] != 0)).collect();
        let ends = starts[1..].iter().copied().chain([n as i32]);
        let counts: Vec<i32> = starts.iter().zip(ends).map(|(a, b)| b - a).collect();
        let inverse = counts.iter().enumerate().flat_map(|(i, &c)| std::iter::repeat_n(i as i32, c as usize)).collect();
        let picked: Vec<u32> = starts.iter().map(|&i| i as u32).collect();
        Unique { values: x.index_select(along, &picked), indices: ints(starts), inverse: ints(inverse), counts: ints(counts) }
    }

    // ---- distances ----

    /// The `p`-norm of the difference of every point of `self` `[.., m, d]` and every one of `rhs`
    /// `[.., n, d]`: `[.., m, n]`. From the differences themselves, which keeps the digits that
    /// `torch.cdist` may lose for near points; where a distance is 0, so is its gradient.
    pub fn cdist(&self, rhs: &Tensor, p: f32) -> Tensor {
        let (&[.., m, d], &[.., n, e]) = (self.shape(), rhs.shape()) else {
            panic!("cdist needs points [.., count, size], got {:?} and {:?}", self.shape(), rhs.shape())
        };
        assert_eq!(d, e, "cdist of points of {d} and {e} coordinates");
        let batch = broadcast_shape(&self.shape()[..self.rank() - 2], &rhs.shape()[..rhs.rank() - 2]);
        let rows = (PART / (numel(&batch) * n * d).max(1)).max(1);
        let other = rhs.unsqueeze(-3);
        let part = |start: usize| {
            let x = self.narrow(-2, start, rows.min(m - start)).unsqueeze(-2);
            (&x - &other).vector_norm(p, &[-1]).squeeze(&[-1])
        };
        if m <= rows {
            return part(0);
        }
        let parts: Vec<Tensor> = (0..m).step_by(rows).map(part).collect();
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), -2)
    }
    /// The distances between the points of `[n, d]`, each pair once: `(0, 1)`, `(0, 2)`.. `(1, 2)`..
    pub fn pdist(&self, p: f32) -> Tensor {
        assert_eq!(self.rank(), 2, "pdist needs points [count, size], got {:?}", self.shape());
        let n = self.shape()[0];
        let pairs = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j)));
        let (first, second): (Vec<u32>, Vec<u32>) = pairs.map(|(i, j)| (i as u32, j as u32)).unzip();
        (&self.select(&first) - &self.select(&second)).vector_norm(p, &[-1]).squeeze(&[-1])
    }
}

fn check_quantiles(q: &[f64]) {
    assert!(q.iter().all(|q| (0.0..=1.0).contains(q)), "quantiles go from 0 to 1: {q:?}");
}

/// `a + (b - a) * weight`, and `a` where both are the same infinity.
fn mix(a: &Tensor, b: &Tensor, weight: &Tensor) -> Tensor {
    let same = &a.eq(b) & &a.is_inf();
    let y = a + &(&(b - a).masked_fill(&same, 0.0) * weight);
    // Next to an infinity, a weight of 0 is still nothing.
    Tensor::where_(&weight.eq(0.0).expand(y.shape()), a, &y)
}
