//! Sums of nearby values along the axes of an image: what resizing and average pooling are made of.

use super::*;
use crate::backend::Taps;

/// Longest axis that goes through as it is next to a resampled one: its table has an entry for each
/// position.
const PASSED: usize = 1 << 16;

impl Taps {
    /// From the `(position, weight)` of each output. Repeated positions add up, and the run of an
    /// output covers all of its own.
    pub(super) fn new(input: usize, lists: &[Vec<(usize, f64)>]) -> Taps {
        let spans = lists.iter().map(|l| {
            let used = || l.iter().filter(|t| t.1 != 0.0).map(|t| t.0);
            used().min().map_or((0, 0), |low| (low, used().max().unwrap() + 1 - low))
        });
        let spans: Vec<(usize, usize)> = spans.collect();
        let taps = spans.iter().map(|s| s.1).max().unwrap_or(0).max(1);
        let mut weights = vec![0.0f64; lists.len() * taps];
        for ((row, &(low, _)), list) in weights.chunks_mut(taps).zip(&spans).zip(lists) {
            for &(at, w) in list.iter().filter(|t| t.1 != 0.0) {
                row[at - low] += w;
            }
        }
        Taps {
            input,
            first: spans.iter().map(|s| s.0 as u32).collect(),
            taps,
            weights: weights.into_iter().map(|w| w as f32).collect(),
        }
    }

    /// What takes the gradient of the output back to the input: the transposed matrix.
    fn back(&self) -> Taps {
        let mut lists = vec![Vec::new(); self.input];
        for (out, (row, &first)) in self.weights.chunks(self.taps).zip(&self.first).enumerate() {
            for (k, &w) in row.iter().enumerate().filter(|t| *t.1 != 0.0) {
                lists[first as usize + k].push((out, f64::from(w)));
            }
        }
        Taps::new(self.first.len(), &lists)
    }
}

impl Tensor {
    /// Resamples axes `d` and, if there is one more, the next one in a single pass, or one of them
    /// alone, times `factor`. `None` if the backend cannot, or for types other than `F32`.
    pub(super) fn resampled(&self, d: usize, taps: Vec<Taps>, factor: f32) -> Option<Tensor> {
        if self.dtype() != DType::F32 || self.is_empty() || taps.iter().any(|t| t.first.is_empty()) {
            return None;
        }
        let (planes, _, rest) = self.split_at_axis(d);
        let mut shape = self.shape().to_vec();
        for (i, t) in taps.iter().enumerate() {
            shape[d + i] = t.first.len();
        }
        let mut taps = taps.into_iter();
        let down = taps.next().expect("an axis to resample");
        let across = match taps.next() {
            Some(t) if rest == t.input => t,
            // Nothing else goes with two axes.
            Some(_) => return None,
            None if rest <= PASSED => Taps::same(rest),
            None => return None,
        };
        let buf = self.device().0.resample(&self.0.buf, planes, [&down, &across], factor)?;
        crate::profile::work(2 * numel(&shape) * down.taps * across.taps, 4 * (self.len() + numel(&shape)));
        Some(self.filter_result(buf, shape, planes, [down, across], factor))
    }

    fn filter_result(&self, buf: Buf, shape: Vec<usize>, planes: usize, [down, across]: [Taps; 2], factor: f32) -> Tensor {
        Tensor::second(buf, shape, &[self], move |x, _, g| {
            let g = g.to_dtype(DType::F32);
            let axes = [down.back(), across.back()];
            let buf = g.device().0.resample(&g.0.buf, planes, axes.each_ref(), factor);
            let buf = buf.expect("a backend that resamples does it with any taps");
            let shape = x[0].shape().to_vec();
            vec![Some(if NO_GRAD.get() { Tensor::leaf(g.device(), buf, shape, false) }
                      else { g.filter_result(buf, shape, planes, axes, factor) })]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taps_cover_what_they_read() {
        let t = Taps::new(5, &[vec![(3, 0.5), (1, 0.25), (3, 0.25)], vec![], vec![(4, 0.0), (0, 1.0)]]);
        assert_eq!((t.input, t.taps, t.first.clone()), (5, 3, vec![1, 0, 0]));
        assert_eq!(t.weights, [0.25, 0.0, 0.75, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let b = t.back();
        assert_eq!((b.input, b.taps, b.first), (3, 1, vec![2, 0, 0, 0, 0]));
        assert_eq!(b.weights, [1.0, 0.25, 0.0, 0.75, 0.0]);
    }
}
