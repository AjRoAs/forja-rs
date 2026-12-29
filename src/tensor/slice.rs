//! Cutting with ranges and steps, splitting, stacking, rolling and padding with values of the
//! tensor.

use super::*;
use std::ops::{Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};

/// The part of an axis that [`Tensor::slice`] takes. Made from a range or an index, usually with
/// [`s!`](crate::s!). Negative positions count from the end, and positions past either end stop
/// there. With a negative step the same range is walked from its end to its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    /// The first position. A negative one counts from the end.
    pub start: isize,
    /// `None` is the end of the axis.
    pub end: Option<isize>,
    /// From one position to the next. A negative one goes backwards.
    pub step: isize,
}

impl Slice {
    /// The same range, taking one of every `step` elements.
    pub fn step_by(self, step: isize) -> Slice {
        assert_ne!(step, 0, "a slice cannot have step 0");
        Slice { step, ..self }
    }
    /// Lowest position taken on an axis of size `n`, and how many are.
    pub(super) fn resolve(&self, n: usize) -> (usize, usize) {
        let at = |p: isize| {
            if p < 0 {
                n.saturating_sub(p.unsigned_abs())
            } else {
                n.min(p as usize)
            }
        };
        let (start, end) = (at(self.start), self.end.map_or(n, at));
        let step = self.step.unsigned_abs();
        let len = end.saturating_sub(start).div_ceil(step);
        // Backwards, the last of the range is the first one taken.
        let first = if self.step < 0 && len > 0 {
            end - 1 - (len - 1) * step
        } else {
            start
        };
        (first, len)
    }
    /// The position after an inclusive end.
    fn after(end: isize) -> Option<isize> {
        (end != -1).then_some(end + 1)
    }
}

impl From<RangeFull> for Slice {
    fn from(_: RangeFull) -> Slice {
        Slice {
            start: 0,
            end: None,
            step: 1,
        }
    }
}

macro_rules! slice_from {
    ($($t:ty),*) => {$(
        impl From<Range<$t>> for Slice {
            fn from(r: Range<$t>) -> Slice {
                Slice { start: r.start as isize, end: Some(r.end as isize), step: 1 }
            }
        }
        impl From<RangeInclusive<$t>> for Slice {
            fn from(r: RangeInclusive<$t>) -> Slice {
                Slice { start: *r.start() as isize, end: Slice::after(*r.end() as isize), step: 1 }
            }
        }
        impl From<RangeFrom<$t>> for Slice {
            fn from(r: RangeFrom<$t>) -> Slice {
                Slice { start: r.start as isize, end: None, step: 1 }
            }
        }
        impl From<RangeTo<$t>> for Slice {
            fn from(r: RangeTo<$t>) -> Slice {
                Slice { start: 0, end: Some(r.end as isize), step: 1 }
            }
        }
        impl From<RangeToInclusive<$t>> for Slice {
            fn from(r: RangeToInclusive<$t>) -> Slice {
                Slice { start: 0, end: Slice::after(r.end as isize), step: 1 }
            }
        }
        /// One position. The axis stays, with size 1.
        impl From<$t> for Slice {
            fn from(i: $t) -> Slice {
                Slice { start: i as isize, end: Slice::after(i as isize), step: 1 }
            }
        }
    )*};
}
slice_from!(i32, isize, usize);

/// An array of [`Slice`], one per axis: `s![1..3, .., -1, ..;2, 0..10;-3]`. A step follows its range
/// after a semicolon.
#[macro_export]
macro_rules! s {
    ($($range:expr $(; $step:expr)?),+ $(,)?) => {{
        // `2..-1` is not empty here.
        #[allow(clippy::reversed_empty_ranges)]
        let slices = [$($crate::Slice::from($range)$(.step_by($step))?),+];
        slices
    }};
}

/// What [`Tensor::pad_mode`] fills the border with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PadMode {
    /// This value.
    Constant(f32),
    /// The tensor mirrored at its edge, which is not repeated: `[3, 2, 1, 2, 3]`. The border must be
    /// smaller than the axis.
    Reflect,
    /// The value at the edge.
    Edge,
    /// The tensor again, from its other end.
    Circular,
}

/// The slices of every axis as a view, with the axes to reverse afterwards.
struct Cut {
    view: View,
    reversed: Vec<isize>,
}

impl Tensor {
    /// Written through a non-overlapping row-major view into zeros of `shape`: the adjoint of
    /// reading through it.
    pub(super) fn place(&self, view: &View, shape: &[usize]) -> Tensor {
        if !self.is_wide() {
            return self.as_words(|x| x.place(view, shape));
        }
        let words = in_words(view, self.dtype());
        let len = self.dtype().words(numel(shape));
        let buf = self.device().0.scatter(&self.0.buf, &words, len);
        let (sizes, from) = (view.sizes.clone(), view.clone());
        Tensor::rule::<TWICE>(
            buf,
            shape.to_vec(),
            self.dtype(),
            &[self],
            move |_, _, g| {
                let buf = g.device().0.gather(&g.0.buf, &words);
                if !NO_GRAD.get() && g.is_tracked() {
                    // Reading through the view is the adjoint of this. Keep the edge to g, not
                    // just its buffer.
                    let back = from.clone();
                    let picked = Tensor::rule::<TWICE>(buf, sizes.clone(), g.dtype(), &[g], move |x, _, h| {
                        vec![Some(h.place(&back, x[0].shape()))]
                    });
                    return vec![Some(picked)];
                }
                vec![Some(Tensor::typed_leaf(
                    g.device(),
                    buf,
                    sizes.clone(),
                    g.dtype(),
                    false,
                ))]
            },
        )
    }

    fn cut(&self, slices: &[Slice]) -> Cut {
        assert!(
            slices.len() <= self.rank(),
            "{} slices for {:?}",
            slices.len(),
            self.shape()
        );
        let mut view = View {
            offset: 0,
            sizes: self.0.shape.clone(),
            strides: strides(self.shape()),
        };
        let mut reversed = Vec::new();
        for (d, s) in slices.iter().enumerate() {
            let (first, len) = s.resolve(self.shape()[d]);
            view.offset += first * view.strides[d];
            view.sizes[d] = len;
            view.strides[d] *= s.step.unsigned_abs();
            if s.step < 0 {
                reversed.push(d as isize);
            }
        }
        Cut { view, reversed }
    }

    /// The part of the tensor that `slices` give, one per axis from the first one; the axes left
    /// out are taken whole. `x.slice(&s![1..3, ..;2])` is `x[1:3, ::2]` in Python.
    pub fn slice(&self, slices: &[Slice]) -> Tensor {
        let Cut { view, reversed } = self.cut(slices);
        if view.is_empty() {
            return Tensor::zeros(&view.sizes, self.device()).to_dtype(self.result());
        }
        let whole = view.sizes == self.shape();
        let back = view.clone();
        let y = if whole {
            self.clone()
        } else {
            self.gather_rule::<TWICE>(view, move |x, g| g.place(&back, x.shape()))
        };
        y.flip(&reversed)
    }
    /// A copy with `values`, which broadcast, in the place that [`Tensor::slice`] reads. The type
    /// stays.
    pub fn slice_assign(&self, slices: &[Slice], values: &Tensor) -> Tensor {
        let Cut { view, reversed } = self.cut(slices);
        if view.is_empty() {
            return self.clone();
        }
        let ty = self.result();
        if let Some(y) = self.direct_assign(slices, &values.to_dtype(ty)) {
            return y;
        }
        let values = values.to_dtype(ty).expand(&view.sizes).flip(&reversed);
        let kept = self.keep(&!&self.covered(&view));
        (&kept + &values.place(&view, self.shape())).to_dtype(ty)
    }
    /// [`Tensor::slice_assign`] with the same value everywhere.
    pub fn slice_fill(&self, slices: &[Slice], value: f32) -> Tensor {
        let view = self.cut(slices).view;
        if view.is_empty() {
            return self.clone();
        }
        let number = Tensor::full(value, &[], self.device()).to_dtype(self.dtype());
        self.direct_assign(slices, &number)
            .unwrap_or_else(|| self.masked_fill(&self.covered(&view), value))
    }
    /// Which elements a view of this tensor reaches.
    fn covered(&self, view: &View) -> Tensor {
        let ones = Tensor::from_i32(vec![1; view.len()], &view.sizes, self.device());
        ones.place(view, self.shape()).to_dtype(DType::Bool)
    }
    /// Entry `index` of `axis`, which disappears. Negative ones count from the end.
    pub fn index_axis(&self, axis: isize, index: isize) -> Tensor {
        let d = self.axis(axis);
        let n = self.shape()[d] as isize;
        assert!(
            (-n..n).contains(&index),
            "index {index} out of range for axis {d} of {:?}",
            self.shape()
        );
        self.narrow(d as isize, index.rem_euclid(n) as usize, 1)
            .squeeze(&[d as isize])
    }

    // ---- axes of size 1 ----

    /// Without `axes`, which must have size 1.
    pub fn squeeze(&self, axes: &[isize]) -> Tensor {
        let gone: Vec<usize> = axes.iter().map(|&a| self.axis(a)).collect();
        assert!(
            gone.iter().all(|&d| self.shape()[d] == 1),
            "squeeze {axes:?} of {:?}",
            self.shape()
        );
        let shape: Vec<usize> = (0..self.rank())
            .filter(|d| !gone.contains(d))
            .map(|d| self.shape()[d])
            .collect();
        self.reshape(&shape)
    }
    /// With a new axis of size 1 at `axis` of the result.
    pub fn unsqueeze(&self, axis: isize) -> Tensor {
        let rank = self.rank() as isize + 1;
        assert!(
            (-rank..rank).contains(&axis),
            "unsqueeze at {axis} of {:?}",
            self.shape()
        );
        let mut shape = self.0.shape.clone();
        shape.insert(axis.rem_euclid(rank) as usize, 1);
        self.reshape(&shape)
    }

    // ---- several tensors ----

    /// Parts of `size` along `axis`; the last one may be smaller. As `torch.split`.
    pub fn split(&self, size: usize, axis: isize) -> Vec<Tensor> {
        assert!(size > 0, "split into parts of size 0");
        let n = self.shape()[self.axis(axis)];
        (0..n)
            .step_by(size)
            .map(|at| self.narrow(axis, at, size.min(n - at)))
            .collect()
    }
    /// Parts of the given sizes, which must add up to the axis.
    pub fn split_sizes(&self, sizes: &[usize], axis: isize) -> Vec<Tensor> {
        let n = self.shape()[self.axis(axis)];
        assert_eq!(
            sizes.iter().sum::<usize>(),
            n,
            "split {sizes:?} along axis {axis} of {:?}",
            self.shape()
        );
        let mut at = 0;
        let part = |&size: &usize| {
            at += size;
            self.narrow(axis, at - size, size)
        };
        sizes.iter().map(part).collect()
    }
    /// At most `count` parts of equal size, but for the last one. As `torch.chunk`.
    pub fn chunk(&self, count: usize, axis: isize) -> Vec<Tensor> {
        assert!(count > 0, "0 chunks");
        self.split(self.shape()[self.axis(axis)].div_ceil(count).max(1), axis)
    }
    /// The entries of `axis` in order, each keeping the axis with size 1.
    pub fn iter_axis(
        &self,
        axis: isize,
    ) -> impl DoubleEndedIterator<Item = Tensor> + ExactSizeIterator + use<> {
        let (x, n) = (self.clone(), self.shape()[self.axis(axis)]);
        (0..n).map(move |i| x.narrow(axis, i, 1))
    }
    /// Tensors of the same shape along a new axis, at `axis` of the result.
    pub fn stack(parts: &[&Tensor], axis: isize) -> Tensor {
        let same = parts.iter().all(|p| p.shape() == parts[0].shape());
        assert!(
            same,
            "stack of different shapes: {:?}",
            parts.iter().map(|p| p.shape()).collect::<Vec<_>>()
        );
        let parts: Vec<Tensor> = parts.iter().map(|p| p.unsqueeze(axis)).collect();
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), axis)
    }

    /// Moves every element `shifts[i]` places along `axes[i]`; those that leave at the end come
    /// back at the start. As `torch.roll`.
    pub fn roll(&self, shifts: &[isize], axes: &[isize]) -> Tensor {
        assert_eq!(shifts.len(), axes.len(), "roll needs one shift per axis");
        shifts
            .iter()
            .zip(axes)
            .fold(self.clone(), |t, (&shift, &axis)| {
                let n = t.shape()[t.axis(axis)];
                let shift = shift.rem_euclid(n.max(1) as isize) as usize;
                if shift == 0 {
                    return t;
                }
                if let Some(y) = t.direct_roll(t.axis(axis), shift) {
                    return y;
                }
                Tensor::cat(
                    &[
                        &t.narrow(axis, n - shift, shift),
                        &t.narrow(axis, 0, n - shift),
                    ],
                    axis,
                )
            })
    }

    /// One axis of [`Tensor::roll`] in one pass for 32-bit types, `0 < shift < n`.
    fn direct_roll(&self, axis: usize, shift: usize) -> Option<Tensor> {
        if !matches!(self.dtype(), DType::F32 | DType::I32) || u32::try_from(self.len()).is_err() {
            return None;
        }
        let (n, inner) = (self.shape()[axis], self.shape()[axis + 1..].iter().product::<usize>());
        if inner == 0 {
            return None;
        }
        let kernel = crate::backend::movement::roll();
        let params = [n as u32, inner as u32, shift as u32];
        let buf = self.device().0.custom(kernel, &[&self.0.buf], &params, self.len())?;
        let back = (n - shift) as isize;
        let y = Tensor::rule::<TWICE>(buf, self.shape().to_vec(), self.dtype(), &[self], move |_, _, g| {
            vec![Some(g.roll(&[back], &[axis as isize]))]
        });
        Some(y)
    }

    /// Padding, `(before, after)` per axis, filled as `mode` says: `torch.nn.functional.pad`.
    pub fn pad_mode(&self, pads: &[(usize, usize)], mode: PadMode) -> Tensor {
        if let PadMode::Constant(value) = mode {
            return self.pad_value(pads, value);
        }
        assert_eq!(
            pads.len(),
            self.rank(),
            "pad needs one pair per axis of {:?}",
            self.shape()
        );
        let far = |&(&n, &(before, after)): &(&usize, &(usize, usize))| {
            n == 0 || mode == PadMode::Reflect && before.max(after) >= n
        };
        if !self.shape().iter().zip(pads).any(|p| far(&p)) {
            let code = match mode {
                PadMode::Reflect => 0,
                PadMode::Edge => 1,
                _ => 2,
            };
            if let Some(y) = self.direct_pad(pads, code) {
                return y;
            }
        }
        pads.iter().enumerate().filter(|(_, p)| **p != (0, 0)).fold(
            self.clone(),
            |t, (d, &(before, after))| {
                let n = t.shape()[d] as i64;
                let fits = before.max(after) as i64
                    <= if mode == PadMode::Reflect {
                        n - 1
                    } else {
                        i64::MAX
                    };
                assert!(
                    n > 0 && fits,
                    "{mode:?} padding ({before}, {after}) of axis {d} of {:?}",
                    self.shape()
                );
                let from = |i: i64| match mode {
                    PadMode::Reflect if i < 0 => -i,
                    PadMode::Reflect if i >= n => 2 * (n - 1) - i,
                    PadMode::Circular => i.rem_euclid(n),
                    _ => i.clamp(0, n - 1),
                };
                // Only what is added goes by index: the rest is copied.
                let edge = |range: std::ops::Range<i64>| {
                    let idx: Vec<u32> = range.map(|i| from(i) as u32).collect();
                    t.index_select(d as isize, &idx)
                };
                let (left, right) = (edge(-(before as i64)..0), edge(n..n + after as i64));
                let parts = [(before, &left), (n as usize, &t), (after, &right)];
                let parts: Vec<&Tensor> = parts.iter().filter(|p| p.0 > 0).map(|p| p.1).collect();
                Tensor::cat(&parts, d as isize)
            },
        )
    }
}
