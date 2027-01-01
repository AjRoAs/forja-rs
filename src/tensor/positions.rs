//! Rows picked, written and combined by number: what every operation with indices is built on.
//!
//! The numbers may be on the host or only on the device. Nothing here waits for a device whose
//! backend can group, sort and scatter by itself, so these operations also run in a browser.

use super::*;
use std::borrow::Cow;
use std::sync::OnceLock;

/// Row numbers, all in range.
#[derive(Clone)]
pub(super) enum Index {
    Host(Arc<[u32]>),
    /// `I32`, 1-D, and how the backend groups them, once something needs it.
    Device(Tensor, Arc<OnceLock<Option<Buf>>>),
}

impl From<&[u32]> for Index {
    fn from(idx: &[u32]) -> Index {
        Index::Host(idx.into())
    }
}
impl From<Tensor> for Index {
    fn from(idx: Tensor) -> Index {
        let idx = idx.detach().to_dtype(DType::I32);
        Index::Device(idx.reshape(&[idx.len()]), Default::default())
    }
}

impl Index {
    pub(super) fn len(&self) -> usize {
        match self {
            Index::Host(idx) => idx.len(),
            Index::Device(idx, _) => idx.len(),
        }
    }
    /// The numbers on the host, reading them if they are not there.
    fn read(&self) -> Cow<'_, [u32]> {
        match self {
            Index::Host(idx) => Cow::Borrowed(idx),
            Index::Device(idx, _) => match idx.device().0.host(&idx.0.buf) {
                Some(words) => Cow::Borrowed(&words[..idx.len()]),
                None => Cow::Owned(idx.words()),
            },
        }
    }
    /// `len` of them from `start` on.
    fn part(&self, start: usize, len: usize) -> Index {
        match self {
            Index::Host(idx) => idx[start..start + len].into(),
            Index::Device(idx, _) => idx.narrow(0, start, len).into(),
        }
    }
    /// Those on a device were put in range when they were made.
    fn check(&self, rows: usize, of: &Tensor) {
        if let Index::Host(idx) = self {
            let fit = idx.iter().all(|&i| (i as usize) < rows);
            assert!(fit, "row index out of range for {:?}", of.shape());
        }
    }
    fn on(&self, device: &Device) -> Tensor {
        match self {
            Index::Host(idx) => {
                let buf = device.0.upload(idx.to_vec());
                Tensor::typed_leaf(device, buf, vec![idx.len()], DType::I32, false)
            }
            Index::Device(idx, _) => idx.clone(),
        }
    }

    /// The rows of `x`, a matrix in `F32` or a type that computes in 64 bits, reduced by these
    /// numbers into `rows` rows. Not recorded.
    fn reduce(&self, op: Reduce, x: &Tensor, rows: usize) -> Tensor {
        if x.computes_64() {
            let (width, dtype) = (x.shape()[1], x.dtype());
            let buf = wide::select_reduce(dtype, op, &x.0.buf, &self.read(), rows, width);
            return Tensor::typed_leaf(x.device(), buf, vec![rows, width], dtype, false);
        }
        let (backend, a, width) = (&x.device().0, &x.0.buf, x.shape()[1]);
        let grouped = match self {
            Index::Device(idx, groups) if !idx.is_empty() => groups
                .get_or_init(|| backend.group(&idx.0.buf, idx.len(), rows))
                .as_ref(),
            _ => None,
        };
        let buf = match grouped {
            Some(groups) => backend.reduce_groups(op, a, groups, rows, width),
            None => backend.select_reduce(op, a, &self.read(), rows, width),
        };
        Tensor::leaf(x.device(), buf, vec![rows, width], false)
    }

    /// For each of `rows` rows, `rows + i` if entry `i` is the last one written there, or else its
    /// own number.
    pub(super) fn last_writer(&self, device: &Device, rows: usize) -> Tensor {
        let on_device = match self {
            Index::Device(idx, _) if !idx.is_empty() => {
                device.0.last_writer(&idx.0.buf, idx.len(), rows)
            }
            _ => None,
        };
        let buf = on_device.unwrap_or_else(|| {
            let mut from: Vec<u32> = (0..rows as u32).collect();
            for (&row, i) in self.read().iter().zip(rows as u32..) {
                from[row as usize] = i;
            }
            device.0.upload(from)
        });
        Tensor::typed_leaf(device, buf, vec![rows], DType::I32, false)
    }
}

impl Tensor {
    /// These `I32` indices, those along the last axis below the corresponding one of `sizes` (or all
    /// below the only one). Out of range, they panic with `what` where the values are in host
    /// memory; a GPU takes the nearest valid one instead, since checking would mean waiting for it.
    pub(super) fn in_range(&self, sizes: &[usize], what: impl FnOnce() -> String) -> Tensor {
        if self.is_empty() {
            return self.clone();
        }
        assert!(!sizes.contains(&0), "{} is empty", what());
        if let Some(words) = self.device().0.host(&self.0.buf) {
            let mut each = words[..self.len()].iter().zip(sizes.iter().cycle());
            if let Some((&bad, _)) = each.find(|&(&w, &n)| w as usize >= n) {
                panic!("index {} out of range for {}", bad as i32, what());
            }
            return self.clone();
        }
        let last = sizes.iter().map(|&n| n as i32 - 1).collect();
        let last = Tensor::from_i32(last, &[sizes.len()], self.device());
        self.maximum(0).minimum(&last).reshape(self.shape())
    }

    /// [`Tensor::in_range`] for indices that count from the end when negative.
    pub(super) fn counted_from_end(
        &self,
        sizes: &[usize],
        what: impl FnOnce() -> String,
    ) -> Tensor {
        let count = sizes.iter().map(|&n| n as i32).collect();
        let count = Tensor::from_i32(count, &[sizes.len()], self.device());
        let back = &self.lt(0).to_dtype(DType::I32) * &count;
        (self + &back.reshape(self.shape())).in_range(sizes, what)
    }
    /// A whole number on this device.
    pub(super) fn int(&self, v: usize) -> Tensor {
        let v = i32::try_from(v).expect("tensor too large for 32-bit indices");
        Tensor::from_i32(vec![v], &[], self.device())
    }

    /// Rows `idx` of a matrix.
    pub(super) fn pick(&self, idx: &Index) -> Tensor {
        let y = self.pick_stored(idx);
        if self.dtype().is_quantized() {
            y.to_dtype(DType::F32)
        } else {
            y
        }
    }

    /// [`Tensor::select`] in the type of the table, also if it is quantized: rows on their way to another device take
    /// less memory as they are stored.
    pub fn select_stored(&self, idx: &[u32]) -> Tensor {
        assert_eq!(
            self.rank(),
            2,
            "select_stored needs a matrix, got {:?}",
            self.shape()
        );
        let index = Index::from(idx);
        index.check(self.shape()[0], self);
        self.pick_stored(&index)
    }

    /// The entries `at..at + len` of the first axis in the type of the tensor, also if it is quantized, while
    /// [`Tensor::narrow`] opens all of it in `F32`: for files with the matrices of several layers or experts in one
    /// tensor. On the CPU a part of a mapped file stays in the file, without a copy.
    ///
    /// Panics if the range does not fit, or if the tensor is quantized and has a single axis.
    pub fn narrow_stored(&self, at: usize, len: usize) -> Tensor {
        let mut shape = self.shape().to_vec();
        assert!(
            !shape.is_empty() && at <= shape[0] && len <= shape[0] - at,
            "entries {at}+{len} of {shape:?}"
        );
        let dtype = self.dtype();
        assert!(!dtype.is_quantized() || shape.len() > 1, "a block of {shape:?} cannot be cut");
        shape[0] = len;
        let values: usize = shape[1..].iter().product();
        // Those of less than a byte may start in the middle of one.
        let apart = dtype.bits().is_some_and(|bits| !(values * bits).is_multiple_of(8));
        if self.0.requires_grad || apart {
            return self.narrow(0, at, len);
        }
        if values * len == 0 {
            return Tensor::from_bytes(&[], &shape, dtype, self.device());
        }
        let each = dtype.bytes(values);
        #[cfg(feature = "std")]
        if let Some((map, place)) = self.mapped() {
            let made = Tensor::from_mapped(map, place.start + at * each, len * each, &shape, dtype, self.device());
            return made.expect("the CPU copies what it cannot share");
        }
        if each.is_multiple_of(4) {
            let words = each / 4;
            let view = View { offset: at * words, sizes: vec![len * words], strides: vec![1] };
            return Tensor::typed_leaf(self.device(), self.device().0.gather(&self.0.buf, &view), shape, dtype, false);
        }
        Tensor::from_bytes(&self.to_bytes()[at * each..][..len * each], &shape, dtype, self.device())
    }

    fn pick_stored(&self, idx: &Index) -> Tensor {
        // Rows made of whole words are copied as they are stored, so that looking up a few does not
        // widen the whole table.
        let (rows, width) = (self.shape()[0], self.shape()[1]);
        let dtype = self.dtype();
        let whole = match dtype.bits() {
            Some(bits) => (width * bits).is_multiple_of(32),
            None => dtype.bytes(width).is_multiple_of(4),
        };
        if !whole {
            return self.as_words(|x| x.pick(idx));
        }
        let (backend, words) = (&self.device().0, dtype.words(width));
        let on_device = match idx {
            Index::Host(_) => None,
            Index::Device(t, _) => backend.select_indexed(&self.0.buf, &t.0.buf, t.len(), words),
        };
        let buf = on_device.unwrap_or_else(|| backend.select(&self.0.buf, &idx.read(), words));
        let from = idx.clone();
        Tensor::rule::<TWICE>(
            buf,
            vec![idx.len(), width],
            dtype,
            &[self],
            move |_, _, g| vec![Some(g.sum_rows(&from, rows))],
        )
    }

    /// Row `i` of `src` combined with row `idx[i]` of a matrix: written over it if `op` is `None`.
    /// Where rows repeat, the last one written stays.
    pub(super) fn put_rows(&self, idx: &Index, src: &Tensor, op: Option<ScatterReduce>) -> Tensor {
        let (rows, width) = (self.shape()[0], self.shape()[1]);
        assert_eq!(
            src.shape(),
            [idx.len(), width],
            "values for {} rows of {:?}",
            idx.len(),
            self.shape()
        );
        self.same_device(src);
        idx.check(rows, self);
        match op {
            None => self.overwrite_rows(idx, src),
            Some(op) => self.combine_rows(idx, src, op, true),
        }
    }

    fn overwrite_rows(&self, idx: &Index, src: &Tensor) -> Tensor {
        let rows = self.shape()[0];
        // Every row is picked from one side or the other, so values move without arithmetic.
        let from = idx.last_writer(self.device(), rows);
        let y = no_grad(|| Tensor::cat(&[self, src], 0).pick(&from.clone().into()));
        let idx = idx.clone();
        let (buf, shape, dtype) = (y.0.buf.clone(), y.0.shape.clone(), y.dtype());
        Tensor::rule::<TWICE>(buf, shape, dtype, &[self, src], move |x, _, g| {
            let count = idx.len();
            let kept = x[0].0.requires_grad.then(|| {
                let own = from.lt(rows as i32).reshape(&[rows, 1]);
                g.keep(&own).to_dtype(x[0].dtype())
            });
            let written = x[1].0.requires_grad.then(|| {
                // Only the last of those written to a row left something there.
                let to = Index::from(idx.on(g.device()));
                let last = from.reshape(&[rows, 1]).pick(&to);
                let own = Tensor::arange(rows as i32, (rows + count) as i32, 1, g.device());
                let own = last.eq(&own.reshape(&[count, 1]));
                g.pick(&to).keep(&own).to_dtype(x[1].dtype())
            });
            vec![kept, written]
        })
    }

    /// Adds row `i` to row `idx[i]` of a `[rows, width]` zero matrix, with gradients.
    pub(super) fn sum_rows(&self, idx: &Index, rows: usize) -> Tensor {
        if self.is_integer() && !self.computes_64() {
            const MOST: usize = 1 << 20;
            let x = self.to_dtype(DType::I32);
            let count = idx.len();
            if count > MOST {
                let part = |start: usize| {
                    let len = MOST.min(count - start);
                    x.narrow(0, start, len).sum_rows(&idx.part(start, len), rows)
                };
                return (0..count).step_by(MOST).map(part).reduce(|a, b| a + b).expect("some rows");
            }
            // The backend adds floats, exact up to 2^24: in parts of as many bits as leave room for all
            // the values to land on one row.
            let bits = (24 - count.next_power_of_two().ilog2() as i32).min(11);
            let part = |shift: i32| {
                let part = &x >> shift;
                let part = if shift + bits < 32 { &part & ((1 << bits) - 1) } else { part };
                let sum = part.to_dtype(DType::F32).sum_rows(idx, rows);
                &sum.to_dtype(DType::I32) << shift
            };
            return (0..32).step_by(bits as usize).map(part).reduce(|a, b| a + b).expect("some bits");
        }
        let x = if self.computes_64() {
            self.clone()
        } else {
            self.to_dtype(DType::F32)
        };
        let sum = idx.reduce(Reduce::Sum, &x, rows);
        let idx = idx.clone();
        let y = Tensor::rule::<TWICE>(sum.0.buf.clone(), sum.0.shape.clone(), x.dtype(), &[&x], move |_, _, g| {
            vec![Some(g.pick(&idx))]
        });
        y.to_dtype(self.result())
    }

    /// `y`, which has the type of `self`, as a result of `inputs`. `grad` is made of operations that
    /// can be derived again.
    pub(super) fn twice(
        &self,
        y: &Tensor,
        inputs: &[&Tensor],
        grad: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), self.dtype(), inputs, grad)
    }

    /// Multiplies the rows by number into a matrix of ones, in the type of `self`.
    fn multiply_rows(&self, idx: &Index, rows: usize) -> Tensor {
        let prod = idx.reduce(Reduce::Prod, self, rows);
        let idx = idx.clone();
        Tensor::rule::<TWICE>(prod.0.buf.clone(), prod.0.shape.clone(), self.dtype(), &[self], move |x, _, g| {
            if !NO_GRAD.get() {
                return vec![Some(&g.pick(&idx) * &x[0].other_factors(&idx))];
            }
            // The product of the others, as in `prod_axis`: dividing works if zeros are left out of
            // it. With one zero only that element has a gradient, and with more none has.
            let zero = x[0].eq(0.0);
            let zeros = idx.reduce(Reduce::Sum, &zero.to_dtype(DType::F32), rows);
            let filled = x[0].masked_fill(&zero, 1.0);
            let others = &idx.reduce(Reduce::Prod, &filled, rows).pick(&idx) / &filled;
            let matters = zeros.pick(&idx).eq(&zero.to_dtype(DType::F32));
            vec![Some(&g.pick(&idx) * &others.keep(&matters))]
        })
    }

    /// [`Tensor::multiply_rows`] of `I32`, which wraps around. The backend multiplies floats, so the
    /// rows are sorted by number and multiplied in pairs: after step `s` each one has the product of
    /// the `2^s` up to it with its number.
    fn multiply_whole_rows(&self, idx: &Index, rows: usize) -> Tensor {
        let (count, width) = (idx.len(), self.shape()[1]);
        let one = Tensor::from_i32(vec![1], &[], self.device());
        let ones = one.expand(&[rows, width]);
        if count == 0 {
            return ones;
        }
        let to = idx.on(self.device());
        let order = to.sort_order(0, true).into();
        let to = to.reshape(&[count, 1]).pick(&order);
        let y = self.pick(&order).grouped_prefix(&to, &one);
        // The last one of each number has them all, and is the one that stays.
        ones.overwrite_rows(&to.into(), &y)
    }

    /// Products up to and including each row, restarting when its number changes.
    fn grouped_prefix(self, to: &Tensor, one: &Tensor) -> Tensor {
        let count = self.shape()[0];
        let mut y = self;
        let mut step = 1;
        while step < count {
            let ends = |t: &Tensor| [t.narrow(0, 0, count - step), t.narrow(0, step, count - step)];
            let ([before, after], [a, b]) = (ends(&y), ends(to));
            let rest = &after * &Tensor::where_(&a.eq(&b), &before, one);
            y = Tensor::cat(&[&y.narrow(0, 0, step), &rest], 0);
            step *= 2;
        }
        y
    }

    /// All the factors with the same destination except the current one. Sorting
    /// depends on the indices alone. Two exclusive scans keep mixed terms at zeros.
    fn other_factors(&self, idx: &Index) -> Tensor {
        let count = idx.len();
        if count < 2 {
            return Tensor::ones(self.shape(), self.device()).to_dtype(self.dtype());
        }
        let to = idx.on(self.device());
        let order = to.sort_order(0, true).into();
        let group = to.reshape(&[count, 1]).pick(&order);
        let x = self.pick(&order);
        let one = Tensor::ones(&[1, self.shape()[1]], self.device()).to_dtype(self.dtype());
        let before = |x: &Tensor, group: &Tensor| {
            let same = group.narrow(0, 0, count - 1).eq(&group.narrow(0, 1, count - 1));
            let prefix = x.clone().grouped_prefix(group, &one);
            let previous = Tensor::where_(&same, &prefix.narrow(0, 0, count - 1), &one);
            Tensor::cat(&[&one, &previous], 0)
        };
        let left = before(&x, &group);
        let right = before(&x.flip(&[0]), &group.flip(&[0])).flip(&[0]);
        (&left * &right).sum_rows(&order, count)
    }

    /// The largest or smallest `I32` row for each number, and anything where there is none. In two
    /// passes over floats: the upper halves, and the lower ones of those that tie.
    fn extreme_whole_rows(&self, idx: &Index, rows: usize, op: Reduce) -> Tensor {
        let [high, low] = [self >> 16, self & 0xffff].map(|t| t.to_dtype(DType::F32));
        let top = idx.reduce(op, &high, rows);
        let loses = if op == Reduce::Max { -1.0 } else { 65536.0 };
        let low = low.masked_fill(&top.pick(idx).ne(&high), loses);
        let low = idx.reduce(op, &low, rows);
        &(&top.to_dtype(DType::I32) << 16) + &low.to_dtype(DType::I32)
    }

    /// The mean, rounded down, of the `I32` rows of each number, and of `own` if it takes part, for up
    /// to 2^22 of them. `n` is how many there are, 1 or more.
    fn mean_whole_rows(&self, idx: &Index, own: Option<&Tensor>, n: &Tensor) -> Tensor {
        // A long division in base 256, as the sum may not fit.
        let digit = |t: &Tensor, k: i32| if k == 3 { t >> 24 } else { &(t >> (8 * k)) & 0xff };
        let zero = Tensor::from_i32(vec![0], &[], self.device());
        let (mut quotient, mut rest) = (zero.clone(), zero);
        for k in (0..4).rev() {
            let mut sum = digit(self, k).sum_rows(idx, n.shape()[0]);
            if let Some(own) = own {
                sum = sum + digit(own, k);
            }
            let left = &(&rest * 256.0) + &sum;
            rest = left.remainder(n);
            quotient = &(&quotient * 256.0) + &(&left - &rest).div_trunc(n);
        }
        quotient
    }

    /// [`Tensor::combine_rows`] of integers that compute in `I32`, exact.
    fn combine_whole_rows(&self, idx: &Index, src: &Tensor, op: ScatterReduce, include_self: bool) -> Tensor {
        let rows = self.shape()[0];
        let [x, s] = [self, src].map(|t| t.detach().to_dtype(DType::I32));
        let count = Tensor::from_i32(vec![1], &[], x.device()).expand(&[idx.len(), 1]).sum_rows(idx, rows);
        let y = match op {
            ScatterReduce::Sum => s.sum_rows(idx, rows),
            ScatterReduce::Prod => s.multiply_whole_rows(idx, rows),
            ScatterReduce::Max => s.extreme_whole_rows(idx, rows, Reduce::Max),
            ScatterReduce::Min => s.extreme_whole_rows(idx, rows, Reduce::Min),
            ScatterReduce::Mean if include_self => s.mean_whole_rows(idx, Some(&x), &(&count + 1.0)),
            ScatterReduce::Mean => s.mean_whole_rows(idx, None, &count.maximum(1)),
        };
        let y = match op {
            ScatterReduce::Sum if include_self => &x + &y,
            ScatterReduce::Prod if include_self => &x * &y,
            ScatterReduce::Max if include_self => x.maximum(&y),
            ScatterReduce::Min if include_self => x.minimum(&y),
            _ => y,
        };
        Tensor::where_(&count.gt(0), &y, &x)
    }

    /// Row `i` of `src` combined by `op` into row `idx[i]` of a matrix, which takes part if
    /// `include_self`. Rows that nothing lands on keep their values.
    pub(super) fn combine_rows(
        &self,
        idx: &Index,
        src: &Tensor,
        op: ScatterReduce,
        include_self: bool,
    ) -> Tensor {
        let rows = self.shape()[0];
        if op == ScatterReduce::Sum && include_self {
            return self + &src.sum_rows(idx, rows);
        }
        let dtype = self.promote(src);
        let lane = self.device().lane(dtype);
        if lane == DType::I32 {
            return self.combine_whole_rows(idx, src, op, include_self);
        }
        let ty = match lane {
            DType::I64 | DType::U64 if op == ScatterReduce::Mean => DType::F64,
            DType::F64 | DType::I64 | DType::U64 => lane,
            _ => DType::F32,
        };
        let (x, s) = (self.to_dtype(ty), src.to_dtype(ty));
        let count = || {
            let ones = Tensor::ones(&[idx.len(), 1], self.device());
            idx.reduce(Reduce::Sum, &ones, rows)
        };
        let y = match (op, include_self) {
            (ScatterReduce::Sum, _) => Tensor::where_(&count().gt(0.0), &s.sum_rows(idx, rows), &x),
            (ScatterReduce::Mean, _) => {
                let (n, sum) = (count(), s.sum_rows(idx, rows));
                let mean = if include_self {
                    &(&x + &sum) / &(&n + 1.0)
                } else {
                    &sum / &n.maximum(1.0)
                };
                Tensor::where_(&n.gt(0.0), &mean, &x)
            }
            (ScatterReduce::Prod, true) => &x * &s.multiply_rows(idx, rows),
            (ScatterReduce::Prod, false) => {
                Tensor::where_(&count().gt(0.0), &s.multiply_rows(idx, rows), &x)
            }
            (ScatterReduce::Max, _) => {
                x.extreme_rows(idx, &s, Reduce::Max, (!include_self).then(count))
            }
            (ScatterReduce::Min, _) => {
                x.extreme_rows(idx, &s, Reduce::Min, (!include_self).then(count))
            }
        };
        if dtype.is_float() {
            return y.to_dtype(dtype);
        }
        let whole = if op == ScatterReduce::Mean { y.floor() } else { y };
        whole.to_dtype(lane)
    }

    /// Without `count`, how many land on each row, the row takes part. Ties share the gradient
    /// evenly, as in PyTorch.
    fn extreme_rows(&self, idx: &Index, src: &Tensor, op: Reduce, count: Option<Tensor>) -> Tensor {
        let rows = self.shape()[0];
        // Whether the values of a row take part.
        let own = count.map(|n| n.eq(0.0));
        let y = no_grad(|| {
            let best = idx.reduce(op, src, rows);
            match &own {
                Some(own) => Tensor::where_(own, self, &best),
                None if op == Reduce::Max => self.maximum(&best),
                None => self.minimum(&best),
            }
        });
        let idx = idx.clone();
        Tensor::rule::<TWICE>(y.0.buf.clone(), y.0.shape.clone(), self.dtype(), &[self, src], move |x, y, g| {
            let hit = |t: &Tensor, y: &Tensor| t.eq(y).to_dtype(DType::F32);
            let mut kept = hit(&x[0], y);
            if let Some(own) = &own {
                kept = kept.keep(own);
            }
            let landed = hit(&x[1], &y.detach().pick(&idx));
            let share = g / &(&kept + &idx.reduce(Reduce::Sum, &landed, rows));
            vec![Some(&share * &kept), Some(&share.pick(&idx) * &landed)]
        })
    }
}
