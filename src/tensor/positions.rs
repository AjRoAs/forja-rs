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
        Tensor::typed_op(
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
        Tensor::typed_op(buf, shape, dtype, &[self, src], move |x, _, g| {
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
            // The backend adds floats. In parts of 11 bits they are exact for 2^13 values per row.
            let x = self.to_dtype(DType::I32);
            let part = |shift: i32| {
                let bits = &x >> shift;
                let bits = if shift < 22 { &bits & 0x7ff } else { bits };
                let sum = bits.to_dtype(DType::F32).sum_rows(idx, rows);
                &sum.to_dtype(DType::I32) << shift
            };
            return &(&part(0) + &part(11)) + &part(22);
        }
        let x = if self.computes_64() {
            self.clone()
        } else {
            self.to_dtype(DType::F32)
        };
        let sum = idx.reduce(Reduce::Sum, &x, rows);
        let idx = idx.clone();
        let y = x.recorded(&sum, &[&x], move |_, _, g| vec![Some(g.pick(&idx))]);
        y.to_dtype(self.result())
    }

    /// `y`, which has the type of `self`, as a result of `inputs`.
    pub(super) fn recorded(
        &self,
        y: &Tensor,
        inputs: &[&Tensor],
        grad: impl Fn(&[Tensor], &Tensor, &Tensor) -> Vec<Option<Tensor>> + Send + Sync + 'static,
    ) -> Tensor {
        let (buf, shape) = (y.0.buf.clone(), y.0.shape.clone());
        Tensor::typed_op(buf, shape, self.dtype(), inputs, grad)
    }

    /// Multiplies the rows by number into a matrix of ones, in the type of `self`.
    fn multiply_rows(&self, idx: &Index, rows: usize) -> Tensor {
        let prod = idx.reduce(Reduce::Prod, self, rows);
        let idx = idx.clone();
        self.recorded(&prod, &[self], move |x, _, g| {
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
        let whole = match op {
            ScatterReduce::Mean => y.floor(),
            _ if ty == lane => y,
            _ => y.round(),
        };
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
        self.recorded(&y, &[self, src], move |x, y, g| {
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
