//! Selecting and writing by index tensors and masks.

use super::*;

impl Tensor {
    /// Entries of `axis` at the positions in `idx`, an integer tensor of any shape, which takes the
    /// place of the axis in the result: `numpy.take` and ONNX `Gather`. A 1-D `idx` gives
    /// `torch.index_select`, and on the rows of a matrix this is an embedding.
    ///
    /// The indices stay on the device. Out of range, they panic where the values are in host
    /// memory; a GPU takes the nearest entry instead, since checking would mean waiting for it.
    /// The gradient reads them.
    pub fn take_axis(&self, axis: isize, idx: &Tensor) -> Tensor {
        self.same_device(idx);
        let d = self.axis(axis);
        let (outer, rows, inner) = self.split_at_axis(d);
        let shape = [&self.shape()[..d], idx.shape(), &self.shape()[d + 1..]].concat();
        let idx = idx.detach().to_dtype(DType::I32).reshape(&[idx.len()]);
        if shape.contains(&0) {
            return Tensor::zeros(&shape, self.device()).to_dtype(self.dtype().result());
        }
        assert!(rows > 0, "take_axis on an empty axis of {:?}", self.shape());
        let last = rows as i32 - 1;
        let idx = match self.device().0.host(&idx.0.buf) {
            Some(words) => {
                let bad = words[..idx.len()].iter().find(|&&w| w as usize >= rows);
                assert!(
                    bad.is_none(),
                    "index {} out of range for axis {d} of {:?}",
                    *bad.unwrap() as i32,
                    self.shape()
                );
                idx
            }
            None => idx.maximum(0).minimum(last),
        };
        let idx = if outer == 1 {
            idx
        } else {
            // The rows of every outer slice.
            let starts = Tensor::arange(0, (outer * rows) as i32, rows as i32, self.device());
            (&starts.reshape(&[outer, 1]) + &idx).reshape(&[outer * idx.len()])
        };
        self.reshape(&[outer * rows, inner])
            .select_at(&idx)
            .reshape(&shape)
    }

    /// [`Tensor::select`] with the indices in an `I32` tensor of the same device, all in range.
    fn select_at(&self, idx: &Tensor) -> Tensor {
        let from = idx.clone();
        let pick = |x: &Tensor, words| {
            x.device()
                .0
                .select_indexed(&x.0.buf, &idx.0.buf, idx.len(), words)
        };
        self.pick_rows(idx.len(), pick, move || {
            bytemuck::cast_vec(from.to_vec_i32())
        })
    }

    /// Rows of a matrix that `pick` copies, given the words of a row. `idx` tells which, for the
    /// gradient and for backends that cannot `pick`.
    pub(super) fn pick_rows(
        &self,
        count: usize,
        pick: impl FnOnce(&Tensor, usize) -> Option<Buf>,
        idx: impl Fn() -> Vec<u32> + Send + Sync + 'static,
    ) -> Tensor {
        // Rows made of whole words are copied as they are stored, so that looking up a few does not
        // widen the whole table.
        let (rows, width) = (self.shape()[0], self.shape()[1]);
        let dtype = self.dtype();
        let whole = match dtype.bits() {
            Some(bits) => (width * bits).is_multiple_of(32),
            None => dtype.bytes(width).is_multiple_of(4),
        };
        if !whole {
            return self.as_words(|x| x.pick_rows(count, pick, idx));
        }
        let words = dtype.words(width);
        let buf =
            pick(self, words).unwrap_or_else(|| self.device().0.select(&self.0.buf, &idx(), words));
        let y = Tensor::typed_op(buf, vec![count, width], dtype, &[self], move |_, _, g| {
            let wide = g.to_dtype(DType::F32);
            let buf = g.device().0.select_add(&wide.0.buf, &idx(), rows, width);
            vec![Some(
                Tensor::leaf(g.device(), buf, vec![rows, width], false).to_dtype(dtype),
            )]
        });
        if dtype.is_quantized() {
            y.to_dtype(DType::F32)
        } else {
            y
        }
    }

    /// Row `i` of `src` combined with row `idx[i]` of a matrix: written over it if `op` is `None`.
    /// Where rows repeat, the last one written stays.
    pub(super) fn put_rows(&self, idx: &[u32], src: &Tensor, op: Option<ScatterReduce>) -> Tensor {
        let (rows, width) = (self.shape()[0], self.shape()[1]);
        assert_eq!(
            src.shape(),
            [idx.len(), width],
            "values for {} rows of {:?}",
            idx.len(),
            self.shape()
        );
        assert!(
            idx.iter().all(|&i| (i as usize) < rows),
            "row index out of range for {:?}",
            self.shape()
        );
        match op {
            None => {
                // Every row is picked from one side or the other, so values move without arithmetic.
                let mut from: Vec<u32> = (0..rows as u32).collect();
                idx.iter()
                    .enumerate()
                    .for_each(|(i, &r)| from[r as usize] = (rows + i) as u32);
                Tensor::cat(&[self, src], 0).select(&from)
            }
            Some(ScatterReduce::Sum) => self + &src.select_add_rows(idx, rows),
            Some(op) => {
                let pos: Vec<u32> = idx
                    .iter()
                    .flat_map(|&r| (0..width as u32).map(move |w| r * width as u32 + w))
                    .collect();
                self.put_reduce(&pos, src, op, true)
            }
        }
    }

    /// `values`, shaped as [`Tensor::index_select`] would return them, written at the entries `idx`
    /// of `axis`, or combined with them by `op`: `torch.index_copy`, `index_add` and
    /// `index_reduce`. Where entries repeat without `op`, the last one written stays.
    pub fn index_put(
        &self,
        axis: isize,
        idx: &[u32],
        values: &Tensor,
        op: Option<ScatterReduce>,
    ) -> Tensor {
        let d = self.axis(axis);
        let (outer, rows, inner) = self.split_at_axis(d);
        let mut shape = self.0.shape.clone();
        shape[d] = idx.len();
        assert_eq!(
            values.shape(),
            shape,
            "values for {} entries of axis {d} of {:?}",
            idx.len(),
            self.shape()
        );
        assert!(
            idx.iter().all(|&i| (i as usize) < rows),
            "index out of range for axis {d} of {:?}",
            self.shape()
        );
        let all: Vec<u32> = (0..outer)
            .flat_map(|o| idx.iter().map(move |&i| (o * rows) as u32 + i))
            .collect();
        let src = values.reshape(&[all.len(), inner]);
        self.reshape(&[outer * rows, inner])
            .put_rows(&all, &src, op)
            .reshape(self.shape())
    }

    // ---- several indices per position ----

    /// For an index `[.., k]` into the first `k` axes: which row of `[rows, width]` each entry is,
    /// with that shape. Negative indices count from the end.
    fn nd_rows(&self, idx: &Tensor) -> (Vec<u32>, [usize; 2]) {
        let k = *idx
            .shape()
            .last()
            .expect("the index has an axis for the coordinates");
        assert!(k <= self.rank(), "{k} coordinates for {:?}", self.shape());
        let sizes = &self.shape()[..k];
        let st = strides(sizes);
        let row = |at: &[i32]| {
            let one = |((&i, &n), &s): ((&i32, &usize), &usize)| {
                let p = if i < 0 { i as i64 + n as i64 } else { i as i64 };
                assert!(
                    (0..n as i64).contains(&p),
                    "index {at:?} out of range for {:?}",
                    self.shape()
                );
                p as u32 * s as u32
            };
            at.iter().zip(sizes).zip(&st).map(one).sum()
        };
        let count = numel(&idx.shape()[..idx.rank() - 1]);
        // Without coordinates every entry is the whole tensor.
        let rows = if k == 0 {
            vec![0; count]
        } else {
            idx.to_vec_i32().chunks(k).map(row).collect()
        };
        (rows, [numel(sizes), numel(&self.shape()[k..])])
    }
    /// The parts of the tensor at the coordinates along the last axis of `idx`, which cover its
    /// first axes: ONNX `GatherND`. `idx` of `[.., k]` gives `[.., shape[k..]]`, and is read on the
    /// host.
    pub fn gather_nd(&self, idx: &Tensor) -> Tensor {
        let (rows, flat) = self.nd_rows(idx);
        let k = idx.shape()[idx.rank() - 1];
        let shape = [&idx.shape()[..idx.rank() - 1], &self.shape()[k..]].concat();
        self.reshape(&flat).select(&rows).reshape(&shape)
    }
    /// `values`, shaped as [`Tensor::gather_nd`] would return them, written there or combined by
    /// `op`: ONNX `ScatterND`. Where positions repeat without `op`, the last one written stays.
    pub fn scatter_nd(&self, idx: &Tensor, values: &Tensor, op: Option<ScatterReduce>) -> Tensor {
        let (rows, flat) = self.nd_rows(idx);
        let k = idx.shape()[idx.rank() - 1];
        let shape = [&idx.shape()[..idx.rank() - 1], &self.shape()[k..]].concat();
        assert_eq!(
            values.shape(),
            shape,
            "values of scatter_nd on {:?} at {:?}",
            self.shape(),
            idx.shape()
        );
        let src = values.reshape(&[rows.len(), flat[1]]);
        self.reshape(&flat)
            .put_rows(&rows, &src, op)
            .reshape(self.shape())
    }

    // ---- masks ----

    /// The coordinates of the elements that are not 0, in order, as `I32` `[count, rank]`:
    /// `torch.argwhere`. How many there are is only known by reading them.
    pub fn argwhere(&self) -> Tensor {
        coordinates(
            self,
            set_positions(&self.to_dtype(DType::Bool).to_vec_i32()),
        )
    }
    /// [`Tensor::argwhere`] for browsers, as [`Tensor::to_vec_async`].
    pub fn argwhere_async(&self) -> impl Future<Output = Tensor> + Send + use<> {
        let (values, like) = (self.to_dtype(DType::Bool).to_vec_i32_async(), self.detach());
        async move { coordinates(&like, set_positions(&values.await)) }
    }
    /// [`Tensor::argwhere`] with a 1-D tensor per axis: `torch.nonzero(as_tuple=True)`.
    pub fn nonzero(&self) -> Vec<Tensor> {
        columns(&self.argwhere())
    }
    /// [`Tensor::nonzero`] for browsers, as [`Tensor::to_vec_async`].
    pub fn nonzero_async(&self) -> impl Future<Output = Vec<Tensor>> + Send + use<> {
        let found = self.argwhere_async();
        async { columns(&found.await) }
    }
    /// The elements where `mask`, of the same shape, holds, in a 1-D tensor:
    /// `torch.masked_select`. The mask is read on the host.
    pub fn mask_select(&self, mask: &Tensor) -> Tensor {
        self.check_mask(mask);
        self.take(&set_positions(&mask.to_dtype(DType::Bool).to_vec_i32()))
    }
    /// [`Tensor::mask_select`] for browsers, as [`Tensor::to_vec_async`].
    pub fn mask_select_async(&self, mask: &Tensor) -> impl Future<Output = Tensor> + Send + use<> {
        self.check_mask(mask);
        let (x, mask) = (self.clone(), mask.to_dtype(DType::Bool).to_vec_i32_async());
        async move { x.take(&set_positions(&mask.await)) }
    }
    /// The elements of `src`, in order, written where `mask` holds: `torch.masked_scatter`. `src`
    /// has one element for each. The mask is read on the host.
    pub fn mask_scatter(&self, mask: &Tensor, src: &Tensor) -> Tensor {
        self.check_mask(mask);
        self.fill_positions(
            &set_positions(&mask.to_dtype(DType::Bool).to_vec_i32()),
            src,
        )
    }
    /// [`Tensor::mask_scatter`] for browsers, as [`Tensor::to_vec_async`].
    pub fn mask_scatter_async(
        &self,
        mask: &Tensor,
        src: &Tensor,
    ) -> impl Future<Output = Tensor> + Send + use<> {
        self.check_mask(mask);
        let (x, src, mask) = (
            self.clone(),
            src.clone(),
            mask.to_dtype(DType::Bool).to_vec_i32_async(),
        );
        async move { x.fill_positions(&set_positions(&mask.await), &src) }
    }
    fn fill_positions(&self, pos: &[u32], src: &Tensor) -> Tensor {
        assert_eq!(
            src.len(),
            pos.len(),
            "mask_scatter needs one value for each element of the mask that holds"
        );
        self.put(pos, src, false)
    }
    fn check_mask(&self, mask: &Tensor) {
        assert_eq!(mask.shape(), self.shape(), "the mask has another shape");
    }
}

fn set_positions(mask: &[i32]) -> Vec<u32> {
    mask.iter()
        .enumerate()
        .filter(|(_, m)| **m != 0)
        .map(|(i, _)| i as u32)
        .collect()
}

fn coordinates(like: &Tensor, positions: Vec<u32>) -> Tensor {
    let (shape, st) = (like.shape(), strides(like.shape()));
    let along = |p: u32| {
        shape
            .iter()
            .zip(&st)
            .map(move |(&n, &s)| (p as usize / s % n) as i32)
    };
    Tensor::from_i32(
        positions.iter().flat_map(|&p| along(p)).collect(),
        &[positions.len(), shape.len()],
        like.device(),
    )
}

fn columns(found: &Tensor) -> Vec<Tensor> {
    let count = found.shape()[0];
    (0..found.shape()[1])
        .map(|d| found.narrow(1, d, 1).reshape(&[count]))
        .collect()
}
