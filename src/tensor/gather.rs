//! Selecting and writing by index tensors and masks.

use super::*;
use crate::rayon::prelude::*;

impl Tensor {
    /// Entries of `axis` at the positions in `idx`, an integer tensor of any shape, which takes the
    /// place of the axis in the result: `numpy.take` and ONNX `Gather`. A 1-D `idx` gives
    /// `torch.index_select`, and on the rows of a matrix this is an embedding.
    ///
    /// The indices stay on the device. Out of range, they panic where the values are in host
    /// memory; a GPU takes the nearest entry instead, since checking would mean waiting for it.
    pub fn take_axis(&self, axis: isize, idx: &Tensor) -> Tensor {
        self.same_device(idx);
        let d = self.axis(axis);
        let (outer, rows, inner) = self.split_at_axis(d);
        let shape = [&self.shape()[..d], idx.shape(), &self.shape()[d + 1..]].concat();
        let idx = idx.detach().to_dtype(DType::I32).reshape(&[idx.len()]);
        if shape.contains(&0) {
            return Tensor::zeros(&shape, self.device()).to_dtype(self.result());
        }
        let idx = idx.in_range(&[rows], || format!("axis {d} of {:?}", self.shape()));
        let idx = if outer == 1 {
            idx
        } else {
            // The rows of every outer slice.
            let starts = Tensor::arange(0, (outer * rows) as i32, rows as i32, self.device());
            (&starts.reshape(&[outer, 1]) + &idx).reshape(&[outer * idx.len()])
        };
        self.reshape(&[outer * rows, inner])
            .pick(&idx.into())
            .reshape(&shape)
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
            .put_rows(&all[..].into(), &src, op)
            .reshape(self.shape())
    }

    // ---- several indices per position ----

    /// For an index `[.., k]` into the first `k` axes: which row of `[rows, width]` each entry is,
    /// with that shape. Negative indices count from the end.
    fn nd_rows(&self, idx: &Tensor) -> (Index, [usize; 2]) {
        let k = *idx
            .shape()
            .last()
            .expect("the index has an axis for the coordinates");
        assert!(k <= self.rank(), "{k} coordinates for {:?}", self.shape());
        let sizes = &self.shape()[..k];
        let count = numel(&idx.shape()[..idx.rank() - 1]);
        let flat = [numel(sizes), numel(&self.shape()[k..])];
        if k * count == 0 {
            // Without coordinates every entry is the whole tensor.
            return (vec![0; count][..].into(), flat);
        }
        let idx = idx.to_device(self.device()).to_dtype(DType::I32);
        let idx = idx.counted_from_end(sizes, || {
            format!("the first {k} axes of {:?}", self.shape())
        });
        let st = strides(sizes).iter().map(|&s| s as i32).collect();
        let rows = (&idx * &Tensor::from_i32(st, &[k], self.device())).sum_axis(-1);
        (rows.into(), flat)
    }
    /// The parts of the tensor at the coordinates along the last axis of `idx`, which cover its
    /// first axes: ONNX `GatherND`. `idx` of `[.., k]` gives `[.., shape[k..]]`. Coordinates out of
    /// range do as in [`Tensor::take_axis`].
    pub fn gather_nd(&self, idx: &Tensor) -> Tensor {
        let (rows, flat) = self.nd_rows(idx);
        let k = idx.shape()[idx.rank() - 1];
        let shape = [&idx.shape()[..idx.rank() - 1], &self.shape()[k..]].concat();
        self.reshape(&flat).pick(&rows).reshape(&shape)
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
        coordinates(self, mask_positions(self))
    }
    /// [`Tensor::argwhere`] for browsers, as [`Tensor::to_vec_async`].
    pub fn argwhere_async(&self) -> impl Future<Output = Tensor> + Send + use<> {
        let (values, like) = (self.to_dtype(DType::Bool).to_vec_i32_async(), self.detach());
        async move { coordinates(&like, set_positions(&values.await)) }
    }
    /// [`Tensor::argwhere`] with a 1-D tensor per axis: `torch.nonzero(as_tuple=True)`.
    pub fn nonzero(&self) -> Vec<Tensor> {
        let (shape, st) = (self.shape(), strides(self.shape()));
        if let Some(columns) = compact_on_device(self, &st, shape) {
            return columns;
        }
        let positions = mask_positions(self);
        (0..shape.len())
            .map(|d| {
                let mut out = vec![0i32; positions.len()];
                out.par_chunks_mut(1 << 16)
                    .zip(positions.par_chunks(1 << 16))
                    .for_each(|(o, p)| {
                        for (o, &p) in o.iter_mut().zip(p) {
                            *o = (p as usize / st[d] % shape[d]) as i32;
                        }
                    });
                Tensor::from_i32(out, &[positions.len()], self.device())
            })
            .collect()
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
        if let Some([pos]) = compact_on_device(mask, &[1], &[mask.len()]).as_deref() {
            let count = pos.len();
            return self
                .reshape(&[self.len(), 1])
                .pick(&pos.clone().into())
                .reshape(&[count]);
        }
        self.take(&mask_positions(mask))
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
        self.fill_positions(&mask_positions(mask), src)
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

/// On a device whose memory the host cannot read, the columns `(e / steps[d]) % sizes[d]` of the
/// nonzero elements `e` of `mask`, compacted on the device: only the sums of the groups are read.
fn compact_on_device(mask: &Tensor, steps: &[usize], sizes: &[usize]) -> Option<Vec<Tensor>> {
    let device = mask.device();
    let len = mask.len();
    if mask.is_empty() || device.0.host(&mask.0.buf).is_some() || u32::try_from(len).is_err() {
        return None;
    }
    let bytes = mask.to_dtype(DType::Bool);
    let [count, group, compact] = crate::backend::movement::compaction();
    let (blocks, groups) = (len.div_ceil(32), len.div_ceil(32 * 64));
    let counts = device
        .0
        .custom(count, &[&bytes.0.buf], &[len as u32], blocks)?;
    let sums = device
        .0
        .custom(group, &[&counts], &[blocks as u32], groups)?;
    let sums = Tensor::typed_leaf(device, sums, vec![groups], DType::I32, false).to_vec_i32();
    let mut offsets = Vec::with_capacity(groups);
    let mut total = 0u32;
    for s in sums {
        offsets.push(total);
        total += s as u32;
    }
    let (offsets, total) = (device.0.upload(offsets), total as usize);
    let words = total.max(blocks);
    let columns = steps.iter().zip(sizes).map(|(&step, &size)| {
        let params = [
            len as u32,
            blocks as u32,
            step.max(1) as u32,
            size.max(1) as u32,
        ];
        let buf = device
            .0
            .custom(compact, &[&bytes.0.buf, &offsets, &counts], &params, words)?;
        let column = Tensor::typed_leaf(device, buf, vec![words], DType::I32, false);
        Some(if words > total {
            column.narrow(0, 0, total)
        } else {
            column
        })
    });
    columns.collect()
}

/// Reads one byte per element instead of converting the mask to words on the device first.
fn mask_positions(mask: &Tensor) -> Vec<u32> {
    let bytes = mask.to_dtype(DType::Bool).to_bytes();
    const PART: usize = 1 << 16;
    let counts: Vec<usize> = bytes
        .par_chunks(PART)
        .map(|c| c.iter().filter(|&&b| b != 0).count())
        .collect();
    let mut out = vec![0u32; counts.iter().sum()];
    let mut rest = &mut out[..];
    let mut parts = Vec::with_capacity(counts.len());
    for &n in &counts {
        let (head, tail) = rest.split_at_mut(n);
        parts.push(head);
        rest = tail;
    }
    parts
        .into_par_iter()
        .zip(bytes.par_chunks(PART))
        .enumerate()
        .for_each(|(k, (dst, src))| {
            let mut at = 0;
            for (i, &b) in src.iter().enumerate() {
                if b != 0 {
                    dst[at] =
                        u32::try_from(k * PART + i).expect("mask too large for 32-bit positions");
                    at += 1;
                }
            }
        });
    out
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
