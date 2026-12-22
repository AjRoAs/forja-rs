//! Selecting, reordering and sorting by index.
//!
//! Indices are read on the host, as with [`Tensor::select`]: an index tensor on a GPU costs one
//! download. Values move on the device and keep their gradients.

use super::*;

impl Tensor {
    /// Entries `idx` of `axis`, in that order, as `torch.index_select`.
    pub fn index_select(&self, axis: isize, idx: &[u32]) -> Tensor {
        let d = self.axis(axis);
        let rows = self.shape()[d];
        let outer: usize = self.shape()[..d].iter().product();
        let inner: usize = self.shape()[d + 1..].iter().product();
        let mut shape = self.0.shape.clone();
        shape[d] = idx.len();
        if outer == 1 {
            return self.reshape(&[rows, inner]).select(idx).reshape(&shape);
        }
        // Rows of every outer slice, one `select` over `[outer * rows, inner]`.
        let all: Vec<u32> = (0..outer as u32)
            .flat_map(|o| idx.iter().map(move |&i| o * rows as u32 + i))
            .collect();
        self.reshape(&[outer * rows, inner]).select(&all).reshape(&shape)
    }

    /// Reverses the order along each of `axes`.
    pub fn flip(&self, axes: &[isize]) -> Tensor {
        axes.iter().fold(self.clone(), |t, &a| {
            let n = t.shape()[t.axis(a)] as u32;
            t.index_select(a, &(0..n).rev().collect::<Vec<_>>())
        })
    }

    /// Repeats the whole tensor `times[d]` times along each axis, as `torch.Tensor.repeat`.
    pub fn repeat(&self, times: &[usize]) -> Tensor {
        assert_eq!(times.len(), self.rank(), "repeat needs one count per axis of {:?}", self.shape());
        times.iter().enumerate().fold(self.clone(), |t, (d, &k)| {
            let n = t.shape()[d] as u32;
            let idx: Vec<u32> = (0..k as u32 * n).map(|i| i % n.max(1)).collect();
            t.index_select(d as isize, &idx)
        })
    }

    /// Flat positions in `self` of the elements `idx` picks along `axis`, as `torch.gather`.
    fn positions_along(&self, axis: usize, idx: &[i64], shape: &[usize]) -> Vec<u32> {
        assert_eq!(shape.len(), self.rank(), "index of rank {} for {:?}", shape.len(), self.shape());
        let st = strides(self.shape());
        let ist = strides(shape);
        let n = self.shape()[axis] as i64;
        idx.iter()
            .enumerate()
            .map(|(i, &k)| {
                let k = if k < 0 { k + n } else { k };
                assert!((0..n).contains(&k), "index {k} out of range for axis {axis} of {:?}", self.shape());
                let mut pos = 0;
                for d in 0..shape.len() {
                    let at = i / ist[d] % shape[d];
                    pos += if d == axis { k as usize } else { at } * st[d];
                }
                pos as u32
            })
            .collect()
    }

    /// Element `idx[i]` along `axis` for every position `i` of the index tensor, which has the
    /// rank of `self`: `torch.gather` and ONNX `GatherElements`. Negative indices count from the end.
    pub fn take_along_axis(&self, axis: isize, idx: &Tensor) -> Tensor {
        let d = self.axis(axis);
        let values: Vec<i64> = idx.to_vec_i32().into_iter().map(i64::from).collect();
        let pos = self.positions_along(d, &values, idx.shape());
        self.reshape(&[self.len(), 1]).select(&pos).reshape(idx.shape())
    }

    /// Writes `src` at the positions [`Tensor::take_along_axis`] would read, or adds it there if
    /// `add`: `torch.scatter` and `scatter_add`. Without `add`, repeated positions keep one value.
    pub fn scatter_along_axis(&self, axis: isize, idx: &Tensor, src: &Tensor, add: bool) -> Tensor {
        let d = self.axis(axis);
        let values: Vec<i64> = idx.to_vec_i32().into_iter().map(i64::from).collect();
        let pos = self.positions_along(d, &values, idx.shape());
        let src = src.to_dtype(self.dtype().lane()).narrow_to(idx.shape());
        self.put(&pos, &src, add)
    }

    /// Elements at flat positions `idx`, as `torch.take`: a 1-D tensor.
    pub fn take(&self, idx: &[u32]) -> Tensor {
        self.reshape(&[self.len(), 1]).select(idx).reshape(&[idx.len()])
    }

    /// `src`, flattened, written (or added, with `accumulate`) at the flat positions `pos`, as
    /// `torch.Tensor.put`. Where positions repeat without `accumulate`, the last write wins.
    pub fn put(&self, pos: &[u32], src: &Tensor, accumulate: bool) -> Tensor {
        let add = accumulate;
        let len = self.len();
        let rows = |t: &Tensor| t.reshape(&[t.len(), 1]);
        let put = |t: &Tensor| t.select_add_rows(pos, len).reshape(self.shape());
        let y = if add {
            self + &put(&rows(src))
        } else {
            // The last write wins where positions repeat.
            let mut last = vec![u32::MAX; len];
            for (i, &p) in pos.iter().enumerate() {
                last[p as usize] = i as u32;
            }
            let (keep, from): (Vec<u32>, Vec<u32>) = last
                .iter()
                .enumerate()
                .filter(|&(_, &i)| i != u32::MAX)
                .map(|(p, &i)| (p as u32, i))
                .unzip();
            let src = rows(src).select(&from);
            let hit = put_mask(self, &keep);
            &self.keep(&hit.eq(&Tensor::zeros(&[], self.device()))) + &src.select_add_rows(&keep, len).reshape(self.shape())
        };
        y.to_dtype(self.dtype().promote(src.dtype()))
    }

    /// Adds row `i` to row `idx[i]` of a `[rows, width]` zero matrix, with gradients.
    pub(crate) fn select_add_rows(&self, idx: &[u32], rows: usize) -> Tensor {
        let x = self.to_dtype(DType::F32);
        let width = x.shape()[1];
        let buf = x.device().0.select_add(&x.0.buf, idx, rows, width);
        let idx = idx.to_vec();
        let y = Tensor::op(buf, vec![rows, width], &[&x], move |_, _, g| vec![Some(g.select(&idx))]);
        if self.dtype().is_float() { y.to_dtype(self.dtype()) } else { y.to_dtype(DType::I32) }
    }

    /// The leading part of `self` of `shape`, axis by axis.
    fn narrow_to(&self, shape: &[usize]) -> Tensor {
        if self.shape() == shape {
            return self.clone();
        }
        (0..shape.len()).fold(self.clone(), |t, d| t.narrow(d as isize, 0, shape[d]))
    }

    /// The `k` largest (or smallest) values along `axis` and their indices, largest first.
    /// Ties keep the lower index first. Sorting runs on the host.
    pub fn topk(&self, k: usize, axis: isize, largest: bool) -> (Tensor, Tensor) {
        let d = self.axis(axis);
        let n = self.shape()[d];
        assert!(k <= n, "top {k} of {n}");
        let order = self.sort_order(d, !largest);
        let (outer, inner) = (self.shape()[..d].iter().product::<usize>(), self.shape()[d + 1..].iter().product::<usize>());
        let mut shape = self.0.shape.clone();
        shape[d] = k;
        let mut idx = Vec::with_capacity(outer * k * inner);
        for o in 0..outer {
            for j in 0..k {
                for i in 0..inner {
                    idx.push(order[(o * inner + i) * n + j] as i32);
                }
            }
        }
        let idx = Tensor::from_i32(idx, &shape, self.device());
        (self.take_along_axis(d as isize, &idx), idx)
    }

    /// Sorted along `axis`, with the indices that sort it. Stable.
    pub fn sort(&self, axis: isize, descending: bool) -> (Tensor, Tensor) {
        let n = self.shape()[self.axis(axis)];
        self.topk(n, axis, descending)
    }

    /// For every line along `d`, the order of its indices, as `[outer, inner, n]`.
    fn sort_order(&self, d: usize, ascending: bool) -> Vec<usize> {
        let n = self.shape()[d];
        let inner: usize = self.shape()[d + 1..].iter().product();
        let values = if self.dtype().is_float() {
            self.to_vec()
        } else {
            self.to_vec_i32().into_iter().map(|v| v as f32).collect()
        };
        let lines = values.len() / n.max(1);
        let mut out = Vec::with_capacity(values.len());
        for line in 0..lines {
            let (o, i) = (line / inner, line % inner);
            let at = |j: usize| values[(o * n + j) * inner + i];
            let mut order: Vec<usize> = (0..n).collect();
            // NaN sorts as the largest value, as in PyTorch.
            let key = |j: &usize| {
                let v = at(*j);
                if v.is_nan() { f32::INFINITY } else { v }
            };
            order.sort_by(|a, b| {
                let (x, y) = (key(a), key(b));
                let c = x.partial_cmp(&y).unwrap().then((at(*a).is_nan()).cmp(&at(*b).is_nan()));
                if ascending { c } else { c.reverse() }
            });
            out.extend(order);
        }
        out
    }

    /// Lower triangle of the last two axes: entries with `col - row <= k`, the rest 0.
    pub fn tril(&self, k: i64) -> Tensor {
        self.triangle(k, true)
    }
    /// Upper triangle: entries with `col - row >= k`.
    pub fn triu(&self, k: i64) -> Tensor {
        self.triangle(k, false)
    }
    fn triangle(&self, k: i64, lower: bool) -> Tensor {
        let r = self.rank();
        assert!(r >= 2, "triangle of {:?}", self.shape());
        let (rows, cols) = (self.shape()[r - 2], self.shape()[r - 1]);
        let mask: Vec<i32> = (0..rows * cols)
            .map(|i| {
                let diff = (i % cols) as i64 - (i / cols) as i64;
                (if lower { diff <= k } else { diff >= k }) as i32
            })
            .collect();
        let mask = Tensor::from_i32(mask, &[rows, cols], self.device());
        self.keep(&mask)
    }

    /// `[.., classes]`: 1 at the class of each element of an integer tensor, else 0, in `F32`.
    pub fn one_hot(&self, classes: usize) -> Tensor {
        let iota = Tensor::from_i32((0..classes as i32).collect(), &[classes], self.device());
        let shape = [self.shape(), &[1]].concat();
        self.to_dtype(DType::I32).reshape(&shape).eq(&iota).to_dtype(DType::F32)
    }
}

/// 1 at the flat positions `pos` of a tensor shaped as `like`, else 0.
fn put_mask(like: &Tensor, pos: &[u32]) -> Tensor {
    let mut m = vec![0i32; like.len()];
    pos.iter().for_each(|&p| m[p as usize] = 1);
    Tensor::from_i32(m, like.shape(), like.device())
}
