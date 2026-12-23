//! Selecting, reordering and sorting by index.
//!
//! Indices are read on the host, as with [`Tensor::select`]: an index tensor on a GPU costs one
//! download. Values move on the device and keep their gradients.

use super::*;

impl Tensor {
    /// Writes `update` along a non-batch axis starting at `starts[b]` in each batch.
    /// Circular writes wrap at the end of the axis; the last write wins.
    pub fn tensor_scatter(&self, axis: isize, update: &Tensor, starts: &[i64], circular: bool) -> Tensor {
        let d = self.axis(axis);
        assert_ne!(d, 0, "cannot scatter along the batch axis");
        assert_eq!(starts.len(), self.shape()[0]);
        assert_eq!(update.rank(), self.rank());
        assert_eq!(update.shape()[..d], self.shape()[..d]);
        assert_eq!(update.shape()[d + 1..], self.shape()[d + 1..]);
        let width = self.shape()[d];
        let inner: usize = self.shape()[d + 1..].iter().product();
        let lines: usize = self.shape()[1..d].iter().product();
        let mut pos = Vec::with_capacity(update.len());
        for (b, &start) in starts.iter().enumerate() {
            for line in 0..lines {
                let base = (b * lines + line) * width;
                for j in 0..update.shape()[d] {
                    let k = start.checked_add(j as i64).unwrap();
                    let k = if circular { k.rem_euclid(width as i64) } else { k } as usize;
                    assert!(k < width, "write outside axis {d}");
                    let offset = (base + k) * inner;
                    pos.extend((offset..offset + inner).map(|p| u32::try_from(p).unwrap()));
                }
            }
        }
        self.put(&pos, update, false).to_dtype(self.dtype())
    }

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

    /// `src` scattered along `axis` as [`Tensor::scatter_along_axis`], values that land on the same
    /// element combined with `op`, as `torch.Tensor.scatter_reduce` and the reductions of ONNX
    /// `ScatterElements`. With `include_self` the element of `self` takes part.
    pub fn scatter_reduce(&self, axis: isize, idx: &Tensor, src: &Tensor, op: ScatterReduce, include_self: bool) -> Tensor {
        let d = self.axis(axis);
        let values: Vec<i64> = idx.to_vec_i32().into_iter().map(i64::from).collect();
        let pos = self.positions_along(d, &values, idx.shape());
        self.put_reduce(&pos, &src.narrow_to(idx.shape()), op, include_self)
    }

    /// `src`, flattened, combined with `op` into the flat positions `pos`, as
    /// [`Tensor::scatter_reduce`] (and ONNX `ScatterND` with a reduction). Positions that nothing
    /// lands on keep their value. Integer means round down, as ONNX does.
    ///
    /// Every target becomes a row of its values, padded with the identity of `op` to the most
    /// values any target gets, and the rows are reduced; ties for `Max` and `Min` share the
    /// gradient evenly, as in PyTorch.
    pub fn put_reduce(&self, pos: &[u32], src: &Tensor, op: ScatterReduce, include_self: bool) -> Tensor {
        assert_eq!(pos.len(), src.len(), "put_reduce of {} values at {} positions", src.len(), pos.len());
        let len = self.len();
        assert!(pos.iter().all(|&p| (p as usize) < len), "position out of range for {:?}", self.shape());
        if op == ScatterReduce::Sum && include_self {
            return self.put(pos, src, true);
        }
        let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (i, &p) in pos.iter().enumerate() {
            groups.entry(p).or_default().push(i as u32);
        }
        let width = 1 + groups.values().map(Vec::len).max().unwrap_or(0);
        let identity = match op {
            ScatterReduce::Sum | ScatterReduce::Mean => 0.0,
            ScatterReduce::Prod => 1.0,
            ScatterReduce::Max => f32::NEG_INFINITY,
            ScatterReduce::Min => f32::INFINITY,
        };
        let dev = self.device();
        let x = self.to_dtype(DType::F32).reshape(&[len, 1]);
        let s = src.to_dtype(DType::F32).reshape(&[src.len(), 1]);
        let table = Tensor::cat(&[&x, &s, &Tensor::full(identity, &[1, 1], dev)], 0);
        let pad = (len + src.len()) as u32;
        let (mut rows, mut counts) = (Vec::with_capacity(groups.len() * width), Vec::with_capacity(groups.len()));
        for (&p, from) in &groups {
            rows.push(if include_self { p } else { pad });
            rows.extend(from.iter().map(|&i| len as u32 + i));
            rows.extend(std::iter::repeat_n(pad, width - 1 - from.len()));
            counts.push((from.len() + include_self as usize) as f32);
        }
        let m = table.select(&rows).reshape(&[groups.len(), width]);
        let mut r = match op {
            ScatterReduce::Sum => m.sum_axis(1),
            ScatterReduce::Mean => &m.sum_axis(1) / &Tensor::from_vec(counts, &[groups.len(), 1], dev),
            ScatterReduce::Prod => m.cumprod(1, false, false).narrow(1, width - 1, 1),
            ScatterReduce::Max => m.max_axis(1),
            ScatterReduce::Min => m.min_axis(1),
        };
        if op == ScatterReduce::Mean && !self.dtype().is_float() {
            r = r.floor();
        }
        let targets: Vec<u32> = groups.keys().copied().collect();
        let y = x.reshape(self.shape()).put(&targets, &r, false);
        let dtype = self.dtype().promote(src.dtype());
        if dtype.is_float() { y.to_dtype(dtype) } else { y.round().to_dtype(DType::I32) }
    }

    /// The distinct values of `self`, or with `axis` its distinct slices along that axis, in
    /// order of first appearance or sorted: `torch.unique` and ONNX `Unique`. Runs on the host.
    pub fn unique(&self, sorted: bool, axis: Option<isize>) -> Unique {
        let (x, d) = match axis {
            Some(a) => (self.clone(), self.axis(a)),
            None => (self.reshape(&[self.len()]), 0),
        };
        let (outer, n, inner) = x.split_at_axis(d);
        let values: Vec<f64> = if x.dtype().is_float() {
            x.to_vec().into_iter().map(f64::from).collect()
        } else {
            x.to_vec_i32().into_iter().map(f64::from).collect()
        };
        let slice = |j: usize| -> Vec<f64> {
            (0..outer).flat_map(|o| (0..inner).map(move |i| (o, i))).map(|(o, i)| values[(o * n + j) * inner + i] + 0.0).collect()
        };
        // Distinct slices in order of first appearance: (key, first index, count).
        let mut seen: HashMap<Vec<u64>, usize> = HashMap::new();
        let mut distinct: Vec<(Vec<f64>, usize, usize)> = Vec::new();
        let mut first_of = Vec::with_capacity(n);
        for j in 0..n {
            let key = slice(j);
            let bits = key.iter().map(|v| v.to_bits()).collect();
            let id = *seen.entry(bits).or_insert_with(|| {
                distinct.push((key, j, 0));
                distinct.len() - 1
            });
            distinct[id].2 += 1;
            first_of.push(id);
        }
        let mut order: Vec<usize> = (0..distinct.len()).collect();
        if sorted {
            order.sort_by(|&a, &b| {
                let (ka, kb) = (&distinct[a].0, &distinct[b].0);
                ka.iter().zip(kb).map(|(x, y)| x.total_cmp(y)).find(|c| c.is_ne()).unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let mut rank = vec![0; distinct.len()];
        for (r, &id) in order.iter().enumerate() {
            rank[id] = r;
        }
        let dev = self.device();
        let ints = |v: Vec<usize>| Tensor::from_i32(v.iter().map(|&i| i as i32).collect(), &[v.len()], dev);
        let firsts: Vec<u32> = order.iter().map(|&id| distinct[id].1 as u32).collect();
        Unique {
            values: x.detach().index_select(d as isize, &firsts),
            indices: ints(firsts.iter().map(|&i| i as usize).collect()),
            inverse: ints(first_of.iter().map(|&id| rank[id]).collect()),
            counts: ints(order.iter().map(|&id| distinct[id].2).collect()),
        }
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

/// How [`Tensor::scatter_reduce`] and [`Tensor::put_reduce`] combine values that land on the
/// same element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScatterReduce {
    Sum,
    Prod,
    Mean,
    Max,
    Min,
}

/// What [`Tensor::unique`] returns. The index tensors are `I32` and 1-D.
pub struct Unique {
    /// The distinct values (or slices), along the axis.
    pub values: Tensor,
    /// Where each distinct value first appears.
    pub indices: Tensor,
    /// For every element (or slice) of the input, its position in `values`.
    pub inverse: Tensor,
    /// How many times each distinct value appears.
    pub counts: Tensor,
}

/// 1 at the flat positions `pos` of a tensor shaped as `like`, else 0.
fn put_mask(like: &Tensor, pos: &[u32]) -> Tensor {
    let mut m = vec![0i32; like.len()];
    pos.iter().for_each(|&p| m[p as usize] = 1);
    Tensor::from_i32(m, like.shape(), like.device())
}
