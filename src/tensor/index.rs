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
        let src = src.to_dtype(self.lane()).narrow_to(idx.shape());
        self.put(&pos, &src, add)
    }

    /// Elements at flat positions `idx`, as `torch.take`: a 1-D tensor.
    pub fn take(&self, idx: &[u32]) -> Tensor {
        self.reshape(&[self.len(), 1]).select(idx).reshape(&[idx.len()])
    }

    /// `src`, flattened, written (or added, with `accumulate`) at the flat positions `pos`, as
    /// `torch.Tensor.put`. Where positions repeat without `accumulate`, the last write wins.
    pub fn put(&self, pos: &[u32], src: &Tensor, accumulate: bool) -> Tensor {
        let op = accumulate.then_some(ScatterReduce::Sum);
        let y = self.reshape(&[self.len(), 1]).put_rows(pos, &src.reshape(&[src.len(), 1]), op);
        y.reshape(self.shape()).to_dtype(self.promote(src))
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
    /// lands on keep their value. Integer means round down, as ONNX does. Integers are added exactly,
    /// but the other operations go through `F32`, exact up to 2^24, unless the type
    /// [computes in 64 bits](Device::computes); means of those are exact up to 2^53.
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
        let dtype = self.promote(src);
        let lane = dev.lane(dtype);
        let ty = match lane {
            DType::I64 | DType::U64 if op == ScatterReduce::Mean => DType::F64,
            DType::F64 | DType::I64 | DType::U64 => lane,
            _ => DType::F32,
        };
        let x = self.to_dtype(ty).reshape(&[len, 1]);
        let s = src.to_dtype(ty).reshape(&[src.len(), 1]);
        let table = Tensor::cat(&[&x, &s, &Tensor::full(identity, &[1, 1], dev).to_dtype(ty)], 0);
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
        if lane.bits() == Some(64) {
            return self.to_dtype(lane).put(&targets, &r.to_dtype(lane), false);
        }
        let y = x.reshape(self.shape()).put(&targets, &r, false);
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
        let values = x.sort_keys();
        let slice = |j: usize| -> Vec<i64> {
            (0..outer).flat_map(|o| (0..inner).map(move |i| (o, i))).map(|(o, i)| values[(o * n + j) * inner + i]).collect()
        };
        // Distinct slices in order of first appearance: (key, first index, count).
        let mut seen: HashMap<Vec<i64>, usize> = HashMap::new();
        let mut distinct: Vec<(Vec<i64>, usize, usize)> = Vec::new();
        let mut first_of = Vec::with_capacity(n);
        for j in 0..n {
            let key = slice(j);
            let id = *seen.entry(key.clone()).or_insert_with(|| {
                distinct.push((key, j, 0));
                distinct.len() - 1
            });
            distinct[id].2 += 1;
            first_of.push(id);
        }
        let mut order: Vec<usize> = (0..distinct.len()).collect();
        if sorted {
            order.sort_by(|&a, &b| distinct[a].0.cmp(&distinct[b].0));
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
        if self.computes_64() {
            let width = self.shape()[1];
            let buf = wide::select_add(self.dtype(), &self.0.buf, idx, rows, width);
            let idx = idx.to_vec();
            return Tensor::typed_op(buf, vec![rows, width], self.dtype(), &[self], move |_, _, g| {
                vec![Some(g.select(&idx))]
            });
        }
        if self.is_integer() {
            // The backend adds floats. In parts of 11 bits they are exact for 2^13 values per row.
            let x = self.to_dtype(DType::I32);
            let part = |shift: i32| {
                let bits = &x >> shift;
                let bits = if shift < 22 { &bits & 0x7ff } else { bits };
                &bits.to_dtype(DType::F32).select_add_rows(idx, rows).to_dtype(DType::I32) << shift
            };
            return &(&part(0) + &part(11)) + &part(22);
        }
        let x = self.to_dtype(DType::F32);
        let width = x.shape()[1];
        let buf = x.device().0.select_add(&x.0.buf, idx, rows, width);
        let idx = idx.to_vec();
        let y = Tensor::op(buf, vec![rows, width], &[&x], move |_, _, g| vec![Some(g.select(&idx))]);
        y.to_dtype(self.result())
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

    /// Integers in the order of the values, for sorting and comparing on the host without losing
    /// digits of any type. Both zeros are equal, and so are all NaN, which come last, as in PyTorch.
    pub(super) fn sort_keys(&self) -> Vec<i64> {
        if self.dtype() == DType::U64 {
            return self.unsigned().into_iter().map(|v| (v ^ 1 << 63) as i64).collect();
        }
        if self.is_integer() {
            return self.to_vec_i64();
        }
        let key = |v: f64| {
            let bits = if v.is_nan() { f64::NAN.abs() } else { v + 0.0 }.to_bits() as i64;
            // Negative floats grow in the opposite direction.
            bits ^ (((bits >> 63) as u64) >> 1) as i64
        };
        self.to_vec_f64().into_iter().map(key).collect()
    }

    /// For every line along `d`, the order of its indices, as `[outer, inner, n]`.
    pub(super) fn sort_order(&self, d: usize, ascending: bool) -> Vec<usize> {
        let n = self.shape()[d];
        let inner: usize = self.shape()[d + 1..].iter().product();
        let values = self.sort_keys();
        let lines = values.len() / n.max(1);
        let mut out = Vec::with_capacity(values.len());
        for line in 0..lines {
            let (o, i) = (line / inner, line % inner);
            let at = |j: usize| values[(o * n + j) * inner + i];
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                let c = at(a).cmp(&at(b));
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
        self.keep(&Tensor::band(rows, cols, self.device(), |d| if lower { d <= k } else { d >= k }))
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
