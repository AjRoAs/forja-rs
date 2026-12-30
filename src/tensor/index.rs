//! Selecting, reordering and sorting by index.
//!
//! Index tensors stay on the device, values move there, and gradients are kept. Only `unique` reads:
//! how much it returns depends on the values.

use super::*;
use crate::rayon::prelude::*;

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
        let fit = idx.iter().all(|&i| (i as usize) < rows);
        assert!(fit, "index out of range for axis {d} of {:?}", self.shape());
        if outer > 1 && !idx.is_empty() {
            let at = Tensor::from_i32(idx.iter().map(|&i| i as i32).collect(), &[idx.len()], self.device());
            if let Some(y) = self.direct_select(d, &at, false) {
                return y;
            }
        }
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
        if axes.is_empty() {
            return self.clone();
        }
        let along: Vec<usize> = axes.iter().map(|&a| self.axis(a)).collect();
        if let Some(y) = self.direct_flip(&along) {
            return y;
        }
        if !self.is_wide() {
            return self.as_words(|x| x.flip(axes));
        }
        axes.iter().fold(self.clone(), |t, &a| {
            let n = t.shape()[t.axis(a)] as u32;
            t.index_select(a, &(0..n).rev().collect::<Vec<_>>())
        })
    }

    /// Repeats the whole tensor `times[d]` times along each axis, as `torch.Tensor.repeat`.
    pub fn repeat(&self, times: &[usize]) -> Tensor {
        assert_eq!(
            times.len(),
            self.rank(),
            "repeat needs one count per axis of {:?}",
            self.shape()
        );
        if self.dtype().is_quantized() {
            return self.as_words(|x| x.repeat(times));
        }
        // A copy axis has stride zero. Keep the suffix together so even a high-rank
        // tensor needs only a three-axis view, and expand sums the copies in backward.
        let mut t = self.clone();
        let mut shape = self.shape().to_vec();
        for (d, &copies) in times.iter().enumerate() {
            if copies == 1 {
                continue;
            }
            let outer = numel(&shape[..d]);
            let block = numel(&shape[d..]);
            shape[d] = shape[d]
                .checked_mul(copies)
                .expect("repeat dimension overflow");
            t = t
                .reshape(&[outer, 1, block])
                .expand(&[outer, copies, block])
                .reshape(&shape);
        }
        t
    }

    /// Flat positions in `self` of the elements `idx` picks along `axis`, as `torch.gather`.
    fn positions_along(&self, axis: usize, idx: &Tensor) -> Index {
        let (shape, from) = (idx.shape(), self.shape());
        let fits = |d: usize| d == axis || shape[d] <= from[d];
        assert!(
            shape.len() == from.len() && (0..shape.len()).all(fits),
            "indices {shape:?} along axis {axis} of {from:?}"
        );
        let idx = idx.to_device(self.device()).to_dtype(DType::I32);
        if idx.is_empty() {
            return idx.into();
        }
        let idx = idx.counted_from_end(&[from[axis]], || format!("axis {axis} of {from:?}"));
        let st = strides(from);
        let mut pos = &idx * &idx.int(st[axis]);
        for d in (0..shape.len()).filter(|&d| d != axis && shape[d] > 1) {
            let mut line = vec![1; shape.len()];
            line[d] = shape[d];
            let along = Tensor::sequence(shape[d], 0, st[d] as u32, self.device());
            pos = &pos + &along.reshape(&line);
        }
        pos.into()
    }

    /// Element `idx[i]` along `axis` for every position `i` of the index tensor, which has the
    /// rank of `self`: `torch.gather` and ONNX `GatherElements`. Negative indices count from the end.
    /// Those out of range do as in [`Tensor::take_axis`], here and wherever a tensor holds them.
    pub fn take_along_axis(&self, axis: isize, idx: &Tensor) -> Tensor {
        if let Some(y) = self.direct_take(self.axis(axis), idx) {
            return y;
        }
        let pos = self.positions_along(self.axis(axis), idx);
        self.reshape(&[self.len(), 1]).pick(&pos).reshape(idx.shape())
    }

    /// Writes `src` at the positions [`Tensor::take_along_axis`] would read, or adds it there if
    /// `add`: `torch.scatter` and `scatter_add`. Without `add`, the last value written to a repeated
    /// position stays.
    pub fn scatter_along_axis(&self, axis: isize, idx: &Tensor, src: &Tensor, add: bool) -> Tensor {
        if add && let Some(y) = self.direct_scatter(self.axis(axis), idx, src, ScatterReduce::Sum) {
            return y;
        }
        if !add && let Some(y) = self.direct_put(self.axis(axis), idx, src) {
            return y;
        }
        let pos = self.positions_along(self.axis(axis), idx);
        let src = src.to_dtype(self.lane()).narrow_to(idx.shape());
        self.put_at(&pos, &src, add)
    }

    /// Elements at flat positions `idx`, as `torch.take`: a 1-D tensor.
    pub fn take(&self, idx: &[u32]) -> Tensor {
        self.reshape(&[self.len(), 1]).select(idx).reshape(&[idx.len()])
    }

    /// `src`, flattened, written (or added, with `accumulate`) at the flat positions `pos`, as
    /// `torch.Tensor.put`. Where positions repeat without `accumulate`, the last write wins.
    pub fn put(&self, pos: &[u32], src: &Tensor, accumulate: bool) -> Tensor {
        self.put_at(&pos.into(), src, accumulate)
    }
    /// [`Tensor::put`] with the positions wherever they are.
    pub(super) fn put_at(&self, pos: &Index, src: &Tensor, accumulate: bool) -> Tensor {
        let op = accumulate.then_some(ScatterReduce::Sum);
        let y = self.reshape(&[self.len(), 1]).put_rows(pos, &src.reshape(&[src.len(), 1]), op);
        y.reshape(self.shape()).to_dtype(self.promote(src))
    }

    /// `src` scattered along `axis` as [`Tensor::scatter_along_axis`], values that land on the same
    /// element combined with `op`, as `torch.Tensor.scatter_reduce` and the reductions of ONNX
    /// `ScatterElements`. With `include_self` the element of `self` takes part.
    pub fn scatter_reduce(&self, axis: isize, idx: &Tensor, src: &Tensor, op: ScatterReduce, include_self: bool) -> Tensor {
        if include_self && let Some(y) = self.direct_scatter(self.axis(axis), idx, src, op) {
            return y;
        }
        let pos = self.positions_along(self.axis(axis), idx);
        self.reduce_at(&pos, &src.narrow_to(idx.shape()), op, include_self)
    }

    /// For indices of the shape of `self` but along `axis`, the sizes `[n, m, inner]` of the direct
    /// kernels and the indices as `I32` on this device. Out of range they panic where they are in
    /// host memory, as [`Tensor::in_range`] does; a GPU takes the nearest valid one.
    fn columns_along(&self, axis: usize, idx: &Tensor) -> Option<([u32; 3], Tensor)> {
        let (shape, from) = (idx.shape(), self.shape());
        let same = shape.len() == from.len() && (0..shape.len()).all(|d| d == axis || shape[d] == from[d]);
        if !same || idx.is_empty() || self.is_empty() || u32::try_from(self.len().max(idx.len())).is_err() {
            return None;
        }
        let idx = idx.to_device(self.device()).to_dtype(DType::I32);
        let n = from[axis];
        if let Some(words) = self.device().0.host(&idx.0.buf) {
            let wrapped = |&w: &u32| {
                let j = w as i32;
                if j < 0 { i64::from(j) + n as i64 } else { i64::from(j) }
            };
            let outside = |w: &u32| !(0..n as i64).contains(&wrapped(w));
            let words = &words[..idx.len()];
            // One by one, a few would wake the threads for nothing.
            if words.par_iter().with_min_len(1 << 14).any(outside) {
                let bad = wrapped(words.iter().find(|w| outside(w)).unwrap());
                panic!("index {} out of range for axis {axis} of {from:?}", bad as i32);
            }
        }
        let inner: usize = from[axis + 1..].iter().product();
        Some(([n as u32, shape[axis] as u32, inner as u32], idx))
    }

    /// [`Tensor::take_along_axis`] in one pass for 32-bit types, with indices of the shape of `self`
    /// but along `axis`.
    fn direct_take(&self, axis: usize, idx: &Tensor) -> Option<Tensor> {
        if !matches!(self.dtype(), DType::F32 | DType::I32) {
            return None;
        }
        let (sizes, idx) = self.columns_along(axis, idx)?;
        let kernel = crate::backend::movement::take();
        let buf = self.device().0.custom(kernel, &[&self.0.buf, &idx.0.buf], &sizes, idx.len())?;
        let y = Tensor::rule::<TWICE>(buf, idx.shape().to_vec(), self.dtype(), &[self], move |x, _, g| {
            let zeros = Tensor::zeros(x[0].shape(), g.device()).to_dtype(g.dtype());
            vec![Some(zeros.scatter_along_axis(axis as isize, &idx, g, true))]
        });
        Some(y)
    }

    /// Whether one item for each column along `axis` is work enough: a GPU with few long ones would
    /// go through them almost in series.
    fn many_columns(&self, axis: usize, idx: &Tensor) -> bool {
        let (n, m) = (self.shape()[axis], idx.shape().get(axis).copied().unwrap_or(0));
        n > 0 && (self.len() / n >= 2048 || m <= 256 || self.device().0.host(&self.0.buf).is_some())
    }

    /// [`Tensor::scatter_along_axis`] without `add` in one pass for 32-bit types: one item per column
    /// writes its values in order, so the last one stays.
    fn direct_put(&self, axis: usize, idx: &Tensor, src: &Tensor) -> Option<Tensor> {
        let words = matches!(self.dtype(), DType::F32 | DType::I32) && src.dtype() == self.dtype();
        if !words || src.rank() != idx.rank() || (0..idx.rank()).any(|d| src.shape()[d] < idx.shape()[d]) {
            return None;
        }
        self.same_device(src);
        if !self.many_columns(axis, idx) {
            return None;
        }
        let ([n, m, inner], idx) = self.columns_along(axis, idx)?;
        let src = src.narrow_to(idx.shape());
        let columns = (self.len() / n as usize) as u32;
        let (device, bufs) = (&*self.device().0, [&self.0.buf, &idx.0.buf, &src.0.buf]);
        let kernel = crate::backend::movement::put();
        let buf = crate::backend::movement::by_tiles(device, &bufs, [n, m, inner, 3, columns], self.len())
            .or_else(|| device.custom(kernel, &bufs, &[n, m, inner, columns], self.len()))?;
        let a = axis as isize;
        let y = Tensor::rule::<TWICE>(buf, self.shape().to_vec(), self.dtype(), &[self, &src], move |x, _, g| {
            // Which row of the values stayed in each element, from 1 on, or 0 where none landed.
            let mut line = vec![1; idx.rank()];
            line[axis] = m as usize;
            let rows = Tensor::sequence(m as usize, 1, 1, g.device()).reshape(&line).expand(idx.shape());
            let none = Tensor::zeros(x[0].shape(), g.device()).to_dtype(DType::I32);
            let last = none.scatter_along_axis(a, &idx, &rows, false);
            let kept = x[0].0.requires_grad.then(|| g.keep(&last.eq(0)));
            let written = x[1].0.requires_grad.then(|| {
                g.take_along_axis(a, &idx).keep(&last.take_along_axis(a, &idx).eq(&rows))
            });
            vec![kept, written]
        });
        Some(y)
    }

    /// [`Tensor::scatter_reduce`] with `include_self` in one pass for `F32`, one item per column
    /// combining its values in order from the own value, as PyTorch on the CPU, with indices of the
    /// shape of `self` but along `axis`.
    fn direct_scatter(&self, axis: usize, idx: &Tensor, src: &Tensor, op: ScatterReduce) -> Option<Tensor> {
        let code = match op {
            ScatterReduce::Sum => 0,
            ScatterReduce::Max => 1,
            ScatterReduce::Min => 2,
            _ => return None,
        };
        if self.dtype() != DType::F32 || src.dtype() != DType::F32 || src.rank() != idx.rank() {
            return None;
        }
        if (0..idx.rank()).any(|d| src.shape()[d] < idx.shape()[d]) {
            return None;
        }
        self.same_device(src);
        if !self.many_columns(axis, idx) {
            return None;
        }
        let ([n, m, inner], idx) = self.columns_along(axis, idx)?;
        let src = src.narrow_to(idx.shape());
        let columns = (self.len() / n as usize) as u32;
        let kernel = crate::backend::movement::scatter();
        let bufs = [&self.0.buf, &idx.0.buf, &src.0.buf];
        let params = [n, m, inner, code, columns];
        let device = &*self.device().0;
        let buf = crate::backend::movement::by_tiles(device, &bufs, params, self.len())
            .or_else(|| device.custom(kernel, &bufs, &params, self.len()))?;
        let a = axis as isize;
        let y = Tensor::rule::<TWICE>(buf, self.shape().to_vec(), DType::F32, &[self, &src], move |x, y, g| {
            if code == 0 {
                return vec![Some(g.clone()), Some(g.take_along_axis(a, &idx))];
            }
            // Ties share the gradient evenly, as in PyTorch.
            let hit = |t: &Tensor, y: &Tensor| t.eq(y).to_dtype(DType::F32);
            let kept = hit(&x[0], y);
            let landed = hit(&x[1], &y.detach().take_along_axis(a, &idx));
            let zeros = Tensor::zeros(x[0].shape(), g.device());
            let share = g / &(&kept + &zeros.scatter_along_axis(a, &idx, &landed, true));
            vec![Some(&share * &kept), Some(&share.take_along_axis(a, &idx) * &landed)]
        });
        Some(y)
    }

    /// `src`, flattened, combined with `op` into the flat positions `pos`, as
    /// [`Tensor::scatter_reduce`] (and ONNX `ScatterND` with a reduction). Positions that nothing
    /// lands on keep their value. Integers are exact, and sums and products wrap around; their means
    /// round down, as ONNX does, and those of types that [compute in 64 bits](Device::computes) are
    /// exact up to 2^53. Ties for `Max` and `Min` share the gradient evenly, as in PyTorch.
    pub fn put_reduce(&self, pos: &[u32], src: &Tensor, op: ScatterReduce, include_self: bool) -> Tensor {
        assert_eq!(pos.len(), src.len(), "put_reduce of {} values at {} positions", src.len(), pos.len());
        let fit = pos.iter().all(|&p| (p as usize) < self.len());
        assert!(fit, "position out of range for {:?}", self.shape());
        self.reduce_at(&pos.into(), src, op, include_self)
    }
    fn reduce_at(&self, pos: &Index, src: &Tensor, op: ScatterReduce, include_self: bool) -> Tensor {
        let src = src.reshape(&[src.len(), 1]);
        self.reshape(&[self.len(), 1]).combine_rows(pos, &src, op, include_self).reshape(self.shape())
    }

    /// The distinct values of `self`, or with `axis` its distinct slices along that axis, in
    /// order of first appearance or sorted: `torch.unique` and ONNX `Unique`. Slices, types of 64
    /// bits and short tensors are compared on the host.
    pub fn unique(&self, sorted: bool, axis: Option<isize>) -> Unique {
        let one = axis.is_none() || self.rank() == 1;
        if let Some(u) = one.then(|| self.reshape(&[self.len()]).unique_on_device(sorted)).flatten() {
            return u;
        }
        self.unique_of(&self.sort_keys(), sorted, axis)
    }
    /// [`Tensor::unique`] for browsers, as [`Tensor::to_vec_async`].
    pub fn unique_async(&self, sorted: bool, axis: Option<isize>) -> impl Future<Output = Unique> + Send + use<> {
        let (x, keys) = (self.detach(), self.keyed());
        let words = keys.words_async();
        async move { x.unique_of(&keys_of(keys.dtype(), &words.await), sorted, axis) }
    }
    fn unique_of(&self, values: &[i64], sorted: bool, axis: Option<isize>) -> Unique {
        let (x, d) = match axis {
            Some(a) => (self.clone(), self.axis(a)),
            None => (self.reshape(&[self.len()]), 0),
        };
        let (outer, n, inner) = x.split_at_axis(d);
        if outer * inner == 1 {
            return x.unique_values(values, sorted);
        }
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

    /// [`Tensor::unique`] of a line without its values leaving the device: only their number does.
    /// `None` for types of 64 bits, for short lines of a GPU, or if it cannot sort.
    fn unique_on_device(&self, sorted: bool) -> Option<Unique> {
        let (n, device) = (self.len(), self.device());
        let wide = self.dtype().bits().is_none_or(|bits| bits == 64);
        if wide || self.is_empty() {
            return None;
        }
        let x = self.keyed();
        if let Some(words) = device.0.host(&x.0.buf) {
            return Some(self.unique_runs(&words[..n], x.dtype(), sorted));
        }
        if n < UNIQUE_ON_DEVICE {
            return None;
        }
        let (values, order) = x.sort_with(0, 0, n, false)?;
        let line = |buf: Buf, len: usize| Tensor::typed_leaf(device, buf, vec![len], DType::I32, false);
        // The number of the run that each place of the sorted line is in.
        let run = line(device.0.number_runs(x.dtype(), &values.0.buf, n)?, n);
        let runs = run.narrow(0, n - 1, 1).to_vec_i32()[0] as usize + 1;
        let [each, starts] = device.0.undo_sort(&order.0.buf, &run.0.buf, n, runs)?;
        let (mut inverse, starts) = (line(each, n), line(starts, runs));
        let ends = Tensor::cat(&[&starts.narrow(0, 1, runs - 1), &self.int(n).reshape(&[1])], 0);
        let mut counts = &ends - &starts;
        let pick = |t: &Tensor, at: &Tensor| t.reshape(&[t.len(), 1]).pick(&at.clone().into()).reshape(&[at.len()]);
        // Equal ones keep their order, so the first of a run is where its value first appears.
        let mut firsts = pick(&order, &starts);
        if !sorted {
            let (by_place, by) = firsts.sort(0, false);
            let rank = &line(device.0.last_writer(&by.0.buf, runs, runs)?, runs) - &self.int(runs);
            (firsts, counts, inverse) = (by_place, pick(&counts, &by), pick(&rank, &inverse));
        }
        let values = self.detach().take_along_axis(0, &firsts);
        Some(Unique { values, indices: firsts, inverse, counts })
    }

    /// The same from the `words` of the line, which are those of `ty`.
    fn unique_runs(&self, words: &[u32], ty: DType, sorted: bool) -> Unique {
        let found = crate::backend::cpu::sort::distinct(words, ty, sorted);
        let ints = |v: Vec<u32>| {
            let n = v.len();
            Tensor::typed_leaf(self.device(), self.device().0.upload(v), vec![n], DType::I32, false)
        };
        Unique {
            values: self.detach().index_select(0, &found.firsts),
            indices: ints(found.firsts),
            inverse: ints(found.inverse),
            counts: ints(found.counts),
        }
    }

    /// [`Tensor::unique`] of a line, whose keys are `keys`, by sorting it.
    fn unique_values(&self, keys: &[i64], sorted: bool) -> Unique {
        let order = crate::backend::cpu::sort::sort_wide(keys, keys.len(), false);
        // Equal ones are in order, so the first of a run is where its value first appears.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (place, &at) in order.iter().enumerate() {
            if place == 0 || keys[at as usize] != keys[order[place - 1] as usize] {
                runs.push((at as usize, place));
            }
        }
        let ends: Vec<usize> = runs.iter().skip(1).map(|r| r.1).chain([keys.len()]).collect();
        let mut by: Vec<usize> = (0..runs.len()).collect();
        if !sorted {
            by.sort_unstable_by_key(|&r| runs[r].0);
        }
        let mut inverse = vec![0i32; keys.len()];
        for (rank, &r) in by.iter().enumerate() {
            order[runs[r].1..ends[r]].iter().for_each(|&at| inverse[at as usize] = rank as i32);
        }
        let ints = |v: Vec<i32>| {
            let n = v.len();
            Tensor::from_i32(v, &[n], self.device())
        };
        let firsts: Vec<u32> = by.iter().map(|&r| runs[r].0 as u32).collect();
        Unique {
            values: self.detach().index_select(0, &firsts),
            indices: ints(firsts.iter().map(|&i| i as i32).collect()),
            inverse: ints(inverse),
            counts: ints(by.iter().map(|&r| (ends[r] - runs[r].1) as i32).collect()),
        }
    }

    /// The leading part of `self` of `shape`, axis by axis.
    fn narrow_to(&self, shape: &[usize]) -> Tensor {
        if self.shape() == shape {
            return self.clone();
        }
        (0..shape.len()).fold(self.clone(), |t, d| t.narrow(d as isize, 0, shape[d]))
    }

    /// The `k` largest (or smallest) values along `axis` and their indices, largest first.
    /// Ties keep the lower index first.
    pub fn topk(&self, k: usize, axis: isize, largest: bool) -> (Tensor, Tensor) {
        let d = self.axis(axis);
        let n = self.shape()[d];
        assert!(k <= n, "top {k} of {n}");
        self.sorted_part(d, 0, k, largest)
    }

    /// `count` elements along `d` from place `first` of the sorted order on, and their indices.
    pub(super) fn sorted_part(&self, d: usize, first: usize, count: usize, descending: bool) -> (Tensor, Tensor) {
        let axis = d as isize;
        if let Some(both) = self.sort_with(d, first, count, descending) {
            return both;
        }
        let idx = self.sort_order(d, !descending).narrow(axis, first, count);
        (self.take_along_axis(axis, &idx), idx)
    }

    /// The values and the indices in one operation, where the backend has it for the type.
    fn sort_with(&self, d: usize, first: usize, count: usize, descending: bool) -> Option<(Tensor, Tensor)> {
        let dtype = self.dtype();
        // Types that are widened to sort come back with the same bits, but for those of a NaN.
        let stored = dtype.bits().filter(|&bits| bits < 64)?;
        if self.is_empty() || count == 0 {
            return None;
        }
        let x = if stored == 32 { self.detach() } else { self.detach().to_dtype(dtype.lane()) };
        let (last, n) = (self.rank() - 1, self.shape()[d]);
        let turned = |t: Tensor| if d == last { t } else { t.transpose(d as isize, -1) };
        let x = turned(x);
        let s = Sort { ty: x.dtype(), lines: x.len() / n, n, first, count, descending };
        profile::work(0, 4 * x.len());
        let [values, order] = self.device().0.sort(&x.0.buf, &s)?;
        let mut shape = x.shape().to_vec();
        shape[last] = count;
        let values = turned(Tensor::typed_leaf(self.device(), values, shape.clone(), x.dtype(), false));
        let order = turned(Tensor::typed_leaf(self.device(), order, shape, DType::I32, false));
        Some((self.picked(&values.to_dtype(dtype), d, &order), order))
    }

    /// `values`, the elements of `self` that `idx` picks along `d`, as recorded results.
    pub(super) fn picked(&self, values: &Tensor, d: usize, idx: &Tensor) -> Tensor {
        let idx = idx.clone();
        Tensor::rule::<TWICE>(values.0.buf.clone(), values.0.shape.clone(), self.dtype(), &[self], move |x, _, g| {
            let zeros = Tensor::zeros(x[0].shape(), g.device()).to_dtype(g.float_lane());
            vec![Some(zeros.scatter_along_axis(d as isize, &idx, g, true).to_dtype(x[0].dtype()))]
        })
    }

    /// Sorted along `axis`, with the indices that sort it. Stable.
    pub fn sort(&self, axis: isize, descending: bool) -> (Tensor, Tensor) {
        let n = self.shape()[self.axis(axis)];
        self.topk(n, axis, descending)
    }

    /// The stored type if it is wider than the one operations compute in, or else the latter.
    fn keyed(&self) -> Tensor {
        match self.dtype() {
            DType::U32 | DType::F64 | DType::I64 | DType::U64 => self.detach(),
            t => self.detach().to_dtype(t.lane()),
        }
    }
    /// Integers in the order of the values, for sorting and comparing on the host without losing
    /// digits of any type. Both zeros are equal, and so are all NaN, which come last, as in PyTorch.
    pub(super) fn sort_keys(&self) -> Vec<i64> {
        let x = self.keyed();
        keys_of(x.dtype(), &x.words())
    }

    /// The indices that sort every line along `d`, `I32`. Stable both ways. Types of 64 bits sort on
    /// the host.
    pub(super) fn sort_order(&self, d: usize, ascending: bool) -> Tensor {
        let (device, shape) = (self.device(), self.shape());
        if self.is_empty() {
            return Tensor::from_i32(vec![], shape, device);
        }
        let (last, n) = (self.rank() - 1, shape[d]);
        if self.dtype().bits() == Some(64) {
            let lines = if d == last { self.detach() } else { self.detach().transpose(d as isize, -1) };
            let order = crate::backend::cpu::sort::sort_wide(&lines.sort_keys(), n, !ascending);
            let order = Tensor::from_i32(order, lines.shape(), device);
            return if d == last { order } else { order.transpose(d as isize, -1) };
        }
        let keys = self.short_keys();
        let keys = if ascending { keys } else { &keys ^ -1 };
        let keys = if d == last { keys } else { keys.transpose(d as isize, -1) };
        let (lines, flipped) = (keys.len() / n, keys.shape().to_vec());
        let order = device.0.argsort(&keys.0.buf, lines, n).unwrap_or_else(|| {
            // The CPU always sorts.
            let host = Device::cpu();
            let order = host.0.argsort(&keys.to_device(&host).0.buf, lines, n).unwrap();
            device.0.upload(host.0.download(&order, lines * n))
        });
        let order = Tensor::typed_leaf(device, order, flipped, DType::I32, false);
        if d == last { order } else { order.transpose(d as isize, -1) }
    }

    /// [`Tensor::sort_keys`] on the device, for types of up to 32 bits.
    fn short_keys(&self) -> Tensor {
        let x = self.keyed();
        if x.dtype() == DType::U32 {
            return &x.reinterpret(DType::I32) ^ i32::MIN;
        }
        if x.dtype() == DType::I32 {
            return x;
        }
        const INFINITY: i32 = f32::INFINITY.to_bits() as i32;
        let bits = x.reinterpret(DType::I32);
        let size = &bits & i32::MAX;
        let negative = &bits.lt(0) & &size.le(INFINITY);
        Tensor::where_(&negative, &size.neg(), &size.minimum(INFINITY + 1))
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
        if let Some(y) = self.direct_triangle(rows, cols, k, lower) {
            return y;
        }
        let held = if lower { [i64::MIN, k] } else { [k, i64::MAX] };
        self.keep(&Tensor::band(rows, cols, self.device(), held))
    }
    /// [`Tensor::triangle`] of `F32` in one pass, without building the band.
    fn direct_triangle(&self, rows: usize, cols: usize, k: i64, lower: bool) -> Option<Tensor> {
        if self.dtype() != DType::F32 || self.is_empty() || u32::try_from(self.len()).is_err() {
            return None;
        }
        // In range, the diagonal fits 32 bits; the kernels read it back as `i32`.
        let k32 = k.clamp(-(rows as i64), cols as i64) as i32 as u32;
        let params = [rows as u32, cols as u32, k32, u32::from(lower)];
        let kernel = crate::backend::movement::triangle();
        let buf = self.device().0.custom(kernel, &[&self.0.buf], &params, self.len())?;
        let y = Tensor::rule::<TWICE>(buf, self.shape().to_vec(), DType::F32, &[self], move |_, _, g| {
            vec![Some(g.triangle(k, lower))]
        });
        Some(y)
    }

    /// `[.., classes]`: 1 at the class of each element of an integer tensor, else 0, in `F32`.
    pub fn one_hot(&self, classes: usize) -> Tensor {
        if let Some(y) = self.detach().to_dtype(DType::I32).direct_one_hot(classes) {
            return y;
        }
        let iota = Tensor::from_i32((0..classes as i32).collect(), &[classes], self.device());
        let shape = [self.shape(), &[1]].concat();
        self.to_dtype(DType::I32).reshape(&shape).eq(&iota).to_dtype(DType::F32)
    }
}

/// How [`Tensor::scatter_reduce`] and [`Tensor::put_reduce`] combine values that land on the
/// same element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScatterReduce {
    /// Adds them.
    Sum,
    /// Multiplies them.
    Prod,
    /// Takes their mean.
    Mean,
    /// Keeps the largest.
    Max,
    /// Keeps the smallest.
    Min,
}

/// Elements from which [`Tensor::unique`] stays on the device.
const UNIQUE_ON_DEVICE: usize = 1 << 14;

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

/// What [`Tensor::sort_keys`] gives for the stored words of a type of 32 or 64 bits.
fn keys_of(dtype: DType, words: &[u32]) -> Vec<i64> {
    let key = |v: f64| {
        let bits = if v.is_nan() { f64::NAN.abs() } else { v + 0.0 }.to_bits() as i64;
        // Negative floats grow in the opposite direction.
        bits ^ (((bits >> 63) as u64) >> 1) as i64
    };
    let pairs = || words.as_chunks::<2>().0.iter().map(|&[low, high]| u64::from(high) << 32 | u64::from(low));
    match dtype {
        DType::F64 => pairs().map(|v| key(f64::from_bits(v))).collect(),
        DType::I64 => pairs().map(|v| v as i64).collect(),
        DType::U64 => pairs().map(|v| (v ^ 1 << 63) as i64).collect(),
        DType::U32 => words.iter().map(|&w| i64::from(w)).collect(),
        DType::I32 => words.iter().map(|&w| i64::from(w as i32)).collect(),
        _ => words.iter().map(|&w| key(f64::from(f32::from_bits(w)))).collect(),
    }
}
