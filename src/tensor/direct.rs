//! Operations that move elements in one pass, with the kernels of `backend/movement.rs`.
//!
//! Each returns `None` where its kernel does not reach (other types, more than four axes, a device
//! without kernels of its own, a graph being captured), and the caller then composes the operation
//! from others. Both ways give the same values, though what the
//! composition does with arithmetic may turn -0 into 0 and a NaN into another.

use super::slice::Slice;
use super::*;
use crate::backend::{Kernel, cpu};
use crate::backend::movement as kernels;

/// Constants shorter than this are sent from the host.
const SHORT: usize = 1 << 12;
/// Entries that one element adds up at most on a GPU, where each is the work of one item.
const FEW: usize = 64;

/// An axis of a window, for [`Tensor::direct_assign`]: its size, where the window starts, one of how
/// many elements it takes, how many it takes, and the stride of the values.
#[derive(Clone, Copy)]
struct Part {
    n: usize,
    start: usize,
    step: usize,
    count: usize,
    stride: i64,
}

/// Four numbers after as many `fill` as needed. `None` if there are more, or one is too large.
fn four(values: impl ExactSizeIterator<Item = i64>, fill: u32) -> Option<[u32; 4]> {
    let mut out = [fill; 4];
    let skip = 4usize.checked_sub(values.len())?;
    for (o, v) in out[skip..].iter_mut().zip(values) {
        *o = u32::try_from(v).ok().or_else(|| i32::try_from(v).ok().map(|v| v as u32))?;
    }
    Some(out)
}

/// Sizes and strides without the axes of one element, and with those that follow each other as one.
fn joined(sizes: &[usize], strides: &[i64]) -> Vec<(usize, i64)> {
    let mut axes: Vec<(usize, i64)> = Vec::new();
    for (&n, &s) in sizes.iter().zip(strides).filter(|(n, _)| **n != 1) {
        match axes.last_mut() {
            Some((size, stride)) if *stride == s * n as i64 => (*size, *stride) = (*size * n, s),
            _ => axes.push((n, s)),
        }
    }
    axes
}

/// A mask that the device has gone through: [`Tensor::counted`].
pub(super) struct Counted {
    /// For each 32 elements, where the first that holds goes and a bit for each.
    places: Buf,
    device: Device,
    len: usize,
    pub(super) total: usize,
}

impl Device {
    /// Whether the program can read the memory of the device.
    pub(super) fn on_host(&self) -> bool {
        self.0.host(&self.0.upload(vec![0])).is_some()
    }
}

impl Tensor {
    /// Whether every element is one 32-bit word that kernels may copy.
    fn is_word(&self) -> bool {
        matches!(self.dtype(), DType::F32 | DType::I32) && u32::try_from(self.len()).is_ok()
    }

    /// How many elements share a word, if they have 8 or 16 bits and are not in blocks.
    pub(super) fn per_word(&self) -> Option<usize> {
        let bits = self.dtype().bits().filter(|bits| matches!(bits, 8 | 16))?;
        (!self.dtype().is_quantized()).then_some(32 / bits)
    }

    /// The words that `inner` neighbours take, where kernels for words may move them together.
    fn units(&self, inner: usize) -> Option<usize> {
        if self.is_word() {
            return Some(inner);
        }
        let per = self.per_word()?;
        (inner.is_multiple_of(per) && u32::try_from(self.len()).is_ok()).then_some(inner / per)
    }

    /// The elements of 8 or 16 bits in a window, without converting them.
    pub(super) fn small_view(&self, view: &View) -> Option<Buf> {
        let strides: Vec<i64> = view.strides.iter().map(|&s| s as i64).collect();
        self.small_walk(view.offset, &view.sizes, &strides)
    }

    /// [`Tensor::walk`] for elements of 8 or 16 bits.
    fn small_walk(&self, offset: usize, sizes: &[usize], strides: &[i64]) -> Option<Buf> {
        let (per, len) = (self.per_word()?, numel(sizes));
        if len == 0 || u32::try_from(len.max(self.len())).is_err() {
            return None;
        }
        let axes = joined(sizes, strides);
        let sizes = four(axes.iter().map(|a| a.0 as i64), 1)?;
        let strides = four(axes.iter().map(|a| a.1), 0)?;
        let bits = 32 / per;
        let mut params = vec![bits as u32, len as u32, offset as u32];
        params.extend(sizes);
        params.extend(strides);
        let turned = kernels::turns(bits, offset, &sizes, &strides);
        let kernel = if turned.is_some() { kernels::turn() } else { kernels::small() };
        params.extend(turned.map(|row| row as u32));
        self.device().0.custom(kernel, &[&self.0.buf], &params, len.div_ceil(per))
    }

    /// `outer` rows of `n` elements of this tensor, each followed by `m` of `rhs`, for elements of 8 or
    /// 16 bits of one type.
    pub(super) fn join_small(&self, rhs: &Tensor, outer: usize, n: usize, m: usize) -> Option<Buf> {
        let (per, len) = (self.per_word()?, outer.checked_mul(n + m)?);
        if len == 0 || u32::try_from(len).is_err() {
            return None;
        }
        let (backend, inputs) = (&self.device().0, [&self.0.buf, &rhs.0.buf]);
        if n.is_multiple_of(per) && m.is_multiple_of(per) {
            return backend.concat(inputs[0], inputs[1], outer, n / per, m / per);
        }
        let params = [32 / per, len, n, m].map(|v| v as u32);
        backend.custom(kernels::join_small(), &inputs, &params, len.div_ceil(per))
    }

    /// `start + i * step` in the bits of `dtype`, a 32-bit type, made on the device if it is long.
    pub(super) fn line(start: u32, step: u32, shape: &[usize], dtype: DType, device: &Device) -> Option<Tensor> {
        let len = numel(shape);
        if len < SHORT || u32::try_from(len).is_err() {
            return None;
        }
        let buf = device.0.custom(kernels::line(), &[], &[start, step], len)?;
        Some(Tensor::typed_leaf(device, buf, shape.to_vec(), dtype, false))
    }

    /// 1 where the column minus the row is in `lo..=hi`, else 0, as `Bool` or as `F32`.
    pub(super) fn direct_band(rows: usize, cols: usize, [lo, hi]: [i64; 2], dtype: DType, device: &Device) -> Option<Tensor> {
        let len = rows.checked_mul(cols)?;
        // Room for a word of `Bool` past the end.
        if len == 0 || len >= u32::MAX as usize - 4 || rows.max(cols) >= i32::MAX as usize - 1 {
            return None;
        }
        // Every diagonal is inside.
        let clamp = |d: i64| d.clamp(-(rows as i64) - 1, cols as i64 + 1) as i32 as u32;
        let params = [cols as u32, clamp(lo), clamp(hi), u32::from(dtype == DType::F32), len as u32];
        let buf = device.0.custom(kernels::band(), &[], &params, dtype.words(len))?;
        Some(Tensor::typed_leaf(device, buf, vec![rows, cols], dtype, false))
    }

    /// The elements at `offset + sum(i[d] * strides[d])`, all inside, with strides of either sign.
    /// Without history.
    fn walk(&self, offset: usize, sizes: &[usize], strides: &[i64]) -> Option<Buf> {
        if self.per_word().is_some() {
            return self.small_walk(offset, sizes, strides);
        }
        let len = numel(sizes);
        if !self.is_word() || len == 0 || u32::try_from(len).is_err() {
            return None;
        }
        let axes = joined(sizes, strides);
        let mut params = vec![offset as u32];
        params.extend(four(axes.iter().map(|a| a.0 as i64), 1)?);
        params.extend(four(axes.iter().map(|a| a.1), 0)?);
        self.device().0.custom(kernels::walk(), &[&self.0.buf], &params, len)
    }

    pub(super) fn direct_flip(&self, axes: &[usize]) -> Option<Tensor> {
        let mut steps: Vec<i64> = strides(self.shape()).iter().map(|&s| s as i64).collect();
        let mut offset = 0;
        for (d, s) in steps.iter_mut().enumerate() {
            // Twice the same axis leaves it as it was.
            if axes.iter().filter(|&&a| a == d).count() % 2 == 1 {
                offset += self.shape()[d].saturating_sub(1) * *s as usize;
                *s = -*s;
            }
        }
        let buf = self.walk(offset, self.shape(), &steps)?;
        let axes: Vec<isize> = axes.iter().map(|&a| a as isize).collect();
        Some(Tensor::rule::<TWICE>(buf, self.shape().to_vec(), self.dtype(), &[self], move |_, _, g| {
            vec![Some(g.flip(&axes))]
        }))
    }

    /// [`Tensor::pad_mode`] with a border taken from the tensor: `mode` 0 mirrors it, 1 repeats its
    /// edge and 2 goes around. The sizes have been checked.
    pub(super) fn direct_pad(&self, pads: &[(usize, usize)], mode: u32) -> Option<Tensor> {
        let shape: Vec<usize> = self.shape().iter().zip(pads).map(|(&n, p)| p.0 + n + p.1).collect();
        if !self.is_word() || self.is_empty() || u32::try_from(numel(&shape)).is_err() {
            return None;
        }
        // Sizes and borders, with the axes that do not grow together.
        let mut axes: Vec<(usize, (usize, usize))> = Vec::new();
        for (&n, &p) in self.shape().iter().zip(pads) {
            match axes.last_mut() {
                Some((size, (0, 0))) if p == (0, 0) => *size *= n,
                _ => axes.push((n, p)),
            }
        }
        let mut params = vec![mode];
        params.extend(four(axes.iter().map(|&(n, p)| (p.0 + n + p.1) as i64), 1)?);
        params.extend(four(axes.iter().map(|a| a.0 as i64), 1)?);
        params.extend(four(axes.iter().map(|a| a.1.0 as i64), 0)?);
        if params[1..].iter().any(|&v| v >= 1 << 30) {
            return None;
        }
        let buf = self.device().0.custom(kernels::pad(), &[&self.0.buf], &params, numel(&shape))?;
        let pads = pads.to_vec();
        Some(Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], move |x, _, g| {
            // What was copied to the border goes back to where it came from.
            let back = pads.iter().enumerate().filter(|(_, p)| **p != (0, 0)).fold(g.clone(), |g, (d, &(left, right))| {
                let (n, axis) = (x[0].shape()[d], d as isize);
                let to: Vec<u32> = (0..left).chain(left + n..left + n + right).map(|j| edge(j, left, n, mode)).collect();
                let border = [g.narrow(axis, 0, left), g.narrow(axis, left + n, right)];
                let border = match (left, right) {
                    (_, 0) => border[0].clone(),
                    (0, _) => border[1].clone(),
                    _ => Tensor::cat(&[&border[0], &border[1]], axis),
                };
                g.narrow(axis, left, n).index_put(axis, &to, &border, Some(ScatterReduce::Sum))
            });
            vec![Some(back)]
        }))
    }

    /// [`Tensor::slice_assign`] of values of the same type, for a window with elements.
    pub(super) fn direct_assign(&self, slices: &[Slice], values: &Tensor) -> Option<Tensor> {
        if !self.is_word() || values.dtype() != self.dtype() {
            return None;
        }
        self.same_device(values);
        let at: Vec<(usize, usize)> = (0..self.rank())
            .map(|d| slices.get(d).map_or((0, self.shape()[d]), |s| s.resolve(self.shape()[d])))
            .collect();
        let sizes: Vec<usize> = at.iter().map(|a| a.1).collect();
        if broadcast_shape(values.shape(), &sizes) != sizes {
            return None;
        }
        let steps = broadcast_strides(values.shape(), &sizes);
        let mut offset = 0;
        let mut axes: Vec<Part> = Vec::new();
        for (d, (&n, &(start, count))) in self.shape().iter().zip(&at).enumerate() {
            let step = slices.get(d).map_or(1, |s| s.step);
            let mut stride = steps[d] as i64;
            if step < 0 {
                offset += (count - 1) * steps[d];
                stride = -stride;
            }
            let new = Part { n, start, step: step.unsigned_abs().min(n), count, stride };
            match axes.last_mut() {
                _ if n == 1 => {}
                // An axis taken whole joins the one before.
                Some(a) if count == n && new.step == 1 && a.step == 1 && a.stride == stride * n as i64 => {
                    *a = Part { n: a.n * n, start: a.start * n, step: 1, count: a.count * n, stride };
                }
                _ => axes.push(new),
            }
        }
        let mut params = Vec::with_capacity(21);
        params.extend(four(axes.iter().map(|a| a.n as i64), 1)?);
        params.extend(four(axes.iter().map(|a| a.start as i64), 0)?);
        params.extend(four(axes.iter().map(|a| a.step as i64), 1)?);
        params.extend(four(axes.iter().map(|a| a.count as i64), 1)?);
        params.extend(four(axes.iter().map(|a| a.stride), 0)?);
        params.push(offset as u32);
        let buf = self.device().0.custom(kernels::paste(), &[&self.0.buf, &values.0.buf], &params, self.len())?;
        let slices = slices.to_vec();
        Some(Tensor::rule::<TWICE>(buf, self.shape().to_vec(), self.dtype(), &[self, values], move |x, _, g| {
            let kept = x[0].0.requires_grad.then(|| g.slice_fill(&slices, 0.0));
            let written = x[1].0.requires_grad.then(|| g.slice(&slices).sum_to(x[1].shape()));
            vec![kept, written]
        }))
    }

    // ---- entries of an axis ----

    /// Entries `idx`, `I32` in range, of the axis `d`. With `nearest` they may be out of it, and
    /// then take the nearest one.
    pub(super) fn direct_select(&self, d: usize, idx: &Tensor, nearest: bool) -> Option<Tensor> {
        let (outer, n, inner) = self.split_at_axis(d);
        let unit = self.units(inner)?;
        let len = outer.checked_mul(idx.len())?.checked_mul(unit)?;
        if self.is_empty() || len == 0 || u32::try_from(len).is_err() {
            return None;
        }
        let params = [n as u32, idx.len() as u32, unit as u32, u32::from(nearest)];
        let buf = self.device().0.custom(kernels::select(), &[&self.0.buf, &idx.0.buf], &params, len)?;
        let mut shape = self.shape().to_vec();
        shape[d] = idx.len();
        let idx = idx.clone();
        Some(Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], move |x, _, g| {
            let idx = if nearest { idx.in_range(&[n], || format!("{n} entries")) } else { idx.clone() };
            // Row by row, as if there were no axes before.
            let starts = Tensor::sequence(outer, 0, n as u32, g.device()).reshape(&[outer, 1]);
            let rows = (&starts + &idx.reshape(&[1, idx.len()])).reshape(&[outer * idx.len()]);
            let wide = g.to_dtype(g.lane()).reshape(&[outer * idx.len(), inner]);
            vec![Some(wide.sum_rows(&rows.into(), outer * n).reshape(x[0].shape()).to_dtype(g.dtype()))]
        }))
    }

    /// [`Tensor::index_put`] that writes over, or adds.
    pub(super) fn direct_index_put(&self, d: usize, idx: &[u32], values: &Tensor, add: bool) -> Option<Tensor> {
        let (_, n, inner) = self.split_at_axis(d);
        let fits = self.is_word() && values.is_word() && values.dtype() == self.dtype();
        if !fits || self.is_empty() || idx.is_empty() || add && self.dtype() != DType::F32 {
            return None;
        }
        self.same_device(values);
        let mut table = vec![0u32; if add { n + 1 } else { n }];
        if add {
            idx.iter().for_each(|&j| table[j as usize + 1] += 1);
            if table.iter().any(|&c| c as usize > FEW) && !self.device().on_host() {
                return None;
            }
            (0..n).for_each(|j| table[j + 1] += table[j]);
            let mut next = table.clone();
            table.resize(n + 1 + idx.len(), 0);
            for (i, &j) in idx.iter().enumerate() {
                let at = &mut next[j as usize];
                table[n + 1 + *at as usize] = i as u32;
                *at += 1;
            }
        } else {
            // One more than the last entry written there.
            idx.iter().zip(1..).for_each(|(&j, i)| table[j as usize] = i);
        }
        // Which entries nothing was written to, and which values stayed.
        let masks = (!add && self.0.requires_grad | values.0.requires_grad).then(|| {
            let own: Vec<i32> = table.iter().map(|&k| i32::from(k == 0)).collect();
            let last: Vec<i32> = idx.iter().zip(1..).map(|(&j, i)| i32::from(table[j as usize] == i)).collect();
            [own, last]
        });
        let table = self.device().0.upload(table);
        let kernel = if add { kernels::add() } else { kernels::merge() };
        let params = [n as u32, idx.len() as u32, inner as u32];
        let buf = self.device().0.custom(kernel, &[&self.0.buf, &values.0.buf, &table], &params, self.len())?;
        let (idx, axis) = (idx.to_vec(), d as isize);
        Some(Tensor::rule::<TWICE>(buf, self.shape().to_vec(), self.dtype(), &[self, values], move |x, _, g| {
            let Some([own, last]) = &masks else {
                return vec![Some(g.clone()), Some(g.index_select(axis, &idx))];
            };
            let along = |mask: &Vec<i32>| {
                let mut line = vec![1; g.rank()];
                line[d] = mask.len();
                Tensor::from_i32(mask.clone(), &line, g.device()).to_dtype(DType::Bool)
            };
            let kept = x[0].0.requires_grad.then(|| g.keep(&along(own)));
            let written = x[1].0.requires_grad.then(|| g.index_select(axis, &idx).keep(&along(last)));
            vec![kept, written]
        }))
    }

    /// 1 at the class of each element, `I32`, along a new last axis.
    pub(super) fn direct_one_hot(&self, classes: usize) -> Option<Tensor> {
        let len = self.len().checked_mul(classes)?;
        if self.dtype() != DType::I32 || len == 0 || u32::try_from(len).is_err() {
            return None;
        }
        let buf = self.device().0.custom(kernels::hot(), &[&self.0.buf], &[classes as u32], len)?;
        Some(Tensor::leaf(self.device(), buf, [self.shape(), &[classes]].concat(), false))
    }

    // ---- masks ----

    /// How many elements of a mask hold in each part of it. `None` if it is empty or the program can
    /// read it: then it need not wait for the device.
    pub(super) fn counted(&self) -> Option<Counted> {
        let (device, len) = (self.device(), self.len());
        if self.is_empty() || device.0.host(&self.0.buf).is_some() || u32::try_from(len).is_err() {
            return None;
        }
        let bytes = self.detach().to_dtype(DType::Bool);
        let [count, group, place, ..] = kernels::compaction();
        let (blocks, groups) = (len.div_ceil(32), len.div_ceil(32 * 64));
        let counts = device.0.custom(count, &[&bytes.0.buf], &[len as u32], blocks)?;
        let sums = device.0.custom(group, &[&counts], &[blocks as u32], groups)?;
        let sums = Tensor::typed_leaf(device, sums, vec![groups], DType::I32, false).to_vec_i32();
        let mut total = 0u32;
        let offsets = (sums.iter()).map(|&s| {
            total += s as u32;
            total - s as u32
        }).collect();
        let inputs = [&bytes.0.buf, &device.0.upload(offsets), &counts];
        let places = device.0.custom(place, &inputs, &[len as u32, blocks as u32], 2 * blocks)?;
        Some(Counted { places, device: device.clone(), len, total: total as usize })
    }

    /// `kernel` of [`kernels::compaction`] over a counted mask, whose result has one word for each
    /// element that holds.
    pub(super) fn compacted(kernel: &Kernel, mask: &Counted, more: &[&Tensor], params: &[u32], dtype: DType) -> Option<Tensor> {
        // One item for each 8 elements, also where fewer hold.
        let words = mask.total.max(mask.len.div_ceil(8));
        let mut inputs = vec![&mask.places];
        inputs.extend(more.iter().map(|t| &t.0.buf));
        let params = [&[mask.len as u32, mask.total as u32], params].concat();
        let buf = mask.device.0.custom(kernel, &inputs, &params, words)?;
        let y = Tensor::typed_leaf(&mask.device, buf, vec![words], dtype, false);
        Some(if words > mask.total { y.narrow(0, 0, mask.total) } else { y })
    }

    pub(super) fn direct_mask_select(&self, mask: &Tensor) -> Option<Tensor> {
        if !self.is_word() || self.is_empty() {
            return None;
        }
        self.same_device(mask);
        let y = match self.device().0.host(&self.0.buf) {
            Some(words) => {
                let bits = mask.to_dtype(DType::Bool);
                let bits = bytemuck::cast_slice(self.device().0.host(&bits.0.buf)?);
                let kept = chosen(&words[..self.len()], &bits[..self.len()]);
                let count = kept.len();
                let kept = cpu::beside(&*self.device().0, &self.0.buf, kept);
                Tensor::typed_leaf(self.device(), kept, vec![count], self.dtype(), false)
            }
            None => {
                let [.., pick, _] = kernels::compaction();
                Tensor::compacted(pick, &mask.counted()?, &[&self.detach()], &[], self.dtype())?
            }
        };
        let (buf, shape, mask) = (y.0.buf.clone(), y.0.shape.clone(), mask.detach());
        Some(Tensor::rule::<TWICE>(buf, shape, self.dtype(), &[self], move |x, _, g| {
            vec![Some(Tensor::zeros(x[0].shape(), g.device()).to_dtype(g.dtype()).mask_scatter(&mask, g))]
        }))
    }

    /// [`Tensor::mask_scatter`] on a device that counts, or whose memory the host reads.
    pub(super) fn direct_mask_scatter(&self, mask: &Tensor, src: &Tensor) -> Option<Tensor> {
        if !self.is_word() || src.dtype() != self.dtype() || src.is_empty() {
            return None;
        }
        self.same_device(mask);
        self.same_device(src);
        let device = &self.device().0;
        let buf = match (device.host(&self.0.buf), device.host(&src.0.buf)) {
            (Some(words), Some(values)) => {
                let bits = mask.to_dtype(DType::Bool);
                let bits = bytemuck::cast_slice(device.host(&bits.0.buf)?);
                let out = replaced(&words[..self.len()], &bits[..self.len()], &values[..src.len()]);
                cpu::beside(&**device, &self.0.buf, out)
            }
            _ => {
                let counted = mask.counted()?;
                check_values(src.len(), counted.total);
                let [.., spread] = kernels::compaction();
                let inputs = [&counted.places, &self.0.buf, &src.0.buf];
                device.custom(spread, &inputs, &[src.len() as u32], self.len())?
            }
        };
        let mask = mask.detach();
        Some(Tensor::rule::<TWICE>(buf, self.shape().to_vec(), self.dtype(), &[self, src], move |x, _, g| {
            let kept = x[0].0.requires_grad.then(|| g.masked_fill(&mask, 0.0));
            let written = x[1].0.requires_grad.then(|| g.mask_select(&mask).reshape(x[1].shape()));
            vec![kept, written]
        }))
    }

    // ---- sliding windows ----

    /// Sizes for the kernels of windows over one or two axes: image, window, count, stride,
    /// dilation and the zeros before.
    fn window_params(size: &[usize], kernel: &[usize], stride: &[usize], padding: &[(usize, usize)], dilation: &[usize]) -> Option<[u32; 12]> {
        let r = size.len();
        if !(1..=2).contains(&r) {
            return None;
        }
        let mut p = [0u32; 12];
        for d in 0..2 {
            let given = (d + r).checked_sub(2);
            let at = |v: &[usize], one: usize| given.map_or(one, |g| v[g]);
            let (n, k, s, dil) = (at(size, 1), at(kernel, 1), at(stride, 1), at(dilation, 1));
            let (before, after) = given.map_or((0, 0), |g| padding[g]);
            let count = (n + before + after).checked_sub(dil * (k - 1) + 1)? / s + 1;
            for (slot, v) in [n, k, count, s, dil, before].into_iter().enumerate() {
                p[2 * slot + d] = u32::try_from(v).ok().filter(|&v| v < 1 << 28)?;
            }
        }
        (p[..10].iter().all(|&v| v > 0)).then_some(p)
    }

    /// [`Tensor::unfold`] of images in one pass.
    pub(super) fn direct_unfold(&self, kernel: &[usize], stride: &[usize], padding: &[(usize, usize)], dilation: &[usize]) -> Option<Tensor> {
        let p = Tensor::window_params(&self.shape()[2..], kernel, stride, padding, dilation)?;
        let (n, c) = (self.shape()[0], self.shape()[1]);
        let count = |k: usize| (p[k] * p[k + 1]) as usize;
        let shape = vec![n, c * count(2), count(4)];
        if !self.is_word() || self.is_empty() || u32::try_from(numel(&shape)).is_err() {
            return None;
        }
        let buf = self.device().0.custom(kernels::unfold(), &[&self.0.buf], &p, numel(&shape))?;
        let (kernel, stride, dilation) = (kernel.to_vec(), stride.to_vec(), dilation.to_vec());
        let padding = padding.to_vec();
        Some(Tensor::typed_op(buf, shape, self.dtype(), &[self], move |x, _, g| {
            vec![Some(g.fold(&x[0].shape()[2..], &kernel, &stride, &padding, &dilation))]
        }))
    }

    /// [`Tensor::fold`] into images in one pass. The columns have been checked.
    pub(super) fn direct_fold(&self, size: &[usize], kernel: &[usize], stride: &[usize], padding: &[(usize, usize)], dilation: &[usize]) -> Option<Tensor> {
        let p = Tensor::window_params(size, kernel, stride, padding, dilation)?;
        let (n, c) = (self.shape()[0], self.shape()[1] / (p[2] * p[3]) as usize);
        let shape = [&[n, c], size].concat();
        if self.dtype() != DType::F32 || self.is_empty() || u32::try_from(self.len().max(numel(&shape))).is_err() {
            return None;
        }
        let buf = self.device().0.custom(kernels::fold(), &[&self.0.buf], &p, numel(&shape))?;
        let (kernel, stride, dilation) = (kernel.to_vec(), stride.to_vec(), dilation.to_vec());
        let padding = padding.to_vec();
        Some(Tensor::typed_op(buf, shape, DType::F32, &[self], move |_, _, g| {
            vec![Some(g.unfold(&kernel, &stride, &padding, &dilation))]
        }))
    }
}

pub(super) fn check_values(given: usize, holds: usize) {
    assert_eq!(given, holds, "mask_scatter needs one value for each element of the mask that holds");
}

/// Which element of an axis of `n` the kernel of [`Tensor::direct_pad`] takes at `j`.
fn edge(j: usize, before: usize, n: usize, mode: u32) -> u32 {
    let (k, n) = (j as i64 - before as i64, n as i64);
    let k = match mode {
        0 if k < 0 => -k,
        0 if k >= n => 2 * (n - 1) - k,
        0 | 1 => k.clamp(0, n - 1),
        _ => k.rem_euclid(n),
    };
    k as u32
}

/// Bytes of a mask that a task takes.
pub(super) const PART: usize = 1 << 16;

/// How many bytes of each part are not 0.
pub(super) fn held(mask: &[u8]) -> Vec<usize> {
    use crate::rayon::prelude::*;
    mask.par_chunks(PART)
        .map(|c| c.iter().map(|&b| usize::from(b != 0)).sum())
        .collect()
}

/// `words`, with those whose byte is not 0 replaced by `values`, in order.
fn replaced(words: &[u32], mask: &[u8], values: &[u32]) -> Vec<f32> {
    use crate::rayon::prelude::*;
    let counts = held(mask);
    check_values(values.len(), counts.iter().sum());
    let mut rest = values;
    let mut parts = Vec::with_capacity(counts.len());
    for &n in &counts {
        let (head, tail) = rest.split_at(n);
        parts.push(head);
        rest = tail;
    }
    let mut out = cpu::scratch(words.len());
    let inputs = words.par_chunks(PART).zip(mask.par_chunks(PART)).zip(parts);
    bytemuck::cast_slice_mut::<_, u32>(&mut out).par_chunks_mut(PART).zip(inputs).for_each(|(out, ((words, mask), values))| {
        let mut next = 0;
        for ((o, &w), &b) in out.iter_mut().zip(words).zip(mask) {
            // The next value is read always and used only if the byte holds: no branch to guess.
            let v = values.get(next).copied().unwrap_or(w);
            *o = if b != 0 { v } else { w };
            next += usize::from(b != 0);
        }
    });
    out
}

/// The words whose byte is not 0, in order.
fn chosen(words: &[u32], mask: &[u8]) -> Vec<f32> {
    use crate::rayon::prelude::*;
    let counts = held(mask);
    let mut out = cpu::scratch_near(counts.iter().sum());
    let mut rest = bytemuck::cast_slice_mut::<_, u32>(&mut out);
    let mut parts = Vec::with_capacity(counts.len());
    for &n in &counts {
        let (head, tail) = rest.split_at_mut(n);
        parts.push(head);
        rest = tail;
    }
    let sources = words.par_chunks(PART).zip(mask.par_chunks(PART));
    parts.into_par_iter().zip(sources).for_each(|(dst, (words, mask))| {
        // Written always and kept only where the mask holds: no branch to guess.
        let mut at = 0;
        for (&w, &b) in words.iter().zip(mask) {
            if at == dst.len() {
                break;
            }
            dst[at] = w;
            at += usize::from(b != 0);
        }
    });
    out
}
