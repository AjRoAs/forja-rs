//! Selecting, writing, sorting and counting by index. Indices are read on the host.

use super::*;
use crate::ScatterReduce;

pub fn run(c: &Call) -> Out {
    let x = || c.t(0);
    match c.op.as_str() {
        "Gather" => {
            let (t, at) = (x()?, c.arg(1)?);
            let a = axis(c.int("axis", 0), t.rank());
            let idx: Vec<u32> = from_start(&at.ints(), t.shape()[a]);
            let shape = [&t.shape()[..a], at.t.shape(), &t.shape()[a + 1..]].concat();
            one(t.index_select(a as isize, &idx).reshape(&shape))
        }
        "GatherElements" => {
            let a = axis(c.int("axis", 0), x()?.rank());
            one(x()?.take_along_axis(a as isize, c.t(1)?))
        }
        "GatherND" => {
            let (t, at) = (x()?, c.arg(1)?);
            let batch = c.int("batch_dims", 0) as usize;
            let (tuples, q) = tuples(c, at)?;
            let pos = positions(t.shape(), &at.ints(), tuples, q, batch);
            let mut shape = at.t.shape()[..at.t.rank() - 1].to_vec();
            shape.extend(&t.shape()[batch + q..]);
            one(t.take(&pos).reshape(&shape))
        }
        "ScatterElements" | "Scatter" => {
            let t = x()?;
            let a = axis(c.int("axis", 0), t.rank()) as isize;
            let (idx, src) = (c.t(1)?, c.t(2)?);
            one(match reduction(c)? {
                None => t.scatter_along_axis(a, idx, src, false),
                Some(op) => t.scatter_reduce(a, idx, src, op, true),
            })
        }
        "ScatterND" => {
            let (t, at, src) = (x()?, c.arg(1)?, c.t(2)?);
            let (tuples, q) = tuples(c, at)?;
            let pos = positions(t.shape(), &at.ints(), tuples, q, 0);
            one(match reduction(c)? {
                None => t.put(&pos, src, false),
                Some(op) => t.put_reduce(&pos, src, op, true),
            })
        }
        "TensorScatter" => {
            // A KV cache: `update` written along `axis` from `write_indices[batch]` on.
            let t = x()?;
            let a = axis(c.int("axis", -2), t.rank());
            let starts = c.opt(2).map_or(vec![0; t.shape()[0]], Val::ints);
            let circular = c.str("mode", "linear") == "circular";
            one(t.tensor_scatter(a as isize, c.t(1)?, &starts, circular))
        }
        "Compress" => {
            let t = x()?;
            let keep = c.arg(1)?.ints().into_iter().enumerate();
            let idx: Vec<u32> = keep
                .filter(|&(_, k)| k != 0)
                .map(|(i, _)| i as u32)
                .collect();
            one(match c.attrs.get("axis") {
                Some(Attr::Int(a)) => t.index_select(axis(*a, t.rank()) as isize, &idx),
                _ => t.take(&idx),
            })
        }
        "NonZero" => {
            let t = x()?;
            let v = t.to_dtype(DType::Bool).to_vec_i32();
            let st = strides(t.shape());
            let hits: Vec<usize> = (0..v.len()).filter(|&i| v[i] != 0).collect();
            let at = |d: usize| hits.iter().map(move |&i| (i, d));
            let out = (0..t.rank())
                .flat_map(at)
                .map(|(i, d)| (i / st[d] % t.shape()[d]) as i64)
                .collect();
            integers(out, &[t.rank(), hits.len()], c.dev)
        }
        "OneHot" => {
            let idx = c.arg(0)?;
            let (depth, values) = (c.arg(1)?.float()? as usize, c.t(2)?);
            let at = idx.ints().into_iter().map(|i| {
                let i = if i < 0 { i + depth as i64 } else { i };
                i.clamp(-1, depth as i64) as i32
            });
            let mut shape = idx.t.shape().to_vec();
            let at = Tensor::from_i32(at.collect(), &[&shape[..], &[1]].concat(), c.dev);
            // Compared rather than selected: an index out of range is off everywhere.
            let iota = Tensor::from_i32((0..depth as i32).collect(), &[depth], c.dev);
            let (off, on) = (values.narrow(0, 0, 1), values.narrow(0, 1, 1));
            let y = Tensor::where_(&at.eq(&iota), &on, &off);
            shape.push(depth);
            let a = axis(c.int("axis", -1), shape.len());
            let mut perm: Vec<usize> = (0..shape.len() - 1).collect();
            perm.insert(a, shape.len() - 1);
            one(y.permute(&perm).to_dtype(values.dtype()))
        }
        "Unique" => {
            let t = x()?;
            let a = match c.attrs.get("axis") {
                Some(Attr::Int(a)) => Some(axis(*a, t.rank()) as isize),
                _ => None,
            };
            let u = t.unique(c.int("sorted", 1) == 1, a);
            many([u.values, u.indices, u.inverse, u.counts])
        }
        "TopK" => {
            let t = x()?;
            let k = match c.opt(1) {
                Some(k) => k.int()?,
                None => c.int("k", 1),
            };
            let a = axis(c.int("axis", -1), t.rank()) as isize;
            let (v, i) = t.topk(k as usize, a, c.int("largest", 1) == 1);
            many([v, i])
        }
        "ReverseSequence" => {
            let t = x()?;
            let lens = c.arg(1)?.ints();
            let time = c.int("time_axis", 0) as usize;
            let batch = c.int("batch_axis", 1) as usize;
            let (st, s) = (strides(t.shape()), t.shape());
            let from = |i: usize| {
                let (k, len) = (i / st[time] % s[time], lens[i / st[batch] % s[batch]]);
                let to = if k < len as usize {
                    len as usize - 1 - k
                } else {
                    k
                };
                (i - k * st[time] + to * st[time]) as u32
            };
            let pos: Vec<u32> = (0..t.len()).map(from).collect();
            one(t.take(&pos).reshape(s))
        }
        "NonMaxSuppression" => non_max_suppression(c),
        _ => Ok(None),
    }
}

/// Indices along an axis of `size`, negative ones counted from the end.
pub fn from_start(idx: &[i64], size: usize) -> Vec<u32> {
    let at = |&i: &i64| {
        let k = if i < 0 { i + size as i64 } else { i };
        assert!(
            (0..size as i64).contains(&k),
            "index {i} out of an axis of {size}"
        );
        k as u32
    };
    idx.iter().map(at).collect()
}

/// How many index tuples the last axis of `at` holds, and their length.
fn tuples(c: &Call, at: &Val) -> Result<(usize, usize)> {
    let Some((&q, lead)) = at.t.shape().split_last() else {
        return Err(c.fail("the indices are a scalar"));
    };
    Ok((lead.iter().product(), q))
}

/// Flat positions of the slices that `n` tuples of `q` indices choose in a tensor of `shape`,
/// whose first `batch` axes go with the first ones of the tuples.
fn positions(shape: &[usize], idx: &[i64], n: usize, q: usize, batch: usize) -> Vec<u32> {
    let st = strides(shape);
    let slice: usize = shape[batch + q..].iter().product();
    let batches: usize = shape[..batch].iter().product();
    let per_batch = (n / batches.max(1)).max(1);
    let stride: usize = shape[batch..].iter().product();
    let mut pos = Vec::with_capacity(n * slice);
    for i in 0..n {
        let mut base = i / per_batch * stride;
        for (j, &k) in idx[i * q..(i + 1) * q].iter().enumerate() {
            base += from_start(&[k], shape[batch + j])[0] as usize * st[batch + j];
        }
        pos.extend((base..base + slice).map(|p| p as u32));
    }
    pos
}

/// The `reduction` of the scatter operators; `None` overwrites.
fn reduction(c: &Call) -> Result<Option<ScatterReduce>> {
    Ok(Some(match c.str("reduction", "none").as_str() {
        "none" => return Ok(None),
        "add" => ScatterReduce::Sum,
        "mul" => ScatterReduce::Prod,
        "mean" => ScatterReduce::Mean,
        "max" => ScatterReduce::Max,
        "min" => ScatterReduce::Min,
        other => return Err(c.fail(format!("unknown reduction {other}"))),
    }))
}

/// Boxes by decreasing score, without those that overlap a chosen one too much.
fn non_max_suppression(c: &Call) -> Out {
    let (boxes, scores) = (c.t(0)?, c.t(1)?);
    let optional = |i: usize| c.opt(i).filter(|v| !v.t.is_empty());
    let most = optional(2).map_or(Ok(0), Val::int)?.max(0) as usize;
    let overlap = optional(3).map_or(Ok(0.0), Val::float)?;
    let least = optional(4).map(Val::float).transpose()?;
    let &[batches, classes, count] = scores.shape() else {
        return Err(c.fail(format!("scores of shape {:?}", scores.shape())));
    };
    // Corners in order, whichever way the model gives them.
    let center = c.int("center_point_box", 0) == 1;
    let corners: Vec<[f32; 4]> = boxes
        .to_vec()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| {
            if center {
                [a - c / 2.0, b - d / 2.0, a + c / 2.0, b + d / 2.0]
            } else {
                [a.min(c), b.min(d), a.max(c), b.max(d)]
            }
        })
        .collect();
    let area = |b: &[f32; 4]| (b[2] - b[0]) * (b[3] - b[1]);
    let too_close = |a: &[f32; 4], b: &[f32; 4]| {
        let w = a[2].min(b[2]) - a[0].max(b[0]);
        let h = a[3].min(b[3]) - a[1].max(b[1]);
        if w <= 0.0 || h <= 0.0 {
            return false;
        }
        let both = w * h;
        both / (area(a) + area(b) - both) > overlap
    };
    let scores = scores.to_vec();
    let mut chosen = Vec::new();
    for b in 0..batches {
        let boxes = &corners[b * count..(b + 1) * count];
        for k in 0..classes {
            let s = &scores[(b * classes + k) * count..][..count];
            let mut order: Vec<usize> = (0..count)
                .filter(|&i| least.is_none_or(|l| s[i] > l))
                .collect();
            // Stable: the first box wins a tie.
            order.sort_by(|&i, &j| s[j].total_cmp(&s[i]));
            let mut kept: Vec<usize> = Vec::new();
            for i in order {
                if kept.len() == most {
                    break;
                }
                if !kept.iter().any(|&j| too_close(&boxes[i], &boxes[j])) {
                    kept.push(i);
                }
            }
            chosen.extend(kept.iter().flat_map(|&i| [b as i64, k as i64, i as i64]));
        }
    }
    let n = chosen.len() / 3;
    integers(chosen, &[n, 3], c.dev)
}
