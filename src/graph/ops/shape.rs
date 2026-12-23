//! Operators that make constants or change shapes without computing.

use super::*;

pub fn run(c: &Call) -> Out {
    let x = || c.t(0);
    match c.op.as_str() {
        "Constant" => Err(c.fail("strings and sparse tensors are not supported")),
        "ConstantOfShape" => {
            let shape = usizes(&c.arg(0)?.ints());
            let len = shape.iter().product();
            let (dtype, data) = match c.attrs.get("value") {
                Some(Attr::Tensor(v)) => match &v.data {
                    Data::F32(v0) => (v.dtype, Data::F32(vec![v0[0]; len])),
                    Data::I64(v0) => (v.dtype, Data::I64(vec![v0[0]; len])),
                },
                _ => (DType::F32, Data::F32(vec![0.0; len])),
            };
            Ok(Some(vec![upload(&Const { dtype, shape, data }, c.dev)]))
        }
        "Shape" => {
            let shape = x()?.shape();
            let r = shape.len() as i64;
            let at = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
            let (s, e) = (at(c.int("start", 0)), at(c.int("end", r)));
            let dims: Vec<i64> = shape[s..e.max(s)].iter().map(|&d| d as i64).collect();
            let len = dims.len();
            integers(dims, &[len], c.dev)
        }
        "Size" => integers(vec![x()?.len() as i64], &[], c.dev),
        "Reshape" => {
            let spec = c
                .list("shape", 1)
                .ok_or_else(|| c.fail("missing the shape"))?;
            let shape = reshape_target(x()?.shape(), &spec, c.int("allowzero", 0) == 1);
            reshaped(c, &shape)
        }
        "Flatten" => {
            let shape = x()?.shape();
            let a = axis(c.int("axis", 1), shape.len());
            let (rows, cols) = shape.split_at(a);
            reshaped(c, &[rows.iter().product(), cols.iter().product()])
        }
        "Squeeze" => {
            let shape = x()?.shape();
            let r = shape.len();
            let drop: Vec<usize> = match c.list("axes", 1) {
                Some(a) => a.iter().map(|&a| axis(a, r)).collect(),
                None => (0..r).filter(|&d| shape[d] == 1).collect(),
            };
            let kept = (0..r).filter(|d| !drop.contains(d)).map(|d| shape[d]);
            reshaped(c, &kept.collect::<Vec<_>>())
        }
        "Unsqueeze" => {
            let axes = c
                .list("axes", 1)
                .ok_or_else(|| c.fail("missing the axes"))?;
            let mut shape = x()?.shape().to_vec();
            let rank = shape.len() + axes.len();
            let mut axes: Vec<usize> = axes.iter().map(|&a| axis(a, rank)).collect();
            axes.sort();
            for a in axes {
                shape.insert(a, 1);
            }
            reshaped(c, &shape)
        }
        "Transpose" => {
            let r = x()?.rank();
            let perm = c
                .ints("perm")
                .map_or((0..r).rev().collect(), |p| usizes(&p));
            one(x()?.permute(&perm))
        }
        "Expand" => {
            let to = usizes(&c.arg(1)?.ints());
            let shape = host::broadcast_shape(x()?.shape(), &to);
            let from = [vec![1; shape.len() - x()?.rank()], x()?.shape().to_vec()].concat();
            one(x()?.reshape(&from).expand(&shape))
        }
        "Tile" => one(x()?.repeat(&usizes(&c.arg(1)?.ints()))),
        "Concat" => {
            let a = axis(c.int("axis", 0), x()?.rank());
            let all = c.ins.iter().flatten().map(|v| &v.t);
            let parts: Vec<&Tensor> = all.filter(|t| t.shape()[a] > 0).collect();
            if parts.is_empty() {
                return one(x()?.clone());
            }
            one(Tensor::cat(&parts, a as isize))
        }
        "Split" => {
            let t = x()?;
            let a = axis(c.int("axis", 0), t.rank());
            let len = t.shape()[a];
            let sizes = match c.list("split", 1) {
                Some(s) => usizes(&s),
                None => {
                    let parts = c.int("num_outputs", c.outputs.len() as i64) as usize;
                    let each = len.div_ceil(parts);
                    let left = |i: usize| len.saturating_sub(i * each);
                    (0..parts).map(|i| each.min(left(i))).collect()
                }
            };
            many(cut(t, a, &sizes))
        }
        "Slice" => slice(c),
        "Pad" => pad(c),
        "Trilu" => {
            let k = c.opt(1).map_or(Ok(0), Val::int)?;
            one(if c.int("upper", 1) == 1 {
                x()?.triu(k)
            } else {
                x()?.tril(k)
            })
        }
        "EyeLike" => {
            let &[rows, cols] = x()?.shape() else {
                return Err(c.fail("a matrix is expected"));
            };
            let k = c.int("k", 0);
            let on = |i: usize| (i % cols) as i64 - (i / cols) as i64 == k;
            let v = (0..rows * cols).map(|i| on(i) as u8 as f32).collect();
            let dtype = c.dtype("dtype", x()?.dtype())?;
            one(Tensor::from_vec(v, &[rows, cols], c.dev).to_dtype(working(dtype)))
        }
        "DepthToSpace" => {
            let t = x()?;
            let &[b, ch, h, w] = t.shape() else {
                return Err(c.fail("4 axes are expected"));
            };
            let s = c.int("blocksize", 1) as usize;
            let ch = ch / (s * s);
            let y = if c.str("mode", "DCR") == "DCR" {
                t.reshape(&[b, s, s, ch, h, w]).permute(&[0, 3, 4, 1, 5, 2])
            } else {
                t.reshape(&[b, ch, s, s, h, w]).permute(&[0, 1, 4, 2, 5, 3])
            };
            one(y.reshape(&[b, ch, h * s, w * s]))
        }
        "SpaceToDepth" => {
            let t = x()?;
            let &[b, ch, h, w] = t.shape() else {
                return Err(c.fail("4 axes are expected"));
            };
            let s = c.int("blocksize", 1) as usize;
            let order = if c.str("mode", "DCR") == "DCR" {
                [0, 3, 5, 1, 2, 4]
            } else {
                [0, 1, 3, 5, 2, 4]
            };
            let y = t.reshape(&[b, ch, h / s, s, w / s, s]).permute(&order);
            one(y.reshape(&[b, ch * s * s, h / s, w / s]))
        }
        "CenterCropPad" => {
            let mut y = x()?.clone();
            let r = y.rank();
            let shape = usizes(&c.arg(1)?.ints());
            let axes = c.ints("axes").unwrap_or((0..r as i64).collect());
            for (&a, &want) in axes.iter().zip(&shape) {
                let a = axis(a, r);
                let have = y.shape()[a];
                if want < have {
                    y = y.narrow(a as isize, (have - want) / 2, want);
                } else if want > have {
                    let mut p = vec![(0, 0); r];
                    let before = (want - have) / 2;
                    p[a] = (before, want - have - before);
                    y = y.pad(&p);
                }
            }
            one(y)
        }
        _ => Ok(None),
    }
}

/// `t` cut along axis `a` in pieces of `sizes`.
pub fn cut(t: &Tensor, a: usize, sizes: &[usize]) -> Vec<Tensor> {
    let mut start = 0;
    let piece = |&s: &usize| {
        start += s;
        t.narrow(a as isize, start - s, s)
    };
    sizes.iter().map(piece).collect()
}

/// The ONNX shape argument of `Reshape`: 0 copies a size, -1 takes the rest.
fn reshape_target(from: &[usize], spec: &[i64], allowzero: bool) -> Vec<usize> {
    let mut shape: Vec<i64> = spec
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if s == 0 && !allowzero {
                from.get(i).map_or(0, |&d| d as i64)
            } else {
                s
            }
        })
        .collect();
    if let Some(i) = shape.iter().position(|&s| s == -1) {
        let known: i64 = shape.iter().filter(|&&s| s != -1).product();
        shape[i] = from.iter().product::<usize>() as i64 / known.max(1);
    }
    usizes(&shape)
}

/// The first input in another shape, still known on the host if it was.
fn reshaped(c: &Call, shape: &[usize]) -> Out {
    let v = c.arg(0)?;
    Ok(Some(vec![Val {
        t: v.t.reshape(shape),
        ints: v.ints.clone(),
    }]))
}

fn slice(c: &Call) -> Out {
    let t = c.t(0)?;
    let r = t.rank();
    let (starts, ends) = match c.ints("starts") {
        Some(s) => (s, c.ints("ends").unwrap_or_default()),
        None => (c.arg(1)?.ints(), c.arg(2)?.ints()),
    };
    let axes = c
        .list("axes", 3)
        .unwrap_or((0..starts.len() as i64).collect());
    let steps = c.opt(4).map(Val::ints).unwrap_or(vec![1; starts.len()]);
    let mut y = t.clone();
    for i in 0..starts.len() {
        let a = axis(axes[i], r);
        let dim = t.shape()[a] as i64;
        let at = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
        let (step, s, e) = (steps[i], at(starts[i]), at(ends[i]));
        if step == 1 {
            let (s, e) = (s.clamp(0, dim), e.clamp(0, dim));
            y = y.narrow(a as isize, s as usize, (e - s).max(0) as usize);
            continue;
        }
        let mut idx: Vec<u32> = Vec::new();
        let (mut k, e) = if step > 0 {
            (s.clamp(0, dim), e.clamp(0, dim))
        } else {
            (s.clamp(-1, dim - 1), e.clamp(-1, dim - 1))
        };
        while (step > 0 && k < e) || (step < 0 && k > e) {
            idx.push(k as u32);
            k = k.saturating_add(step);
        }
        y = y.index_select(a as isize, &idx);
    }
    one(y)
}

fn pad(c: &Call) -> Out {
    let t = c.t(0)?;
    let r = t.rank();
    let mode = c.str("mode", "constant");
    let pads = c
        .list("pads", 1)
        .or_else(|| c.ints("paddings"))
        .ok_or_else(|| c.fail("missing the pads"))?;
    let axes: Vec<usize> = match c.opt(3) {
        Some(v) => v.ints().iter().map(|&a| axis(a, r)).collect(),
        None => (0..r).collect(),
    };
    let mut y = t.clone();
    let mut grow = vec![(0, 0); r];
    for (i, &a) in axes.iter().enumerate() {
        let (before, after) = (pads[i], pads[i + axes.len()]);
        // Negative pads crop first, possibly more than the axis holds.
        let dim = t.shape()[a] as i64;
        let size = (dim + before + after).max(0);
        let (lo, hi) = ((-before).clamp(0, dim), (dim + after).clamp(0, dim));
        let kept = (hi - lo).max(0);
        if kept != dim {
            y = y.narrow(a as isize, lo as usize, kept as usize);
        }
        let first = before.clamp(0, size);
        grow[a] = (first as usize, (size - first - kept).max(0) as usize);
    }
    if mode == "constant" {
        let value = match c.opt(2) {
            Some(v) if !v.t.is_empty() => v.float()?,
            _ => c.float("value", 0.0),
        };
        return one(y.pad_value(&grow, value));
    }
    for (a, &(before, after)) in grow.iter().enumerate() {
        if (before, after) == (0, 0) {
            continue;
        }
        let dim = y.shape()[a] as i64;
        let from = |i: i64| match mode.as_str() {
            "reflect" => {
                let period = 2 * (dim - 1).max(1);
                let m = i.rem_euclid(period);
                if m < dim { m } else { period - m }
            }
            "edge" => i.clamp(0, dim - 1),
            _ => i.rem_euclid(dim),
        };
        let idx: Vec<u32> = (-(before as i64)..dim + after as i64)
            .map(|i| from(i) as u32)
            .collect();
        y = y.index_select(a as isize, &idx);
    }
    one(y)
}
