//! ONNX operators that need the operations of phase 2: convolution and pooling of any rank,
//! normalizations, recurrent layers, attention, indices, sorting, resampling and transforms.
//! Tried before those of `ops.rs`; `None` sends an operator there.

use crate::ops::{Out, axis, get, ints_value_shaped, one, opt, reduce, reduce_axes, scalar, softmax_like};
use crate::{Node, V};
use forja::nn;
use forja::{
    ConvOptions, Coordinates, DType, GridMode, GridPadding, Interpolation, Nearest, PoolOptions, Resize, RoiAlign,
    ScatterReduce, Tensor,
};

macro_rules! bail {
    ($($t:tt)*) => { return Some(Err(format!($($t)*))) };
}

/// `?` for the `Option<Result>` these functions return.
macro_rules! t {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(e) => return Some(Err(e.to_string())),
        }
    };
}

fn ints_of(v: Option<&V>) -> Option<Vec<i64>> {
    v.map(V::ints)
}

/// Explicit padding per spatial axis from `pads` or `auto_pad`, for windows of `span` elements.
fn pads(n: &Node, size: &[usize], span: &[usize], stride: &[usize]) -> Vec<(usize, usize)> {
    let r = size.len();
    match n.string("auto_pad", "NOTSET").as_str() {
        "SAME_UPPER" | "SAME_LOWER" => (0..r)
            .map(|d| {
                let out = size[d].div_ceil(stride[d]);
                let total = ((out - 1) * stride[d] + span[d]).saturating_sub(size[d]);
                let small = total / 2;
                if n.string("auto_pad", "") == "SAME_UPPER" { (small, total - small) } else { (total - small, small) }
            })
            .collect(),
        "VALID" => vec![(0, 0); r],
        _ => {
            let p = n.ints("pads").unwrap_or(vec![0; 2 * r]);
            (0..r).map(|d| (p[d] as usize, p[d + r] as usize)).collect()
        }
    }
}

fn usizes(v: Vec<i64>) -> Vec<usize> {
    v.into_iter().map(|x| x as usize).collect()
}

fn bias_channels(y: Tensor, b: Option<&V>) -> Tensor {
    match b {
        Some(b) => {
            let mut shape = vec![1; y.rank()];
            shape[1] = b.t.len();
            &y + &b.t.reshape(&shape)
        }
        None => y,
    }
}

/// Spatial pooling options from the node.
fn pool_options(n: &Node, x: &Tensor) -> PoolOptions {
    let kernel = usizes(n.ints("kernel_shape").unwrap());
    let r = kernel.len();
    let stride = usizes(n.ints("strides").unwrap_or(vec![1; r]));
    let dilation = usizes(n.ints("dilations").unwrap_or(vec![1; r]));
    let span: Vec<usize> = (0..r).map(|d| dilation[d] * (kernel[d] - 1) + 1).collect();
    let padding = pads(n, &x.shape()[2..], &span, &stride);
    PoolOptions {
        kernel,
        stride,
        padding,
        dilation,
        ceil_mode: n.int("ceil_mode", 0) == 1,
        count_include_pad: n.int("count_include_pad", 0) == 1,
    }
}

/// The `reduction` of ScatterElements and ScatterND; `None` overwrites.
fn scatter_reduction(n: &Node) -> Result<Option<ScatterReduce>, String> {
    Ok(Some(match n.string("reduction", "none").as_str() {
        "none" => return Ok(None),
        "add" => ScatterReduce::Sum,
        "mul" => ScatterReduce::Prod,
        "mean" => ScatterReduce::Mean,
        "max" => ScatterReduce::Max,
        "min" => ScatterReduce::Min,
        other => return Err(format!("reduction {other}")),
    }))
}

fn full_like(v: f32, shape: &[usize], like: &Tensor) -> Tensor {
    Tensor::full(v, shape, like.device()).to_dtype(like.dtype())
}

pub fn run(n: &Node, ins: &[Option<V>]) -> Option<Out> {
    let x = || get(ins, 0);
    let y = || get(ins, 1);
    let dev = n.dev;
    Some(match n.op {
        "Sin" => one(t!(x()).sin()),
        "Cos" => one(t!(x()).cos()),
        "Tan" => one(&t!(x()).sin() / &t!(x()).cos()),
        "Sinh" => one(&(&t!(x()).exp() - &t!(x()).neg().exp()) * 0.5),
        "Cosh" => one(&(&t!(x()).exp() + &t!(x()).neg().exp()) * 0.5),
        "Asinh" => one((t!(x()) + &(t!(x()).square() + 1.0).sqrt()).ln()),
        "Acosh" => one((t!(x()) + &(t!(x()).square() - 1.0).sqrt()).ln()),
        "Atanh" => one(&((t!(x()) + 1.0).ln() - (&(t!(x()) * -1.0) + 1.0).ln()) * 0.5),
        "Erf" => one(t!(x()).erf()),
        "Floor" => one(t!(x()).floor()),
        "Ceil" => one(t!(x()).ceil()),
        "Round" => one(t!(x()).round()),
        "Sign" => one(t!(x()).sign()),
        "Gelu" if n.string("approximate", "none") == "none" => one(t!(x()).gelu_erf()),
        "Pow" => {
            let (a, b) = (t!(x()), t!(y()));
            let p = a.pow(b);
            one(if a.dtype().is_float() { p.to_dtype(a.dtype()) } else { p.to_dtype(DType::I32) })
        }
        "Mod" => {
            let (a, b) = (t!(x()), t!(y()));
            let int = !a.dtype().is_float();
            let (af, bf) = (a.to_dtype(DType::F32), b.to_dtype(DType::F32));
            let q = &af / &bf;
            let fmod = n.int("fmod", 0) == 1;
            let q = if fmod { q.trunc() } else { q.floor() };
            let mut r = &af - &(&bf * &q);
            if !fmod && !int {
                // A finite x over an infinite y: x if their signs agree, else y, as Python's %.
                let inf = Tensor::full(f32::INFINITY, &[], dev);
                let edge = &bf.abs().eq(&inf).to_dtype(DType::I32) * &af.abs().lt(&inf).to_dtype(DType::I32);
                let same = (&af * &bf).ge(&Tensor::zeros(&[], dev));
                r = Tensor::where_(&edge, &Tensor::where_(&same, &af, &bf), &r);
            }
            one(if int { r.round().to_dtype(DType::I32) } else { r.to_dtype(a.dtype()) })
        }
        "Clip" => {
            let mut v = t!(x()).clone();
            let lo = opt(ins, 1).map(|v| v.t.clone()).or(n.has("min").then(|| scalar(n.float("min", 0.0), &v)));
            let hi = opt(ins, 2).map(|v| v.t.clone()).or(n.has("max").then(|| scalar(n.float("max", 0.0), &v)));
            let dtype = v.dtype();
            if let Some(lo) = lo {
                v = v.maximum(&lo.to_dtype(dtype));
            }
            if let Some(hi) = hi {
                v = v.minimum(&hi.to_dtype(dtype));
            }
            one(v.to_dtype(dtype))
        }
        "Sum" | "Mean" | "Max" | "Min" => {
            let all: Vec<&Tensor> = ins.iter().flatten().map(|v| &v.t).collect();
            let mut acc = all[0].clone();
            for t in &all[1..] {
                acc = match n.op {
                    "Max" => acc.maximum(t),
                    "Min" => acc.minimum(t),
                    _ => &acc + *t,
                };
            }
            let dtype = all.iter().fold(all[0].dtype(), |d, t| if t.dtype().is_float() { t.dtype() } else { d });
            one(if n.op == "Mean" { &acc * (1.0 / all.len() as f32) } else { acc.to_dtype(dtype) })
        }
        "Shrink" => {
            let (lambd, bias) = (n.float("lambd", 0.5), n.float("bias", 0.0));
            let t = t!(x());
            let lo = t.lt(&scalar(-lambd, t));
            let hi = t.gt(&scalar(lambd, t));
            let zero = full_like(0.0, &[], t);
            let y = Tensor::where_(&lo, &(t + bias), &Tensor::where_(&hi, &(t - bias), &zero));
            one(y.to_dtype(t.dtype()))
        }
        "Hardmax" => {
            let t = t!(x());
            let (t2, a) = if n.opset >= 13 {
                (t.clone(), axis(n.int("axis", -1), t.rank()))
            } else {
                let a = axis(n.int("axis", 1), t.rank());
                let rows: usize = t.shape()[..a].iter().product();
                (t.reshape(&[rows, t.len() / rows.max(1)]), 1)
            };
            let best = t2.argmax_axis(a as isize);
            let k = t2.shape()[a];
            let mut shape = vec![1; t2.rank()];
            shape[a] = k;
            let iota = Tensor::from_i32((0..k as i32).collect(), &shape, dev);
            one(best.eq(&iota).to_dtype(t.dtype()).reshape(t.shape()))
        }
        "ReduceMax" | "ReduceMin" | "ReduceProd" => {
            let t = t!(x());
            let axes = reduce_axes(n, ins, t.rank());
            let empty = axes.as_ref().is_some_and(|a| a.iter().any(|&d| t.shape()[d] == 0));
            let r = if empty {
                let mut shape = t.shape().to_vec();
                for &d in axes.as_ref().unwrap() {
                    shape[d] = 1;
                }
                let boolean = t.dtype() == DType::Bool;
                let v = match n.op {
                    "ReduceMax" if boolean => 0.0,
                    "ReduceMin" if boolean => 1.0,
                    "ReduceMax" => f32::NEG_INFINITY,
                    "ReduceMin" => f32::INFINITY,
                    _ => 1.0,
                };
                let full = Tensor::full(v, &shape, dev);
                let full = if t.dtype().is_float() { full.to_dtype(t.dtype()) } else { full.to_dtype(DType::I32) };
                let mut ins2 = ins.to_vec();
                ins2[0] = Some(V::new(full));
                t!(reduce(n, &ins2, |t, _| t.clone()))
            } else {
                t!(reduce(n, ins, |t, a| match n.op {
                    "ReduceMax" => t.max_axis(a),
                    "ReduceMin" => t.min_axis(a),
                    _ => t.prod_axis(a),
                }))
            };
            one(r.to_dtype(if t.dtype() == DType::Bool { DType::Bool } else { r.dtype() }))
        }
        "ReduceLogSumExp" => {
            let t = t!(x());
            let axes = reduce_axes(n, ins, t.rank()).unwrap_or_default();
            if axes.iter().any(|&d| t.shape()[d] == 0) {
                // ln(0) of an empty sum.
                let mut ins2 = ins.to_vec();
                ins2[0] = Some(V::new(t.to_dtype(DType::F32)));
                let s = t!(reduce(n, &ins2, |t, a| t.sum_axis(a)));
                return Some(one(s.ln().to_dtype(t.dtype())));
            }
            one(t!(reduce(n, ins, |t, a| t.logsumexp_axis(a))).to_dtype(t.dtype()))
        }
        "ArgMax" | "ArgMin" => {
            let t = t!(x());
            let a = axis(n.int("axis", 0), t.rank());
            let last = n.int("select_last_index", 0) == 1;
            let f = |t: &Tensor| if n.op == "ArgMax" { t.argmax_axis(a as isize) } else { t.argmin_axis(a as isize) };
            let mut idx = if last {
                let k = t.shape()[a] as f32;
                &(&f(&t.flip(&[a as isize])) * -1.0) + (k - 1.0)
            } else {
                f(t)
            };
            if n.int("keepdims", 1) == 0 {
                let mut shape = idx.shape().to_vec();
                shape.remove(a);
                idx = idx.reshape(&shape);
            }
            one(idx)
        }
        "CumSum" => {
            let t = t!(x());
            let a = axis(t!(opt(ins, 1).ok_or("axis")).ints()[0], t.rank());
            let r = t.cumsum(a as isize, n.int("exclusive", 0) == 1, n.int("reverse", 0) == 1);
            one(r.to_dtype(t.dtype().max_lane()))
        }
        "Slice" => {
            let t = t!(x());
            let r = t.rank();
            let (starts, ends) = match n.ints("starts") {
                Some(s) => (s, n.ints("ends").unwrap()),
                None => (ins[1].as_ref().unwrap().ints(), ins[2].as_ref().unwrap().ints()),
            };
            let axes = n.ints("axes").or_else(|| ints_of(opt(ins, 3))).unwrap_or((0..starts.len() as i64).collect());
            let steps = ints_of(opt(ins, 4)).unwrap_or(vec![1; starts.len()]);
            let mut y = t.clone();
            for i in 0..starts.len() {
                let a = axis(axes[i], r);
                let dim = t.shape()[a] as i64;
                let step = steps[i];
                let (s, e) = (starts[i], ends[i]);
                let norm = |v: i64| if v < 0 { v + dim } else { v };
                let idx: Vec<u32> = if step > 0 {
                    let (s, e) = (norm(s).clamp(0, dim), norm(e).clamp(0, dim));
                    (s..e).step_by(step as usize).map(|v| v as u32).collect()
                } else {
                    let (s, e) = (norm(s).clamp(-1, dim - 1), norm(e).clamp(-1, dim - 1));
                    let mut v = Vec::new();
                    let mut k = s;
                    while k > e {
                        v.push(k as u32);
                        k += step;
                    }
                    v
                };
                y = y.index_select(a as isize, &idx);
            }
            one(y)
        }
        "Pad" => {
            let t = t!(x());
            let r = t.rank();
            let mode = n.string("mode", "constant");
            let p = n.ints("pads").unwrap_or_else(|| ins[1].as_ref().unwrap().ints());
            let axes: Vec<usize> = ints_of(opt(ins, 3)).map(|v| v.iter().map(|&a| axis(a, r)).collect()).unwrap_or((0..r).collect());
            let k = axes.len();
            let mut y = t.clone();
            let mut pairs = vec![(0i64, 0i64); r];
            for (i, &a) in axes.iter().enumerate() {
                pairs[a] = (p[i], p[i + k]);
            }
            // Negative pads crop first, possibly more than the axis holds.
            let mut grow = vec![(0, 0); r];
            for (a, &(b, e)) in pairs.iter().enumerate() {
                let dim = y.shape()[a] as i64;
                let new = (dim + b + e).max(0);
                let (lo, hi) = ((-b).max(0).min(dim), (dim + e).min(dim).max(0));
                let kept = (hi - lo).max(0);
                if kept != dim {
                    y = y.narrow(a as isize, lo as usize, kept as usize);
                }
                let before = b.max(0).min(new);
                grow[a] = (before as usize, (new - before - kept).max(0) as usize);
            }
            if mode == "constant" {
                let value = opt(ins, 2).map(|v| v.t.to_vec()[0]).unwrap_or(n.float("value", 0.0));
                return Some(one(y.pad_value(&grow, value).to_dtype(t.dtype())));
            }
            for (a, &(b, e)) in grow.iter().enumerate() {
                if b == 0 && e == 0 {
                    continue;
                }
                let dim = y.shape()[a] as i64;
                let idx: Vec<u32> = (-(b as i64)..dim + e as i64)
                    .map(|i| {
                        (match mode.as_str() {
                            "reflect" => {
                                let period = 2 * (dim - 1).max(1);
                                let m = i.rem_euclid(period);
                                if m < dim { m } else { period - m }
                            }
                            "edge" => i.clamp(0, dim - 1),
                            _ => i.rem_euclid(dim),
                        }) as u32
                    })
                    .collect();
                y = y.index_select(a as isize, &idx);
            }
            one(y)
        }
        "Tile" => {
            let t = t!(x());
            let reps = usizes(ins[1].as_ref().unwrap().ints());
            one(t.repeat(&reps))
        }
        "Trilu" => {
            let t = t!(x());
            let k = ints_of(opt(ins, 1)).map_or(0, |v| v[0]);
            one(if n.int("upper", 1) == 1 { t.triu(k) } else { t.tril(k) })
        }
        "GatherElements" => {
            let t = t!(x());
            let a = axis(n.int("axis", 0), t.rank());
            one(t.take_along_axis(a as isize, t!(y())))
        }
        "ScatterElements" | "Scatter" => {
            let t = t!(x());
            let a = axis(n.int("axis", 0), t.rank()) as isize;
            let (idx, src) = (t!(y()), t!(get(ins, 2)));
            let y = match t!(scatter_reduction(n)) {
                None => t.scatter_along_axis(a, idx, src, false),
                Some(op) => t.scatter_reduce(a, idx, src, op, true),
            };
            one(y.to_dtype(t.dtype()))
        }
        "GatherND" => {
            let t = t!(x());
            let iv = ins[1].as_ref().unwrap();
            let b = n.int("batch_dims", 0) as usize;
            let ishape = iv.t.shape().to_vec();
            let q = *ishape.last().unwrap();
            let idx = iv.ints();
            let st: Vec<usize> = (0..t.rank()).map(|d| t.shape()[d + 1..].iter().product()).collect();
            let slice: usize = t.shape()[b + q..].iter().product();
            let batch_len: usize = t.shape()[..b].iter().product();
            let per_batch = idx.len() / q / batch_len.max(1);
            let mut pos = Vec::new();
            for (row, tuple) in idx.chunks(q).enumerate() {
                let bi = row / per_batch.max(1);
                let mut base = 0usize;
                let mut rest = bi;
                for d in (0..b).rev() {
                    base += rest % t.shape()[d] * st[d];
                    rest /= t.shape()[d];
                }
                for (j, &k) in tuple.iter().enumerate() {
                    let dim = t.shape()[b + j] as i64;
                    base += (if k < 0 { k + dim } else { k }) as usize * st[b + j];
                }
                pos.extend((0..slice).map(|s| (base + s) as u32));
            }
            let mut shape = ishape[..ishape.len() - 1].to_vec();
            shape.extend(&t.shape()[b + q..]);
            one(t.take(&pos).reshape(&shape))
        }
        "ScatterND" => {
            let t = t!(x());
            let iv = ins[1].as_ref().unwrap();
            let upd = t!(get(ins, 2));
            let q = *iv.t.shape().last().unwrap();
            let st: Vec<usize> = (0..t.rank()).map(|d| t.shape()[d + 1..].iter().product()).collect();
            let slice: usize = t.shape()[q..].iter().product();
            let mut pos = Vec::new();
            for tuple in iv.ints().chunks(q) {
                let base: usize = tuple.iter().enumerate().map(|(j, &k)| {
                    let dim = t.shape()[j] as i64;
                    (if k < 0 { k + dim } else { k }) as usize * st[j]
                }).sum();
                pos.extend((0..slice).map(|s| (base + s) as u32));
            }
            let y = match t!(scatter_reduction(n)) {
                None => t.put(&pos, upd, false),
                Some(op) => t.put_reduce(&pos, upd, op, true),
            };
            one(y.to_dtype(t.dtype()))
        }
        "TensorScatter" => {
            // A KV cache: `update` written along `axis` from `write_indices[batch]` on.
            let (cache, upd) = (t!(x()), t!(y()));
            let r = cache.rank();
            let a = axis(n.int("axis", -2), r);
            let starts = ints_of(opt(ins, 2)).unwrap_or(vec![0; cache.shape()[0]]);
            let circular = n.string("mode", "linear") == "circular";
            let max = cache.shape()[a] as i64;
            let st: Vec<usize> = (0..r).map(|d| cache.shape()[d + 1..].iter().product()).collect();
            let ust: Vec<usize> = (0..r).map(|d| upd.shape()[d + 1..].iter().product()).collect();
            let pos: Vec<u32> = (0..upd.len())
                .map(|i| {
                    let coord = |d: usize| i / ust[d] % upd.shape()[d];
                    let mut k = starts[coord(0)] + coord(a) as i64;
                    if circular {
                        k = k.rem_euclid(max);
                    }
                    (0..r).map(|d| if d == a { k as usize } else { coord(d) } * st[d]).sum::<usize>() as u32
                })
                .collect();
            one(cache.put(&pos, upd, false).to_dtype(cache.dtype()))
        }
        "CumProd" => {
            let t = t!(x());
            let a = axis(t!(opt(ins, 1).ok_or("axis")).ints()[0], t.rank());
            let r = t.cumprod(a as isize, n.int("exclusive", 0) == 1, n.int("reverse", 0) == 1);
            one(r.to_dtype(t.dtype().max_lane()))
        }
        "LogCumSumExp" => {
            // Unlike CumSum and CumProd, the axis is an attribute.
            let t = t!(x());
            let a = axis(n.int("axis", 0), t.rank());
            one(t.logcumsumexp(a as isize, n.int("exclusive", 0) == 1, n.int("reverse", 0) == 1).to_dtype(t.dtype()))
        }
        "Unique" => {
            let t = t!(x());
            let a = n.has("axis").then(|| axis(n.int("axis", 0), t.rank()) as isize);
            let u = t.unique(n.int("sorted", 1) == 1, a);
            Ok(vec![V::new(u.values), V::new(u.indices), V::new(u.inverse), V::new(u.counts)])
        }
        "GridSample" => {
            let (t, g) = (t!(x()), t!(y()));
            let mode = match n.string("mode", "linear").as_str() {
                "nearest" => GridMode::Nearest,
                "cubic" | "bicubic" => GridMode::Cubic,
                _ => GridMode::Linear,
            };
            let pad = match n.string("padding_mode", "zeros").as_str() {
                "border" => GridPadding::Border,
                "reflection" => GridPadding::Reflection,
                _ => GridPadding::Zeros,
            };
            one(t.grid_sample(g, mode, pad, n.int("align_corners", 0) == 1))
        }
        "AffineGrid" => {
            let theta = t!(x());
            let size = usizes(ins[1].as_ref().unwrap().ints());
            one(Tensor::affine_grid(theta, &size, n.int("align_corners", 0) == 1))
        }
        "MaxUnpool" => {
            let (t, iv) = (t!(x()), ins[1].as_ref().unwrap());
            let r = t.rank() - 2;
            let kernel = usizes(n.ints("kernel_shape").unwrap());
            let stride = usizes(n.ints("strides").unwrap_or(vec![1; r]));
            let p = n.ints("pads").unwrap_or(vec![0; 2 * r]);
            let size: Vec<usize> = match ints_of(opt(ins, 2)) {
                Some(s) => usizes(s[2..].to_vec()),
                None => (0..r)
                    .map(|d| (t.shape()[2 + d] - 1) * stride[d] + kernel[d] - p[d] as usize - p[d + r] as usize)
                    .collect(),
            };
            // ONNX counts over the whole tensor, PyTorch within each plane.
            let plane: i64 = size.iter().product::<usize>() as i64;
            let idx: Vec<i32> = iv.ints().iter().map(|&i| (i % plane) as i32).collect();
            let idx = Tensor::from_i32(idx, iv.t.shape(), dev);
            one(t.max_unpool(&idx, &size))
        }
        "RoiAlign" => {
            let t = t!(x());
            let batch: Vec<usize> = usizes(ins[2].as_ref().unwrap().ints());
            let half = n.string("coordinate_transformation_mode", if n.opset >= 16 { "half_pixel" } else { "output_half_pixel" });
            let o = RoiAlign {
                output: (n.int("output_height", 1) as usize, n.int("output_width", 1) as usize),
                spatial_scale: n.float("spatial_scale", 1.0),
                sampling_ratio: n.int("sampling_ratio", 0) as usize,
                aligned: half == "half_pixel",
                max: n.string("mode", "avg") == "max",
            };
            one(t.roi_align(t!(y()), &batch, &o))
        }
        "DeformConv" => {
            let (t, w, off) = (t!(x()), t!(y()), t!(get(ins, 2)));
            let stride = usizes(n.ints("strides").unwrap_or(vec![1; 2]));
            let dilation = usizes(n.ints("dilations").unwrap_or(vec![1; 2]));
            let p = n.ints("pads").unwrap_or(vec![0; 4]);
            let o = ConvOptions {
                stride,
                padding: (0..2).map(|d| (p[d] as usize, p[d + 2] as usize)).collect(),
                dilation,
                groups: n.int("group", 1) as usize,
                output_padding: vec![],
            };
            let mask = opt(ins, 4).map(|v| &v.t);
            one(bias_channels(t.deform_conv(w, off, mask, &o), opt(ins, 3)))
        }
        "TopK" => {
            let t = t!(x());
            let k = ins[1].as_ref().unwrap().ints()[0] as usize;
            let a = axis(n.int("axis", -1), t.rank());
            let (v, i) = t.topk(k, a as isize, n.int("largest", 1) == 1);
            Ok(vec![V::new(v), V::new(i)])
        }
        "OneHot" => {
            let iv = ins[0].as_ref().unwrap();
            let depth = t!(y()).to_vec()[0] as i64;
            let values = t!(get(ins, 2));
            let idx: Vec<i32> = iv.ints().iter().map(|&i| if i < 0 { i + depth } else { i } as i32).collect();
            let idx = Tensor::from_i32(idx, iv.t.shape(), dev);
            let hot = idx.one_hot(depth as usize);
            let (off, on) = (values.narrow(0, 0, 1), values.narrow(0, 1, 1));
            let y = &(&hot.to_dtype(DType::F32) * &(&on.to_dtype(DType::F32) - &off.to_dtype(DType::F32))) + &off.to_dtype(DType::F32);
            let r = y.rank();
            let a = axis(n.int("axis", -1), r);
            let mut perm: Vec<usize> = (0..r - 1).collect();
            perm.insert(a, r - 1);
            one(y.permute(&perm).to_dtype(values.dtype().max_lane()))
        }
        "NonZero" => {
            let t = t!(x());
            let v = t.to_vec();
            let st: Vec<usize> = (0..t.rank()).map(|d| t.shape()[d + 1..].iter().product()).collect();
            let hits: Vec<usize> = (0..v.len()).filter(|&i| v[i] != 0.0).collect();
            let mut out = vec![0i64; t.rank() * hits.len()];
            for (j, &i) in hits.iter().enumerate() {
                for d in 0..t.rank() {
                    out[d * hits.len() + j] = (i / st[d] % t.shape()[d]) as i64;
                }
            }
            Ok(vec![ints_value_shaped(out, &[t.rank(), hits.len()], t)])
        }
        "Compress" => {
            let t = t!(x());
            let cond = ins[1].as_ref().unwrap().ints();
            let a = n.has("axis").then(|| axis(n.int("axis", 0), t.rank()));
            let pick: Vec<u32> = cond.iter().enumerate().filter(|(_, c)| **c != 0).map(|(i, _)| i as u32).collect();
            one(match a {
                Some(a) => t.index_select(a as isize, &pick),
                None => t.take(&pick),
            })
        }
        "EyeLike" => {
            let t = t!(x());
            let (r, c) = (t.shape()[0], t.shape()[1]);
            let k = n.int("k", 0);
            let v: Vec<f32> = (0..r * c).map(|i| ((i % c) as i64 - (i / c) as i64 == k) as u8 as f32).collect();
            let dtype = if n.has("dtype") { t!(crate::ops::onnx_type(n.int("dtype", 1))) } else { t.dtype() };
            one(Tensor::from_vec(v, &[r, c], dev).to_dtype(dtype))
        }
        "ReverseSequence" => {
            let t = t!(x());
            let lens = ins[1].as_ref().unwrap().ints();
            let (ta, ba) = (n.int("time_axis", 0) as usize, n.int("batch_axis", 1) as usize);
            let st: Vec<usize> = (0..t.rank()).map(|d| t.shape()[d + 1..].iter().product()).collect();
            let pos: Vec<u32> = (0..t.len())
                .map(|i| {
                    let (ti, bi) = (i / st[ta] % t.shape()[ta], i / st[ba] % t.shape()[ba]);
                    let l = lens[bi] as usize;
                    let src = if ti < l { l - 1 - ti } else { ti };
                    (i - ti * st[ta] + src * st[ta]) as u32
                })
                .collect();
            one(t.take(&pos).reshape(t.shape()))
        }
        "CenterCropPad" => {
            let t = t!(x());
            let shape = ins[1].as_ref().unwrap().ints();
            let r = t.rank();
            let axes: Vec<usize> = n.ints("axes").map(|v| v.iter().map(|&a| axis(a, r)).collect()).unwrap_or((0..r).collect());
            let mut y = t.clone();
            for (i, &a) in axes.iter().enumerate() {
                let (have, want) = (y.shape()[a], shape[i] as usize);
                if want < have {
                    y = y.narrow(a as isize, (have - want) / 2, want);
                } else if want > have {
                    let mut p = vec![(0, 0); r];
                    p[a] = ((want - have) / 2, want - have - (want - have) / 2);
                    y = y.pad(&p);
                }
            }
            one(y)
        }
        "DepthToSpace" | "SpaceToDepth" => return None,
        "Conv" => {
            let (t, w) = (t!(x()), t!(y()));
            let r = t.rank() - 2;
            let stride = usizes(n.ints("strides").unwrap_or(vec![1; r]));
            let dilation = usizes(n.ints("dilations").unwrap_or(vec![1; r]));
            let k = &w.shape()[2..];
            let span: Vec<usize> = (0..r).map(|d| dilation[d] * (k[d] - 1) + 1).collect();
            let o = ConvOptions {
                stride: stride.clone(),
                padding: pads(n, &t.shape()[2..], &span, &stride),
                dilation,
                groups: n.int("group", 1) as usize,
                output_padding: vec![],
            };
            one(bias_channels(t.conv(w, &o), opt(ins, 2)))
        }
        "ConvTranspose" => {
            let (t, w) = (t!(x()), t!(y()));
            let r = t.rank() - 2;
            let stride = usizes(n.ints("strides").unwrap_or(vec![1; r]));
            let dilation = usizes(n.ints("dilations").unwrap_or(vec![1; r]));
            let mut extra = usizes(n.ints("output_padding").unwrap_or(vec![0; r]));
            let k = &w.shape()[2..];
            let size = &t.shape()[2..];
            let full: Vec<i64> = (0..r).map(|d| ((size[d] - 1) * stride[d] + dilation[d] * (k[d] - 1) + 1 + extra[d]) as i64).collect();
            let auto = n.string("auto_pad", "NOTSET");
            let target: Option<Vec<i64>> = n.ints("output_shape").or_else(|| {
                auto.starts_with("SAME").then(|| (0..r).map(|d| (size[d] * stride[d]) as i64).collect())
            });
            let padding: Vec<(usize, usize)> = match target {
                Some(want) => {
                    let want = &want[want.len() - r..];
                    (0..r)
                        .map(|d| {
                            let total = full[d] - want[d];
                            if total < 0 {
                                extra[d] += (-total) as usize;
                                return (0, 0);
                            }
                            let total = total as usize;
                            if auto == "SAME_UPPER" { (total / 2, total - total / 2) } else { (total - total / 2, total / 2) }
                        })
                        .collect()
                }
                None => pads(n, size, &vec![1; r], &vec![1; r]),
            };
            // Output padding beyond the stride is plain zero padding at the end.
            let late: Vec<usize> = (0..r).map(|d| extra[d].saturating_sub(stride[d].max(dilation[d]) - 1)).collect();
            let early: Vec<usize> = (0..r).map(|d| extra[d] - late[d]).collect();
            let o = ConvOptions { stride, padding, dilation, groups: n.int("group", 1) as usize, output_padding: early };
            let mut y = t.conv_transpose(w, &o);
            if late.iter().any(|&l| l > 0) {
                let mut p = vec![(0, 0); 2];
                p.extend(late.iter().map(|&l| (0, l)));
                y = y.pad(&p);
            }
            one(bias_channels(y, opt(ins, 2)))
        }
        "MaxPool" => {
            let t = t!(x());
            if n.outputs > 1 {
                let (y, i) = t.max_pool_with_indices(&pool_options(n, t));
                let size = &t.shape()[2..];
                let plane: usize = size.iter().product();
                let per_plane = y.len() / (t.shape()[0] * t.shape()[1]).max(1);
                // ONNX counts over the whole tensor, PyTorch within each plane; `storage_order` 1
                // counts the plane column by column (the first spatial axis fastest).
                let column = n.int("storage_order", 0) == 1;
                let flip = |mut rest: usize| {
                    let mut q = 0;
                    for d in (0..size.len()).rev() {
                        q += rest % size[d] * size[..d].iter().product::<usize>();
                        rest /= size[d];
                    }
                    q
                };
                let i: Vec<i32> = i
                    .to_vec_i32()
                    .iter()
                    .enumerate()
                    .map(|(k, &p)| {
                        let p = if column { flip(p as usize) } else { p as usize };
                        ((k / per_plane.max(1)) * plane + p) as i32
                    })
                    .collect();
                let i = Tensor::from_i32(i, y.shape(), dev);
                return Some(Ok(vec![V::new(y), V::new(i)]));
            }
            one(t.max_pool(&pool_options(n, t)).to_dtype(t.dtype()))
        }
        "AveragePool" => {
            let t = t!(x());
            one(t.avg_pool(&pool_options(n, t)))
        }
        "LpPool" => {
            let t = t!(x());
            let p = n.int("p", 2) as f32;
            let mut o = pool_options(n, t);
            o.count_include_pad = true;
            let k: usize = o.kernel.iter().product();
            one((&t.abs().powf(p).avg_pool(&o) * k as f32).powf(1.0 / p))
        }
        "GlobalLpPool" => {
            let t = t!(x());
            let p = n.int("p", 2) as f32;
            let axes: Vec<isize> = (2..t.rank() as isize).collect();
            one(t.abs().powf(p).sum_axes(&axes).powf(1.0 / p))
        }
        "BatchNormalization" => {
            let t = t!(x());
            let (scale, b, mean, var) = (t!(get(ins, 1)), t!(get(ins, 2)), t!(get(ins, 3)), t!(get(ins, 4)));
            let eps = n.float("epsilon", 1e-5);
            let ch = |v: &Tensor| {
                let mut s = vec![1; t.rank()];
                s[1] = v.len();
                v.reshape(&s)
            };
            if n.int("training_mode", 0) == 1 {
                let axes: Vec<isize> = std::iter::once(0).chain(2..t.rank() as isize).collect();
                let m = n.float("momentum", 0.9);
                let bm = t.mean_axes(&axes);
                let bv = t.var_axes(&axes);
                let y = &(&t.normalize(&axes, eps) * &ch(scale)) + &ch(b);
                let rm = &(mean * m) + &(&bm.reshape(&[bm.len()]) * (1.0 - m));
                let rv = &(var * m) + &(&bv.reshape(&[bv.len()]) * (1.0 - m));
                return Some(Ok(vec![V::new(y), V::new(rm), V::new(rv)]));
            }
            one(&(&(&(t - &ch(mean)) / &(ch(var) + eps).sqrt()) * &ch(scale)) + &ch(b))
        }
        "InstanceNormalization" => {
            let t = t!(x());
            let axes: Vec<isize> = (2..t.rank() as isize).collect();
            let ch = |v: &Tensor| {
                let mut s = vec![1; t.rank()];
                s[1] = v.len();
                v.reshape(&s)
            };
            one(&(&t.normalize(&axes, n.float("epsilon", 1e-5)) * &ch(t!(y()))) + &ch(t!(get(ins, 2))))
        }
        "GroupNormalization" => {
            let t = t!(x());
            let g = n.int("num_groups", 1) as usize;
            let c = t.shape()[1];
            let yn = nn::group_norm(t, g, n.float("epsilon", 1e-5));
            let (scale, b) = (t!(y()), t!(get(ins, 2)));
            // Opset 18 has one scale per group, 21 one per channel.
            let per = |v: &Tensor| {
                let v = if v.len() == g && g != c { v.reshape(&[g, 1]).expand(&[g, c / g]).reshape(&[c]) } else { v.clone() };
                let mut s = vec![1; t.rank()];
                s[1] = c;
                v.reshape(&s)
            };
            one(&(&yn * &per(scale)) + &per(b))
        }
        "LayerNormalization" => {
            let t = t!(x());
            let a = axis(n.int("axis", -1), t.rank());
            let axes: Vec<isize> = (a as isize..t.rank() as isize).collect();
            let eps = n.float("epsilon", 1e-5);
            let tf = t.to_dtype(DType::F32);
            let mean = tf.mean_axes(&axes);
            let inv = (tf.var_axes(&axes) + eps).sqrt().recip();
            let mut yv = &(&tf - &mean) * &inv;
            yv = &yv * t!(y());
            if let Some(b) = opt(ins, 2) {
                yv = &yv + &b.t;
            }
            let mut out = vec![V::new(yv.to_dtype(t.dtype()))];
            if n.outputs > 1 {
                out.push(V::new(mean));
                out.push(V::new(inv));
            }
            Ok(out)
        }
        "RMSNormalization" => {
            let t = t!(x());
            let a = axis(n.int("axis", -1), t.rank());
            let axes: Vec<isize> = (a as isize..t.rank() as isize).collect();
            let scale = t!(y());
            one((&t.rms_normalize(&axes, n.float("epsilon", 1e-5)).to_dtype(scale.dtype()) * scale).to_dtype(scale.dtype()))
        }
        "MeanVarianceNormalization" => {
            let t = t!(x());
            let axes: Vec<isize> = n.ints("axes").unwrap_or(vec![0, 2, 3]).iter().map(|&a| a as isize).collect();
            let eps = n.float("epsilon", 1e-9);
            one((&(t - &t.mean_axes(&axes)) / &(t.var_axes(&axes).sqrt() + eps)).to_dtype(t.dtype()))
        }
        "Expm1" => one(t!(x()).expm1()),
        "Log1p" => one(t!(x()).log1p()),
        "LpNormalization" => {
            let t = t!(x());
            one(t.lp_normalize(n.int("axis", -1) as isize, n.int("p", 2) as u32))
        }
        "LRN" => {
            let t = t!(x());
            let size = n.int("size", 1) as usize;
            let (alpha, beta, bias) = (n.float("alpha", 1e-4), n.float("beta", 0.75), n.float("bias", 1.0));
            let c = t.shape()[1];
            let sq = t.square();
            let mut p = vec![(0, 0); t.rank()];
            p[1] = ((size - 1) / 2, size - 1 - (size - 1) / 2);
            let padded = sq.pad(&p);
            let mut sum = padded.narrow(1, 0, c);
            for k in 1..size {
                sum = &sum + &padded.narrow(1, k, c);
            }
            one(t / &(&(&sum * (alpha / size as f32)) + bias).powf(beta))
        }
        "GeGLU" | "SwiGLU" => {
            let (a, b) = (t!(x()), t!(y()));
            let gate = if n.op == "SwiGLU" {
                a * &(a * n.float("alpha", 1.0)).sigmoid()
            } else if n.string("approximate", "none") == "tanh" {
                a.gelu()
            } else {
                a.gelu_erf()
            };
            one((&gate * b).to_dtype(a.dtype()))
        }
        "CausalConvWithState" => {
            let (t, w) = (t!(x()), t!(y()));
            let (b, c) = (t.shape()[0], t.shape()[1]);
            let k = w.shape()[2];
            let d = n.int("dilation", 1) as usize;
            let history = (k - 1) * d;
            let past = opt(ins, 3).map(|v| v.t.clone()).unwrap_or(full_like(0.0, &[b, c, history], t));
            let padded = Tensor::cat(&[&past, t], 2);
            let total = padded.shape()[2];
            let state = padded.narrow(2, total - history, history);
            if t.shape()[2] == 0 {
                return Some(Ok(vec![V::new(t.clone()), V::new(state)]));
            }
            let o = ConvOptions::default().groups(c).dilation(&[d]);
            let mut out = bias_channels(padded.conv(w, &o), opt(ins, 2));
            if matches!(n.string("activation", "none").as_str(), "silu" | "swish") {
                out = out.silu();
            }
            Ok(vec![V::new(out), V::new(state)])
        }
        "Resize" | "Upsample" => {
            let t = t!(x());
            let r = t.rank();
            let upsample = n.op == "Upsample";
            // Inputs: X, roi, scales, sizes; Upsample: X, scales.
            let (roi, scales, sizes) = if upsample {
                (None, opt(ins, 1).map(|v| v.t.to_vec()).or(n.floats("scales")), None)
            } else {
                let f = |i: usize| opt(ins, i).map(|v| v.t.to_vec()).filter(|v| !v.is_empty());
                (f(1), f(2), opt(ins, 3).map(V::ints).filter(|v| !v.is_empty()))
            };
            let axes: Vec<usize> = n.ints("axes").map(|v| v.iter().map(|&a| axis(a, r)).collect()).unwrap_or((0..r).collect());
            let mode = n.string("mode", "nearest");
            let interp = match mode.as_str() {
                "nearest" => Interpolation::Nearest(match n.string("nearest_mode", "round_prefer_floor").as_str() {
                    "round_prefer_ceil" => Nearest::RoundPreferCeil,
                    "floor" => Nearest::Floor,
                    "ceil" => Nearest::Ceil,
                    _ => Nearest::RoundPreferFloor,
                }),
                "linear" | "bilinear" | "trilinear" => Interpolation::Linear,
                _ => Interpolation::Cubic(n.float("cubic_coeff_a", -0.75)),
            };
            // Upsample's nearest repeats each element: floor of the asymmetric position.
            let interp = if upsample && mode == "nearest" { Interpolation::Nearest(Nearest::Floor) } else { interp };
            let coord_name = n.string("coordinate_transformation_mode", if upsample { "asymmetric" } else { "half_pixel" });
            let mut sizes_out = vec![0usize; axes.len()];
            let mut scale_used = vec![1.0f32; axes.len()];
            if let Some(s) = &sizes {
                let policy = n.string("keep_aspect_ratio_policy", "stretch");
                let ratios: Vec<f64> = axes.iter().enumerate().map(|(i, &a)| s[i] as f64 / t.shape()[a] as f64).collect();
                let ratios = match policy.as_str() {
                    "not_larger" => vec![ratios.iter().cloned().fold(f64::INFINITY, f64::min); axes.len()],
                    "not_smaller" => vec![ratios.iter().cloned().fold(0.0, f64::max); axes.len()],
                    _ => ratios,
                };
                for (i, &a) in axes.iter().enumerate() {
                    sizes_out[i] = if policy == "stretch" { s[i] as usize } else { (ratios[i] * t.shape()[a] as f64 + 0.5) as usize };
                    scale_used[i] = ratios[i] as f32;
                }
            } else if let Some(s) = &scales {
                let s: Vec<f32> = if s.len() == axes.len() { s.clone() } else { axes.iter().map(|&a| s[a]).collect() };
                for (i, &a) in axes.iter().enumerate() {
                    sizes_out[i] = (t.shape()[a] as f32 * s[i]).floor() as usize;
                    scale_used[i] = s[i];
                }
            } else {
                bail!("no scales or sizes");
            }
            let mut y = t.clone();
            for i in (0..axes.len()).rev() {
                let a = axes[i];
                if sizes_out[i] == t.shape()[a] && scale_used[i] == 1.0 && coord_name != "tf_crop_and_resize" {
                    continue;
                }
                let coordinates = match coord_name.as_str() {
                    "align_corners" => Coordinates::AlignCorners,
                    "asymmetric" => Coordinates::Asymmetric,
                    "pytorch_half_pixel" => Coordinates::PytorchHalfPixel,
                    "half_pixel_symmetric" => Coordinates::HalfPixelSymmetric,
                    "tf_crop_and_resize" => {
                        let roi = roi.clone().unwrap_or_default();
                        let k = roi.len() / 2;
                        let j = if k == axes.len() { i } else { a };
                        Coordinates::TfCropAndResize(roi[j], roi[j + k])
                    }
                    _ => Coordinates::HalfPixel,
                };
                let mut rs = Resize::new(interp, coordinates);
                rs.antialias = n.int("antialias", 0) == 1;
                rs.exclude_outside = n.int("exclude_outside", 0) == 1;
                rs.extrapolation = n.float("extrapolation_value", 0.0);
                y = y.resize(a as isize, sizes_out[i], Some(scale_used[i]), &rs);
            }
            one(y)
        }
        "DFT" => {
            let t = t!(x());
            let length = opt(ins, 1).map(|v| v.ints()[0] as usize).filter(|&l| l > 0);
            let a = if n.opset >= 20 {
                opt(ins, 2).map(|v| v.ints()[0]).unwrap_or(-2)
            } else {
                n.int("axis", 1)
            };
            let a = axis(a, t.rank());
            one(t.dft(a as isize, length, n.int("inverse", 0) == 1, n.int("onesided", 0) == 1))
        }
        "STFT" => {
            let t = t!(x());
            let step = t!(y()).to_vec_i32()[0] as usize;
            let window = opt(ins, 2).map(|v| v.t.clone());
            let frame = opt(ins, 3).map(|v| v.ints()[0] as usize).or(window.as_ref().map(|w| w.len())).unwrap();
            let (b, len, parts) = (t.shape()[0], t.shape()[1], t.shape()[2]);
            let onesided = n.int("onesided", 1) == 1;
            if parts != 1 {
                bail!("complex STFT");
            }
            one(t.reshape(&[b, len]).stft(frame, step, window.as_ref(), onesided))
        }
        "HannWindow" | "HammingWindow" | "BlackmanWindow" => {
            let size = t!(x()).to_vec_i32()[0] as usize;
            let periodic = n.int("periodic", 1) == 1;
            let w = match n.op {
                "HannWindow" => Tensor::hann_window(size, periodic, dev),
                // Opset 17 has 25/46 and 21/46; 29 PyTorch's 0.54 and 0.46, configurable.
                "HammingWindow" if n.opset < 29 => {
                    Tensor::cosine_window(size, periodic, &[25.0 / 46.0, -21.0 / 46.0], dev)
                }
                "HammingWindow" => {
                    let (a, b) = (n.float("alpha", 0.54), n.float("beta", 0.46));
                    Tensor::cosine_window(size, periodic, &[a as f64, -b as f64], dev)
                }
                _ => Tensor::blackman_window(size, periodic, dev),
            };
            let dtype = t!(crate::ops::onnx_type(n.int("output_datatype", 1)));
            one(w.to_dtype(dtype))
        }
        "MelWeightMatrix" => {
            let v = |i: usize| ins[i].as_ref().unwrap();
            let (bins, dft, rate) = (v(0).ints()[0] as usize, v(1).ints()[0] as usize, v(2).ints()[0] as f64);
            let (lo, hi) = (v(3).t.to_vec()[0] as f64, v(4).t.to_vec()[0] as f64);
            let mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
            let hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
            let freqs = dft / 2 + 1;
            // As ONNX's reference: the step divides by `bins + 2`, and edges are floored bins.
            let step = (mel(hi) - mel(lo)) / (bins + 2) as f64;
            let edges: Vec<usize> = (0..bins + 2)
                .map(|i| ((dft as f64 + 1.0) * hz(mel(lo) + i as f64 * step) / rate).floor().max(0.0) as usize)
                .collect();
            let mut m = vec![0.0f32; freqs * bins];
            let mut set = |f: usize, b: usize, v: f64| {
                if f < freqs {
                    m[f * bins + b] = v as f32;
                }
            };
            for b in 0..bins {
                let (l, c, r) = (edges[b], edges[b + 1], edges[b + 2]);
                if c == l {
                    set(c, b, 1.0);
                } else {
                    (l..=c).for_each(|f| set(f, b, (f - l) as f64 / (c - l) as f64));
                }
                if r > c {
                    (c..r).for_each(|f| set(f, b, (r - f) as f64 / (r - c) as f64));
                }
            }
            let dtype = t!(crate::ops::onnx_type(n.int("output_datatype", 1)));
            one(Tensor::from_vec(m, &[freqs, bins], dev).to_dtype(dtype))
        }
        "LSTM" | "GRU" | "RNN" => t!(recurrent(n, ins).map(Ok)),
        "Attention" => t!(attention(n, ins).map(Ok)),
        "RotaryEmbedding" => {
            let t = t!(x());
            let (cos, sin) = (t!(y()), t!(get(ins, 2)));
            let shape = t.shape().to_vec();
            // To [batch, seq, heads, head].
            let x4 = if t.rank() == 4 {
                t.permute(&[0, 2, 1, 3])
            } else {
                let h = n.int("num_heads", 0) as usize;
                t.reshape(&[shape[0], shape[1], h, shape[2] / h])
            };
            let head = x4.shape()[3];
            let dim = match n.int("rotary_embedding_dim", 0) as usize {
                0 => head,
                d => d,
            };
            let (mut cos, mut sin) = (cos.clone(), sin.clone());
            if let Some(p) = opt(ins, 3) {
                let pos: Vec<u32> = p.ints().iter().map(|&i| i as u32).collect();
                let s = p.t.shape().to_vec();
                cos = cos.index_select(0, &pos).reshape(&[s[0], s[1], dim / 2]);
                sin = sin.index_select(0, &pos).reshape(&[s[0], s[1], dim / 2]);
            }
            let cs = cos.shape().to_vec();
            let (cos, sin) = (cos.reshape(&[cs[0], cs[1], 1, dim / 2]), sin.reshape(&[cs[0], cs[1], 1, dim / 2]));
            let rot = nn::rotary(&x4.narrow(-1, 0, dim), &cos, &sin, n.int("interleaved", 0) == 1);
            let y4 = if dim < head { Tensor::cat(&[&rot, &x4.narrow(-1, dim, head - dim)], -1) } else { rot };
            one(if t.rank() == 4 { y4.permute(&[0, 2, 1, 3]) } else { y4.reshape(&shape) })
        }
        "SoftmaxCrossEntropyLoss" | "NegativeLogLikelihoodLoss" => t!(loss(n, ins).map(Ok)),
        "QuantizeLinear" => {
            let t = t!(x()).to_dtype(DType::F32);
            let scale = t!(y());
            let zp = opt(ins, 2);
            let dims = t.shape().to_vec();
            let ch = |v: &Tensor| per_axis(n, v, &dims);
            let mut q = (&t / &ch(scale)).round();
            if let Some(z) = zp {
                q = &q + &ch(&z.t.to_dtype(DType::F32));
            }
            let signed = zp.is_some_and(|z| z.t.dtype() == DType::I32 && z.ints().iter().any(|&v| v < 0)) || n.int("output_dtype", 0) == 3;
            let (lo, hi) = if signed { (-128.0, 127.0) } else { (0.0, 255.0) };
            let q = q.clamp(lo, hi);
            one(if signed { q.to_dtype(DType::I32) } else { q.to_dtype(DType::U8) })
        }
        "DequantizeLinear" => {
            let t = t!(x()).to_dtype(DType::F32);
            let scale = t!(y());
            let dims = t.shape().to_vec();
            let ch = |v: &Tensor| per_axis(n, v, &dims);
            let mut v = t;
            if let Some(z) = opt(ins, 2) {
                v = &v - &ch(&z.t.to_dtype(DType::F32));
            }
            one((&v * &ch(scale)).to_dtype(scale.dtype()))
        }
        "Einsum" => {
            let eq = n.string("equation", "");
            let all: Vec<&Tensor> = ins.iter().flatten().map(|v| &v.t).collect();
            let y = Tensor::einsum(&eq, &all);
            one(if all[0].dtype().is_float() { y } else { y.to_dtype(DType::I32) })
        }
        "Col2Im" => {
            let t = t!(x());
            let size = usizes(t!(y()).to_vec_i32().iter().map(|&v| v as i64).collect());
            let block = usizes(t!(get(ins, 2)).to_vec_i32().iter().map(|&v| v as i64).collect());
            let r = size.len();
            let stride = usizes(n.ints("strides").unwrap_or(vec![1; r]));
            let dilation = usizes(n.ints("dilations").unwrap_or(vec![1; r]));
            let p = n.ints("pads").unwrap_or(vec![0; 2 * r]);
            let padding: Vec<(usize, usize)> = (0..r).map(|d| (p[d] as usize, p[d + r] as usize)).collect();
            one(t.fold(&size, &block, &stride, &padding, &dilation))
        }
        "Softmax" | "LogSoftmax" if n.opset >= 13 => one(softmax_like(n, t!(x()), n.op == "LogSoftmax")),
        _ => return None,
    })
}

/// A per-axis quantization parameter shaped to broadcast along `axis` (default 1).
/// With `block_size`, each value covers that many consecutive elements of `axis`.
fn per_axis(n: &Node, v: &Tensor, dims: &[usize]) -> Tensor {
    let rank = dims.len();
    if v.len() == 1 || rank == 0 {
        return v.reshape(&[]);
    }
    let block = n.int("block_size", 0) as usize;
    if block > 0 {
        let a = axis(n.int("axis", 1), rank);
        let idx: Vec<u32> = (0..dims[a]).map(|i| (i / block) as u32).collect();
        return v.to_dtype(DType::F32).index_select(a as isize, &idx);
    }
    let a = axis(n.int("axis", 1), rank);
    let mut s = vec![1; rank];
    s[a] = v.len();
    v.to_dtype(DType::F32).reshape(&s)
}

trait Lane {
    fn max_lane(self) -> DType;
}
impl Lane for DType {
    /// Integer types stay `I32`, floats keep their type.
    fn max_lane(self) -> DType {
        if self.is_float() { self } else { DType::I32 }
    }
}

/// ONNX LSTM, GRU and RNN: `[seq, batch, input]` (or batch first with `layout` 1), gates in
/// ONNX order (`iofc` for LSTM, `zrh` for GRU), converted to the PyTorch order forja takes.
fn recurrent(n: &Node, ins: &[Option<V>]) -> Result<Vec<V>, String> {
    let x = get(ins, 0)?;
    let (w, r) = (get(ins, 1)?, get(ins, 2)?);
    let b = opt(ins, 3).map(|v| v.t.clone());
    let lens = opt(ins, 4);
    if lens.is_some_and(|l| l.ints().iter().any(|&v| v as usize != x.shape()[if n.int("layout", 0) == 1 { 1 } else { 0 }])) {
        return Err("sequence lengths".into());
    }
    let batch_first = n.int("layout", 0) == 1;
    let xb = if batch_first { x.clone() } else { x.permute(&[1, 0, 2]) };
    let (batch, _) = (xb.shape()[0], xb.shape()[1]);
    let hidden = r.shape()[2];
    let dirs = w.shape()[0];
    let dir = n.string("direction", "forward");
    let state = |i: usize| {
        opt(ins, i).map(|v| if batch_first { v.t.permute(&[1, 0, 2]) } else { v.t.clone() })
    };
    let (h0, c0) = (state(5), state(6));
    if n.has("clip") || n.has("activations") || n.int("input_forget", 0) == 1 {
        return Err("clip, activations or input_forget".into());
    }
    // Peepholes `[dirs, 3 * hidden]` in ONNX order i, o, f; forja takes i, f, o.
    let peep = |d: usize| {
        opt(ins, 7).filter(|_| n.op == "LSTM").map(|p| {
            let p = p.t.narrow(0, d, 1).reshape(&[3 * hidden]);
            let part = |g: usize| p.narrow(0, g * hidden, hidden);
            Tensor::cat(&[&part(0), &part(2), &part(1)], 0)
        })
    };
    let gates = match n.op {
        "LSTM" => 4,
        "GRU" => 3,
        _ => 1,
    };
    // ONNX gate blocks to PyTorch's: LSTM i,o,f,c -> i,f,c,o; GRU z,r,h -> r,z,h.
    let order: &[usize] = match n.op {
        "LSTM" => &[0, 2, 3, 1],
        "GRU" => &[1, 0, 2],
        _ => &[0],
    };
    let reorder = |t: &Tensor| {
        let parts: Vec<Tensor> = order.iter().map(|&g| t.narrow(0, g * hidden, hidden)).collect();
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
    };
    let mut ys = Vec::new();
    let (mut hs, mut cs) = (Vec::new(), Vec::new());
    for d in 0..dirs {
        let wd = reorder(&w.narrow(0, d, 1).reshape(&[gates * hidden, w.shape()[2]]));
        let rd = reorder(&r.narrow(0, d, 1).reshape(&[gates * hidden, hidden]));
        let (bw, br) = match &b {
            Some(b) => {
                let bd = b.narrow(0, d, 1).reshape(&[2 * gates * hidden]);
                (Some(reorder(&bd.narrow(0, 0, gates * hidden))), Some(reorder(&bd.narrow(0, gates * hidden, gates * hidden))))
            }
            None => (None, None),
        };
        let zeros = Tensor::zeros(&[batch, hidden], x.device()).to_dtype(x.dtype());
        let h = h0.as_ref().map_or(zeros.clone(), |h| h.narrow(0, d, 1).reshape(&[batch, hidden]));
        let reverse = dir == "reverse" || d == 1;
        let (yd, hd, cd) = match n.op {
            "LSTM" => {
                let c = c0.as_ref().map_or(zeros.clone(), |c| c.narrow(0, d, 1).reshape(&[batch, hidden]));
                let bias = match (&bw, &br) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
                let (y, h, c) = match peep(d) {
                    Some(p) => nn::lstm_peephole(&xb, (&h, &c), &wd, &rd, bias.as_ref(), &p, reverse),
                    None => nn::lstm(&xb, (&h, &c), &wd, &rd, bias.as_ref(), reverse),
                };
                (y, h, Some(c))
            }
            "GRU" => {
                let lbr = n.int("linear_before_reset", 0) == 1;
                let (y, h) = nn::gru(&xb, &h, (&wd, &rd), (bw.as_ref(), br.as_ref()), reverse, lbr);
                (y, h, None)
            }
            _ => {
                let bias = match (&bw, &br) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
                let (y, h) = nn::rnn(&xb, &h, (&wd, &rd), bias.as_ref(), reverse, Tensor::tanh);
                (y, h, None)
            }
        };
        ys.push(yd.reshape(&[batch, 1, xb.shape()[1], hidden]));
        hs.push(hd.reshape(&[1, batch, hidden]));
        if let Some(c) = cd {
            cs.push(c.reshape(&[1, batch, hidden]));
        }
    }
    // Y: [seq, dirs, batch, hidden], or [batch, seq, dirs, hidden] with layout 1.
    let y = Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1);
    let y = if batch_first { y.permute(&[0, 2, 1, 3]) } else { y.permute(&[2, 1, 0, 3]) };
    let fix = |v: Vec<Tensor>| {
        let t = Tensor::cat(&v.iter().collect::<Vec<_>>(), 0);
        if batch_first { t.permute(&[1, 0, 2]) } else { t }
    };
    let mut out = vec![V::new(y), V::new(fix(hs))];
    if !cs.is_empty() {
        out.push(V::new(fix(cs)));
    }
    Ok(out)
}

/// ONNX Attention, built from forja's products and softmax.
fn attention(n: &Node, ins: &[Option<V>]) -> Result<Vec<V>, String> {
    let (q, k, v) = (get(ins, 0)?, get(ins, 1)?, get(ins, 2)?);
    let dev = n.dev;
    let three = q.rank() == 3;
    let heads = |t: &Tensor, h: usize| {
        let s = t.shape();
        t.reshape(&[s[0], s[1], h, s[2] / h]).permute(&[0, 2, 1, 3])
    };
    let (q, mut k, mut v) = if three {
        let (hq, hkv) = (n.int("q_num_heads", 0) as usize, n.int("kv_num_heads", 0) as usize);
        (heads(q, hq), heads(k, hkv), heads(v, hkv))
    } else {
        (q.clone(), k.clone(), v.clone())
    };
    let past = opt(ins, 4).map(|p| p.t.clone());
    if let Some(p) = &past {
        k = Tensor::cat(&[p, &k], 2);
        v = Tensor::cat(&[&get(ins, 5)?.clone(), &v], 2);
    }
    let (present_k, present_v) = (k.clone(), v.clone());
    let (tq, tk) = (q.shape()[2], k.shape()[2]);
    let head = q.shape()[3];
    let scale = if n.has("scale") { n.float("scale", 1.0) } else { 1.0 / (head as f32).sqrt() };
    let (hq, hk) = (q.shape()[1], k.shape()[1]);
    let rep = |t: &Tensor| {
        if hq == hk {
            return t.clone();
        }
        let s = t.shape().to_vec();
        let g = hq / hk;
        t.reshape(&[s[0], s[1], 1, s[2], s[3]]).expand(&[s[0], s[1], g, s[2], s[3]]).reshape(&[s[0], hq, s[2], s[3]])
    };
    let s = scale.sqrt();
    let mut qk = (&q * s).matmul(&(&rep(&k) * s).transpose(-1, -2));
    if n.has("softcap") && n.float("softcap", 0.0) > 0.0 {
        let c = n.float("softcap", 0.0);
        qk = &(&qk * (1.0 / c)).tanh() * c;
    }
    // Additive bias [.., tq, tk]: mask, causal frontier, window, padding.
    let ninf = f32::NEG_INFINITY;
    let mut bias = Tensor::zeros(&[tq, tk], dev);
    if let Some(m) = opt(ins, 3) {
        let mut m = m.t.clone();
        let missing = tk - m.shape()[m.rank() - 1];
        if missing > 0 {
            let mut p = vec![(0, 0); m.rank()];
            p[m.rank() - 1] = (0, missing);
            m = if m.dtype() == DType::Bool { m.to_dtype(DType::I32).pad(&p).to_dtype(DType::Bool) } else { m.pad_value(&p, ninf) };
        }
        let m = if m.dtype() == DType::Bool { Tensor::zeros(&[], dev).masked_fill(&m.eq(&Tensor::zeros(&[], dev)), ninf) } else { m.to_dtype(DType::F32) };
        bias = &bias + &m;
    }
    let nonpad = opt(ins, 6).map(V::ints);
    let offset: Vec<i64> = match (&past, &nonpad) {
        (Some(p), _) => vec![p.shape()[2] as i64],
        (None, Some(l)) => l.iter().map(|&l| l - tq as i64).collect(),
        _ => vec![0],
    };
    let frontier = |allowed: &dyn Fn(i64, i64, i64) -> bool| {
        let b = offset.len();
        let vals: Vec<f32> = (0..b * tq * tk)
            .map(|i| {
                let (bi, qi, kj) = (i / (tq * tk), (i / tk) % tq, i % tk);
                if allowed(qi as i64 + offset[bi], kj as i64, 0) { 0.0 } else { ninf }
            })
            .collect();
        let shape = if b == 1 { vec![tq, tk] } else { vec![b, 1, tq, tk] };
        Tensor::from_vec(vals, &shape, dev)
    };
    if n.int("is_causal", 0) == 1 {
        bias = &bias + &frontier(&|p, j, _| j <= p);
    }
    let (left, right) = (n.int("left_window_size", -1), n.int("right_window_size", -1));
    if left >= 0 || right >= 0 {
        bias = &bias + &frontier(&|p, j, _| (left < 0 || p - j <= left) && (right < 0 || j - p <= right));
    }
    if let Some(l) = &nonpad {
        let b = l.len();
        let vals: Vec<f32> = (0..b * tk).map(|i| if ((i % tk) as i64) < l[i / tk] { 0.0 } else { ninf }).collect();
        bias = &bias + &Tensor::from_vec(vals, &[b, 1, 1, tk], dev);
    }
    let with_bias = &qk + &bias;
    let probs = with_bias.softmax(-1);
    // A row whose bias is all -inf sees no key: its output is 0.
    let dead = bias.max_axis(-1).eq(&Tensor::full(ninf, &[], dev));
    let probs = probs.masked_fill(&dead, 0.0);
    let y = probs.matmul(&rep(&v));
    let y = if three {
        let s = y.shape().to_vec();
        y.permute(&[0, 2, 1, 3]).reshape(&[s[0], s[2], s[1] * s[3]])
    } else {
        y
    };
    let mode = n.int("qk_matmul_output_mode", 0);
    let qk_out = match mode {
        2 => with_bias,
        3 => probs,
        _ => qk,
    };
    let dt = get(ins, 0)?.dtype();
    Ok(vec![
        V::new(y.to_dtype(dt)),
        V::new(present_k.to_dtype(dt)),
        V::new(present_v.to_dtype(dt)),
        V::new(qk_out.to_dtype(dt)),
    ])
}

/// SoftmaxCrossEntropyLoss and NegativeLogLikelihoodLoss over `[N, C, d...]`.
fn loss(n: &Node, ins: &[Option<V>]) -> Result<Vec<V>, String> {
    let scores = get(ins, 0)?.to_dtype(DType::F32);
    let labels = ins[1].as_ref().unwrap().ints();
    let weights = opt(ins, 2).map(|v| v.t.to_dtype(DType::F32));
    let ignore = n.has("ignore_index").then(|| n.int("ignore_index", 0));
    let c = scores.shape()[1];
    let logp = if n.op == "SoftmaxCrossEntropyLoss" { scores.log_softmax(1) } else { scores.clone() };
    let lshape = ins[1].as_ref().unwrap().t.shape().to_vec();
    let keep: Vec<i32> = labels.iter().map(|&l| (Some(l) != ignore) as i32).collect();
    let safe: Vec<i32> = labels.iter().map(|&l| if Some(l) == ignore { 0 } else { l as i32 }).collect();
    let dev = n.dev;
    let keep = Tensor::from_i32(keep, &lshape, dev).to_dtype(DType::F32);
    let lab = Tensor::from_i32(safe.clone(), &lshape, dev);
    // [N, d...] -> [N, 1, d...] one-hot against [1, C, 1...].
    let mut lab_shape = lshape.clone();
    lab_shape.insert(1, 1);
    let mut iota_shape = vec![1; lab_shape.len()];
    iota_shape[1] = c;
    let iota = Tensor::from_i32((0..c as i32).collect(), &iota_shape, dev);
    let hot = lab.reshape(&lab_shape).eq(&iota).to_dtype(DType::F32);
    let picked = (&logp * &hot).sum_axis(1).reshape(&lshape);
    let w = match &weights {
        Some(w) => &w.index_select(0, &safe.iter().map(|&l| l as u32).collect::<Vec<_>>()).reshape(&lshape) * &keep,
        None => keep.clone(),
    };
    let per = (&picked * &w).neg();
    let total = match n.string("reduction", "mean").as_str() {
        "none" => per,
        "sum" => per.sum(),
        _ => &per.sum() / &w.sum(),
    };
    let dt = get(ins, 0)?.dtype();
    let mut out = vec![V::new(total.to_dtype(dt))];
    if n.outputs > 1 {
        out.push(V::new(logp.to_dtype(dt)));
    }
    Ok(out)
}

