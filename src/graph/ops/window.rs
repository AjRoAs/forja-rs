//! Convolution and pooling of any rank.

use super::*;
use crate::{ConvOptions, PoolOptions};

pub fn run(c: &Call) -> Out {
    let x = || c.t(0);
    match c.op.as_str() {
        "Conv" => {
            let (t, w) = (x()?, c.t(1)?);
            one(biased(t.conv(w, &conv_options(c, t, w)), c.opt(2)))
        }
        "ConvTranspose" => conv_transpose(c),
        "CausalConvWithState" => {
            let (t, w) = (x()?, c.t(1)?);
            let &[batch, ch, time] = t.shape() else {
                return Err(c.fail("3 axes are expected"));
            };
            let dilation = c.int("dilation", 1) as usize;
            let history = (w.shape()[2] - 1) * dilation;
            let past = match c.opt(3) {
                Some(v) => v.t.clone(),
                None => c.full(0.0, &[batch, ch, history]),
            };
            let padded = Tensor::cat(&[&past, t], 2);
            let state = padded.narrow(2, past.shape()[2] + time - history, history);
            if time == 0 {
                return many([t.clone(), state]);
            }
            let o = ConvOptions::default().groups(ch).dilation(&[dilation]);
            let mut y = biased(padded.conv(w, &o), c.opt(2));
            if matches!(c.str("activation", "none").as_str(), "silu" | "swish") {
                y = y.silu();
            }
            many([y, state])
        }
        "DeformConv" => {
            let (t, w) = (x()?, c.t(1)?);
            let mask = c.opt(4).map(|v| &v.t);
            let y = t.deform_conv(w, c.t(2)?, mask, &conv_options(c, t, w));
            one(biased(y, c.opt(3)))
        }
        "Col2Im" => {
            let t = x()?;
            let (size, block) = (usizes(&c.arg(1)?.ints()), usizes(&c.arg(2)?.ints()));
            let r = size.len();
            let (stride, dilation) = (c.sizes("strides", r), c.sizes("dilations", r));
            let padding = explicit_pads(c, r);
            one(t.fold(&size, &block, &stride, &padding, &dilation))
        }
        "MaxPool" => {
            let t = x()?;
            let o = pool_options(c, t)?;
            if c.outputs.len() > 1 {
                let by_columns = c.int("storage_order", 0) == 1;
                let (y, i) = t.max_pool_global_indices(&o, by_columns);
                return many([y, i]);
            }
            let mut whole = o.clone();
            whole_windows(&mut whole, &t.shape()[2..]);
            one(t.int_max_pool(&whole).unwrap_or_else(|| t.max_pool(&o)))
        }
        "AveragePool" => {
            let t = x()?;
            one(t.avg_pool(&pool_options(c, t)?))
        }
        "LpPool" => {
            let t = x()?;
            let p = c.int("p", 2) as f32;
            let mut o = pool_options(c, t)?;
            o.count_include_pad = true;
            whole_windows(&mut o, &t.shape()[2..]);
            let k: usize = o.kernel.iter().product();
            one((&t.abs().powf(p).avg_pool(&o) * k as f32).powf(1.0 / p))
        }
        "GlobalAveragePool" => one(x()?.mean_axes(&spatial(x()?))),
        "GlobalMaxPool" => {
            let t = x()?;
            one(spatial(t).iter().fold(t.clone(), |t, &a| t.max_axis(a)))
        }
        "GlobalLpPool" => {
            let t = x()?;
            let p = c.int("p", 2) as f32;
            one(t.abs().powf(p).sum_axes(&spatial(t)).powf(1.0 / p))
        }
        "MaxUnpool" => {
            let (t, at) = (x()?, c.arg(1)?);
            let r = t.rank() - 2;
            let kernel = c.sizes("kernel_shape", r);
            let stride = c.sizes("strides", r);
            let p = explicit_pads(c, r);
            let size: Vec<usize> = match c.opt(2) {
                Some(s) => usizes(&s.ints()[2..]),
                None => (0..r)
                    .map(|d| (t.shape()[2 + d] - 1) * stride[d] + kernel[d] - p[d].0 - p[d].1)
                    .collect(),
            };
            // ONNX counts over the whole tensor, PyTorch within each plane.
            let plane = size.iter().product::<usize>() as i64;
            let at_plane = at.ints().iter().map(|&i| (i % plane) as i32).collect();
            let idx = Tensor::from_i32(at_plane, at.t.shape(), c.dev);
            one(t.max_unpool(&idx, &size))
        }
        _ => Ok(None),
    }
}

/// The axes after batch and channels.
pub fn spatial(t: &Tensor) -> Vec<isize> {
    (2..t.rank() as isize).collect()
}

fn biased(y: Tensor, b: Option<&Val>) -> Tensor {
    match b {
        Some(b) => &y + &channels(&b.t, y.rank()),
        None => y,
    }
}

/// Strides, dilations and the like: one value per spatial axis, 1 by default.
pub(crate) fn per_axis(n: &Node, name: &str, r: usize) -> Vec<usize> {
    n.ints(name).map_or(vec![1; r], |v| usizes(&v))
}

/// The `pads` attribute as `(before, after)` per spatial axis.
fn explicit_pads(n: &Node, r: usize) -> Vec<(usize, usize)> {
    let p = n.ints("pads").unwrap_or(vec![0; 2 * r]);
    (0..r).map(|d| (p[d] as usize, p[d + r] as usize)).collect()
}

/// The `[start, end, step]` that a `Slice` takes of every axis, for engines. `None` if they are not
/// constant or go backwards.
#[cfg(feature = "npu")]
pub(crate) fn slice_ranges(g: &Graph, n: &Node) -> Option<Vec<[usize; 3]>> {
    let shape = g.values[n.input(0)?].shape.as_ref()?;
    let (starts, ends) = (g.ints_of(n, "starts", 1)?, g.ints_of(n, "ends", 2)?);
    let given = |name: &str, i: usize, default: Vec<i64>| match n.input(i) {
        Some(_) => g.ints_of(n, name, i),
        None => Some(n.ints(name).unwrap_or(default)),
    };
    let axes = given("axes", 3, (0..starts.len() as i64).collect())?;
    let steps = given("steps", 4, vec![1; starts.len()])?;
    let mut out: Vec<[usize; 3]> = shape.iter().map(|&d| [0, d, 1]).collect();
    for i in 0..starts.len() {
        let a = axis(axes[i], shape.len());
        let dim = shape[a] as i64;
        let at = |v: i64| if v < 0 { v.saturating_add(dim) } else { v }.clamp(0, dim) as usize;
        out[a] = [at(starts[i]), at(ends[i]), usize::try_from(steps[i]).ok().filter(|&s| s > 0)?];
    }
    out.iter().all(|r| r[0] < r[1]).then_some(out)
}

/// Padding `(before, after)` per spatial axis of a convolution or pooling, `auto_pad` included.
pub(crate) fn window_pads(
    n: &Node,
    size: &[usize],
    kernel: &[usize],
    stride: &[usize],
    dilation: &[usize],
) -> Vec<(usize, usize)> {
    let r = size.len();
    match n.str("auto_pad", "NOTSET").as_str() {
        "SAME_UPPER" | "SAME_LOWER" => (0..r)
            .map(|d| {
                let out = size[d].div_ceil(stride[d]);
                let span = (kernel[d] - 1) * dilation[d] + 1;
                let total = ((out - 1) * stride[d] + span).saturating_sub(size[d]);
                if n.str("auto_pad", "") == "SAME_UPPER" {
                    (total / 2, total - total / 2)
                } else {
                    (total - total / 2, total / 2)
                }
            })
            .collect(),
        "VALID" => vec![(0, 0); r],
        _ => explicit_pads(n, r),
    }
}

/// The options of a convolution of `t` with weights `w`.
pub fn conv_options(n: &Node, t: &Tensor, w: &Tensor) -> ConvOptions {
    let r = t.rank() - 2;
    let (stride, dilation) = (per_axis(n, "strides", r), per_axis(n, "dilations", r));
    ConvOptions {
        padding: window_pads(n, &t.shape()[2..], &w.shape()[2..], &stride, &dilation),
        stride,
        dilation,
        groups: n.int("group", 1) as usize,
        output_padding: Vec::new(),
    }
}

fn pool_options(c: &Call, t: &Tensor) -> Result<PoolOptions> {
    let kernel = c
        .ints("kernel_shape")
        .ok_or_else(|| c.fail("missing kernel_shape"))?;
    let kernel = usizes(&kernel);
    let r = kernel.len();
    let (stride, dilation) = (c.sizes("strides", r), c.sizes("dilations", r));
    let size = &t.shape()[2..];
    let mut o = PoolOptions {
        padding: window_pads(c, size, &kernel, &stride, &dilation),
        kernel,
        stride,
        dilation,
        ceil_mode: c.int("ceil_mode", 0) == 1,
        count_include_pad: c.int("count_include_pad", 0) == 1,
    };
    if o.count_include_pad {
        whole_windows(&mut o, size);
    }
    Ok(o)
}

/// The padding of a pooling, `auto_pad` and `ceil_mode` included. `None` if its attributes are not
/// those of `size`.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), feature = "std"))]
pub(crate) fn pool_windows(n: &Node, size: &[usize], kernel: &[usize]) -> Option<Vec<(usize, usize)>> {
    let r = size.len();
    let (stride, dilation) = (per_axis(n, "strides", r), per_axis(n, "dilations", r));
    if [kernel.len(), stride.len(), dilation.len()] != [r; 3] || stride.contains(&0) {
        return None;
    }
    let mut o = PoolOptions {
        padding: window_pads(n, size, kernel, &stride, &dilation),
        kernel: kernel.to_vec(),
        stride,
        dilation,
        ceil_mode: n.int("ceil_mode", 0) == 1,
        count_include_pad: false,
    };
    whole_windows(&mut o, size);
    Some(o.padding)
}

/// Turns `ceil_mode` into padding at the end. When padding counts, ONNX divides by the whole
/// window even if it goes past it, unlike PyTorch, which forja follows.
fn whole_windows(o: &mut PoolOptions, size: &[usize]) {
    if !std::mem::take(&mut o.ceil_mode) {
        return;
    }
    for (d, &size) in size.iter().enumerate() {
        let (before, after) = o.padding[d];
        let span = (o.kernel[d] - 1) * o.dilation[d] + 1;
        let len = size + before + after;
        let mut last = len.saturating_sub(span).div_ceil(o.stride[d]);
        // A window that would start in the padding at the end does not count.
        if last * o.stride[d] >= size + before {
            last -= 1;
        }
        o.padding[d].1 = after + (last * o.stride[d] + span).saturating_sub(len);
    }
}

fn conv_transpose(c: &Call) -> Out {
    let (t, w) = (c.t(0)?, c.t(1)?);
    let r = t.rank() - 2;
    let (size, kernel) = (&t.shape()[2..], &w.shape()[2..]);
    let (stride, dilation) = (c.sizes("strides", r), c.sizes("dilations", r));
    let mut extra = c.ints("output_padding").map_or(vec![0; r], |v| usizes(&v));
    let auto = c.str("auto_pad", "NOTSET");
    let target = c.ints("output_shape").map(|v| usizes(&v)).or_else(|| {
        let same = || (0..r).map(|d| size[d] * stride[d]).collect();
        auto.starts_with("SAME").then(same)
    });
    let mut padding = explicit_pads(c, r);
    if let Some(want) = target {
        let want = &want[want.len() - r..];
        for d in 0..r {
            let full = (size[d] - 1) * stride[d] + dilation[d] * (kernel[d] - 1) + 1 + extra[d];
            let total = full.saturating_sub(want[d]);
            extra[d] += want[d].saturating_sub(full);
            padding[d] = if auto == "SAME_UPPER" {
                (total / 2, total - total / 2)
            } else {
                (total - total / 2, total / 2)
            };
        }
    } else if auto == "VALID" {
        padding.fill((0, 0));
    }
    // Output padding beyond the stride is plain zero padding at the end.
    let most = |d: usize| stride[d].max(dilation[d]) - 1;
    let late: Vec<usize> = (0..r).map(|d| extra[d].saturating_sub(most(d))).collect();
    let o = ConvOptions {
        output_padding: (0..r).map(|d| extra[d] - late[d]).collect(),
        stride: stride.clone(),
        dilation: dilation.clone(),
        padding,
        groups: c.int("group", 1) as usize,
    };
    let mut y = t.conv_transpose(w, &o);
    if late.iter().any(|&l| l > 0) {
        let mut p = vec![(0, 0); 2];
        p.extend(late.iter().map(|&l| (0, l)));
        y = y.pad(&p);
    }
    one(biased(y, c.opt(2)))
}
