//! Kernels over the windows of images, launched through [`Backend::custom`](super::Backend::custom).
use super::{Kernel, Wgsl};
use crate::rayon::prelude::*;
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};

/// PTX of `native/window.c`, for `compute_50`, so that CUDA needs no NVRTC.
const PTX: &str = include_str!("../../assets/cuda/window.ptx");
pub(crate) const SOURCE: &str = include_str!("native/window.c");
#[cfg(all(test, feature = "native"))]
pub(crate) fn embedded_ptx() -> &'static str {
    PTX
}

/// The most samples of a bin along an axis that [`boxes`] takes.
pub(crate) const MOST: usize = 1 << 10;

/// Where the largest value of every window is, flattened within its plane. Inputs, `F32`
/// `[planes, h, w]`; the parameters are listed in `native/window.c`.
pub(crate) fn arg() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| Kernel {
        name: "window_arg".into(),
        cpu: Some(Arc::new(arg_on_host)),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        wgsl: Some(Wgsl {
            output: "u32".into(),
            inputs: vec!["f32".into()],
            functions: "fn window_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }".into(),
            body: "
        let h = param(0u); let w = param(1u); let lh = param(10u); let lw = param(11u);
        let y0 = i / lw % lh * param(4u) - param(8u);
        let x0 = i % lw * param(5u) - param(9u);
        let base = i / lw / lh * h * w;
        var at = 0u;
        var found = false;
        var m = 0.0;
        for (var u = 0u; u < param(2u); u++) {
            let y = y0 + u * param(6u);
            if (y >= h) { continue; }
            for (var v = 0u; v < param(3u); v++) {
                let x = x0 + v * param(7u);
                if (x >= w) { continue; }
                let e = a[base + y * w + x];
                if (!found || (window_nan(e) && !window_nan(m)) || (e > m && !window_nan(m))) {
                    m = e;
                    at = y * w + x;
                    found = true;
                }
            }
        }
        o[i] = at;"
                .into(),
        }),
    })
}

fn arg_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let a: &[f32] = bytemuck::cast_slice(xs[0]);
    let at = |k: usize| p[k] as usize;
    let (h, w, kh, kw, lh, lw) = (at(0), at(1), at(2), at(3), at(10), at(11));
    // The columns of every window that are in the image.
    let first = |x: usize| (x * at(5)).wrapping_sub(at(9));
    out.par_chunks_mut(lw).with_min_len((1usize << 14).div_ceil(lw * kh * kw)).enumerate().for_each(|(row, out)| {
        let img = &a[row / lh * h * w..][..h * w];
        let y0 = (row % lh * at(4)).wrapping_sub(at(8));
        let rows = || (0..kh).map(|u| y0.wrapping_add(u * at(6))).filter(|&y| y < h);
        for (x, o) in out.iter_mut().enumerate() {
            let x0 = first(x);
            let mut best: Option<(f32, usize)> = None;
            for y in rows() {
                for x in (0..kw).map(|v| x0.wrapping_add(v * at(7))).filter(|&x| x < w) {
                    let e = img[y * w + x];
                    if best.is_none_or(|(m, _)| e > m || e.is_nan() && !m.is_nan()) {
                        best = Some((e, y * w + x));
                    }
                }
            }
            *o = best.map_or(0, |(_, at)| at as u32);
        }
    });
}

fn make(name: &str, cpu: Host, out: &str, inputs: &[&str], body: &str) -> Kernel {
    Kernel {
        name: name.into(),
        cpu: Some(Arc::new(cpu)),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        wgsl: Some(Wgsl {
            output: out.into(),
            inputs: inputs.iter().map(|s| (*s).into()).collect(),
            functions: String::new(),
            body: body.into(),
        }),
    }
}
type Host = fn(&[&[u32]], &[u32], &mut [u32]);

/// Images `[n, c, h, w]` read bilinearly at points of their own, rows and columns `[n, points]`:
/// `[n, c, points]`, 0 outside. Parameters `[h, w, c, points]`.
pub(crate) fn sample() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        make("window_sample", sample_on_host, "f32", &["f32"; 3], "
        let h = param(0u); let w = param(1u); let n = param(3u);
        let q = i / n / param(2u) * n + i % n;
        let y = b[q]; let x = c[q];
        var sum = 0.0;
        if (y > -1.0 && y < f32(h) && x > -1.0 && x < f32(w)) {
            let fy = floor(y); let fx = floor(x);
            let ty = y - fy; let tx = x - fx;
            let y0 = i32(fy); let x0 = i32(fx);
            let up = y0 >= 0; let down = y0 + 1 < i32(h); let left = x0 >= 0; let right = x0 + 1 < i32(w);
            let at = i32(i / n * h * w) + y0 * i32(w) + x0;
            if (up && left) { sum += a[at] * ((1.0 - ty) * (1.0 - tx)); }
            if (up && right) { sum += a[at + 1] * ((1.0 - ty) * tx); }
            if (down && left) { sum += a[at + i32(w)] * (ty * (1.0 - tx)); }
            if (down && right) { sum += a[at + i32(w) + 1] * (ty * tx); }
        }
        o[i] = sum;")
    })
}

/// The average of the samples of every bin of some boxes; the inputs are listed in `native/window.c`.
pub(crate) fn boxes() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        make("window_boxes", boxes_on_host, "f32", &["f32", "u32"], "
        let c = param(1u); let h = param(2u); let w = param(3u);
        let ph = param(4u); let pw = param(5u); let most = param(6u);
        let bin = i % (ph * pw); let ch = i / (ph * pw) % c;
        let r = i / (ph * pw) / c * 7u;
        let image = select(0u, b[r], b[r] < param(0u));
        let gh = min(b[r + 1u], most); let gw = min(b[r + 2u], most);
        let top = bitcast<f32>(b[r + 3u]); let left = bitcast<f32>(b[r + 4u]);
        let bh = bitcast<f32>(b[r + 5u]); let bw = bitcast<f32>(b[r + 6u]);
        let base = (image * c + ch) * h * w;
        var sum = 0.0;
        for (var u = 0u; u < gh; u++) {
            var y = top + f32(bin / pw) * bh + (f32(u) + 0.5) * bh / f32(gh);
            if (!(y >= -1.0 && y <= f32(h))) { continue; }
            y = max(y, 0.0);
            var y0 = u32(y); var dy = w; var ty = y - f32(y0);
            if (y0 >= h - 1u) { y0 = h - 1u; dy = 0u; ty = 0.0; }
            for (var v = 0u; v < gw; v++) {
                var x = left + f32(bin % pw) * bw + (f32(v) + 0.5) * bw / f32(gw);
                if (!(x >= -1.0 && x <= f32(w))) { continue; }
                x = max(x, 0.0);
                var x0 = u32(x); var dx = 1u; var tx = x - f32(x0);
                if (x0 >= w - 1u) { x0 = w - 1u; dx = 0u; tx = 0.0; }
                let at = base + y0 * w + x0;
                sum += a[at] * ((1.0 - ty) * (1.0 - tx)) + a[at + dx] * ((1.0 - ty) * tx)
                     + a[at + dy] * (ty * (1.0 - tx)) + a[at + dy + dx] * (ty * tx);
            }
        }
        o[i] = sum / f32(max(gh * gw, 1u));")
    })
}

/// Value `a[i] - param(0)` of the `param(1)` of `b`, or 0 where there is none.
pub(crate) fn land() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        make("window_land", land_on_host, "u32", &["u32"; 2], "
        let k = a[i] - param(0u);
        var v = 0u;
        if (a[i] >= param(0u) && k < param(1u)) { v = b[k]; }
        o[i] = v;")
    })
}

fn land_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let at = |a: u32| a.checked_sub(p[0]).filter(|&k| k < p[1]);
    out.par_iter_mut().zip(xs[0]).for_each(|(o, &a)| *o = at(a).map_or(0, |k| xs[1][k as usize]));
}

fn sample_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [a, ys, xs]: [&[f32]; 3] = [0, 1, 2].map(|k| bytemuck::cast_slice(xs[k]));
    let [h, w, c, n] = [0, 1, 2, 3].map(|k| p[k] as usize);
    const OUT: u32 = u32::MAX;
    // The neighbours of a point and their weights, for all the channels.
    let taps = |(&y, &x): (&f32, &f32)| {
        if !(y > -1.0 && y < h as f32 && x > -1.0 && x < w as f32) {
            return ([OUT; 4], [0.0f32; 4]);
        }
        let floor = |v: f32| if v < 0.0 { -1 } else { v as i64 };
        let (y0, x0) = (floor(y), floor(x));
        let (ty, tx) = (y - y0 as f32, x - x0 as f32);
        let at = |y: i64, x: i64| {
            let inside = (0..h as i64).contains(&y) && (0..w as i64).contains(&x);
            if inside { (y * w as i64 + x) as u32 } else { OUT }
        };
        let places = [at(y0, x0), at(y0, x0 + 1), at(y0 + 1, x0), at(y0 + 1, x0 + 1)];
        (places, [(1.0 - ty) * (1.0 - tx), (1.0 - ty) * tx, ty * (1.0 - tx), ty * tx])
    };
    let points = out.len() / c;
    let taps: Vec<_> = ys[..points].par_iter().zip(&xs[..points]).with_min_len(1 << 12).map(taps).collect();
    out.par_chunks_mut(n).enumerate().for_each(|(plane, out)| {
        let img = &a[plane * h * w..][..h * w];
        let read = |k: u32| img.get(k as usize).copied().unwrap_or(0.0);
        for (o, (at, weight)) in out.iter_mut().zip(&taps[plane / c * n..][..n]) {
            let v = (0..4).fold(0.0, |sum, k| sum + read(at[k]) * weight[k]);
            *o = v.to_bits();
        }
    });
}

fn boxes_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let a: &[f32] = bytemuck::cast_slice(xs[0]);
    let [images, c, h, w, ph, pw, most] = [0, 1, 2, 3, 4, 5, 6].map(|k| p[k] as usize);
    out.par_chunks_mut(c * ph * pw).zip(xs[1].par_chunks(7)).for_each(|(out, b)| {
        let image = if (b[0] as usize) < images { b[0] as usize } else { 0 };
        let (gh, gw) = ((b[1] as usize).min(most), (b[2] as usize).min(most));
        let [top, left, bh, bw] = [3, 4, 5, 6].map(|k| f32::from_bits(b[k]));
        // Of a sample along an axis of `size`: its first neighbour, how far the second is and its part.
        let along = |v: f32, size: usize| {
            (v >= -1.0 && v <= size as f32).then(|| {
                let v = v.max(0.0);
                let low = v as usize;
                if low >= size - 1 { (size - 1, 0, 0.0) } else { (low, 1, v - low as f32) }
            })
        };
        let samples = |first: f32, bin: usize, len: f32, count: usize, size: usize| {
            let at = move |s: usize| first + bin as f32 * len + (s as f32 + 0.5) * len / count as f32;
            (0..count).filter_map(move |s| along(at(s), size))
        };
        let count = (gh * gw).max(1) as f32;
        let mut taps = vec![];
        for bin in 0..ph * pw {
            taps.clear();
            for (y, dy, ty) in samples(top, bin / pw, bh, gh, h) {
                for (x, dx, tx) in samples(left, bin % pw, bw, gw, w) {
                    let at = y * w + x;
                    let weights = [(1.0 - ty) * (1.0 - tx), (1.0 - ty) * tx, ty * (1.0 - tx), ty * tx];
                    taps.push(([at, at + dx, at + dy * w, at + dy * w + dx], weights));
                }
            }
            for ch in 0..c {
                let img = &a[(image * c + ch) * h * w..][..h * w];
                let sum: f32 = taps.iter().map(|(at, weight)| (0..4).map(|k| img[at[k]] * weight[k]).sum::<f32>()).sum();
                out[ch * ph * pw + bin] = (sum / count).to_bits();
            }
        }
    });
}

/// The kernel of this family with this name.
pub(crate) fn named(name: &str) -> Option<&'static Kernel> {
    match name {
        "window_arg" => Some(arg()),
        "window_sample" => Some(sample()),
        "window_boxes" => Some(boxes()),
        "window_land" => Some(land()),
        _ => None,
    }
}

/// Whether a launch stays inside its buffers, for a server that runs kernels by name.
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let p = |k: usize| params[k] as usize;
    let product = |v: &[usize]| v.iter().try_fold(1usize, |n, &v| n.checked_mul(v));
    let filled = !params.contains(&0) && params.iter().all(|&v| v < 1 << 30);
    let a = match (name, inputs, params.len()) {
        ("window_arg", &[a], 12) => a,
        ("window_sample", &[a, b, c], 4) => {
            let line = product(&[p(2), p(3)])?;
            let inside = |images: usize| {
                Some(a >= product(&[images, p(2), p(0), p(1)])? && b.min(c) >= product(&[images, p(3)])?)
            };
            return Some(filled && out.is_multiple_of(line) && inside(out / line)?);
        }
        // What the boxes hold, the kernel checks.
        ("window_boxes", &[a, b], 7) => {
            let one = product(&[p(1), p(4), p(5)])?;
            let image = product(&params[..4].iter().map(|&v| v as usize).collect::<Vec<_>>())?;
            return Some(filled && p(6) <= MOST && out.is_multiple_of(one) && a >= image && b >= product(&[out / one, 7])?);
        }
        ("window_land", &[a, b], 2) => return Some(a >= out && b >= p(1)),
        _ => return None,
    };
    let small = params.iter().all(|&v| v < 1 << 28);
    let positive = params[..8].iter().chain(&params[10..]).all(|&v| v > 0);
    let windows = (params[10] as usize).checked_mul(params[11] as usize)?;
    let plane = (params[0] as usize).checked_mul(params[1] as usize)?;
    let taps = u64::from(params[2]) * u64::from(params[3]);
    Some(small && positive && taps < 1 << 24 && out.is_multiple_of(windows) && a >= (out / windows).checked_mul(plane)?)
}
