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

/// The largest value of every window, in the words of [`arg`].
pub(crate) fn max() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        let mut kernel = arg().clone();
        kernel.name = "window_max".into();
        kernel.cpu = Some(Arc::new(|xs: &[&[u32]], p: &[u32], out: &mut [u32]| {
            arg_on_host(xs, p, out);
            let (plane, windows) = ((p[0] * p[1]) as usize, (p[10] * p[11]) as usize);
            for (at, img) in out.chunks_mut(windows).zip(xs[0].chunks(plane)) {
                at.iter_mut().for_each(|o| *o = img[*o as usize]);
            }
        }));
        let wgsl = kernel.wgsl.as_mut().expect("arg has it");
        wgsl.output = "f32".into();
        wgsl.body = wgsl.body.replace("o[i] = at;", "o[i] = m;");
        kernel
    })
}

/// Values at places of lines of zeros, the last one where a place repeats: `[lines, plane]` of the
/// places `I32` and the values `[lines, n]`. Parameters `[n, plane]`. It has no form for Vulkan, and
/// `Native` runs it in several launches.
pub(crate) fn unpool() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| Kernel {
        name: "window_unpool".into(),
        cpu: Some(Arc::new(|xs: &[&[u32]], p: &[u32], out: &mut [u32]| {
            let (n, plane) = (p[0] as usize, p[1] as usize);
            super::cpu::for_rows(out, plane, |s, out| {
                for (i, out) in out.chunks_exact_mut(plane).enumerate() {
                    let [at, v] = [0, 1].map(|k| &xs[k][(s / plane + i) * n..][..n]);
                    out.fill(0);
                    at.iter().zip(v).for_each(|(&k, &v)| out[(k as i32).clamp(0, plane as i32 - 1) as usize] = v);
                }
            });
        })),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        wgsl: None,
    })
}

/// The kernels of `native/window.c` that only [`Native`](super::native) launches.
#[cfg(feature = "native")]
pub(crate) fn part(name: &str) -> Kernel {
    Kernel { name: name.into(), c: Some(SOURCE.into()), ptx: Some(PTX.into()), ..Kernel::default() }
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

/// [`sample`] times a weight of each point, `[n, points]`.
pub(crate) fn weighed() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        let mut kernel = sample().clone();
        kernel.name = "window_weighed".into();
        kernel.cpu = Some(Arc::new(|xs: &[&[u32]], p: &[u32], out: &mut [u32]| {
            sample_on_host(&xs[..3], p, out);
            let (c, n) = (p[2] as usize, p[3] as usize);
            out.par_chunks_mut(n).enumerate().for_each(|(plane, out)| {
                for (o, &w) in out.iter_mut().zip(&xs[3][plane / c * n..]) {
                    *o = (f32::from_bits(*o) * f32::from_bits(w)).to_bits();
                }
            });
        }));
        let wgsl = kernel.wgsl.as_mut().expect("sample has it");
        wgsl.inputs.push("f32".into());
        wgsl.body = wgsl.body.replace("o[i] = sum;", "o[i] = sum * d[q];");
        kernel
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

/// [`boxes`] from the corners `[r, 4]` themselves, so that nobody waits for them. Parameters `[n, c, h, w, ph,
/// pw, samples, scale, shift]`, the last two of them `f32`, for boxes with as many samples in every bin, and
/// then the image of each box: a device keeps the parameters that it has seen, and does not send them again. Only for Vulkan, in `gpu/windows.rs`.
pub(crate) fn rois() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| Kernel { name: "window_rois".into(), ..Kernel::default() })
}

/// The gradient `[n, c, area]` of an image from that of its samples `[n, c, points]`, the groups that
/// [`Backend::group`] makes of the rows of [`taps`], and their shares. Parameters `[area, c, points,
/// n * points, rows, taps in all]`. Local kernels only: group layouts are backend-specific.
pub(crate) fn untap() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| Kernel {
        name: "window_untap".into(),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        ..Kernel::default()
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

/// How [`grid`] and [`cubic`] read an image, as their last parameter.
pub(crate) fn way(linear: bool, padding: usize, align: bool) -> u32 {
    1 + u32::from(linear) + 2 * padding as u32 + 6 * u32::from(align)
}

/// The functions of `native/window.c` that place a point.
const PLACE: &str = "
fn window_place(g: f32, size: f32, corners: bool) -> f32 {
    if (corners) { return (g + 1.0) * ((size - 1.0) * 0.5); }
    return (g + 1.0) * (size * 0.5) - 0.5;
}
fn window_clip(v: f32, least: f32, most: f32) -> f32 {
    if (v < least) { return least; }
    if (v > most) { return most; }
    return v;
}
fn window_pad(at: f32, size: f32, pad: u32, corners: bool) -> f32 {
    var v = at;
    if (pad == 0u) { return v; }
    if (pad == 2u) {
        let least = select(-0.5, 0.0, corners); let span = select(size, size - 1.0, corners);
        if (span <= 0.0) { return window_clip(v, 0.0, 0.0); }
        let far = abs(window_clip(v, -4194304.0, 4194304.0) - least);
        let flips = floor(far / span); let extra = far - flips * span;
        v = select(span - extra + least, extra + least, floor(flips * 0.5) * 2.0 == flips);
    }
    return window_clip(v, 0.0, size - 1.0);
}
fn window_finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }
";

/// Where the point of element `i` falls.
const POINT: &str = "
        let h = param(0u); let w = param(1u); let n = param(3u); let how = param(4u) - 1u;
        let pad = how / 2u % 3u; let corners = how >= 6u;
        let q = 2u * (i / n / param(2u) * n + i % n);
        let base = i / n * h * w;
        var y = window_place(b[q + 1u], f32(h), corners); var x = window_place(b[q], f32(w), corners);
        var sum = 0.0;";

fn placed(name: &str, cpu: Host, functions: &str, body: &str) -> Kernel {
    let mut kernel = make(name, cpu, "f32", &["f32"; 2], &format!("{POINT}{body}"));
    kernel.wgsl.as_mut().unwrap().functions = format!("{PLACE}{functions}");
    kernel
}

/// Images `[n, c, h, w]` at the points of a grid `[n, points, 2]`, the nearest element or bilinearly:
/// `[n, c, points]`. Parameters `[h, w, c, points, way]`.
pub(crate) fn grid() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        placed("window_grid", grid_on_host, "", "
        y = window_pad(y, f32(h), pad, corners); x = window_pad(x, f32(w), pad, corners);
        if (window_finite(y) && window_finite(x)) {
            if (how % 2u == 0u) {
                y = round(y); x = round(x);
                if (y >= 0.0 && y < f32(h) && x >= 0.0 && x < f32(w)) { sum = a[base + u32(y) * w + u32(x)]; }
            } else if (y > -1.0 && y < f32(h) && x > -1.0 && x < f32(w)) {
                let fy = floor(y); let fx = floor(x);
                let ty = y - fy; let tx = x - fx;
                let y0 = i32(fy); let x0 = i32(fx);
                let up = y0 >= 0; let down = y0 + 1 < i32(h); let left = x0 >= 0; let right = x0 + 1 < i32(w);
                let at = i32(base) + y0 * i32(w) + x0;
                if (up && left) { sum += a[at] * ((1.0 - ty) * (1.0 - tx)); }
                if (up && right) { sum += a[at + 1] * ((1.0 - ty) * tx); }
                if (down && left) { sum += a[at + i32(w)] * (ty * (1.0 - tx)); }
                if (down && right) { sum += a[at + i32(w) + 1] * (ty * tx); }
            }
        }
        o[i] = sum;")
    })
}

/// What each point of a grid `[n, points, 2]` reads of its image in [`grid`], for the way back: the rows of
/// `[n * h * w, c]` or, if `weights`, how much of them. `[taps, n * points]`, with 1 tap for the nearest
/// element and 4 bilinearly. Those out of the image go to a row of their own after all others: in one of
/// the image, whoever adds it up would keep the rest waiting.
/// Parameters `[h, w, n * points, points, way, 1 or, for weights, 2]`.
pub(crate) fn taps() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| Kernel {
        name: "window_taps".into(),
        c: Some(SOURCE.into()),
        ptx: Some(PTX.into()),
        wgsl: Some(Wgsl {
            output: "u32".into(),
            inputs: vec!["f32".into()],
            functions: PLACE.into(),
            body: "
        let h = param(0u); let w = param(1u); let how = param(4u) - 1u;
        let pad = how / 2u % 3u; let corners = how >= 6u; let linear = how % 2u == 1u;
        let point = i % param(2u); let tap = i / param(2u);
        let y = window_pad(window_place(a[2u * point + 1u], f32(h), corners), f32(h), pad, corners);
        let x = window_pad(window_place(a[2u * point], f32(w), corners), f32(w), pad, corners);
        let image = point / param(3u);
        var row = param(2u) / param(3u) * h * w; var share = 0.0;
        if (window_finite(y) && window_finite(x)) {
            let fy = select(round(y), floor(y), linear); let fx = select(round(x), floor(x), linear);
            let dy = f32(tap / 2u); let dx = f32(tap % 2u);
            let yy = fy + dy; let xx = fx + dx;
            if (yy >= 0.0 && yy < f32(h) && xx >= 0.0 && xx < f32(w)) {
                row = (image * h + u32(yy)) * w + u32(xx);
                share = 1.0;
                if (linear) {
                    let ty = y - fy; let tx = x - fx;
                    share = select(1.0 - ty, ty, dy == 1.0) * select(1.0 - tx, tx, dx == 1.0);
                }
            }
        }
        o[i] = select(row, bitcast<u32>(share), param(5u) == 2u);"
                .into(),
        }),
        ..Kernel::default()
    })
}

/// [`grid`] with cubic convolution.
pub(crate) fn cubic() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        placed("window_cubic", cubic_on_host, "
fn window_tap(at: f32, size: f32, pad: u32, corners: bool) -> i32 {
    let v = window_pad(at, size, pad, corners);
    if (v >= 0.0 && v < size) { return i32(v); }
    return -1;
}
fn window_near(t: f32) -> f32 { return ((1.25 * t - 2.25) * t) * t + 1.0; }
fn window_far(t: f32) -> f32 { return ((-0.75 * t + 3.75) * t - 6.0) * t + 3.0; }
fn window_weights(t: f32) -> vec4<f32> {
    return vec4<f32>(window_far(t + 1.0), window_near(t), window_near(1.0 - t), window_far(2.0 - t));
}
", "
        // The bits as they were read: one driver takes those of a computed infinity for finite.
        if (window_finite(b[q]) && window_finite(b[q + 1u]) && abs(y) < 3.4e38 && abs(x) < 3.4e38) {
            let top = floor(y); let left = floor(x);
            let down = window_weights(y - top); let across = window_weights(x - left);
            let x0 = window_tap(left - 1.0, f32(w), pad, corners); let x1 = window_tap(left, f32(w), pad, corners);
            let x2 = window_tap(left + 1.0, f32(w), pad, corners); let x3 = window_tap(left + 2.0, f32(w), pad, corners);
            for (var u = 0u; u < 4u; u++) {
                let row = window_tap(top + (f32(u) - 1.0), f32(h), pad, corners);
                if (row < 0) { continue; }
                let line = i32(base + u32(row) * w);
                var part = 0.0;
                if (x0 >= 0) { part += a[line + x0] * across.x; }
                if (x1 >= 0) { part += a[line + x1] * across.y; }
                if (x2 >= 0) { part += a[line + x2] * across.z; }
                if (x3 >= 0) { part += a[line + x3] * across.w; }
                sum += part * down[u];
            }
        }
        o[i] = sum;")
    })
}

/// The grid of the transforms `[n, 2, 3]` for images of `h` by `w`: `[n, h, w, 2]`. Parameters
/// `[h, w, 1 or, with aligned corners, 2]`.
pub(crate) fn affine() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| {
        make("window_affine", affine_on_host, "f32", &["f32"], "
        let h = param(0u); let w = param(1u); let less = param(2u) - 1u;
        let k = i / 2u; let line = k / w;
        var x = 0.0; var y = 0.0;
        if (w > 1u) { x = f32(i32(2u * (k % w)) - i32(w - 1u)) / f32(w - less); }
        if (h > 1u) { y = f32(i32(2u * (line % h)) - i32(h - 1u)) / f32(h - less); }
        let t = line / h * 6u + i % 2u * 3u;
        o[i] = a[t] * x + a[t + 1u] * y + a[t + 2u];")
    })
}

fn affine_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let theta: &[f32] = bytemuck::cast_slice(xs[0]);
    let (h, w, less) = (p[0] as usize, p[1] as usize, p[2] as usize - 1);
    let line = |k: usize, size: usize| match size {
        1 => 0.0,
        _ => (2 * k as i64 - (size as i64 - 1)) as f32 / (size - less) as f32,
    };
    let across: Vec<f32> = (0..w).map(|k| line(k, w)).collect();
    super::cpu::for_rows(out, 2 * w, |s, out| {
        for (i, out) in out.chunks_exact_mut(2 * w).enumerate() {
            let row = s / (2 * w) + i;
            affine_line(&theta[row / h * 6..][..6], line(row % h, h), &across, out);
        }
    });
}

/// A line of [`affine`] at height `y`.
#[inline(always)]
fn affine_loop<const FMA: bool>(t: &[f32], y: f32, across: &[f32], out: &mut [u32]) {
    let (a, b, u, v) = (t[0], t[3], t[1] * y + t[2], t[4] * y + t[5]);
    for (o, &x) in out.as_chunks_mut::<2>().0.iter_mut().zip(across) {
        *o = [(a * x + u).to_bits(), (b * x + v).to_bits()];
    }
}
super::simd::widest_fma!(affine_line, affine_loop, (t: &[f32], y: f32, across: &[f32], out: &mut [u32]));

/// What `native/window.c` calls `window_place` and `window_pad`, for one axis.
#[derive(Clone, Copy)]
struct Place {
    size: f32,
    pad: u32,
    align: bool,
}

impl Place {
    fn at(self, g: f32) -> f32 {
        if self.align { (g + 1.0) * ((self.size - 1.0) * 0.5) } else { (g + 1.0) * (self.size * 0.5) - 0.5 }
    }
    fn padded(self, mut v: f32) -> f32 {
        if self.pad == 0 {
            return v;
        }
        if self.pad == 2 {
            let (least, span) = if self.align { (0.0, self.size - 1.0) } else { (-0.5, self.size) };
            if span <= 0.0 {
                return v.clamp(0.0, 0.0);
            }
            let far = (v.clamp(-4194304.0, 4194304.0) - least).abs();
            let flips = (far / span).floor();
            let extra = far - flips * span;
            v = if (flips * 0.5).floor() * 2.0 == flips { extra + least } else { span - extra + least };
        }
        v.clamp(0.0, self.size - 1.0)
    }
    /// The element at `v`, already whole.
    fn element(self, v: f32) -> Option<usize> {
        (v >= 0.0 && v < self.size).then_some(v as usize)
    }
}

/// Rows and columns of the last parameter of [`grid`].
fn places(p: &[u32]) -> [Place; 2] {
    let how = p[4] - 1;
    [p[0], p[1]].map(|size| Place { size: size as f32, pad: how / 2 % 3, align: how >= 6 })
}

const OUT: u32 = u32::MAX;

/// Every plane of `a` read at the points of its image: `value(plane, tap)`, `tap` made once of the
/// `(y, x)` of each point.
fn planes<T: Send + Sync>(
    grid: &[f32],
    p: &[u32],
    out: &mut [u32],
    a: &[f32],
    tap: impl Fn(f32, f32) -> T + Sync,
    value: impl Fn(&[f32], &T) -> f32 + Sync,
) {
    let [h, w, c, n] = [0, 1, 2, 3].map(|k| p[k] as usize);
    let points = grid[..2 * (out.len() / c)].as_chunks::<2>().0;
    let taps: Vec<T> = points.par_iter().with_min_len(1 << 12).map(|&[x, y]| tap(y, x)).collect();
    out.par_chunks_mut(n).enumerate().for_each(|(plane, out)| {
        let img = &a[plane * h * w..][..h * w];
        for (o, tap) in out.iter_mut().zip(&taps[plane / c * n..][..n]) {
            *o = value(img, tap).to_bits();
        }
    });
}

fn grid_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [a, grid]: [&[f32]; 2] = [0, 1].map(|k| bytemuck::cast_slice(xs[k]));
    let [down, across] = places(p);
    let (h, w) = (p[0] as usize, p[1] as usize);
    let read = |img: &[f32], k: u32| img.get(k as usize).copied().unwrap_or(0.0);
    if (p[4] - 1).is_multiple_of(2) {
        let tap = |y: f32, x: f32| {
            let at = |place: Place, g: f32| place.element(place.padded(place.at(g)).round_ties_even());
            at(down, y).zip(at(across, x)).map_or(OUT, |(y, x)| (y * w + x) as u32)
        };
        return planes(grid, p, out, a, tap, |img, &k| read(img, k));
    }
    let tap = |y: f32, x: f32| between(down.padded(down.at(y)), across.padded(across.at(x)), h, w);
    planes(grid, p, out, a, tap, |img, (at, weight)| (0..4).fold(0.0, |sum, k| sum + read(img, at[k]) * weight[k]));
}

/// The gradient of the image of [`grid`] from that of the result, `[n, c, points]`, and the grid,
/// with the same parameters. Only for the CPU: several points add to the same pixel.
pub(crate) fn spread() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| Kernel { name: "window_spread".into(), cpu: Some(Arc::new(spread_on_host)), ..Kernel::default() })
}

fn spread_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [g, grid]: [&[f32]; 2] = [0, 1].map(|k| bytemuck::cast_slice(xs[k]));
    let [h, w, c, n] = [0, 1, 2, 3].map(|k| p[k] as usize);
    let [down, across] = places(p);
    let nearest = (p[4] - 1).is_multiple_of(2);
    let tap = |&[x, y]: &[f32; 2]| {
        if !nearest {
            return between(down.padded(down.at(y)), across.padded(across.at(x)), h, w);
        }
        let at = |place: Place, g: f32| place.element(place.padded(place.at(g)).round_ties_even());
        let one = at(down, y).zip(at(across, x)).map_or(OUT, |(y, x)| (y * w + x) as u32);
        ([one, OUT, OUT, OUT], [1.0, 0.0, 0.0, 0.0])
    };
    let points = grid[..2 * (g.len() / c)].as_chunks::<2>().0;
    let taps: Vec<_> = points.par_iter().with_min_len(1 << 12).map(tap).collect();
    let image: &mut [f32] = bytemuck::cast_slice_mut(out);
    super::cpu::for_rows(image, h * w, |s, some| {
        for (i, image) in some.chunks_exact_mut(h * w).enumerate() {
            let plane = s / (h * w) + i;
            image.fill(0.0);
            for (&g, (at, weight)) in g[plane * n..][..n].iter().zip(&taps[plane / c * n..][..n]) {
                for (&k, &weight) in at.iter().zip(weight) {
                    if let Some(v) = image.get_mut(k as usize) {
                        *v += g * weight;
                    }
                }
            }
        }
    });
}

fn cubic_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [a, grid]: [&[f32]; 2] = [0, 1].map(|k| bytemuck::cast_slice(xs[k]));
    let [down, across] = places(p);
    let (h, w) = (p[0] as usize, p[1] as usize);
    // Four elements of an axis and their weights; those outside read the first one, with weight 0.
    let axis = |v: f32, place: Place| {
        let first = v.floor();
        let near = |t: f32| ((1.25 * t - 2.25) * t) * t + 1.0;
        let far = |t: f32| ((-0.75 * t + 3.75) * t - 6.0) * t + 3.0;
        let t = v - first;
        let weights = [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)];
        let mut taps = ([0u32; 4], [0.0f32; 4]);
        for k in 0..4 {
            if let Some(at) = place.element(place.padded(first + (k as f32 - 1.0))) {
                (taps.0[k], taps.1[k]) = (at as u32, weights[k]);
            }
        }
        taps
    };
    let tap = |y: f32, x: f32| {
        let (y, x) = (down.at(y), across.at(x));
        if y.is_finite() && x.is_finite() { (axis(y, down), axis(x, across)) } else { Default::default() }
    };
    planes(grid, p, out, a, tap, |img, ((ys, down), (xs, across))| {
        assert!(img.len() == h * w);
        let mut sum = 0.0;
        for u in 0..4 {
            if down[u] != 0.0 {
                let line = &img[ys[u] as usize * w..][..w];
                let part = |v: usize| if across[v] != 0.0 { line[xs[v] as usize] * across[v] } else { 0.0 };
                sum += (part(0) + part(1) + part(2) + part(3)) * down[u];
            }
        }
        sum
    });
}

/// The neighbours of a point of an image of `h` by `w` read bilinearly, [`OUT`] outside, and their
/// weights.
fn between(y: f32, x: f32, h: usize, w: usize) -> ([u32; 4], [f32; 4]) {
    if !(y > -1.0 && y < h as f32 && x > -1.0 && x < w as f32) {
        return ([OUT; 4], [0.0; 4]);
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
}

fn sample_on_host(xs: &[&[u32]], p: &[u32], out: &mut [u32]) {
    let [a, ys, xs]: [&[f32]; 3] = [0, 1, 2].map(|k| bytemuck::cast_slice(xs[k]));
    let [h, w, c, n] = [0, 1, 2, 3].map(|k| p[k] as usize);
    let points = out.len() / c;
    let taps: Vec<_> =
        ys[..points].par_iter().zip(&xs[..points]).with_min_len(1 << 12).map(|(&y, &x)| between(y, x, h, w)).collect();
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
        "window_max" => Some(max()),
        "window_unpool" => Some(unpool()),
        "window_sample" => Some(sample()),
        "window_weighed" => Some(weighed()),
        "window_boxes" => Some(boxes()),
        "window_rois" => Some(rois()),
        "window_grid" => Some(grid()),
        "window_cubic" => Some(cubic()),
        "window_affine" => Some(affine()),
        "window_taps" => Some(taps()),
        "window_land" => Some(land()),
        _ => None,
    }
}

/// Whether a launch stays inside its buffers, for a server that runs kernels by name.
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let p = |k: usize| params[k] as usize;
    let product = |v: &[usize]| v.iter().try_fold(1usize, |n, &v| n.checked_mul(v));
    let filled = !params.contains(&0) && params.iter().all(|&v| v < 1 << 30);
    if let ("window_rois", &[a, b], 10..) = (name, inputs, params.len()) {
        // The image of each box, the kernel checks.
        let sizes = &params[..7];
        let one = product(&[p(1), p(4), p(5)])?;
        return Some(
            sizes.iter().all(|&v| v > 0 && v < 1 << 30)
                && p(6) <= MOST
                && out.is_multiple_of(one)
                && a >= product(&[p(0), p(1), p(2), p(3)])?
                && b >= product(&[out / one, 4])?
                && params.len() - 9 >= out / one,
        );
    }
    let (name, inputs) = match (name, inputs) {
        // One more input, as long as the coordinates.
        ("window_weighed", &[a, b, c, d]) => ("window_sample", &[a, b, c.min(d)][..]),
        ("window_weighed", _) => return None,
        other => other,
    };
    let a = match (name, inputs, params.len()) {
        ("window_arg" | "window_max", &[a], 12) => a,
        ("window_unpool", &[at, v], 2) => {
            let lines = out / p(1).max(1);
            return Some(filled && out.is_multiple_of(p(1)) && at.min(v) >= product(&[lines, p(0)])?);
        }
        ("window_sample", &[a, b, c], 4) => {
            let line = product(&[p(2), p(3)])?;
            let inside = |images: usize| {
                Some(a >= product(&[images, p(2), p(0), p(1)])? && b.min(c) >= product(&[images, p(3)])?)
            };
            return Some(filled && out.is_multiple_of(line) && inside(out / line)?);
        }
        ("window_grid" | "window_cubic", &[a, b], 5) => {
            let line = product(&[p(2), p(3)])?;
            let inside = |images: usize| {
                Some(a >= product(&[images, p(2), p(0), p(1)])? && b >= product(&[images, p(3), 2])?)
            };
            return Some(filled && p(4) <= 12 && out.is_multiple_of(line) && inside(out / line)?);
        }
        ("window_taps", &[a], 6) => {
            return Some(filled && p(4) <= 12 && out.is_multiple_of(p(2)) && a >= product(&[p(2), 2])?);
        }
        ("window_affine", &[a], 3) => {
            let one = product(&[p(0), p(1), 2])?;
            return Some(filled && p(2) <= 2 && out.is_multiple_of(one) && a >= product(&[out / one, 6])?);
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
