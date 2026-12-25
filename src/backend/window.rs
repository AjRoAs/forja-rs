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

/// The kernel of this family with this name.
pub(crate) fn named(name: &str) -> Option<&'static Kernel> {
    (name == "window_arg").then(arg)
}

/// Whether a launch stays inside its buffers, for a server that runs kernels by name.
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let (&[a], "window_arg", 12) = (inputs, name, params.len()) else {
        return None;
    };
    let small = params.iter().all(|&v| v < 1 << 28);
    let positive = params[..8].iter().chain(&params[10..]).all(|&v| v > 0);
    let windows = (params[10] as usize).checked_mul(params[11] as usize)?;
    let plane = (params[0] as usize).checked_mul(params[1] as usize)?;
    let taps = u64::from(params[2]) * u64::from(params[3]);
    Some(small && positive && taps < 1 << 24 && out.is_multiple_of(windows) && a >= (out / windows).checked_mul(plane)?)
}
