//! Fused CPU kernels: normalization of rows and depthwise convolution with its gradients.

use super::*;

/// `$best(args)` runs `$f` compiled for AVX-512 or AVX2 when the CPU has them: the compiler only
/// vectorizes for instruction sets it is told about.
macro_rules! widest {
    ($vis:vis $best:ident, $f:ident, ($($a:ident: $t:ty),*)) => {
        $vis fn $best($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f")]
                fn wide($($a: $t),*) {
                    $f($($a),*)
                }
                #[target_feature(enable = "avx2,fma")]
                fn narrow($($a: $t),*) {
                    $f($($a),*)
                }
                if is_x86_feature_detected!("avx512f") {
                    // SAFETY: the CPU has the instruction set.
                    return unsafe { wide($($a),*) };
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: as above.
                    return unsafe { narrow($($a),*) };
                }
            }
            $f($($a),*)
        }
    };
}

/// Sum of `f` over `x`, in 16 lanes so that it vectorizes.
#[inline(always)]
fn sum_of(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0.0f32; 16];
    let (xs, tail) = x.as_chunks::<16>();
    for c in xs {
        for i in 0..16 {
            lanes[i] += f(c[i]);
        }
    }
    lanes.iter().sum::<f32>() + tail.iter().map(|&v| f(v)).sum::<f32>()
}

/// Rows of `n` minus their mean, over the square root of their biased variance plus `eps`. Two
/// passes over the row, as the composed form: subtracting the mean first keeps the variance exact
/// when the mean is large.
#[inline(always)]
fn normalize_rows(x: &[f32], out: &mut [f32], n: usize, eps: f32) {
    for (x, out) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let mean = sum_of(x, |v| v) / n as f32;
        let var = sum_of(x, |v| (v - mean) * (v - mean)) / n as f32;
        let r = 1.0 / (var + eps).sqrt();
        for (o, &v) in out.iter_mut().zip(x) {
            *o = (v - mean) * r;
        }
    }
}
widest!(normalize_best, normalize_rows, (x: &[f32], out: &mut [f32], n: usize, eps: f32));

pub(super) fn normalize(a: &[f32], rows: usize, n: usize, eps: f32) -> Buf {
    let a = &a[..rows * n];
    let mut out = scratch(a.len());
    if n > 0 {
        for_rows(&mut out, n, |s, c| {
            normalize_best(&a[s..s + c.len()], c, n, eps)
        });
    }
    buf(out)
}

/// `dst[t] += w * src[t * step]` for every `t` of `dst`.
#[inline(always)]
fn axpy(dst: &mut [f32], w: f32, src: &[f32], step: usize) {
    if step == 1 {
        let len = dst.len();
        for (d, &s) in dst.iter_mut().zip(&src[..len]) {
            *d += w * s;
        }
    } else {
        for (t, d) in dst.iter_mut().enumerate() {
            *d += w * src[t * step];
        }
    }
}

/// Calls `f(output row, first input element of the tap, tap)` for every row along the last axis
/// of the windows and every tap of the kernel.
#[inline(always)]
fn each_tap(f: &Fold, mut visit: impl FnMut(usize, usize, usize)) {
    let ([_, s1, s2], [k0, k1, k2], [_, l1, _]) = (f.size, f.kernel, f.windows());
    let (st, dl) = (f.stride, f.dilation);
    for a in 0..f.windows()[0] {
        for b in 0..l1 {
            for i in 0..k0 {
                for j in 0..k1 {
                    let base = ((a * st[0] + i * dl[0]) * s1 + b * st[1] + j * dl[1]) * s2;
                    for k in 0..k2 {
                        visit(a * l1 + b, base + k * dl[2], (i * k1 + j) * k2 + k);
                    }
                }
            }
        }
    }
}

/// One plane: `y[o] = sum_k w[k] x[o * stride + k * dilation]`.
#[inline(always)]
fn dw_forward(x: &[f32], w: &[f32], y: &mut [f32], f: &Fold) {
    let l2 = f.windows()[2];
    y.fill(0.0);
    each_tap(f, |row, at, tap| {
        axpy(&mut y[row * l2..][..l2], w[tap], &x[at..], f.stride[2])
    });
}
widest!(dw_forward_best, dw_forward, (x: &[f32], w: &[f32], y: &mut [f32], f: &Fold));

/// One plane of the input gradient: every output gradient added back to the elements it read.
#[inline(always)]
fn dw_input(g: &[f32], w: &[f32], gx: &mut [f32], f: &Fold) {
    let (l2, s) = (f.windows()[2], f.stride[2]);
    gx.fill(0.0);
    each_tap(f, |row, at, tap| {
        let (g, w) = (&g[row * l2..][..l2], w[tap]);
        if s == 1 {
            for (d, &v) in gx[at..at + l2].iter_mut().zip(g) {
                *d += w * v;
            }
        } else {
            for (t, &v) in g.iter().enumerate() {
                gx[at + t * s] += w * v;
            }
        }
    });
}
widest!(pub(super) dw_input_best, dw_input, (g: &[f32], w: &[f32], gx: &mut [f32], f: &Fold));

/// The kernel gradient of one channel, summed over the images: `planes` yields the output
/// gradient and the input of each image.
#[inline(always)]
fn dw_weight(g: &[f32], x: &[f32], gw: &mut [f32], f: &Fold, channel: usize) {
    let (l2, s) = (f.windows()[2], f.stride[2]);
    let (plane, out_plane): (usize, usize) =
        (f.size.iter().product(), f.windows().iter().product());
    gw.fill(0.0);
    for img in 0..f.n {
        let p = img * f.c + channel;
        let (x, g) = (&x[p * plane..][..plane], &g[p * out_plane..][..out_plane]);
        each_tap(f, |row, at, tap| {
            let g = &g[row * l2..][..l2];
            gw[tap] += if s == 1 {
                let x = &x[at..at + l2];
                let mut lanes = [0.0f32; 16];
                let (gs, gt) = g.as_chunks::<16>();
                let (xs, xt) = x.as_chunks::<16>();
                for (a, b) in gs.iter().zip(xs) {
                    for i in 0..16 {
                        lanes[i] += a[i] * b[i];
                    }
                }
                lanes.iter().sum::<f32>() + gt.iter().zip(xt).map(|(a, b)| a * b).sum::<f32>()
            } else {
                g.iter().enumerate().map(|(t, &v)| v * x[at + t * s]).sum()
            };
        });
    }
}
widest!(pub(super) dw_weight_best, dw_weight, (g: &[f32], x: &[f32], gw: &mut [f32], f: &Fold, channel: usize));

pub(super) fn lstm_cell(
    gates: &[f32],
    c: &[f32],
    peephole: Option<&[f32]>,
    batch: usize,
    hidden: usize,
) -> Buf {
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut out = scratch(batch * 2 * hidden);
    for (b, row) in out.chunks_exact_mut(2 * hidden).enumerate() {
        let (z, c) = (
            &gates[b * 4 * hidden..][..4 * hidden],
            &c[b * hidden..][..hidden],
        );
        let (h_out, c_out) = row.split_at_mut(hidden);
        for j in 0..hidden {
            let p = |k: usize| peephole.map_or(0.0, |p| p[k * hidden + j]);
            let i = sigmoid(z[j] + p(0) * c[j]);
            let f = sigmoid(z[hidden + j] + p(1) * c[j]);
            let g = z[2 * hidden + j].tanh();
            let cn = f * c[j] + i * g;
            let o = sigmoid(z[3 * hidden + j] + p(2) * cn);
            h_out[j] = o * cn.tanh();
            c_out[j] = cn;
        }
    }
    buf(out)
}

pub(super) fn depthwise(a: &[f32], b: &[f32], f: Fold, pass: Pass) -> Buf {
    let (plane, out_plane): (usize, usize) =
        (f.size.iter().product(), f.windows().iter().product());
    let taps: usize = f.kernel.iter().product();
    let planes = f.n * f.c;
    match pass {
        Pass::Forward | Pass::InputGrad => {
            let (from, to) = if pass == Pass::Forward {
                (plane, out_plane)
            } else {
                (out_plane, plane)
            };
            let mut out = scratch(planes * to);
            if to > 0 {
                for_rows(&mut out, to, |s, chunk| {
                    for (i, o) in chunk.chunks_exact_mut(to).enumerate() {
                        let p = s / to + i;
                        let (a, w) = (&a[p * from..][..from], &b[p % f.c * taps..][..taps]);
                        if pass == Pass::Forward {
                            dw_forward_best(a, w, o, &f);
                        } else {
                            dw_input_best(a, w, o, &f);
                        }
                    }
                });
            }
            buf(out)
        }
        Pass::WeightGrad => {
            let mut out = scratch(f.c * taps);
            let each = |(ch, gw): (usize, &mut [f32])| dw_weight_best(a, b, gw, &f, ch);
            if planes * out_plane * taps >= PAR && taps > 0 {
                out.par_chunks_mut(taps).enumerate().for_each(each);
            } else if taps > 0 {
                out.chunks_mut(taps).enumerate().for_each(each);
            }
            buf(out)
        }
    }
}
