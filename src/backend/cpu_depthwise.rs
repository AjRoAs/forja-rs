//! Convolutions with a kernel for each channel over the last two axes, with their gradients: each
//! plane is padded in memory of the thread, and the outputs stay in registers until they are whole.

use super::*;
use crate::backend::simd::widest_fma;

/// Outputs that a loop over the taps computes at once, while they are left.
const MANY: usize = 64;
const LANES: usize = 16;

/// One plane with its padding, `[h, w]`, to `[lh, lw]`.
struct Plane {
    size: [usize; 2],
    windows: [usize; 2],
    stride: [usize; 2],
    /// Where every tap reads, from the first one.
    taps: Vec<usize>,
}

#[inline(always)]
fn fused<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// `N` outputs next to each other, the first of which reads from the start of `x`.
#[inline(always)]
fn block<const FMA: bool, const N: usize>(x: &[f32], w: &[f32], taps: &[usize], step: usize, y: &mut [f32]) {
    let mut sum = [0.0f32; N];
    for (&w, &tap) in w.iter().zip(taps) {
        // A constant step in each arm, for the compiler to load whole registers.
        match step {
            1 => {
                let x: &[f32; N] = x[tap..][..N].try_into().expect("N values");
                for l in 0..N {
                    sum[l] = fused::<FMA>(w, x[l], sum[l]);
                }
            }
            2 => {
                let x = &x[tap..][..2 * N - 1];
                for l in 0..N {
                    sum[l] = fused::<FMA>(w, x[2 * l], sum[l]);
                }
            }
            _ => {
                let x = &x[tap..][..(N - 1) * step + 1];
                for l in 0..N {
                    sum[l] = fused::<FMA>(w, x[l * step], sum[l]);
                }
            }
        }
    }
    y[..N].copy_from_slice(&sum);
}

#[inline(always)]
fn forward<const FMA: bool>(x: &[f32], w: &[f32], y: &mut [f32], p: &Plane) {
    let (lw, step) = (p.windows[1], p.stride[1]);
    for (ly, y) in y.chunks_exact_mut(lw).enumerate() {
        let x = &x[ly * p.stride[0] * p.size[1]..];
        let mut at = 0;
        while lw - at >= MANY {
            block::<FMA, MANY>(&x[at * step..], w, &p.taps, step, &mut y[at..]);
            at += MANY;
        }
        while lw - at >= LANES {
            block::<FMA, LANES>(&x[at * step..], w, &p.taps, step, &mut y[at..]);
            at += LANES;
        }
        if at < lw && lw >= LANES {
            // The last ones again with those before.
            at = lw - LANES;
            block::<FMA, LANES>(&x[at * step..], w, &p.taps, step, &mut y[at..]);
        } else {
            for at in at..lw {
                block::<FMA, 1>(&x[at * step..], w, &p.taps, step, &mut y[at..]);
            }
        }
    }
}
widest_fma!(forward_best, forward, (x: &[f32], w: &[f32], y: &mut [f32], p: &Plane));

/// A plane of zeros around another one, `at` its first row and column.
fn grow(x: &[f32], [h, w]: [usize; 2], out: &mut [f32], [oh, ow]: [usize; 2], [top, left]: [usize; 2]) {
    debug_assert_eq!(out.len(), oh * ow);
    for (y, o) in out.chunks_exact_mut(ow).enumerate() {
        o.fill(0.0);
        if (top..top + h).contains(&y) {
            o[left..left + w].copy_from_slice(&x[(y - top) * w..][..w]);
        }
    }
}

/// `a` and `b` as in [`Backend::convolution`]. `None` for other than one kernel per channel over two
/// axes.
pub(super) fn convolution(a: &[f32], b: &[f32], c: &Convolution, pass: Pass) -> Option<Buf> {
    let windows = c.windows()?;
    let two = c.size[0] == 1 && c.kernel[0] == 1 && c.padding[0] == (0, 0);
    if !two || c.groups != c.c || c.out != c.c || !c.fits() {
        return None;
    }
    let (size, full) = ([c.size[1], c.size[2]], [c.padded()[1], c.padded()[2]]);
    let (plane, wide, l) = (size[0] * size[1], full[0] * full[1], windows[1] * windows[2]);
    let kernel = [c.kernel[1], c.kernel[2]];
    let taps = (0..kernel[0] * kernel[1])
        .map(|t| t / kernel[1] * c.dilation[1] * full[1] + t % kernel[1] * c.dilation[2])
        .collect();
    let p = Plane { size: full, windows: [windows[1], windows[2]], stride: [c.stride[1], c.stride[2]], taps };
    let at = [c.padding[1].0, c.padding[2].0];
    let count = p.taps.len();
    // Of one plane, for the gradients.
    let fold = Fold { n: 1, c: 1, size: [1, full[0], full[1]], kernel: c.kernel, stride: c.stride, dilation: c.dilation };
    match pass {
        Pass::Forward => {}
        Pass::InputGrad => {
            assert!(a.len() >= c.n * c.c * l && b.len() >= c.c * count);
            let mut out = scratch(c.n * c.c * plane);
            for_rows(&mut out, plane, |s, chunk| {
                let mut own = vec![0.0f32; if full == size { 0 } else { wide }];
                for (i, x) in chunk.chunks_exact_mut(plane).enumerate() {
                    let k = s / plane + i;
                    let (g, w) = (&a[k * l..][..l], &b[k % c.c * count..][..count]);
                    if full == size {
                        fused::dw_input_best(g, w, x, &fold);
                        continue;
                    }
                    fused::dw_input_best(g, w, &mut own, &fold);
                    for (y, x) in x.chunks_exact_mut(size[1]).enumerate() {
                        x.copy_from_slice(&own[(at[0] + y) * full[1] + at[1]..][..size[1]]);
                    }
                }
            });
            return Some(buf(out));
        }
        Pass::WeightGrad => {
            assert!(a.len() >= c.n * c.c * l && b.len() >= c.n * c.c * plane);
            let mut out = scratch(c.c * count);
            let task = |(channel, out): (usize, &mut [f32])| {
                let mut own = vec![0.0f32; if full == size { 0 } else { wide }];
                let mut one = vec![0.0f32; count];
                out.fill(0.0);
                for i in 0..c.n {
                    let k = i * c.c + channel;
                    let mut x = &b[k * plane..][..plane];
                    if full != size {
                        grow(x, size, &mut own, full, at);
                        x = &own;
                    }
                    fused::dw_weight_best(&a[k * l..][..l], x, &mut one, &fold, 0);
                    out.iter_mut().zip(&one).for_each(|(o, &v)| *o += v);
                }
            };
            if c.n * c.c * l * count >= PAR {
                out.par_chunks_mut(count).enumerate().for_each(task);
            } else {
                out.chunks_mut(count).enumerate().for_each(task);
            }
            return Some(buf(out));
        }
    }
    assert!(a.len() >= c.n * c.c * plane && b.len() >= c.c * count);
    let mut out = scratch(c.n * c.c * l);
    for_rows(&mut out, l, |s, chunk| {
        let mut own = vec![0.0f32; if full == size { 0 } else { wide }];
        for (i, y) in chunk.chunks_exact_mut(l).enumerate() {
            let k = s / l + i;
            let mut x = &a[k * plane..][..plane];
            if full != size {
                grow(x, size, &mut own, full, at);
                x = &own;
            }
            forward_best(x, &b[k % c.c * count..][..count], y, &p);
        }
    });
    Some(buf(out))
}
