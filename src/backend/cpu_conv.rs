//! Convolutions of any padding on the CPU, with their gradients, by the passes over two axes, and the
//! loops that read and write one pixel of every few.

use super::*;
use crate::backend::simd::widest_fma;

/// Zeros around the planes of an image: before and after its rows and its columns.
type Around = [(usize, usize); 2];

/// The convolution as one over two axes, and the zeros that must be written around the image first,
/// if it has other than the same ones on its four sides. `None` for groups, dilation, three axes or
/// a stride for each axis.
fn plan(c: &Convolution) -> Option<(Conv, Option<Around>)> {
    // An axis of one element takes the stride of the other one.
    let lone = |d: usize| c.size[d] == 1 && c.kernel[d] == 1 && c.padding[d] == (0, 0);
    let stride = if lone(1) { c.stride[2] } else { c.stride[1] };
    let two = lone(0) && c.groups == 1 && c.dilation == [1; 3] && (lone(2) || c.stride[2] == stride);
    if !two || !c.fits() {
        return None;
    }
    let around = [c.padding[1], c.padding[2]];
    let same = around[0].0 == around[0].1 && around[0] == around[1];
    let size = if same { c.size } else { c.padded() };
    let conv = Conv {
        n: c.n,
        c: c.c,
        h: size[1],
        w: size[2],
        out: c.out,
        kh: c.kernel[1],
        kw: c.kernel[2],
        stride,
        padding: if same { around[0].0 } else { 0 },
    };
    Some((conv, (!same).then_some(around)))
}

/// Planes of `h` by `w` with zeros around.
fn grown(x: &[f32], [h, w]: [usize; 2], around: Around) -> Vec<f32> {
    let [(top, bottom), (left, right)] = around;
    let (rows, wide) = (top + h + bottom, left + w + right);
    let mut out = scratch(x.len() / (h * w) * rows * wide);
    for_rows(&mut out, wide, |s, chunk| {
        for (i, o) in chunk.chunks_exact_mut(wide).enumerate() {
            let (plane, y) = ((s / wide + i) / rows, (s / wide + i) % rows);
            if y < top || y >= top + h {
                o.fill(0.0);
                continue;
            }
            o[..left].fill(0.0);
            o[left..left + w].copy_from_slice(&x[(plane * h + y - top) * w..][..w]);
            o[left + w..].fill(0.0);
        }
    });
    out
}

/// The planes of `h` by `w` inside of others with something around.
fn inside(x: &[f32], [h, w]: [usize; 2], around: Around) -> Vec<f32> {
    let [(top, bottom), (left, right)] = around;
    let (rows, wide) = (top + h + bottom, left + w + right);
    let mut out = scratch(x.len() / (rows * wide) * h * w);
    for_rows(&mut out, w, |s, chunk| {
        for (i, o) in chunk.chunks_exact_mut(w).enumerate() {
            let (plane, y) = ((s / w + i) / h, (s / w + i) % h);
            o.copy_from_slice(&x[(plane * rows + top + y) * wide + left..][..w]);
        }
    });
    out
}

/// `a` and `b` as in [`Backend::convolution`].
pub(super) fn convolution(cpu: &Cpu, a: &Buf, b: &Buf, c: &Convolution, pass: Pass) -> Option<Buf> {
    let (conv, around) = plan(c)?;
    let size = [c.size[1], c.size[2]];
    let len = c.n * c.c * size[0] * size[1];
    let image = |x: &Buf| match around {
        Some(around) => buf(grown(&data(x)[..len], size, around)),
        None => x.clone(),
    };
    match pass {
        Pass::Forward => cpu.conv2d(&image(a), b, conv),
        Pass::WeightGrad => cpu.conv2d_weight_grad(a, &image(b), conv),
        Pass::InputGrad => {
            let g = cpu.conv2d_input_grad(a, b, conv)?;
            Some(match around {
                Some(around) => buf(inside(data(&g), size, around)),
                None => g,
            })
        }
    }
}

/// `dst[i] = src[i * step]`.
#[inline(always)]
fn take_every_loop<const FMA: bool>(dst: &mut [f32], src: &[f32], step: usize) {
    let Some(last) = dst.len().checked_sub(1) else { return };
    let src = &src[..last * step + 1];
    if step == 2 {
        // In pairs, which the compiler takes apart in registers.
        dst.iter_mut().zip(src.as_chunks::<2>().0).for_each(|(d, v)| *d = v[0]);
        dst[last] = src[2 * last];
    } else {
        dst.iter_mut().zip(src.iter().step_by(step)).for_each(|(d, &v)| *d = v);
    }
}
widest_fma!(pub(super) take_every, take_every_loop, (dst: &mut [f32], src: &[f32], step: usize));

/// `dst[i * step] += src[i]`, where what is in `dst` came from adding to `0.0`.
#[inline(always)]
fn add_every_loop<const FMA: bool>(dst: &mut [f32], src: &[f32], step: usize) {
    let Some(last) = src.len().checked_sub(1) else { return };
    let dst = &mut dst[..last * step + 1];
    if step == 2 {
        for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            // The sum with 0 changes nothing but -0, which is not there, and makes both alike.
            *d = [d[0] + v, d[1] + 0.0];
        }
        dst[2 * last] += src[last];
    } else {
        dst.iter_mut().step_by(step).zip(src).for_each(|(d, &v)| *d += v);
    }
}
widest_fma!(pub(super) add_every, add_every_loop, (dst: &mut [f32], src: &[f32], step: usize));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_of_every_few() {
        for step in 1..5 {
            for n in [0usize, 1, 2, 5, 33] {
                let src: Vec<f32> = (0..n * step + 1).map(|i| i as f32 + 1.0).collect();
                let mut dst = vec![0.0; n];
                take_every(&mut dst, &src, step);
                assert!(dst.iter().enumerate().all(|(i, &v)| v == src[i * step]), "{step} {n}");
                let mut back = vec![0.0; n * step + 1];
                add_every(&mut back, &dst, step);
                add_every(&mut back, &dst, step);
                let want = |i: usize| if i.is_multiple_of(step) && i / step < n { 2.0 * dst[i / step] } else { 0.0 };
                assert!(back.iter().enumerate().all(|(i, &v)| v == want(i)), "{step} {n}");
            }
        }
    }
}
