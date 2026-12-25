//! Rows normalized with their scale and shift on the CPU, a few of them at a time: in `F32`, and in
//! the narrow types, whose rows are opened next to each other.

use super::*;
use crate::backend::simd::widest_fma;
use crate::backend::{NormKind, RowNorm};
use half::{bf16, f16, slice::HalfFloatSliceExt};

/// Sum of `$f` over a slice in 4 registers.
macro_rules! total {
    ($x:expr, |$v:ident| $f:expr) => {{
        if $x.len() < 32 {
            // Adding up the lanes would take longer than this.
            let mut sum = 0.0f32;
            for &$v in $x.iter() {
                sum += $f;
            }
            sum
        } else {
        let mut lanes = [0.0f32; 64];
        let (blocks, rest) = $x.as_chunks::<64>();
        for block in blocks {
            for i in 0..64 {
                let $v = block[i];
                lanes[i] += $f;
            }
        }
        for (i, &$v) in rest.iter().enumerate() {
            lanes[i] += $f;
        }
        let mut width = 32;
        while width > 0 {
            for i in 0..width {
                lanes[i] += lanes[i + width];
            }
            width /= 2;
        }
        lanes[0]
        }
    }};
}

/// One row: `(x - mean) / sqrt(var + eps)`, or without the mean, times `scale` plus `shift`. Those
/// have a number per channel, and element `e` of the row belongs to channel
/// `(first + e) / inner % channels`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn row_of<const FMA: bool>(
    rms: bool,
    x: &[f32],
    out: &mut [f32],
    eps: f32,
    scale: &[f32],
    shift: &[f32],
    inner: usize,
    first: usize,
) {
    let n = x.len() as f32;
    let mean = if rms { 0.0 } else { total!(x, |v| v) / n };
    let r = 1.0 / (total!(x, |v| (v - mean) * (v - mean)) / n + eps).sqrt();
    if inner == 1 && scale.len() == x.len() && first.is_multiple_of(x.len()) {
        if shift.is_empty() {
            for ((o, &v), &w) in out.iter_mut().zip(x).zip(scale) {
                *o = (v - mean) * r * w;
            }
        } else {
            for (((o, &v), &w), &b) in out.iter_mut().zip(x).zip(scale).zip(shift) {
                *o = (v - mean) * r * w + b;
            }
        }
        return;
    }
    if scale.is_empty() {
        for (o, &v) in out.iter_mut().zip(x) {
            *o = (v - mean) * r + if shift.is_empty() { 0.0 } else { shift[0] };
        }
        return;
    }
    let mut e = 0;
    while e < x.len() {
        let at = first + e;
        let len = (inner - at % inner).min(x.len() - e);
        let c = at / inner % scale.len();
        let (w, b) = (r * scale[c], if shift.is_empty() { 0.0 } else { shift[c] });
        for (o, &v) in out[e..e + len].iter_mut().zip(&x[e..e + len]) {
            *o = (v - mean) * w + b;
        }
        e += len;
    }
}
widest_fma!(row_best, row_of, (
    rms: bool, x: &[f32], out: &mut [f32], eps: f32, scale: &[f32], shift: &[f32], inner: usize, first: usize
));

pub(super) fn normalize_scaled(a: &[f32], rows: usize, n: usize, eps: f32, s: Scaling) -> Buf {
    let a = &a[..rows * n];
    let scale = &data(s.scale)[..s.channels];
    let shift = s.shift.map_or(&[][..], |b| &data(b)[..s.channels]);
    let mut out = scratch(a.len());
    for_rows(&mut out, n, |at, c| {
        for (k, o) in c.chunks_exact_mut(n).enumerate() {
            let first = at + k * n;
            row_best(false, &a[first..first + n], o, eps, scale, shift, s.inner, first);
        }
    });
    buf(out)
}

fn narrow<T: Pod + Send + Sync + Copy>(
    a: &[T],
    s: &RowNorm,
    open: impl Fn(&[T], &mut [f32]) + Sync,
    close: impl Fn(&[f32], &mut [T]) + Sync,
) -> Buf {
    let n = s.n;
    let weight = |b: Option<&Buf>| -> Vec<f32> {
        let Some(b) = b else { return Vec::new() };
        if s.weights == DType::F32 {
            return data(b)[..n].to_vec();
        }
        let mut wide = vec![0.0; n];
        open(&bytemuck::cast_slice::<u32, T>(view::<u32>(b))[..n], &mut wide);
        wide
    };
    let (scale, shift) = (weight(s.scale), weight(s.shift));
    typed((s.rows * n).div_ceil(2), |words: &mut [u32]| {
        if let Some(last) = words.last_mut() {
            *last = 0;
        }
        let out = &mut bytemuck::cast_slice_mut::<u32, T>(words)[..s.rows * n];
        for_rows(out, n, |at, c| {
            let (mut x, mut y) = (vec![0.0f32; n], vec![0.0f32; n]);
            for (k, o) in c.chunks_exact_mut(n).enumerate() {
                open(&a[at + k * n..][..n], &mut x);
                match s.kind {
                    NormKind::Layer => row_best(false, &x, &mut y, s.eps, &scale, &shift, 1, 0),
                    NormKind::Rms => row_best(true, &x, &mut y, s.eps, &scale, &shift, 1, 0),
                    NormKind::Softmax => softmax_best(&x, &mut y, n, 1, false),
                    NormKind::LogSoftmax => softmax_best(&x, &mut y, n, 1, true),
                }
                close(&y, o);
            }
        });
    })
}

pub(super) fn norm_rows(a: &Buf, s: &RowNorm) -> Option<Buf> {
    let len = s.rows * s.n;
    if len == 0 {
        return None;
    }
    match s.ty {
        DType::F16 => Some(narrow::<f16>(
            &view(a)[..len],
            s,
            |x, y| x.convert_to_f32_slice(y),
            |x, y| y.convert_from_f32_slice(x),
        )),
        DType::BF16 => Some(narrow::<bf16>(
            &view(a)[..len],
            s,
            |x, y| x.convert_to_f32_slice(y),
            |x, y| y.convert_from_f32_slice(x),
        )),
        _ => None,
    }
}

#[inline(always)]
fn affine_of<const FMA: bool>(x: &[f32], out: &mut [f32], mean: f32, scale: f32, shift: f32) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v - mean) * scale + shift;
    }
}
widest_fma!(affine_best, affine_of, (x: &[f32], out: &mut [f32], mean: f32, scale: f32, shift: f32));

/// `(x - mean) * scale + shift` with those three per channel. Parameters: elements of a channel next
/// to each other, and channels. Only for the CPU: devices that fuse operations do not need it.
pub(crate) fn channel_affine() -> &'static Kernel {
    static K: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    K.get_or_init(|| Kernel {
        name: "channel_affine".into(),
        cpu: Some(Arc::new(|inputs: &[&[u32]], p: &[u32], out: &mut [u32]| {
            let [x, mean, scale, shift]: [&[f32]; 4] = std::array::from_fn(|i| bytemuck::cast_slice(inputs[i]));
            let (inner, channels) = (p[0] as usize, p[1] as usize);
            let out: &mut [f32] = bytemuck::cast_slice_mut(out);
            for_rows(out, inner, |at, o| {
                for (k, o) in o.chunks_exact_mut(inner).enumerate() {
                    let first = at + k * inner;
                    let c = first / inner % channels;
                    affine_best(&x[first..first + inner], o, mean[c], scale[c], shift[c]);
                }
            });
        })),
        ..Kernel::default()
    })
}
