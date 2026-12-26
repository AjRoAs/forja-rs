//! [`Small`] operations on the CPU, a block of elements at a time: widened, computed and rounded while
//! they are in the first cache.

use super::curve::{BLOCK, curve_best, for_blocks, slope_best, to_half, unary_best};
use super::*;
use crate::backend::halves::Small;
use crate::backend::simd::widest_fma;

#[inline(always)]
fn brain_wide<const F: bool>(x: &[u16], out: &mut [f32]) {
    for (o, &h) in out.iter_mut().zip(x) {
        *o = f32::from_bits(u32::from(h) << 16);
    }
}
widest_fma!(brain_wide_best, brain_wide, (x: &[u16], out: &mut [f32]));

/// To the nearest, ties to even.
#[inline(always)]
fn brain_round<const F: bool>(x: &[f32], out: &mut [u16]) {
    for (o, v) in out.iter_mut().zip(x) {
        let b = v.to_bits();
        let near = b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16;
        let nan = ((b >> 16) & 0x8000) | 0x7fc0;
        *o = if v.is_nan() { nan } else { near } as u16;
    }
}
widest_fma!(brain_round_best, brain_round, (x: &[f32], out: &mut [u16]));

#[inline(always)]
fn two_row<const F: bool>(op: Binary, x: &[f32], y: &[f32], out: &mut [f32]) {
    macro_rules! each {
        (|$a:ident, $b:ident| $e:expr) => {
            for ((o, &$a), &$b) in out.iter_mut().zip(x).zip(y) {
                *o = $e;
            }
        };
    }
    match op {
        Binary::Add => each!(|a, b| a + b),
        Binary::Sub => each!(|a, b| a - b),
        Binary::Mul => each!(|a, b| a * b),
        Binary::Div => each!(|a, b| a / b),
        Binary::Max => each!(|a, b| if (a > b) | a.is_nan() { a } else { b }),
        Binary::Min => each!(|a, b| if (a < b) | a.is_nan() { a } else { b }),
        _ => unreachable!("{op:?} is not in `Small::TWO`"),
    }
}
widest_fma!(two_best, two_row, (op: Binary, x: &[f32], y: &[f32], out: &mut [f32]));

/// `f16` in `f32`. `half` does 8 at a time and asks each time what the CPU has.
pub(super) fn open_f16(x: &[f16], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f")]
        fn wide(x: &[[f16; 16]], out: &mut [[f32; 16]]) {
            use std::arch::x86_64::*;
            for (o, x) in out.iter_mut().zip(x) {
                // SAFETY: both have 16 elements, and neither needs an alignment.
                unsafe { _mm512_storeu_ps(o.as_mut_ptr(), _mm512_cvtph_ps(_mm256_loadu_si256(x.as_ptr().cast()))) };
            }
        }
        if is_x86_feature_detected!("avx512f") {
            assert_eq!(x.len(), out.len());
            let ((x, rest), (out, last)) = (x.as_chunks(), out.as_chunks_mut());
            // SAFETY: the CPU has the instruction set.
            unsafe { wide(x, out) };
            return rest.convert_to_f32_slice(last);
        }
    }
    x.convert_to_f32_slice(out)
}
pub(super) fn open_bf16(x: &[bf16], out: &mut [f32]) {
    brain_wide_best(bytemuck::cast_slice(x), out)
}

pub(super) fn round_bf16(x: &[f32], out: &mut [bf16]) {
    brain_round_best(x, bytemuck::cast_slice_mut(out))
}

pub(super) fn widen(ty: DType, x: &[u16], out: &mut [f32]) {
    if ty == DType::F16 { open_f16(bytemuck::cast_slice(x), out) } else { brain_wide_best(x, out) }
}

/// The other way, to the nearest and ties to even.
pub(super) fn narrow(ty: DType, x: &[f32], out: &mut [u16]) {
    if ty == DType::F16 { to_half(x, bytemuck::cast_slice_mut(out)) } else { brain_round_best(x, out) }
}

/// `f` of a block and of the same block of `y`. On its own, so that functions of one tensor do not clear
/// the room for a second one in each block.
#[inline(never)]
fn with_second(f: Small, ty: DType, a: &[f32], y: &[u16], out: &mut [f32]) {
    let mut b = [0.0f32; BLOCK];
    let b = &mut b[..a.len()];
    widen(ty, y, b);
    match f {
        Small::Binary(op) => two_best(op, a, b, out),
        Small::Curve(slope) => slope_best(slope, a, b, out),
        Small::Unary(op) => unreachable!("{op:?} takes one tensor"),
    }
}

pub(super) fn halves(f: Small, ty: DType, x: &Buf, y: Option<&Buf>, len: usize) -> Buf {
    let x = &view::<u16>(x)[..len];
    let y = y.map(|y| &view::<u16>(y)[..len]);
    typed(len.div_ceil(2), |words: &mut [u32]| {
        if let Some(last) = words.last_mut() {
            *last = 0;
        }
        let out = &mut bytemuck::cast_slice_mut::<u32, u16>(words)[..len];
        for_blocks(out, 1, |s, out| {
            let n = out.len();
            let (mut a, mut c) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
            let (a, c) = (&mut a[..n], &mut c[..n]);
            widen(ty, &x[s..s + n], a);
            match (f, y) {
                (_, Some(y)) => with_second(f, ty, a, &y[s..s + n], c),
                (Small::Unary(op), None) => unary_best(op, a, c),
                (Small::Curve(bent), None) => curve_best(bent, a, c),
                (Small::Binary(op), None) => unreachable!("{op:?} takes two tensors"),
            }
            if ty == DType::F16 {
                to_half(c, bytemuck::cast_slice_mut(out))
            } else {
                brain_round_best(c, out)
            }
        })
    })
}
