//! [`Backend::compare`] and [`Backend::choose`] on the CPU.

use super::curve::{for_blocks, strided};
use super::*;
use crate::backend::choice::Relation;
use crate::backend::simd::widest_fma;

/// One condition for a whole block, with an operand of a single element repeated.
macro_rules! each {
    ($x:ident, $ix:ident, $y:ident, $iy:ident, $out:ident, |$v:ident, $w:ident| $e:expr) => {
        match ($ix, $iy) {
            (1, 1) => $out
                .iter_mut()
                .zip($x)
                .zip($y)
                .for_each(|((o, &$v), &$w)| *o = u8::from($e)),
            (1, 0) => {
                let $w = $y[0];
                $out.iter_mut()
                    .zip($x)
                    .for_each(|(o, &$v)| *o = u8::from($e))
            }
            (0, 1) => {
                let $v = $x[0];
                $out.iter_mut()
                    .zip($y)
                    .for_each(|(o, &$w)| *o = u8::from($e))
            }
            _ => $out.iter_mut().enumerate().for_each(|(j, o)| {
                let ($v, $w) = ($x[j * $ix], $y[j * $iy]);
                *o = u8::from($e)
            }),
        }
    };
}

#[inline(always)]
fn holds<T: Copy + PartialOrd>(
    how: Relation,
    x: &[T],
    ix: usize,
    y: &[T],
    iy: usize,
    out: &mut [u8],
) {
    match how {
        Relation::Eq => each!(x, ix, y, iy, out, |v, w| v == w),
        Relation::Ne => each!(x, ix, y, iy, out, |v, w| v != w),
        Relation::Lt => each!(x, ix, y, iy, out, |v, w| v < w),
        Relation::Le => each!(x, ix, y, iy, out, |v, w| v <= w),
    }
}
#[inline(always)]
fn floats<const FMA: bool>(
    how: Relation,
    x: &[f32],
    ix: usize,
    y: &[f32],
    iy: usize,
    out: &mut [u8],
) {
    holds(how, x, ix, y, iy, out)
}
#[inline(always)]
fn integers<const FMA: bool>(
    how: Relation,
    x: &[i32],
    ix: usize,
    y: &[i32],
    iy: usize,
    out: &mut [u8],
) {
    holds(how, x, ix, y, iy, out)
}
widest_fma!(floats_best, floats, (how: Relation, x: &[f32], ix: usize, y: &[f32], iy: usize, out: &mut [u8]));
widest_fma!(integers_best, integers, (how: Relation, x: &[i32], ix: usize, y: &[i32], iy: usize, out: &mut [u8]));

pub(super) fn compare(
    ty: DType,
    how: Relation,
    [a, b]: [&Buf; 2],
    shape: &[usize],
    sa: &[usize],
    sb: &[usize],
) -> Buf {
    let len: usize = shape.iter().product();
    typed(len.div_ceil(4), |words: &mut [u32]| {
        if let Some(last) = words.last_mut() {
            *last = 0;
        }
        let out: &mut [u8] = &mut bytemuck::cast_slice_mut(words)[..len];
        if ty == DType::F32 {
            strided(data(a), data(b), out, shape, sa, sb, |x, ix, y, iy, o| {
                floats_best(how, x, ix, y, iy, o)
            });
        } else {
            strided(view(a), view(b), out, shape, sa, sb, |x, ix, y, iy, o| {
                integers_best(how, x, ix, y, iy, o)
            });
        }
    })
}

/// `steps` are those of the three operands.
#[inline(always)]
fn pick<const FMA: bool>(c: &[u8], a: &[u32], b: &[u32], steps: [usize; 3], out: &mut [u32]) {
    let take = |c: u8, a: u32, b: u32| if c != 0 { a } else { b };
    match steps {
        [1, 1, 1] => {
            (out.iter_mut().zip(c).zip(a).zip(b)).for_each(|(((o, &c), &a), &b)| *o = take(c, a, b))
        }
        [1, 0, 1] => {
            let a = a[0];
            (out.iter_mut().zip(c).zip(b)).for_each(|((o, &c), &b)| *o = take(c, a, b))
        }
        [1, 1, 0] => {
            let b = b[0];
            (out.iter_mut().zip(c).zip(a)).for_each(|((o, &c), &a)| *o = take(c, a, b))
        }
        [ic, ia, ib] => (out.iter_mut().enumerate())
            .for_each(|(j, o)| *o = take(c[j * ic], a[j * ia], b[j * ib])),
    }
}
widest_fma!(pick_best, pick, (c: &[u8], a: &[u32], b: &[u32], steps: [usize; 3], out: &mut [u32]));

pub(super) fn choose(c: &Buf, [a, b]: [&Buf; 2], shape: &[usize], strides: [&[usize]; 3]) -> Buf {
    let (c, a, b) = (view::<u8>(c), view::<u32>(a), view::<u32>(b));
    let (sizes, strides) = collapse(shape, strides);
    let last = sizes.len() - 1;
    let row = if last == 0 { 1 } else { sizes[last] };
    let steps = [0, 1, 2].map(|k| strides[k][last]);
    typed(shape.iter().product(), |out: &mut [u32]| {
        for_blocks(out, row, |s, o| {
            let (r, at) = if last == 0 {
                (0, s)
            } else {
                (s / row, s % row)
            };
            let from = [0, 1, 2]
                .map(|k| row_offset(r, &sizes[..last], &strides[k][..last]) + at * steps[k]);
            pick_best(&c[from[0]..], &a[from[1]..], &b[from[2]..], steps, o);
        })
    })
}
