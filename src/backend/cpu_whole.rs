//! Divisions of integers on the CPU. No vector unit divides them, so they go through `f64`, which is
//! exact here: a quotient of two `i32` that is not whole is further from the next integer than `f64`
//! rounds.

use super::curve::{BLOCK, strided};
use super::*;
use crate::backend::simd::widest_fma;

#[inline(always)]
fn row<const F: bool>(op: Binary, x: &[i32], y: &[i32], out: &mut [i32]) {
    // 0 for a divisor of 0. The only quotient out of range, that of the least number by -1, wraps.
    let quotient = |x: i32, y: i32| {
        let q = (f64::from(x) / f64::from(if y == 0 { 1 } else { y })) as i32;
        let q = if y == -1 { x.wrapping_neg() } else { q };
        if y == 0 { 0 } else { q }
    };
    let rest = |x: i32, y: i32| {
        let r = x.wrapping_sub(quotient(x, y).wrapping_mul(y));
        if y == 0 { 0 } else { r }
    };
    macro_rules! each {
        ($f:expr) => {
            for ((o, &x), &y) in out.iter_mut().zip(x).zip(y) {
                *o = $f(x, y);
            }
        };
    }
    match op {
        Binary::Quotient => each!(quotient),
        Binary::Rem => each!(rest),
        Binary::Modulo => each!(|x, y: i32| {
            let r = rest(x, y);
            if (r != 0) & ((r < 0) != (y < 0)) { r.wrapping_add(y) } else { r }
        }),
        _ => unreachable!("{op:?} is no division of integers"),
    }
}
widest_fma!(row_best, row, (op: Binary, x: &[i32], y: &[i32], out: &mut [i32]));

pub(super) fn divide(op: Binary, a: &Buf, b: &Buf, shape: &[usize], sa: &[usize], sb: &[usize]) -> Buf {
    typed(shape.iter().product(), |out: &mut [i32]| {
        strided(view(a), view(b), out, shape, sa, sb, |x, ia, y, ib, out| {
            let (mut xs, mut ys) = ([0i32; BLOCK], [0i32; BLOCK]);
            for (k, out) in out.chunks_mut(BLOCK).enumerate() {
                let n = out.len();
                let at = k * BLOCK;
                for (i, (p, q)) in xs[..n].iter_mut().zip(&mut ys[..n]).enumerate() {
                    (*p, *q) = (x[(at + i) * ia], y[(at + i) * ib]);
                }
                row_best(op, &xs[..n], &ys[..n], out);
            }
        })
    })
}
