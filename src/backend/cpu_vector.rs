//! The product of two vectors on the CPU.

use super::cpu::Ptr;
use super::{simd, threads};
use std::prelude::v1::*;

/// Values of a sum by itself. Adding up the sums of blocks keeps the rounding error far below that
/// of a running sum.
const BLOCK: usize = 4096;
/// Values that a task multiplies.
const TASK: usize = 1 << 18;

#[inline(always)]
fn blocks<const FMA: bool>(a: &[f32], b: &[f32], out: &mut f32) {
    const LANES: usize = 64;
    let mut total = 0.0;
    for (a, b) in a.chunks(BLOCK).zip(b.chunks(BLOCK)) {
        let mut lanes = [0.0f32; LANES];
        let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
        for (a, b) in a.iter().zip(b) {
            for i in 0..LANES {
                lanes[i] = if FMA { a[i].mul_add(b[i], lanes[i]) } else { a[i] * b[i] + lanes[i] };
            }
        }
        let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
        total += lanes.iter().sum::<f32>() + rest;
    }
    *out = total;
}
simd::widest_fma!(run, blocks, (a: &[f32], b: &[f32], out: &mut f32));

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len().min(b.len());
    let mut sums = vec![0.0; k.div_ceil(TASK)];
    let to = Ptr(sums.as_mut_ptr());
    threads::run(sums.len(), |i| {
        let part = i * TASK..((i + 1) * TASK).min(k);
        // SAFETY: every task writes a sum of its own.
        run(&a[part.clone()], &b[part], unsafe { &mut *to.get().add(i) });
    });
    sums.iter().sum()
}
