//! The product of vectors of three on the CPU.

use super::*;
use crate::backend::simd::widest_fma;

/// One element of `a x b`, whose partners are `inner` apart.
#[inline(always)]
fn one(a: &[f32], b: &[f32], inner: usize, at: usize) -> f32 {
    let (c, size) = (at / inner % 3, 3 * inner);
    let base = at - c * inner;
    let (j, k) = (base + (c + 1) * inner % size, base + (c + 2) * inner % size);
    a[j] * b[k] - a[k] * b[j]
}

/// The elements of `a x b` from `start` on.
#[inline(always)]
fn part<const FMA: bool>(a: &[f32], b: &[f32], inner: usize, start: usize, out: &mut [f32]) {
    if inner == 1 {
        // Whole vectors, between the elements of those that began in another part or end in one.
        let head = ((3 - start % 3) % 3).min(out.len());
        let (first, rest) = out.split_at_mut(head);
        let from = start + head;
        let (all, last) = rest.as_chunks_mut::<3>();
        let end = from + 3 * all.len();
        let ends = (first.iter_mut().zip(start..)).chain(last.iter_mut().zip(end..));
        ends.for_each(|(o, at)| *o = one(a, b, 1, at));
        let vectors = a[from..end]
            .as_chunks::<3>()
            .0
            .iter()
            .zip(b[from..end].as_chunks::<3>().0);
        for (o, (a, b)) in all.iter_mut().zip(vectors) {
            *o = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
        }
        return;
    }
    let mut at = 0;
    while at < out.len() {
        let (line, column) = ((start + at) / inner, (start + at) % inner);
        let len = (inner - column).min(out.len() - at);
        let row = |c: usize| (line / 3 * 3 + (line % 3 + c) % 3) * inner + column;
        let [a1, a2] = [1, 2].map(|c| &a[row(c)..][..len]);
        let [b1, b2] = [1, 2].map(|c| &b[row(c)..][..len]);
        for (i, o) in out[at..at + len].iter_mut().enumerate() {
            *o = a1[i] * b2[i] - a2[i] * b1[i];
        }
        at += len;
    }
}

widest_fma!(part_best, part, (a: &[f32], b: &[f32], inner: usize, start: usize, out: &mut [f32]));

/// `a x b` over an axis of 3 elements that are `inner` apart.
pub(crate) fn cross(a: &[u32], b: &[u32], inner: usize, out: &mut [u32]) {
    let (a, b): (&[f32], &[f32]) = (bytemuck::cast_slice(a), bytemuck::cast_slice(b));
    let out: &mut [f32] = bytemuck::cast_slice_mut(out);
    curve::for_blocks(out, 1, |start, out| part_best(a, b, inner, start, out));
}

/// The same for the first `len` values of two buffers, into memory that need not be 0 first.
pub(crate) fn whole(a: &Buf, b: &Buf, inner: usize, len: usize) -> Buf {
    typed(len, |out| {
        cross(&view(a)[..len], &view(b)[..len], inner, out)
    })
}
