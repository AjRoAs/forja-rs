//! [`Backend::arg_extreme`](super::Backend::arg_extreme) on the CPU, for every type it computes in.

use super::*;

/// Whether `v` takes the place of `best`: strictly higher (lower with `MIN`), or the first NaN.
/// Without branches, so that loops over lines vectorize.
#[inline(always)]
#[allow(clippy::eq_op)]
fn better<const MIN: bool, T: PartialOrd + Copy>(v: T, best: T) -> bool {
    let further = if MIN { v < best } else { v > best };
    further | ((v != v) & (best == best))
}

/// Position of the first NaN of a row, else of its first extreme. The extreme and the position are
/// looked for apart, both in vectorized loops.
#[allow(clippy::eq_op)]
fn first<const MIN: bool, T: PartialOrd + Copy>(row: &[T]) -> u32 {
    // NaN never wins these comparisons, so it is noted apart.
    let (best, nan) = row.iter().fold((row[0], false), |(b, nan), &v| {
        let further = if MIN { v < b } else { v > b };
        (if further { v } else { b }, nan | (v != v))
    });
    let hit = |v: T| if nan { v != v } else { v == best };
    const BLOCK: usize = 32;
    let mut blocks = row.chunks(BLOCK).enumerate();
    let (i, block) = blocks
        .find(|(_, c)| c.iter().fold(false, |found, &v| found | hit(v)))
        .expect("a row holds its extreme");
    (i * BLOCK + block.iter().position(|&v| hit(v)).unwrap_or(0)) as u32
}

/// The position along the middle axis of `[outer, n, inner]`, `n > 0`, into `outer * inner` words.
pub(super) fn arg_extreme<const MIN: bool, T: PartialOrd + Copy + Send + Sync>(
    a: &[T],
    out: &mut [u32],
    [n, inner]: [usize; 2],
) {
    let body = |start: usize, c: &mut [u32]| {
        if inner == 1 {
            for (i, o) in c.iter_mut().enumerate() {
                *o = first::<MIN, T>(&a[(start + i) * n..][..n]);
            }
            return;
        }
        // Whole rows of `out`, or part of the only one when `outer == 1`.
        let width = inner.min(c.len());
        let mut best = Vec::with_capacity(width);
        for (i, line) in c.chunks_mut(width).enumerate() {
            let pos = start + i * width;
            let (o, from) = (pos / inner, pos % inner);
            best.clear();
            best.extend_from_slice(&a[o * n * inner + from..][..line.len()]);
            line.fill(0);
            for j in 1..n {
                let src = &a[(o * n + j) * inner + from..][..line.len()];
                for ((b, l), &v) in best.iter_mut().zip(line.iter_mut()).zip(src) {
                    let take = better::<MIN, T>(v, *b);
                    *b = if take { v } else { *b };
                    *l = if take { j as u32 } else { *l };
                }
            }
        }
    };
    if a.len() < PAR {
        return body(0, out);
    }
    let size = if out.len() == inner {
        (CHUNK / n).max(256)
    } else {
        (CHUNK / (n * inner)).max(1) * inner
    };
    out.par_chunks_mut(size)
        .enumerate()
        .for_each(|(i, c)| body(i * size, c));
}
