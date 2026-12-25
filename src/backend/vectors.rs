//! How a GPU divides the product of a matrix and a vector.

use super::{Buf, MatMul};
use std::prelude::v1::*;

/// Products below which the kernels of matrices do as well.
const WORK: usize = 1 << 16;
/// Groups that keep a large GPU busy.
const GROUPS: usize = 1024;
/// Shortest part of a row, in values.
const ROW_PART: usize = 4096;
/// Fewest rows that an item adds up when the vector multiplies them.
const COLUMN_PART: usize = 16;

/// `count` sums of `k` products in each matrix of the batch, in parts to be summed afterwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VectorProduct {
    /// The second operand is the matrix.
    pub swapped: bool,
    /// A sum runs along a row of the matrix, and otherwise down a column.
    pub by_rows: bool,
    pub batch: usize,
    pub count: usize,
    pub k: usize,
    /// Products of a part, a multiple of 4, and parts of a sum.
    pub step: usize,
    pub parts: usize,
}

impl VectorProduct {
    /// `None` for products of two matrices, and for those that have no more to gain. `items` is the
    /// size of a group.
    pub fn of(d: &MatMul, items: usize) -> Option<VectorProduct> {
        let &MatMul { batch, m, k, n, ta, tb } = d;
        let (swapped, count) = if n == 1 { (false, m) } else { (true, n) };
        let by_rows = count == 1 || if swapped { tb } else { !ta };
        let work = batch * count * k;
        // A group per row needs rows long enough to share out.
        if m.min(n) != 1 || work < WORK || by_rows && k < items {
            return None;
        }
        let step = if by_rows {
            (work / GROUPS).max(ROW_PART)
        } else {
            let groups = batch * count.div_ceil(4 * items);
            k.div_ceil((GROUPS / 4 / groups).max(1)).max(COLUMN_PART)
        };
        let step = step.min(k).next_multiple_of(4);
        Some(VectorProduct { swapped, by_rows, batch, count, k, step, parts: k.div_ceil(step) })
    }

    /// The sums of the parts in `out`, with `reduce` to add up the middle axis of three.
    pub fn total(&self, out: Buf, reduce: impl Fn(&Buf, [usize; 3]) -> Buf) -> Buf {
        match (self.parts, self.by_rows) {
            (1, _) => out,
            (parts, true) => reduce(&out, [self.batch * self.count, parts, 1]),
            (parts, false) => reduce(&out, [self.batch, parts, self.count]),
        }
    }
}
