//! Attention of many queries: two products with a softmax between them, in parts whose scores stay in
//! the cache of the GPU. All the scores at once went to memory and came back three times, which took
//! longer than the products. A part leaves out the keys that none of its queries sees.

use super::*;
use crate::backend::sequences;

/// Bytes of scores at a time on a GPU with memory of its own.
const PART: usize = 16 << 20;
/// Queries of a head at a time where each sees more keys than the one before.
const CAUSAL_ROWS: usize = 256;

impl Native {
    /// Whether the kernel `attend_tiles` runs here, and faster than two products: it needs groups of
    /// 256 items with 48 KiB between them. Integrated GPUs did not gain.
    fn has_tiles(&self) -> bool {
        !self.0.driver.slow_memory() && self.0.driver.group() == 256
    }

    /// `attend_tiles` with a group for each tile, instead of one for every so many words.
    pub(super) fn attention_tiles(&self, inputs: &[&Buf], values: &[u32], words: usize) -> Option<Buf> {
        if !self.has_tiles() {
            return None;
        }
        let kernel = self.kernel(sequences::attend_tiles())?;
        let mut p = params([words]);
        p[1..=values.len()].copy_from_slice(values);
        let (tq, d) = (values[2] as usize, values[5] as usize);
        let out = self.alloc(words);
        let mems: Vec<u64> = std::iter::once(out.mem).chain(inputs.iter().map(|b| raw(b))).collect();
        self.launch(kernel, &mems, p, words / (tq * d) * tq.div_ceil(sequences::TILE));
        Some(Arc::new(out))
    }

    /// `k` and `v` are `[batch * kv_heads, room, d]` in `F32`. The result is `[batch, heads, tq, d]`.
    pub(super) fn attention_parts(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Buf {
        let &Attention { batch, heads, kv_heads, tq, tk, room, d, .. } = a;
        if let Some(p) = sequences::tiles(a, 0, [0; 4]) {
            let words = batch * heads * tq * d;
            if let Some(out) = self.attention_tiles(&[q, k, v, q], &p, words) {
                return out;
            }
        }
        // The queries that share a key head are the rows of one matrix.
        let (all, m) = (batch * kv_heads, heads / kv_heads * tq);
        // Where the memory is that of the host no useful part fits in the cache.
        let part = if self.0.driver.slow_memory() { usize::MAX } else { PART / 4 };
        let rows = if a.causal && tq > CAUSAL_ROWS { CAUSAL_ROWS } else { m };
        // Whole heads, or rows of a single one.
        let rows = rows.min((part / tk).max(1));
        let together = (part / (rows * tk)).clamp(1, all);
        let scores: Buf = Arc::new(self.alloc(together * rows * tk));
        let out: Buf = Arc::new(self.alloc(all * m * d));
        let dense = |rows: usize, cols: usize| Operand::new(&Grid::dense(rows, cols), rows * cols).unwrap();
        let at = |rows: usize, offset: usize, batch: usize| Operand { offset, ..Operand::new(&Grid::dense(rows, d), batch).unwrap() };
        let tf32 = self.tf32();
        let mut first = 0;
        while first < m {
            // Queries of one head only, so that the last one sees the most keys.
            let limit = if a.causal { (first / tq + 1) * tq } else { m };
            let count = rows.min(limit - first);
            let seen = if a.causal { a.visible((first + count - 1) % tq) } else { tk };
            for z in (0..all).step_by(together) {
                let n = together.min(all - z);
                let queries = at(count, (z * m + first) * d, m * d);
                let keys = Operand { offset: z * room * d, ..at(seen, 0, room * d) };
                let place = || dense(count, seen);
                self.product([(raw(q), queries), (raw(k), keys)], place(), [n, count, d, seen], Some(&scores), tf32);
                let mut p = params([seen, count, a.visible(first % tq), a.causal as usize]);
                p[4] = a.scale.to_bits();
                self.launch(SOFTMAX_SCORES, &[raw(&scores)], p, n * count);
                let values = Grid { offset: z * room * d, rows: vec![(d, 1)], cols: vec![(seen, d)] };
                let values = Operand::new(&values, room * d).unwrap();
                let result = at(count, (z * m + first) * d, m * d);
                self.product([(raw(&scores), place()), (raw(v), values)], result, [n, count, seen, d], Some(&out), tf32);
            }
            first += count;
        }
        out
    }
}
