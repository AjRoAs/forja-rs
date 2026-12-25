//! Recurrent layers with a launch per step, which computes the product and the gates of every
//! direction: `recurrent.c`.

use super::*;
use crate::backend::sequences;

/// Slots of a group, and columns of the weights that it reads at a time, as in `recurrent.c`.
const SLOTS: usize = 64;
const DEEP: usize = 32;
/// Columns that a group multiplies at once in a layer of up to `FEW` groups, as in `recurrent.c`.
const LANES: usize = 4;
const FEW: usize = 32;

impl Native {
    fn sequence_kernel(&self, name: &str) -> usize {
        let kernel = sequences::recurrent(name);
        self.kernel(kernel).expect("a kernel in C runs on every backend of this kind")
    }

    /// The weights in the order in which the groups read them, and the parameters of a step.
    fn recurrent_plan(&self, w: &Buf, r: Recurrence, turned: bool) -> (Buf, [usize; 13], usize) {
        let (n, gates) = (r.hidden, r.cell.gates());
        let (units, inputs) = if turned { (SLOTS, gates * n) } else { (SLOTS / gates.next_power_of_two(), n) };
        let blocks = r.dirs * r.batch.div_ceil(self.0.driver.group() / 16);
        let lanes = if blocks * n.div_ceil(units) <= FEW { LANES } else { 1 };
        let units = units / lanes;
        let (parts, wide) = (n.div_ceil(units), inputs.div_ceil(lanes).next_multiple_of(DEEP));
        let len = r.dirs * parts * wide * SLOTS;
        let p = params([len, gates, n, wide, units, parts, turned as usize, lanes]);
        let w = self.run(self.sequence_kernel("recurrent_weights"), &[raw(w)], p, len);
        let step = [
            r.sequences(),
            r.time,
            n,
            gates,
            0,
            r.reverse as usize,
            r.batch,
            wide,
            units,
            parts,
            r.cell as usize,
            r.keep as usize,
            lanes,
        ];
        (w, step, blocks * parts)
    }

    pub(super) fn recurrent_layer(&self, z: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        let size = r.sequences() * r.hidden;
        if size * r.time == 0 {
            return None;
        }
        let out: Buf = Arc::new(self.alloc(r.words()));
        for (i, from) in [(1, c), (2, h), (3, c)] {
            let p = view_params([size, size * (r.time + i), 1], vec![size], [vec![1]]);
            self.launch(SCATTER, &[raw(&out), raw(from)], p, size.div_ceil(self.0.driver.group()));
        }
        let (w, mut p, groups) = self.recurrent_plan(w, r, false);
        let kernel = self.sequence_kernel("recurrent_step");
        for step in 0..r.time {
            p[4] = step;
            self.launch(kernel, &[raw(&out), raw(z), raw(&w), raw(bias)], params(p), groups);
        }
        Some(out)
    }

    pub(super) fn recurrent_slopes(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        if r.sequences() * r.hidden * r.time == 0 {
            return None;
        }
        let out: Buf = Arc::new(self.alloc(r.grad_words()));
        let (w, mut p, groups) = self.recurrent_plan(w, r, true);
        let kernel = self.sequence_kernel("recurrent_back");
        for step in (0..=r.time).rev() {
            p[4] = step;
            self.launch(kernel, &[raw(&out), raw(kept), raw(&w), raw(grad)], params(p), groups);
        }
        Some(out)
    }
}
