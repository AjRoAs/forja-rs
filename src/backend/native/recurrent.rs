//! Recurrent layers. On cards of NVIDIA, and of AMD through HIP, the whole sequence of a small layer takes one launch, with a group for
//! each sequence: `recurrent_whole.c`. The rest take a launch per step, which computes the product and
//! the gates of every direction: `recurrent_tiles.c` there, or `recurrent_units.rs` with TF32 on, and `recurrent.c`
//! on other cards or for units that are not multiples of 4.

use super::*;
use crate::backend::sequences;
use std::sync::OnceLock;

/// PTX of the kernels only for NVIDIA, for `compute_50`, as `aggregate.ptx`: the test `build_recurrent_ptx` writes it.
const PTX: &str = include_str!("../../../assets/cuda/recurrent.ptx");
/// Units, steps and rows of weights in all sequences up to which a layer takes one launch. With more rows each
/// core has several groups to run, one after the other, and the steps win.
const WHOLE_UNITS: usize = 128;
/// Kernels up to this many units are apart: with those for `WHOLE_UNITS` a layer of 64 took up to twice as long.
const WHOLE_HALF: usize = WHOLE_UNITS / 2;
const WHOLE_STEPS: usize = 1 << 14;
const WHOLE_ROWS: usize = 384;
/// Names of the cells in the kernels, rows of the weights in an item, and columns that it keeps in registers: about as
/// many as the 65536 registers of a core allow.
const WHOLE: [(&str, usize, usize); 3] = [("tanh", 1, 128), ("gru", 1, 128), ("lstm", 2, 104)];

fn own_kernels() -> &'static HashMap<String, Kernel> {
    static ALL: OnceLock<HashMap<String, Kernel>> = OnceLock::new();
    ALL.get_or_init(|| {
        let whole = [Cell::Tanh, Cell::Gru, Cell::Lstm].into_iter().flat_map(|cell| {
            let ((_, rows, kept), gates) = (WHOLE[cell as usize], cell.gates());
            let all = [(false, WHOLE_HALF), (true, WHOLE_HALF), (false, WHOLE_UNITS), (true, WHOLE_UNITS)];
            all.map(|(gradient, units)| {
                let (name, kept) = (whole_name(cell, gradient, units), kept.min(units));
                let c = format!(
                    "#define NAME {name}\n#define GRADIENT {}\n#define CELL {}\n#define GATES {gates}\n\
                     #define ROWS {rows}\n#define UNITS {units}\n#define KEPT {kept}\n{}",
                    gradient as usize,
                    cell as usize,
                    include_str!("recurrent_whole.c")
                );
                (name, c)
            })
        });
        let tiles = ["tiles_step", "tiles_back"].map(|name| (name.to_string(), include_str!("recurrent_tiles.c").to_string()));
        let make = |(name, c): (String, String)| {
            (name.clone(), Kernel { ptx: aggregate::embedded(PTX, &name), c: Some(c), name, ..Kernel::default() })
        };
        whole.chain(tiles).map(make).collect()
    })
}
fn whole_name(cell: Cell, gradient: bool, units: usize) -> String {
    format!("whole_{}_{units}{}", WHOLE[cell as usize].0, if gradient { "_back" } else { "" })
}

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

    fn own_kernel(&self, name: &str) -> usize {
        self.kernel(&own_kernels()[name]).expect("a kernel in C runs on every backend of this kind")
    }

    /// Whether [`Native::whole_sequence`] is the fastest here.
    pub(super) fn fits_whole(&self, r: Recurrence) -> bool {
        let rows = r.sequences() * r.cell.gates();
        // Its gradient does not fit in the registers of a Radeon: it took from two to four times as long as in tiles.
        let spills = !self.0.driver.roomy() && r.cell == Cell::Lstm && r.keep && r.hidden > WHOLE_HALF;
        self.0.driver.sequences() && !spills && r.hidden <= WHOLE_UNITS && r.time <= WHOLE_STEPS && rows <= WHOLE_ROWS
    }

    /// `apart` if the last buffers get what [`Backend::recurrent_kept`] and its gradient give besides.
    fn launch_whole(&self, r: Recurrence, gradient: bool, mems: &[u64], joined: bool, apart: bool) {
        let units = if r.hidden <= WHOLE_HALF { WHOLE_HALF } else { WHOLE_UNITS };
        let kernel = self.own_kernel(&whole_name(r.cell, gradient, units));
        let p = params([r.sequences(), r.time, r.hidden, r.reverse as usize, r.batch, r.keep as usize, joined as usize, apart as usize]);
        let items = r.cell.gates() * units / WHOLE[r.cell as usize].1;
        self.launch_of(items, kernel, mems, p, r.sequences());
    }

    /// The result of [`Backend::recurrent`] in one launch, or without `bias` that of [`Backend::lstm`].
    pub(super) fn whole_sequence(&self, z: &Buf, w: &Buf, bias: Option<&Buf>, state: [&Buf; 2], r: Recurrence) -> Buf {
        self.whole_and_starts(z, w, bias, state, r, None)
    }

    /// The same, with the state that each step starts from in `starts`.
    fn whole_and_starts(&self, z: &Buf, w: &Buf, bias: Option<&Buf>, [h, c]: [&Buf; 2], r: Recurrence, starts: Option<&Buf>) -> Buf {
        let (n, high) = (r.hidden, r.cell.gates() * r.hidden);
        let turned = View { offset: 0, sizes: vec![r.dirs, n, high], strides: vec![high * n, 1, n] };
        let w = self.gather(w, &turned);
        let words = if bias.is_some() { r.words() } else { r.sequences() * n * (r.time + 2) };
        let out: Buf = Arc::new(self.alloc(words));
        let mems = [&out, z, &w, bias.unwrap_or(z), h, c, starts.unwrap_or(&out)].map(raw);
        self.launch_whole(r, false, &mems, bias.is_none(), starts.is_some());
        out
    }

    pub(super) fn whole_kept(&self, z: &Buf, w: &Buf, bias: &Buf, state: [&Buf; 2], r: Recurrence) -> Option<[Buf; 2]> {
        let size = r.sequences() * r.time * r.hidden;
        if size == 0 || !self.fits_whole(r) {
            return None;
        }
        let starts: Buf = Arc::new(self.alloc(size));
        Some([self.whole_and_starts(z, w, Some(bias), state, r, Some(&starts)), starts])
    }

    pub(super) fn whole_kept_slopes(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> [Buf; 3] {
        let (steps, wide) = (r.sequences() * r.time, r.cell.gates() * r.hidden);
        let out: Buf = Arc::new(self.alloc(r.grad_words()));
        let through = if r.cell == Cell::Gru { Arc::new(self.alloc(steps * wide)) } else { out.clone() };
        let sums: Buf = Arc::new(self.alloc(r.sequences() * 2 * wide));
        self.launch_whole(r, true, &[&out, kept, w, grad, &through, &sums].map(raw), false, true);
        [out, through, sums]
    }

    /// Whether the steps go through `recurrent_tiles.c`.
    fn tiled(&self, r: Recurrence) -> bool {
        self.0.driver.sequences() && r.hidden.is_multiple_of(4)
    }

    /// The weights in the order in which the groups read them, and the parameters of a step.
    fn recurrent_plan(&self, w: &Buf, r: Recurrence, turned: bool) -> (Buf, [usize; 13], usize) {
        let (n, gates) = (r.hidden, r.cell.gates());
        if self.tiled(r) {
            // The groups of the gradient have rows of 16 units, which is how `recurrent_weights` writes with 4 lanes.
            let (units, inputs, lanes) = if turned { (SLOTS / 4, gates * n, 4) } else { (SLOTS / gates.next_power_of_two(), n, 1) };
            // What `recurrent_tiles.c` reads in a turn: TL_AHEAD * TL_LANES * 4 columns, at most.
            let (parts, wide) = (n.div_ceil(units), inputs.next_multiple_of(8 * DEEP));
            let len = r.dirs * parts * wide * SLOTS / lanes;
            let p = params([len, gates, n, wide / lanes, units, parts, turned as usize, lanes]);
            let w = self.run(self.sequence_kernel("recurrent_weights"), &[raw(w)], p, len);
            let (cell, keep) = (r.cell as usize, r.keep as usize);
            let step = [r.sequences(), r.time, n, gates, 0, r.reverse as usize, r.batch, wide, units, parts, cell, keep, 0];
            return (w, step, r.dirs * r.batch.div_ceil(self.0.driver.group() / 16) * parts);
        }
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
        if self.fits_whole(r) {
            return Some(self.whole_sequence(z, w, Some(bias), [h, c], r));
        }
        let out: Buf = Arc::new(self.alloc(r.words()));
        for (i, from) in [(1, c), (2, h), (3, c)] {
            let p = view_params([size, size * (r.time + i), 1], vec![size], [vec![1]]);
            self.launch(SCATTER, &[raw(&out), raw(from)], p, size.div_ceil(self.0.driver.group()));
        }
        if self.steps_on_units(r) {
            self.unit_steps(r, z, w, bias, &out);
            return Some(out);
        }
        let (w, mut p, groups) = self.recurrent_plan(w, r, false);
        let kernel = if self.tiled(r) { self.own_kernel("tiles_step") } else { self.sequence_kernel("recurrent_step") };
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
        if self.fits_whole(r) {
            self.launch_whole(r, true, &[&out, kept, w, grad, &out, &out].map(raw), false, false);
            return Some(out);
        }
        let (w, mut p, groups) = self.recurrent_plan(w, r, true);
        let kernel = if self.tiled(r) { self.own_kernel("tiles_back") } else { self.sequence_kernel("recurrent_back") };
        for step in (0..=r.time).rev() {
            p[4] = step;
            self.launch(kernel, &[raw(&out), raw(kept), raw(&w), raw(grad)], params(p), groups);
        }
        Some(out)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(crate) fn sources() -> Vec<(String, String)> {
        let mut all: Vec<_> = own_kernels().values().map(|k| (k.name.clone(), custom_source(k.c.as_ref().unwrap()))).collect();
        all.sort();
        all
    }

    #[test]
    fn embedded_recurrent_ptx_is_current() {
        assert!(PTX.starts_with(&aggregate::tests::heading("recurrent.c", &sources())), "run build_recurrent_ptx");
        assert!(own_kernels().values().all(|k| k.ptx.is_some()));
    }
}
