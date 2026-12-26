//! The steps of a large recurrent layer on the tensor cores of NVIDIA, with TF32 on: `recurrent_units.c`, also from OpenCL.

use super::aggregate::embedded;
use super::units::Instruction;
use super::*;

/// PTX of the kernels for `compute_80`, as `units.ptx`: the test `build_recurrent_units_ptx` writes it.
const PTX: &str = include_str!("../../../assets/cuda/recurrent_units.ptx");
/// Units of a layer: from the first number that does not go in a single launch, and as many as fit in the memory of a group.
const UNITS: std::ops::RangeInclusive<usize> = 256..=1024;
/// Sequences of a group.
const BATCH: usize = 16;

/// How the groups share a step.
#[derive(Clone, Copy)]
struct Share {
    /// Tiles of 16 units of each gate in a group.
    across: usize,
    /// Parts of the inner axis, each for other warps.
    lanes: usize,
    /// Tiles that a warp asks for before it uses the first.
    ahead: usize,
}
impl Share {
    /// From sweeps with 256, 512 and 1024 units, 16 sequences and two directions, on an RTX 5060 Ti.
    fn new(cell: Cell) -> Share {
        match cell {
            Cell::Tanh => Share { across: 2, lanes: 8, ahead: 1 },
            Cell::Gru => Share { across: 1, lanes: 4, ahead: 2 },
            Cell::Lstm => Share { across: 2, lanes: 2, ahead: 4 },
        }
    }
    /// Items of a group.
    fn items(self, cell: Cell) -> usize {
        32 * cell.gates() * self.across * self.lanes
    }
    /// What the units have to be a multiple of. A warp brings 128 states at a time.
    fn whole(self) -> usize {
        128.max(16 * self.lanes * self.ahead)
    }
}

fn step(cell: Cell) -> Kernel {
    let Share { across, lanes, ahead } = Share::new(cell);
    let (name, gates) = (format!("units_step_{}", cell.gates()), cell.gates());
    let c = format!(
        "#define NAME {name}\n#define GATES {gates}\n#define ACROSS {across}\n#define LANES {lanes}\n#define RU_AHEAD {ahead}\n{}",
        include_str!("recurrent_units.c")
    );
    Kernel { ptx: embedded(PTX, &name), c: Some(c), name, ..Kernel::default() }
}
fn pack() -> Kernel {
    let name = String::from("units_pack");
    Kernel { ptx: embedded(PTX, &name), c: Some(include_str!("recurrent_units_pack.c").into()), name, ..Kernel::default() }
}

impl Native {
    /// Whether the steps of a layer go to the tensor cores.
    pub(super) fn steps_on_units(&self, r: Recurrence) -> bool {
        let driver = &self.0.driver;
        self.0.tf32.load(Ordering::Relaxed)
            && driver.roomy()
            && driver.instruction() == Some(Instruction::Tensor)
            && UNITS.contains(&r.hidden)
            && r.hidden.is_multiple_of(Share::new(r.cell).whole())
    }

    /// Every step of a layer, whose first states are already in `out`.
    pub(super) fn unit_steps(&self, r: Recurrence, z: &Buf, w: &Buf, bias: &Buf, out: &Buf) {
        let (n, gates, share) = (r.hidden, r.cell.gates(), Share::new(r.cell));
        let rows = r.dirs * gates * n;
        let packed = self.alloc(rows * (n / 2 + 1));
        let load = |k: Kernel| self.kernel(&k).expect("a card with the instruction has its kernels");
        self.launch(load(pack()), &[packed.mem, raw(w)], params([n, rows]), rows);
        let (units, kernel) = (16 * share.across, load(step(r.cell)));
        let parts = n / units;
        let (reverse, cell, keep) = (r.reverse as usize, r.cell as usize, r.keep as usize);
        let mut p = [r.sequences(), r.time, n, gates, 0, reverse, r.batch, n, units, parts, cell, keep];
        let groups = r.dirs * r.batch.div_ceil(BATCH) * parts;
        for step in 0..r.time {
            p[4] = step;
            self.launch_of(share.items(r.cell), kernel, &[raw(out), raw(z), packed.mem, raw(bias)], params(p), groups);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::aggregate::{MARK, tests::heading};
    use super::*;

    fn sources() -> Vec<(String, String)> {
        let all = [Cell::Tanh, Cell::Gru, Cell::Lstm].map(step).into_iter().chain([pack()]);
        all.map(|k| (k.name, custom_source(k.c.as_ref().unwrap()))).collect()
    }

    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_recurrent_units_ptx -- --ignored`.
    #[test]
    #[ignore = "writes assets/cuda/recurrent_units.ptx; needs NVRTC"]
    fn build_recurrent_units_ptx() {
        let all = sources();
        let mut text = heading("recurrent_units.c", &all);
        for (name, source) in &all {
            let ptx = cuda_hip::ptx_for(80, source).unwrap();
            let lines = ptx.lines().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("//"));
            text += &format!("{MARK}{name}\n{}\n", lines.collect::<Vec<_>>().join("\n"));
        }
        std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/recurrent_units.ptx"), text).unwrap();
    }

    #[test]
    fn embedded_recurrent_units_ptx_is_current() {
        let all = sources();
        assert!(PTX.starts_with(&heading("recurrent_units.c", &all)), "run build_recurrent_units_ptx");
        assert!(all.iter().all(|(name, _)| embedded(PTX, name).is_some_and(|p| p.contains(&format!(".entry {name}(")))));
    }
}
