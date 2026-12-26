//! Products of matrices in half precision and TF32 with kernels of forja, for the machines without the
//! library of the vendor, which few have installed: those of NVIDIA reach the tensor cores through
//! assembly, also from OpenCL, and those of AMD use the instruction that adds two products.

use super::aggregate::embedded;
use super::cublas::{Dense, Products, Types};
use super::half::dense;
use super::*;

const SOURCE: &str = include_str!("units.c");
/// PTX of every kernel for `compute_80`, the first with all the types, each after a line with its name:
/// without cuBLAS there is hardly ever a compiler. The test `build_units_ptx` writes it.
const PTX: &str = include_str!("../../../assets/cuda/units.ptx");
/// Tiles that a product should have at least; fewer leave much of a large GPU idle.
const MIN_TILES: usize = 128;
/// Shortest part of the inner axis when a product cuts it.
const LEAST_PART: usize = 512;

/// Who multiplies matrices in half precision.
#[derive(Clone, Copy)]
pub(super) enum Units<'a> {
    Library(&'a dyn Products),
    /// The kernels of this file.
    Own,
}

/// The instruction that a card has for products in half precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instruction {
    /// `mma.sync` of NVIDIA, for `F16`, `BF16` and TF32.
    Tensor,
    /// Two products of `F16` or `BF16` added to an `F32`, of AMD.
    Pairs,
}

impl Units<'_> {
    pub fn library(&self) -> bool {
        matches!(self, Units::Library(_))
    }
    /// Whether they take `F32` operands and round them to TF32.
    pub fn tf32(&self) -> bool {
        match self {
            Units::Library(blas) => blas.wide(),
            Units::Own => true,
        }
    }
}

impl Native {
    /// Who multiplies in half precision here, if anybody does so faster than in `F32`. The library of the
    /// vendor goes first, unless `FORJA_OWN_PRODUCTS=1` asks for the kernels of this file.
    pub(super) fn units(&self) -> Option<Units<'_>> {
        let driver = &self.0.driver;
        let own = std::env::var_os("FORJA_OWN_PRODUCTS").is_some_and(|v| v == "1");
        if !own && let Some(blas) = driver.blas() {
            return Some(Units::Library(blas));
        }
        (driver.instruction()? == Instruction::Tensor || driver.wave_matrix()).then_some(Units::Own)
    }

    /// `C = A B` of `batch` matrices of `m x k` by `k x n` with the kernels of this file: into a place, or else
    /// to a new buffer, which is returned.
    pub(super) fn units_product(
        &self,
        types: Types,
        [a, b]: [Dense; 2],
        into: Option<Dense>,
        [batch, m, k, n]: [usize; 4],
    ) -> Option<Buf> {
        let amd = self.0.driver.instruction() == Some(Instruction::Pairs);
        let wmma = amd && m >= 128 && n >= 128 && k.is_multiple_of(16);
        let tile = if wmma {
            TENSOR[0]
        } else {
            pick(if amd { &PAIRS } else { &TENSOR }, batch, m, n)
        };
        // A small result with a long inner axis: parts of it at once, summed afterwards.
        let parts = match into {
            // 64 groups fill the 880M. Splitting a 1024 square costs a second pass in F32.
            _ if wmma && tile.count(batch, m, n) >= 64 => 1,
            Some(_) => 1,
            None => (MIN_TILES / tile.count(batch, m, n).max(1)).clamp(1, k.div_ceil(LEAST_PART)),
        };
        let part = k.div_ceil(parts).next_multiple_of(16);
        let parts = k.div_ceil(part);
        let to = if parts > 1 { DType::F32 } else { types.to };
        let made: Option<Buf> = into
            .is_none()
            .then(|| Arc::new(self.alloc(to.words(batch * parts * m * n))) as Buf);
        let out = match (&made, into) {
            (Some(b), _) => dense(raw(b), m, n, false),
            (None, c) => c.expect("a place or a new buffer"),
        };
        // The first runs along the inner axis when it is stored by rows, the second when by columns.
        let along = [!a.flip, b.flip];
        let (a, kept_a) = self.aligned(
            types,
            a,
            if along[0] {
                [batch, m, k]
            } else {
                [batch, k, m]
            },
            along[0],
        );
        let (b, kept_b) = self.aligned(
            types,
            b,
            if along[1] {
                [batch, n, k]
            } else {
                [batch, k, n]
            },
            along[1],
        );
        let kernel = if wmma {
            let name = format!("wave_{}", name(types, &tile, along));
            self.kernel_named(&name, |n| {
                let header = prelude(types, tile.team);
                let body = include_str!("wave.c");
                let [a, b] = along.map(u8::from);
                Kernel {
                    name: n.into(),
                    c: Some(format!("{header}\n{body}\nWAVE({n}, {a}, {b})")),
                    ..Default::default()
                }
            })
        } else {
            self.kernel_named(&name(types, &tile, along), |_| tile.kernel(types, along))
        };
        let kernel = kernel.expect("a card with the instruction has its kernels");
        self.launch_tiles(kernel, &tile, to, [a, b, out], [batch, m, k, n], part, []);
        drop((kept_a, kept_b));
        if parts == 1 {
            return made;
        }
        let y = self.reduce(DType::F32, Reduce::Sum, &made?, batch, parts, m * n);
        Some(if types.to == DType::F32 {
            y
        } else {
            self.cast(&y, DType::F32, types.to, batch * m * n)
        })
    }

    /// `C = A B` in tiles, over parts of `part` of the inner axis; `more` goes after the parameters of all.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_tiles(
        &self,
        kernel: usize,
        tile: &Tile,
        to: DType,
        [a, b, out]: [Dense; 3],
        [batch, m, k, n]: [usize; 4],
        part: usize,
        more: impl IntoIterator<Item = usize>,
    ) {
        let (parts, gx, gy) = (
            k.div_ceil(part),
            n.div_ceil(tile.cols),
            m.div_ceil(tile.rows),
        );
        let all = batch * parts * gx * gy;
        let head = [m, n, k, part, parts, gx, gy, (to != DType::F32) as usize];
        let places = [&a, &b, &out]
            .into_iter()
            .flat_map(|d| [d.at, d.row, d.batch]);
        let p = params(head.into_iter().chain(places).chain([all]).chain(more));
        let groups = all.div_ceil(self.0.driver.group() / tile.team);
        self.launch(kernel, &[out.mem, a.mem, b.mem], p, groups);
    }

    /// `batch` matrices of `rows` rows of `len` elements as the kernels read them, 16 bytes at a time: as they
    /// are if they allow it, or else a copy, which the second value keeps. `along` the inner axis a row
    /// has to end with zeros; across it nobody uses what comes after its end.
    fn aligned(
        &self,
        types: Types,
        d: Dense,
        [batch, rows, len]: [usize; 3],
        along: bool,
    ) -> (Dense, Option<NativeBuf>) {
        let four = if types.tf32 { 4 } else { 8 };
        let fits = |v: usize| v.is_multiple_of(four);
        if fits(d.at)
            && (fits(d.row) || rows == 1 && batch == 1)
            && fits(d.batch)
            && (!along || fits(len))
            && d.row >= len.next_multiple_of(four)
        {
            return (d, None);
        }
        // One matrix for the whole batch stays one.
        let count = if d.batch == 0 { 1 } else { batch };
        let row = len.next_multiple_of(four);
        let words = row * 4 / four;
        let copy = self.alloc(count * rows * words);
        let kernel = self.kernel_named(&format!("units_align_{}", kind(types)), |_| align(types));
        let kernel = kernel.expect("a card with the instruction has its kernels");
        let p = params([words, rows, count, len, d.at, d.row, d.batch]);
        self.launch(
            kernel,
            &[copy.mem, d.mem],
            p,
            (count * rows * words).div_ceil(self.0.driver.group()),
        );
        let batch = if count == 1 { 0 } else { rows * row };
        (
            Dense {
                mem: copy.mem,
                at: 0,
                row,
                batch,
                flip: d.flip,
            },
            Some(copy),
        )
    }
}

/// The part of the result that some items compute together.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub rows: usize,
    pub cols: usize,
    pub team: usize,
}
/// Large and small tiles for each instruction, from sweeps on an RTX 5060 Ti and a Radeon 880M.
const TENSOR: [Tile; 2] = [
    Tile {
        rows: 128,
        cols: 128,
        team: 256,
    },
    Tile {
        rows: 64,
        cols: 64,
        team: 128,
    },
];
const PAIRS: [Tile; 2] = [
    Tile {
        rows: 128,
        cols: 64,
        team: 256,
    },
    Tile {
        rows: 64,
        cols: 64,
        team: 256,
    },
];

fn pick(sizes: &[Tile; 2], batch: usize, m: usize, n: usize) -> Tile {
    let [large, small] = *sizes;
    // Large tiles compute a value sooner, but also those past the end of the result.
    let whole = |t: Tile| t.count(batch, m, n) * t.rows * t.cols;
    if large.count(batch, m, n) >= MIN_TILES && 5 * whole(large) <= 6 * whole(small) {
        large
    } else {
        small
    }
}

/// The tile of the tensor cores for `batch` results of `m x n`.
pub(super) fn tensor_tile(batch: usize, m: usize, n: usize) -> Tile {
    pick(&TENSOR, batch, m, n)
}

impl Tile {
    fn count(&self, batch: usize, m: usize, n: usize) -> usize {
        batch * m.div_ceil(self.rows) * n.div_ceil(self.cols)
    }
    /// The kernel `name`, for the end of the source.
    pub fn text(&self, name: &str, along: [bool; 2]) -> String {
        let [a, b] = along.map(|on| on as u8);
        format!("UNITS({name}, {}, {}, {a}, {b})", self.rows, self.cols)
    }
    fn kernel(&self, types: Types, along: [bool; 2]) -> Kernel {
        let name = name(types, self, along);
        let text = self.text(&name, along);
        kernel(name, source(types, self.team, &text))
    }
}

/// The kernel that copies matrices to where the others can read them.
fn align(types: Types) -> Kernel {
    let name = format!("units_align_{}", kind(types));
    let text = format!("ALIGN({name})");
    kernel(name, source(types, 256, &text))
}

fn kernel(name: String, c: String) -> Kernel {
    Kernel {
        ptx: embedded(PTX, &name),
        c: Some(c),
        name,
        ..Kernel::default()
    }
}

pub(super) fn kind(types: Types) -> &'static str {
    match types.of {
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        _ => "tf32",
    }
}

fn name(types: Types, t: &Tile, along: [bool; 2]) -> String {
    let [a, b] = along.map(|on| if on { "along" } else { "across" });
    format!("units_{}_{}_{}_{a}_{b}", kind(types), t.rows, t.cols)
}

fn source(types: Types, team: usize, kernel: &str) -> String {
    format!("{}\n{kernel}\n", prelude(types, team))
}

/// units.c for operands of `types`, with a tile for each `team` items.
pub(super) fn prelude(types: Types, team: usize) -> String {
    let number = match types.of {
        DType::F16 => 0,
        DType::BF16 => 1,
        _ => 2,
    };
    format!("#define TYPE {number}\n#define TEAM {team}\n{SOURCE}")
}

#[cfg(test)]
mod tests {
    use super::super::aggregate::{MARK, tests::heading};
    use super::*;

    fn sources() -> Vec<(String, String)> {
        let each = [DType::F16, DType::BF16, DType::F32].map(|of| Types {
            of,
            to: of,
            tf32: of == DType::F32,
        });
        let tiles = |types| {
            let ways = [[true, true], [true, false], [false, true], [false, false]];
            TENSOR
                .iter()
                .flat_map(move |t| ways.map(|along| t.kernel(types, along)))
        };
        let all = each
            .into_iter()
            .flat_map(|types| tiles(types).chain([align(types)]));
        all.map(|k| (k.name, custom_source(k.c.as_ref().unwrap())))
            .collect()
    }

    /// `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_units_ptx -- --ignored`.
    #[test]
    #[ignore = "writes assets/cuda/units.ptx; needs NVRTC"]
    fn build_units_ptx() {
        let all = sources();
        let mut text = heading("units.c", &all);
        for (name, source) in &all {
            let ptx = cuda_hip::ptx_for(80, source).unwrap();
            let lines = ptx
                .lines()
                .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("//"));
            text += &format!("{MARK}{name}\n{}\n", lines.collect::<Vec<_>>().join("\n"));
        }
        std::fs::write(
            concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cuda/units.ptx"),
            text,
        )
        .unwrap();
    }

    #[test]
    fn embedded_units_ptx_is_current() {
        let all = sources();
        assert!(
            PTX.starts_with(&heading("units.c", &all)),
            "run build_units_ptx"
        );
        for (name, _) in all {
            assert!(
                embedded(PTX, &name).is_some_and(|p| p.contains(&format!(".entry {name}("))),
                "{name}"
            );
        }
    }
}
