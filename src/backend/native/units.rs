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
/// Most parts of an inner axis, and the length of the shortest.
const PARTS: usize = 64;
const SHORTEST: usize = 64;
/// Tiles that a product should have at least on AMD; fewer leave much of the GPU idle.
const MIN_TILES: usize = 128;
/// Bytes of an operand that stay in the cache of a large GPU while all the tiles go over them.
const CACHED: usize = 16 << 20;
/// Shortest part of the inner axis when a product cuts it there.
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
    /// Tiles that the tensor cores multiply at once: a warp for each, and four of them in a core.
    pub(super) fn at_once(&self) -> usize {
        match self.0.driver.cores() {
            // Nobody asked: those of an RTX 5060 Ti.
            1 => 4 * 36,
            cores => 4 * cores,
        }
    }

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
        let tile = match (wmma, amd) {
            (true, _) => WAVE,
            (_, true) => pick(&PAIRS, batch, m, n),
            _ => TENSOR,
        };
        // A small result with a long inner axis: parts of it at once, summed afterwards.
        let parts = match into {
            // 64 groups fill the 880M. Splitting a 1024 square costs a second pass in F32.
            _ if wmma && tile.count(batch, m, n) >= 64 => 1,
            Some(_) => 1,
            None => (MIN_TILES / tile.count(batch, m, n).max(1)).clamp(1, k.div_ceil(LEAST_PART)),
        };
        let part = match into {
            None if !amd => inner_part(self.at_once(), tile.count(batch, m, n), k),
            _ => k.div_ceil(parts).next_multiple_of(16),
        };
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
                let header = prelude(types);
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
        // Which of the two sides of the result goes first: see `units.c`.
        let longer = n > m && n * part * if types.tf32 { 4 } else { 2 } > CACHED;
        self.launch_tiles(
            kernel,
            &tile,
            to,
            [a, b, out],
            [batch, m, k, n],
            part,
            [longer as usize],
        );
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
        let groups = all.div_ceil(tile.items / tile.team);
        self.launch_of(tile.items, kernel, &[out.mem, a.mem, b.mem], p, groups);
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

/// The length of the parts of an inner axis of `k` that `tiles` tiles are best multiplied in, `at_once` of them at a
/// time. Few tiles leave most of the card idle, and with a few more than it takes at once the last ones run almost
/// alone: 160 tiles of 2880 took 0.28 ms on an RTX 5060 Ti, and in parts 0.18. The sum of the parts costs as much as half
/// a step of the inner axis for each tile.
pub(super) fn inner_part(at_once: usize, tiles: usize, k: usize) -> usize {
    let cost = |&part: &usize| {
        let all = tiles * k.div_ceil(part);
        2 * all.div_ceil(at_once) * part + if part < k { all + 128 } else { 0 }
    };
    let shorter = (2..=PARTS)
        .map(|n| k.div_ceil(n).next_multiple_of(16))
        .filter(|&part| part >= SHORTEST);
    let whole = k.next_multiple_of(16);
    std::iter::once(whole)
        .chain(shorter)
        .min_by_key(cost)
        .unwrap_or(whole)
}

/// The part of the result that some items compute together.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub rows: usize,
    pub cols: usize,
    /// Items of a tile, and of a group, which may have several.
    pub team: usize,
    pub items: usize,
}
/// Of the tensor cores: a warp each. Groups of one, two and four warps are within 2 % on an RTX 5060 Ti.
pub(super) const TENSOR: Tile = Tile {
    rows: 64,
    cols: 64,
    team: 32,
    items: 64,
};
const WAVE: Tile = Tile {
    rows: 128,
    cols: 128,
    team: 256,
    items: 256,
};
/// Large and small tiles for the instruction of AMD, from sweeps on a Radeon 880M.
const PAIRS: [Tile; 2] = [
    Tile {
        rows: 128,
        cols: 64,
        team: 256,
        items: 256,
    },
    Tile {
        rows: 64,
        cols: 64,
        team: 256,
        items: 256,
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

impl Tile {
    pub fn count(&self, batch: usize, m: usize, n: usize) -> usize {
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
        kernel(name, source(types, &text))
    }
}

/// The kernel that copies matrices to where the others can read them.
fn align(types: Types) -> Kernel {
    let name = format!("units_align_{}", kind(types));
    let text = format!("ALIGN({name})");
    kernel(name, source(types, &text))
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

fn source(types: Types, kernel: &str) -> String {
    format!("{}\n{kernel}\n", prelude(types))
}

/// units.c for operands of `types`.
pub(super) fn prelude(types: Types) -> String {
    let number = match types.of {
        DType::F16 => 0,
        DType::BF16 => 1,
        _ => 2,
    };
    format!(
        "#define TYPE {number}\n#define ITEMS {}\n{SOURCE}",
        TENSOR.items
    )
}

#[cfg(test)]
mod tests {
    use super::super::aggregate::{MARK, tests::heading};
    use super::*;

    #[test]
    fn parts_fill_the_card() {
        // Enough tiles, or an inner axis too short to cut.
        assert_eq!(inner_part(144, 2048, 1600), 1600);
        assert_eq!(inner_part(144, 4, 64), 64);
        // 160 tiles take two turns, the second one almost empty.
        for (tiles, k) in [(160, 2880), (8, 25088), (1, 4608), (32, 2304)] {
            let part = inner_part(144, tiles, k);
            assert!(
                part.is_multiple_of(16) && part < k,
                "{tiles} tiles of {k}: {part}"
            );
            let all = tiles * k.div_ceil(part);
            assert!(
                all.next_multiple_of(144) * 4 <= all * 5 || all < 144,
                "{tiles} tiles of {k}: {all}"
            );
        }
    }

    fn sources() -> Vec<(String, String)> {
        let each = [DType::F16, DType::BF16, DType::F32].map(|of| Types {
            of,
            to: of,
            tf32: of == DType::F32,
        });
        let tiles = |types| {
            let ways = [[true, true], [true, false], [false, true], [false, false]];
            ways.map(|along| TENSOR.kernel(types, along))
        };
        let all = each
            .into_iter()
            .flat_map(|types| tiles(types).into_iter().chain([align(types)]));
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
