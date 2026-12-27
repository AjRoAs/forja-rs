//! Products of matrices in `F32`. A group of invocations computes a block of the result: it
//! copies a tile of each operand to its shared memory, where every value is read many times, and brings
//! the next ones while it multiplies. What `product` in `native/kernels.c` does, in WGSL.
//!
//! An operand moves four values at a time in the order in which it is stored, whichever of its axes
//! that is: an invocation needs four rows of four values anyway, and turns them in its registers.

use super::*;

/// What the names of these kernels start with. They keep their indices inside the operands, end their
/// loops and write their shared memory before they read it: see [`Gpu::pipeline`].
pub(super) const PRODUCT: &str = "product_";
/// Groups a product should have at least; fewer leave much of a large GPU idle.
const MIN_GROUPS: usize = 64;
/// Groups that the parts of a product of two matrices add up to on a large GPU, if its inner axis is long enough. Of
/// 64, 96, 128 and 192 on an RTX 5060 Ti, within 3 % of the best in 8 of 10 shapes and within 12 % in the others, and up to 26 %
/// faster than 64.
const BUSY: usize = 96;
/// Shortest part of the inner axis when a product cuts it.
const MIN_PART: usize = 128;
/// The same where [`Gpu::cut_long`] keeps large tiles.
const LONG_PART: usize = 1024;
/// Inner axis of a convolution up to which its tiles are not as deep, and how deep they are then.
const SHORT: usize = 192;
const SHALLOW: usize = 8;
/// Columns of an invocation in a group of 160 of them.
const COLUMNS: usize = 20;
/// Groups of 32 KiB of shared memory that a large GPU runs at once; more of them wait for the first ones.
const AT_ONCE: usize = 64;

/// Values along the inner axis of a tile, and per invocation down and across the result.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    depth: usize,
    tile: [usize; 2],
    /// Invocations down and across.
    side: [usize; 2],
}

impl Shape {
    /// Rows, or columns, of the result that a group computes.
    fn block(&self, x: usize) -> usize {
        self.side[x] * self.tile[x]
    }
    fn groups(&self, d: &MatMul) -> usize {
        d.batch * d.m.div_ceil(self.block(0)) * d.n.div_ceil(self.block(1))
    }
    /// Bytes of shared memory: two tiles of each operand.
    fn shared(&self) -> usize {
        2 * 4 * self.depth * (0..2).map(|x| self.block(x)).sum::<usize>()
    }
}

/// How a product reads its operands and writes its result.
pub(super) struct Form {
    /// Its part of the name of the kernel.
    pub(super) key: String,
    /// The types that `a`, `b` and `o` are bound as.
    pub(super) types: [&'static str; 3],
    /// Whether the four values of a read of `a`, and of `b`, follow each other along the inner axis,
    /// instead of along the outer one.
    pub(super) along: [bool; 2],
    /// The result is written four columns at a time, which needs `b` read along the outer axis.
    pub(super) wide: bool,
    /// `b` is `a` turned, so that the result is symmetric: groups above the diagonal of square blocks do
    /// nothing, and `put` writes the others twice.
    pub(super) half: bool,
    /// Functions of WGSL. `prep_a(z, outer)` gives what the reads from an outer index share, a
    /// `vec4<u32>`; `read_a(at, l, end)` takes it and an inner index, which is not below `end` past the
    /// end; the same for `b`. `to_row(z, row)`, whose `z` also counts the parts, and `to_col(col)` give a
    /// `vec4<u32>` each, which `put(row, col, v)` takes. The outer index of a read, a multiple of 4 if
    /// across, may be past the end. Parameters start at `p[5]`.
    pub(super) source: String,
}

/// How a product is cut: its tiles, and the inner axis into parts that are summed later.
#[derive(Clone, Copy)]
pub(super) struct Cut {
    shape: Shape,
    step: usize,
    pub(super) parts: usize,
}

/// `to_row` and `to_col` of matrices one after another.
pub(super) const TO_ROW: &str = "fn to_row(z: u32, row: u32) -> vec4<u32> { return vec4<u32>((z * p[0] + row) * p[2]); }\n";
pub(super) const TO_COL: &str = "fn to_col(col: u32) -> vec4<u32> { return vec4<u32>(col); }\n";

/// Matrices one after another, as [`MatMul`] has them. With `half`, `p[5]` is the side of a block; with `fours`, the
/// result is written four columns at a time.
fn plain(along: [bool; 2], wide: [bool; 2], half: bool, fours: bool) -> Form {
    let mut source = String::new();
    for (x, name) in ["a", "b"].iter().enumerate() {
        let (count, first) = if x == 0 { ("p[0]", "z * p[0] * p[1]") } else { ("p[2]", "z * p[2] * p[1]") };
        // The four values from `outer` and `l` on, which are 0 past the end of the inner axis and do not
        // matter past that of the outer one.
        let (prep, read) = match (along[x], wide[x]) {
            (true, true) => (
                format!("{first} + min(outer, {count} - 1u) * p[1], 0u, 0u, 0u"),
                format!("return select(vec4<f32>(), {name}[(at.x + min(l, end - 1u)) / 4u], l < end);"),
            ),
            (true, false) => (
                format!("{first} + min(outer, {count} - 1u) * p[1], 0u, 0u, 0u"),
                format!(
                    "let ls = vec4<u32>(l, l + 1u, l + 2u, l + 3u);
    let i = at.x + min(ls, vec4<u32>(end - 1u));
    return select(vec4<f32>(), vec4<f32>({name}[i.x], {name}[i.y], {name}[i.z], {name}[i.w]), ls < vec4<u32>(end));"
                ),
            ),
            (false, true) => (
                format!("{first} + min(outer, {count} - 1u), 0u, 0u, 0u"),
                format!("return select(vec4<f32>(), {name}[(at.x + min(l, end - 1u) * {count}) / 4u], l < end);"),
            ),
            (false, false) => (
                format!("{first} + min(vec4<u32>(outer, outer + 1u, outer + 2u, outer + 3u), vec4<u32>({count} - 1u))"),
                format!(
                    "let i = at + min(l, end - 1u) * {count};
    return select(vec4<f32>(), vec4<f32>({name}[i.x], {name}[i.y], {name}[i.z], {name}[i.w]), l < end);"
                ),
            ),
        };
        source += &format!(
            "fn prep_{name}(z: u32, outer: u32) -> vec4<u32> {{ return vec4<u32>({prep}); }}
fn read_{name}(at: vec4<u32>, l: u32, end: u32) -> vec4<f32> {{\n    {read}\n}}\n"
        );
    }
    if half {
        source += "fn to_row(z: u32, row: u32) -> vec4<u32> { return vec4<u32>((z * p[0] + row) * p[2], z * p[0] * p[2], row, 0u); }\n";
        source += TO_COL;
        source += "fn put(row: vec4<u32>, col: vec4<u32>, v: f32) {
    o[row.x + col.x] = v;
    if (col.x / p[5] < row.z / p[5]) { o[row.y + col.x * p[2] + row.z] = v; }
}\n";
    } else {
        source += TO_ROW;
        source += TO_COL;
        source += if fours {
            "fn put(row: vec4<u32>, col: vec4<u32>, v: vec4<f32>) { o[(row.x + col.x) / 4u] = v; }\n"
        } else {
            "fn put(row: vec4<u32>, col: vec4<u32>, v: f32) { o[row.x + col.x] = v; }\n"
        };
    }
    let bind = |wide: bool| if wide { "vec4<f32>" } else { "f32" };
    let flags = (0..2).fold(0, |f, x| f << 2 | (along[x] as u8) << 1 | wide[x] as u8);
    let key = format!("{flags}{}{}", if half { "_half" } else { "" }, if fours { "_fours" } else { "" });
    Form { key, types: [bind(wide[0]), bind(wide[1]), bind(fours)], along, wide: fours, half, source }
}

impl Gpu {
    /// The tiles for a product, no larger than what a group may hold, for `least` groups if possible.
    fn shape(&self, d: &MatMul, least: usize, narrow: bool) -> Shape {
        let room = self.device.limits().max_compute_workgroup_storage_size as usize;
        // From sweeps on a Radeon 880M and an RTX 5060 Ti. The second gains from many registers, which
        // leave less to read from the shared memory.
        let (tile, side) = if self.integrated {
            ([8, 8], [16, 16])
        } else {
            ([8, 16], [16, 8])
        };
        let invocations = self.device.limits().max_compute_invocations_per_workgroup as usize;
        let side = if side[0] * side[1] > invocations {
            [8, 8]
        } else {
            side
        };
        let mut s = Shape {
            depth: 16,
            tile,
            side,
        };
        // Large tiles reuse more of what they load, small ones keep more of the GPU busy.
        for (x, len) in [d.m, d.n].into_iter().enumerate() {
            while s.tile[x] > 4 && 2 * len <= s.block(x) {
                s.tile[x] /= 2;
            }
        }
        while narrow && s.side[0] > 4 && 2 * d.m <= s.block(0) {
            s.side[0] /= 2;
        }
        if s.side[0] < side[0] && s.side[1] < 16 && 16 * s.side[0] <= invocations {
            (s.side[1], s.tile[1]) = (16, 8);
        }
        while (s.groups(d) < least || s.shared() > room) && s.tile != [4, 4] {
            let across = s.tile[1] >= s.tile[0];
            s.tile[across as usize] /= 2;
        }
        s
    }

    /// How to cut a product. A small result with a long inner axis would leave the GPU idle, so that
    /// `split` allows parts of it that run in parallel.
    pub(super) fn cut(&self, d: &MatMul, split: bool) -> Cut {
        self.cut_with(d, split, false)
    }

    /// The same, for `narrow` with fewer invocations down a group where the result has few rows: most of
    /// them would have nothing to do.
    pub(super) fn cut_with(&self, d: &MatMul, split: bool, narrow: bool) -> Cut {
        let mut shape = self.shape(d, MIN_GROUPS, narrow);
        // The first tile comes alone, before its products, which shows when there are few. Items with 8 rows
        // are slower that way.
        let group = shape.side[0] * shape.side[1];
        let whole = (0..2).all(|x| (shape.block(x) * SHALLOW).is_multiple_of(4 * group));
        if narrow && !self.integrated && shape.tile[0] == 4 && d.k <= SHORT && whole {
            shape.depth = SHALLOW;
        }
        let most = if split { d.k.div_ceil(MIN_PART).max(1) } else { 1 };
        Self::cut_into(d, shape, (MIN_GROUPS / shape.groups(d).max(1)).clamp(1, most))
    }

    /// The same for a very long inner axis over `images`: it keeps large tiles, which read less, and cuts
    /// it instead, between images or into as many parts for all: others take up to half as long again.
    pub(super) fn cut_long(&self, d: &MatMul, images: usize) -> Cut {
        let mut shape = self.shape(d, 1, false);
        // Smaller ones where they leave a fifth less of the last groups empty.
        for (x, len) in [d.m, d.n].into_iter().enumerate() {
            while shape.tile[x] > 4 && 5 * len.next_multiple_of(shape.block(x) / 2) <= 4 * len.next_multiple_of(shape.block(x)) {
                shape.tile[x] /= 2;
            }
        }
        // A single group for all columns, where two of the usual size would leave a quarter of them empty.
        let one = Shape { tile: [4, COLUMNS], ..shape };
        let room = self.device.limits().max_compute_workgroup_storage_size as usize;
        if shape.tile[0] == 4 && shape.side == [16, 8] && (129..=one.block(1)).contains(&d.n) && one.shared() <= room {
            shape = one;
        }
        let groups = shape.groups(d);
        let most = (AT_ONCE * ((32 << 10) / shape.shared()).clamp(1, 2) / groups).max(1);
        let parts = if most >= images { most / images * images } else { (1..=most).rev().find(|p| images.is_multiple_of(*p)).unwrap_or(1) };
        if d.k / LONG_PART < parts {
            return self.cut(d, true);
        }
        Self::cut_into(d, shape, parts)
    }

    fn cut_into(d: &MatMul, shape: Shape, parts: usize) -> Cut {
        let step = d.k.div_ceil(parts).next_multiple_of(4).max(4);
        Cut { shape, step, parts: d.k.div_ceil(step).max(1) }
    }

    /// Runs a product over `out`, for which `d` only gives the sizes.
    pub(super) fn formed(&self, out: &Buf, [a, b]: [&Buf; 2], d: &MatMul, cut: Cut, form: &Form, more: &[usize]) {
        let Cut { shape: s, step, parts } = cut;
        let size = [d.n.div_ceil(s.block(1)), d.m.div_ceil(s.block(0)), d.batch * parts];
        assert!(size.iter().all(|&g| g <= MAX_GROUPS), "matmul {d:?} is too large for one dispatch");
        let ([down, across], [p, q]) = (s.tile, s.side);
        let shallow = if s.depth == SHALLOW { "_shallow" } else { "" };
        let key = format!("{PRODUCT}{down}x{across}_{p}x{q}{shallow}_{}", form.key);
        let params = [d.m, d.k, d.n, step, parts].iter().chain(more).map(|&v| v as u32).collect();
        let inputs = [raw(a), raw(b)];
        self.run_into(&key, || source(s, form), raw(out), &inputs, params, size.map(|v| v as u32));
    }

    /// [`Backend::matmul`].
    pub(super) fn product(&self, a: &Buf, b: &Buf, d: &MatMul) -> Buf {
        let &MatMul { batch, m, k, n, ta, tb } = d;
        let mut cut = self.cut(d, true);
        if !self.integrated {
            let most = k.div_ceil(MIN_PART).max(1);
            cut = Self::cut_into(d, cut.shape, (BUSY / cut.shape.groups(d).max(1)).clamp(1, most));
        }
        let side = cut.shape.block(0);
        let half = raw(a) == raw(b) && ta != tb && crate::backend::halves_pay(m, k) && side == cut.shape.block(1);
        if half {
            // The groups above the diagonal have nothing to do: more parts make up for them.
            let busy = batch * m.div_ceil(side) * (m.div_ceil(side) + 1) / 2;
            cut = Self::cut_into(d, cut.shape, MIN_GROUPS.div_ceil(busy).clamp(1, k.div_ceil(MIN_PART)));
        }
        let along = [!ta, tb];
        let wide = |x: usize, outer: usize, buf: &Buf| {
            (if along[x] { k } else { outer }).is_multiple_of(4) && raw(buf).size().is_multiple_of(16)
        };
        let out: Buf = Arc::new(self.alloc(batch * cut.parts * m * n));
        let fours = !half && !along[1] && n.is_multiple_of(4) && raw(&out).size().is_multiple_of(16);
        let form = plain(along, [wide(0, m, a), wide(1, n, b)], half, fours);
        self.formed(&out, [a, b], d, cut, &form, &[side][..half as usize]);
        if cut.parts > 1 { self.reduce(DType::F32, Reduce::Sum, &out, batch, cut.parts, m * n) } else { out }
    }
}

fn source(shape: Shape, form: &Form) -> String {
    let Shape { depth, tile, side } = shape;
    let group = side[0] * side[1];
    let block = [shape.block(0), shape.block(1)];
    let names = ["a", "b"];
    let &Form { types, along, wide, half, .. } = form;
    debug_assert!(!wide || !along[1]);
    let mut s = header(types[2], &[("a", types[0]), ("b", types[1])]);
    for (x, name) in names.iter().enumerate() {
        s += &format!(
            "var<workgroup> t{name}: array<vec4<f32>, {}>;\n",
            2 * depth * block[x] / 4
        );
    }
    s += &form.source;
    s += &format!(
        "@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m = p[0]; let k = p[1]; let n = p[2];
    let z = id.z / p[4];
    let begin = id.z % p[4] * p[3];
    let end = min(k, begin + p[3]);
    // Every run of 32 covers 8 x 4 positions, so that it reads few addresses of the tiles at a time.
    let w = t / 32u;
    let tx = w % {runs}u * 8u + t % 8u;
    let ty = w / {runs}u * 4u + t % 32u / 8u;
    let i0 = id.y * {bm}u; let j0 = id.x * {bn}u;\n",
        runs = side[1] / 8,
        bm = block[0],
        bn = block[1],
    );
    if half {
        s += "    if (j0 > i0) { return; }\n";
    }
    // An invocation loads `loads` times four values of each tile. Along the inner axis the four are of
    // one row, and the rows of an invocation are 16 apart; across it they are of four neighbours.
    let loads = block.map(|b| b * depth / 4 / group);
    debug_assert!((0..2).all(|x| loads[x] * group * 4 == block[x] * depth));
    let lines = block.map(|b| b / 4);
    for (x, name) in names.iter().enumerate() {
        for e in 0..loads[x] {
            let (inner, outer, slot) = if along[x] {
                let q = depth / 4;
                (
                    format!("e{name}{e} % {q}u * 4u"),
                    format!("e{name}{e} / {q}u"),
                    format!("e{name}{e} % {q}u * {}u + e{name}{e} / {q}u", 4 * lines[x]),
                )
            } else {
                (
                    format!("e{name}{e} / {}u", lines[x]),
                    format!("e{name}{e} % {}u * 4u", lines[x]),
                    format!("e{name}{e}"),
                )
            };
            let origin = if x == 0 { "i0" } else { "j0" };
            s += &format!(
                "    let e{name}{e} = t + {}u;
    let l{name}{e} = {inner}; let h{name}{e} = prep_{name}(z, {origin} + {outer}); let s{name}{e} = {slot};\n",
                e * group
            );
        }
    }
    let read = |first: &str, var: &str| -> String {
        (0..2)
            .flat_map(|x| (0..loads[x]).map(move |e| (names[x], e)))
            .map(|(a, e)| {
                format!("        {var}{a}{e} = read_{a}(h{a}{e}, {first} + l{a}{e}, end);\n")
            })
            .collect()
    };
    let store = |half: &str| -> String {
        (0..2)
            .flat_map(|x| (0..loads[x]).map(move |e| (x, e)))
            .map(|(x, e)| {
                let (a, all) = (names[x], depth * block[x] / 4);
                format!("        t{a}[{half} * {all}u + s{a}{e}] = v{a}{e};\n")
            })
            .collect()
    };
    s += &read("begin", "var v");
    s += "    {\n";
    s += &store("0u");
    s += "    }\n    workgroupBarrier();\n";
    let quads = tile[1] / 4;
    for r in 0..tile[0] {
        for q in 0..quads {
            s += &format!("    var r{r}_{q} = vec4<f32>();\n");
        }
    }
    s += &format!(
        "    var cur = 0u;
    for (var l = begin; l < end; l += {depth}u) {{
        let next = l + {depth}u;
        if (next < end) {{\n{}        }}\n",
        read("next", "v")
    );
    for (x, name) in names.iter().enumerate() {
        s += &format!(
            "        let c{name} = cur * {}u + {};\n",
            depth * block[x] / 4,
            ["ty", "tx"][x]
        );
    }
    const LANES: [&str; 4] = ["x", "y", "z", "w"];
    for quarter in 0..depth / 4 {
        s += "        {\n";
        for (x, name) in names.iter().enumerate() {
            let line = lines[x];
            if along[x] {
                for r in 0..tile[x] {
                    s += &format!(
                        "            let {name}{r} = t{name}[c{name} + {}u];\n",
                        quarter * 4 * line + r * side[x]
                    );
                }
            } else {
                for kk in 0..4 {
                    for q in 0..tile[x] / 4 {
                        let at = (quarter * 4 + kk) * line + q * side[x];
                        s += &format!(
                            "            let {name}{kk}_{q} = t{name}[c{name} + {at}u];\n"
                        );
                    }
                }
            }
        }
        for (kk, lane) in LANES.iter().enumerate() {
            for q in 0..quads {
                if along[1] {
                    let of = |c: usize| format!("b{}.{lane}", q * 4 + c);
                    s += &format!(
                        "            let y{kk}_{q} = vec4<f32>({}, {}, {}, {});\n",
                        of(0),
                        of(1),
                        of(2),
                        of(3)
                    );
                } else {
                    s += &format!("            let y{kk}_{q} = b{kk}_{q};\n");
                }
            }
            for r in 0..tile[0] {
                let v = if along[0] {
                    format!("a{r}.{lane}")
                } else {
                    format!("a{kk}_{}.{}", r / 4, LANES[r % 4])
                };
                for q in 0..quads {
                    s += &format!(
                        "            r{r}_{q} = fma(vec4<f32>({v}), y{kk}_{q}, r{r}_{q});\n"
                    );
                }
            }
        }
        s += "        }\n";
    }
    s += &format!(
        "        cur = 1u - cur;\n        if (next < end) {{\n{}        }}\n        workgroupBarrier();\n    }}\n",
        store("cur")
    );
    // Where the values of an invocation go.
    let place = |x: usize, v: usize| {
        let (origin, t) = [("i0", "ty"), ("j0", "tx")][x];
        if along[x] {
            format!("{origin} + {}u + {t}", v * side[x])
        } else {
            format!("{origin} + ({}u + {t}) * 4u + {}u", v / 4 * side[x], v % 4)
        }
    };
    let written = if wide { quads } else { tile[1] };
    for c in 0..written {
        s += &format!("    let col{c} = {};\n    let to{c} = to_col(col{c});\n", place(1, if wide { 4 * c } else { c }));
    }
    for r in 0..tile[0] {
        s += &format!("    let row{r} = {};\n    if (row{r} < m) {{\n        let to = to_row(id.z, row{r});\n", place(0, r));
        for c in 0..written {
            let v = if wide { format!("r{r}_{c}") } else { format!("r{r}_{}.{}", c / 4, LANES[c % 4]) };
            s += &format!("        if (col{c} < n) {{ put(to, to{c}, {v}); }}\n");
        }
        s += "    }\n";
    }
    s + "}"
}
