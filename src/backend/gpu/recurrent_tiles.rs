//! A step of a recurrent layer and of its gradient, for cards of NVIDIA: `native/recurrent_tiles.c` in WGSL. An
//! item multiplies tiles of 4 rows by 4 sequences, and reads weights and states straight from the cache of its
//! core instead of local memory. Units are multiples of 4, and everything goes in vectors of 4.

use super::layers::GATE_FN;
use super::*;

/// The keys of these shaders start so. They are compiled without checks: the sizes come from a [`Recurrence`]
/// that the buffers fit, every index is cut to them, and local memory is written before it is read.
pub(super) const STEPS: &str = "recurrent_tiles_";
const ITEMS: usize = 256;
const BATCH: usize = 16;
/// Blocks of 4 columns that an item asks for before it uses the first. With 2, 4 and 8 the steps of an LSTM of 512
/// units took from 1.2 to 1.5 times as long.
const AHEAD: usize = 1;

/// How a group shares a product: rows of the weights, and units of the layer.
#[derive(Clone, Copy)]
struct Tile {
    slots: usize,
    units: usize,
}
impl Tile {
    /// The gradient has many more columns than rows: fewer rows in each group make enough groups for the whole
    /// card, and more items to share the columns.
    fn new(cell: Cell, gradient: bool) -> Tile {
        if gradient { Tile { slots: 16, units: 16 } } else { Tile { slots: 64, units: 64 / cell.gates().next_power_of_two() } }
    }
    fn lanes(self) -> usize {
        ITEMS / self.slots
    }

    /// Columns that the weights must have a multiple of, with zeros after the last input. Without them each read
    /// was behind a branch, and a step took several times longer.
    fn whole(self) -> usize {
        AHEAD * 4 * self.lanes()
    }

    /// Adds the rows by the columns of the item to `sums`. `input(b, j)` is the vector of inputs `j..j + 4` of
    /// sequence `b` of the group.
    fn product(self, columns: &str, input: &str) -> String {
        let (quads, stride) = (self.slots / 4, 4 * self.lanes());
        let mut ask = String::new();
        let mut names = String::new();
        let mut multiply = String::new();
        for k in 0..AHEAD {
            ask += &format!("{{ let c = j0 + {}u; let j = min(c, {columns} - 4u);\n", k * stride);
            for e in 0..4 {
                let i = 4 * k + e;
                names += &format!("var u{i}: vec4<f32>; var v{i}: vec4<f32>;\n");
                ask += &format!("u{i} = w[w0 + (c + {e}u) * {quads}u + tx]; {{ let b = min(ty + {e}u, rows - 1u); v{i} = {input}; }}\n");
            }
            ask += "}\n";
            for (e, (c, x)) in (0..4).flat_map(|e| ["x", "y", "z", "w"].into_iter().enumerate().map(move |c| (e, c))) {
                multiply += &format!("a{e} = fma(u{}, vec4<f32>(v{}.{x}), a{e});\n", 4 * k + c, 4 * k + e);
            }
        }
        let store: String = (0..4).map(|e| format!("sums[(lane * {BATCH}u + ty + {e}u) * {quads}u + tx] = a{e};\n")).collect();
        format!(
            "{{\nvar a0 = vec4<f32>(); var a1 = a0; var a2 = a0; var a3 = a0;\n\
             for (var j0 = lane * 4u; j0 < {columns}; j0 += {}u) {{\n{names}{ask}{multiply}}}\n{store}workgroupBarrier();\n}}\n",
            AHEAD * stride
        )
    }
    /// The sums of 4 units and a gate for the sequence `q`.
    fn sum(self, gate: usize) -> String {
        let quads = self.slots / 4;
        let one = |l: usize| format!("sums[({}u + q) * {quads}u + {}u + uq]", l * BATCH, gate * self.units / 4);
        (0..self.lanes()).map(one).collect::<Vec<_>>().join(" + ")
    }

    /// What the gradient begins with.
    fn start(self, inputs: &[(&str, &str)]) -> String {
        start(inputs, &self.memory(), [self.units, ITEMS]) + &self.item()
    }
    fn memory(self) -> String {
        format!("var<workgroup> sums: array<vec4<f32>, {}>;\n", self.lanes() * BATCH * self.slots / 4)
    }
    /// The part of the product that an item has.
    fn item(self) -> String {
        let quads = self.slots / 4;
        format!(
            "    let w0 = (dir * parts + id.x % parts) * p[7] * {quads}u;
    let tx = t % {quads}u; let ty = t / {quads}u % 4u * 4u; let lane = t / {}u;\n",
            self.slots
        )
    }
}

/// What the kernels begin with, with the parameters of the kernels in C and groups of `items`. `n4` is the units in fours,
/// and an item has the units `4 unit..` of sequence `line`, if there are.
fn start(inputs: &[(&str, &str)], memory: &str, [units, items]: [usize; 2]) -> String {
    header("vec4<f32>", inputs)
        + GATE_FN
        + TANH_FN
        + &format!(
            "fn th4(x: vec4<f32>) -> vec4<f32> {{ return vec4<f32>(th(x.x), th(x.y), th(x.z), th(x.w)); }}
fn gate4(x: vec4<f32>) -> vec4<f32> {{ return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(min(-x, vec4<f32>(88.0)))); }}
{memory}@compute @workgroup_size({items})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let all = p[0]; let time = p[1]; let n = p[2]; let n4 = n / 4u; let step = p[4]; let parts = p[9];
    let blocks = (p[6] + {BATCH}u - 1u) / {BATCH}u;
    let dir = id.x / parts / blocks; let first = id.x / parts % blocks * {BATCH}u;
    let rows = min(p[6] - first, {BATCH}u); let seq = dir * p[6] + first;
    let back = (p[5] ^ dir) == 1u;
    let q = t / {per}u; let uq = t % {per}u; let unit = id.x % parts * {per}u + uq; let line = seq + q;
    let there = q < rows && unit < n4;
",
            per = units / 4,
        )
}

fn step_source(cell: Cell, keep: bool) -> String {
    let tile = Tile::new(cell, false);
    let product = tile.item() + &tile.product("n", "o[base + b * stride + j / 4u]");
    let inputs = [("z", "vec4<f32>"), ("w", "vec4<f32>"), ("b", "vec4<f32>")];
    gates_source(cell, keep, [tile.units, ITEMS], &inputs, &tile.memory(), &product, |gate| tile.sum(gate))
}

/// A step for groups of `items` with some units of the layer: `product` is the code that multiplies the weights by the states, and
/// `sum(gate)` what it gave for the 4 units of an item.
pub(super) fn gates_source(
    cell: Cell,
    keep: bool,
    [units, items]: [usize; 2],
    inputs: &[(&str, &str)],
    memory: &str,
    product: &str,
    sum: impl Fn(usize) -> String,
) -> String {
    let gates = cell.gates();
    let value = |g: usize| format!("(z[zi + {g}u * n4] + b[bi + {}u * n4]) + (({}) + b[bi + {g}u * n4])", gates + g, sum(g));
    let trace: String = (0..4).map(|k| format!("o[trace + {k}u * n4] = g{k};\n")).collect();
    let trace = if keep { format!("let trace = (all * (time + 4u) + place * 4u) * n4 + unit;\n{trace}") } else { String::new() };
    let work = match cell {
        Cell::Tanh => format!("let s = th4({});\n", value(0)),
        Cell::Gru => format!(
            "let g0 = gate4({}); let g1 = gate4({}); let g3 = ({}) + b[bi + 2u * n4];
let g2 = th4((z[zi + 2u * n4] + b[bi + 5u * n4]) + g0 * g3);
let s = (vec4<f32>(1.0) - g1) * g2 + g1 * o[base + q * stride + unit];\n{trace}",
            value(0),
            value(1),
            sum(2)
        ),
        Cell::Lstm => format!(
            "let g0 = gate4({}); let g1 = gate4({}); let g2 = th4({}); let g3 = gate4({});
let now = g1 * o[last + all * n4] + g0 * g2;
o[last + all * n4] = now;
let s = g3 * th4(now);\n{trace}{}",
            value(0),
            value(1),
            value(2),
            value(3),
            if keep { "o[(all * (5u * time + 4u) + place) * n4 + unit] = now;\n" } else { "" }
        ),
    };
    start(inputs, memory, [units, items])
        + &format!(
            "    let at = select(step, time - 1u - step, back);
    var base = (seq * time + select(at - 1u, at + 1u, back)) * n4; var stride = time * n4;
    if (step == 0u) {{ base = (all * (time + 2u) + seq) * n4; stride = n4; }}
    {product}if (!there) {{ return; }}
    let place = line * time + at; let zi = place * {gates}u * n4 + unit; let bi = 2u * dir * {gates}u * n4 + unit;
    let last = (all * time + line) * n4 + unit;
    {work}o[place * n4 + unit] = s;
    if (step + 1u == time) {{ o[last] = s; }}
}}"
        )
}

fn back_source(cell: Cell) -> String {
    let (tile, gates) = (Tile::new(cell, true), cell.gates());
    let one = "vec4<f32>(1.0)";
    // What reached the product of the last gate of a GRU went through the reset gate.
    let input = match cell {
        Cell::Gru => "o[select(((seq + b) * time + after) * 3u * n4 + j / 4u, (extra + (seq + b) * time + after) * n4 + (j - 2u * n) / 4u, j >= 2u * n)]".into(),
        _ => format!("o[((seq + b) * time + after) * {gates}u * n4 + j / 4u]"),
    };
    let work = match cell {
        Cell::Tanh => format!("let h = kept[place * n4 + unit];\no[d] = dh * ({one} - h * h);\n"),
        Cell::Gru => format!(
            "let h = kept[select(old, all * (time + 2u) + line, step == 1u) * n4 + unit];
let dn = dh * ({one} - g1) * ({one} - g2 * g2);
o[d] = dn * g3 * (g0 * ({one} - g0));
o[d + n4] = dh * (h - g2) * (g1 * ({one} - g1));
o[d + 2u * n4] = dn;
o[(extra + place) * n4 + unit] = dn * g0;
o[direct] = dh * g1;\n"
        ),
        Cell::Lstm => format!(
            "let c = th4(kept[(cells + place) * n4 + unit]);
let before = kept[select(cells + old, all * (time + 3u) + line, step == 1u) * n4 + unit];
var dc = vec4<f32>();
if (step == time) {{ dc = grad[(all * (time + 1u) + line) * n4 + unit]; }} else {{ dc = o[sc]; }}
dc += dh * g3 * ({one} - c * c);
o[d] = dc * g2 * (g0 * ({one} - g0));
o[d + n4] = dc * before * (g1 * ({one} - g1));
o[d + 2u * n4] = dc * g0 * ({one} - g2 * g2);
o[d + 3u * n4] = dh * c * (g3 * ({one} - g3));
o[sc] = dc * g1;\n"
        ),
    };
    let trace: String = (0..4).map(|k| format!("let g{k} = kept[trace + {k}u * n4];\n")).collect();
    let trace = if gates > 1 { format!("let trace = (all * (time + 4u) + place * 4u) * n4 + unit;\n{trace}") } else { String::new() };
    tile.start(&[("kept", "vec4<f32>"), ("w", "vec4<f32>"), ("grad", "vec4<f32>")])
        + &format!(
            "    let after = select(step, time - 1u - step, back);
    let states = all * time * {gates}u; let extra = states + 3u * all; let cells = all * (5u * time + 4u);
    if (step < time) {}if (!there) {{ return; }}
    let at = select(step - 1u, time - step, back);
    let place = line * time + at; let old = line * time + select(at - 1u, at + 1u, back);
    let sh = (states + line) * n4 + unit; let sc = sh + all * n4; let direct = sc + all * n4;
    var dh = vec4<f32>();
    if (step < time) {{ dh = {}; {}}}
    if (step == 0u) {{ o[sh] = dh; {}return; }}
    dh += grad[place * n4 + unit];
    if (step == time) {{ dh += grad[(all * time + line) * n4 + unit]; }}
    let d = place * {gates}u * n4 + unit;
    {trace}{work}}}",
            tile.product(&format!("{gates}u * n"), &input),
            tile.sum(0),
            if cell == Cell::Gru { "dh += o[direct]; " } else { "" },
            if cell == Cell::Lstm { "" } else { "o[sc] = vec4<f32>(); " },
        )
}

impl Gpu {
    /// Whether the steps of a layer go in tiles.
    pub(super) fn steps_in_tiles(&self, r: Recurrence) -> bool {
        let limits = self.device.limits();
        self.roomy
            && r.hidden.is_multiple_of(4)
            && limits.max_compute_invocations_per_workgroup as usize >= ITEMS
            && limits.max_compute_workgroup_storage_size as usize >= ITEMS * BATCH * 4
    }
    /// Units of a group, and what the columns of the weights are a multiple of.
    pub(super) fn tile_sizes(r: Recurrence, gradient: bool) -> [usize; 2] {
        let tile = Tile::new(r.cell, gradient);
        [tile.units, tile.whole()]
    }

    /// The weights that multiply each unit, `gates * hidden`, for the gradient: 16 units to a group.
    pub(super) fn turned_weights(&self, w: &Buf, r: Recurrence, [wide, parts]: [usize; 2]) -> Buf {
        let len = r.dirs * parts * wide * 16;
        let size = grid(len);
        let source = || {
            let body = "let n = p[2]; let rows = p[3]; let part = i / 16u / p[4]; let j = i / 16u % p[4];
let unit = part % p[5] * 16u + i % 16u;
o[i] = 0.0;
if (unit < n && j < rows) { o[i] = a[(part / p[5] * rows + j) * n + unit]; }";
            elementwise("f32", &[("a", "f32")], body)
        };
        let p = [size[0] as usize * GROUP, len, r.hidden, r.cell.gates() * r.hidden, wide, parts].map(|v| v as u32);
        self.run("recurrent_weights_16", source, &[raw(w)], p.to_vec(), len, size)
    }

    pub(super) fn tile_step(&self, r: Recurrence, gradient: bool, out: &Buf, inputs: &[&wgpu::Buffer], p: Vec<u32>, groups: u32) {
        let key = format!("{STEPS}{gradient}_{}_{}", r.cell as usize, r.keep);
        let source = || if gradient { back_source(r.cell) } else { step_source(r.cell, r.keep && r.cell != Cell::Tanh) };
        self.run_into(&key, source, raw(out), inputs, p, [groups, 1, 1]);
    }
}
