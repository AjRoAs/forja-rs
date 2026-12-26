//! The steps of a large recurrent layer on the matrix units, for cards of NVIDIA with TF32 on: the steps of
//! `recurrent_tiles.rs`, with the product of weights and states made by subgroups from tiles of 16 x 16 `F16` values. A
//! layer of 512 units takes about 0.6 times as long.
//!
//! As in `units.rs`, each row of the weights and each state is divided by a power of two that brings its largest value to
//! between 1 and 2, and the sum multiplied by both. The weights go to tiles once for the whole sequence, and every group
//! brings the states of its sequences to workgroup memory in each step.

use super::packed_units::GROWN;
use super::recurrent_tiles::{STEPS, gates_source};
use super::units::{Stored, T};
use super::*;

/// Sequences of a group, a tile.
const BATCH: usize = T;
/// Units of a layer: from the first number that does not go in a single dispatch, and as many as fit in workgroup memory.
const UNITS: std::ops::RangeInclusive<usize> = 256..=1024;

/// How the groups share a step.
#[derive(Clone, Copy)]
struct Share {
    /// Tiles of 16 units of each gate in a group.
    across: usize,
    /// Parts of the inner axis, each for other subgroups.
    lanes: usize,
    /// Tiles that a subgroup asks for before it multiplies the ones it has.
    ahead: usize,
}
impl Share {
    /// From a sweep with 512 units, 16 sequences and two directions. A step has few groups, and a long inner axis is mostly waiting
    /// for memory, so more parts and more tiles on their way pay until the groups are too large.
    fn new(cell: Cell) -> Share {
        match cell {
            Cell::Tanh => Share { across: 2, lanes: 4, ahead: 2 },
            Cell::Gru | Cell::Lstm => Share { across: 1, lanes: 2, ahead: 2 },
        }
    }
    fn subgroups(self, cell: Cell) -> usize {
        cell.gates() * self.across * self.lanes
    }
}

fn source(cell: Cell, n: usize, keep: bool, subgroup: usize) -> String {
    let share = Share::new(cell);
    let (gates, Share { across, lanes, ahead }) = (cell.gates(), share);
    let tiles = gates * across;
    let (groups, units) = (tiles * lanes, across * T);
    let size = groups * subgroup;
    let near = T * T;
    let load = |to: &str, keep: &str, at: &str, k: usize| {
        format!(
            "let {to}i{k} = ({at} + {}u) * 16u;\n\
             {keep} {to}a{k} = coopLoadT<coop_mat16x16<f16, A>>(&hs[{to}i{k}], 16u);\n\
             let {to}j{k} = tile + {to}i{k};\n\
             {keep} {to}b{k} = coopLoad<coop_mat16x16<f16, B>>(&w[{to}j{k}], 16u);\n",
            k * T
        )
    };
    let every = |code: &dyn Fn(usize) -> String| (0..ahead).map(code).collect::<String>();
    // The states of the group, a tile of 16 sequences for each 16 units, and the power of two of each sequence. A subgroup
    // has whole sequences, to find it without another pass.
    let fours = n / 4 / subgroup;
    let every_four = |code: &dyn Fn(usize) -> String, between: &str| (0..fours).map(code).collect::<Vec<_>>().join(between);
    let product = format!(
        "{{
for (var b = g; b < {T}u; b += {groups}u) {{
    let row = base + min(b, rows - 1u) * stride + me;
    {bring}
    let m = power(subgroupMax({largest}));
    most[b] = m;
    {leave}
}}
workgroupBarrier();
let mine = g % {tiles}u;
let tile = ((dir * {gates}u + mine / {across}u) * {column}u + id.x % parts * {across}u + mine % {across}u) * {n}u * 16u;
let start = g / {tiles}u * {part}u; let end = start + {part}u;
var sum = coop_mat16x16<f32, C>();
{first}for (var l = start; l < end; l += {step}u) {{
    let next = select(l, l + {step}u, l + {step}u < end);
    {ask}{multiply}{turn}}}
let to = g * {near}u;
coopStoreT(sum, &sums[to], 16u);
workgroupBarrier();
}}
let size_q = most[min(q, {last}u)];
",
        bring = every_four(&|k| format!("let v{k} = o[row + {}u];", k * subgroup), " "),
        largest = (1..fours).fold("size4(v0)".into(), |all: String, k| format!("max({all}, size4(v{k}))")),
        leave = every_four(
            &|k| {
                format!(
                    "{{ let j = me + {}u; let at = (j / 4u * 16u + b) * 16u + j % 4u * 4u; let v = vec4<f16>(v{k} / m);\n\
                     hs[at] = v.x; hs[at + 1u] = v.y; hs[at + 2u] = v.z; hs[at + 3u] = v.w; }}",
                    k * subgroup
                )
            },
            "\n"
        ),
        column = n / T,
        part = n / lanes,
        step = ahead * T,
        first = every(&|k| load("t", "var", "start", k)),
        ask = every(&|k| load("n", "let", "next", k)),
        multiply = every(&|k| format!("sum = coopMultiplyAdd(ta{k}, tb{k}, sum);\n")),
        turn = every(&|k| format!("ta{k} = na{k}; tb{k} = nb{k};\n")),
        last = BATCH - 1,
    );
    // Four units of a gate from `4 uq` of the group, of the sequence `q`.
    let sum = |gate: usize| {
        let lane = |l: usize| {
            let at = format!("(({}u + uq / 4u) * 16u + q) * 16u + uq % 4u * 4u", l * tiles + gate * across);
            format!("vec4<f32>(sums[{at}], sums[{at} + 1u], sums[{at} + 2u], sums[{at} + 3u])")
        };
        let lanes: Vec<String> = (0..lanes).map(lane).collect();
        let row = format!("((dir * {gates}u + {gate}u) * n4 + unit) * 4u");
        format!("grown4({}, size_q, vec4<f32>(sw[{row}], sw[{row} + 1u], sw[{row} + 2u], sw[{row} + 3u]))", lanes.join(" + "))
    };
    let inputs = [("z", "vec4<f32>"), ("w", "f16"), ("b", "vec4<f32>"), ("sw", "f32")];
    let memory = format!(
        "{GROWN}fn grown4(v: vec4<f32>, x: f32, y: vec4<f32>) -> vec4<f32> {{
    return vec4<f32>(grown(v.x, x, y.x), grown(v.y, x, y.y), grown(v.z, x, y.z), grown(v.w, x, y.w));
}}
// The bits of a magnitude, which sort as the numbers do, but for infinity and NaN, which stay what they are.
fn finite(v: f32) -> u32 {{ let m = bitcast<u32>(v); return select(m, 0u, m >= 0x7f800000u); }}
fn size4(v: vec4<f32>) -> u32 {{ return max(max(finite(v.x), finite(v.y)), max(finite(v.z), finite(v.w))); }}
fn power(m: u32) -> f32 {{ return bitcast<f32>(max(m & 0x7f800000u, 0x800000u)); }}
var<workgroup> sums: array<f32, {}>;
var<workgroup> hs: array<f16, {}>;
var<workgroup> most: array<f32, {BATCH}>;\n",
        groups * near,
        T * n
    );
    let code = gates_source(cell, keep, [units, size], &inputs, &memory, &product, sum);
    format!("enable f16;\nenable wgpu_cooperative_matrix;\n{code}").replacen("t: u32) {", "t: u32, @builtin(subgroup_id) g: u32, @builtin(subgroup_invocation_id) me: u32) {", 1)
}

/// The weights of a layer in tiles, with the power of two of each row.
pub(super) struct Weights {
    tiles: Buf,
    scale: Buf,
}

impl Gpu {
    /// The weights of a layer whose steps go to the matrix units, or `None` if they do not.
    pub(super) fn step_weights(&self, w: &Buf, r: Recurrence) -> Option<Weights> {
        let units = self.units.filter(|u| self.tf32() && self.roomy && u.subgroup == 32)?;
        let limits = self.device.limits();
        let share = Share::new(r.cell);
        let size = (share.subgroups(r.cell) * units.subgroup) as u32;
        let fits = UNITS.contains(&r.hidden)
            && r.hidden.is_multiple_of(4 * units.subgroup)
            && r.hidden.is_multiple_of(share.lanes * share.ahead * T)
            && self.device.features().contains(wgpu::Features::SUBGROUP)
            && limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) >= size
            && limits.max_compute_workgroup_storage_size as usize >= 2 * T * r.hidden + 4 * share.subgroups(r.cell) * T * T + 4 * BATCH
            && limits.max_storage_buffers_per_shader_stage >= 6
            && self.unit_groups(r) <= MAX_GROUPS;
        if !fits {
            return None;
        }
        let stored = Stored { ty: DType::F32, batch: r.dirs, outer: r.cell.gates() * r.hidden, k: r.hidden, along_k: true };
        let tiled = self.tiled(w, stored)?;
        Some(Weights { tiles: tiled.buf, scale: tiled.scale? })
    }

    fn unit_groups(&self, r: Recurrence) -> usize {
        r.dirs * r.batch.div_ceil(BATCH) * r.hidden / (Share::new(r.cell).across * T)
    }

    /// Every step of a layer, whose first states are already in `out`.
    pub(super) fn unit_steps(&self, r: Recurrence, z: &Buf, w: &Weights, bias: &Buf, out: &Buf) {
        let subgroup = self.units.expect("the weights are in tiles").subgroup;
        let (n, units, keep) = (r.hidden, Share::new(r.cell).across * T, r.keep && r.cell != Cell::Tanh);
        let key = format!("{STEPS}units_{}_{n}_{keep}", r.cell as usize);
        let groups = self.unit_groups(r) as u32;
        let inputs = [z, &w.tiles, bias, &w.scale].map(raw);
        for step in 0..r.time {
            let p = [r.sequences(), r.time, n, r.cell.gates(), step, r.reverse as usize, r.batch, n, units, n / units];
            let p = p.map(|v| v as u32).to_vec();
            self.run_into(&key, || source(r.cell, n, keep, subgroup), raw(out), &inputs, p, [groups, 1, 1]);
        }
    }
}
