//! Products of `f32` activations and weights as they are stored: `[m, k]` by the transpose of `[n, k]`.
//!
//! A weight is read and unpacked once for up to 16 rows of activations. What decides the speed is how
//! many cache lines 32 neighbouring invocations touch. Here 8 of them take 4 values each of the same
//! run of 32, so they share a line of activations and a block of weights, and the four eights of the 32
//! take the same run of other rows of weights: one line of activations for all.

use super::few::{levels, most_rows};
use super::*;

/// Rows of weights per invocation, and per workgroup.
const COLUMNS: usize = 4;
const TEAM_COLUMNS: usize = 16;

/// Rows of activations per invocation for `m` of them: 16, unless half of them would be missing.
fn rows_at_once(m: usize) -> usize {
    match m {
        1 => 1,
        2..=4 => 4,
        5..=8 | 17..=24 => 8,
        _ => 16,
    }
}

impl Gpu {
    /// [`Backend::matmul_packed`]. Widening the weights first never was faster for rows that are whole
    /// runs of 32.
    pub(super) fn packed_product(&self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3]) -> Option<Buf> {
        if !k.is_multiple_of(32) {
            let most = if self.integrated { 32 } else { 64 };
            return (!crate::backend::widen_packed(ty, m, n * k, [most; 2])).then(|| self.halves(a, w, ty, [m, k, n]));
        }
        if ty.is_quantized()
            && self.tf32()
            && let Some(y) = self.packed_units(a, w, ty, [m, k, n])
        {
            return Some(y);
        }
        let mut inputs = vec![raw(a), raw(w)];
        if ty.is_grid() {
            inputs.push(self.grids());
        }
        if m <= most_rows(ty, k) {
            return Some(self.few_rows(&inputs, ty, [m, k, n]));
        }
        let rows = rows_at_once(m);
        let limits = self.device.limits();
        let wide = limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) >= 256;
        let group = if wide { 256 } else { 64 };
        // What the workgroup memory holds besides a table: the sums of this many rows of each invocation.
        let round = ((limits.max_compute_workgroup_storage_size as usize - 64) / (16 * group)).clamp(1, rows);
        let round = 1 << round.ilog2();
        // Tiles of rows that pass over all the weights before the next ones do: their activations have
        // to stay in the cache, of 2 MiB in an integrated GPU.
        let cache = if self.integrated { 1 << 18 } else { 1 << 22 };
        let tiles = m.div_ceil(rows);
        let along_m = (cache / (rows * k)).clamp(1, tiles);
        let groups = tiles.next_multiple_of(along_m) * n.div_ceil(TEAM_COLUMNS);
        let across = groups.min(MAX_GROUPS);
        let size = [across as u32, groups.div_ceil(across) as u32, 1];
        let params = [m, k, n, along_m, across].map(|v| v as u32).to_vec();
        let source = || product(ty, group, rows, round);
        Some(self.run(&format!("tiles_{ty:?}_{rows}"), source, &inputs, params, m * n, size))
    }

    /// The product with `F16` or `BF16` weights in rows of any length, 4 rows of `a` at a time. 32
    /// neighbouring invocations share a row of `w` and add up what they got.
    fn halves(&self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3]) -> Buf {
        let along_m = m.div_ceil(4);
        let size = grid(along_m * n.div_ceil(GROUP / 32) * GROUP);
        let params = [m, k, n, along_m, size[0] as usize].map(|v| v as u32).to_vec();
        let source = || {
            format!(
                "{}{}
var<workgroup> part: array<vec4<f32>, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m = p[0]; let k = p[1]; let n = p[2];
    let g = id.x + id.y * p[4];
    let lane = t % 32u;
    let i0 = g % p[3] * 4u;
    let j = g / p[3] * {}u + t / 32u;
    let rows = min(vec4<u32>(i0, i0 + 1u, i0 + 2u, i0 + 3u), vec4<u32>(m - 1u)) * k;
    var acc = vec4<f32>();
    if (j < n) {{
        for (var l = lane; l < k; l += 32u) {{
            let at = rows + l;
            acc += vec4<f32>(a[at.x], a[at.y], a[at.z], a[at.w]) * half(j * k + l);
        }}
    }}
    part[t] = acc;
    workgroupBarrier();
    for (var d = 16u; d > 0u; d /= 2u) {{
        if (lane < d) {{ part[t] += part[t + d]; }}
        workgroupBarrier();
    }}
    if (lane == 0u && j < n) {{
        for (var i = 0u; i < min(4u, m - min(i0, m)); i++) {{ o[(i0 + i) * n + j] = part[t][i]; }}
    }}
}}",
                header("f32", &[("a", "f32"), ("w", "u32")]),
                unpack_fn(ty),
                GROUP / 32,
            )
        };
        self.run(&format!("halves_{ty:?}"), source, &[raw(a), raw(w)], params, m * n, size)
    }
}

fn product(ty: DType, group: usize, rows: usize, round: usize) -> String {
    use std::fmt::Write;
    let shares = group / 32;
    // Invocations that add up the same results.
    let adders = shares * 8;
    let each = |f: &dyn Fn(usize) -> String| (0..rows).map(f).collect::<String>();
    let first = each(&|i| format!("    let x{i} = (min(i0 + {i}u, m - 1u) * k + q * 4u) / 4u;\n    var s{i} = vec4<f32>();\n"));
    let step = each(&|i| format!("            s{i} += a[x{i} + run * 8u] * y;\n"));
    let mut sums = String::new();
    for start in (0..rows).step_by(round) {
        if start > 0 {
            sums += "    workgroupBarrier();\n";
        }
        for i in 0..round {
            writeln!(sums, "    part[t * {round}u + {i}u] = s{};", start + i).unwrap();
        }
        // First over the eight of a share, then over the shares.
        write!(
            sums,
            "    workgroupBarrier();
    {{
        var y = array<vec4<f32>, {round}>();
        for (var i = adder; i < {round}u * 8u; i += {adders}u) {{
            let row = i / 8u; let h = i % 8u;
            if (h < {shares}u) {{
                for (var e = 0u; e < 8u; e++) {{ y[i / {adders}u] += part[(base + h * 32u + e) * {round}u + row]; }}
            }}
        }}
        workgroupBarrier();
        for (var i = adder; i < {round}u * 8u; i += {adders}u) {{
            if (i % 8u < {shares}u) {{ part[(base + i % 8u * 32u) * {round}u + i / 8u] = y[i / {adders}u]; }}
        }}
        workgroupBarrier();
        if (adder < {round}u && j0 < n && i0 + {start}u + adder < m) {{
            var all = vec4<f32>();
            for (var h = 0u; h < {shares}u; h++) {{ all += part[(base + h * 32u) * {round}u + adder]; }}
            let to = (i0 + {start}u + adder) * n + j0;
            for (var j = 0u; j < min(4u, n - j0); j++) {{ o[to + j] = all[j]; }}
        }}
    }}
"
        )
        .unwrap();
    }
    let inputs = [("a", "vec4<f32>"), ("w", "u32"), ("points", "u32")];
    let four = match ty {
        DType::F16 => {
            "let h = run * 16u + q * 2u;
    return vec4<f32>(unpack2x16float(w[h]), unpack2x16float(w[h + 1u]));"
        }
        DType::BF16 => {
            "let h = run * 16u + q * 2u;
    let y = vec2<u32>(w[h], w[h + 1u]);
    return bitcast<vec4<f32>>(vec4<u32>(y.x << 16u, y.x & 0xffff0000u, y.y << 16u, y.y & 0xffff0000u));"
        }
        _ => {
            "let b = run / RUNS * WORDS;
    let s = run % RUNS;
    return (level(b, s, q) - LEVEL) * scale(b, s, q / 4u) + shift(b, s, q / 4u);"
        }
    };
    let (levels, fill) = if ty.is_quantized() { levels(ty) } else { (String::new(), "") };
    format!(
        "{}{}{levels}
var<workgroup> part: array<vec4<f32>, {}>;
fn four(run: u32, q: u32) -> vec4<f32> {{
    {four}
}}
@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m = p[0]; let k = p[1]; let n = p[2];
    let teams = (n + {}u) / {TEAM_COLUMNS}u;
    let whole = id.x + id.y * p[4];
    let g = whole % (p[3] * teams);
    let i0 = (whole / (p[3] * teams) * p[3] + g % p[3]) * {rows}u;
    if (i0 >= m) {{ return; }}
{fill}    let q = t % 8u;
    let team = t / 8u % 4u;
    let share = t / 32u;
    // The first of those that add up with this one, and its place among them.
    let base = team * 8u;
    let adder = share * 8u + q;
    let j0 = g / p[3] * {TEAM_COLUMNS}u + team * {COLUMNS}u;
{first}    if (j0 < n) {{
        // Rows past the end read the last one: their results are not written.
        // Runs count from the start of the matrix: a row of MXFP4 may start in a pair of blocks.
        let w0 = (min(vec4<u32>(j0, j0 + 1u, j0 + 2u, j0 + 3u), vec4<u32>(n - 1u))) * (k / 32u);
        for (var run = share; run < k / 32u; run += {shares}u) {{
            let y = mat4x4<f32>(four(w0.x + run, q), four(w0.y + run, q), four(w0.z + run, q), four(w0.w + run, q));
{step}        }}
    }}
{sums}}}",
        header("f32", &inputs[..2 + ty.is_grid() as usize]),
        unpack_fn(ty),
        group * round,
        TEAM_COLUMNS - 1,
    )
}
