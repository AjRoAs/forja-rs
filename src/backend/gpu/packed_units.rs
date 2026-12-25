//! Products with quantized weights on the matrix units of [`super::units`], for TF32.
//!
//! The activations are copied to tiles of `F16`. The weights are not, which would cost more than the
//! product: each subgroup unpacks the ones it needs next into workgroup memory and multiplies them
//! from there. A row of either side keeps the scale of its largest value apart, as in `units.rs`.
//! Those of the weights are found once and stay with their buffer.

use super::few::levels;
use super::units::Units;
use super::*;
use std::fmt::Write;

/// Side of a tile.
const T: usize = 16;
/// Rows of activations up to which the exact kernels are as fast.
const EXACT: usize = 8;

/// Tiles of the result that a subgroup computes, down and across, and tiles along the inner axis that
/// it unpacks at a time.
#[derive(Clone, Copy)]
struct Shape {
    down: usize,
    across: usize,
    steps: usize,
    /// Pieces of the inner axis, each one for other subgroups: few rows alone do not fill the GPU.
    parts: usize,
}

impl Shape {
    /// From sweeps on an RTX 5060 Ti and a Radeon 880M.
    fn of(integrated: bool, m: usize, k: usize) -> Shape {
        let (down, across, steps, parts) = match (integrated, m) {
            (true, ..=32) => (1, 1, 2, 1),
            (true, _) => (4, 2, 1, 1),
            (false, ..=32) => (1, 1, 4, 8),
            (false, ..=64) => (4, 1, 4, 2),
            (false, _) => (8, 2, 2, 1),
        };
        // Rows are whole runs of 32 values, two tiles.
        let steps = if k.is_multiple_of(steps * T) { steps } else { 2 };
        let parts = if k.is_multiple_of(steps * T * parts) { parts } else { 1 };
        Shape { down, across, steps, parts }
    }
}

impl Gpu {
    /// [`Backend::matmul_packed`] in TF32, for rows that are whole runs of 32. `None` without matrix
    /// units or where they do not pay.
    pub(super) fn packed_units(&self, a: &Buf, w: &Buf, ty: DType, [m, k, n]: [usize; 3]) -> Option<Buf> {
        let units = self.units?;
        if m <= EXACT {
            return None;
        }
        let shape = Shape::of(self.integrated, m, k);
        let size = [n.div_ceil(T * shape.across), m.div_ceil(T * shape.down), shape.parts];
        if size[0] > MAX_GROUPS || size[1] > MAX_GROUPS {
            return None;
        }
        let spread = |rows: usize| {
            let across = rows.min(MAX_GROUPS);
            (across, [across as u32, rows.div_ceil(across) as u32, 1])
        };
        let (across, groups) = spread(m);
        let up = m.next_multiple_of(T);
        // Two values to a word, and an exponent per row in the first of 4 values.
        let words = up * k / 2 + up * 2;
        let params = [across, m, k].map(|v| v as u32).to_vec();
        let a = self.run("packed_tiles", tiles, &[raw(a)], params, words, groups);

        let make = || {
            let (across, groups) = spread(n);
            let params = [across, n, k].map(|v| v as u32).to_vec();
            self.run(&format!("packed_scale_{ty:?}"), || scales(ty), &[raw(w)], params, n, groups)
        };
        let known = w.downcast_ref::<GpuBuf>().map(|w| w.scales.get_or_init(|| (ty, k, make())));
        let scale = match known {
            Some((t, row, scale)) if (*t, *row) == (ty, k) => scale.clone(),
            _ => make(),
        };
        let mut inputs = vec![raw(&a), raw(w), raw(&scale)];
        if ty.is_grid() {
            inputs.push(self.grids());
        }
        let Shape { down, across, steps, parts } = shape;
        let key = format!("packed_units_{ty:?}_{down}_{across}_{steps}_{parts}");
        let params = [m, k, n].map(|v| v as u32).to_vec();
        let size = size.map(|v| v as u32);
        let y = self.run(&key, || product(&units, ty, shape), &inputs, params, m * n * parts, size);
        if parts == 1 {
            return Some(y);
        }
        let size = grid(m * n);
        let params = [size[0] as usize * GROUP, m * n, m, n, k].map(|v| v as u32).to_vec();
        let source = || join(parts);
        Some(self.run(&format!("packed_join_{parts}"), source, &[raw(&y), raw(&a), raw(&scale)], params, m * n, size))
    }
}

/// The rows of activations as tiles of 16 x 16 `F16` values, each one divided by a power of two that
/// brings its largest finite value to between 1 and 2, whose exponent goes after the tiles.
fn tiles() -> String {
    format!(
        "enable f16;\n{}
var<workgroup> part: array<u32, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0];
    let m = p[1]; let k = p[2];
    if (row >= m) {{ return; }}
    // The bits of magnitudes sort as the numbers do.
    var most = 0u;
    for (var l = t; l < k / 4u; l += {GROUP}u) {{
        let v = bitcast<vec4<u32>>(a[row * (k / 4u) + l]) & vec4<u32>(0x7fffffffu);
        let f = select(v, vec4<u32>(), v >= vec4<u32>(0x7f800000u));
        most = max(most, max(max(f.x, f.y), max(f.z, f.w)));
    }}
    part[t] = most;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] = max(part[t], part[t + h]); }}
        workgroupBarrier();
    }}
    let bits = max(part[0] & 0x7f800000u, 0x800000u);
    let first = row / 16u * (k / 16u) * 64u + row % 16u * 4u;
    for (var l = t; l < k / 4u; l += {GROUP}u) {{
        o[first + l / 4u * 64u + l % 4u] = vec4<f16>(a[row * (k / 4u) + l] / bitcast<f32>(bits));
    }}
    if (t == 0u) {{ o[(m + 15u) / 16u * 4u * k + row] = vec4<f16>(f16(i32(bits >> 23u) - 127)); }}
}}",
        header("vec4<f16>", &[("a", "vec4<f32>")]),
    )
}

/// For every row of weights the power of two that divides them to below 2, from the scales of its
/// blocks: no value is larger than what the farthest code from zero gives.
fn scales(ty: DType) -> String {
    let zero = crate::quant::format(ty).zero;
    format!(
        "{}{}
var<workgroup> part: array<u32, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0];
    var most = 0u;
    if (row < p[1]) {{
        for (var e = t; e < p[2] / 16u; e += {GROUP}u) {{
            let r = row * (p[2] / 32u) + e / 2u;
            let b = r / RUNS * WORDS;
            let s = r % RUNS;
            let size = bitcast<u32>(abs(scale(b, s, e % 2u)) * {:?} + abs(shift(b, s, e % 2u)));
            // Infinity and NaN stay what they are at any scale.
            most = max(most, select(size, 0u, size >= 0x7f800000u));
        }}
    }}
    part[t] = most;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] = max(part[t], part[t + h]); }}
        workgroupBarrier();
    }}
    if (t == 0u && row < p[1]) {{ o[row] = bitcast<f32>(max(part[0] & 0x7f800000u, 0x800000u)); }}
}}",
        // Scales are not in the tables of the grid formats, so that input is there only by name.
        header("f32", &[("w", "u32"), ("points", "u32")]),
        unpack_fn(ty),
        farthest(ty, zero) as f32,
    )
}

/// The largest distance of a code of `ty` from its zero.
fn farthest(ty: DType, zero: i32) -> i32 {
    let last = match ty {
        DType::Q2K | DType::TQ1_0 | DType::TQ2_0 => 3,
        DType::Q3K => 7,
        DType::Q4_0 | DType::Q4_1 | DType::Q4K => 15,
        DType::Q5_0 | DType::Q5_1 | DType::Q5K => 31,
        DType::Q6K => 63,
        DType::MXFP4 => 24,
        _ => 255,
    };
    zero.max(last - zero)
}

/// Products by two powers of two whose product may not be a number of this type.
pub(super) const GROWN: &str = "fn grown(v: f32, x: f32, y: f32) -> f32 {
    if ((x > 1.0) == (y > 1.0)) { return v * x * y; }
    return v * (x * y);
}
";

/// Adds up the parts of a product and gives the rows their scales back.
fn join(parts: usize) -> String {
    let sum: Vec<String> = (0..parts).map(|i| format!("y[i + {i}u * p[1]]")).collect();
    format!(
        "enable f16;\n{}{GROWN}
@compute @workgroup_size({GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p[0];
    if (i >= p[1]) {{ return; }}
    let row = i / p[3];
    let e = a[(p[2] + 15u) / 16u * 16u * p[4] + row * 4u];
    o[i] = grown({}, bitcast<f32>(u32(i32(e) + 127) << 23u), sw[i % p[3]]);
}}",
        header("f32", &[("y", "f32"), ("a", "f16"), ("sw", "f32")]),
        sum.join(" + "),
    )
}

fn product(units: &Units, ty: DType, Shape { down, across, steps, parts }: Shape) -> String {
    let lanes = units.subgroup;
    let (levels, fill) = levels(ty);
    let inputs = [("a", "f16"), ("w", "u32"), ("sw", "f32"), ("points", "u32")];
    let halves = across * T * steps;
    let mut s = format!(
        "enable f16;\nenable wgpu_cooperative_matrix;\n{}{}{levels}
var<workgroup> y: array<f16, {}>;
var<workgroup> r: array<f32, 256>;
{GROWN}fn sa(at: u32) -> f32 {{ return bitcast<f32>(u32(i32(a[at]) + 127) << 23u); }}
@compute @workgroup_size({lanes})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let m = p[0]; let k = p[1]; let n = p[2];
    let tiles = k / 16u;
    let exponents = (m + 15u) / 16u * 16u * k;
{fill}    let i = id.y * {down}u; let j = id.x * {}u;\n",
        header("f32", &inputs[..3 + ty.is_grid() as usize]),
        unpack_fn(ty),
        halves * T,
        across * T,
    );
    for d in 0..down {
        // Tiles past the end repeat the last one and are not written.
        writeln!(s, "    let i{d} = min(i + {d}u, (m + 15u) / 16u - 1u) * tiles;").unwrap();
        for c in 0..across {
            writeln!(s, "    var c{d}_{c} = coop_mat16x16<f32, C>();").unwrap();
        }
    }
    writeln!(
        s,
        "    let span = tiles / {parts}u;
    for (var l = id.z * span; l < (id.z + 1u) * span; l += {steps}u) {{
        for (var e = t; e < {halves}u; e += {lanes}u) {{
            // Half a run of a row, which has one scale.
            let step = e % {steps}u; let at = e / {steps}u;
            let row = min(j + at, n - 1u);
            let run = row * (k / 32u) + (l + step) / 2u;
            let h = (l + step) % 2u;
            let b = run / RUNS * WORDS;
            let s = run % RUNS;
            let d = scale(b, s, h) / sw[row];
            let z = shift(b, s, h) / sw[row] - LEVEL * d;
            let to = (step * {}u + at) * 16u;
            for (var q = 0u; q < 4u; q++) {{
                let v = vec4<f16>(level(b, s, h * 4u + q) * d + z);
                y[to + q * 4u] = v.x; y[to + q * 4u + 1u] = v.y; y[to + q * 4u + 2u] = v.z; y[to + q * 4u + 3u] = v.w;
            }}
        }}
        workgroupBarrier();",
        across * T
    )
    .unwrap();
    for u in 0..steps {
        for d in 0..down {
            // naga does not emit an index computed inside the load.
            writeln!(s, "        let a{u}_{d} = (i{d} + l + {u}u) * 256u;").unwrap();
            writeln!(s, "        let x{u}_{d} = coopLoadT<coop_mat16x16<f16, A>>(&a[a{u}_{d}], 16u);").unwrap();
        }
        for c in 0..across {
            let from = (u * across + c) * T * T;
            writeln!(s, "        let y{u}_{c} = coopLoad<coop_mat16x16<f16, B>>(&y[{from}], 16u);").unwrap();
        }
        for d in 0..down {
            for c in 0..across {
                writeln!(s, "        c{d}_{c} = coopMultiplyAdd(x{u}_{d}, y{u}_{c}, c{d}_{c});").unwrap();
            }
        }
    }
    s += "        workgroupBarrier();\n    }\n";
    let put = match parts {
        1 => "o[row * n + col] = grown(r[e], sa(exponents + row * 4u), sw[col]);",
        _ => "o[(id.z * m + row) * n + col] = r[e];",
    };
    for d in 0..down {
        for c in 0..across {
            writeln!(
                s,
                "    coopStoreT(c{d}_{c}, &r[0], 16u);
    workgroupBarrier();
    for (var e = t; e < 256u; e += {lanes}u) {{
        let row = (i + {d}u) * 16u + e / 16u;
        let col = j + {}u + e % 16u;
        if (row < m && col < n) {{ {put} }}
    }}
    workgroupBarrier();",
                c * T
            )
            .unwrap();
        }
    }
    s + "}"
}
