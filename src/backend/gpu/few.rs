//! Products of [`super::packed`] for up to 4 rows of activations.
//!
//! The time is then that of reading the weights, as long as unpacking them takes little. So an
//! invocation takes all the values that come from the same words, reads each scale once, and
//! multiplies by it after adding up.

use super::*;
use std::fmt::Write;

/// Rows of activations up to which this is the faster kernel. A run of 32 is read once either way.
pub(super) fn most_rows(ty: DType, k: usize) -> usize {
    match Unit::of(ty, k) {
        _ if !ty.is_quantized() => 0,
        Unit::Planes => 4,
        _ => 2,
    }
}
/// Rows of weights per workgroup.
const COLUMNS: usize = 4;

/// The part of a row of weights that an invocation takes at a time.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Unit {
    /// 32 values.
    Run,
    /// Four of each run of a block of 256, whose codes share words. Eight invocations share the block.
    Planes,
    /// Two blocks of 17 bytes.
    Pair,
}

impl Unit {
    fn of(ty: DType, k: usize) -> Unit {
        match ty {
            DType::Q2K | DType::Q3K | DType::Q4K | DType::Q5K | DType::Q6K | DType::TQ1_0 | DType::TQ2_0 => {
                Unit::Planes
            }
            // Rows with an odd number of blocks start in the middle of a pair.
            DType::MXFP4 if k.is_multiple_of(64) => Unit::Pair,
            _ => Unit::Run,
        }
    }
}

impl Gpu {
    pub(super) fn few_rows(&self, inputs: &[&wgpu::Buffer], ty: DType, [m, k, n]: [usize; 3]) -> Buf {
        let unit = Unit::of(ty, k);
        let groups = n.div_ceil(COLUMNS);
        let across = groups.min(MAX_GROUPS);
        let size = [across as u32, groups.div_ceil(across) as u32, 1];
        let params = [k, n, across].map(|v| v as u32).to_vec();
        self.run(&format!("few_{ty:?}_{m}_{unit:?}"), || product(ty, m, unit), inputs, params, m * n, size)
    }
}

/// Values of a unit with the same scale.
struct Half {
    /// Its run, counted from the start of the unit, and in the block.
    run: usize,
    s: String,
    /// Which half of the run, and its quarters.
    half: String,
    quarters: Vec<String>,
}

fn halves(unit: Unit) -> Vec<Half> {
    match unit {
        Unit::Planes => (0..8)
            .map(|run| Half { run, s: format!("{run}u"), half: "q / 4u".into(), quarters: vec!["q".into()] })
            .collect(),
        _ => (0..if unit == Unit::Pair { 4 } else { 2 })
            .map(|i| Half {
                run: i / 2,
                s: if unit == Unit::Pair { format!("{}u", i / 2) } else { "s".into() },
                half: format!("{}u", i % 2),
                quarters: (0..4).map(|e| format!("{}u", i % 2 * 4 + e)).collect(),
            })
            .collect(),
    }
}

/// A workgroup per 4 rows of weights, whose invocations share the values of the row.
fn product(ty: DType, rows: usize, unit: Unit) -> String {
    // Runs per unit, and invocations that share one.
    let (runs, sharing) = match unit {
        Unit::Run => (1, 1),
        Unit::Planes => (8, 8),
        Unit::Pair => (2, 1),
    };
    let halves = halves(unit);
    let mut read = String::new();
    for i in 0..rows {
        for (h, Half { run, quarters, .. }) in halves.iter().enumerate() {
            for (e, q) in quarters.iter().enumerate() {
                writeln!(read, "        let x{i}_{h}_{e} = a[({i}u * (k / 32u) + run + {run}u) * 8u + {q}];").unwrap();
            }
            let sum: Vec<String> = (0..quarters.len()).map(|e| format!("x{i}_{h}_{e}")).collect();
            writeln!(read, "        let t{i}_{h} = dot({}, vec4<f32>(1.0));", sum.join(" + ")).unwrap();
        }
    }
    let mut add = String::new();
    for j in 0..COLUMNS {
        writeln!(
            add,
            "        {{
            let r = min(j0 + {j}u, n - 1u) * (k / 32u) + run;
            let b = r / RUNS * WORDS;
            let s = r % RUNS;"
        )
        .unwrap();
        for (h, Half { s, half, quarters, .. }) in halves.iter().enumerate() {
            writeln!(add, "            {{\n            let d = scale(b, {s}, {half});").unwrap();
            writeln!(add, "            let z = shift(b, {s}, {half}) - LEVEL * d;").unwrap();
            for (e, q) in quarters.iter().enumerate() {
                writeln!(add, "            let c{e} = level(b, {s}, {q});").unwrap();
            }
            for i in 0..rows {
                let dots: Vec<String> = (0..quarters.len()).map(|e| format!("dot(c{e}, x{i}_{h}_{e})")).collect();
                writeln!(add, "            acc[{i}][{j}] += d * ({}) + z * t{i}_{h};", dots.join(" + ")).unwrap();
            }
            add += "            }\n";
        }
        add += "        }\n";
    }
    let (levels, fill) = levels(ty);
    let inputs = [("a", "vec4<f32>"), ("w", "u32"), ("points", "u32")];
    format!(
        "{}{}{levels}
var<workgroup> part: array<array<vec4<f32>, {rows}>, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let k = p[0]; let n = p[1];
    let j0 = (id.x + id.y * p[2]) * {COLUMNS}u;
    if (j0 >= n) {{ return; }}
{fill}    let q = t % {sharing}u;
    var acc: array<vec4<f32>, {rows}>;
    for (var run = t / {sharing}u * {runs}u; run < k / 32u; run += {}u) {{
{read}{add}    }}
    part[t] = acc;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ for (var i = 0u; i < {rows}u; i++) {{ part[t][i] += part[t + h][i]; }} }}
        workgroupBarrier();
    }}
    if (t < {rows}u) {{
        for (var j = 0u; j < min({COLUMNS}u, n - j0); j++) {{ o[t * n + j0 + j] = part[0][t][j]; }}
    }}
}}",
        header("f32", &inputs[..2 + ty.is_grid() as usize]),
        unpack_fn(ty),
        GROUP / sharing * runs,
    )
}

/// `level(b, s, q)`, the codes of a quarter as numbers, of which `LEVEL` is zero, and what a workgroup
/// does before it calls that. Tables go in workgroup memory: as constants they were 5 times slower.
pub(super) fn levels(ty: DType) -> (String, &'static str) {
    let nibbles = match ty {
        DType::IQ4_NL => "2u",
        DType::IQ4_XS => "8u + 16u * s",
        DType::MXFP4 => "17u * s + 1u",
        _ => {
            // Codes around 128 lose no digits as signed numbers.
            let (zero, codes) = match ty {
                DType::Q8_0 => ("0.0", "unpack4xI8(codes(b, s, q) ^ 0x80808080u)"),
                _ => ("ZERO", "unpack4xU8(codes(b, s, q))"),
            };
            let level = format!("fn level(b: u32, s: u32, q: u32) -> vec4<f32> {{ return vec4<f32>({codes}); }}");
            return (format!("const LEVEL = {zero};\n{level}"), "");
        }
    };
    let zero = crate::quant::format(ty).zero as i32;
    let table = if ty == DType::MXFP4 { &crate::quant::FP4 } else { &crate::quant::IQ4 };
    let table: Vec<String> = table.iter().map(|&v| format!("{}.0", v as i32 - zero)).collect();
    let level = format!(
        "const LEVEL = 0.0;
const LEVELS = array<f32, 16>({});
var<workgroup> table: array<f32, 16>;
fn level(b: u32, s: u32, q: u32) -> vec4<f32> {{
    let n = bytes4(b, {nibbles} + 4u * (q % 4u)) >> (q / 4u * 4u);
    let c = vec4<u32>(n, n >> 8u, n >> 16u, n >> 24u) & vec4<u32>(15u);
    return vec4<f32>(table[c.x], table[c.y], table[c.z], table[c.w]);
}}",
        table.join(", ")
    );
    (level, "    if (t < 16u) { table[t] = LEVELS[t]; }\n    workgroupBarrier();\n")
}
