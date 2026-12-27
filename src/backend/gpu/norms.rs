//! [`Backend::norm_rows`] in WGSL: the algorithm of `native/norms.c`, also for `F32`.

use super::aggregate::LOG1P_FN;
use super::*;
use crate::backend::{NormKind, RowNorm};

/// Vectors of a row that an item keeps, instead of reading them again.
const HELD: usize = 4;
/// Compilers add `m` to `shift` first if they may, which loses a small one. They cannot through a factor that they do
/// not know.
const LOG_VALUE: &str = "select(fma(x - m, vec4<f32>(bitcast<f32>(p[6])), vec4<f32>(-shift)), vec4<f32>(-shift), x == vec4<f32>(m))";
/// Longest row that a team takes. Longer ones would leave most of the GPU idle.
const LONGEST: usize = 1 << 16;

/// How `F16` and `BF16` go in and out of a word, two at a time.
fn halves(ty: DType) -> &'static str {
    if ty == DType::F16 {
        "fn two(w: u32) -> vec2<f32> { return unpack2x16float(w); }
fn word(x: vec2<f32>) -> u32 { return f16_bits(bitcast<u32>(x.x)) | (f16_bits(bitcast<u32>(x.y)) << 16u); }
"
    } else {
        "fn two(w: u32) -> vec2<f32> { return bitcast<vec2<f32>>(vec2<u32>(w << 16u, w & 0xffff0000u)); }
fn word(x: vec2<f32>) -> u32 { return bf16_bits(bitcast<u32>(x.x)) | (bf16_bits(bitcast<u32>(x.y)) << 16u); }
"
    }
}

/// Vector k (of 4 values) of the buffer `name`, from `F32` or from halves.
fn reader(name: &str, wide: bool) -> String {
    if wide {
        return format!("fn get_{name}(k: u32) -> vec4<f32> {{ return {name}[k]; }}\n");
    }
    format!(
        "fn get_{name}(k: u32) -> vec4<f32> {{ let u = {name}[k]; return vec4<f32>(two(u.x), two(u.y)); }}\n"
    )
}

fn source(s: &RowNorm) -> String {
    let wide = s.ty == DType::F32;
    let element = |wide: bool| if wide { "vec4<f32>" } else { "vec2<u32>" };
    let mut reads = vec![("a", element(wide))];
    let weights = element(s.weights == DType::F32);
    reads.extend([("w", s.scale), ("b", s.shift)].iter().filter(|r| r.1.is_some()).map(|r| (r.0, weights)));
    let mut out = header(element(wide), &reads);
    if !wide || s.weights != DType::F32 {
        out += HALF_FN;
        out += halves(if wide { s.weights } else { s.ty });
    }
    out += &reader("a", wide);
    reads[1..].iter().for_each(|r| out += &reader(r.0, s.weights == DType::F32));
    if s.kind == NormKind::LogSoftmax {
        out = out + LN_FN + LOG1P_FN;
    }
    let team = |name: &str, zero: &str, join: &str| {
        format!(
            "fn {name}(local: u32, t: u32, side: u32, mine: f32) -> f32 {{
    let ours = local - t;
    r[local] = mine;
    workgroupBarrier();
    if (t < side) {{
        var v = r[ours + t * side];
        for (var e = 1u; e < side; e++) {{ let x = r[ours + t * side + e]; v = {join}; }}
        r[ours + t * side] = v;
    }}
    workgroupBarrier();
    if (t == 0u) {{
        var v = r[ours];
        for (var e = 1u; e < side; e++) {{ let x = r[ours + e * side]; v = {join}; }}
        r[ours] = v;
    }}
    workgroupBarrier();
    let all = r[ours];
    workgroupBarrier();
    return all;{zero}
}}
"
        )
    };
    out += &format!("var<workgroup> r: array<f32, {GROUP}>;\n");
    out += &team("total", "", "v + x");
    if matches!(s.kind, NormKind::Softmax | NormKind::LogSoftmax) {
        out += &team("most", "", "max(v, x)");
    }
    // `body` for every vector x of the item.
    let each = |body: &str| {
        let kept: String =
            (0..HELD).map(|h| format!("    if (t + {h}u * team < k) {{ let x = h{h}; {body} }}\n")).collect();
        format!("{kept}    for (var j = t + {HELD}u * team; j < k; j += team) {{ let x = get_a(at + j); {body} }}\n")
    };
    let ones = "vec4<f32>(1.0)";
    let sum = |body: &str| {
        format!("    acc = vec4<f32>();\n{}    s = total(local, t, side, dot(acc, {ones}));\n", each(body))
    };
    let root = "    let scale = 1.0 / sqrt(s / f32(4u * k) + bitcast<f32>(p[4]));\n";
    let (reduce, value) = match s.kind {
        NormKind::Layer => (
            sum("acc += x;")
                + "    let mean = s / f32(4u * k);\n"
                + &sum("let d = x - mean; acc = fma(d, d, acc);")
                + root,
            "(x - mean) * scale",
        ),
        NormKind::Rms => (sum("acc = fma(x, x, acc);") + root, "x * scale"),
        NormKind::Unit => (
            sum("acc = fma(x, x, acc);")
                + "    let size = sqrt(s); let least = bitcast<f32>(p[4]);\n    let scale = 1.0 / select(size, least, size < least);\n",
            "x * scale",
        ),
        NormKind::Softmax | NormKind::LogSoftmax => {
            let max = format!(
                "    acc = vec4<f32>(bitcast<f32>(p[5]));\n{}    let m = most(local, t, side, max(max(acc.x, acc.y), max(acc.z, acc.w)));\n",
                each("acc = max(acc, x);")
            );
            // The maxima count apart, so that log1p keeps the digits of the small terms.
            let terms = sum("acc += select(exp(x - m), vec4<f32>(), x == vec4<f32>(m));")
                + "    let rest = s;\n"
                + &sum(&format!("acc += select(vec4<f32>(), {ones}, x == vec4<f32>(m));"));
            if s.kind == NormKind::Softmax {
                (max + &terms + "    let scale = 1.0 / (rest + s);\n", "exp(x - m) * scale")
            } else {
                (max + &terms + "    let shift = log1p(rest + (s - 1.0));\n", LOG_VALUE)
            }
        }
    };
    let scaled = if s.scale.is_some() { "y *= get_w(j);" } else { "" };
    let shifted = if s.shift.is_some() { "y += get_b(j);" } else { "" };
    let store = if wide { "o[at + j] = y;" } else { "o[at + j] = vec2<u32>(word(y.xy), word(y.zw));" };
    let write = |j: String, x: String| {
        format!("{{ let j = {j}; if (j < k) {{ let x = {x}; var y = {value}; {scaled} {shifted} {store} }} }}\n")
    };
    let kept: String = (0..HELD).map(|h| write(format!("t + {h}u * team"), format!("h{h}"))).collect();
    let hold: String = (0..HELD)
        .map(|h| {
            format!("    var h{h} = vec4<f32>(); if (t + {h}u * team < k) {{ h{h} = get_a(at + t + {h}u * team); }}\n")
        })
        .collect();
    // A team without a row computes the last one again, since all have to reach the barriers.
    out + &format!(
        "@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) local: u32) {{
    let k = p[2]; let side = p[3]; let team = side * side; let t = local % team;
    let row = (g.x + g.y * p[0]) * ({GROUP}u / team) + local / team;
    let at = min(row, p[1] - 1u) * k;
    var acc: vec4<f32>; var s: f32;
{hold}{reduce}    if (row >= p[1]) {{ return; }}
{kept}    for (var i = t + {HELD}u * team; i < k; i += team) {}}}",
        write("i".into(), "get_a(at + i)".into())
    )
}

impl Gpu {
    /// `None` for rows that are not whole vectors of 4 values.
    pub(super) fn norm_teams(&self, a: &Buf, s: &RowNorm) -> Option<Buf> {
        let per = match s.ty {
            DType::F32 => 1,
            DType::F16 | DType::BF16 => 2,
            _ => return None,
        };
        if !s.n.is_multiple_of(4) || s.n > LONGEST || s.n * s.rows == 0 {
            return None;
        }
        let vectors = s.n / 4;
        // The smallest team whose items keep the whole row.
        let side: usize = if vectors <= 16 * HELD { 4 } else { 8 };
        let groups = s.rows.div_ceil(GROUP / (side * side));
        let across = groups.min(MAX_GROUPS);
        let size = [across as u32, groups.div_ceil(across) as u32, 1];
        let mut p = [across, s.rows, vectors, side].map(|v| v as u32).to_vec();
        p.extend([s.eps.to_bits(), f32::NEG_INFINITY.to_bits(), 1f32.to_bits()]);
        let weights = s.scale.is_some() as usize + s.shift.is_some() as usize;
        let key = format!("rows_{:?}_{:?}_{weights}_{:?}", s.kind, s.ty, s.weights);
        let inputs: Vec<&wgpu::Buffer> = std::iter::once(a).chain(s.scale).chain(s.shift).map(raw).collect();
        Some(self.run(&key, || source(s), &inputs, p, s.rows * s.n / per, size))
    }
}
