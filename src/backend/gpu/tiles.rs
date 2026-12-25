//! Attention of many queries whose scores never leave a group: `attend_tiles` of `native/attention.c` in WGSL, for
//! cards of NVIDIA. As two products with a softmax between them, all the scores went to memory and came back
//! three times.
//!
//! Local memory goes in vectors of 4, each written whole by one item: components written by several could get lost.

use super::*;
use crate::backend::sequences::{self, TILE};

/// The keys of these shaders start so. They are compiled without checks: [`sequences::tiles`] has seen the sizes, the
/// rest of the indices are cut to them, and local memory is written before it is read.
pub(super) const TILES: &str = "attend_tiles_";
const ITEMS: usize = 256;
/// Vectors from a row of a tile to the next one: one more than it has spreads them over all banks.
const SPAN: usize = 17;
const MEMORY: usize = (2 * TILE + 32) * SPAN * 16 + ITEMS * 16;

/// Adds to the vectors `to0..to4`, one for each query of an item, 16 products of its 4 rows of `left` by its 4
/// columns of the part `buf` of `st`.
fn product(to: &str, left: &str, first: usize) -> String {
    let one = |k: usize| {
        let rows: String = ["x", "y", "z", "w"].iter().enumerate().map(|(r, c)| format!("{to}{r} = fma(vec4<f32>(x.{c}), y, {to}{r});\n")).collect();
        format!("{{ let x = {left}[{}u + ty]; let y = st[part + {}u + tx];\n{rows}}}\n", (first * 16 + k) * SPAN, k * SPAN)
    };
    format!("{{ let part = buf * {}u;\n{}}}\n", 16 * SPAN, (0..16).map(one).collect::<String>())
}
/// Reads columns `16 c..` of the 64 keys from `j0` on, or 16 of their values. The first `items` take part.
fn ask_keys(j0: &str, c: usize, d: usize) -> String {
    let one = |e: usize| {
        format!(
            "{{ let l = {j0} + t % 16u * 4u + {e}u; next{e} = vec4<f32>(); if (l < last) {{ next{e} = k[rows0 + l * {}u + {}u + t / 16u]; }} }}\n",
            d / 4,
            c * 4
        )
    };
    format!("if (t < 64u) {{\n{}}}\n", (0..4).map(one).collect::<String>())
}
fn ask_values(j0: &str, c: usize, d: usize) -> String {
    format!(
        "{{ let l = {j0} + {}u + t / 16u; next0 = vec4<f32>(); if (l < last && t % 16u < {quads}u) {{ next0 = v[rows0 + l * {quads}u + t % 16u]; }} }}\n",
        c * 16,
        quads = d / 4
    )
}
/// Puts them in the other part of `st`: rows are depths, or values.
fn store_keys(part: &str) -> String {
    let one = |(i, c): (usize, &str)| {
        format!("st[(({part}) * 16u + t / 16u * 4u + {i}u) * {SPAN}u + t % 16u] = vec4<f32>(next0.{c}, next1.{c}, next2.{c}, next3.{c});\n")
    };
    format!("if (t < 64u) {{\n{}}}\n", ["x", "y", "z", "w"].into_iter().enumerate().map(one).collect::<String>())
}
fn store_values(part: &str) -> String {
    format!("st[(({part}) * 16u + t / 16u) * {SPAN}u + t % 16u] = next0;\n")
}
/// Joins what the 16 items of each 4 rows have in `value`, which all get.
fn reduce(value: &str, join: impl Fn(String, String) -> String) -> String {
    let at = |i: usize| format!("red[ty * 16u + tx + {i}u]");
    let four = |s: usize| join(join(at(0), at(s)), join(at(2 * s), at(3 * s)));
    format!(
        "red[ty * 16u + tx] = {value};\nworkgroupBarrier();\nif (tx < 4u) {{ red[ty * 16u + tx] = {}; }}\nworkgroupBarrier();\n\
         if (tx == 0u) {{ red[ty * 16u] = {}; }}\nworkgroupBarrier();\n{value} = red[ty * 16u];\n",
        four(4),
        four(1)
    )
}

/// Parameters: workgroups along x and those of [`sequences::masked`].
fn source(d: usize, causal: bool, kind: u32) -> String {
    let deep = d / 16;
    let quads = d / 4;
    let mut inputs = vec![("q", "vec4<f32>"), ("k", "vec4<f32>"), ("v", "vec4<f32>")];
    if kind > 0 {
        inputs.push(("mask", "u32"));
    }
    let next = "workgroupBarrier();\nbuf = 1u - buf;\n";
    let mut scores = String::new();
    for c in 0..deep {
        scores += &if c + 1 < deep { ask_keys("j0", c + 1, d) } else { ask_values("j0", 0, d) };
        scores += &product("s", "qs", c);
        scores += &if c + 1 < deep { store_keys("1u - buf") } else { store_values("1u - buf") };
        scores += next;
    }
    let mut sums = String::new();
    for c in 0..4 {
        sums += &if c < 3 { ask_values("j0", c + 1, d) } else { ask_keys("(j0 + 64u)", 0, d) };
        sums += &product("acc", "ps", c);
        sums += &if c < 3 { store_values("1u - buf") } else { store_keys("1u - buf") };
        sums += next;
    }
    let see = |r: usize| {
        let limit = if causal { "seen + row" } else { "tk" };
        let masked = match kind {
            0 => String::new(),
            _ => {
                let word = |c: usize| format!("mask[select(0u, at + (j + {c}u) * p[13], row < rows && sees[{c}])]");
                let words = (0..4).map(word).collect::<Vec<_>>().join(", ");
                let apply = match kind {
                    1 => "sees = sees & (words != vec4<u32>(0u));",
                    _ => "x += select(vec4<f32>(0.0), bitcast<vec4<f32>>(words), sees);",
                };
                format!("let at = masked + row * p[12]; let words = vec4<u32>({words});\n{apply}\n")
            }
        };
        format!(
            "var sees{r}: vec4<bool>;
{{
    let row = ty * 4u + {r}u; let j = j0 + tx * 4u;
    var x = s{r} * scale;
    var sees = (vec4<u32>(j) + vec4<u32>(0u, 1u, 2u, 3u)) < vec4<u32>({limit});
    {masked}s{r} = x; sees{r} = sees;
    let y = select(vec4<f32>(LOW), x, sees & (x > vec4<f32>(LOW)));
    m[{r}] = max(max(y.x, y.y), max(y.z, y.w));
}}
"
        )
    };
    let weigh = |r: usize| {
        format!(
            "let e{r} = select(vec4<f32>(0.0), exp(s{r} - now[{r}]), sees{r});\nacc{r} *= fade[{r}];\n"
        )
    };
    let weights: String = ["x", "y", "z", "w"]
        .iter()
        .enumerate()
        .map(|(i, c)| format!("ps[(tx * 4u + {i}u) * {SPAN}u + ty] = vec4<f32>(e0.{c}, e1.{c}, e2.{c}, e3.{c});\n"))
        .collect();
    let each = |f: &dyn Fn(usize) -> String| (0..4).map(f).collect::<String>();
    let masked = if kind > 0 { "let masked = head / heads * p[10] + head % heads * p[11] + row0 * p[12];\n" } else { "" };
    // Queries as rows of depths by 4 of them.
    let queries = {
        let load = |e: usize| {
            format!("var q{e} = vec4<f32>(); if (i / {quads}u * 4u + {e}u < rows) {{ q{e} = q[first + (i / {quads}u * 4u + {e}u) * {quads}u + i % {quads}u]; }}\n")
        };
        let store = |(i, c): (usize, &str)| format!("qs[(i % {quads}u * 4u + {i}u) * {SPAN}u + i / {quads}u] = vec4<f32>(q0.{c}, q1.{c}, q2.{c}, q3.{c});\n");
        let store: String = ["x", "y", "z", "w"].into_iter().enumerate().map(store).collect();
        format!("if (t < {}u) {{ let i = t;\n{}{store}}}\n", 16 * quads, each(&load))
    };
    header("vec4<f32>", &inputs)
        + &format!(
            "const LOW = -3.4028234e38;
var<workgroup> qs: array<vec4<f32>, {tile}>;
var<workgroup> ps: array<vec4<f32>, {tile}>;
var<workgroup> st: array<vec4<f32>, {parts}>;
var<workgroup> red: array<vec4<f32>, {ITEMS}>;
@compute @workgroup_size({ITEMS})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let g = id.x + id.y * p[0];
    let heads = p[1]; let kv = p[2]; let tq = p[3]; let tk = p[4]; let scale = bitcast<f32>(p[8]);
    let tiles = (tq + 63u) / 64u;
    if (g >= p[14] * tiles) {{ return; }}
    let head = g / tiles; let row0 = g % tiles * 64u; let rows = min(tq - row0, 64u);
    // Query r of the tile sees seen + r keys if causal.
    let seen = {seen}; let last = {last};
    let first = (head * tq + row0) * {quads}u;
    let rows0 = (head / heads * kv + head % heads / (heads / kv)) * p[5] * {quads}u;
    {masked}// Each run of 32 items covers 8 x 4 positions.
    let w = t / 32u; let tx = w % 2u * 8u + t % 8u; let ty = w / 2u * 4u + t % 32u / 8u;
    var next0 = vec4<f32>(); var next1 = next0; var next2 = next0; var next3 = next0;
    var acc0 = next0; var acc1 = next0; var acc2 = next0; var acc3 = next0;
    var top = vec4<f32>(LOW); var total = next0; var buf = 0u;
    {queries}{first_keys}{first_store}workgroupBarrier();
    for (var j0 = 0u; j0 < last; j0 += 64u) {{
        var s0 = vec4<f32>(); var s1 = s0; var s2 = s0; var s3 = s0; var m = vec4<f32>(LOW);
        {scores}{see}{highest}let now = max(m, top); let fade = exp(top - now);
        top = now;
        {weigh}{weights}total = total * fade + vec4<f32>({sums_of});
        workgroupBarrier();
        {sums}}}
    {totals}{give}}}",
            tile = TILE * SPAN,
            parts = 32 * SPAN,
            seen = if causal { "tk - tq + row0 + 1u" } else { "tk" },
            last = if causal { "seen + rows - 1u" } else { "tk" },
            first_keys = ask_keys("0u", 0, d),
            first_store = store_keys("0u"),
            see = each(&see),
            highest = reduce("m", |a, b| format!("max({a}, {b})")),
            weigh = each(&weigh),
            sums_of = (0..4).map(|r| format!("dot(e{r}, vec4<f32>(1.0))")).collect::<Vec<_>>().join(", "),
            totals = reduce("total", |a, b| format!("({a} + {b})")),
            give = each(&|r| format!("if (ty * 4u + {r}u < rows && tx < {quads}u) {{ o[first + (ty * 4u + {r}u) * {quads}u + tx] = acc{r} / total[{r}]; }}\n")),
        )
}

impl Gpu {
    /// Attention with the parameters of [`sequences::tiles`], and a mask if they say so. `None` where groups do not
    /// have the memory, or the scores through memory are as fast.
    pub(super) fn attention_tiles(&self, inputs: &[&Buf], values: &[u32], words: usize) -> Option<Buf> {
        let limits = self.device.limits();
        let (tq, d, causal, kind) = (values[2] as usize, values[5] as usize, values[6] == 1, values[8]);
        let heads = words / (tq * d);
        let groups = heads * tq.div_ceil(TILE);
        let across = groups.min(MAX_GROUPS);
        let fits = self.roomy
            && limits.max_compute_workgroup_storage_size as usize >= MEMORY
            && limits.max_compute_invocations_per_workgroup as usize >= ITEMS
            && groups.div_ceil(across.max(1)) <= MAX_GROUPS;
        if !fits || groups == 0 {
            return None;
        }
        let mut p = vec![across as u32];
        p.extend(values);
        p.push(heads as u32);
        let key = format!("{TILES}{d}_{}_{kind}", causal as u32);
        let inputs: Vec<_> = inputs.iter().take(3 + (kind > 0) as usize).map(|b| raw(b)).collect();
        let size = [across as u32, groups.div_ceil(across) as u32, 1];
        Some(self.run(&key, || source(d, causal, kind), &inputs, p, words, size))
    }

    /// [`Backend::attention`] of many queries.
    pub(super) fn attention_many(&self, q: &Buf, k: &Buf, v: &Buf, a: &Attention) -> Buf {
        let tiles = (a.dtype == DType::F32).then(|| sequences::tiles(a, 0, [0; 4])).flatten();
        let tiled = tiles.and_then(|p| self.attention_tiles(&[q, k, v], &p, a.batch * a.heads * a.tq * a.d));
        tiled.unwrap_or_else(|| self.attention_products(q, k, v, a))
    }
}
