//! The shaders of running totals and sorting. The methods are those of `native/order.c`, where they
//! are explained; here loops of a fixed length are written out, since indexing a variable of a shader
//! with another variable moves it to slow memory.
//!
//! `p[0]` is the number of groups across, `p[15]` how many there are, and `g` the number of one. Every element of the
//! memory of a group is written before it is read, because [`super::ORDER`] shaders do not clear it.

/// Work items of a group.
pub const GROUP: usize = 256;
/// Elements of a line that an item adds up.
pub const RUN: usize = 16;
pub const PART: usize = RUN * GROUP;
/// Parts that add up the totals of one another.
pub const CREW: usize = 32;
/// Elements that a group sorts by comparisons.
pub const BLOCK: usize = 4 * GROUP;
/// Elements that a group sorts by one digit.
pub const DIGIT_BLOCK: usize = 8 * GROUP;
pub const DIGITS: usize = 256;
/// Bytes of memory of a group that the shader with the most of it takes: [`digit_moves`], and all that the driver of AMD
/// for Windows gives.
pub const MEMORY: u32 = 4 * 4 * DIGIT_BLOCK as u32;

// Bits of the flags of a sort.
pub const FLOATS: u32 = 1;
pub const SIGNED: u32 = 2;
pub const DOWN: u32 = 4;
pub const VALUES: u32 = 8;
pub const PLACES: u32 = 16;
pub const FIRST: u32 = 32;
pub const LAST: u32 = 64;
pub const KEYS: u32 = 128;

/// Elements that an item merges.
pub const STRIP: usize = 8;

/// Repeats the lines that begin with `%n ` as many times, with `#` as the number of each.
fn unrolled(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let line = line.trim_start();
        let Some((n, body)) = line.strip_prefix('%').and_then(|l| l.split_once(' ')) else {
            out += line;
            out.push('\n');
            continue;
        };
        for i in 0..n.parse::<usize>().expect("a count") {
            out += &body.replace('#', &i.to_string());
            out.push('\n');
        }
    }
    out
}

/// The bindings `names`, of which the first is the output, then the parameters, and those that begin
/// with `+` are also written.
fn bindings(names: &[(&str, &str)]) -> String {
    let mut s = String::new();
    for (i, (name, ty)) in names.iter().enumerate() {
        let binding = if i == 0 { 0 } else { i + 1 };
        let access = if i == 0 || name.starts_with('+') {
            "read_write"
        } else {
            "read"
        };
        let name = name.trim_start_matches('+');
        s +=
            &format!("@group(0) @binding({binding}) var<storage, {access}> {name}: array<{ty}>;\n");
    }
    s + "@group(0) @binding(1) var<storage, read> p: array<u32>;\n"
}

const MAIN: &str = "@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
let g = id.x + id.y * p[0];
if (g >= p[15]) { return; }
";

/// Running totals: `kind` of element, what joins two of them, and what no element gives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Total {
    SumF32,
    ProdF32,
    LogF32,
    SumI32,
    ProdI32,
}

impl Total {
    fn ty(self) -> &'static str {
        if matches!(self, Total::SumI32 | Total::ProdI32) {
            "u32"
        } else {
            "f32"
        }
    }
    fn functions(self) -> &'static str {
        match self {
            Total::SumF32 => "fn join(x: f32, y: f32) -> f32 { return x + y; }\nfn zero() -> f32 { return 0.0; }\n",
            Total::ProdF32 => "fn join(x: f32, y: f32) -> f32 { return x * y; }\nfn zero() -> f32 { return 1.0; }\n",
            Total::SumI32 => "fn join(x: u32, y: u32) -> u32 { return x + y; }\nfn zero() -> u32 { return 0u; }\n",
            Total::ProdI32 => "fn join(x: u32, y: u32) -> u32 { return x * y; }\nfn zero() -> u32 { return 1u; }\n",
            // A shader may assume that there are no infinities, so they are told by their bits. The
            // logarithm of 1 + e is a series, as the one of WGSL loses digits near 1.
            Total::LogF32 => {
                "fn zero() -> f32 { return bitcast<f32>(p[6]); }
fn join(x: f32, y: f32) -> f32 {
let bx = bitcast<u32>(x);
let by = bitcast<u32>(y);
if (by == 0xff800000u) { return x; }
if (bx == 0xff800000u) { return y; }
// NaN first, and then infinity.
if ((bx & 0x7fffffffu) > 0x7f800000u) { return x; }
if ((by & 0x7fffffffu) > 0x7f800000u) { return y; }
if (bx == 0x7f800000u) { return x; }
if (by == 0x7f800000u) { return y; }
let e = exp(max(-abs(x - y), -80.0));
let h = e / (2.0 + e);
let z = h * h;
let s = ((((((z / 15.0 + 1.0 / 13.0) * z + 1.0 / 11.0) * z + 1.0 / 9.0) * z + 1.0 / 7.0) * z + 0.2) * z + 1.0 / 3.0) * z;
return max(x, y) + 2.0 * (h + h * s);
}
"
            }
        }
    }
}

/// Which elements an item has. `p`: across, lines, n, parts, team.
const PLACE: &str = "let lines = p[1]; let n = p[2]; let parts = p[3]; let team = p[4];
let l = t % team;
var line = g / parts;
var at = g % parts * 4096u + l * 16u;
if (parts == 1u) {
line = g * (256u / team) + t / team;
at = l * 16u;
if (t / team >= 256u / team || line >= lines) { at = n; }
}
at = min(at, n);
let base = line * n;
";

fn team_scan(step: &str) -> String {
    format!(
        "workgroupBarrier();
for (var s = 1u; s < team; s *= 2u) {{
if ((l & s) != 0u) {{ let before = t - (l & (s - 1u)) - 1u;
{step} }}
workgroupBarrier();
}}
"
    )
}

/// How a scan reads its elements.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shape {
    pub exclusive: bool,
    pub reverse: bool,
    /// Lines of a multiple of 4 elements, read and written 4 at a time. Not with `reverse`.
    pub fours: bool,
}

/// The step of a scan that a shader takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    /// The total of every part.
    Totals,
    /// Whole lines.
    Rows,
    /// Parts, from the scan of their totals.
    Parts,
    /// Parts, telling one another their totals.
    Line,
}

fn loads(ty: &str, s: Shape) -> String {
    if s.fours {
        let vectors =
            "%4 var v# = vec4<T>(zero()); if (at + 4u * #u < n) { v# = a[(base + at) / 4u + #u]; }";
        let parts =
            (0..RUN).map(|k| format!("var x{k} = v{}.{};\n", k / 4, ["x", "y", "z", "w"][k % 4]));
        return unrolled(&vectors.replace('T', ty)) + &parts.collect::<String>();
    }
    unrolled(&format!(
        "%16 var x# = zero(); if (at + #u < n) {{ x# = a[{}]; }}",
        spot(s)
    ))
}

/// Where element `#` of an item is.
fn spot(s: Shape) -> &'static str {
    if s.reverse {
        "base + n - 1u - at - #u"
    } else {
        "base + at + #u"
    }
}

fn stores(ty: &str, s: Shape) -> String {
    if s.fours {
        return (0..4)
            .map(|i| {
                let k = 4 * i;
                format!(
                    "if (at + {k}u < n) {{ o[(base + at) / 4u + {i}u] = vec4<{ty}>(x{k}, x{}, x{}, x{}); }}\n",
                    k + 1,
                    k + 2,
                    k + 3
                )
            })
            .collect();
    }
    unrolled(&format!("%16 if (at + #u < n) {{ o[{}] = x#; }}", spot(s)))
}

/// Outputs and inputs: `o`, `a`, and then the scan of the totals or what the parts tell.
pub fn scan(op: Total, step: Step, s: Shape) -> String {
    let ty = op.ty();
    let four = format!("vec4<{ty}>");
    let element = if s.fours { four.as_str() } else { ty };
    let mut names = vec![
        ("o", if step == Step::Totals { ty } else { element }),
        ("a", element),
    ];
    match step {
        Step::Parts => names.push(("starts", ty)),
        Step::Line => names.push(("+told", "atomic<u32>")),
        _ => (),
    }
    let mut out = bindings(&names) + op.functions();
    out += &format!("var<workgroup> r: array<{ty}, 256>;\n");
    if step == Step::Line {
        out += &format!("var<workgroup> b: array<{ty}, 256>;\nvar<workgroup> whole: {ty};\n");
        out += &format!(
            "fn tell(to: u32, v: {ty}) {{
let bits = bitcast<u32>(v);
atomicStore(&told[to], (bits & 0xffffu) | 0x10000u);
atomicStore(&told[to + 1u], (bits >> 16u) | 0x10000u);
}}
fn hear(at: u32) -> {ty} {{
var low = 0u;
var high = 0u;
while ((low & 0x10000u) == 0u) {{ low = atomicLoad(&told[at]); }}
while ((high & 0x10000u) == 0u) {{ high = atomicLoad(&told[at + 1u]); }}
return bitcast<{ty}>((low & 0xffffu) | (high << 16u));
}}
"
        );
    }
    out += MAIN;
    out += PLACE;
    out += &loads(ty, s);
    out += "var sum = x0;\n";
    (1..RUN).for_each(|k| out += &format!("sum = join(sum, x{k});\n"));
    out += "r[t] = sum;\n";
    out += &team_scan("r[t] = join(r[before], r[t]);");
    match step {
        Step::Totals => return out + "if (t == 255u) { o[g] = r[t]; }\n}\n",
        Step::Rows => out += "sum = zero();\nif (l > 0u) { sum = r[t - 1u]; }\n",
        Step::Parts => out += "sum = starts[g];\nif (l > 0u) { sum = join(sum, r[t - 1u]); }\n",
        Step::Line => {
            out += "let part = g % parts; let crew = part / 32u; let own = part % 32u;
let full = 2u * (lines * parts + line * ((parts + 31u) / 32u) + crew);
if (t == 255u) { tell(2u * g, r[t]); }
if (t < own) { b[t] = hear(2u * (g - own + t)); } else { b[t] = zero(); }
workgroupBarrier();
for (var s = 1u; s < 32u; s *= 2u) {
if (t % (2u * s) == 0u && t + s < 32u) { b[t] = join(b[t], b[t + s]); }
workgroupBarrier();
}
if (t == 0u) {
var before = zero();
if (crew > 0u) { before = hear(full - 2u); }
before = join(before, b[0]);
if (own == 31u) { tell(full, join(before, r[255])); }
whole = before;
}
workgroupBarrier();
sum = whole;
if (l > 0u) { sum = join(sum, r[t - 1u]); }
"
        }
    }
    let kept = if s.exclusive { "sum" } else { "next#" };
    out += &unrolled(&format!(
        "%16 let next# = join(sum, x#); x# = {kept}; sum = next#;"
    ));
    out + &stores(ty, s) + "}\n"
}

/// A scan along a stride, an item for each line, or with `fours` for each 4 neighbouring ones, if
/// there is a multiple of 4. `p`: across, items, n, inner, in elements of the arrays.
pub fn columns(op: Total, exclusive: bool, reverse: bool, fours: bool) -> String {
    let ty = op.ty();
    let four = format!("vec4<{ty}>");
    let element = if fours { four.as_str() } else { ty };
    let j = if reverse {
        "(n - 1u - j - #u)"
    } else {
        "(j + #u)"
    };
    let kept = if exclusive { "sum" } else { "next#" };
    let join = if fours {
        format!(
            "fn joined(x: {four}, y: {four}) -> {four} {{ return {four}(join(x.x, y.x), join(x.y, y.y), join(x.z, y.z), join(x.w, y.w)); }}\n"
        )
    } else {
        format!("fn joined(x: {ty}, y: {ty}) -> {ty} {{ return join(x, y); }}\n")
    };
    bindings(&[("o", element), ("a", element)])
        + op.functions()
        + &join
        + MAIN
        + "let n = p[2]; let inner = p[3]; let i = g * 256u + t;
if (i >= p[1]) { return; }
let first = i / inner * (n * inner) + i % inner;
" + &format!("var sum = {element}(zero());\nfor (var j = 0u; j < n; j += 8u) {{\n")
        + &unrolled(&format!(
            "%8 var x# = {element}(zero()); if (j + #u < n) {{ x# = a[first + {j} * inner]; }}"
        ))
        + &unrolled(&format!(
            "%8 let next# = joined(sum, x#); if (j + #u < n) {{ o[first + {j} * inner] = {kept}; }} sum = next#;"
        ))
        + "}\n}\n"
}

/// `key_of` and `value_of` of `order.c`, for constant flags. `from` is the element itself, where
/// several have the same key.
fn keys(flags: u32) -> String {
    let flip = if flags & DOWN != 0 { "~" } else { "" };
    let (key, value) = if flags & FLOATS != 0 {
        (
            "let size = x & 0x7fffffffu;
let sized = select(0x80000000u + size, 0x80000000u - size, x >= 0x80000000u);
let k = select(sized, 0xff800001u, size > 0x7f800000u);",
            "if (k == 0x80000000u || k > 0xff800000u) { return a[place]; }
return select(0x80000000u | (0x80000000u - k), k - 0x80000000u, k > 0x80000000u);",
        )
    } else if flags & SIGNED != 0 {
        ("let k = x ^ 0x80000000u;", "return k ^ 0x80000000u;")
    } else {
        ("let k = x;", "return k;")
    };
    format!(
        "fn key_of(x: u32) -> u32 {{ {key}\nreturn {flip}k; }}
fn value_of(key: u32, place: u32) -> u32 {{ let k = {flip}key;\n{value} }}\n"
    )
}

/// 1 where a sorted element is not equal to the one before it. `p`: across, n.
pub fn run_marks(flags: u32) -> String {
    let functions = keys(flags);
    let (key, _) = functions.split_once("fn value_of").expect("two functions");
    bindings(&[("o", "u32"), ("a", "u32")])
        + key
        + MAIN
        + "let i = g * 256u + t;
if (i >= p[1]) { return; }
o[i] = u32(i > 0u && key_of(a[i]) != key_of(a[max(i, 1u) - 1u]));
}
"
}

/// See `undo_sort` in `backend/mod.rs`. `p`: across, n, runs.
pub fn undo_sort() -> String {
    bindings(&[
        ("each", "u32"),
        ("order", "u32"),
        ("run", "u32"),
        ("+starts", "u32"),
    ]) + MAIN
        + "let i = g * 256u + t;
if (i >= p[1]) { return; }
let r = run[i];
each[order[i]] = r;
var begins = i == 0u;
if (i > 0u) { begins = run[i - 1u] != r; }
if (begins) { starts[r] = i; }
}
"
}

/// The step of a running extreme that a shader takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Extreme {
    /// The key and the position of the best of each part, in `o` and `places`.
    Totals,
    /// The values and positions of whole lines.
    Rows,
    /// Those of parts, from `best`, `which` and `totals`.
    Parts,
}

/// Running extremes. `flags` as for a sort, with [`DOWN`] for minima. `p` as for [`scan`]. The bits
/// of the best element go along with its key, so that nothing is read twice. `fours`: lines of a
/// multiple of 4 elements, read and written 4 at a time.
pub fn extremes(flags: u32, step: Extreme, fours: bool) -> String {
    let element = if fours { "vec4<u32>" } else { "u32" };
    let totals = step == Extreme::Totals;
    let written = if totals { "u32" } else { element };
    let mut names = vec![("o", written), ("a", element)];
    if step == Extreme::Parts {
        names.extend([("best", "u32"), ("which", "u32"), ("totals", "u32")]);
    }
    names.push(("+places", written));
    let mut out = bindings(&names) + &extreme_key(flags);
    out += if fours {
        "fn element(at: u32) -> u32 { return a[at / 4u][at % 4u]; }\n"
    } else {
        "fn element(at: u32) -> u32 { return a[at]; }\n"
    };
    out += "var<workgroup> rk: array<u32, 256>;
var<workgroup> ro: array<u32, 256>;
var<workgroup> rv: array<u32, 256>;
";
    out += MAIN;
    out += PLACE;
    out += &loads_bits(fours);
    out += &unrolled("%16 let x# = select(0u, extreme_key(v#), at + #u < n);");
    out += "var k = x0; var j = at; var v = v0; var better = false;\n";
    // What is past the end of a line must not win: its key is that of the smallest element.
    (1..RUN).for_each(|i| {
        out += &format!(
            "better = x{i} >= k && at + {i}u < n; k = select(k, x{i}, better); j = select(j, at + {i}u, better); v = select(v, v{i}, better);\n"
        );
    });
    out += "rk[t] = k; ro[t] = j; rv[t] = v;\n";
    out += &team_scan(
        "if (at >= n || rk[t] < rk[before]) { rk[t] = rk[before]; ro[t] = ro[before]; rv[t] = rv[before]; }",
    );
    if totals {
        return out + "if (t == 255u) { o[g] = rk[t]; places[g] = ro[t]; }\n}\n";
    }
    out += "k = 0u; j = at; v = v0;\nif (l > 0u) { k = rk[t - 1u]; j = ro[t - 1u]; v = rv[t - 1u]; }\n";
    if step == Extreme::Parts {
        out += "if (g % parts > 0u) {
let k1 = best[g - 1u];
if (l == 0u || k < k1) { k = k1; j = totals[g / parts * parts + which[g - 1u]]; v = element(base + j); }
}
";
    }
    out += &unrolled(
        "%16 better = x# >= k; k = select(k, x#, better); j = select(j, at + #u, better); v = select(v, v#, better); let j# = j; let r# = v;",
    );
    if fours {
        for i in 0..4 {
            let four = |name: &str| {
                (4 * i..4 * i + 4)
                    .map(|k| format!("{name}{k}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            out += &format!(
                "if (at + {}u < n) {{ let to = (base + at) / 4u + {i}u; o[to] = vec4<u32>({}); places[to] = vec4<u32>({}); }}\n",
                4 * i,
                four("r"),
                four("j")
            );
        }
    } else {
        out += &unrolled(
            "%16 if (at + #u < n) { o[base + at + #u] = r#; places[base + at + #u] = j#; }",
        );
    }
    out + "}\n"
}

/// The position of the first of the best elements of each line, for `argmax` and `argmin`. With
/// `parts` that of each part, and its key in `keys`. `flags`, `fours` and `p` as for [`extremes`].
pub fn arg_extremes(flags: u32, parts: bool, fours: bool) -> String {
    let element = if fours { "vec4<u32>" } else { "u32" };
    let mut names = vec![("o", "u32"), ("a", element)];
    if parts {
        names.push(("+keys", "u32"));
    }
    let mut out = bindings(&names) + &extreme_key(flags);
    out += "var<workgroup> rk: array<u32, 256>;\nvar<workgroup> ro: array<u32, 256>;\n";
    out += MAIN;
    out += PLACE;
    out += &loads_bits(fours);
    out += &unrolled("%16 let x# = select(0u, extreme_key(v#), at + #u < n);");
    out += "var k = x0; var j = at; var better = false;\n";
    // An element past the end has the smallest key, so it is never better.
    (1..RUN).for_each(|i| {
        out += &format!(
            "better = x{i} > k; k = select(k, x{i}, better); j = select(j, at + {i}u, better);\n"
        );
    });
    out += "rk[t] = k; ro[t] = j;\n";
    out += &team_scan("if (rk[t] <= rk[before]) { rk[t] = rk[before]; ro[t] = ro[before]; }");
    out += if parts {
        "if (t == 255u) { o[g] = ro[t]; keys[g] = rk[t]; }\n}\n"
    } else {
        // The items left over after the last whole team have the line of another group.
        "if (l == team - 1u && t / team < 256u / team && line < lines) { o[line] = ro[t]; }\n}\n"
    };
    out
}

/// The position in the line from that of the best part. `p`: across, lines, parts.
pub fn arg_of_parts() -> String {
    bindings(&[("o", "u32"), ("which", "u32"), ("places", "u32")])
        + MAIN
        + "let i = g * 256u + t;
if (i < p[1]) { o[i] = places[i * p[2] + which[i]]; }
}
"
}

/// The bits of the elements of an item, in `v0` to `v15`, 0 past the end of the line.
fn loads_bits(fours: bool) -> String {
    if !fours {
        return unrolled("%16 var v# = 0u; if (at + #u < n) { v# = a[base + at + #u]; }");
    }
    let parts =
        (0..RUN).map(|k| format!("let v{k} = w{}.{};\n", k / 4, ["x", "y", "z", "w"][k % 4]));
    unrolled("%4 var w# = vec4<u32>(); if (at + 4u * #u < n) { w# = a[(base + at) / 4u + #u]; }")
        + &parts.collect::<String>()
}

/// The key of an element for running extremes: that of a sort, but a NaN has the largest one also
/// for minima.
fn extreme_key(flags: u32) -> String {
    let nan = if flags & FLOATS != 0 {
        "if ((x & 0x7fffffffu) > 0x7f800000u) { return 0xffffffffu; }\n"
    } else {
        ""
    };
    // Without `value_of`, which reads the elements.
    let functions = keys(flags);
    let (key, _) = functions.split_once("fn value_of").expect("two functions");
    format!("{key}fn extreme_key(x: u32) -> u32 {{ {nan}return key_of(x); }}\n")
}

/// Running extremes along a stride. `p` as for [`columns`].
pub fn extreme_columns(flags: u32) -> String {
    bindings(&[("o", "u32"), ("a", "u32"), ("+places", "u32")])
        + &extreme_key(flags)
        + MAIN
        + "let n = p[2]; let inner = p[3]; let i = g * 256u + t;
if (i >= p[1]) { return; }
let first = i / inner * (n * inner) + i % inner;
var k = 0u; var best = 0u; var at = 0u;
for (var j = 0u; j < n; j += 8u) {
" + &unrolled("%8 var x# = 0u; if (j + #u < n) { x# = a[first + (j + #u) * inner]; }")
        + &unrolled(
            "%8 if (j + #u < n) { let next = extreme_key(x#); if (next >= k) { k = next; best = x#; at = j + #u; } o[first + (j + #u) * inner] = best; places[first + (j + #u) * inner] = at; }",
        )
        + "}\n}\n"
}

/// Sorts lines, or blocks of them, by comparisons. `p`: across, lines, n, blocks, room, first,
/// count, kept.
pub fn sort_short(flags: u32) -> String {
    let mut names = vec![("oo", "u32"), ("a", "u32")];
    if flags & PLACES != 0 {
        names.push(("places", "u32"));
    }
    if flags & VALUES != 0 {
        names.push(("+ov", "u32"));
    }
    let mut out = bindings(&names) + &keys(flags);
    out += &format!(
        "var<workgroup> k: array<u32, {0}>;
var<workgroup> q: array<u32, {0}>;
// How many of the first d elements of the merge of the runs of w at x and y come from the first.
fn split(x: u32, y: u32, w: u32, d: u32) -> u32 {{
var lo = d - min(d, w);
var hi = min(d, w);
while (lo < hi) {{
let m = (lo + hi) / 2u;
if (k[x + m] <= k[y + d - 1u - m]) {{ lo = m + 1u; }} else {{ hi = m; }}
}}
return lo;
}}
",
        2 * BLOCK
    );
    out += MAIN;
    out += "let lines = p[1]; let n = p[2]; let blocks = p[3]; let room = p[4];
var line = g / blocks;
var start = g % blocks * 1024u;
if (blocks == 1u) { line = g * (1024u / room) + t * 4u / room; start = 0u; }
let j = t * 4u % room;
let base = line * n + start;
let there = line < lines;
";
    out += &unrolled(
        "%4 var x# = 0xffffffffu; if (there && start + j + #u < n) { x# = key_of(a[base + j + #u]); }
%4 var y# = j + #u;",
    );
    for r in 0..4 {
        for e in (r % 2..3).step_by(2) {
            let f = e + 1;
            out += &format!(
                "if (x{e} > x{f}) {{ let u = x{e}; x{e} = x{f}; x{f} = u; let v = y{e}; y{e} = y{f}; y{f} = v; }}\n"
            );
        }
    }
    out += &unrolled("%4 k[t * 4u + #u] = x#; q[t * 4u + #u] = y#;");
    out += "workgroupBarrier();
var half = 0u;
for (var w = 4u; w < room; w *= 2u) {
let d = t * 4u % (2u * w);
let at = half + t * 4u - d;
var i1 = split(at, at + w, w, d);
var i2 = d - i1;
// Past the end of a run what is read is not used.
var k1 = k[at + i1];
var k2 = k[min(at + w + i2, 2047u)];
";
    out += &unrolled(
        "%4 if (i2 >= w || (i1 < w && k1 <= k2)) { x# = k1; y# = q[at + i1]; i1++; k1 = k[at + i1]; } else { x# = k2; y# = q[at + w + i2]; i2++; k2 = k[min(at + w + i2, 2047u)]; }",
    );
    out += "half = 1024u - half;\n";
    out += &unrolled("%4 k[half + t * 4u + #u] = x#; q[half + t * 4u + #u] = y#;");
    out += "workgroupBarrier();
}
if (!there) { return; }
let first = p[5]; let count = p[6];
let left = min(n - start, 1024u);
let to = line * p[7] + start / 1024u * count - first;
";
    let value = if flags & KEYS != 0 {
        "ov[to + j + #u] = x#;"
    } else if flags & VALUES != 0 {
        "ov[to + j + #u] = value_of(x#, base + y#);"
    } else {
        ""
    };
    let place = if flags & PLACES != 0 {
        "places[base + y#]"
    } else {
        "start + y#"
    };
    out += &unrolled(&format!(
        "%4 if (j + #u >= first && j + #u < min(first + count, left)) {{ {value} oo[to + j + #u] = {place}; }}"
    ));
    out + "}\n"
}

/// Merges sorted runs in pairs, an item for every [`STRIP`] elements. `p`: across, lines, n, items
/// of a line, length of the runs, first, count. With [`LAST`] it writes elements instead of keys.
pub fn merge_runs(flags: u32) -> String {
    let on = |f: u32| flags & f != 0;
    let mut names = vec![("oo", "u32"), ("keys", "u32"), ("order", "u32")];
    if reads_elements(flags) {
        names.push(("a", "u32"));
    }
    if !on(LAST) || on(VALUES) {
        names.push(("+ok", "u32"));
    }
    let functions = keys(flags);
    let (_, value) = functions.split_once("fn value_of").expect("two functions");
    let mut out = bindings(&names);
    if on(LAST) && on(VALUES) {
        out += &format!("fn value_of{value}");
    }
    out += MAIN;
    out += "let n = p[2]; let items = p[3]; let w = p[4]; let i = g * 256u + t;
let line = i / items; let j = i % items * 8u; let base = line * n;
if (line >= p[1]) { return; }
let start = j - j % (2u * w);
let mid = min(start + w, n);
let nx = mid - start; let ny = min(mid + w, n) - mid; let d = j - start;
let x = base + start; let y = base + mid;
var lo = d - min(d, ny);
var hi = min(d, nx);
while (lo < hi) {
let m = (lo + hi) / 2u;
if (keys[x + m] <= keys[y + d - 1u - m]) { lo = m + 1u; } else { hi = m; }
}
var i1 = lo;
var i2 = d - lo;
var k1 = 0u;
var k2 = 0u;
if (i1 < nx) { k1 = keys[x + i1]; }
if (i2 < ny) { k2 = keys[y + i2]; }
for (var to = j; to < min(j + 8u, n); to++) {
var key = k2;
var taken = y + i2;
if (i2 >= ny || (i1 < nx && k1 <= k2)) {
key = k1;
taken = x + i1;
i1++;
if (i1 < nx) { k1 = keys[x + i1]; }
} else {
i2++;
if (i2 < ny) { k2 = keys[y + i2]; }
}
let at = order[taken];
";
    out += &if on(LAST) {
        let value = if on(VALUES) {
            "ok[place] = value_of(key, base + at);"
        } else {
            ""
        };
        format!(
            "if (to - p[5] < p[6]) {{ let place = line * p[6] + to - p[5]; {value} oo[place] = at; }}\n"
        )
    } else {
        "ok[base + to] = key; oo[base + to] = at;\n".to_string()
    };
    out + "}\n}\n"
}

/// The table of digits. `p`: across, n, blocks, shift.
pub fn digit_counts(flags: u32) -> String {
    let key = if flags & FIRST != 0 {
        "key_of(a[j])"
    } else {
        "a[j]"
    };
    bindings(&[("o", "u32"), ("a", "u32")])
        + &keys(flags)
        + "var<workgroup> c: array<atomic<u32>, 256>;\n"
        + MAIN
        + &format!(
            "let n = p[1]; let blocks = p[2]; let line = g / blocks; let block = g % blocks;
atomicStore(&c[t], 0u);
workgroupBarrier();
let start = block * 2048u;
let end = line * n + min(start + 2048u, n);
for (var j = line * n + start + t; j < end; j += 256u) {{ atomicAdd(&c[({key} >> p[3]) & 255u], 1u); }}
workgroupBarrier();
o[(line * 256u + t) * blocks + block] = atomicLoad(&c[t]);
}}
"
        )
}

/// Whether [`digit_moves`] reads the elements themselves: those whose key does not tell their bits.
pub fn reads_elements(flags: u32) -> bool {
    let all = LAST | VALUES | FLOATS;
    flags & all == all
}

/// Moves the elements to where the scan of the table says. `p`: across, n, blocks, shift, first,
/// count. The inputs are the keys, `starts`, their order unless [`FIRST`], and the elements if it
/// [`reads_elements`]. The totals of the counts go where `s` is not in use, and where digits begin, where the counts were.
pub fn digit_moves(flags: u32) -> String {
    let on = |f: u32| flags & f != 0;
    let mut names = vec![("oo", "u32"), ("keys", "u32"), ("starts", "u32")];
    if !on(FIRST) {
        names.push(("order", "u32"));
    }
    if reads_elements(flags) {
        names.push(("a", "u32"));
    }
    if !on(LAST) || on(VALUES) {
        names.push(("+ok", "u32"));
    }
    let mut out = bindings(&names);
    let functions = keys(flags);
    let (key, value) = functions.split_once("fn value_of").expect("two functions");
    out += key;
    if on(LAST) && on(VALUES) {
        out += "fn value_of";
        out += value;
    }
    out += "var<workgroup> k: array<u32, 2048>;
var<workgroup> q: array<u32, 2048>;
var<workgroup> s: array<u32, 2048>;
var<workgroup> c: array<u32, 2048>;
";
    out += MAIN;
    out += "let n = p[1]; let blocks = p[2]; let shift = p[3];
let line = g / blocks; let block = g % blocks; let start = block * 2048u;
let count = min(n - start, 2048u);
let base = line * n;
";
    let (key, place) = if on(FIRST) {
        (
            "key_of(keys[base + start + #u * 256u + t])",
            "start + #u * 256u + t",
        )
    } else {
        (
            "keys[base + start + #u * 256u + t]",
            "order[base + start + #u * 256u + t]",
        )
    };
    out += &unrolled(&format!(
        "%8 if (#u * 256u + t < count) {{ k[#u * 256u + t] = {key}; q[#u * 256u + t] = {place}; }} else {{ k[#u * 256u + t] = 0xffffffffu; }}"
    ));
    out += "workgroupBarrier();\n";
    out +=
        &unrolled("%8 var i# = t * 8u + #u; var d# = 0u; var m# = 0u; var c# = 0u;\nvar sum = 0u;");
    for round in 0..2 {
        if round == 1 {
            out += &unrolled("%8 i# = s[t * 8u + #u];");
        }
        out += &unrolled(&format!(
            "%8 d# = (k[i#] >> (shift + {}u)) & 15u;",
            4 * round
        ));
        out += &unrolled("%8 c[#u * 256u + t] = 0u;");
        out += &unrolled(
            "%8 { let at = (d# & 7u) * 256u + t; let half = (d# >> 3u) * 16u; let v = c[at]; m# = (v >> half) & 0xffffu; c[at] = v + (1u << half); }",
        );
        out += "workgroupBarrier();\nsum = 0u;\n";
        out += &unrolled("%8 c# = c[t * 8u + #u]; sum += c#;");
        out += "s[t] = sum;
workgroupBarrier();
for (var w = 1u; w < 256u; w *= 2u) {
if ((t & w) != 0u) { s[t] += s[t - (t & (w - 1u)) - 1u]; }
workgroupBarrier();
}
sum = s[255] << 16u;
if (t > 0u) { sum += s[t - 1u]; }
";
        out += &unrolled("%8 c[t * 8u + #u] = sum; sum += c#;");
        out += "workgroupBarrier();\n";
        out += &unrolled("%8 m# += (c[(d# & 7u) * 256u + t] >> ((d# >> 3u) * 16u)) & 0xffffu;");
        out += &unrolled("%8 s[m#] = i#;");
        out += "workgroupBarrier();\n";
    }
    // Every digit begins at one place of the block, so one item changes each.
    out += "c[t] = starts[(line * 256u + t) * blocks + block];\nworkgroupBarrier();\n";
    out += "var last = 256u;\nif (t > 0u) { last = (k[s[t * 8u - 1u]] >> shift) & 255u; }\n";
    out += &unrolled(
        "%8 { let d = (k[s[t * 8u + #u]] >> shift) & 255u; if (d != last) { c[d] -= t * 8u + #u; } last = d; }",
    );
    out += "workgroupBarrier();\nlet first = p[4]; let wanted = p[5];\n";
    let write = if on(LAST) {
        let value = if on(VALUES) {
            "ok[at] = value_of(key, base + q[j]);"
        } else {
            ""
        };
        format!(
            "if (place - first < wanted) {{ let at = line * wanted + place - first; {value} oo[at] = q[j]; }}"
        )
    } else {
        "ok[base + place] = key; oo[base + place] = q[j];".to_string()
    };
    out += &unrolled(&format!(
        "%8 {{ let j = s[#u * 256u + t]; if (j < count) {{ let key = k[j]; let place = c[(key >> shift) & 255u] + #u * 256u + t; {write} }} }}"
    ));
    out + "}\n"
}
