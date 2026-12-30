//! [`Backend::aggregate`] in WGSL: the algorithm of `native/aggregate.c`, with a shader for each
//! statistic, stored type and way of reading.

use super::*;
use crate::backend::aggregate::{Aggregate, Pass, Statistic, Stored, passes};

/// Items on a side of the largest team, which reads a line of thousands of elements alone. 256 items are
/// what every device has; 64 took 14 us of an RTX 5060 Ti for 16384 elements, all waiting for memory.
pub(super) const SIDE: usize = 16;

/// Items of the groups of a pass: those of the largest team, or the usual ones.
fn items(pass: &Pass) -> usize {
    if pass.rows { GROUP.max(pass.side * pass.side) } else { GROUP }
}

/// Infinity and NaN, which WGSL refuses as constants, are parameters.
const HEAD: &str = "\
fn infinity() -> f32 { return bitcast<f32>(p[10]); }
fn no_number(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
struct State { x: VAL, s: f32, c: f32, at: u32 }
";

/// `ln(1 + x)` as `2 atanh(x / (2 + x))` near 0, where the error of `log` is only bounded as such.
pub(super) const LOG1P_FN: &str = "fn log1p(x: f32) -> f32 {
    let q = x / (x + 2.0);
    let z = q * q;
    if (x < 0.25) { return 2.0 * q * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0)))); }
    return ln(1.0 + x);
}
fn below(d: f32) -> f32 { return select(exp(-d), 0.0, d > 87.0); }
";

/// The value of a line before any element.
fn empty(op: Statistic, whole: bool) -> &'static str {
    use Statistic::*;
    match (op, whole) {
        (Max | ArgMax, true) => "bitcast<i32>(0x80000000u)",
        (Min | ArgMin, true) => "0x7fffffffi",
        (Max | ArgMax | LogSumExp, false) => "-infinity()",
        (Min | ArgMin, false) => "infinity()",
        (NanMax | NanMin, _) => "bitcast<f32>(p[11])",
        (Prod, _) => "VAL(1)",
        _ => "VAL(0)",
    }
}

/// Statements that join state `t` to `s`. The extremes choose instead of jumping: with an `if` for each element the
/// maximum of 2^24 took 175 us of an RTX 5060 Ti, and the sum 160.
fn joined(op: Statistic, whole: bool) -> &'static str {
    use Statistic::*;
    match (op, whole) {
        (Sum | Norm1 | Norm2 | NormP, _) => "s.x += t.x;",
        (Any | All, _) => "s.x |= t.x;",
        (Prod, _) => "s.x *= t.x;",
        (Max, true) => "s.x = max(s.x, t.x);",
        (Min, true) => "s.x = min(s.x, t.x);",
        (Max, false) => "s.x = select(s.x, t.x, !no_number(s.x) & ((t.x > s.x) | no_number(t.x)));",
        (Min, false) => "s.x = select(s.x, t.x, !no_number(s.x) & ((t.x < s.x) | no_number(t.x)));",
        (NanMax, _) => "s.x = select(s.x, t.x, !no_number(t.x) & ((t.x > s.x) | no_number(s.x)));",
        (NanMin, _) => "s.x = select(s.x, t.x, !no_number(t.x) & ((t.x < s.x) | no_number(s.x)));",
        (ArgMax, true) => {
            "let take = (t.at != NONE) & ((s.at == NONE) | (t.x > s.x) | ((t.x == s.x) & (t.at < s.at)));
    s.x = select(s.x, t.x, take); s.at = select(s.at, t.at, take);"
        }
        (ArgMin, true) => {
            "let take = (t.at != NONE) & ((s.at == NONE) | (t.x < s.x) | ((t.x == s.x) & (t.at < s.at)));
    s.x = select(s.x, t.x, take); s.at = select(s.at, t.at, take);"
        }
        (ArgMax, false) => {
            "let nan = no_number(t.x); let was = no_number(s.x);
    let same = select(!was & (t.x == s.x), was, nan);
    let take = (t.at != NONE) & ((s.at == NONE) | (nan & !was) | (!nan & !was & (t.x > s.x)) | (same & (t.at < s.at)));
    s.x = select(s.x, t.x, take); s.at = select(s.at, t.at, take);"
        }
        (ArgMin, false) => {
            "let nan = no_number(t.x); let was = no_number(s.x);
    let same = select(!was & (t.x == s.x), was, nan);
    let take = (t.at != NONE) & ((s.at == NONE) | (nan & !was) | (!nan & !was & (t.x < s.x)) | (same & (t.at < s.at)));
    s.x = select(s.x, t.x, take); s.at = select(s.at, t.at, take);"
        }
        (Var, _) => {
            "let n = s.c + t.c; let d = t.x - s.x;
    let part = select(0.0, t.c / max(n, 1.0), n > 0.0);
    // In this order an empty state adds 0 also where d * d overflows.
    s.s += t.s + d * (d * (s.c * part));
    s.x += d * part;
    s.c = n;"
        }
        (LogSumExp, _) => {
            "if (t.x == s.x) { s.s += t.s; s.c += t.c; }
    else if (no_number(t.x) || no_number(s.x)) { s.x = bitcast<f32>(p[11]); }
    else if (t.x < s.x) { s.s += (t.s + t.c) * below(s.x - t.x); }
    else { s.s = (s.s + s.c) * below(t.x - s.x) + t.s; s.c = t.c; s.x = t.x; }"
        }
    }
}

/// Statements that join element `x` at position `at` to `s`.
fn added(op: Statistic) -> &'static str {
    use Statistic::*;
    match op {
        Norm1 => "s.x += abs(x);",
        Norm2 => "s.x = fma(x, x, s.x);",
        NormP => "s.x += powered(abs(x));",
        Var => {
            "s.c += 1.0;
    let d = x - s.x;
    s.x += d * r;
    s.s = fma(d, x - s.x, s.s);"
        }
        LogSumExp => {
            "if (x == s.x) { s.c += 1.0; }
    else if (no_number(x) || no_number(s.x)) { s.x = bitcast<f32>(p[11]); }
    else if (x < s.x) { s.s += below(s.x - x); }
    else { s.s = (s.s + s.c) * below(x - s.x); s.c = 1.0; s.x = x; }"
        }
        Any => "s.x |= i32(x != 0);",
        All => "s.x |= i32(x == 0);",
        _ => "s = join(s, State(x, 0.0, 0.0, at));",
    }
}

/// What the states of the parts look like in shared memory: type, and the two conversions.
fn kept(words: usize) -> [&'static str; 3] {
    match words {
        1 => ["VAL", "s.x", "State(k, 0.0, 0.0, 0u)"],
        2 => ["vec2<u32>", "vec2<u32>(bitcast<u32>(s.x), s.at)", "State(bitcast<VAL>(k.x), 0.0, 0.0, k.y)"],
        _ => ["vec4<f32>", "vec4<f32>(s.x, s.s, s.c, 0.0)", "State(k.x, k.y, k.z, 0u)"],
    }
}

/// The elements of a chain of operations: its inputs, and a function `element` with what it calls.
pub(super) struct Elements {
    pub reads: Vec<String>,
    pub functions: String,
}

/// The type that the last pass of `s` writes by itself, if it is a narrow one: a team has the lines of whole words. A
/// conversion after it was another launch, 6 us on an RTX 5060 Ti.
fn packs(s: &Aggregate, pass: &Pass) -> Option<DType> {
    let per = match s.to {
        DType::Bool => 4,
        DType::F16 | DType::BF16 => 2,
        _ => return None,
    };
    let fits = pass.rows && !pass.raw && !s.op.is_position() && Pass::lines(s.op).is_multiple_of(per);
    fits.then_some(s.to)
}

pub(super) fn source(op: Statistic, pass: &Pass, packed: Option<DType>, computed: Option<&Elements>) -> String {
    let Pass { stored, rows, aligned, .. } = *pass;
    let whole = matches!(stored, Stored::I32 | Stored::Bytes | Stored::IntStates);
    let states = matches!(stored, Stored::States | Stored::IntStates);
    let words = op.state();
    let input = if aligned { "vec4<u32>" } else { "u32" };
    let reads: Vec<(&str, &str)> = match computed {
        Some(e) => e.reads.iter().map(|n| (n.as_str(), "u32")).collect(),
        None => vec![("a", input)],
    };
    let mut s = header("u32", &reads);
    s += computed.map_or("", |e| &e.functions);
    s += &format!("alias VAL = {};\nconst NONE = 0xffffffffu;\n", if whole { "i32" } else { "f32" });
    s += HEAD;
    s += &format!("fn none() -> State {{ return State({}, 0.0, 0.0, NONE); }}\n", empty(op, whole));
    if op == Statistic::LogSumExp {
        if !s.contains("fn ln(") {
            s += LN_FN;
        }
        s += LOG1P_FN;
    }
    if op == Statistic::NormP {
        if !s.contains("fn pw(") {
            s += POW_FN;
        }
        s += "fn powered(x: f32) -> f32 {
    let y = bitcast<f32>(p[5]);
    if (y == 3.0) { return x * x * x; }
    if (y == 4.0) { return x * x * (x * x); }
    return pw(x, y);
}\n";
    }
    s += &format!("fn join(q: State, t: State) -> State {{\n    var s = q;\n    {}\n    return s;\n}}\n", joined(op, whole));
    if !states {
        s += &format!("fn add(q: State, x: VAL, at: u32, r: f32) -> State {{\n    var s = q;\n    {}\n    return s;\n}}\n", added(op));
    }
    // Element e of a word.
    let pick = match stored {
        Stored::F16 => "unpack2x16float(w >> (e * 16u)).x",
        Stored::BF16 => "bitcast<f32>((w >> (16u * e)) << 16u)",
        Stored::Bytes => "i32((w >> (8u * e)) & 255u)",
        _ => "bitcast<VAL>(w)",
    };
    s += &format!("fn pick(w: u32, e: u32) -> VAL {{ return {pick}; }}\n");
    let each = pass.stored.per() / 4;
    if states {
        let more = match words {
            1 => "0.0, 0.0, 0u",
            2 => "0.0, 0.0, a[2u * i + 1u]",
            _ => "bitcast<f32>(a[3u * i + 1u]), bitcast<f32>(a[3u * i + 2u]), 0u",
        };
        s += &format!("fn state_at(i: u32) -> State {{ return State(bitcast<VAL>(a[{words}u * i]), {more}); }}\n");
    } else if computed.is_some() {
        s += "fn at(i: u32) -> VAL { return element(i); }\n";
    } else if !aligned {
        s += &format!("fn at(i: u32) -> VAL {{ return pick(a[i / {each}u], i % {each}u); }}\n");
    }

    // `lines` is where the second result starts.
    let by = "bitcast<f32>(p[5])";
    let value = match op {
        _ if whole => match op {
            Statistic::Any => "u32(s.x != 0)".to_string(),
            Statistic::All => "u32(s.x == 0)".to_string(),
            _ => "bitcast<u32>(s.x)".to_string(),
        },
        Statistic::Sum | Statistic::Norm1 => format!("bitcast<u32>(s.x * {by})"),
        Statistic::Norm2 => "bitcast<u32>(sqrt(s.x))".into(),
        Statistic::NormP => format!("bitcast<u32>(pw(s.x, 1.0 / {by}))"),
        Statistic::Var => format!("bitcast<u32>(s.s / {by})"),
        Statistic::LogSumExp => "bitcast<u32>(s.x + log1p(s.s + (s.c - 1.0)))".into(),
        _ => "bitcast<u32>(s.x)".into(),
    };
    let write = match (pass.raw, op.is_position()) {
        (true, _) => match words {
            1 => "o[i] = bitcast<u32>(s.x);".to_string(),
            2 => "o[2u * i] = bitcast<u32>(s.x); o[2u * i + 1u] = s.at;".to_string(),
            _ => "o[3u * i] = bitcast<u32>(s.x); o[3u * i + 1u] = bitcast<u32>(s.s); o[3u * i + 2u] = bitcast<u32>(s.c);"
                .to_string(),
        },
        (false, true) => {
            "if ((p[6] & 4u) != 0u) { o[i] = bitcast<u32>(s.x); o[p[9] + i] = s.at; } else { o[i] = s.at; }".into()
        }
        (false, false) if op == Statistic::Var => {
            format!("o[i] = {value}; if ((p[6] & 4u) != 0u) {{ o[p[9] + i] = bitcast<u32>(s.x); }}")
        }
        _ => format!("o[i] = {value};"),
    };
    if let Some(to) = packed {
        let bits = match to {
            DType::F16 => format!("f16_bits({value})"),
            DType::BF16 => format!("bf16_bits({value})"),
            _ => value,
        };
        s += HALF_FN;
        s += &format!("fn bits(s: State) -> u32 {{ return {bits}; }}\n");
    } else {
        s += &format!("fn finish(i: u32, s: State) {{ {write} }}\n");
    }
    let per = packed.map(|to| if to == DType::Bool { 4 } else { 2 });
    if rows { s + &rows_main(op, pass, states, per, computed.is_some()) } else { s + &columns_main(states) }
}

/// Values that an item asks for before it uses the first. One by one it waited for each: the sum of 1024 rows of 384 took
/// 2.4 times as long on an RTX 5060 Ti.
const AHEAD: usize = 8;

fn columns_main(states: bool) -> String {
    let load = |j: &str| format!("{}(base + ({j}) * inner)", if states { "state_at" } else { "at" });
    // The same elements in the same order, so that the bits do not depend on it.
    let take = |v: &str, j: &str| match states {
        true => format!("s = join(s, {v});"),
        false => format!("s = add(s, {v}, {j}, 1.0 / (s.c + 1.0));"),
    };
    let each = |code: &dyn Fn(usize) -> String| (0..AHEAD).map(code).collect::<Vec<_>>().join(" ");
    let loads = each(&|k| format!("let w{k} = {};", load(&format!("j + {k}u"))));
    let takes = each(&|k| take(&format!("w{k}"), &format!("j + {k}u")));
    let one = take(&load("j"), "j");
    format!(
        "@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let i = (g.x + g.y * p[12]) * {GROUP}u + t;
    if (i >= p[0]) {{ return; }}
    let n = p[1]; let inner = p[8];
    let row = i / inner / p[3]; let first = i / inner % p[3] * p[2];
    let last = min(first + p[2], n); let base = row * n * inner + i % inner;
    var s = none();
    var j = first;
    for (; j + {AHEAD}u <= last; j += {AHEAD}u) {{
        {loads}
        {takes}
    }}
    for (; j < last; j++) {{ {one} }}
    finish(i, s);
}}"
    )
}

/// With `packed`, so many results share a word.
fn rows_main(op: Statistic, pass: &Pass, states: bool, packed: Option<usize>, computed: bool) -> String {
    let (lines, per) = (Pass::lines(op), pass.stored.per());
    let group = items(pass);
    let each = per / 4;
    let [kind, keep, open] = kept(op.state());
    let read = if states {
        // As in `columns_main`: one by one, the 4096 states of a long line took 12 us of an RTX 5060 Ti and not 6.
        let each = |code: &dyn Fn(usize) -> String| (0..AHEAD).map(code).collect::<Vec<_>>().join("\n                ");
        let loads = each(&|k| format!("let w{k} = state_at(base + (j + {k}u * team) * inner);"));
        let joins = each(&|k| format!("s = join(s, w{k});"));
        format!(
            "let base = (line / inner * n + first) * inner + line % inner;
            var j = t;
            for (; j + {}u * team < len; j += {AHEAD}u * team) {{
                {loads}
                {joins}
            }}
            for (; j < len; j += team) {{ s = join(s, state_at(base + j * inner)); }}",
            AHEAD - 1
        )
    } else if !pass.aligned {
        "let base = (line / inner * n + first) * inner + line % inner;
            for (var j = t; j < len; j += team) { s = add(s, at(base + j * inner), first + j, 1.0 / (s.c + 1.0)); }"
            .to_string()
    } else {
        // Bytes are tested a word at a time.
        let body = match op {
            // The same elements in the same order.
            _ if computed => (0..4)
                .map(|e| format!("l{e} = add(l{e}, element(line * n + first + 4u * j + {e}u), first + 4u * j + {e}u, r);\n                "))
                .fold("let r = 1.0 / (l0.c + 1.0);\n                ".to_string(), |all, one| all + &one),
            Statistic::Any => "l0.x |= bitcast<i32>(w.x | w.y | w.z | w.w);".to_string(),
            Statistic::All => {
                "let z = (w - vec4<u32>(0x01010101u)) & ~w & vec4<u32>(0x80808080u);
                l0.x |= bitcast<i32>(z.x | z.y | z.z | z.w);"
                    .to_string()
            }
            _ => (0..each)
                .flat_map(|e| (0..4).map(move |lane| (lane, e)))
                .map(|(lane, e)| {
                    let (word, at) = (["x", "y", "z", "w"][lane], lane * each + e);
                    let shared = if lane > 0 { "" } else { "r = 1.0 / (l0.c + 1.0);\n                " };
                    format!("{shared}l{lane} = add(l{lane}, pick(w.{word}, {e}u), first + {per}u * j + {at}u, r);\n                ")
                })
                .collect(),
        };
        let word = if computed { "" } else { "let w = a[base + j];" };
        // Four loads under way at a time: a loop that waits for each spends a short launch waiting. The same
        // elements in the same order, so that the bits do not depend on it.
        let ahead: String = if computed {
            String::new()
        } else {
            let loads: String = (0..4).map(|k| format!("let w{k} = a[base + i + {k}u * team];\n                ")).collect();
            let bodies: String = (0..4)
                .map(|k| format!("{{ let w = w{k}; let j = i + {k}u * team;\n                {body} }}\n                "))
                .collect();
            format!(
                "for (; i + 3u * team < len / {per}u; i += 4u * team) {{
                {loads}{bodies}
            }}"
            )
        };
        format!(
            "let base = (line * n + first) / {per}u;
            var r: f32;
            var l0 = none(); var l1 = none(); var l2 = none(); var l3 = none();
            var i = t;
            {ahead}
            for (var j = i; j < len / {per}u; j += team) {{
                {word}
                {body}
            }}
            s = join(join(l0, l1), join(l2, l3));"
        )
    };
    let (shared, write, last) = match packed {
        None => (String::new(), "finish(head + t, s);", String::new()),
        Some(per) => {
            let word = (1..per).map(|e| format!(" | w[at + {e}u] << {}u", 32 / per * e)).collect::<String>();
            let last = format!(
                "
    workgroupBarrier();
    if (t < {}u && head + {per}u * t < p[0]) {{
        let at = ours + {per}u * t;
        o[(head + {per}u * t) / {per}u] = w[at]{word};
    }}",
                lines / per
            );
            (format!("var<workgroup> w: array<u32, {}>;\n", lines * group), "w[ours + t] = bits(s);", last)
        }
    };
    format!(
        "{shared}alias Kept = {kind};
fn keep(s: State) -> Kept {{ return {keep}; }}
fn open(k: Kept) -> State {{ return {open}; }}
var<workgroup> r: array<Kept, {}>;
@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) local: u32) {{
    let n = p[1]; let inner = p[8]; let side = p[4]; let team = side * side;
    let t = local % team; let ours = (local - t) * {lines}u;
    let head = ((g.x + g.y * p[12]) * ({group}u / team) + local / team) * {lines}u;
    for (var q = 0u; q < {lines}u; q++) {{
        let id = head + q; let line = id / p[3]; let first = id % p[3] * p[2];
        var s = none();
        if (id < p[0]) {{
            let len = min(p[2], n - first);
            {read}
        }}
        r[local * {lines}u + q] = keep(s);
    }}
    workgroupBarrier();
    if (t < side) {{
        for (var q = 0u; q < {lines}u; q++) {{
            let to = ours + t * side * {lines}u + q;
            var s = open(r[to]);
            for (var e = 1u; e < side; e++) {{ s = join(s, open(r[to + e * {lines}u])); }}
            r[to] = keep(s);
        }}
    }}
    workgroupBarrier();
    if (t < {lines}u && head + t < p[0]) {{
        var s = open(r[ours + t]);
        for (var e = 1u; e < side; e++) {{ s = join(s, open(r[ours + t + e * side * {lines}u])); }}
        {write}
    }}{last}
}}",
        lines * group
    )
}

impl Gpu {
    pub(super) fn aggregate_lines(&self, a: &Buf, s: &Aggregate) -> Option<Buf> {
        self.aggregate_from(None, &[a], s, &[])
    }

    /// With `first`, the key of a chain of operations that computes the elements from `inputs` and
    /// has the parameters `more`.
    pub(super) fn aggregate_from(
        &self,
        first: Option<(&str, &dyn Fn() -> String)>,
        inputs: &[&Buf],
        s: &Aggregate,
        more: &[u32],
    ) -> Option<Buf> {
        if !s.is_defined() || (s.lines() * s.n).max(s.words()) > u32::MAX as usize {
            return None;
        }
        let mut from: Option<Buf> = None;
        let mut written = None;
        for pass in passes(s, SIDE, true) {
            let groups = pass.groups(s.op, items(&pass));
            let across = groups.min(MAX_GROUPS);
            let size = [across as u32, groups.div_ceil(across) as u32, 1];
            if size[1] as usize > MAX_GROUPS {
                return None;
            }
            let Pass { stored, rows, parts, n, chunk, cut, side, aligned, raw: states, inner } = pass;
            // The kernels of chains do not say what they are for, and those only end in 32 bits.
            written = packs(s, &pass);
            let to = written.map_or(String::new(), |to| format!("_{to:?}"));
            let key = format!("agg_{stored:?}_{:?}_{rows}_{aligned}_{states}_{}{to}", s.op, items(&pass));
            let words = if states {
                parts * s.op.state()
            } else if let Some(to) = written {
                to.words(parts)
            } else {
                parts * (1 + s.both as usize)
            };
            let mut p = [parts, n, chunk, cut, side, 0, pass.flags(s.both), 0, inner, parts].map(|v| v as u32).to_vec();
            p[5] = s.by.to_bits();
            p.extend([f32::INFINITY.to_bits(), 0x7fc0_0000, across as u32]);
            from = Some(match (&from, first) {
                (Some(states), _) => self.run(&key, || source(s.op, &pass, written, None), &[raw(states)], p, words, size),
                (None, Some((key, chain))) => {
                    p.extend(more);
                    let inputs: Vec<&wgpu::Buffer> = inputs.iter().map(|b| raw(b)).collect();
                    self.run(key, chain, &inputs, p, words, size)
                }
                (None, None) => self.run(&key, || source(s.op, &pass, written, None), &[raw(inputs[0])], p, words, size),
            });
        }
        let y = from?;
        let lane = s.to.lane();
        // One 0 or 1 is the same word as `Bool`.
        let one = s.to == DType::Bool && s.lines() == 1;
        if written.is_some() || s.op.is_position() || s.to == lane || one { Some(y) } else { Some(self.cast(&y, lane, s.to, s.lines())) }
    }
}
