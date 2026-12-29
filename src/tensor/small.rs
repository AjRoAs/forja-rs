//! Cholesky, systems, determinants, inverses and LU of many small matrices on GPUs. An item of a
//! group holds a row in its registers, and a group several matrices: only the row of the pivot goes
//! through the memory that the group shares. Rows do not move. `pos` is where LAPACK's swaps would
//! have the row of an item, which is all that they are needed for.
//!
//! The kernels are written once, in C with a few macros, for each number of vectors in a row.
//!
//! Every function gives `None` where the kernels do not apply, and also if a matrix has a pivot that
//! is 0 or not finite: the host then names it, or spreads the NaN as it does. Such a matrix has a mark
//! where its result begins, so that the result is all that there is in the buffer. A determinant, and
//! `p`, `l` and `u`, are right for every matrix, and nobody looks at them.

use super::*;
use crate::failure::lock;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Mutex;

/// The orders that the kernels take.
const ORDERS: std::ops::RangeInclusive<usize> = 8..=64;
/// Columns of the right side in one launch.
const MOST_RIGHT: usize = 32;
/// Items of a group, on every device.
const GROUP: usize = 256;
const AXES: [&str; 4] = ["x", "y", "z", "w"];

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Det,
    Solve,
    Inverse,
    /// `l` and `u` in one matrix, and the row of the matrix that each of its rows is.
    Lu,
    /// `p` of all matrices, then every `l`, and then every `u`.
    Split,
    /// `l`, from the lower triangle. Only positive pivots are good.
    Cholesky,
}

macro_rules! put {
    ($s:ident, $($t:tt)*) => { writeln!($s, $($t)*).unwrap() };
}

/// Items for each matrix.
fn items(n: usize) -> usize {
    if n <= 32 { 32 } else { 64 }
}

/// The body of a kernel for matrices of `4 * vn - 3` to `4 * vn` columns with `vr` vectors to the
/// right of them. `each` words of `o` are for each matrix. If a pivot is 0 or not finite, the first one
/// is 0 for a Cholesky and NaN for the others. `fours`: whether vectors come from
/// memory whole, and go to it.
fn body(mode: Mode, items: usize, vn: usize, vr: usize, fours: [bool; 2]) -> String {
    let (many, v) = (GROUP / items, vn + vr);
    let mut s = String::new();
    put!(
        s,
        "idx n = PARAM(0); idx rhs = PARAM(1); idx count = PARAM(2); idx each = PARAM(3);"
    );
    put!(s, "if (team * {many}u >= count) {{ return; }}");
    put!(
        s,
        "idx which = lane / {items}u; idx q = lane % {items}u; idx me = team * {many}u + which;"
    );
    put!(
        s,
        "bool mine = me < count && q < n; idx whole = me * n * n; idx from_a = whole + q * n;"
    );
    for c in 0..vn {
        put!(s, "float4 a{c} = ZERO4;");
    }
    put!(s, "if (mine) {{");
    if fours[0] {
        (0..vn).for_each(|c| put!(s, "a{c} = LOAD4(from_a + {}u);", 4 * c));
    }
    let singly = if fours[0] { 0 } else { 4 * vn };
    for j in 0..singly {
        let guard = if j + 3 < 4 * vn {
            String::new()
        } else {
            format!("if ({j}u < n) ")
        };
        let at = match mode {
            Mode::Cholesky => format!("SELECT(whole + {j}u * n + q, from_a + {j}u, {j}u <= q)"),
            _ => format!("from_a + {j}u"),
        };
        put!(s, "{guard}{{ a{}.{} = a[{at}]; }}", j / 4, AXES[j % 4]);
    }
    put!(s, "}}");
    for c in 0..vr {
        put!(s, "float4 a{} = ZERO4;", vn + c);
        for (i, axis) in AXES.iter().enumerate() {
            let j = 4 * c + i;
            put!(
                s,
                "if (mine && {j}u < rhs) {{ a{}.{axis} = b[(me * n + q) * rhs + {j}u]; }}",
                vn + c
            );
        }
    }
    // Writes four columns of a row from `j` on, whose first one is at `at`.
    let keep = |at: &str, j: usize, v: [String; 4]| -> String {
        if fours[1] {
            return format!("STORE4({at}, FLOAT4({}));\n", v.join(", "));
        }
        (v.iter().enumerate())
            .map(|(i, v)| format!("if ({}u < n) {{ o[{at} + {i}u] = {v}; }}\n", j + i))
            .collect()
    };
    let value = |j: usize| format!("a{}.{}", j / 4, AXES[j % 4]);
    // The columns go by four, and the vectors of a row turn after each four: the current one is
    // always `a0`, so that no index is a variable and the code is short.
    let turn = |back: bool| -> String {
        let from = |c: usize| {
            if back {
                (c + vn - 1) % vn
            } else {
                (c + 1) % vn
            }
        };
        let old: String = (0..vn).map(|c| format!("float4 t{c} = a{c}; ")).collect();
        old + &(0..vn)
            .map(|c| format!("a{c} = t{}; ", from(c)))
            .collect::<String>()
    };
    // The part of a pivot's row that changes other rows. What is left of it are columns that are
    // done, and hold `l`.
    let share = |side: usize, done: bool| -> String {
        (0..v)
            .map(|c| {
                let value = if done && (1..vn).contains(&c) {
                    format!("SELECT(a{c}, ZERO4, g + {c}u >= {vn}u)")
                } else {
                    format!("a{c}")
                };
                format!("up[(which * 2u + {side}u) * {v}u + {c}u] = {value}; ")
            })
            .collect()
    };
    let read = |side: usize, from: usize| -> String {
        (from..v)
            .map(|c| format!("float4 u{c} = up[(which * 2u + {side}u) * {v}u + {c}u]; "))
            .collect()
    };
    let subtract = |axis: usize| -> String {
        let now: String = AXES[axis + 1..]
            .iter()
            .map(|x| format!("a0.{x} -= f * u0.{x}; "))
            .collect();
        now + &(1..v)
            .map(|c| format!("a{c} -= f * u{c}; "))
            .collect::<String>()
    };
    if mode == Mode::Cholesky {
        // Elimination of the whole symmetric matrix: the row of a pivot is its column too.
        put!(s, "bool good = true;");
        put!(s, "for (idx g = 0u; g < {vn}u; g++) {{");
        for (i, x) in AXES.iter().enumerate() {
            put!(
                s,
                "if (g * 4u + {i}u < n) {{ idx k = g * 4u + {i}u;\nif (q == k) {{ {}}}\nWAIT;\n{}",
                share(i % 2, true),
                read(i % 2, 0)
            );
            put!(
                s,
                "float d = u0.{x}; bool fine = d > 0.0f && AS_BITS(d) < 0x7f800000u; good = good && fine;"
            );
            put!(
                s,
                "float over = SELECT(0.0f, 1.0f / d, fine); float root = SELECT(0.0f, SQRT(d), fine);"
            );
            put!(
                s,
                "float f = SELECT(0.0f, a0.{x} * over, q > k);\n{}",
                subtract(i)
            );
            put!(
                s,
                "a0.{x} = SELECT(SELECT(a0.{x}, root, q == k), f * root, q > k);\n}}"
            );
        }
        put!(s, "{}\n}}\nif (mine) {{", turn(false));
        for c in (0..4 * vn).step_by(4) {
            let four = [0, 1, 2, 3].map(|i| match c + i {
                // The mark of a matrix that is not good.
                0 => format!("SELECT(0.0f, {}, good || q > 0u)", value(0)),
                j => format!("SELECT(0.0f, {}, {j}u <= q)", value(j)),
            });
            s += &keep(&format!("me * each + q * n + {c}u"), c, four);
        }
        put!(s, "}}");
        return s;
    }
    put!(s, "idx pos = q; bool good = true;");
    if mode == Mode::Det {
        put!(
            s,
            "bool odd = false; float mantissa = 1.0f; idx exponent = 1048576u; bool none = false; bool endless = false; bool wild = false;"
        );
    }
    let part = items / 8;
    put!(s, "for (idx g = 0u; g < {vn}u; g++) {{");
    for (i, x) in AXES.iter().enumerate() {
        // The largest element of the column, and the first one where the swaps would have it.
        put!(s, "if (g * 4u + {i}u < n) {{ idx k = g * 4u + {i}u;");
        put!(
            s,
            "if (mine && pos >= k) {{ best[which * {items}u + pos] = AS_BITS(a0.{x}) & 0x7fffffffu; }}\nWAIT;"
        );
        put!(
            s,
            "if (q < 8u) {{ idx top = 0u; idx at = k; for (idx r = q * {part}u; r < q * {part}u + {part}u; r++) {{ if (r >= k && r < n) {{"
        );
        put!(
            s,
            "idx size = best[which * {items}u + r] + 1u; if (size > top) {{ top = size; at = r; }} }} }}"
        );
        put!(
            s,
            "lead[which * 16u + q] = top; lead[which * 16u + q + 8u] = at; }}\nWAIT;"
        );
        put!(s, "idx top = 0u; idx to = k;");
        for e in 0..8 {
            put!(
                s,
                "{{ idx size = lead[which * 16u + {e}u]; if (size > top) {{ top = size; to = lead[which * 16u + {}u]; }} }}",
                e + 8
            );
        }
        put!(
            s,
            "bool chosen = mine && pos == to; if (chosen) {{ {}}}\nWAIT;\n{}",
            share(0, mode != Mode::Inverse),
            read(0, 0)
        );
        put!(
            s,
            "float d = u0.{x}; bool some = ABS(d) > 0.0f; bool fine = top > 1u && top <= 0x7f800000u && some; good = good && fine; float over = SELECT(0.0f, 1.0f / d, {});",
            // An infinite pivot turns infinite rows into NaN and leaves the others.
            match mode {
                Mode::Det => "some",
                // Without a pivot, `l` has zeros and `u` keeps what there is. NaN goes on.
                Mode::Split => "some || top > 0x7f800001u",
                _ => "fine",
            }
        );
        put!(s, "pos = SELECT(SELECT(pos, to, pos == k), k, chosen);");
        if mode == Mode::Inverse {
            put!(
                s,
                "float f = SELECT(a0.{x} * over, 0.0f, chosen); u0.{x} = 0.0f;"
            );
            (0..v).for_each(|c| put!(s, "a{c} -= f * u{c};"));
            put!(
                s,
                "if (chosen) {{ {}a0.{x} = over; }} else {{ a0.{x} = -f; }}",
                (0..v)
                    .map(|c| format!("a{c} = over * a{c}; "))
                    .collect::<String>()
            );
        } else {
            put!(
                s,
                "bool below = pos > k; float f = SELECT(0.0f, a0.{x} * over, below);\n{}",
                subtract(i)
            );
            put!(s, "if (below) {{ a0.{x} = f; }}");
        }
        if mode == Mode::Det {
            put!(
                s,
                "odd = odd != ((to != k) != (d < 0.0f)); wild = wild || top > 0x7f800001u; endless = endless || top == 0x7f800001u; none = none || top <= 1u || (top <= 0x7f800000u && !some);"
            );
            // Tiny numbers first grow by 2^64, since a GPU may take them for 0.
            put!(
                s,
                "float size = SELECT(1.0f, ABS(d), fine); bool tiny = size < 1e-30f; idx bits = AS_BITS(SELECT(size, size * 1.8446744e19f, tiny));"
            );
            put!(
                s,
                "exponent += (bits >> 23u) - SELECT(127u, 191u, tiny); mantissa *= AS_FLOAT((bits & 0x7fffffu) | 0x3f800000u);"
            );
            put!(
                s,
                "if (mantissa >= 2.0f) {{ mantissa *= 0.5f; exponent += 1u; }}"
            );
        }
        put!(s, "}}");
    }
    put!(s, "{}\n}}", turn(false));
    put!(s, "idx out = me * each;");
    match mode {
        Mode::Det => {
            // `mantissa` times a power of two, by way of a normal number where the result is not one.
            put!(
                s,
                "bool small = exponent < 1048576u - 126u; idx power = exponent + 127u - 1048576u + SELECT(0u, 126u, small);"
            );
            put!(
                s,
                "float size = SELECT(mantissa, mantissa * AS_FLOAT(0x00800000u), small) * AS_FLOAT(SELECT(power << 23u, 0u, power > 254u));"
            );
            // No constant of WGSL may be infinite or NaN.
            put!(
                s,
                "size = SELECT(size, AS_FLOAT(0x7f800000u + q), endless || (exponent > 1048576u + 127u && !none));"
            );
            put!(
                s,
                "size = SELECT(SELECT(size, 0.0f, none), AS_FLOAT(0x7fc00000u + q), wild || (none && endless));"
            );
            put!(
                s,
                "if (mine && q == 0u) {{ o[out] = SELECT(size, -size, odd); }}"
            );
        }
        Mode::Solve => {
            put!(s, "for (idx g = {vn}u; g > 0u; g--) {{\n{}", turn(true));
            for (i, x) in AXES.iter().enumerate().rev() {
                put!(s, "if (g * 4u - {0}u < n) {{ idx k = g * 4u - {0}u;", 4 - i);
                let scaled: String = (vn..v).map(|c| format!("a{c} = over * a{c}; ")).collect();
                let shared: String = (vn..v)
                    .map(|c| format!("up[(which * 2u + {}u) * {v}u + {c}u] = a{c}; ", i % 2))
                    .collect();
                put!(
                    s,
                    "if (mine && pos == k) {{ float over = 1.0f / a0.{x}; {scaled}{shared}}}\nWAIT;"
                );
                put!(
                    s,
                    "{}float f = SELECT(0.0f, a0.{x}, pos < k);",
                    read(i % 2, vn)
                );
                (vn..v).for_each(|c| put!(s, "a{c} -= f * u{c};"));
                put!(s, "}}");
            }
            put!(s, "}}");
            for j in 0..4 * vr {
                put!(
                    s,
                    "if (mine && {j}u < rhs) {{ o[out + pos * rhs + {j}u] = {}; }}",
                    marked(j == 0, "pos", vn + j / 4, AXES[j % 4])
                );
            }
        }
        Mode::Inverse => {
            put!(
                s,
                "if (mine) {{ best[which * {items}u + pos] = q; }}\nWAIT;\nif (mine) {{"
            );
            for j in 0..4 * vn {
                put!(
                    s,
                    "if ({j}u < n) {{ idx to = pos * n + best[which * {items}u + {j}u]; o[out + to] = {}; }}",
                    marked(true, "to", j / 4, AXES[j % 4])
                );
            }
            put!(s, "}}");
        }
        Mode::Split => {
            put!(s, "if (mine) {{ idx all = count * n * n;");
            for c in (0..4 * vn).step_by(4) {
                let four = |f: &dyn Fn(usize) -> String| [0, 1, 2, 3].map(|i| f(c + i));
                let one = |j: usize| format!("SELECT(0.0f, 1.0f, pos == {j}u)");
                let l = |j: usize| format!("SELECT({}, {}, {j}u < pos)", one(j), value(j));
                let u = |j: usize| format!("SELECT({}, 0.0f, {j}u < pos)", value(j));
                s += &keep(&format!("whole + q * n + {c}u"), c, four(&one));
                let at = format!("whole + pos * n + {c}u");
                s += &keep(&format!("all + {at}"), c, four(&l));
                s += &keep(&format!("2u * all + {at}"), c, four(&u));
            }
            put!(s, "}}");
        }
        _ => {
            put!(s, "if (mine) {{");
            for c in (0..4 * vn).step_by(4) {
                let four = [0, 1, 2, 3].map(|i| value(c + i));
                s += &keep(&format!("out + pos * n + {c}u"), c, four);
            }
            // These come to the host anyway, and the mark goes with them.
            put!(
                s,
                "o[out + n * n + pos] = SELECT(AS_FLOAT(0x7fc00000u + pos), TO_FLOAT(q), good || pos > 0u); }}"
            );
        }
    };
    s
}

/// A value of the result, or NaN instead of the first one of a matrix that is not good.
fn marked(first: bool, at: &str, vector: usize, axis: &str) -> String {
    if first {
        format!("SELECT(AS_FLOAT(0x7fc00000u + {at}), a{vector}.{axis}, good || {at} > 0u)")
    } else {
        format!("a{vector}.{axis}")
    }
}

/// What the C needs besides the beginning of `kernels.c`.
const C: &str = "
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE)
#define ZERO4 ((float4)(0.0f))
#define FLOAT4(a, b, c, d) ((float4)(a, b, c, d))
#define TO_FLOAT(x) convert_float(x)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#define ZERO4 make_float4(0.0f, 0.0f, 0.0f, 0.0f)
#define FLOAT4(a, b, c, d) make_float4(a, b, c, d)
#define TO_FLOAT(x) ((float)(x))
#ifndef __HIP__
FN float4 operator*(float a, float4 b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
FN float4 operator*(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
FN float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
FN void operator+=(float4& a, float4 b) { a = a + b; }
FN void operator-=(float4& a, float4 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w; }
#endif
#endif
#define LOAD4(at) (*(GLOBAL const float4*)(a + (at)))
#define STORE4(at, v) *(GLOBAL float4*)(o + (at)) = v
#define SELECT(no, yes, which) ((which) ? (yes) : (no))
#define SQRT(x) F(sqrt)(x)
#define ABS(x) F(fabs)(x)
";

/// What a group shares: name, whether it has vectors, and length.
type Shared = [(&'static str, bool, usize)];

fn shared(v: usize) -> [(&'static str, bool, usize); 3] {
    let many = GROUP / 32;
    [
        ("up", true, 2 * many * v),
        ("best", false, GROUP),
        ("lead", false, 16 * many),
    ]
}

fn c(name: &str, shared: &Shared, right: bool, body: &str) -> String {
    let right = if right { "GLOBAL const float* b, " } else { "" };
    let memory: String = shared
        .iter()
        .map(|&(name, vectors, len)| {
            format!(
                "SHARED {} {name}[{len}];\n",
                if vectors { "float4" } else { "idx" }
            )
        })
        .collect();
    format!(
        "{C}KERNEL {name}(GLOBAL float* o, GLOBAL const float* a, {right}Params p) {{
const idx lane = LOCAL_ID, team = GROUP_ID;
{memory}{body}}}
"
    )
}

fn wgsl(shared: &Shared, body: &str) -> String {
    let memory: String = shared
        .iter()
        .map(|&(name, vectors, len)| {
            format!(
                "var<workgroup> {name}: array<{}, {len}>;\n",
                if vectors { "vec4<f32>" } else { "u32" }
            )
        })
        .collect();
    let mut body = body.to_string();
    let mut functions = String::new();
    if body.contains("LOAD4(") {
        functions += "fn LOAD4(at: u32) -> vec4<f32> { return a[at / 4u]; }\n";
    }
    if body.contains("STORE4(") {
        functions += "fn STORE4(at: u32, v: vec4<f32>) { o[at / 4u] = v; }\n";
    }
    for k in 0..4 {
        body = body.replace(&format!("PARAM({k})"), &format!("p[{k}]"));
    }
    for (c, wgsl) in [
        ("float4 ", "var "),
        ("float ", "var "),
        ("bool ", "var "),
        ("idx ", "var "),
        ("WAIT;", "workgroupBarrier();"),
        ("ZERO4", "vec4<f32>()"),
        ("FLOAT4(", "vec4<f32>("),
        ("SELECT(", "select("),
        ("AS_BITS(", "bitcast<u32>("),
        ("AS_FLOAT(", "bitcast<f32>("),
        ("TO_FLOAT(", "f32("),
        ("SQRT(", "sqrt("),
        ("ABS(", "abs("),
    ] {
        body = body.replace(c, wgsl);
    }
    format!(
        "{memory}{functions}@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
let team = id.x;
{body}}}
"
    )
}

/// `[matrices, each]` with the results of a kernel, which has `words` for each matrix.
fn run(x: &Tensor, b: Option<&Tensor>, mode: Mode, words: usize) -> Option<Tensor> {
    let (count, m, n) = x.matrices("small");
    let rhs = b.map_or(0, |b| b.len() / (count * n).max(1));
    // C kernels get a group for every 256 words, and there have to be enough of them.
    let native = !x.device().id().starts_with("gpu");
    let each = words.max(if native { items(n) } else { 1 });
    let mut typed = [Some(x), b].into_iter().flatten().map(|t| t.dtype());
    let fits = m == n && ORDERS.contains(&n) && (2..=65535).contains(&count);
    if !fits || !typed.all(|t| t == DType::F32) || count * each > 1 << 28 {
        return None;
    }
    let (vn, vr) = (n.div_ceil(4), rhs.div_ceil(4));
    let params = [n, rhs, count, each].map(|v| v as u32);
    let (x, shape) = (x.detach(), [count, each]);
    // Only inputs that a kernel reads: wgpu leaves the others out of the layout.
    let inputs: Vec<&Tensor> = [Some(&x), b].into_iter().flatten().collect();
    // One number at a time takes a Radeon up to 4 times as long. A buffer of WGSL has a single type,
    // and only these two modes write nothing but whole vectors.
    let whole = n % 4 == 0;
    let stores = native || matches!(mode, Mode::Cholesky | Mode::Split);
    let fours = [whole && mode != Mode::Cholesky, whole && stores];
    let name = format!(
        "small_{}_{}_{vn}_{vr}_{}",
        mode as usize,
        items(n),
        whole as usize
    );
    let groups = count.div_ceil(GROUP / items(n));
    let body = || body(mode, items(n), vn, vr, fours);
    start(
        name,
        &shared(vn + vr),
        (&body, fours),
        &inputs,
        &params,
        groups,
        &shape,
    )
}

/// Runs the kernel of that name, whose body is only written the first time. `fours`: whether the
/// first input and the result are buffers of vectors for WGSL.
fn start(
    name: String,
    shared: &Shared,
    (body, fours): (&dyn Fn() -> String, [bool; 2]),
    inputs: &[&Tensor],
    params: &[u32],
    groups: usize,
    shape: &[usize],
) -> Option<Tensor> {
    match inputs[0].device().id().split(':').next()? {
        "gpu" => {
            let source = || wgsl(shared, &body());
            let ty = |fours| if fours { "vec4<f32>" } else { "f32" };
            let shader = custom::Shader {
                name: &name,
                output: ty(fours[1]),
                inputs: &[ty(fours[0]), "f32"][..inputs.len()],
                source: &source,
            };
            Tensor::dispatch(
                &shader,
                inputs,
                params,
                [groups as u32, 1, 1],
                shape,
                DType::F32,
            )
        }
        "cuda" | "hip" | "opencl" => {
            // Writing the source takes longer than running it.
            static WRITTEN: Mutex<BTreeMap<String, Arc<custom::Kernel>>> =
                Mutex::new(BTreeMap::new());
            let written = lock(&WRITTEN).get(&name).cloned();
            let kernel = written.unwrap_or_else(|| {
                let c = Some(c(&name, shared, inputs.len() > 1, &body()));
                let kernel = Arc::new(custom::Kernel {
                    name: name.clone(),
                    c,
                    ..Default::default()
                });
                lock(&WRITTEN).insert(name, kernel.clone());
                kernel
            });
            Tensor::launch(&kernel, inputs, params, shape, DType::F32)
        }
        _ => None,
    }
}

/// The first `words` of every row.
fn trimmed(y: Tensor, words: usize) -> Tensor {
    if y.shape()[1] == words {
        y
    } else {
        y.narrow(1, 0, words)
    }
}

/// The same, if no matrix has the mark of a bad pivot: NaN, or 0 as well for a Cholesky.
fn checked(y: Tensor, words: usize, positive: bool) -> Option<Tensor> {
    let first = y.narrow(1, 0, 1).to_vec();
    let good = first
        .iter()
        .all(|f| !f.is_nan() && !(positive && *f == 0.0));
    good.then(|| trimmed(y, words))
}

/// `l` of symmetric positive definite matrices, of which only the lower triangle is read.
pub(super) fn cholesky(x: &Tensor) -> Option<Tensor> {
    let (_, m, n) = x.matrices("cholesky");
    Some(checked(run(x, None, Mode::Cholesky, m * n)?, m * n, true)?.reshape(x.shape()))
}

pub(super) fn det(x: &Tensor) -> Option<Tensor> {
    Some(trimmed(run(x, None, Mode::Det, 1)?, 1).reshape(x.batch()))
}

/// `x` with `a x = b`.
pub(super) fn solve(a: &Tensor, b: &Tensor) -> Option<Tensor> {
    let (count, _, n) = a.matrices("solve");
    let rhs = b.shape()[b.rank() - 1];
    let one = |b: &Tensor, cols: usize| {
        let y = run(a, Some(b), Mode::Solve, n * cols)?;
        Some(checked(y, n * cols, false)?.reshape(&[count, n, cols]))
    };
    let b = b.detach();
    if rhs == 0 {
        return None;
    }
    if rhs <= MOST_RIGHT {
        return Some(one(&b, rhs)?.reshape(b.shape()));
    }
    let b3 = b.reshape(&[count, n, rhs]);
    let parts: Option<Vec<Tensor>> = (0..rhs)
        .step_by(MOST_RIGHT)
        .map(|at| {
            let cols = MOST_RIGHT.min(rhs - at);
            one(&b3.narrow(2, at, cols), cols)
        })
        .collect();
    let parts = parts?;
    Some(Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2).reshape(b.shape()))
}

pub(super) fn inverse(x: &Tensor) -> Option<Tensor> {
    let (_, m, n) = x.matrices("inverse");
    Some(checked(run(x, None, Mode::Inverse, m * n)?, m * n, false)?.reshape(x.shape()))
}

/// `l` and `u` in one matrix, and the rows of `p a`.
pub(super) fn lu(x: &Tensor) -> Option<(Tensor, Vec<usize>)> {
    let (_, m, n) = x.matrices("lu");
    let y = run(x, None, Mode::Lu, n * n + n)?;
    let last = y.narrow(1, m * n, n).to_vec();
    if last.iter().any(|v| v.is_nan()) {
        return None;
    }
    let rows = last.into_iter().map(|v| v as usize).collect();
    Some((y.narrow(1, 0, m * n).reshape(x.shape()), rows))
}

/// `p`, `l` and `u` with `x = p l u`.
pub(super) fn split_lu(x: &Tensor) -> Option<[Tensor; 3]> {
    let (count, m, n) = x.matrices("lu");
    let all = run(x, None, Mode::Split, 3 * m * n)?.reshape(&[3, count * m * n]);
    Some([0, 1, 2].map(|part| all.narrow(0, part, 1).reshape(x.shape())))
}

/// Sweeps over all pairs of columns before giving up. Random matrices of 32 x 32 take 6 to 8.
const SWEEPS: usize = 14;

/// One-sided Jacobi: an item has a column of the matrix, or of its transpose if that is the taller
/// one, and the column of the rotations that goes with it. In each round every column meets another
/// one and both items work out the same rotation. In the end the lengths are the singular values.
///
/// Columns of `4 * vp` values, up to `4 * vk` of them, `many` matrices in a group. Parameters: `m`,
/// `n`, matrices, words for each one. The values are NaN if it did not converge.
fn jacobi(vp: usize, vk: usize, many: usize) -> String {
    let v = vp + vk;
    let mut s = String::new();
    put!(
        s,
        "idx m = PARAM(0); idx n = PARAM(1); idx count = PARAM(2); idx each = PARAM(3);"
    );
    put!(
        s,
        "bool wide = m < n; idx rows = SELECT(m, n, wide); idx k = SELECT(n, m, wide);"
    );
    put!(s, "if (team * {many}u >= count) {{ return; }}");
    put!(
        s,
        "idx which = lane / 32u; idx q = lane % 32u; idx me = team * {many}u + which;"
    );
    put!(
        s,
        "bool mine = which < {many}u && me < count && q < k; idx from_a = me * m * n;"
    );
    let all = |f: &dyn Fn(usize) -> String| (0..v).map(f).collect::<String>();
    put!(s, "{}", all(&|c| format!("float4 a{c} = ZERO4; ")));
    put!(s, "float top = 0.0f; if (mine) {{");
    for j in 0..4 * vp {
        put!(
            s,
            "if ({j}u < rows) {{ float e = a[from_a + SELECT({j}u * n + q, q * n + {j}u, wide)]; a{}.{} = e; top = SELECT(top, ABS(e), !(ABS(e) <= top)); }}",
            j / 4,
            AXES[j % 4]
        );
    }
    for j in 0..4 * vk {
        put!(
            s,
            "if (q == {j}u) {{ a{}.{} = 1.0f; }}",
            vp + j / 4,
            AXES[j % 4]
        );
    }
    put!(s, "}}");
    // Squares of the largest value have to fit. All have read it before the first length takes its place.
    put!(
        s,
        "if (which < {many}u) {{ best[lane] = AS_BITS(top); }}\nWAIT;"
    );
    put!(
        s,
        "for (idx i = 0u; i < k; i++) {{ if (which < {many}u) {{ float e = AS_FLOAT(best[which * 32u + i]); top = SELECT(top, e, !(e <= top)); }} }}\nWAIT;"
    );
    put!(
        s,
        "bool usable = top > 0.0f && AS_BITS(top) < 0x7f800000u; float down = SELECT(0.0f, 1.0f / top, usable && top > 1e-37f);"
    );
    put!(
        s,
        "{}",
        (0..vp)
            .map(|c| format!("a{c} = down * a{c}; "))
            .collect::<String>()
    );
    // An odd number of columns has one that rests.
    put!(
        s,
        "idx even = k + (k & 1u); idx last = even - 1u; bool done = false; idx calm = 0u;"
    );
    put!(
        s,
        "for (idx sweep = 0u; sweep < {SWEEPS}u; sweep++) {{ if (calm == 0u) {{\nidx moved = 0u;"
    );
    put!(s, "for (idx round = 0u; round < last; round++) {{");
    // i + j = round modulo even - 1, and who would meet itself meets the last one.
    put!(
        s,
        "idx other = (round + last - q % last) % last; if (other == q) {{ other = last; }} if (q == last) {{ other = round * (even / 2u) % last; }}"
    );
    put!(s, "bool meets = mine && other < k;");
    let dot = |a: &str, b: &str| -> String {
        let sum: String = (0..vp).map(|c| format!("t += {a}{c} * {b}{c}; ")).collect();
        format!("t = ZERO4; {sum}")
    };
    // Both items have to find the same angle to the last bit, or the rotations are not orthogonal. A
    // compiler may round two sums of the same numbers in different ways, so each length is made once.
    put!(
        s,
        "float4 t = ZERO4; {}float own = t.x + t.y + t.z + t.w;",
        dot("a", "a")
    );
    put!(
        s,
        "if (mine) {{ best[lane] = AS_BITS(own); {}}}\nWAIT;",
        all(&|c| format!("up[lane * {v}u + {c}u] = a{c}; "))
    );
    put!(
        s,
        "if (meets) {{ idx at = (which * 32u + other) * {v}u; float theirs = AS_FLOAT(best[which * 32u + other]);\n{}",
        all(&|c| format!("float4 b{c} = up[at + {c}u]; "))
    );
    put!(s, "{}float both = t.x + t.y + t.z + t.w;", dot("a", "b"));
    // The first of the two is x and the second y: x' = c x - s y, y' = s x + c y.
    put!(
        s,
        "bool first = q < other; float size = SQRT(own) * SQRT(theirs);"
    );
    put!(s, "if (ABS(both) > 6e-8f * size && size > 0.0f) {{");
    put!(s, "if (ABS(both) > 4e-7f * size) {{ moved = 1u; }}");
    put!(
        s,
        "float zeta = SELECT(own - theirs, theirs - own, first) / (2.0f * both);"
    );
    // Its square may leave the range, and then the angle is 1 / (2 zeta).
    put!(
        s,
        "float big = ABS(zeta); float tangent = SELECT(1.0f / (big + SQRT(1.0f + big * big)), 0.5f / big, big > 1e9f);"
    );
    put!(
        s,
        "tangent = SELECT(-tangent, tangent, zeta >= 0.0f); float cosine = 1.0f / SQRT(1.0f + tangent * tangent); float sine = cosine * tangent;"
    );
    put!(s, "float cross = SELECT(sine, -sine, first);");
    put!(
        s,
        "{}}} }}\nWAIT;\n}}",
        all(&|c| format!("a{c} = cosine * a{c} + cross * b{c}; "))
    );
    // The group goes on until all its matrices rest.
    put!(s, "if (which < {many}u) {{ best[lane] = moved; }}\nWAIT;");
    put!(
        s,
        "idx rest = 0u; idx busy = 0u; for (idx i = 0u; i < {}u; i++) {{ if (best[i] != 0u) {{ busy = 1u; if (i / 32u == which) {{ rest = 1u; }} }} }}\nWAIT;",
        32 * many
    );
    put!(s, "done = rest == 0u; calm = 1u - busy;\n}} }}");
    // A cosine and a sine are not exactly of length 1, and hundreds of them add up. That scales a
    // column and its rotations alike, so the length of the second tells how much.
    put!(
        s,
        "float4 t = ZERO4; {}float turned = SQRT(t.x + t.y + t.z + t.w);",
        (vp..v)
            .map(|c| format!("t += a{c} * a{c}; "))
            .collect::<String>()
    );
    put!(
        s,
        "{}float reach = SQRT(t.x + t.y + t.z + t.w); float back = SELECT(0.0f, 1.0f / turned, turned > 0.0f); float length = reach * back;",
        dot("a", "a")
    );
    put!(
        s,
        "if (which < {many}u) {{ best[lane] = AS_BITS(length); }}\nWAIT;"
    );
    put!(
        s,
        "if (mine) {{ idx rank = 0u; for (idx i = 0u; i < k; i++) {{ float e = AS_FLOAT(best[which * 32u + i]); if (e > length || (e == length && i < q)) {{ rank++; }} }}"
    );
    put!(
        s,
        "float over = SELECT(0.0f, 1.0f / reach, reach > 0.0f); idx out = me * each; idx to_v = out + m * k + k;"
    );
    put!(
        s,
        "o[out + m * k + rank] = SELECT(AS_FLOAT(0x7fc00000u + rank), length * top, done && usable);"
    );
    // The unit columns are those of u, or of v where the transpose was the taller one.
    for (j, from) in (0..4 * vp)
        .map(|j| (j, 0))
        .chain((0..4 * vk).map(|j| (j, vp)))
    {
        let (limit, value) = if from == 0 {
            ("rows", "over * ")
        } else {
            ("k", "back * ")
        };
        let to_u = if from == 0 { "!wide" } else { "wide" };
        put!(
            s,
            "if ({j}u < {limit}) {{ o[SELECT(to_v + rank * n + {j}u, out + {j}u * k + rank, {to_u})] = {value}a{}.{}; }}",
            from + j / 4,
            AXES[j % 4]
        );
    }
    put!(s, "}}");
    s
}

/// `u`, `s` and `v^T` of each matrix, one after the other in a flat row.
pub(super) fn svd(x: &Tensor) -> Option<Tensor> {
    let (count, m, n) = x.matrices("svd");
    let k = m.min(n);
    let sizes = 2..=32;
    let fits = (8..=65535).contains(&count) && sizes.contains(&m) && sizes.contains(&n);
    if !fits || x.dtype() != DType::F32 || count * (k * (m + 1 + n)) > 1 << 28 {
        return None;
    }
    let (vp, vk) = (m.max(n).div_ceil(4), k.div_ceil(4));
    // As many as there is memory for: 32 KiB, which is what AMD gives, are 512 bytes short for 4 matrices of 32 x 32.
    let bytes = |many: usize| 32 * many * (16 * (vp + vk) + 4);
    let most = if vp + vk <= 8 { 8 } else { 4 };
    let many = if bytes(most) <= x.device().0.group_memory() as usize { most } else { most / 2 };
    let shared = [
        ("up", true, 32 * many * (vp + vk)),
        ("best", false, 32 * many),
    ];
    let words = k * (m + 1 + n);
    let each = words.max(GROUP / many);
    let params = [m, n, count, each].map(|v| v as u32);
    let name = format!("small_svd_{vp}_{vk}_{many}");
    let x = x.detach();
    let body = || jacobi(vp, vk, many);
    let y = start(
        name,
        &shared,
        (&body, [false; 2]),
        &[&x],
        &params,
        count.div_ceil(many),
        &[count, each],
    )?;
    let values = y.narrow(1, m * k, k).to_vec();
    // Rotations go on until the vectors are orthogonal, also those of values that are only rounding
    // errors. Not where the squares of a column are too small to have digits, or it is empty.
    let sound = |s: &[f32]| s[0].is_finite() && s[k - 1] > s[0] * 1e-10;
    let bad: Vec<u32> = (values.chunks_exact(k).zip(0..))
        .filter_map(|(s, i)| (!sound(s)).then_some(i))
        .collect();
    let y = trimmed(y, words);
    if bad.is_empty() {
        return Some(y);
    }
    // The host does those, and only those.
    let rest = factor_svd::<f32>(&x.reshape(&[count, m, n]).index_select(0, &bad));
    Some(y.index_put(0, &bad, &rest.to_device(x.device()), None))
}
