//! Cholesky, systems, determinants, inverses and LU of many small matrices on GPUs. An item of a
//! group holds a row in its registers, and a group several matrices: only the row of the pivot goes
//! through the memory that the group shares. Rows do not move. `pos` is where LAPACK's swaps would
//! have the row of an item, which is all that they are needed for.
//!
//! The kernels are written once, in C with a few macros, for each number of vectors in a row.
//!
//! Every function gives `None` where the kernels do not apply, and also if a matrix has a pivot that
//! is 0 or not finite: the host then names it, or spreads the NaN as it does.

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
    /// The determinant as a mantissa and an exponent, the least and the largest pivot.
    Det,
    Solve,
    Inverse,
    /// `l` and `u` in one matrix, and the row of the matrix that each of its rows is.
    Lu,
    /// `l`, from the lower triangle, with a 0 on the diagonal for a pivot that is not positive.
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
/// right of them. `each` words of `o` are for each matrix: the result and, but for Cholesky, 1 if
/// every pivot is finite and not 0.
fn body(mode: Mode, items: usize, vn: usize, vr: usize) -> String {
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
    for j in 0..4 * vn {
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
                "float d = u0.{x}; bool fine = d > 0.0f && AS_BITS(d) < 0x7f800000u;"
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
        for j in 0..4 * vn {
            put!(
                s,
                "if ({j}u < n) {{ o[from_a + {j}u] = SELECT(0.0f, a{}.{}, {j}u <= q); }}",
                j / 4,
                AXES[j % 4]
            );
        }
        put!(s, "}}");
        return s;
    }
    put!(s, "idx pos = q; bool good = true;");
    if mode == Mode::Det {
        put!(
            s,
            "bool odd = false; float mantissa = 1.0f; float least = 3.4e38f; float most = 0.0f; float exponent = 0.0f;"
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
            "float d = u0.{x}; bool fine = top > 1u && top <= 0x7f800000u; good = good && fine; float over = SELECT(0.0f, 1.0f / d, fine);"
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
                "odd = odd != ((to != k) != (d < 0.0f)); float size = ABS(d); least = SELECT(least, size, size < least); most = SELECT(most, size, size > most);"
            );
            // Tiny numbers first grow by 2^64, since a GPU may take them for 0.
            put!(
                s,
                "bool tiny = size < 1e-30f; idx bits = AS_BITS(SELECT(size, size * 1.8446744e19f, tiny));"
            );
            put!(
                s,
                "exponent += TO_FLOAT(bits >> 23u) - SELECT(127.0f, 191.0f, tiny); mantissa *= AS_FLOAT((bits & 0x7fffffu) | 0x3f800000u);"
            );
            put!(
                s,
                "if (mantissa >= 2.0f) {{ mantissa *= 0.5f; exponent += 1.0f; }}"
            );
        }
        put!(s, "}}");
    }
    put!(s, "{}\n}}", turn(false));
    put!(s, "idx out = me * each;");
    let len = match mode {
        Mode::Det => {
            put!(
                s,
                "if (mine && q == 0u) {{ o[out] = SELECT(mantissa, -mantissa, odd); o[out + 1u] = exponent; o[out + 2u] = least; o[out + 3u] = most; }}"
            );
            "4u"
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
                    "if (mine && {j}u < rhs) {{ o[out + pos * rhs + {j}u] = a{}.{}; }}",
                    vn + j / 4,
                    AXES[j % 4]
                );
            }
            "n * rhs"
        }
        Mode::Inverse => {
            put!(
                s,
                "if (mine) {{ best[which * {items}u + pos] = q; }}\nWAIT;\nif (mine) {{"
            );
            for j in 0..4 * vn {
                put!(
                    s,
                    "if ({j}u < n) {{ o[out + pos * n + best[which * {items}u + {j}u]] = a{}.{}; }}",
                    j / 4,
                    AXES[j % 4]
                );
            }
            put!(s, "}}");
            "n * n"
        }
        _ => {
            put!(s, "if (mine) {{");
            for j in 0..4 * vn {
                put!(
                    s,
                    "if ({j}u < n) {{ o[out + pos * n + {j}u] = a{}.{}; }}",
                    j / 4,
                    AXES[j % 4]
                );
            }
            put!(s, "o[out + n * n + pos] = TO_FLOAT(q); }}");
            "n * n + n"
        }
    };
    put!(
        s,
        "if (mine && q == 0u) {{ o[out + {len}] = SELECT(0.0f, 1.0f, good); }}"
    );
    s
}

/// What the C needs besides the beginning of `kernels.c`.
const C: &str = "
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE)
#define ZERO4 ((float4)(0.0f))
#define TO_FLOAT(x) convert_float(x)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#define ZERO4 make_float4(0.0f, 0.0f, 0.0f, 0.0f)
#define TO_FLOAT(x) ((float)(x))
#ifndef __HIP__
FN float4 operator*(float a, float4 b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
FN float4 operator*(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
FN float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
FN void operator+=(float4& a, float4 b) { a = a + b; }
FN void operator-=(float4& a, float4 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w; }
#endif
#endif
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
        "{memory}@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
let team = id.x;
{body}}}
"
    )
}

/// `[matrices, each]` with the results of a kernel, which has `words` for each matrix and a 1 if its
/// pivots are good.
fn run(x: &Tensor, b: Option<&Tensor>, mode: Mode, words: usize) -> Option<Tensor> {
    let (count, m, n) = x.matrices("small");
    let rhs = b.map_or(0, |b| b.len() / (count * n).max(1));
    // C kernels get a group for every 256 words, and there have to be enough of them.
    let each = if mode == Mode::Cholesky {
        words
    } else {
        (words + 1).max(items(n))
    };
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
    let name = format!("small_{}_{}_{vn}_{vr}", mode as usize, items(n));
    let groups = count.div_ceil(GROUP / items(n));
    let body = || body(mode, items(n), vn, vr);
    start(
        name,
        &shared(vn + vr),
        &body,
        &inputs,
        &params,
        groups,
        &shape,
    )
}

/// Runs the kernel of that name, whose body is only written the first time.
fn start(
    name: String,
    shared: &Shared,
    body: &dyn Fn() -> String,
    inputs: &[&Tensor],
    params: &[u32],
    groups: usize,
    shape: &[usize],
) -> Option<Tensor> {
    match inputs[0].device().id().split(':').next()? {
        "gpu" => {
            let source = || wgsl(shared, &body());
            let shader = custom::Shader {
                name: &name,
                output: "f32",
                inputs: &["f32", "f32"][..inputs.len()],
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

/// The first `words` of every row of a result, if all the pivots were good.
fn checked(y: Tensor, words: usize) -> Option<Tensor> {
    let good = y.narrow(1, words, 1).to_vec();
    good.iter()
        .all(|&g| g == 1.0)
        .then(|| y.narrow(1, 0, words))
}

/// `l` of symmetric positive definite matrices, of which only the lower triangle is read.
pub(super) fn cholesky(x: &Tensor) -> Option<Tensor> {
    let (_, m, n) = x.matrices("cholesky");
    let l = run(x, None, Mode::Cholesky, m * n)?.reshape(x.shape());
    let good = |d: &f32| *d > 0.0 && d.is_finite();
    l.diagonal().to_vec().iter().all(good).then_some(l)
}

/// The determinants, and whether every matrix has an inverse to speak of.
pub(super) fn det(x: &Tensor) -> Option<(Vec<f32>, bool)> {
    let y = run(x, None, Mode::Det, 4)?;
    let (each, y) = (y.shape()[1], y.to_vec());
    let n = x.shape()[x.rank() - 1];
    let (mut out, mut regular) = (Vec::with_capacity(y.len() / each), true);
    for v in y.chunks_exact(each) {
        let [mantissa, exponent, least, most, good] = v[..5] else {
            unreachable!()
        };
        if good != 1.0 {
            return None;
        }
        regular &= least > most * f32::EPSILON * n as f32;
        out.push(libm::scalbn(mantissa as f64, exponent as i32) as f32);
    }
    Some((out, regular))
}

/// `x` with `a x = b`.
pub(super) fn solve(a: &Tensor, b: &Tensor) -> Option<Tensor> {
    let (count, _, n) = a.matrices("solve");
    let rhs = b.shape()[b.rank() - 1];
    let one = |b: &Tensor, cols: usize| {
        let y = run(a, Some(b), Mode::Solve, n * cols)?;
        Some(checked(y, n * cols)?.reshape(&[count, n, cols]))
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
    Some(checked(run(x, None, Mode::Inverse, m * n)?, m * n)?.reshape(x.shape()))
}

/// `l` and `u` in one matrix, and the rows of `p a`.
pub(super) fn lu(x: &Tensor) -> Option<(Tensor, Vec<usize>)> {
    let (_, m, n) = x.matrices("lu");
    let y = run(x, None, Mode::Lu, n * n + n)?;
    let last = y.narrow(1, m * n, n + 1).to_vec();
    let mut rows = Vec::with_capacity(last.len());
    for v in last.chunks_exact(n + 1) {
        if v[n] != 1.0 {
            return None;
        }
        rows.extend(v[..n].iter().map(|&v| v as usize));
    }
    Some((y.narrow(1, 0, m * n).reshape(x.shape()), rows))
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
    // Squares of the largest value have to fit.
    put!(
        s,
        "if (which < {many}u) {{ best[lane] = AS_BITS(top); }}\nWAIT;"
    );
    put!(
        s,
        "for (idx i = 0u; i < k; i++) {{ if (which < {many}u) {{ float e = AS_FLOAT(best[which * 32u + i]); top = SELECT(top, e, !(e <= top)); }} }}"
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

/// `u`, `s` and `v^T` of each matrix, one after the other in a flat row. `None` as well for matrices
/// close to one without full rank, whose vectors would not be orthogonal.
pub(super) fn svd(x: &Tensor) -> Option<Tensor> {
    let (count, m, n) = x.matrices("svd");
    let k = m.min(n);
    let sizes = 2..=32;
    let fits = (8..=65535).contains(&count) && sizes.contains(&m) && sizes.contains(&n);
    if !fits || x.dtype() != DType::F32 || count * (k * (m + 1 + n)) > 1 << 28 {
        return None;
    }
    let (vp, vk) = (m.max(n).div_ceil(4), k.div_ceil(4));
    // At most 32 KiB for the group.
    let many = if vp + vk <= 8 { 8 } else { 4 };
    let shared = [
        ("up", true, 32 * many * (vp + vk)),
        ("best", false, 32 * many),
    ];
    let words = k * (m + 1 + n);
    let each = words.max(GROUP / many);
    let params = [m, n, count, each].map(|v| v as u32);
    let name = format!("small_svd_{vp}_{vk}");
    let x = x.detach();
    let body = || jacobi(vp, vk, many);
    let y = start(
        name,
        &shared,
        &body,
        &[&x],
        &params,
        count.div_ceil(many),
        &[count, each],
    )?;
    let values = y.narrow(1, m * k, k).to_vec();
    let least = f32::EPSILON * m.max(n) as f32 * 4.0;
    let sound = |s: &[f32]| s[0].is_finite() && s[k - 1] > s[0] * least;
    values
        .chunks_exact(k)
        .all(sound)
        .then(|| y.narrow(1, 0, words))
}
