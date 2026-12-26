//! Activations of several tensors, and gradients that need more than one tensor besides that of the result,
//! in one pass each: kernels that go through [`Backend::custom`](super::Backend::custom), and on the CPU also
//! for `F64`. Those of one tensor are in `curve.rs`.
//!
//! Every kernel takes as its last two parameters the [`Ty`] of its tensors and how many elements the result
//! has. `F16` and `BF16` are widened, computed in `F32` and rounded once: the bits of converting, the kernel in
//! `F32` and converting back, in one pass instead of three or more.

use super::{Kernel, Shader, Wgsl, cpu};
use crate::DType;
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};

/// PTX of `native/activations.c`, for `compute_50`, so that CUDA needs no NVRTC.
pub(crate) const PTX: &str = include_str!("../../assets/cuda/activations.ptx");
/// The kernels in C, without the functions that they share with others.
const FILE: &str = include_str!("native/activations.c");

/// The C source of all kernels, that the PTX is compiled from: with the conversions of `halves.rs` and the
/// formulas of the pairs that `curve_pair` has, so that both give the same bits.
#[cfg(feature = "native")]
pub(crate) fn source() -> &'static str {
    use super::curve::{C_FN, Pair};
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let pairs: String = [Pair::Prelu, Pair::LogAddExp, Pair::Gate].map(Pair::c).concat();
        format!("{C_FN}{}{pairs}{FILE}", super::halves::native::CONVERT)
    })
}
#[cfg(not(feature = "native"))]
pub(crate) fn source() -> &'static str {
    FILE
}

/// The kernels of this family, with their inputs and parameters. These are followed by those of [`tail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Which {
    /// Of `g`, `x` and `y`, which broadcast to `g`: `g` times a [`Slope`] at `x`. Parameters: [`three`].
    Three,
    /// Of `x` and `y`, which broadcast to the result: PReLU, or `ln(e^x + e^y)`, by the number of a
    /// [`Slope`]. Parameters: [`three`]. For the types that `Backend::pair` does not take.
    Two,
    /// Of `x` and two numbers: `x` between them. No parameters.
    Clamp,
    /// Of `g`, `x` and the two numbers.
    ClampSlope,
    /// Of `x`: the first half of an axis by the sigmoid of the second. Parameters: half of the axis, its size,
    /// elements after it. For the types that `Backend::pair` does not take.
    Glu,
    /// Of `g` and `x`: the gradient of a gated linear unit. Parameters: as [`Which::Glu`].
    GluSlope,
    /// A softmax along an axis. Parameters: lines, size of the axis, elements after it, [`QUIET`] and
    /// [`NEGATE`].
    Lines,
    /// The same over rows, for those that a group takes. Not on the CPU. Parameters: rows, size, flags.
    Rows,
    /// Of a softmax and the gradient of the result: that of its input. Parameters: as [`Which::Lines`], with
    /// [`LOG`] and [`NEGATE`] as flags.
    LinesSlope,
    /// The same over rows, for those that a group takes. Not on the CPU. Parameters: rows, size, flags.
    RowsSlope,
}
const ALL: [Which; 10] = [
    Which::Three,
    Which::Two,
    Which::Clamp,
    Which::ClampSlope,
    Which::Glu,
    Which::GluSlope,
    Which::Lines,
    Which::Rows,
    Which::LinesSlope,
    Which::RowsSlope,
];

/// Flags of [`Which::Lines`] and [`Which::Rows`]: a 0 more among the values, `e^x / (1 + sum e^x)`.
pub(crate) const QUIET: u32 = 1;
/// Of the gradients: that of the logarithm of a softmax.
pub(crate) const LOG: u32 = 1;
/// Of both: the values are negated, as in `softmin`.
pub(crate) const NEGATE: u32 = 2;

/// The types of the elements, in the next to last parameter.
pub(crate) fn ty(dtype: DType) -> Option<u32> {
    match dtype {
        DType::F32 | DType::F64 => Some(0),
        DType::F16 => Some(1),
        DType::BF16 => Some(2),
        _ => None,
    }
}

/// The last two parameters of a kernel of `len` elements of `dtype`.
pub(crate) fn tail(dtype: DType, len: usize) -> Option<[u32; 2]> {
    Some([ty(dtype)?, u32::try_from(len).ok()?])
}

impl Which {
    fn name(self) -> &'static str {
        match self {
            Which::Three => "act_three",
            Which::Two => "act_two",
            Which::Clamp => "act_clamp",
            Which::ClampSlope => "act_clamp_slope",
            Which::Glu => "act_glu",
            Which::GluSlope => "act_glu_slope",
            Which::Lines => "act_lines",
            Which::Rows => "act_rows",
            Which::LinesSlope => "act_lines_slope",
            Which::RowsSlope => "act_rows_slope",
        }
    }
    /// How many parameters come before those of the type.
    fn params(self) -> usize {
        match self {
            Which::Three | Which::Two => SIZES + 3 * AXES,
            Which::Clamp | Which::ClampSlope => 0,
            Which::Glu | Which::GluSlope | Which::Rows | Which::RowsSlope => 3,
            Which::Lines | Which::LinesSlope => 4,
        }
    }
    /// How many tensors it takes.
    fn inputs(self) -> usize {
        match self {
            Which::Glu | Which::Lines | Which::Rows => 1,
            Which::Two | Which::GluSlope | Which::LinesSlope | Which::RowsSlope => 2,
            Which::Three | Which::Clamp => 3,
            Which::ClampSlope => 4,
        }
    }
    /// The WGSL of `val`, element `i` of the result, of those that write an element each.
    fn value(self) -> Option<&'static str> {
        Some(match self {
            Which::Three => {
                "
    let x = in_b(place(i, 15u)); let y = in_c(place(i, 23u));
    var s = select(y, 1.0, x > 0.0);
    if (param(0u) != 0u) { s = sigmoid(x - y); }
    return in_a(i) * s;"
            }
            Which::Two => {
                "
    let x = in_a(place(i, 15u)); let y = in_b(place(i, 23u));
    if (param(0u) != 0u) { return p_LogAddExp(x, y); }
    return p_Prelu(x, y);"
            }
            Which::Clamp => {
                "
    let x = in_a(i); let lo = in_b(0u); let hi = in_c(0u);
    let y = select(lo, x, x > lo || none(x));
    return select(hi, y, y < hi || none(y));"
            }
            Which::ClampSlope => {
                "
    let x = in_b(i);
    return in_a(i) * select(0.0, 1.0, in_c(0u) < x && x < in_d(0u));"
            }
            Which::Glu => {
                "
    let half = param(0u); let n = param(1u); let inner = param(2u);
    let r = i % inner; let line = i / inner; let k = line % half; let first = line / half;
    let at = (first * n + k) * inner + r;
    return p_Gate(in_a(at), in_a(at + half * inner));"
            }
            Which::GluSlope => {
                "
    let half = param(0u); let n = param(1u); let inner = param(2u);
    let r = i % inner; let line = i / inner; let j = line % n; let first = line / n;
    if (j >= 2u * half) { return 0.0; }
    let k = j % half;
    let slope = in_a((first * half + k) * inner + r); let y = in_b((first * n + half + k) * inner + r);
    if (j < half) { return slope * sigmoid(y); }
    let e = ex(-abs(y)); let s = 1.0 / (1.0 + e);
    return slope * (in_b((first * n + k) * inner + r) * (e * s * s));"
            }
            _ => return None,
        })
    }
}

/// `e^x` for `x <= 0`, as in `paired.rs`, and NaN stays. Elements of the inputs and of the result, of any
/// [`ty`]: `in_a(k)`, `narrow(v, t)`.
const EXP: &str = "
fn none(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn ex(x: f32) -> f32 {
    if (none(x)) { return x; }
    let k = round(max(-88.0, x) * 1.44269504);
    return exp2(k) * exp(fma(k, 0.00021219444, fma(k, -0.693359375, x)));
}
fn sigmoid(x: f32) -> f32 {
    let e = ex(-abs(x));
    return select(e, 1.0, x > 0.0) / (1.0 + e);
}
fn wide(w: u32, k: u32, t: u32) -> f32 {
    let h = (w >> ((k & 1u) * 16u)) & 0xffffu;
    if (t == 1u) { return unpack2x16float(h).x; }
    return bitcast<f32>(h << 16u);
}
fn narrow(v: f32, t: u32) -> u32 {
    if (t == 1u) { return f16_bits(bitcast<u32>(v)); }
    return bf16_bits(bitcast<u32>(v));
}
";
/// The smallest finite number: an infinity written in WGSL is rejected by browsers.
const LEAST: &str = "-3.4028235e38";
const PLACE: &str = "
fn place(index: u32, strides: u32) -> u32 {
    var r = index; var at = 0u;
    for (var d = param(1u); d > 0u; d--) {
        let size = param(6u + d);
        at += (r % size) * param(strides + d - 1u);
        r /= size;
    }
    return at;
}
";
/// Loaders of the inputs `a`, `b`... of a kernel, whose type is the parameter `t`.
fn loaders(inputs: usize, t: &str) -> String {
    ["a", "b", "c", "d"][..inputs]
        .iter()
        .map(|x| {
            // The word is read before the type is looked at, as in `native/activations.c`.
            format!(
                "fn in_{x}(k: u32) -> f32 {{ let t = {t}; let w = {x}[select(k >> 1u, k, t == 0u)]; \
                 if (t == 0u) {{ return bitcast<f32>(w); }} return wide(w, k, t); }}\n"
            )
        })
        .collect()
}

/// The WGSL of a kernel that writes a word each, two elements of 16 bits or one of 32.
#[cfg(feature = "gpu")]
fn wgsl(which: Which) -> Option<Wgsl> {
    use super::curve::Pair;
    let value = which.value()?;
    let n = which.params();
    let t = format!("param({n}u)");
    let mut functions = format!(
        "{}{EXP}{}fn val(i: u32) -> f32 {{{value}\n}}\n",
        super::gpu::HALF_FN,
        loaders(which.inputs(), &t)
    );
    if matches!(which, Which::Three | Which::Two) {
        functions += PLACE;
    }
    if matches!(which, Which::Two | Which::Glu) {
        functions += &super::gpu::curve_helpers().concat();
        functions += &[Pair::Prelu, Pair::LogAddExp, Pair::Gate].map(Pair::wgsl).concat();
    }
    let body = format!(
        "
        let t = {t};
        if (t == 0u) {{ o[i] = bitcast<u32>(val(i)); return; }}
        var w = narrow(val(2u * i), t);
        if (2u * i + 1u < param({}u)) {{ w = w | (narrow(val(2u * i + 1u), t) << 16u); }}
        o[i] = w;",
        n + 1
    );
    Some(Wgsl { output: "u32".into(), inputs: vec!["u32".into(); which.inputs()], body, functions })
}
#[cfg(not(feature = "gpu"))]
fn wgsl(_: Which) -> Option<Wgsl> {
    None
}

fn all() -> &'static [Kernel; ALL.len()] {
    static KERNELS: OnceLock<[Kernel; ALL.len()]> = OnceLock::new();
    KERNELS.get_or_init(|| {
        ALL.map(|which| Kernel {
            name: which.name().into(),
            cpu: (!matches!(which, Which::Rows | Which::RowsSlope))
                .then(|| Arc::new(move |i: &[&[u32]], p: &[u32], o: &mut [u32]| cpu::activations::run(which, i, p, o)) as _),
            wgsl: wgsl(which),
            c: Some(source().into()),
            ptx: Some(PTX.into()),
        })
    })
}

pub(crate) fn kernel(which: Which) -> &'static Kernel {
    &all()[which as usize]
}

/// The kernel of this family with this name.
pub(crate) fn named(name: &str) -> Option<&'static Kernel> {
    all().iter().find(|k| k.name == name)
}

/// Whether `k` is one of these, whose CPU forms write all of their result.
pub(crate) fn has(k: &Kernel) -> bool {
    k.name.starts_with("act_") && all().iter().any(|own| std::ptr::eq(own, k))
}

/// Groups of a kernel that has an item for each line or a group for each row, not an item for each result.
#[cfg(feature = "native")]
pub(crate) fn groups(k: &Kernel, values: &[u32]) -> Option<usize> {
    let own = k.name.starts_with("act_") && named(&k.name).is_some_and(|own| own.c == k.c);
    let lines = *values.first().filter(|_| own)? as usize;
    match &k.name[..] {
        "act_lines" | "act_lines_slope" => Some(lines.div_ceil(super::sequences::ROWS)),
        "act_rows" | "act_rows_slope" => Some(lines),
        _ => None,
    }
}

/// The functions of [`Which::Three`] and [`Which::Two`], by their number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slope {
    /// Of `x` where it is positive and else `y x`: 1 or `y`.
    Prelu = 0,
    /// Of `ln(e^x + e^y)`: `e^x / (e^x + e^y)`.
    LogAddExp = 1,
}
/// Where the sizes and both strides start in the parameters of [`Which::Three`], and how many there are.
pub(crate) const SIZES: usize = 7;
pub(crate) const AXES: usize = 8;

/// The parameters of [`Which::Three`] for a result of `shape` and the strides of `x` and `y`. `None` for more
/// axes than kernels take.
pub(crate) fn three(f: Slope, shape: &[usize], strides: [&[usize]; 2]) -> Option<[u32; SIZES + 3 * AXES]> {
    let (sizes, strides) = super::collapse(shape, strides);
    if sizes.len() > AXES {
        return None;
    }
    let mut p = [0; SIZES + 3 * AXES];
    (p[0], p[1]) = (f as u32, sizes.len() as u32);
    for (k, of) in std::iter::once(&sizes).chain(&strides).enumerate() {
        for (d, &v) in of.iter().enumerate() {
            p[SIZES + k * AXES + d] = u32::try_from(v).ok()?;
        }
    }
    Some(p)
}

/// Whether a launch stays inside its buffers, for a server that runs kernels by name.
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let which = *ALL.iter().find(|w| w.name() == name)?;
    if params.len() != which.params() + 2 || inputs.len() != which.inputs() {
        return Some(false);
    }
    let (params, &[t, len]) = params.split_at(which.params()) else { return None };
    // Words of so many elements, and whether `out` holds the result.
    let words = |n: usize| if t == 0 { Some(n) } else { n.checked_add(1).map(|n| n / 2) };
    let len = len as usize;
    if t > 2 || words(len)? != out || len == 0 {
        return Some(false);
    }
    let p: Vec<usize> = params.iter().map(|&v| v as usize).collect();
    let mul = |v: &[usize]| v.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
    // Inputs of at least so many elements.
    let have = |least: &[usize]| -> Option<bool> {
        let mut all = true;
        for (&n, &least) in inputs.iter().zip(least) {
            all &= n >= words(least)?;
        }
        Some(all)
    };
    // Lines of `n` in `[outer, n, inner]`.
    let lines = |lines: usize, n: usize, inner: usize, flags: usize| {
        Some(flags <= 3 && inner > 0 && lines.is_multiple_of(inner) && mul(&[lines, n])? == len)
    };
    Some(match (which, &p[..]) {
        (Which::Three | Which::Two, p) => {
            let rank = p[1];
            if p[0] > 1 || rank > AXES {
                return None;
            }
            let part = |k: usize| &p[SIZES + k * AXES..][..rank];
            let sizes = part(0);
            let reach = |strides: &[usize]| {
                let ends = sizes.iter().zip(strides).map(|(n, s)| (n - 1).checked_mul(*s));
                ends.into_iter().try_fold(1usize, |sum, v| sum.checked_add(v?))
            };
            if mul(sizes)? != len {
                return None;
            }
            let (x, y) = (reach(part(1))?, reach(part(2))?);
            u32::try_from(x.max(y)).ok()?;
            if which == Which::Three { have(&[len, x, y])? } else { have(&[x, y])? }
        }
        (Which::Clamp, []) => have(&[len, 1, 1])?,
        (Which::ClampSlope, []) => have(&[len, len, 1, 1])?,
        (Which::Glu | Which::GluSlope, &[half, n, inner]) => {
            let (whole, part) = (mul(&[n, inner])?, mul(&[half, inner])?);
            let ok = half > 0 && 2 * half <= n && part > 0;
            if which == Which::Glu {
                ok && len.is_multiple_of(part) && have(&[len / part * whole])?
            } else {
                ok && len.is_multiple_of(whole) && have(&[len / n * half, len])?
            }
        }
        (Which::Lines, &[count, n, inner, flags]) => lines(count, n, inner, flags)? && have(&[len])?,
        (Which::Rows, &[count, n, flags]) => lines(count, n, 1, flags)? && have(&[len])?,
        (Which::LinesSlope, &[count, n, inner, flags]) => lines(count, n, inner, flags)? && have(&[len, len])?,
        (Which::RowsSlope, &[count, n, flags]) => lines(count, n, 1, flags)? && have(&[len, len])?,
        _ => return None,
    })
}

// ---- whole shaders, whose items write more than one element ----

/// What the shaders below share: the parameters past the first are those of the kernel, and the type of
/// the elements is the one at `ty`.
fn header(ty: usize, inputs: usize) -> String {
    #[cfg(feature = "gpu")]
    let half = super::gpu::HALF_FN;
    #[cfg(not(feature = "gpu"))]
    let half = "";
    format!("{half}{EXP}{}", loaders(inputs, &format!("p[{}]", ty + 1)))
}

/// [`Which::Lines`] in WGSL. Parameters: items along x, and those of the kernel. In `F16` and `BF16` only for
/// lines that are rows of an even length, whose words no other item writes.
pub(crate) const LINES: Shader = Shader {
    name: "act_lines",
    output: "u32",
    inputs: &["u32"],
    source: &|| {
        format!(
            "{}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p[0]; let n = p[2]; let inner = p[3]; let flags = p[4]; let t = p[5];
    if (i >= p[1]) {{ return; }}
    let at = i / inner * n * inner + i % inner;
    let end = at + n * inner;
    let sign = select(1.0, -1.0, (flags & 2u) != 0u);
    let quiet = (flags & 1u) != 0u;
    var m = select({LEAST}, 0.0, quiet); var s = 0.0; var ties = select(0.0, 1.0, quiet);
    for (var k = at; k < end; k += inner) {{
        let v = sign * in_a(k);
        if (v > m) {{ s = (s + ties) * ex(m - v); ties = 1.0; m = v; }}
        else if (v == m) {{ ties += 1.0; }}
        else {{ s += ex(v - m); }}
    }}
    let scale = 1.0 / (s + ties);
    if (t == 0u) {{
        for (var k = at; k < end; k += inner) {{ o[k] = bitcast<u32>(ex(sign * in_a(k) - m) * scale); }}
        return;
    }}
    for (var k = at; k < end; k += 2u) {{
        o[k / 2u] = narrow(ex(sign * in_a(k) - m) * scale, t) | (narrow(ex(sign * in_a(k + 1u) - m) * scale, t) << 16u);
    }}
}}",
            header(4, 1)
        )
    },
};

/// Reductions over a group of 64.
const PART: &str = "
var<workgroup> part: array<f32, 64>;
fn largest(t: u32, v: f32) -> f32 {
    part[t] = v;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h && part[t + h] > part[t]) { part[t] = part[t + h]; }
        workgroupBarrier();
    }
    let m = part[0];
    workgroupBarrier();
    return m;
}
fn total(t: u32, v: f32) -> f32 {
    part[t] = v;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t] += part[t + h]; }
        workgroupBarrier();
    }
    let s = part[0];
    workgroupBarrier();
    return s;
}
";

/// [`Which::Rows`] in WGSL. Parameters: groups along x, and those of the kernel. In `F16` and `BF16` only for
/// rows of an even length.
pub(crate) const ROWS: Shader = Shader {
    name: "act_rows",
    output: "u32",
    inputs: &["u32"],
    source: &|| {
        format!(
            "{}{PART}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0]; let n = p[2]; let flags = p[3]; let ty = p[4];
    let sign = select(1.0, -1.0, (flags & 2u) != 0u);
    let quiet = (flags & 1u) != 0u;
    // A group past the last row computes it again and writes nothing.
    let at = min(row, p[1] - 1u) * n;
    var v = select({LEAST}, 0.0, quiet);
    for (var j = t; j < n; j += 64u) {{ let x = sign * in_a(at + j); if (x > v) {{ v = x; }} }}
    let m = largest(t, v);
    v = 0.0;
    for (var j = t; j < n; j += 64u) {{ v += ex(sign * in_a(at + j) - m); }}
    let scale = 1.0 / (total(t, v) + select(0.0, ex(-m), quiet));
    if (row >= p[1]) {{ return; }}
    if (ty == 0u) {{
        for (var j = t; j < n; j += 64u) {{ o[at + j] = bitcast<u32>(ex(sign * in_a(at + j) - m) * scale); }}
        return;
    }}
    for (var j = 2u * t; j < n; j += 128u) {{
        let k = at + j;
        o[k / 2u] = narrow(ex(sign * in_a(k) - m) * scale, ty) | (narrow(ex(sign * in_a(k + 1u) - m) * scale, ty) << 16u);
    }}
}}",
            header(3, 1)
        )
    },
};

/// The gradient of a softmax `y` or of its logarithm, from that of the result `g` and a sum `s`, in WGSL.
const SLOPE: &str = "
fn slope(y: f32, g: f32, s: f32, flags: u32) -> f32 {
    var v = g * y - y * s;
    if ((flags & 1u) != 0u) { v = g - ex(y) * s; }
    return select(v, -v, (flags & 2u) != 0u);
}
";

/// [`Which::LinesSlope`] in WGSL. Parameters: items along x, and those of the kernel. In `F16` and `BF16` as
/// [`LINES`].
pub(crate) const LINES_SLOPE: Shader = Shader {
    name: "act_lines_slope",
    output: "u32",
    inputs: &["u32", "u32"],
    source: &|| {
        format!(
            "{}{SLOPE}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p[0]; let n = p[2]; let inner = p[3]; let flags = p[4]; let t = p[5];
    if (i >= p[1]) {{ return; }}
    let at = i / inner * n * inner + i % inner;
    let end = at + n * inner;
    var s = 0.0;
    if ((flags & 1u) != 0u) {{
        for (var k = at; k < end; k += inner) {{ s += in_b(k); }}
    }} else {{
        for (var k = at; k < end; k += inner) {{ s += in_b(k) * in_a(k); }}
    }}
    if (t == 0u) {{
        for (var k = at; k < end; k += inner) {{ o[k] = bitcast<u32>(slope(in_a(k), in_b(k), s, flags)); }}
        return;
    }}
    for (var k = at; k < end; k += 2u) {{
        let u = k + 1u;
        o[k / 2u] = narrow(slope(in_a(k), in_b(k), s, flags), t) | (narrow(slope(in_a(u), in_b(u), s, flags), t) << 16u);
    }}
}}",
            header(4, 2)
        )
    },
};

/// [`Which::RowsSlope`] in WGSL. Parameters: groups along x, and those of the kernel. In `F16` and `BF16` as
/// [`ROWS`].
pub(crate) const ROWS_SLOPE: Shader = Shader {
    name: "act_rows_slope",
    output: "u32",
    inputs: &["u32", "u32"],
    source: &|| {
        format!(
            "{}{PART}{SLOPE}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0]; let n = p[2]; let flags = p[3]; let ty = p[4];
    let at = min(row, p[1] - 1u) * n;
    var v = 0.0;
    if ((flags & 1u) != 0u) {{
        for (var j = t; j < n; j += 64u) {{ v += in_b(at + j); }}
    }} else {{
        for (var j = t; j < n; j += 64u) {{ v += in_b(at + j) * in_a(at + j); }}
    }}
    let s = total(t, v);
    if (row >= p[1]) {{ return; }}
    if (ty == 0u) {{
        for (var j = t; j < n; j += 64u) {{ o[at + j] = bitcast<u32>(slope(in_a(at + j), in_b(at + j), s, flags)); }}
        return;
    }}
    for (var j = 2u * t; j < n; j += 128u) {{
        let k = at + j; let u = k + 1u;
        o[k / 2u] = narrow(slope(in_a(k), in_b(k), s, flags), ty) | (narrow(slope(in_a(u), in_b(u), s, flags), ty) << 16u);
    }}
}}",
            header(3, 2)
        )
    },
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_launches_inside_their_buffers_fit() {
        let ok = |name: &str, inputs: &[usize], p: &[u32], out| fits(name, inputs, p, out) == Some(true);
        let with = |p: &[u32], t: u32, len: u32| [p, &[t, len]].concat();
        // [2, 3, 4] with a weight for each of the 3.
        let p = three(Slope::Prelu, &[2, 3, 4], [&[12, 4, 1], &[0, 1, 0]]).unwrap();
        let p32 = with(&p, 0, 24);
        assert!(ok("act_three", &[24, 24, 3], &p32, 24));
        assert!(ok("act_two", &[24, 3], &p32, 24) && !ok("act_two", &[24, 2], &p32, 24));
        for i in 0..3 {
            let mut inputs = [24, 24, 3];
            inputs[i] -= 1;
            assert!(!ok("act_three", &inputs, &p32, 24), "input {i}");
        }
        for (at, value) in [(0, 2), (1, 9), (1, 1), (SIZES, 0), (SIZES, 3), (SIZES + AXES, u32::MAX)] {
            let mut p = p32.clone();
            p[at] = value;
            assert!(!ok("act_three", &[24, 24, 3], &p, 24), "parameter {at} = {value}");
        }
        assert!(!ok("act_three", &[24, 24, 3], &p32[..30], 24) && !ok("act_three", &[24, 24, 3], &p32, 23));
        // In halves: 24 elements in 12 words, and the 3 weights in 2.
        let p16 = with(&p, 1, 24);
        assert!(ok("act_three", &[12, 12, 2], &p16, 12) && !ok("act_three", &[12, 12, 1], &p16, 12));
        assert!(!ok("act_three", &[12, 12, 2], &p16, 24) && !ok("act_three", &[12, 12, 2], &with(&p, 3, 24), 12));

        let c = |t, len| with(&[], t, len);
        assert!(ok("act_clamp", &[5, 1, 1], &c(0, 5), 5) && ok("act_clamp_slope", &[5, 5, 1, 1], &c(0, 5), 5));
        assert!(!ok("act_clamp", &[4, 1, 1], &c(0, 5), 5) && !ok("act_clamp", &[5, 1, 0], &c(0, 5), 5));
        assert!(!ok("act_clamp_slope", &[5, 4, 1, 1], &c(0, 5), 5) && !ok("act_clamp_slope", &[5, 5, 1], &c(0, 5), 5));
        assert!(ok("act_clamp", &[3, 1, 1], &c(2, 5), 3) && !ok("act_clamp", &[2, 1, 1], &c(2, 5), 3));
        assert!(!ok("act_clamp", &[5, 1, 1], &c(0, 6), 5) && !ok("act_clamp", &[5, 1, 1], &[], 5));

        // [2, 5, 3], whose last fifth gates nothing.
        let glu = |inputs: &[usize], p: &[u32], out| ok("act_glu_slope", inputs, &with(p, 0, out as u32), out);
        assert!(glu(&[12, 30], &[2, 5, 3], 30) && !glu(&[11, 30], &[2, 5, 3], 30) && !glu(&[12, 29], &[2, 5, 3], 30));
        assert!(!glu(&[99, 99], &[3, 5, 3], 30) && !glu(&[99, 99], &[0, 5, 3], 30) && !glu(&[99, 99], &[2, 5, 4], 30));
        let gate = |inputs: &[usize], p: &[u32], out| ok("act_glu", inputs, &with(p, 0, out as u32), out);
        assert!(gate(&[30], &[2, 5, 3], 12) && !gate(&[29], &[2, 5, 3], 12) && !gate(&[30], &[2, 5, 3], 13));
        assert!(!gate(&[99], &[3, 5, 3], 18) && !gate(&[99], &[0, 5, 3], 1));

        let lines = |name: &str, inputs: &[usize], p: &[u32]| ok(name, inputs, &with(p, 0, 30), 30);
        assert!(lines("act_lines", &[30], &[6, 5, 3, 0]) && lines("act_rows", &[30], &[6, 5, 3]));
        assert!(!lines("act_lines", &[29], &[6, 5, 3, 1]) && !lines("act_rows", &[29], &[6, 5, 1]));
        assert!(!lines("act_lines", &[30], &[6, 5, 4, 1]) && !lines("act_lines", &[30], &[6, 5, 0, 1]));
        assert!(!lines("act_lines", &[30], &[7, 5, 1, 1]) && !lines("act_rows", &[30], &[5, 5, 1]));
        assert!(!lines("act_lines", &[30], &[6, 5, 3, 4]) && !lines("act_rows", &[30], &[6, 5, 4]));
        assert!(lines("act_lines_slope", &[30, 30], &[6, 5, 3, 1]) && !lines("act_lines_slope", &[30, 29], &[6, 5, 3, 1]));
        assert!(lines("act_rows_slope", &[30, 30], &[6, 5, 2]) && !lines("act_rows_slope", &[29, 30], &[6, 5, 2]));
        assert!(!lines("act_lines_slope", &[30, 30], &[6, 5, 3, 4]) && !lines("act_other", &[30], &[6, 5]));
    }
}
