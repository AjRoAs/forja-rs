//! Activations of several tensors, and gradients that need more than one tensor besides that of the result,
//! in one pass each: kernels that go through [`Backend::custom`](super::Backend::custom), and on the CPU also
//! for `F64`. Those of one tensor are in `curve.rs`.

use super::{Kernel, Shader, Wgsl, cpu};
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};

/// PTX of `native/activations.c`, for `compute_50`, so that CUDA needs no NVRTC.
pub(crate) const PTX: &str = include_str!("../../assets/cuda/activations.ptx");
/// The C source of all kernels, that the PTX is compiled from.
pub(crate) const SOURCE: &str = include_str!("native/activations.c");

/// The kernels of this family, with their inputs and parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Which {
    /// Of `g`, `x` and `y`, which broadcast to `g`: `g` times a [`Slope`] at `x`. Parameters: [`three`].
    Three,
    /// Of `x` and two numbers: `x` between them. No parameters.
    Clamp,
    /// Of `g`, `x` and the two numbers.
    ClampSlope,
    /// Of `g` and `x`: the gradient of a gated linear unit. Parameters: half of the axis, its size, elements
    /// after it.
    GluSlope,
    /// `e^x / (1 + sum e^x)` along an axis. Parameters: lines, size of the axis, elements after it.
    Lines,
    /// The same over rows, for those that a group takes. Not on the CPU. Parameters: rows, size.
    Rows,
    /// Of a softmax and the gradient of the result: that of its input. Parameters: as [`Which::Lines`], and
    /// whether it is the logarithm.
    LinesSlope,
}
const ALL: [Which; 7] = [
    Which::Three,
    Which::Clamp,
    Which::ClampSlope,
    Which::GluSlope,
    Which::Lines,
    Which::Rows,
    Which::LinesSlope,
];

impl Which {
    fn name(self) -> &'static str {
        match self {
            Which::Three => "act_three",
            Which::Clamp => "act_clamp",
            Which::ClampSlope => "act_clamp_slope",
            Which::GluSlope => "act_glu_slope",
            Which::Lines => "act_lines",
            Which::Rows => "act_rows",
            Which::LinesSlope => "act_lines_slope",
        }
    }
    /// The WGSL of those that write an element each, and how many inputs they take.
    fn body(self) -> Option<(usize, &'static str)> {
        Some(match self {
            Which::Three => (
                3,
                "
        let x = b[place(i, 15u)]; let y = c[place(i, 23u)];
        var s = select(y, 1.0, x > 0.0);
        if (param(0u) != 0u) { s = sigmoid(x - y); }
        o[i] = a[i] * s;",
            ),
            Which::Clamp => (
                3,
                "
        let x = a[i];
        let y = select(b[0], x, x > b[0] || none(x));
        o[i] = select(c[0], y, y < c[0] || none(y));",
            ),
            Which::ClampSlope => (
                4,
                "
        let x = b[i];
        o[i] = a[i] * select(0.0, 1.0, c[0] < x && x < d[0]);",
            ),
            Which::GluSlope => (
                2,
                "
        let half = param(0u); let n = param(1u); let inner = param(2u);
        let r = i % inner; let line = i / inner; let j = line % n; let first = line / n;
        if (j >= 2u * half) { o[i] = 0.0; return; }
        let k = j % half;
        let slope = a[(first * half + k) * inner + r]; let y = b[(first * n + half + k) * inner + r];
        if (j < half) { o[i] = slope * sigmoid(y); return; }
        let e = ex(-abs(y)); let s = 1.0 / (1.0 + e);
        o[i] = slope * (b[(first * n + k) * inner + r] * (e * s * s));",
            ),
            _ => return None,
        })
    }
}

/// `e^x` for `x <= 0`, as in `paired.rs`, and NaN stays.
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
";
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

fn all() -> &'static [Kernel; ALL.len()] {
    static KERNELS: OnceLock<[Kernel; ALL.len()]> = OnceLock::new();
    KERNELS.get_or_init(|| {
        ALL.map(|which| Kernel {
            name: which.name().into(),
            cpu: (which != Which::Rows)
                .then(|| Arc::new(move |i: &[&[u32]], p: &[u32], o: &mut [u32]| cpu::activations::run(which, i, p, o)) as _),
            wgsl: which.body().map(|(inputs, body)| Wgsl {
                output: "f32".into(),
                inputs: vec!["f32".into(); inputs],
                body: body.into(),
                functions: if which == Which::Three { [EXP, PLACE].concat() } else { EXP.into() },
            }),
            c: Some(SOURCE.into()),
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
        "act_rows" => Some(lines),
        _ => None,
    }
}

/// The functions of [`Which::Three`], by their number.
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
    u32::try_from(out).ok()?;
    let p: Vec<usize> = params.iter().map(|&v| v as usize).collect();
    let mul = |v: &[usize]| v.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
    let have = |least: &[usize]| inputs.len() == least.len() && inputs.iter().zip(least).all(|(n, least)| n >= least);
    // Lines of `n` in `[outer, n, inner]`.
    let lines = |lines: usize, n: usize, inner: usize| {
        Some(out > 0 && inner > 0 && lines.is_multiple_of(inner) && mul(&[lines, n])? == out)
    };
    Some(match (name, &p[..]) {
        ("act_three", p) if p.len() == SIZES + 3 * AXES => {
            let rank = p[1];
            if p[0] > 1 || rank > AXES || out == 0 {
                return None;
            }
            let part = |k: usize| &p[SIZES + k * AXES..][..rank];
            let sizes = part(0);
            let reach = |strides: &[usize]| {
                let ends = sizes.iter().zip(strides).map(|(n, s)| (n - 1).checked_mul(*s));
                ends.into_iter().try_fold(1usize, |sum, v| sum.checked_add(v?))
            };
            if mul(sizes)? != out {
                return None;
            }
            let (x, y) = (reach(part(1))?, reach(part(2))?);
            u32::try_from(x.max(y)).ok()?;
            have(&[out, x, y])
        }
        ("act_clamp", []) => have(&[out, 1, 1]),
        ("act_clamp_slope", []) => have(&[out, out, 1, 1]),
        ("act_glu_slope", &[half, n, inner]) => {
            let block = mul(&[n, inner])?;
            half > 0 && 2 * half <= n && block > 0 && out.is_multiple_of(block) && have(&[out / n * half, out])
        }
        ("act_lines", &[count, n, inner]) => lines(count, n, inner)? && have(&[out]),
        ("act_rows", &[count, n]) => lines(count, n, 1)? && have(&[out]),
        ("act_lines_slope", &[count, n, inner, log]) => log <= 1 && lines(count, n, inner)? && have(&[out, out]),
        _ => return None,
    })
}

// ---- whole shaders, whose items write more than one element ----

/// [`Which::Lines`] in WGSL. Parameters: items along x, and those of the kernel.
pub(crate) const LINES: Shader = Shader {
    name: "act_lines",
    output: "f32",
    inputs: &["f32"],
    source: &|| {
        format!(
            "{EXP}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p[0]; let n = p[2]; let inner = p[3];
    if (i >= p[1]) {{ return; }}
    let at = i / inner * n * inner + i % inner;
    let end = at + n * inner;
    var m = 0.0; var s = 0.0; var ties = 1.0;
    for (var k = at; k < end; k += inner) {{
        let v = a[k];
        if (v > m) {{ s = (s + ties) * ex(m - v); ties = 1.0; m = v; }}
        else if (v == m) {{ ties += 1.0; }}
        else {{ s += ex(v - m); }}
    }}
    let scale = 1.0 / (s + ties);
    for (var k = at; k < end; k += inner) {{ o[k] = ex(a[k] - m) * scale; }}
}}"
        )
    },
};

/// [`Which::Rows`] in WGSL. Parameters: groups along x, and those of the kernel.
pub(crate) const ROWS: Shader = Shader {
    name: "act_rows",
    output: "f32",
    inputs: &["f32"],
    source: &|| {
        format!(
            "{EXP}
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = id.x + id.y * p[0]; let n = p[2];
    // A group past the last row computes it again and writes nothing.
    let at = min(row, p[1] - 1u) * n;
    var v = 0.0;
    for (var j = t; j < n; j += 64u) {{ if (a[at + j] > v) {{ v = a[at + j]; }} }}
    part[t] = v;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {{
        if (t < h && part[t + h] > part[t]) {{ part[t] = part[t + h]; }}
        workgroupBarrier();
    }}
    let m = part[0];
    workgroupBarrier();
    v = 0.0;
    for (var j = t; j < n; j += 64u) {{ v += ex(a[at + j] - m); }}
    part[t] = v;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] += part[t + h]; }}
        workgroupBarrier();
    }}
    let scale = 1.0 / (part[0] + ex(-m));
    if (row >= p[1]) {{ return; }}
    for (var j = t; j < n; j += 64u) {{ o[at + j] = ex(a[at + j] - m) * scale; }}
}}"
        )
    },
};

/// [`Which::LinesSlope`] in WGSL. Parameters: items along x, and those of the kernel.
pub(crate) const LINES_SLOPE: Shader = Shader {
    name: "act_lines_slope",
    output: "f32",
    inputs: &["f32", "f32"],
    source: &|| {
        format!(
            "{EXP}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p[0]; let n = p[2]; let inner = p[3];
    if (i >= p[1]) {{ return; }}
    let at = i / inner * n * inner + i % inner;
    let end = at + n * inner;
    var s = 0.0;
    if (p[4] != 0u) {{
        for (var k = at; k < end; k += inner) {{ s += b[k]; }}
        for (var k = at; k < end; k += inner) {{ o[k] = b[k] - ex(a[k]) * s; }}
    }} else {{
        for (var k = at; k < end; k += inner) {{ s += b[k] * a[k]; }}
        for (var k = at; k < end; k += inner) {{ o[k] = b[k] * a[k] - a[k] * s; }}
    }}
}}"
        )
    },
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_launches_inside_their_buffers_fit() {
        let ok = |name: &str, inputs: &[usize], p: &[u32], out| fits(name, inputs, p, out) == Some(true);
        // [2, 3, 4] with a weight for each of the 3.
        let p = three(Slope::Prelu, &[2, 3, 4], [&[12, 4, 1], &[0, 1, 0]]).unwrap();
        assert!(ok("act_three", &[24, 24, 3], &p, 24));
        for i in 0..3 {
            let mut inputs = [24, 24, 3];
            inputs[i] -= 1;
            assert!(!ok("act_three", &inputs, &p, 24), "input {i}");
        }
        for (at, value) in [(0, 2), (1, 9), (1, 1), (SIZES, 0), (SIZES, 3), (SIZES + AXES, u32::MAX)] {
            let mut p = p;
            p[at] = value;
            assert!(!ok("act_three", &[24, 24, 3], &p, 24), "parameter {at} = {value}");
        }
        assert!(!ok("act_three", &[24, 24, 3], &p[..30], 24) && !ok("act_three", &[24, 24, 3], &p, 23));

        assert!(ok("act_clamp", &[5, 1, 1], &[], 5) && ok("act_clamp_slope", &[5, 5, 1, 1], &[], 5));
        assert!(!ok("act_clamp", &[4, 1, 1], &[], 5) && !ok("act_clamp", &[5, 1, 0], &[], 5));
        assert!(!ok("act_clamp_slope", &[5, 4, 1, 1], &[], 5) && !ok("act_clamp_slope", &[5, 5, 1], &[], 5));

        // [2, 5, 3], whose last fifth gates nothing.
        let glu = |inputs: &[usize], p: &[u32], out| ok("act_glu_slope", inputs, p, out);
        assert!(glu(&[12, 30], &[2, 5, 3], 30) && !glu(&[11, 30], &[2, 5, 3], 30) && !glu(&[12, 29], &[2, 5, 3], 30));
        assert!(!glu(&[99, 99], &[3, 5, 3], 30) && !glu(&[99, 99], &[0, 5, 3], 30) && !glu(&[99, 99], &[2, 5, 4], 30));

        let lines = |name: &str, inputs: &[usize], p: &[u32]| ok(name, inputs, p, 30);
        assert!(lines("act_lines", &[30], &[6, 5, 3]) && lines("act_rows", &[30], &[6, 5]));
        assert!(!lines("act_lines", &[29], &[6, 5, 3]) && !lines("act_rows", &[29], &[6, 5]));
        assert!(!lines("act_lines", &[30], &[6, 5, 4]) && !lines("act_lines", &[30], &[6, 5, 0]));
        assert!(!lines("act_lines", &[30], &[7, 5, 1]) && !lines("act_rows", &[30], &[5, 5]));
        assert!(lines("act_lines_slope", &[30, 30], &[6, 5, 3, 1]) && !lines("act_lines_slope", &[30, 29], &[6, 5, 3, 1]));
        assert!(!lines("act_lines_slope", &[30, 30], &[6, 5, 3, 2]) && !lines("act_other", &[30], &[6, 5]));
    }
}
