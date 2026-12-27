//! Losses of pairs of values and sums over pairs of rows, in one pass each, with their gradients:
//! what [`crate::loss`], `einsum` and the distances run where the device has a kernel for it.

use super::{Kernel, Wgsl};
use std::prelude::v1::*;
use std::sync::{Arc, OnceLock};
#[path = "cpu_paired.rs"]
mod cpu;

/// PTX of `native/paired.c`, for `compute_50`, so that CUDA needs no NVRTC.
pub(crate) const PTX: &str = include_str!("../../assets/cuda/paired.ptx");
/// The C source of all kernels, that the PTX is compiled from.
pub(crate) const SOURCE: &str = include_str!("native/paired.c");

/// The loss of a prediction `a` for a target `b`, by its number in the kernels. Up to two constants
/// go with it, `p` and `q`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Square = 0,
    Absolute = 1,
    /// `p` is `delta`.
    Huber = 2,
    /// `p` is `beta`.
    SmoothL1 = 3,
    /// With a variance as the third input, at least `p`. `q` is added.
    Gaussian = 4,
    /// Of the logarithm of the rate. With `q` other than 0, Stirling's term too.
    PoissonLog = 5,
    /// Of the rate, to which the logarithm adds `p`.
    Poisson = 6,
    Bce = 7,
    BceLogits = 8,
    Kl = 9,
    KlLog = 10,
    /// `p` is the margin.
    Hinge = 11,
    SoftMargin = 12,
    /// Of two scores, with the sign as the third input. `p` is the margin.
    Ranking = 13,
}
const KINDS: usize = 14;

impl Kind {
    /// Whether it depends on `a - b` alone, so that the gradient of `b` is minus that of `a`.
    pub fn of_difference(self) -> bool {
        (self as usize) <= Kind::Gaussian as usize || self == Kind::Ranking
    }
}

/// Items that [`Which::Sum`] can add up together, and those that [`Which::Margin`] shares out by rows: a group of
/// every device.
pub(crate) const TEAM: usize = 256;
/// The most items of a launch.
const LONGEST: usize = 1 << 30;

/// Whether the shader `name` has groups of [`TEAM`] items that wait for each other, so that none may leave.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn in_teams(name: &str) -> bool {
    matches!(name, "paired_sum" | "paired_margin" | "product_tiles")
}

/// The items of a kernel of this family that takes whole rows, which are not as many as its results.
#[cfg(any(feature = "gpu", feature = "native"))]
pub(crate) fn items(k: &Kernel, params: &[u32]) -> Option<usize> {
    // By name: a server launches a copy of the kernel.
    let by_rows = matches!(&k.name[..], "paired_margin" | "paired_margin_grad") && k.c.as_deref() == Some(SOURCE);
    by_rows.then(|| (params[0] * params[2]) as usize)
}

/// What is added up over each pair of rows, by its number in the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rows {
    /// `a b`.
    Dot = 0,
    /// `(a - b + eps)^2`.
    Distance = 1,
    /// `a b`, `a a` and `b b`.
    Cosine = 2,
    /// `(a - b + eps)^2` and `(a - c + eps)^2`.
    Distances = 3,
}

impl Rows {
    pub fn sums(self) -> usize {
        [1, 1, 3, 2][self as usize]
    }
}

/// What is made of how much a score comes too close to that of the right class, by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Over {
    Value = 0,
    Square = 1,
    /// 1 where it does.
    ValueSlope = 2,
    SquareSlope = 3,
}

type Host = fn(&[&[u32]], &[u32], &mut [u32]);

const FUNCTIONS: &str = "
fn sgn(e: f32) -> f32 { return select(select(e, -1.0, e < 0.0), 1.0, e > 0.0); }
fn least(x: f32, m: f32) -> f32 { return select(x, m, x < m); }
// e^x for x <= 0. Only the rest of a division by ln(2) goes through `exp`, which is less precise far from 0.
fn ex(x: f32) -> f32 {
    let k = round(max(-88.0, x) * 1.44269504);
    return exp2(k) * exp(fma(k, 0.00021219444, fma(k, -0.693359375, x)));
}
fn softplus(x: f32) -> f32 {
    let e = ex(-abs(x));
    let s = e / (2.0 + e);
    let z = s * s;
    let r = 1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * (1.0 / 9.0 + z * (1.0 / 11.0 + z / 13.0)))));
    return select(0.0, x, x > 0.0) + 2.0 * s * r;
}
fn sigmoid(x: f32) -> f32 {
    let e = ex(-abs(x));
    return select(e, 1.0, x > 0.0) / (1.0 + e);
}
// ln(1 - x), for x from 0 to 1.
fn ln1m(x: f32) -> f32 {
    if (x > 0.25) { return ln(1.0 - x); }
    let s = -x / (2.0 - x);
    let z = s * s;
    return 2.0 * s * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z / 9.0))));
}
fn value(kind: u32, a: f32, b: f32, c: f32, p: f32, q: f32) -> f32 {
    let e = a - b;
    let s = abs(e);
    switch (kind) {
        case 0u: { return e * e; }
        case 1u: { return s; }
        case 2u: { return select(p * (s - 0.5 * p), 0.5 * e * e, s <= p); }
        case 3u: { return select(s - 0.5 * p, 0.5 * e * e / p, s < p); }
        case 4u: { let t = least(c, p); return 0.5 * (ln(t) + e * e / t) + q; }
        case 5u, 6u: {
            var t = 0.0;
            if (kind == 5u) { t = exp(a) - b * a; } else { t = a - b * ln(a + p); }
            if (q != 0.0 && b > 1.0) { t += b * ln(b) - b + 0.5 * ln(6.2831853 * b); }
            return t;
        }
        case 7u: {
            // The logarithm of 0 is not defined here.
            let x = select(-100.0, least(ln(a), -100.0), a > 0.0);
            let y = select(-100.0, least(ln1m(a), -100.0), a < 1.0);
            return -(b * x + (1.0 - b) * y);
        }
        case 8u: { return (1.0 - b) * a + softplus(-a); }
        case 9u: { if (b == 0.0) { return 0.0; } return b * (ln(b) - a); }
        case 10u: { return exp(b) * (b - a); }
        case 11u: { return select(least(p - a, 0.0), a, b > 0.0); }
        case 12u: { return softplus(-(a * b)); }
        default: { return least(p - e * c, 0.0); }
    }
}
fn slope(kind: u32, third: bool, a: f32, b: f32, c: f32, k: f32) -> f32 {
    let e = a - b;
    let s = abs(e);
    switch (kind) {
        case 0u: { return 2.0 * e; }
        case 1u: { return sgn(e); }
        case 2u: { return select(k * sgn(e), e, s <= k); }
        case 3u: { return select(sgn(e), e / k, s < k); }
        case 4u: { let t = least(c, k); return select(e / t, 0.5 * left(t, a, b) / t / t, third); }
        case 5u: { return exp(a) - b; }
        case 6u: { return 1.0 - b / (a + k); }
        case 7u: { return (1.0 - b) / least(1.0 - a, 1e-12) - b / least(a, 1e-12); }
        case 8u: { if (a > 0.0) { return (1.0 - b) - sigmoid(-a); } return sigmoid(a) - b; }
        case 9u: { return -b; }
        case 10u: { return -exp(b); }
        case 11u: { return select(select(0.0, -1.0, k - a > 0.0), 1.0, b > 0.0); }
        case 12u: { return -b * sigmoid(-(a * b)); }
        default: { return select(0.0, -c, k - e * c > 0.0); }
    }
}
// t - (a - b)^2, with the digits that are left where both are nearly equal: also those that a - b lost.
// Compilers would simplify it to nothing, so it goes through bits that they cannot see through: there are
// never 2^31 elements.
fn hidden(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ (p[1] >> 31u)); }
fn left(t: f32, a: f32, b: f32) -> f32 {
    let e = hidden(a - b);
    let y = hidden(e - a);
    let lost = hidden(a - hidden(e - y)) + hidden(-b - y);
    let rest = hidden(fma(-e, e, t));
    return select(rest, rest - 2.0 * e * lost, abs(e) < 1e18);
}
fn over(what: u32, v: f32) -> f32 {
    if (v <= 0.0) { return 0.0; }
    switch (what) {
        case 0u: { return v; }
        case 1u: { return v * v; }
        case 2u: { return 1.0; }
        default: { return 2.0 * v; }
    }
}
fn real(k: u32) -> f32 { return bitcast<f32>(param(k)); }
var<workgroup> shared_sums: array<f32, 256>;
// The sum of the items of a group, for the first one.
fn team_sum(t: u32, x: f32) -> f32 {
    shared_sums[t] = x;
    workgroupBarrier();
    if (t < 16u) {
        var y = x;
        for (var k = 1u; k < 16u; k++) { y += shared_sums[t + 16u * k]; }
        shared_sums[t] = y;
    }
    workgroupBarrier();
    if (t != 0u) { return 0.0; }
    var y = shared_sums[0];
    for (var k = 1u; k < 16u; k++) { y += shared_sums[k]; }
    return y;
}
// The sum of the `lanes` items of each row of a group, for the first of them.
fn row_sum(t: u32, lanes: u32, x: f32) -> f32 {
    let u = t % lanes;
    var y = x;
    shared_sums[t] = x;
    workgroupBarrier();
    if (u < 16u) {
        for (var k = 16u; u + k < lanes; k += 16u) { y += shared_sums[t + k]; }
        shared_sums[t] = y;
    }
    workgroupBarrier();
    if (u != 0u) { return 0.0; }
    for (var k = 1u; k < min(16u, lanes); k++) { y += shared_sums[t + k]; }
    return y;
}
";

/// The kernels, in the order of [`Which`].
fn all() -> &'static [Kernel; 10] {
    static ALL: OnceLock<[Kernel; 10]> = OnceLock::new();
    ALL.get_or_init(|| {
        #[cfg(feature = "gpu")]
        let functions = [super::gpu::LN_FN, FUNCTIONS].concat();
        #[cfg(not(feature = "gpu"))]
        let functions = String::from(FUNCTIONS);
        let make = |name: &str, cpu: Host, inputs: &[&str], body: &str| Kernel {
            name: name.into(),
            cpu: Some(Arc::new(cpu)),
            c: Some(SOURCE.into()),
            ptx: Some(PTX.into()),
            wgsl: Some(Wgsl {
                output: "f32".into(),
                inputs: inputs.iter().map(|s| (*s).into()).collect(),
                body: body.into(),
                functions: functions.clone(),
            }),
        };
        [
            make(
                "paired_sum",
                cpu::sum,
                &["f32"; 3],
                "
        let kind = param(0u); let n = param(1u); let x = real(3u); let y = real(4u);
        let three = kind == 4u || kind == 13u;
        var sum = 0.0;
        for (var e = select(n, i, i < p[1]); e < n; e += p[1]) {
            var z = 0.0;
            if (three) { z = c[e]; }
            sum += value(kind, a[e], b[e], z, x, y);
        }
        sum *= real(2u);
        if (param(5u) != 0u) {
            sum = team_sum(i % 256u, sum);
            if (i % 256u == 0u && i < p[1]) { o[i / 256u] = sum; }
        } else if (i < p[1]) { o[i] = sum; }",
            ),
            make(
                "paired_grad",
                cpu::grad,
                &["f32"; 4],
                "
        let kind = param(0u);
        var z = 0.0;
        if (kind == 4u || kind == 13u) { z = d[i]; }
        o[i] = a[select(0u, i, param(3u) != 0u)] * real(1u) * slope(kind, param(4u) != 0u, b[i], c[i], z, real(2u));",
            ),
            make(
                "paired_rows",
                cpu::rows,
                &["f32"; 3],
                "
        let n = param(1u); let lanes = param(2u); let kind = param(3u); let eps = real(4u);
        if (i >= param(0u) * lanes) { return; }
        var s = 0.0; var t = 0.0; var u = 0.0;
        let end = (i / lanes + 1u) * n;
        for (var e = i / lanes * n + i % lanes; e < end; e += lanes) {
            let x = a[e]; let y = b[e]; let d = x - y + eps;
            s += select(x * y, d * d, (kind & 1u) != 0u);
            if (kind == 2u) { t += x * x; u += y * y; }
            if (kind == 3u) { let f = x - c[e] + eps; t += f * f; }
        }
        if (kind == 2u) { o[3u * i] = s; o[3u * i + 1u] = t; o[3u * i + 2u] = u; }
        else if (kind == 3u) { o[2u * i] = s; o[2u * i + 1u] = t; }
        else { o[i] = s; }",
            ),
            make(
                "paired_rows_grad",
                cpu::rows_grad,
                &["f32"; 5],
                "
        let row = i / param(0u); let kind = param(1u);
        var y = b[i];
        if ((kind & 1u) != 0u) { y = a[i] - y + real(2u); }
        y *= d[row];
        if (kind == 2u) { y += e[row] * a[i]; }
        if (kind == 3u) { y += e[row] * (a[i] - c[i] + real(2u)); }
        o[i] = y;",
            ),
            make(
                "paired_margin",
                cpu::margin,
                &["f32", "u32"],
                "
        let rows = param(0u); let n = param(1u); let lanes = param(2u); let what = param(3u); let scale = real(5u);
        let row = i / lanes; let u = i % lanes; let t = i % 256u; let ours = row < rows;
        var right = n; var gap = real(4u); var start = 0u;
        if (ours) { right = b[row]; start = row * n; }
        if (right < n) { gap -= a[start + right]; }
        var sum = 0.0; var slope = 0.0;
        for (var j = select(n, u, ours); j < n; j += lanes) {
            let v = gap + a[start + j];
            if (j == right) { continue; }
            sum += over(what, v);
            slope += over(what + 2u, v);
        }
        // The same sums whether or not the slopes are wanted.
        if (param(7u) != 0u) {
            sum = team_sum(t, sum);
            if (t == 0u && ours) { o[i / 256u] = sum * scale; }
        } else {
            sum = row_sum(t, lanes, sum);
            if (u == 0u && ours) { o[row] = sum * scale; }
        }
        workgroupBarrier();
        if (param(6u) != 0u) {
            slope = row_sum(t, lanes, slope);
            if (u == 0u && ours) { o[rows + row] = slope; }
        }",
            ),
            make(
                "paired_margin_grad",
                cpu::margin_grad,
                &["f32", "f32", "u32", "f32"],
                "
        let n = param(1u); let lanes = param(2u); let what = param(3u);
        let row = i / lanes; let start = row * n; let right = c[row];
        var gap = real(4u);
        if (right < n) { gap -= b[start + right]; }
        let by = a[select(0u, row, param(6u) != 0u)] * real(5u); let all = d[row];
        for (var j = i % lanes; j < n; j += lanes) {
            var y = -all;
            if (j != right) { y = over(what, gap + b[start + j]); }
            o[start + j] = by * y;
        }",
            ),
            make(
                "paired_mix",
                cpu::mix,
                &["f32"; 3],
                "
        var y = real(0u) * a[i] + real(1u) * b[i];
        if (real(2u) != 0.0) { y += real(2u) * c[i]; }
        o[i] = y;",
            ),
            make(
                "paired_decay",
                cpu::decay,
                &["f32"; 2],
                "
        var y = real(1u) * (b[i] * b[i]) + real(2u);
        if (real(0u) != 0.0) { y += real(0u) * a[i]; }
        o[i] = y;",
            ),
            make(
                "paired_outer_sums",
                cpu::outer_sums,
                &["f32"; 4],
                "
        let len = param(0u); let m = param(1u); let n = param(2u); let parts = param(3u);
        if (i >= parts) { return; }
        var s = 0.0; var t = 0.0;
        for (var j = i; j < len; j += parts) {
            let row = j / n;
            let u = c[row] * d[row / m * n + j % n] * b[j];
            s += a[j] * a[j];
            t += u * u;
        }
        o[i] = s;
        o[parts + i] = t;",
            ),
            make(
                "paired_outer_step",
                cpu::outer_step,
                &["f32"; 5],
                "
        let m = param(0u); let n = param(1u); let row = i / n;
        var rate = real(3u);
        if (real(6u) >= 0.0) { rate *= least(sqrt(e[0] / real(2u)), real(6u)); }
        let clip = least(sqrt(e[1] / real(2u)) * real(5u), 1.0);
        o[i] = a[i] * (1.0 - rate * real(4u)) - rate / clip * (c[row] * d[row / m * n + i % n] * b[i]);",
            ),
        ]
    })
}

/// The kernels of this family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Which {
    /// Of `a`, `b` and `c`: parts whose sum is that of the losses times a scale, or each loss with as
    /// many parts as elements. Params: kind, elements, scale, `p`, `q`, 1 to add up the parts by teams of
    /// [`TEAM`], whose sums are then the first numbers of the result.
    Sum,
    /// Of `g`, `a`, `b`, `c`. Params: kind, scale, `p`, 1 if `g` has an element for each and not one
    /// for all, 1 for the gradient of `c`.
    Grad,
    /// Of `a`, `b` and `c` to `[rows, lanes, sums]`. Params: rows, values of each, lanes, [`Rows`], `eps`.
    Rows,
    /// The gradient of `a`, of `a`, `b`, `c` and a number for each row for `u` and for `v`. Params: values
    /// of a row, [`Rows`], `eps`.
    RowsGrad,
    /// Of `[rows, classes]` and the right class of each to `[rows]`. Params: rows, classes, items for each row,
    /// [`Over`] without a slope, margin, scale, 1 for the sums of its slopes after them, 1 to add up the others by
    /// teams, as in [`Which::Sum`]. The items are a part of [`TEAM`] without rest.
    Margin,
    /// Of `g`, the scores, the classes and the sum of the slopes of each row. Params: the first six as for the loss,
    /// with the slope, and 1 if `g` has an element for each row.
    MarginGrad,
    /// `u a + v b + w c`, without looking at `c` if `w` is 0. Params: `u`, `v`, `w`.
    Mix,
    /// `u a + v b^2 + w`, without looking at `a` if `u` is 0. Params: `u`, `v`, `w`.
    Decay,
    /// Of weights and gradients of `[batch, rows, columns]`, `r` of `[batch, rows]` and `c` of
    /// `[batch, columns]`: parts of the sum of the squares of the weights, and as many of that of `r c g`.
    /// Params: elements, rows, columns, parts of each.
    OuterSums,
    /// A step of Adafactor, of the same and both sums. Params: rows, columns, and as floats the elements,
    /// the rate, the penalty, 1 / the threshold, and the least size of the weights or a negative number.
    OuterStep,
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
    k.name.starts_with("paired_") && all().iter().any(|own| std::ptr::eq(own, k))
}

/// Whether a launch stays inside its buffers, for a server that runs kernels by name.
pub(crate) fn fits(name: &str, inputs: &[usize], params: &[u32], out: usize) -> Option<bool> {
    let p = |k: usize| params.get(k).map(|&v| v as usize);
    let each = |n: usize| inputs.iter().all(|&len| len >= n);
    // A gradient for each of `n`, or one for all.
    let given =
        |flag: usize, len: usize, n: usize| flag <= 1 && len >= if flag == 1 { n } else { 1 };
    // The loops go over the elements in steps of the length of the result.
    let steps = |n: usize, step: usize| {
        step > 0 && n.checked_add(step).is_some_and(|v| v <= u32::MAX as usize)
    };
    Some(match (name, inputs.len(), params.len()) {
        ("paired_sum", 3, 6) => p(0)? < KINDS && p(5)? <= 1 && out > 0 && steps(p(1)?, out) && each(p(1)?),
        ("paired_grad", 4, 5) => {
            p(0)? < KINDS
                && p(4)? <= 1
                && given(p(3)?, inputs[0], out)
                && inputs[1..].iter().all(|&n| n >= out)
        }
        ("paired_rows", 3, 5) => {
            let (rows, n, lanes, kind) = (p(0)?, p(1)?, p(2)?, p(3)?);
            let sums = *[1, 1, 3, 2].get(kind)?;
            lanes <= n
                && steps(rows.checked_mul(n)?, lanes)
                && each(rows * n)
                && rows.checked_mul(lanes)?.checked_mul(sums)? == out
        }
        ("paired_rows_grad", 5, 3) => {
            let n = p(0)?;
            p(1)? <= 3
                && n > 0
                && inputs[..3].iter().all(|&len| len >= out)
                && inputs[3..].iter().all(|&len| len >= out.div_ceil(n))
        }
        ("paired_margin", _, 8) | ("paired_margin_grad", _, 7) => {
            let (rows, n, lanes, last) = (p(0)?, p(1)?, p(2)?, p(6)?);
            let all = rows.checked_mul(n)?;
            let grad = name == "paired_margin_grad";
            let have = match (grad, inputs) {
                (false, &[x, right]) => p(3)? <= 1 && p(7)? <= 1 && rows.checked_mul(1 + last)? == out && x >= all && right >= rows,
                (true, &[g, x, right, sums]) => all == out && given(last, g, rows) && x >= all && right >= rows && sums >= rows,
                _ => false,
            };
            have && last <= 1 && lanes > 0 && TEAM.is_multiple_of(lanes) && steps(all, lanes) && rows.checked_mul(lanes)? <= LONGEST
        }
        ("paired_mix", 3, 3) | ("paired_decay", 2, 3) => each(out),
        ("paired_outer_sums", 4, 4) => {
            let (len, m, n, parts) = (p(0)?, p(1)?, p(2)?, p(3)?);
            let block = m.checked_mul(n)?;
            block > 0
                && len.is_multiple_of(block)
                && steps(len, parts)
                && parts.checked_mul(2)? == out
                && inputs[..2].iter().all(|&l| l >= len)
                && inputs[2] >= len / n
                && inputs[3] >= len / m
        }
        ("paired_outer_step", 5, 7) => {
            let (m, n) = (p(0)?, p(1)?);
            let block = m.checked_mul(n)?;
            block > 0
                && out.is_multiple_of(block)
                && inputs[..2].iter().all(|&l| l >= out)
                && inputs[2] >= out / n
                && inputs[3] >= out / m
                && inputs[4] >= 2
        }
        _ => return None,
    })
}
