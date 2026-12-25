//! `log_softmax` of rows, and both along an axis that is not the last, in WGSL. As in `kernels.c`, the maxima count
//! apart from the sum, so that the logarithm keeps the digits of the small terms.

use super::*;

/// `ln(1 + x)` for `x >= 0`: `log` loses its digits near 1.
const LN1P_FN: &str = "fn ln1p(x: f32) -> f32 {
    if (x > 0.25) { return ln(1.0 + x); }
    let s = x / (2.0 + x);
    let z = s * s;
    return 2.0 * s * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z / 9.0))));
}
";

/// `log_softmax` of each row, by one group.
fn log_rows() -> String {
    let join = |name: &str, with: &str| {
        format!(
            "workgroupBarrier();
    for (var s = {GROUP}u / 2u; s > 0u; s /= 2u) {{
        if (t < s) {{ part[t] = {with}; }}
        workgroupBarrier();
    }}
    let {name} = part[0];
    workgroupBarrier();"
        )
    };
    let (most, sum) = (
        join("m", "vec2(max(part[t].x, part[t + s].x), 0.0)"),
        join("total", "part[t] + part[t + s]"),
    );
    header("f32", &[("a", "f32")])
        + LN_FN
        + LN1P_FN
        + &format!(
            "var<workgroup> part: array<vec2<f32>, {GROUP}>;
@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let row = g.x + g.y * p[0]; let n = p[2];
    let at = min(row, p[1] - 1u) * n;
    var high = a[at];
    for (var j = t; j < n; j += {GROUP}u) {{ high = max(high, a[at + j]); }}
    part[t] = vec2(high, 0.0);
    {most}
    // The sum of the smaller terms, and how many are the largest.
    var acc = vec2(0.0);
    for (var j = t; j < n; j += {GROUP}u) {{
        let v = a[at + j];
        if (v == m.x) {{ acc.y += 1.0; }} else {{ acc.x += exp(v - m.x); }}
    }}
    part[t] = acc;
    {sum}
    if (row >= p[1]) {{ return; }}
    let shift = ln1p(total.x + (total.y - 1.0));
    for (var j = t; j < n; j += {GROUP}u) {{
        // Apart, because a compiler may add `m` to `shift` first, which loses a small one.
        let v = a[at + j];
        o[at + j] = select((v - m.x) - shift, -shift, v == m.x);
    }}
}}"
        )
}

/// One item for each column of `[outer, n, inner]`, so that neighbours read neighbouring values.
fn columns(log: bool) -> String {
    let value = match log {
        true => "select((a[k] - m) - shift, -shift, a[k] == m)",
        false => "exp(a[k] - m) * scale",
    };
    header("f32", &[("a", "f32")])
        + LN_FN
        + LN1P_FN
        + &format!(
            "@compute @workgroup_size({GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p[0]; let n = p[2]; let inner = p[3];
    if (i >= p[1]) {{ return; }}
    let at = i / inner * n * inner + i % inner;
    let end = at + n * inner;
    var m = a[at];
    for (var k = at; k < end; k += inner) {{ m = max(m, a[k]); }}
    var s = 0.0; var ties = 0.0;
    for (var k = at; k < end; k += inner) {{
        if (a[k] == m) {{ ties += 1.0; }} else {{ s += exp(a[k] - m); }}
    }}
    let shift = ln1p(s + (ties - 1.0)); let scale = 1.0 / (s + ties);
    for (var k = at; k < end; k += inner) {{ o[k] = {value}; }}
}}"
        )
}

impl Gpu {
    pub(super) fn log_softmax_rows(&self, a: &Buf, rows: usize, n: usize) -> Buf {
        let x = rows.min(MAX_GROUPS);
        let size = [x as u32, rows.div_ceil(x) as u32, 1];
        let params = vec![x as u32, rows as u32, n as u32];
        self.run("log_softmax", log_rows, &[raw(a)], params, rows * n, size)
    }

    /// `None` if the last offset and a step more do not fit in 32 bits.
    pub(super) fn softmax_columns(
        &self,
        a: &Buf,
        [outer, n, inner]: [usize; 3],
        log: bool,
    ) -> Option<Buf> {
        let len = outer * n * inner;
        if len.checked_add(inner)? > u32::MAX as usize {
            return None;
        }
        let size = grid(outer * inner);
        let params = vec![
            size[0] * GROUP as u32,
            (outer * inner) as u32,
            n as u32,
            inner as u32,
        ];
        let name = if log {
            "log_softmax_columns"
        } else {
            "softmax_columns"
        };
        Some(self.run(name, || columns(log), &[raw(a)], params, len, size))
    }
}
