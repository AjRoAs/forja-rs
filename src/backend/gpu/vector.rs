//! Products of matrices and vectors, and of two vectors: the kernels of `native/vector.c` in WGSL.

use super::*;
use crate::backend::vectors::VectorProduct;

/// Work items of a group, which every device can run.
const ITEMS: usize = 256;

impl Gpu {
    /// [`Backend::matmul`] where a side of the result is 1. `None` for small ones.
    pub(super) fn vector_product(&self, a: &Buf, b: &Buf, d: &MatMul) -> Option<Buf> {
        let v = VectorProduct::of(d, ITEMS)?;
        let (matrix, vector) = if v.swapped { (b, a) } else { (a, b) };
        let VectorProduct { batch, count, k, step, parts, by_rows, .. } = v;
        let across = if by_rows { batch * count * parts } else { count.div_ceil(4 * ITEMS) };
        let size = if by_rows { [across.min(MAX_GROUPS), across.div_ceil(MAX_GROUPS), 1] } else { [across, parts, batch] };
        if size.iter().any(|&s| s > MAX_GROUPS) {
            return None;
        }
        // Vectors of 4 need every row to start at one.
        let wide = if by_rows { k.is_multiple_of(4) } else { count.is_multiple_of(4) };
        let params = [batch * count, count, k, step, parts].map(|v| v as u32).to_vec();
        let key = format!("vector_{by_rows}_{wide}");
        let len = batch * count * parts;
        let out = self.run(&key, || source(by_rows, wide), &[raw(matrix), raw(vector)], params, len, size.map(|v| v as u32));
        Some(v.total(out, |out, [outer, n, inner]| self.reduce(DType::F32, Reduce::Sum, out, outer, n, inner)))
    }
}

/// Parameters: rows (or columns) in all, those of a matrix, k, k of a part, parts.
fn source(by_rows: bool, wide: bool) -> String {
    let (ty, each) = if wide { ("vec4<f32>", 4) } else { ("f32", 1) };
    if by_rows {
        let total = if wide { "(s.x + s.y) + (s.z + s.w)" } else { "s" };
        return format!(
            "{}var<workgroup> r: array<f32, {ITEMS}>;
@compute @workgroup_size({ITEMS})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let g = id.x + id.y * {MAX_GROUPS}u;
    let row = g / p[4];
    if (row < p[0]) {{
        let first = g % p[4] * p[3];
        let len = min(p[2] - first, p[3]) / {each}u;
        let ia = (row * p[2] + first) / {each}u;
        let ix = (row / p[1] * p[2] + first) / {each}u;
        var s = {ty}();
        for (var i = t; i < len; i += {ITEMS}u) {{ s = fma(a[ia + i], x[ix + i], s); }}
        r[t] = {total};
    }}
    workgroupBarrier();
    for (var h = {ITEMS}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ r[t] += r[t + h]; }}
        workgroupBarrier();
    }}
    if (t == 0u && row < p[0]) {{ o[g] = r[0]; }}
}}",
            header("f32", &[("a", ty), ("x", ty)])
        );
    }
    let (first, items) = if wide { ("4u", 1) } else { ("1u", 4) };
    format!(
        "{}@compute @workgroup_size({ITEMS})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let n = p[1];
    let base = id.z * p[2];
    let last = min(p[2], (id.y + 1u) * p[3]);
    for (var e = 0u; e < {items}u; e++) {{
        let col = (id.x * {ITEMS}u + t) * 4u + e;
        if (col >= n) {{ return; }}
        var s = {ty}();
        for (var l = id.y * p[3]; l < last; l++) {{
            s = fma(a[((base + l) * n + col) / {each}u], {ty}(x[base + l]), s);
        }}
        o[((id.z * p[4] + id.y) * n + col) / {first}] = s;
    }}
}}",
        header(ty, &[("a", ty), ("x", "f32")])
    )
}
