//! Losses over rows of classes that read and write four values at a time, which one by one take an RTX up to twice as long.
//! The gradient of `nll` without smoothing is zeros, and then one value for each row.

use super::dense::Of;
use super::*;
use crate::backend::{paired, sequences};

impl Gpu {
    /// `class_loss_grad`, if it writes one value at most for each row.
    pub(super) fn class_spots(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        sequences::class_loss_spots(k, params).filter(|_| out_words > 0)?;
        let &[_, targets, weights, g] = inputs else { return None };
        let out = self.fours("clear_fours", String::new, &[], Of::Four("f32"), "o[i] = vec4<f32>(0.0);", &[], out_words)?;
        let rows = out_words / params[0] as usize;
        let size = grid(rows);
        let mut p = vec![size[0] * GROUP as u32, rows as u32];
        p.extend(params);
        let source = || {
            let inputs = [("b", "u32"), ("c", "f32"), ("d", "f32")];
            let body = "let classes = param(0u); let t = b[i];
                if (t >= classes || ignored(t)) { return; }
                var w = 1.0; if ((param(3u) & 1u) != 0u) { w = c[t]; }
                o[i * classes + t] = -w * d[i];";
            let main = elementwise("f32", &inputs, body);
            format!("fn param(k: u32) -> u32 {{ return p[2u + k]; }}\n{}\n{main}", sequences::IGNORED_WGSL)
        };
        self.run_into("class_loss_spots", source, raw(&out), &[raw(targets), raw(weights), raw(g)], p, size);
        Some(out)
    }

    /// `paired_margin` and its gradient for a whole number of fours in each row.
    pub(super) fn margin_by_fours(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], out_words: usize) -> Option<Buf> {
        let items = paired::items(k, params).filter(|_| params[1] > 0 && params[1].is_multiple_of(4))?;
        let w = k.wgsl.as_ref()?;
        let grad = k.name == "paired_margin_grad";
        let size = grid_in(paired::TEAM, items);
        let mut p = vec![size[0] * paired::TEAM as u32, items as u32];
        p.extend(params);
        let source = || {
            let fours = "vec4<f32>";
            let (out, decl, body) = match grad {
                true => (fours, vec![("a", "f32"), ("b", fours), ("c", "u32"), ("d", "f32")], MARGIN_GRAD),
                false => ("f32", vec![("a", fours), ("b", "u32")], MARGIN),
            };
            // The items wait for each other: those without a row go through the body too.
            let main = elementwise_in(paired::TEAM, out, &decl, body).replace(LEAVE, "");
            format!("fn param(k: u32) -> u32 {{ return p[2u + k]; }}\n{}\n{OVER}{main}", w.functions)
        };
        let bufs: Vec<&wgpu::Buffer> = inputs.iter().map(|b| raw(b)).collect();
        Some(self.run(&format!("custom_{}_fours", k.name), source, &bufs, p, out_words, size))
    }
}

const OVER: &str = "fn over_fours(what: u32, v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(over(what, v.x), over(what, v.y), over(what, v.z), over(what, v.w));
}
";

/// The body of `paired_margin` in `paired.rs`.
const MARGIN: &str = "
    let rows = param(0u); let n = param(1u) / 4u; let lanes = param(2u); let what = param(3u); let scale = real(5u);
    let row = i / lanes; let u = i % lanes; let t = i % 256u; let ours = row < rows;
    var right = 4u * n; var gap = real(4u); var start = 0u;
    if (ours) { right = b[row]; start = row * n; }
    if (right < 4u * n) { gap -= a[start + right / 4u][right % 4u]; }
    var sum = 0.0; var slope = 0.0;
    for (var j = select(n, u, ours); j < n; j += lanes) {
        let v = gap + a[start + j];
        let others = select(vec4<f32>(1.0), vec4<f32>(0.0), 4u * j + vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(right));
        sum += dot(over_fours(what, v), others);
        slope += dot(over_fours(what + 2u, v), others);
    }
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
    }";

/// The body of `paired_margin_grad`.
const MARGIN_GRAD: &str = "
    let n = param(1u) / 4u; let lanes = param(2u); let what = param(3u);
    let row = i / lanes;
    if (row >= param(0u)) { return; }
    let start = row * n; let right = c[row];
    var gap = real(4u);
    if (right < 4u * n) { gap -= b[start + right / 4u][right % 4u]; }
    let by = a[select(0u, row, param(6u) != 0u)] * real(5u); let all = d[row];
    for (var j = i % lanes; j < n; j += lanes) {
        let own = 4u * j + vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(right);
        o[start + j] = by * select(over_fours(what, gap + b[start + j]), vec4<f32>(-all), own);
    }";
