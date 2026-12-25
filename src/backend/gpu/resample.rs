//! Resizing, average pooling and their gradients: sums of a run of values down and across.

use super::*;

/// Lines that a work item computes, one above the other, with up to 4 taps: it keeps the lines of
/// the input that the next one also reads.
const LINES: usize = 4;

impl Gpu {
    /// `p` after the length: lines and columns of the result, those of the input, taps down and
    /// across, blocks of lines and the factor. `at` has the first position of every line and then of
    /// every column, and `w` their weights in the same order. One of 0 reads nothing.
    pub(super) fn resampled(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Buf {
        if Taps::are_wide(axes) {
            if let Some(y) = self.block_means(a, planes, axes, factor) {
                return y;
            }
            let [down, across] = axes;
            // Down first: neighbouring work items then read neighbouring values, and little is left.
            let lines = self.resampled(a, planes, [down, &Taps::same(across.input)], 1.0);
            return self.resampled(&lines, planes, [&Taps::same(down.first.len()), across], factor);
        }
        let [oh, ow] = axes.map(|t| t.first.len());
        let most = axes[0].taps.max(axes[1].taps);
        // The short kernel has 1, 2 or 4 taps on both axes, and always 4 weights for a position.
        let short = (most <= 4).then(|| most.next_power_of_two());
        let first: Vec<u32> = axes.iter().flat_map(|t| t.first.iter().copied()).collect();
        let mut weights = Vec::new();
        for t in axes {
            for row in t.weights.chunks(t.taps) {
                weights.extend(row.iter().map(|w| w.to_bits()));
                if short.is_some() {
                    weights.extend(std::iter::repeat_n(0, 4 - row.len()));
                }
            }
        }
        let blocks = if short.is_some() { oh.div_ceil(LINES) } else { oh };
        let items = planes * blocks * ow;
        let size = grid(items);
        let shape = [size[0] as usize * GROUP, items, oh, ow, axes[0].input, axes[1].input, axes[0].taps, axes[1].taps];
        let mut params = shape.map(|v| v as u32).to_vec();
        params.extend([blocks as u32, factor.to_bits()]);
        let (first, weights) = (self.upload(first), self.upload(weights));
        let source = || match short {
            Some(taps) => {
                let inputs = [("a", "f32"), ("at", "u32"), ("w", "vec4<f32>")];
                elementwise("f32", &inputs, &short_body(taps))
            }
            None => elementwise("f32", &[("a", "f32"), ("at", "u32"), ("w", "f32")], LONG),
        };
        let key = short.map_or("resample".into(), |taps| format!("resample_{taps}"));
        self.run(&key, source, &[raw(a), raw(&first), raw(&weights)], params, planes * oh * ow, size)
    }
}

/// Groups from which [`Gpu::block_means`] keeps a GPU busy, and the fewest values for each of them.
const CELLS: usize = 192;
const CELL: usize = 4 * GROUP;

impl Gpu {
    /// Averages of blocks side by side, a workgroup for each. Reading is nearly all of the time, so that a
    /// second pass, however small, costs a tenth more.
    fn block_means(&self, a: &Buf, planes: usize, axes: [&Taps; 2], factor: f32) -> Option<Buf> {
        let even = |t: &Taps| {
            let side_by_side = t.first.iter().enumerate().all(|(i, &at)| at as usize == i * t.taps);
            side_by_side && t.input == t.first.len() * t.taps && t.weights.iter().all(|&w| w == t.weights[0])
        };
        let [oh, ow] = axes.map(|t| t.first.len());
        let ([kh, kw], cells) = (axes.map(|t| t.taps), planes * oh * ow);
        if self.integrated || cells < CELLS || kh * kw < CELL || !kw.is_multiple_of(4) || !axes.into_iter().all(even) {
            return None;
        }
        let across = cells.min(MAX_GROUPS);
        let size = [across as u32, cells.div_ceil(across) as u32, 1];
        let mut p = [across, cells, oh, ow, kh, kw / 4].map(|v| v as u32).to_vec();
        p.push((axes[0].weights[0] * axes[1].weights[0] * factor).to_bits());
        let source = || {
            header("f32", &[("a", "vec4<f32>")])
                + &super::layers::total_fn()
                + &format!(
                    "@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let i = g.x + g.y * p[0]; let kw = p[5]; let line = p[3] * kw;
    let corner = i / p[3] * p[4] * line + i % p[3] * kw;
    var sum = vec4<f32>();
    if (i < p[1]) {{ for (var k = t; k < p[4] * kw; k += {GROUP}u) {{ sum += a[corner + k / kw * line + k % kw]; }} }}
    let all = total(t, dot(sum, vec4<f32>(1.0)));
    if (t == 0u && i < p[1]) {{ o[i] = all * bitcast<f32>(p[6]); }}
}}"
                )
        };
        Some(self.run("block_means", source, &[raw(a)], p, cells, size))
    }
}

const LONG: &str = "let y = i / p[3] % p[2]; let x = i % p[3];
let corner = (i / p[3] / p[2] * p[4] + at[y]) * p[5] + at[p[2] + x];
let wy = y * p[6]; let wx = p[2] * p[6] + x * p[7];
var acc = 0.0;
for (var u = 0u; u < p[6]; u++) {
    if (w[wy + u] == 0.0) { continue; }
    var sum = 0.0;
    for (var v = 0u; v < p[7]; v++) {
        if (w[wx + v] != 0.0) { sum = fma(w[wx + v], a[corner + u * p[5] + v], sum); }
    }
    acc = fma(w[wy + u], sum, acc);
}
o[i] = acc * bitcast<f32>(p[9]);";

fn short_body(taps: usize) -> String {
    let lane = |k: usize| ["x", "y", "z", "w"][k];
    let sum = |to: &str, weights: &str, from: &dyn Fn(usize) -> String| -> String {
        let term = |k| format!("if ({weights}.{0} != 0.0) {{ {to} = fma({weights}.{0}, {1}, {to}); }}\n", lane(k), from(k));
        (0..taps).map(term).collect()
    };
    let mut s = String::from(
        "let x = i % p[3]; let y = i / p[3] % p[8] * 4u; let plane = i / p[3] / p[8];
let corner = plane * p[4] * p[5] + at[p[2] + x];
let wx = w[p[2] + x];
var next = at[y];\n",
    );
    for k in 0..taps {
        s += &format!("var l{k} = 0.0;\n");
    }
    // The lines at hand are the ones before `next`.
    s += &format!("for (var q = 0u; q < {LINES}u && y + q < p[2]; q++) {{\nlet first = at[y + q];\n");
    s += &format!("if (next < first || next > first + {taps}u) {{ next = first; }}\n");
    s += &format!("while (next < first + {taps}u) {{\nvar s = 0.0;\nif (next < p[4]) {{\nlet e = corner + next * p[5];\n");
    s += &sum("s", "wx", &|k| format!("a[e + {k}u]"));
    s += "}\n";
    for k in 1..taps {
        s += &format!("l{} = l{k};\n", k - 1);
    }
    s += &format!("l{} = s;\nnext++;\n}}\nlet wy = w[y + q];\nvar r = 0.0;\n", taps - 1);
    s += &sum("r", "wy", &|k| format!("l{k}"));
    s + "o[(plane * p[2] + y + q) * p[3] + x] = r * bitcast<f32>(p[9]);\n}"
}
