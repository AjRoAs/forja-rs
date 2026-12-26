//! Recurrent layers with a dispatch per step, and their gradient: the kernels of `native/recurrent.c`
//! in WGSL.

use super::layers::GATE_FN;
use super::*;

/// Work items of a workgroup: 16 of them for each of [`BATCH`] sequences, with 4 of [`SLOTS`] rows of
/// gates each.
const ITEMS: usize = 256;
const SLOTS: usize = 64;
const BATCH: usize = 16;
/// Columns of the weights at a time. With this the three arrays take 14 KiB of the 16 that every
/// WebGPU device has.
const DEEP: usize = 16;

/// The declarations of a step, and `product`: the sums of the weights times the inputs of a sequence,
/// four rows of gates for each item. `input` is the code of input `j` of sequence `b` of the group, and
/// `p` has the parameters of the kernels in C.
fn product_source(inputs: &[(&str, &str)], input: &str) -> String {
    header("f32", inputs)
        + GATE_FN
        + TANH_FN
        + &format!(
            "var<workgroup> ws: array<vec4<f32>, {weights}>;
var<workgroup> hs: array<f32, {states}>;
var<private> seq: u32; var<private> rows: u32; var<private> base: u32; var<private> stride: u32;
fn input(b: u32, j: u32) -> f32 {{ {input} }}
fn fetch(t: u32, w0: u32, first: u32, part: u32) {{
    ws[part * {DEEP}u * 16u + t] = w[w0 + (first + t / 16u) * 16u + t % 16u];
    var v = 0.0;
    if (t / {DEEP}u < rows) {{ v = input(t / {DEEP}u, first + t % {DEEP}u); }}
    hs[(part * {DEEP}u + t % {DEEP}u) * {BATCH}u + t / {DEEP}u] = v;
}}
fn product(t: u32, w0: u32) -> vec4<f32> {{
    var acc = vec4<f32>();
    fetch(t, w0, 0u, 0u);
    workgroupBarrier();
    var part = 0u;
    for (var j = 0u; j < p[7]; j += {DEEP}u) {{
        for (var e = 0u; e < {DEEP}u; e++) {{
            acc = fma(ws[(part * {DEEP}u + e) * 16u + t % 16u], vec4<f32>(hs[(part * {DEEP}u + e) * {BATCH}u + t / 16u]), acc);
        }}
        part = part ^ 1u;
        if (j + {DEEP}u < p[7]) {{ fetch(t, w0, j + {DEEP}u, part); }}
        workgroupBarrier();
    }}
    return acc;
}}
",
            weights = 2 * DEEP * SLOTS / 4,
            states = 2 * DEEP * BATCH,
        )
}

/// What both kernels begin with.
fn main_source() -> String {
    format!(
        "@compute @workgroup_size({ITEMS})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let all = p[0]; let time = p[1]; let n = p[2]; let gates = p[3]; let now_step = p[4];
    let parts = p[9]; let cell = p[10];
    let blocks = (p[6] + {BATCH}u - 1u) / {BATCH}u;
    let dir = id.x / parts / blocks; let first = id.x / parts % blocks * {BATCH}u;
    rows = min(p[6] - first, {BATCH}u);
    seq = dir * p[6] + first;
    let unit0 = id.x % parts * p[8];
    let back = (p[5] ^ dir) == 1u;
    let w0 = (dir * parts + id.x % parts) * p[7] * 16u;
    let tx = t % 16u; let ty = t / 16u;
"
    )
}

fn step_source() -> String {
    let inputs = [("z", "f32"), ("w", "vec4<f32>"), ("b", "f32")];
    let slots = SLOTS / 4 * BATCH;
    product_source(&inputs, "if (j >= p[2]) { return 0.0; } return o[base + b * stride + j];")
        + &format!("var<workgroup> r: array<vec4<f32>, {slots}>;\n")
        + &main_source()
        + "    let at = select(now_step, time - 1u - now_step, back);
    if (now_step == 0u) { base = (all * (time + 2u) + seq) * n; stride = n; }
    else { base = (seq * time + select(at - 1u, at + 1u, back)) * n; stride = time * n; }
    let acc = product(t, w0);
    r[t] = acc;
    workgroupBarrier();
    if (ty >= rows) { return; }
    let place = (seq + ty) * time + at;
    let z0 = place * gates * n; let b0 = 2u * dir * gates * n; let b1 = b0 + gates * n;
    let last = (all * time + seq + ty) * n;
    let end = now_step + 1u == time;
    if (cell == 0u) {
        for (var e = 0u; e < 4u; e++) {
            let unit = unit0 + tx * 4u + e;
            if (unit < n) {
                let s = th((z[z0 + unit] + b[b1 + unit]) + (acc[e] + b[b0 + unit]));
                o[place * n + unit] = s;
                if (end) { o[last + unit] = s; }
            }
        }
        return;
    }
    let unit = unit0 + tx;
    if (unit >= n) { return; }
    let q = ty * 16u + tx / 4u; let e = tx % 4u;
    let zi = z0 + unit; let bi = b0 + unit; let bj = b1 + unit;
    let v2 = r[q + 8u][e] + b[bi + 2u * n];
    let g0 = gate((z[zi] + b[bj]) + (r[q][e] + b[bi]));
    let g1 = gate((z[zi + n] + b[bj + n]) + (r[q + 4u][e] + b[bi + n]));
    var g2: f32; var g3: f32; var s: f32;
    if (cell == 1u) {
        g2 = th((z[zi + 2u * n] + b[bj + 2u * n]) + g0 * v2);
        g3 = v2;
        s = (1.0 - g1) * g2 + g1 * o[base + ty * stride + unit];
    } else {
        g2 = th((z[zi + 2u * n] + b[bj + 2u * n]) + v2);
        g3 = gate((z[zi + 3u * n] + b[bj + 3u * n]) + (r[q + 12u][e] + b[bi + 3u * n]));
        let c = last + all * n + unit;
        let now = g1 * o[c] + g0 * g2;
        o[c] = now;
        s = g3 * th(now);
        if (p[11] == 1u) { o[(all * (5u * time + 4u) + place) * n + unit] = now; }
    }
    if (p[11] == 1u) {
        let trace = (all * (time + 4u) + place * 4u) * n + unit;
        o[trace] = g0; o[trace + n] = g1; o[trace + 2u * n] = g2; o[trace + 3u * n] = g3;
    }
    o[place * n + unit] = s;
    if (end) { o[last + unit] = s; }
}"
}

fn back_source() -> String {
    let inputs = [("kept", "f32"), ("w", "vec4<f32>"), ("grad", "f32")];
    let input = "let n = p[2]; let wide = p[3] * n;
    if (j >= wide) { return 0.0; }
    let row = (seq + b) * p[1] + base;
    if (p[10] == 1u && j >= 2u * n) { return o[(p[0] * (p[1] * p[3] + 3u) + row) * n + j - 2u * n]; }
    return o[row * wide + j];";
    product_source(&inputs, input)
        + &main_source()
        + "    base = select(now_step, time - 1u - now_step, back);
    let states = all * time * gates; let extra = states + 3u * all;
    var a = vec4<f32>();
    if (now_step < time) { a = product(t, w0); }
    if (ty >= rows) { return; }
    let row = seq + ty;
    let sh = (states + row) * n; let sc = sh + all * n; let direct = sc + all * n;
    let at = select(now_step - 1u, time - now_step, back);
    let place = row * time + at;
    let old = row * time + select(at - 1u, at + 1u, back);
    let cells = all * (5u * time + 4u);
    for (var e = 0u; e < 4u; e++) {
        let u = unit0 + tx * 4u + e;
        if (u >= n) { continue; }
        var dh = a[e];
        if (cell == 1u && now_step < time) { dh += o[direct + u]; }
        if (now_step == 0u) {
            o[sh + u] = dh;
            if (cell != 2u) { o[sc + u] = 0.0; }
            continue;
        }
        dh += grad[place * n + u];
        if (now_step == time) { dh += grad[(all * time + row) * n + u]; }
        let d = place * gates * n + u;
        if (cell == 0u) {
            let h = kept[place * n + u];
            o[d] = dh * (1.0 - h * h);
            continue;
        }
        let trace = (all * (time + 4u) + place * 4u) * n + u;
        let g0 = kept[trace]; let g1 = kept[trace + n];
        let g2 = kept[trace + 2u * n]; let g3 = kept[trace + 3u * n];
        if (cell == 1u) {
            let h = kept[select(old, all * (time + 2u) + row, now_step == 1u) * n + u];
            let dn = dh * (1.0 - g1) * (1.0 - g2 * g2);
            o[d] = dn * g3 * (g0 * (1.0 - g0));
            o[d + n] = dh * (h - g2) * (g1 * (1.0 - g1));
            o[d + 2u * n] = dn;
            o[(extra + place) * n + u] = dn * g0;
            o[direct + u] = dh * g1;
        } else {
            let c = th(kept[(cells + place) * n + u]);
            let before = kept[select(cells + old, all * (time + 3u) + row, now_step == 1u) * n + u];
            var dc: f32;
            if (now_step == time) { dc = grad[(all * (time + 1u) + row) * n + u]; } else { dc = o[sc + u]; }
            dc += dh * g3 * (1.0 - c * c);
            o[d] = dc * g2 * (g0 * (1.0 - g0));
            o[d + n] = dc * before * (g1 * (1.0 - g1));
            o[d + 2u * n] = dc * g0 * (1.0 - g2 * g2);
            o[d + 3u * n] = dh * c * (g3 * (1.0 - g3));
            o[sc + u] = dc * g1;
        }
    }
}"
}

impl Gpu {
    /// The weights in the order in which the workgroups read them, the parameters of a step and the
    /// workgroups that it takes. `None` for a device with smaller workgroups, or too many of them.
    fn recurrent_plan(&self, w: &Buf, r: Recurrence, turned: bool) -> Option<(Buf, [usize; 12], u32)> {
        let (n, gates) = (r.hidden, r.cell.gates());
        let limits = self.device.limits();
        let most = limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x);
        let tiled = self.steps_in_tiles(r);
        let (mut units, inputs) = if turned { (SLOTS, gates * n) } else { (SLOTS / gates.next_power_of_two(), n) };
        let mut whole = DEEP;
        if tiled {
            [units, whole] = Gpu::tile_sizes(r, turned);
        }
        let (parts, wide) = (n.div_ceil(units), inputs.next_multiple_of(whole));
        let groups = r.dirs * r.batch.div_ceil(BATCH) * parts;
        if r.sequences() * n * r.time == 0 || groups > MAX_GROUPS || (most as usize) < ITEMS {
            return None;
        }
        let w = if tiled && turned {
            self.turned_weights(w, r, [wide, parts])
        } else {
            let len = r.dirs * parts * wide * SLOTS;
            let size = grid(len);
            let source = || {
                let body = "let n = p[3]; let units = p[5]; let slot = i % 64u; let j = i / 64u % p[4]; let part = i / 64u / p[4];
o[i] = 0.0;
if (p[7] == 1u) {
    let unit = part % p[6] * units + slot; let rows = p[2] * n;
    if (unit < n && j < rows) { o[i] = a[(part / p[6] * rows + j) * n + unit]; }
    return;
}
let unit = part % p[6] * units + slot % units; let gate = slot / units;
if (gate < p[2] && unit < n && j < n) { o[i] = a[((part / p[6] * p[2] + gate) * n + unit) * n + j]; }";
                elementwise("f32", &[("a", "f32")], body)
            };
            let p = [size[0] as usize * GROUP, len, gates, n, wide, units, parts, turned as usize];
            self.run("recurrent_weights", source, &[raw(w)], p.map(|v| v as u32).to_vec(), len, size)
        };
        let step = [
            r.sequences(),
            r.time,
            n,
            gates,
            0,
            r.reverse as usize,
            r.batch,
            wide,
            units,
            parts,
            r.cell as usize,
            r.keep as usize,
        ];
        Some((w, step, groups as u32))
    }

    pub(super) fn recurrent_layer(&self, z: &Buf, w: &Buf, bias: &Buf, [h, c]: [&Buf; 2], r: Recurrence) -> Option<Buf> {
        if self.fits_whole(r) {
            return Some(self.whole_layer(z, w, bias, [h, c], r));
        }
        let size = r.sequences() * r.hidden;
        let on_units = if size * r.time == 0 { None } else { self.step_weights(w, r) };
        let plan = if on_units.is_some() { None } else { Some(self.recurrent_plan(w, r, false)?) };
        let mut out: Buf = Arc::new(self.alloc(r.words()));
        for (i, from) in [(1, c), (2, h), (3, c)] {
            let view = View { offset: size * (r.time + i), sizes: vec![size], strides: vec![1] };
            assert!(self.write(&mut out, from, &view));
        }
        if let Some(w) = on_units {
            self.unit_steps(r, z, &w, bias, &out);
            return Some(out);
        }
        let (w, mut p, groups) = plan?;
        for step in 0..r.time {
            p[4] = step;
            let p = p.map(|v| v as u32).to_vec();
            let inputs = [raw(z), raw(&w), raw(bias)];
            if self.steps_in_tiles(r) {
                self.tile_step(r, false, &out, &inputs, p, groups);
            } else {
                self.run_into("recurrent_step", step_source, raw(&out), &inputs, p, [groups, 1, 1]);
            }
        }
        Some(out)
    }

    pub(super) fn recurrent_slopes(&self, kept: &Buf, w: &Buf, grad: &Buf, r: Recurrence) -> Option<Buf> {
        if self.fits_whole(r) {
            return Some(self.whole_slopes(kept, w, grad, r));
        }
        let (w, mut p, groups) = self.recurrent_plan(w, r, true)?;
        let out: Buf = Arc::new(self.alloc(r.grad_words()));
        for step in (0..=r.time).rev() {
            p[4] = step;
            let p = p.map(|v| v as u32).to_vec();
            let inputs = [raw(kept), raw(&w), raw(grad)];
            if self.steps_in_tiles(r) {
                self.tile_step(r, true, &out, &inputs, p, groups);
            } else {
                self.run_into("recurrent_back", back_source, raw(&out), &inputs, p, [groups, 1, 1]);
            }
        }
        Some(out)
    }
}
