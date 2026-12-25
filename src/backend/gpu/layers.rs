//! Whole layers in a few dispatches: pooling, normalization, convolution by channels and LSTM. The
//! same kernels as `native/layers.c`, in WGSL.

use super::*;

/// Rows up to this long are normalized by one work item each.
const SHORT_ROW: usize = 32;
/// Longest run of a row that one workgroup normalizes.
const NORM_CHUNK: usize = 8192;
/// Workgroups that a normalization should have: few long rows are cut further to reach them.
const NORM_GROUPS: usize = 512;
/// Work items of a workgroup that runs a whole sequence, which every WebGPU device can have.
const LSTM_GROUP: usize = 256;
/// Side of a workgroup of an LSTM step: work items that share each sum, by blocks of 4 hidden units
/// and groups of sequences.
const STEP_SIDE: usize = 8;
/// Most sequences of a work item of an LSTM step, and most work items in a row with the same weights
/// for other sequences. A GPU runs 32 work items or more together, which then read the weights once:
/// reading them again for every sequence took most of the time.
const STEP_BATCH: usize = 4;
const STEP_TEAMS: usize = 4;
/// Largest hidden size for which one workgroup runs the whole sequence, on discrete GPUs and on
/// integrated ones, up to [`LSTM_GROUP`]: above it, a dispatch per step spreads the products over
/// the GPU. From a sweep on an RTX 5060 Ti and a Radeon 880M.
const LSTM_ONE_GROUP: [usize; 2] = [80, 128];
/// Products of one LSTM dispatch and sequence. Systems reset a GPU that does not answer for seconds.
const LSTM_WORK: usize = 1 << 28;

/// The sigmoid. Clamped: the exponential of a large number may not be infinite here.
pub(super) const GATE_FN: &str = "fn gate(x: f32) -> f32 { return 1.0 / (1.0 + exp(min(-x, 88.0))); }\n";

/// Adds up `v` over a workgroup.
pub(super) fn total_fn() -> String {
    format!(
        "var<workgroup> part: array<f32, {GROUP}>;
fn total(t: u32, v: f32) -> f32 {{
    part[t] = v;
    workgroupBarrier();
    for (var h = {GROUP}u / 2u; h > 0u; h /= 2u) {{
        if (t < h) {{ part[t] += part[t + h]; }}
        workgroupBarrier();
    }}
    let s = part[0];
    workgroupBarrier();
    return s;
}}
"
    )
}

/// What the kernels of a normalization do with the element `e` of the tensor, once normalized. The
/// channels and their size are `p[6]` and `p[7]`.
fn scaled_fn(s: Option<Scaling>) -> &'static str {
    match s {
        None => "fn scaled(y: f32, e: u32) -> f32 { return y; }\n",
        Some(Scaling { shift: None, .. }) => "fn scaled(y: f32, e: u32) -> f32 { return y * w[e / p[7] % p[6]]; }\n",
        Some(_) => "fn scaled(y: f32, e: u32) -> f32 { let c = e / p[7] % p[6]; return y * w[c] + b[c]; }\n",
    }
}

/// The inputs of a normalization, in the order of their bindings.
fn bound<'a>(a: &'a Buf, stats: Option<&'a Buf>, scales: &[&'a Buf]) -> Vec<&'a wgpu::Buffer> {
    [a].into_iter().chain(stats).chain(scales.iter().copied()).map(raw).collect()
}

impl Gpu {
    pub(super) fn normalize_rows(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Option<Scaling>) -> Buf {
        let scales: Vec<&Buf> = s.iter().flat_map(|s| std::iter::once(s.scale).chain(s.shift)).collect();
        let kind = scales.len();
        let inputs = |stats: bool| {
            let mut all = vec![("a", "f32")];
            all.extend(stats.then_some(("stats", "f32")));
            all.extend([("w", "f32"), ("b", "f32")].into_iter().take(kind));
            all
        };
        let (channels, inner) = s.map_or((1, 1), |s| (s.channels, s.inner));
        let params = |across: usize, count: usize, chunk: usize, parts: usize| {
            let mut p = [across, count, n, chunk, parts, 0, channels, inner].map(|v| v as u32).to_vec();
            p[5] = eps.to_bits();
            p
        };
        if n <= SHORT_ROW {
            let size = grid(rows);
            let source = || {
                let body = "let n = p[2]; let at = i * n;
var mean = 0.0; var sq = 0.0;
for (var j = 0u; j < n; j++) { mean += a[at + j]; }
mean /= f32(n);
for (var j = 0u; j < n; j++) { let d = a[at + j] - mean; sq = fma(d, d, sq); }
let scale = 1.0 / sqrt(sq / f32(n) + bitcast<f32>(p[5]));
for (var j = 0u; j < n; j++) { o[at + j] = scaled((a[at + j] - mean) * scale, at + j); }";
                elementwise("f32", &inputs(false), body) + scaled_fn(s)
            };
            let p = params(size[0] as usize * GROUP, rows, n, 1);
            return self.run(&format!("norm_short_{kind}"), source, &bound(a, None, &scales), p, rows * n, size);
        }
        let wanted = NORM_GROUPS.div_ceil(rows.max(1));
        let chunk = n.div_ceil(wanted).clamp(8 * GROUP, NORM_CHUNK);
        let parts = n.div_ceil(chunk);
        let groups = rows * parts;
        let across = groups.clamp(1, MAX_GROUPS);
        let size = [across as u32, groups.div_ceil(across) as u32, 1];
        let p = params(across, groups, chunk, parts);
        // Workgroup `id` has the elements `first..last` of the row that starts at `at`.
        let head = format!(
            "@compute @workgroup_size({GROUP})
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let id = min(g.x + g.y * p[0], p[1] - 1u);
    let n = p[2]; let parts = p[4];
    let at = id / parts * n;
    let first = at + id % parts * p[3];
    let last = min(first + p[3], at + n);
    var s = 0.0;
"
        );
        let moments = format!(
            "    for (var j = first + t; j < last; j += {GROUP}u) {{ s += a[j]; }}
    let mean = total(t, s) / f32(last - first);
    s = 0.0;
    for (var j = first + t; j < last; j += {GROUP}u) {{ let d = a[j] - mean; s = fma(d, d, s); }}
    let sq = total(t, s);
"
        );
        let stats = (parts > 1).then(|| {
            let source = || {
                header("f32", &[("a", "f32")])
                    + &total_fn()
                    + &head
                    + &moments
                    + "    if (t == 0u && g.x + g.y * p[0] < p[1]) { o[2u * id] = mean; o[2u * id + 1u] = sq; }\n}"
            };
            self.run("norm_stats", source, &[raw(a)], p[..6].to_vec(), 2 * groups, size)
        });
        let source = || {
            // The moments of the row from those of its parts.
            let joined = format!(
                "    let row = id / parts * parts;
    for (var k = t; k < parts; k += {GROUP}u) {{
        s += stats[2u * (row + k)] * f32(min(p[3], n - k * p[3]));
    }}
    let mean = total(t, s) / f32(n);
    s = 0.0;
    for (var k = t; k < parts; k += {GROUP}u) {{
        let d = stats[2u * (row + k)] - mean;
        s += stats[2u * (row + k) + 1u] + d * d * f32(min(p[3], n - k * p[3]));
    }}
    let sq = total(t, s);
"
            );
            header("f32", &inputs(parts > 1))
                + &total_fn()
                + scaled_fn(s)
                + &head
                + if parts > 1 { &joined } else { &moments }
                + &format!(
                    "    let scale = 1.0 / sqrt(sq / f32(n) + bitcast<f32>(p[5]));
    if (g.x + g.y * p[0] >= p[1]) {{ return; }}
    for (var j = first + t; j < last; j += {GROUP}u) {{ o[j] = scaled((a[j] - mean) * scale, j); }}
}}"
                )
        };
        let key = format!("norm_{}_{kind}", if parts > 1 { "parts" } else { "row" });
        self.run(&key, source, &bound(a, stats.as_ref(), &scales), p, rows * n, size)
    }

    fn pool_run(&self, key: &str, inputs: &[(&str, &Buf)], w: &Windows, len: usize, body: &str) -> Buf {
        let size = grid(len);
        let shape = [size[0] as usize * GROUP, len, w.h, w.w, w.kh, w.kw, w.stride, w.lh(), w.lw()];
        let source = || {
            let names: Vec<(&str, &str)> = inputs.iter().map(|&(name, _)| (name, "f32")).collect();
            elementwise("f32", &names, body) + NAN_FN
        };
        let bufs: Vec<_> = inputs.iter().map(|(_, b)| raw(b)).collect();
        self.run(key, source, &bufs, shape.map(|v| v as u32).to_vec(), len, size)
    }

    pub(super) fn pool_max(&self, x: &Buf, w: Windows) -> Buf {
        // A window of many values that overlaps the next: down, and then across what that left.
        if w.stride == 1 && w.kh.min(w.kw) > 1 && w.kh * w.kw >= 16 {
            let down = self.pool_max(x, Windows { kw: 1, ..w });
            return self.pool_max(&down, Windows { h: w.lh(), kh: 1, ..w });
        }
        let body = "let corner = (i / p[8] / p[7] * p[2] + i / p[8] % p[7] * p[6]) * p[3] + i % p[8] * p[6];
var m = a[corner];
for (var u = 0u; u < p[4]; u++) {
    for (var v = 0u; v < p[5]; v++) { m = mx(a[corner + u * p[3] + v], m); }
}
o[i] = m;";
        self.pool_run("max_pool", &[("a", x)], &w, w.n * w.c * w.lh() * w.lw(), body)
    }

    /// First the gradient of every window over how many elements tie for its maximum, and then what
    /// every element gets from the windows whose maximum it is.
    pub(super) fn pool_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Buf {
        let count = w.n * w.c * w.lh() * w.lw();
        if w.stride == w.kh && w.stride == w.kw && w.h == w.lh() * w.kh && w.w == w.lw() * w.kw && count > 0 {
            // Windows side by side: each one writes its own elements.
            let body = "let corner = (i / p[8] / p[7] * p[2] + i / p[8] % p[7] * p[6]) * p[3] + i % p[8] * p[6];
let most = m[i];
var ties = 0.0;
for (var k = 0u; k < p[4] * p[5]; k++) { ties += select(0.0, 1.0, a[corner + k / p[5] * p[3] + k % p[5]] == most); }
let share = grad[i] / max(ties, 1.0);
for (var k = 0u; k < p[4] * p[5]; k++) {
    let at = corner + k / p[5] * p[3] + k % p[5];
    o[at] = select(0.0, share, a[at] == most);
}";
            let size = grid(count);
            let shape = [size[0] as usize * GROUP, count, w.h, w.w, w.kh, w.kw, w.stride, w.lh(), w.lw()];
            let source = || elementwise("f32", &[("a", "f32"), ("m", "f32"), ("grad", "f32")], body);
            let p = shape.map(|v| v as u32).to_vec();
            return self.run("pool_back", source, &[raw(x), raw(y), raw(g)], p, w.n * w.c * w.h * w.w, size);
        }
        let share = "let corner = (i / p[8] / p[7] * p[2] + i / p[8] % p[7] * p[6]) * p[3] + i % p[8] * p[6];
var ties = 0.0;
for (var u = 0u; u < p[4]; u++) {
    for (var v = 0u; v < p[5]; v++) { ties += select(0.0, 1.0, a[corner + u * p[3] + v] == m[i]); }
}
o[i] = 0.0;
if (ties > 0.0) { o[i] = grad[i] / ties; }";
        let inputs = [("a", x), ("m", y), ("grad", g)];
        let share = self.pool_run("pool_share", &inputs, &w, w.n * w.c * w.lh() * w.lw(), share);
        // Windows start at multiples of the stride, the last of them at or before the element.
        let spread = "let x = i % p[3]; let y = i / p[3] % p[2]; let plane = i / p[3] / p[2]; let s = p[6];
var acc = 0.0;
for (var l = (y + s - min(y + s, p[4])) / s; l <= min(y / s, p[7] - 1u); l++) {
    for (var k = (x + s - min(x + s, p[5])) / s; k <= min(x / s, p[8] - 1u); k++) {
        let at = (plane * p[7] + l) * p[8] + k;
        if (a[i] == m[at]) { acc += share[at]; }
    }
}
o[i] = acc;";
        let inputs = [("a", x), ("m", y), ("share", &share)];
        self.pool_run("pool_spread", &inputs, &w, w.n * w.c * w.h * w.w, spread)
    }

    /// `p` after the length: channels, then as [`Backend::fold`] size (3..6), kernel (6..9), stride
    /// (9..12), dilation (12..15) and windows (15..18).
    pub(super) fn depthwise_pass(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Buf {
        let windows: usize = f.windows().iter().product();
        let taps: usize = f.kernel.iter().product();
        let run = |key: &str, names: [&str; 2], len: usize, more: &[usize], body: &str| {
            let size = grid(len);
            let mut params = vec![size[0] as usize * GROUP, len, f.c];
            params.extend([f.size, f.kernel, f.stride, f.dilation, f.windows()].into_iter().flatten());
            params.extend(more);
            let params = params.into_iter().map(|v| v as u32).collect();
            let source = || elementwise("f32", &names.map(|n| (n, "f32")), body);
            self.run(key, source, &[raw(a), raw(b)], params, len, size)
        };
        match pass {
            Pass::Forward => {
                let body = "let rest = i / p[17] / p[16]; let plane = rest / p[15];
let weights = plane % p[2] * (p[6] * p[7] * p[8]);
let corner = ((plane * p[3] + rest % p[15] * p[9]) * p[4] + i / p[17] % p[16] * p[10]) * p[5] + i % p[17] * p[11];
var acc = 0.0;
for (var u = 0u; u < p[6]; u++) {
    for (var v = 0u; v < p[7]; v++) {
        let line = corner + (u * p[12] * p[4] + v * p[13]) * p[5];
        let tap = weights + (u * p[7] + v) * p[8];
        for (var t = 0u; t < p[8]; t++) { acc = fma(a[line + t * p[14]], w[tap + t], acc); }
    }
}
o[i] = acc;";
                run("depthwise", ["a", "w"], f.n * f.c * windows, &[], body)
            }
            Pass::InputGrad => {
                let body = "let z = i % p[5]; let x = i / p[5] % p[4]; let rest = i / p[5] / p[4];
let y = rest % p[3]; let plane = rest / p[3];
let weights = plane % p[2] * (p[6] * p[7] * p[8]);
var acc = 0.0;
for (var u = 0u; u < p[6] && u * p[12] <= y; u++) {
    let dy = y - u * p[12];
    if (dy % p[9] != 0u || dy / p[9] >= p[15]) { continue; }
    for (var v = 0u; v < p[7] && v * p[13] <= x; v++) {
        let dx = x - v * p[13];
        if (dx % p[10] != 0u || dx / p[10] >= p[16]) { continue; }
        let line = ((plane * p[15] + dy / p[9]) * p[16] + dx / p[10]) * p[17];
        let tap = weights + (u * p[7] + v) * p[8];
        for (var t = 0u; t < p[8] && t * p[14] <= z; t++) {
            let dz = z - t * p[14];
            if (dz % p[11] != 0u || dz / p[11] >= p[17]) { continue; }
            acc = fma(grad[line + dz / p[11]], w[tap + t], acc);
        }
    }
}
o[i] = acc;";
                run("depthwise_input", ["grad", "w"], f.len(), &[], body)
            }
            Pass::WeightGrad => {
                // Few weights would leave the GPU idle: the windows of all images are cut into parts,
                // summed afterwards as `[c, parts, taps]`.
                let count = f.n * windows;
                let parts = (1usize << 16).div_ceil((f.c * taps).max(1)).clamp(1, count.div_ceil(64).max(1));
                let step = count.div_ceil(parts).max(1);
                let body = "let taps = p[6] * p[7] * p[8]; let tap = i % taps; let part = i / taps % p[18];
let c = i / taps / p[18]; let per = p[15] * p[16] * p[17];
let shift = (tap / p[8] / p[7] * p[12] * p[4] + tap / p[8] % p[7] * p[13]) * p[5] + tap % p[8] * p[14];
var acc = 0.0;
var win = part * p[19];
let last = min(win + p[19], p[20]);
while (win < last) {
    // The rest of a row of windows.
    let plane = win / per * p[2] + c; let place = win % per;
    let l2 = place % p[17]; let l1 = place / p[17] % p[16]; let l0 = place / p[17] / p[16];
    let run = min(last - win, p[17] - l2);
    let at = ((plane * p[3] + l0 * p[9]) * p[4] + l1 * p[10]) * p[5] + l2 * p[11] + shift;
    for (var e = 0u; e < run; e++) { acc = fma(grad[plane * per + place + e], a[at + e * p[11]], acc); }
    win += run;
}
o[i] = acc;";
                let sums = run("depthwise_weight", ["grad", "a"], f.c * parts * taps, &[parts, step, count], body);
                if parts == 1 { sums } else { self.reduce(DType::F32, Reduce::Sum, &sums, f.c, parts, taps) }
            }
        }
    }

    pub(super) fn lstm_step(&self, z: &Buf, c: &Buf, peephole: Option<&Buf>, batch: usize, hidden: usize) -> Buf {
        let len = 2 * batch * hidden;
        let size = grid(len);
        let source = || {
            let [before, after] = match peephole {
                Some(_) => ["let wi = w[j] * old; let wf = w[n + j] * old;", "w[2u * n + j] * now"],
                None => ["let wi = 0.0; let wf = 0.0;", "0.0"],
            };
            let body = format!(
                "let n = p[2]; let row = i / (2u * n); let j = i % n;
let old = c[row * n + j]; let at = row * 4u * n + j;
{before}
let now = gate(z[at + n] + wf) * old + gate(z[at] + wi) * th(z[at + 2u * n]);
if (i % (2u * n) < n) {{ o[i] = th(now) * gate(z[at + 3u * n] + {after}); }} else {{ o[i] = now; }}"
            );
            let inputs = [("z", "f32"), ("c", "f32"), ("w", "f32")];
            elementwise("f32", &inputs[..2 + peephole.is_some() as usize], &body) + GATE_FN + TANH_FN
        };
        let key = if peephole.is_some() { "lstm_cell_peephole" } else { "lstm_cell" };
        let inputs: Vec<_> = [z, c].into_iter().chain(peephole).map(raw).collect();
        self.run(key, source, &inputs, vec![size[0] * GROUP as u32, len as u32, hidden as u32], len, size)
    }

    /// `None` where the sequences take more workgroups than a dispatch has, or on a device whose
    /// workgroups are too small.
    pub(super) fn lstm_sequence(&self, z: &Buf, w: &Buf, state: [&Buf; 2], s: Sequence) -> Option<Buf> {
        let Sequence { batch, time, hidden, dirs, .. } = s;
        let count = batch * dirs;
        if count * time * hidden == 0 || count > MAX_GROUPS || hidden > MAX_GROUPS {
            return None;
        }
        if hidden > LSTM_ONE_GROUP[self.integrated as usize] {
            return Some(self.lstm_steps(z, w, state, s));
        }
        let limits = self.device.limits();
        let most = limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x);
        if (most as usize) < LSTM_GROUP {
            return None;
        }
        // `[columns / 4, 4 * hidden, 4]` for each direction, filled up with zeros: neighbouring
        // invocations read neighbouring vectors.
        let weights = 4 * hidden * hidden.next_multiple_of(4);
        let size = grid(dirs * weights);
        let source = || {
            let body = "let n = p[2]; let rows = 4u * n; let e = i % p[3];
let j = e / 4u / rows * 4u + e % 4u;
o[i] = 0.0;
if (j < n) { o[i] = a[(i / p[3] * rows + e / 4u % rows) * n + j]; }";
            elementwise("f32", &[("a", "f32")], body)
        };
        let p = [size[0] as usize * GROUP, dirs * weights, hidden, weights].map(|v| v as u32).to_vec();
        let w = self.run("lstm_weights", source, &[raw(w)], p, dirs * weights, size);
        let out = self.lstm_outputs(state, count, time, [hidden; 2]);
        let steps = (LSTM_WORK / weights).max(1);
        for first in (0..time).step_by(steps) {
            let steps = steps.min(time - first);
            let p = [count, time, hidden, first, steps, s.reverse as usize, batch, weights / 4];
            let p = p.map(|v| v as u32).to_vec();
            self.run_into("lstm", lstm_source, raw(&out), &[raw(z), raw(&w)], p, [count as u32, 1, 1]);
        }
        Some(out)
    }

    /// Room for the outputs `[sequences, time, width]` and then the states h and c
    /// `[sequences, width]`, with the first states in their place.
    fn lstm_outputs(&self, state: [&Buf; 2], count: usize, time: usize, [hidden, width]: [usize; 2]) -> Buf {
        let mut out: Buf = Arc::new(self.alloc(count * width * (time + 2)));
        for (i, part) in state.into_iter().enumerate() {
            let offset = count * width * (time + i);
            let rows = View { offset, sizes: vec![count, hidden], strides: vec![width, 1] };
            assert!(self.write(&mut out, part, &rows));
        }
        out
    }

    /// A dispatch per step, which spreads the products over the GPU. Hidden units go in fours, with
    /// zeros up to a multiple of 4.
    fn lstm_steps(&self, z: &Buf, w: &Buf, state: [&Buf; 2], s: Sequence) -> Buf {
        let Sequence { batch, time, hidden, reverse, dirs } = s;
        let (count, blocks) = (batch * dirs, hidden.div_ceil(4));
        let width = 4 * blocks;
        let len = dirs * 4 * blocks * blocks * 4;
        let size = grid(len);
        let p = [size[0] as usize * GROUP, len, hidden, blocks].map(|v| v as u32).to_vec();
        let w = self.run("lstm_blocks", lstm_blocks, &[raw(w)], p, 4 * len, size);
        let mut out = self.lstm_outputs(state, count, time, [hidden, width]);
        let (each, padded) = (batch.min(STEP_BATCH), width != hidden);
        let teams = batch.div_ceil(each).next_power_of_two().min(STEP_TEAMS);
        let key = format!("lstm_step_{each}_{teams}{}", if padded { "_padded" } else { "" });
        let size = [blocks.div_ceil(STEP_SIDE / teams), batch.div_ceil(each * teams), dirs].map(|v| v as u32);
        for step in 0..time {
            let p = [count, time, hidden, blocks, step, reverse as usize, batch, len / dirs];
            let p = p.map(|v| v as u32).to_vec();
            self.run_into(&key, || lstm_step_source(each, teams, padded), raw(&out), &[raw(z), raw(&w)], p, size);
        }
        // The last h, which is also an output, goes with the last c.
        for d in 0..dirs {
            let at = if reverse != (d == 1) { 0 } else { time - 1 };
            let last = View {
                offset: (d * batch * time + at) * width,
                sizes: vec![batch, width],
                strides: vec![time * width, 1],
            };
            let last = self.gather(&out, &last);
            let len = batch * width;
            let to = View { offset: count * width * time + d * len, sizes: vec![len], strides: vec![1] };
            assert!(self.write(&mut out, &last, &to));
        }
        if padded {
            let rows = View { offset: 0, sizes: vec![count * (time + 2), hidden], strides: vec![width, 1] };
            return self.gather(&out, &rows);
        }
        out
    }
}

/// `p` after the length: hidden units and blocks of 4 of them. The weights of the recurrence, from
/// `[directions, gates, hidden, hidden]` to `[directions, gates, blocks, blocks, 4]` vectors of 4
/// rows, one for each column of a block.
fn lstm_blocks() -> String {
    let body = "let n = p[2]; let blocks = p[3];
let column = i / 4u % blocks * 4u + i % 4u; let row = i / 4u / blocks % blocks * 4u;
let gate = i / 4u / blocks / blocks;
var v = vec4<f32>();
if (column < n) { for (var j = 0u; j < min(4u, n - row); j++) { v[j] = a[(gate * n + row + j) * n + column]; } }
o[i] = v;";
    elementwise("vec4<f32>", &[("a", "f32")], body)
}

/// `p`: sequences, time, hidden, first step, steps, whether time runs backwards, sequences per
/// direction, vectors of weights per direction. The second direction runs the other way. `o` has the
/// outputs `[sequences, time, hidden]`, then the states h and c `[sequences, hidden]`.
fn lstm_header() -> String {
    header("f32", &[("z", "f32"), ("w", "vec4<f32>")]) + GATE_FN + TANH_FN
}

/// A workgroup runs a whole sequence, since a dispatch per step costs more than the step.
fn lstm_source() -> String {
    lstm_header()
        + &format!(
            "var<workgroup> h: array<f32, {LSTM_GROUP}>;
var<workgroup> gates: array<f32, {}>;
@compute @workgroup_size({LSTM_GROUP})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let time = p[1]; let n = p[2];
    let hs = (p[0] * time + id.x) * n + t;
    let cs = hs + p[0] * n;
    let rows = 4u * n;
    let first = id.x / p[6] * p[7];
    let back = (p[5] ^ (id.x / p[6])) == 1u;
    var c = 0.0;
    // Past the last unit h stays 0, as every workgroup variable starts.
    if (t < n) {{ c = o[cs]; h[t] = o[hs]; }}
    workgroupBarrier();
    for (var step = p[3]; step < p[3] + p[4]; step++) {{
        let at = id.x * time + select(step, time - 1u - step, back);
        for (var r = t; r < rows; r += {LSTM_GROUP}u) {{
            var acc = z[at * rows + r];
            for (var j = 0u; j < n; j += 4u) {{
                acc += dot(w[first + j * n + r], vec4<f32>(h[j], h[j + 1u], h[j + 2u], h[j + 3u]));
            }}
            gates[r] = acc;
        }}
        workgroupBarrier();
        if (t < n) {{
            c = gate(gates[n + t]) * c + gate(gates[t]) * th(gates[2u * n + t]);
            let y = th(c) * gate(gates[3u * n + t]);
            h[t] = y;
            o[at * n + t] = y;
        }}
        workgroupBarrier();
    }}
    if (t < n) {{ o[hs] = h[t]; o[cs] = c; }}
}}",
            4 * LSTM_ONE_GROUP[1]
        )
}

/// One step, with workgroups over blocks of units, sequences and directions. `p`: sequences, time,
/// hidden, blocks, step, whether time runs backwards, sequences per direction, vectors of weights per
/// direction. `o` is as in [`lstm_source`], in blocks of units; of the states the step updates only
/// c, since h is the output of the step before. The work items along x share the sums of all gates of
/// a block for `each` sequences, and then `each` of them finish one sequence. Those along y have
/// `teams` groups of sequences for the same block, and then the next block.
fn lstm_step_source(each: usize, teams: usize, padded: bool) -> String {
    let sums = each * 4;
    let pairs = |line: &dyn Fn(usize, usize) -> String| -> String { (0..sums).map(|e| line(e / 4, e % 4)).collect() };
    let mut s = header("vec4<f32>", &[("z", "f32"), ("w", "vec4<f32>")]) + GATE_FN + TANH_FN;
    s += &format!(
        "fn gates(x: vec4<f32>) -> vec4<f32> {{ return vec4<f32>(gate(x.x), gate(x.y), gate(x.z), gate(x.w)); }}
fn tanhs(x: vec4<f32>) -> vec4<f32> {{ return vec4<f32>(th(x.x), th(x.y), th(x.z), th(x.w)); }}
var<workgroup> part: array<vec4<f32>, {}>;
@compute @workgroup_size({STEP_SIDE}, {STEP_SIDE})
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_id) t: vec3<u32>) {{
    let time = p[1]; let n = p[2]; let blocks = p[3]; let step = p[4]; let batch = p[6];
    let back = (p[5] ^ id.z) == 1u;
    let now = select(step, time - 1u - step, back);
    let four = id.x * {}u + t.y / {teams}u;
    let first = (id.y * {teams}u + t.y % {teams}u) * {each}u;
",
        STEP_SIDE * STEP_SIDE * sums,
        STEP_SIDE / teams
    );
    s += &pairs(&|b, q| format!("    var r{b}{q} = vec4<f32>();\n"));
    s += "    if (four < blocks) {\n        let k = id.z * p[7] + four * blocks * 4u;\n";
    for b in 0..each {
        s += &format!(
            "        let s{b} = id.z * batch + min(first + {b}u, batch - 1u);
        var h{b} = (s{b} * time + select(now - 1u, now + 1u, back)) * blocks;
        if (step == 0u) {{ h{b} = (p[0] * time + s{b}) * blocks; }}\n"
        );
    }
    s += &format!("        for (var j = t.x; j < blocks; j += {STEP_SIDE}u) {{\n");
    if padded {
        s += "            let has = j * 4u + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(n);\n";
    }
    for b in 0..each {
        s += &if padded {
            format!("            let y{b} = select(vec4<f32>(), o[h{b} + j], has);\n")
        } else {
            format!("            let y{b} = o[h{b} + j];\n")
        };
    }
    for q in 0..4 {
        s += &format!("            let k{q} = k + ({q}u * blocks * blocks + j) * 4u;\n");
        for (i, lane) in ["xxxx", "yyyy", "zzzz", "wwww"].iter().enumerate() {
            s += &format!("            let w{q}{i} = w[k{q} + {i}u];\n");
            for b in 0..each {
                s += &format!("            r{b}{q} = fma(w{q}{i}, y{b}.{lane}, r{b}{q});\n");
            }
        }
    }
    s += "        }\n    }\n";
    let row = STEP_SIDE * sums;
    s += &pairs(&|b, q| format!("    part[t.y * {row}u + {}u + t.x] = r{b}{q};\n", (b * 4 + q) * STEP_SIDE));
    s += &format!(
        "    workgroupBarrier();
    if (four >= blocks || t.x >= {each}u || first + t.x >= batch) {{ return; }}
    let s = id.z * batch + first + t.x;
    let units = four * 4u + vec4<u32>(0u, 1u, 2u, 3u);
    var g: array<vec4<f32>, 4>;
    for (var q = 0u; q < 4u; q++) {{
        var acc = vec4<f32>();
        for (var l = 0u; l < {STEP_SIDE}u; l++) {{ acc += part[t.y * {row}u + (t.x * 4u + q) * {STEP_SIDE}u + l]; }}
        let at = ((s * time + now) * 4u + q) * n + units;
        g[q] = acc + {};
    }}
    let c = (p[0] * (time + 1u) + s) * blocks + four;
    let old = {};
    let next = gates(g[1]) * old + gates(g[0]) * tanhs(g[2]);
    o[c] = next;
    o[(s * time + now) * blocks + four] = tanhs(next) * gates(g[3]);
}}",
        if padded {
            "vec4<f32>(load(at.x, units.x < n), load(at.y, units.y < n), load(at.z, units.z < n), load(at.w, units.w < n))"
        } else {
            "vec4<f32>(z[at.x], z[at.y], z[at.z], z[at.w])"
        },
        if padded { "select(vec4<f32>(), o[c], units < vec4<u32>(n))" } else { "o[c]" }
    );
    if padded {
        s += "\nfn load(at: u32, has: bool) -> f32 { if (has) { return z[at]; } return 0.0; }";
    }
    s
}
