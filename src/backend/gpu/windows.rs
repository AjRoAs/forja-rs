//! The kernels of `backend/window.rs` that take another form here than an item for each result: an item
//! of a maximum gives several lines, which share what they read, and others have two results or take
//! several launches.

use super::*;

/// Lines of the result that an item of [`peaks`] gives, one above the other.
const LINES: usize = 4;
/// Most values of a window for a single pass over both axes. Longer ones go down and then across.
const WHOLE: usize = 36;

/// The largest values of windows with stride 1 down. The parameters of `window_max` from `p[2]` on:
/// h, w, kh, kw, sh, sw, dh, dw, top, left, lh, lw. Before the image positions wrap around to large ones.
const PEAKS: &str = "let h = p[2]; let w = p[3]; let kh = p[4]; let lh = p[12]; let lw = p[13]; let blocks = p[14];
let x0 = i % lw * p[7] - p[11]; let y = i / lw % blocks * 4u; let plane = i / lw / blocks;
let base = plane * h * w; let line = vec4<u32>(0u, 1u, 2u, 3u);
// Chrome takes no infinity that it can compute itself.
var r = vec4<f32>(bitcast<f32>(p[15]));
for (var u = 0u; u < kh + 3u; u++) {
    let yy = y + u - p[10];
    if (yy >= h) { continue; }
    var m = bitcast<f32>(p[15]);
    for (var v = 0u; v < p[5]; v++) {
        let xx = x0 + v * p[9];
        if (xx < w) { m = mx(a[base + yy * w + xx], m); }
    }
    // Line q reads from its own row on.
    let sees = (vec4<u32>(u) >= line) & (vec4<u32>(u) < line + kh);
    if (is_nan(m)) { r = select(r, vec4<f32>(m), sees); }
    else { r = select(r, vec4<f32>(m), sees & ((r < vec4<f32>(m)) & !nans(r))); }
}
for (var q = 0u; q < min(4u, lh - y); q++) { o[(plane * lh + y + q) * lw + i % lw] = r[q]; }";

const NANS: &str = "fn nans(x: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(x) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u); }\n";

/// `window_sample` and `window_weighed` for 4 channels, which share the place of the point. `p[2]` on: h, w,
/// channels, points, blocks of channels. The points of a grid go one channel at a time instead: anywhere in
/// the image, they read a single plane faster (0.94 ms against 1.11 for 8x32x256x256 on an RTX 5060 Ti).
const POINTS: &str = "let h = p[2]; let w = p[3]; let n = p[5];
let image = i / n / p[6]; let first = i / n % p[6] * 4u; let q = image * n + i % n;
let y = b[q]; let x = c[q];
let far = min(4u, p[4] - first);
let has = y > -1.0 && y < f32(h) && x > -1.0 && x < f32(w);
let fy = floor(y); let fx = floor(x); let ty = y - fy; let tx = x - fx;
let y0 = select(0, i32(fy), has); let x0 = select(0, i32(fx), has);
let up = has && y0 >= 0; let down = has && y0 + 1 < i32(h); let left = x0 >= 0; let right = x0 + 1 < i32(w);
let s00 = (1.0 - ty) * (1.0 - tx); let s01 = (1.0 - ty) * tx; let s10 = ty * (1.0 - tx); let s11 = ty * tx;
for (var j = 0u; j < far; j++) {
    let plane = image * p[4] + first + j;
    let at = i32(plane * h * w) + y0 * i32(w) + x0;
    var sum = 0.0;
    if (up && left) { sum += a[at] * s00; }
    if (up && right) { sum += a[at + 1] * s01; }
    if (down && left) { sum += a[at + i32(w)] * s10; }
    if (down && right) { sum += a[at + i32(w) + 1] * s11; }
    o[plane * n + i % n] = sumWEIGHT;
}";

/// `window_rois`, with its parameters from `p[2]` on and the places as in `window_boxes`. An item for each
/// channel: four that share the places take a sixth longer. All boxes of a channel go before the next one,
/// because a plane stays in the cache of the GPU and all channels of an image do not: 0.16 ms against 0.21.
const ROIS: &str = "let c = p[3]; let h = p[4]; let w = p[5]; let ph = p[6]; let pw = p[7]; let each = p[8];
let bin = i % (ph * pw); let rest = i / (ph * pw);
let boxes = p[1] / (ph * pw * c); let r = rest % boxes; let ch = rest / boxes;
let image = select(0u, p[11u + r], p[11u + r] < p[2]);
let scale = bitcast<f32>(p[9]); let shift = bitcast<f32>(p[10]);
let left = b[4u * r] * scale - shift; let top = b[4u * r + 1u] * scale - shift;
var bh = b[4u * r + 3u] * scale - shift - top; var bw = b[4u * r + 2u] * scale - shift - left;
if (shift == 0.0) { bh = max(bh, 1.0); bw = max(bw, 1.0); }
bh /= f32(ph); bw /= f32(pw);
let base = (image * c + ch) * h * w;
var sum = 0.0;
for (var u = 0u; u < each; u++) {
    var y = top + f32(bin / pw) * bh + (f32(u) + 0.5) * bh / f32(each);
    if (!(y >= -1.0 && y <= f32(h))) { continue; }
    y = max(y, 0.0);
    var y0 = u32(y); var dy = w; var ty = y - f32(y0);
    if (y0 >= h - 1u) { y0 = h - 1u; dy = 0u; ty = 0.0; }
    for (var v = 0u; v < each; v++) {
        var x = left + f32(bin % pw) * bw + (f32(v) + 0.5) * bw / f32(each);
        if (!(x >= -1.0 && x <= f32(w))) { continue; }
        x = max(x, 0.0);
        var x0 = u32(x); var dx = 1u; var tx = x - f32(x0);
        if (x0 >= w - 1u) { x0 = w - 1u; dx = 0u; tx = 0.0; }
        let at = base + y0 * w + x0;
        sum += a[at] * ((1.0 - ty) * (1.0 - tx)) + a[at + dx] * ((1.0 - ty) * tx)
             + a[at + dy] * (ty * (1.0 - tx)) + a[at + dy + dx] * (ty * tx);
    }
}
o[(r * c + ch) * ph * pw + bin] = sum / f32(each * each);";

/// `[places, values]` straight to `o`, and a bit in `seen` for every place: its last word is not 0 after
/// two values on the same one. `p[2]`: places of a line that are given, of a line, words of the bits.
const PLACE: &str = "let k = i / p[2] * p[3] + min(u32(max(at[i], 0)), p[3] - 1u);
o[k] = v[i];
let bit = 1u << (k % 32u);
if ((atomicOr(&seen[k / 32u], bit) & bit) != 0u) { atomicStore(&seen[p[4]], 1u); }";

/// After [`PLACE`], if a place was taken twice: the words of `o` to 0, the largest `i + 1` of each place,
/// and then its value. Otherwise they end at once, and take so few items that it costs nothing.
const AGAIN: [&str; 3] = [
    "for (var k = i * RUN; k < min((i + 1u) * RUN, p[5]); k++) { atomicStore(&o[k], 0u); }",
    "for (var j = i * RUN; j < min((i + 1u) * RUN, p[5]); j++) {
    atomicMax(&o[j / p[2] * p[3] + min(u32(max(at[j], 0)), p[3] - 1u)], j + 1u);
}",
    "for (var k = i * RUN; k < min((i + 1u) * RUN, p[5]); k++) {
    let j = atomicLoad(&o[k]);
    if (j != 0u) { atomicStore(&o[k], v[j - 1u]); }
}",
];
/// Channels that an item of `window_untap` adds up: they share the taps of a pixel.
const UNTAP: usize = 8;
/// Words that an item of [`AGAIN`] goes through.
const RUN: usize = 32;

/// A shader over the read and write buffer `o` and `bufs`, for the items of [`grid`].
fn shader(out: &str, bufs: &[(&str, &str, &str)], functions: &str, body: &str) -> String {
    let mut s = header(out, &[]);
    for (k, (access, name, ty)) in bufs.iter().enumerate() {
        s += &format!("@group(0) @binding({}) var<storage, {access}> {name}: array<{ty}>;\n", k + 2);
    }
    s + functions
        + &format!(
            "@compute @workgroup_size({GROUP})\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {{\nlet i = g.x + g.y * p[0];\n{LEAVE}{body}\n}}"
        )
}

impl Gpu {
    /// The kernels of `window.rs` that go another way here, or `None`.
    pub(super) fn windows(&self, k: &Kernel, inputs: &[&Buf], params: &[u32], len: usize) -> Option<Buf> {
        match (&*k.name, inputs) {
            ("window_max", &[x]) if k.wgsl.is_some() => self.window_peaks(x, params.try_into().ok()?, len),
            ("window_sample" | "window_weighed", _) if k.wgsl.is_some() && len > 0 => {
                Some(self.window_points(&k.name, inputs, params, len))
            }
            ("window_rois", &[a, boxes]) => {
                let size = grid_in(WIDE_GROUP, len);
                let mut v = vec![size[0] * WIDE_GROUP as u32, len as u32];
                v.extend(params);
                let source = || elementwise_in(WIDE_GROUP, "f32", &[("a", "f32"), ("b", "f32")], ROIS);
                Some(self.run("window_rois", source, &[raw(a), raw(boxes)], v, len, size))
            }
            ("window_untap", &[g, groups, shares]) => {
                let each = UNTAP;
                let c = params[1] as usize;
                let items = len / c * c.div_ceil(each);
                let size = grid(items);
                let mut v = vec![size[0] * GROUP as u32, items as u32];
                v.extend(params);
                let source = || {
                    let all = |f: &dyn Fn(usize) -> String| (0..each).map(f).collect::<String>();
                    let body = format!(
                        "let area = p[2]; let c = p[3]; let points = p[4];
let blocks = (c + {}u) / {each}u; let block = i / area; let image = block / blocks;
let first = block % blocks * {each}u; let row = image * area + i % area;
let line = (image * c + first) * points;
// Past the last channel they repeat the first one, and are not written.
{}{}let end = min(groups[row + 1u], p[7]);
for (var j = groups[row]; j < end; j++) {{
    let tap = groups[p[6] + 1u + j]; let share = shares[tap]; let at = line + tap % p[5] % points;
{}}}
let to = (image * c + first) * area + i % area;
{}",
                        each - 1,
                        all(&|q| format!("let next{q} = select(0u, {q}u, first + {q}u < c);\n")),
                        all(&|q| format!("var sum{q} = 0.0;\n")),
                        all(&|q| format!("    sum{q} += grad[at + next{q} * points] * share;\n")),
                        all(&|q| format!("if (first + {q}u < c) {{ o[to + {q}u * area] = sum{q}; }}\n")),
                    );
                    elementwise("f32", &[("grad", "f32"), ("groups", "u32"), ("shares", "f32")], &body)
                };
                Some(self.run("window_untap", source, &[raw(g), raw(groups), raw(shares)], v, len, size))
            }
            ("window_unpool", &[at, v]) => Some(self.window_unpool([at, v], params.try_into().ok()?, len)),
            _ => None,
        }
    }

    fn window_peaks(&self, x: &Buf, p: [u32; 12], len: usize) -> Option<Buf> {
        let [h, w, kh, kw, sh, sw, dh, dw, top, left, lh, lw] = p;
        let whole = (kh * kw) as usize <= WHOLE;
        if sh != 1 || dh != 1 || kh == 1 || len == 0 {
            return None;
        }
        let (kw, across, left_now, dw_now) = if whole { (kw, lw, left, dw) } else { (1, w, 0, 1) };
        let sw_now = if whole { sw } else { 1 };
        let lines = len / lw as usize * across as usize;
        let blocks = (lh as usize).div_ceil(LINES);
        let items = lines / lh as usize * blocks;
        let size = grid(items);
        let mut v = vec![size[0] * GROUP as u32, items as u32];
        v.extend([h, w, kh, kw, sh, sw_now, dh, dw_now, top, left_now, lh, across]);
        v.extend([blocks as u32, f32::NEG_INFINITY.to_bits()]);
        let source = || elementwise("f32", &[("a", "f32")], PEAKS) + NAN_FN + NANS;
        let y = self.run("window_peaks", source, &[raw(x)], v, lines, size);
        if whole {
            return Some(y);
        }
        let rest = [lh, w, 1, p[3], 1, sw, 1, dw, 0, left, lh, lw];
        self.custom(crate::backend::window::max(), &[&y], &rest, len)
    }

    fn window_points(&self, name: &str, inputs: &[&Buf], params: &[u32], len: usize) -> Buf {
        let (c, n) = (params[2] as usize, params[3] as usize);
        let blocks = c.div_ceil(4);
        let items = len / c * blocks;
        let size = grid(items);
        let mut v = vec![size[0] * GROUP as u32, items as u32];
        v.extend(&params[..4]);
        v.push(blocks as u32);
        debug_assert!(len.is_multiple_of(c * n));
        let source = || {
            let names = ["a", "b", "c", "d"];
            let decl: Vec<_> = names.iter().take(inputs.len()).map(|&name| (name, "f32")).collect();
            let weight = if name == "window_weighed" { " * d[q]" } else { "" };
            elementwise("f32", &decl, &POINTS.replace("WEIGHT", weight))
        };
        let bufs: Vec<&wgpu::Buffer> = inputs.iter().map(|b| raw(b)).collect();
        self.run(&format!("{name}_fours"), source, &bufs, v, len, size)
    }

    /// The values go straight to their places, which only gives the last one of each if none repeats.
    /// Nothing is read to find out, because browsers cannot wait for it.
    fn window_unpool(&self, [at, v]: [&Buf; 2], [n, plane]: [u32; 2], len: usize) -> Buf {
        let count = len / plane as usize * n as usize;
        let words = len.div_ceil(32);
        let clear = |len: usize| {
            let size = grid_in(WIDE_GROUP, len);
            let source = || elementwise_in(WIDE_GROUP, "u32", &[], "o[i] = 0u;");
            self.run("clear_wide", source, &[], vec![size[0] * WIDE_GROUP as u32, len as u32], len, size)
        };
        let (out, seen) = (clear(len), clear(words + 1));
        let run = |key: &str, items: usize, last: usize, inputs: &[&wgpu::Buffer], source: &dyn Fn() -> String| {
            let size = grid(items);
            let p = vec![size[0] * GROUP as u32, items as u32, n, plane, words as u32, last as u32];
            self.run_into(key, source, raw(&out), inputs, p, size);
        };
        run("window_place", count, 0, &[raw(&seen), raw(at), raw(v)], &|| {
            let bufs = [("read_write", "seen", "atomic<u32>"), ("read", "at", "i32"), ("read", "v", "u32")];
            shader("u32", &bufs, "", PLACE)
        });
        // What each step goes through, and what it reads besides `seen`.
        let steps = [(len, None), (count, Some((at, ("read", "at", "i32")))), (len, Some((v, ("read", "v", "u32"))))];
        for (step, (all, other)) in steps.into_iter().enumerate() {
            let bufs: Vec<_> = std::iter::once(raw(&seen)).chain(other.map(|o| raw(o.0))).collect();
            run(&format!("window_again_{step}"), all.div_ceil(RUN), all, &bufs, &|| {
                let names: Vec<_> = std::iter::once(("read", "seen", "u32")).chain(other.map(|o| o.1)).collect();
                let body = AGAIN[step].replace("RUN", &format!("{RUN}u"));
                shader("atomic<u32>", &names, "", &format!("if (seen[p[4]] == 0u) {{ return; }}\n{body}"))
            });
        }
        out
    }

    /// [`Backend::max_positions`].
    pub(super) fn window_both(&self, a: &Buf, windows: &[u32; 12], len: usize) -> Option<[Buf; 2]> {
        let w = crate::backend::window::arg().wgsl.as_ref()?;
        let at: Buf = Arc::new(self.alloc(len));
        let size = grid(len);
        let mut p = vec![size[0] * GROUP as u32, len as u32];
        p.extend(windows);
        let source = || {
            let functions = format!("fn param(k: u32) -> u32 {{ return p[2u + k]; }}\n{}\n", w.functions);
            let bufs = [("read", "a", "f32"), ("read_write", "place", "u32")];
            shader("f32", &bufs, &functions, &w.body.replace("o[i] = at;", "o[i] = m; place[i] = at;"))
        };
        let values = self.run("window_both", source, &[raw(a), raw(&at)], p, len, size);
        Some([values, at])
    }
}
