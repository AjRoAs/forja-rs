// The probabilities of `native/lattice.c`, m * 2^k in a vec2, and the same two kernels.
const NONE = vec2<f32>(0.0, -1e37);
const ONE = vec2<f32>(1.0, 0.0);
const BROKEN = vec2<f32>(1.0, 1e38);
fn even(m: f32, k: f32) -> vec2<f32> {
    if (m > 1.41421356) { return vec2<f32>(m * 0.5, k + 1.0); }
    if (m < 0.70710678) { return vec2<f32>(m * 2.0, k - 1.0); }
    return vec2<f32>(m, k);
}
fn times(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let k = a.y + b.y;
    if (k > 5e36) { return BROKEN; }
    if (k < -5e36) { return NONE; }
    return even(a.x * b.x, k);
}
fn plus(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    let swap = x.y < y.y;
    let a = select(x, y, swap); let b = select(y, x, swap);
    let d = a.y - b.y;
    if (d > 30.0 || a.y < -5e36) { return a; }
    return even(a.x + b.x * bitcast<f32>((127u - u32(d)) << 23u), a.y);
}
fn wide(v: f32) -> vec2<f32> {
    if ((bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u || v > 1e30) { return BROKEN; }
    if (v < -1e30) { return NONE; }
    let k = floor(v * 1.44269504 + 0.5);
    if (abs(v) > 8e6) { return vec2<f32>(1.0, k); }
    let x = fma(k, -1.42860677e-6, fma(k, -0.693145752, v));
    var y = fma(1.98756915e-4, x, 1.39819995e-3);
    y = fma(y, x, 8.33345191e-3);
    y = fma(y, x, 4.16657959e-2);
    y = fma(y, x, 1.66666665e-1);
    y = fma(y, x, 0.5);
    return even(fma(y * x, x, x) + 1.0, k);
}
fn share(a: vec2<f32>, b: vec2<f32>, total: vec2<f32>) -> f32 {
    let k = a.y + b.y - total.y;
    if (k < -120.0) { return 0.0; }
    return dv(a.x * b.x, total.x) * bitcast<f32>(u32(127 + i32(min(k, 2.0))) << 23u);
}
fn loss(total: vec2<f32>) -> u32 {
    if (total.y > 5e36) { return 0x7fc00000u; }
    if (total.y < -5e36) { return 0x7f800000u; }
    return bitcast<u32>(-fma(total.y, 0.693145752, fma(total.y, 1.42860677e-6, ln(total.x))));
}
var<workgroup> done: u32;
var<workgroup> give: array<vec2<f32>, 512>;
var<workgroup> red: array<f32, 2048>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) j: u32) {
    let g = id.x; let batch = p[0]; let time = p[1]; let rows = p[3];
    let keep = p[5] != 0u;
    let steps = b[g]; let labels = b[batch + g];
    let own = 2u * batch + g * (rows - 1u);
    var label = 0u;
    if (j < labels) { label = b[own + j]; }
    var skip = false;
    if (j > 0u && j < labels) { skip = label != b[own + j - 1u]; }
    let d = batch + g * rows * time;
    let states = (batch * (1u + rows * time) + 3u) / 4u * 4u + g * rows * time * 4u;
    let line = batch * p[2]; let x0 = g * p[2];
    var vb: array<f32, 8>; var vl: array<f32, 8>;
    var s = select(NONE, ONE, j == 0u); var l = NONE;
    give[j] = NONE;
    workgroupBarrier();
    for (var t0 = 0u; t0 < steps; t0 += 8u) {
        for (var e = 0u; e < 8u; e++) {
            if (t0 + e < steps && j <= labels) {
                vb[e] = a[x0 + (t0 + e) * line + p[4]]; vl[e] = a[x0 + (t0 + e) * line + label];
            }
        }
        for (var e = 0u; e < 8u; e++) {
            let t = t0 + e;
            if (t < steps) {
                var left = NONE;
                if (j > 0u) { left = give[(t & 1u) * 256u + j - 1u]; }
                var both = plus(l, s);
                if (skip) { both = plus(both, left); }
                if (j <= labels) { s = times(plus(s, left), wide(vb[e])); }
                if (j < labels) { l = times(both, wide(vl[e])); }
                give[(1u - (t & 1u)) * 256u + j] = l;
                if (keep && j <= labels) {
                    let to = states + (t * rows + j) * 4u;
                    o[to] = bitcast<u32>(s.x); o[to + 1u] = bitcast<u32>(s.y);
                    o[to + 2u] = bitcast<u32>(l.x); o[to + 3u] = bitcast<u32>(l.y);
                }
                workgroupBarrier();
            }
        }
    }
    give[j] = s; give[256u + j] = l;
    workgroupBarrier();
    var total = give[labels];
    if (labels > 0u) { total = plus(total, give[256u + labels - 1u]); }
    workgroupBarrier();
    let endless = total.y < -5e36; let zero = endless && p[6] != 0u; let flat_ = endless || total.y > 5e36;
    if (j == 0u) { o[g] = select(loss(total), 0u, zero); }
    if (!keep) { return; }
    let fill = select(0u, 0x7fc00000u, flat_ && !zero);
    for (var t = j; t < time; t += 256u) { if (flat_ || t >= steps) { o[d + t] = fill; } }
    if (j + 1u < rows) {
        for (var t = select(steps, 0u, flat_ || j >= labels); t < time; t++) { o[d + (j + 1u) * time + t] = fill; }
    }
    // All of the group agrees on `flat_`, but the compiler wants to see it.
    if (j == 0u) { done = u32(flat_); }
    let end = select((steps + 7u) / 8u * 8u, 0u, workgroupUniformLoad(&done) != 0u);
    s = select(NONE, ONE, j == labels); l = select(NONE, ONE, j + 1u == labels);
    for (var top = end; top > 0u; top -= 8u) {
        let t0 = top - 8u;
        var kept: array<vec4<f32>, 8>;
        for (var e = 0u; e < 8u; e++) {
            if (t0 + e < steps && j <= labels) {
                vb[e] = a[x0 + (t0 + e) * line + p[4]]; vl[e] = a[x0 + (t0 + e) * line + label];
                let at = states + ((t0 + e) * rows + j) * 4u;
                kept[e] = bitcast<vec4<f32>>(vec4<u32>(o[at], o[at + 1u], o[at + 2u], o[at + 3u]));
            }
        }
        for (var u = 0u; u < 8u; u++) {
            let e = 7u - u; let t = t0 + e;
            var part = 0.0;
            if (t < steps) {
                var nb = NONE; var nl = NONE;
                if (j <= labels) { part = share(kept[e].xy, s, total); nb = times(s, wide(vb[e])); }
                if (j < labels) {
                    o[d + (j + 1u) * time + t] = bitcast<u32>(-share(kept[e].zw, l, total));
                    nl = times(l, wide(vl[e]));
                }
                give[(t & 1u) * 256u + j] = select(nb, plus(nb, nl), skip);
                workgroupBarrier();
                var right = NONE;
                if (j < labels) { right = give[(t & 1u) * 256u + j + 1u]; }
                s = plus(nb, nl);
                if (j < labels) { l = plus(nl, right); }
            }
            red[e * 256u + j] = part;
        }
        workgroupBarrier();
        let row = j / 32u; let n = j % 32u;
        var sum = 0.0;
        for (var e = 0u; e < 8u; e++) { sum += red[j * 8u + e]; }
        workgroupBarrier();
        red[row * 256u + n] = sum;
        workgroupBarrier();
        if (n == 0u && t0 + row < steps) {
            sum = 0.0;
            for (var e = 0u; e < 32u; e++) { sum += red[row * 256u + e]; }
            o[d + t0 + row] = bitcast<u32>(-sum);
        }
        workgroupBarrier();
    }
}
