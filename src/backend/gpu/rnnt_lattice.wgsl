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
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) j: u32) {
    let g = id.x; let batch = p[0]; let time = p[1]; let rows = p[2]; let classes = p[3];
    let keep = p[5] != 0u;
    let steps = b[g]; let labels = b[batch + g]; let last = steps + labels;
    var label = p[4];
    if (j < labels) { label = b[2u * batch + g * (rows - 1u) + j]; }
    let line = rows * classes; let own = g * time * rows + j; let x0 = own * classes;
    let d = batch + own * 2u;
    let states = (batch + 1u) / 2u * 2u + (batch * time * rows + own) * 2u;
    var vb: array<f32, 8>; var vl: array<f32, 8>;
    var stay = select(NONE, ONE, j == 0u);
    give[j] = NONE;
    workgroupBarrier();
    for (var d0 = 0u; d0 < last; d0 += 8u) {
        for (var e = 0u; e < 8u; e++) {
            if (d0 + e >= j && d0 + e - j < steps && j <= labels) {
                vb[e] = a[x0 + (d0 + e - j) * line + p[4]]; vl[e] = a[x0 + (d0 + e - j) * line + label];
            }
        }
        for (var e = 0u; e < 8u; e++) {
            let at = d0 + e;
            if (at < last) {
                var next = NONE;
                if (at >= j && at - j < steps && j <= labels) {
                    var here = stay;
                    if (j > 0u) { here = plus(stay, give[(at & 1u) * 256u + j - 1u]); }
                    if (keep) {
                        let to = states + (at - j) * rows * 2u;
                        o[to] = bitcast<u32>(here.x); o[to + 1u] = bitcast<u32>(here.y);
                    }
                    stay = times(here, wide(vb[e]));
                    if (j < labels) { next = times(here, wide(vl[e])); }
                }
                give[(1u - (at & 1u)) * 256u + j] = next;
                workgroupBarrier();
            }
        }
    }
    give[j] = stay;
    workgroupBarrier();
    let total = give[labels];
    workgroupBarrier();
    if (j == 0u) { o[g] = loss(total); }
    if (!keep) { return; }
    let flat_ = total.y < -5e36 || total.y > 5e36;
    let fill = select(0u, 0x7fc00000u, flat_);
    if (j < rows) {
        for (var t = select(steps, 0u, flat_ || j > labels); t < time; t++) {
            o[d + t * rows * 2u] = fill; o[d + t * rows * 2u + 1u] = fill;
        }
    }
    // All of the group agrees on `flat_`, but the compiler wants to see it.
    if (j == 0u) { done = u32(flat_); }
    let end = select((last + 7u) / 8u * 8u, 0u, workgroupUniformLoad(&done) != 0u);
    var down = select(NONE, ONE, j == labels);
    give[(last & 1u) * 256u + j] = NONE;
    workgroupBarrier();
    for (var top = end; top > 0u; top -= 8u) {
        let d0 = top - 8u;
        var kept: array<vec2<f32>, 8>;
        for (var e = 0u; e < 8u; e++) {
            if (d0 + e >= j && d0 + e - j < steps && j <= labels) {
                let t = d0 + e - j;
                vb[e] = a[x0 + t * line + p[4]]; vl[e] = a[x0 + t * line + label];
                kept[e] = bitcast<vec2<f32>>(vec2<u32>(o[states + t * rows * 2u], o[states + t * rows * 2u + 1u]));
            }
        }
        for (var u = 0u; u < 8u; u++) {
            let e = 7u - u; let at = d0 + e;
            if (at < last) {
                var mine = NONE;
                if (at >= j && at - j < steps && j <= labels) {
                    var next = NONE;
                    down = times(down, wide(vb[e]));
                    if (j < labels) { next = times(give[(1u - (at & 1u)) * 256u + j + 1u], wide(vl[e])); }
                    let to = d + (at - j) * rows * 2u;
                    o[to] = bitcast<u32>(-share(kept[e], down, total));
                    o[to + 1u] = bitcast<u32>(-share(kept[e], next, total));
                    down = plus(down, next);
                    mine = down;
                }
                give[(at & 1u) * 256u + j] = mine;
                workgroupBarrier();
            }
        }
    }
}
