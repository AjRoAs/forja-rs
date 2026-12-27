// The probabilities of `native/lattice.c`, m * 2^k in a vec2, and the same two kernels.
const NONE = vec2<f32>(0.0, -1e37);
const ONE = vec2<f32>(1.0, 0.0);
const BROKEN = vec2<f32>(1.0, 1e38);
fn times(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let m = a.x * b.x; let k = a.y + b.y;
    let bits = bitcast<u32>(m);
    let w = vec2<f32>(bitcast<f32>((bits & 0x7fffffu) | 0x3f800000u), k + f32(i32(bits >> 23u) - 127));
    return select(select(w, NONE, m == 0.0 || k < -5e36), BROKEN, k > 5e36);
}
fn down_by(d: f32) -> f32 { return bitcast<f32>((127u - u32(min(d, 126.0))) << 23u); }
fn plus(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let k = max(a.y, b.y);
    return vec2<f32>(fma(a.x, down_by(k - a.y), b.x * down_by(k - b.y)), k);
}
fn wide(v: f32) -> vec2<f32> {
    let broken = (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u || v > 1e30;
    let k = floor(v * 1.44269504 + 0.5);
    let x = fma(k, -1.42860677e-6, fma(k, -0.693145752, v));
    var y = fma(1.98756915e-4, x, 1.39819995e-3);
    y = fma(y, x, 8.33345191e-3);
    y = fma(y, x, 4.16657959e-2);
    y = fma(y, x, 1.66666665e-1);
    y = fma(y, x, 0.5);
    y = fma(y * x, x, x) + 1.0;
    return select(select(vec2<f32>(select(y, 1.0, abs(v) > 8e6), k), NONE, v < -1e30), BROKEN, broken);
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
    let blank = p[4]; let past = max(j, 1u) - 1u; let own_row = j <= labels;
    var stay = select(NONE, ONE, j == 0u);
    give[j] = NONE;
    workgroupBarrier();
    for (var d0 = 0u; d0 < last; d0 += 8u) {
        //each
        let in_E = d0 + _Eu >= j && d0 + _Eu - j < steps && own_row; let step_E = select(0u, d0 + _Eu - j, in_E);
        let at_E = select(0u, x0 + step_E * line, in_E); let vb_E = a[at_E + blank]; let vl_E = a[at_E + label];
        //end
        //each
        let pb_E = wide(vb_E); let pl_E = wide(vl_E);
        //end
        //each
        if (d0 + _Eu < last) {
            let at = d0 + _Eu;
            let here = plus(stay, select(NONE, give[(at & 1u) * 256u + past], j > 0u));
            if (keep && in_E) {
                let to = states + step_E * rows * 2u;
                o[to] = bitcast<u32>(here.x); o[to + 1u] = bitcast<u32>(here.y);
            }
            stay = select(stay, times(here, pb_E), in_E);
            give[(1u - (at & 1u)) * 256u + j] = select(NONE, times(here, pl_E), in_E && j < labels);
            workgroupBarrier();
        }
        //end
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
        //each
        let in_E = d0 + _Eu >= j && d0 + _Eu - j < steps && own_row; let step_E = select(0u, d0 + _Eu - j, in_E);
        let at_E = select(0u, x0 + step_E * line, in_E); let vb_E = a[at_E + blank]; let vl_E = a[at_E + label];
        let from_E = select(0u, states + step_E * rows * 2u, in_E); let raw_E = vec2<u32>(o[from_E], o[from_E + 1u]);
        //end
        //each
        let kept_E = bitcast<vec2<f32>>(raw_E); let pb_E = wide(vb_E); let pl_E = wide(vl_E);
        //end
        //back
        if (d0 + _Eu < last) {
            let at = d0 + _Eu;
            let below = give[(1u - (at & 1u)) * 256u + min(j + 1u, 255u)];
            var mine = NONE;
            if (in_E) {
                down = times(down, pb_E);
                let next = select(NONE, times(below, pl_E), j < labels);
                let to = d + step_E * rows * 2u;
                o[to] = bitcast<u32>(-share(kept_E, down, total));
                o[to + 1u] = bitcast<u32>(-share(kept_E, next, total));
                down = plus(down, next);
                mine = down;
            }
            give[(at & 1u) * 256u + j] = mine;
            workgroupBarrier();
        }
        //end
    }
}
