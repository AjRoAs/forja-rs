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
    let blank = p[4]; let past = max(j, 1u) - 1u;
    var s = select(NONE, ONE, j == 0u); var l = NONE;
    give[j] = NONE;
    workgroupBarrier();
    for (var t0 = 0u; t0 < steps; t0 += 8u) {
        //each
        let in_E = t0 + _Eu < steps && j <= labels; let at_E = x0 + select(0u, t0 + _Eu, in_E) * line;
        let vb_E = a[at_E + blank]; let vl_E = a[at_E + label];
        //end
        //each
        let pb_E = wide(vb_E); let pl_E = wide(vl_E);
        //end
        //each
        if (t0 + _Eu < steps) {
            let t = t0 + _Eu;
            let left = select(NONE, give[(t & 1u) * 256u + past], j > 0u);
            let both = plus(plus(l, s), select(NONE, left, skip));
            s = select(NONE, times(plus(s, left), pb_E), j <= labels);
            l = select(NONE, times(both, pl_E), j < labels);
            give[(1u - (t & 1u)) * 256u + j] = l;
            if (keep && j <= labels) {
                let to = states + (t * rows + j) * 4u;
                o[to] = bitcast<u32>(s.x); o[to + 1u] = bitcast<u32>(s.y);
                o[to + 2u] = bitcast<u32>(l.x); o[to + 3u] = bitcast<u32>(l.y);
            }
            workgroupBarrier();
        }
        //end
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
        //each
        let in_E = t0 + _Eu < steps && j <= labels; let step_E = select(0u, t0 + _Eu, in_E);
        let vb_E = a[x0 + step_E * line + blank]; let vl_E = a[x0 + step_E * line + label];
        let from_E = states + (step_E * rows + min(j, labels)) * 4u;
        let raw_E = vec4<u32>(o[from_E], o[from_E + 1u], o[from_E + 2u], o[from_E + 3u]);
        //end
        //each
        let kept_E = select(NONE.xyxy, bitcast<vec4<f32>>(raw_E), in_E); let pb_E = wide(vb_E); let pl_E = wide(vl_E);
        //end
        //back
        {
            var part = 0.0;
            if (t0 + _Eu < steps) {
                let t = t0 + _Eu;
                part = share(kept_E.xy, s, total);
                if (j < labels) { o[d + (j + 1u) * time + t] = bitcast<u32>(-share(kept_E.zw, l, total)); }
                let nb = select(NONE, times(s, pb_E), j <= labels);
                let nl = select(NONE, times(l, pl_E), j < labels);
                give[(t & 1u) * 256u + j] = plus(nb, select(NONE, nl, skip));
                workgroupBarrier();
                let right = select(NONE, give[(t & 1u) * 256u + min(j + 1u, 255u)], j < labels);
                s = plus(nb, nl);
                l = select(NONE, plus(nl, right), j < labels);
            }
            red[_Eu * 256u + j] = part;
        }
        //end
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
