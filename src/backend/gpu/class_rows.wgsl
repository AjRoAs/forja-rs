// `class_rows` of native/class_rows.c. p: groups along x, and then its parameters.
var<workgroup> part: array<vec4<f32>, 64>;
fn log_1p(y: f32) -> f32 {
    if (y > 0.25) { return ln(1.0 + y); }
    let s = dv(y, 2.0 + y); let z = s * s;
    return 2.0 * s * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z / 9.0))));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let rows = p[1]; let n = p[2]; let s = bitcast<f32>(p[3]); let flags = p[4];
    // A group past the last row computes it again and writes nothing.
    let g = min(id.x + id.y * p[0], rows - 1u);
    let first = g * n;
    let soft = (flags & 8u) != 0u; let weighted = (flags & 1u) != 0u; let far = soft || s > 0.0;
    let even = s / f32(n);
    var m = a[first];
    for (var j = t; j < n; j += 64u) { m = max(m, a[first + j]); }
    part[t] = vec4<f32>(m, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t].x = max(part[t].x, part[t + h].x); }
        workgroupBarrier();
    }
    m = part[0].x;
    workgroupBarrier();
    var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var j = t; j < n; j += 64u) {
        let x = a[first + j];
        if (x == m) { v.y += 1.0; } else { v.x += exp(x - m); }
        if (far) {
            var q = 1.0;
            if (soft) { q = bitcast<f32>(b[first + j]) * (1.0 - s) + even; } else if (weighted) { q = c[j]; }
            if (q != 0.0) { v.z += q * (m - x); }
            v.w += q;
        }
    }
    part[t] = v;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t] += part[t + h]; }
        workgroupBarrier();
    }
    if (t != 0u || id.x + id.y * p[0] >= rows) { return; }
    v = part[0];
    let lift = log_1p(v.x + (v.y - 1.0));
    var loss = 0.0; var total = 0.0;
    if (soft) {
        total = v.w;
        loss = v.z + total * lift;
    } else {
        let own = b[g];
        if ((p[5] > 0u && own == p[6]) || (p[5] > 1u && own == p[7])) {
            o[g] = 0.0; o[rows + g] = 0.0; o[2u * rows + g] = 0.0;
            return;
        }
        if (own < n) {
            total = 1.0 - s;
            if (weighted) { total *= c[own]; }
            loss = total * ((m - a[first + own]) + lift);
        }
        if (s > 0.0) {
            var every = f32(n);
            if (weighted) { every = c[n]; }
            loss += even * (v.z + every * lift);
            total += even * every;
        }
    }
    o[g] = loss;
    o[rows + g] = m;
    o[2u * rows + g] = total / (v.x + v.y);
}
