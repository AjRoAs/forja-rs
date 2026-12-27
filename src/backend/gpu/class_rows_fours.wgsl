// `class_rows.wgsl` for a whole number of fours in each row, without weights nor probabilities.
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
    let fours = n / 4u; let first = g * fours;
    let even = s / f32(n);
    var top = a[first];
    for (var j = t; j < fours; j += 64u) { top = max(top, a[first + j]); }
    var m = max(max(top.x, top.y), max(top.z, top.w));
    part[t] = vec4<f32>(m, 0.0, 0.0, 0.0);
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t].x = max(part[t].x, part[t + h].x); }
        workgroupBarrier();
    }
    m = part[0].x;
    workgroupBarrier();
    var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var j = t; j < fours; j += 64u) {
        let x = a[first + j]; let most = x == vec4<f32>(m); let ones = vec4<f32>(1.0);
        v.y += dot(select(vec4<f32>(0.0), ones, most), ones);
        v.x += dot(select(exp(x - m), vec4<f32>(0.0), most), ones);
        if (s > 0.0) { v.z += dot(m - x, ones); }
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
    let own = b[g];
    if ((p[5] > 0u && own == p[6]) || (p[5] > 1u && own == p[7])) {
        o[g] = 0.0; o[rows + g] = 0.0; o[2u * rows + g] = 0.0;
        return;
    }
    if (own < n) {
        total = 1.0 - s;
        loss = total * ((m - a[first + own / 4u][own % 4u]) + lift);
    }
    if (s > 0.0) {
        loss += even * (v.z + f32(n) * lift);
        total += s;
    }
    o[g] = loss;
    o[rows + g] = m;
    o[2u * rows + g] = total / (v.x + v.y);
}
