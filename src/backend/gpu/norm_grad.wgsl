// `norm_grad` of native/class_rows.c. p: groups along x, rows, n, eps, whether scaled.
var<workgroup> part: array<vec2<f32>, 64>;
fn join(t: u32) {
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t] += part[t + h]; }
        workgroupBarrier();
    }
}
fn slope(first: u32, j: u32) -> f32 {
    if (p[4] != 0u) { return b[first + j] * c[j]; }
    return b[first + j];
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = p[2]; let row = id.x + id.y * p[0];
    // A group past the last row computes it again and writes nothing.
    let first = min(row, p[1] - 1u) * n;
    var sum = vec2<f32>(0.0);
    for (var j = t; j < n; j += 64u) { sum += vec2<f32>(a[first + j], slope(first, j)); }
    part[t] = sum;
    join(t);
    let mean = part[0] / f32(n);
    workgroupBarrier();
    sum = vec2<f32>(0.0);
    for (var j = t; j < n; j += 64u) {
        let z = a[first + j] - mean.x;
        sum += z * vec2<f32>(z, slope(first, j));
    }
    part[t] = sum;
    join(t);
    sum = part[0] / f32(n);
    let v = 1.0 / (sum.x + bitcast<f32>(p[3]));
    let k = sum.y * v;
    if (row >= p[1]) { return; }
    for (var j = t; j < n; j += 64u) {
        o[first + j] = (slope(first, j) - mean.y - (a[first + j] - mean.x) * k) * sqrt(v);
    }
}
