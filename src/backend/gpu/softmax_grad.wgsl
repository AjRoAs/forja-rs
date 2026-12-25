// `softmax_grad` of native/class_rows.c. p: groups along x, rows, n, whether of the logarithm.
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = p[2]; let row = id.x + id.y * p[0];
    // A group past the last row computes it again and writes nothing.
    let first = min(row, p[1] - 1u) * n;
    var sum = 0.0;
    if (p[3] != 0u) {
        for (var j = t; j < n; j += 64u) { sum += b[first + j]; }
    } else {
        for (var j = t; j < n; j += 64u) { sum += b[first + j] * a[first + j]; }
    }
    part[t] = sum;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h /= 2u) {
        if (t < h) { part[t] += part[t + h]; }
        workgroupBarrier();
    }
    sum = part[0];
    if (row >= p[1]) { return; }
    if (p[3] != 0u) {
        for (var j = first + t; j < first + n; j += 64u) { o[j] = b[j] - exp(a[j]) * sum; }
    } else {
        for (var j = first + t; j < first + n; j += 64u) { o[j] = b[j] * a[j] - a[j] * sum; }
    }
}
