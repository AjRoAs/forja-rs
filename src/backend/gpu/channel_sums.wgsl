// Sums over parts of the images of a batch, [n, c, inner]: of b, and of (a - the mean of the channel) * b. c starts with the
// means. V is a number, or four of them where inner is a multiple of 4.
// p: groups along x, groups, n, c, values V of an image and channel, of a part, and parts.
// The parts of a channel lie together: [2, c, n * parts].
var<workgroup> r: array<vec2<f32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = p[2]; let channels = p[3]; let inner = p[4]; let parts = p[6];
    let group = g.x + g.y * p[0];
    // A group past the last one computes it again and writes nothing.
    let id = min(group, p[1] - 1u);
    let row = id / parts; let part = id % parts;
    let channel = row % channels;
    let base = row * inner + part * p[5];
    let len = min(p[5], inner - part * p[5]);
    let mean = c[channel];
    var x = V(0.0);
    var y = V(0.0);
    var j = t;
    // Four of each under way at a time.
    for (; j + 192u < len; j += 256u) {
        let a0 = a[base + j]; let a1 = a[base + j + 64u]; let a2 = a[base + j + 128u]; let a3 = a[base + j + 192u];
        let b0 = b[base + j]; let b1 = b[base + j + 64u]; let b2 = b[base + j + 128u]; let b3 = b[base + j + 192u];
        x += (b0 + b1) + (b2 + b3);
        y += ((a0 - mean) * b0 + (a1 - mean) * b1) + ((a2 - mean) * b2 + (a3 - mean) * b3);
    }
    for (; j < len; j += 64u) { let h = b[base + j]; x += h; y += (a[base + j] - mean) * h; }
    r[t] = vec2<f32>(whole(x), whole(y));
    workgroupBarrier();
    if (t < 8u) {
        var s = r[t];
        for (var e = 1u; e < 8u; e++) { s += r[t + 8u * e]; }
        r[t] = s;
    }
    workgroupBarrier();
    if (t == 0u && group < p[1]) {
        var s = r[0];
        for (var e = 1u; e < 8u; e++) { s += r[e]; }
        let at = (channel * n + row / channels) * parts + part;
        o[at] = s.x;
        o[n * channels * parts + at] = s.y;
    }
}
