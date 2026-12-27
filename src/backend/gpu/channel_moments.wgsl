// The statistics of the c channels of a batch from those of their n images: a has n * c variances and then the means,
// b the scale of each channel. p: n, c, eps. Writes four numbers per channel, all channels of one before the next: mean,
// variance, 1 / sqrt(variance + eps), and that times the scale.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p[0]; let c = p[1]; let i = id.x;
    if (i >= c) { return; }
    let means = n * c + i;
    var m = 0.0;
    var v = 0.0;
    var k = 0u;
    // Reads under way at a time, as in the columns of aggregate.rs.
    for (; k + 3u < n; k += 4u) {
        let m0 = a[means + k * c]; let m1 = a[means + (k + 1u) * c];
        let m2 = a[means + (k + 2u) * c]; let m3 = a[means + (k + 3u) * c];
        let v0 = a[i + k * c]; let v1 = a[i + (k + 1u) * c];
        let v2 = a[i + (k + 2u) * c]; let v3 = a[i + (k + 3u) * c];
        m += (m0 + m1) + (m2 + m3);
        v += (v0 + v1) + (v2 + v3);
    }
    for (; k < n; k++) { m += a[means + k * c]; v += a[i + k * c]; }
    m /= f32(n);
    var s = 0.0;
    k = 0u;
    for (; k + 3u < n; k += 4u) {
        let d = vec4<f32>(a[means + k * c], a[means + (k + 1u) * c], a[means + (k + 2u) * c], a[means + (k + 3u) * c]) - m;
        s += dot(d, d);
    }
    for (; k < n; k++) { let d = a[means + k * c] - m; s = fma(d, d, s); }
    v = (v + s) / f32(n);
    let inv = 1.0 / sqrt(v + bitcast<f32>(p[2]));
    o[i] = m;
    o[c + i] = v;
    o[2u * c + i] = inv;
    o[3u * c + i] = inv * b[i];
}
