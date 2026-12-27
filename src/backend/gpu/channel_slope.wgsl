// The gradient of a batch normalized per channel for its input a, from that of the result, b. c is what
// channel_moments.wgsl wrote, and d the sums of channel_sums.wgsl for each channel. V as there.
// p: items along x, values V, values V of an image and channel, channels, and one over the elements of a channel.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x + g.y * p[0];
    if (i >= p[1]) { return; }
    let n = p[3]; let k = i / p[2] % n; let each = bitcast<f32>(p[4]);
    let inv = c[2u * n + k];
    let slope = d[n + k] * each * inv * inv;
    o[i] = (b[i] - d[k] * each - (a[i] - c[k]) * slope) * c[3u * n + k];
}
