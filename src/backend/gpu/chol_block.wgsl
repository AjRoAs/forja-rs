// As `chol_block` in native/blocked.c: `l` of a `b x b` block, then its inverse. One workgroup.
var<workgroup> l: array<f32,4096>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane: u32) {
    let b = p[0];
    for (var t = lane; t < b*b; t += 256u) {
        let i = t/b;
        let j = t%b;
        l[j*b+i] = select(0.0, a[t], i >= j);
    }
    workgroupBarrier();
    for (var k = 0u; k < b; k++) {
        let col = k*b;
        let d = l[col+k];
        let valid = d > 0.0 && bitcast<u32>(d) < 0x7f800000u;
        let root = sqrt(select(1.0, d, valid));
        if (k+1u+lane < b) { l[col+k+1u+lane] /= root; }
        workgroupBarrier();
        if (lane == 0u) { l[col+k] = select(0.0, root, valid); }
        for (var t = col+b+lane; t < b*b; t += 256u) {
            let i = t%b;
            let j = t/b;
            if (i >= j) { l[t] = fma(-l[col+i], l[col+j], l[t]); }
        }
        workgroupBarrier();
    }
    for (var t = lane; t < b*b; t += 256u) { o[t] = l[(t%b)*b+t/b]; }
    let inv = b*b;
    if (lane < b) {
        let j = lane;
        for (var i = 0u; i < b; i++) {
            if (i < j) { o[inv+i*b+j] = 0.0; continue; }
            var s = select(0.0, 1.0, i == j);
            for (var k = j; k < i; k++) { s = fma(-l[k*b+i], o[inv+k*b+j], s); }
            o[inv+i*b+j] = s / l[i*b+i];
        }
    }
}
