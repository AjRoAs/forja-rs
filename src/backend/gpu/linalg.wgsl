// Same column-major rank-one update as native/linalg.c. Zero marks an invalid pivot.
var<workgroup> l: array<f32,4096>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = p[0];
    let base = group.x*n*n;
    for (var t = lane; t < n*n; t += 256u) {
        let i = t/n;
        let j = t%n;
        l[j*n+i] = select(0.0, a[base+t], i >= j);
    }
    workgroupBarrier();
    for (var k = 0u; k < n; k++) {
        let col = k*n;
        let d = l[col+k];
        let valid = d > 0.0 && bitcast<u32>(d) < 0x7f800000u;
        let root = sqrt(select(1.0, d, valid));
        if (k+1u+lane < n) { l[col+k+1u+lane] /= root; }
        workgroupBarrier();
        if (lane == 0u) { l[col+k] = select(0.0, root, valid); }
        for (var t = col+n+lane; t < n*n; t += 256u) {
            let i = t%n;
            let j = t/n;
            if (i >= j) { l[t] = fma(-l[col+i], l[col+j], l[t]); }
        }
        workgroupBarrier();
    }
    for (var t = lane; t < n*n; t += 256u) { o[base+t] = l[(t%n)*n+t/n]; }
}
