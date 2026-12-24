// The inverses of the unit lower and of the upper `b x b` square at the top of each `lu_panel`
// output, one after the other; workgroup `g` does panel `g`. Invocation `j` writes and rereads
// only column `j`.
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = p[0];
    let r = p[1];
    let inp = group.x*(r*b + b + 2u*b*b);
    let out = group.x*2u*b*b;
    if (lane < b) {
        let j = lane;
        for (var i = 0u; i < b; i++) {
            var s = select(0.0, 1.0, i == j);
            if (i > j) {
                for (var k = j; k < i; k++) { s = fma(-a[inp+i*b+k], o[out+k*b+j], s); }
            }
            o[out+i*b+j] = s;
        }
    } else if (lane < 2u*b) {
        let c = lane-b;
        let u = out+b*b;
        for (var i = b; i > 0u; i--) {
            let e = i-1u;
            if (e > c) { o[u+e*b+c] = 0.0; continue; }
            var s = select(0.0, 1.0, e == c);
            for (var k = e+1u; k <= c; k++) { s = fma(-a[inp+e*b+k], o[u+k*b+c], s); }
            o[u+e*b+c] = s / a[inp+e*b+e];
        }
    }
}
