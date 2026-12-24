// The inverses of the unit lower and of the upper `b x b` square at the top of an `lu_panel`
// output, one after the other. Invocation `j` writes and rereads only column `j`.
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lane: u32) {
    let b = p[0];
    if (lane < b) {
        let j = lane;
        for (var i = 0u; i < b; i++) {
            var s = select(0.0, 1.0, i == j);
            if (i > j) {
                for (var k = j; k < i; k++) { s = fma(-a[i*b+k], o[k*b+j], s); }
            }
            o[i*b+j] = s;
        }
    } else if (lane < 2u*b) {
        let c = lane-b;
        let u = b*b;
        for (var i = b; i > 0u; i--) {
            let e = i-1u;
            if (e > c) { o[u+e*b+c] = 0.0; continue; }
            var s = select(0.0, 1.0, e == c);
            for (var k = e+1u; k <= c; k++) { s = fma(-a[e*b+k], o[u+k*b+c], s); }
            o[u+e*b+c] = s / a[e*b+e];
        }
    }
}
