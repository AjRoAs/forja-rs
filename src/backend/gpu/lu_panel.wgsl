// As `lu_panel` in native/blocked.c: LU with partial pivoting of an `r x b` panel in one workgroup,
// then the pivots; workgroup `g` does panel `g`. Each invocation owns the rows equal to it modulo
// 256 and is the only one to read or write them in `o`: storage writes of another invocation need
// not be visible here (RADV runs a workgroup on two compute units with separate caches). Rows
// that move between owners go through workgroup memory. The inverses come from `lu_inverse.wgsl`.
var<workgroup> best: array<f32,256>;
var<workgroup> place: array<u32,256>;
var<workgroup> pivot_row: array<f32,64>;
var<workgroup> old_row: array<f32,64>;
var<workgroup> pick: u32;
var<workgroup> stays: u32;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let r = p[0];
    let b = p[1];
    let inp = group.x*r*b;
    let out = group.x*(r*b + b + 2u*b*b);
    for (var i = lane; i < r; i += 256u) {
        for (var c = 0u; c < b; c++) { o[out+i*b+c] = a[inp+i*b+c]; }
    }
    for (var j = 0u; j < b; j++) {
        var v = -1.0;
        var at = j;
        for (var i = lane; i < r; i += 256u) {
            if (i >= j) {
                let x = abs(o[out+i*b+j]);
                if (x > v) { v = x; at = i; }
            }
        }
        if (lane == j%256u) {
            // A NaN pivot stays, as in the host's loop that starts from it.
            stays = u32((bitcast<u32>(o[out+j*b+j]) & 0x7fffffffu) > 0x7f800000u);
        }
        best[lane] = v;
        place[lane] = at;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s >>= 1u) {
            if (lane < s) {
                let w = best[lane+s];
                let wa = place[lane+s];
                if (w > best[lane] || (w == best[lane] && wa < place[lane])) {
                    best[lane] = w;
                    place[lane] = wa;
                }
            }
            workgroupBarrier();
        }
        if (lane == 0u) { pick = select(place[0], j, best[0] < 0.0 || stays != 0u); }
        let q = workgroupUniformLoad(&pick);
        if (lane == q%256u) {
            for (var c = 0u; c < b; c++) { pivot_row[c] = o[out+q*b+c]; }
        }
        if (lane == j%256u) {
            for (var c = 0u; c < b; c++) { old_row[c] = o[out+j*b+c]; }
        }
        workgroupBarrier();
        if (q != j) {
            if (lane == j%256u) {
                for (var c = 0u; c < b; c++) { o[out+j*b+c] = pivot_row[c]; }
            }
            if (lane == q%256u) {
                for (var c = 0u; c < b; c++) { o[out+q*b+c] = old_row[c]; }
            }
        }
        if (lane == 0u) { o[out+r*b+j] = f32(q); }
        let d = pivot_row[j];
        if (d != 0.0) {
            for (var i = lane; i < r; i += 256u) {
                if (i > j) {
                    let f = o[out+i*b+j] / d;
                    o[out+i*b+j] = f;
                    for (var c = j+1u; c < b; c++) { o[out+i*b+c] = fma(-f, pivot_row[c], o[out+i*b+c]); }
                }
            }
        }
        workgroupBarrier();
    }
}
