// As `lu_swap` in native/blocked.c. Inputs: the rows, and the output of `lu_panel`.
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let i = (group.y*groups.x + group.x)*256u + lane;
    let n = p[0];
    let k = p[1];
    let w = p[2];
    let r = p[3];
    if (i >= r*n) { return; }
    let row = i/n;
    let c = i%n;
    if (c >= k && c < k+w) { o[i] = b[row*w+c-k]; return; }
    var at = row;
    for (var j = w; j > 0u; j--) {
        let q = u32(b[r*w+j-1u]);
        if (at == j-1u) { at = q; } else if (at == q) { at = j-1u; }
    }
    o[i] = a[at*n+c];
}
