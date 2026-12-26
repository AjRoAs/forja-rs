// As `move_tile` in native/movement.c. Params: n, m, inner, operation, columns, width.
var<workgroup> tile: array<u32, 4096>;
var<workgroup> into: array<u32, 256>;
var<workgroup> stage: array<u32, 256>;

fn wrap(j: i32, n: u32) -> u32 {
    let k = select(j, j + i32(n), j < 0);
    return u32(clamp(k, 0, i32(n) - 1));
}
fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn combine(op: u32, own: u32, value: u32) -> u32 {
    if (op == 3u) { return value; }
    let w = bitcast<f32>(own);
    let v = bitcast<f32>(value);
    if (op == 0u) { return bitcast<u32>(w + v); }
    if (op == 1u) { return select(own, value, v > w || is_nan(v)); }
    return select(own, value, v < w || is_nan(v));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let n = p[0]; let m = p[1]; let inner = p[2]; let op = p[3]; let columns = p[4]; let width = p[5];
    let w = lane % width; let r = lane / width; let rows = 256u / width;
    let col = (group.y * groups.x + group.x) * width + w;
    // All tiles of a full strip consult the same indices. If they suggest long runs,
    // the first group streams the strip; each lane still handles every change of row.
    let start = (group.y * groups.x + group.x) * width;
    let strip = start & ~255u;
    let probe = strip / inner * m * inner + strip % inner;
    if (lane == 0u) {
        into[0] = 0u;
        if (start < columns && inner % 256u == 0u && m >= 8u && (op == 0u || op == 3u)) {
            into[0] = u32(b[probe] == b[probe + inner] && b[probe + 255u] == b[probe + (m - 1u) * inner + 255u]);
        }
    }
    if (workgroupUniformLoad(&into[0]) != 0u) {
        if (start != strip) { return; }
        let dst = strip / inner * n * inner + strip % inner + lane;
        let src = probe + lane;
        // Issue independent reads in pairs, but still apply updates in input order.
        var j = 0u;
        for (; j + 2u <= n; j += 2u) {
            let pos = dst + j * inner;
            let pair = vec2(a[pos], a[pos + inner]);
            o[pos] = pair.x;
            o[pos + inner] = pair.y;
        }
        if (j < n) { o[dst + j * inner] = a[dst + j * inner]; }
        var last = dst + wrap(b[src], n) * inner;
        var acc = o[last];
        var k = 0u;
        for (; k + 2u <= m; k += 2u) {
            let pos = src + k * inner;
            let t0 = dst + wrap(b[pos], n) * inner;
            let t1 = dst + wrap(b[pos + inner], n) * inner;
            let pair = vec2(c[pos], c[pos + inner]);
            if (t0 != last) { o[last] = acc; acc = o[t0]; }
            acc = combine(op, acc, pair.x);
            if (t1 != t0) { o[t0] = acc; acc = o[t1]; }
            acc = combine(op, acc, pair.y);
            last = t1;
        }
        if (k < m) {
            let at = dst + wrap(b[src + k * inner], n) * inner;
            if (at != last) { o[last] = acc; acc = o[at]; last = at; }
            acc = combine(op, acc, c[src + k * inner]);
        }
        o[last] = acc;
        return;
    }
    let live = col < columns;
    let base = col / inner * n * inner + col % inner;
    let first = col / inner * m * inner + col % inner;
    if (live) {
        for (var j = r; j < n; j += rows) { tile[j * width + w] = a[base + j * inner]; }
    }
    var at = 0u;
    var v = 0u;
    if (live && r < m) {
        at = wrap(b[first + r * inner], n);
        v = c[first + r * inner];
    }
    for (var k = 0u; k < m; k += rows) {
        workgroupBarrier();
        into[lane] = at * width + w;
        stage[lane] = v;
        workgroupBarrier();
        // The next ones are on their way while these are applied.
        let next = k + rows + r;
        if (live && next < m) {
            at = wrap(b[first + next * inner], n);
            v = c[first + next * inner];
        }
        if (live && r == 0u) {
            let count = min(m - k, rows);
            for (var s = 0u; s < count; s += 4u) {
                // `count` ends inside the four at most once, and what is past it is not applied.
                let q = s * width + w;
                let e = vec4(into[q], into[q + width], into[q + 2u * width], into[q + 3u * width]);
                let x = vec4(stage[q], stage[q + width], stage[q + 2u * width], stage[q + 3u * width]);
                tile[e.x] = combine(op, tile[e.x], x.x);
                if (s + 1u < count) { tile[e.y] = combine(op, tile[e.y], x.y); }
                if (s + 2u < count) { tile[e.z] = combine(op, tile[e.z], x.z); }
                if (s + 3u < count) { tile[e.w] = combine(op, tile[e.w], x.w); }
            }
        }
    }
    workgroupBarrier();
    if (live) {
        for (var j = r; j < n; j += rows) { o[base + j * inner] = tile[j * width + w]; }
    }
}
