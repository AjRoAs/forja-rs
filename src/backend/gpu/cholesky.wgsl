// Cholesky of `[n, n]` by tiles of 64 x 64: `o` gets l, and zeros above it. Each group takes the next
// tile, column by column, and subtracts the products of the tiles to its left as they become ready.
// Tiles are taken in an order in which each needs only earlier ones, so a group that has begun never
// waits for one that has not. `p`: n, a multiple of 4, and the tiles in a row.
@group(0) @binding(0) @coherent var<storage, read_write> o: array<vec4<f32>>;
// The inverses of the tiles on the diagonal, by columns.
@group(0) @binding(1) @coherent var<storage, read_write> d: array<vec4<f32>>;
// The next tile, whether somebody gave up, and which tiles are ready.
@group(0) @binding(2) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> a: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: vec4<u32>;
var<workgroup> x: array<vec4<f32>, 512>;
var<workgroup> y: array<vec4<f32>, 512>;
var<workgroup> task: u32;
var<workgroup> good: u32;
var<workgroup> pivot: mat4x4<f32>;
// How often to look before giving up, which takes seconds. A tile that is not ready leaves zeros on
// the diagonal, and the host does the work.
const PATIENCE = 4000000u;
var<private> lane: u32;

fn ready(i: u32, j: u32) -> bool {
    if (lane == 0u) {
        var ok = 0u;
        for (var n = 0u; n < PATIENCE; n++) {
            if (atomicLoad(&state[2u + i * p.y + j]) == 1u) { ok = 1u; break; }
            if ((n & 1023u) == 1023u && atomicLoad(&state[1]) != 0u) { break; }
        }
        if (ok == 0u) { atomicStore(&state[1], 1u); }
        good = ok;
    }
    let ok = workgroupUniformLoad(&good);
    storageBarrier();
    return ok == 1u;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) l: u32) {
    lane = l;
    let n = p.x;
    let tiles = p.y;
    if (lane == 0u) { task = atomicAdd(&state[0], 1u); }
    var i = workgroupUniformLoad(&task);
    var j = 0u;
    while (j < tiles && i >= tiles - j) { i -= tiles - j; j++; }
    if (j >= tiles) { return; }
    i += j;
    let i0 = i * 64u;
    let j0 = j * 64u;
    let bi = lane / 16u;
    let bj = lane % 16u;
    let row = i0 + bi * 4u;
    let col = j0 + bj * 4u;
    let w = n / 4u;
    let inside = row < n && col < n;
    if (inside && row == col) {
        let at = row * w + col / 4u;
        o[at] = vec4<f32>(); o[at + w] = vec4<f32>(); o[at + 2u * w] = vec4<f32>(); o[at + 3u * w] = vec4<f32>();
    }
    // An item has a block of 4 x 4, and m[r] is its row r.
    var m = mat4x4<f32>();
    let e = lane % 16u * 4u;
    let c4 = lane / 16u % 8u * 4u;
    let left = lane < 128u;
    for (var k = 0u; k < j; k++) {
        if (!ready(j, k)) { return; }
        if (i != j) { if (!ready(i, k)) { return; } }
        for (var part = 0u; part < 64u; part += 32u) {
            let r = select(j0, i0, left) + e;
            if (i != j || left) {
                var b = mat4x4<f32>();
                if (r < n) {
                    let at = r * w + (k * 64u + part + c4) / 4u;
                    b = transpose(mat4x4<f32>(o[at], o[at + w], o[at + 2u * w], o[at + 3u * w]));
                }
                let to = c4 * 16u + lane % 16u;
                if (left) { x[to] = b[0]; x[to + 16u] = b[1]; x[to + 32u] = b[2]; x[to + 48u] = b[3]; }
                else { y[to] = b[0]; y[to + 16u] = b[1]; y[to + 32u] = b[2]; y[to + 48u] = b[3]; }
            }
            workgroupBarrier();
            if (i == j) {
                for (var c = 0u; c < 32u; c++) {
                    let v = x[c * 16u + bi]; let u = x[c * 16u + bj];
                    m[0] += v.x * u; m[1] += v.y * u; m[2] += v.z * u; m[3] += v.w * u;
                }
            } else {
                for (var c = 0u; c < 32u; c++) {
                    let v = x[c * 16u + bi]; let u = y[c * 16u + bj];
                    m[0] += v.x * u; m[1] += v.y * u; m[2] += v.z * u; m[3] += v.w * u;
                }
            }
            workgroupBarrier();
        }
    }
    // The sum of the products is small next to the diagonal: subtracted once, it rounds once.
    var given = mat4x4<f32>();
    if (inside) {
        let at = row * w + col / 4u;
        given = mat4x4<f32>(a[at], a[at + w], a[at + 2u * w], a[at + 3u * w]);
    } else if (row == col) { given[0].x = 1.0; given[1].y = 1.0; given[2].z = 1.0; given[3].w = 1.0; }
    m = given - m;
    if (i == j) {
        // l where bi >= bj, and the block (bj, bi) of its inverse where bi < bj.
        var v = mat4x4<f32>();
        if (bi < bj) { m = mat4x4<f32>(); }
        for (var c = 0u; c < 16u; c++) {
            if (bi == c && bj == c) {
                let t0 = m[0].x; let ok0 = t0 > 0.0 && bitcast<u32>(t0) < 0x7f800000u;
                let root0 = root(t0, ok0); let over0 = select(0.0, 1.0 / root0, ok0); m[0].x = root0;
                m[1].x *= over0;
                m[2].x *= over0;
                m[3].x *= over0;
                m[1].y -= m[1].x * m[1].x;
                m[2].y -= m[2].x * m[1].x;
                m[2].z -= m[2].x * m[2].x;
                m[3].y -= m[3].x * m[1].x;
                m[3].z -= m[3].x * m[2].x;
                m[3].w -= m[3].x * m[3].x;
                v[0] = (vec4<f32>(1.0, 0.0, 0.0, 0.0)) * over0;
                let t1 = m[1].y; let ok1 = t1 > 0.0 && bitcast<u32>(t1) < 0x7f800000u;
                let root1 = root(t1, ok1); let over1 = select(0.0, 1.0 / root1, ok1); m[1].y = root1;
                m[2].y *= over1;
                m[3].y *= over1;
                m[2].z -= m[2].y * m[2].y;
                m[3].z -= m[3].y * m[2].y;
                m[3].w -= m[3].y * m[3].y;
                v[1] = (vec4<f32>(0.0, 1.0, 0.0, 0.0) - m[1].x * v[0]) * over1;
                let t2 = m[2].z; let ok2 = t2 > 0.0 && bitcast<u32>(t2) < 0x7f800000u;
                let root2 = root(t2, ok2); let over2 = select(0.0, 1.0 / root2, ok2); m[2].z = root2;
                m[3].z *= over2;
                m[3].w -= m[3].z * m[3].z;
                v[2] = (vec4<f32>(0.0, 0.0, 1.0, 0.0) - m[2].x * v[0] - m[2].y * v[1]) * over2;
                let t3 = m[3].w; let ok3 = t3 > 0.0 && bitcast<u32>(t3) < 0x7f800000u;
                let root3 = root(t3, ok3); let over3 = select(0.0, 1.0 / root3, ok3); m[3].w = root3;
                v[3] = (vec4<f32>(0.0, 0.0, 0.0, 1.0) - m[3].x * v[0] - m[3].y * v[1] - m[3].z * v[2]) * over3;
                m[0].y = 0.0; m[0].z = 0.0; m[0].w = 0.0; m[1].z = 0.0; m[1].w = 0.0; m[2].w = 0.0;
                pivot = v;
                y[bi] = v[0]; y[16u + bi] = v[1]; y[32u + bi] = v[2]; y[48u + bi] = v[3];
            }
            workgroupBarrier();
            if (bj == c && bi > c) {
                m = mat4x4<f32>(m[0] * pivot, m[1] * pivot, m[2] * pivot, m[3] * pivot);
                let u = transpose(m);
                x[bi] = u[0]; x[16u + bi] = u[1]; x[32u + bi] = u[2]; x[48u + bi] = u[3];
            }
            if (bj == c && bi < c) {
                m = m * pivot;
                y[bi] = m[0]; y[16u + bi] = m[1]; y[32u + bi] = m[2]; y[48u + bi] = m[3];
            }
            workgroupBarrier();
            if (bj > c) {
                if (bi >= bj) {
                    for (var q = 0u; q < 64u; q += 16u) {
                        let v = x[q + bi]; let u = x[q + bj];
                        m[0] -= v.x * u; m[1] -= v.y * u; m[2] -= v.z * u; m[3] -= v.w * u;
                    }
                } else if (bi <= c) {
                    for (var q = 0u; q < 64u; q += 16u) {
                        let v = x[q + bj]; let u = y[q + bi];
                        m[0] -= v.x * u; m[1] -= v.y * u; m[2] -= v.z * u; m[3] -= v.w * u;
                    }
                }
            }
        }
        // The inverse for the tiles below.
        let z = j * 1024u;
        let g = transpose(pick(m, v, bi == bj));
        if (bi <= bj) {
            d[z + (bi * 4u ) * 16u + bj] = g[0u];
            d[z + (bi * 4u + 1u) * 16u + bj] = g[1u];
            d[z + (bi * 4u + 2u) * 16u + bj] = g[2u];
            d[z + (bi * 4u + 3u) * 16u + bj] = g[3u];
        }
        else {
            d[z + (bi * 4u ) * 16u + bj] = vec4<f32>();
            d[z + (bi * 4u + 1u) * 16u + bj] = vec4<f32>();
            d[z + (bi * 4u + 2u) * 16u + bj] = vec4<f32>();
            d[z + (bi * 4u + 3u) * 16u + bj] = vec4<f32>();
        }
        if (bi < bj) { m = mat4x4<f32>(); }
    } else {
        if (!ready(j, j)) { return; }
        let t = transpose(m);
        m = mat4x4<f32>();
        for (var part = 0u; part < 64u; part += 32u) {
            if (bj / 8u == part / 32u) {
                x[bj % 8u * 64u + bi] = t[0u];
                x[(bj % 8u * 4u + 1u) * 16u + bi] = t[1u];
                x[(bj % 8u * 4u + 2u) * 16u + bi] = t[2u];
                x[(bj % 8u * 4u + 3u) * 16u + bi] = t[3u];
            }
            y[lane] = d[j * 1024u + part * 16u + lane];
            y[lane + 256u] = d[j * 1024u + part * 16u + lane + 256u];
            workgroupBarrier();
            for (var c = 0u; c < 32u; c++) {
                let v = x[c * 16u + bi]; let u = y[c * 16u + bj];
                m[0] += v.x * u; m[1] += v.y * u; m[2] += v.z * u; m[3] += v.w * u;
            }
            workgroupBarrier();
        }
        let r = j0 + bi * 4u; let c = i0 + bj * 4u;
        if (c < n) {
            o[(r ) * w + c / 4u] = vec4<f32>();
            o[(r + 1u) * w + c / 4u] = vec4<f32>();
            o[(r + 2u) * w + c / 4u] = vec4<f32>();
            o[(r + 3u) * w + c / 4u] = vec4<f32>();
        }
    }
    if (inside) {
        o[(row ) * w + col / 4u] = m[0u];
        o[(row + 1u) * w + col / 4u] = m[1u];
        o[(row + 2u) * w + col / 4u] = m[2u];
        o[(row + 3u) * w + col / 4u] = m[3u];
    }
    storageBarrier();
    workgroupBarrier();
    if (lane == 0u) { atomicStore(&state[2u + i * tiles + j], 1u); }
}
fn pick(a: mat4x4<f32>, b: mat4x4<f32>, c: bool) -> mat4x4<f32> { if (c) { return b; } return a; }
// The square root of a driver may be several units off.
fn root(t: f32, ok: bool) -> f32 {
    if (!ok) { return 0.0; }
    let r = sqrt(t);
    return r + fma(-r, r, t) * 0.5 / r;
}
