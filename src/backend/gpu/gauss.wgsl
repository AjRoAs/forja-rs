// The same as native/gauss.c, where the parameters and the results are explained.
var<workgroup> m: array<f32, SIZE>;
var<workgroup> best: array<f32, 8>;
var<workgroup> row: array<u32, 8>;
var<workgroup> rank: array<u32, 8>;
var<workgroup> places: array<u32, 64>;
var<workgroup> pos: array<u32, 64>;
fn has(used: vec2<u32>, i: u32) -> bool {
    return ((select(used.x, used.y, i >= 32u) >> (i & 31u)) & 1u) != 0u;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = p[0];
    let rhs = p[1];
    let mode = p[3];
    let each = p[4];
    let from_a = group.x * n * n;
    let from_b = group.x * n * rhs;
    let out = group.x * each;
    // Element `t` of a column-major range is row `i` of column `j`; 256 further on, a fixed step.
    let i0 = lane % n;
    let j0 = lane / n;
    let di = 256u % n;
    let dj = 256u / n;
    var width = n;
    if (mode == 1u) { width = n + rhs; }
    var i = i0;
    var j = j0;
    while (j < width) {
        if (j < n) { m[j * n + i] = a[from_a + i * n + j]; }
        else { m[j * n + i] = b[from_b + i * rhs + j - n]; }
        i += di; j += dj;
        if (i >= n) { i -= n; j += 1u; }
    }
    if (lane < n) {
        places[lane] = lane;
        pos[lane] = lane;
    }
    workgroupBarrier();
    let part = (n + 7u) / 8u;
    var used = vec2<u32>(0u);
    var odd = 0u;
    var good = 1u;
    var mantissa = 1.0;
    var least = 3.4e38;
    var most = 0.0;
    var exponent = 0;
    for (var k = 0u; k < n; k++) {
        // The largest element of the column, the first one where LAPACK's swaps would have it.
        if (lane < 8u) {
            var v = -1.0;
            var r = 64u;
            for (var i = lane * part; i < min((lane + 1u) * part, n); i++) {
                let x = abs(m[k * n + i]);
                if (!has(used, i) && (x > v || (x == v && pos[i] < pos[min(r, 63u)]))) { v = x; r = i; }
            }
            best[lane] = v;
            row[lane] = r;
            if (r < 64u) { rank[lane] = pos[r]; } else { rank[lane] = 64u; }
        }
        workgroupBarrier();
        var v = -1.0;
        var q = 0u;
        var to = 64u;
        for (var s = 0u; s < 8u; s++) {
            let x = best[s];
            if (x > v || (x == v && rank[s] < to)) { v = x; q = row[s]; to = rank[s]; }
        }
        let d = m[k * n + q];
        let fine = v > 0.0 && bitcast<u32>(v) < 0x7f800000u;
        var over = 0.0;
        if (fine) { over = 1.0 / d; } else { good = 0u; }
        if (mode == 0u) {
            // As many swaps as rows of the rest are before this one move it to its place.
            var before = ~used.x;
            if (q < 32u) { before &= (1u << q) - 1u; }
            if (q > 32u) { before ^= ~used.y & ((1u << (q - 32u)) - 1u); }
            odd ^= countOneBits(before) & 1u;
            let tiny = v < 1e-30;
            let bits = bitcast<u32>(select(v, v * 1.8446744e19, tiny));
            exponent += i32(bits >> 23u) - 127 - select(0, 64, tiny);
            mantissa *= bitcast<f32>((bits & 0x7fffffu) | 0x3f800000u);
            if (mantissa >= 2.0) { mantissa *= 0.5; exponent += 1; }
            odd ^= select(0u, 1u, d < 0.0);
            least = min(least, v);
            most = max(most, v);
        }
        // The pivot row is only read; and so is this column, which keeps `l` times the pivot.
        i = i0;
        j = j0;
        if (mode != 2u) { j += k + 1u; }
        while (j < width) {
            if (i != q && ((mode == 2u && j != k) || (mode != 2u && !has(used, i)))) {
                m[j * n + i] = fma(-m[k * n + i] * over, m[j * n + q], m[j * n + i]);
            }
            i += di; j += dj;
            if (i >= n) { i -= n; j += 1u; }
        }
        if (mode == 2u) {
            workgroupBarrier();
            if (lane < n) {
                if (lane == q) { m[k * n + lane] = over; } else { m[k * n + lane] *= -over; }
                if (lane != k) { m[lane * n + q] *= over; }
            }
        }
        // The swap that LAPACK would make. Good pivots only: others have no place.
        if (lane == 0u && to < 64u) {
            let r = places[k];
            places[to] = r;
            pos[r] = to;
            places[k] = q;
            pos[q] = k;
        }
        if (q < 32u) { used.x |= 1u << q; } else { used.y |= 1u << (q & 31u); }
        workgroupBarrier();
    }
    var len = 4u;
    if (mode == 0u) {
        if (lane == 0u) {
            o[out] = select(mantissa, -mantissa, odd != 0u);
            o[out + 1u] = f32(exponent);
            o[out + 2u] = least;
            o[out + 3u] = most;
        }
    } else if (mode == 1u) {
        len = n * rhs;
        for (var k = n - 1u; k > 0u; k--) {
            let q = places[k];
            let over = 1.0 / m[k * n + q];
            for (var t = lane; t < k * rhs; t += 256u) {
                let i = places[t % k];
                let j = n + t / k;
                m[j * n + i] = fma(-m[k * n + i], m[j * n + q] * over, m[j * n + i]);
            }
            workgroupBarrier();
        }
        for (var t = lane; t < len; t += 256u) {
            let k = t / rhs;
            let q = places[k];
            o[out + t] = m[(n + t % rhs) * n + q] / m[k * n + q];
        }
    } else {
        len = n * n;
        i = i0;
        j = j0;
        while (j < n) {
            let x = m[j * n + places[i]];
            if (mode == 2u) { o[out + i * n + places[j]] = x; }
            else if (j < i) { o[out + i * n + j] = x / m[j * n + places[j]]; }
            else { o[out + i * n + j] = x; }
            i += di; j += dj;
            if (i >= n) { i -= n; j += 1u; }
        }
        if (mode == 3u) {
            len += n;
            if (lane < n) { o[out + n * n + lane] = f32(places[lane]); }
        }
    }
    if (lane == 0u) { o[out + len] = f32(good); }
}
