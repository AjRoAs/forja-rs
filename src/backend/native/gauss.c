// Elimination with row pivots on many small matrices, one per group, in the memory that a group
// shares. Rows stay where they are: `at[k]` is the row that step `k` chose. Same as gpu/gauss.wgsl.
//
// Parameters: order n, columns of the right side, matrices, what to make, words per matrix.
// Results, all followed by 1 if every pivot is finite and not 0:
//   0  the determinant as a mantissa and an exponent, the least and the largest pivot
//   1  the solution for the right side
//   2  the inverse
//   3  `l` and `u` in one matrix, and the row of the matrix that each of its rows is
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#endif
#define USED(i) ((((i) < 32 ? used0 : used1) >> ((i) & 31)) & 1)
KERNEL gauss(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    SHARED float m[4352];
    SHARED float best[8];
    SHARED idx row[8];
    SHARED idx rank[8];
    SHARED idx at[64];
    SHARED idx pos[64];
    const idx n = PARAM(0), rhs = PARAM(1), mode = PARAM(3), each = PARAM(4);
    const idx g = GROUP_ID, lane = LOCAL_ID;
    if (g >= PARAM(2)) return;
    a += g * n * n;
    b += g * n * rhs;
    o += g * each;
    // Element `t` of a column-major range is row `i` of column `j`; GROUP further on, a fixed step.
    const idx i0 = lane % n, j0 = lane / n, di = GROUP % n, dj = GROUP / n;
#define NEXT i += di; j += dj; if (i >= n) { i -= n; ++j; }
    const idx width = mode == 1 ? n + rhs : n;
    for (idx i = i0, j = j0; j < width;) {
        m[j * n + i] = j < n ? a[i * n + j] : b[i * rhs + j - n];
        NEXT
    }
    if (lane < n) at[lane] = pos[lane] = lane;
    WAIT;
    const idx part = (n + 7) / 8;
    idx used0 = 0, used1 = 0, odd = 0, good = 1;
    float mantissa = 1.0f, least = 3.4e38f, most = 0.0f;
    int exponent = 0;
    for (idx k = 0; k < n; ++k) {
        // The largest element of the column, the first one where LAPACK's swaps would have it.
        if (lane < 8) {
            float v = -1.0f;
            idx r = 64;
            const idx end = (lane + 1) * part < n ? (lane + 1) * part : n;
            for (idx i = lane * part; i < end; ++i) {
                const float x = F(fabs)(m[k * n + i]);
                if (!USED(i) && (x > v || (x == v && pos[i] < pos[r]))) { v = x; r = i; }
            }
            best[lane] = v;
            row[lane] = r;
            rank[lane] = r < 64 ? pos[r] : 64;
        }
        WAIT;
        float v = -1.0f;
        idx q = 0, to = 64;
        for (idx s = 0; s < 8; ++s) {
            const float x = best[s];
            if (x > v || (x == v && rank[s] < to)) { v = x; q = row[s]; to = rank[s]; }
        }
        const float d = m[k * n + q];
        const idx fine = v > 0.0f && AS_BITS(v) < 0x7f800000u;
        good &= fine;
        const float over = fine ? 1.0f / d : 0.0f;
        if (mode == 0) {
            // As many swaps as rows of the rest are before this one move it to its place.
            const idx below = q < 32 ? (1u << q) - 1 : 0xffffffffu;
            idx before = (~used0 & below) ^ (q > 32 ? ~used1 & ((1u << (q - 32)) - 1) : 0);
            before ^= before >> 16; before ^= before >> 8; before ^= before >> 4;
            odd ^= (0x6996 >> (before & 15)) & 1;
            const float size = v < 1e-30f ? v * 1.8446744e19f : v;
            const idx bits = AS_BITS(size);
            exponent += (int)(bits >> 23) - 127 - (v < 1e-30f ? 64 : 0);
            mantissa *= AS_FLOAT((bits & 0x7fffffu) | 0x3f800000u);
            if (mantissa >= 2.0f) { mantissa *= 0.5f; ++exponent; }
            odd ^= d < 0.0f;
            least = v < least ? v : least;
            most = v > most ? v : most;
        }
        // The pivot row is only read; and so is this column, which keeps `l` times the pivot.
        const idx from = mode == 2 ? 0 : k + 1;
        for (idx i = i0, j = j0 + from; j < width;) {
            if (i != q && (mode == 2 ? j != k : !USED(i)))
                m[j * n + i] = FMA(-m[k * n + i] * over, m[j * n + q], m[j * n + i]);
            NEXT
        }
        if (mode == 2) {
            WAIT;
            if (lane < n) m[k * n + lane] = lane == q ? over : -m[k * n + lane] * over;
            if (lane < n && lane != k) m[lane * n + q] *= over;
        }
        // The swap that LAPACK would make. Good pivots only: others have no place.
        if (lane == 0 && to < 64) {
            const idx r = at[k];
            at[to] = r;
            pos[r] = to;
            at[k] = q;
            pos[q] = k;
        }
        if (q < 32) used0 |= 1u << q; else used1 |= 1u << (q & 31);
        WAIT;
    }
    idx len = 4;
    if (mode == 0) {
        if (lane == 0) {
            o[0] = odd ? -mantissa : mantissa;
            o[1] = (float)exponent;
            o[2] = least;
            o[3] = most;
        }
    } else if (mode == 1) {
        len = n * rhs;
        for (idx k = n; k-- > 1;) {
            const idx q = at[k];
            const float over = 1.0f / m[k * n + q];
            for (idx t = lane; t < k * rhs; t += GROUP) {
                const idx i = at[t % k], j = n + t / k;
                m[j * n + i] = FMA(-m[k * n + i], m[j * n + q] * over, m[j * n + i]);
            }
            WAIT;
        }
        for (idx t = lane; t < len; t += GROUP) {
            const idx k = t / rhs, j = n + t % rhs, q = at[k];
            o[t] = m[j * n + q] / m[k * n + q];
        }
    } else {
        len = n * n;
        for (idx i = i0, j = j0; j < n;) {
            if (mode == 2) {
                o[i * n + at[j]] = m[j * n + at[i]];
            } else {
                const float x = m[j * n + at[i]];
                o[i * n + j] = j < i ? x / m[j * n + at[j]] : x;
            }
            NEXT
        }
        if (mode == 3) {
            len += n;
            if (lane < n) o[n * n + lane] = (float)at[lane];
        }
    }
    if (lane == 0) o[len] = good ? 1.0f : 0.0f;
}
