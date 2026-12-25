// Products of a matrix and a vector, and of two vectors. Groups read whole vectors of 4 floats that
// lie together in memory, which is all the speed there is to gain: each value is used once.
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE)
#define LOAD4(p) vload4(0, p)
#define STORE4(v, p) vstore4(v, 0, p)
#define ZERO4 ((float4)(0.0f))
#define TOGETHER(p) true
#define MAD4(x, y, s) s = mad(x, y, s)
#define SCALE4(x, y, s) s = mad(x, (float4)(y), s)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#define LOAD4(p) (*(const float4*)(p))
#define STORE4(v, p) (*(float4*)(p) = (v))
#define ZERO4 make_float4(0.0f, 0.0f, 0.0f, 0.0f)
// CUDA and HIP only load 4 floats from a multiple of 16 bytes.
#define TOGETHER(p) (((size_t)(p) & 15) == 0)
#define MAD4(p, q, r) { float4 x_ = p, y_ = q; \
    r.x = FMA(x_.x, y_.x, r.x); r.y = FMA(x_.y, y_.y, r.y); r.z = FMA(x_.z, y_.z, r.z); r.w = FMA(x_.w, y_.w, r.w); }
#define SCALE4(p, q, r) { float4 x_ = p; float y_ = q; \
    r.x = FMA(x_.x, y_, r.x); r.y = FMA(x_.y, y_, r.y); r.z = FMA(x_.z, y_, r.z); r.w = FMA(x_.w, y_, r.w); }
#endif

// Rows of the matrix by the vector: a group adds up a part of a row.
// v: rows in all, rows of a matrix, k, k of a part, parts.
KERNEL vector_rows(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* x, Params p) {
    SHARED float r[GROUP];
    idx row = GROUP_ID / p.v[4], first = GROUP_ID % p.v[4] * p.v[3], len = p.v[2] - first, t = LOCAL_ID;
    if (row >= p.v[0]) return;
    if (len > p.v[3]) len = p.v[3];
    a += row * p.v[2] + first;
    x += row / p.v[1] * p.v[2] + first;
    float s = 0.0f;
    idx whole = TOGETHER(a) && TOGETHER(x) ? len / 4 : 0;
    float4 s4 = ZERO4;
    for (idx i = t; i < whole; i += GROUP) MAD4(LOAD4(a + 4 * i), LOAD4(x + 4 * i), s4);
    for (idx i = 4 * whole + t; i < len; i += GROUP) s = FMA(a[i], x[i], s);
    r[t] = s + ((s4.x + s4.y) + (s4.z + s4.w));
    WAIT;
    for (idx h = GROUP / 2; h > 0; h /= 2) {
        if (t < h) r[t] += r[t + h];
        WAIT;
    }
    if (t == 0) o[GROUP_ID] = r[0];
}

// The vector by the rows of the matrix: an item adds up a part of 4 columns.
// v: groups across, matrices, columns, k, k of a part, parts.
KERNEL vector_columns(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* x, Params p) {
    idx across = p.v[0], n = p.v[2], z = GROUP_ID / across, col = (GROUP_ID % across * GROUP + LOCAL_ID) * 4;
    idx part = z % p.v[5], first = part * p.v[4], last = first + p.v[4];
    if (z >= p.v[1] * p.v[5] || col >= n) return;
    if (last > p.v[3]) last = p.v[3];
    a += z / p.v[5] * p.v[3] * n + col;
    x += z / p.v[5] * p.v[3];
    o += z * n + col;
    if (col + 4 <= n && n % 4 == 0 && TOGETHER(a) && TOGETHER(o)) {
        float4 s = ZERO4;
        for (idx l = first; l < last; l++) SCALE4(LOAD4(a + l * n), x[l], s);
        STORE4(s, o);
        return;
    }
    for (idx e = 0; e < 4 && col + e < n; e++) {
        float s = 0.0f;
        for (idx l = first; l < last; l++) s = FMA(a[l * n + e], x[l], s);
        o[e] = s;
    }
}
