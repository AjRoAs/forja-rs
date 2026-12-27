// Products with a small result and a long inner axis: see long_product.rs.
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SHARED __shared__
#define SYNC __syncthreads()
#endif
#define UNROLL _Pragma("unroll")

// Four values of `src` from `at` on: to[q][r], or to[q][*][r] where they are neighbours across the inner axis.
#define FOUR_ALONG(to, q, r, src, at) { \
        uint4 u = *(GLOBAL const uint4*)((src) + (at)); \
        to[q][r][0] = AS_FLOAT(u.x); to[q][r][1] = AS_FLOAT(u.y); to[q][r][2] = AS_FLOAT(u.z); to[q][r][3] = AS_FLOAT(u.w); \
    }
#define FOUR_ACROSS(to, q, r, src, at) { \
        uint4 u = *(GLOBAL const uint4*)((src) + (at)); \
        to[q][0][r] = AS_FLOAT(u.x); to[q][1][r] = AS_FLOAT(u.y); to[q][2][r] = AS_FLOAT(u.z); to[q][3][r] = AS_FLOAT(u.w); \
    }
// `count` rows of k values each, or k rows of `count`: ALONG_A and ALONG_B say which.
#define READ(along, to, q, r, src, first, count) \
    if (along) FOUR_ALONG(to, q, r, src, ((first) + r) * k + l + 4 * q) \
    else FOUR_ACROSS(to, q, r, src, (l + 4 * q + r) * (count) + (first))

// A group makes 32 by 32 numbers from a stretch of the inner axis, which its four teams of 64 items share out. An item
// has 4 by 4 of the numbers and reads its values from the cache, where the other items of its rows and columns find
// them too: the memory is what takes the time, and a tile larger than the result would leave it waiting.
// v: 0 rows, inner axis, columns, values of a team, blocks across, blocks.
KERNEL NAME(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    SHARED float t[4096];
    idx m = p.v[0], k = p.v[1], n = p.v[2], step = p.v[3];
    idx me = LOCAL_ID, team = me / 64, part = GROUP_ID / p.v[5], block = GROUP_ID % p.v[5];
    idx row = block / p.v[4] * 32 + me / 8 % 8 * 4, col = block % p.v[4] * 32 + me % 8 * 4;
    float s[16];
    UNROLL for (int e = 0; e < 16; e++) s[e] = 0.0f;
    if (row < m && col < n) {
        idx l = (part * 4 + team) * step, end = l + step < k ? l + step : k;
        for (; l < end; l += 4 * AHEAD) {
            float x[AHEAD][4][4], y[AHEAD][4][4];
            UNROLL for (int w = 0; w < AHEAD; w++) UNROLL for (int e = 0; e < 4; e++) {
                READ(ALONG_A, x, w, e, a, row, m)
                READ(ALONG_B, y, w, e, b, col, n)
            }
            UNROLL for (int w = 0; w < AHEAD; w++) UNROLL for (int e = 0; e < 4; e++)
                UNROLL for (int r = 0; r < 4; r++) UNROLL for (int c = 0; c < 4; c++) s[r * 4 + c] = FMA(x[w][r][e], y[w][c][e], s[r * 4 + c]);
        }
    }
    UNROLL for (int e = 0; e < 16; e++) t[me * 16 + e] = s[e];
    SYNC;
    // An item adds up four of the numbers.
    idx at = me % 64 * 16 + team * 4, i = row + team;
    UNROLL for (int e = 0; e < 4; e++) {
        float sum = t[at + e] + t[at + e + 1024] + t[at + e + 2048] + t[at + e + 3072];
        if (i < m && col + e < n) o[(part * m + i) * n + col + e] = sum;
    }
}
