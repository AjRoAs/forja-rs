// Products of small matrices in one launch: see backend/small_product.rs.

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SHARED __shared__
#define SYNC __syncthreads()
#endif

// One row of a against the four columns of b that were read.
#define ROW(r) \
    x = a[(row + r) * ar + l * ac]; \
    s[4 * r] = FMA(x, y0, s[4 * r]); \
    s[4 * r + 1] = FMA(x, y1, s[4 * r + 1]); \
    s[4 * r + 2] = FMA(x, y2, s[4 * r + 2]); \
    s[4 * r + 3] = FMA(x, y3, s[4 * r + 3]);
#define KEEP(r) \
    t[at + 16 * r] = s[4 * r]; \
    t[at + 16 * r + 1] = s[4 * r + 1]; \
    t[at + 16 * r + 2] = s[4 * r + 2]; \
    t[at + 16 * r + 3] = s[4 * r + 3];

// Group g makes a tile of 16 by 16: 16 items share it, 4 by 4 each, for every 16th value of the inner axis,
// and then each item adds up one number of the tile.
// PARAM: inner axis, columns, and the strides of the rows and the inner axis in a, and of the inner axis and
// the columns in b.
KERNEL product_tiles(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, Params p) {
    SHARED float t[4096];
    idx k = PARAM(0), n = PARAM(1), ar = PARAM(2), ac = PARAM(3), br = PARAM(4), bc = PARAM(5);
    idx me = LOCAL_ID, part = me / 16, down = GROUP_ID / (n / 16) * 16, along = GROUP_ID % (n / 16) * 16;
    idx dr = me / 4 % 4 * 4, dc = me % 4 * 4, row = down + dr, col = along + dc, at = part * 256 + dr * 16 + dc;
    float s[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, x;
    for (idx l = part; l < k; l += 16) {
        float y0 = b[l * br + col * bc], y1 = b[l * br + (col + 1) * bc];
        float y2 = b[l * br + (col + 2) * bc], y3 = b[l * br + (col + 3) * bc];
        ROW(0) ROW(1) ROW(2) ROW(3)
    }
    KEEP(0) KEEP(1) KEEP(2) KEEP(3)
    SYNC;
    float sum = 0;
    for (idx e = me; e < 4096; e += 256) sum += t[e];
    o[(down + me / 16) * n + along + me % 16] = sum;
}
