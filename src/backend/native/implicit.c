// A convolution in F16 as a product of matrices whose second one is never written: a group brings the
// windows that it needs next to its shared memory and multiplies them from there. `implicit.rs` defines
// CH, the channels of the image, K0, K1 and K2, the sizes of the kernel, TM and TN, the values of the
// result that an item computes down and across, BK, the pairs along the inner axis that a group keeps at a
// time, OUT, the type of the result, and the names of the kernels. Two values that follow each other along
// the inner axis go together in a word, for the instruction of AMD that multiplies both pairs and adds them
// to a number of 32 bits.
//
// The inner axis has the channels of a position of the kernel together, and then the next position.
#define SHARED __shared__
#define SYNC __syncthreads()
#define INLINE static __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define LOAD4(p) (*(const uint4*)(p))
#define STORE4(v, p) *(uint4*)(p) = v
#define TAPS (K0 * K1 * K2)
// Room for a row of a tile of the filters and of the windows: see SPAN in kernels.c.
#define SPAN (8 * SIDE + 4)
#define SPANB (SIDE * TN + 4)

typedef _Float16 two_halves __attribute__((ext_vector_type(2)));
INLINE two_halves pair_of(idx x) { union { idx i; two_halves h; } u; u.i = x; return u.h; }
#if defined(__GFX11__) || defined(__GFX12__)
#define DOT2(x, y, s) __builtin_amdgcn_fdot2(x, y, s, false)
#else
#define DOT2(x, y, s) FMA((float)(x).y, (float)(y).y, FMA((float)(x).x, (float)(y).x, s))
#endif

// The image with its padding, where a row takes whole words. v: 0 words of a row, 1 rows of a slice,
// 2 slices of a channel, 3 channels of all images, 4 image: width, 5 height, 6 depth, 7 padding before:
// across, 8 down, 9 deep.
KERNEL PAD(GLOBAL idx* o, GLOBAL const ushort* a, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, line = i / p.v[0];
    if (line >= p.v[1] * p.v[2] * p.v[3]) return;
    // Before the image these wrap around, to numbers past its end.
    idx x = i % p.v[0] * 2 - p.v[7], y = line % p.v[1] - p.v[8], z = line / p.v[1] % p.v[2] - p.v[9], v = 0;
    if (y < p.v[5] && z < p.v[6]) {
        a += ((line / (p.v[1] * p.v[2]) * p.v[6] + z) * p.v[5] + y) * p.v[4];
        UNROLL for (int e = 0; e < 2; e++) if (x + e < p.v[4]) v |= (idx)a[x + e] << (16 * e);
    }
    o[i] = v;
}

// The filters in pairs, `[pairs, rows]`, and then where a window finds each value of the inner axis,
// from its first one on. v: 0 pairs of a row, 1 rows with those that fill the last four, 2 rows, 3 image
// with its padding: elements of a channel, 4 of a slice, 5 of a row, 6 dilation deep, 7 down, 8 across.
KERNEL FILTERS(GLOBAL idx* o, GLOBAL const ushort* w, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, all = p.v[0] * p.v[1];
    if (i < all) {
        idx row = i % p.v[1], l = i / p.v[1] * 2, v = 0;
        UNROLL for (int e = 0; e < 2; e++) {
            idx at = l + e;
            if (row < p.v[2] && at < CH * TAPS) v |= (idx)w[(row * CH + at % CH) * TAPS + at / CH] << (16 * e);
        }
        o[i] = v;
    } else if (i < all + 2 * p.v[0]) {
        // The place past the last value, if there is one, is never read.
        idx l = i - all < CH * TAPS ? i - all : 0, tap = l / CH;
        o[i] = l % CH * p.v[3] + tap / (K1 * K2) * p.v[6] * p.v[4] + tap / K2 % K1 * p.v[7] * p.v[5] + tap % K2 * p.v[8];
    }
}

// v: 0 rows, 1 windows, 2 pairs of a row, 3 stored rows of the filters, 4 groups across, 5 down, 6 image
// with its padding: elements of a channel, 7 of a slice, 8 of a row, 9 windows down, 10 across, 11 stride
// deep, 12 down, 13 across.
INLINE void product(GLOBAL OUT* o, GLOBAL const idx* w, GLOBAL const ushort* a, Params p, idx* as, idx* bs) {
    const int BM = SIDE * TM, BN = SIDE * TN;
    // Loads of an item for each tile. With small tiles one is more than enough, and some items make none.
    const int LA = (BM * BK / 4 + GROUP - 1) / GROUP, LB = (BN * BK + GROUP - 1) / GROUP;
    idx m = p.v[0], n = p.v[1], pairs = p.v[2], gx = p.v[4], gy = p.v[5], volume = p.v[6];
    idx g = GROUP_ID, t = LOCAL_ID, run = t / 32, z = g / (gx * gy), i0 = g / gx % gy * BM, j0 = g % gx * BN;
    idx tx = run % (SIDE / 8) * 8 + t % 8, ty = run / (SIDE / 8) * 4 + t % 32 / 8;
    o += z * m * n;
    // The window whose values this item brings. Those past the last one repeat it, and their results are
    // not written.
    idx window = j0 + t % BN;
    window = window < n ? window : n - 1;
    idx line = window / p.v[10];
    a += z * CH * volume + line / p.v[9] * p.v[11] * p.v[7] + line % p.v[9] * p.v[12] * p.v[8] + window % p.v[10] * p.v[13];
    GLOBAL const idx* at = w + pairs * p.v[3];
    float acc[TM * TN];
    uint4 va[LA];
    idx vb[LB];
    UNROLL for (int e = 0; e < TM * TN; e++) acc[e] = 0.0f;
    idx slabs = (pairs + BK - 1) / BK;
#define FETCH(slab) { \
        UNROLL for (int e = 0; e < LA; e++) { \
            idx q = t + e * GROUP, l = (slab) * BK + q / (BM / 4), row = i0 + q % (BM / 4) * 4; \
            va[e] = q < BM / 4 * BK && l < pairs && row < p.v[3] ? *(GLOBAL const uint4*)(w + l * p.v[3] + row) : make_uint4(0, 0, 0, 0); \
        } \
        UNROLL for (int e = 0; e < LB; e++) { \
            idx l = (slab) * BK + t / BN + e * (GROUP / BN); \
            vb[e] = t / BN + e * (GROUP / BN) < BK && l < pairs ? (idx)a[at[2 * l]] | (CH * TAPS % 2 && l + 1 == pairs ? 0 : (idx)a[at[2 * l + 1]] << 16) : 0; \
        } \
    }
#define STORE(buf) { \
        UNROLL for (int e = 0; e < LA; e++) { \
            idx q = t + e * GROUP; \
            if (q < BM / 4 * BK) STORE4(va[e], as + ((buf) * BK + q / (BM / 4)) * SPAN + q % (BM / 4) * 4); \
        } \
        UNROLL for (int e = 0; e < LB; e++) \
            if (t / BN + e * (GROUP / BN) < BK) bs[((buf) * BK + t / BN + e * (GROUP / BN)) * SPANB + t % BN] = vb[e]; \
    }
    FETCH(0)
    STORE(0)
    SYNC;
    for (idx s = 0; s < slabs; s++) {
        idx cur = s & 1;
        bool more = s + 1 < slabs;
        if (more) FETCH(s + 1)
        const idx* ta = as + cur * BK * SPAN + ty * 4;
        const idx* tb = bs + cur * BK * SPANB + tx * 4;
        UNROLL for (int kk = 0; kk < BK; kk++) {
            two_halves x[TM], y[TN];
            UNROLL for (int q = 0; q < TM / 4; q++) {
                uint4 v = LOAD4(ta + kk * SPAN + q * SIDE * 4);
                x[q * 4] = pair_of(v.x); x[q * 4 + 1] = pair_of(v.y); x[q * 4 + 2] = pair_of(v.z); x[q * 4 + 3] = pair_of(v.w);
            }
            UNROLL for (int q = 0; q < TN / 4; q++) {
                uint4 v = LOAD4(tb + kk * SPANB + q * SIDE * 4);
                y[q * 4] = pair_of(v.x); y[q * 4 + 1] = pair_of(v.y); y[q * 4 + 2] = pair_of(v.z); y[q * 4 + 3] = pair_of(v.w);
            }
            UNROLL for (int r = 0; r < TM; r++)
                UNROLL for (int c = 0; c < TN; c++) acc[r * TN + c] = DOT2(x[r], y[c], acc[r * TN + c]);
        }
        if (more) STORE(cur ^ 1)
        SYNC;
    }
    UNROLL for (int r = 0; r < TM; r++) {
        idx i = i0 + (r / 4 * SIDE + ty) * 4 + r % 4;
        UNROLL for (int c = 0; c < TN; c++) {
            idx j = j0 + (c / 4 * SIDE + tx) * 4 + c % 4;
            if (i < m && j < n) o[i * n + j] = (OUT)acc[r * TN + c];
        }
    }
}
KERNEL CONV(GLOBAL OUT* o, GLOBAL const idx* w, GLOBAL const ushort* a, Params p) {
    SHARED idx as[2 * BK * SPAN] __attribute__((aligned(16)));
    SHARED idx bs[2 * BK * SPANB] __attribute__((aligned(16)));
    product(o, w, a, p, as, bs);
}
