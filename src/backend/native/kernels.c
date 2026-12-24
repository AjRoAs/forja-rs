// Kernels shared by CUDA, HIP and OpenCL. The macros hide the differences.
// GROUP is the number of work items per group and SIDE its square root.

#ifdef __OPENCL_VERSION__
#define KERNEL __kernel void
#define GLOBAL __global
#define FN
#define GROUP_ID ((idx)get_group_id(0))
#define LOCAL_ID ((idx)get_local_id(0))
#define AS_FLOAT(x) as_float(x)
#define AS_BITS(x) as_uint(x)
#define F(name) name
#define FMA(a, b, c) mad(a, b, c)
#define TO_INT(x) convert_int_sat_rtz(x)
typedef uint idx;
#else
#define KERNEL extern "C" __global__ void
#define GLOBAL
#define FN static __device__ __inline__
#define GROUP_ID (blockIdx.x)
#define LOCAL_ID (threadIdx.x)
#define F(name) name##f
#define FMA(a, b, c) fmaf(a, b, c)
// Both saturate.
#define TO_INT(x) ((int)(x))
typedef unsigned int idx;
typedef unsigned short ushort;
FN float AS_FLOAT(idx x) { union { idx i; float f; } u; u.i = x; return u.f; }
FN idx AS_BITS(float x) { union { idx i; float f; } u; u.f = x; return u.i; }
#endif

typedef struct { idx v[48]; } Params;

#define ITEM idx i = GROUP_ID * GROUP + LOCAL_ID; if (i >= p.v[0]) return
#define A 0.7978846f
#define B 0.044715f

FN float gelu_tanh(float x) { return F(tanh)(A * (x + B * x * x * x)); }

// Strided offset of element `i`. v[8..16] holds the sizes, v[16..24] and v[24..32] two sets of
// strides, and `rank` how many are used. Unrolled so that every index into the parameters is a
// constant: a variable one makes CUDA and HIP copy the whole struct to slow local memory.
#define STEP(off, i, set, d) \
    if (d < rank) { \
        off += (i % p.v[8 + d]) * p.v[16 + 8 * set + d]; \
        i /= p.v[8 + d]; \
    }
#define OFFSET(off, item, set) { \
    idx i_ = item; \
    STEP(off, i_, set, 7) STEP(off, i_, set, 6) STEP(off, i_, set, 5) STEP(off, i_, set, 4) \
    STEP(off, i_, set, 3) STEP(off, i_, set, 2) STEP(off, i_, set, 1) STEP(off, i_, set, 0) \
}

// Custom kernels read their own parameters after the length.
#define PARAM(k) p.v[1 + (k)]

// ---- end of the prelude that custom kernels share ----

// v: len, op, constant
KERNEL unary(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    float x = a[i], c = AS_FLOAT(p.v[2]), y = 0.0f, t;
    switch (p.v[1]) {
        case 0: y = -x; break;
        case 1: y = F(exp)(x); break;
        case 2: y = F(log)(x); break;
        case 3: y = F(sqrt)(x); break;
        case 4: y = F(fabs)(x); break;
        case 5: y = F(tanh)(x); break;
        case 6: y = 1.0f / (1.0f + F(exp)(-x)); break;
        case 7: y = x > 0.0f ? x : 0.0f; break;
        case 8: y = x > 0.0f ? 1.0f : 0.0f; break;
        case 9: y = 0.5f * x * (1.0f + gelu_tanh(x)); break;
        case 10:
            t = gelu_tanh(x);
            y = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * A * (1.0f + 3.0f * B * x * x);
            break;
        case 11: y = x + c; break;
        case 12: y = x * c; break;
        case 13: y = F(pow)(x, c); break;
        case 14: y = F(sin)(x); break;
        case 15: y = F(cos)(x); break;
        case 16: y = F(erf)(x); break;
        case 17: y = F(floor)(x); break;
        case 18: y = F(erfc)(x); break;
    }
    o[i] = y;
}

// v: len, op, rank (0 when both inputs are dense)
KERNEL binary(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    ITEM;
    idx rank = p.v[2];
    idx ia = i, ib = i;
    if (rank) {
        ia = ib = 0;
        OFFSET(ia, i, 0)
        OFFSET(ib, i, 1)
    }
    float x = a[ia], y = b[ib];
    switch (p.v[1]) {
        case 0: o[i] = x + y; break;
        case 1: o[i] = x - y; break;
        case 2: o[i] = x * y; break;
        case 3: o[i] = x / y; break;
        case 4: o[i] = x == y ? 1.0f : 0.0f; break;
        case 5: o[i] = x < y ? 1.0f : 0.0f; break;
        case 6: o[i] = x <= y ? 1.0f : 0.0f; break;
        case 7: o[i] = x > y || x != x ? x : y; break;
        case 8: o[i] = x < y || x != x ? x : y; break;
        case 9: o[i] = F(pow)(x, y); break;
        case 10: o[i] = y != 0.0f ? x : 0.0f; break;
        case 11: o[i] = F(atan2)(x, y); break;
        case 12: o[i] = F(fmod)(x, y); break;
    }
}

FN int pow_int(int x, int y) {
    if (y < 0) return x == 1 ? 1 : x == -1 ? 1 - 2 * (y & 1) : 0;
    idx r = 1, b = (idx)x;
    for (; y; y >>= 1) {
        if (y & 1) r *= b;
        b *= b;
    }
    return (int)r;
}

// The same on integers. Unsigned arithmetic wraps around.
KERNEL binary_int(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {
    ITEM;
    idx rank = p.v[2];
    idx ia = i, ib = i;
    if (rank) {
        ia = ib = 0;
        OFFSET(ia, i, 0)
        OFFSET(ib, i, 1)
    }
    idx x = a[ia], y = b[ib];
    switch (p.v[1]) {
        case 0: o[i] = x + y; break;
        case 1: o[i] = x - y; break;
        case 2: o[i] = x * y; break;
        case 4: o[i] = x == y; break;
        case 5: o[i] = (int)x < (int)y; break;
        case 6: o[i] = (int)x <= (int)y; break;
        case 7: o[i] = (int)x > (int)y ? x : y; break;
        case 8: o[i] = (int)x < (int)y ? x : y; break;
        case 9: o[i] = (idx)pow_int((int)x, (int)y); break;
        case 10: o[i] = y ? x : 0; break;
        case 12: o[i] = y == 0u || y == ~0u ? 0u : (idx)((int)x % (int)y); break;
        case 13: o[i] = x & y; break;
        case 14: o[i] = x | y; break;
        case 15: o[i] = x ^ y; break;
        case 16: o[i] = y < 32u ? x << y : 0u; break;
        case 17: o[i] = (idx)((int)x >> (y < 32u ? y : 31u)); break;
    }
}

// v: len, op, n, inner, parts, fan
KERNEL reduce(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx n = p.v[2], inner = p.v[3], parts = p.v[4], fan = p.v[5];
    idx col = i % inner, first = (i / inner) % parts * fan, row = i / inner / parts;
    idx last = first + fan < n ? first + fan : n;
    float acc = a[(row * n + first) * inner + col];
    for (idx j = first + 1; j < last; j++) {
        float v = a[(row * n + j) * inner + col];
        switch (p.v[1]) {
            case 0: acc += v; break;
            case 1: acc = v > acc || v != v ? v : acc; break;
            case 2: acc = v < acc || v != v ? v : acc; break;
            case 3: acc *= v; break;
        }
    }
    o[i] = acc;
}

KERNEL reduce_int(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    ITEM;
    idx n = p.v[2], inner = p.v[3], parts = p.v[4], fan = p.v[5];
    idx col = i % inner, first = (i / inner) % parts * fan, row = i / inner / parts;
    idx last = first + fan < n ? first + fan : n;
    idx acc = a[(row * n + first) * inner + col];
    for (idx j = first + 1; j < last; j++) {
        idx v = a[(row * n + j) * inner + col];
        switch (p.v[1]) {
            case 0: acc += v; break;
            case 1: acc = (int)v > (int)acc ? v : acc; break;
            case 2: acc = (int)v < (int)acc ? v : acc; break;
            case 3: acc *= v; break;
        }
    }
    o[i] = acc;
}

// v: len, count, inner, parts, fan, n, min, int, first pass. The position along the middle axis of
// [outer, n, inner] of the first maximum (minimum) of each part; the first NaN beats any number.
// After the first pass, the count candidates of each column are the positions in c.
KERNEL arg_extreme(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* c, Params p) {
    ITEM;
    idx count = p.v[1], inner = p.v[2], parts = p.v[3], fan = p.v[4], n = p.v[5];
    idx col = i % inner, first = (i / inner) % parts * fan, row = i / inner / parts;
    idx last = first + fan < count ? first + fan : count;
    idx at = p.v[8] ? first : c[(row * count + first) * inner + col];
    idx best = a[(row * n + at) * inner + col];
    for (idx j = first + 1; j < last; j++) {
        idx k = p.v[8] ? j : c[(row * count + j) * inner + col];
        idx v = a[(row * n + k) * inner + col];
        int take;
        if (p.v[7]) {
            take = p.v[6] ? (int)v < (int)best : (int)v > (int)best;
        } else {
            float x = AS_FLOAT(v), y = AS_FLOAT(best);
            take = (p.v[6] ? x < y : x > y) || (x != x && y == y);
        }
        if (take) {
            best = v;
            at = k;
        }
    }
    o[i] = at;
}

// The next kernels move 32-bit words, whatever they hold.

// v: len, offset, rank
KERNEL gather(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    ITEM;
    idx rank = p.v[2], at = p.v[1];
    OFFSET(at, i, 0)
    o[i] = a[at];
}

// v: len (of the view), offset, rank. The output was cleared before.
KERNEL scatter(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    ITEM;
    idx rank = p.v[2], at = p.v[1];
    OFFSET(at, i, 0)
    o[at] = a[i];
}

// v: len
KERNEL clear(GLOBAL idx* o, Params p) {
    ITEM;
    o[i] = 0;
}

// ---- Tiled matrix product ----
//
// C = A B with A of m x k and B of k x n, all three read or written through grids: element
// (outer, l) of an operand lives at offset + grid(outer) + grid(l), where a grid splits an index
// over up to three strided axes. Plain, transposed and batched products, and convolutions without
// an unfolded copy of the input, are all grids.
//
// A group owns a BM x BN tile of C, BM = SIDE * TM and BN = SIDE * TN; a work item owns TM x TN
// values. Tiles BK deep pass through two local buffers, so the next one is read from global memory
// while the current one is used. Offsets along k come from tables of KT entries, refilled every
// KT / BK steps, so the loads need no division.
//
// v: m, k, n, step, parts, gx, gy, flags (1: A loads along k, 2: B loads along k)
//    8..20 A: offset, batch stride, outer grid, k grid; 20..32 B, the same with n as the outer axis
//    32..42 C: row grid, column grid; 42 C: offset, stride of z. A grid is s1, s2, t0, t1, t2: two inner sizes, three strides.
// Groups run over batch, part of k, rows and columns of tiles; z counts batches and parts.

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define LOCAL __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define LOAD4(p) vload4(0, p)
#define INLINE inline __attribute__((always_inline))
#define BOUNDS
#else
#define SHARED __shared__
#define LOCAL
#define SYNC __syncthreads()
#define LOAD4(p) (*(const float4*)(p))
#define INLINE static __device__ __forceinline__
// Two groups per multiprocessor: one alone leaves too few warps to hide memory latency.
#define BOUNDS __launch_bounds__(GROUP, 2)
#endif

#ifdef __HIP__
// AMD gives a work item at most 256 registers: 16-deep tiles spill to scratch memory and run
// 7 times slower on a Radeon 880M.
#define BK 8
#else
#define BK 16
#endif
#define KT 256
// Most loads a work item makes per tile: 8 SIDE x BK values over GROUP items.
#define MAX_SLOTS (8 * BK / SIDE)
// Row length of a local tile: padding spreads the stores of a k-major load over all banks.
#define SPAN (8 * SIDE + 4)
#define NONE 0xFFFFFFFFu
#define UNROLL _Pragma("unroll")

FN idx grid(idx i, idx s1, idx s2, idx t0, idx t1, idx t2) {
    idx i2 = i % s2;
    i /= s2;
    return i / s1 * t0 + i % s1 * t1 + i2 * t2;
}
#define GRID(i, at) grid(i, p.v[at], p.v[at + 1], p.v[at + 2], p.v[at + 3], p.v[at + 4])

// Each work item loads L values of every `outer x BK` tile of an operand: value e sits at outer
// index OUTER and k position KPOS. Consecutive items take consecutive outer indices, or
// consecutive k positions when the operand is contiguous along k ("along").
#define OUTER(e, BO, along) ((along) ? t / BK + (e) * (GROUP / BK) : t % (BO))
#define KPOS(e, BO, along) ((along) ? t % BK : t / (BO) + (e) * (GROUP / (BO)))
// Offsets of the outer indices. Rows past the end read the last one instead: they only reach
// results that are never written.
#define SLOTS(L, BO, along, first, limit, at, off) \
    UNROLL for (int e = 0; e < L; e++) { \
        idx o_ = first + OUTER(e, BO, along); \
        off[e] = e == 0 || along ? GRID(o_ < limit ? o_ : limit - 1, at) : off[0]; \
    }
#define FILL(chunk) \
    for (idx j = t; j < KT; j += GROUP) { \
        idx l = kbeg + (chunk) * KT + j; \
        ka[j] = l < kend ? GRID(l, 15) : 0; \
        kb[j] = l < kend ? GRID(l, 27) : 0; \
    }
// Reads tile `tile` into registers. Only the last tile of the k range checks its end.
#define FETCH(L, BO, along, src, off, table, val, tile) { \
        idx base_ = (tile) * BK, at_ = base_ % KT; \
        if (kbeg + base_ + BK <= kend) { \
            if (along) { \
                idx ko_ = table[at_ + t % BK]; \
                UNROLL for (int e = 0; e < L; e++) val[e] = src[off[e] + ko_]; \
            } else { \
                UNROLL for (int e = 0; e < L; e++) val[e] = src[off[0] + table[at_ + KPOS(e, BO, 0)]]; \
            } \
        } else { \
            UNROLL for (int e = 0; e < L; e++) { \
                idx kk_ = KPOS(e, BO, along); \
                val[e] = kbeg + base_ + kk_ < kend ? src[off[e] + table[at_ + kk_]] : 0.0f; \
            } \
        } \
    }
#define STORE(L, BO, along, dst, val, buf) \
    if (along) { \
        UNROLL for (int e = 0; e < L; e++) \
            dst[((buf) * BK + KPOS(e, BO, 1)) * SPAN + OUTER(e, BO, 1)] = val[e]; \
    } else { \
        UNROLL for (int e = 0; e < L; e++) \
            dst[((buf) * BK + KPOS(e, BO, 0)) * SPAN + OUTER(e, BO, 0)] = val[e]; \
    }

// Inlined into each kernel, so that the tile sizes are constants and the arrays stay in registers.
INLINE void product(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p,
                const int TM, const int TN, LOCAL float* as, LOCAL float* bs,
                LOCAL idx* ka, LOCAL idx* kb) {
    const int BM = SIDE * TM, BN = SIDE * TN;
    const int LA = BM * BK / GROUP, LB = BN * BK / GROUP;
    idx m = p.v[0], k = p.v[1], n = p.v[2], gx = p.v[5], gy = p.v[6];
    // Each run of 32 items covers 8 x 4 positions, so that it reads few distinct addresses of the
    // local tiles at a time.
    idx g = GROUP_ID, t = LOCAL_ID, w = t / 32;
    idx tx = w % (SIDE / 8) * 8 + t % 8, ty = w / (SIDE / 8) * 4 + t % 32 / 8;
    idx z = g / (gx * gy), part = z % p.v[4], batch = z / p.v[4];
    idx i0 = (g / gx) % gy * BM, j0 = g % gx * BN;
    idx kbeg = part * p.v[3], kend = kbeg + p.v[3] < k ? kbeg + p.v[3] : k;
    idx tiles = kend > kbeg ? (kend - kbeg + BK - 1) / BK : 0;
    a += p.v[8] + batch * p.v[9];
    b += p.v[20] + batch * p.v[21];

    bool fa = p.v[7] & 1, fb = p.v[7] & 2;
    idx oa[MAX_SLOTS], ob[MAX_SLOTS];
    float va[MAX_SLOTS], vb[MAX_SLOTS], acc[64];
    SLOTS(LA, BM, fa, i0, m, 10, oa)
    SLOTS(LB, BN, fb, j0, n, 22, ob)
    UNROLL for (int e = 0; e < 64; e++) acc[e] = 0.0f;

    if (tiles > 0) {
        FILL(0)
        SYNC;
        FETCH(LA, BM, fa, a, oa, ka, va, 0)
        FETCH(LB, BN, fb, b, ob, kb, vb, 0)
        STORE(LA, BM, fa, as, va, 0)
        STORE(LB, BN, fb, bs, vb, 0)
        SYNC;
    }
    for (idx tile = 0; tile < tiles; tile++) {
        idx cur = tile & 1;
        bool more = tile + 1 < tiles;
        if (more) {
            // Every item has passed the last barrier, so no one still reads the old tables.
            if ((tile + 1) * BK % KT == 0) {
                FILL((tile + 1) * BK / KT)
                SYNC;
            }
            FETCH(LA, BM, fa, a, oa, ka, va, tile + 1)
            FETCH(LB, BN, fb, b, ob, kb, vb, tile + 1)
        }
        LOCAL const float* ta = as + cur * BK * SPAN + ty * 4;
        LOCAL const float* tb = bs + cur * BK * SPAN + tx * 4;
        UNROLL for (int kk = 0; kk < BK; kk++) {
            float x[8], y[8];
            UNROLL for (int q = 0; q < TM / 4; q++) {
                float4 v = LOAD4(ta + kk * SPAN + q * SIDE * 4);
                x[q * 4] = v.x; x[q * 4 + 1] = v.y; x[q * 4 + 2] = v.z; x[q * 4 + 3] = v.w;
            }
            UNROLL for (int q = 0; q < TN / 4; q++) {
                float4 v = LOAD4(tb + kk * SPAN + q * SIDE * 4);
                y[q * 4] = v.x; y[q * 4 + 1] = v.y; y[q * 4 + 2] = v.z; y[q * 4 + 3] = v.w;
            }
            UNROLL for (int r = 0; r < TM; r++)
                UNROLL for (int c = 0; c < TN; c++)
                    acc[r * TN + c] = FMA(x[r], y[c], acc[r * TN + c]);
        }
        if (more) {
            STORE(LA, BM, fa, as, va, cur ^ 1)
            STORE(LB, BN, fb, bs, vb, cur ^ 1)
        }
        SYNC;
    }

    o += p.v[42] + z * p.v[43];
    idx co[8];
    UNROLL for (int c = 0; c < TN; c++) {
        idx j = j0 + (c / 4 * SIDE + tx) * 4 + c % 4;
        co[c] = j < n ? GRID(j, 37) : NONE;
    }
    UNROLL for (int r = 0; r < TM; r++) {
        idx i = i0 + (r / 4 * SIDE + ty) * 4 + r % 4;
        if (i < m) {
            idx ro = GRID(i, 32);
            UNROLL for (int c = 0; c < TN; c++)
                if (co[c] != NONE) o[ro + co[c]] = acc[r * TN + c];
        }
    }
}

// Local arrays must be declared in the kernel itself in OpenCL.
#define PRODUCT(name, TM, TN) \
KERNEL BOUNDS name(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) { \
    SHARED float as[2 * BK * SPAN] __attribute__((aligned(16))); \
    SHARED float bs[2 * BK * SPAN] __attribute__((aligned(16))); \
    SHARED idx ka[KT], kb[KT]; \
    product(o, a, b, p, TM, TN, as, bs, ka, kb); \
}
PRODUCT(matmul44, 4, 4)
PRODUCT(matmul48, 4, 8)
PRODUCT(matmul84, 8, 4)
PRODUCT(matmul88, 8, 8)

// ---- Softmax ----

#define NEG_INF AS_FLOAT(0xFF800000u)

#define JOIN(x, y, op) ((op) ? ((y) > (x) ? (y) : (x)) : (x) + (y))
// The maximum (op 1) or sum (op 0) of x over every R * R items in a row, returned to all of them.
// R runs of R items, and then one item joins the runs: a barrier per halving costs more, and so does
// every item reading all the runs.
INLINE float team_reduce(const int R, LOCAL float* r, float x, int op) {
    idx t = LOCAL_ID % (R * R);
    r += LOCAL_ID - t;
    r[t] = x;
    SYNC;
    if (t < R) {
        x = r[t * R];
        UNROLL for (int e = 1; e < R; e++) x = JOIN(x, r[t * R + e], op);
        r[t * R] = x;
    }
    SYNC;
    if (t == 0) {
        UNROLL for (int e = 1; e < R; e++) x = JOIN(x, r[e * R], op);
        r[0] = x;
    }
    SYNC;
    x = r[0];
    SYNC;
    return x;
}
// The same over the group.
INLINE float group_reduce(LOCAL float* r, float x, int op) { return team_reduce(SIDE, r, x, op); }

// Softmax of rows of at most X values per item, which stay in registers: they are read once. Teams
// of R * R items take a row each.
INLINE void softmax_once(const int X, const int R, GLOBAL float* o, GLOBAL const float* a, idx rows, idx n,
                         LOCAL float* r) {
    idx t = LOCAL_ID % (R * R), row = GROUP_ID * (GROUP / (R * R)) + LOCAL_ID / (R * R);
    // A team past the last row computes it again and writes nothing.
    bool real = row < rows;
    if (!real) row = rows - 1;
    a += row * n;
    o += row * n;
    float x[4], m = NEG_INF, s = 0.0f;
    UNROLL for (int e = 0; e < X; e++) {
        x[e] = t + e * R * R < n ? a[t + e * R * R] : NEG_INF;
        m = x[e] > m ? x[e] : m;
    }
    m = team_reduce(R, r, m, 1);
    UNROLL for (int e = 0; e < X; e++) {
        x[e] = F(exp)(x[e] - m);
        s += x[e];
    }
    s = 1.0f / team_reduce(R, r, s, 0);
    UNROLL for (int e = 0; e < X; e++)
        if (real && t + e * R * R < n) o[t + e * R * R] = x[e] * s;
}

// v: n, log, rows, rows per group. Softmax over contiguous rows of n values.
KERNEL softmax_rows(GLOBAL float* o, GLOBAL const float* a, Params p) {
    SHARED float r[GROUP];
    idx n = p.v[0], t = LOCAL_ID;
    if (n <= 4 * GROUP && !p.v[1]) {
        if (p.v[3] == 16) softmax_once(4, SIDE / 4, o, a, p.v[2], n, r);
        else if (p.v[3] == 4) softmax_once(4, SIDE / 2, o, a, p.v[2], n, r);
        else if (n <= 2 * GROUP) softmax_once(2, SIDE, o, a, p.v[2], n, r);
        else softmax_once(4, SIDE, o, a, p.v[2], n, r);
        return;
    }
    a += GROUP_ID * n;
    o += GROUP_ID * n;
    float m = NEG_INF, s = 0.0f, ties = 0.0f;
    for (idx j = t; j < n; j += GROUP) m = a[j] > m ? a[j] : m;
    m = group_reduce(r, m, 1);
    // The maxima count apart, so that log1p keeps the digits of the small terms.
    for (idx j = t; j < n; j += GROUP) {
        if (a[j] == m) ties += 1.0f; else s += F(exp)(a[j] - m);
    }
    s = group_reduce(r, s, 0);
    ties = group_reduce(r, ties, 0);
    float shift = p.v[1] ? m + F(log1p)(s + (ties - 1.0f)) : m, scale = 1.0f / (s + ties);
    for (idx j = t; j < n; j += GROUP) o[j] = p.v[1] ? a[j] - shift : F(exp)(a[j] - shift) * scale;
}

// v: len (outer * inner), n, inner, log. Softmax over the middle axis of [outer, n, inner], one
// work item per column, so neighbouring items read neighbouring values.
KERNEL softmax_cols(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx n = p.v[1], inner = p.v[2];
    idx at = i / inner * n * inner + i % inner;
    a += at;
    o += at;
    float m = NEG_INF, s = 0.0f, ties = 0.0f;
    for (idx j = 0; j < n; j++) m = a[j * inner] > m ? a[j * inner] : m;
    for (idx j = 0; j < n; j++) {
        if (a[j * inner] == m) ties += 1.0f; else s += F(exp)(a[j * inner] - m);
    }
    float shift = p.v[3] ? m + F(log1p)(s + (ties - 1.0f)) : m, scale = 1.0f / (s + ties);
    for (idx j = 0; j < n; j++)
        o[j * inner] = p.v[3] ? a[j * inner] - shift : F(exp)(a[j * inner] - shift) * scale;
}

// v: len, width
KERNEL select_rows(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* t, Params p) {
    ITEM;
    o[i] = a[t[i / p.v[1]] * p.v[1] + i % p.v[1]];
}

// v: len, width, rows, op, bits of what an empty group gives. t holds rows + 1 starts, then the
// source rows of each destination.
KERNEL reduce_groups(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* t, Params p) {
    ITEM;
    idx row = i / p.v[1], col = i % p.v[1];
    float acc = AS_FLOAT(p.v[4]);
    for (idx j = t[row]; j < t[row + 1]; j++) {
        float v = a[t[p.v[2] + 1 + j] * p.v[1] + col];
        switch (p.v[3]) {
            case 0: acc += v; break;
            case 1: acc = v > acc || v != v ? v : acc; break;
            case 2: acc = v < acc || v != v ? v : acc; break;
            case 3: acc *= v; break;
        }
    }
    o[i] = acc;
}

// v: len, rows, count. The table of `reduce_groups`, from the order that sorts the rows in t.
KERNEL group_rows(GLOBAL idx* o, GLOBAL const idx* order, GLOBAL const idx* t, Params p) {
    ITEM;
    idx rows = p.v[1], lo = 0, hi = p.v[2];
    if (i > rows) {
        o[i] = order[i - rows - 1];
        return;
    }
    // The first in order whose row is not below i.
    while (lo < hi) {
        idx m = (lo + hi) / 2;
        if (t[order[m]] < i) lo = m + 1; else hi = m;
    }
    o[i] = lo;
}

// v: len
KERNEL iota(GLOBAL idx* o, Params p) {
    ITEM;
    o[i] = i;
}

#ifdef __OPENCL_VERSION__
#define ATOMIC_MAX(at, x) atomic_max(at, x)
#else
#define ATOMIC_MAX(at, x) atomicMax(at, x)
#endif

// v: len, rows. rows + i is above every number already there, and the last one is the largest.
KERNEL last_writer(GLOBAL idx* o, GLOBAL const idx* t, Params p) {
    ITEM;
    ATOMIC_MAX(o + t[i], p.v[1] + i);
}

// Before the first pass every element is in its place.
#define ITEM_AT(at) (w == 1 ? (at) : a[line + (at)])
#define KEY_AT(at) keys[line + ITEM_AT(at)]

// v: len, n, w. Merges sorted runs of w within each line of n. Every item finds the element that
// lands on its position by bisection.
KERNEL merge(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const int* keys, Params p) {
    ITEM;
    idx n = p.v[1], w = p.v[2], line = i / n * n, at = i - line;
    idx start = at - at % (2 * w);
    idx mid = start + w < n ? start + w : n, end = mid + w < n ? mid + w : n;
    idx d = at - start, na = mid - start, nb = end - mid;
    // How many of the first d come from the first run.
    idx lo = d > nb ? d - nb : 0, hi = d < na ? d : na;
    while (lo < hi) {
        idx m = (lo + hi) / 2;
        if (KEY_AT(start + m) <= KEY_AT(mid + d - 1 - m)) lo = m + 1; else hi = m;
    }
    idx x = start + lo, y = mid + d - lo;
    int first = lo < na && (d - lo >= nb || KEY_AT(x) <= KEY_AT(y));
    o[i] = first ? ITEM_AT(x) : ITEM_AT(y);
}

// v: len, c, then for each of the 3 axes size (2..5), kernel (5..8), stride (8..11), dilation
// (11..14) and windows (14..17). A kernel position lands on an element when the element minus
// it is a whole number of strides from the start of a window.
KERNEL fold(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx c = p.v[1];
    idx z = i % p.v[4], x = i / p.v[4] % p.v[3], y = i / p.v[4] / p.v[3] % p.v[2];
    idx ch = i / p.v[4] / p.v[3] / p.v[2] % c, img = i / p.v[4] / p.v[3] / p.v[2] / c;
    idx k0 = p.v[5], k1 = p.v[6], k2 = p.v[7], kk = k0 * k1 * k2;
    float acc = 0.0f;
    for (idx u = 0; u < k0 && u * p.v[11] <= y; u++) {
        idx dy = y - u * p.v[11];
        if (dy % p.v[8] != 0 || dy / p.v[8] >= p.v[14]) continue;
        for (idx v = 0; v < k1 && v * p.v[12] <= x; v++) {
            idx dx = x - v * p.v[12];
            if (dx % p.v[9] != 0 || dx / p.v[9] >= p.v[15]) continue;
            for (idx t = 0; t < k2 && t * p.v[13] <= z; t++) {
                idx dz = z - t * p.v[13];
                if (dz % p.v[10] != 0 || dz / p.v[10] >= p.v[16]) continue;
                idx win = ((img * p.v[14] + dy / p.v[8]) * p.v[15] + dx / p.v[9]) * p.v[16] + dz / p.v[10];
                acc += a[(win * c + ch) * kk + (u * k1 + v) * k2 + t];
            }
        }
    }
    o[i] = acc;
}

// ---- Storage types ----
//
// T is the position of a type in `packed_code` of mod.rs. A quantized block is a header of scales
// and packed codes; the formulas are those of src/quant.rs. All sizes are even, so the blocks are
// read as 16-bit words, and those of Q4_K and Q5_K, which are multiples of 4, also as 32-bit ones.

#define T_F16 0
#define T_BF16 1
#define T_BYTE 2
#define T_Q8_0 3
#define T_Q4_0 4
#define T_Q4_1 5
#define T_Q5_0 6
#define T_Q5_1 7
#define T_Q4_K 8
#define T_Q5_K 9
#define T_Q6_K 10
#define T_Q2_K 11
#define T_Q3_K 12
#define T_IQ4_NL 13
#define T_IQ4_XS 14
#define T_MXFP4 15
#define T_TQ1_0 16
#define T_TQ2_0 17
#define T_IQ1_S 18
#define T_IQ1_M 19
#define T_IQ2_XXS 20
#define T_IQ2_XS 21
#define T_IQ2_S 22
#define T_IQ3_XXS 23
#define T_IQ3_S 24
// Whether the codes come from a grid.
#define GRID(T) ((T) >= T_IQ1_S)

// Subnormals go through integers, because some OpenCL devices flush them.
FN float f16_to_f32(idx h) {
    idx e = (h >> 10) & 31, m = h & 1023, sign = (h & 0x8000) << 16;
    if (e == 0) {
        float v = (float)m * 5.9604644775390625e-8f;
        return sign ? -v : v;
    }
    return AS_FLOAT(sign | (e == 31 ? 0x7F800000u : (e + 112) << 23) | m << 13);
}
// Both round to nearest, ties to even, from the bits of a float.
FN idx f16_from_bits(idx x) {
    idx sign = (x >> 16) & 0x8000, a = x & 0x7FFFFFFF;
    if (a > 0x7F800000) return sign | 0x7E00;
    if (a >= 0x477FF000) return sign | 0x7C00;
    idx m, shift;
    if (a >= 0x38800000) {
        m = a - 0x38000000;
        shift = 13;
    } else {
        if (a < 0x33000000) return sign;
        m = (a & 0x7FFFFF) | 0x800000;
        shift = 126 - (a >> 23);
    }
    idx kept = m >> shift, rest = m & ((1u << shift) - 1), tie = 1u << (shift - 1);
    return sign | (kept + (rest > tie || (rest == tie && (kept & 1))));
}
FN idx bf16_from_bits(idx x) {
    if ((x & 0x7FFFFFFF) > 0x7F800000) return ((x >> 16) & 0x8000) | 0x7FC0;
    return (x + 0x7FFF + ((x >> 16) & 1)) >> 16;
}
FN float half_to_f32(const int T, idx h) { return T == T_F16 ? f16_to_f32(h) : AS_FLOAT(h << 16); }

FN idx read32(GLOBAL const ushort* p) { return p[0] | (idx)p[1] << 16; }
FN idx read8(GLOBAL const ushort* p, idx i) { return (p[i / 2] >> (i % 2 * 8)) & 255; }
// Bits 0..4 of h as bit 4 of four bytes.
FN idx fifth_bits(idx h) { return ((h & 1) | (h & 2) << 7 | (h & 4) << 14 | (h & 8) << 21) << 4; }

// Runs of 32 elements per block, 16-bit words per block, and what is subtracted from a code. MXFP4
// blocks have 17 bytes, so they are read in pairs: one run each.
#define RUNS(T) ((T) == T_IQ4_NL ? 1 : (T) == T_MXFP4 ? 2 : (T) >= T_Q4_K ? 8 : 1)
#define WORDS(T) ((T) == T_Q8_0 ? 17 : (T) == T_Q4_0 ? 9 : (T) == T_Q4_1 ? 10 : (T) == T_Q5_0 ? 11 \
    : (T) == T_Q5_1 ? 12 : (T) == T_Q4_K ? 72 : (T) == T_Q5_K ? 88 : (T) == T_Q6_K ? 105 \
    : (T) == T_Q2_K ? 42 : (T) == T_Q3_K ? 55 : (T) == T_IQ4_NL ? 9 : (T) == T_IQ4_XS ? 68 \
    : (T) == T_MXFP4 ? 17 : (T) == T_TQ1_0 ? 27 : (T) == T_IQ1_S ? 25 : (T) == T_IQ1_M ? 28 \
    : (T) == T_IQ2_XS ? 37 : (T) == T_IQ2_S ? 41 : (T) == T_IQ3_XXS ? 49 : (T) == T_IQ3_S ? 55 : 33)
#define ZERO(T) ((T) == T_Q8_0 ? 128 : (T) == T_Q4_0 ? 8 : (T) == T_Q5_0 ? 16 : (T) == T_Q6_K ? 32 \
    : (T) == T_Q3_K ? 4 : (T) == T_IQ4_NL || (T) == T_IQ4_XS ? 128 : (T) == T_MXFP4 ? 12 \
    : (T) == T_TQ1_0 || (T) == T_TQ2_0 ? 1 : (T) == T_IQ1_S || (T) == T_IQ1_M ? 9 : GRID(T) ? 64 : 0)
// Whether runs have a scale per 16 elements.
#define SIXTEEN(T) ((T) == T_Q6_K || (T) == T_Q2_K || (T) == T_Q3_K || (T) == T_IQ1_M || (T) == T_IQ2_XS \
    || (T) == T_IQ2_S)

// The 4 bytes at byte o of a block.
FN idx bytes4(GLOBAL const ushort* p, idx o) {
    if (o % 2 == 0) return read32(p + o / 2);
    return (idx)p[o / 2] >> 8 | (idx)p[o / 2 + 1] << 8 | ((idx)p[o / 2 + 2] & 255) << 24;
}
// Four nibbles looked up in a table of 16 bytes, given as 4 words. Through selects: an indexed
// array would go to slow memory.
FN idx lut(idx n, idx t0, idx t1, idx t2, idx t3) {
    idx y = 0;
    UNROLL for (int e = 0; e < 4; e++) {
        idx c = (n >> (8 * e)) & 15;
        idx t = c < 8 ? (c < 4 ? t0 : t1) : (c < 12 ? t2 : t3);
        y |= ((t >> (c % 4 * 8)) & 255) << (8 * e);
    }
    return y;
}
// The kvalues_iq4nl table of ggml plus 128, and the doubled E2M1 values plus 12.
#define IQ4_TABLE 0x3F2D1801u, 0x766A5D4Fu, 0xA6998D81u, 0xF1D9C5B5u
#define FP4_TABLE 0x0F0E0D0Cu, 0x18141210u, 0x090A0B0Cu, 0x00040608u
// TQ1_0: elements 0..160 are 5 trits of bytes 0..32, 160..240 5 of bytes 32..48, the last 16
// are 4 of bytes 48..52. Byte times 3^n modulo 256 has trit n on top.
INLINE idx tq1_codes(GLOBAL const ushort* p, idx s, idx w) {
    idx e = s * 32 + 4 * w, at, n;
    if (e < 160) {
        at = e % 32;
        n = e / 32;
    } else if (e < 240) {
        at = 32 + (e - 160) % 16;
        n = (e - 160) / 16;
    } else {
        at = 48;
        n = (e - 240) / 4;
    }
    idx v = bytes4(p, at), times = n == 0 ? 1 : n == 1 ? 3 : n == 2 ? 9 : n == 3 ? 27 : 81, y = 0;
    UNROLL for (int c = 0; c < 4; c++) y |= (((((v >> (8 * c)) & 255) * times) & 255) * 3 >> 8) << (8 * c);
    return y;
}

// Four fields of 2 bits, or of 3, one per byte.
FN idx twos(idx x) { return (x & 3) | (x & 12) << 6 | (x & 48) << 12 | (x & 192) << 18; }
FN idx threes(idx x) { return (x & 7) | (x & 56) << 5 | (x & 448) << 10 | (x & 3584) << 15; }
// Seven signs, and an eighth that makes the number of ones even.
FN idx even(idx x) {
    idx y = x ^ x >> 4;
    y ^= y >> 2;
    return x | ((y ^ y >> 1) & 1) << 7;
}
// Codes from a grid: LEVELS (grids.c) has the levels of 8 elements, or of 4 in the IQ3 ones, and
// src/quant/iq.rs says how blocks are laid out. IQ1 levels are eighths, moved up by 1/8 or down.
INLINE idx grid_codes(const int T, GLOBAL const ushort* p, idx s, idx w) {
    idx l = w / 2, h = w % 2;
    if (T == T_IQ1_S || T == T_IQ1_M) {
        idx high = T == T_IQ1_S ? p[17 + s] : p[16 + s] >> (4 * l);
        idx up = T == T_IQ1_S ? ~high >> 15 : ~high >> 3;
        idx at = T == T_IQ1_S ? read8(p, 2 + 4 * s + l) | ((high >> (3 * l)) & 7) << 8
            : read8(p, 4 * s + l) | (high & 7) << 8;
        return twos(LEVELS[IQ1S_GRID + at] >> (8 * h)) << 3 | (up & 1) * 0x02020202u;
    }
    idx y, signs;
    if (T == T_IQ3_XXS || T == T_IQ3_S) {
        idx at = read8(p, 2 + 8 * s + w);
        if (T == T_IQ3_XXS) {
            y = threes(LEVELS[IQ3XXS_GRID + at]);
            // 4, 12, 20... 52, and 62 for the last.
            y = 0x04040404u + 8 * y + 2 * (y & y >> 1 & y >> 2 & 0x01010101u);
            signs = even((read32(p + 33 + 2 * s) >> (7 * l)) & 127);
        } else {
            y = 0x01010101u + 2 * threes(LEVELS[IQ3S_GRID + (at | ((read8(p, 66 + s) >> w) & 1) << 8)]);
            signs = read8(p, 74 + 4 * s + l);
        }
    } else {
        idx at;
        if (T == T_IQ2_XXS) {
            at = IQ2XXS_GRID + read8(p, 2 + 8 * s + l);
            signs = even((read32(p + 3 + 4 * s) >> (7 * l)) & 127);
        } else if (T == T_IQ2_XS) {
            idx q = p[1 + 4 * s + l];
            at = IQ2XS_GRID + (q & 511);
            signs = even(q >> 9);
        } else {
            at = IQ2S_GRID + (read8(p, 2 + 4 * s + l) | ((read8(p, 66 + s) >> (2 * l)) & 3) << 8);
            signs = read8(p, 34 + 4 * s + l);
        }
        // 8, 25 and 43.
        y = twos(LEVELS[at] >> (8 * h));
        y = 0x08080808u + 17 * y + (y >> 1 & 0x01010101u);
    }
    idx minus = (fifth_bits(signs >> (4 * h)) >> 4) * 255;
    return ((0x40404040u + y) & ~minus) | ((0x40404040u - y) & minus);
}
// The odd scale of half h of run s, times that of the block.
INLINE float grid_scale(const int T, GLOBAL const ushort* p, idx s, idx h) {
    idx d = p[0], q;
    if (T == T_IQ1_S) {
        q = (p[17 + s] >> 12) & 7;
    } else if (T == T_IQ1_M) {
        d = p[24] >> 12 | (p[25] >> 8 & 0xF0) | (p[26] >> 4 & 0xF00) | (p[27] & 0xF000);
        q = (p[24 + s / 2] >> (6 * (s % 2) + 3 * h)) & 7;
    } else if (T == T_IQ2_XXS) {
        q = read8(p, 9 + 8 * s) >> 4;
    } else if (T == T_IQ3_XXS) {
        q = read8(p, 69 + 4 * s) >> 4;
    } else if (T == T_IQ3_S) {
        q = (read8(p, 106 + s / 2) >> (4 * (s % 2))) & 15;
    } else {
        q = (read8(p, (T == T_IQ2_XS ? 66 : 74) + s) >> (4 * h)) & 15;
    }
    return f16_to_f32(d) * (T == T_IQ3_S ? 1.0f : T == T_IQ3_XXS ? 0.25f : 0.125f) * (float)(2 * q + 1);
}

// The codes of elements 4w..4w+4 of run s, one per byte.
INLINE idx codes(const int T, GLOBAL const ushort* p, idx s, idx w) {
    GLOBAL const idx* q = (GLOBAL const idx*)p;
    if (GRID(T)) return grid_codes(T, p, s, w);
    if (T == T_Q8_0) return read32(p + 1 + 2 * w) ^ 0x80808080u;
    if (T == T_Q2_K || T == T_Q3_K || T == T_TQ2_0) {
        idx at = (T == T_Q2_K ? 16 : T == T_Q3_K ? 32 : 0) + s / 4 * 32 + 4 * w;
        idx c = (bytes4(p, at) >> (s % 4 * 2)) & 0x03030303u;
        return T == T_Q3_K ? c | ((bytes4(p, 4 * w) >> s) & 0x01010101u) << 2 : c;
    }
    if (T == T_IQ4_NL || T == T_IQ4_XS || T == T_MXFP4) {
        idx at = T == T_IQ4_NL ? 2 : T == T_IQ4_XS ? 8 + 16 * s : 17 * s + 1;
        idx n = (bytes4(p, at + 4 * (w % 4)) >> (w / 4 * 4)) & 0x0F0F0F0Fu;
        return T == T_MXFP4 ? lut(n, FP4_TABLE) : lut(n, IQ4_TABLE);
    }
    if (T == T_TQ1_0) return tq1_codes(p, s, w);
    if (T == T_Q4_K || T == T_Q5_K) {
        idx low = (q[(T == T_Q4_K ? 4 : 12) + s / 2 * 8 + w] >> (s % 2 * 4)) & 0x0F0F0F0Fu;
        return T == T_Q4_K ? low : low | ((q[4 + w] >> s) & 0x01010101u) << 4;
    }
    if (T == T_Q6_K) {
        idx r = s % 4;
        idx low = read32(p + s / 4 * 32 + r % 2 * 16 + 2 * w) >> (r / 2 * 4);
        idx high = read32(p + 64 + s / 4 * 16 + 2 * w) >> (2 * r);
        return (low & 0x0F0F0F0Fu) | (high & 0x03030303u) << 4;
    }
    idx at = T == T_Q4_0 ? 1 : T == T_Q4_1 ? 2 : T == T_Q5_0 ? 3 : 4;
    idx low = (read32(p + at + 2 * (w % 4)) >> (w / 4 * 4)) & 0x0F0F0F0Fu;
    if (T == T_Q5_0) low |= fifth_bits(read32(p + 1) >> (4 * w));
    if (T == T_Q5_1) low |= fifth_bits(read32(p + 2) >> (4 * w));
    return low;
}
// The scale of half `h` of run s: only SIXTEEN formats have two.
INLINE float scale(const int T, GLOBAL const ushort* p, idx s, idx h) {
    if (GRID(T)) return grid_scale(T, p, s, h);
    if (T == T_Q6_K) return f16_to_f32(p[104]) * (float)((int)(read8(p, 192 + 2 * s + h) ^ 128) - 128);
    if (T == T_Q2_K) return f16_to_f32(p[40]) * (float)(read8(p, 2 * s + h) & 15);
    if (T == T_Q3_K) {
        idx j = 2 * s + h, low = j < 8 ? read8(p, 96 + j) & 15 : read8(p, 88 + j) >> 4;
        idx high = (read8(p, 104 + j % 4) >> (2 * (j / 4))) & 3;
        return f16_to_f32(p[54]) * (float)((int)(low | high << 4) - 32);
    }
    if (T == T_IQ4_XS) {
        idx ls = ((read8(p, 4 + s / 2) >> (4 * (s % 2))) & 15) | (((idx)p[1] >> (2 * s)) & 3) << 4;
        return f16_to_f32(p[0]) * (float)((int)ls - 32);
    }
    if (T == T_MXFP4) {
        idx e = read8(p, 17 * s);
        return AS_FLOAT(e < 2 ? 0x00200000u << e : (e - 1) << 23);
    }
    if (T == T_TQ1_0 || T == T_TQ2_0) return f16_to_f32(p[T == T_TQ1_0 ? 26 : 32]);
    float d = f16_to_f32(p[0]);
    if (T < T_Q4_K || T == T_IQ4_NL) return d;
    idx low = read8(p, s < 4 ? 4 + s : 8 + s);
    return d * (float)(s < 4 ? low & 63 : (low & 15) | (read8(p, s) >> 6) << 4);
}
// What is added to every element of half `h` of run s.
INLINE float offset(const int T, GLOBAL const ushort* p, idx s, idx h) {
    if (T == T_Q4_1 || T == T_Q5_1) return f16_to_f32(p[1]);
    if (T == T_Q2_K) return -f16_to_f32(p[41]) * (float)(read8(p, 2 * s + h) >> 4);
    if (T != T_Q4_K && T != T_Q5_K) return 0.0f;
    idx low = read8(p, 8 + s);
    return -f16_to_f32(p[1]) * (float)(s < 4 ? low & 63 : low >> 4 | (read8(p, 4 + s) >> 6) << 4);
}

INLINE void unpack_run(const int T, GLOBAL float* o, GLOBAL const ushort* a, idx i) {
    idx run = i / 8, s = run % RUNS(T), w = i % 8;
    a += run / RUNS(T) * WORDS(T);
    idx c = codes(T, a, s, w);
    float d = scale(T, a, s, w / 4), m = offset(T, a, s, w / 4);
    UNROLL for (int e = 0; e < 4; e++)
        o[i * 4 + e] = d * (float)((int)((c >> (8 * e)) & 255) - ZERO(T)) + m;
}

// ---- Element types without blocks ----
//
// Numbered from 32, as in `element_code` of mod.rs. The steps are those of src/backend/elements.rs.

#define T_F64 32
#define T_I8 33
#define T_I16 34
#define T_U16 35
#define T_U32 36
#define T_I64 37
#define T_U64 38
#define T_I4 39
#define T_U4 40
#define T_I2 41
#define T_U2 42
#define T_E4M3FN 43
#define T_E4M3FNUZ 44
#define T_E5M2 45
#define T_E5M2FNUZ 46
#define T_E2M1 47
// What the top codes of a small float mean.
#define S_IEEE 0
#define S_FN 1
#define S_FNUZ 2
#define S_FINITE 3

FN idx elem_bits(int t) {
    return t == T_I16 || t == T_U16 ? 16 : t >= T_I4 && t <= T_U4 || t == T_E2M1 ? 4 : t == T_I2 || t == T_U2 ? 2 : 8;
}
FN idx round_even(idx v, idx shift) {
    idx kept = v >> shift, rest = v & ((1u << shift) - 1), tie = 1u << (shift - 1);
    return kept + (rest > tie || (rest == tie && (kept & 1)));
}
// Exponent bits, mantissa bits, bias and kind of a small float.
#define MF_E(t) ((t) == T_E2M1 ? 2u : (t) <= T_E4M3FNUZ ? 4u : 5u)
#define MF_M(t) ((t) == T_E2M1 ? 1u : (t) <= T_E4M3FNUZ ? 3u : 2u)
#define MF_BIAS(t) ((t) == T_E4M3FN ? 7u : (t) == T_E4M3FNUZ ? 8u : (t) == T_E5M2 ? 15u : (t) == T_E5M2FNUZ ? 16u : 1u)
#define MF_KIND(t) ((t) == T_E5M2 ? S_IEEE : (t) == T_E4M3FN ? S_FN : (t) == T_E2M1 ? S_FINITE : S_FNUZ)
FN idx mf_max_code(int t) {
    idx all = (1u << (MF_E(t) + MF_M(t))) - 1, k = MF_KIND(t);
    return k == S_IEEE ? all - (1u << MF_M(t)) : k == S_FN ? all - 1 : all;
}
FN idx mf_decode(int t, idx code) {
    idx e = MF_E(t), m = MF_M(t), bias = MF_BIAS(t), k = MF_KIND(t), width = e + m;
    idx sign = ((code >> width) & 1) << 31, mag = code & ((1u << width) - 1), top = mf_max_code(t) + 1;
    if ((k == S_IEEE && mag > top) || (k == S_FN && mag == top) || (k == S_FNUZ && code == 1u << width))
        return sign | 0x7FC00000u;
    if (k == S_IEEE && mag == top) return sign | 0x7F800000u;
    idx exp = mag >> m, man = mag & ((1u << m) - 1);
    if (exp == 0) return sign | AS_BITS((float)man * AS_FLOAT((128 - bias - m) << 23));
    return sign | (exp + 127 - bias) << 23 | man << (23 - m);
}
FN idx mf_encode(int t, idx x) {
    idx e = MF_E(t), m = MF_M(t), bias = MF_BIAS(t), k = MF_KIND(t), width = e + m;
    idx s = x >> 31, a = x & 0x7FFFFFFFu, top = mf_max_code(t) + 1;
    idx nan = k == S_IEEE ? s << width | top | 1u << (m - 1) : k == S_FN ? s << width | top
        : k == S_FNUZ ? 1u << width : (s ^ 1) << width;
    if (a > 0x7F800000u) return nan;
    idx q = 0;
    if (a >> 23 >= 128 - bias) {
        q = round_even(a - ((127 - bias) << 23), 23 - m);
    } else if (a >> 23 != 0) {
        idx shift = 151 - m - bias - (a >> 23);
        if (shift <= 24) q = round_even((a & 0x7FFFFF) | 0x800000, shift);
    }
    if (q > top - 1) return k == S_IEEE ? s << width | top : k == S_FINITE ? s << width | (top - 1) : nan;
    if (q == 0 && k == S_FNUZ) return 0;
    return s << width | q;
}
FN idx f64_to_f32(idx lo, idx hi) {
    idx sign = hi & 0x80000000u, exp = (hi >> 20) & 0x7FF, top = hi & 0xFFFFF;
    if (exp == 0x7FF) return (top | lo) == 0 ? sign | 0x7F800000u : sign | 0x7FC00000u | top << 3 | lo >> 29;
    idx mant = 0x800000 | top << 3 | lo >> 29, low = lo & 0x1FFFFFFF;
    int e = (int)exp - 1023 + 127;
    if (e >= 255) return sign | 0x7F800000u;
    if (e >= 1) {
        idx up = low > 0x10000000 || (low == 0x10000000 && (mant & 1));
        return sign | ((((idx)e) << 23 | (mant & 0x7FFFFF)) + up);
    }
    idx shift = (idx)(1 - e);
    if (exp == 0 || shift > 24) return sign;
    idx kept = mant >> shift, rest = mant & ((1u << shift) - 1), tie = 1u << (shift - 1);
    return sign | (kept + (rest > tie || (rest == tie && (low != 0 || (kept & 1)))));
}
// Word `high` (0 or 1) of the double with the value of float bits x.
FN idx f32_to_f64(idx x, idx high) {
    idx sign = x & 0x80000000u, exp = (x >> 23) & 0xFF, man = x & 0x7FFFFF, e;
    if (exp == 0xFF) e = 0x7FF;
    else if (exp == 0 && man == 0) e = 0;
    else if (exp == 0) {
        e = 1023 - 126;
        while ((man & 0x800000) == 0) { man <<= 1; e--; }
        man &= 0x7FFFFF;
    } else e = exp + 1023 - 127;
    return high ? sign | e << 20 | man >> 3 : man << 29;
}
// The lane bits of element j of a buffer of type t.
FN idx widen(int t, GLOBAL const idx* w, idx j) {
    if (t == T_F64) return f64_to_f32(w[2 * j], w[2 * j + 1]);
    if (t == T_U32) return w[j] > 0x7FFFFFFFu ? 0x7FFFFFFFu : w[j];
    if (t == T_I64 || t == T_U64) {
        idx lo = w[2 * j], hi = w[2 * j + 1];
        if (t == T_I64 && hi == (idx)((int)lo >> 31)) return lo;
        if (t == T_U64 && hi == 0 && lo <= 0x7FFFFFFFu) return lo;
        return t == T_I64 && (hi >> 31) ? 0x80000000u : 0x7FFFFFFFu;
    }
    idx bits = elem_bits(t), at = j * bits;
    idx code = (w[at / 32] >> (at % 32)) & ((1u << bits) - 1);
    if (t >= T_E4M3FN) return mf_decode(t, code);
    if (t == T_I8 || t == T_I16 || t == T_I4 || t == T_I2) return (idx)((int)(code << (32 - bits)) >> (32 - bits));
    return code;
}
// Word j of a buffer of type t holding the len lane values of a; integers wrap around.
FN idx narrow(int t, GLOBAL const idx* a, idx j, idx len) {
    if (t == T_F64) return f32_to_f64(a[j / 2], j % 2);
    if (t == T_I64 || t == T_U64) return j % 2 ? (idx)((int)a[j / 2] >> 31) : a[j / 2];
    if (t == T_U32) return a[j];
    idx bits = elem_bits(t), per = 32 / bits, y = 0;
    for (idx e = 0; e < per && j * per + e < len; e++) {
        idx x = a[j * per + e];
        y |= (t >= T_E4M3FN ? mf_encode(t, x) : x & ((1u << bits) - 1)) << (e * bits);
    }
    return y;
}

// v: items, type, len. To f32, or to int for bytes: four elements per item.
KERNEL unpack(GLOBAL float* o, GLOBAL const ushort* a, Params p) {
    ITEM;
    int t = p.v[1];
    if (t >= T_F64) {
        UNROLL for (int e = 0; e < 4; e++)
            if (i * 4 + e < p.v[2]) ((GLOBAL idx*)o)[i * 4 + e] = widen(t, (GLOBAL const idx*)a, i * 4 + e);
    } else if (t == T_BYTE) {
        idx x = ((GLOBAL const idx*)a)[i];
        UNROLL for (int e = 0; e < 4; e++)
            if (i * 4 + e < p.v[2]) ((GLOBAL idx*)o)[i * 4 + e] = (x >> (8 * e)) & 255;
    } else if (t <= T_BF16) {
        UNROLL for (int e = 0; e < 4; e++)
            if (i * 4 + e < p.v[2]) o[i * 4 + e] = half_to_f32(t, a[i * 4 + e]);
    } else switch (t) {
        case T_Q8_0: unpack_run(T_Q8_0, o, a, i); break;
        case T_Q4_0: unpack_run(T_Q4_0, o, a, i); break;
        case T_Q4_1: unpack_run(T_Q4_1, o, a, i); break;
        case T_Q5_0: unpack_run(T_Q5_0, o, a, i); break;
        case T_Q5_1: unpack_run(T_Q5_1, o, a, i); break;
        case T_Q4_K: unpack_run(T_Q4_K, o, a, i); break;
        case T_Q5_K: unpack_run(T_Q5_K, o, a, i); break;
        case T_Q6_K: unpack_run(T_Q6_K, o, a, i); break;
        case T_Q2_K: unpack_run(T_Q2_K, o, a, i); break;
        case T_Q3_K: unpack_run(T_Q3_K, o, a, i); break;
        case T_IQ4_NL: unpack_run(T_IQ4_NL, o, a, i); break;
        case T_IQ4_XS: unpack_run(T_IQ4_XS, o, a, i); break;
        case T_MXFP4: unpack_run(T_MXFP4, o, a, i); break;
        case T_TQ1_0: unpack_run(T_TQ1_0, o, a, i); break;
        case T_TQ2_0: unpack_run(T_TQ2_0, o, a, i); break;
        case T_IQ1_S: unpack_run(T_IQ1_S, o, a, i); break;
        case T_IQ1_M: unpack_run(T_IQ1_M, o, a, i); break;
        case T_IQ2_XXS: unpack_run(T_IQ2_XXS, o, a, i); break;
        case T_IQ2_XS: unpack_run(T_IQ2_XS, o, a, i); break;
        case T_IQ2_S: unpack_run(T_IQ2_S, o, a, i); break;
        case T_IQ3_XXS: unpack_run(T_IQ3_XXS, o, a, i); break;
        case T_IQ3_S: unpack_run(T_IQ3_S, o, a, i); break;
    }
}

// v: words, conversion, len. One item per word of the result; elements past the end are 0.
KERNEL convert(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    ITEM;
    idx len = p.v[2], y = 0;
    switch (p.v[1]) {
        case 0: y = (idx)TO_INT(((GLOBAL const float*)a)[i]); break;
        case 1: ((GLOBAL float*)o)[i] = (float)(int)a[i]; return;
        case 2: case 3:
            UNROLL for (idx e = 0; e < 2; e++)
                if (2 * i + e < len)
                    y |= (p.v[1] == 2 ? f16_from_bits(a[2 * i + e]) : bf16_from_bits(a[2 * i + e])) << (16 * e);
            break;
        case 4: case 5:
            UNROLL for (idx e = 0; e < 4; e++)
                if (4 * i + e < len) y |= (p.v[1] == 4 ? a[4 * i + e] & 255 : a[4 * i + e] != 0) << (8 * e);
            break;
        default: y = narrow(p.v[1], a, i, len); break;
    }
    o[i] = y;
}

// Products C = A W^T with packed W, for few rows of A: every weight is unpacked once per 4 rows.
// 32 neighbouring items share a row of W and add up what they got, so they read it side by side.
//
// v: m, k, n, groups along m
// X is the rows of A at a time: 4, or 1 when there is only one.
INLINE void packed(const int T, const int X, GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w,
                   Params p, LOCAL float* r) {
    idx m = p.v[0], k = p.v[1], n = p.v[2], g = GROUP_ID, t = LOCAL_ID, lane = t % 32;
    idx i0 = g % p.v[3] * X, j = g / p.v[3] * (GROUP / 32) + t / 32;
    float acc[4];
    idx row[4];
    UNROLL for (int i = 0; i < X; i++) {
        acc[i] = 0.0f;
        row[i] = (i0 + i < m ? i0 + i : m - 1) * k;
    }
    if (j < n && T <= T_BF16) {
        w += j * k;
        for (idx l = lane; l < k; l += 32) {
            float y = half_to_f32(T, w[l]);
            UNROLL for (int i = 0; i < X; i++) acc[i] = FMA(a[row[i] + l], y, acc[i]);
        }
    } else if (j < n) {
        // Runs are counted from the start of the matrix: a row of MXFP4 may start in a pair.
        idx first = j * (k / 32);
        for (idx run = lane; run < k / 32; run += 32) {
            GLOBAL const ushort* b = w + (first + run) / RUNS(T) * WORDS(T);
            idx s = (first + run) % RUNS(T);
            float d0 = scale(T, b, s, 0), d1 = SIXTEEN(T) ? scale(T, b, s, 1) : d0;
            float shift0 = offset(T, b, s, 0), shift1 = T == T_Q2_K ? offset(T, b, s, 1) : shift0;
            UNROLL for (idx q = 0; q < 8; q++) {
                idx c = codes(T, b, s, q);
                float d = q < 4 ? d0 : d1, shift = q < 4 ? shift0 : shift1;
                float4 y;
                y.x = FMA((float)((int)(c & 255) - ZERO(T)), d, shift);
                y.y = FMA((float)((int)((c >> 8) & 255) - ZERO(T)), d, shift);
                y.z = FMA((float)((int)((c >> 16) & 255) - ZERO(T)), d, shift);
                y.w = FMA((float)((int)(c >> 24) - ZERO(T)), d, shift);
                UNROLL for (int i = 0; i < X; i++) {
                    // Aligned, which `vload4` would not assume: rows are whole blocks.
                    float4 x = *(GLOBAL const float4*)(a + row[i] + run * 32 + q * 4);
                    acc[i] = FMA(x.x, y.x, FMA(x.y, y.y, FMA(x.z, y.z, FMA(x.w, y.w, acc[i]))));
                }
            }
        }
    }
    UNROLL for (int i = 0; i < X; i++) r[t * 4 + i] = acc[i];
    SYNC;
    for (idx d = 16; d > 0; d /= 2) {
        if (lane < d) UNROLL for (int i = 0; i < X; i++) r[t * 4 + i] += r[(t + d) * 4 + i];
        SYNC;
    }
    if (lane == 0 && j < n)
        UNROLL for (int i = 0; i < X; i++)
            if (i0 + i < m) o[(i0 + i) * n + j] = r[t * 4 + i];
}
#define PACKED(name, T) \
KERNEL BOUNDS name(GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w, Params p) { \
    SHARED float r[4 * GROUP]; \
    if (p.v[0] == 1) packed(T, 1, o, a, w, p, r); \
    else packed(T, 4, o, a, w, p, r); \
}
PACKED(packed_f16, T_F16)
PACKED(packed_bf16, T_BF16)
PACKED(packed_q8_0, T_Q8_0)
PACKED(packed_q4_0, T_Q4_0)
PACKED(packed_q4_1, T_Q4_1)
PACKED(packed_q5_0, T_Q5_0)
PACKED(packed_q5_1, T_Q5_1)
PACKED(packed_q4_k, T_Q4_K)
PACKED(packed_q5_k, T_Q5_K)
PACKED(packed_q6_k, T_Q6_K)
PACKED(packed_q2_k, T_Q2_K)
PACKED(packed_q3_k, T_Q3_K)
PACKED(packed_iq4_nl, T_IQ4_NL)
PACKED(packed_iq4_xs, T_IQ4_XS)
PACKED(packed_mxfp4, T_MXFP4)
PACKED(packed_tq1_0, T_TQ1_0)
PACKED(packed_tq2_0, T_TQ2_0)
PACKED(packed_iq1_s, T_IQ1_S)
PACKED(packed_iq1_m, T_IQ1_M)
PACKED(packed_iq2_xxs, T_IQ2_XXS)
PACKED(packed_iq2_xs, T_IQ2_XS)
PACKED(packed_iq2_s, T_IQ2_S)
PACKED(packed_iq3_xxs, T_IQ3_XXS)
PACKED(packed_iq3_s, T_IQ3_S)

// ---- Transformer decoders ----

// v: n, whether there is a scale, eps. One group per row.
KERNEL rms_norm(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* w, Params p) {
    SHARED float r[GROUP];
    idx n = p.v[0], t = LOCAL_ID;
    a += GROUP_ID * n;
    o += GROUP_ID * n;
    float s = 0.0f;
    for (idx j = t; j < n; j += GROUP) s = FMA(a[j], a[j], s);
    s = 1.0f / F(sqrt)(group_reduce(r, s, 0) / (float)n + AS_FLOAT(p.v[2]));
    for (idx j = t; j < n; j += GROUP) o[j] = p.v[1] ? a[j] * s * w[j] : a[j] * s;
}

// v: len, d, time, pairs, whether pairs are neighbours. Rows of [outer, time, d].
KERNEL rope(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* c, GLOBAL const float* s, Params p) {
    ITEM;
    idx d = p.v[1], pairs = p.v[3], e = i % d, at = i / d % p.v[2] * pairs;
    if (e >= 2 * pairs) {
        o[i] = a[i];
        return;
    }
    bool second = p.v[4] ? e % 2 == 1 : e >= pairs;
    idx step = p.v[4] ? 1 : pairs;
    at += p.v[4] ? e / 2 : e % pairs;
    float x = a[i], y = a[second ? i - step : i + step];
    o[i] = second ? x * c[at] + y * s[at] : x * c[at] - y * s[at];
}

// v: len
KERNEL swiglu(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    ITEM;
    o[i] = a[i] / (1.0f + F(exp)(-a[i])) * b[i];
}

// Four values of a cache in f16, or else in f32, from value `at`, a multiple of 4.
INLINE float4 cached(const int F16, GLOBAL const ushort* b, idx at) {
    if (!F16) return *(GLOBAL const float4*)((GLOBAL const float*)b + at);
    float4 y;
    y.x = f16_to_f32(b[at]);
    y.y = f16_to_f32(b[at + 1]);
    y.z = f16_to_f32(b[at + 2]);
    y.w = f16_to_f32(b[at + 3]);
    return y;
}

// Attention of one query, a group for each. GROUP keys at a time: every item scores one, and then
// adds up some of the values for four of the d columns. The sums are kept relative to the largest
// score so far, so nothing is stored per key.
//
// `seen` rows of keys and values from `first` on, in values.
INLINE void attend(const int F16, GLOBAL float* o, GLOBAL const float* q, GLOBAL const ushort* k,
                   GLOBAL const ushort* v, idx d, float scale, idx first, idx seen, LOCAL float* r, LOCAL float* w) {
    idx g = GROUP_ID, t = LOCAL_ID;
    idx quads = d / 4, lanes = GROUP / quads, col = t % quads, lane = t / quads;
    q += g * d;
    o += g * d;
    float top = NEG_INF, total = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (idx base = 0; base < seen; base += GROUP) {
        float s = NEG_INF;
        if (base + t < seen) {
            idx at = first + (base + t) * d;
            s = 0.0f;
            for (idx j = 0; j < d; j += 4) {
                float4 x = *(GLOBAL const float4*)(q + j), y = cached(F16, k, at + j);
                s = FMA(x.x, y.x, FMA(x.y, y.y, FMA(x.z, y.z, FMA(x.w, y.w, s))));
            }
            s *= scale;
        }
        float m = group_reduce(r, s, 1);
        m = m > top ? m : top;
        // The first time the sums are 0, and the difference is infinite.
        float fade = base == 0 ? 0.0f : F(exp)(top - m);
        top = m;
        s = F(exp)(s - m);
        w[t] = s;
        // Its barriers also let every item see all of w.
        total = total * fade + group_reduce(r, s, 0);
        a0 *= fade;
        a1 *= fade;
        a2 *= fade;
        a3 *= fade;
        idx count = seen - base < GROUP ? seen - base : GROUP;
        if (lane < lanes) {
            for (idx j = lane; j < count; j += lanes) {
                float4 y = cached(F16, v, first + (base + j) * d + 4 * col);
                a0 = FMA(w[j], y.x, a0);
                a1 = FMA(w[j], y.y, a1);
                a2 = FMA(w[j], y.z, a2);
                a3 = FMA(w[j], y.w, a3);
            }
        }
        SYNC;
    }
    w[4 * t] = a0;
    w[4 * t + 1] = a1;
    w[4 * t + 2] = a2;
    w[4 * t + 3] = a3;
    SYNC;
    if (lane == 0) {
        for (idx l = 1; l < lanes; l++) {
            idx at = 4 * (l * quads + col);
            a0 += w[at];
            a1 += w[at + 1];
            a2 += w[at + 2];
            a3 += w[at + 3];
        }
        o[4 * col] = a0 / total;
        o[4 * col + 1] = a1 / total;
        o[4 * col + 2] = a2 / total;
        o[4 * col + 3] = a3 / total;
    }
}
// v: heads, kv_heads, tq, tk, room, d, causal, scale
#define ATTEND(name, F16) \
KERNEL name(GLOBAL float* o, GLOBAL const float* q, GLOBAL const ushort* k, GLOBAL const ushort* v, Params p) { \
    SHARED float r[GROUP]; \
    SHARED float w[4 * GROUP]; \
    idx g = GROUP_ID, heads = p.v[0], kv = p.v[1], tq = p.v[2], d = p.v[5]; \
    idx head = g / tq, seen = p.v[6] ? p.v[3] - tq + g % tq + 1 : p.v[3]; \
    idx first = (head / heads * kv + head % heads / (heads / kv)) * p.v[4] * d; \
    attend(F16, o, q, k, v, d, AS_FLOAT(p.v[7]), first, seen, r, w); \
}
ATTEND(attend_f32, 0)
ATTEND(attend_f16, 1)

// Each query with rows of its own: `at` says the first one and how many it sees.
//
// v: queries of a head, heads that share a key head, room, d, scale
#define ATTEND_ROWS(name, F16) \
KERNEL name(GLOBAL float* o, GLOBAL const float* q, GLOBAL const ushort* k, GLOBAL const ushort* v, \
            GLOBAL const idx* at, Params p) { \
    SHARED float r[GROUP]; \
    SHARED float w[4 * GROUP]; \
    idx g = GROUP_ID, n = p.v[0], d = p.v[3], i = g % n; \
    idx first = (g / n / p.v[1] * p.v[2] + at[2 * i]) * d; \
    attend(F16, o, q, k, v, d, AS_FLOAT(p.v[4]), first, at[2 * i + 1], r, w); \
}
ATTEND_ROWS(attend_rows_f32, 0)
ATTEND_ROWS(attend_rows_f16, 1)

// Rows [heads, n, width] over the last one that each query of `attend_rows` sees.
//
// v: words, n, room, width
KERNEL write_rows(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* at, Params p) {
    ITEM;
    idx n = p.v[1], width = p.v[3], row = i / width, r = row % n;
    o[(row / n * p.v[2] + at[2 * r] + at[2 * r + 1] - 1) * width + i % width] = a[i];
}

// v: n, tq, keys that the first query sees, causal, scale. Softmax in place of the scores
// [.., tq, n] times the scale, one group per row, with 0 for the keys a query does not see.
KERNEL softmax_scores(GLOBAL float* o, Params p) {
    SHARED float r[GROUP];
    idx n = p.v[0], t = LOCAL_ID, seen = p.v[3] ? p.v[2] + GROUP_ID % p.v[1] : n;
    float scale = AS_FLOAT(p.v[4]), m = NEG_INF, s = 0.0f;
    o += GROUP_ID * n;
    for (idx j = t; j < seen; j += GROUP) m = o[j] * scale > m ? o[j] * scale : m;
    m = group_reduce(r, m, 1);
    for (idx j = t; j < seen; j += GROUP) s += F(exp)(o[j] * scale - m);
    s = 1.0f / group_reduce(r, s, 0);
    for (idx j = t; j < n; j += GROUP) o[j] = j < seen ? F(exp)(o[j] * scale - m) * s : 0.0f;
}
