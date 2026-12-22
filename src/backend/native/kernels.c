// Kernels shared by CUDA, HIP and OpenCL. The macros hide the differences.
// GROUP is the number of work items per group and SIDE its square root.

#ifdef __OPENCL_VERSION__
#define KERNEL __kernel void
#define GLOBAL __global
#define FN
#define GROUP_ID ((idx)get_group_id(0))
#define LOCAL_ID ((idx)get_local_id(0))
#define AS_FLOAT(x) as_float(x)
#define F(name) name
#define FMA(a, b, c) mad(a, b, c)
typedef uint idx;
#else
#define KERNEL extern "C" __global__ void
#define GLOBAL
#define FN static __device__ __inline__
#define GROUP_ID (blockIdx.x)
#define LOCAL_ID (threadIdx.x)
#define F(name) name##f
#define FMA(a, b, c) fmaf(a, b, c)
typedef unsigned int idx;
FN float AS_FLOAT(idx x) { union { idx i; float f; } u; u.i = x; return u.f; }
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
        acc = p.v[1] ? (v > acc ? v : acc) : acc + v;
    }
    o[i] = acc;
}

// v: len, offset, rank
KERNEL gather(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx rank = p.v[2], at = p.v[1];
    OFFSET(at, i, 0)
    o[i] = a[at];
}

// v: len (of the view), offset, rank. The output was cleared before.
KERNEL scatter(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx rank = p.v[2], at = p.v[1];
    OFFSET(at, i, 0)
    o[at] = a[i];
}

// v: len
KERNEL clear(GLOBAL float* o, Params p) {
    ITEM;
    o[i] = 0.0f;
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
//    32..42 C: row grid, column grid. A grid is s1, s2, t0, t1, t2: two inner sizes, three strides.
// Groups run over batch, part of k, rows and columns of tiles. Part z of the output is at z * m * n.

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define LOAD4(p) vload4(0, p)
#define INLINE inline __attribute__((always_inline))
#else
#define SHARED __shared__
#define SYNC __syncthreads()
#define LOAD4(p) (*(const float4*)(p))
#define INLINE static __device__ __forceinline__
#endif

#define BK 8
#define KT 256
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

// Where each work item loads from in a tile of `outer x BK`: `L` slots that pair an outer index
// with a k position, packed as k | outer << 8. Consecutive items take consecutive outer indices,
// or consecutive k positions when the operand is contiguous along k.
#define SLOTS(L, BO, along, first, limit, at, pos, off) \
    UNROLL for (int e = 0; e < L; e++) { \
        idx o_ = along ? t / BK + e * (GROUP / BK) : t % BO; \
        idx k_ = along ? t % BK : t / BO + e * (GROUP / BO); \
        pos[e] = k_ | o_ << 8; \
        off[e] = first + o_ < limit ? GRID(first + o_, at) : NONE; \
    }
#define FILL(chunk) \
    for (idx j = t; j < KT; j += GROUP) { \
        idx l = kbeg + (chunk) * KT + j; \
        ka[j] = l < kend ? GRID(l, 15) : 0; \
        kb[j] = l < kend ? GRID(l, 27) : 0; \
    }
#define FETCH(L, src, pos, off, table, val, tile) \
    UNROLL for (int e = 0; e < L; e++) { \
        idx kk = pos[e] & 255, l = (tile) * BK + kk; \
        val[e] = off[e] != NONE && kbeg + l < kend ? src[off[e] + table[l % KT]] : 0.0f; \
    }
#define STORE(L, dst, pos, val, buf) \
    UNROLL for (int e = 0; e < L; e++) dst[((buf) * BK + (pos[e] & 255)) * SPAN + (pos[e] >> 8)] = val[e];

// Inlined into each kernel, so that the tile sizes are constants and the arrays stay in registers.
INLINE void product(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p,
                const int TM, const int TN, SHARED float* as, SHARED float* bs,
                SHARED idx* ka, SHARED idx* kb) {
    const int BM = SIDE * TM, BN = SIDE * TN;
    const int LA = BM * BK / GROUP, LB = BN * BK / GROUP;
    idx m = p.v[0], k = p.v[1], n = p.v[2], gx = p.v[5], gy = p.v[6];
    idx g = GROUP_ID, t = LOCAL_ID, tx = t % SIDE, ty = t / SIDE;
    idx z = g / (gx * gy), part = z % p.v[4], batch = z / p.v[4];
    idx i0 = (g / gx) % gy * BM, j0 = g % gx * BN;
    idx kbeg = part * p.v[3], kend = kbeg + p.v[3] < k ? kbeg + p.v[3] : k;
    idx tiles = kend > kbeg ? (kend - kbeg + BK - 1) / BK : 0;
    a += p.v[8] + batch * p.v[9];
    b += p.v[20] + batch * p.v[21];

    idx pa[8], oa[8], pb[8], ob[8];
    float va[8], vb[8], acc[64];
    SLOTS(LA, BM, (p.v[7] & 1), i0, m, 10, pa, oa)
    SLOTS(LB, BN, (p.v[7] & 2), j0, n, 22, pb, ob)
    UNROLL for (int e = 0; e < 64; e++) acc[e] = 0.0f;

    if (tiles > 0) {
        FILL(0)
        SYNC;
        FETCH(LA, a, pa, oa, ka, va, 0)
        FETCH(LB, b, pb, ob, kb, vb, 0)
        STORE(LA, as, pa, va, 0)
        STORE(LB, bs, pb, vb, 0)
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
            FETCH(LA, a, pa, oa, ka, va, tile + 1)
            FETCH(LB, b, pb, ob, kb, vb, tile + 1)
        }
        SHARED const float* ta = as + cur * BK * SPAN + ty * 4;
        SHARED const float* tb = bs + cur * BK * SPAN + tx * 4;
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
            STORE(LA, as, pa, va, cur ^ 1)
            STORE(LB, bs, pb, vb, cur ^ 1)
        }
        SYNC;
    }

    o += z * m * n;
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
KERNEL name(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) { \
    SHARED float as[2 * BK * SPAN] __attribute__((aligned(16))); \
    SHARED float bs[2 * BK * SPAN] __attribute__((aligned(16))); \
    SHARED idx ka[KT], kb[KT]; \
    product(o, a, b, p, TM, TN, as, bs, ka, kb); \
}
PRODUCT(matmul44, 4, 4)
PRODUCT(matmul48, 4, 8)
PRODUCT(matmul84, 8, 4)
PRODUCT(matmul88, 8, 8)

// v: len, width
KERNEL select_rows(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* t, Params p) {
    ITEM;
    o[i] = a[t[i / p.v[1]] * p.v[1] + i % p.v[1]];
}

// v: len, width, rows. t holds rows + 1 starts, then the source rows of each destination.
KERNEL select_add(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* t, Params p) {
    ITEM;
    idx row = i / p.v[1], col = i % p.v[1];
    float acc = 0.0f;
    for (idx j = t[row]; j < t[row + 1]; j++) acc += a[t[p.v[2] + 1 + j] * p.v[1] + col];
    o[i] = acc;
}

// v: len, c, h, w, kh, kw, stride, lh, lw
KERNEL fold(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx c = p.v[1], h = p.v[2], w = p.v[3], kh = p.v[4], kw = p.v[5], s = p.v[6], lh = p.v[7], lw = p.v[8];
    idx x = i % w, y = (i / w) % h, ch = (i / w / h) % c, img = i / w / h / c;
    float acc = 0.0f;
    for (idx u = 0; u < kh && u <= y; u++) {
        if ((y - u) % s != 0 || (y - u) / s >= lh) continue;
        for (idx v = 0; v < kw && v <= x; v++) {
            if ((x - v) % s != 0 || (x - v) / s >= lw) continue;
            idx win = (img * lh + (y - u) / s) * lw + (x - v) / s;
            acc += a[((win * c + ch) * kh + u) * kw + v];
        }
    }
    o[i] = acc;
}
