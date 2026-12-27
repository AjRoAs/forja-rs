// Products of matrices in F16, BF16 or TF32 with the instructions that multiply them faster than F32: the
// one of the tensor cores of NVIDIA, for 16 rows by 8 columns shared by 32 items, and the one of AMD
// that adds two products to a number of 32 bits. `units.rs` defines TYPE, 0 for F16, 1 for BF16 and 2
// for TF32.
//
// Both take the inner axis by pairs, which go together in a word; in TF32 a word has one value. On AMD a tile
// of BM by BN results takes BK words of the inner axis at a time, a slab, through the shared memory:
// while it multiplies some, the next ones are on their way.
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define LOCAL __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define INLINE static inline __attribute__((always_inline))
#define ASM __asm__
#define BOUNDS __attribute__((reqd_work_group_size(GROUP, 1, 1)))
#else
#define SHARED __shared__
#define LOCAL
#define SYNC __syncthreads()
#define INLINE static __device__ __forceinline__
#define ASM asm
#define BOUNDS __launch_bounds__(GROUP, 2)
#endif
#define UNROLL _Pragma("unroll")
#define LEAST(a, b) ((a) < (b) ? (a) : (b))

#if TYPE == 2
#define ELEMENT idx
#define PER 1
#else
#define ELEMENT ushort
#define PER 2
#endif
// Elements that are read at once, from places that are multiples of it.
#define FOUR (4 * PER)

INLINE ushort narrowed(float x) {
#if TYPE == 1
    idx i = AS_BITS(x);
    return (ushort)((i & 0x7FFFFFFFu) > 0x7F800000u ? i >> 16 | 0x40u : (i + 0x7FFFu + (i >> 16 & 1u)) >> 16);
#elif defined(__HIP__)
    union { _Float16 h; ushort i; } u;
    u.h = (_Float16)x;
    return u.i;
#else
    ushort y;
    ASM("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
#endif
}

// v: 0 rows, 1 columns, 2 inner axis, 3 inner axis of a part, 4 parts, 5 tiles across, 6 down, 7 whether the
// result has the type of the operands instead of F32; then for each operand and the result where it
// starts, elements from a row to the next and from a matrix to the next; 17 tiles.
// Tiles run over matrices, parts of the inner axis, rows and columns.
//
// An operand is ALONG when its rows (for the second one, its columns) are contiguous along the inner
// axis. Reads past the last row or column repeat the last ones, whose results nobody writes; those past
// the end of the inner axis bring zeros.
#define TILE_OF(g) \
    idx m = p.v[0], n = p.v[1], gx = p.v[5], gy = p.v[6]; \
    idx z = (g) / (gx * gy), i0 = (g) / gx % gy * BM, j0 = (g) % gx * BN, whole = z / p.v[4], start = z % p.v[4] * p.v[3]; \
    idx last = LEAST(start + p.v[3], p.v[2]); \
    idx a0 = p.v[8] + whole * p.v[10], b0 = p.v[11] + whole * p.v[13], at = p.v[14] + z * p.v[16]; \
    idx slabs = (last - start + BK * PER - 1) / (BK * PER); \
    float acc[64]; \
    UNROLL for (int e = 0; e < 64; e++) acc[e] = 0.0f;
// Rows and columns with those that fill the last four words.
#define FILLED(count) (((count) + FOUR - 1) / FOUR * FOUR)

INLINE void put(GLOBAL idx* o, idx at, idx stride, idx same, idx i, idx j, idx m, idx n, float x) {
    if (i >= m || j >= n) return;
    at += i * stride + j;
    if (PER == 2 && same) ((GLOBAL ushort*)o)[at] = narrowed(x);
    else o[at] = AS_BITS(x);
}
#define PUT(i, j, x) put(o, at, p.v[15], p.v[7], i, j, m, n, x)

#if defined(__HIP__)
// ---- AMD: each item computes TM by TN results ----
#define BK 4
#define SPAN(B) ((B) + 4)
#if TYPE == 1
typedef __bf16 two __attribute__((ext_vector_type(2)));
#define DOT2_OF __builtin_amdgcn_fdot2_f32_bf16
#else
typedef _Float16 two __attribute__((ext_vector_type(2)));
#define DOT2_OF __builtin_amdgcn_fdot2
#endif
INLINE two pair_of(idx x) { union { idx i; two h; } u; u.i = x; return u.h; }
#if defined(__GFX11__) || defined(__GFX12__)
#define DOT2(x, y, s) DOT2_OF(x, y, s, false)
#else
#define DOT2(x, y, s) FMA((float)(x).y, (float)(y).y, FMA((float)(x).x, (float)(y).x, s))
#endif

// What an item brings of an operand of N rows or columns in a tile, from the element `k0` of the inner
// axis on: four words of a row, or one word of eight rows. Nothing is done with it until it is stored,
// so that nobody waits for it while there is something to multiply.
#define BRING(N, ALONG, src, at0, stride, first, count, k0, to) { \
        if (ALONG && t < (N)) { \
            idx q = LEAST((first) + t, (count) - 1); \
            to[0] = *(const uint4*)(src + (at0) + q * (stride) + LEAST(k0, last - 1) / FOUR * FOUR); \
        } else if (!ALONG && t < (N) / 8 * BK) { \
            idx q = LEAST((first) + t / BK * 8, FILLED(count) - 8), l = (k0) + t % BK * 2; \
            to[0] = *(const uint4*)(src + (at0) + LEAST(l, last - 1) * (stride) + q); \
            to[1] = *(const uint4*)(src + (at0) + LEAST(l + 1, last - 1) * (stride) + q); \
        } \
    }
#define PUT2(s, N, r, x, y) \
    s[w * SPAN(N) + q + r] = ((x) & 0xFFFFu & low) | ((y) << 16 & high); \
    s[w * SPAN(N) + q + r + 1] = ((x) >> 16 & low) | ((y) & 0xFFFF0000u & high);
#define LEAVE(N, ALONG, s, from, k0) { \
        if (ALONG && t < (N)) { \
            uint4 v = from[0]; \
            s[t] = v.x; s[SPAN(N) + t] = v.y; s[2 * SPAN(N) + t] = v.z; s[3 * SPAN(N) + t] = v.w; \
        } else if (!ALONG && t < (N) / 8 * BK) { \
            uint4 v = from[0], h = from[1]; \
            idx q = t / BK * 8, w = t % BK, l = (k0) + w * 2; \
            idx low = l < last ? 0xFFFFFFFFu : 0, high = l + 1 < last ? 0xFFFFFFFFu : 0; \
            PUT2(s, N, 0, v.x, h.x) PUT2(s, N, 2, v.y, h.y) PUT2(s, N, 4, v.z, h.z) PUT2(s, N, 6, v.w, h.w) \
        } \
    }

INLINE void product(const int BM, const int BN, const int ALONG_A, const int ALONG_B, GLOBAL idx* o, GLOBAL const ELEMENT* a,
                    GLOBAL const ELEMENT* b, Params p, LOCAL idx* sa, LOCAL idx* sb) {
    // The compiler then knows how far it goes.
    idx t = LOCAL_ID % GROUP;
    TILE_OF(GROUP_ID)
    const int TM = BM / SIDE, TN = BN / SIDE, SIZE_A = BK * SPAN(BM), SIZE_B = BK * SPAN(BN);
    idx run = t / 32, tx = run % (SIDE / 8) * 8 + t % 8, ty = run / (SIDE / 8) * 4 + t % 32 / 8;
    uint4 va[2], vb[2];
#define BRING_BOTH(k0) \
    BRING(BM, ALONG_A, a, a0, p.v[9], i0, m, k0, va) \
    BRING(BN, ALONG_B, b, b0, p.v[12], j0, n, k0, vb)
#define LEAVE_BOTH(which, k0) \
    LEAVE(BM, ALONG_A, (sa + (which) * SIZE_A), va, k0) \
    LEAVE(BN, ALONG_B, (sb + (which) * SIZE_B), vb, k0)
    BRING_BOTH(start)
    LEAVE_BOTH(0, start)
    SYNC;
    for (idx s = 0; s < slabs; s++) {
        idx now = s & 1, k1 = start + (s + 1) * BK * PER;
        bool more = s + 1 < slabs;
        if (more) { BRING_BOTH(k1) }
        UNROLL for (int w = 0; w < BK; w++) {
            two x[8], y[8];
            UNROLL for (int q = 0; q < TM / 4; q++) {
                uint4 v = *(const uint4*)(sa + now * SIZE_A + w * SPAN(BM) + (q * SIDE + ty) * 4);
                x[q * 4] = pair_of(v.x); x[q * 4 + 1] = pair_of(v.y); x[q * 4 + 2] = pair_of(v.z); x[q * 4 + 3] = pair_of(v.w);
            }
            UNROLL for (int q = 0; q < TN / 4; q++) {
                uint4 v = *(const uint4*)(sb + now * SIZE_B + w * SPAN(BN) + (q * SIDE + tx) * 4);
                y[q * 4] = pair_of(v.x); y[q * 4 + 1] = pair_of(v.y); y[q * 4 + 2] = pair_of(v.z); y[q * 4 + 3] = pair_of(v.w);
            }
            UNROLL for (int r = 0; r < TM; r++) UNROLL for (int c = 0; c < TN; c++) acc[r * TN + c] = DOT2(x[r], y[c], acc[r * TN + c]);
        }
        if (more) { LEAVE_BOTH(now ^ 1, k1) }
        SYNC;
    }
    UNROLL for (int r = 0; r < TM; r++) UNROLL for (int c = 0; c < TN; c++)
        PUT(i0 + (r / 4 * SIDE + ty) * 4 + r % 4, j0 + (c / 4 * SIDE + tx) * 4 + c % 4, acc[r * TN + c]);
}
#define UNITS(name, BM, BN, ALONG_A, ALONG_B) \
KERNEL BOUNDS name(GLOBAL idx* o, GLOBAL const ELEMENT* a, GLOBAL const ELEMENT* b, Params p) { \
    SHARED idx sa[2 * BK * SPAN(BM)] __attribute__((aligned(16))); \
    SHARED idx sb[2 * BK * SPAN(BN)] __attribute__((aligned(16))); \
    product(BM, BN, ALONG_A, ALONG_B, o, a, b, p, sa, sb); \
}
#else
// ---- NVIDIA: a warp of 32 items makes a tile of 64 by 64 results, 4 blocks of 16 rows by 8 of 8 columns ----
//
// The operands are read where they are, 16 bytes per item, without a copy and without shared memory. An instruction takes
// from each item two pairs of values of a row (of a column of the second operand), and which row, column and pair it is
// does not matter as long as all agree. So the rows of a tile and the inner axis are dealt out in the order in which an
// item finds them together: when an operand is ALONG, four pairs that follow each other in a row, and otherwise a run of
// eight rows in each of eight steps of the inner axis. The next values are asked for before the present ones are used.
#if TYPE == 2
#define MMA "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
#elif TYPE == 1
#define MMA "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
#else
#define MMA "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
#endif
// Values of the inner axis that a tile takes at a time.
#define SPAN (16 * PER)

INLINE uint4 no_values(void) { uint4 v; v.x = v.y = v.z = v.w = 0; return v; }
#define ROW_AT(at0, stride, r) ((at0) + (r) * (stride))
#define AS_IT_IS(l) (l)
#ifdef WINDOWS
// Row `r` is a window of an image with the channels of each position together, STORED of them, and the
// inner axis goes over the POSITIONS of the kernel for BLOCK channels at a time: the values that neighbouring windows
// share are then read again while they are in the cache, which takes half the time where the images do not fit in it.
// v: 18 windows down, 19 across; what the image advances with a step of the window: 20 deep, 21 down, 22 across, and
// of the kernel: 23, 24, 25.
#define WINDOW(w) \
    ((w) / p.v[19] / p.v[18] * p.v[20] + (w) / p.v[19] % p.v[18] * p.v[21] + (w) % p.v[19] * p.v[22])
#define POSITION(l) ((l) / BLOCK % POSITIONS)
#define CHANNEL(l) ((l) / (BLOCK * POSITIONS) * BLOCK + (l) % BLOCK)
#define TAP(l) \
    (POSITION(l) / (K1 * K2) * p.v[23] + POSITION(l) / K2 % K1 * p.v[24] + POSITION(l) % K2 * p.v[25] + CHANNEL(l))
#define SECOND_AT(at0, stride, r) ((at0) + WINDOW(r))
#else
#define SECOND_AT ROW_AT
#define TAP AS_IT_IS
#endif
// Where the 64 rows from `first` on start that an item reads. Past the last row it reads one that nobody writes.
#define PLACES(ALONG, PLACE, to, at0, stride, first, count) \
    UNROLL for (int q = 0; q < 8; q++) { \
        idx r = (first) + (ALONG ? q * 8 + row : row * 8 + (PER == 1 ? q % 2 * 4 : 0)), most = ALONG ? (count) - 1 : FILLED(count) - FOUR; \
        r = LEAST(r, most); \
        to[q] = ALONG ? PLACE(at0, stride, r) : (at0) + r; \
    }
// What an item brings of SPAN values of the inner axis from `l0` on, with zeros past its end. It reads there too, from
// the start: a read under a condition took up to a fifth longer on an RTX 5060 Ti.
#define BRING(ALONG, INNER, to, src, places, stride, l0) \
    if (ALONG) { \
        idx l = (l0) + column * FOUR; \
        idx inner = INNER(l < last ? l : start); \
        UNROLL for (int q = 0; q < 8; q++) { to[q] = *(GLOBAL const uint4*)((src) + (places[q] + inner)); if (l >= last) to[q] = no_values(); } \
    } else UNROLL for (int q = 0; q < 8; q++) { \
        idx l = (l0) + column * (8 / (3 - PER)) + q / (3 - PER); \
        to[q] = *(GLOBAL const uint4*)((src) + (places[q] + (l < last ? l : start) * (stride))); \
        if (l >= last) to[q] = no_values(); \
    }
#define PART(v, e) ((e) == 0 ? (v).x : (e) == 1 ? (v).y : (e) == 2 ? (v).z : (v).w)
// Word `e` of the four that an item has of the inner axis, for block `c` of eight rows.
#define WORD(ALONG, v, e, c) \
    (ALONG ? PART(v[c], e) \
     : PER == 1 ? PART(v[(e) * 2 + (c) / 4], (c) % 4) \
     : (c) % 2 == 0 ? (PART(v[(e) * 2], (c) / 2) & 0xFFFFu) | PART(v[(e) * 2 + 1], (c) / 2) << 16 \
                    : PART(v[(e) * 2], (c) / 2) >> 16 | (PART(v[(e) * 2 + 1], (c) / 2) & 0xFFFF0000u))

INLINE void product(const int ALONG_A, const int ALONG_B, GLOBAL idx* o, GLOBAL const ELEMENT* a, GLOBAL const ELEMENT* b, Params p) {
    idx lane = LOCAL_ID % 32, row = lane / 4, column = lane % 4, tile = GROUP_ID * (ITEMS / 32) + LOCAL_ID / 32;
    if (tile >= p.v[17]) return;
    idx m = p.v[0], n = p.v[1], gx = p.v[5], gy = p.v[6];
    idx z = tile / (gx * gy), whole = z / p.v[4], start = z % p.v[4] * p.v[3];
    idx i0 = tile / gx % gy * 64, j0 = tile % gx * 64;
#ifndef WINDOWS
    // v: 18 whether the second operand does not fit in the cache: the tiles that share a piece of it then go one after
    // the other. A product of 512 by 512 by 16384 in TF32 takes 0.76 ms instead of 1.34 on an RTX 5060 Ti.
    if (p.v[18]) { i0 = tile % gy * 64; j0 = tile / gy % gx * 64; }
#endif
    idx last = LEAST(start + p.v[3], p.v[2]);
    idx a0 = p.v[8] + whole * p.v[10], b0 = p.v[11] + whole * p.v[13], at = p.v[14] + z * p.v[16], stride = p.v[15];
    float acc[4][8][4];
    UNROLL for (int r = 0; r < 4; r++) UNROLL for (int c = 0; c < 8; c++) UNROLL for (int e = 0; e < 4; e++) acc[r][c][e] = 0.0f;
    uint4 x[8], y[8];
    idx from_a[8], from_b[8];
    PLACES(ALONG_A, ROW_AT, from_a, a0, p.v[9], i0, m)
    PLACES(ALONG_B, SECOND_AT, from_b, b0, p.v[12], j0, n)
    BRING(ALONG_A, AS_IT_IS, x, a, from_a, p.v[9], start)
    BRING(ALONG_B, TAP, y, b, from_b, p.v[12], start)
    for (idx k = start; k < last; k += SPAN) {
        uint4 nx[8], ny[8];
        idx next = k + SPAN;
        BRING(ALONG_A, AS_IT_IS, nx, a, from_a, p.v[9], next)
        BRING(ALONG_B, TAP, ny, b, from_b, p.v[12], next)
        UNROLL for (int s = 0; s < 4; s += 2) UNROLL for (int r = 0; r < 4; r++) {
            idx u0 = WORD(ALONG_A, x, s, r * 2), u1 = WORD(ALONG_A, x, s, r * 2 + 1);
            idx u2 = WORD(ALONG_A, x, s + 1, r * 2), u3 = WORD(ALONG_A, x, s + 1, r * 2 + 1);
            UNROLL for (int c = 0; c < 8; c++) {
                idx v0 = WORD(ALONG_B, y, s, c), v1 = WORD(ALONG_B, y, s + 1, c);
                ASM volatile(MMA "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(acc[r][c][0]), "+f"(acc[r][c][1]), "+f"(acc[r][c][2]), "+f"(acc[r][c][3])
                    : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(v0), "r"(v1));
            }
        }
        UNROLL for (int q = 0; q < 8; q++) { x[q] = nx[q]; y[q] = ny[q]; }
    }
    // An item has two results of each block of 8 by 8: neighbours if the second operand is ALONG, and otherwise each next to
    // those of the other blocks.
    idx same = PER == 2 && p.v[7], in16 = same ? 8 : 4, wide = at % in16 == 0 && stride % in16 == 0;
    UNROLL for (int h = 0; h < 8; h++) {
        idx i = ALONG_A ? i0 + h * 8 + row : i0 + row * 8 + h;
        if (i >= m) continue;
        if (ALONG_B) {
            UNROLL for (int c = 0; c < 8; c++) {
                idx j = j0 + c * 8 + column * 2;
                float v0 = acc[h / 2][c][h % 2 * 2], v1 = acc[h / 2][c][h % 2 * 2 + 1];
                if (same && wide && j + 2 <= n) o[(at + i * stride + j) / 2] = (idx)narrowed(v0) | (idx)narrowed(v1) << 16;
                else { put(o, at, stride, same, i, j, m, n, v0); put(o, at, stride, same, i, j + 1, m, n, v1); }
            }
        } else UNROLL for (int e = 0; e < 2; e++) {
            idx j = j0 + (column * 2 + e) * 8;
#define OF(c) acc[h / 2][c][h % 2 * 2 + e]
            if (wide && j + 8 <= n) {
                uint4 v;
                if (same) {
                    v.x = (idx)narrowed(OF(0)) | (idx)narrowed(OF(1)) << 16; v.y = (idx)narrowed(OF(2)) | (idx)narrowed(OF(3)) << 16;
                    v.z = (idx)narrowed(OF(4)) | (idx)narrowed(OF(5)) << 16; v.w = (idx)narrowed(OF(6)) | (idx)narrowed(OF(7)) << 16;
                    *(GLOBAL uint4*)((GLOBAL ushort*)o + at + i * stride + j) = v;
                } else UNROLL for (int c = 0; c < 8; c += 4) {
                    v.x = AS_BITS(OF(c)); v.y = AS_BITS(OF(c + 1)); v.z = AS_BITS(OF(c + 2)); v.w = AS_BITS(OF(c + 3));
                    *(GLOBAL uint4*)(o + at + i * stride + j + c) = v;
                }
            } else UNROLL for (int c = 0; c < 8; c++) put(o, at, stride, same, i, j + c, m, n, OF(c));
        }
    }
}
#undef BOUNDS
#ifdef __OPENCL_VERSION__
#define BOUNDS __attribute__((reqd_work_group_size(ITEMS, 1, 1)))
#else
#define BOUNDS __launch_bounds__(ITEMS)
#endif
#define UNITS(name, BM, BN, ALONG_A, ALONG_B) \
KERNEL BOUNDS name(GLOBAL idx* o, GLOBAL const ELEMENT* a, GLOBAL const ELEMENT* b, Params p) { product(ALONG_A, ALONG_B, o, a, b, p); }
#endif

// Matrices whose rows start at multiples of FOUR, with zeros after each. v: 0 words of a row, 1 rows, 2 matrices,
// 3 elements of a row, 4 where the first one starts, elements from 5 a row to the next, 6 a matrix to the next.
#define ALIGN(name) \
KERNEL name(GLOBAL idx* o, GLOBAL const ELEMENT* a, Params p) { \
    idx i = GROUP_ID * GROUP + LOCAL_ID, line = i / p.v[0], x = i % p.v[0] * PER, v = 0; \
    if (line >= p.v[1] * p.v[2]) return; \
    a += p.v[4] + line / p.v[1] * p.v[6] + line % p.v[1] * p.v[5]; \
    UNROLL for (int e = 0; e < PER; e++) if (x + e < p.v[3]) v |= (idx)a[x + e] << (16 * e); \
    o[i] = v; \
}
