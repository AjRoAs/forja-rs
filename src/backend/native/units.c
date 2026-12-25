// Products of matrices in F16, BF16 or TF32 with the instructions that multiply them faster than F32: the
// one of the tensor cores of NVIDIA, for 16 rows by 8 columns shared by 32 items, and the one of AMD
// that adds two products to a number of 32 bits. `units.rs` defines TYPE, 0 for F16, 1 for BF16 and 2
// for TF32.
//
// Both take the inner axis by pairs, which go together in a word; in TF32 a word has one value. A tile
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
// ---- NVIDIA: warps of 32 items, each with RA blocks of 16 rows and RB of 8 columns ----
//
// The memory unit copies the operands to the shared memory by itself, as they are stored: a slab has
// rows of BK words when it is ALONG, and otherwise rows of BM (or BN) elements. STAGES of them are there or
// on their way at once. TEAM items share a tile, and a group has one team or two, which do not wait for
// each other.
#define BK 16
#define STAGES 3
#ifndef TEAM
#define TEAM GROUP
#endif
#if TYPE == 2
#define MMA "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
#elif TYPE == 1
#define MMA "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
#else
#define MMA "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
#endif
#ifdef __OPENCL_VERSION__
INLINE idx shared_address(LOCAL idx* s) { return (idx)(ulong)s; }
#define ADDRESS(p) ((ulong)(p))
#else
INLINE idx shared_address(idx* s) {
    idx y;
    ASM("{ .reg .u64 p; cvta.to.shared.u64 p, %1; cvt.u32.u64 %0, p; }" : "=r"(y) : "l"(s));
    return y;
}
#define ADDRESS(p) (p)
#endif

#define ROW_OR_COLUMN(ALONG, at0, stride, r, l, count) \
    ((at0) + (ALONG ? LEAST(r, (count) - 1) * (stride) + LEAST(l, last - 1) / FOUR * FOUR \
                    : LEAST(l, last - 1) * (stride) + LEAST(r, FILLED(count) - FOUR)))
#ifdef WINDOWS
// Row `r` is a window of an image with the channels of each position together, STORED of them, and the
// inner axis goes over the positions of the kernel. v: 18 windows down, 19 across; what the image
// advances with a step of the window: 20 deep, 21 down, 22 across, and of the kernel: 23, 24, 25.
#define WINDOW(w) \
    ((w) / p.v[19] / p.v[18] * p.v[20] + (w) / p.v[19] % p.v[18] * p.v[21] + (w) % p.v[19] * p.v[22])
#define TAP(l) \
    ((l) / STORED / (K1 * K2) * p.v[23] + (l) / STORED / K2 % K1 * p.v[24] + (l) / STORED % K2 * p.v[25] + (l) % STORED)
#define SECOND(ALONG, at0, stride, r, l, count) ((at0) + WINDOW(LEAST(r, (count) - 1)) + TAP(LEAST(l, last - 1) / FOUR * FOUR))
#else
#define SECOND ROW_OR_COLUMN
#endif
#define COPY(N, ALONG, s, src, PLACE, at0, stride, first, count, k0) \
    UNROLL for (int e = 0; e < (N) * (BK / 4) / TEAM; e++) { \
        const int line = (N) / FOUR; \
        idx i = t | e * TEAM, l = (k0) + (ALONG ? i % (BK / 4) * FOUR : i / line); \
        idx r = (first) + (ALONG ? i / (BK / 4) : i % line * FOUR); \
        idx from = PLACE(ALONG, at0, stride, r, l, count); \
        ASM volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" \
            :: "r"((s) + i * 16), "l"(ADDRESS((src) + from)), "r"(l < last ? 16 : 0)); \
    }
#define COPY_BOTH(s) \
    if ((s) < slabs) { \
        COPY(BM, ALONG_A, sa + (s) % STAGES * SIZE_A, a, ROW_OR_COLUMN, a0, p.v[9], i0, m, start + (s) * BK * PER) \
        COPY(BN, ALONG_B, sb + (s) % STAGES * SIZE_B, b, SECOND, b0, p.v[12], j0, n, start + (s) * BK * PER) \
    } \
    ASM volatile("cp.async.commit_group;");
// Until the next slab is there for the whole team.
#define NEXT \
    ASM volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2)); \
    ASM volatile("bar.sync %0, %1;" :: "r"(team), "n"(TEAM));

// The blocks of half a slab in the registers of a warp, as the instruction shares them out.
#if PER == 2
// Four matrices of 8 by 8: the items of each quarter of the warp tell where the rows of one are.
#define MATRICES(way, to, address) \
    ASM volatile("ldmatrix.sync.aligned.m8n8.x4" way ".shared.b16 {%0, %1, %2, %3}, [%4];" \
        : "=r"((to)[0]), "=r"((to)[1]), "=r"((to)[2]), "=r"((to)[3]) : "r"(address))
#define BLOCKS(x, y, s, u) { \
        idx pa = sa + (s) % STAGES * SIZE_A, pb = sb + (s) % STAGES * SIZE_B, row = lane % 8, right = lane / 8 % 2, far = lane / 16; \
        UNROLL for (int q = 0; q < RA; q++) { \
            idx i = (ia + q) * 16 + right * 8, l = (u) * 16 + far * 8; \
            if (ALONG_A) MATRICES("", x[q], pa + (i + row) * ROW_A + l * 2); \
            else MATRICES(".trans", x[q], pa + (l + row) * ROW_A + i * 2); \
        } \
        UNROLL for (int q = 0; q < RB; q += 2) { \
            idx v[4], j = (jb + q + far) * 8, l = (u) * 16 + right * 8; \
            if (ALONG_B) MATRICES("", v, pb + (j + row) * ROW_B + l * 2); \
            else MATRICES(".trans", v, pb + (l + row) * ROW_B + j * 2); \
            y[q][0] = v[0]; y[q][1] = v[1]; y[q + 1][0] = v[2]; y[q + 1][1] = v[3]; \
        } \
    }
#else
#define WORD(to, address) ASM volatile("ld.shared.b32 %0, [%1];" : "=r"(to) : "r"(address))
#define BLOCKS(x, y, s, u) { \
        idx pa = sa + (s) % STAGES * SIZE_A, pb = sb + (s) % STAGES * SIZE_B; \
        UNROLL for (int q = 0; q < RA; q++) UNROLL for (int e = 0; e < 4; e++) { \
            idx i = (ia + q) * 16 + lane / 4 + e % 2 * 8, l = (u) * 8 + lane % 4 + e / 2 * 4; \
            WORD(x[q][e], pa + (ALONG_A ? i : l) * ROW_A + (ALONG_A ? l : i) * 4); \
        } \
        UNROLL for (int q = 0; q < RB; q++) UNROLL for (int e = 0; e < 2; e++) { \
            idx j = (jb + q) * 8 + lane / 4, l = (u) * 8 + lane % 4 + e * 4; \
            WORD(y[q][e], pb + (ALONG_B ? j : l) * ROW_B + (ALONG_B ? l : j) * 4); \
        } \
    }
#endif
#define ADD(x, y) \
    UNROLL for (int r = 0; r < RA; r++) UNROLL for (int c = 0; c < RB; c++) { \
        const int e = (r * RB + c) * 4; \
        ASM volatile(MMA "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};" \
            : "+f"(acc[e]), "+f"(acc[e + 1]), "+f"(acc[e + 2]), "+f"(acc[e + 3]) \
            : "r"(x[r][0]), "r"(x[r][1]), "r"(x[r][2]), "r"(x[r][3]), "r"(y[c][0]), "r"(y[c][1])); \
    }

INLINE void product(const int BM, const int BN, const int ALONG_A, const int ALONG_B, GLOBAL idx* o,
                    GLOBAL const ELEMENT* a, GLOBAL const ELEMENT* b, Params p, idx sa, idx sb) {
    // The compiler then knows how far they go.
    idx t = LOCAL_ID % TEAM, team = LOCAL_ID / TEAM % (GROUP / TEAM), tile = GROUP_ID * (GROUP / TEAM) + team;
    if (tile >= p.v[17]) return;
    TILE_OF(tile)
    // Bytes of a slab and of its rows.
    const int SIZE_A = BM * BK * 4, SIZE_B = BN * BK * 4;
    const int ROW_A = ALONG_A ? BK * 4 : BM * 4 / PER, ROW_B = ALONG_B ? BK * 4 : BN * 4 / PER;
    sa += team * STAGES * SIZE_A;
    sb += team * STAGES * SIZE_B;
    // Two rows of warps.
    const int ABREAST = TEAM / 64, RA = BM / 32, RB = BN / 8 / ABREAST;
    idx lane = t % 32, warp = t / 32, ia = warp / ABREAST * RA, jb = warp % ABREAST * RB;
    UNROLL for (int s = 0; s < STAGES - 1; s++) { COPY_BOTH(s) }
    // While half a slab is multiplied the next half comes to the registers, also across the wait for the
    // next slab, so that the tensor cores always have something to do.
    idx x0[4][4], y0[4][2], x1[4][4], y1[4][2];
    NEXT
    COPY_BOTH(STAGES - 1)
    BLOCKS(x0, y0, 0, 0)
    for (idx s = 0; s < slabs; s++) {
        BLOCKS(x1, y1, s, 1)
        ADD(x0, y0)
        if (s + 1 < slabs) {
            NEXT
            COPY_BOTH(s + STAGES)
            BLOCKS(x0, y0, s + 1, 0)
        }
        ADD(x1, y1)
    }
    UNROLL for (int r = 0; r < RA; r++) UNROLL for (int c = 0; c < RB; c++) UNROLL for (int e = 0; e < 4; e++)
        PUT(i0 + (ia + r) * 16 + lane / 4 + e / 2 * 8, j0 + (jb + c) * 8 + lane % 4 * 2 + e % 2, acc[(r * RB + c) * 4 + e]);
}
#define UNITS(name, BM, BN, ALONG_A, ALONG_B) \
KERNEL BOUNDS name(GLOBAL idx* o, GLOBAL const ELEMENT* a, GLOBAL const ELEMENT* b, Params p) { \
    SHARED idx sa[GROUP / TEAM * STAGES * BM * BK] __attribute__((aligned(16))); \
    SHARED idx sb[GROUP / TEAM * STAGES * BN * BK] __attribute__((aligned(16))); \
    product(BM, BN, ALONG_A, ALONG_B, o, a, b, p, shared_address(sa), shared_address(sb)); \
}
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
