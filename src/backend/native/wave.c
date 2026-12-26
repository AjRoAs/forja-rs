// RDNA 3: each wave computes two rows of four 16x16 fragments. The upper
// half of the wave repeats the inputs and collects the odd result rows.
#if TYPE == 1
typedef short fragment __attribute__((ext_vector_type(16)));
#define MMA __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
#else
typedef _Float16 fragment __attribute__((ext_vector_type(16)));
#define MMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
#endif
typedef float sums8 __attribute__((ext_vector_type(8)));
// A row of eight words with four more to spread adjacent rows over banks.
INLINE uint4 fetch8(const ushort* x, idx ld, idx row, idx k, int along, idx t, idx count) {
    // Repeat the last aligned read for rows or columns that PUT discards.
    idx pos = along ? LEAST(row + t / 2, count - 1) * ld + k + t % 2 * 8
                    : (k + t / 16) * ld + LEAST(row + t % 16 * 8, FILLED(count) - 8);
    return *(const uint4*)(x + pos);
}
INLINE void stage8(ushort* s, uint4 v, int along, idx t) {
    if (along) *(uint4*)(s + t / 2 * 24 + t % 2 * 8) = v;
    else {
        union { uint4 u; ushort h[8]; } a;
        a.u = v;
        UNROLL for (int i = 0; i < 8; ++i) s[(t % 16 * 8 + (i ^ (t % 8))) * 24 + t / 16] = a.h[i];
    }
}
INLINE fragment take16(ushort* s, idx row, int along) {
    if (!along) row ^= row / 8 % 8;
    union { uint4 v[2]; fragment f; } u;
    u.v[0] = *(uint4*)(s + row * 24);
    u.v[1] = *(uint4*)(s + row * 24 + 8);
    return u.f;
}
INLINE void wave_product(const int aa, const int ab, idx* o, const ushort* a, const ushort* b, Params p, ushort* sa, ushort* sb) {
    const int BM = 128, BN = 128;
    TILE_OF(GROUP_ID)
    idx t = LOCAL_ID, row = t / 64 * 32, col = t / 32 % 2 * 64;
    sums8 totals[2][4] = {};
    uint4 va = fetch8(a + a0, p.v[9], i0, start, aa, t, m);
    uint4 vb = fetch8(b + b0, p.v[12], j0, start, ab, t, n);
    for (idx k = start; k < last; k += 16) {
        stage8(sa, va, aa, t);
        stage8(sb, vb, ab, t);
        SYNC;
        if (k + 16 < last) {
            va = fetch8(a + a0, p.v[9], i0, k + 16, aa, t, m);
            vb = fetch8(b + b0, p.v[12], j0, k + 16, ab, t, n);
        }
        fragment x[2], y[4];
        UNROLL for (int i = 0; i < 2; i++) x[i] = take16(sa, row + i * 16 + t % 16, aa);
        UNROLL for (int j = 0; j < 4; j++) y[j] = take16(sb, col + j * 16 + t % 16, ab);
        SYNC;
        UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 4; j++) totals[i][j] = MMA(x[i], y[j], totals[i][j]);
    }
    UNROLL for (int i = 0; i < 2; i++) UNROLL for (int j = 0; j < 4; j++) UNROLL for (int e = 0; e < 8; e++)
        PUT(i0 + row + i * 16 + 2 * e + t / 16 % 2, j0 + col + j * 16 + t % 16, totals[i][j][e]);
}
#define WAVE(name, aa, ab) \
KERNEL BOUNDS name(idx* o, const ushort* a, const ushort* b, Params p) { \
    SHARED ushort sa[128 * 24] __attribute__((aligned(16))); \
    SHARED ushort sb[128 * 24] __attribute__((aligned(16))); \
    wave_product(aa, ab, o, a, b, p, sa, sb); \
}
