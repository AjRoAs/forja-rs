// ---- Products with packed weights on the GPUs of NVIDIA ----
//
// C = A W^T as in packed.c, whose items wait for the memory at each run of 32 weights and read the header of a block again
// for each. Here an item asks for its next weights and activations, as they are stored, before it multiplies those it has,
// and takes U runs of a block at a time, which share a header and words of codes.
//
// 32 items (a warp) have 16 rows of weights, or a multiple: item `lane` has rows lane / 4 and lane / 4 + 8, and of each run of
// 32 elements those from 4 c to 4 c + 4 and the same 16 further, with c = lane % 4. S warps share the runs of the same rows.
//
// FEW multiplies in F32. SPLIT uses the tensor cores, which multiply signed bytes and add them up in 32 bits without rounding, four
// times as many a clock as in F16. The codes of the weights fit in a byte; `digits` writes each activation as an integer
// of 24 bits, relative to the largest one of its row, in three bytes. So the error is about that of a product in F32.
#define DO __device__ __forceinline__
FN float wide(ushort h) { float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(h)); return y; }

// Types with a minimum, whose codes are not negative.
#define SHIFTS(T) ((T) == T_Q4_1 || (T) == T_Q5_1 || (T) == T_Q2_K || (T) == T_Q4_K || (T) == T_Q5_K)

// What an item needs of U runs of a row of weights, from run s of block b on. `open` gives four codes of run u, one per byte.
template <int T, int U> struct Raw {
    idx c[U][2];
    float d[U][2], m[U][2];
    DO void load(GLOBAL const ushort* b, idx s, idx at) {
        UNROLL for (int u = 0; u < U; u++) {
            GLOBAL const ushort* q = RUNS(T) == 1 ? b + u * WORDS(T) : b;
            idx f = RUNS(T) == 1 ? 0 : s + u;
            c[u][0] = codes(T, q, f, at);
            c[u][1] = codes(T, q, f, at + 4);
            d[u][0] = scale(T, q, f, 0);
            if (SIXTEEN(T)) d[u][1] = scale(T, q, f, 1);
            if (SHIFTS(T)) m[u][0] = offset(T, q, f, 0);
            if (SHIFTS(T) && SIXTEEN(T)) m[u][1] = offset(T, q, f, 1);
        }
    }
    DO void scales(idx s, float (&to)[U][2], float (&min)[U][2]) const {
        UNROLL for (int u = 0; u < U; u++) {
            to[u][0] = d[u][0];
            to[u][1] = d[u][1];
            min[u][0] = m[u][0];
            min[u][1] = m[u][1];
        }
    }
    DO idx open(idx s, int u, int e) const { return c[u][e]; }
};
// The 6 bits of two runs, from an even one on, in two bytes. Bytes 4..8 of the header of Q4_K and Q5_K have the low 6 bits of the
// first four scales, and the high ones of the last four, whose low 4 bits are in 12..16; 8..12 the same of the minima.
FN idx six(idx first, idx last, idx f, bool low) {
    first >>= f;
    last >>= f;
    return low ? first & 0x3F3Fu : (last & 0x0F0Fu) | ((first >> 2) & 0x3030u);
}
DO void scales_k(uint4 h, idx s, float (&to)[2][2], float (&min)[2][2]) {
    idx f = s % 4 * 8, x = six(h.y, h.w, f, s < 4), y = six(h.z, h.w >> 4, f, s < 4);
    float d = wide((ushort)h.x), e = -wide((ushort)(h.x >> 16));
    to[0][0] = d * (float)(x & 255);
    to[1][0] = d * (float)(x >> 8);
    min[0][0] = e * (float)(y & 255);
    min[1][0] = e * (float)(y >> 8);
}
// Two blocks have 68 bytes: the codes of the second one are whole words, and those of the first are cut in half.
template <> struct Raw<T_Q8_0, 2> {
    idx c[6];
    DO void load(GLOBAL const ushort* b, idx s, idx at) {
        GLOBAL const idx* q = (GLOBAL const idx*)b;
        c[0] = q[at];
        c[1] = q[at + 1];
        c[2] = q[at + 4];
        c[3] = q[at + 5];
        c[4] = q[at + 9];
        c[5] = q[at + 13];
        d[0] = b[0];
        d[1] = b[17];
    }
    ushort d[2];
    DO void scales(idx s, float (&to)[2][2], float (&min)[2][2]) const {
        to[0][0] = wide(d[0]);
        to[1][0] = wide(d[1]);
    }
    DO idx open(idx s, int u, int e) const { return (u ? c[4 + e] : c[2 * e] >> 16 | c[2 * e + 1] << 16) ^ 0x80808080u; }
};
template <> struct Raw<T_Q4_K, 2> {
    uint4 h;
    idx c[2];
    DO void load(GLOBAL const ushort* b, idx s, idx at) {
        GLOBAL const idx* q = (GLOBAL const idx*)b;
        h = *(GLOBAL const uint4*)b;
        c[0] = q[4 + s / 2 * 8 + at];
        c[1] = q[4 + s / 2 * 8 + at + 4];
    }
    DO void scales(idx s, float (&to)[2][2], float (&min)[2][2]) const { scales_k(h, s, to, min); }
    DO idx open(idx s, int u, int e) const { return (c[e] >> (4 * u)) & 0x0F0F0F0Fu; }
};
template <> struct Raw<T_Q5_K, 2> {
    uint4 h;
    idx c[2], high[2];
    DO void load(GLOBAL const ushort* b, idx s, idx at) {
        GLOBAL const idx* q = (GLOBAL const idx*)b;
        h = *(GLOBAL const uint4*)b;
        UNROLL for (int e = 0; e < 2; e++) {
            c[e] = q[12 + s / 2 * 8 + at + 4 * e];
            high[e] = q[4 + at + 4 * e];
        }
    }
    DO void scales(idx s, float (&to)[2][2], float (&min)[2][2]) const { scales_k(h, s, to, min); }
    DO idx open(idx s, int u, int e) const { return ((c[e] >> (4 * u)) & 0x0F0F0F0Fu) | ((high[e] >> (s + u)) & 0x01010101u) << 4; }
};
template <> struct Raw<T_Q6_K, 4> {
    idx low[2][2], high[2], sc[2];
    ushort d;
    DO void load(GLOBAL const ushort* b, idx s, idx at) {
        UNROLL for (int e = 0; e < 2; e++) {
            GLOBAL const ushort* q = b + s / 4 * 32 + 2 * at + 8 * e;
            low[0][e] = read32(q);
            low[1][e] = read32(q + 16);
            high[e] = read32(b + 64 + s / 4 * 16 + 2 * at + 8 * e);
        }
        sc[0] = read32(b + 96 + s);
        sc[1] = read32(b + 98 + s);
        d = b[104];
    }
    DO void scales(idx s, float (&to)[4][2], float (&min)[4][2]) const {
        float f = wide(d);
        UNROLL for (int e = 0; e < 8; e++) to[e / 2][e % 2] = f * (float)(signed char)(sc[e / 4] >> (e % 4 * 8));
    }
    DO idx open(idx s, int u, int e) const {
        idx h = u < 2 ? high[e] << (4 - 2 * u) : high[e] >> (2 * u - 4);
        return ((low[u % 2][e] >> (u / 2 * 4)) & 0x0F0F0F0Fu) | (h & 0x30303030u);
    }
};
// Four codes less ZERO as signed bytes.
#define SIGNED(T, c) (ZERO(T) == 0 ? (c) : ZERO(T) == 128 ? (c) ^ 0x80808080u : (((c) | 0x80808080u) - ZERO(T) * 0x01010101u) ^ 0x80808080u)
#define LEVEL(c, e) ((float)(signed char)((c) >> (8 * (e))))
#define DOT4(v_, c, s) FMA(v_.x, LEVEL(c, 0), FMA(v_.y, LEVEL(c, 1), FMA(v_.z, LEVEL(c, 2), FMA(v_.w, LEVEL(c, 3), s))))

// X rows of A; a warp has 16 J rows of W. U runs per unit; S shares of the warps of the group.
template <int T, int X, int J, int U, int S, int G>
INLINE void few(GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w, Params p, idx n, idx g, float* r) {
    const int D = SIXTEEN(T) ? 2 : 1, R = RUNS(T), WD = WORDS(T);
    idx m = p.v[0], k = p.v[1], t = LOCAL_ID;
    idx lane = t % 32, c = lane % 4, at = lane / 4, share = t / 32 % S, team = t / 32 / S, runs = k / 32;
    idx i0 = g % p.v[3] * X, j0 = (g / p.v[3] * (G / 32 / S) + team) * (J * 8);
    a += i0 * k + c * 4;
    float acc[J][X];
    UNROLL for (int j = 0; j < J; j++) UNROLL for (int i = 0; i < X; i++) acc[j][i] = 0.0f;
    idx rows[J];
    GLOBAL const ushort* ws[J];
    UNROLL for (int j = 0; j < J; j++) {
        rows[j] = j0 + 8 * j + at;
        ws[j] = w + (rows[j] < n ? rows[j] : n - 1) * (runs / R * WD);
    }
#define FETCH_W(to, unit) { \
        idx at_ = (unit) * U / R * WD; \
        UNROLL for (int j = 0; j < J; j++) to[j].load(ws[j] + at_, (unit) * U % R, c); }
#define FETCH_X(to, run) { \
        GLOBAL const float* from_ = a + (run) * 32; \
        UNROLL for (int i = 0; i < X; i++) { \
            to[i][0] = *(GLOBAL const float4*)from_; \
            to[i][1] = *(GLOBAL const float4*)(from_ + 16); \
            from_ += i0 + i + 1 < m ? k : 0; \
        } }
    Raw<T, U> now[J], next[J];
    float4 x[X][2], x2[X][2];
    idx unit = share;
    if (unit * U < runs) {
        FETCH_W(now, unit)
        FETCH_X(x, unit * U)
    }
    while (unit * U < runs) {
        idx s0 = unit * U % R, later = unit + S;
        bool more = later * U < runs;
        if (more) FETCH_W(next, later)
        float d[J][U][2], low[J][U][2];
        UNROLL for (int j = 0; j < J; j++) now[j].scales(s0, d[j], low[j]);
        UNROLL for (int u = 0; u < U; u++) {
            if (u + 1 < U) FETCH_X(x2, unit * U + u + 1)
            else if (more) FETCH_X(x2, later * U)
            float sum[X][2];
            if (SHIFTS(T)) UNROLL for (int i = 0; i < X; i++) {
                UNROLL for (int e = 0; e < 2; e++) sum[i][e] = x[i][e].x + x[i][e].y + (x[i][e].z + x[i][e].w);
                if (D == 1) sum[i][0] += sum[i][1];
            }
            UNROLL for (int j = 0; j < J; j++) {
                idx c0 = SIGNED(T, now[j].open(s0, u, 0)), c1 = SIGNED(T, now[j].open(s0, u, 1));
                UNROLL for (int i = 0; i < X; i++) {
                    float s = DOT4(x[i][0], c0, 0.0f);
                    if (D == 2) {
                        acc[j][i] = FMA(s, d[j][u][0], acc[j][i]);
                        s = 0.0f;
                    }
                    s = DOT4(x[i][1], c1, s);
                    acc[j][i] = FMA(s, d[j][u][D - 1], acc[j][i]);
                    if (SHIFTS(T)) UNROLL for (int e = 0; e < D; e++) acc[j][i] = FMA(sum[i][e], low[j][u][e], acc[j][i]);
                }
            }
            UNROLL for (int i = 0; i < X; i++) {
                x[i][0] = x2[i][0];
                x[i][1] = x2[i][1];
            }
        }
        UNROLL for (int j = 0; j < J; j++) now[j] = next[j];
        unit = later;
    }
    // Those of the four lanes of a row, and then those of the shares.
    UNROLL for (int e = 0; e < J * X; e++) {
        float s = acc[e / X][e % X];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        acc[e / X][e % X] = s;
        if (S > 1 && c == 0) r[(t / 32 * (J * X) + e) * 8 + at] = s;
    }
    if (S > 1) SYNC;
    if (c != 0 || share != 0) return;
    UNROLL for (int e = 0; e < J * X; e++) {
        float s = acc[e / X][e % X];
        UNROLL for (int f = 1; f < S; f++) s += r[((team * S + f) * (J * X) + e) * 8 + at];
        idx i = i0 + e % X, j = rows[e / X];
        if (i < m && j < n) o[i * n + j] = s;
    }
}
#undef FETCH_W
#undef FETCH_X
// v: m, k, rows of the first matrix, tiles along m, the first group and the rows of the second matrix, and the same of the third.
// Matrices that multiply the same activations go in one launch, or the next would wait for the last groups of each.
#define PICK \
    idx g = GROUP_ID, second = p.v[4], third = p.v[6], n = p.v[2]; \
    bool is2 = g >= second && g < third, is3 = g >= third; \
    o = is3 ? o2 : is2 ? o1 : o; \
    w = is3 ? w2 : is2 ? w1 : w; \
    n = is3 ? p.v[7] : is2 ? p.v[5] : n; \
    g -= is3 ? third : is2 ? second : 0;
#define WEIGHTS GLOBAL const ushort* w, GLOBAL const ushort* w1, GLOBAL const ushort* w2
// BY groups of G items fit in a core of the GPU at once: that bounds the registers of each.
#define FEW(name, T, X, J, U, S, G, BY) \
KERNEL __launch_bounds__(G, BY) name(GLOBAL float* o, GLOBAL float* o1, GLOBAL float* o2, GLOBAL const float* a, WEIGHTS, Params p) { \
    SHARED float r[G / 4 * J * X]; \
    PICK \
    few<T, X, J, U, S, G>(o, a, w, p, n, g, r); \
}

// Rows of the digits: whole tiles, of 32 rows if there are more than those.
#define PADDED(m) ((m) > 32 ? ((m) + 31) / 32 * 32 : ((m) + 15) / 16 * 16)
#define SUM4(c) "+r"((c)[0]), "+r"((c)[1]), "+r"((c)[2]), "+r"((c)[3])
// c += A B^T of signed bytes: 16 rows of A, 8 of B, and 32 columns or 16.
#define MMA32(c, a, b0, b1) \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
        : SUM4(c) : "r"((a)[0]), "r"((a)[1]), "r"((a)[2]), "r"((a)[3]), "r"(b0), "r"(b1))
#define MMA16(c, a, b) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};" \
        : SUM4(c) : "r"((a)[0]), "r"((a)[1]), "r"(b))
FN int nearest(float a) { int x; asm("cvt.rni.s32.f32 %0, %1;" : "=r"(x) : "f"(a)); return x; }

// Rows of A as integers of 24 bits, relative to the largest value of each, in three digits: 65536 a2 + 256 a1 + a0, signed bytes.
// The largest one becomes RANGE, a little under 127 * (65536 + 256 + 1), or a2 would not fit.
#define RANGE 8355700.0f
struct Range { float up, down; bool finite; };
INLINE Range range(GLOBAL const float* a, idx k, bool some, LOCAL idx* r) {
    idx t = LOCAL_ID, most = 0;
    if (some) {
        for (idx l = t * 4; l < k; l += 4 * GROUP) {
            uint4 x = *(GLOBAL const uint4*)(a + l);
            idx u = x.x & 0x7FFFFFFFu, v = x.y & 0x7FFFFFFFu, y = x.z & 0x7FFFFFFFu, z = x.w & 0x7FFFFFFFu;
            u = u > v ? u : v;
            y = y > z ? y : z;
            u = u > y ? u : y;
            most = most > u ? most : u;
        }
    }
    UNROLL for (int d = 16; d > 0; d /= 2) {
        idx u = __shfl_xor_sync(0xFFFFFFFFu, most, d);
        most = most > u ? most : u;
    }
    if (t % 32 == 0) r[t / 32] = most;
    SYNC;
    UNROLL for (int f = 0; f < GROUP / 32; f++) most = most > r[f] ? most : r[f];
    Range y;
    y.finite = most < 0x7F800000u;
    float top = AS_FLOAT(most > 0x0D800000u ? most : 0x0D800000u);
    // A row with an infinity or a NaN gives NaN.
    y.up = y.finite ? RANGE / top : 0.0f;
    y.down = y.finite ? top / RANGE : AS_FLOAT(0x7FC00000u);
    return y;
}
// The digits of four values, a word for each: d[0] of a2.
INLINE void cut(const float (&v)[4], idx (&d)[3]) {
    d[0] = d[1] = d[2] = 0;
    UNROLL for (int f = 0; f < 4; f++) {
        int n = nearest(v[f]), low = (signed char)n;
        n = (n - low) >> 8;
        int mid = (signed char)n;
        n = (n - mid) >> 8;
        d[0] |= (idx)(n & 255) << (8 * f);
        d[1] |= (idx)(mid & 255) << (8 * f);
        d[2] |= (idx)(low & 255) << (8 * f);
    }
}

// For SPLIT. v: m, k. o: [rows / 8][k / 32][32 lanes] of uint4, a2 of 4 elements, of the 4 that are 16 further, and the same of a1;
// then those of uint2 with a0; then sums [k / 32][rows] of the runs, others of the first half of each, and a scale per row.
KERNEL BOUNDS digits(GLOBAL idx* o, GLOBAL const float* a, Params p) {
    SHARED idx r[GROUP / 32];
    idx m = p.v[0], k = p.v[1], i = GROUP_ID, t = LOCAL_ID, rows = PADDED(m);
    GLOBAL idx* o0 = o + rows * k / 2;
    GLOBAL float* sums = (GLOBAL float*)(o0 + rows * k / 4);
    a += i * k;
    Range y = range(a, k, i < m, r);
    for (idx l = t * 4; l < k; l += 4 * GROUP) {
        float4 x = {0.0f, 0.0f, 0.0f, 0.0f};
        if (i < m && y.finite) x = *(GLOBAL const float4*)(a + l);
        float v[4] = {x.x * y.up, x.y * y.up, x.z * y.up, x.w * y.up};
        idx d[3];
        cut(v, d);
        idx half_ = l / 16 % 2, at = (i / 8 * (k / 32) + l / 32) * 32 + i % 8 * 4 + l / 4 % 4;
        o[at * 4 + half_] = d[0];
        o[at * 4 + half_ + 2] = d[1];
        o0[at * 2 + half_] = d[2];
        float s = v[0] + v[1] + (v[2] + v[3]);
        UNROLL for (int f = 1; f < 4; f *= 2) s += __shfl_xor_sync(0xFFFFFFFFu, s, f);
        if (t % 8 == 0) sums[(k / 32 + l / 32) * rows + i] = s;
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        if (t % 8 == 0) sums[l / 32 * rows + i] = s;
    }
    if (t == 0) sums[rows * (k / 16) + i] = y.down;
}
// For BYTES. o: of each row, a2 of all its elements, then a1 and a0; then a scale per row.
KERNEL BOUNDS digit_rows(GLOBAL idx* o, GLOBAL const float* a, Params p) {
    SHARED idx r[GROUP / 32];
    idx m = p.v[0], k = p.v[1], i = GROUP_ID, t = LOCAL_ID;
    GLOBAL float* scales = (GLOBAL float*)(o + m * (k / 4 * 3));
    a += i * k;
    o += i * (k / 4 * 3);
    Range y = range(a, k, true, r);
    for (idx l = t * 4; l < k; l += 4 * GROUP) {
        float4 x = {0.0f, 0.0f, 0.0f, 0.0f};
        if (y.finite) x = *(GLOBAL const float4*)(a + l);
        float v[4] = {x.x * y.up, x.y * y.up, x.z * y.up, x.w * y.up};
        idx d[3];
        cut(v, d);
        UNROLL for (int f = 0; f < 3; f++) o[k / 4 * f + l / 4] = d[f];
    }
    if (t == 0) scales[i] = y.down;
}

// A block of Q8_0 as whole words: it starts at one or in the middle of one.
struct Block8 {
    idx a[9], odd;
    DO void load(GLOBAL const ushort* w, idx b) {
        odd = b % 2;
        GLOBAL const idx* q = (GLOBAL const idx*)(w + (b * 17 - odd));
        UNROLL for (int i = 0; i < 9; i++) a[i] = q[i];
    }
    DO float scale() const { return wide((ushort)(odd ? a[0] >> 16 : a[0])); }
    DO idx codes(int i) const { return __funnelshift_rc(a[i], a[i + 1], odd ? 32 : 16); }
};
FN int dot4(idx a, idx b, int c) { int y; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(c)); return y; }
// c[j] += the product of 16 elements of a row of A and those of each row of W, whose words start at `from`.
template <int J> INLINE void dot16(int (&c)[J], GLOBAL const uint4* a, const Block8 (&w)[J], int from) {
    uint4 x = *a;
    UNROLL for (int j = 0; j < J; j++)
        c[j] = dot4(x.x, w[j].codes(from), dot4(x.y, w[j].codes(from + 1), dot4(x.z, w[j].codes(from + 2), dot4(x.w, w[j].codes(from + 3), c[j]))));
}

// X rows of A, in F32 or in the digits of `digit_rows`, by those of Q8_0, with a block for each item: a warp reads 1088 bytes in a row of
// J rows of W. For long rows, which are read up to a fifth faster than in pieces of 68 bytes. S warps share J rows.
template <bool DIGITS, int X, int J, int S, int G>
INLINE void lines(GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w, Params p, idx n, idx g, float* r) {
    idx m = p.v[0], k = p.v[1], t = LOCAL_ID, lane = t % 32, share = t / 32 % S, team = t / 32 / S, blocks = k / 32;
    idx i0 = g % p.v[3] * X, j0 = (g / p.v[3] * (G / 32 / S) + team) * J, line = DIGITS ? k / 4 * 3 : k;
    GLOBAL const float* scales = a + m * line;
    a += i0 * line;
    float acc[J][X];
    UNROLL for (int e = 0; e < J * X; e++) acc[e / X][e % X] = 0.0f;
    if (j0 < n) {
        idx down[J];
        UNROLL for (int j = 0; j < J; j++) down[j] = (j0 + j < n ? j : 0) * (blocks * 17);
        w += j0 * (blocks * 17);
        Block8 now[J], next[J];
        idx b = share * 32 + lane;
        if (b < blocks) UNROLL for (int j = 0; j < J; j++) now[j].load(w + down[j], b);
        while (b < blocks) {
            idx later = b + 32 * S;
            if (later < blocks) UNROLL for (int j = 0; j < J; j++) next[j].load(w + down[j], later);
            UNROLL for (int i = 0; i < X; i++) {
                GLOBAL const float* from = a + (i0 + i < m ? i : 0) * line;
                float s[J];
                if (DIGITS) {
                    GLOBAL const uint4* x = (GLOBAL const uint4*)(from + b * 8);
                    int hi[J], lo[J];
                    UNROLL for (int j = 0; j < J; j++) hi[j] = lo[j] = 0;
                    UNROLL for (int f = 0; f < 2; f++) dot16(hi, x + f, now, 4 * f);
                    UNROLL for (int f = 0; f < 2; f++) dot16(lo, x + k / 16 + f, now, 4 * f);
                    UNROLL for (int j = 0; j < J; j++) lo[j] <<= 8;
                    UNROLL for (int f = 0; f < 2; f++) dot16(lo, x + k / 8 + f, now, 4 * f);
                    UNROLL for (int j = 0; j < J; j++) s[j] = FMA((float)hi[j], 65536.0f, (float)lo[j]);
                } else {
                    UNROLL for (int j = 0; j < J; j++) s[j] = 0.0f;
                    UNROLL for (int f = 0; f < 8; f++) {
                        float4 x = *(GLOBAL const float4*)(from + b * 32 + 4 * f);
                        UNROLL for (int j = 0; j < J; j++) {
                            idx c = now[j].codes(f);
                            s[j] = DOT4(x, c, s[j]);
                        }
                    }
                }
                UNROLL for (int j = 0; j < J; j++) acc[j][i] = FMA(s[j], now[j].scale(), acc[j][i]);
            }
            UNROLL for (int j = 0; j < J; j++) now[j] = next[j];
            b = later;
        }
    }
    UNROLL for (int e = 0; e < J * X; e++) {
        float s = acc[e / X][e % X];
        UNROLL for (int d = 16; d > 0; d /= 2) s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
        acc[e / X][e % X] = s;
        if (lane == 0) r[t / 32 * (J * X) + e] = s;
    }
    SYNC;
    if (lane != 0 || share != 0) return;
    UNROLL for (int e = 0; e < J * X; e++) {
        float s = acc[e / X][e % X];
        UNROLL for (int f = 1; f < S; f++) s += r[(team * S + f) * (J * X) + e];
        idx i = i0 + e % X, j = j0 + e / X;
        if (i < m && j < n) o[i * n + j] = DIGITS ? s * scales[i] : s;
    }
}
// U is the blocks between two that start at a word, which `lines` knows.
#define LINES_OF(DIGITS, name, T, X, J, U, S, G, BY) \
KERNEL __launch_bounds__(G, BY) name(GLOBAL float* o, GLOBAL float* o1, GLOBAL float* o2, GLOBAL const float* a, WEIGHTS, Params p) { \
    SHARED float r[G / 32 * J * X]; \
    PICK \
    lines<DIGITS, X, J, S, G>(o, a, w, p, n, g, r); \
}
#define LINES(name, T, X, J, U, S, G, BY) LINES_OF(false, name, T, X, J, U, S, G, BY)
#define BYTES(name, T, X, J, U, S, G, BY) LINES_OF(true, name, T, X, J, U, S, G, BY)

template <int E> struct Side { uint4 hi[E]; uint2 lo[E]; float2 s[E][2]; };

// E eights of rows of A, J sixteens of rows of W a warp; U runs per unit; S shares of the warps of the group.
template <int T, int E, int J, int U, int S, int G>
INLINE void split(GLOBAL float* o, GLOBAL const idx* h, GLOBAL const ushort* w, Params p, idx n, idx g, float* r) {
    const int D = SIXTEEN(T) ? 2 : 1, R = RUNS(T), WD = WORDS(T);
    idx m = p.v[0], k = p.v[1], t = LOCAL_ID;
    idx lane = t % 32, c = lane % 4, at = lane / 4, share = t / 32 % S, team = t / 32 / S, runs = k / 32;
    idx m16 = PADDED(m);
    GLOBAL const uint4* h1 = (GLOBAL const uint4*)h + lane;
    GLOBAL const float* sums = (GLOBAL const float*)(h + m16 * k / 4 * 3);
    GLOBAL const float* scales = sums + 2 * m16 * runs;
    idx i0 = g % p.v[3] * (E * 8), j0 = (g / p.v[3] * (G / 32 / S) + team) * (J * 16);
    GLOBAL const uint2* h0 = (GLOBAL const uint2*)(h + m16 * k / 2) + lane;
    h1 += i0 / 8 * runs * 32;
    h0 += i0 / 8 * runs * 32;
    sums += i0 + c * 2;
    float acc[J][E][4];
    UNROLL for (int j = 0; j < J; j++) UNROLL for (int e = 0; e < E; e++) UNROLL for (int f = 0; f < 4; f++) acc[j][e][f] = 0.0f;
    // Rows past the end read those before, whose results nobody writes.
    idx step = runs / R * WD, r0 = j0 + at;
    if (r0 >= n) r0 = n - 1;
    idx down = r0 + 16 * J - 8 < n ? 8 * step : 0;
    w += r0 * step;
#define ROW_AT(j) (down || (j) == 0 ? (j) * down : r0 + 8 * (j) < n ? (j) * 8 * step : 0)
#define FETCH_W(to, unit) { \
        GLOBAL const ushort* at_ = w + (unit) * U / R * WD; \
        UNROLL for (int j = 0; j < J * 2; j++) to[j].load(at_ + ROW_AT(j), (unit) * U % R, c); }
#define FETCH_X(to, run) { \
        idx run_ = run; \
        UNROLL for (int e = 0; e < E; e++) { \
            to.hi[e] = h1[(e * runs + run_) * 32]; \
            to.lo[e] = h0[(e * runs + run_) * 32]; \
            if (SHIFTS(T)) to.s[e][0] = *(GLOBAL const float2*)(sums + run_ * m16 + e * 8); \
            if (SHIFTS(T) && D == 2) to.s[e][1] = *(GLOBAL const float2*)(sums + (runs + run_) * m16 + e * 8); \
        } }
    Raw<T, U> now[J * 2], next[J * 2];
    Side<E> x, x2;
    idx unit = share;
    if (unit * U < runs) {
        FETCH_W(now, unit)
        FETCH_X(x, unit * U)
    }
    while (unit * U < runs) {
        idx s0 = unit * U % R, later = unit + S;
        bool more = later * U < runs;
        if (more) FETCH_W(next, later)
        float d[J * 2][U][2], low[J * 2][U][2];
        UNROLL for (int j = 0; j < J * 2; j++) now[j].scales(s0, d[j], low[j]);
        UNROLL for (int u = 0; u < U; u++) {
            if (u + 1 < U) FETCH_X(x2, unit * U + u + 1)
            else if (more) FETCH_X(x2, later * U)
            UNROLL for (int j = 0; j < J; j++) {
                idx w_[4];
                UNROLL for (int f = 0; f < 4; f++) w_[f] = SIGNED(T, now[2 * j + f % 2].open(s0, u, f / 2));
                int hi[E][2][4], lo[E][2][4];
                UNROLL for (int e = 0; e < E; e++) UNROLL for (int q = 0; q < D; q++) UNROLL for (int f = 0; f < 4; f++) hi[e][q][f] = lo[e][q][f] = 0;
                // Codes that share a scale go to the same sums. Those of a1 and a0 together stay below 2^27.
                if (D == 1) {
                    UNROLL for (int e = 0; e < E; e++) MMA32(hi[e][0], w_, x.hi[e].x, x.hi[e].y);
                    UNROLL for (int e = 0; e < E; e++) MMA32(lo[e][0], w_, x.hi[e].z, x.hi[e].w);
                    UNROLL for (int e = 0; e < E; e++) UNROLL for (int f = 0; f < 4; f++) lo[e][0][f] <<= 8;
                    UNROLL for (int e = 0; e < E; e++) MMA32(lo[e][0], w_, x.lo[e].x, x.lo[e].y);
                } else {
                    UNROLL for (int e = 0; e < E; e++) MMA16(hi[e][0], w_, x.hi[e].x);
                    UNROLL for (int e = 0; e < E; e++) MMA16(hi[e][1], w_ + 2, x.hi[e].y);
                    UNROLL for (int e = 0; e < E; e++) MMA16(lo[e][0], w_, x.hi[e].z);
                    UNROLL for (int e = 0; e < E; e++) MMA16(lo[e][1], w_ + 2, x.hi[e].w);
                    UNROLL for (int e = 0; e < E; e++) UNROLL for (int q = 0; q < 2; q++) UNROLL for (int f = 0; f < 4; f++) lo[e][q][f] <<= 8;
                    UNROLL for (int e = 0; e < E; e++) MMA16(lo[e][0], w_, x.lo[e].x);
                    UNROLL for (int e = 0; e < E; e++) MMA16(lo[e][1], w_ + 2, x.lo[e].y);
                }
                UNROLL for (int e = 0; e < E; e++) {
                    UNROLL for (int q = 0; q < D; q++) UNROLL for (int f = 0; f < 4; f++) {
                        float v = FMA((float)hi[e][q][f], 65536.0f, (float)lo[e][q][f]);
                        acc[j][e][f] = FMA(v, d[2 * j + f / 2][u][q], acc[j][e][f]);
                    }
                    if (SHIFTS(T)) UNROLL for (int f = 0; f < 4; f++) {
                        float all = f % 2 ? x.s[e][0].y : x.s[e][0].x, first = f % 2 ? x.s[e][1].y : x.s[e][1].x;
                        if (D == 2) acc[j][e][f] = FMA(all - first, low[2 * j + f / 2][u][1], acc[j][e][f]);
                        acc[j][e][f] = FMA(D == 2 ? first : all, low[2 * j + f / 2][u][0], acc[j][e][f]);
                    }
                }
            }
            x = x2;
        }
        UNROLL for (int j = 0; j < 2 * J; j++) now[j] = next[j];
        unit = later;
    }
    UNROLL for (int e = 0; e < J * E * 4; e++) r[(t / 32 * (J * E * 4) + e) * 32 + lane] = acc[e / 4 / E][e / 4 % E][e % 4];
    SYNC;
    UNROLL for (idx v = share; v < J * E * 4; v += S) {
        float s = 0.0f;
        UNROLL for (int f = 0; f < S; f++) s += r[((team * S + f) * (J * E * 4) + v) * 32 + lane];
        idx i = i0 + v / 4 % E * 8 + c * 2 + v % 2, j = j0 + at + 8 * (v / 4 / E * 2 + v % 4 / 2);
        if (i < m && j < n) o[i * n + j] = s * scales[i];
    }
}
#define SPLIT(name, T, E, J, U, S, G, BY) \
KERNEL __launch_bounds__(G, BY) name(GLOBAL float* o, GLOBAL float* o1, GLOBAL float* o2, GLOBAL const idx* a, WEIGHTS, Params p) { \
    SHARED float r[G * J * E * 4]; \
    PICK \
    split<T, E, J, U, S, G>(o, a, w, p, n, g, r); \
}
