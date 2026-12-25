// ---- Products with packed weights on the GPUs of NVIDIA ----
//
// C = A W^T as in packed.c, whose items wait for the memory at each run of 32 weights and read the header of a block again
// for each. Here an item asks for its next weights and activations, as they are stored, before it multiplies those it has,
// and takes U runs of a block at a time, which share a header and words of codes.
//
// 32 items (a warp) have 16 rows of weights, or a multiple: item `lane` has rows lane / 4 and lane / 4 + 8, and of each run of
// 32 elements those from 4 c to 4 c + 4 and the same 16 further, with c = lane % 4. S warps share the runs of the same rows.
//
// FEW multiplies in F32. SPLIT uses the tensor cores, which multiply halves (F16) and add up in F32: `halves` cuts every
// activation in two of them, the nearest one and what is missing, which together keep 22 bits and a sign. The codes
// of the weights are small integers, exact in a half. The error is that of a product in F32.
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

#define MMA(c, a0, a1, a2, a3, b0, b1) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
        : "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))
FN idx prmt(idx a, idx b, idx s) { idx y; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(s)); return y; }
FN idx add2(idx a, idx b) { idx y; asm("add.f16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b)); return y; }
FN ushort narrow(float a) { ushort x; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(x) : "f"(a)); return x; }

// v: m, k, n, tiles. h: [m16 / 8][k / 32][32 lanes] of uint4: the first halves; the same of the second ones; then sums [k / 32][m16]
// of the runs, others of the first half of each, and a scale per row.
KERNEL BOUNDS halves(GLOBAL idx* o, GLOBAL const float* a, Params p) {
    SHARED float r[GROUP / 32];
    idx m = p.v[0], k = p.v[1], i = GROUP_ID, t = LOCAL_ID, m16 = (m + 15) / 16 * 16;
    idx words = m16 * k / 2;
    GLOBAL idx* o2 = o + words;
    GLOBAL float* sums = (GLOBAL float*)(o2 + words);
    if (i >= m) {
        for (idx l = t * 4; l < k; l += 4 * GROUP) {
            idx c = l / 4 % 4, half = l / 16 % 2, at = (i / 8 * (k / 32) + l / 32) * 32 + i % 8 * 4 + c;
            UNROLL for (idx e = 0; e < 2; e++) o[at * 4 + half * 2 + e] = o2[at * 4 + half * 2 + e] = 0;
        }
        for (idx l = t; l < k / 16; l += GROUP) sums[l * m16 + i] = 0.0f;
        if (t == 0) sums[m16 * (k / 16) + i] = 0.0f;
        return;
    }
    a += i * k;
    float most = 0.0f;
    for (idx l = t * 4; l < k; l += 4 * GROUP) {
        float4 x = *(GLOBAL const float4*)(a + l);
        most = fmaxf(most, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    }
    UNROLL for (int d = 16; d > 0; d /= 2) most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, d));
    if (t % 32 == 0) r[t / 32] = most;
    SYNC;
    UNROLL for (int f = 0; f < GROUP / 32; f++) most = fmaxf(most, r[f]);
    int e = (int)(AS_BITS(most) >> 23) - 127 - 14;
    if (e < -126) e = -126;
    if (e > 113) e = 113;
    float up = AS_FLOAT((idx)(127 - e) << 23);
    for (idx l = t * 4; l < k; l += 4 * GROUP) {
        float4 x = *(GLOBAL const float4*)(a + l);
        float v[4] = {x.x * up, x.z * up, x.y * up, x.w * up};
        ushort hi[4], lo[4];
        UNROLL for (int f = 0; f < 4; f++) {
            hi[f] = narrow(v[f]);
            float near_ = wide(hi[f]);
            lo[f] = fabsf(near_) <= 65504.0f ? narrow(v[f] - near_) : 0;
        }
        idx c = l / 4 % 4, half = l / 16 % 2, at = (i / 8 * (k / 32) + l / 32) * 32 + i % 8 * 4 + c;
        UNROLL for (idx e_ = 0; e_ < 2; e_++) {
            o[at * 4 + half * 2 + e_] = hi[2 * e_] | (idx)hi[2 * e_ + 1] << 16;
            o2[at * 4 + half * 2 + e_] = lo[2 * e_] | (idx)lo[2 * e_ + 1] << 16;
        }
        float s = x.x + x.y + (x.z + x.w);
        UNROLL for (int d = 1; d < 4; d *= 2) s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
        if (t % 8 == 0) sums[(k / 32 + l / 32) * m16 + i] = s * up;
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        if (t % 8 == 0) sums[l / 32 * m16 + i] = s * up;
    }
    if (t == 0) sums[m16 * (k / 16) + i] = AS_FLOAT((idx)(127 + e) << 23);
}

// Elements 0 and 2 of four codes less ZERO, and then 1 and 3, as halves: 0x64 above a byte is 1024 more than it.
#define OPEN(T, c, to0, to1) { idx c_ = c; \
    to0 = add2(prmt(c_, 0x64646464u, 0x4240u), 0xE400E400u + ZERO(T) * 0x10001u); \
    to1 = add2(prmt(c_, 0x64646464u, 0x4341u), 0xE400E400u + ZERO(T) * 0x10001u); }
template <int E> struct Side { uint4 hi[E], lo[E]; float2 s[E][2]; };

// E eights of rows of A, J sixteens of rows of W a warp; U runs per unit; S shares of the warps of the group.
template <int T, int E, int J, int U, int S, int G>
INLINE void split(GLOBAL float* o, GLOBAL const idx* h, GLOBAL const ushort* w, Params p, idx n, idx g, float* r) {
    const int D = SIXTEEN(T) ? 2 : 1, R = RUNS(T), WD = WORDS(T);
    idx m = p.v[0], k = p.v[1], t = LOCAL_ID;
    idx lane = t % 32, c = lane % 4, at = lane / 4, share = t / 32 % S, team = t / 32 / S, runs = k / 32;
    idx m16 = (m + 15) / 16 * 16, words = m16 * k / 2;
    GLOBAL const uint4* h1 = (GLOBAL const uint4*)h + lane;
    GLOBAL const float* sums = (GLOBAL const float*)(h + 2 * words);
    GLOBAL const float* scales = sums + 2 * m16 * runs;
    idx i0 = g % p.v[3] * (E * 8), j0 = (g / p.v[3] * (G / 32 / S) + team) * (J * 16);
    h1 += i0 / 8 * runs * 32;
    idx second = words / 4;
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
            GLOBAL const uint4* from_ = h1 + (e * runs + run_) * 32; \
            to.hi[e] = from_[0]; \
            to.lo[e] = from_[second]; \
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
                idx a0[4], a1[4];
                UNROLL for (int e = 0; e < 2; e++) {
                    OPEN(T, now[2 * j].open(s0, u, e), a0[2 * e], a0[2 * e + 1])
                    OPEN(T, now[2 * j + 1].open(s0, u, e), a1[2 * e], a1[2 * e + 1])
                }
                float s[E][2][4];
                UNROLL for (int e = 0; e < E; e++) UNROLL for (int q = 0; q < D; q++) UNROLL for (int f = 0; f < 4; f++) s[e][q][f] = 0.0f;
                // The small halves first. Codes that share a scale go to the same sums.
                UNROLL for (int e = 0; e < E; e++) MMA(s[e][0], a0[0], a1[0], a0[1], a1[1], x.lo[e].x, x.lo[e].y);
                UNROLL for (int e = 0; e < E; e++) MMA(s[e][D - 1], a0[2], a1[2], a0[3], a1[3], x.lo[e].z, x.lo[e].w);
                UNROLL for (int e = 0; e < E; e++) MMA(s[e][0], a0[0], a1[0], a0[1], a1[1], x.hi[e].x, x.hi[e].y);
                UNROLL for (int e = 0; e < E; e++) MMA(s[e][D - 1], a0[2], a1[2], a0[3], a1[3], x.hi[e].z, x.hi[e].w);
                UNROLL for (int e = 0; e < E; e++) {
                    UNROLL for (int q = 0; q < D; q++) UNROLL for (int f = 0; f < 4; f++)
                        acc[j][e][f] = FMA(s[e][q][f], d[2 * j + f / 2][u][q], acc[j][e][f]);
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
