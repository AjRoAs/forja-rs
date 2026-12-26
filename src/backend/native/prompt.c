// ---- Prompts: attention of many queries ----
//
// A warp has 16 queries of a head, WARPS a group. The keys and values of the cache, in f16, go through the memory of the group, KEYS rows
// at a time, in two halves. The tensor cores multiply f16 and add up in f32: a query goes in two halves whose sum has 22 bits, and so do the
// weights of the values, so that nothing is lost against products in f32. The scores never leave the registers: those of 8 keys are, lane by
// lane, half of what the product with the values takes. Sums are kept relative to the largest score so far, as in `attend`.
// The best of 16, 32 and 64 on the RTX 5060 Ti for each size of head.
#define KEYS_OF(d) ((d) == 128 ? 16 : 32)
#define KEYS KEYS_OF(DIM)
#define WARPS 8
#define MMA_F16(c, a, b) \
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
        : "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3]) : "r"((a)[0]), "r"((a)[1]), "r"((a)[2]), "r"((a)[3]), "r"((b)[0]), "r"((b)[1]))
#define DOF __device__ __forceinline__
DOF idx half_of(float x) { ushort y; asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(y) : "f"(x)); return y; }
DOF float wide_of(idx h) { float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"((ushort)h)); return y; }
// x and y as the sums of two halves: a pair of the large ones and one of the small ones.
DOF void in_halves(float x, float y, idx& large, idx& small) {
    idx a = half_of(x), b = half_of(y);
    large = a | b << 16;
    small = half_of(x - wide_of(a)) | half_of(y - wide_of(b)) << 16;
}

// v: queries of a head, heads, key heads, room, scale, the first row of the cache that is read, and how many the first query sees.
template <int DIM>
DOF void attend_prompt(float* o, const float* q, const ushort* keys, const ushort* values, Params p, idx* sk, idx* sv) {
    const int STEPS = DIM / 16, G = 32 * WARPS;
    idx t = LOCAL_ID, lane = t % 32, c = lane % 4, at = lane / 4, warp = t / 32;
    idx tq = p.v[0], heads = p.v[1], kv = p.v[2], tiles = (tq + 16 * WARPS - 1) / (16 * WARPS);
    // The last queries see the most keys, so they go first.
    idx head = GROUP_ID % heads, row0 = (tiles - 1 - GROUP_ID / heads) * (16 * WARPS), row = row0 + warp * 16 + at;
    idx seen = p.v[6], last = seen + (row0 + 16 * WARPS < tq ? row0 + 16 * WARPS : tq) - 1;
    idx from = (head / (heads / kv) * p.v[3] + p.v[5]) * DIM;
    keys += from;
    values += from;
    bool works = row0 + warp * 16 < tq;
    q += (head * tq + row) * DIM + c * 2;
    float2 x[STEPS][4];
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int e = 0; e < 4; e++) {
        idx r = row + e % 2 * 8;
        x[s][e].x = x[s][e].y = 0.0f;
        if (r < tq) x[s][e] = *(const float2*)(q + e % 2 * 8 * DIM + s * 16 + e / 2 * 8);
    }
    float most = 0.0f;
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int e = 0; e < 4; e++) most = fmaxf(most, fmaxf(fabsf(x[s][e].x), fabsf(x[s][e].y)));
    UNROLL for (int f = 16; f > 0; f /= 2) most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, f));
    // A power of two that takes the largest to 2^14 or a little more.
    idx power = AS_BITS(most) >> 23;
    bool usual = power > 20 && power < 235;
    float up = usual ? AS_FLOAT((127 + 14 + 127 - power) << 23) : 1.0f, scale = AS_FLOAT(p.v[4]) * (usual ? AS_FLOAT((power - 14) << 23) : 1.0f);
    idx qs[STEPS][2][4];
    UNROLL for (int s = 0; s < STEPS; s++) UNROLL for (int e = 0; e < 4; e++) in_halves(x[s][e].x * up, x[s][e].y * up, qs[s][0][e], qs[s][1][e]);

    float acc[STEPS * 2][4], top[2] = {-3.4028235e38f, -3.4028235e38f}, total[2] = {0.0f, 0.0f};
    UNROLL for (int d = 0; d < STEPS * 2; d++) UNROLL for (int f = 0; f < 4; f++) acc[d][f] = 0.0f;
    // What an item takes of KEYS rows: 4 values of so many keys, and of so many pairs of rows of values.
    const int QUADS = DIM / 4, TAKE = KEYS * QUADS / G;
    uint2 k[TAKE], v[TAKE];
#define READ(j0) UNROLL for (int z = 0; z < TAKE; z++) { \
        idx i_ = t + z * G, r_ = i_ / QUADS, l_ = (j0) + r_; \
        k[z].x = k[z].y = v[z].x = v[z].y = 0; \
        if (l_ < last) { \
            k[z] = *(const uint2*)(keys + l_ * DIM + i_ % QUADS * 4); \
            v[z] = *(const uint2*)(values + l_ * DIM + i_ % QUADS * 4); \
        } \
    }
    // sk: [8 keys][16 columns][2][lane], sv: [16 keys][8 columns][2][lane], as the products take them.
#define KEEP(half_) UNROLL for (int z = 0; z < TAKE; z++) { \
        idx i_ = t + z * G, r_ = i_ / QUADS, j_ = i_ % QUADS; \
        idx* to_ = sk + ((half_) * (KEYS / 8 * STEPS) + r_ / 8 * STEPS + j_ / 4) * 64 + j_ % 4 / 2 * 32 + r_ % 8 * 4 + j_ % 2 * 2; \
        to_[0] = k[z].x; \
        to_[1] = k[z].y; \
        ushort* low_ = (ushort*)(sv + ((half_) * (KEYS / 16 * STEPS * 2) + r_ / 16 * (STEPS * 2) + j_ / 2) * 64 + r_ % 16 / 8 * 32 + j_ % 2 * 16 + r_ % 8 / 2) + r_ % 2; \
        low_[0] = (ushort)v[z].x; \
        low_[8] = (ushort)(v[z].x >> 16); \
        low_[16] = (ushort)v[z].y; \
        low_[24] = (ushort)(v[z].y >> 16); \
    }
    READ(0)
    KEEP(0)
    SYNC;
    idx buf = 0;
    for (idx j0 = 0; j0 < last; j0 += KEYS) {
        READ(j0 + KEYS)
        if (works) {
            const idx* bk = sk + buf * (KEYS / 8 * STEPS) * 64 + lane;
            const idx* bv = sv + buf * (KEYS / 16 * STEPS * 2) * 64 + lane;
            float s[KEYS / 8][4];
            UNROLL for (int b = 0; b < KEYS / 8; b++) UNROLL for (int f = 0; f < 4; f++) s[b][f] = 0.0f;
            UNROLL for (int e = 0; e < STEPS; e++) {
                idx y[KEYS / 8][2];
                UNROLL for (int b = 0; b < KEYS / 8; b++) UNROLL for (int f = 0; f < 2; f++) y[b][f] = bk[((b * STEPS + e) * 2 + f) * 32];
                UNROLL for (int b = 0; b < KEYS / 8; b++) MMA_F16(s[b], qs[e][1], y[b]);
                UNROLL for (int b = 0; b < KEYS / 8; b++) MMA_F16(s[b], qs[e][0], y[b]);
            }
            float now[2] = {top[0], top[1]};
            UNROLL for (int b = 0; b < KEYS / 8; b++) UNROLL for (int f = 0; f < 4; f++) {
                idx j = j0 + b * 8 + c * 2 + f % 2;
                s[b][f] = j < seen + row + f / 2 * 8 ? s[b][f] * scale : AS_FLOAT(0xFF800000u);
                now[f / 2] = s[b][f] > now[f / 2] ? s[b][f] : now[f / 2];
            }
            UNROLL for (int f = 0; f < 2; f++) {
                float other = __shfl_xor_sync(0xFFFFFFFFu, now[f], 1);
                now[f] = other > now[f] ? other : now[f];
                other = __shfl_xor_sync(0xFFFFFFFFu, now[f], 2);
                now[f] = other > now[f] ? other : now[f];
                float fade = expf(top[f] - now[f]);
                top[f] = now[f];
                total[f] *= fade;
                UNROLL for (int d = 0; d < STEPS * 2; d++) UNROLL for (int e = 0; e < 2; e++) acc[d][f * 2 + e] *= fade;
            }
            // Weights up to 2^15.
            idx w[KEYS / 16][2][4];
            UNROLL for (int b = 0; b < KEYS / 8; b++) UNROLL for (int f = 0; f < 2; f++) {
                float a0 = expf(s[b][f * 2] - now[f]), a1 = expf(s[b][f * 2 + 1] - now[f]);
                total[f] += a0 + a1;
                in_halves(a0 * 32768.0f, a1 * 32768.0f, w[b / 2][0][b % 2 * 2 + f], w[b / 2][1][b % 2 * 2 + f]);
            }
            UNROLL for (int d = 0; d < STEPS * 2; d++) UNROLL for (int b = 0; b < KEYS / 16; b++) {
                idx y[2];
                UNROLL for (int f = 0; f < 2; f++) y[f] = bv[((b * STEPS * 2 + d) * 2 + f) * 32];
                MMA_F16(acc[d], w[b][1], y);
                MMA_F16(acc[d], w[b][0], y);
            }
        }
        buf ^= 1;
        KEEP(buf)
        SYNC;
    }
    if (!works) return;
    o += head * DIM + c * 2;
    UNROLL for (int f = 0; f < 2; f++) {
        float all = total[f];
        all += __shfl_xor_sync(0xFFFFFFFFu, all, 1);
        all += __shfl_xor_sync(0xFFFFFFFFu, all, 2);
        idx r = row + f * 8;
        if (r < tq) UNROLL for (int d = 0; d < STEPS * 2; d++) {
            float2 y;
            y.x = acc[d][f * 2] / 32768.0f / all;
            y.y = acc[d][f * 2 + 1] / 32768.0f / all;
            *(float2*)(o + r * (heads * DIM) + d * 8) = y;
        }
    }
}
#define PROMPT(DIM) \
KERNEL __launch_bounds__(32 * WARPS, 1) attend_prompt_##DIM(float* o, const float* q, const ushort* keys, const ushort* values, Params p) { \
    __shared__ __align__(16) idx sk[2 * KEYS_OF(DIM) / 8 * DIM / 16 * 64]; \
    __shared__ __align__(16) idx sv[2 * KEYS_OF(DIM) / 16 * DIM / 8 * 64]; \
    attend_prompt<DIM>(o, q, keys, values, p, sk, sv); \
}
PROMPT(64)
PROMPT(128)

// What `v[6]` says there is, as in decoder.c.
#define HAS_BIAS 1
#define HAS_NORM 2
#define HAS_ROPE 4
#define NEIGHBOURS 8
#define ROPE_FIRST 16

// Rounded before it is added to anything.
DOF float square(float x) { float y; asm("mul.rn.f32 %0, %1, %1;" : "=f"(y) : "f"(x)); return y; }

// The rows of a prompt before `attend_prompt`: the queries as [heads, n, d], and the keys and values in the cache. A warp for each vector, PER
// values in a row per lane, so that nothing waits at a barrier. The bits are those of `attend_step`: the squares add up in the order of
// `team_reduce`, 16 in a row and then those sums.
//
// v: queries of a head, heads, key heads, room, d, -, what there is, pairs of the rotation, eps, the first row to write.
template <int DIM>
DOF void prompt_rows(float* o, const float* q, const float* k, const float* v, ushort* keys, ushort* values, const float* bq, const float* bk,
                     const float* bv, const float* nq, const float* nk, const float* c, const float* s, Params p) {
    const int PER = DIM / 32, LANES = 16 / PER;
    idx n = p.v[0], heads = p.v[1], kv = p.v[2], flags = p.v[6], pairs = p.v[7], lane = LOCAL_ID % 32;
    idx at = GROUP_ID * WARPS + LOCAL_ID / 32, i = at / (heads + kv), h = at % (heads + kv), j = lane * PER;
    if (i >= n) return;
    bool query = h < heads;
    if (!query) h -= heads;
    const float *from = query ? q + (i * heads + h) * DIM : k + (i * kv + h) * DIM, *bias = query ? bq : bk, *weight = query ? nq : nk;
    float x[PER], z[PER], w[PER], cs[PER], sn[PER];
    idx second[PER];
    UNROLL for (int f = 0; f < PER; f++) {
        x[f] = from[j + f];
        if (!query) z[f] = v[(i * kv + h) * DIM + j + f];
        if (flags & HAS_NORM) w[f] = weight[j + f];
        second[f] = flags & NEIGHBOURS ? f % 2 : j + f >= pairs;
        if ((flags & HAS_ROPE) && j + f < 2 * pairs) {
            idx a = i * pairs + (flags & NEIGHBOURS ? (j + f) / 2 : (j + f) % pairs);
            cs[f] = c[a];
            sn[f] = s[a];
        }
    }
    if (flags & HAS_BIAS) UNROLL for (int f = 0; f < PER; f++) {
        x[f] = x[f] + bias[h * DIM + j + f];
        if (!query) z[f] = z[f] + bv[h * DIM + j + f];
    }
    for (int step = 0; step < 2; step++) {
        if ((flags & HAS_ROPE) && step == (flags & ROPE_FIRST ? 0 : 1)) {
            float y[PER];
            idx away = pairs / PER, other = j >= pairs ? lane - away : lane + away;
            UNROLL for (int f = 0; f < PER; f++) y[f] = flags & NEIGHBOURS ? x[f ^ 1] : __shfl_sync(0xFFFFFFFFu, x[f], other);
            UNROLL for (int f = 0; f < PER; f++)
                if (j + f < 2 * pairs) x[f] = second[f] ? x[f] * cs[f] + y[f] * sn[f] : x[f] * cs[f] - y[f] * sn[f];
        }
        if ((flags & HAS_NORM) && step == (flags & ROPE_FIRST ? 1 : 0)) {
            float sum = 0.0f;
            UNROLL for (int l = 0; l < LANES; l++) {
                float before = l == 0 ? 0.0f : __shfl_sync(0xFFFFFFFFu, sum, (lane - 1) % 32);
                if (lane % LANES == l) {
                    UNROLL for (int f = 0; f < PER; f++) sum = l + f == 0 ? square(x[f]) : (f == 0 ? before : sum) + square(x[f]);
                }
            }
            float all = __shfl_sync(0xFFFFFFFFu, sum, LANES - 1);
            UNROLL for (int l = 1; l < DIM / 16; l++) all += __shfl_sync(0xFFFFFFFFu, sum, l * LANES + LANES - 1);
            float r = 1.0f / sqrtf(all / (float)DIM + AS_FLOAT(p.v[8]));
            UNROLL for (int f = 0; f < PER; f++) x[f] = x[f] * r * w[f];
        }
    }
    if (query) {
        UNROLL for (int f = 0; f < PER; f++) o[(h * n + i) * DIM + j + f] = x[f];
    } else {
        idx to = (h * p.v[3] + p.v[9] + i) * DIM + j;
        UNROLL for (int f = 0; f < PER; f++) {
            keys[to + f] = (ushort)f16_from_bits(AS_BITS(x[f]));
            values[to + f] = (ushort)f16_from_bits(AS_BITS(z[f]));
        }
    }
}
#define ROWS_OF(DIM) \
KERNEL __launch_bounds__(32 * WARPS, 4) prompt_rows_##DIM(float* o, const float* q, const float* k, const float* v, ushort* keys, ushort* values, \
                                                       const float* bq, const float* bk, const float* bv, const float* nq, const float* nk, \
                                                       const float* c, const float* s, Params p) { \
    prompt_rows<DIM>(o, q, k, v, keys, values, bq, bk, bv, nq, nk, c, s, p); \
}
ROWS_OF(64)
ROWS_OF(128)
