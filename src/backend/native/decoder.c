// ---- Steps of transformer decoders ----
//
// What a layer does between its products when each sequence gets one more position, in one launch
// instead of a dozen: a launch takes a GPU about a microsecond however little it does. The arithmetic
// and its order are those of the kernels it replaces (`binary`, `rms_norm`, `rope`, `to_half`,
// `attend`), so the results have the same bits.

// Four values of a cache in f16, which come in one load.
#if defined(__OPENCL_VERSION__) || defined(__HIP__)
#define WIDE(h) f16_to_f32(h)
#else
INLINE float WIDE(idx h) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"((ushort)h));
    return y;
}
#endif
INLINE float4 widened(uint2 h) {
    float4 y;
    y.x = WIDE(h.x & 0xFFFF);
    y.y = WIDE(h.x >> 16);
    y.z = WIDE(h.y & 0xFFFF);
    y.w = WIDE(h.y >> 16);
    return y;
}

// Values that an item loads before it adds them up.
#define AHEAD 8
#define DOT(e, a, b) e = FMA(a.x, b.x, FMA(a.y, b.y, FMA(a.z, b.z, FMA(a.w, b.w, e))));

#define HAS_BIAS 1
#define HAS_NORM 2
#define HAS_ROPE 4
#define NEIGHBOURS 8
#define ROPE_FIRST 16
#define ONE_PLACE 32

// x / rms(x) * w for a row of d <= GROUP values, one per item.
#define NORMALIZE(x, weight) { \
    float s_ = 1.0f / F(sqrt)(group_reduce(r, FMA(x, x, 0.0f), 0) / (float)d + AS_FLOAT(p.v[8])); \
    if (t < d) x = x * s_ * weight[t]; \
}
// As `rope` in kernels.c comes out of each compiler, which joins one of the two products with the sum.
#ifdef __HIP__
#define TURN(second, x, z, c, s) ((second) ? FMA(x, c, z * s) : FMA(x, c, -(z * s)))
#else
#define TURN(second, x, z, c, s) ((second) ? x * c + z * s : x * c - z * s)
#endif
// Rotates x and y, one value per item, with the angles of query i.
#define ROTATE { \
    qs[t] = x; \
    ks[t] = y; \
    SYNC; \
    if (t < 2 * pairs) { \
        bool second = flags & NEIGHBOURS ? t % 2 == 1 : t >= pairs; \
        idx step = flags & NEIGHBOURS ? 1 : pairs; \
        idx a_ = i * pairs + (flags & NEIGHBOURS ? t / 2 : t % pairs), other = second ? t - step : t + step; \
        float x2 = qs[other], y2 = ks[other]; \
        x = TURN(second, x, x2, c[a_], s[a_]); \
        y = TURN(second, y, y2, c[a_], s[a_]); \
    } \
    SYNC; \
}

// The new query, key and value of head h of row i, one value of each per item: x, y and z.
//
// v: heads, key heads, d and what there is (the bits above), pairs of the rotation and eps, in the places of `attend_step`.
INLINE void new_row(float* x_, float* y_, float* z_, idx i, idx h, idx kh, GLOBAL const float* q, GLOBAL const float* k, GLOBAL const float* v,
                    GLOBAL const float* bq, GLOBAL const float* bk, GLOBAL const float* bv, GLOBAL const float* nq,
                    GLOBAL const float* nk, GLOBAL const float* c, GLOBAL const float* s, Params p, LOCAL float* r,
                    LOCAL float* qs, LOCAL float* ks) {
    idx t = LOCAL_ID, heads = p.v[1], kv = p.v[2], d = p.v[4], flags = p.v[6], pairs = p.v[7];
    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (t < d) {
        idx from = (i * kv + kh) * d + t;
        x = q[(i * heads + h) * d + t];
        y = k[from];
        z = v[from];
        if (flags & HAS_BIAS) {
            x = x + bq[h * d + t];
            y = y + bk[kh * d + t];
            z = z + bv[kh * d + t];
        }
    }
    if ((flags & HAS_ROPE) && (flags & ROPE_FIRST)) ROTATE
    if (flags & HAS_NORM) {
        NORMALIZE(x, nq)
        NORMALIZE(y, nk)
    }
    if ((flags & HAS_ROPE) && !(flags & ROPE_FIRST)) ROTATE
    *x_ = x;
    *y_ = y;
    *z_ = z;
}

// The rows of a prompt before `attend_prompt` (prompt.c): the queries as [heads, n, d], and the keys and values in a cache in f16, a group
// for each row of each head.
//
// v: as in `attend_step`, with the first row to write in 9.
KERNEL BOUNDS prompt_rows(GLOBAL float* o, GLOBAL const float* q, GLOBAL const float* k, GLOBAL const float* v, GLOBAL ushort* keys,
                          GLOBAL ushort* values, GLOBAL const float* bq, GLOBAL const float* bk, GLOBAL const float* bv,
                          GLOBAL const float* nq, GLOBAL const float* nk, GLOBAL const float* c, GLOBAL const float* s, Params p) {
    SHARED float r[GROUP];
    SHARED float qs[GROUP];
    SHARED float ks[GROUP];
    idx t = LOCAL_ID, n = p.v[0], d = p.v[4], i = GROUP_ID % n, h = GROUP_ID / n, share = p.v[1] / p.v[2], kh = h / share;
    float x, y, z;
    new_row(&x, &y, &z, i, h, kh, q, k, v, bq, bk, bv, nq, nk, c, s, p, r, qs, ks);
    if (t >= d) return;
    o[(h * n + i) * d + t] = x;
    if (h % share == 0) {
        idx to = (kh * p.v[3] + p.v[9] + i) * d + t;
        keys[to] = (ushort)f16_from_bits(AS_BITS(y));
        values[to] = (ushort)f16_from_bits(AS_BITS(z));
    }
}

// One query, a group for each. The new key and value go to the cache, and since other groups may
// read it before they are there, each group uses its own copy.
//
// v: queries of a head, heads, key heads, room, d (a multiple of 4 up to GROUP), scale, what there is
// (the bits above), pairs of the rotation, eps, and with ONE_PLACE what `at` would say.
INLINE void attend_step(const int F16, GLOBAL float* o, GLOBAL const float* q, GLOBAL const float* k,
                        GLOBAL const float* v, GLOBAL ushort* keys, GLOBAL ushort* values, GLOBAL const idx* at,
                        GLOBAL const float* bq, GLOBAL const float* bk, GLOBAL const float* bv,
                        GLOBAL const float* nq, GLOBAL const float* nk, GLOBAL const float* c, GLOBAL const float* s,
                        Params p, LOCAL float* r, LOCAL float* w, LOCAL float* qs, LOCAL float* ks, LOCAL float* vs) {
    idx g = GROUP_ID, t = LOCAL_ID, n = p.v[0], heads = p.v[1], kv = p.v[2], d = p.v[4], flags = p.v[6];
    idx i = g % n, h = g / n, share = heads / kv, kh = h / share;
    idx first = flags & ONE_PLACE ? p.v[9] : at[2 * i], seen = flags & ONE_PLACE ? p.v[10] : at[2 * i + 1];
    first = (kh * p.v[3] + first) * d;
    float x, y, z;
    new_row(&x, &y, &z, i, h, kh, q, k, v, bq, bk, bv, nq, nk, c, s, p, r, qs, ks);
    if (t < d) {
        idx to = first + (seen - 1) * d + t;
        bool writes = h % share == 0;
        if (F16) {
            idx a = f16_from_bits(AS_BITS(y)), b = f16_from_bits(AS_BITS(z));
            if (writes) {
                keys[to] = (ushort)a;
                values[to] = (ushort)b;
            }
            y = WIDE(a);
            z = WIDE(b);
        } else if (writes) {
            ((GLOBAL float*)keys)[to] = y;
            ((GLOBAL float*)values)[to] = z;
        }
    }
    qs[t] = x;
    ks[t] = y;
    vs[t] = z;
    SYNC;

    // As `attend` in kernels.c, which explains it.
    idx quads = d / 4, lanes = GROUP / quads, col = t % quads, lane = t / quads;
    float scale = AS_FLOAT(p.v[5]), top = NEG_INF, total = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (idx base = 0; base < seen; base += GROUP) {
        float e = NEG_INF;
        idx row = base + t;
        if (row < seen) {
            e = 0.0f;
            idx from = first + row * d, j = 0;
            bool new_ = row + 1 == seen;
            // A load takes hundreds of cycles, but others can start meanwhile: as many as there are
            // registers for, before the first sum.
            if (new_) {
                for (; j < d; j += 4) {
                    float4 a = *(LOCAL const float4*)(qs + j), u = *(LOCAL const float4*)(ks + j);
                    DOT(e, a, u)
                }
            } else if (F16) {
                for (; j + 64 <= d; j += 64) {
                    uint2 u[16];
                    UNROLL for (int f = 0; f < 16; f++) u[f] = *(GLOBAL const uint2*)(keys + from + j + 4 * f);
                    UNROLL for (int f = 0; f < 16; f++) {
                        float4 a = *(LOCAL const float4*)(qs + j + 4 * f), b = widened(u[f]);
                        DOT(e, a, b)
                    }
                }
                for (; j < d; j += 4) {
                    float4 a = *(LOCAL const float4*)(qs + j), b = widened(*(GLOBAL const uint2*)(keys + from + j));
                    DOT(e, a, b)
                }
            } else {
                GLOBAL const float* row_ = (GLOBAL const float*)keys + from;
                for (; j + 32 <= d; j += 32) {
                    float4 u[8];
                    UNROLL for (int f = 0; f < 8; f++) u[f] = *(GLOBAL const float4*)(row_ + j + 4 * f);
                    UNROLL for (int f = 0; f < 8; f++) {
                        float4 a = *(LOCAL const float4*)(qs + j + 4 * f);
                        DOT(e, a, u[f])
                    }
                }
                for (; j < d; j += 4) {
                    float4 a = *(LOCAL const float4*)(qs + j), b = *(GLOBAL const float4*)(row_ + j);
                    DOT(e, a, b)
                }
            }
            e *= scale;
        }
        float m = group_reduce(r, e, 1);
        m = m > top ? m : top;
        float fade = base == 0 ? 0.0f : F(exp)(top - m);
        top = m;
        e = F(exp)(e - m);
        w[t] = e;
        total = total * fade + group_reduce(r, e, 0);
        a0 *= fade;
        a1 *= fade;
        a2 *= fade;
        a3 *= fade;
        idx count = seen - base < GROUP ? seen - base : GROUP;
        if (lane < lanes) {
            for (idx j = lane; j < count; j += AHEAD * lanes) {
                float4 wide[AHEAD];
                uint2 half_[AHEAD];
                UNROLL for (int f = 0; f < AHEAD; f++) {
                    idx l = j + f * lanes, from = first + (base + l) * d + 4 * col;
                    // The last one is not read from the cache, where it may not be yet.
                    if (l < count && base + l + 1 < seen) {
                        if (F16) half_[f] = *(GLOBAL const uint2*)(values + from);
                        else wide[f] = *(GLOBAL const float4*)((GLOBAL const float*)values + from);
                    }
                }
                UNROLL for (int f = 0; f < AHEAD; f++) {
                    idx l = j + f * lanes;
                    if (l < count) {
                        float b = w[l];
                        float4 u = base + l + 1 == seen ? *(LOCAL const float4*)(vs + 4 * col)
                                   : F16 ? widened(half_[f]) : wide[f];
                        a0 = FMA(b, u.x, a0);
                        a1 = FMA(b, u.y, a1);
                        a2 = FMA(b, u.z, a2);
                        a3 = FMA(b, u.w, a3);
                    }
                }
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
            idx from = 4 * (l * quads + col);
            a0 += w[from];
            a1 += w[from + 1];
            a2 += w[from + 2];
            a3 += w[from + 3];
        }
        o += (i * heads + h) * d + 4 * col;
        o[0] = a0 / total;
        o[1] = a1 / total;
        o[2] = a2 / total;
        o[3] = a3 / total;
    }
}

#define ATTEND_STEP(name, F16) \
KERNEL BOUNDS name(GLOBAL float* o, GLOBAL const float* q, GLOBAL const float* k, GLOBAL const float* v, \
                   GLOBAL ushort* keys, GLOBAL ushort* values, GLOBAL const idx* at, GLOBAL const float* bq, \
                   GLOBAL const float* bk, GLOBAL const float* bv, GLOBAL const float* nq, GLOBAL const float* nk, \
                   GLOBAL const float* c, GLOBAL const float* s, Params p) { \
    SHARED float r[GROUP]; \
    SHARED float w[4 * GROUP]; \
    SHARED float qs[GROUP] __attribute__((aligned(16))); \
    SHARED float ks[GROUP] __attribute__((aligned(16))); \
    SHARED float vs[GROUP] __attribute__((aligned(16))); \
    attend_step(F16, o, q, k, v, keys, values, at, bq, bk, bv, nq, nk, c, s, p, r, w, qs, ks, vs); \
}
ATTEND_STEP(attend_step_f32, 0)
ATTEND_STEP(attend_step_f16, 1)

// z = a + b, and o = z / rms(z) * w of every row, one group each: the end of a block of a decoder and
// the start of the next.
//
// v: n, whether there is a scale, eps
// Rows of up to 4096 whole: with half of one, those of 4096 took twice the time.
#define HELD 16
KERNEL BOUNDS add_rms_norm(GLOBAL float* z, GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b,
                           GLOBAL const float* w, Params p) {
    SHARED float r[GROUP];
    idx n = p.v[0], t = LOCAL_ID, scaled = p.v[1];
    a += GROUP_ID * n;
    b += GROUP_ID * n;
    z += GROUP_ID * n;
    o += GROUP_ID * n;
    float s = 0.0f, x[HELD], y[HELD], v[HELD];
    // The first ones of each item stay in registers. All the loads are on their way before the first sum.
    UNROLL for (int e = 0; e < HELD; e++) {
        idx j = t + e * GROUP;
        x[e] = y[e] = 0.0f;
        if (j < n) {
            x[e] = a[j];
            y[e] = b[j];
            if (scaled) v[e] = w[j];
        }
    }
    UNROLL for (int e = 0; e < HELD; e++) {
        idx j = t + e * GROUP;
        if (j < n) {
            x[e] = x[e] + y[e];
            z[j] = x[e];
            s = FMA(x[e], x[e], s);
        }
    }
    for (idx j = t + HELD * GROUP; j < n; j += GROUP) {
        float u = a[j] + b[j];
        z[j] = u;
        s = FMA(u, u, s);
    }
    s = 1.0f / F(sqrt)(group_reduce(r, s, 0) / (float)n + AS_FLOAT(p.v[2]));
    UNROLL for (int e = 0; e < HELD; e++) {
        idx j = t + e * GROUP;
        if (j < n) o[j] = scaled ? x[e] * s * v[e] : x[e] * s;
    }
    for (idx j = t + HELD * GROUP; j < n; j += GROUP) {
        float u = a[j] + b[j];
        o[j] = scaled ? u * s * w[j] : u * s;
    }
}
