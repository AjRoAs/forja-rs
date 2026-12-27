// Rows normalized as they are stored: layer norm, RMS norm, softmax and its logarithm, in F16 and
// BF16. Compiled after the start of aggregate.c (its types and conversions), once for each KIND and
// T: see native/norms.rs.
//
// v: rows, n, side, eps, flags (1: a scale, 2: a shift, 4: those are in F32). A team of side * side
// items takes a row, 8 neighbouring values each at a time. n is a multiple of 8.

#define LAYER 0
#define RMS 1
#define SOFTMAX 2
#define LOG_SOFTMAX 3
#define UNIT 4

// Blocks of 8 values that an item keeps, instead of reading them again.
#define HELD 2

typedef struct { float v[8]; } Eight;

FN Eight eight(uint4 u) {
    Eight y;
    y.v[0] = open_half(u.x & 0xFFFF);
    y.v[1] = open_half(u.x >> 16);
    y.v[2] = open_half(u.y & 0xFFFF);
    y.v[3] = open_half(u.y >> 16);
    y.v[4] = open_half(u.z & 0xFFFF);
    y.v[5] = open_half(u.z >> 16);
    y.v[6] = open_half(u.w & 0xFFFF);
    y.v[7] = open_half(u.w >> 16);
    return y;
}

FN idx half_of(float x) { return T == F16 ? round_f16(AS_BITS(x)) : round_bf16(AS_BITS(x)); }

// The sum (or with `most` the maximum) of `v` over a team, for all its items.
FN float team(LOCAL float* r, float v, idx t, idx side, int most) {
    r[t] = v;
    SYNC;
    if (t < side) {
        v = r[t * side];
        for (idx e = 1; e < side; e++) { float w = r[t * side + e]; v = most ? (w > v ? w : v) : v + w; }
        r[t * side] = v;
    }
    SYNC;
    if (t == 0) {
        for (idx e = 1; e < side; e++) { float w = r[e * side]; v = most ? (w > v ? w : v) : v + w; }
        r[0] = v;
    }
    SYNC;
    v = r[0];
    SYNC;
    return v;
}

// Runs `body` for every value x of the item at place j of its row, and every block.
#define EACH(body) \
    UNROLL for (idx h = 0; h < HELD; h++) if (t + h * all < blocks) { \
        Eight b = held[h]; \
        UNROLL for (int e = 0; e < 8; e++) { float x = b.v[e]; body; } \
    } \
    for (idx k = t + HELD * all; k < blocks; k += all) { \
        Eight b = eight(a[k]); \
        UNROLL for (int e = 0; e < 8; e++) { float x = b.v[e]; body; } \
    }

KERNEL NAME(GLOBAL idx* out, GLOBAL const idx* in, GLOBAL const idx* w, GLOBAL const idx* s, Params p) {
    SHARED float shared[GROUP];
    idx n = p.v[1], side = p.v[2], all = side * side, flags = p.v[4];
    idx t = LOCAL_ID % all, row = GROUP_ID * (GROUP / all) + LOCAL_ID / all;
    LOCAL float* r = shared + (LOCAL_ID - t);
    // A team without a row computes another one, since all have to reach the barriers.
    int mine = row < p.v[0];
    if (!mine) row = p.v[0] - 1;
    idx blocks = n / 8;
    GLOBAL const uint4* a = (GLOBAL const uint4*)in + row * blocks;
    GLOBAL uint4* o = (GLOBAL uint4*)out + row * blocks;
    Eight held[HELD];
    UNROLL for (idx h = 0; h < HELD; h++) if (t + h * all < blocks) held[h] = eight(a[t + h * all]);

    float shift = 0.0f, scale = 1.0f, acc = 0.0f;
#if KIND == LAYER
    EACH(acc += x)
    shift = team(r, acc, t, side, 0) / (float)n;
    acc = 0.0f;
    EACH({ float d = x - shift; acc = FMA(d, d, acc); })
    scale = 1.0f / F(sqrt)(team(r, acc, t, side, 0) / (float)n + AS_FLOAT(p.v[3]));
#elif KIND == RMS
    EACH(acc = FMA(x, x, acc))
    scale = 1.0f / F(sqrt)(team(r, acc, t, side, 0) / (float)n + AS_FLOAT(p.v[3]));
#elif KIND == UNIT
    EACH(acc = FMA(x, x, acc))
    acc = F(sqrt)(team(r, acc, t, side, 0));
    scale = 1.0f / (acc < AS_FLOAT(p.v[3]) ? AS_FLOAT(p.v[3]) : acc);
#else
    float m = VALUE(0xFF800000u), ties = 0.0f;
    EACH(m = x > m ? x : m)
    m = team(r, m, t, side, 1);
    // The maxima count apart, so that log1p keeps the digits of the small terms.
    EACH({ if (x == m) ties += 1.0f; else acc += F(exp)(x - m); })
    acc = team(r, acc, t, side, 0);
    ties = team(r, ties, t, side, 0);
    shift = KIND == SOFTMAX ? m : m + F(log1p)(acc + (ties - 1.0f));
    scale = 1.0f / (acc + ties);
#endif
    if (!mine) return;
    for (idx k = t, h = 0; k < blocks; k += all, h++) {
        Eight b = h == 0 ? held[0] : HELD > 1 && h == 1 ? held[1] : eight(a[k]);
        Eight ws, ss;
        if (flags & 1) {
            if (flags & 4) UNROLL for (int e = 0; e < 8; e++) ws.v[e] = AS_FLOAT(w[k * 8 + e]);
            else ws = eight(((GLOBAL const uint4*)w)[k]);
        }
        if (flags & 2) {
            if (flags & 4) UNROLL for (int e = 0; e < 8; e++) ss.v[e] = AS_FLOAT(s[k * 8 + e]);
            else ss = eight(((GLOBAL const uint4*)s)[k]);
        }
        idx y[8];
        UNROLL for (int e = 0; e < 8; e++) {
            float x = b.v[e] - shift;
#if KIND == SOFTMAX
            x = F(exp)(x) * scale;
#elif KIND != LOG_SOFTMAX
            x *= scale;
            if (flags & 1) x *= ws.v[e];
            if (flags & 2) x += ss.v[e];
#endif
            y[e] = half_of(x);
        }
        uint4 u;
        u.x = y[0] | y[1] << 16;
        u.y = y[2] | y[3] << 16;
        u.z = y[4] | y[5] << 16;
        u.w = y[6] | y[7] << 16;
        o[k] = u;
    }
}
