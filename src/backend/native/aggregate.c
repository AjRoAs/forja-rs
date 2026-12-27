// One statistic per line of [outer, n, inner], in one pass over the stored type. Each kernel is this
// file with its own NAME, T (how elements are stored), OP and ROWS: see backend/aggregate.rs, which
// numbers them.
//
// Work items gather a State each, and states join in any order, so a line may be cut into parts whose
// states another launch joins (T == STATES).

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define LOCAL __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
typedef uchar byte_t;
#else
#define SHARED __shared__
#define LOCAL
#define SYNC __syncthreads()
typedef unsigned char byte_t;
#endif

#define UNROLL _Pragma("unroll")

#define F32 0
#define F16 1
#define BF16 2
#define I32 3
#define BYTES 4
#define STATES 5
#define INT_STATES 6

#define SUM 0
#define MAX 1
#define MIN 2
#define PROD 3
#define NORM1 4
#define NORM2 5
#define NORMP 6
#define VAR 7
#define LSE 8
#define NANMAX 9
#define NANMIN 10
#define ARGMAX 11
#define ARGMIN 12
#define ANY 13
#define ALL 14

#define WHOLE (T == I32 || T == BYTES || T == INT_STATES)
#define ARG (OP == ARGMAX || OP == ARGMIN)
// Words of a state.
#if OP == VAR || OP == LSE
#define W 3
#elif OP == ARGMAX || OP == ARGMIN
#define W 2
#else
#define W 1
#endif

#if T == I32 || T == BYTES || T == INT_STATES
typedef int val;
#define BITS(x) ((idx)(x))
#define VALUE(x) ((int)(x))
#else
typedef float val;
#define BITS(x) AS_BITS(x)
#define VALUE(x) AS_FLOAT(x)
#endif

// The value (sum, extreme, mean or largest exponent), and for VAR the squares and the count, for
// LSE the sum without the maxima and how many those are, and for ARG the position.
typedef struct { val x; float s, c; idx at; } State;

FN int not_a_number(float x) { return (AS_BITS(x) & 0x7FFFFFFFu) > 0x7F800000u; }

FN State none(void) {
    State s;
    s.x = (val)0;
    s.s = s.c = 0.0f;
    s.at = 0xFFFFFFFFu;
#if WHOLE
    if (OP == MAX || OP == ARGMAX) s.x = VALUE(0x80000000u);
    if (OP == MIN || OP == ARGMIN) s.x = VALUE(0x7FFFFFFFu);
#else
    if (OP == MAX || OP == ARGMAX || OP == LSE) s.x = VALUE(0xFF800000u);
    if (OP == MIN || OP == ARGMIN) s.x = VALUE(0x7F800000u);
    if (OP == NANMAX || OP == NANMIN) s.x = VALUE(0x7FC00000u);
#endif
    if (OP == PROD) s.x = (val)1;
    return s;
}

// The state of `s` and `t` together.
FN State join(State s, State t) {
    if (OP == SUM || OP == NORM1 || OP == NORM2 || OP == NORMP) {
#if WHOLE
        s.x = VALUE(BITS(s.x) + BITS(t.x));
#else
        s.x += t.x;
#endif
    } else if (OP == ANY || OP == ALL) {
        s.x = VALUE(BITS(s.x) | BITS(t.x));
    } else if (OP == PROD) {
#if WHOLE
        s.x = VALUE(BITS(s.x) * BITS(t.x));
#else
        s.x *= t.x;
#endif
    } else if (OP == MAX) {
        s.x = t.x > s.x || t.x != t.x ? t.x : s.x;
    } else if (OP == MIN) {
        s.x = t.x < s.x || t.x != t.x ? t.x : s.x;
    } else if (OP == NANMAX) {
        s.x = t.x > s.x || s.x != s.x ? t.x : s.x;
    } else if (OP == NANMIN) {
        s.x = t.x < s.x || s.x != s.x ? t.x : s.x;
    } else if (ARG) {
        // The first of equals; the first NaN beats any number. An empty state has no position.
        int nan = t.x != t.x, was = s.x != s.x;
        int better = OP == ARGMAX ? t.x > s.x : t.x < s.x;
        int same = nan ? was : t.x == s.x;
        if (t.at != 0xFFFFFFFFu && (s.at == 0xFFFFFFFFu || (nan && !was) || (better && !was) || (same && t.at < s.at))) s = t;
    }
#if OP == VAR
    float n = s.c + t.c, d = t.x - s.x, part = n > 0.0f ? t.c / n : 0.0f;
    // In this order an empty state adds 0 also where d * d overflows.
    s.s += t.s + d * (d * (s.c * part));
    s.x += d * part;
    s.c = n;
#elif OP == LSE
    // The maxima stay out of the sum, so that log1p keeps the digits of the small terms.
    float e = t.x == s.x ? 1.0f : F(exp)(-F(fabs)(t.x - s.x));
    if (t.x == s.x) { s.s += t.s; s.c += t.c; }
    else if (t.x < s.x) s.s += (t.s + t.c) * e;
    else { s.s = (s.s + s.c) * e + t.s; s.c = t.c; s.x = t.x; }
#endif
    return s;
}

// The state of `s` and one element more, at position `at` of its line. `power` is that of NORMP, and
// for VAR 1 / (s.c + 1), which the four lanes of an item share: divisions are slow.
FN State add(State s, val x, idx at, float power) {
#if T == F32 || T == F16 || T == BF16
    if (OP == NORM1) x = F(fabs)(x);
    if (OP == NORM2) { s.x = FMA(x, x, s.x); return s; }
    if (OP == NORMP) {
        x = F(fabs)(x);
        // Whole powers are a few products.
        x = power == 3.0f ? x * x * x : power == 4.0f ? x * x * (x * x) : F(pow)(x, power);
    }
#if OP == VAR
    s.c += 1.0f;
    float d = x - s.x;
    s.x += d * power;
    s.s = FMA(d, x - s.x, s.s);
    return s;
#elif OP == LSE
    float e = F(exp)(-F(fabs)(x - s.x));
    if (x == s.x) s.c += 1.0f;
    else if (x < s.x) s.s += e;
    else { s.s = (s.s + s.c) * e; s.c = 1.0f; s.x = x; }
    return s;
#endif
#endif
    if (OP == ANY) x = x != 0;
    if (OP == ALL) x = x == 0;
    State t = none();
    t.x = x;
    t.at = at;
    return join(s, t);
}

FN void save(LOCAL idx* r, State s) {
    r[0] = BITS(s.x);
#if OP == VAR || OP == LSE
    r[1] = AS_BITS(s.s);
    r[2] = AS_BITS(s.c);
#elif OP == ARGMAX || OP == ARGMIN
    r[1] = s.at;
#endif
}
FN State saved(LOCAL const idx* r) {
    State s = none();
    s.x = VALUE(r[0]);
#if OP == VAR || OP == LSE
    s.s = AS_FLOAT(r[1]);
    s.c = AS_FLOAT(r[2]);
#elif OP == ARGMAX || OP == ARGMIN
    s.at = r[1];
#endif
    return s;
}

// The instruction where there is one. OpenCL devices may flush subnormals, so there they go through
// integers.
FN float open_half(idx h) {
    if (T == BF16) return AS_FLOAT(h << 16);
#if defined(__HIP__)
    ushort u = (ushort)h;
    return (float)*(_Float16*)&u;
#elif defined(__CUDACC__)
    float f;
    ushort u = (ushort)h;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u));
    return f;
#endif
    idx e = h & 0x7C00;
    float low = (float)(h & 1023) * 5.9604644775390625e-8f;
    idx y = e == 0 ? AS_BITS(low) : ((h & 0x7FFF) << 13) + (e == 0x7C00 ? 0x70000000u : 0x38000000u);
    return AS_FLOAT(y | (h & 0x8000) << 16);
}

// Element i of the whole tensor.
FN val at(GLOBAL const idx* a, idx i) {
#if T == F16 || T == BF16
    return open_half(((GLOBAL const ushort*)a)[i]);
#elif T == BYTES
    return ((GLOBAL const byte_t*)a)[i];
#else
    return VALUE(a[i]);
#endif
}
FN State state_at(GLOBAL const idx* a, idx i) {
    State s = none();
    a += W * i;
    s.x = VALUE(a[0]);
#if OP == VAR || OP == LSE
    s.s = AS_FLOAT(a[1]);
    s.c = AS_FLOAT(a[2]);
#elif OP == ARGMAX || OP == ARGMIN
    s.at = a[1];
#endif
    return s;
}

// A chain of operations that ends in a reduction (native/fused.rs) defines SOURCES, its inputs, and
// AT, which computes an element from them.
#ifndef SOURCES
#define SOURCES GLOBAL const idx* a,
#define AT(i) at(a, i)
#define STORED
#endif

// Elements in 16 bytes, and element e of a word.
#if T == F16 || T == BF16
#define PER 8
#define PICK(w, e) open_half((w) >> 16 * (e) & 0xFFFF)
#elif T == BYTES
#define PER 16
#define PICK(w, e) (val)((w) >> 8 * (e) & 255)
#else
#define PER 4
#define PICK(w, e) VALUE(w)
#endif

FN idx round_f16(idx x) {
#if defined(__HIP__)
    _Float16 y = (_Float16)AS_FLOAT(x);
    if ((x & 0x7FFFFFFF) <= 0x7F800000) return *(ushort*)&y;
#elif defined(__CUDACC__)
    ushort y;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(AS_FLOAT(x)));
    if ((x & 0x7FFFFFFF) <= 0x7F800000) return y;
#endif
    idx sign = (x >> 16) & 0x8000, a = x & 0x7FFFFFFF;
    if (a > 0x7F800000) return sign | 0x7E00;
    if (a >= 0x477FF000) return sign | 0x7C00;
    if (a < 0x33000000) return sign;
    idx m = a - 0x38000000, shift = 13;
    if (a < 0x38800000) {
        m = (a & 0x7FFFFF) | 0x800000;
        shift = 126 - (a >> 23);
    }
    idx kept = m >> shift, rest = m & ((1u << shift) - 1), tie = 1u << (shift - 1);
    return sign | (kept + (rest > tie || (rest == tie && (kept & 1))));
}
FN idx round_bf16(idx x) {
    if ((x & 0x7FFFFFFF) > 0x7F800000) return ((x >> 16) & 0x8000) | 0x7FC0;
    return (x + 0x7FFF + ((x >> 16) & 1)) >> 16;
}

FN float log1p_of(float x) { return F(log1p)(x); }

// Writes line i of `lines` in the type `to`. `flags`: 2 writes the state, 4 the value of ARG and
// then, from the next word, the position; for VAR the mean from there.
FN void finish(GLOBAL idx* o, idx i, idx lines, State s, idx to, idx flags, float by) {
    if (flags & 2) {
        o += W * i;
        o[0] = BITS(s.x);
#if OP == VAR || OP == LSE
        o[1] = AS_BITS(s.s);
        o[2] = AS_BITS(s.c);
#elif OP == ARGMAX || OP == ARGMIN
        o[1] = s.at;
#endif
        return;
    }
    idx y = BITS(s.x);
    // Lines and words of a result in halves or bytes. The rest of the last word is 0.
    idx words = to == F16 || to == BF16 ? (lines + 1) / 2 : to == BYTES ? (lines + 3) / 4 : lines;
    if (ARG) {
        if (!(flags & 4)) { o[i] = s.at; return; }
        o[words + i] = s.at;
    }
    if (OP == ANY) y = s.x != 0;
    if (OP == ALL) y = s.x == 0;
#if !(T == I32 || T == BYTES || T == INT_STATES)
    if (OP == SUM || OP == NORM1) y = AS_BITS(s.x * by);
    if (OP == NORM2) y = AS_BITS(F(sqrt)(s.x));
    if (OP == NORMP) y = AS_BITS(F(pow)(s.x, 1.0f / by));
    if (OP == VAR) y = AS_BITS(s.s / by);
    if (OP == LSE) y = AS_BITS(s.x + log1p_of(s.s + (s.c - 1.0f)));
#endif
    if (to == F16 || to == BF16) {
        GLOBAL ushort* h = (GLOBAL ushort*)o;
        h[i] = (ushort)(to == F16 ? round_f16(y) : round_bf16(y));
        if (i + 1 == lines && (lines & 1)) h[lines] = 0;
    } else if (to == BYTES) {
        GLOBAL byte_t* b = (GLOBAL byte_t*)o;
        b[i] = (byte_t)y;
        if (i + 1 == lines) for (idx k = lines; k & 3; k++) b[k] = 0;
    } else {
        o[i] = y;
    }
#if OP == VAR
    if (flags & 4) {
        idx m = AS_BITS(s.x);
        if (to == F32) o[words + i] = m;
        else {
            GLOBAL ushort* h = (GLOBAL ushort*)(o + words);
            h[i] = (ushort)(to == F16 ? round_f16(m) : round_bf16(m));
            if (i + 1 == lines && (lines & 1)) h[lines] = 0;
        }
    }
#endif
}

#if ROWS
// Lines of elements side by side, or `inner` apart when there are few columns. Items of a team of
// side * side read neighbouring words and take LINES parts of lines one after another.
// v: parts in all, n, chunk, parts per line, side, by, flags, to, inner, lines. Flag 1: every part
// starts at 16 bytes and has whole ones.
#define LINES (W == 1 ? 4 : 2)
KERNEL NAME(GLOBAL idx* o, SOURCES Params p) {
    SHARED idx r[GROUP * LINES * W];
    idx all = p.v[0], n = p.v[1], chunk = p.v[2], parts = p.v[3], side = p.v[4], flags = p.v[6], inner = p.v[8];
    const float given = AS_FLOAT(p.v[5]);
    float by = given;
    idx team = side * side, t = LOCAL_ID % team;
    idx first = (GROUP_ID * (GROUP / team) + LOCAL_ID / team) * LINES;
    LOCAL idx* mine = r + LOCAL_ID * LINES * W;
    UNROLL for (idx q = 0; q < LINES; q++) {
        idx id = first + q, line = id / parts, from = id % parts * chunk;
        idx len = from + chunk < n ? chunk : n - from;
        State s = none();
        if (id < all && t < len) {
#if T == STATES || T == INT_STATES
            for (idx j = t; j < len; j += team) s = join(s, state_at(a, (line / inner * n + from + j) * inner + line % inner));
#else
            if (flags & 1) {
#ifdef STORED
                GLOBAL const uint4* w = (GLOBAL const uint4*)a + (line * n + from) / PER;
#endif
                State l[4];
                UNROLL for (int e = 0; e < 4; e++) l[e] = none();
                for (idx j = t; j < len / PER; j += team) {
#ifndef STORED
                    // The same elements in the same order, computed.
#if OP == VAR
                    by = 1.0f / (l[0].c + 1.0f);
#endif
                    UNROLL for (int e = 0; e < 4; e++) {
                        idx k = from + j * 4 + e;
                        l[e] = add(l[e], AT(line * n + k), k, by);
                    }
#else
                    uint4 u = w[j];
                    idx base = from + j * PER;
#if OP == ANY
                    l[0].x |= VALUE(u.x | u.y | u.z | u.w);
#elif OP == ALL
                    // The high bit of a byte that is 0, or of one after it.
                    idx z = ((u.x - 0x01010101u) & ~u.x) | ((u.y - 0x01010101u) & ~u.y);
                    z |= ((u.z - 0x01010101u) & ~u.z) | ((u.w - 0x01010101u) & ~u.w);
                    l[0].x |= VALUE(z & 0x80808080u);
#else
                    UNROLL for (int e = 0; e < PER / 4; e++) {
#if OP == VAR
                        by = 1.0f / (l[0].c + 1.0f);
#endif
                        l[0] = add(l[0], PICK(u.x, e), base + e, by);
                        l[1] = add(l[1], PICK(u.y, e), base + PER / 4 + e, by);
                        l[2] = add(l[2], PICK(u.z, e), base + 2 * (PER / 4) + e, by);
                        l[3] = add(l[3], PICK(u.w, e), base + 3 * (PER / 4) + e, by);
                    }
#endif
#endif
                }
                s = join(join(l[0], l[1]), join(l[2], l[3]));
            } else {
                idx base = (line / inner * n + from) * inner + line % inner;
                for (idx j = t; j < len; j += team) s = add(s, AT(base + j * inner), from + j, OP == VAR ? 1.0f / (s.c + 1.0f) : by);
            }
#endif
        }
        save(mine + q * W, s);
    }
    SYNC;
    // Runs of `side` items, and then one item joins the runs.
    LOCAL idx* ours = r + (LOCAL_ID - t) * LINES * W;
    if (t < side) UNROLL for (idx q = 0; q < LINES; q++) {
        LOCAL idx* to = ours + (t * side * LINES + q) * W;
        State s = saved(to);
        for (idx e = 1; e < side; e++) s = join(s, saved(to + e * LINES * W));
        save(to, s);
    }
    SYNC;
    if (t < LINES && first + t < all) {
        LOCAL idx* from = ours + t * W;
        State s = saved(from);
        for (idx e = 1; e < side; e++) s = join(s, saved(from + e * side * LINES * W));
        finish(o, first + t, p.v[9], s, p.v[7], flags, given);
    }
}
#else
// One item per part of a column, so neighbouring items read neighbouring elements.
// v: parts in all, n, chunk, parts per line, 0, by, flags, to, inner, lines.
KERNEL NAME(GLOBAL idx* o, SOURCES Params p) {
    ITEM;
    idx n = p.v[1], parts = p.v[3], inner = p.v[8];
    float by = AS_FLOAT(p.v[5]);
    idx row = i / inner / parts, from = i / inner % parts * p.v[2];
    idx to = from + p.v[2] < n ? from + p.v[2] : n, base = row * n * inner + i % inner;
    State s = none();
    idx j = from;
#if T != STATES && T != INT_STATES
    // Eight loads under way at a time: one by one the item waits for each. The same elements in the same order.
    for (; j + 8 <= to; j += 8) {
        val x[8];
        UNROLL for (int e = 0; e < 8; e++) x[e] = AT(base + (j + e) * inner);
        UNROLL for (int e = 0; e < 8; e++) s = add(s, x[e], j + e, OP == VAR ? 1.0f / (s.c + 1.0f) : by);
    }
#endif
    for (; j < to; j++) {
#if T == STATES || T == INT_STATES
        s = join(s, state_at(a, base + j * inner));
#else
        s = add(s, AT(base + j * inner), j, OP == VAR ? 1.0f / (s.c + 1.0f) : by);
#endif
    }
    finish(o, i, p.v[9], s, p.v[7], p.v[6], by);
}
#endif
