// Packed boolean masks hold four bytes per word. Copy the chosen bits, including -0.
KERNEL move_choose(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, GLOBAL const idx *c, Params p) {
    ITEM;
    idx yes = (c[i >> 2] >> (8 * (i & 3))) & 255;
    o[i] = yes ? a[PARAM(0) ? 0 : i] : b[i];
}

KERNEL move_lt(GLOBAL idx *o, GLOBAL const float *a, GLOBAL const float *b, Params p) {
    ITEM;
    idx bits = 0;
    for (idx j = 0; j < 4; ++j) {
        idx at = 4 * i + j;
        if (at < PARAM(0) && a[at] < b[at]) bits |= 1u << (8 * j);
    }
    o[i] = bits;
}

KERNEL move_triangle(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    int d = (int)(i % PARAM(1)) - (int)((i / PARAM(1)) % PARAM(0));
    int k = (int)PARAM(2);
    o[i] = (PARAM(3) ? d <= k : d >= k) ? a[i] : 0;
}

FN idx move_wrap(int j, idx n) {
    if (j < 0) j += (int)n;
    return j < 0 ? 0 : (j >= (int)n ? n - 1 : (idx)j);
}

// Element i of [outer, n, inner] moved PARAM(2) places along the middle axis, wrapping around.
KERNEL move_roll(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    idx n = PARAM(0), inner = PARAM(1), j = i / inner % n;
    o[i] = a[i + ((j + n - PARAM(2)) % n - j) * inner];
}

// Element b[i] along the middle axis of [outer, n, inner], for indices [outer, m, inner].
KERNEL move_take(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const int *b, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2);
    o[i] = a[(i / (m * inner) * n + move_wrap(b[i], n)) * inner + i % inner];
}

FN int move_nan(float x) { return (AS_BITS(x) & 0x7fffffffu) > 0x7f800000u; }
FN float move_combine(idx op, float w, float v) {
    if (op == 0) return w + v;
    if (op == 1) return v > w || move_nan(v) ? v : w;
    return v < w || move_nan(v) ? v : w;
}

// Four rows of a column of PARAM(2) words at once: reads that do not wait for each other.
#define COPY4(j) { \
        idx to = base + (j) * inner; \
        idx x0 = a[to], x1 = a[to + inner], x2 = a[to + 2 * inner], x3 = a[to + 3 * inner]; \
        o[to] = x0; o[to + inner] = x1; o[to + 2 * inner] = x2; o[to + 3 * inner] = x3; \
    }
#define TARGET(k) (base + move_wrap(b[from + (k) * inner], n) * inner)

// One item per column (outer, inner) of [outer, n, inner] starts from the own values of a and
// combines the [outer, m, inner] values of c at the positions b in order: PARAM(3) 0 sums,
// 1 keeps the largest, 2 the smallest. In order, so the result does not depend on scheduling.
KERNEL move_scatter(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const int *b, GLOBAL const float *c, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), op = PARAM(3), j = 0, k = 0;
    if (i >= PARAM(4)) return;
    idx base = i / inner * n * inner + i % inner, from = i / inner * m * inner + i % inner;
    for (; j + 4 <= n; j += 4) COPY4(j)
    for (; j < n; ++j) o[base + j * inner] = a[base + j * inner];
    // Of four values, those that land on the same element go on from the result of the one before.
    for (; k + 4 <= m; k += 4) {
        idx t0 = TARGET(k), t1 = TARGET(k + 1), t2 = TARGET(k + 2), t3 = TARGET(k + 3);
        float v0 = c[from + k * inner], v1 = c[from + (k + 1) * inner];
        float v2 = c[from + (k + 2) * inner], v3 = c[from + (k + 3) * inner];
        float w0 = AS_FLOAT(o[t0]), w1 = AS_FLOAT(o[t1]), w2 = AS_FLOAT(o[t2]), w3 = AS_FLOAT(o[t3]);
        w0 = move_combine(op, w0, v0);
        w1 = move_combine(op, t1 == t0 ? w0 : w1, v1);
        w2 = move_combine(op, t2 == t1 ? w1 : t2 == t0 ? w0 : w2, v2);
        w3 = move_combine(op, t3 == t2 ? w2 : t3 == t1 ? w1 : t3 == t0 ? w0 : w3, v3);
        o[t0] = AS_BITS(w0);
        o[t1] = AS_BITS(w1);
        o[t2] = AS_BITS(w2);
        o[t3] = AS_BITS(w3);
    }
    for (; k < m; ++k) {
        idx t = TARGET(k);
        o[t] = AS_BITS(move_combine(op, AS_FLOAT(o[t]), c[from + k * inner]));
    }
}

// Mask compaction: blocks of 8 words (32 bytes of a Bool mask), groups of 64 blocks.
FN idx move_bytes(idx w) {
    return (idx)((w & 0xffu) != 0) + (idx)((w & 0xff00u) != 0) + (idx)((w & 0xff0000u) != 0) + (idx)((w >> 24) != 0);
}
// Bytes of word `k` at or past `len` count as 0.
FN idx move_word(GLOBAL const idx *a, idx k, idx len) {
    if (4 * k >= len) return 0;
    idx w = a[k], left = len - 4 * k;
    return left >= 4 ? w : w & ((1u << (8 * left)) - 1);
}

// Nonzero bytes of block i. PARAM(0): bytes.
KERNEL move_count(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    idx n = 0;
    for (idx k = 0; k < 8; ++k) n += move_bytes(move_word(a, 8 * i + k, PARAM(0)));
    o[i] = n;
}

// Sum of the counts of the 64 blocks of group i. PARAM(0): blocks.
KERNEL move_group(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    idx n = 0;
    for (idx k = 64 * i; k < 64 * i + 64 && k < PARAM(0); ++k) n += a[k];
    o[i] = n;
}

// For block i < PARAM(1) of the PARAM(0) bytes of a, two words: where its first nonzero byte goes, which
// is the offset of its group in b plus the counts c of the blocks before it in the group, and a bit
// for each byte that is not 0. Every element then knows its place by itself.
KERNEL move_place(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, GLOBAL const idx *c, Params p) {
    ITEM;
    if (i >= PARAM(1)) return;
    idx at = b[i / 64], bits = 0;
    for (idx k = i / 64 * 64; k < i; ++k) at += c[k];
    for (idx k = 0; k < 8; ++k) {
        idx w = move_word(a, 8 * i + k, PARAM(0));
        for (idx j = 0; j < 4; ++j) bits |= (idx)(((w >> (8 * j)) & 0xffu) != 0) << (4 * k + j);
    }
    o[2 * i] = at;
    o[2 * i + 1] = bits;
}

FN idx move_ones(idx x) {
    x -= (x >> 1) & 0x55555555u;
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return ((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u >> 24;
}
// Item i takes the elements 8 i.. of those that a places: how many go before them, and their bits.
#define PLACED idx block = a[i / 4 * 2 + 1], shift = 8 * (i % 4); \
    idx at = a[i / 4 * 2] + move_ones(block & ((1u << shift) - 1)), bits = (block >> shift) & 255;
// The bound keeps a wrong place inside the buffer.
#define PUT(k, x) if (((bits >> (k)) & 1) && at < PARAM(1)) o[at++] = x;

// (e / PARAM(2)) % PARAM(3) for every element e < PARAM(0) that a places, PARAM(1) in all.
KERNEL move_compact(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    if (8 * i >= PARAM(0)) return;
    PLACED
    for (idx k = 0; k < 8; ++k) PUT(k, ((8 * i + k) / PARAM(2)) % PARAM(3))
}

// ---- made without inputs ----

// PARAM(0) + i * PARAM(1), wrapping around: constants and ranges.
KERNEL move_line(GLOBAL idx *o, Params p) {
    ITEM;
    o[i] = PARAM(0) + i * PARAM(1);
}

// A matrix of PARAM(0) columns that holds where column - row is in PARAM(1)..=PARAM(2): 1.0 in every
// word if PARAM(3), else one byte for each of the PARAM(4) elements.
KERNEL move_band(GLOBAL idx *o, Params p) {
    ITEM;
    int lo = (int)PARAM(1), hi = (int)PARAM(2);
    idx cols = PARAM(0), at = PARAM(3) ? i : 4 * i;
    int d = (int)(at % cols) - (int)(at / cols);
    if (PARAM(3)) {
        o[i] = d >= lo && d <= hi ? 0x3f800000u : 0u;
        return;
    }
    idx bits = 0, col = at % cols;
    for (idx j = 0; j < 4; ++j) {
        if (at + j < PARAM(4) && d >= lo && d <= hi) bits |= 1u << (8 * j);
        ++col;
        ++d;
        if (col == cols) {
            col = 0;
            d -= (int)cols + 1;
        }
    }
    o[i] = bits;
}

// ---- windows ----

// Four axes of sizes PARAM(1..5) read from PARAM(0) on with the strides PARAM(5..9), which may be
// negative: positions wrap around 32 bits.
#define WALK(d) at += rest % PARAM(1 + d) * PARAM(5 + d); rest /= PARAM(1 + d);
KERNEL move_walk(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    idx at = PARAM(0), rest = i;
    WALK(3)
    WALK(2)
    WALK(1)
    o[i] = a[at + rest * PARAM(5)];
}

FN idx move_edge(idx j, idx before, idx n, idx mode) {
    int k = (int)j - (int)before, m = (int)n;
    if (k >= 0 && k < m) return (idx)k;
    if (mode == 0) return (idx)(k < 0 ? -k : 2 * (m - 1) - k);
    if (mode == 1) return k < 0 ? 0 : n - 1;
    k %= m;
    return (idx)(k < 0 ? k + m : k);
}
// Four axes grown from the sizes PARAM(5..9) to PARAM(1..5), with PARAM(9..13) before the first
// element, filled as PARAM(0) says: 0 mirrors, 1 repeats the edge and 2 goes around.
#define PAD(d) at += step * move_edge(rest % PARAM(1 + d), PARAM(9 + d), PARAM(5 + d), PARAM(0)); \
    step *= PARAM(5 + d); rest /= PARAM(1 + d);
KERNEL move_pad(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    idx at = 0, rest = i, step = 1;
    PAD(3)
    PAD(2)
    PAD(1)
    PAD(0)
    o[i] = a[at];
}

// a, of four axes of sizes PARAM(0..4), but in the window that starts at PARAM(4..8), takes one of
// every PARAM(8..12) and PARAM(12..16) in all: that is b from PARAM(20) on, read with the strides
// PARAM(16..20), which may be negative.
#define PASTE(d) { \
        idx j = rest % PARAM(d) - PARAM(4 + d), s = PARAM(8 + d); \
        rest /= PARAM(d); \
        idx k = s == 1 ? j : j / s; \
        if (k >= PARAM(12 + d) || k * s != j) inside = 0; \
        at += k * PARAM(16 + d); \
    }
KERNEL move_paste(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, Params p) {
    ITEM;
    idx rest = i, at = PARAM(20);
    int inside = 1;
    PASTE(3)
    PASTE(2)
    PASTE(1)
    PASTE(0)
    o[i] = inside ? b[at] : a[i];
}

// ---- elements of 8 and 16 bits ----

// Where line `line` of the first three axes of a view starts. PARAM: bits of an element, elements of the
// result, the first one, 4 sizes and 4 strides, which may be negative.
#define SMALL_LINE(at, line) { \
        idx rest_ = line; \
        at = PARAM(2) + rest_ % PARAM(5) * PARAM(9); \
        rest_ /= PARAM(5); \
        at += rest_ % PARAM(4) * PARAM(8) + rest_ / PARAM(4) * PARAM(7); \
    }
KERNEL move_small(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    idx bits = PARAM(0), per = 32 / bits, shift = bits == 16 ? 1 : 2, mask = (1u << bits) - 1;
    idx e = per * i, n = PARAM(6), line = e / n, c = e - line * n, at, word = 0;
    SMALL_LINE(at, line)
    at += c * PARAM(10);
    for (idx k = 0; k < per && e + k < PARAM(1); ++k) {
        word |= ((a[at >> shift] >> ((at & (per - 1)) * bits)) & mask) << (k * bits);
        at += PARAM(10);
        if (++c == n) {
            c = 0;
            ++line;
            SMALL_LINE(at, line)
        }
    }
    o[i] = word;
}

// The same for a transposition: axis PARAM(11) of the result is contiguous in a. An item turns a square of
// 2x2 or 4x4 elements, so that every word is read and written once, and a group a tile of 16 by GROUP / 16
// squares. The strides of the other axes and all that begins a line are whole words.
// ---- places of a turn, which halves.rs takes too ----
// T: the parameters. Declares where the square is read, s apart, and written, next apart, in words.
#define TURN(T) \
    idx bits = T(0), per = 32 / bits, shift = bits == 16 ? 1 : 2, row = T(11), high = GROUP / 16; \
    idx n = T(6), s = T(10) >> shift, m = row == 2 ? T(5) : row == 1 ? T(4) : T(3); \
    idx across = (n + 16 * per - 1) / (16 * per), down = (m + high * per - 1) / (high * per); \
    idx g = GROUP_ID, rest = g / across, plane = rest / down; \
    idx c = (g % across * 16 + LOCAL_ID % 16) * per, r = (rest % down * high + LOCAL_ID / 16) * per; \
    if (c >= n || r >= m) return; \
    idx from = T(2) + c * T(10) + r, to = c, step = n, next = 0; \
    TURN_AXIS(2, T(5), T(9)) \
    TURN_AXIS(1, T(4), T(8)) \
    TURN_AXIS(0, T(3), T(7)) \
    if (plane) return; \
    from >>= shift; \
    to >>= shift;
#define TURN_AXIS(d, size, stride) \
    if (d == row) { \
        to += r * step; \
        next = step >> shift; \
    } else { \
        idx k = plane % (size); \
        plane /= (size); \
        from += k * (stride); \
        to += k * step; \
    } \
    step *= (size);
// ---- end of the places ----
KERNEL move_turn(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    TURN(PARAM)
    if (bits == 16) {
        idx x = a[from], y = a[from + s];
        o[to] = (x & 0xffffu) | y << 16;
        o[to + next] = x >> 16 | (y & 0xffff0000u);
        return;
    }
    idx x = a[from], y = a[from + s], z = a[from + 2 * s], w = a[from + 3 * s];
    // Pairs of bytes first, then pairs of those.
    idx xy = (x & 0x00ff00ffu) | (y & 0x00ff00ffu) << 8, yx = (x >> 8 & 0x00ff00ffu) | (y & 0xff00ff00u);
    idx zw = (z & 0x00ff00ffu) | (w & 0x00ff00ffu) << 8, wz = (z >> 8 & 0x00ff00ffu) | (w & 0xff00ff00u);
    o[to] = (xy & 0xffffu) | zw << 16;
    o[to + next] = (yx & 0xffffu) | wz << 16;
    o[to + 2 * next] = xy >> 16 | (zw & 0xffff0000u);
    o[to + 3 * next] = yx >> 16 | (wz & 0xffff0000u);
}

// move_join for elements of PARAM(0) bits: PARAM(1) in all, rows of PARAM(2) of a and of PARAM(3) of b.
KERNEL move_join_small(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, Params p) {
    ITEM;
    idx bits = PARAM(0), per = 32 / bits, shift = bits == 16 ? 1 : 2, mask = (1u << bits) - 1;
    idx n = PARAM(2), m = PARAM(3), word = 0;
    for (idx k = 0; k < per && per * i + k < PARAM(1); ++k) {
        idx e = per * i + k, row = e / (n + m), c = e - row * (n + m);
        idx at = c < n ? row * n + c : row * m + c - n;
        idx w = c < n ? a[at >> shift] : b[at >> shift];
        word |= ((w >> ((at & (per - 1)) * bits)) & mask) << (k * bits);
    }
    o[i] = word;
}

// ---- entries of an axis ----

// Rows of PARAM(0) words of a, each followed by one of PARAM(1) of b, from words PARAM(2) and PARAM(3) on.
KERNEL move_join(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), row = i / (n + m), at = i - row * (n + m);
    o[i] = at < n ? a[PARAM(2) + row * n + at] : b[PARAM(3) + row * m + at - n];
}

// Entry b[j] of the middle axis of [outer, PARAM(0), PARAM(2)] as entry j of PARAM(1). A negative one counts from
// the end, or is entry 0 with PARAM(3).
KERNEL move_select(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const int *b, Params p) {
    ITEM;
    // Two words at a time where they fit: up to a tenth faster, though half of the items do nothing.
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), two = inner % 2 == 0, first = i << two;
    if (first >= p.v[0]) return;
    idx q = first / inner;
    int j = b[q % m];
    idx at = (q / m * n + move_wrap(PARAM(3) && j < 0 ? 0 : j, n)) * inner + first % inner;
    if (two) ((GLOBAL uint2 *)o)[i] = ((GLOBAL const uint2 *)a)[at >> 1];
    else o[i] = a[at];
}

// a of [outer, PARAM(0), PARAM(2)], but for the entries j of its middle axis with c[j] > 0: those are
// entry c[j] - 1 of b, which has PARAM(1).
KERNEL move_merge(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, GLOBAL const idx *c, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), q = i / inner, k = c[q % n];
    o[i] = k == 0 || k > m ? a[i] : b[(q / n * m + k - 1) * inner + i % inner];
}

// a of [outer, PARAM(0), PARAM(2)], and added to entry j of its middle axis, in order, the entries of b,
// which has PARAM(1), numbered in c: c[j]..c[j + 1] is where their numbers are, after the starts.
KERNEL move_add(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const idx *c, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), q = i / inner, j = q % n;
    float sum = 0.0f;
    idx end = c[j + 1] < m ? c[j + 1] : m;
    if (c[j] >= end) {
        o[i] = a[i];
        return;
    }
    for (idx s = c[j]; s < end; ++s) sum += b[(q / n * m + c[n + 1 + s] % m) * inner + i % inner];
    o[i] = a[i] + sum;
}

// c, of [outer, PARAM(1), PARAM(2)], written in order at the positions b of the middle axis of a, of
// [outer, PARAM(0), PARAM(2)]. One item for each of the PARAM(3) columns.
KERNEL move_put(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const int *b, GLOBAL const idx *c, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), j = 0, k = 0;
    if (i >= PARAM(3)) return;
    idx base = i / inner * n * inner + i % inner, from = i / inner * m * inner + i % inner;
    for (; j + 4 <= n; j += 4) COPY4(j)
    for (; j < n; ++j) o[base + j * inner] = a[base + j * inner];
    for (; k + 4 <= m; k += 4) {
        idx t0 = TARGET(k), t1 = TARGET(k + 1), t2 = TARGET(k + 2), t3 = TARGET(k + 3);
        idx v0 = c[from + k * inner], v1 = c[from + (k + 1) * inner];
        idx v2 = c[from + (k + 2) * inner], v3 = c[from + (k + 3) * inner];
        o[t0] = v0;
        o[t1] = v1;
        o[t2] = v2;
        o[t3] = v3;
    }
    for (; k < m; ++k) o[TARGET(k)] = c[from + k * inner];
}

// 1.0 at class a[r] of the PARAM(0) of row r.
KERNEL move_hot(GLOBAL float *o, GLOBAL const idx *a, Params p) {
    ITEM;
    o[i] = a[i / PARAM(0)] == i % PARAM(0) ? 1.0f : 0.0f;
}

// ---- masks ----

// As move_compact, the elements of b instead of their positions.
#define FROM(k) (e + (k) < PARAM(0) ? b[e + (k)] : 0)
KERNEL move_pick(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, Params p) {
    ITEM;
    idx e = 8 * i;
    if (e >= PARAM(0)) return;
    PLACED
    idx x0 = FROM(0), x1 = FROM(1), x2 = FROM(2), x3 = FROM(3), x4 = FROM(4), x5 = FROM(5), x6 = FROM(6), x7 = FROM(7);
    PUT(0, x0)
    PUT(1, x1)
    PUT(2, x2)
    PUT(3, x3)
    PUT(4, x4)
    PUT(5, x5)
    PUT(6, x6)
    PUT(7, x7)
}

// The other way round: b, but for the elements that a places, which are those of c in order.
// PARAM(0): elements of c.
KERNEL move_spread(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, GLOBAL const idx *c, Params p) {
    ITEM;
    idx bits = a[i / 32 * 2 + 1], one = 1u << (i % 32);
    idx at = a[i / 32 * 2] + move_ones(bits & (one - 1));
    o[i] = (bits & one) && at < PARAM(0) ? c[at] : b[i];
}

// ---- sliding windows of images ----

// PARAM: 0..2 size of the image, 2..4 of the window, 4..6 windows, 6..8 stride, 8..10 dilation, 10..12
// zeros before the image. The columns are [images, window, windows].
KERNEL move_unfold(GLOBAL idx *o, GLOBAL const idx *a, Params p) {
    ITEM;
    idx rest = i, x = rest % PARAM(5) * PARAM(7);
    rest /= PARAM(5);
    idx y = rest % PARAM(4) * PARAM(6);
    rest /= PARAM(4);
    x += rest % PARAM(3) * PARAM(9) - PARAM(11);
    rest /= PARAM(3);
    y += rest % PARAM(2) * PARAM(8) - PARAM(10);
    rest /= PARAM(2);
    // Before the image is past its end too: positions wrap around.
    o[i] = y < PARAM(0) && x < PARAM(1) ? a[(rest * PARAM(0) + y) * PARAM(1) + x] : 0;
}

// Its adjoint: every element of the image, the sum of its copies.
KERNEL move_fold(GLOBAL float *o, GLOBAL const float *a, Params p) {
    ITEM;
    idx x = i % PARAM(1) + PARAM(11), rest = i / PARAM(1);
    idx y = rest % PARAM(0) + PARAM(10), image = rest / PARAM(0);
    float sum = 0.0f;
    for (idx u = 0; u < PARAM(2); ++u) {
        idx dy = y - u * PARAM(8), r = PARAM(6) == 1 ? dy : dy / PARAM(6);
        if (r >= PARAM(4) || r * PARAM(6) != dy) continue;
        for (idx v = 0; v < PARAM(3); ++v) {
            idx dx = x - v * PARAM(9), s = PARAM(7) == 1 ? dx : dx / PARAM(7);
            if (s >= PARAM(5) || s * PARAM(7) != dx) continue;
            sum += a[(((image * PARAM(2) + u) * PARAM(3) + v) * PARAM(4) + r) * PARAM(5) + s];
        }
    }
    o[i] = sum;
}

// ---- scatter with shared memory ----

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#endif

// What move_scatter does, or move_put for PARAM(3) == 3, but a group holds PARAM(5) neighbouring
// columns in shared memory. Every item reads ahead, PARAM(5) of them apply what was read in order, and
// each element of the result is written once: the writes to random rows never reach the memory of the
// device. PARAM(4): columns.
#define LAND(e, x) { tile[e] = op == 3 ? x : AS_BITS(move_combine(op, AS_FLOAT(tile[e]), AS_FLOAT(x))); }
KERNEL move_tile(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const int *b, GLOBAL const idx *c, Params p) {
    SHARED idx tile[4096];
    SHARED idx to[GROUP];
    SHARED idx from[GROUP];
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), op = PARAM(3), columns = PARAM(4), width = PARAM(5);
    idx lane = LOCAL_ID, w = lane % width, r = lane / width, rows = GROUP / width, col = GROUP_ID * width + w;
    if (GROUP_ID * width >= columns) return;
    // Neighbouring tiles sample the same immutable indices. For long runs one group
    // can stream the strip in order, keeping the current destination in a register.
    // This is only a hint: flush every change, including returns to an earlier row.
    if (inner % GROUP == 0 && m >= 8 && (op == 0 || op == 3)) {
        idx strip = GROUP_ID * width / GROUP * GROUP;
        idx sample = strip / inner * m * inner + strip % inner;
        if (b[sample] == b[sample + inner] && b[sample + GROUP - 1] == b[sample + (m - 1) * inner + GROUP - 1]) {
            if (GROUP_ID * width != strip) return;
            idx base = strip / inner * n * inner + strip % inner + lane, from = sample + lane;
            idx j = 0;
            for (; j + 4 <= n; j += 4) COPY4(j)
            for (; j < n; ++j) o[base + j * inner] = a[base + j * inner];
            idx last = TARGET(0), acc = o[last];
            for (idx k = 0; k < m; ++k) {
                idx target = TARGET(k), x = c[from + k * inner];
                if (last != target) {
                    o[last] = acc;
                    acc = o[target];
                    last = target;
                }
                acc = op == 3 ? x : AS_BITS(AS_FLOAT(acc) + AS_FLOAT(x));
            }
            o[last] = acc;
            return;
        }
    }
    int live = col < columns;
    idx base = col / inner * n * inner + col % inner, first = col / inner * m * inner + col % inner;
    if (live) for (idx j = r; j < n; j += rows) tile[j * width + w] = a[base + j * inner];
    idx at = 0, v = 0;
    if (live && r < m) {
        at = move_wrap(b[first + r * inner], n);
        v = c[first + r * inner];
    }
    for (idx k = 0; k < m; k += rows) {
        WAIT;
        to[lane] = at * width + w;
        from[lane] = v;
        WAIT;
        // The next ones are on their way while these are applied.
        idx next = k + rows + r;
        if (live && next < m) {
            at = move_wrap(b[first + next * inner], n);
            v = c[first + next * inner];
        }
        if (live && r == 0) {
            idx count = m - k < rows ? m - k : rows;
            for (idx s = 0; s < count; s += 4) {
                // `count` ends inside the four at most once, and what is past it is not applied.
                idx q = s * width + w;
                idx e0 = to[q], e1 = to[q + width], e2 = to[q + 2 * width], e3 = to[q + 3 * width];
                idx x0 = from[q], x1 = from[q + width], x2 = from[q + 2 * width], x3 = from[q + 3 * width];
                LAND(e0, x0)
                if (s + 1 < count) LAND(e1, x1)
                if (s + 2 < count) LAND(e2, x2)
                if (s + 3 < count) LAND(e3, x3)
            }
        }
    }
    WAIT;
    if (live) for (idx j = r; j < n; j += rows) o[base + j * inner] = tile[j * width + w];
}
