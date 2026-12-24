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

// One item per column (outer, inner) of [outer, n, inner] starts from the own values of a and
// combines the [outer, m, inner] values of c at the positions b in order: PARAM(3) 0 sums,
// 1 keeps the largest, 2 the smallest. In order, so the result does not depend on scheduling.
KERNEL move_scatter(GLOBAL float *o, GLOBAL const float *a, GLOBAL const int *b, GLOBAL const float *c, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), op = PARAM(3);
    if (i >= PARAM(4)) return;
    idx base = i / inner * n * inner + i % inner, from = i / inner * m * inner + i % inner;
    for (idx j = 0; j < n; ++j) o[base + j * inner] = a[base + j * inner];
    for (idx k = 0; k < m; ++k) {
        idx at = base + move_wrap(b[from + k * inner], n) * inner;
        o[at] = move_combine(op, o[at], c[from + k * inner]);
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

// Item i < blocks writes (e / PARAM(2)) % PARAM(3) for every nonzero byte e of its block, in order,
// from its offset: that of its group in b plus the counts c of the blocks before it in the group.
// PARAM(0): bytes, PARAM(1): blocks.
KERNEL move_compact(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, GLOBAL const idx *c, Params p) {
    ITEM;
    if (i >= PARAM(1)) return;
    idx at = b[i / 64];
    for (idx k = i / 64 * 64; k < i; ++k) at += c[k];
    for (idx k = 0; k < 8; ++k) {
        idx w = move_word(a, 8 * i + k, PARAM(0));
        for (idx j = 0; j < 4; ++j) {
            // The bound keeps a wrong offset inside the buffer.
            if (((w >> (8 * j)) & 0xffu) && at < p.v[0]) o[at++] = ((32 * i + 4 * k + j) / PARAM(2)) % PARAM(3);
        }
    }
}
