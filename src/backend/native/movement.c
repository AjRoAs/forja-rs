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

// ---- entries of an axis ----

// Entry b[j] of the middle axis of [outer, PARAM(0), PARAM(2)] as entry j of PARAM(1).
KERNEL move_select(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const int *b, Params p) {
    ITEM;
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), q = i / inner;
    o[i] = a[(q / m * n + move_wrap(b[q % m], n)) * inner + i % inner];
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
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2);
    if (i >= PARAM(3)) return;
    idx base = i / inner * n * inner + i % inner, first = i / inner * m * inner + i % inner;
    for (idx j = 0; j < n; ++j) o[base + j * inner] = a[base + j * inner];
    for (idx k = 0; k < m; ++k) o[base + move_wrap(b[first + k * inner], n) * inner] = c[first + k * inner];
}

// 1.0 at class a[r] of the PARAM(0) of row r.
KERNEL move_hot(GLOBAL float *o, GLOBAL const idx *a, Params p) {
    ITEM;
    o[i] = a[i / PARAM(0)] == i % PARAM(0) ? 1.0f : 0.0f;
}

// ---- masks ----

// As move_compact, the elements of d instead of their positions.
KERNEL move_pick(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, GLOBAL const idx *c, GLOBAL const idx *d, Params p) {
    ITEM;
    if (i >= PARAM(1)) return;
    idx at = b[i / 64];
    for (idx k = i / 64 * 64; k < i; ++k) at += c[k];
    for (idx k = 0; k < 8; ++k) {
        idx w = move_word(a, 8 * i + k, PARAM(0));
        for (idx j = 0; j < 4; ++j) {
            if (((w >> (8 * j)) & 0xffu) && at < p.v[0]) o[at++] = d[32 * i + 4 * k + j];
        }
    }
}

// The other way round: d, but for the elements that the mask a chooses, which are those of e in order.
// PARAM(2): elements of e.
KERNEL move_spread(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, GLOBAL const idx *c, GLOBAL const idx *d, GLOBAL const idx *e, Params p) {
    ITEM;
    if (i >= PARAM(1)) return;
    idx at = b[i / 64];
    for (idx k = i / 64 * 64; k < i; ++k) at += c[k];
    for (idx k = 0; k < 8; ++k) {
        idx w = move_word(a, 8 * i + k, PARAM(0));
        for (idx j = 0; j < 4; ++j) {
            idx to = 32 * i + 4 * k + j;
            if (to >= PARAM(0)) return;
            if (((w >> (8 * j)) & 0xffu) && at < PARAM(2)) o[to] = e[at++];
            else o[to] = d[to];
        }
    }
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
KERNEL move_tile(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const int *b, GLOBAL const idx *c, Params p) {
    SHARED idx tile[8192];
    SHARED idx to[GROUP];
    SHARED idx from[GROUP];
    idx n = PARAM(0), m = PARAM(1), inner = PARAM(2), op = PARAM(3), columns = PARAM(4), width = PARAM(5);
    idx lane = LOCAL_ID, w = lane % width, r = lane / width, rows = GROUP / width, col = GROUP_ID * width + w;
    if (GROUP_ID * width >= columns) return;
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
            for (idx s = 0; s < count; ++s) {
                idx e = to[s * width + w], x = from[s * width + w];
                tile[e] = op == 3 ? x : AS_BITS(move_combine(op, AS_FLOAT(tile[e]), AS_FLOAT(x)));
            }
        }
    }
    WAIT;
    if (live) for (idx j = r; j < n; j += rows) o[base + j * inner] = tile[j * width + w];
}
