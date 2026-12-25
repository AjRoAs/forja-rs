// Running totals and sorting, compiled apart from kernels.c after its prelude.

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define LOCAL __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define INLINE inline __attribute__((always_inline))
#define COUNT_ONE(at) atomic_inc(at)
#define UNROLL __attribute__((opencl_unroll_hint(16)))
#else
#define SHARED __shared__
#define LOCAL
#define SYNC __syncthreads()
#define INLINE static __device__ __forceinline__
#define COUNT_ONE(at) atomicAdd(at, 1u)
#define UNROLL _Pragma("unroll")
typedef unsigned int uint;
#endif

// ---- Running totals ----
//
// Lines of n are cut into parts of PART elements, a group each; short lines share a group, a team
// of items each. Positions count in the direction of the scan.

#define PART (16 * GROUP)
#define RUN 16
#define EXCLUSIVE 1
#define REVERSE 2
#define STARTS 4

// Which elements an item has: `line`, and `at` as the first of RUN positions of it, or n if none.
// v: lines, n, parts, team, flags.
#define PLACE \
    idx t = LOCAL_ID, lines = p.v[0], n = p.v[1], parts = p.v[2], team = p.v[3], flags = p.v[4]; \
    idx l = t % team, line, at; \
    if (parts == 1) { \
        line = GROUP_ID * (GROUP / team) + t / team; \
        at = l * RUN; \
        if (t / team >= GROUP / team || line >= lines) at = n; \
    } else { \
        line = GROUP_ID / parts; \
        at = GROUP_ID % parts * PART + l * RUN; \
    } \
    if (at > n) at = n; \
    idx base = line * n;
#define SPOT(e) (base + (flags & REVERSE ? n - 1 - at - (e) : at + (e)))

// Adds up a team: after it, item l has what items 0..=l had.
#define TEAM_SCAN(STEP) \
    SYNC; \
    for (idx s = 1; s < team; s *= 2) { \
        if (l & s) { \
            idx from = t - (l & (s - 1)) - 1; \
            STEP \
        } \
        SYNC; \
    }

FN float log_add(float x, float y) {
    // Also for two equal infinities, whose difference is NaN.
    if (x == y) return x + 0.69314718f;
    float d = F(fabs)(x - y);
    return (x > y || x != x ? x : y) + F(log1p)(F(exp)(-d));
}

// Four values at once where they are aligned.
#define ALIGNED(e) (!(flags & REVERSE) && at + (e) + 4 <= n && (base + at) % 4 == 0)
#define LOADS(T, x, a) \
    UNROLL for (idx e = 0; e < RUN; e += 4) { \
        if (ALIGNED(e)) { \
            T##4 v = *(GLOBAL const T##4*)(a + base + at + e); \
            x[e] = v.x; x[e + 1] = v.y; x[e + 2] = v.z; x[e + 3] = v.w; \
        } else { \
            UNROLL for (idx f = e; f < e + 4; f++) if (at + f < n) x[f] = a[SPOT(f)]; \
        } \
    }
#define STORES(T, x, o) \
    UNROLL for (idx e = 0; e < RUN; e += 4) { \
        if (ALIGNED(e)) { \
            T##4 v; \
            v.x = x[e]; v.y = x[e + 1]; v.z = x[e + 2]; v.w = x[e + 3]; \
            *(GLOBAL T##4*)(o + base + at + e) = v; \
        } else { \
            UNROLL for (idx f = e; f < e + 4; f++) if (at + f < n) o[SPOT(f)] = x[f]; \
        } \
    }

// What a group tells the others while they run: two words, each with half of the value and a mark
// that it is there, so that it does not matter in which order they arrive.
#define TOLD 0x10000u
INLINE void tell(GLOBAL volatile idx* to, idx bits) {
    to[0] = (bits & 0xFFFF) | TOLD;
    to[1] = bits >> 16 | TOLD;
}
INLINE idx hear(GLOBAL volatile idx* from) {
    idx low, high;
    do low = from[0]; while (!(low & TOLD));
    do high = from[1]; while (!(high & TOLD));
    return (low & 0xFFFF) | high << 16;
}
FN idx bits_of_float(float x) { return AS_BITS(x); }
FN float float_of_bits(idx x) { return AS_FLOAT(x); }
#define SAME(x) (x)

// `_totals`: the total of every part. `_rows`: the scan, from `starts`, the scan of the totals, if
// there is one. `_line`: both in one pass, for APIs whose groups start in order and go on while
// others wait. The parts go in teams of CREW: each adds the totals of those before it in its team,
// always in the same order, to what the last one of the team before has told. `told`, zeros at
// first, has two words for each part and then for each team. `_columns`: along a stride, an item for each line. v: items, n, inner, unused, flags.
#define CREW 32
#define SCANS(NAME, T, ZERO, JOIN, TO_BITS, OF_BITS) \
KERNEL NAME##_totals(GLOBAL T* o, GLOBAL const T* a, Params p) { \
    SHARED T r[GROUP]; \
    PLACE \
    T x[RUN], sum = ZERO; \
    UNROLL for (idx e = 0; e < RUN; e++) x[e] = ZERO; \
    LOADS(T, x, a) \
    UNROLL for (idx e = 0; e < RUN; e++) sum = JOIN(sum, x[e]); \
    r[t] = sum; \
    TEAM_SCAN(r[t] = JOIN(r[from], r[t]);) \
    if (t == GROUP - 1) o[GROUP_ID] = r[t]; \
} \
KERNEL NAME##_rows(GLOBAL T* o, GLOBAL const T* a, GLOBAL const T* starts, Params p) { \
    SHARED T r[GROUP]; \
    PLACE \
    T x[RUN], sum = ZERO; \
    UNROLL for (idx e = 0; e < RUN; e++) x[e] = ZERO; \
    LOADS(T, x, a) \
    UNROLL for (idx e = 0; e < RUN; e++) sum = JOIN(sum, x[e]); \
    r[t] = sum; \
    TEAM_SCAN(r[t] = JOIN(r[from], r[t]);) \
    sum = l ? r[t - 1] : ZERO; \
    if (flags & STARTS) sum = JOIN(starts[GROUP_ID], sum); \
    UNROLL for (idx e = 0; e < RUN; e++) { \
        T next = JOIN(sum, x[e]); \
        x[e] = flags & EXCLUSIVE ? sum : next; \
        sum = next; \
    } \
    STORES(T, x, o) \
} \
KERNEL NAME##_line(GLOBAL T* o, GLOBAL volatile idx* told, GLOBAL const T* a, Params p) { \
    SHARED T r[GROUP]; \
    SHARED T b[GROUP]; \
    SHARED T whole; \
    PLACE \
    T x[RUN], sum = ZERO; \
    UNROLL for (idx e = 0; e < RUN; e++) x[e] = ZERO; \
    LOADS(T, x, a) \
    UNROLL for (idx e = 0; e < RUN; e++) sum = JOIN(sum, x[e]); \
    r[t] = sum; \
    TEAM_SCAN(r[t] = JOIN(r[from], r[t]);) \
    idx part = GROUP_ID % parts, crew = part / CREW, own = part % CREW; \
    idx crews = (parts + CREW - 1) / CREW; \
    if (t == GROUP - 1) tell(told + 2 * GROUP_ID, TO_BITS(r[t])); \
    b[t] = t < own ? OF_BITS(hear(told + 2 * (GROUP_ID - own + t))) : ZERO; \
    SYNC; \
    for (idx s = 1; s < CREW; s *= 2) { \
        if (t % (2 * s) == 0 && t + s < CREW) b[t] = JOIN(b[t], b[t + s]); \
        SYNC; \
    } \
    if (t == 0) { \
        GLOBAL volatile idx* full = told + 2 * (lines * parts + line * crews + crew); \
        T before = crew ? OF_BITS(hear(full - 2)) : ZERO; \
        before = JOIN(before, b[0]); \
        if (own == CREW - 1) tell(full, TO_BITS(JOIN(before, r[GROUP - 1]))); \
        whole = before; \
    } \
    SYNC; \
    sum = l ? JOIN(whole, r[t - 1]) : whole; \
    UNROLL for (idx e = 0; e < RUN; e++) { \
        T next = JOIN(sum, x[e]); \
        x[e] = flags & EXCLUSIVE ? sum : next; \
        sum = next; \
    } \
    STORES(T, x, o) \
} \
KERNEL NAME##_columns(GLOBAL T* o, GLOBAL const T* a, Params p) { \
    ITEM; \
    idx n = p.v[1], inner = p.v[2], flags = p.v[4]; \
    idx first = i / inner * (n * inner) + i % inner, step = inner; \
    if (flags & REVERSE) { \
        first += (n - 1) * inner; \
        step = 0u - inner; \
    } \
    T sum = ZERO; \
    for (idx j = 0; j < n; j += 8) { \
        T x[8]; \
        UNROLL for (idx e = 0; e < 8; e++) x[e] = j + e < n ? a[first + (j + e) * step] : ZERO; \
        UNROLL for (idx e = 0; e < 8; e++) { \
            T next = JOIN(sum, x[e]); \
            if (j + e < n) o[first + (j + e) * step] = flags & EXCLUSIVE ? sum : next; \
            sum = next; \
        } \
    } \
}

#define ADD(x, y) ((x) + (y))
#define MUL(x, y) ((x) * (y))
SCANS(scan_sum, float, 0.0f, ADD, bits_of_float, float_of_bits)
SCANS(scan_prod, float, 1.0f, MUL, bits_of_float, float_of_bits)
SCANS(scan_log, float, AS_FLOAT(0xFF800000u), log_add, bits_of_float, float_of_bits)
SCANS(scan_sum_int, uint, 0u, ADD, SAME, SAME)
SCANS(scan_prod_int, uint, 1u, MUL, SAME, SAME)

// ---- Order of the elements ----

#define TOP 0x80000000u
#define INFINITE 0x7F800000u
// Bits of the flags of a sort. Without the first two the elements are U32.
#define FLOATS 1
#define SIGNED 2
#define DOWN 4
#define VALUES 8
#define PLACES 16
#define FIRST 32
#define LAST 64
#define KEYS 128

// Unsigned numbers in the order wanted. Both zeros are equal, and all NaN, above infinity.
FN idx key_of(idx x, idx flags) {
    if (flags & FLOATS) {
        idx size = x & ~TOP;
        x = size > INFINITE ? TOP + INFINITE + 1 : x & TOP ? TOP - size : TOP + size;
    } else if (flags & SIGNED) {
        x ^= TOP;
    }
    return flags & DOWN ? ~x : x;
}

// The element of a key, or what is at `from` where several have the same key.
FN idx value_of(idx key, idx flags, GLOBAL const idx* from) {
    if (flags & DOWN) key = ~key;
    if (flags & FLOATS) {
        if (key == TOP || key > TOP + INFINITE) return *from;
        return key > TOP ? key - TOP : TOP | (TOP - key);
    }
    return flags & SIGNED ? key ^ TOP : key;
}

// ---- Running extremes ----
//
// The same parts, with the key and the position of the best element so far. A later one takes the
// place of an equal one, and so does any NaN, whose key is the largest also for minima.

FN idx extreme_key(idx x, idx flags) {
    if ((flags >> 8 & FLOATS) && (x & ~TOP) > INFINITE) return 0xFFFFFFFFu;
    return key_of(x, flags >> 8);
}

// The first of two, if better, over the second.
#define BEST(k1, o1, k2, o2) \
    if ((k2) < (k1)) { \
        k2 = k1; \
        o2 = o1; \
    }

// An item without elements has the smallest key, but must not win over an equal one.
#define BEST_ITEM \
    if (at >= n) { \
        rk[t] = rk[from]; \
        ro[t] = ro[from]; \
    } else { \
        BEST(rk[from], ro[from], rk[t], ro[t]) \
    }

KERNEL extreme_totals(GLOBAL idx* ok, GLOBAL idx* oo, GLOBAL const idx* a, Params p) {
    SHARED idx rk[GROUP];
    SHARED idx ro[GROUP];
    PLACE
    idx k = 0, o = 0;
    UNROLL for (idx e = 0; e < RUN; e++) {
        if (at + e < n) {
            idx x = extreme_key(a[base + at + e], flags);
            if (x >= k) {
                k = x;
                o = at + e;
            }
        }
    }
    rk[t] = k;
    ro[t] = o;
    TEAM_SCAN(BEST_ITEM)
    if (t == GROUP - 1) {
        ok[GROUP_ID] = rk[t];
        oo[GROUP_ID] = ro[t];
    }
}

// The best of the parts before this one is `keys[part - 1]`, in part `which[part - 1]`, at the
// position that `totals` has for that one.
KERNEL extreme_rows(GLOBAL idx* ov, GLOBAL idx* oo, GLOBAL const idx* a, GLOBAL const idx* keys, GLOBAL const idx* which,
                    GLOBAL const idx* totals, Params p) {
    SHARED idx rk[GROUP];
    SHARED idx ro[GROUP];
    PLACE
    idx x[RUN], k = 0, o = 0;
    UNROLL for (idx e = 0; e < RUN; e++) x[e] = 0;
    LOADS(uint, x, a)
    UNROLL for (idx e = 0; e < RUN; e++) {
        x[e] = at + e < n ? extreme_key(x[e], flags) : 0;
        if (at + e < n && x[e] >= k) {
            k = x[e];
            o = at + e;
        }
    }
    rk[t] = k;
    ro[t] = o;
    TEAM_SCAN(BEST_ITEM)
    k = 0;
    o = at;
    if (l) {
        k = rk[t - 1];
        o = ro[t - 1];
    }
    if ((flags & STARTS) && GROUP_ID % parts) {
        idx k1 = keys[GROUP_ID - 1], o1 = totals[GROUP_ID / parts * parts + which[GROUP_ID - 1]];
        if (l) {
            BEST(k1, o1, k, o)
        } else {
            k = k1;
            o = o1;
        }
    }
    UNROLL for (idx e = 0; e < RUN; e++) {
        if (at + e < n) {
            if (x[e] >= k) {
                k = x[e];
                o = at + e;
            }
            // A NaN minimum has no key of its own.
            ov[base + at + e] = k == 0xFFFFFFFFu ? a[base + o] : value_of(k, flags >> 8, a + base + o);
            oo[base + at + e] = o;
        }
    }
}

KERNEL extreme_columns(GLOBAL idx* ov, GLOBAL idx* oo, GLOBAL const idx* a, Params p) {
    ITEM;
    idx n = p.v[1], inner = p.v[2], flags = p.v[4], first = i / inner * (n * inner) + i % inner;
    idx k = 0, best = 0, o = 0;
    for (idx j = 0; j < n; j += 8) {
        idx x[8];
        UNROLL for (idx e = 0; e < 8; e++) x[e] = j + e < n ? a[first + (j + e) * inner] : 0;
        UNROLL for (idx e = 0; e < 8; e++) {
            if (j + e < n) {
                idx next = extreme_key(x[e], flags);
                if (next >= k) {
                    k = next;
                    best = x[e];
                    o = j + e;
                }
                ov[first + (j + e) * inner] = best;
                oo[first + (j + e) * inner] = o;
            }
        }
    }
}

// v: n, flags. 1 where a sorted element is not equal to the one before it.
KERNEL run_marks(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    ITEM;
    o[i] = i > 0 && key_of(a[i], p.v[1]) != key_of(a[i - 1], p.v[1]);
}

// v: n, runs. See `undo_sort` in mod.rs. Every place is written once, so nothing has to be atomic.
// The limits are for numbers that came from another program.
KERNEL undo_sort(GLOBAL idx* each, GLOBAL idx* starts, GLOBAL const idx* order, GLOBAL const idx* run, Params p) {
    ITEM;
    idx n = p.v[0], runs = p.v[1], r = run[i], at = order[i];
    if (at < n) each[at] = r;
    if (r < runs && (i == 0 || run[i - 1] != r)) starts[r] = i;
}

// ---- Sorting ----

// How many of the first d elements of the merge of x[0..w] and y[0..w] come from x.
INLINE idx merge_split(LOCAL const idx* x, LOCAL const idx* y, idx w, idx d) {
    idx lo = d > w ? d - w : 0, hi = d < w ? d : w;
    while (lo < hi) {
        idx m = (lo + hi) / 2;
        if (x[m] <= y[d - 1 - m]) lo = m + 1; else hi = m;
    }
    return lo;
}

// v: lines, n, blocks, room, first, count, flags, kept. A line is cut into `blocks` blocks of BLOCK, a
// group each, or several lines share one, with `room` places each, a power of two. Writes `count`
// elements of each block from place `first` of its order on, `kept` for a line. `places` has the positions of the
// elements in the original line, with PLACES.
#define BLOCK 1024
#define EACH (BLOCK / GROUP)
KERNEL sort_short(GLOBAL idx* ov, GLOBAL idx* oo, GLOBAL const idx* a, GLOBAL const idx* places, Params p) {
    // Twice, to merge from one half into the other. One more is read, but not used.
    SHARED idx k[2 * BLOCK + 1];
    SHARED idx q[2 * BLOCK + 1];
    idx t = LOCAL_ID, lines = p.v[0], n = p.v[1], blocks = p.v[2], room = p.v[3], flags = p.v[6];
    idx slot = t * EACH / room, line, start = 0;
    if (blocks == 1) {
        line = GROUP_ID * (BLOCK / room) + slot;
    } else {
        line = GROUP_ID / blocks;
        start = GROUP_ID % blocks * BLOCK;
    }
    idx j = t * EACH % room, base = line * n + start;
    idx x[EACH], y[EACH];
    bool there = line < lines;
    if (EACH == 4 && there && start + j + 4 <= n && (base + j) % 4 == 0) {
        uint4 v = *(GLOBAL const uint4*)(a + base + j);
        x[0] = key_of(v.x, flags); x[1] = key_of(v.y, flags);
        x[2] = key_of(v.z, flags); x[3] = key_of(v.w, flags);
    } else
    // What fills the block ends after everything else, since it comes last.
    UNROLL for (idx e = 0; e < EACH; e++) x[e] = there && start + j + e < n ? key_of(a[base + j + e], flags) : 0xFFFFFFFFu;
    UNROLL for (idx e = 0; e < EACH; e++) y[e] = j + e;
    // Only neighbours that are out of order change places, which keeps the order of equal ones.
    UNROLL for (idx r = 0; r < EACH; r++) {
        UNROLL for (idx e = r % 2; e + 1 < EACH; e += 2) {
            bool swap = x[e] > x[e + 1];
            idx x0 = x[e], y0 = y[e];
            x[e] = swap ? x[e + 1] : x0;
            y[e] = swap ? y[e + 1] : y0;
            x[e + 1] = swap ? x0 : x[e + 1];
            y[e + 1] = swap ? y0 : y[e + 1];
        }
    }
    UNROLL for (idx e = 0; e < EACH; e++) {
        k[t * EACH + e] = x[e];
        q[t * EACH + e] = y[e];
    }
    SYNC;
    idx from = 0;
    for (idx w = EACH; w < room; w *= 2) {
        idx d = t * EACH % (2 * w), at = from + t * EACH - d;
        idx i1 = merge_split(k + at, k + at + w, w, d), i2 = d - i1;
        idx k1 = k[at + i1], k2 = k[at + w + i2];
        UNROLL for (idx e = 0; e < EACH; e++) {
            bool one = i2 >= w || (i1 < w && k1 <= k2);
            x[e] = one ? k1 : k2;
            y[e] = q[at + (one ? i1 : w + i2)];
            if (one) k1 = k[at + ++i1]; else k2 = k[at + w + ++i2];
        }
        from = BLOCK - from;
        UNROLL for (idx e = 0; e < EACH; e++) {
            k[from + t * EACH + e] = x[e];
            q[from + t * EACH + e] = y[e];
        }
        SYNC;
    }
    if (!there) return;
    idx first = p.v[4], count = p.v[5];
    // The last block of a line may have fewer.
    idx left = n - start < BLOCK ? n - start : BLOCK, kept = p.v[7];
    UNROLL for (idx e = 0; e < EACH; e++) {
        if (j + e >= first && j + e < first + count && j + e < left) {
            idx to = line * kept + start / BLOCK * count + (j + e - first);
            if (flags & KEYS) ov[to] = x[e];
            else if (flags & VALUES) ov[to] = value_of(x[e], flags, a + base + y[e]);
            oo[to] = flags & PLACES ? places[base + y[e]] : start + y[e];
        }
    }
}

// Merges sorted runs of w elements in pairs, an item for every STRIP elements of a line.
// v: lines, n, items of a line, w, first, count, flags. The pass with LAST writes elements, only
// `count` from place `first` on, instead of keys.
#define STRIP 8
KERNEL merge_runs(GLOBAL idx* ok, GLOBAL idx* oo, GLOBAL const idx* keys, GLOBAL const idx* order, GLOBAL const idx* a, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, n = p.v[1], items = p.v[2], w = p.v[3], flags = p.v[6];
    idx line = i / items, j = i % items * STRIP, base = line * n;
    if (line >= p.v[0]) return;
    idx start = j - j % (2 * w);
    idx mid = start + w < n ? start + w : n, end = mid + w < n ? mid + w : n;
    GLOBAL const idx* x = keys + base + start;
    GLOBAL const idx* y = keys + base + mid;
    idx nx = mid - start, ny = end - mid, d = j - start;
    // How many of the first d come from the first run.
    idx lo = d > ny ? d - ny : 0, hi = d < nx ? d : nx;
    while (lo < hi) {
        idx m = (lo + hi) / 2;
        if (x[m] <= y[d - 1 - m]) lo = m + 1; else hi = m;
    }
    idx i1 = lo, i2 = d - lo;
    idx k1 = i1 < nx ? x[i1] : 0, k2 = i2 < ny ? y[i2] : 0;
    for (idx e = 0; e < STRIP && j + e < n; e++) {
        bool one = i2 >= ny || (i1 < nx && k1 <= k2);
        idx key = one ? k1 : k2, at = order[base + (one ? start + i1 : mid + i2)], to = j + e;
        if (one) {
            i1++;
            if (i1 < nx) k1 = x[i1];
        } else {
            i2++;
            if (i2 < ny) k2 = y[i2];
        }
        if (!(flags & LAST)) {
            ok[base + to] = key;
            oo[base + to] = at;
        } else if (to - p.v[4] < p.v[5]) {
            to = line * p.v[5] + to - p.v[4];
            if (flags & VALUES) ok[to] = value_of(key, flags, a + base + at);
            oo[to] = at;
        }
    }
}

// Sorting by digits of 8 bits. Every line is cut into `blocks` blocks of DIGIT_BLOCK, a group each.
// v: lines, n, blocks, shift, first, count, flags. In the pass with FIRST the elements are the
// input; the others have keys. The one with LAST writes elements, only `count` from `first` on.
#define DIGIT_BLOCK 2048
#define PER (DIGIT_BLOCK / GROUP)
#define DIGITS 256

// How many of each digit: the table [lines, DIGITS, blocks].
KERNEL digit_counts(GLOBAL idx* o, GLOBAL const idx* keys, Params p) {
    SHARED idx c[DIGITS];
    idx t = LOCAL_ID, n = p.v[1], blocks = p.v[2], shift = p.v[3], flags = p.v[6];
    idx line = GROUP_ID / blocks, block = GROUP_ID % blocks;
    for (idx d = t; d < DIGITS; d += GROUP) c[d] = 0;
    SYNC;
    idx start = block * DIGIT_BLOCK, end = start + DIGIT_BLOCK < n ? start + DIGIT_BLOCK : n;
    keys += line * n;
    for (idx j = start + t; j < end; j += GROUP) {
        idx k = flags & FIRST ? key_of(keys[j], flags) : keys[j];
        COUNT_ONE(&c[k >> shift & (DIGITS - 1)]);
    }
    SYNC;
    for (idx d = t; d < DIGITS; d += GROUP) o[(line * DIGITS + d) * blocks + block] = c[d];
}

// The places of PER elements of an item, whose digits of 4 bits are `d`, among those of the group in
// order. Counts share a word in pairs: digit d is in half d / 8 of word d % 8 of the item.
INLINE void digit_ranks(LOCAL idx* c, LOCAL idx* r, const idx* d, idx* rank) {
    idx t = LOCAL_ID;
    UNROLL for (idx e = 0; e < 8; e++) c[e * GROUP + t] = 0;
    UNROLL for (idx e = 0; e < PER; e++) {
        idx at = d[e] % 8 * GROUP + t, side = d[e] / 8 * 16, v = c[at];
        rank[e] = v >> side & 0xFFFF;
        c[at] = v + (1u << side);
    }
    SYNC;
    idx x[8], sum = 0;
    UNROLL for (idx e = 0; e < 8; e++) sum += x[e] = c[t * 8 + e];
    r[t] = sum;
    SYNC;
    for (idx s = 1; s < GROUP; s *= 2) {
        if (t & s) r[t] += r[t - (t & (s - 1)) - 1];
        SYNC;
    }
    // The second half of the digits comes after all of the first.
    sum = (t ? r[t - 1] : 0) + (r[GROUP - 1] << 16);
    UNROLL for (idx e = 0; e < 8; e++) {
        c[t * 8 + e] = sum;
        sum += x[e];
    }
    SYNC;
    UNROLL for (idx e = 0; e < PER; e++) rank[e] += c[d[e] % 8 * GROUP + t] >> (d[e] / 8 * 16) & 0xFFFF;
}

// Moves the elements of a block to where `starts`, the scan of the table, says that its digits go.
KERNEL digit_moves(GLOBAL idx* ok, GLOBAL idx* oo, GLOBAL const idx* keys, GLOBAL const idx* order, GLOBAL const idx* starts,
                   GLOBAL const idx* a, Params p) {
    SHARED idx k[DIGIT_BLOCK];
    SHARED idx q[DIGIT_BLOCK];
    // The elements in order of their digits, by their numbers.
    SHARED ushort s[DIGIT_BLOCK];
    SHARED idx c[8 * GROUP];
    SHARED idx r[GROUP];
    SHARED idx to[DIGITS];
    idx t = LOCAL_ID, n = p.v[1], blocks = p.v[2], shift = p.v[3], flags = p.v[6];
    idx line = GROUP_ID / blocks, block = GROUP_ID % blocks, start = block * DIGIT_BLOCK;
    idx count = n - start < DIGIT_BLOCK ? n - start : DIGIT_BLOCK, base = line * n;
    idx i[PER], d[PER], rank[PER];
    keys += base + start;
    order += base + start;
    // Neighbours read at the same time, for the sake of the cache.
    UNROLL for (idx e = 0; e < PER; e++) {
        idx j = e * GROUP + t;
        // What fills the block stays at its end.
        k[j] = j >= count ? 0xFFFFFFFFu : flags & FIRST ? key_of(keys[j], flags) : keys[j];
        if (j < count) q[j] = flags & FIRST ? start + j : order[j];
    }
    SYNC;
    UNROLL for (idx e = 0; e < PER; e++) {
        i[e] = t * PER + e;
        d[e] = k[i[e]] >> shift & 15;
    }
    digit_ranks(c, r, d, rank);
    UNROLL for (idx e = 0; e < PER; e++) s[rank[e]] = (ushort)i[e];
    SYNC;
    UNROLL for (idx e = 0; e < PER; e++) {
        i[e] = s[t * PER + e];
        d[e] = k[i[e]] >> shift >> 4 & 15;
    }
    digit_ranks(c, r, d, rank);
    UNROLL for (idx e = 0; e < PER; e++) s[rank[e]] = (ushort)i[e];
    for (idx e = t; e < DIGITS; e += GROUP) to[e] = starts[(line * DIGITS + e) * blocks + block];
    SYNC;
    // From place in the block to place in the line, for each digit, noted by its first element.
    idx before = t ? k[s[t * PER - 1]] >> shift & (DIGITS - 1) : DIGITS;
    UNROLL for (idx e = 0; e < PER; e++) {
        idx digit = k[s[t * PER + e]] >> shift & (DIGITS - 1);
        if (digit != before) to[digit] -= t * PER + e;
        before = digit;
    }
    SYNC;
    idx first = p.v[4], wanted = p.v[5];
    UNROLL for (idx e = 0; e < PER; e++) {
        idx at = e * GROUP + t, j = s[at];
        if (j < count) {
            idx key = k[j], place = to[key >> shift & (DIGITS - 1)] + at;
            if (!(flags & LAST)) {
                ok[base + place] = key;
                oo[base + place] = q[j];
            } else if (place - first < wanted) {
                place = line * wanted + place - first;
                if (flags & VALUES) ok[place] = value_of(key, flags, a + base + q[j]);
                oo[place] = q[j];
            }
        }
    }
}
