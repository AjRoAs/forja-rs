// Goes after units.c, for convolutions on the tensor cores that read each window where it is in the image.
// What an item brings at once has to be contiguous, so the image is first copied with the channels of each
// position together, and with its padding: one pass over it, instead of one for each position of the
// kernel. `units_conv.rs` defines CHANNELS, those of the image, STORED, the same with zeros up to a
// multiple of FOUR, and K1 and K2, the last two sizes of the kernel.
//
// The inner axis has the channels of a position of the kernel together, and then the next position.

// v: 0 words, 1 positions of an image, 2 across, 3 down, 4 image: width, 5 height, 6 depth, 7 padding before:
// across, 8 down, 9 deep.
#define IMAGE(name) \
KERNEL name(GLOBAL idx* o, GLOBAL const ELEMENT* a, Params p) { \
    idx i = GROUP_ID * GROUP + LOCAL_ID, all = i / (STORED / PER), c = i % (STORED / PER) * PER, v = 0; \
    if (i >= p.v[0]) return; \
    /* Before the image these wrap around, to numbers past its end. */ \
    idx at = all % p.v[1], x = at % p.v[2] - p.v[7], y = at / p.v[2] % p.v[3] - p.v[8], z = at / (p.v[2] * p.v[3]) - p.v[9]; \
    if (x < p.v[4] && y < p.v[5] && z < p.v[6]) { \
        idx plane = p.v[4] * p.v[5] * p.v[6]; \
        a += all / p.v[1] * CHANNELS * plane + (z * p.v[5] + y) * p.v[4] + x; \
        UNROLL for (int e = 0; e < PER; e++) if (c + e < CHANNELS) v |= (idx)a[(c + e) * plane] << (16 * e); \
    } \
    o[i] = v; \
}

// v: 0 words, 1 positions of the kernel.
#define FILTERS(name) \
KERNEL name(GLOBAL idx* o, GLOBAL const ELEMENT* w, Params p) { \
    idx i = GROUP_ID * GROUP + LOCAL_ID, all = i / (STORED / PER), c = i % (STORED / PER) * PER, v = 0; \
    if (i >= p.v[0]) return; \
    w += all / p.v[1] * CHANNELS * p.v[1] + all % p.v[1]; \
    UNROLL for (int e = 0; e < PER; e++) if (c + e < CHANNELS) v |= (idx)w[(c + e) * p.v[1]] << (16 * e); \
    o[i] = v; \
}

// With few channels most of STORED would be zeros. Then a place of the image has the values under a line of a
// window, ACROSS positions of CHANNELS each, and the kernel goes over lines: K2 is 1. Four words per item.

// v: 0 fours of words, 1 places of an image, 2 windows across, 3 down, 4 image: width, 5 height, 6 depth, 7 padding
// before: across, 8 down, 9 deep, 10 from a window to the next, 11 from a position of the kernel to the next.
#define IMAGE_LINES(name) \
KERNEL name(GLOBAL uint4* o, GLOBAL const ELEMENT* a, Params p) { \
    idx i = GROUP_ID * GROUP + LOCAL_ID, all = i / (STORED / FOUR), first = i % (STORED / FOUR) * FOUR; \
    if (i >= p.v[0]) return; \
    idx at = all % p.v[1], x = at % p.v[2] * p.v[10] - p.v[7], y = at / p.v[2] % p.v[3] - p.v[8], z = at / (p.v[2] * p.v[3]) - p.v[9]; \
    idx v[4] = {0, 0, 0, 0}, plane = p.v[4] * p.v[5] * p.v[6]; \
    if (y < p.v[5] && z < p.v[6]) { \
        a += all / p.v[1] * CHANNELS * plane + (z * p.v[5] + y) * p.v[4]; \
        UNROLL for (int e = 0; e < FOUR; e++) { \
            idx c = first + e, px = x + c / CHANNELS * p.v[11]; \
            if (c < ACROSS * CHANNELS && px < p.v[4]) v[e / PER] |= (idx)a[c % CHANNELS * plane + px] << (16 * (e % PER)); \
        } \
    } \
    PUT_FOUR(o + i, v) \
}

// v: 0 fours of words, 1 lines of the kernel.
#define FILTER_LINES(name) \
KERNEL name(GLOBAL uint4* o, GLOBAL const ELEMENT* w, Params p) { \
    idx i = GROUP_ID * GROUP + LOCAL_ID, all = i / (STORED / FOUR), first = i % (STORED / FOUR) * FOUR; \
    if (i >= p.v[0]) return; \
    idx v[4] = {0, 0, 0, 0}, taps = p.v[1] * ACROSS; \
    w += all / p.v[1] * CHANNELS * taps + all % p.v[1] * ACROSS; \
    UNROLL for (int e = 0; e < FOUR; e++) { \
        idx c = first + e; \
        if (c < ACROSS * CHANNELS) v[e / PER] |= (idx)w[c % CHANNELS * taps + c / CHANNELS] << (16 * (e % PER)); \
    } \
    PUT_FOUR(o + i, v) \
}
#define PUT_FOUR(to, v) { uint4 all4; all4.x = (v)[0]; all4.y = (v)[1]; all4.z = (v)[2]; all4.w = (v)[3]; *(to) = all4; }
