// Goes after units.c, for convolutions on the tensor cores that read each window where it is in the image.
// What an item brings at once has to be contiguous, so the image is first copied with the channels of each
// position together, and with its padding: one pass over it, instead of one for each position of the
// kernel. `units_conv.rs` defines CHANNELS, those of the image, STORED, the same with zeros up to a
// multiple of FOUR, and K1 and K2, the last two sizes of the kernel.
//
// The inner axis has BLOCK channels of each position of the kernel, of which there are POSITIONS, and then the next ones.

// Items of a group take RUN positions that follow each other of many channels, which reads and writes whole stretches
// of memory: position by position took twice as long with 256 channels on an RTX 5060 Ti.
#define RUN (8 * PER)

// v: 0 items, 1 lines of an image, 2 across, 3 down, 4 image: width, 5 height, 6 depth, 7 padding before:
// across, 8 down, 9 deep; from a position to the next: 10 across, 11 down, 12 deep; 13 runs across.
#define IMAGE(name) \
KERNEL name(GLOBAL uint4* o, GLOBAL const ELEMENT* a, Params p) { \
    idx i = GROUP_ID * GROUP + LOCAL_ID, run = i / RUN, four = run % (STORED / FOUR), first = four * FOUR; \
    idx line = run / (STORED / FOUR) / p.v[13], at = run / (STORED / FOUR) % p.v[13] * RUN + i % RUN; \
    if (i >= p.v[0] || at >= p.v[2]) return; \
    /* Before the image these wrap around, to numbers past its end. */ \
    idx x = at * p.v[10] - p.v[7], y = line % p.v[3] * p.v[11] - p.v[8], z = line % p.v[1] / p.v[3] * p.v[12] - p.v[9]; \
    idx v[4] = {0, 0, 0, 0}, plane = p.v[4] * p.v[5] * p.v[6]; \
    if (x < p.v[4] && y < p.v[5] && z < p.v[6]) { \
        a += line / p.v[1] * CHANNELS * plane + (z * p.v[5] + y) * p.v[4] + x; \
        UNROLL for (int e = 0; e < FOUR; e++) if (first + e < CHANNELS) v[e / PER] |= (idx)a[(first + e) * plane] << (16 * (e % PER)); \
    } \
    PUT_FOUR(o + (line * p.v[2] + at) * (STORED / FOUR) + four, v) \
}

// In the order of the inner axis. v: 0 words.
#define FILTERS(name) \
KERNEL name(GLOBAL idx* o, GLOBAL const ELEMENT* w, Params p) { \
    idx i = GROUP_ID * GROUP + LOCAL_ID, words = STORED / PER * POSITIONS, l = i % words * PER, v = 0; \
    if (i >= p.v[0]) return; \
    idx c = l / (BLOCK * POSITIONS) * BLOCK + l % BLOCK; \
    w += i / words * CHANNELS * POSITIONS + l / BLOCK % POSITIONS; \
    UNROLL for (int e = 0; e < PER; e++) if (c + e < CHANNELS) v |= (idx)w[(c + e) * POSITIONS] << (16 * e); \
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
