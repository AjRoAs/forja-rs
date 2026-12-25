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
