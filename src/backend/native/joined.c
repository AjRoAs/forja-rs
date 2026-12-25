// ---- Products of the same activations in one launch ----
//
// The queries, keys and values of a decoder, or the two halves of its gated layer. A small matrix fills
// a few groups of a GPU that has room for a hundred, and the next launch waits for them. Here every
// group takes a tile of one of the matrices, with `packed` as it is.
//
// v: m, k, rows of the first matrix, tiles along m, the first group and the rows of the second matrix,
// and the same of the third. The last word is for the group inside its matrix, which `packed` reads.
#define JOINED(name, T, X) \
KERNEL BOUNDS name(GLOBAL float* o, GLOBAL float* o1, GLOBAL float* o2, GLOBAL const float* a, \
                   GLOBAL const ushort* w, GLOBAL const ushort* w1, GLOBAL const ushort* w2, Params p) { \
    SHARED float r[8 * GROUP]; \
    idx g = group_here(), n = p.v[2], start = 0; \
    if (g >= p.v[6]) { \
        o = o2; \
        w = w2; \
        start = p.v[6]; \
        n = p.v[7]; \
    } else if (g >= p.v[4]) { \
        o = o1; \
        w = w1; \
        start = p.v[4]; \
        n = p.v[5]; \
    } \
    p.v[2] = n; \
    p.v[47] = g - start; \
    packed(T, X, o, a, w, p, r); \
}
