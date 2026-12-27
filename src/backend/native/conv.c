// Kernels of convolutions, pooling and resampling, compiled after the prelude of kernels.c. HIP and
// OpenCL compile each section, which a line with ==== starts, when its kernels are first used, with
// the part before the first one.

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define LOCAL __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define INLINE inline __attribute__((always_inline))
#else
#define SHARED __shared__
#define LOCAL
#define SYNC __syncthreads()
#define INLINE static __device__ __forceinline__
#endif
#define UNROLL _Pragma("unroll")
#ifdef __OPENCL_VERSION__
#define FLOAT4(x, y, z, w) (float4)(x, y, z, w)
#else
#define FLOAT4(x, y, z, w) make_float4(x, y, z, w)
#endif

// ---- Winograd convolution ----
//
// The product of a kernel of R taps with a run of the image, through the values of both as
// polynomials at the points 0, 3/4, -3/4, 3/2, -3/2 and infinity: 6 products give M = 7 - R outputs.
// With the usual points 0, 1, -1, 2, -2 the error is several times larger. The divisors of the
// interpolation go with the kernel, so that the factors of the other transforms are exact.
//
// Lines of tiles along an axis. Value e of tile t is at STEP * (M * (t / RES) + e) + t % RES + phase
// - OFF: with dilation the tiles of the RES residues alternate, and with a stride the values at every
// position modulo it, the phases, are channels of their own.
#define AXIS(at) p.v[at], p.v[at + 1], p.v[at + 2], p.v[at + 3]
FN idx first_of(idx t, idx phase, idx step, idx res, idx off, idx m) {
    // Before the start wraps around to a large number.
    return step * (m * (t / res)) + t % res + phase - off;
}

// v: 0 len, 1 channels with their phases, 2 depth, 3 first tile, 4 tiles, 5 tiles down, 6 across,
// 7 h, 8 w, 9 phases down, 10 across, 11 step, residues, offset and M down, 15 the same across,
// 19 slices of depth, 20 depth offset, 21 images. Tiles past the last image are left out.
// Item i is tile i % tiles of slice i / tiles % depth of channel i / tiles / depth.
#define WINO_PLACE \
    idx tile = p.v[3] + i % p.v[4], area = p.v[5] * p.v[6], h = p.v[7], w = p.v[8]; \
    idx phases = p.v[9] * p.v[10], ch = i / p.v[4] / p.v[2], slice = i / p.v[4] % p.v[2] - p.v[20]; \
    idx y = first_of(tile % area / p.v[6], ch % phases / p.v[10], AXIS(11)); \
    idx x = first_of(tile % p.v[6], ch % p.v[10], AXIS(15)); \
    idx sy = p.v[11], sx = p.v[15]; \
    idx plane = ((tile / area * (p.v[1] / phases) + ch / phases) * p.v[19] + slice) * h * w;

// Six values, `s` apart, of a run of the image.
#define WINO_IN(v, at, s) { \
        float d0 = v[at], d1 = v[at + s], d2 = v[at + 2 * s]; \
        float d3 = v[at + 3 * s], d4 = v[at + 4 * s], d5 = v[at + 5 * s]; \
        float e1 = FMA(-2.25f, d2, d4), f1 = 0.75f * FMA(-2.25f, d1, d3); \
        float e2 = FMA(-0.5625f, d2, d4), f2 = 1.5f * FMA(-0.5625f, d1, d3); \
        v[at] = FMA(1.265625f, d0, FMA(-2.8125f, d2, d4)); \
        v[at + s] = e1 + f1; \
        v[at + 2 * s] = e1 - f1; \
        v[at + 3 * s] = e2 + f2; \
        v[at + 4 * s] = e2 - f2; \
        v[at + 5 * s] = FMA(1.265625f, d1, FMA(-2.8125f, d3, d5)); \
    }
// Six products to M outputs, 2 to 5, the last of which takes the point at infinity.
#define WINO_OUT(v, at, s, m) { \
        float a1 = v[at + s] + v[at + 2 * s], b1 = v[at + s] - v[at + 2 * s]; \
        float a2 = v[at + 3 * s] + v[at + 4 * s], b2 = v[at + 3 * s] - v[at + 4 * s], far = v[at + 5 * s]; \
        v[at] += a1 + a2; \
        v[at + s] = FMA(0.75f, b1, 1.5f * b2); \
        v[at + 2 * s] = FMA(0.5625f, a1, 2.25f * a2); \
        v[at + 3 * s] = FMA(0.421875f, b1, 3.375f * b2); \
        v[at + 4 * s] = FMA(0.31640625f, a1, FMA(5.0625f, a2, far)); \
        if (m == 4) v[at + 3 * s] += far; \
        if (m == 3) v[at + 2 * s] += far; \
        if (m == 2) v[at + s] += far; \
    }
// The way back of WINO_OUT: M values of a gradient, with zeros up to 5, to the six points.
#define WINO_BACK(v, at, s, m) { \
        float g0 = v[at], g1 = v[at + s], g2 = v[at + 2 * s], g3 = v[at + 3 * s], g4 = v[at + 4 * s]; \
        float e1 = FMA(0.5625f, g2, FMA(0.31640625f, g4, g0)), o1 = FMA(0.75f, g1, 0.421875f * g3); \
        float e2 = FMA(2.25f, g2, FMA(5.0625f, g4, g0)), o2 = FMA(1.5f, g1, 3.375f * g3); \
        v[at + s] = e1 + o1; \
        v[at + 2 * s] = e1 - o1; \
        v[at + 3 * s] = e2 + o2; \
        v[at + 4 * s] = e2 - o2; \
        v[at + 5 * s] = m == 5 ? g4 : m == 4 ? g3 : m == 3 ? g2 : g1; \
    }
// Up to five taps at the six points, over the divisors. The last of the R taps goes to infinity.
#define WINO_AT(g0, g1, g2, g3, g4, last, r) { \
        float even = FMA(0.5625f, g2, FMA(0.31640625f, g4, g0)), odd = FMA(0.75f, g1, 0.421875f * g3); \
        r[0] = g0 * (64.0f / 81.0f); \
        r[1] = (even + odd) * (-128.0f / 243.0f); \
        r[2] = (even - odd) * (-128.0f / 243.0f); \
        even = FMA(2.25f, g2, FMA(5.0625f, g4, g0)); \
        odd = FMA(1.5f, g1, 3.375f * g3); \
        r[3] = (even + odd) * (32.0f / 243.0f); \
        r[4] = (even - odd) * (32.0f / 243.0f); \
        r[5] = last; \
    }
// And the way back, from the six points to the taps.
#define WINO_TAPS(r, g0, g1, g2, g3, g4) { \
        float a1 = (r[1] + r[2]) * (-128.0f / 243.0f), b1 = (r[1] - r[2]) * (-128.0f / 243.0f); \
        float a2 = (r[3] + r[4]) * (32.0f / 243.0f), b2 = (r[3] - r[4]) * (32.0f / 243.0f); \
        g0 = FMA(64.0f / 81.0f, r[0], a1 + a2); \
        g1 = FMA(0.75f, b1, 1.5f * b2); \
        g2 = FMA(0.5625f, a1, 2.25f * a2); \
        g3 = FMA(0.421875f, b1, 3.375f * b2); \
        g4 = FMA(0.31640625f, a1, 5.0625f * a2); \
    }
// Tap k of five.
#define WINO_TAP(k, g0, g1, g2, g3, g4) ((k) == 0 ? g0 : (k) == 1 ? g1 : (k) == 2 ? g2 : (k) == 3 ? g3 : g4)

// ==== wino_image
// Tiles of an image [n, c, slices, h, w] to [36, channels, depth, tiles].
KERNEL wino_image(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    WINO_PLACE
    if (slice >= p.v[19] || tile / area >= p.v[21]) h = 0;
    a += plane;
    float v[36];
    UNROLL for (int r = 0; r < 6; r++)
        UNROLL for (int c = 0; c < 6; c++) {
            idx yy = y + r * sy, xx = x + c * sx;
            v[r * 6 + c] = yy < h && xx < w ? a[yy * w + xx] : 0.0f;
        }
    UNROLL for (int e = 0; e < 6; e++) WINO_IN(v, e, 6)
    UNROLL for (int e = 0; e < 6; e++) WINO_IN(v, e * 6, 1)
    UNROLL for (int e = 0; e < 36; e++) o[e * p.v[0] + i] = v[e];
}

// ==== wino_result
// Products [36, channels, depth, tiles] back to images [n, c, slices, h, w].
KERNEL wino_result(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    WINO_PLACE
    if (tile / area >= p.v[21]) return;
    o += plane;
    float v[36];
    UNROLL for (int e = 0; e < 36; e++) v[e] = a[e * p.v[0] + i];
    UNROLL for (int e = 0; e < 6; e++) WINO_OUT(v, e, 6, p.v[14])
    UNROLL for (int e = 0; e < 5; e++) WINO_OUT(v, e * 6, 1, p.v[18])
    UNROLL for (int r = 0; r < 5; r++)
        UNROLL for (int c = 0; c < 5; c++) {
            idx yy = y + r * sy, xx = x + c * sx;
            if (r < p.v[14] && c < p.v[18] && yy < h && xx < w) o[yy * w + xx] = v[r * 6 + c];
        }
}

// ==== wino_grad
// The gradient of a result [n, c, slices, h, w] to [36, channels, depth, tiles].
KERNEL wino_grad(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    WINO_PLACE
    if (tile / area >= p.v[21]) h = 0;
    a += plane;
    float v[36];
    UNROLL for (int r = 0; r < 5; r++)
        UNROLL for (int c = 0; c < 5; c++) {
            idx yy = y + r * sy, xx = x + c * sx;
            v[r * 6 + c] = r < p.v[14] && c < p.v[18] && yy < h && xx < w ? a[yy * w + xx] : 0.0f;
        }
    UNROLL for (int e = 0; e < 5; e++) WINO_BACK(v, e, 6, p.v[14])
    UNROLL for (int e = 0; e < 6; e++) WINO_BACK(v, e * 6, 1, p.v[18])
    UNROLL for (int e = 0; e < 36; e++) o[e * p.v[0] + i] = v[e];
}

// ==== wino_line_image
// The same three for kernels of a single row: [6, channels, depth, tiles]. The rows are tiles.
KERNEL wino_line_image(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    WINO_PLACE
    if (slice >= p.v[19] || tile / area >= p.v[21] || y >= h) w = 0;
    a += plane + y * p.v[8];
    float v[6];
    UNROLL for (int c = 0; c < 6; c++) v[c] = x + c * sx < w ? a[x + c * sx] : 0.0f;
    WINO_IN(v, 0, 1)
    UNROLL for (int e = 0; e < 6; e++) o[e * p.v[0] + i] = v[e];
}

// ==== wino_line_result
KERNEL wino_line_result(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    WINO_PLACE
    if (tile / area >= p.v[21] || y >= h) return;
    o += plane + y * w;
    float v[6];
    UNROLL for (int e = 0; e < 6; e++) v[e] = a[e * p.v[0] + i];
    WINO_OUT(v, 0, 1, p.v[18])
    UNROLL for (int c = 0; c < 5; c++)
        if (c < p.v[18] && x + c * sx < w) o[x + c * sx] = v[c];
}

// ==== wino_line_grad
KERNEL wino_line_grad(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    WINO_PLACE
    if (tile / area >= p.v[21] || y >= h) w = 0;
    a += plane + y * p.v[8];
    float v[6];
    UNROLL for (int c = 0; c < 5; c++) v[c] = c < p.v[18] && x + c * sx < w ? a[x + c * sx] : 0.0f;
    WINO_BACK(v, 0, 1, p.v[18])
    UNROLL for (int e = 0; e < 6; e++) o[e * p.v[0] + i] = v[e];
}

// ==== wino_kernel
// v: 0 len, 1 out, 2 channels with phases, 3 depth, 4 phases down, 5 across,
// 6 taps down, 7 across, 8 R down, 9 across, 10 whether turned around, 11 points down (1 or 6).
// Kernels [out, c, depth, taps] to [points, channels, depth, out], or [points, out, depth, channels]
// turned around, with rows of a multiple of 4.
KERNEL wino_kernel(GLOBAL float* o, GLOBAL const float* w, Params p) {
    ITEM;
    idx back = p.v[10], wide = back ? p.v[2] : p.v[1], row = (wide + 3) / 4 * 4, to = i % row;
    idx d = i / row % p.v[3], from = i / row / p.v[3], out = back ? from : to, ch = back ? to : from;
    idx phases = p.v[4] * p.v[5], py = ch % phases / p.v[5], px = ch % p.v[5], kh = p.v[6], kw = p.v[7];
    if (to >= wide) return;
    if (back) d = p.v[3] - 1 - d;
    w += ((out * (p.v[2] / phases) + ch / phases) * p.v[3] + d) * kh * kw;
    float g[25], m[5][6], r[6];
    UNROLL for (int a = 0; a < 5; a++)
        UNROLL for (int b = 0; b < 5; b++) {
            idx y = (back ? p.v[8] - 1 - a : a) * p.v[4] + py, x = (back ? p.v[9] - 1 - b : b) * p.v[5] + px;
            g[a * 5 + b] = a < p.v[8] && b < p.v[9] && y < kh && x < kw ? w[y * kw + x] : 0.0f;
        }
    UNROLL for (int e = 0; e < 5; e++) {
        float last = WINO_TAP(p.v[9] - 1, g[5 * e], g[5 * e + 1], g[5 * e + 2], g[5 * e + 3], g[5 * e + 4]);
        WINO_AT(g[5 * e], g[5 * e + 1], g[5 * e + 2], g[5 * e + 3], g[5 * e + 4], last, m[e])
    }
    if (p.v[11] == 1) {
        UNROLL for (int e = 0; e < 6; e++) o[e * p.v[0] + i] = m[0][e];
        return;
    }
    UNROLL for (int c = 0; c < 6; c++) {
        float last = WINO_TAP(p.v[8] - 1, m[0][c], m[1][c], m[2][c], m[3][c], m[4][c]);
        WINO_AT(m[0][c], m[1][c], m[2][c], m[3][c], m[4][c], last, r)
        UNROLL for (int e = 0; e < 6; e++) o[(e * 6 + c) * p.v[0] + i] = r[e];
    }
}

// ==== wino_weights
// v as wino_kernel, with len the taps of all kernels and 12 the items there. The gradient of a kernel
// from its points. An item gives one tap.
KERNEL wino_weights(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx kh = p.v[6], kw = p.v[7], tap = i % (kh * kw), y = tap / kw, x = tap % kw;
    idx rest = i / (kh * kw), d = rest % p.v[3], c = rest / p.v[3] % (p.v[2] / (p.v[4] * p.v[5]));
    idx out = rest / p.v[3] / (p.v[2] / (p.v[4] * p.v[5]));
    idx ch = (c * p.v[4] + y % p.v[4]) * p.v[5] + x % p.v[5], ty = y / p.v[4], tx = x / p.v[5];
    a += (out * p.v[2] + ch) * p.v[3] + d;
    int lines = p.v[11] == 1 ? 1 : 6;
    float m[6], r[6], g0, g1, g2, g3, g4;
    UNROLL for (int e = 0; e < 6; e++) {
        if (e >= lines) break;
        UNROLL for (int c = 0; c < 6; c++) r[c] = a[(e * 6 + c) * p.v[12]];
        WINO_TAPS(r, g0, g1, g2, g3, g4)
        m[e] = WINO_TAP(tx, g0, g1, g2, g3, g4) + (tx + 1 == p.v[9] ? r[5] : 0.0f);
    }
    if (lines == 1) {
        o[i] = m[0];
        return;
    }
    WINO_TAPS(m, g0, g1, g2, g3, g4)
    o[i] = WINO_TAP(ty, g0, g1, g2, g3, g4) + (ty + 1 == p.v[8] ? m[5] : 0.0f);
}

// ==== resample
// Sums of a run of the values of every line and column: resizing, average pooling and their gradients.
// v: 0 items, 1 oh, 2 ow, 3 h, 4 w, 5 taps down, 6 across, 7 blocks of rows, 8 the factor, 9 whether
// every weight is 1.
// Tables: the first position of every line and then of every column, and their weights in the same
// order. One of 0 is no tap, whatever the value there, also outside of the image.
KERNEL resample(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* at, GLOBAL const float* w, Params p) {
    ITEM;
    idx oh = p.v[1], ow = p.v[2], ky = p.v[5], kx = p.v[6], y = i / ow % oh, x = i % ow;
    a += (i / ow / oh * p.v[3] + at[y]) * p.v[4] + at[oh + x];
    GLOBAL const float* wx = w + oh * ky + x * kx;
    w += y * ky;
    float acc = 0.0f;
    if (p.v[9]) {
        for (idx u = 0; u < ky; u++) {
            float sum = 0.0f;
            for (idx v = 0; v < kx; v++) sum += a[u * p.v[4] + v];
            acc += sum;
        }
        o[i] = acc * AS_FLOAT(p.v[8]);
        return;
    }
    for (idx u = 0; u < ky; u++) {
        if (w[u] == 0.0f) continue;
        float sum = 0.0f;
        for (idx v = 0; v < kx; v++)
            if (wx[v] != 0.0f) sum = FMA(wx[v], a[u * p.v[4] + v], sum);
        acc = FMA(w[u], sum, acc);
    }
    o[i] = acc * AS_FLOAT(p.v[8]);
}

// ==== resample_team
// `resample` when every weight is 1 and there are few large windows: with an item for each one a
// discrete GPU has room for more, and they wait for memory. A team of items shares the rows of one.
// v as resample, and 10 windows of a group, 11 items of a team.
KERNEL resample_team(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* at, GLOBAL const float* w, Params p) {
    SHARED float sums[GROUP];
    idx t = LOCAL_ID, z = GROUP_ID, oh = p.v[1], ow = p.v[2], ky = p.v[5], kx = p.v[6], team = p.v[11];
    idx to = z * p.v[10] + t / team, x = to % ow, y = to / ow % oh, plane = to / ow / oh, own = t % team;
    bool real = t / team < p.v[10] && to < p.v[0];
    float s = 0.0f;
    if (real) {
        a += (plane * p.v[3] + at[y]) * p.v[4] + at[oh + x];
        for (idx u = own; u < ky; u += team)
            for (idx v = 0; v < kx; v++) s += a[u * p.v[4] + v];
    }
    sums[t] = s;
    SYNC;
    if (real && own == 0) {
        for (idx e = 1; e < team; e++) s += sums[t + e];
        o[to] = s * AS_FLOAT(p.v[8]);
    }
}

// ==== resample_short
// The same with 1, 2 or 4 taps on both axes, and 4 weights for each position. An item gives LINES
// outputs, one above the other, and keeps the lines that the next one also reads.
#define LINES 4
#define TAKE(w, e, acc) if ((w) != 0.0f) acc = FMA(w, e, acc)
INLINE void short_taps(const int K, GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* at,
                       GLOBAL const float4* w, Params p, idx i) {
    idx oh = p.v[1], ow = p.v[2], blocks = p.v[7];
    idx x = i % ow, y = i / ow % blocks * LINES, plane = i / ow / blocks;
    a += plane * p.v[3] * p.v[4] + at[oh + x];
    o += (plane * oh + y) * ow + x;
    float4 wx = w[oh + x];
    float line[4], factor = AS_FLOAT(p.v[8]);
    UNROLL for (int k = 0; k < 4; k++) line[k] = 0.0f;
    // The lines at hand are the K before `next`.
    idx next = at[y];
    UNROLL for (int q = 0; q < LINES; q++) {
        if (y + q >= oh) break;
        idx first = at[y + q];
        // Going back, which happens when an image is turned around, reads all of them again.
        if (next < first || next > first + K) next = first;
        while (next < first + K) {
            UNROLL for (int k = 0; k < K - 1; k++) line[k] = line[k + 1];
            float s = 0.0f;
            if (next < p.v[3]) {
                GLOBAL const float* e = a + next * p.v[4];
                TAKE(wx.x, e[0], s);
                if (K > 1) TAKE(wx.y, e[1], s);
                if (K > 2) TAKE(wx.z, e[2], s);
                if (K > 2) TAKE(wx.w, e[3], s);
            }
            line[K - 1] = s;
            next++;
        }
        float4 wy = w[y + q];
        float s = 0.0f;
        TAKE(wy.x, line[0], s);
        if (K > 1) TAKE(wy.y, line[1], s);
        if (K > 2) TAKE(wy.z, line[2], s);
        if (K > 2) TAKE(wy.w, line[3], s);
        o[q * ow] = s * factor;
    }
}
KERNEL resample_short(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* at, GLOBAL const float4* w,
                      Params p) {
    ITEM;
    if (p.v[5] == 1) short_taps(1, o, a, at, w, p, i);
    else if (p.v[5] == 2) short_taps(2, o, a, at, w, p, i);
    else short_taps(4, o, a, at, w, p, i);
}

// The same with 1 or 2 taps for results of whole vectors: an item gives two rows of four outputs side by
// side. Integrated GPUs, where the time goes in writing, take a sixth less.
#define WEIGH(v, by, add) FLOAT4(FMA(by, v.x, add.x), FMA(by, v.y, add.y), FMA(by, v.z, add.z), FMA(by, v.w, add.w))
INLINE void short_wide(const int K, GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* at,
                       GLOBAL const float4* w, Params p, idx i) {
    idx oh = p.v[1], ow = p.v[2], across = ow / 4, down = oh / 2;
    idx x = i % across * 4, y = i / across % down * 2, plane = i / across / down;
    a += plane * p.v[3] * p.v[4];
    o += (plane * oh + y) * ow + x;
    float factor = AS_FLOAT(p.v[8]);
    float4 none = FLOAT4(0.0f, 0.0f, 0.0f, 0.0f), line[2], wx[4];
    idx first[4];
    UNROLL for (int e = 0; e < 4; e++) {
        first[e] = at[oh + x + e];
        wx[e] = w[oh + x + e];
    }
    line[0] = line[1] = none;
    idx next = at[y];
    UNROLL for (int q = 0; q < 2; q++) {
        idx top = at[y + q];
        if (next < top || next > top + K) next = top;
        while (next < top + K) {
            line[0] = line[1];
            float s[4];
            UNROLL for (int e = 0; e < 4; e++) {
                s[e] = 0.0f;
                if (next < p.v[3]) {
                    GLOBAL const float* r = a + next * p.v[4] + first[e];
                    TAKE(wx[e].x, r[0], s[e]);
                    if (K > 1) TAKE(wx[e].y, r[1], s[e]);
                }
            }
            line[1] = FLOAT4(s[0], s[1], s[2], s[3]);
            next++;
        }
        float4 wy = w[y + q], s = none;
        if (wy.x != 0.0f) s = WEIGH(line[2 - K], wy.x, s);
        if (K > 1 && wy.y != 0.0f) s = WEIGH(line[1], wy.y, s);
        *(GLOBAL float4*)(o + q * ow) = FLOAT4(s.x * factor, s.y * factor, s.z * factor, s.w * factor);
    }
}
KERNEL resample_four(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* at, GLOBAL const float4* w,
                     Params p) {
    ITEM;
    if (p.v[5] == 1) short_wide(1, o, a, at, w, p, i);
    else short_wide(2, o, a, at, w, p, i);
}

// ==== depth_forward
// Convolution by channels with stride and dilation 1. An item gives ROWS outputs, one above the
// other, which share most of what they read.
// v: 0 items, 1 c, 2 h, 3 w, 4 kh, 5 kw, 6 top, 7 left, 8 lh, 9 lw, 10 blocks of rows, 11 whether the
// kernel is turned around.
#define ROWS 8
KERNEL depth_forward(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* w, Params p) {
    ITEM;
    idx h = p.v[2], wd = p.v[3], kh = p.v[4], kw = p.v[5], lh = p.v[8], lw = p.v[9];
    idx x = i % lw, y = i / lw % p.v[10] * ROWS, plane = i / lw / p.v[10];
    a += plane * h * wd;
    w += plane % p.v[1] * (kh * kw);
    float acc[ROWS];
    UNROLL for (int q = 0; q < ROWS; q++) acc[q] = 0.0f;
    for (idx v = 0; v < kw; v++) {
        idx xx = x + v - p.v[7];
        float tap[ROWS];
        UNROLL for (int q = 0; q < ROWS; q++) tap[q] = 0.0f;
        for (idx r = 0; r < kh + ROWS - 1; r++) {
            idx yy = y + r - p.v[6];
            float e = yy < h && xx < wd ? a[yy * wd + xx] : 0.0f;
            UNROLL for (int q = ROWS - 1; q > 0; q--) tap[q] = tap[q - 1];
            if (r < kh) tap[0] = w[p.v[11] ? kh * kw - 1 - (r * kw + v) : r * kw + v];
            // Output q takes this row with tap r - q, if there is one.
            UNROLL for (int q = 0; q < ROWS; q++)
                if (r - q < kh) acc[q] = FMA(e, tap[q], acc[q]);
        }
    }
    o += (plane * lh + y) * lw + x;
    UNROLL for (int q = 0; q < ROWS; q++)
        if (y + q < lh) o[q * lw] = acc[q];
}

// ==== depth_weight
// The gradient of its kernels of at most 8 rows. A group gives a column of taps of one channel from up
// to GROUP columns of outputs, going down each one with the last 8 values of the image in registers.
// v: as before, 10 parts, 12 images. o: [c, kh, kw, parts].
KERNEL depth_weight(GLOBAL float* o, GLOBAL const float* g, GLOBAL const float* a, Params p) {
    SHARED float r[8 * GROUP];
    idx t = LOCAL_ID, h = p.v[2], w = p.v[3], kh = p.v[4], kw = p.v[5], lh = p.v[8], lw = p.v[9];
    idx part = GROUP_ID % p.v[10], v = GROUP_ID / p.v[10] % kw, c = GROUP_ID / p.v[10] / kw;
    idx col = part * GROUP + t, img = col / lw, x = col % lw + v - p.v[7];
    float acc[8], ring[8];
    UNROLL for (int e = 0; e < 8; e++) acc[e] = 0.0f;
    if (img < p.v[12]) {
        a += (img * p.v[1] + c) * h * w + x;
        g += (img * p.v[1] + c) * lh * lw + col % lw;
        bool in = x < w;
        UNROLL for (int e = 0; e < 7; e++) {
            idx y = e - p.v[6];
            ring[e + 1] = in && y < h ? a[y * w] : 0.0f;
        }
        for (idx l = 0; l < lh; l++) {
            idx y = l + 7 - p.v[6];
            UNROLL for (int e = 0; e < 7; e++) ring[e] = ring[e + 1];
            ring[7] = in && y < h ? a[y * w] : 0.0f;
            float d = g[l * lw];
            UNROLL for (int e = 0; e < 8; e++) acc[e] = FMA(d, ring[e], acc[e]);
        }
    }
    UNROLL for (int e = 0; e < 8; e++) r[e * GROUP + t] = acc[e];
    SYNC;
    // Runs of 16, and then their sums.
    if (t < GROUP / 2) {
        float s = r[t * 16];
        UNROLL for (int e = 1; e < 16; e++) s += r[t * 16 + e];
        r[t * 16] = s;
    }
    SYNC;
    if (t < kh) {
        float s = r[t * GROUP];
        for (int e = 16; e < GROUP; e += 16) s += r[t * GROUP + e];
        o[((c * kh + t) * kw + v) * p.v[10] + part] = s;
    }
}

// ==== conv_grouped
// A convolution of few channels, or in groups of few, whose products would leave a tile mostly empty. A
// work group computes SIDE x SIDE places of outputs of one of them, from a piece of the image and the
// taps in shared memory: these are four outputs at a time. An item has four places next to each other of
// four outputs, since loading the taps for each place took most of the time.
// v: 1 tiles across, 2 down, 3 groups, 4 channels of one, 5 its outputs, 6 h, 7 w, 8 kh, 9 kw, 10 stride
// down, 11 across, 12 dilation down, 13 across, 14 top, 15 left, 16 lh, 17 lw, 18 whether the taps are
// turned around, 19 outputs over 4 of a work group, 20 rows of the piece, 21 columns, 22 work groups for
// all the outputs.
#define GROUPED_IMAGE 6144
#define GROUPED_TAPS 1024
KERNEL conv_grouped(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* w, Params p) {
    SHARED float xs[GROUPED_IMAGE];
    SHARED float4 ws[GROUPED_TAPS];
    idx t = LOCAL_ID, z = GROUP_ID, cg = p.v[4], og = p.v[5], h = p.v[6], wd = p.v[7], kh = p.v[8], kw = p.v[9];
    idx taps = kh * kw, lh = p.v[16], lw = p.v[17], back = p.v[18], rows = p.v[20], cols = p.v[21];
    idx x0 = z % p.v[1] * SIDE, y0 = z / p.v[1] % p.v[2] * SIDE;
    z /= p.v[1] * p.v[2];
    idx start = z % p.v[22] * p.v[19] * 4;
    z /= p.v[22];
    idx g = z % p.v[3];
    for (idx e = t; e < p.v[19] * cg * taps; e += GROUP) {
        idx tap = back ? taps - 1 - e % taps : e % taps, c = e / taps % cg, first = start + e / taps / cg * 4;
        float q[4];
        UNROLL for (int j = 0; j < 4; j++) {
            idx to = first + j, one = back ? (g * cg + c) * og + to : (g * og + to) * cg + c;
            q[j] = to < og ? w[one * taps + tap] : 0.0f;
        }
        ws[e] = FLOAT4(q[0], q[1], q[2], q[3]);
    }
    a += z * cg * h * wd;
    idx top = y0 * p.v[10] - p.v[14], left = x0 * p.v[11] - p.v[15];
    for (idx e = t; e < cg * rows * cols; e += GROUP) {
        idx y = top + e / cols % rows, x = left + e % cols;
        xs[e] = y < h && x < wd ? a[(e / cols / rows * h + y) * wd + x] : 0.0f;
    }
    SYNC;
    idx quad = t % (SIDE / 4) * 4, row = t / (SIDE / 4) % SIDE;
    idx ly = y0 + row, lx = x0 + quad;
    if (ly >= lh || lx >= lw) return;
    o += (z * og * lh + ly) * lw + lx;
    idx step = p.v[11], far = p.v[13], down = p.v[12] * cols, slide = step == 1 && far == 1;
    LOCAL const float* own = xs + row * p.v[10] * cols + quad * step;
    for (idx b = t / (SIDE * SIDE / 4); b < p.v[19]; b += 4) {
        // By place and by output.
        float s[4][4];
        UNROLL for (int e = 0; e < 16; e++) s[e / 4][e % 4] = 0.0f;
        LOCAL const float4* taken = ws + b * cg * taps;
        for (idx c = 0; c < cg; c++) {
            LOCAL const float* line = own + c * rows * cols;
            for (idx u = 0; u < kh; u++, line += down) {
                float x0 = 0.0f, x1 = line[0], x2 = line[step], x3 = line[2 * step];
                for (idx v = 0; v < kw; v++) {
                    LOCAL const float* at = line + v * far;
                    if (slide) {
                        // The places of this tap are those of the one before and another one.
                        x0 = x1; x1 = x2; x2 = x3; x3 = at[3];
                    } else {
                        x0 = at[0]; x1 = at[step]; x2 = at[2 * step]; x3 = at[3 * step];
                    }
                    float4 k = *taken++;
                    s[0][0] = FMA(x0, k.x, s[0][0]); s[0][1] = FMA(x0, k.y, s[0][1]);
                    s[0][2] = FMA(x0, k.z, s[0][2]); s[0][3] = FMA(x0, k.w, s[0][3]);
                    s[1][0] = FMA(x1, k.x, s[1][0]); s[1][1] = FMA(x1, k.y, s[1][1]);
                    s[1][2] = FMA(x1, k.z, s[1][2]); s[1][3] = FMA(x1, k.w, s[1][3]);
                    s[2][0] = FMA(x2, k.x, s[2][0]); s[2][1] = FMA(x2, k.y, s[2][1]);
                    s[2][2] = FMA(x2, k.z, s[2][2]); s[2][3] = FMA(x2, k.w, s[2][3]);
                    s[3][0] = FMA(x3, k.x, s[3][0]); s[3][1] = FMA(x3, k.y, s[3][1]);
                    s[3][2] = FMA(x3, k.z, s[3][2]); s[3][3] = FMA(x3, k.w, s[3][3]);
                }
            }
        }
        UNROLL for (int j = 0; j < 4; j++) {
            idx first = start + b * 4 + j;
            if (first < og) {
                GLOBAL float* to = o + first * lh * lw;
                to[0] = s[0][j];
                if (lx + 1 < lw) to[1] = s[1][j];
                if (lx + 2 < lw) to[2] = s[2][j];
                if (lx + 3 < lw) to[3] = s[3][j];
            }
        }
    }
}

// ==== conv_rows
// Rows of N values with zeros up to ROW: v: 0 len, 1 n, 2 row.
KERNEL conv_rows(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx j = i % p.v[2];
    o[i] = j < p.v[1] ? a[i / p.v[2] * p.v[1] + j] : 0.0f;
}

// ==== conv_fold
// Windows [planes, kh * kw, outputs] added where they lie in the image.
// v: 0 len, 1 h, 2 w, 3 kh, 4 kw, 5 stride down, 6 across, 7 top, 8 left, 9 lh, 10 lw, 11 outputs with
// their padding.
KERNEL conv_fold(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx w = p.v[2], kw = p.v[4], sh = p.v[5], sw = p.v[6], lw = p.v[10], row = p.v[11];
    idx x = i % w + p.v[8], y = i / w % p.v[1] + p.v[7];
    a += i / w / p.v[1] * p.v[3] * kw * row;
    float sum = 0.0f;
    for (idx u = y % sh; u < p.v[3] && u <= y; u += sh) {
        idx ly = (y - u) / sh;
        if (ly >= p.v[9]) continue;
        for (idx v = x % sw; v < kw && v <= x; v += sw) {
            idx lx = (x - v) / sw;
            if (lx < lw) sum += a[(u * kw + v) * row + ly * lw + lx];
        }
    }
    o[i] = sum;
}

// ==== pool_scatter
// The gradient of max pooling with windows that do not overlap, one per item.
// v: 0 len, 1 h, 2 w, 3 kh, 4 kw, 5 stride, 6 lh, 7 lw
KERNEL pool_scatter(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* m, GLOBAL const float* g, Params p) {
    ITEM;
    idx at = (i / p.v[7] / p.v[6] * p.v[1] + i / p.v[7] % p.v[6] * p.v[5]) * p.v[2] + i % p.v[7] * p.v[5];
    idx n = p.v[3] * p.v[4], w = p.v[2], kw = p.v[4];
    float top = m[i], ties = 0.0f;
    a += at;
    o += at;
    for (idx e = 0; e < n; e++)
        if (a[e / kw * w + e % kw] == top) ties += 1.0f;
    float share = ties > 0.0f ? g[i] / ties : 0.0f;
    for (idx e = 0; e < n; e++) o[e / kw * w + e % kw] = a[e / kw * w + e % kw] == top ? share : 0.0f;
}

// ==== product_dense44
// C = A B with every operand in rows next to each other: A [z, k, m], B [z, k, n], C [z, n, m].
// v: 0 m, 1 k, 2 n, 3 tiles across, 4 down, 5 second size of z, 6 of k, 7 A: z1, 8 z2, 9 k1, 10 k2,
// 11 B: z1, 12 row, 13 C: z1, 14 z2, 15 row. Rows and strides are multiples of 4, and the values up
// to the next multiple are read and written too. The tiles are those of `product` in kernels.c.
#ifdef __OPENCL_VERSION__
#define LOAD4(p) vload4(0, p)
#define STORE4(v, p) vstore4(v, 0, p)
#define BOUNDS
#else
#define LOAD4(p) (*(const float4*)(p))
#define STORE4(v, p) *(float4*)(p) = v
#define BOUNDS __launch_bounds__(GROUP, 2)
#endif
#ifdef __HIP__
#define BK 8
#else
#define BK 16
#endif
#define SPAN (8 * SIDE + 4)
#define MAX_LOADS ((8 * SIDE * BK / 4 + GROUP - 1) / GROUP)
// Whether an item has the vector q of a slab: with small tiles there are fewer than items.
#define HAS(q, B) (B * BK / 4 % GROUP == 0 || q < B * BK / 4)
// Not a variable: choosing between it and an element would take its address, in slow memory.
#define NOTHING FLOAT4(0.0f, 0.0f, 0.0f, 0.0f)
#define DENSE_FETCH(slab) { \
        UNROLL for (int e = 0; e < LA; e++) { \
            idx q = t + e * GROUP, l = (slab) * BK + q / (BM / 4); \
            va[e] = HAS(q, BM) && l < k && i0 + q % (BM / 4) * 4 < m ? *(GLOBAL const float4*)(a + l / k2 * p.v[9] + l % k2 * p.v[10] + q % (BM / 4) * 4) : NOTHING; \
        } \
        UNROLL for (int e = 0; e < LB; e++) { \
            idx q = t + e * GROUP, l = (slab) * BK + q / (BN / 4); \
            vb[e] = HAS(q, BN) && l < k && j0 + q % (BN / 4) * 4 < n ? *(GLOBAL const float4*)(b + l * p.v[12] + q % (BN / 4) * 4) : NOTHING; \
        } \
    }
#define DENSE_STORE(buf) { \
        UNROLL for (int e = 0; e < LA; e++) { \
            idx q = t + e * GROUP; \
            if (HAS(q, BM)) STORE4(va[e], as + ((buf) * BK + q / (BM / 4)) * SPAN + q % (BM / 4) * 4); \
        } \
        UNROLL for (int e = 0; e < LB; e++) { \
            idx q = t + e * GROUP; \
            if (HAS(q, BN)) STORE4(vb[e], bs + ((buf) * BK + q / (BN / 4)) * SPAN + q % (BN / 4) * 4); \
        } \
    }
INLINE void product_dense(const int TM, const int TN, GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b,
                          Params p, LOCAL float* as, LOCAL float* bs) {
    const int BM = SIDE * TM, BN = SIDE * TN;
    const int LA = (BM * BK / 4 + GROUP - 1) / GROUP, LB = (BN * BK / 4 + GROUP - 1) / GROUP;
    idx m = p.v[0], k = p.v[1], n = p.v[2], gx = p.v[3], gy = p.v[4], z2 = p.v[5], k2 = p.v[6];
    idx g = GROUP_ID, t = LOCAL_ID, w = t / 32, z = g / (gx * gy), i0 = g / gx % gy * BM, j0 = g % gx * BN;
    idx tx = w % (SIDE / 8) * 8 + t % 8, ty = w / (SIDE / 8) * 4 + t % 32 / 8;
    a += z / z2 * p.v[7] + z % z2 * p.v[8] + i0;
    b += z / z2 * p.v[11] + j0;
    o += z / z2 * p.v[13] + z % z2 * p.v[14];
    float acc[64];
    float4 va[MAX_LOADS], vb[MAX_LOADS];
    UNROLL for (int e = 0; e < 64; e++) acc[e] = 0.0f;
    idx slabs = (k + BK - 1) / BK;
    // The columns that a tile has past the end are zeros: after the last row there may be no memory.
    DENSE_FETCH(0)
    DENSE_STORE(0)
    SYNC;
    for (idx s = 0; s < slabs; s++) {
        idx cur = s & 1;
        bool more = s + 1 < slabs;
        if (more) DENSE_FETCH(s + 1)
        LOCAL const float* ta = as + cur * BK * SPAN + ty * 4;
        LOCAL const float* tb = bs + cur * BK * SPAN + tx * 4;
        UNROLL for (int kk = 0; kk < BK; kk++) {
            float x[8], y[8];
            UNROLL for (int q = 0; q < TM / 4; q++) {
                float4 v = LOAD4(ta + kk * SPAN + q * SIDE * 4);
                x[q * 4] = v.x; x[q * 4 + 1] = v.y; x[q * 4 + 2] = v.z; x[q * 4 + 3] = v.w;
            }
            UNROLL for (int q = 0; q < TN / 4; q++) {
                float4 v = LOAD4(tb + kk * SPAN + q * SIDE * 4);
                y[q * 4] = v.x; y[q * 4 + 1] = v.y; y[q * 4 + 2] = v.z; y[q * 4 + 3] = v.w;
            }
            UNROLL for (int r = 0; r < TM; r++)
                UNROLL for (int c = 0; c < TN; c++) acc[c * TM + r] = FMA(x[r], y[c], acc[c * TM + r]);
        }
        if (more) DENSE_STORE(cur ^ 1)
        SYNC;
    }
    UNROLL for (int c = 0; c < TN; c++) {
        idx j = j0 + (c / 4 * SIDE + tx) * 4 + c % 4;
        UNROLL for (int r = 0; r < TM; r += 4) {
            idx i = i0 + (r / 4 * SIDE + ty) * 4;
            if (j < n && i < m)
                *(GLOBAL float4*)(o + j * p.v[15] + i) =
                    FLOAT4(acc[c * TM + r], acc[c * TM + r + 1], acc[c * TM + r + 2], acc[c * TM + r + 3]);
        }
    }
}
#define DENSE(name, TM, TN) \
KERNEL BOUNDS name(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) { \
    SHARED float as[2 * BK * SPAN] __attribute__((aligned(16))); \
    SHARED float bs[2 * BK * SPAN] __attribute__((aligned(16))); \
    product_dense(TM, TN, o, a, b, p, as, bs); \
}
DENSE(product_dense44, 4, 4)
DENSE(product_dense48, 4, 8)
DENSE(product_dense84, 8, 4)
DENSE(product_dense88, 8, 8)

// ==== product_narrow
// C = A B^T with at most 4 columns, for which a tile of `product` would be mostly empty. An item has
// 8 rows and reads what it needs straight from memory. The parameters and grids are those of
// `product`: v: 0 m, 1 k, 2 n, 3 groups per z, 8 A: offset, z, rows, along k, 20 B, 32 C: rows,
// columns, offset, z.
#define KT 256
FN idx grid(idx i, idx s1, idx s2, idx t0, idx t1, idx t2) {
    idx i2 = i % s2;
    i /= s2;
    return i / s1 * t0 + i % s1 * t1 + i2 * t2;
}
#define GRID(i, at) grid(i, p.v[at], p.v[at + 1], p.v[at + 2], p.v[at + 3], p.v[at + 4])
KERNEL product_narrow(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    SHARED idx ka[KT];
    SHARED idx kb[KT];
    idx m = p.v[0], k = p.v[1], n = p.v[2], z = GROUP_ID / p.v[3], t = LOCAL_ID;
    idx first = GROUP_ID % p.v[3] * (8 * GROUP) + t;
    a += p.v[8] + z * p.v[9];
    b += p.v[20] + z * p.v[21];
    o += p.v[42] + z * p.v[43];
    idx oa[8], ob[4];
    float acc[32];
    UNROLL for (int e = 0; e < 8; e++) oa[e] = GRID(first + e * GROUP < m ? first + e * GROUP : m - 1, 10);
    UNROLL for (int e = 0; e < 4; e++) ob[e] = GRID((idx)e < n ? (idx)e : n - 1, 22);
    UNROLL for (int e = 0; e < 32; e++) acc[e] = 0.0f;
    for (idx from = 0; from < k; from += KT) {
        for (idx j = t; j < KT; j += GROUP) {
            ka[j] = from + j < k ? GRID(from + j, 15) : 0;
            kb[j] = from + j < k ? GRID(from + j, 27) : 0;
        }
        SYNC;
        idx count = k - from < KT ? k - from : KT;
        for (idx l = 0; l < count; l++) {
            idx at = ka[l], bt = kb[l];
            float x[8], y[4];
            UNROLL for (int e = 0; e < 8; e++) x[e] = a[oa[e] + at];
            UNROLL for (int e = 0; e < 4; e++) y[e] = b[ob[e] + bt];
            UNROLL for (int e = 0; e < 32; e++) acc[e] = FMA(x[e / 4], y[e % 4], acc[e]);
        }
        SYNC;
    }
    UNROLL for (int e = 0; e < 8; e++) {
        idx i = first + e * GROUP;
        if (i >= m) break;
        i = GRID(i, 32);
        UNROLL for (int c = 0; c < 4; c++)
            if ((idx)c < n) o[i + GRID((idx)c, 37)] = acc[e * 4 + c];
    }
}

// ==== conv_rgb
// One vertical strip per item. Lanes share all filter addresses, which lets HIP
// use scalar loads. Keep the column loop rolled: unrolling spills on gfx1150.
#define FCOUNT 8
#define PIX 4
KERNEL conv_rgb(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* w, Params p) {
    idx h = p.v[1], wd = p.v[2], lh = p.v[3], lw = p.v[4], filters = p.v[5];
    idx z = GROUP_ID / p.v[6], i = GROUP_ID % p.v[6] * GROUP + LOCAL_ID;
    idx n = z / (filters / FCOUNT), first = z % (filters / FCOUNT) * FCOUNT;
    idx x = i % lw, y = i / lw * PIX;
    if (y >= lh) return;
    a += n * 3 * h * wd;
    w += first * 147;
    float s[FCOUNT][PIX] = {{0}};
    for (idx c = 0; c < 3; c++) {
        for (int v = 0; v < 7; v++) {
            idx col = x * 2 + v - p.v[9];
            float line[2 * PIX + 5];
            UNROLL for (int u = 0; u < 2 * PIX + 5; u++) {
                idx r = y * 2 + u - p.v[8];
                line[u] = r < h && col < wd ? a[(c * h + r) * wd + col] : 0.0f;
            }
            UNROLL for (int k = 0; k < FCOUNT; k++) {
                UNROLL for (int u = 0; u < 7; u++) {
                    float f = w[k * 147 + c * 49 + u * 7 + v];
                    UNROLL for (int j = 0; j < PIX; j++) s[k][j] = FMA(line[2 * j + u], f, s[k][j]);
                }
            }
        }
    }
    UNROLL for (int j = 0; j < PIX; j++) {
        if (y + j < lh) {
            UNROLL for (int k = 0; k < FCOUNT; k++) o[((n * filters + first + k) * lh + y + j) * lw + x] = s[k][j];
        }
    }
}
#undef FCOUNT
#undef PIX

// ==== conv_strips
// 3x3 in groups of N channels and as many outputs. An item computes four rows of all the outputs of a
// group from the same piece of the image, and a work group reads a single set of filters. With the
// kernels turned around it is the gradient of the image. They are kernels apart: a direction chosen
// while running took twice the time.
// v: 1 h, 2 w, 3 lh, 4 lw, 6 work groups of a plane, 7 groups, 8 top, 9 left.
#define STRIP 4
#define TAP_ON(N, c, k, t) (k * N + c) * 9 + t
#define TAP_BACK(N, c, k, t) (c * N + k) * 9 + 8 - t
#define STRIPS(name, N, TAP) \
    KERNEL name(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* w, Params p) { \
        idx h = p.v[1], wd = p.v[2], lh = p.v[3], lw = p.v[4]; \
        idx z = GROUP_ID / p.v[6], i = GROUP_ID % p.v[6] * GROUP + LOCAL_ID; \
        idx y = i / lw * STRIP, x = i % lw; \
        if (y >= lh) return; \
        a += z * N * h * wd; \
        w += z % p.v[7] * N * N * 9; \
        float s[N][STRIP] = {{0}}; \
        for (idx c = 0; c < N; c++) { \
            float tile[STRIP + 2][3]; \
            UNROLL for (int u = 0; u < STRIP + 2; u++) { \
                idx r = y + u - p.v[8]; \
                UNROLL for (int v = 0; v < 3; v++) { \
                    idx col = x + v - p.v[9]; \
                    tile[u][v] = r < h && col < wd ? a[(c * h + r) * wd + col] : 0.0f; \
                } \
            } \
            UNROLL for (int k = 0; k < N; k++) { \
                UNROLL for (int t = 0; t < 9; t++) { \
                    float f = w[TAP(N, c, k, t)]; \
                    UNROLL for (int j = 0; j < STRIP; j++) s[k][j] = FMA(tile[j + t / 3][t % 3], f, s[k][j]); \
                } \
            } \
        } \
        UNROLL for (int j = 0; j < STRIP; j++) { \
            if (y + j < lh) { \
                UNROLL for (int k = 0; k < N; k++) o[((z * N + k) * lh + y + j) * lw + x] = s[k][j]; \
            } \
        } \
    }
STRIPS(conv_four, 4, TAP_ON)
STRIPS(conv_eight, 8, TAP_ON)
STRIPS(conv_sixteen, 16, TAP_ON)
STRIPS(conv_four_back, 4, TAP_BACK)
STRIPS(conv_eight_back, 8, TAP_BACK)
STRIPS(conv_sixteen_back, 16, TAP_BACK)
#undef STRIP
