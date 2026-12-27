// Kernels of whole layers, compiled together with kernels.c, whose macros they use.

// ---- Normalization ----
//
// v: rows, n, chunk, parts, eps, channels, inner, flags (1: there is a scale, 2: a shift, 4: rows, parts and channels
// are whole vectors of 4). Rows of n
// values are cut into `parts` chunks, one group each. The scale and shift of element e of the whole
// tensor are those of channel e / inner % channels.

#define SCALED(e, y) scaled(y, e, w, b, p.v[5], p.v[6], p.v[7])
FN float scaled(float y, idx e, GLOBAL const float* w, GLOBAL const float* b, idx channels, idx inner, idx flags) {
    if ((flags & 3) == 0) return y;
    idx c = e / inner % channels;
    if (flags & 1) y *= w[c];
    return flags & 2 ? y + b[c] : y;
}

// Values of a row that an item keeps, instead of reading them again. All the loads are on their way before the
// first sum.
#define ROW_HELD 4
#define HOLD(x, a, n) \
    float x[ROW_HELD]; \
    UNROLL for (int e = 0; e < ROW_HELD; e++) x[e] = LOCAL_ID + e * GROUP < (n) ? (a)[LOCAL_ID + e * GROUP] : 0.0f;
// `body` for the value v of each place j of the item in a row held in x.
#define EACH_HELD(x, a, n, body) \
    UNROLL for (int e = 0; e < ROW_HELD; e++) { \
        idx j = LOCAL_ID + e * GROUP; \
        if (j < (n)) { float v = x[e]; body; } \
    } \
    for (idx j = LOCAL_ID + ROW_HELD * GROUP; j < (n); j += GROUP) { float v = (a)[j]; body; }

// (x - mean) / sqrt(var + eps), scaled. With one chunk per row its moments are computed here, and otherwise they come in
// `stats`: the variances of all rows, and then the means.
KERNEL norm_apply(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* stats, GLOBAL const float* w,
                  GLOBAL const float* b, Params p) {
    SHARED float r[GROUP];
    idx g = GROUP_ID, t = LOCAL_ID, n = p.v[1], size = p.v[2], parts = p.v[3], row = g / parts;
    a += row * n;
    if (parts == 1) {
        HOLD(x, a, n)
        float s = 0.0f;
        EACH_HELD(x, a, n, s += v)
        float mean = group_reduce(r, s, 0) / (float)n;
        s = 0.0f;
        EACH_HELD(x, a, n, { float d = v - mean; s = FMA(d, d, s); })
        float scale = 1.0f / F(sqrt)(group_reduce(r, s, 0) / (float)n + AS_FLOAT(p.v[4]));
        EACH_HELD(x, a, n, o[row * n + j] = SCALED(row * n + j, (v - mean) * scale))
        return;
    }
    idx first = g % parts * size, last = first + size < n ? first + size : n;
    float mean = stats[p.v[0] + row], scale = 1.0f / F(sqrt)(stats[row] + AS_FLOAT(p.v[4]));
    if (p.v[7] & 4) {
        // Finding the channel takes two divisions, once for four values.
        o += row * n;
        for (idx j = first + 4 * t; j < last; j += 4 * GROUP) {
            float4 v = *(GLOBAL const float4*)(a + j);
            idx c = (row * n + j) / p.v[6] % p.v[5];
            v.x = (v.x - mean) * scale; v.y = (v.y - mean) * scale; v.z = (v.z - mean) * scale; v.w = (v.w - mean) * scale;
            if (p.v[7] & 1) { float s = w[c]; v.x *= s; v.y *= s; v.z *= s; v.w *= s; }
            if (p.v[7] & 2) { float s = b[c]; v.x += s; v.y += s; v.z += s; v.w += s; }
            *(GLOBAL float4*)(o + j) = v;
        }
        return;
    }
    for (idx j = first + t; j < last; j += GROUP) o[row * n + j] = SCALED(row * n + j, (a[j] - mean) * scale);
}

// The same with one item per row, for short rows.
KERNEL norm_short(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* w, GLOBAL const float* b, Params p) {
    ITEM;
    idx n = p.v[1], at = i * n;
    float mean = 0.0f, sq = 0.0f;
    for (idx j = 0; j < n; j++) mean += a[at + j];
    mean /= (float)n;
    for (idx j = 0; j < n; j++) {
        float d = a[at + j] - mean;
        sq = FMA(d, d, sq);
    }
    float scale = 1.0f / F(sqrt)(sq / (float)n + AS_FLOAT(p.v[4]));
    for (idx j = 0; j < n; j++) o[at + j] = SCALED(at + j, (a[at + j] - mean) * scale);
}

// ---- Convolution ----

// v: len, H, W, h, w, top, left. Planes of h x w placed at (top, left) of planes of H x W: zeros
// around them, or cut where top or left is negative.
KERNEL pad2d(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx line = i / p.v[2], y = line % p.v[1] - p.v[5], x = i % p.v[2] - p.v[6];
    // Before the start wraps around to a large number.
    o[i] = y < p.v[3] && x < p.v[4] ? a[(line / p.v[1] * p.v[3] + y) * p.v[4] + x] : 0.0f;
}

// v: len, size. Every run of `size` values backwards: both axes of a kernel at once.
KERNEL flip_runs(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx k = i % p.v[1];
    o[i] = a[i - k + p.v[1] - 1 - k];
}

// Depthwise convolution. v: len, c, then as `fold`: size (2..5), kernel (5..8), stride (8..11),
// dilation (11..14) and windows (14..17).
KERNEL depthwise(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* w, Params p) {
    ITEM;
    idx l2 = i % p.v[16], l1 = i / p.v[16] % p.v[15], rest = i / p.v[16] / p.v[15];
    idx l0 = rest % p.v[14], plane = rest / p.v[14];
    idx k0 = p.v[5], k1 = p.v[6], k2 = p.v[7];
    w += plane % p.v[1] * (k0 * k1 * k2);
    a += ((plane * p.v[2] + l0 * p.v[8]) * p.v[3] + l1 * p.v[9]) * p.v[4] + l2 * p.v[10];
    float acc = 0.0f;
    for (idx u = 0; u < k0; u++)
        for (idx v = 0; v < k1; v++) {
            GLOBAL const float* line = a + (u * p.v[11] * p.v[3] + v * p.v[12]) * p.v[4];
            for (idx t = 0; t < k2; t++) acc = FMA(line[t * p.v[13]], w[(u * k1 + v) * k2 + t], acc);
        }
    o[i] = acc;
}

// Its gradient for the image: `fold` with the products made on the way.
KERNEL depthwise_input(GLOBAL float* o, GLOBAL const float* g, GLOBAL const float* w, Params p) {
    ITEM;
    idx z = i % p.v[4], x = i / p.v[4] % p.v[3], rest = i / p.v[4] / p.v[3];
    idx y = rest % p.v[2], plane = rest / p.v[2];
    idx k0 = p.v[5], k1 = p.v[6], k2 = p.v[7];
    w += plane % p.v[1] * (k0 * k1 * k2);
    float acc = 0.0f;
    for (idx u = 0; u < k0 && u * p.v[11] <= y; u++) {
        idx dy = y - u * p.v[11];
        if (dy % p.v[8] != 0 || dy / p.v[8] >= p.v[14]) continue;
        for (idx v = 0; v < k1 && v * p.v[12] <= x; v++) {
            idx dx = x - v * p.v[12];
            if (dx % p.v[9] != 0 || dx / p.v[9] >= p.v[15]) continue;
            GLOBAL const float* line = g + ((plane * p.v[14] + dy / p.v[8]) * p.v[15] + dx / p.v[9]) * p.v[16];
            for (idx t = 0; t < k2 && t * p.v[13] <= z; t++) {
                idx dz = z - t * p.v[13];
                if (dz % p.v[10] != 0 || dz / p.v[10] >= p.v[16]) continue;
                acc = FMA(line[dz / p.v[10]], w[(u * k1 + v) * k2 + t], acc);
            }
        }
    }
    o[i] = acc;
}

// And for the kernels. The windows of all images are cut into v[17] parts of v[18], to be summed
// afterwards: [c, parts, taps]. v[19]: images.
KERNEL depthwise_weight(GLOBAL float* o, GLOBAL const float* g, GLOBAL const float* a, Params p) {
    ITEM;
    idx k1 = p.v[6], k2 = p.v[7], taps = p.v[5] * k1 * k2, tap = i % taps, part = i / taps % p.v[17];
    idx c = i / taps / p.v[17], per = p.v[14] * p.v[15] * p.v[16];
    idx from = (tap / k2 / k1 * p.v[11] * p.v[3] + tap / k2 % k1 * p.v[12]) * p.v[4] + tap % k2 * p.v[13];
    idx last = (part + 1) * p.v[18] < p.v[19] * per ? (part + 1) * p.v[18] : p.v[19] * per;
    float acc = 0.0f;
    for (idx l = part * p.v[18]; l < last; l++) {
        idx plane = l / per * p.v[1] + c, win = l % per;
        idx l2 = win % p.v[16], l1 = win / p.v[16] % p.v[15], l0 = win / p.v[16] / p.v[15];
        idx at = ((plane * p.v[2] + l0 * p.v[8]) * p.v[3] + l1 * p.v[9]) * p.v[4] + l2 * p.v[10] + from;
        acc = FMA(g[plane * per + win], a[at], acc);
    }
    o[i] = acc;
}

// ---- Winograd convolution ----
//
// F(4x4, 3x3): 4x4 outputs from 6x6 pixels with 36 products instead of 144. It is the product of
// polynomials through their values at 0, 3/4, -3/4, 3/2, -3/2 and infinity: with the usual 0, 1, -1,
// 2, -2 the error is several times larger. The divisors of the interpolation go with the kernel, so
// that the factors of the other two transforms are exact.

// Six pixels, `s` apart.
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
// Six products to four outputs.
#define WINO_OUT(v, at, s) { \
        float a1 = v[at + s] + v[at + 2 * s], b1 = v[at + s] - v[at + 2 * s]; \
        float a2 = v[at + 3 * s] + v[at + 4 * s], b2 = v[at + 3 * s] - v[at + 4 * s]; \
        v[at] += a1 + a2; \
        v[at + s] = FMA(0.75f, b1, 1.5f * b2); \
        v[at + 2 * s] = FMA(0.5625f, a1, 2.25f * a2); \
        v[at + 3 * s] = FMA(0.421875f, b1, FMA(3.375f, b2, v[at + 5 * s])); \
    }
// Three weights at the six points, over the divisors.
#define WINO_AT(g0, g1, g2, r) { \
        float even = FMA(0.5625f, g2, g0), odd = 0.75f * g1; \
        r[0] = g0 * (64.0f / 81.0f); \
        r[1] = (even + odd) * (-128.0f / 243.0f); \
        r[2] = (even - odd) * (-128.0f / 243.0f); \
        even = FMA(2.25f, g2, g0); \
        odd = 1.5f * g1; \
        r[3] = (even + odd) * (32.0f / 243.0f); \
        r[4] = (even - odd) * (32.0f / 243.0f); \
        r[5] = g2; \
    }

// v: len, channels, first tile, tiles, tiles down, tiles across, h, w, padding. Some tiles, counted
// over all images, to [36, channels, tiles].
KERNEL wino_image(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx tile = p.v[2] + i % p.v[3], area = p.v[4] * p.v[5], h = p.v[6], w = p.v[7];
    // Before the start wraps around to a large number.
    idx y = tile % area / p.v[5] * 4 - p.v[8], x = tile % p.v[5] * 4 - p.v[8];
    a += (tile / area * p.v[1] + i / p.v[3]) * h * w;
    float v[36];
    UNROLL for (int r = 0; r < 6; r++)
        UNROLL for (int c = 0; c < 6; c++) v[r * 6 + c] = y + r < h && x + c < w ? a[(y + r) * w + x + c] : 0.0f;
    UNROLL for (int e = 0; e < 6; e++) WINO_IN(v, e, 6)
    UNROLL for (int e = 0; e < 6; e++) WINO_IN(v, e * 6, 1)
    UNROLL for (int e = 0; e < 36; e++) o[e * p.v[0] + i] = v[e];
}

// v: len (out * in), in, stride of out, stride of in, whether kernels are turned around. Kernels of
// 3x3 to [36, out, in].
KERNEL wino_kernel(GLOBAL float* o, GLOBAL const float* w, Params p) {
    ITEM;
    w += i / p.v[1] * p.v[2] + i % p.v[1] * p.v[3];
    float g[9], m[3][6], r[6];
    UNROLL for (int e = 0; e < 9; e++) g[e] = w[p.v[4] ? 8 - e : e];
    UNROLL for (int e = 0; e < 3; e++) WINO_AT(g[3 * e], g[3 * e + 1], g[3 * e + 2], m[e])
    UNROLL for (int c = 0; c < 6; c++) {
        WINO_AT(m[0][c], m[1][c], m[2][c], r)
        UNROLL for (int e = 0; e < 6; e++) o[(e * 6 + c) * p.v[0] + i] = r[e];
    }
}

// v: as `wino_image`, for the result. Products [36, channels, tiles] back to images.
KERNEL wino_result(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx tile = p.v[2] + i % p.v[3], area = p.v[4] * p.v[5], h = p.v[6], w = p.v[7];
    idx y = tile % area / p.v[5] * 4, x = tile % p.v[5] * 4;
    o += (tile / area * p.v[1] + i / p.v[3]) * h * w;
    float v[36];
    UNROLL for (int e = 0; e < 36; e++) v[e] = a[e * p.v[0] + i];
    UNROLL for (int e = 0; e < 6; e++) WINO_OUT(v, e, 6)
    UNROLL for (int e = 0; e < 4; e++) WINO_OUT(v, e * 6, 1)
    UNROLL for (int r = 0; r < 4; r++)
        UNROLL for (int c = 0; c < 4; c++)
            if (y + r < h && x + c < w) o[(y + r) * w + x + c] = v[r * 6 + c];
}

// ---- Pooling ----
//
// v: len, h, w, kh, kw, stride, lh, lw

KERNEL max_pool(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx x = i % p.v[7] * p.v[5], y = i / p.v[7] % p.v[6] * p.v[5], plane = i / p.v[7] / p.v[6];
    a += (plane * p.v[1] + y) * p.v[2] + x;
    float m = a[0];
    for (idx u = 0; u < p.v[3]; u++)
        for (idx v = 0; v < p.v[4]; v++) {
            float e = a[u * p.v[2] + v];
            m = e > m || e != e ? e : m;
        }
    o[i] = m;
}

// The gradient of every window over how many elements tie for its maximum.
KERNEL pool_share(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* m, GLOBAL const float* g, Params p) {
    ITEM;
    idx x = i % p.v[7] * p.v[5], y = i / p.v[7] % p.v[6] * p.v[5], plane = i / p.v[7] / p.v[6];
    a += (plane * p.v[1] + y) * p.v[2] + x;
    float ties = 0.0f;
    for (idx u = 0; u < p.v[3]; u++)
        for (idx v = 0; v < p.v[4]; v++)
            if (a[u * p.v[2] + v] == m[i]) ties += 1.0f;
    o[i] = ties > 0.0f ? g[i] / ties : 0.0f;
}

// What every element gets from the windows whose maximum it is.
KERNEL pool_spread(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* m, GLOBAL const float* share,
                   Params p) {
    ITEM;
    idx x = i % p.v[2], y = i / p.v[2] % p.v[1], plane = i / p.v[2] / p.v[1], s = p.v[5];
    float acc = 0.0f;
    // Windows start at multiples of the stride, the last of them at or before the element.
    for (idx l = y / s + 1; l-- > 0 && y - l * s < p.v[3];) {
        if (l >= p.v[6]) continue;
        for (idx k = x / s + 1; k-- > 0 && x - k * s < p.v[4];) {
            if (k >= p.v[7]) continue;
            idx at = (plane * p.v[6] + l) * p.v[7] + k;
            if (a[i] == m[at]) acc += share[at];
        }
    }
    o[i] = acc;
}

// ---- LSTM ----

// v: len, hidden, whether there is a peephole. One step from the gates [batch, 4 * hidden] and the
// state c to rows of the new h and then the new c. An item computes one of either.
KERNEL lstm_cell(GLOBAL float* o, GLOBAL const float* z, GLOBAL const float* c, GLOBAL const float* w, Params p) {
    ITEM;
    idx n = p.v[1], row = i / (2 * n), j = i % n;
    float old = c[row * n + j], w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    if (p.v[2]) {
        w0 = w[j];
        w1 = w[n + j];
        w2 = w[2 * n + j];
    }
    z += row * 4 * n + j;
    float in = 1.0f / (1.0f + F(exp)(-(z[0] + w0 * old))), keep = 1.0f / (1.0f + F(exp)(-(z[n] + w1 * old)));
    float now = keep * old + in * F(tanh)(z[2 * n]);
    o[i] = i % (2 * n) < n ? F(tanh)(now) / (1.0f + F(exp)(-(z[3 * n] + w2 * now))) : now;
}

// v: len, hidden, len of a direction. The weights [4 * hidden, hidden] of each direction as
// [columns / 4, 4 * hidden, 4], filled up with zeros: items next to each other then read values next to each other, four at a time.
KERNEL lstm_weights(GLOBAL float* o, GLOBAL const float* w, Params p) {
    ITEM;
    idx n = p.v[1], rows = 4 * n, d = i / p.v[2], e = i % p.v[2], j = e / 4 / rows * 4 + e % 4;
    o[i] = j < n ? w[(d * rows + e / 4 % rows) * n + j] : 0.0f;
}
#define DOT4(u, v, acc) FMA(u.x, v.x, FMA(u.y, v.y, FMA(u.z, v.z, FMA(u.w, v.w, acc))))

// Rows of gates that a group of the next kernel computes, by 4 items each, and their units.
#define STEP_ROWS (GROUP / 4)
#define STEP_UNITS (GROUP / 16)

// v: as `lstm`, without the number of steps. One step, with groups over sequences and units, for
// layers with too many weights for a single group. The arguments are those of `lstm`; of the
// states it updates only c, since h is the output of the step before.
KERNEL lstm_step(GLOBAL float* o, GLOBAL const float* z, GLOBAL const float* w, Params p) {
    SHARED float r[GROUP];
    idx t = LOCAL_ID, time = p.v[1], n = p.v[2], per = (n + STEP_UNITS - 1) / STEP_UNITS;
    idx b = GROUP_ID / per, row = t % STEP_ROWS, lane = t / STEP_ROWS;
    idx unit = GROUP_ID % per * STEP_UNITS + row % STEP_UNITS, q = row / STEP_UNITS * n + unit;
    idx step = p.v[3], back = p.v[5] ^ (b / p.v[6]), at = back ? time - 1 - step : step;
    GLOBAL const float* h = o + (step == 0 ? p.v[0] * time + b : b * time + (back ? at + 1 : at - 1)) * n;
    w += b / p.v[6] * p.v[7];
    float acc = 0.0f;
    if (unit < n) {
        for (idx j = 4 * lane; j < n; j += 16) {
            float4 x = *(GLOBAL const float4*)(w + (j * n + q) * 4), y;
            y.x = h[j];
            y.y = j + 1 < n ? h[j + 1] : 0.0f;
            y.z = j + 2 < n ? h[j + 2] : 0.0f;
            y.w = j + 3 < n ? h[j + 3] : 0.0f;
            acc = DOT4(x, y, acc);
        }
    }
    r[t] = acc;
    SYNC;
    if (lane == 0 && unit < n) {
        acc = r[t] + r[t + STEP_ROWS] + (r[t + 2 * STEP_ROWS] + r[t + 3 * STEP_ROWS]);
        acc += z[(b * time + at) * 4 * n + q];
        r[t] = acc;
    }
    SYNC;
    if (t < STEP_UNITS && unit < n) {
        GLOBAL float* c = o + (p.v[0] * (time + 1) + b) * n + unit;
        float in = 1.0f / (1.0f + F(exp)(-r[t])), keep = 1.0f / (1.0f + F(exp)(-r[t + STEP_UNITS]));
        float now = keep * *c + in * F(tanh)(r[t + 2 * STEP_UNITS]);
        *c = now;
        o[(b * time + at) * n + unit] = F(tanh)(now) / (1.0f + F(exp)(-r[t + 3 * STEP_UNITS]));
    }
}

// Largest hidden size of the next kernel, whose states live in local memory.
#define LSTM_MAX 256
#define LSTM_OWN (LSTM_MAX / GROUP)

// v: sequences, time, hidden, first step, steps, whether time runs backwards, sequences per
// direction, weights per direction. The second direction runs the other way. One group runs a whole
// sequence, since a launch per step costs more than the step. z [sequences, time, 4 * hidden] holds the
// products with the input, w the recurrent weights as `lstm_weights` lays them out. o has the outputs [sequences, time, hidden], then the
// states h and c [sequences, hidden], which are read at the start and written at the end.
KERNEL lstm(GLOBAL float* o, GLOBAL const float* z, GLOBAL const float* w, Params p) {
    SHARED float h[LSTM_MAX] __attribute__((aligned(16)));
    SHARED float gates[4 * LSTM_MAX];
    idx g = GROUP_ID, t = LOCAL_ID, time = p.v[1], n = p.v[2];
    GLOBAL float* hs = o + (p.v[0] * time + g) * n;
    GLOBAL float* cs = hs + p.v[0] * n;
    float c[LSTM_OWN];
    UNROLL for (idx e = 0; e < LSTM_OWN; e++) {
        idx j = t + e * GROUP;
        c[e] = j < n ? cs[j] : 0.0f;
        h[j] = j < n ? hs[j] : 0.0f;
    }
    SYNC;
    z += g * time * 4 * n;
    o += g * time * n;
    w += g / p.v[6] * p.v[7];
    idx back = p.v[5] ^ (g / p.v[6]);
    for (idx step = p.v[3]; step < p.v[3] + p.v[4]; step++) {
        idx at = back ? time - 1 - step : step;
        for (idx r = t; r < 4 * n; r += GROUP) {
            float acc = z[at * 4 * n + r];
            // Four blocks on their way at a time: one by one, the item waits for each.
            for (idx j = 0; j < n; j += 16) {
                float4 x[4];
                UNROLL for (idx e = 0; e < 4; e++)
                    if (j + 4 * e < n) x[e] = *(GLOBAL const float4*)(w + ((j + 4 * e) * n + r) * 4);
                UNROLL for (idx e = 0; e < 4; e++)
                    if (j + 4 * e < n) {
                        float4 y = LOAD4(h + j + 4 * e);
                        acc = DOT4(x[e], y, acc);
                    }
            }
            gates[r] = acc;
        }
        SYNC;
        UNROLL for (idx e = 0; e < LSTM_OWN; e++) {
            idx j = t + e * GROUP;
            if (j < n) {
                float in = 1.0f / (1.0f + F(exp)(-gates[j])), keep = 1.0f / (1.0f + F(exp)(-gates[n + j]));
                c[e] = keep * c[e] + in * F(tanh)(gates[2 * n + j]);
                float y = F(tanh)(c[e]) / (1.0f + F(exp)(-gates[3 * n + j]));
                h[j] = y;
                o[at * n + j] = y;
            }
        }
        SYNC;
    }
    UNROLL for (idx e = 0; e < LSTM_OWN; e++) {
        idx j = t + e * GROUP;
        if (j < n) {
            hs[j] = h[j];
            cs[j] = c[e];
        }
    }
}

// ---- Sorting ----
//
// Keys and where they were, in lines of n. A group sorts, or writes when merging, BLOCK of them in
// local memory; lines start a block of their own.

#define BLOCK (4 * GROUP)
// Equal keys keep their order.
#define BEFORE(k1, o1, k2, o2) ((k1) < (k2) || ((k1) == (k2) && (o1) < (o2)))

// v: n. Sorts every block, with a bitonic network.
KERNEL sort_blocks(GLOBAL int* ok, GLOBAL idx* oo, GLOBAL const int* keys, Params p) {
    SHARED int k[BLOCK];
    SHARED idx o[BLOCK];
    idx t = LOCAL_ID, n = p.v[0], per = (n + BLOCK - 1) / BLOCK, line = GROUP_ID / per * n;
    idx first = GROUP_ID % per * BLOCK, count = n - first < BLOCK ? n - first : BLOCK, size = 1;
    while (size < count) size *= 2;
    // What fills the network up to a power of two ends after everything else.
    for (idx i = t; i < size; i += GROUP) {
        k[i] = i < count ? keys[line + first + i] : 0x7FFFFFFF;
        o[i] = i < count ? first + i : NONE;
    }
    SYNC;
    for (idx run = 2; run <= size; run *= 2) {
        for (idx j = run / 2; j > 0; j /= 2) {
            for (idx c = t; c < size / 2; c += GROUP) {
                idx x = c / j * j * 2 + c % j, y = x + j;
                int kx = k[x], ky = k[y];
                idx ox = o[x], oy = o[y];
                bool sorted = BEFORE(kx, ox, ky, oy), up = (x & run) == 0;
                if (sorted != up) {
                    k[x] = ky;
                    k[y] = kx;
                    o[x] = oy;
                    o[y] = ox;
                }
            }
            SYNC;
        }
    }
    for (idx i = t; i < count; i += GROUP) {
        ok[line + first + i] = k[i];
        oo[line + first + i] = o[i];
    }
}

// How many of the first d of the merge of a[0..na] and b[0..nb] come from a.
#define SPLIT(lo, d, a, na, b, nb) { \
        idx hi_ = (d) < (na) ? (d) : (na); \
        lo = (d) > (nb) ? (d) - (nb) : 0; \
        while (lo < hi_) { \
            idx m_ = (lo + hi_) / 2; \
            if ((a)[m_] <= (b)[(d) - 1 - m_]) lo = m_ + 1; else hi_ = m_; \
        } \
    }

// v: n, w. Merges sorted runs of w, a multiple of BLOCK, in pairs. A group bisects for the two pieces
// that make its block and merges them in local memory.
KERNEL merge_blocks(GLOBAL int* ok, GLOBAL idx* oo, GLOBAL const int* keys, GLOBAL const idx* order, Params p) {
    SHARED int k[BLOCK];
    SHARED idx o[BLOCK];
    SHARED idx cut[2];
    idx t = LOCAL_ID, n = p.v[0], w = p.v[1], per = (n + BLOCK - 1) / BLOCK, line = GROUP_ID / per * n;
    idx first = GROUP_ID % per * BLOCK, count = n - first < BLOCK ? n - first : BLOCK;
    idx start = first / (2 * w) * (2 * w), mid = start + w < n ? start + w : n, end = mid + w < n ? mid + w : n;
    keys += line;
    order += line;
    if (t < 2) {
        idx d = first - start + t * count, lo;
        SPLIT(lo, d, keys + start, mid - start, keys + mid, end - mid)
        cut[t] = lo;
    }
    SYNC;
    idx a0 = start + cut[0], na = cut[1] - cut[0], b0 = mid + (first - start - cut[0]);
    for (idx i = t; i < count; i += GROUP) {
        idx from = i < na ? a0 + i : b0 + (i - na);
        k[i] = keys[from];
        o[i] = order[from];
    }
    SYNC;
    if (4 * t >= count) return;
    idx x, d = 4 * t;
    SPLIT(x, d, k, na, k + na, count - na)
    idx y = na + d - x;
    ok += line + first;
    oo += line + first;
    UNROLL for (idx e = 0; e < 4; e++) {
        if (d + e < count) {
            bool from_a = x < na && (y >= count || k[x] <= k[y]);
            idx from = from_a ? x : y;
            ok[d + e] = k[from];
            oo[d + e] = o[from];
            if (from_a) x++; else y++;
        }
    }
}

// ---- Gated delta rule ----

// v: items, heads, time, dk, dv. An item runs all the steps of one column of the state of a head: the
// columns do not depend on each other. q and k [heads, time, dk], x the values [heads, time, dv],
// decay and gain [heads, time]. o has the outputs [heads, time, dv] and then the state
// [heads, dk, dv], which starts as s0. DELTA rows are on their way from memory at a time.
#define DELTA 8
KERNEL gated_delta(GLOBAL float* o, GLOBAL const float* q, GLOBAL const float* k, GLOBAL const float* x,
                   GLOBAL const float* decay, GLOBAL const float* gain, GLOBAL const float* s0, Params p) {
    ITEM;
    idx time = p.v[2], n = p.v[3], w = p.v[4], h = i / w, j = i % w;
    GLOBAL float* s = o + (p.v[1] * time + h * n) * w + j;
    s0 += h * n * w + j;
    o += h * time * w + j;
    x += h * time * w + j;
    q += h * time * n;
    k += h * time * n;
    for (idx e = 0; e < n; e++) s[e * w] = s0[e * w];
    for (idx t = 0; t < time; t++) {
        float a[DELTA], b[DELTA], c[DELTA], keep = decay[h * time + t], old = 0.0f, y = 0.0f;
        for (idx e = 0; e < n; e += DELTA) {
            UNROLL for (idx u = 0; u < DELTA; u++) {
                a[u] = e + u < n ? s[(e + u) * w] : 0.0f;
                b[u] = e + u < n ? k[e + u] : 0.0f;
            }
            UNROLL for (idx u = 0; u < DELTA; u++) old = FMA(b[u], a[u], old);
        }
        old = (x[t * w] - keep * old) * gain[h * time + t];
        for (idx e = 0; e < n; e += DELTA) {
            UNROLL for (idx u = 0; u < DELTA; u++) {
                a[u] = e + u < n ? s[(e + u) * w] : 0.0f;
                b[u] = e + u < n ? k[e + u] : 0.0f;
                c[u] = e + u < n ? q[e + u] : 0.0f;
            }
            UNROLL for (idx u = 0; u < DELTA; u++) {
                a[u] = FMA(b[u], old, keep * a[u]);
                y = FMA(c[u], a[u], y);
                if (e + u < n) s[(e + u) * w] = a[u];
            }
        }
        o[t * w] = y;
        q += n;
        k += n;
    }
}
