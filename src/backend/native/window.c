FN int window_nan(float x) { return (AS_BITS(x) & 0x7fffffffu) > 0x7f800000u; }

// Where the largest value of every window is in its plane, the first of those that tie; NaN is larger
// than anything. Padding does not take part. PARAM: 0 h, 1 w, 2 kernel down, 3 across, 4 stride down,
// 5 across, 6 dilation down, 7 across, 8 padding above, 9 to the left, 10 windows down, 11 across.
FN idx window_best(GLOBAL const float *a, Params p, idx i, float *value) {
    idx h = PARAM(0), w = PARAM(1), lh = PARAM(10), lw = PARAM(11);
    // Before the image they wrap around to large numbers.
    idx y0 = i / lw % lh * PARAM(4) - PARAM(8), x0 = i % lw * PARAM(5) - PARAM(9);
    idx at = 0, found = 0;
    float m = 0;
    a += i / lw / lh * h * w;
    for (idx u = 0; u < PARAM(2); ++u) {
        idx y = y0 + u * PARAM(6);
        if (y >= h) continue;
        for (idx v = 0; v < PARAM(3); ++v) {
            idx x = x0 + v * PARAM(7);
            if (x >= w) continue;
            float e = a[y * w + x];
            if (!found || e > m || (window_nan(e) && !window_nan(m))) {
                m = e;
                at = y * w + x;
                found = 1;
            }
        }
    }
    *value = m;
    return at;
}
KERNEL window_arg(GLOBAL idx *o, GLOBAL const float *a, Params p) {
    ITEM;
    float m;
    o[i] = window_best(a, p, i, &m);
}
KERNEL window_max(GLOBAL float *o, GLOBAL const float *a, Params p) {
    ITEM;
    float m;
    window_best(a, p, i, &m);
    o[i] = m;
}
// Both at once.
KERNEL window_peak(GLOBAL float *o, GLOBAL idx *at, GLOBAL const float *a, Params p) {
    ITEM;
    float m;
    at[i] = window_best(a, p, i, &m);
    o[i] = m;
}

// The values v at their places `at` of lines of PARAM(1), of which each has PARAM(0). `seen` has a bit
// for every place and one more word, which is not 0 after two values on the same one.
#ifdef __OPENCL_VERSION__
#define WINDOW_OR(at, x) atomic_or(at, x)
#define WINDOW_MAX(at, x) atomic_max(at, x)
#else
#define WINDOW_OR(at, x) atomicOr(at, x)
#define WINDOW_MAX(at, x) atomicMax(at, x)
#endif
FN idx window_land_at(idx at, Params p, idx i) {
    int k = (int)at < 0 ? 0 : (int)at;
    return i / PARAM(0) * PARAM(1) + ((idx)k < PARAM(1) ? (idx)k : PARAM(1) - 1);
}
KERNEL window_unpool(GLOBAL idx *o, GLOBAL idx *seen, GLOBAL const idx *at, GLOBAL const idx *v, Params p) {
    ITEM;
    idx k = window_land_at(at[i], p, i), bit = 1u << k % 32;
    o[k] = v[i];
    if (WINDOW_OR(seen + k / 32, bit) & bit) seen[PARAM(2)] = 1;
}
// For places that repeat: one more than the last value of each, and then those values.
KERNEL window_last(GLOBAL idx *o, GLOBAL const idx *at, Params p) {
    ITEM;
    WINDOW_MAX(o + window_land_at(at[i], p, i), i + 1);
}
KERNEL window_follow(GLOBAL idx *o, GLOBAL const idx *v, Params p) {
    ITEM;
    if (o[i] != 0) o[i] = v[o[i] - 1];
}

// The plane a, h by w, read bilinearly at row y and column x. Outside, and at points that are not finite,
// it is 0.
FN float window_between(GLOBAL const float *a, idx h, idx w, float y, float x) {
    float sum = 0;
    if (y > -1 && y < (float)h && x > -1 && x < (float)w) {
        int y0 = (int)y, x0 = (int)x;
        if ((float)y0 > y) --y0;
        if ((float)x0 > x) --x0;
        float ty = y - (float)y0, tx = x - (float)x0;
        int up = y0 >= 0, down = y0 + 1 < (int)h, left = x0 >= 0, right = x0 + 1 < (int)w;
        // As numbers without a sign the sums wrap around and come out right.
        idx at = (idx)y0 * w + (idx)x0;
        if (up && left) sum += a[at] * ((1 - ty) * (1 - tx));
        if (up && right) sum += a[at + 1] * ((1 - ty) * tx);
        if (down && left) sum += a[at + w] * (ty * (1 - tx));
        if (down && right) sum += a[at + w + 1] * (ty * tx);
    }
    return sum;
}

// a, of [images, PARAM(2), h, w], read bilinearly at the PARAM(3) points (b, d) of its image, which are
// rows and columns: [images, PARAM(2), PARAM(3)]. PARAM: 0 h, 1 w.
KERNEL window_sample(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const float *d, Params p) {
    ITEM;
    idx h = PARAM(0), w = PARAM(1), c = PARAM(2), n = PARAM(3), q = i / n / c * n + i % n;
    o[i] = window_between(a + i / n * h * w, h, w, b[q], d[q]);
}

// The same times a weight for each point.
KERNEL window_weighed(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const float *d,
                      GLOBAL const float *m, Params p) {
    ITEM;
    idx h = PARAM(0), w = PARAM(1), c = PARAM(2), n = PARAM(3), q = i / n / c * n + i % n;
    o[i] = window_between(a + i / n * h * w, h, w, b[q], d[q]) * m[q];
}

// Where a coordinate from -1 to 1 falls among `size` elements: on the centres of the edge ones at the
// ends with `align`, otherwise on their outer edges.
FN float window_place(float g, float size, idx align) {
    return align ? (g + 1) * ((size - 1) * 0.5f) : (g + 1) * (size * 0.5f) - 0.5f;
}

FN float window_clip(float v, float least, float most) { return v < least ? least : v > most ? most : v; }

// The coordinate (pad 1) of the nearest element, or (2) mirrored at the edges. NaN stays. Beyond 2^22
// there is nothing left to mirror, and below it these products are exact, joined with a sum or not.
FN float window_pad(float v, float size, idx pad, idx align) {
    if (pad == 0) return v;
    if (pad == 2) {
        float least = align ? 0.0f : -0.5f, span = align ? size - 1 : size;
        if (span <= 0) return window_clip(v, 0.0f, 0.0f);
        float far = F(fabs)(window_clip(v, -4194304.0f, 4194304.0f) - least);
        float flips = F(floor)(far / span), extra = far - flips * span;
        v = F(floor)(flips * 0.5f) * 2 == flips ? extra + least : span - extra + least;
    }
    return window_clip(v, 0.0f, size - 1);
}

FN int window_finite(float x) { return (AS_BITS(x) & 0x7fffffffu) < 0x7f800000u; }

// a, of [images, PARAM(2), h, w], read at the PARAM(3) points of its image in b, [images, PARAM(3), 2],
// which are columns and rows from -1 to 1. PARAM: 0 h, 1 w, 4 one more than: 1 for bilinear and not the
// nearest, 2 times the padding, 6 with aligned corners.
KERNEL window_grid(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, Params p) {
    ITEM;
    idx h = PARAM(0), w = PARAM(1), c = PARAM(2), n = PARAM(3), how = PARAM(4) - 1;
    idx pad = how / 2 % 3, align = how / 6, q = i / n / c * n + i % n;
    float y = window_pad(window_place(b[2 * q + 1], (float)h, align), (float)h, pad, align);
    float x = window_pad(window_place(b[2 * q], (float)w, align), (float)w, pad, align);
    a += i / n * h * w;
    if (how % 2) {
        o[i] = window_between(a, h, w, y, x);
        return;
    }
    y = F(rint)(y);
    x = F(rint)(x);
    int in = y >= 0 && y < (float)h && x >= 0 && x < (float)w;
    o[i] = in ? a[(idx)y * w + (idx)x] : 0;
}

// Inverse map of window_grid: stable grouping of rows keeps the sum deterministic.
// Invalid samples share a sentinel row which window_untap never visits.
KERNEL window_taps(GLOBAL idx *o, GLOBAL const float *a, Params p) {
    ITEM;
    idx h = PARAM(0), w = PARAM(1), count = PARAM(2), points = PARAM(3), how = PARAM(4) - 1;
    idx pad = how / 2 % 3, align = how / 6, linear = how % 2, q = i % count, tap = i / count;
    float y = window_pad(window_place(a[2 * q + 1], (float)h, align), (float)h, pad, align);
    float x = window_pad(window_place(a[2 * q], (float)w, align), (float)w, pad, align);
    float fy = linear ? F(floor)(y) : F(rint)(y), fx = linear ? F(floor)(x) : F(rint)(x);
    float yy = fy + (float)(tap / 2), xx = fx + (float)(tap % 2);
    idx row = count / points * h * w;
    float share = 0;
    if (yy >= 0 && yy < (float)h && xx >= 0 && xx < (float)w) {
        row = (q / points * h + (idx)yy) * w + (idx)xx;
        float ty = y - fy, tx = x - fx;
        share = linear ? (tap / 2 ? ty : 1 - ty) * (tap % 2 ? tx : 1 - tx) : 1;
    }
    o[i] = PARAM(5) == 2 ? AS_BITS(share) : row;
}

// Native group_rows stores rows + 1 starts followed by tap indices. Read the
// sample gradient in NCHW directly rather than materializing four copies.
KERNEL window_untap(GLOBAL float *o, GLOBAL const float *g, GLOBAL const idx *groups,
                    GLOBAL const float *shares, Params p) {
    ITEM;
    idx area = PARAM(0), channels = PARAM(1), points = PARAM(2);
    idx plane = i / area, row = plane / channels * area + i % area;
    float sum = 0;
    for (idx j = groups[row]; j < groups[row + 1]; ++j) {
        idx tap = groups[PARAM(4) + 1 + j];
        sum += g[plane * points + tap % points] * shares[tap];
    }
    o[i] = sum;
}

#define WINDOW_NONE 0xFFFFFFFFu
FN idx window_tap(float v, float size, idx pad, idx align) {
    v = window_pad(v, size, pad, align);
    return v >= 0 && v < size ? (idx)v : WINDOW_NONE;
}
FN float window_near(float t) { return ((1.25f * t - 2.25f) * t) * t + 1; }
FN float window_far(float t) { return ((-0.75f * t + 3.75f) * t - 6) * t + 3; }
FN float window_part(GLOBAL const float *a, idx at, float weight) {
    return at == WINDOW_NONE ? 0 : a[at] * weight;
}

// window_grid with the cubic convolution of Keys over 4 elements per axis, each of them padded.
KERNEL window_cubic(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, Params p) {
    ITEM;
    idx h = PARAM(0), w = PARAM(1), c = PARAM(2), n = PARAM(3), how = PARAM(4) - 1;
    idx pad = how / 2 % 3, align = how / 6, q = i / n / c * n + i % n;
    float y = window_place(b[2 * q + 1], (float)h, align), x = window_place(b[2 * q], (float)w, align), sum = 0;
    if (window_finite(y) && window_finite(x)) {
        float top = F(floor)(y), left = F(floor)(x), ty = y - top, tx = x - left;
        a += i / n * h * w;
        idx x0 = window_tap(left - 1, (float)w, pad, align), x1 = window_tap(left, (float)w, pad, align);
        idx x2 = window_tap(left + 1, (float)w, pad, align), x3 = window_tap(left + 2, (float)w, pad, align);
        float w0 = window_far(tx + 1), w1 = window_near(tx), w2 = window_near(1 - tx), w3 = window_far(2 - tx);
        for (idx u = 0; u < 4; ++u) {
            idx row = window_tap(top + ((float)u - 1), (float)h, pad, align);
            float weight = u == 0 ? window_far(ty + 1) : u == 1 ? window_near(ty) : u == 2 ? window_near(1 - ty) : window_far(2 - ty);
            if (row == WINDOW_NONE) continue;
            GLOBAL const float *line = a + row * w;
            sum += weight * (window_part(line, x0, w0) + window_part(line, x1, w1) + window_part(line, x2, w2) + window_part(line, x3, w3));
        }
    }
    o[i] = sum;
}

// The points of window_grid that the transforms a, [images, 2, 3], give to an image of PARAM(0) by
// PARAM(1): [images, down, across, 2]. PARAM: 2 is 2 with aligned corners, or else 1.
KERNEL window_affine(GLOBAL float *o, GLOBAL const float *a, Params p) {
    ITEM;
    idx h = PARAM(0), w = PARAM(1), k = i / 2, col = k % w, line = k / w, row = line % h, less = PARAM(2) - 1;
    float x = w < 2 ? 0 : (float)((int)(2 * col) - (int)(w - 1)) / (float)(w - less);
    float y = h < 2 ? 0 : (float)((int)(2 * row) - (int)(h - 1)) / (float)(h - less);
    a += line / h * 6 + i % 2 * 3;
    o[i] = a[0] * x + a[1] * y + a[2];
}

// The average of the samples of every bin of the boxes: [boxes, c, down, across] of a, [images, c, h, w].
// b has for each box its image, samples of a bin down and across, and as floats the first row and
// column and the height and width of a bin. PARAM: 0 images, 1 c, 2 h, 3 w, 4 bins down, 5 across, 6 the
// most samples along an axis.
KERNEL window_boxes(GLOBAL float *o, GLOBAL const float *a, GLOBAL const idx *b, Params p) {
    ITEM;
    idx c = PARAM(1), h = PARAM(2), w = PARAM(3), ph = PARAM(4), pw = PARAM(5), most = PARAM(6);
    idx bin = i % (ph * pw), ch = i / (ph * pw) % c;
    b += i / (ph * pw) / c * 7;
    idx image = b[0] < PARAM(0) ? b[0] : 0, gh = b[1] < most ? b[1] : most, gw = b[2] < most ? b[2] : most;
    float top = AS_FLOAT(b[3]), left = AS_FLOAT(b[4]), bh = AS_FLOAT(b[5]), bw = AS_FLOAT(b[6]), sum = 0;
    a += (image * c + ch) * h * w;
    for (idx u = 0; u < gh; ++u) {
        float y = top + (float)(bin / pw) * bh + ((float)u + 0.5f) * bh / (float)gh;
        if (!(y >= -1 && y <= (float)h)) continue;
        if (y < 0) y = 0;
        idx y0 = (idx)y, dy = w;
        float ty = y - (float)y0;
        if (y0 >= h - 1) { y0 = h - 1; dy = 0; ty = 0; }
        for (idx v = 0; v < gw; ++v) {
            float x = left + (float)(bin % pw) * bw + ((float)v + 0.5f) * bw / (float)gw;
            if (!(x >= -1 && x <= (float)w)) continue;
            if (x < 0) x = 0;
            idx x0 = (idx)x, dx = 1;
            float tx = x - (float)x0;
            if (x0 >= w - 1) { x0 = w - 1; dx = 0; tx = 0; }
            idx at = y0 * w + x0;
            sum += a[at] * ((1 - ty) * (1 - tx)) + a[at + dx] * ((1 - ty) * tx)
                 + a[at + dy] * (ty * (1 - tx)) + a[at + dy + dx] * (ty * tx);
        }
    }
    o[i] = sum / (float)(gh * gw > 0 ? gh * gw : 1);
}

// Value a[i] - PARAM(0) of b, or 0 where there is none.
KERNEL window_land(GLOBAL idx *o, GLOBAL const idx *a, GLOBAL const idx *b, Params p) {
    ITEM;
    idx k = a[i] - PARAM(0);
    o[i] = a[i] >= PARAM(0) && k < PARAM(1) ? b[k] : 0;
}
