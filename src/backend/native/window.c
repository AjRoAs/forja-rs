FN int window_nan(float x) { return (AS_BITS(x) & 0x7fffffffu) > 0x7f800000u; }

// Where the largest value of every window is in its plane, the first of those that tie; NaN is larger
// than anything. Padding does not take part. PARAM: 0 h, 1 w, 2 kernel down, 3 across, 4 stride down,
// 5 across, 6 dilation down, 7 across, 8 padding above, 9 to the left, 10 windows down, 11 across.
KERNEL window_arg(GLOBAL idx *o, GLOBAL const float *a, Params p) {
    ITEM;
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
    o[i] = at;
}

// a, of [images, PARAM(2), h, w], read bilinearly at the PARAM(3) points (b, d) of its image, which are
// rows and columns: [images, PARAM(2), PARAM(3)]. Outside, and at points that are not finite, it is 0.
// PARAM: 0 h, 1 w.
KERNEL window_sample(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const float *d, Params p) {
    ITEM;
    idx h = PARAM(0), w = PARAM(1), c = PARAM(2), n = PARAM(3), q = i / n / c * n + i % n;
    float y = b[q], x = d[q], sum = 0;
    if (y > -1 && y < (float)h && x > -1 && x < (float)w) {
        int y0 = (int)y, x0 = (int)x;
        if ((float)y0 > y) --y0;
        if ((float)x0 > x) --x0;
        float ty = y - (float)y0, tx = x - (float)x0;
        int up = y0 >= 0, down = y0 + 1 < (int)h, left = x0 >= 0, right = x0 + 1 < (int)w;
        // As numbers without a sign the sums wrap around and come out right.
        idx at = i / n * h * w + (idx)y0 * w + (idx)x0;
        if (up && left) sum += a[at] * ((1 - ty) * (1 - tx));
        if (up && right) sum += a[at + 1] * ((1 - ty) * tx);
        if (down && left) sum += a[at + w] * (ty * (1 - tx));
        if (down && right) sum += a[at + w + 1] * (ty * tx);
    }
    o[i] = sum;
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
