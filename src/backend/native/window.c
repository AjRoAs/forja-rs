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
