// Activations of several tensors and their gradients, each in one pass: what backend/activations.rs launches.
#ifdef __OPENCL_VERSION__
#define AC_SHARED __local
#define AC_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define AC_SHARED __shared__
#define AC_SYNC __syncthreads()
#endif
#define AC_UNROLL _Pragma("unroll")
// Values of a row that an item keeps in registers, so that they are read once.
#define AC_KEPT 4

// e^-|x| and what the sigmoid of x is over 1 + e^-|x|.
FN float ac_sigmoid(float x) {
    float e = F(exp)(-F(fabs)(x));
    return (x > 0.0f ? 1.0f : e) / (1.0f + e);
}

// g times the slope at x of a function of x and y, which broadcast to g.
// Parameters: function, rank, and from 7 on 8 sizes, 8 strides of x and 8 of y.
KERNEL act_three(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, GLOBAL const float* c, Params p) {
    ITEM;
    idx rank = PARAM(1), ib = 0, ic = 0;
    if (rank > 1) {
        OFFSET(ib, i, 0)
        OFFSET(ic, i, 1)
    } else {
        ib = i * p.v[16];
        ic = i * p.v[24];
    }
    float x = b[ib], y = c[ic];
    o[i] = a[i] * (PARAM(0) ? ac_sigmoid(x - y) : x > 0.0f ? 1.0f : y);
}

// a between the numbers b and c. NaN stays, also that of a bound.
KERNEL act_clamp(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, GLOBAL const float* c, Params p) {
    ITEM;
    float x = a[i], lo = b[0], hi = c[0];
    float y = x > lo || x != x ? x : lo;
    o[i] = y < hi || y != y ? y : hi;
}
// Its gradient at b between c and d from that of the result, a.
KERNEL act_clamp_slope(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, GLOBAL const float* c,
                       GLOBAL const float* d, Params p) {
    ITEM;
    float x = b[i];
    o[i] = a[i] * (c[0] < x && x < d[0] ? 1.0f : 0.0f);
}

// The gradient of the first half of an axis of b by the sigmoid of the second, from that of the result, a.
// Parameters: half, size of the axis, elements after it.
KERNEL act_glu_slope(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    ITEM;
    idx half_ = PARAM(0), n = PARAM(1), inner = PARAM(2);
    idx r = i % inner, line = i / inner, j = line % n, first = line / n;
    if (j >= 2 * half_) {
        o[i] = 0.0f;
        return;
    }
    idx k = j % half_;
    float g = a[(first * half_ + k) * inner + r], y = b[(first * n + half_ + k) * inner + r];
    if (j < half_) {
        o[i] = g * ac_sigmoid(y);
        return;
    }
    float e = F(exp)(-F(fabs)(y)), s = 1.0f / (1.0f + e);
    o[i] = g * (b[(first * n + k) * inner + r] * (e * s * s));
}

// e^x / (1 + sum e^x) along the middle axis of [outer, n, inner], an item for each line: a softmax with a 0
// more, which is where the maximum and the count of maxima start. As softmax_cols of kernels.c.
// Parameters: lines, n, inner.
KERNEL act_lines(GLOBAL float* o, GLOBAL const float* a, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, n = PARAM(1), inner = PARAM(2);
    if (i >= PARAM(0)) return;
    idx at = i / inner * n * inner + i % inner;
    a += at;
    o += at;
    float m = 0.0f, s = 0.0f, ties = 1.0f;
    for (idx j = 0; j < n; j++) {
        float v = a[j * inner];
        int up = v > m;
        float e = F(exp)(up ? m - v : v - m);
        if (up) {
            s = (s + ties) * e;
            ties = 1.0f;
            m = v;
        } else if (v == m) ties += 1.0f;
        else s += e;
    }
    float scale = 1.0f / (s + ties);
    for (idx j = 0; j < n; j++) o[j * inner] = F(exp)(a[j * inner] - m) * scale;
}

// Joins v over the group: the sum, or the largest with op.
#define AC_JOIN(x, y, op) ((op) ? ((y) > (x) ? (y) : (x)) : (x) + (y))
#define AC_REDUCE(v, op) { \
        r[t] = v; \
        AC_SYNC; \
        if (t < SIDE) { \
            float w = r[t * SIDE]; \
            AC_UNROLL for (int l = 1; l < SIDE; l++) w = AC_JOIN(w, r[t * SIDE + l], op); \
            r[t * SIDE] = w; \
        } \
        AC_SYNC; \
        if (t == 0) { \
            float w = r[0]; \
            AC_UNROLL for (int l = 1; l < SIDE; l++) w = AC_JOIN(w, r[l * SIDE], op); \
            r[0] = w; \
        } \
        AC_SYNC; \
        v = r[0]; \
        AC_SYNC; \
    }

// The same over rows of n values, a group for each. Parameters: rows, n.
KERNEL act_rows(GLOBAL float* o, GLOBAL const float* a, Params p) {
    AC_SHARED float r[GROUP];
    idx t = LOCAL_ID, n = PARAM(1);
    if (GROUP_ID >= PARAM(0)) return;
    a += GROUP_ID * n;
    o += GROUP_ID * n;
    float m = 0.0f, s = 0.0f;
    if (n <= AC_KEPT * GROUP) {
        float x[AC_KEPT];
        // An item without a value takes one so small that its exponential is 0.
        AC_UNROLL for (int e = 0; e < AC_KEPT; e++) {
            x[e] = t + e * GROUP < n ? a[t + e * GROUP] : AS_FLOAT(0xFF800000u);
            m = x[e] > m ? x[e] : m;
        }
        AC_REDUCE(m, 1)
        AC_UNROLL for (int e = 0; e < AC_KEPT; e++) {
            x[e] = F(exp)(x[e] - m);
            s += x[e];
        }
        AC_REDUCE(s, 0)
        s = 1.0f / (s + F(exp)(-m));
        AC_UNROLL for (int e = 0; e < AC_KEPT; e++)
            if (t + e * GROUP < n) o[t + e * GROUP] = x[e] * s;
        return;
    }
    for (idx j = t; j < n; j += GROUP) m = a[j] > m ? a[j] : m;
    AC_REDUCE(m, 1)
    for (idx j = t; j < n; j += GROUP) s += F(exp)(a[j] - m);
    AC_REDUCE(s, 0)
    s = 1.0f / (s + F(exp)(-m));
    for (idx j = t; j < n; j += GROUP) o[j] = F(exp)(a[j] - m) * s;
}

// The gradient of a softmax a along the middle axis of [outer, n, inner], or of its logarithm, from that of the
// result, b, an item for each line. Parameters: lines, n, inner, whether of the logarithm.
KERNEL act_lines_slope(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, n = PARAM(1), inner = PARAM(2), log_ = PARAM(3);
    if (i >= PARAM(0)) return;
    idx at = i / inner * n * inner + i % inner;
    a += at;
    b += at;
    o += at;
    float s = 0.0f;
    for (idx j = 0; j < n; j++) s += log_ ? b[j * inner] : b[j * inner] * a[j * inner];
    for (idx j = 0; j < n; j++) {
        float y = a[j * inner], g = b[j * inner];
        o[j * inner] = log_ ? g - F(exp)(y) * s : g * y - y * s;
    }
}
