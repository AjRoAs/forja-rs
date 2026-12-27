// Losses of pairs of values and sums over pairs of rows, in one pass. The kinds are those of
// `Kind` and `Rows` in backend/paired.rs, whose WGSL has the same formulas.

FN float paired_sign(float e) { return e > 0 ? 1.0f : e < 0 ? -1.0f : e; }
// ln(1 + e^x), and its slope, from e^-|x|, which stays in [0, 1].
FN float paired_softplus(float x) { return (x > 0 ? x : 0) + F(log1p)(F(exp)(-F(fabs)(x))); }
FN float paired_sigmoid(float x) {
    float e = F(exp)(-F(fabs)(x));
    return (x > 0 ? 1.0f : e) / (1.0f + e);
}
FN float paired_floor(float x, float least) { return x < least ? least : x; }
// t - (a - b)^2, with the digits that are left where both are nearly equal: also those that a - b lost.
FN float paired_left(float t, float a, float b) {
    float e = a - b, y = e - a, lost = (a - (e - y)) + (-b - y);
    float left = F(fma)(-e, e, t);
    return F(fabs)(e) < 1e18f ? left - 2 * e * lost : left;
}

FN float paired_value(idx kind, float a, float b, float c, float p, float q) {
    float e = a - b, s = F(fabs)(e), t;
    switch (kind) {
        case 0: return e * e;
        case 1: return s;
        case 2: return s <= p ? 0.5f * e * e : p * (s - 0.5f * p);
        case 3: return s < p ? 0.5f * e * e / p : s - 0.5f * p;
        case 4: t = paired_floor(c, p); return 0.5f * (F(log)(t) + e * e / t) + q;
        case 5:
        case 6:
            t = kind == 5 ? F(exp)(a) - b * a : a - b * F(log)(a + p);
            return q != 0 && b > 1 ? t + (b * F(log)(b) - b + 0.5f * F(log)(6.2831853f * b)) : t;
        case 7:
            return -(b * paired_floor(F(log)(a), -100.0f) + (1 - b) * paired_floor(F(log1p)(-a), -100.0f));
        case 8: return (1 - b) * a + paired_softplus(-a);
        case 9: return b != 0 ? b * (F(log)(b) - a) : 0.0f;
        case 10: return F(exp)(b) * (b - a);
        case 11: return b > 0 ? a : paired_floor(p - a, 0.0f);
        case 12: return paired_softplus(-(a * b));
        default: return paired_floor(p - e * c, 0.0f);
    }
}

// With respect to `a`, or to `c` with `third`.
FN float paired_slope(idx kind, idx third, float a, float b, float c, float p) {
    float e = a - b, s = F(fabs)(e), t;
    switch (kind) {
        case 0: return 2 * e;
        case 1: return paired_sign(e);
        case 2: return s <= p ? e : p * paired_sign(e);
        case 3: return s < p ? e / p : paired_sign(e);
        case 4: t = paired_floor(c, p); return third ? 0.5f * paired_left(t, a, b) / t / t : e / t;
        case 5: return F(exp)(a) - b;
        case 6: return 1 - b / (a + p);
        case 7: return (1 - b) / paired_floor(1 - a, 1e-12f) - b / paired_floor(a, 1e-12f);
        case 8: return a > 0 ? (1 - b) - paired_sigmoid(-a) : paired_sigmoid(a) - b;
        case 9: return -b;
        case 10: return -F(exp)(b);
        case 11: return b > 0 ? 1.0f : p - a > 0 ? -1.0f : 0.0f;
        case 12: return -b * paired_sigmoid(-(a * b));
        default: return p - e * c > 0 ? -c : 0.0f;
    }
}

#ifdef __OPENCL_VERSION__
#define SHARED __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SHARED __shared__
#define SYNC __syncthreads()
#endif
// The items of a group, which is a team of 256, leave what they have in r, and the first one adds it up into y.
#define TEAM_SUM(r, y) \
    SYNC; \
    if (LOCAL_ID < 16) { \
        for (idx k = 1; k < 16; k++) r[LOCAL_ID] += r[LOCAL_ID + 16 * k]; \
    } \
    SYNC; \
    if (LOCAL_ID == 0) { \
        y = r[0]; \
        for (idx k = 1; k < 16; k++) y += r[k]; \
    }

// Item i adds up every len-th element from i on, times PARAM(2). PARAM: kind, elements, scale, p, q, and whether
// each team adds up its items and writes one number, next to that of the team before.
KERNEL paired_sum(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const float *c, Params p) {
    SHARED float r[GROUP];
    idx i = GROUP_ID * GROUP + LOCAL_ID;
    idx kind = PARAM(0), n = PARAM(1), step = p.v[0];
    float x = AS_FLOAT(PARAM(3)), y = AS_FLOAT(PARAM(4)), sum = 0;
    int three = kind == 4 || kind == 13;
    if (i < step) for (idx e = i; e < n; e += step) sum += paired_value(kind, a[e], b[e], three ? c[e] : 0.0f, x, y);
    sum *= AS_FLOAT(PARAM(2));
    if (PARAM(5)) {
        r[LOCAL_ID] = sum;
        TEAM_SUM(r, sum);
        if (LOCAL_ID == 0) o[GROUP_ID] = sum;
    } else if (i < step) {
        o[i] = sum;
    }
}

// PARAM: kind, scale, p, whether the gradient has an element for each, whether it is that of c.
KERNEL paired_grad(GLOBAL float *o, GLOBAL const float *g, GLOBAL const float *a, GLOBAL const float *b,
                   GLOBAL const float *c, Params p) {
    ITEM;
    idx kind = PARAM(0);
    float z = kind == 4 || kind == 13 ? c[i] : 0.0f;
    o[i] = g[PARAM(3) ? i : 0] * AS_FLOAT(PARAM(1)) * paired_slope(kind, PARAM(4), a[i], b[i], z, AS_FLOAT(PARAM(2)));
}

// Sums over rows of PARAM(1) values. Item (row, lane) takes every PARAM(2)-th value from `lane` on and
// writes one word for each sum. PARAM(3) 0: a b. 1: (a - b + eps)^2. 2: a b, a a, b b. 3: (a - b + eps)^2,
// (a - c + eps)^2.
KERNEL paired_rows(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const float *c, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID;
    idx n = PARAM(1), lanes = PARAM(2), kind = PARAM(3);
    if (i >= PARAM(0) * lanes) return;
    float eps = AS_FLOAT(PARAM(4)), s = 0, t = 0, u = 0;
    idx end = (i / lanes + 1) * n;
    idx e = i / lanes * n + i % lanes;
    if (kind == 2) {
        for (; e < end; e += lanes) {
            float x = a[e], y = b[e];
            s += x * y;
            t += x * x;
            u += y * y;
        }
        o[3 * i] = s;
        o[3 * i + 1] = t;
        o[3 * i + 2] = u;
    } else if (kind == 3) {
        for (; e < end; e += lanes) {
            float x = a[e] - b[e] + eps, y = a[e] - c[e] + eps;
            s += x * x;
            t += y * y;
        }
        o[2 * i] = s;
        o[2 * i + 1] = t;
    } else {
        for (; e < end; e += lanes) {
            float x = a[e], y = b[e], d = x - y + eps;
            s += kind ? d * d : x * y;
        }
        o[i] = s;
    }
}

// The gradients of those sums with respect to a, for rows of PARAM(0) values: PARAM(1) 0: u b.
// 1: u (a - b + eps). 2: u b + v a. 3: u (a - b + eps) + v (a - c + eps), with u and v of the row.
KERNEL paired_rows_grad(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const float *c,
                        GLOBAL const float *u, GLOBAL const float *v, Params p) {
    ITEM;
    idx row = i / PARAM(0), kind = PARAM(1);
    float eps = AS_FLOAT(PARAM(2));
    float y = kind & 1 ? a[i] - b[i] + eps : b[i];
    y *= u[row];
    if (kind == 2) y += v[row] * a[i];
    if (kind == 3) y += v[row] * (a[i] - c[i] + eps);
    o[i] = y;
}

// v = max(0, margin - x[t] + x) for a class that is not the right one: v, its square or their slopes.
FN float paired_over(idx what, float v) {
    if (!(v > 0)) return v <= 0 ? 0.0f : v;
    return what == 0 ? v : what == 1 ? v * v : what == 2 ? 1.0f : 2 * v;
}

// Both kernels take whole rows: a group has GROUP / lanes of them, and each item every lanes-th value of its row. What
// goes for the whole row is read once, and not for each value: the gradient took half as long again on a Radeon.
#define MARGIN_ROW \
    idx rows = PARAM(0), n = PARAM(1), lanes = PARAM(2), what = PARAM(3); \
    idx u = LOCAL_ID % lanes, row = GROUP_ID * (GROUP / lanes) + LOCAL_ID / lanes; \
    bool there = row < rows; \
    idx right = there ? (idx)t[row] : n; \
    x += there ? row * n : 0; \
    float gap = AS_FLOAT(PARAM(4)) - (right < n ? x[right] : 0.0f)

// The `lanes` items of each row leave what they have in r, and the first of them adds it up into y.
#define ROW_SUM(r, y) \
    SYNC; \
    if (u < 16) for (idx k = 16; u + k < lanes; k += 16) r[LOCAL_ID] += r[LOCAL_ID + k]; \
    SYNC; \
    if (u == 0) { \
        y = r[LOCAL_ID]; \
        for (idx k = 1; k < 16 && k < lanes; k++) y += r[LOCAL_ID + k]; \
    }

// Their sum over the other classes of a row, [rows]. PARAM: rows, classes, lanes, what, margin, scale, whether the
// sums of the slopes, without the scale, come after, and whether each group writes one sum for all its rows, next to
// that of the group before.
KERNEL paired_margin(GLOBAL float *o, GLOBAL const float *x, GLOBAL const int *t, Params p) {
    SHARED float r[GROUP];
    SHARED float s[GROUP];
    MARGIN_ROW;
    float sum = 0, slope = 0;
    for (idx j = there ? u : n; j < n; j += lanes) {
        float v = gap + x[j];
        if (j == right) continue;
        sum += paired_over(what, v);
        slope += paired_over(what + 2, v);
    }
    r[LOCAL_ID] = sum;
    s[LOCAL_ID] = slope;
    // The same sums whether or not the slopes are wanted.
    if (PARAM(7)) {
        TEAM_SUM(r, sum);
        if (LOCAL_ID == 0 && there) o[GROUP_ID] = sum * AS_FLOAT(PARAM(5));
    } else {
        ROW_SUM(r, sum);
        if (u == 0 && there) o[row] = sum * AS_FLOAT(PARAM(5));
    }
    if (PARAM(6)) {
        ROW_SUM(s, slope);
        if (u == 0 && there) o[rows + row] = slope;
    }
}

// The gradient, with the sum of the slopes of each row. PARAM: rows, classes, lanes, what, margin, scale, whether there
// is a gradient for each row.
KERNEL paired_margin_grad(GLOBAL float *o, GLOBAL const float *g, GLOBAL const float *x, GLOBAL const int *t,
                          GLOBAL const float *s, Params p) {
    MARGIN_ROW;
    if (!there) return;
    float by = g[PARAM(6) ? row : 0] * AS_FLOAT(PARAM(5)), all = s[row];
    o += row * n;
    for (idx j = u; j < n; j += lanes) o[j] = by * (j == right ? -all : paired_over(what, gap + x[j]));
}

// u a + v b + w c, without looking at c if w is 0. PARAM: u, v, w.
KERNEL paired_mix(GLOBAL float *o, GLOBAL const float *a, GLOBAL const float *b, GLOBAL const float *c, Params p) {
    ITEM;
    float w = AS_FLOAT(PARAM(2)), y = AS_FLOAT(PARAM(0)) * a[i] + AS_FLOAT(PARAM(1)) * b[i];
    o[i] = w != 0 ? y + w * c[i] : y;
}

// a x + b y^2 + c, without looking at x if a is 0.
KERNEL paired_decay(GLOBAL float *o, GLOBAL const float *x, GLOBAL const float *y, Params p) {
    ITEM;
    float v = y[i], a = AS_FLOAT(PARAM(0)), z = AS_FLOAT(PARAM(1)) * (v * v) + AS_FLOAT(PARAM(2));
    o[i] = a != 0 ? a * x[i] + z : z;
}

// Parts of the sums of w^2 and of (r c g)^2, over [batch, rows, columns] with r of [batch, rows] and c of
// [batch, columns]: PARAM(3) of the first and as many of the second. PARAM: elements, rows, columns, parts.
KERNEL paired_outer_sums(GLOBAL float *o, GLOBAL const float *w, GLOBAL const float *g, GLOBAL const float *r,
                         GLOBAL const float *c, Params p) {
    ITEM;
    idx len = PARAM(0), m = PARAM(1), n = PARAM(2), parts = PARAM(3);
    if (i >= parts) return;
    float s = 0, t = 0;
    for (idx e = i; e < len; e += parts) {
        idx row = e / n;
        float x = w[e], u = r[row] * c[row / m * n + e % n] * g[e];
        s += x * x;
        t += u * u;
    }
    o[i] = s;
    o[parts + i] = t;
}

// A step of Adafactor, from those sums in s. PARAM: rows, columns, elements as a float, the rate, the penalty,
// 1 / the threshold, the least root mean square of the weights, or a negative number if they do not count.
KERNEL paired_outer_step(GLOBAL float *o, GLOBAL const float *w, GLOBAL const float *g, GLOBAL const float *r,
                         GLOBAL const float *c, GLOBAL const float *s, Params p) {
    ITEM;
    idx m = PARAM(0), n = PARAM(1), row = i / n;
    float len = AS_FLOAT(PARAM(2)), rate = AS_FLOAT(PARAM(3)), least = AS_FLOAT(PARAM(6));
    float size = F(sqrt)(s[0] / len), clip = F(sqrt)(s[1] / len) * AS_FLOAT(PARAM(5));
    if (least >= 0) rate *= size < least ? least : size;
    if (clip < 1) clip = 1;
    o[i] = w[i] * (1 - rate * AS_FLOAT(PARAM(4))) - rate / clip * (r[row] * c[row / m * n + i % n] * g[i]);
}
