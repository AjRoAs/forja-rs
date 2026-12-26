// Activations of several tensors and their gradients, each in one pass: what backend/activations.rs launches.
// Every kernel takes as its last two parameters the type of its tensors (0 F32, 1 F16, 2 BF16) and how many
// elements the result has. Elements of 16 bits are widened, computed in F32 and rounded once, which gives the
// bits of a conversion, the kernel in F32 and a conversion back.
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
// The type and the count of elements, after the first `k` parameters of a kernel.
#define AC_TYPE(k) PARAM(k)
#define AC_LEN(k) PARAM((k) + 1)

// BODY once for each type, with `t` a constant in it: with the type looked at in each access, the softmax of
// rows of F32 took a tenth longer on an RTX 5060 Ti, and `clamp` 38 us instead of 34 with 4096x1024.
#define AC_TYPED(BODY) { \
        if (ty == 0) { \
            const idx t = 0; \
            BODY \
        } else if (ty == 1) { \
            const idx t = 1; \
            BODY \
        } else { \
            const idx t = 2; \
            BODY \
        } \
    }

// Element `k` of `a`, whose elements are of type `t`.
FN float ac_ld(GLOBAL const idx* a, idx k, idx t) {
    if (t == 0) return AS_FLOAT(a[k]);
    return widened(a[k >> 1] >> ((k & 1) * 16) & 0xFFFF, t == 2);
}
// Writes `v` as element `k` of `o`, of `len`. The rest of the last word of a type of 16 bits is 0.
FN void ac_st(GLOBAL idx* o, idx k, float v, idx t, idx len) {
    if (t == 0) {
        o[k] = AS_BITS(v);
        return;
    }
    GLOBAL ushort* h = (GLOBAL ushort*)o;
    h[k] = (ushort)rounded(v, t == 2);
    if (k + 1 == len && (len & 1)) h[len] = 0;
}

// Word `i` of a result of `len` elements of type `t`, whose element `e` is what VALUE(e, v) puts in `v`.
// Parameters are only read with constant indices, so that CUDA and HIP keep them where they are.
#define AC_WORD(VALUE) { \
        float v_; \
        if (t == 0) { \
            VALUE(i, v_) \
            o[i] = AS_BITS(v_); \
        } else { \
            VALUE(2 * i, v_) \
            idx w_ = rounded(v_, t == 2); \
            if (2 * i + 1 < len) { \
                VALUE(2 * i + 1, v_) \
                w_ |= rounded(v_, t == 2) << 16; \
            } \
            o[i] = w_; \
        } \
    }

// e^-|x| and what the sigmoid of x is over 1 + e^-|x|.
FN float ac_sigmoid(float x) {
    float e = F(exp)(-F(fabs)(x));
    return (x > 0.0f ? 1.0f : e) / (1.0f + e);
}

// Where element e of a result of the sizes of the parameters is in the operand of the strides `set`.
#define AC_PLACE(at, e, set) { \
        if (rank > 1) OFFSET(at, e, set) \
        else at = (e) * p.v[16 + 8 * (set)]; \
    }

// g times the slope at x of a function of x and y, which broadcast to g.
// Parameters: function, rank, and from 7 on 8 sizes, 8 strides of x and 8 of y.
#define AC_THREE(e, v) { \
        idx e_ = e, bx = 0, cy = 0; \
        AC_PLACE(bx, e_, 0) \
        AC_PLACE(cy, e_, 1) \
        float x = ac_ld(b, bx, t), y = ac_ld(c, cy, t); \
        v = ac_ld(a, e_, t) * (PARAM(0) ? ac_sigmoid(x - y) : x > 0.0f ? 1.0f : y); \
    }
#define AC_THREE_BODY AC_WORD(AC_THREE)
KERNEL act_three(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, GLOBAL const idx* c, Params p) {
    ITEM;
    idx ty = AC_TYPE(31), len = AC_LEN(31), rank = PARAM(1);
    AC_TYPED(AC_THREE_BODY)
}

// A function of x and y, which broadcast to the result, as `curve_pair` has it: PReLU or ln(e^x + e^y).
// Parameters: as those of act_three.
#define AC_TWO(e, v) { \
        idx e_ = e, ax = 0, by = 0; \
        AC_PLACE(ax, e_, 0) \
        AC_PLACE(by, e_, 1) \
        float x = ac_ld(a, ax, t), y = ac_ld(b, by, t); \
        v = PARAM(0) ? p_LogAddExp(x, y) : p_Prelu(x, y); \
    }
#define AC_TWO_BODY AC_WORD(AC_TWO)
KERNEL act_two(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {
    ITEM;
    idx ty = AC_TYPE(31), len = AC_LEN(31), rank = PARAM(1);
    AC_TYPED(AC_TWO_BODY)
}

// a between the numbers b and c. NaN stays, also that of a bound.
FN float ac_clamp(float x, float lo, float hi) {
    float y = x > lo || x != x ? x : lo;
    return y < hi || y != y ? y : hi;
}
#define AC_CLAMP(e, v) v = ac_clamp(ac_ld(a, e, t), ac_ld(b, 0, t), ac_ld(c, 0, t));
#define AC_CLAMP_BODY AC_WORD(AC_CLAMP)
KERNEL act_clamp(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, GLOBAL const idx* c, Params p) {
    ITEM;
    idx ty = AC_TYPE(0), len = AC_LEN(0);
    AC_TYPED(AC_CLAMP_BODY)
}
// Its gradient at b between c and d from that of the result, a.
#define AC_CLAMP_SLOPE(e, v) { \
        float x = ac_ld(b, e, t); \
        v = ac_ld(a, e, t) * (ac_ld(c, 0, t) < x && x < ac_ld(d, 0, t) ? 1.0f : 0.0f); \
    }
#define AC_CLAMP_SLOPE_BODY AC_WORD(AC_CLAMP_SLOPE)
KERNEL act_clamp_slope(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, GLOBAL const idx* c,
                       GLOBAL const idx* d, Params p) {
    ITEM;
    idx ty = AC_TYPE(0), len = AC_LEN(0);
    AC_TYPED(AC_CLAMP_SLOPE_BODY)
}

// The first half of an axis of a by the sigmoid of the second, as `curve_pair` has it.
// Parameters: half, size of the axis, elements after it.
#define AC_GLU(e, v) { \
        idx e_ = e, r = e_ % inner, line = e_ / inner, k = line % half_, first = line / half_; \
        idx at = (first * n + k) * inner + r; \
        v = p_Gate(ac_ld(a, at, t), ac_ld(a, at + half_ * inner, t)); \
    }
#define AC_GLU_BODY AC_WORD(AC_GLU)
KERNEL act_glu(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    ITEM;
    idx half_ = PARAM(0), n = PARAM(1), inner = PARAM(2), ty = AC_TYPE(3), len = AC_LEN(3);
    AC_TYPED(AC_GLU_BODY)
}

// The gradient of the first half of an axis of b by the sigmoid of the second, from that of the result, a.
// Parameters: half, size of the axis, elements after it.
#define AC_GLU_SLOPE(e, v) { \
        idx e_ = e, r = e_ % inner, line = e_ / inner, j = line % n, first = line / n; \
        if (j >= 2 * half_) v = 0.0f; \
        else { \
            idx k = j % half_; \
            float g = ac_ld(a, (first * half_ + k) * inner + r, t); \
            float y = ac_ld(b, (first * n + half_ + k) * inner + r, t); \
            if (j < half_) v = g * ac_sigmoid(y); \
            else { \
                float x = F(exp)(-F(fabs)(y)), s = 1.0f / (1.0f + x); \
                v = g * (ac_ld(b, (first * n + k) * inner + r, t) * (x * s * s)); \
            } \
        } \
    }
#define AC_GLU_SLOPE_BODY AC_WORD(AC_GLU_SLOPE)
KERNEL act_glu_slope(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {
    ITEM;
    idx half_ = PARAM(0), n = PARAM(1), inner = PARAM(2), ty = AC_TYPE(3), len = AC_LEN(3);
    AC_TYPED(AC_GLU_SLOPE_BODY)
}

// Flags of the softmaxes: a 0 more among the values, as in e^x / (1 + sum e^x), and the values negated.
#define AC_QUIET 1
#define AC_NEGATE 2
// And of their gradients: of the logarithm, and negated.
#define AC_LOG 1

// A softmax along the middle axis of [outer, n, inner], an item for each line. The maximum and the count of
// maxima start with the 0 of a quiet one. As softmax_cols of kernels.c.
// Parameters: lines, n, inner, flags, type, elements.
#define AC_LINES_BODY { \
        float m = quiet ? 0.0f : AS_FLOAT(0xFF800000u), s = 0.0f, ties = quiet ? 1.0f : 0.0f; \
        for (idx j = 0; j < n; j++) { \
            float v = sign * ac_ld(a, at + j * inner, t); \
            int up = v > m; \
            float e = F(exp)(up ? m - v : v - m); \
            if (up) { \
                s = (s + ties) * e; \
                ties = 1.0f; \
                m = v; \
            } else if (v == m) ties += 1.0f; \
            else s += e; \
        } \
        float scale = 1.0f / (s + ties); \
        for (idx j = 0; j < n; j++) \
            ac_st(o, at + j * inner, F(exp)(sign * ac_ld(a, at + j * inner, t) - m) * scale, t, len); \
    }
KERNEL act_lines(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, n = PARAM(1), inner = PARAM(2), flags = PARAM(3);
    idx ty = AC_TYPE(4), len = AC_LEN(4);
    if (i >= PARAM(0)) return;
    idx at = i / inner * n * inner + i % inner;
    float sign = flags & AC_NEGATE ? -1.0f : 1.0f;
    int quiet = flags & AC_QUIET;
    AC_TYPED(AC_LINES_BODY)
}

// Joins v over the group: the sum, or the largest with op.
#define AC_JOIN(x, y, op) ((op) ? ((y) > (x) ? (y) : (x)) : (x) + (y))
#define AC_REDUCE(v, op) { \
        r[t_] = v; \
        AC_SYNC; \
        if (t_ < SIDE) { \
            float w = r[t_ * SIDE]; \
            AC_UNROLL for (int l = 1; l < SIDE; l++) w = AC_JOIN(w, r[t_ * SIDE + l], op); \
            r[t_ * SIDE] = w; \
        } \
        AC_SYNC; \
        if (t_ == 0) { \
            float w = r[0]; \
            AC_UNROLL for (int l = 1; l < SIDE; l++) w = AC_JOIN(w, r[l * SIDE], op); \
            r[0] = w; \
        } \
        AC_SYNC; \
        v = r[0]; \
        AC_SYNC; \
    }

// In F32 the pointers move to the row, whose start then is 0, as in the softmax of rows of kernels.c: with the
// start added to each index, act_rows took 26 us instead of 23 for 4096x1024 on an RTX 5060 Ti. Rows of 16 bits
// may start in the middle of a word, and keep it.
#define AC_ROW_START \
        if (t == 0) { \
            a += at; \
            o += at; \
            at = 0; \
        }

// The same over rows of n values, a group for each. Parameters: rows, n, flags, type, elements. Without the 0
// the maximum starts so small that it is any value, and an item without a value takes one so small that its
// exponential is 0.
#define AC_ROWS_BODY { \
        AC_ROW_START \
        float m = quiet ? 0.0f : AS_FLOAT(0xFF800000u), s = 0.0f; \
        if (n <= AC_KEPT * GROUP) { \
            float x[AC_KEPT]; \
            AC_UNROLL for (int e = 0; e < AC_KEPT; e++) { \
                x[e] = t_ + e * GROUP < n ? sign * ac_ld(a, at + t_ + e * GROUP, t) : AS_FLOAT(0xFF800000u); \
                m = x[e] > m ? x[e] : m; \
            } \
            AC_REDUCE(m, 1) \
            AC_UNROLL for (int e = 0; e < AC_KEPT; e++) { \
                x[e] = F(exp)(x[e] - m); \
                s += x[e]; \
            } \
            AC_REDUCE(s, 0) \
            s = 1.0f / (s + (quiet ? F(exp)(-m) : 0.0f)); \
            AC_UNROLL for (int e = 0; e < AC_KEPT; e++) \
                if (t_ + e * GROUP < n) ac_st(o, at + t_ + e * GROUP, x[e] * s, t, len); \
            return; \
        } \
        for (idx j = t_; j < n; j += GROUP) { \
            float v = sign * ac_ld(a, at + j, t); \
            m = v > m ? v : m; \
        } \
        AC_REDUCE(m, 1) \
        for (idx j = t_; j < n; j += GROUP) s += F(exp)(sign * ac_ld(a, at + j, t) - m); \
        AC_REDUCE(s, 0) \
        s = 1.0f / (s + (quiet ? F(exp)(-m) : 0.0f)); \
        for (idx j = t_; j < n; j += GROUP) ac_st(o, at + j, F(exp)(sign * ac_ld(a, at + j, t) - m) * s, t, len); \
    }
KERNEL act_rows(GLOBAL idx* o, GLOBAL const idx* a, Params p) {
    AC_SHARED float r[GROUP];
    idx t_ = LOCAL_ID, n = PARAM(1), flags = PARAM(2), ty = AC_TYPE(3), len = AC_LEN(3);
    if (GROUP_ID >= PARAM(0)) return;
    idx at = GROUP_ID * n;
    float sign = flags & AC_NEGATE ? -1.0f : 1.0f;
    int quiet = flags & AC_QUIET;
    AC_TYPED(AC_ROWS_BODY)
}

// The gradient of a softmax y along the middle axis of [outer, n, inner], or of its logarithm, from that of the
// result g.
FN float ac_slope(float y, float g, float s, idx flags) {
    float v = flags & AC_LOG ? g - F(exp)(y) * s : g * y - y * s;
    return flags & AC_NEGATE ? -v : v;
}

// That gradient from a, the softmax, and b, the gradient of the result, an item for each line.
// Parameters: lines, n, inner, flags, type, elements.
#define AC_LINES_SLOPE_BODY { \
        float s = 0.0f; \
        for (idx j = 0; j < n; j++) { \
            float g = ac_ld(b, at + j * inner, t); \
            s += log_ ? g : g * ac_ld(a, at + j * inner, t); \
        } \
        for (idx j = 0; j < n; j++) { \
            idx k = at + j * inner; \
            ac_st(o, k, ac_slope(ac_ld(a, k, t), ac_ld(b, k, t), s, flags), t, len); \
        } \
    }
KERNEL act_lines_slope(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, n = PARAM(1), inner = PARAM(2), flags = PARAM(3);
    idx ty = AC_TYPE(4), len = AC_LEN(4);
    if (i >= PARAM(0)) return;
    idx at = i / inner * n * inner + i % inner;
    int log_ = flags & AC_LOG;
    AC_TYPED(AC_LINES_SLOPE_BODY)
}

// The same over rows of n values, a group for each. Parameters: rows, n, flags, type, elements.
#define AC_ROWS_SLOPE_BODY { \
        if (t == 0) b += at; \
        AC_ROW_START \
        float s = 0.0f; \
        if (n <= AC_KEPT * GROUP) { \
            float y[AC_KEPT], g[AC_KEPT]; \
            AC_UNROLL for (int e = 0; e < AC_KEPT; e++) { \
                int here = t_ + e * GROUP < n; \
                y[e] = here ? ac_ld(a, at + t_ + e * GROUP, t) : 0.0f; \
                g[e] = here ? ac_ld(b, at + t_ + e * GROUP, t) : 0.0f; \
                s += log_ ? g[e] : g[e] * y[e]; \
            } \
            AC_REDUCE(s, 0) \
            AC_UNROLL for (int e = 0; e < AC_KEPT; e++) \
                if (t_ + e * GROUP < n) ac_st(o, at + t_ + e * GROUP, ac_slope(y[e], g[e], s, flags), t, len); \
            return; \
        } \
        for (idx j = t_; j < n; j += GROUP) { \
            float g = ac_ld(b, at + j, t); \
            s += log_ ? g : g * ac_ld(a, at + j, t); \
        } \
        AC_REDUCE(s, 0) \
        for (idx j = t_; j < n; j += GROUP) \
            ac_st(o, at + j, ac_slope(ac_ld(a, at + j, t), ac_ld(b, at + j, t), s, flags), t, len); \
    }
KERNEL act_rows_slope(GLOBAL idx* o, GLOBAL const idx* a, GLOBAL const idx* b, Params p) {
    AC_SHARED float r[GROUP];
    idx t_ = LOCAL_ID, n = PARAM(1), flags = PARAM(2), ty = AC_TYPE(3), len = AC_LEN(3);
    if (GROUP_ID >= PARAM(0)) return;
    idx at = GROUP_ID * n;
    int log_ = flags & AC_LOG;
    AC_TYPED(AC_ROWS_SLOPE_BODY)
}
