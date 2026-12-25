// The cross-entropy of rows of logits without writing their log_softmax: a group for each row. Parameters
// of both kernels: rows, classes, label smoothing, flags, and how many targets are ignored and which, as
// in losses.c.
#ifdef __OPENCL_VERSION__
#define CR_SHARED __local
#define CR_LOCAL __local
#define CR_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define CR_INLINE inline __attribute__((always_inline))
#else
#define CR_SHARED __shared__
#define CR_LOCAL
#define CR_SYNC __syncthreads()
#define CR_INLINE static __device__ __forceinline__
#endif
#define CR_UNROLL _Pragma("unroll")
#define CR_WEIGHTED 1u /* c holds a weight per class and then their sum */
#define CR_SOFT 8u     /* b holds a probability for each class of each row, not the class of each row */
#define CR_IGNORED(t) ((PARAM(4) > 0 && (t) == PARAM(5)) || (PARAM(4) > 1 && (t) == PARAM(6)))
#define CR_JOIN(x, y, op) ((op) ? ((y) > (x) ? (y) : (x)) : (x) + (y))
// Values of a row that an item keeps in registers, so that they are read once.
#define CR_KEPT 4
// Items of a team, a square number, and values that each of them keeps then.
#define CR_TEAM 64
#define CR_ROOT 8
#define CR_DEEP 16
// Joins COUNT values of every item of the group: their sums, or the largest with `op`.
#define CR_REDUCE(COUNT, v, op) { \
        CR_UNROLL for (int e = 0; e < COUNT; e++) r[t * 4 + e] = v[e]; \
        CR_SYNC; \
        if (t < SIDE) CR_UNROLL for (int e = 0; e < COUNT; e++) { \
            float x_ = r[t * SIDE * 4 + e]; \
            CR_UNROLL for (int l = 1; l < SIDE; l++) x_ = CR_JOIN(x_, r[(t * SIDE + l) * 4 + e], op); \
            r[t * SIDE * 4 + e] = x_; \
        } \
        CR_SYNC; \
        if (t == 0) CR_UNROLL for (int e = 0; e < COUNT; e++) { \
            float x_ = r[e]; \
            CR_UNROLL for (int l = 1; l < SIDE; l++) x_ = CR_JOIN(x_, r[l * SIDE * 4 + e], op); \
            r[e] = x_; \
        } \
        CR_SYNC; \
        CR_UNROLL for (int e = 0; e < COUNT; e++) v[e] = r[e]; \
        CR_SYNC; \
    }
// The maxima count apart, so that log1p keeps the digits of the small terms. With FAR also what every
// class counts, and that times how far it is from the maximum.
#define CR_ADD(x, j) { \
        float x_ = (x); \
        if (x_ == top[0]) v[1] += 1.0f; else v[0] += F(exp)(x_ - top[0]); \
        if (far) { \
            float q_ = soft ? AS_FLOAT(b[g * n + (j)]) * (1.0f - s) + s / (float)n : flags & CR_WEIGHTED ? c[j] : 1.0f; \
            if (q_ != 0.0f) v[2] += q_ * (top[0] - x_); \
            v[3] += q_; \
        } \
    }

// The largest of some values, how many are equal to it, the sum of e^(value - largest) of the others, and with
// FAR what they count for in all and that times how far they are from the largest. Joins those of CR_ROOT
// parts of r, STEP items apart from item FROM on, into the first.
#define CR_JOIN_TOPS(FROM, STEP) { \
        float m_ = r[(FROM) * 5], ties_ = 0.0f, rest_ = 0.0f, mass_ = 0.0f, far_ = 0.0f; \
        CR_UNROLL for (int l = 1; l < CR_ROOT; l++) { \
            float y_ = r[((FROM) + l * (STEP)) * 5]; \
            m_ = y_ > m_ ? y_ : m_; \
        } \
        CR_UNROLL for (int l = 0; l < CR_ROOT; l++) { \
            CR_LOCAL const float* q_ = r + ((FROM) + l * (STEP)) * 5; \
            bool top_ = q_[0] == m_; \
            ties_ += top_ ? q_[1] : 0.0f; \
            rest_ += top_ ? q_[2] : (q_[1] + q_[2]) * F(exp)(q_[0] - m_); \
            if (far) { \
                mass_ += q_[3]; \
                far_ += q_[4] + (top_ || q_[3] == 0.0f ? 0.0f : q_[3] * (m_ - q_[0])); \
            } \
        } \
        r[(FROM) * 5] = m_; \
        r[(FROM) * 5 + 1] = ties_; \
        r[(FROM) * 5 + 2] = rest_; \
        r[(FROM) * 5 + 3] = mass_; \
        r[(FROM) * 5 + 4] = far_; \
    }

// o has three numbers for each row, first all of the first: the loss, the largest logit, and what the gradient
// multiplies e^(logit - largest) by.
CR_INLINE void cr_rows(const bool plain, CR_LOCAL float* r, GLOBAL float* o, GLOBAL const float* a,
                       GLOBAL const idx* b, GLOBAL const float* c, Params p) {
    idx g = GROUP_ID, t = LOCAL_ID, rows = PARAM(0), n = PARAM(1), flags = PARAM(3);
    float s = AS_FLOAT(PARAM(2));
    bool soft = !plain && (flags & CR_SOFT) != 0, far = !plain && (soft || s > 0.0f);
    if (n <= CR_TEAM * CR_DEEP) {
        // Several rows, each for a team of items that keep more values. A group for each row took twice as
        // long: a GPU does not start so many groups as fast as they end.
        idx u = t % CR_TEAM, first = t - u;
        g = g * (GROUP / CR_TEAM) + t / CR_TEAM;
        bool there = g < rows;
        idx own = there && !soft ? b[g] : n;
        bool counts = there && (soft || !CR_IGNORED(own));
        float x[CR_DEEP], m = AS_FLOAT(0xFF800000u), ties = 0.0f, rest = 0.0f, mass = 0.0f, away = 0.0f;
        CR_UNROLL for (int e = 0; e < CR_DEEP; e++) {
            idx j = u + e * CR_TEAM;
            x[e] = there && j < n ? a[g * n + j] : AS_FLOAT(0xFF800000u);
        }
        float of = u == 0 && counts && own < n ? a[g * n + own] : 0.0f;
        CR_UNROLL for (int e = 0; e < CR_DEEP; e++) m = x[e] > m ? x[e] : m;
        CR_UNROLL for (int e = 0; e < CR_DEEP; e++) {
            idx j = u + e * CR_TEAM;
            bool in = there && j < n, tie = x[e] == m;
            ties += in && tie ? 1.0f : 0.0f;
            rest += in && !tie ? F(exp)(x[e] - m) : 0.0f;
            if (far && in) {
                float q = soft ? AS_FLOAT(b[g * n + j]) * (1.0f - s) + s / (float)n : flags & CR_WEIGHTED ? c[j] : 1.0f;
                mass += q;
                away += q != 0.0f ? q * (m - x[e]) : 0.0f;
            }
        }
        r[t * 5] = m;
        r[t * 5 + 1] = ties;
        r[t * 5 + 2] = rest;
        r[t * 5 + 3] = mass;
        r[t * 5 + 4] = away;
        CR_SYNC;
        if (u < CR_ROOT) CR_JOIN_TOPS(t, CR_ROOT)
        CR_SYNC;
        if (u != 0 || !there) return;
        CR_JOIN_TOPS(first, 1)
        CR_LOCAL const float* q = r + first * 5;
        float lift = F(log1p)(q[2] + (q[1] - 1.0f)), loss = 0.0f, total = 0.0f;
        if (soft) {
            total = q[3];
            loss = q[4] + total * lift;
        } else if (counts) {
            if (own < n) {
                total = (1.0f - s) * (flags & CR_WEIGHTED ? c[own] : 1.0f);
                loss = total * ((q[0] - of) + lift);
            }
            if (s > 0.0f) {
                float every = flags & CR_WEIGHTED ? c[n] : (float)n;
                loss += s / (float)n * (q[4] + every * lift);
                total += s / (float)n * every;
            }
        }
        o[g] = loss;
        o[rows + g] = counts ? q[0] : 0.0f;
        o[2 * rows + g] = counts ? total / (q[2] + q[1]) : 0.0f;
        return;
    }
    if (g >= rows) return;
    idx own = soft ? n : b[g];
    if (!soft && CR_IGNORED(own)) {
        if (t == 0) o[g] = o[rows + g] = o[2 * rows + g] = 0.0f;
        return;
    }
    a += g * n;
    float top[1], v[4];
    top[0] = AS_FLOAT(0xFF800000u);
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    for (idx j = t; j < n; j += GROUP) top[0] = a[j] > top[0] ? a[j] : top[0];
    CR_REDUCE(1, top, 1)
    for (idx j = t; j < n; j += GROUP) CR_ADD(a[j], j)
    if (far) CR_REDUCE(4, v, 0) else CR_REDUCE(2, v, 0)
    if (t != 0) return;
    float lift = F(log1p)(v[0] + (v[1] - 1.0f)), loss = 0.0f, total = 0.0f;
    if (soft) {
        total = v[3];
        loss = v[2] + total * lift;
    } else {
        if (own < n) {
            total = (1.0f - s) * (flags & CR_WEIGHTED ? c[own] : 1.0f);
            loss = total * ((top[0] - a[own]) + lift);
        }
        if (s > 0.0f) {
            float every = flags & CR_WEIGHTED ? c[n] : (float)n;
            loss += s / (float)n * (v[2] + every * lift);
            total += s / (float)n * every;
        }
    }
    o[g] = loss;
    o[rows + g] = top[0];
    o[2 * rows + g] = total / (v[0] + v[1]);
}

KERNEL class_rows(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* b, GLOBAL const float* c, Params p) {
    CR_SHARED float r[5 * GROUP];
    cr_rows(false, r, o, a, b, c, p);
}
// Without smoothing nor probabilities. Apart because the registers of a kernel are those of its worst case,
// also for who does not need them.
KERNEL class_rows_plain(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* b, GLOBAL const float* c, Params p) {
    CR_SHARED float r[5 * GROUP];
    cr_rows(true, r, o, a, b, c, p);
}

// The gradient of the logits a from d, what `class_rows` gives, and that of the losses, e.
KERNEL class_rows_grad(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* b, GLOBAL const float* c,
                       GLOBAL const float* d, GLOBAL const float* e, Params p) {
    ITEM;
    idx rows = PARAM(0), n = PARAM(1), flags = PARAM(3), k = i / n, j = i % n;
    float s = AS_FLOAT(PARAM(2)), share = s / (float)n;
    if (flags & CR_SOFT) {
        share += AS_FLOAT(b[i]) * (1.0f - s);
    } else {
        idx t = b[k];
        if (CR_IGNORED(t)) { o[i] = 0.0f; return; }
        if (t == j) share += 1.0f - s;
        if (flags & CR_WEIGHTED) share *= c[j];
    }
    o[i] = (F(exp)(a[i] - d[rows + k]) * d[2 * rows + k] - share) * e[k];
}

// The gradient of a softmax over rows of n values, a, or of its logarithm, from that of the result, b.
// Parameters: rows, n, whether of the logarithm, and rows that a group takes: 1, 4 or 16, in teams of
// so many items fewer, if an item can hold its part of a row in registers.
#define SG_TERM(y_, g_) (log ? (g_) : (g_) * (y_))
#define SG_SLOPE(y_, g_) (log ? (g_) - F(exp)(y_) * sum[0] : (g_) * (y_) - (y_) * sum[0])
#define SG_TEAM(TEAM, SIDE_) { \
        idx u = t % (TEAM), row = GROUP_ID * (GROUP / (TEAM)) + t / (TEAM); \
        if (row < rows) { \
            CR_UNROLL for (int e = 0; e < CR_KEPT; e++) { \
                bool there = u + e * (TEAM) < n; \
                x[e] = there ? a[row * n + u + e * (TEAM)] : 0.0f; \
                y[e] = there ? b[row * n + u + e * (TEAM)] : 0.0f; \
                sum[0] += SG_TERM(x[e], y[e]); \
            } \
        } \
        CR_LOCAL float* q = r + (t - u); \
        q[u] = sum[0]; \
        CR_SYNC; \
        if (u < (SIDE_)) { \
            float s_ = 0.0f; \
            CR_UNROLL for (int l = 0; l < (SIDE_); l++) s_ += q[u * (SIDE_) + l]; \
            q[u * (SIDE_)] = s_; \
        } \
        CR_SYNC; \
        if (u == 0) { \
            float s_ = 0.0f; \
            CR_UNROLL for (int l = 0; l < (SIDE_); l++) s_ += q[l * (SIDE_)]; \
            q[0] = s_; \
        } \
        CR_SYNC; \
        sum[0] = q[0]; \
        if (row < rows) CR_UNROLL for (int e = 0; e < CR_KEPT; e++) \
            if (u + e * (TEAM) < n) o[row * n + u + e * (TEAM)] = SG_SLOPE(x[e], y[e]); \
    }
KERNEL softmax_grad(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    CR_SHARED float r[4 * GROUP];
    idx t = LOCAL_ID, rows = PARAM(0), n = PARAM(1), log = PARAM(2), together = PARAM(3);
    float x[CR_KEPT], y[CR_KEPT], sum[1];
    sum[0] = 0.0f;
    if (together == 16) { SG_TEAM(GROUP / 16, SIDE / 4) return; }
    if (together == 4) { SG_TEAM(GROUP / 4, SIDE / 2) return; }
    if (n <= CR_KEPT * GROUP) { SG_TEAM(GROUP, SIDE) return; }
    if (GROUP_ID >= rows) return;
    a += GROUP_ID * n;
    b += GROUP_ID * n;
    o += GROUP_ID * n;
    for (idx j = t; j < n; j += GROUP) sum[0] += SG_TERM(a[j], b[j]);
    CR_REDUCE(1, sum, 0)
    for (idx j = t; j < n; j += GROUP) o[j] = SG_SLOPE(a[j], b[j]);
}

// The gradient of (x - mean) / sqrt(var + eps) over rows of n values, a, from that of the result, b, times
// c if it is scaled: with h that product and z the result, (h - mean(h) - z mean(h z)) / sqrt(var + eps).
// Parameters: rows, n, eps, whether scaled, and rows that a group takes, as in `softmax_grad`.
// Joins the two sums of each team.
#define NG_JOIN(TEAM, SIDE_) { \
        CR_LOCAL float *q = r + (t - u), *w = r + GROUP + (t - u); \
        q[u] = s[0]; \
        w[u] = s[1]; \
        CR_SYNC; \
        if (u < (SIDE_)) { \
            float s_ = 0.0f, t_ = 0.0f; \
            CR_UNROLL for (int l = 0; l < (SIDE_); l++) { s_ += q[u * (SIDE_) + l]; t_ += w[u * (SIDE_) + l]; } \
            q[u * (SIDE_)] = s_; \
            w[u * (SIDE_)] = t_; \
        } \
        CR_SYNC; \
        if (u == 0) { \
            float s_ = 0.0f, t_ = 0.0f; \
            CR_UNROLL for (int l = 0; l < (SIDE_); l++) { s_ += q[l * (SIDE_)]; t_ += w[l * (SIDE_)]; } \
            q[0] = s_; \
            w[0] = t_; \
        } \
        CR_SYNC; \
        s[0] = q[0]; \
        s[1] = w[0]; \
        CR_SYNC; \
    }
// From the sums of x and h to their means, and from those of (x - mean)^2 and (x - mean) h to what multiplies.
#define NG_MEANS float m = s[0] / (float)n, d = s[1] / (float)n; s[0] = s[1] = 0.0f;
#define NG_FACTORS float v = 1.0f / (s[0] / (float)n + eps), k = s[1] / (float)n * v; v = F(sqrt)(v);
#define NG_TEAM(TEAM, SIDE_) { \
        idx u = t % (TEAM), row = GROUP_ID * (GROUP / (TEAM)) + t / (TEAM); \
        bool in = row < rows; \
        CR_UNROLL for (int e = 0; e < CR_KEPT; e++) { \
            idx j = u + e * (TEAM); \
            bool there = in && j < n; \
            x[e] = there ? a[row * n + j] : 0.0f; \
            y[e] = there ? b[row * n + j] * (scaled ? c[j] : 1.0f) : 0.0f; \
            s[0] += x[e]; \
            s[1] += y[e]; \
        } \
        NG_JOIN(TEAM, SIDE_) \
        NG_MEANS \
        CR_UNROLL for (int e = 0; e < CR_KEPT; e++) { \
            x[e] = u + e * (TEAM) < n ? x[e] - m : 0.0f; \
            s[0] += x[e] * x[e]; \
            s[1] += x[e] * y[e]; \
        } \
        NG_JOIN(TEAM, SIDE_) \
        NG_FACTORS \
        if (in) CR_UNROLL for (int e = 0; e < CR_KEPT; e++) \
            if (u + e * (TEAM) < n) o[row * n + u + e * (TEAM)] = (y[e] - d - x[e] * k) * v; \
    }
KERNEL norm_grad(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, GLOBAL const float* c, Params p) {
    CR_SHARED float r[2 * GROUP];
    idx t = LOCAL_ID, rows = PARAM(0), n = PARAM(1), scaled = PARAM(3), together = PARAM(4);
    float eps = AS_FLOAT(PARAM(2)), x[CR_KEPT], y[CR_KEPT], s[2];
    s[0] = s[1] = 0.0f;
    if (together == 16) { NG_TEAM(GROUP / 16, SIDE / 4) return; }
    if (together == 4) { NG_TEAM(GROUP / 4, SIDE / 2) return; }
    if (n <= CR_KEPT * GROUP) { NG_TEAM(GROUP, SIDE) return; }
    if (GROUP_ID >= rows) return;
    idx u = t;
    a += GROUP_ID * n;
    b += GROUP_ID * n;
    o += GROUP_ID * n;
    for (idx j = t; j < n; j += GROUP) { s[0] += a[j]; s[1] += b[j] * (scaled ? c[j] : 1.0f); }
    NG_JOIN(GROUP, SIDE)
    NG_MEANS
    for (idx j = t; j < n; j += GROUP) {
        float z = a[j] - m;
        s[0] += z * z;
        s[1] += z * b[j] * (scaled ? c[j] : 1.0f);
    }
    NG_JOIN(GROUP, SIDE)
    NG_FACTORS
    for (idx j = t; j < n; j += GROUP) o[j] = (b[j] * (scaled ? c[j] : 1.0f) - d - (a[j] - m) * k) * v;
}
