// The cross-entropy of rows of logits without writing their log_softmax: a group for each row. Parameters
// of both kernels: rows, classes, label smoothing, flags, and how many targets are ignored and which, as
// in losses.c.
#ifdef __OPENCL_VERSION__
#define CR_SHARED __local
#define CR_LOCAL __local
#define CR_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define CR_SHARED __shared__
#define CR_LOCAL
#define CR_SYNC __syncthreads()
#endif
#define CR_UNROLL _Pragma("unroll")
#define CR_WEIGHTED 1u /* c holds a weight per class and then their sum */
#define CR_SOFT 8u     /* b holds a probability for each class of each row, not the class of each row */
#define CR_IGNORED(t) ((PARAM(4) > 0 && (t) == PARAM(5)) || (PARAM(4) > 1 && (t) == PARAM(6)))
#define CR_JOIN(x, y, op) ((op) ? ((y) > (x) ? (y) : (x)) : (x) + (y))
// Values of a row that an item keeps in registers, so that they are read once.
#define CR_KEPT 4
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

// o has three numbers for each row, first all of the first: the loss, the largest logit, and what the gradient
// multiplies e^(logit - largest) by.
KERNEL class_rows(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* b, GLOBAL const float* c, Params p) {
    CR_SHARED float r[4 * GROUP];
    idx g = GROUP_ID, t = LOCAL_ID, rows = PARAM(0), n = PARAM(1), flags = PARAM(3);
    if (g >= rows) return;
    float s = AS_FLOAT(PARAM(2));
    bool soft = (flags & CR_SOFT) != 0, far = soft || s > 0.0f, few = n <= CR_KEPT * GROUP;
    idx own = soft ? n : b[g];
    if (!soft && CR_IGNORED(own)) {
        if (t == 0) o[g] = o[rows + g] = o[2 * rows + g] = 0.0f;
        return;
    }
    a += g * n;
    float x[CR_KEPT], top[1], v[4];
    top[0] = AS_FLOAT(0xFF800000u);
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    if (few) {
        CR_UNROLL for (int e = 0; e < CR_KEPT; e++) {
            x[e] = t + e * GROUP < n ? a[t + e * GROUP] : AS_FLOAT(0xFF800000u);
            top[0] = x[e] > top[0] ? x[e] : top[0];
        }
    } else {
        for (idx j = t; j < n; j += GROUP) top[0] = a[j] > top[0] ? a[j] : top[0];
    }
    CR_REDUCE(1, top, 1)
    if (few) {
        CR_UNROLL for (int e = 0; e < CR_KEPT; e++) if (t + e * GROUP < n) CR_ADD(x[e], t + e * GROUP)
    } else {
        for (idx j = t; j < n; j += GROUP) CR_ADD(a[j], j)
    }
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
