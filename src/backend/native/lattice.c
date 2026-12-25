// CTC and RNN-T (src/tensor/lattice.rs): one group runs all the steps of a sequence, forwards for the
// loss and backwards for the gradient. An item has one label, or one number of labels already given,
// and exchanges one probability per step with its neighbour. `gpu/lattice.rs` has them in WGSL.
#ifdef __OPENCL_VERSION__
#define LT_SHARED __local
#define LT_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#else
#define LT_SHARED __shared__
#define LT_SYNC __syncthreads()
#endif
#define LT_UNROLL _Pragma("unroll")
// Steps whose values are read together, so that they wait for memory once.
#define LT_STEPS 8

// A probability m * 2^k. k is a whole number in a float: past 2^24 it loses digits as the logarithm it
// comes from does, and it never overflows. Products leave m between 1 and 2, and sums do not bother.
// Nothing here branches, and each step is a short chain: the steps wait for each other.
typedef struct { float m, k; } wide;
#define LT_NONE (-1e37f)
#define LT_BROKEN 1e38f
#define LT_IS_NONE(a) ((a).k < -5e36f)
#define LT_IS_BROKEN(a) ((a).k > 5e36f)

FN wide lt_wide(float m, float k) { wide w; w.m = m; w.k = k; return w; }
FN wide lt_times(wide a, wide b) {
    float m = a.m * b.m, k = a.k + b.k;
    idx bits = AS_BITS(m);
    wide w = lt_wide(AS_FLOAT((bits & 0x7fffffu) | 0x3f800000u), k + (float)((int)(bits >> 23) - 127));
    bool none = m == 0.0f || k < -5e36f, broken = k > 5e36f;
    w.m = broken ? 1.0f : none ? 0.0f : w.m;
    w.k = broken ? LT_BROKEN : none ? LT_NONE : w.k;
    return w;
}
// 2^-d, or something too small to count.
FN float lt_down(float d) { return AS_FLOAT((127u - (idx)(d < 126.0f ? d : 126.0f)) << 23); }
FN wide lt_plus(wide a, wide b) {
    float k = a.k > b.k ? a.k : b.k;
    return lt_wide(FMA(a.m, lt_down(k - a.k), b.m * lt_down(k - b.k)), k);
}
// e^v, 0 below -1e30.
FN wide lt_exp(float v) {
    bool broken = (AS_BITS(v) & 0x7fffffffu) > 0x7f800000u || v > 1e30f, none = v < -1e30f;
    // Past this a unit in the last place of v is more than all of m.
    bool vast = F(fabs)(v) > 8e6f;
    float k = F(floor)(v * 1.44269504f + 0.5f);
    float x = FMA(k, -0.693145752f, v);
    x = FMA(k, -1.42860677e-6f, x);
    float y = FMA(1.98756915e-4f, x, 1.39819995e-3f);
    y = FMA(y, x, 8.33345191e-3f);
    y = FMA(y, x, 4.16657959e-2f);
    y = FMA(y, x, 1.66666665e-1f);
    y = FMA(y, x, 0.5f);
    y = FMA(y * x, x, x) + 1.0f;
    return lt_wide(broken || vast ? (none ? 0.0f : 1.0f) : y, broken ? LT_BROKEN : none ? LT_NONE : k);
}
// a * b / total, at most 1.
FN float lt_share(wide a, wide b, wide total) {
    float k = a.k + b.k - total.k;
    if (k < -120.0f) return 0.0f;
    return a.m * b.m / total.m * AS_FLOAT((idx)(127 + (int)(k < 2.0f ? k : 2.0f)) << 23);
}
FN float lt_loss(wide total) {
    if (LT_IS_BROKEN(total)) return AS_FLOAT(0x7fc00000u);
    if (LT_IS_NONE(total)) return AS_FLOAT(0x7f800000u);
    return -FMA(total.k, 0.693145752f, FMA(total.k, 1.42860677e-6f, F(log)(total.m)));
}
#define LT_GET(part, j) lt_wide(give[((part) * GROUP + (j)) * 2], give[((part) * GROUP + (j)) * 2 + 1])
#define LT_PUT(part, w) { give[((part) * GROUP + j) * 2] = (w).m; give[((part) * GROUP + j) * 2 + 1] = (w).k; }

// Parameters: sequences, steps, classes, rows, blank, whether to give the gradient, whether an infinite
// loss counts as 0. x [steps, sequences, classes] has the logarithms, and info the steps of each sequence,
// its labels, and the class of each label [sequences, rows - 1]. o: the losses; the gradients of what x has
// for the blank and each label, [sequences, rows, steps]; and room for the states, from a multiple of 4.
KERNEL ctc_lattice(GLOBAL float* o, GLOBAL const float* x, GLOBAL const idx* info, Params p) {
    LT_SHARED float give[4 * GROUP];
    LT_SHARED float red[LT_STEPS * GROUP];
    idx g = GROUP_ID, j = LOCAL_ID, batch = PARAM(0), time = PARAM(1), classes = PARAM(2), rows = PARAM(3);
    if (g >= batch) return;
    bool keep = PARAM(5) != 0;
    idx steps = info[g], labels = info[batch + g];
    GLOBAL const idx* own = info + 2 * batch + g * (rows - 1);
    // Whether the blank between this label and the one before can be left out.
    idx label = j < labels ? own[j] : 0;
    bool skip = j > 0 && j < labels && label != own[j - 1];
    GLOBAL float* d = o + batch + g * rows * time;
    GLOBAL float* states = o + (batch * (1 + rows * time) + 3) / 4 * 4 + g * rows * time * 4;
    x += g * classes;
    idx line = batch * classes;
    const wide none = lt_wide(0.0f, LT_NONE), one = lt_wide(1.0f, 0.0f);
    wide pb[LT_STEPS], pl[LT_STEPS];

    // The blank before the label, and the label.
    wide b = j == 0 ? one : none, l = none;
    LT_PUT(0, none)
    LT_SYNC;
    for (idx t0 = 0; t0 < steps; t0 += LT_STEPS) {
        float vb[LT_STEPS], vl[LT_STEPS];
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) {
            bool there = t0 + e < steps && j <= labels;
            vb[e] = there ? x[(t0 + e) * line + PARAM(4)] : 0.0f;
            vl[e] = there ? x[(t0 + e) * line + label] : 0.0f;
        }
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) { pb[e] = lt_exp(vb[e]); pl[e] = lt_exp(vl[e]); }
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) {
            idx t = t0 + e;
            if (t < steps) {
                wide left = j > 0 ? LT_GET(t & 1, j - 1) : none, both = lt_plus(l, b);
                both = lt_plus(both, skip ? left : none);
                b = j <= labels ? lt_times(lt_plus(b, left), pb[e]) : none;
                l = j < labels ? lt_times(both, pl[e]) : none;
                LT_PUT(~t & 1, l)
                if (keep && j <= labels) {
                    GLOBAL float* to = states + (t * rows + j) * 4;
                    to[0] = b.m; to[1] = b.k; to[2] = l.m; to[3] = l.k;
                }
                LT_SYNC;
            }
        }
    }
    // A sequence ends in its last label or in the blank after it.
    LT_PUT(0, b)
    LT_PUT(1, l)
    LT_SYNC;
    wide total = LT_GET(0, labels);
    if (labels > 0) total = lt_plus(total, LT_GET(1, labels - 1));
    LT_SYNC;
    float loss = lt_loss(total);
    bool endless = LT_IS_NONE(total), zero = endless && PARAM(6) != 0, flat = endless || LT_IS_BROKEN(total);
    if (j == 0) o[g] = zero ? 0.0f : loss;
    if (!keep) return;
    // What has no gradient: a loss that is not a number spoils all that of its sequence.
    float fill = flat && !zero ? AS_FLOAT(0x7fc00000u) : 0.0f;
    for (idx t = j; t < time; t += GROUP) if (flat || t >= steps) d[t] = fill;
    if (j + 1 < rows) for (idx t = flat || j >= labels ? 0 : steps; t < time; t++) d[(j + 1) * time + t] = fill;
    if (flat) return;

    // What follows each state, without its own probability.
    b = j == labels ? one : none;
    l = j + 1 == labels ? one : none;
    for (idx t0 = (steps + LT_STEPS - 1) / LT_STEPS * LT_STEPS; t0 > 0;) {
        t0 -= LT_STEPS;
        float4 kept[LT_STEPS];
        float vb[LT_STEPS], vl[LT_STEPS];
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) {
            bool there = t0 + e < steps && j <= labels;
            vb[e] = there ? x[(t0 + e) * line + PARAM(4)] : 0.0f;
            vl[e] = there ? x[(t0 + e) * line + label] : 0.0f;
            kept[e].x = kept[e].z = 0.0f;
            kept[e].y = kept[e].w = LT_NONE;
            if (there) kept[e] = *(GLOBAL const float4*)(states + ((t0 + e) * rows + j) * 4);
        }
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) { pb[e] = lt_exp(vb[e]); pl[e] = lt_exp(vl[e]); }
        LT_UNROLL for (idx u = 0; u < LT_STEPS; u++) {
            idx e = LT_STEPS - 1 - u, t = t0 + e;
            float share = 0.0f;
            if (t < steps) {
                share = lt_share(lt_wide(kept[e].x, kept[e].y), b, total);
                if (j < labels) d[(j + 1) * time + t] = -lt_share(lt_wide(kept[e].z, kept[e].w), l, total);
                wide nb = j <= labels ? lt_times(b, pb[e]) : none, nl = j < labels ? lt_times(l, pl[e]) : none;
                wide mine = lt_plus(nb, skip ? nl : none);
                LT_PUT(t & 1, mine)
                LT_SYNC;
                wide right = j < labels && j + 1 < GROUP ? LT_GET(t & 1, j + 1) : none;
                b = lt_plus(nb, nl);
                l = j < labels ? lt_plus(nl, right) : none;
            }
            red[e * GROUP + j] = share;
        }
        LT_SYNC;
        // The blank adds up over all of them: a row of `red` for each step.
        idx at = j * LT_STEPS, row = j / (GROUP / LT_STEPS), n = j % (GROUP / LT_STEPS);
        float sum = 0.0f;
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) sum += red[at + e];
        LT_SYNC;
        red[row * GROUP + n] = sum;
        LT_SYNC;
        if (n == 0 && t0 + row < steps) {
            sum = 0.0f;
            for (idx e = 0; e < GROUP / LT_STEPS; e++) sum += red[row * GROUP + e];
            d[t0 + row] = -sum;
        }
        LT_SYNC;
    }
}

// Parameters: sequences, steps, rows, classes, blank, whether to give the gradient. x [sequences, steps,
// rows, classes] has the logarithms after each number of labels, and info is that of `ctc_lattice`. o: the
// losses; the gradients of what x has for the blank and for the next label, [sequences, steps, rows, 2];
// and room for the points, from an even number. The group goes by diagonals, whose points only need those
// of the one before.
KERNEL rnnt_lattice(GLOBAL float* o, GLOBAL const float* x, GLOBAL const idx* info, Params p) {
    LT_SHARED float give[4 * GROUP];
    idx g = GROUP_ID, j = LOCAL_ID, batch = PARAM(0), time = PARAM(1), rows = PARAM(2), classes = PARAM(3);
    if (g >= batch) return;
    bool keep = PARAM(5) != 0;
    idx steps = info[g], labels = info[batch + g], last = steps + labels;
    idx label = j < labels ? info[2 * batch + g * (rows - 1) + j] : PARAM(4), line = rows * classes;
    GLOBAL float* d = o + batch + (g * time * rows + j) * 2;
    GLOBAL float* states = o + (batch + 1) / 2 * 2 + (batch * time * rows + g * time * rows + j) * 2;
    x += (g * time * rows + j) * classes;
    const wide none = lt_wide(0.0f, LT_NONE), one = lt_wide(1.0f, 0.0f);
    wide pb[LT_STEPS], pl[LT_STEPS];

    // What comes from the step before.
    wide stay = j == 0 ? one : none;
    LT_PUT(0, none)
    LT_SYNC;
    for (idx d0 = 0; d0 < last; d0 += LT_STEPS) {
        float vb[LT_STEPS], vl[LT_STEPS];
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) {
            bool there = d0 + e >= j && d0 + e - j < steps && j <= labels;
            vb[e] = there ? x[(d0 + e - j) * line + PARAM(4)] : 0.0f;
            vl[e] = there ? x[(d0 + e - j) * line + label] : 0.0f;
        }
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) { pb[e] = lt_exp(vb[e]); pl[e] = lt_exp(vl[e]); }
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) {
            idx at = d0 + e;
            if (at < last) {
                wide next = none;
                if (at >= j && at - j < steps && j <= labels) {
                    wide here = j > 0 ? lt_plus(stay, LT_GET(at & 1, j - 1)) : stay;
                    if (keep) {
                        states[(at - j) * rows * 2] = here.m;
                        states[(at - j) * rows * 2 + 1] = here.k;
                    }
                    stay = lt_times(here, pb[e]);
                    if (j < labels) next = lt_times(here, pl[e]);
                }
                LT_PUT(~at & 1, next)
                LT_SYNC;
            }
        }
    }
    LT_PUT(0, stay)
    LT_SYNC;
    wide total = LT_GET(0, labels);
    LT_SYNC;
    if (j == 0) o[g] = lt_loss(total);
    if (!keep) return;
    bool flat = LT_IS_NONE(total) || LT_IS_BROKEN(total);
    float fill = flat ? AS_FLOAT(0x7fc00000u) : 0.0f;
    if (j < rows) for (idx t = flat || j > labels ? 0 : steps; t < time; t++) d[t * rows * 2] = d[t * rows * 2 + 1] = fill;
    if (flat) return;

    // What follows this point in the next step.
    wide down = j == labels ? one : none;
    LT_PUT(last & 1, none)
    LT_SYNC;
    for (idx d0 = (last + LT_STEPS - 1) / LT_STEPS * LT_STEPS; d0 > 0;) {
        d0 -= LT_STEPS;
        float km[LT_STEPS], kk[LT_STEPS];
        float vb[LT_STEPS], vl[LT_STEPS];
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) {
            bool there = d0 + e >= j && d0 + e - j < steps && j <= labels;
            idx t = d0 + e - j;
            vb[e] = there ? x[t * line + PARAM(4)] : 0.0f;
            vl[e] = there ? x[t * line + label] : 0.0f;
            km[e] = there ? states[t * rows * 2] : 0.0f;
            kk[e] = there ? states[t * rows * 2 + 1] : 0.0f;
        }
        LT_UNROLL for (idx e = 0; e < LT_STEPS; e++) { pb[e] = lt_exp(vb[e]); pl[e] = lt_exp(vl[e]); }
        LT_UNROLL for (idx u = 0; u < LT_STEPS; u++) {
            idx e = LT_STEPS - 1 - u, at = d0 + e;
            if (at < last) {
                wide mine = none;
                if (at >= j && at - j < steps && j <= labels) {
                    wide here = lt_wide(km[e], kk[e]), next = none;
                    down = lt_times(down, pb[e]);
                    if (j < labels) next = lt_times(LT_GET(~at & 1, j + 1), pl[e]);
                    d[(at - j) * rows * 2] = -lt_share(here, down, total);
                    d[(at - j) * rows * 2 + 1] = -lt_share(here, next, total);
                    down = lt_plus(down, next);
                    mine = down;
                }
                LT_PUT(at & 1, mine)
                LT_SYNC;
            }
        }
    }
}
