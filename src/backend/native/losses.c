// Losses against the number of a class. Parameters of both: classes, values per class, label
// smoothing, flags, and how many targets are ignored (two at most) and which.
#define WEIGHTED 1u /* c holds a weight per class and then their sum */
#define LOGITS 2u   /* the gradient is that of the logits, not of their logarithms of softmax */
#define SHARES 4u   /* what each target counts, instead of its loss */
#define IGNORED(t) ((PARAM(4) > 0 && (t) == PARAM(5)) || (PARAM(4) > 1 && (t) == PARAM(6)))

// a [n, classes, inner], b the class of each of the results [n, inner].
KERNEL class_loss(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* b, GLOBAL const float* c, Params p) {
    ITEM;
    idx classes = PARAM(0), inner = PARAM(1), flags = PARAM(3), t = b[i];
    float s = AS_FLOAT(PARAM(2)), w = 0.0f, y = 0.0f;
    if (IGNORED(t)) { o[i] = 0.0f; return; }
    a += i / inner * classes * inner + i % inner;
    if (t < classes) {
        w = flags & WEIGHTED ? c[t] : 1.0f;
        if (!(flags & SHARES)) y = a[t * inner] * w * (s - 1.0f);
    }
    if (flags & SHARES) { o[i] = w; return; }
    if (s > 0.0f) {
        float sum = 0.0f;
        for (idx j = 0; j < classes; j++) sum += a[j * inner] * (flags & WEIGHTED ? c[j] : 1.0f);
        y -= sum * (s / (float)classes);
    }
    o[i] = y;
}

// The gradient of a, or of the logits that a is the log_softmax of, from that of the losses, d.
KERNEL class_loss_grad(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* b, GLOBAL const float* c,
                       GLOBAL const float* d, Params p) {
    ITEM;
    idx classes = PARAM(0), inner = PARAM(1), flags = PARAM(3);
    idx rest = i / inner, j = rest % classes, k = rest / classes * inner + i % inner, t = b[k];
    float s = AS_FLOAT(PARAM(2)), even = s / (float)classes;
    if (IGNORED(t)) { o[i] = 0.0f; return; }
    float w = flags & WEIGHTED ? c[j] : 1.0f, share = even * w;
    if (t == j) share += (1.0f - s) * w;
    if (flags & LOGITS) {
        float all = even * (flags & WEIGHTED ? c[classes] : (float)classes);
        if (t < classes) all += (1.0f - s) * (flags & WEIGHTED ? c[t] : 1.0f);
        o[i] = (F(exp)(a[i]) * all - share) * d[k];
    } else {
        o[i] = -share * d[k];
    }
}

// What the gradient has besides zeros with one value for each row, without smoothing: an item for each row.
KERNEL class_loss_spots(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* b, GLOBAL const float* c,
                        GLOBAL const float* d, Params p) {
    idx i = GROUP_ID * GROUP + LOCAL_ID, classes = PARAM(0), flags = PARAM(3);
    if (i >= p.v[0] / classes) return;
    idx t = b[i];
    if (t < classes && !(IGNORED(t))) o[i * classes + t] = -(flags & WEIGHTED ? c[t] : 1.0f) * d[i];
}
