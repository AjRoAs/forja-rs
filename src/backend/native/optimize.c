// Steps of optimizers in place. The weights are read from `from`, which is `o` itself unless somebody else
// still holds them. PARAM: the constants of `Step` in backend/optimize.rs, as floats, after what `PARAM(0)` is.

#define K(i) AS_FLOAT(PARAM(1 + (i)))

KERNEL optimize_plain(GLOBAL float *o, GLOBAL const float *from, GLOBAL const float *g, Params p) {
    ITEM;
    float w = from[i];
    o[i] = w - K(0) * (g[i] + K(1) * w);
}

// PARAM(0) 0: momentum. 1: AdaGrad. 2: RMSprop. The constants are the rate, the penalty and three more.
KERNEL optimize_one(GLOBAL float *o, GLOBAL float *s, GLOBAL const float *from, GLOBAL const float *g, Params p) {
    ITEM;
    float w = from[i], x = g[i] + K(1) * w, v = s[i], d;
    if (PARAM(0) == 0) {
        v = K(2) * v + K(3) * x;
        d = K(4) != 0 ? x + K(2) * v : v;
    } else {
        v = PARAM(0) == 1 ? v + x * x : K(2) * v + K(3) * (x * x);
        d = x / (F(sqrt)(v) + K(4));
    }
    s[i] = v;
    o[i] = w - K(0) * d;
}

// The constants are the rate over 1 - beta1^t, the penalty, both betas, 1 / sqrt(1 - beta2^t), epsilon and
// what is left of the weight after its decay.
KERNEL optimize_adam(GLOBAL float *o, GLOBAL float *m, GLOBAL float *v, GLOBAL const float *from,
                     GLOBAL const float *g, Params p) {
    ITEM;
    float w = from[i], x = g[i] + K(1) * w;
    float a = K(2) * m[i] + (1 - K(2)) * x, b = K(3) * v[i] + (1 - K(3)) * (x * x);
    m[i] = a;
    v[i] = b;
    o[i] = K(6) * w - K(0) * (a / (F(sqrt)(b) * K(4) + K(5)));
}
