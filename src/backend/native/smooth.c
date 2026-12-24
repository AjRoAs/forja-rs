// e = exp(-abs(x)) stays in [0,1]. For Mish, cancel the logarithm
// analytically: tanh(log(1+u)) = u*(2+u)/(2+u*(2+u)).
KERNEL smooth_plus(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    float x = a[i];
    o[i] = (x > 0 ? x : 0) + F(log1p)(F(exp)(-F(fabs)(x)));
}
KERNEL smooth_plus_grad(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* g, Params p) {
    ITEM;
    float x = a[i], e = F(exp)(-F(fabs)(x));
    o[i] = g[i] * ((x > 0 ? 1 : e) / (1 + e));
}
KERNEL smooth_mish(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    float x = a[i], e = F(exp)(-F(fabs)(x));
    float n = x > 0 ? 1 + 2*e : e*(2 + e);
    o[i] = x * (n / (n + (x > 0 ? 2*e*e : 2)));
}
KERNEL smooth_mish_grad(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* g, Params p) {
    ITEM;
    float x = a[i], e = F(exp)(-F(fabs)(x));
    float n = 1 + 2*e, d = n + 2*e*e, h = 2 + e*(2 + e);
    float poly = (4 + 4*x) + e*((6 + 4*x) + e*(4 + e));
    o[i] = g[i] * (x > 0 ? n/d + x*(4*e*e*(1+e)/(d*d)) : e*(poly/(h*h)));
}
