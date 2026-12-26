// `powf` for HIP, before any program that raises to a power. That of ROCm 7.2 is so long that an integrated GPU waits for it
// and not for the memory: 16.8 M values took 2.6 ms on a Radeon 880M and take 2.0 here, as long as a copy. The largest error
// in 16.8 M powers of all sizes was 1.08 units of the last place, and 1.33 with ROCm's.
//
// |x|^y = 2^(y * log2 |x|), with the logarithm in two numbers: next to an exponent of 100 a single one has no digits left for
// the fraction. Infinities, NaN, zeros and negative bases are those of C.
static __device__ __inline__ float amd_pow(float x, float y) {
    // A product joined with a later sum would count what its rounding left out twice.
#pragma clang fp contract(off)
    float ax = __builtin_fabsf(x);
    int e;
    // From 0.5 to 1, also for numbers below the normal ones; then from sqrt(1/2) to sqrt(2).
    float m = __builtin_frexpf(ax, &e);
    bool low = m < 0.70710678f;
    m = low ? m + m : m;
    float whole = (float)(low ? e - 1 : e);
    // log m = 2 atanh(s) with s = (m - 1) / (m + 1). `rest` is what the roundings of `m + 1` and of `s` left out.
    float f = m - 1.0f, d = m + 1.0f, r = __builtin_amdgcn_rcpf(d);
    float s = f * r;
    float rest = __builtin_fmaf(-s, m - (d - 1.0f), __builtin_fmaf(-s, d, f)) * r;
    // atanh(s) / s = 1 + z / 3 + z^2 * series, z = s^2. What one number loses of `z / 3` would count, so it takes two too.
    float z = s * s, zl = __builtin_fmaf(s, s, -z) + 2.0f * s * rest;
    float series = __builtin_fmaf(__builtin_fmaf(0.11708593f, z, 0.142736008f), z, 0.200000757f);
    float u = z * 0.333333343f;
    float ul = __builtin_fmaf(z, 0.333333343f, -u) + __builtin_fmaf(zl, 0.333333343f, z * __builtin_fmaf(z, series, -9.934108e-9f));
    // Times 2 / ln 2, which does not fit in one number either, and plus the exponent, from the largest to the smallest.
    float h = s * 2.88539004f, hl = __builtin_fmaf(s, 2.88539004f, -h) + __builtin_fmaf(2.88539004f, rest, s * 3.85192598e-8f);
    float g = h * u, gl = __builtin_fmaf(h, u, -g) + __builtin_fmaf(h, ul, __builtin_fmaf(hl, u, hl));
    float a = whole + h, b = a + g;
    float l = (h - (a - whole)) + (g - (b - a)) + gl;
    float log = b + l;
    l -= log - b;
    bool plain = ax > 0.0f && ax < __builtin_inff();
    log = plain ? log : ax == 0.0f ? -__builtin_inff() : ax;
    float p = y * log;
    bool fits = __builtin_fabsf(p) < 200.0f;
    float q = fits ? __builtin_fmaf(y, log, -p) + y * l : 0.0f;
    p = fits ? p : p > 0.0f ? 200.0f : -200.0f;
    float n = __builtin_rintf(p);
    float t = (p - n) + q;
    // 2^t, to 2e-9.
    float v = 1.5476571e-4f;
    v = __builtin_fmaf(v, t, 1.34005026e-3f);
    v = __builtin_fmaf(v, t, 9.61800297e-3f);
    v = __builtin_fmaf(v, t, 5.55032724e-2f);
    v = __builtin_fmaf(v, t, 0.240226514f);
    v = __builtin_fmaf(v, t, 0.693147206f);
    v = __builtin_ldexpf(__builtin_fmaf(v, t, 1.0f), (int)n);
    if (__builtin_signbit(x)) {
        bool integer = __builtin_rintf(y) == y;
        bool odd = integer && __builtin_rintf(y * 0.5f) != y * 0.5f;
        v = odd ? -v : integer || !plain ? v : __builtin_nanf("");
    }
    v = x != x || y != y ? x + y : v;
    return y == 0.0f || x == 1.0f || (ax == 1.0f && __builtin_isinf(y)) ? 1.0f : v;
}
#define powf amd_pow
