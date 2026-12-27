// `logf` for HIP, before any program that takes a logarithm. In ROCm 7.14 the last bit of its own depends on what is around
// the call, so an operation gave other bits alone than fused with the next one. This is `f_ln` of `curve.rs` with the numbers
// that it leaves out: those below the normal ones, zeros, negative numbers, infinities and NaN are those of C.
static __device__ __inline__ float amd_log(float x) {
    // A product joined with a later sum is what changed the bits.
#pragma clang fp contract(off)
    bool low = x < 1.17549435e-38f;
    unsigned int bits = __builtin_bit_cast(unsigned int, low ? x * 8388608.0f : x);
    int e = (int)(bits - 0x3f3504f3u) >> 23;
    float m = __builtin_bit_cast(float, bits - ((unsigned int)e << 23)) - 1.0f, z = m * m;
    float n = (float)(low ? e - 23 : e);
    float y = 7.0376836e-2f;
    y = __builtin_fmaf(y, m, -1.151461e-1f);
    y = __builtin_fmaf(y, m, 1.1676999e-1f);
    y = __builtin_fmaf(y, m, -1.2420141e-1f);
    y = __builtin_fmaf(y, m, 1.4249323e-1f);
    y = __builtin_fmaf(y, m, -1.6668057e-1f);
    y = __builtin_fmaf(y, m, 2.0000715e-1f);
    y = __builtin_fmaf(y, m, -2.4999994e-1f);
    y = __builtin_fmaf(y, m, 3.333333e-1f);
    y = __builtin_fmaf(z, -0.5f, __builtin_fmaf(m * z, y, n * -2.1219444e-4f));
    y = __builtin_fmaf(n, 0.6933594f, m + y);
    if (!(x > 0.0f && x <= 3.4028235e38f)) y = x == 0.0f ? -__builtin_inff() : x < 0.0f ? __builtin_nanf("") : x;
    return y;
}
#define logf amd_log
