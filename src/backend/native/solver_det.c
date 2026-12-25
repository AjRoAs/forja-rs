// Determinants from factors with their pivots (from 1): `count` values, and then 1 for each matrix
// whose pivots are all finite and not 0. Parameters: order, matrices.
KERNEL solver_det(GLOBAL float* o, GLOBAL const float* a, GLOBAL const int* pivots, Params p) {
    ITEM;
    const idx n = PARAM(0), count = PARAM(1), g = i % count;
    // Mantissa and exponent apart: partial products may leave the range.
    float mantissa = 1.0f;
    int exponent = 0, negative = 0, good = 1;
    for (idx k = 0; k < n; ++k) {
        const float d = a[g * n * n + k * (n + 1)];
        float v = F(fabs)(d);
        good &= v > 0.0f && AS_BITS(v) < 0x7f800000u;
        negative ^= (d < 0.0f) ^ (pivots[g * n + k] != (int)k + 1);
        if (v < 1e-30f) {
            v *= 1.8446744e19f;
            exponent -= 64;
        }
        const idx bits = AS_BITS(v);
        exponent += (int)(bits >> 23) - 127;
        mantissa *= AS_FLOAT((bits & 0x7fffffu) | 0x3f800000u);
        if (mantissa >= 2.0f) {
            mantissa *= 0.5f;
            ++exponent;
        }
    }
    if (i < count) o[i] = F(ldexp)(negative ? -mantissa : mantissa, exponent);
    else o[i] = good ? 1.0f : 0.0f;
}
