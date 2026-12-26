// The weights of recurrent_units.c: a group takes a row, finds the power of two that brings its largest value to between 1 and
// 2, and writes the row in F16 where the registers of `units_step` take it from, and that power after all the rows.
// v: 0 columns, 1 rows.
#ifdef __OPENCL_VERSION__
#define RP_SHARED __local
#define RP_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define RP_ASM __asm__
#else
#define RP_SHARED __shared__
#define RP_SYNC __syncthreads()
#define RP_ASM asm
#endif
#define RP_HALF(to, x) { ushort y_; RP_ASM("cvt.rn.f16.f32 %0, %1;" : "=h"(y_) : "f"(x)); to = y_; }
KERNEL units_pack(GLOBAL idx* o, GLOBAL const float* a, Params p) {
    RP_SHARED idx most[GROUP];
    idx n = p.v[0], row = GROUP_ID, t = LOCAL_ID, m = 0, unit = row % n;
    a += row * n;
    for (idx k = t; k < n; k += GROUP) {
        idx x = AS_BITS(a[k]) & 0x7FFFFFFFu;
        // Infinity and NaN stay what they are.
        if (x < 0x7F800000u && x > m) m = x;
    }
    most[t] = m;
    RP_SYNC;
    for (idx far = GROUP / 2; far; far /= 2) {
        if (t < far && most[t + far] > most[t]) most[t] = most[t + far];
        RP_SYNC;
    }
    m = most[0] & 0x7F800000u;
    float size = AS_FLOAT(m < 0x800000u ? 0x800000u : m);
    if (t == 0) o[p.v[1] * (n / 2) + row] = AS_BITS(size);
    o += (row / n * (n / 16) + unit / 16) * (n / 16) * 128;
    for (idx k = t * 2; k < n; k += 2 * GROUP) {
        idx x, y;
        RP_HALF(x, a[k] / size)
        RP_HALF(y, a[k + 1] / size)
        o[k / 16 * 128 + (unit % 8 * 4 + k % 8 / 2) * 4 + unit % 16 / 8 * 2 + k % 16 / 8] = x | y << 16;
    }
}
