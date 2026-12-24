// One matrix per active group. Store by column so adjacent rows use adjacent banks.
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#endif
KERNEL cholesky_batch(GLOBAL float* o, GLOBAL const float* a, Params p) {
    const idx batch = GROUP_ID, n = PARAM(0), lane = LOCAL_ID;
    if (batch >= PARAM(1)) return;
    SHARED float l[4096];
    const idx base = batch*n*n;
    for (idx t = lane; t < n*n; t += GROUP) {
        const idx i = t/n, j = t%n;
        l[j*n+i] = i >= j ? a[base+t] : 0.0f;
    }
    WAIT;
    for (idx k = 0; k < n; ++k) {
        const idx col = k*n;
        const float d = l[col+k];
        const float root = d > 0.0f && AS_BITS(d) < 0x7f800000u ? F(sqrt)(d) : 0.0f;
        for (idx i = k+1+lane; i < n; i += GROUP)
            l[col+i] /= root > 0.0f ? root : 1.0f;
        WAIT;
        // Only now can the pivot be overwritten. The update excludes column k.
        if (lane == 0) l[col+k] = root;
        for (idx t = col+n+lane; t < n*n; t += GROUP) {
            const idx i = t%n, j = t/n;
            if (i >= j) l[t] = FMA(-l[col+i], l[col+j], l[t]);
        }
        WAIT;
    }
    for (idx t = lane; t < n*n; t += GROUP) o[base+t] = l[(t%n)*n+t/n];
}
