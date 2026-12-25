// The diagonal blocks of the Cholesky factorization in `tensor/blocked.rs`: one group does a block
// of at most 64 columns, and the rest of the work goes through the device's matrix product.
#ifdef __OPENCL_VERSION__
#define SHARED __local
#define WAIT barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#else
#define SHARED __shared__
#define WAIT __syncthreads()
#endif

// The lower triangle `l` of a `b x b` block and the inverse of `l`, one after the other. A pivot
// that is not positive and finite becomes 0, which the caller sees on the diagonal.
KERNEL chol_block(GLOBAL float* o, GLOBAL const float* a, Params p) {
    const idx b = PARAM(0), lane = LOCAL_ID;
    if (GROUP_ID != 0) return;
    SHARED float l[4096];
    for (idx t = lane; t < b*b; t += GROUP) {
        const idx i = t/b, j = t%b;
        l[j*b+i] = i >= j ? a[t] : 0.0f;
    }
    WAIT;
    for (idx k = 0; k < b; ++k) {
        const idx col = k*b;
        const float d = l[col+k];
        const float root = d > 0.0f && AS_BITS(d) < 0x7f800000u ? F(sqrt)(d) : 0.0f;
        for (idx i = k+1+lane; i < b; i += GROUP)
            l[col+i] /= root > 0.0f ? root : 1.0f;
        WAIT;
        if (lane == 0) l[col+k] = root;
        for (idx t = col+b+lane; t < b*b; t += GROUP) {
            const idx i = t%b, j = t/b;
            if (i >= j) l[t] = FMA(-l[col+i], l[col+j], l[t]);
        }
        WAIT;
    }
    for (idx t = lane; t < b*b; t += GROUP) o[t] = l[(t%b)*b+t/b];
    // Column j of the inverse solves l x = e_j; each item keeps its own column.
    GLOBAL float* inv = o + b*b;
    for (idx j = lane; j < b; j += GROUP) {
        for (idx i = 0; i < b; ++i) {
            if (i < j) { inv[i*b+j] = 0.0f; continue; }
            float s = i == j ? 1.0f : 0.0f;
            for (idx k = j; k < i; ++k) s = FMA(-l[k*b+i], inv[k*b+j], s);
            inv[i*b+j] = s / l[i*b+i];
        }
    }
}
