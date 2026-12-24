// Panels of the blocked factorizations in `tensor/linalg.rs`: one group does a block of at most
// 64 columns, and the rest of the work goes through the device's matrix product.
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

// LU with partial pivoting of an `r x b` panel, row-major. Writes the factored panel, the `b`
// pivots as row numbers of the panel, and the inverses of its unit lower and of its upper square.
// Group `g` does panel `g` of `PARAM(2)` (a batch of small matrices is one panel each).
KERNEL lu_panel(GLOBAL float* o, GLOBAL const float* a, Params p) {
    const idx r = PARAM(0), b = PARAM(1), lane = LOCAL_ID, g = GROUP_ID;
    if (g >= PARAM(2)) return;
    a += g*r*b;
    o += g*(r*b + b + 2*b*b);
    SHARED float best[GROUP];
    SHARED idx where[GROUP];
    SHARED idx pick;
    for (idx t = lane; t < r*b; t += GROUP) o[t] = a[t];
    WAIT;
    GLOBAL float* piv = o + r*b;
    for (idx j = 0; j < b; ++j) {
        // The first row of largest magnitude; NaN is never larger, as in LAPACK's isamax.
        float v = -1.0f;
        idx at = j;
        for (idx i = j+lane; i < r; i += GROUP) {
            const float x = F(fabs)(o[i*b+j]);
            if (x > v) { v = x; at = i; }
        }
        best[lane] = v;
        where[lane] = at;
        WAIT;
        for (idx s = GROUP/2; s > 0; s >>= 1) {
            if (lane < s) {
                const float w = best[lane+s];
                const idx wa = where[lane+s];
                if (w > best[lane] || (w == best[lane] && wa < where[lane])) {
                    best[lane] = w;
                    where[lane] = wa;
                }
            }
            WAIT;
        }
        // A NaN pivot stays, as in the host's loop that starts from it.
        if (lane == 0)
            pick = best[0] < 0.0f || (AS_BITS(o[j*b+j]) & 0x7fffffffu) > 0x7f800000u ? j : where[0];
        WAIT;
        const idx q = pick;
        if (q != j)
            for (idx c = lane; c < b; c += GROUP) {
                const float x = o[j*b+c];
                o[j*b+c] = o[q*b+c];
                o[q*b+c] = x;
            }
        if (lane == 0) piv[j] = (float)q;
        WAIT;
        const float d = o[j*b+j];
        if (d != 0.0f)
            for (idx i = j+1+lane; i < r; i += GROUP) o[i*b+j] /= d;
        WAIT;
        // A zero pivot means a zero column: the host skips the step, so as not to make 0 * inf.
        const idx w = d != 0.0f ? b-j-1 : 0;
        for (idx t = lane; t < (r-j-1)*w; t += GROUP) {
            const idx i = j+1+t/w, c = j+1+t%w;
            o[i*b+c] = FMA(-o[i*b+j], o[j*b+c], o[i*b+c]);
        }
        WAIT;
    }
    GLOBAL float* il = piv + b;
    GLOBAL float* iu = il + b*b;
    for (idx j = lane; j < 2*b; j += GROUP) {
        if (j < b) {
            for (idx i = 0; i < b; ++i) {
                float s = i == j ? 1.0f : 0.0f;
                if (i > j)
                    for (idx k = j; k < i; ++k) s = FMA(-o[i*b+k], il[k*b+j], s);
                il[i*b+j] = s;
            }
        } else {
            const idx c = j-b;
            for (idx i = b; i-- > 0;) {
                if (i > c) { iu[i*b+c] = 0.0f; continue; }
                float s = i == c ? 1.0f : 0.0f;
                for (idx k = i+1; k <= c; ++k) s = FMA(-o[i*b+k], iu[k*b+c], s);
                iu[i*b+c] = s / o[i*b+i];
            }
        }
    }
}

// The `r x n` rows below a panel after its row swaps, with the factored panel in columns
// `k..k+b`. Inputs: the rows, and the output of `lu_panel`.
KERNEL lu_swap(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* f, Params p) {
    ITEM;
    const idx n = PARAM(0), k = PARAM(1), b = PARAM(2), r = PARAM(3);
    const idx row = i/n, c = i%n;
    if (c >= k && c < k+b) { o[i] = f[row*b+c-k]; return; }
    idx at = row;
    for (idx j = b; j-- > 0;) {
        const idx q = (idx)f[r*b+j];
        if (at == j) at = q; else if (at == q) at = j;
    }
    o[i] = a[at*n+c];
}
