// ---- Products with packed weights ----
//
// C = A W^T with W as it is stored, one of the types above, and A in floats. A weight is read and
// unpacked once for up to 16 rows of A.
//
// What decides the speed is how many cache lines a load of 32 neighbouring items touches. Here 8 of
// them take 4 values each of the same run of 32, so they share a line of A and a block of W, and the
// four eights of the 32 take the same run of other rows of W: one line of A for all. SHARES times 32
// items share the runs of a row.

#if GROUP >= 256
#define SHARES 8
#else
#define SHARES (GROUP / 32)
#endif
// Rows of W per item.
#define ROWS_W 4

// Item q of every 8 has 8 sums in x, and leaves in x[0] the total of x[q] over the eight.
#ifdef __OPENCL_VERSION__
#define EIGHTS(x, r, t) { \
    UNROLL for (int f_ = 0; f_ < 8; f_++) r[(t) * 8 + f_] = (x)[f_]; \
    SYNC; \
    (x)[0] = 0.0f; \
    UNROLL for (int f_ = 0; f_ < 8; f_++) (x)[0] += r[((t) / 8 * 8 + f_) * 8 + (t) % 8]; \
    SYNC; \
}
#else
#ifdef __HIP__
#define SWAP(x, d) __shfl_xor(x, d)
#else
#define SWAP(x, d) __shfl_xor_sync(0xFFFFFFFFu, x, d)
#endif
// Each step swaps halves with the item at that distance and adds up what is left.
#define EIGHTS(x, r, t) \
    UNROLL for (int h_ = 4; h_ > 0; h_ /= 2) \
        UNROLL for (int f_ = 0; f_ < h_; f_++) { \
            float keep_ = (t) & h_ ? (x)[f_ + h_] : (x)[f_], send_ = (t) & h_ ? (x)[f_] : (x)[f_ + h_]; \
            (x)[f_] = keep_ + SWAP(send_, h_); \
        }
#endif

// Elements 4q..4q+4 of run s of a block. Halves have blocks of a run.
INLINE float4 packed4(const int T, GLOBAL const ushort* w, idx s, idx q) {
    float4 y;
    if (T <= T_BF16) {
        // Two at a time: rows are whole runs, so this is aligned.
        GLOBAL const idx* h = (GLOBAL const idx*)w + q * 2;
        idx a = h[0], b = h[1];
        y.x = half_to_f32(T, a & 0xFFFF);
        y.y = half_to_f32(T, a >> 16);
        y.z = half_to_f32(T, b & 0xFFFF);
        y.w = half_to_f32(T, b >> 16);
        return y;
    }
    float d = scale(T, w, s, q / 4), shift = offset(T, w, s, q / 4);
    idx c = codes(T, w, s, q);
    y.x = FMA((float)((int)(c & 255) - ZERO(T)), d, shift);
    y.y = FMA((float)((int)((c >> 8) & 255) - ZERO(T)), d, shift);
    y.z = FMA((float)((int)((c >> 16) & 255) - ZERO(T)), d, shift);
    y.w = FMA((float)((int)(c >> 24) - ZERO(T)), d, shift);
    return y;
}

// v: m, k, n, tiles along m
// X is the rows of A per item. Rows are whole runs of 32, and there are ROWS_W of W or more. Both
// sides go from a row to the next by adding: an address made for each one costs a tenth more.
INLINE void packed(const int T, const int X, GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w,
                   Params p, LOCAL float* r) {
    const int Y = ROWS_W, V = X * Y < 8 ? 8 : X * Y;
    idx m = p.v[0], k = p.v[1], n = p.v[2], g = GROUP_ID, t = LOCAL_ID;
    idx q = t % 8, share = t / 32 % SHARES;
    idx team = t / 32 / SHARES * 4 + t / 8 % 4, teams = GROUP / 8 / SHARES;
    idx i0 = g % p.v[3] * X, j0 = (g / p.v[3] * teams + team) * Y;
    bool some = j0 < n;
    // The last ones are done twice if they do not fill an item.
    if (j0 + Y > n) j0 = n - Y;
    float acc[64];
    UNROLL for (int e = 0; e < V; e++) acc[e] = 0.0f;
    if (some) {
        const int R = T <= T_BF16 ? 1 : RUNS(T), S = T <= T_BF16 ? 32 : WORDS(T);
        idx rows = m - i0, first = j0 * (k / 32);
        a += i0 * k + q * 4;
        for (idx run = share; run < k / 32; run += SHARES) {
            float4 y[ROWS_W];
            // A row of MXFP4 may start in the middle of a pair of blocks.
            GLOBAL const ushort* b = w + (T == T_MXFP4 ? 0 : (first + run) / R * S);
            UNROLL for (int j = 0; j < Y; j++) {
                if (T == T_MXFP4) {
                    idx at = first + j * (k / 32) + run;
                    y[j] = packed4(T, w + at / R * S, at % R, q);
                } else {
                    y[j] = packed4(T, b, run % R, q);
                    b += k / 32 / R * S;
                }
            }
            GLOBAL const float* from_a = a + run * 32;
            UNROLL for (int i = 0; i < X; i++) {
                // Aligned, which `vload4` would not assume. Rows past the end read the last one:
                // their results are not written.
                float4 x = *(GLOBAL const float4*)from_a;
                from_a += i + 1 < rows ? k : 0;
                UNROLL for (int j = 0; j < Y; j++) {
                    float s = acc[i * Y + j];
                    acc[i * Y + j] = FMA(x.x, y[j].x, FMA(x.y, y[j].y, FMA(x.z, y[j].z, FMA(x.w, y[j].w, s))));
                }
            }
        }
    }
    UNROLL for (int e = 0; e < V; e += 8) EIGHTS(acc + e, r, t)
    // The shares of each sum are 32 items apart.
    UNROLL for (int e = 0; e < V; e += 8) r[e / 8 * GROUP + t] = acc[e];
    SYNC;
    if (share == 0 && some) {
        UNROLL for (int e = 0; e < V; e += 8) {
            float s = acc[e];
            UNROLL for (int f = 1; f < SHARES; f++) s += r[e / 8 * GROUP + t + f * 32];
            idx i = i0 + (e + q) / Y, j = j0 + (e + q) % Y;
            if (e + q < X * Y && i < m) o[i * n + j] = s;
        }
    }
}

// The same with 32 neighbouring items along a row of W, a run each, or an element each for halves.
// For rows of halves that are not whole runs, and for one row of A on GPUs that share the memory of
// the CPU, which read one long piece faster than several short ones.
INLINE void packed_loose(const int T, const int X, GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w,
                         Params p, LOCAL float* r) {
    idx m = p.v[0], k = p.v[1], n = p.v[2], g = GROUP_ID, t = LOCAL_ID, lane = t % 32;
    idx i0 = g % p.v[3] * X, j = g / p.v[3] * (GROUP / 32) + t / 32;
    float acc[4];
    idx row[4];
    UNROLL for (int i = 0; i < X; i++) {
        acc[i] = 0.0f;
        row[i] = (i0 + i < m ? i0 + i : m - 1) * k;
    }
    if (j < n && T > T_BF16) {
        idx first = j * (k / 32);
        for (idx run = lane; run < k / 32; run += 32) {
            GLOBAL const ushort* b = w + (first + run) / RUNS(T) * WORDS(T);
            UNROLL for (idx q = 0; q < 8; q++) {
                float4 y = packed4(T, b, (first + run) % RUNS(T), q);
                UNROLL for (int i = 0; i < X; i++) {
                    float4 x = *(GLOBAL const float4*)(a + row[i] + run * 32 + q * 4);
                    acc[i] = FMA(x.x, y.x, FMA(x.y, y.y, FMA(x.z, y.z, FMA(x.w, y.w, acc[i]))));
                }
            }
        }
    } else if (j < n) {
        w += j * k;
        for (idx l = lane; l < k; l += 32) {
            float y = half_to_f32(T, w[l]);
            UNROLL for (int i = 0; i < X; i++) acc[i] = FMA(a[row[i] + l], y, acc[i]);
        }
    }
    UNROLL for (int i = 0; i < X; i++) r[t * 4 + i] = acc[i];
    SYNC;
    for (idx d = 16; d > 0; d /= 2) {
        if (lane < d) UNROLL for (int i = 0; i < X; i++) r[t * 4 + i] += r[(t + d) * 4 + i];
        SYNC;
    }
    if (lane == 0 && j < n)
        UNROLL for (int i = 0; i < X; i++)
            if (i0 + i < m) o[(i0 + i) * n + j] = r[t * 4 + i];
}

#define PACKED(name, T, X) \
KERNEL BOUNDS name(GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w, Params p) { \
    SHARED float r[8 * GROUP]; \
    packed(T, X, o, a, w, p, r); \
}
#define LOOSE(name, T, X) \
KERNEL BOUNDS name(GLOBAL float* o, GLOBAL const float* a, GLOBAL const ushort* w, Params p) { \
    SHARED float r[4 * GROUP]; \
    packed_loose(T, X, o, a, w, p, r); \
}
