// Attention of many queries (src/tensor/sequence.rs, src/backend/native/attention.rs) without its scores ever leaving the
// group: 64 queries against 64 keys at a time, whose exponentials weigh the values at once. Sums are
// kept relative to the largest score so far, as `attend` in kernels.c does for a single query.
#if GROUP == 256 && !defined(__HIP__)
#ifdef __OPENCL_VERSION__
#define AT_SHARED __local
#define AT_LOCAL __local
#define AT_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define AT_LOAD4(p) vload4(0, p)
#define AT_BOUNDS
#else
#define AT_SHARED __shared__
#define AT_LOCAL
#define AT_SYNC __syncthreads()
#define AT_LOAD4(p) (*(const float4*)(p))
#define AT_BOUNDS __launch_bounds__(GROUP, 2)
#endif
#define AT_UNROLL _Pragma("unroll")
// Row length of the local tiles: padding spreads stores over all banks.
#define AT_SPAN 68
#define AT_LOW (-3.4028235e38f)

// Keys and values go through a buffer of two parts, 16 numbers deep: one is filled while the other is
// used. A part of keys has 16 of their columns, one of values has 16 of them.
#define AT_KEYS(j0, c) \
    AT_UNROLL for (int e = 0; e < 4; e++) { \
        idx l_ = (j0) + t / 16 + e * 16; \
        next[e] = l_ < last ? k[l_ * d + (c) * 16 + t % 16] : 0.0f; \
    }
#define AT_VALUES(j0, c) \
    AT_UNROLL for (int e = 0; e < 4; e++) { \
        idx l_ = (j0) + (c) * 16 + t / 64 + e * 4; \
        next[e] = l_ < last && t % 64 < d ? v[l_ * d + t % 64] : 0.0f; \
    }
#define AT_STORE_KEYS(b) AT_UNROLL for (int e = 0; e < 4; e++) st[((b) * 16 + t % 16) * AT_SPAN + t / 16 + e * 16] = next[e];
#define AT_STORE_VALUES(b) AT_UNROLL for (int e = 0; e < 4; e++) st[((b) * 16 + t / 64 + e * 4) * AT_SPAN + t % 64] = next[e];
// acc += x y^T for 16 numbers of each side.
#define AT_PRODUCT(acc, left) { \
        AT_LOCAL const float* ta = (left) + ty * 4; \
        AT_LOCAL const float* tb = st + buf * 16 * AT_SPAN + tx * 4; \
        AT_UNROLL for (int kk = 0; kk < 16; kk++) { \
            float4 x_ = AT_LOAD4(ta + kk * AT_SPAN), y_ = AT_LOAD4(tb + kk * AT_SPAN); \
            float x[4], y[4]; \
            x[0] = x_.x; x[1] = x_.y; x[2] = x_.z; x[3] = x_.w; \
            y[0] = y_.x; y[1] = y_.y; y[2] = y_.z; y[3] = y_.w; \
            AT_UNROLL for (int r = 0; r < 4; r++) \
                AT_UNROLL for (int c = 0; c < 4; c++) acc[r * 4 + c] = FMA(x[r], y[c], acc[r * 4 + c]); \
        } \
    }
// Joins what the 16 items of each row have, value[r] for each of an item's 4 rows.
#define AT_JOIN(x, y, op) ((op) ? ((y) > (x) ? (y) : (x)) : (x) + (y))
#define AT_REDUCE(value, op) { \
        AT_UNROLL for (int r = 0; r < 4; r++) red[(ty * 4 + r) * 16 + tx] = value[r]; \
        AT_SYNC; \
        if (tx < 4) AT_UNROLL for (int r = 0; r < 4; r++) { \
            AT_LOCAL float* at_ = red + (ty * 4 + r) * 16 + tx; \
            float u_ = AT_JOIN(at_[0], at_[4], op), w_ = AT_JOIN(at_[8], at_[12], op); \
            at_[0] = AT_JOIN(u_, w_, op); \
        } \
        AT_SYNC; \
        if (tx == 0) AT_UNROLL for (int r = 0; r < 4; r++) { \
            AT_LOCAL float* at_ = red + (ty * 4 + r) * 16; \
            float u_ = AT_JOIN(at_[0], at_[1], op), w_ = AT_JOIN(at_[2], at_[3], op); \
            at_[0] = AT_JOIN(u_, w_, op); \
        } \
        AT_SYNC; \
        AT_UNROLL for (int r = 0; r < 4; r++) value[r] = red[(ty * 4 + r) * 16]; \
    }

// Parameters: heads, key heads, queries, keys, room, d (a multiple of 16 up to 64), causal, scale, mask (0
// none, 1 of words that are not 0 where a query sees a key, 2 to add to the scores), its strides along batch,
// heads, queries and keys. q and o [batch * heads, queries, d], k and v [batch * key heads, room, d].
KERNEL AT_BOUNDS attend_tiles(GLOBAL float* o, GLOBAL const float* q, GLOBAL const float* k, GLOBAL const float* v,
                              GLOBAL const idx* mask, Params p) {
    AT_SHARED float qs[64 * AT_SPAN] __attribute__((aligned(16)));
    AT_SHARED float ps[64 * AT_SPAN] __attribute__((aligned(16)));
    AT_SHARED float st[32 * AT_SPAN] __attribute__((aligned(16)));
    AT_SHARED float red[64 * 16];
    idx g = GROUP_ID, t = LOCAL_ID, heads = PARAM(0), kv = PARAM(1), tq = PARAM(2), tk = PARAM(3), d = PARAM(5);
    idx tiles = (tq + 63) / 64, head = g / tiles, row0 = g % tiles * 64;
    idx rows = tq - row0 < 64 ? tq - row0 : 64;
    // Query r of the tile sees seen + r keys if causal.
    idx causal = PARAM(6), seen = causal ? tk - tq + row0 + 1 : tk, last = causal ? seen + rows - 1 : tk;
    idx kind = PARAM(8), from = (head / heads * kv + head % heads / (heads / kv)) * PARAM(4) * d;
    float scale = AS_FLOAT(PARAM(7));
    q += (head * tq + row0) * d;
    o += (head * tq + row0) * d;
    k += from;
    v += from;
    mask += head / heads * PARAM(9) + head % heads * PARAM(10) + row0 * PARAM(11);
    // Each run of 32 items covers 8 x 4 positions, as in `product` of kernels.c.
    idx w = t / 32, tx = w % 2 * 8 + t % 8, ty = w / 2 * 4 + t % 32 / 8;
    for (idx i = t; i < 64 * d; i += GROUP) qs[i % d * AT_SPAN + i / d] = i / d < rows ? q[i] : 0.0f;

    float acc[16], top[4], total[4], next[4];
    AT_UNROLL for (int e = 0; e < 16; e++) acc[e] = 0.0f;
    AT_UNROLL for (int r = 0; r < 4; r++) { top[r] = AT_LOW; total[r] = 0.0f; }
    idx buf = 0, deep = d / 16;
    AT_KEYS(0, 0)
    AT_STORE_KEYS(0)
    AT_SYNC;
    for (idx j0 = 0; j0 < last; j0 += 64) {
        float s[16], m[4];
        AT_UNROLL for (int e = 0; e < 16; e++) s[e] = 0.0f;
        for (idx c = 0; c < deep; c++) {
            if (c + 1 < deep) { AT_KEYS(j0, c + 1) } else { AT_VALUES(j0, 0) }
            AT_PRODUCT(s, qs + c * 16 * AT_SPAN)
            if (c + 1 < deep) { AT_STORE_KEYS(buf ^ 1) } else { AT_STORE_VALUES(buf ^ 1) }
            AT_SYNC;
            buf ^= 1;
        }
        AT_UNROLL for (int r = 0; r < 4; r++) {
            idx row = ty * 4 + r;
            m[r] = AT_LOW;
            AT_UNROLL for (int c = 0; c < 4; c++) {
                idx j = j0 + tx * 4 + c;
                float x = s[r * 4 + c] * scale;
                bool sees = j < (causal ? seen + row : tk);
                if (kind && sees && row < rows) {
                    idx word = mask[row * PARAM(11) + j * PARAM(12)];
                    if (kind == 1) sees = word != 0;
                    else x += AS_FLOAT(word);
                }
                x = sees ? x : AS_FLOAT(0xFF800000u);
                s[r * 4 + c] = x;
                m[r] = x > m[r] ? x : m[r];
            }
        }
        AT_REDUCE(m, 1)
        AT_UNROLL for (int r = 0; r < 4; r++) {
            float now = m[r] > top[r] ? m[r] : top[r], fade = F(exp)(top[r] - now), sum = 0.0f;
            top[r] = now;
            AT_UNROLL for (int c = 0; c < 4; c++) {
                float e = F(exp)(s[r * 4 + c] - now);
                ps[(tx * 4 + c) * AT_SPAN + ty * 4 + r] = e;
                sum += e;
                acc[r * 4 + c] *= fade;
            }
            total[r] = total[r] * fade + sum;
        }
        AT_SYNC;
        for (idx c = 0; c < 4; c++) {
            if (c < 3) { AT_VALUES(j0, c + 1) } else { AT_KEYS(j0 + 64, 0) }
            AT_PRODUCT(acc, ps + c * 16 * AT_SPAN)
            if (c < 3) { AT_STORE_VALUES(buf ^ 1) } else { AT_STORE_KEYS(buf ^ 1) }
            AT_SYNC;
            buf ^= 1;
        }
    }
    AT_REDUCE(total, 0)
    AT_UNROLL for (int r = 0; r < 4; r++)
        AT_UNROLL for (int c = 0; c < 4; c++)
            if (ty * 4 + r < rows && tx * 4 + c < d) o[(ty * 4 + r) * d + tx * 4 + c] = acc[r * 4 + c] / total[r];
}
#endif
