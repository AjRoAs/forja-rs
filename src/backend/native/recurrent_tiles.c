// A step of a recurrent layer and of its gradient, as in recurrent.c, for the cards of NVIDIA: an item multiplies
// tiles of 4 rows by 4 sequences, and reads weights and states straight from the cache of its core. With the
// copies in local memory that recurrent.c makes, a step of 512 units took twice as long. Units are multiples of 4.
// TL_AHEAD: blocks of 4 columns that an item asks for before it uses the first. The compiler of OpenCL and that of CUDA order
// the loads each in its way: a step of 512 units takes 9 % longer in OpenCL with 4, and 5 % longer in CUDA with 8.
#ifdef __OPENCL_VERSION__
#define TL_SHARED __local
#define TL_LOCAL4 __local float4*
#define TL_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define TL_BOUNDS
#define TL_ZERO (float4)(0.0f)
#define TL_AHEAD 8
#else
#define TL_SHARED __shared__
#define TL_LOCAL4 float4*
#define TL_SYNC __syncthreads()
#define TL_BOUNDS __launch_bounds__(GROUP, 2)
#define TL_ZERO make_float4(0.0f, 0.0f, 0.0f, 0.0f)
#define TL_AHEAD 4
#endif
#define TL_UNROLL _Pragma("unroll")
// Rows of the weights, sequences, and parts of the inner axis that a group takes. The gradient has many more columns
// than rows: fewer rows in each group make enough groups for the whole card.
#define TL_SLOTS 64
#define TL_BATCH 16
#define TL_LANES (GROUP / TL_SLOTS)
#define TL_SIGMOID(x) (1.0f / (1.0f + F(exp)(-(x))))

// What both kernels start with. v: as `recurrent_step`; `lanes` is not read.
#define TL_START \
    TL_SHARED float sums[TL_LANES * TL_BATCH * TL_SLOTS] __attribute__((aligned(16))); \
    idx g = GROUP_ID, t = LOCAL_ID, all = p.v[0], time = p.v[1], n = p.v[2], gates = p.v[3], step = p.v[4]; \
    idx batch = p.v[6], wide = p.v[7], units = p.v[8], parts = p.v[9], cell = p.v[10]; \
    idx blocks = (batch + TL_BATCH - 1) / TL_BATCH, dir = g / parts / blocks, first = g / parts % blocks * TL_BATCH; \
    idx rows = batch - first < TL_BATCH ? batch - first : TL_BATCH, unit0 = g % parts * units; \
    idx back = p.v[5] ^ dir, seq = dir * batch + first; \
    idx tx = t % (TL_SLOTS / 4), ty = t / (TL_SLOTS / 4) % 4 * 4, lane = t / TL_SLOTS;

// The product of the weights by `columns` inputs of each sequence, into `sums`: [lanes, sequences, slots].
// TL_INPUT(b, j) is where inputs j..j + 4 of sequence b are. Beyond the last column the weights are 0 and the inputs
// repeat: a branch for each read made a step 1.3 times as long in OpenCL.
#define TL_PRODUCT(columns) { \
        GLOBAL const float4* w4 = (GLOBAL const float4*)w + (dir * parts + g % parts) * wide * (TL_SLOTS / 4) + lane * 4 * (TL_SLOTS / 4) + tx; \
        float a[16]; \
        TL_UNROLL for (idx e = 0; e < 16; e++) a[e] = 0.0f; \
        for (idx j0 = lane * 4; j0 < (columns); j0 += TL_AHEAD * TL_LANES * 4) { \
            float4 u[TL_AHEAD * 4], v[TL_AHEAD * 4]; \
            TL_UNROLL for (idx k = 0; k < TL_AHEAD; k++) { \
                idx j = j0 + k * TL_LANES * 4, i = j < (columns) ? j : (columns) - 4; \
                TL_UNROLL for (idx e = 0; e < 4; e++) { \
                    u[k * 4 + e] = v[k * 4 + e] = TL_ZERO; \
                    u[k * 4 + e] = w4[(j - lane * 4 + e) * (TL_SLOTS / 4)]; \
                    if (ty + e < rows) v[k * 4 + e] = *(GLOBAL const float4*)(TL_INPUT(ty + e, i)); \
                } \
            } \
            TL_UNROLL for (idx k = 0; k < TL_AHEAD; k++) TL_UNROLL for (idx e = 0; e < 4; e++) { \
                float4 y = v[k * 4 + e]; \
                TL_UNROLL for (idx c = 0; c < 4; c++) { \
                    float4 x = u[k * 4 + c]; \
                    float f = c == 0 ? y.x : c == 1 ? y.y : c == 2 ? y.z : y.w; \
                    a[4 * e] = FMA(x.x, f, a[4 * e]); \
                    a[4 * e + 1] = FMA(x.y, f, a[4 * e + 1]); \
                    a[4 * e + 2] = FMA(x.z, f, a[4 * e + 2]); \
                    a[4 * e + 3] = FMA(x.w, f, a[4 * e + 3]); \
                } \
            } \
        } \
        TL_UNROLL for (idx e = 0; e < 4; e++) { \
            float4 x; \
            x.x = a[4 * e]; x.y = a[4 * e + 1]; x.z = a[4 * e + 2]; x.w = a[4 * e + 3]; \
            ((TL_LOCAL4)sums)[(lane * TL_BATCH + ty + e) * (TL_SLOTS / 4) + tx] = x; \
        } \
        TL_SYNC; \
    }
#define TL_SUM(to, row_, slot_) { \
        to = 0.0f; \
        TL_UNROLL for (idx l_ = 0; l_ < TL_LANES; l_++) to += sums[(l_ * TL_BATCH + (row_)) * TL_SLOTS + (slot_)]; \
    }
// For every unit of the group and sequence that the item has.
#define TL_EACH(q, u) \
    for (idx k_ = t; k_ < units * TL_BATCH; k_ += GROUP) \
        for (idx q = k_ / units, u = k_ % units, once_ = 0; once_ < 1; once_++) if (q < rows && unit0 + u < n)

#define TL_INPUT(b_, j_) (h + (b_) * row + (j_))
KERNEL TL_BOUNDS tiles_step(GLOBAL float* o, GLOBAL const float* z, GLOBAL const float* w, GLOBAL const float* b, Params p) {
    TL_START
    idx at = back ? time - 1 - step : step, row = step == 0 ? n : time * n;
    GLOBAL const float* h = o + (step == 0 ? all * (time + 2) + seq : seq * time + (back ? at + 1 : at - 1)) * n;
    TL_PRODUCT(n)
    b += 2 * dir * gates * n;
    TL_EACH(q, u) {
        idx unit = unit0 + u, place = (seq + q) * time + at;
        GLOBAL const float* in = z + place * gates * n + unit;
        GLOBAL const float* bz = b + gates * n + unit;
        GLOBAL float* last = o + (all * time + seq + q) * n + unit;
        GLOBAL float* trace = o + (all * (time + 4) + place * 4) * n + unit;
        float s, v0, v1, v2, v3, g0, g1, g2, g3;
        TL_SUM(v0, q, u)
        v0 += b[unit];
        if (cell == 0) s = F(tanh)((in[0] + bz[0]) + v0);
        else {
            TL_SUM(v1, q, units + u)
            TL_SUM(v2, q, 2 * units + u)
            v2 += b[2 * n + unit];
            g0 = TL_SIGMOID((in[0] + bz[0]) + v0);
            g1 = TL_SIGMOID((in[n] + bz[n]) + (v1 + b[n + unit]));
            if (cell == 1) {
                g2 = F(tanh)((in[2 * n] + bz[2 * n]) + g0 * v2);
                g3 = v2;
                s = (1.0f - g1) * g2 + g1 * h[q * row + unit];
            } else {
                TL_SUM(v3, q, 3 * units + u)
                g2 = F(tanh)((in[2 * n] + bz[2 * n]) + v2);
                g3 = TL_SIGMOID((in[3 * n] + bz[3 * n]) + (v3 + b[3 * n + unit]));
                float now = g1 * last[all * n] + g0 * g2;
                last[all * n] = now;
                s = g3 * F(tanh)(now);
                if (p.v[11]) o[(all * (5 * time + 4) + place) * n + unit] = now;
            }
            if (p.v[11]) {
                trace[0] = g0;
                trace[n] = g1;
                trace[2 * n] = g2;
                trace[3 * n] = g3;
            }
        }
        o[place * n + unit] = s;
        if (step + 1 == time) last[0] = s;
    }
}
#undef TL_INPUT

// As `recurrent_back`.
#undef TL_SLOTS
#define TL_SLOTS 16
#undef TL_AHEAD
#define TL_AHEAD 4
#define TL_INPUT(b_, j_) \
    (cell == 1 && (j_) >= 2 * n ? o + (extra + (seq + (b_)) * time + after - 2) * n + (j_) \
                                : o + ((seq + (b_)) * time + after) * gates * n + (j_))
KERNEL TL_BOUNDS tiles_back(GLOBAL float* o, GLOBAL const float* y, GLOBAL const float* w, GLOBAL const float* grad, Params p) {
    TL_START
    idx after = back ? time - 1 - step : step, at = back ? time - step : step - 1;
    // In rows of n: the gradients of the states, what the product adds to the last gate of a GRU, and the cells.
    idx states = all * time * gates, extra = states + 3 * all, cells = all * (5 * time + 4);
    if (step < time) TL_PRODUCT(gates * n)
    TL_EACH(q, u) {
        idx unit = unit0 + u, line = seq + q, place = line * time + at, old = line * time + (back ? at + 1 : at - 1);
        GLOBAL float* sh = o + (states + line) * n + unit;
        GLOBAL float* sc = sh + all * n;
        GLOBAL float* direct = sc + all * n;
        GLOBAL float* d = o + place * gates * n + unit;
        GLOBAL const float* trace = y + (all * (time + 4) + place * 4) * n + unit;
        float dh = 0.0f;
        if (step < time) {
            TL_SUM(dh, q, u)
            if (cell == 1) dh += *direct;
        }
        if (step == 0) {
            *sh = dh;
            if (cell != 2) *sc = 0.0f;
            continue;
        }
        dh += grad[place * n + unit];
        if (step == time) dh += grad[(all * time + line) * n + unit];
        if (cell == 0) {
            float s = y[place * n + unit];
            d[0] = dh * (1.0f - s * s);
            continue;
        }
        float g0 = trace[0], g1 = trace[n], g2 = trace[2 * n], g3 = trace[3 * n];
        if (cell == 1) {
            float s = y[(step == 1 ? all * (time + 2) + line : old) * n + unit], dn = dh * (1.0f - g1) * (1.0f - g2 * g2);
            d[0] = dn * g3 * (g0 * (1.0f - g0));
            d[n] = dh * (s - g2) * (g1 * (1.0f - g1));
            d[2 * n] = dn;
            o[(extra + place) * n + unit] = dn * g0;
            *direct = dh * g1;
        } else {
            float c = F(tanh)(y[(cells + place) * n + unit]);
            float before = y[(step == 1 ? all * (time + 3) + line : cells + old) * n + unit];
            float dc = (step == time ? grad[(all * (time + 1) + line) * n + unit] : *sc) + dh * g3 * (1.0f - c * c);
            d[0] = dc * g2 * (g0 * (1.0f - g0));
            d[n] = dc * before * (g1 * (1.0f - g1));
            d[2 * n] = dc * g0 * (1.0f - g2 * g2);
            d[3 * n] = dh * c * (g3 * (1.0f - g3));
            *sc = dc * g1;
        }
    }
}
#undef TL_INPUT
