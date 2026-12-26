// The steps of a large recurrent layer on the tensor cores of NVIDIA, with TF32 on: a step of recurrent_tiles.c, whose product
// of weights and states is made by warps of 32 items from tiles of 16 x 16 values in F16. The weights are packed once
// for the whole sequence, in the order in which the registers of a warp take them; every group brings the states of its
// sequences to local memory in each step.
//
// Each row of the weights and each state is divided by a power of two that brings its largest value to between 1 and 2, and
// the sum multiplied by both: three digits stay, as in TF32, whatever their size.
//
// This text is compiled once for each kernel, after a line for each of these names:
//   GATES   rows of the weights for each unit: 1 tanh, 3 GRU, 4 LSTM
//   ACROSS  tiles of 16 units of each gate in a group
//   LANES   parts of the inner axis, each for other warps
//   RU_AHEAD  tiles that a warp asks for before it uses the first
#define RU_ITEMS (32 * GATES * ACROSS * LANES)
#ifdef __OPENCL_VERSION__
#define RU_SHARED __local
#define RU_LOCAL __local
#define RU_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define RU_ASM __asm__
#define RU_FN static inline __attribute__((always_inline))
#define RU_KERNEL __attribute__((reqd_work_group_size(RU_ITEMS, 1, 1))) KERNEL
#else
#define RU_SHARED __shared__
#define RU_LOCAL
#define RU_SYNC __syncthreads()
#define RU_ASM asm
#define RU_FN static __device__ __forceinline__
#define RU_KERNEL KERNEL __launch_bounds__(RU_ITEMS)
#endif
#define RU_UNROLL _Pragma("unroll")
#define RU_BATCH 16
#define RU_TILES (GATES * ACROSS)
#define RU_UNITS (16 * ACROSS)
#define RU_MOST 1024
#define RU_SIGMOID(x) (1.0f / (1.0f + F(exp)(-(x))))

// The bits of a magnitude, which sort as the numbers do, but for infinity and NaN, which stay what they are.
RU_FN idx ru_size(float x) { idx m = AS_BITS(x) & 0x7FFFFFFFu; return m >= 0x7F800000u ? 0u : m; }
RU_FN float ru_power(idx m) { m &= 0x7F800000u; return AS_FLOAT(m < 0x800000u ? 0x800000u : m); }
// By two powers of two whose product may not be a number of this type.
RU_FN float ru_grown(float v, float x, float y) { return (x > 1.0f) == (y > 1.0f) ? v * x * y : v * (x * y); }
RU_FN idx ru_half(float x) { ushort y; RU_ASM("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x)); return y; }
// The largest of a warp.
RU_FN idx ru_largest(idx m) {
    RU_UNROLL for (int far = 16; far; far /= 2) {
        idx other;
        RU_ASM volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(other) : "r"(m), "r"(far));
        m = other > m ? other : m;
    }
    return m;
}

// v: as `tiles_step`, with the units of a group at 8 and the groups of a direction and block at 9. w: [directions, gates, tiles of
// units, tiles of the inner axis, items of a warp, 4 words], and then the powers of two of the rows.
RU_KERNEL NAME(GLOBAL float* o, GLOBAL const float* z, GLOBAL const idx* w, GLOBAL const float* b, Params p) {
    RU_SHARED idx hs[RU_BATCH * RU_MOST / 2] __attribute__((aligned(16)));
    RU_SHARED float sums[LANES * RU_TILES][16][16];
    RU_SHARED float most[RU_BATCH];
    idx g = GROUP_ID, t = LOCAL_ID, all = p.v[0], time = p.v[1], n = p.v[2], step = p.v[4], batch = p.v[6], parts = p.v[9];
    idx blocks = (batch + RU_BATCH - 1) / RU_BATCH, dir = g / parts / blocks, first = g / parts % blocks * RU_BATCH, part = g % parts;
    idx rows = batch - first < RU_BATCH ? batch - first : RU_BATCH;
    idx back = p.v[5] ^ dir, seq = dir * batch + first, lane = t % 32, warp = t / 32;
    idx at = back ? time - 1 - step : step, row = step == 0 ? n : time * n;
    GLOBAL const float* h = o + (step == 0 ? all * (time + 2) + seq : seq * time + (back ? at + 1 : at - 1)) * n;
    // A warp has whole sequences, to find their size. Item `lane` brings columns 4 lane.. of every 128.
    for (idx q = warp; q < RU_BATCH; q += RU_ITEMS / 32) {
        GLOBAL const float4* from = (GLOBAL const float4*)(h + (q < rows ? q : rows - 1) * row) + lane;
        float4 v[RU_MOST / 128];
        idx m = 0;
        RU_UNROLL for (idx k = 0; k < RU_MOST / 128; k++) if (k * 128 < n) {
            v[k] = from[k * 32];
            idx x = ru_size(v[k].x), y = ru_size(v[k].y), c = ru_size(v[k].z), d = ru_size(v[k].w);
            x = x > y ? x : y;
            c = c > d ? c : d;
            x = x > c ? x : c;
            m = m > x ? m : x;
        }
        float size = ru_power(ru_largest(m));
        if (lane == 0) most[q] = size;
        RU_UNROLL for (idx k = 0; k < RU_MOST / 128; k++) if (k * 128 < n) {
            // Two words of the tile j / 16: that of item q % 8 * 4 + j % 8 / 2, register q / 8 + 2 (j % 16 / 8).
            idx j = k * 128 + lane * 4, to = (j / 16 * 32 + q % 8 * 4 + j % 8 / 2) * 4 + q / 8 + j % 16 / 8 * 2;
            hs[to] = ru_half(v[k].x / size) | ru_half(v[k].y / size) << 16;
            hs[to + 4] = ru_half(v[k].z / size) | ru_half(v[k].w / size) << 16;
        }
    }
    RU_SYNC;
    GLOBAL const float* sw = (GLOBAL const float*)(w + all / batch * GATES * n * (n / 2)) + dir * GATES * n;
    {
        idx tile = warp % RU_TILES, tiles = n / 16 / LANES, start = warp / RU_TILES * tiles;
        w += (((dir * GATES + tile / ACROSS) * (n / 16) + part * ACROSS + tile % ACROSS) * (n / 16) + start) * 128 + lane * 4;
        RU_LOCAL const idx* a = hs + (start * 32 + lane) * 4;
        float s[8];
        RU_UNROLL for (int e = 0; e < 8; e++) s[e] = 0.0f;
        for (idx k0 = 0; k0 < tiles; k0 += RU_AHEAD) {
            uint4 y[RU_AHEAD];
            RU_UNROLL for (int k = 0; k < RU_AHEAD; k++) y[k] = *(GLOBAL const uint4*)(w + (k0 + k) * 128);
            RU_UNROLL for (int k = 0; k < RU_AHEAD; k++) {
                uint4 x = *(RU_LOCAL const uint4*)(a + (k0 + k) * 128);
                RU_ASM volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(y[k].x), "r"(y[k].y));
                RU_ASM volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]) : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(y[k].z), "r"(y[k].w));
            }
        }
        RU_UNROLL for (int e = 0; e < 8; e++) sums[warp][lane / 4 + e % 4 / 2 * 8][lane % 4 * 2 + e % 2 + e / 4 * 8] = s[e];
    }
    RU_SYNC;
    b += 2 * dir * GATES * n;
    for (idx i = t; i < RU_BATCH * RU_UNITS; i += RU_ITEMS) {
        idx q = i / RU_UNITS, u = i % RU_UNITS, unit = part * RU_UNITS + u;
        if (q >= rows) break;
        float v[GATES];
        RU_UNROLL for (idx c = 0; c < GATES; c++) {
            float x = 0.0f;
            RU_UNROLL for (idx l = 0; l < LANES; l++) x += sums[l * RU_TILES + c * ACROSS + u / 16][q][u % 16];
            v[c] = ru_grown(x, most[q], sw[c * n + unit]) + b[c * n + unit];
        }
        idx place = (seq + q) * time + at;
        GLOBAL const float* in = z + place * GATES * n + unit;
        GLOBAL const float* bz = b + GATES * n + unit;
        GLOBAL float* last = o + (all * time + seq + q) * n + unit;
#if GATES == 1
        float s = F(tanh)((in[0] + bz[0]) + v[0]);
#else
        float g0 = RU_SIGMOID((in[0] + bz[0]) + v[0]), g1 = RU_SIGMOID((in[n] + bz[n]) + v[1]);
#if GATES == 3
        float g3 = v[2], g2 = F(tanh)((in[2 * n] + bz[2 * n]) + g0 * g3), s = (1.0f - g1) * g2 + g1 * h[q * row + unit];
#else
        float g2 = F(tanh)((in[2 * n] + bz[2 * n]) + v[2]), g3 = RU_SIGMOID((in[3 * n] + bz[3 * n]) + v[3]);
        float now = g1 * last[all * n] + g0 * g2, s = g3 * F(tanh)(now);
        last[all * n] = now;
        if (p.v[11]) o[(all * (5 * time + 4) + place) * n + unit] = now;
#endif
        if (p.v[11]) {
            GLOBAL float* trace = o + (all * (time + 4) + place * 4) * n + unit;
            trace[0] = g0;
            trace[n] = g1;
            trace[2 * n] = g2;
            trace[3 * n] = g3;
        }
#endif
        o[place * n + unit] = s;
        if (step + 1 == time) last[0] = s;
    }
}
