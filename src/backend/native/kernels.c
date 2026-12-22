// Kernels shared by CUDA, HIP and OpenCL. The macros hide the differences.
// GROUP is the number of work items per group and SIDE its square root.

#ifdef __OPENCL_VERSION__
#define KERNEL __kernel void
#define GLOBAL __global
#define FN
#define GROUP_ID ((idx)get_group_id(0))
#define LOCAL_ID ((idx)get_local_id(0))
#define AS_FLOAT(x) as_float(x)
#define F(name) name
#define FMA(a, b, c) mad(a, b, c)
typedef uint idx;
#else
#define KERNEL extern "C" __global__ void
#define GLOBAL
#define FN static __device__ __inline__
#define GROUP_ID (blockIdx.x)
#define LOCAL_ID (threadIdx.x)
#define F(name) name##f
#define FMA(a, b, c) fmaf(a, b, c)
typedef unsigned int idx;
FN float AS_FLOAT(idx x) { union { idx i; float f; } u; u.i = x; return u.f; }
#endif

typedef struct { idx v[32]; } Params;

#define ITEM idx i = GROUP_ID * GROUP + LOCAL_ID; if (i >= p.v[0]) return
#define A 0.7978846f
#define B 0.044715f

FN float gelu_tanh(float x) { return F(tanh)(A * (x + B * x * x * x)); }

// Strided offset of element `i`. v[8..16] holds the sizes, v[16..24] and v[24..32] two sets of
// strides, and `rank` how many are used. Unrolled so that every index into the parameters is a
// constant: a variable one makes CUDA and HIP copy the whole struct to slow local memory.
#define STEP(off, i, set, d) \
    if (d < rank) { \
        off += (i % p.v[8 + d]) * p.v[16 + 8 * set + d]; \
        i /= p.v[8 + d]; \
    }
#define OFFSET(off, item, set) { \
    idx i_ = item; \
    STEP(off, i_, set, 7) STEP(off, i_, set, 6) STEP(off, i_, set, 5) STEP(off, i_, set, 4) \
    STEP(off, i_, set, 3) STEP(off, i_, set, 2) STEP(off, i_, set, 1) STEP(off, i_, set, 0) \
}

// v: len, op, constant
KERNEL unary(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    float x = a[i], c = AS_FLOAT(p.v[2]), y = 0.0f, t;
    switch (p.v[1]) {
        case 0: y = -x; break;
        case 1: y = F(exp)(x); break;
        case 2: y = F(log)(x); break;
        case 3: y = F(sqrt)(x); break;
        case 4: y = F(fabs)(x); break;
        case 5: y = F(tanh)(x); break;
        case 6: y = 1.0f / (1.0f + F(exp)(-x)); break;
        case 7: y = x > 0.0f ? x : 0.0f; break;
        case 8: y = x > 0.0f ? 1.0f : 0.0f; break;
        case 9: y = 0.5f * x * (1.0f + gelu_tanh(x)); break;
        case 10:
            t = gelu_tanh(x);
            y = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * A * (1.0f + 3.0f * B * x * x);
            break;
        case 11: y = x + c; break;
        case 12: y = x * c; break;
        case 13: y = F(pow)(x, c); break;
    }
    o[i] = y;
}

// v: len, op, rank (0 when both inputs are dense)
KERNEL binary(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    ITEM;
    idx rank = p.v[2];
    idx ia = i, ib = i;
    if (rank) {
        ia = ib = 0;
        OFFSET(ia, i, 0)
        OFFSET(ib, i, 1)
    }
    float x = a[ia], y = b[ib];
    switch (p.v[1]) {
        case 0: o[i] = x + y; break;
        case 1: o[i] = x - y; break;
        case 2: o[i] = x * y; break;
        case 3: o[i] = x / y; break;
        case 4: o[i] = x == y ? 1.0f : 0.0f; break;
    }
}

// v: len, op, n, inner, parts, fan
KERNEL reduce(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx n = p.v[2], inner = p.v[3], parts = p.v[4], fan = p.v[5];
    idx col = i % inner, first = (i / inner) % parts * fan, row = i / inner / parts;
    idx last = first + fan < n ? first + fan : n;
    float acc = a[(row * n + first) * inner + col];
    for (idx j = first + 1; j < last; j++) {
        float v = a[(row * n + j) * inner + col];
        acc = p.v[1] ? (v > acc ? v : acc) : acc + v;
    }
    o[i] = acc;
}

// v: len, offset, rank
KERNEL gather(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx rank = p.v[2], at = p.v[1];
    OFFSET(at, i, 0)
    o[i] = a[at];
}

// v: len (of the view), offset, rank. The output was cleared before.
KERNEL scatter(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx rank = p.v[2], at = p.v[1];
    OFFSET(at, i, 0)
    o[at] = a[i];
}

// v: len
KERNEL clear(GLOBAL float* o, Params p) {
    ITEM;
    o[i] = 0.0f;
}

// v: len, m, k, n, a_rs, a_cs, b_rs, b_cs, step, parts, groups_x, groups_y
// Each work item owns a 4x4 block of the output.
KERNEL matmul(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    idx m = p.v[1], k = p.v[2], n = p.v[3], gx = p.v[10], gy = p.v[11];
    idx z = GROUP_ID / (gx * gy), part = z % p.v[9], batch = z / p.v[9];
    idx i = ((GROUP_ID / gx) % gy * SIDE + LOCAL_ID / SIDE) * 4;
    idx j = (GROUP_ID % gx * SIDE + LOCAL_ID % SIDE) * 4;
    if (i >= m || j >= n) return;
    idx rows = m - i < 4 ? m - i : 4, cols = n - j < 4 ? n - j : 4;
    GLOBAL const float* pa = a + batch * m * k + i * p.v[4];
    GLOBAL const float* pb = b + batch * k * n + j * p.v[7];
    idx i1 = rows > 1 ? p.v[4] : 0, i2 = rows > 2 ? 2 * p.v[4] : 0, i3 = rows > 3 ? 3 * p.v[4] : 0;
    idx j1 = cols > 1 ? p.v[7] : 0, j2 = cols > 2 ? 2 * p.v[7] : 0, j3 = cols > 3 ? 3 * p.v[7] : 0;
    float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
    float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f, r23 = 0.0f;
    float r30 = 0.0f, r31 = 0.0f, r32 = 0.0f, r33 = 0.0f;
    idx end = (part + 1) * p.v[8] < k ? (part + 1) * p.v[8] : k;
    for (idx l = part * p.v[8]; l < end; l++) {
        GLOBAL const float* la = pa + l * p.v[5];
        GLOBAL const float* lb = pb + l * p.v[6];
        float a0 = la[0], a1 = la[i1], a2 = la[i2], a3 = la[i3];
        float b0 = lb[0], b1 = lb[j1], b2 = lb[j2], b3 = lb[j3];
        r00 = FMA(a0, b0, r00); r01 = FMA(a0, b1, r01);
        r02 = FMA(a0, b2, r02); r03 = FMA(a0, b3, r03);
        r10 = FMA(a1, b0, r10); r11 = FMA(a1, b1, r11);
        r12 = FMA(a1, b2, r12); r13 = FMA(a1, b3, r13);
        r20 = FMA(a2, b0, r20); r21 = FMA(a2, b1, r21);
        r22 = FMA(a2, b2, r22); r23 = FMA(a2, b3, r23);
        r30 = FMA(a3, b0, r30); r31 = FMA(a3, b1, r31);
        r32 = FMA(a3, b2, r32); r33 = FMA(a3, b3, r33);
    }
    // Separate variables, not an array: AMD's compiler would keep an array in scratch memory.
    o += (z * m + i) * n + j;
#define PUT(y, x) if (y < rows && x < cols) o[y * n + x] = r##y##x;
#define ROW(y) PUT(y, 0) PUT(y, 1) PUT(y, 2) PUT(y, 3)
    ROW(0) ROW(1) ROW(2) ROW(3)
}

// v: len, width
KERNEL select_rows(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* t, Params p) {
    ITEM;
    o[i] = a[t[i / p.v[1]] * p.v[1] + i % p.v[1]];
}

// v: len, width, rows. t holds rows + 1 starts, then the source rows of each destination.
KERNEL select_add(GLOBAL float* o, GLOBAL const float* a, GLOBAL const idx* t, Params p) {
    ITEM;
    idx row = i / p.v[1], col = i % p.v[1];
    float acc = 0.0f;
    for (idx j = t[row]; j < t[row + 1]; j++) acc += a[t[p.v[2] + 1 + j] * p.v[1] + col];
    o[i] = acc;
}

// v: len, c, h, w, kh, kw, stride, lh, lw
KERNEL fold(GLOBAL float* o, GLOBAL const float* a, Params p) {
    ITEM;
    idx c = p.v[1], h = p.v[2], w = p.v[3], kh = p.v[4], kw = p.v[5], s = p.v[6], lh = p.v[7], lw = p.v[8];
    idx x = i % w, y = (i / w) % h, ch = (i / w / h) % c, img = i / w / h / c;
    float acc = 0.0f;
    for (idx u = 0; u < kh && u <= y; u++) {
        if ((y - u) % s != 0 || (y - u) / s >= lh) continue;
        for (idx v = 0; v < kw && v <= x; v++) {
            if ((x - v) % s != 0 || (x - v) / s >= lw) continue;
            idx win = (img * lh + (y - u) / s) * lw + (x - v) / s;
            acc += a[((win * c + ch) * kh + u) * kw + v];
        }
    }
    o[i] = acc;
}
