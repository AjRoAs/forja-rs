// One step of a recurrent layer in one launch: the product of the states by the recurrent weights and
// the gates (src/backend/native/recurrent.rs). A group computes RC_SLOTS rows of gates for RC_BATCH
// sequences. The weights come in the order in which groups read them.
#ifdef __OPENCL_VERSION__
#define RC_SHARED __local
#define RC_LOCAL __local
#define RC_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define RC_LOAD4(p) vload4(0, p)
#define RC_BOUNDS
#else
#define RC_SHARED __shared__
#define RC_LOCAL
#define RC_SYNC __syncthreads()
#define RC_LOAD4(p) (*(const float4*)(p))
#define RC_BOUNDS __launch_bounds__(GROUP, 2)
#endif
#define RC_UNROLL _Pragma("unroll")
#define RC_SLOTS 64
#define RC_BATCH (GROUP / 16)
// Columns of the weights at a time, in a buffer of two parts, and the row length of each.
#define RC_DEEP 32
#define RC_SPAN 68
#define RC_LOADS (RC_SLOTS * RC_DEEP / 4 / GROUP)
#define RC_STATES (RC_BATCH * RC_DEEP / GROUP)
#define RC_SIGMOID(x) (1.0f / (1.0f + F(exp)(-(x))))

// Columns of the weights that a group multiplies at once: 1, or RC_LANES in layers so small that most of
// the GPU would wait. Each lane then has a part of the slots, and their sums are joined at the end.
#define RC_LANES 4

// v: len, gates, hidden, columns with padding, units per group, groups per direction, whether to turn
// them, lanes. The weights [directions, gates * hidden, hidden] as [directions, groups, columns / lanes,
// lanes, RC_SLOTS / lanes]: a slot is a gate and one of the units of the group. Turned, for the
// gradient, columns are gates and slots units. What is not there is 0.
KERNEL recurrent_weights(GLOBAL float* o, GLOBAL const float* w, Params p) {
    ITEM;
    idx n = p.v[2], units = p.v[4], lanes = p.v[7], own = RC_SLOTS / lanes, slot = i % own;
    idx j = i / RC_SLOTS % p.v[3] * lanes + i % RC_SLOTS / own, part = i / RC_SLOTS / p.v[3];
    if (p.v[6]) {
        idx unit = part % p.v[5] * units + slot, rows = p.v[1] * n;
        o[i] = unit < n && j < rows ? w[(part / p.v[5] * rows + j) * n + unit] : 0.0f;
        return;
    }
    idx unit = part % p.v[5] * units + slot % units, gate = slot / units;
    o[i] = gate < p.v[1] && unit < n && j < n ? w[((part / p.v[5] * p.v[1] + gate) * n + unit) * n + j] : 0.0f;
}

// v: sequences of all directions, time, hidden, gates, step, whether time runs backwards, sequences per
// direction, columns with padding, units per group, groups per direction, cell (0 tanh, 1 GRU, 2
// LSTM), whether to keep what the gradient needs, lanes. The second direction runs the other way. The buffers
// are those of `Backend::recurrent`.
#define RC_FETCH(first) { \
        RC_UNROLL for (int e = 0; e < RC_LOADS; e++) x[e] = *(GLOBAL const float4*)(w + ((first) + t / 16 + e * (GROUP / 16)) * RC_SLOTS + t % 16 * 4); \
        RC_UNROLL for (int l_ = 0; l_ < RC_LANES; l_++) if (l_ < lanes) \
            RC_UNROLL for (int e = 0; e < RC_STATES; e++) { \
                idx j_ = ((first) + t % RC_DEEP) * lanes + l_, b_ = t / RC_DEEP + e * (GROUP / RC_DEEP); \
                y[l_ * RC_STATES + e] = b_ < rows ? RC_INPUT(b_, j_) : 0.0f; \
            } \
    }
#define RC_STORE(part) { \
        RC_UNROLL for (int e = 0; e < RC_LOADS; e++) { \
            RC_LOCAL float* to_ = ws + ((part) * RC_DEEP + t / 16 + e * (GROUP / 16)) * RC_SPAN + t % 16 * 4; \
            to_[0] = x[e].x; to_[1] = x[e].y; to_[2] = x[e].z; to_[3] = x[e].w; \
        } \
        RC_UNROLL for (int l_ = 0; l_ < RC_LANES; l_++) if (l_ < lanes) \
            RC_UNROLL for (int e = 0; e < RC_STATES; e++) \
                hs[(((part) * RC_DEEP + t % RC_DEEP) * RC_BATCH + t / RC_DEEP + e * (GROUP / RC_DEEP)) * RC_LANES + l_] = y[l_ * RC_STATES + e]; \
    }
// a += the product of the weights by the inputs of each sequence.
#define RC_PRODUCT { \
        RC_FETCH(0) \
        RC_STORE(0) \
        RC_SYNC; \
        idx part_ = 0; \
        for (idx j = 0; j < wide; j += RC_DEEP) { \
            bool more = j + RC_DEEP < wide; \
            if (more) RC_FETCH(j + RC_DEEP) \
            RC_UNROLL for (int e = 0; e < RC_DEEP; e++) { \
                float4 u = RC_LOAD4(ws + (part_ * RC_DEEP + e) * RC_SPAN + tx * 4); \
                float s_ = hs[((part_ * RC_DEEP + e) * RC_BATCH + ty) * RC_LANES + lane]; \
                a[0] = FMA(u.x, s_, a[0]); \
                a[1] = FMA(u.y, s_, a[1]); \
                a[2] = FMA(u.z, s_, a[2]); \
                a[3] = FMA(u.w, s_, a[3]); \
            } \
            part_ ^= 1; \
            if (more) RC_STORE(part_) \
            RC_SYNC; \
        } \
        if (lanes > 1) { \
            RC_UNROLL for (int e = 0; e < 4; e++) r[t * 4 + e] = a[e]; \
            RC_SYNC; \
            RC_UNROLL for (int e = 0; e < 4; e++) { \
                RC_LOCAL const float* from_ = r + ty * RC_SLOTS + tx % (16 / RC_LANES) * 4 + e; \
                a[e] = from_[0] + from_[RC_SLOTS / RC_LANES] + (from_[2 * (RC_SLOTS / RC_LANES)] + from_[3 * (RC_SLOTS / RC_LANES)]); \
            } \
            RC_SYNC; \
        } \
    }
#define RC_INPUT(b_, j_) ((j_) < n ? h[(b_) * row + (j_)] : 0.0f)
KERNEL RC_BOUNDS recurrent_step(GLOBAL float* o, GLOBAL const float* z, GLOBAL const float* w, GLOBAL const float* b, Params p) {
    RC_SHARED float ws[2 * RC_DEEP * RC_SPAN] __attribute__((aligned(16)));
    RC_SHARED float hs[2 * RC_DEEP * RC_BATCH * RC_LANES];
    RC_SHARED float r[RC_BATCH * RC_SLOTS];
    idx g = GROUP_ID, t = LOCAL_ID, all = p.v[0], time = p.v[1], n = p.v[2], gates = p.v[3], step = p.v[4];
    idx batch = p.v[6], wide = p.v[7], units = p.v[8], parts = p.v[9], cell = p.v[10];
    idx blocks = (batch + RC_BATCH - 1) / RC_BATCH, dir = g / parts / blocks, first = g / parts % blocks * RC_BATCH;
    idx rows = batch - first < RC_BATCH ? batch - first : RC_BATCH, unit0 = g % parts * units;
    idx back = p.v[5] ^ dir, at = back ? time - 1 - step : step, seq = dir * batch + first;
    GLOBAL const float* h = o + (step == 0 ? all * (time + 2) + seq : seq * time + (back ? at + 1 : at - 1)) * n;
    idx row = step == 0 ? n : time * n;
    w += (dir * parts + g % parts) * wide * RC_SLOTS;
    idx tx = t % 16, ty = t / 16, lanes = p.v[12], lane = tx / (16 / lanes);

    float4 x[RC_LOADS];
    float y[RC_STATES * RC_LANES], a[4];
    a[0] = a[1] = a[2] = a[3] = 0.0f;
    RC_PRODUCT
    idx place = (seq + ty) * time + at;
    z += place * gates * n;
    b += 2 * dir * gates * n;
    GLOBAL const float* bz = b + gates * n;
    GLOBAL float* out = o + place * n;
    GLOBAL float* last = o + (all * time + seq + ty) * n;
    GLOBAL float* trace = o + (all * (time + 4) + place * 4) * n;
    bool end = step + 1 == time;
    if (cell == 0) {
        RC_UNROLL for (int e = 0; e < 4; e++) {
            idx unit = unit0 + tx * 4 + e;
            if (tx * 4 + e < units && unit < n && ty < rows) {
                float s = F(tanh)((z[unit] + bz[unit]) + (a[e] + b[unit]));
                out[unit] = s;
                if (end) last[unit] = s;
            }
        }
        return;
    }
    RC_UNROLL for (int e = 0; e < 4; e++) r[t * 4 + e] = a[e];
    RC_SYNC;
    // An item has one of the units of a sequence, and its gates as many slots apart as there are units.
    idx unit = unit0 + tx;
    if (tx >= units || unit >= n || ty >= rows) return;
    z += unit;
    b += unit;
    bz += unit;
    trace += unit;
    float v0 = r[ty * RC_SLOTS + tx] + b[0], v1 = r[ty * RC_SLOTS + units + tx] + b[n];
    float v2 = r[ty * RC_SLOTS + 2 * units + tx] + b[2 * n], s;
    float g0 = RC_SIGMOID((z[0] + bz[0]) + v0), g1 = RC_SIGMOID((z[n] + bz[n]) + v1), g2, g3;
    if (cell == 1) {
        g2 = F(tanh)((z[2 * n] + bz[2 * n]) + g0 * v2);
        g3 = v2;
        s = (1.0f - g1) * g2 + g1 * h[ty * row + unit];
    } else {
        GLOBAL float* c = last + all * n + unit;
        g2 = F(tanh)((z[2 * n] + bz[2 * n]) + v2);
        g3 = RC_SIGMOID((z[3 * n] + bz[3 * n]) + (r[ty * RC_SLOTS + 3 * units + tx] + b[3 * n]));
        float now = g1 * *c + g0 * g2;
        *c = now;
        s = g3 * F(tanh)(now);
        if (p.v[11]) o[(all * (5 * time + 4) + place) * n + unit] = now;
    }
    if (p.v[11]) {
        trace[0] = g0;
        trace[n] = g1;
        trace[2 * n] = g2;
        trace[3 * n] = g3;
    }
    out[unit] = s;
    if (end) last[unit] = s;
}

// v: as `recurrent_step`, up to the cell, with steps from the last one, `time`, to 0. Step s gives the
// gradients of the gates of step s - 1 from those of step s, and step 0 those of the first states. The
// buffers are those of `Backend::recurrent_grad`.
#undef RC_INPUT
#define RC_INPUT(b_, j_) \
    ((j_) >= gates * n ? 0.0f \
     : cell == 1 && (j_) >= 2 * n ? o[(extra + (seq + (b_)) * time + after - 2) * n + (j_)] \
                                  : o[((seq + (b_)) * time + after) * gates * n + (j_)])
KERNEL RC_BOUNDS recurrent_back(GLOBAL float* o, GLOBAL const float* kept, GLOBAL const float* w, GLOBAL const float* grad, Params p) {
    RC_SHARED float ws[2 * RC_DEEP * RC_SPAN] __attribute__((aligned(16)));
    RC_SHARED float hs[2 * RC_DEEP * RC_BATCH * RC_LANES];
    RC_SHARED float r[RC_BATCH * RC_SLOTS];
    idx g = GROUP_ID, t = LOCAL_ID, all = p.v[0], time = p.v[1], n = p.v[2], gates = p.v[3], step = p.v[4];
    idx batch = p.v[6], wide = p.v[7], units = p.v[8], parts = p.v[9], cell = p.v[10];
    idx blocks = (batch + RC_BATCH - 1) / RC_BATCH, dir = g / parts / blocks, first = g / parts % blocks * RC_BATCH;
    idx rows = batch - first < RC_BATCH ? batch - first : RC_BATCH, unit0 = g % parts * units;
    idx back = p.v[5] ^ dir, seq = dir * batch + first, after = back ? time - 1 - step : step;
    // In rows of n: the gradients of the states, and of what the product adds to the last gate of a GRU.
    idx states = all * time * gates, extra = states + 3 * all;
    w += (dir * parts + g % parts) * wide * RC_SLOTS;
    idx tx = t % 16, ty = t / 16, lanes = p.v[12], lane = tx / (16 / lanes);
    float4 x[RC_LOADS];
    float y[RC_STATES * RC_LANES], a[4];
    a[0] = a[1] = a[2] = a[3] = 0.0f;
    if (step < time) RC_PRODUCT
    if (ty >= rows) return;
    idx row = seq + ty;
    GLOBAL float* sh = o + (states + row) * n;
    GLOBAL float* sc = sh + all * n;
    GLOBAL float* direct = sc + all * n;
    idx at = back ? time - step : step - 1, place = row * time + at;
    // Where the states before this step are, among the outputs and among the cells.
    idx old = row * time + (back ? at + 1 : at - 1), cells = all * (5 * time + 4);
    RC_UNROLL for (int e = 0; e < 4; e++) {
        idx u = unit0 + tx * 4 + e;
        if (tx * 4 + e >= units || u >= n) continue;
        float dh = a[e];
        if (cell == 1 && step < time) dh += direct[u];
        if (step == 0) {
            sh[u] = dh;
            if (cell != 2) sc[u] = 0.0f;
            continue;
        }
        dh += grad[place * n + u];
        if (step == time) dh += grad[(all * time + row) * n + u];
        GLOBAL float* d = o + place * gates * n + u;
        if (cell == 0) {
            float h = kept[place * n + u];
            d[0] = dh * (1.0f - h * h);
            continue;
        }
        GLOBAL const float* trace = kept + (all * (time + 4) + place * 4) * n + u;
        float g0 = trace[0], g1 = trace[n], g2 = trace[2 * n], g3 = trace[3 * n];
        if (cell == 1) {
            float h = kept[(step == 1 ? all * (time + 2) + row : old) * n + u];
            float dn = dh * (1.0f - g1) * (1.0f - g2 * g2);
            d[0] = dn * g3 * (g0 * (1.0f - g0));
            d[n] = dh * (h - g2) * (g1 * (1.0f - g1));
            d[2 * n] = dn;
            o[(extra + place) * n + u] = dn * g0;
            direct[u] = dh * g1;
        } else {
            float c = F(tanh)(kept[(cells + place) * n + u]);
            float before = kept[(step == 1 ? all * (time + 3) + row : cells + old) * n + u];
            float dc = step == time ? grad[(all * (time + 1) + row) * n + u] : sc[u];
            dc += dh * g3 * (1.0f - c * c);
            d[0] = dc * g2 * (g0 * (1.0f - g0));
            d[n] = dc * before * (g1 * (1.0f - g1));
            d[2 * n] = dc * g0 * (1.0f - g2 * g2);
            d[3 * n] = dh * c * (g3 * (1.0f - g3));
            sc[u] = dc * g1;
        }
    }
}
