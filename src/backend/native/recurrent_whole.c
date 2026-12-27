// A whole sequence of a small recurrent layer in one launch, and its gradient (src/backend/native/recurrent.rs): a
// group for each sequence, whose items keep the weights in registers from one step to the next. For cards of
// NVIDIA and AMD, whose groups have room for them: a launch for each step took from two to ten times longer.
//
// This text is compiled once for each kernel, after a line for each of these names:
//   NAME      of the kernel
//   GRADIENT  whether it is the gradient
//   CELL      0 tanh, 1 GRU, 2 LSTM
//   GATES     rows of the weights for each unit
//   ROWS      of the weights in an item: gates and units, item t has the rows t + e ITEMS
//   UNITS     that the kernel has room for, 64 or 128: those that a layer does not have are zeros
//   KEPT      columns of its rows that an item keeps in registers. The rest stay in local memory

#ifdef __OPENCL_VERSION__
#define WHOLE_SHARED __local
#define WHOLE_LOCAL __local
#define WHOLE_SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define WHOLE_LOAD4(p) vload4(0, p)
#define WHOLE_KERNEL __attribute__((reqd_work_group_size(ITEMS, 1, 1))) KERNEL
#else
#define WHOLE_SHARED __shared__
#define WHOLE_LOCAL
#define WHOLE_SYNC __syncthreads()
#define WHOLE_LOAD4(p) (*(const float4*)(p))
#define WHOLE_KERNEL KERNEL __launch_bounds__(ITEMS, 1)
#endif
#define WHOLE_UNROLL _Pragma("unroll")
#define WHOLE_ROWS WHOLE_UNROLL for (idx e = 0; e < ROWS; e++)
#define WHOLE_SIGMOID(x) (1.0f / (1.0f + F(exp)(-(x))))
#define ITEMS (GATES * UNITS / ROWS)
#define FAR (KEPT < UNITS ? (UNITS - KEPT) / 4 : 1)
#define ROW (t + e * ITEMS)

// Takes the weights, given where row `ROW` starts and how far its columns are.
#define WHOLE_TAKE(first, step) { \
        WHOLE_ROWS { \
            bool there = ROW < GATES * n; \
            WHOLE_UNROLL for (idx c = 0; c < KEPT; c++) kept[e][c] = 0.0f; \
            WHOLE_UNROLL for (idx k = 0; k < UNITS; k += 16) if (k < n && there) \
                WHOLE_UNROLL for (idx c = k; c < k + 16; c++) if (c < KEPT && c < n) kept[e][c] = (first)[c * (step)]; \
            WHOLE_UNROLL for (idx c = KEPT; c < UNITS; c++) \
                far[c < KEPT ? 0 : (c - KEPT) / 4][ROW][c % 4] = there && c < n ? (first)[c * (step)] : 0.0f; \
        } \
    }
// a += the rows of the item by the vector that starts at `from` for each. Always all the columns: to ask in each step which
// ones there are took a quarter of it.
#define WHOLE_PRODUCT(from) \
    WHOLE_ROWS { \
        WHOLE_LOCAL const float* v_ = s + (from); \
        WHOLE_UNROLL for (idx c = 0; c < UNITS; c += 4) { \
            float4 y = WHOLE_LOAD4(v_ + c), x; \
            if (c < KEPT) { \
                x.x = kept[e][c % KEPT]; \
                x.y = kept[e][(c + 1) % KEPT]; \
                x.z = kept[e][(c + 2) % KEPT]; \
                x.w = kept[e][(c + 3) % KEPT]; \
            } else x = WHOLE_LOAD4(far[c < KEPT ? 0 : (c - KEPT) / 4][ROW]); \
            a[e] = FMA(x.w, y.w, FMA(x.z, y.z, FMA(x.y, y.y, FMA(x.x, y.x, a[e])))); \
        } \
    }

// v: sequences of all directions, time, hidden, whether time runs backwards, sequences per direction, whether to
// keep what the gradient needs, whether the buffers are those of `Backend::lstm`, whose z has the bias. If not, they
// are those of `Backend::recurrent`, whether `starts` gets the state before each step. w has the matrices turned:
// [directions, hidden, gates * hidden].
#if !GRADIENT
WHOLE_KERNEL NAME(GLOBAL float* o, GLOBAL const float* z, GLOBAL const float* w, GLOBAL const float* b, GLOBAL const float* h0, GLOBAL const float* c0, GLOBAL float* starts, Params p) {
    WHOLE_SHARED float s[UNITS] __attribute__((aligned(16)));
    WHOLE_SHARED float r[GATES * UNITS];
    WHOLE_SHARED float far[FAR][GATES * UNITS][4] __attribute__((aligned(16)));
    idx seq = GROUP_ID, t = LOCAL_ID, all = p.v[0], time = p.v[1], n = p.v[2], high = GATES * n;
    idx dir = seq / p.v[4], back = p.v[3] ^ dir;
    bool unit = t < n, keep = p.v[5], joined = p.v[6], apart = p.v[7];
    float kept[ROWS][KEPT], bias[ROWS], now = 0.0f, h = 0.0f;
    WHOLE_TAKE(w + dir * high * n + ROW, high)
    // The last gate of a GRU meets its input after the reset gate.
    float input = 0.0f;
    WHOLE_ROWS bias[e] = 0.0f;
    if (!joined) {
        b += 2 * dir * high;
        WHOLE_ROWS if (ROW < high) bias[e] = b[ROW] + (CELL == 1 && ROW >= 2 * n ? 0.0f : b[high + ROW]);
        if (CELL == 1 && unit) input = b[high + 2 * n + t];
    }
    GLOBAL float* last = o + (all * time + seq) * n + t;
    if (unit) {
        h = h0[seq * n + t];
        now = c0[seq * n + t];
        if (!joined) {
            last[2 * all * n] = h;
            last[3 * all * n] = now;
        }
    }
    // Zeros where there is no unit: the product takes them all.
    if (t < UNITS) s[t] = h;
    WHOLE_SYNC;
    for (idx step = 0; step < time; step++) {
        idx place = seq * time + (back ? time - 1 - step : step);
        GLOBAL const float* zs = z + place * high;
        GLOBAL float* trace = o + (all * (time + 4) + place * 4) * n;
        float a[ROWS], in = CELL == 1 && unit ? zs[2 * n + t] + input : 0.0f;
        WHOLE_ROWS a[e] = bias[e] + (ROW < (CELL == 1 ? 2 * n : high) ? zs[ROW] : 0.0f);
        WHOLE_PRODUCT(0)
        if (CELL) {
            WHOLE_ROWS if (ROW < high) {
                idx gate = ROW / n;
                if (CELL == 2) a[e] = gate == 2 ? F(tanh)(a[e]) : WHOLE_SIGMOID(a[e]);
                if (CELL == 1 && gate < 2) a[e] = WHOLE_SIGMOID(a[e]);
                r[ROW] = a[e];
                if (keep && (CELL == 2 || gate < 2)) trace[ROW] = a[e];
            }
            WHOLE_SYNC;
        }
        if (unit) {
            if (apart) starts[place * n + t] = h;
#if CELL == 0
            h = F(tanh)(a[0]);
#elif CELL == 1
            float g1 = r[n + t], g3 = r[2 * n + t], g2 = F(tanh)(in + a[0] * g3);
            h = (1.0f - g1) * g2 + g1 * h;
            if (keep) {
                trace[2 * n + t] = g2;
                trace[3 * n + t] = g3;
            }
#else
            now = r[n + t] * now + a[0] * r[2 * n + t];
            h = r[3 * n + t] * F(tanh)(now);
            if (keep) o[(all * (5 * time + 4) + place) * n + t] = now;
#endif
            o[place * n + t] = h;
        }
        // Everybody has read the state before.
        WHOLE_SYNC;
        if (unit) s[t] = h;
        WHOLE_SYNC;
    }
    if (unit) {
        last[0] = h;
        last[all * n] = now;
    }
}
#else

// v: the first five as above, and the last: whether the buffers are those of `Backend::recurrent_kept_grad`, and not of
// `Backend::recurrent_grad`. A row is a gate and a unit, with the weights of that gate that multiply the unit.
WHOLE_KERNEL NAME(GLOBAL float* o, GLOBAL const float* y, GLOBAL const float* w, GLOBAL const float* grad, GLOBAL float* through, GLOBAL float* sums, Params p) {
    WHOLE_SHARED float s[GATES * UNITS] __attribute__((aligned(16)));
    WHOLE_SHARED float r[GATES * UNITS];
    WHOLE_SHARED float far[FAR][GATES * UNITS][4] __attribute__((aligned(16)));
    idx seq = GROUP_ID, t = LOCAL_ID, all = p.v[0], time = p.v[1], n = p.v[2];
    idx dir = seq / p.v[4], back = p.v[3] ^ dir;
    // In rows of n: the gradients of the states, and the cells of the forward pass.
    idx states = all * time * GATES, cells = all * (5 * time + 4);
    bool unit = t < n, apart = p.v[7];
    float kept[ROWS][KEPT];
    w += dir * GATES * n * n;
    WHOLE_TAKE(w + ROW / n * n * n + ROW % n, n)
    float direct = 0.0f, dc = CELL == 2 && unit ? grad[(all * (time + 1) + seq) * n + t] : 0.0f;
    if (t < UNITS) WHOLE_UNROLL for (idx g = 0; g < GATES; g++) s[g * UNITS + t] = 0.0f;
    // The sums over time of `s`, and of the last gate of a GRU before the reset gate.
    float total[ROWS], inputs = 0.0f;
    WHOLE_ROWS total[e] = 0.0f;
    WHOLE_SYNC;
    // The last turn gives the gradients of the first states.
    for (idx step = time + 1; step-- > 0;) {
        float a[ROWS];
        WHOLE_ROWS a[e] = 0.0f;
        // An item without a row multiplies zeros by whatever vector there is.
        if (step < time) WHOLE_PRODUCT((ROW < GATES * n ? ROW / n : 0) * UNITS)
        if (apart) WHOLE_ROWS total[e] += s[ROW];
        WHOLE_ROWS r[ROW] = a[e];
        // Those of the step: read before the wait, to have them when it ends.
        idx place = seq * time + (back ? time - step : step - 1), old = back ? place + 1 : place - 1;
        float dh = 0.0f, before = 0.0f, h = 0.0f, g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        if (unit && step) {
            dh = grad[place * n + t];
            if (step == time && (CELL == 2 || !apart)) dh += grad[(all * time + seq) * n + t];
            if (CELL != 1) h = y[((CELL == 2 ? cells : 0) + place) * n + t];
            if (CELL) {
                GLOBAL const float* trace = y + (all * (time + 4) + place * 4) * n + t;
                g0 = trace[0];
                g1 = trace[n];
                g2 = trace[2 * n];
                g3 = trace[3 * n];
                before = y[(step == 1 ? all * (time + 1 + CELL) + seq : (CELL == 2 ? cells : 0) + old) * n + t];
            }
        }
        WHOLE_SYNC;
        if (unit) {
            dh += direct;
            WHOLE_UNROLL for (idx g = 0; g < GATES; g++) dh += r[g * n + t];
            GLOBAL float* d = o + place * GATES * n + t;
            if (step == 0) {
                o[(states + seq) * n + t] = dh;
                o[(states + all + seq) * n + t] = CELL == 2 ? dc : 0.0f;
            } else {
#if CELL == 0
                d[0] = s[t] = dh * (1.0f - h * h);
#elif CELL == 1
                float dn = dh * (1.0f - g1) * (1.0f - g2 * g2);
                d[0] = s[t] = dn * g3 * (g0 * (1.0f - g0));
                d[n] = s[UNITS + t] = dh * (before - g2) * (g1 * (1.0f - g1));
                d[2 * n] = dn;
                // What reaches the product of the states went through the reset gate.
                s[2 * UNITS + t] = dn * g0;
                if (apart) {
                    inputs += dn;
                    WHOLE_UNROLL for (idx g = 0; g < GATES; g++) through[(place * GATES + g) * n + t] = s[g * UNITS + t];
                } else o[(states + 3 * all + place) * n + t] = s[2 * UNITS + t];
                direct = dh * g1;
#else
                float c = F(tanh)(h);
                dc += dh * g3 * (1.0f - c * c);
                d[0] = s[t] = dc * g2 * (g0 * (1.0f - g0));
                d[n] = s[UNITS + t] = dc * before * (g1 * (1.0f - g1));
                d[2 * n] = s[2 * UNITS + t] = dc * g0 * (1.0f - g2 * g2);
                d[3 * n] = s[3 * UNITS + t] = dh * c * (g3 * (1.0f - g3));
                dc *= g1;
#endif
            }
        }
        WHOLE_SYNC;
    }
    if (!apart) return;
    sums += 2 * seq * GATES * n;
    WHOLE_ROWS if (ROW % UNITS < n) {
        idx gate = ROW / UNITS, at = gate * n + ROW % UNITS;
        sums[at] = total[e];
        if (CELL != 1 || gate < 2) sums[GATES * n + at] = total[e];
    }
    if (CELL == 1 && unit) sums[(GATES + 2) * n + t] = inputs;
}
#endif
