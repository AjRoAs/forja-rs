//! Recurrent layers on the CPU: [`Backend::recurrent`] and its gradient. The weights are laid out once
//! for the whole sequence, and each step takes the product and the gates of [`UNITS`] units for all
//! sequences in one task, so that what a thread reads again in the next step is still in its cache.

use super::cpu::{Ptr, exp_neg, typed};
use super::simd::widest_fma;
use super::{Buf, Cell, Recurrence, threads};
use std::ops::Range;
use std::prelude::v1::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Units computed together, one per lane of the widest vectors.
const UNITS: usize = 16;
/// Sequences computed together.
const ROWS: usize = 8;
/// Multiplications that are worth a task.
const TASK: usize = 1 << 16;
/// The same for a thread that stays from the first step to the last, and only waits for the others between two steps.
const SHARE: usize = 1 << 14;

type Lanes = [f32; UNITS];

/// Weights of an input for [`UNITS`] outputs, in one cache line. A vector of plain arrays begins anywhere, and then each
/// load takes two lines, all the way from the second cache.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line(Lanes);

/// `[directions, rows, columns]` in panels of [`UNITS`] outputs: `[directions, panels, gates, inputs]`.
struct Panels {
    gates: usize,
    inputs: usize,
    /// Of one direction.
    count: usize,
    values: Vec<Line>,
}

impl Panels {
    /// For `y = x W^T`, with `w` `[directions, gates * n, inputs]`; `turned` for `y = x W`, with `w`
    /// `[directions, inputs, n]`.
    fn new(w: &[f32], dirs: usize, gates: usize, n: usize, inputs: usize, turned: bool) -> Panels {
        let count = n.div_ceil(UNITS);
        let mut values = vec![Line([0.0; UNITS]); dirs * count * gates * inputs];
        for (at, to) in values.chunks_mut(inputs.max(1)).enumerate() {
            let (gate, panel, dir) = (at % gates, at / gates % count, at / gates / count);
            let w = &w[dir * gates * n * inputs..];
            let (first, lanes) = (panel * UNITS, UNITS.min(n - panel * UNITS));
            if turned {
                for (j, to) in to.iter_mut().enumerate() {
                    to.0[..lanes].copy_from_slice(&w[j * n + first..][..lanes]);
                }
                continue;
            }
            // By blocks of columns, so that the lines that are written stay in the first cache.
            for (block, to) in to.chunks_mut(UNITS).enumerate() {
                #[cfg(target_arch = "x86_64")]
                if lanes == UNITS
                    && is_x86_feature_detected!("avx512f")
                    && let Ok(to) = <&mut [Line; UNITS]>::try_from(&mut *to)
                {
                    // SAFETY: the CPU has the instruction set.
                    unsafe { turn_512(&w[(gate * n + first) * inputs + block * UNITS..], inputs, to) };
                    continue;
                }
                for lane in 0..lanes {
                    let from = &w[(gate * n + first + lane) * inputs + block * UNITS..][..to.len()];
                    for (to, &w) in to.iter_mut().zip(from) {
                        to.0[lane] = w;
                    }
                }
            }
        }
        Panels { gates, inputs, count, values }
    }
    fn of(&self, dir: usize, panel: usize, gate: usize) -> &[Line] {
        &self.values[((dir * self.count + panel) * self.gates + gate) * self.inputs..][..self.inputs]
    }
}

/// Turns a block of 16 rows, `step` apart in `from`. Value by value it was 4 % of a layer of 128 units with one sequence.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn turn_512(from: &[f32], step: usize, to: &mut [Line; UNITS]) {
    use std::arch::x86_64::*;
    let low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    let high = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    let mut a = [_mm512_setzero_ps(); UNITS];
    for (i, a) in a.iter_mut().enumerate() {
        let row: &Lanes = from[i * step..].first_chunk().expect("a row of the block");
        // SAFETY: 16 values.
        *a = unsafe { _mm512_loadu_ps(row.as_ptr()) };
    }
    // Rows `i` and `i + 8` woven together, four times: each turns one bit of the place of a value.
    for _ in 0..4 {
        let mut b = a;
        for i in 0..UNITS / 2 {
            b[2 * i] = _mm512_permutex2var_ps(a[i], low, a[i + 8]);
            b[2 * i + 1] = _mm512_permutex2var_ps(a[i], high, a[i + 8]);
        }
        a = b;
    }
    for (to, a) in to.iter_mut().zip(a) {
        // SAFETY: 16 values, in a line of their own.
        unsafe { _mm512_store_ps(to.0.as_mut_ptr(), a) };
    }
}

/// `sum_j panel[j] * x[b][j]` for `B` rows.
#[inline(always)]
fn product<const FMA: bool, const B: usize>(panel: &[Line], x: [&[f32]; B]) -> [Lanes; B] {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: the CPU has the instruction set.
        return unsafe {
            match B {
                1 => product_512::<B, 8>(panel, x),
                // One sum, so that a row gives the same bits in a group of 2, 4 or 8.
                _ => product_512::<B, 1>(panel, x),
            }
        };
    }
    let mut acc = [[0.0; UNITS]; B];
    let x = x.map(|x| &x[..panel.len()]);
    for (j, w) in panel.iter().enumerate() {
        for b in 0..B {
            let v = x[b][j];
            for i in 0..UNITS {
                acc[b][i] = if FMA { w.0[i].mul_add(v, acc[b][i]) } else { acc[b][i] + w.0[i] * v };
            }
        }
    }
    acc
}

/// [`product`] in registers, `S` columns at a time with a sum for each: with few rows, each multiplication would
/// wait for the one before. From arrays the compiler left the sums in memory, and took up to ten times longer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn product_512<const B: usize, const S: usize>(panel: &[Line], x: [&[f32]; B]) -> [Lanes; B] {
    use std::arch::x86_64::*;
    let x = x.map(|x| &x[..panel.len()]);
    let mut acc = [[_mm512_setzero_ps(); B]; S];
    let whole = panel.len() / S * S;
    let mut j = 0;
    while j < panel.len() {
        for (k, acc) in acc.iter_mut().enumerate() {
            // The last columns, when they are fewer than the sums.
            if j >= whole && j + k >= panel.len() {
                break;
            }
            // SAFETY: `j + k` is below the length of the panel and of each `x`.
            unsafe {
                let w = _mm512_load_ps(panel.get_unchecked(j + k).0.as_ptr());
                for b in 0..B {
                    acc[b] = _mm512_fmadd_ps(w, _mm512_set1_ps(*x[b].get_unchecked(j + k)), acc[b]);
                }
            }
        }
        j += S;
    }
    let mut out = [[0.0; UNITS]; B];
    for b in 0..B {
        let mut sum = acc[0][b];
        for more in &acc[1..] {
            sum = _mm512_add_ps(sum, more[b]);
        }
        // SAFETY: `UNITS` values.
        unsafe { _mm512_storeu_ps(out[b].as_mut_ptr(), sum) };
    }
    out
}

/// [`product`] for up to [`ROWS`] rows, which `x(b)` gives.
#[inline(always)]
fn products<'a, const FMA: bool>(panel: &[Line], rows: usize, x: impl Fn(usize) -> &'a [f32]) -> [Lanes; ROWS] {
    let mut out = [[0.0; UNITS]; ROWS];
    if rows == ROWS {
        return product::<FMA, ROWS>(panel, [x(0), x(1), x(2), x(3), x(4), x(5), x(6), x(7)]);
    }
    let mut b = 0;
    if rows >= 4 {
        out[..4].copy_from_slice(&product::<FMA, 4>(panel, [x(0), x(1), x(2), x(3)]));
        b = 4;
    }
    while b + 2 <= rows {
        out[b..b + 2].copy_from_slice(&product::<FMA, 2>(panel, [x(b), x(b + 1)]));
        b += 2;
    }
    while b < rows {
        out[b] = product::<FMA, 1>(panel, [x(b)])[0];
        b += 1;
    }
    out
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let e = exp_neg(-x.abs());
    (if x > 0.0 { 1.0 } else { e }) / (1.0 + e)
}

/// Within 2 units of the last place, and vectorizes, unlike [`f32::tanh`].
#[inline(always)]
fn tanh(x: f32) -> f32 {
    let (a, z) = (x.abs(), x * x);
    let p = -5.704_988_7e-3 * z + 2.063_909e-2;
    let p = p * z - 5.373_971_6e-2;
    let p = p * z + 1.333_144_2e-1;
    let near = (p * z - 3.333_328e-1) * z * x + x;
    let e = exp_neg(-2.0 * a);
    let far = (1.0 - 2.0 * e / (1.0 + e)).copysign(x);
    if a < 0.625 { near } else { far }
}

/// Up to [`UNITS`] values, and 0 for the missing ones.
#[inline(always)]
fn load(from: &[f32], at: usize, len: usize) -> Lanes {
    if len == UNITS {
        return *from[at..].first_chunk().expect("as many as units");
    }
    let mut v = [0.0; UNITS];
    v[..len].copy_from_slice(&from[at..at + len]);
    v
}

/// [`load`] for the first `count` of four rows, `step` apart.
#[inline(always)]
fn loads(from: &[f32], at: usize, step: usize, count: usize, len: usize) -> [Lanes; 4] {
    let mut all = [[0.0; UNITS]; 4];
    for (k, v) in all.iter_mut().enumerate().take(count) {
        *v = load(from, at + k * step, len);
    }
    all
}

// The arithmetic of a cell is in two functions apart, with a loop for each thing. Inside of the loop over the sequences the
// compiler gathered values across them and called closures without the instruction set of their caller: a quarter of the time of a
// step of 128 units and 16 sequences, with one thread.

#[inline(always)]
fn gate(x: &Lanes, y: &Lanes, to: &mut Lanes) {
    for i in 0..UNITS {
        to[i] = sigmoid(x[i] + y[i]);
    }
}

/// A step of [`UNITS`] units of a sequence: from the products with the input `z` and with the states `v`, their biases, and the state
/// before (of an LSTM, the cell), to the four values that the gradient needs, the state and the cell.
#[inline(always)]
fn cell_step<const FMA: bool>(cell: Cell, z: &[Lanes; 4], v: [&Lanes; 4], bias: &[[Lanes; 4]; 2], old: &Lanes, to: &mut [Lanes; 6]) {
    let (mut x, mut y) = ([[0.0; UNITS]; 4], [[0.0; UNITS]; 4]);
    for k in 0..cell.gates() {
        for i in 0..UNITS {
            x[k][i] = z[k][i] + bias[1][k][i];
        }
        for i in 0..UNITS {
            y[k][i] = v[k][i] + bias[0][k][i];
        }
    }
    let [a, b, c, d, h, now] = to;
    match cell {
        Cell::Tanh => {
            for i in 0..UNITS {
                h[i] = tanh(x[0][i] + y[0][i]);
            }
        }
        Cell::Gru => {
            gate(&x[0], &y[0], a);
            gate(&x[1], &y[1], b);
            *d = y[2];
            for i in 0..UNITS {
                c[i] = tanh(x[2][i] + a[i] * d[i]);
            }
            for i in 0..UNITS {
                h[i] = (1.0 - b[i]) * c[i] + b[i] * old[i];
            }
        }
        Cell::Lstm => {
            gate(&x[0], &y[0], a);
            gate(&x[1], &y[1], b);
            for i in 0..UNITS {
                c[i] = tanh(x[2][i] + y[2][i]);
            }
            gate(&x[3], &y[3], d);
            for i in 0..UNITS {
                now[i] = b[i] * old[i] + a[i] * c[i];
            }
            for i in 0..UNITS {
                h[i] = d[i] * tanh(now[i]);
            }
        }
    }
}
widest_fma!(cell_there, cell_step, (cell: Cell, z: &[Lanes; 4], v: [&Lanes; 4], bias: &[[Lanes; 4]; 2], old: &Lanes, to: &mut [Lanes; 6]));

/// The gradient of a step: from that of the state, `dh`, what the step left, `kept`, its state (of an LSTM, the cell), the one before
/// and the gradient of the cell, to those of the gates. The fifth is what goes on to the step before: of a GRU
/// the part of the state that no product had, and of an LSTM the gradient of the cell.
#[inline(always)]
fn cell_slope<const FMA: bool>(cell: Cell, dh: &Lanes, kept: &[Lanes; 4], now: &Lanes, old: &Lanes, dc: &Lanes, to: &mut [Lanes; 5]) {
    let [a, b, c, d] = kept;
    match cell {
        Cell::Tanh => {
            for i in 0..UNITS {
                to[0][i] = dh[i] * (1.0 - now[i] * now[i]);
            }
        }
        Cell::Gru => {
            for i in 0..UNITS {
                to[1][i] = dh[i] * (old[i] - c[i]) * (b[i] * (1.0 - b[i]));
            }
            for i in 0..UNITS {
                to[2][i] = dh[i] * (1.0 - b[i]) * (1.0 - c[i] * c[i]);
            }
            for i in 0..UNITS {
                to[0][i] = to[2][i] * d[i] * (a[i] * (1.0 - a[i]));
            }
            for i in 0..UNITS {
                to[3][i] = to[2][i] * a[i];
            }
            for i in 0..UNITS {
                to[4][i] = dh[i] * b[i];
            }
        }
        Cell::Lstm => {
            let (mut y, mut all) = ([0.0; UNITS], [0.0; UNITS]);
            for i in 0..UNITS {
                y[i] = tanh(now[i]);
            }
            for i in 0..UNITS {
                all[i] = dc[i] + dh[i] * d[i] * (1.0 - y[i] * y[i]);
            }
            for i in 0..UNITS {
                to[0][i] = all[i] * c[i] * (a[i] * (1.0 - a[i]));
            }
            for i in 0..UNITS {
                to[1][i] = all[i] * old[i] * (b[i] * (1.0 - b[i]));
            }
            for i in 0..UNITS {
                to[2][i] = all[i] * a[i] * (1.0 - c[i] * c[i]);
            }
            for i in 0..UNITS {
                to[3][i] = dh[i] * y[i] * (d[i] * (1.0 - d[i]));
            }
            for i in 0..UNITS {
                to[4][i] = all[i] * b[i];
            }
        }
    }
}
widest_fma!(cell_back, cell_slope, (cell: Cell, dh: &Lanes, kept: &[Lanes; 4], now: &Lanes, old: &Lanes, dc: &Lanes, to: &mut [Lanes; 5]));

/// What the tasks of a step share. The buffer is a pointer because tasks write parts that alternate.
struct Step<'a> {
    r: Recurrence,
    /// Number of the step in the order in which the forward pass takes them.
    step: usize,
    w: &'a Panels,
    /// Forward: the products with the input and the biases. Backward: the result of the forward pass
    /// and the gradient of its outputs and last states.
    given: [&'a [f32]; 2],
    out: &'a Ptr,
    /// What the products of the step multiply, the same number of values for each sequence, one after another. In the
    /// result they are a whole sequence apart, often a power of two, and pushed each other out of the first cache.
    near: &'a [f32],
    /// Where the states go for the next step of the forward pass, as `near`.
    next: Option<&'a Ptr>,
    /// What [`Backend::recurrent_kept`] gives besides: the states before each step. Of the gradient, what reached the
    /// products of the states, only for a GRU.
    apart: Option<&'a Ptr>,
    /// The sequences to compute, of `batch` for each direction, and the directions.
    rows: Range<usize>,
    dirs: Range<usize>,
}

impl Step<'_> {
    /// Values `at..at + len` of the result.
    #[inline(always)]
    fn read(&self, at: usize, len: usize) -> &[f32] {
        assert!(at + len <= self.r.words().max(self.r.grad_words()));
        // SAFETY: inside of the result, and no task of this step writes what another one reads.
        unsafe { std::slice::from_raw_parts(self.out.get().add(at), len) }
    }
    #[inline(always)]
    fn store(&self, at: usize, v: &Lanes, len: usize) {
        assert!(at + len <= self.r.words().max(self.r.grad_words()));
        // SAFETY: as above.
        let to = unsafe { self.out.part(at, len) };
        match <&mut Lanes>::try_from(&mut *to) {
            Ok(whole) => *whole = *v,
            Err(_) => to.copy_from_slice(&v[..len]),
        }
    }

    #[inline(always)]
    fn forward<const FMA: bool>(&self, dir: usize, panel: usize) {
        let r = &self.r;
        let (n, all, g) = (r.hidden, r.sequences(), r.cell.gates());
        let ([z, bias], first) = (self.given, panel * UNITS);
        let len = UNITS.min(n - first);
        let t = r.at(dir, self.step);
        let bias = [0, 1].map(|input| loads(bias, (2 * dir + input) * g * n + first, n, g, len));
        for b0 in self.rows.clone().step_by(ROWS) {
            let rows = ROWS.min(self.rows.end - b0);
            let state = |b: usize| &self.near[(dir * r.batch + b0 + b) * n..][..n];
            let mut v = [[[0.0; UNITS]; ROWS]; 4];
            for (gate, v) in v.iter_mut().enumerate().take(g) {
                *v = products::<FMA>(self.w.of(dir, panel, gate), rows, state);
            }
            for b in 0..rows {
                let row = dir * r.batch + b0 + b;
                let place = row * r.time + t;
                let z = loads(z, place * g * n + first, n, g, len);
                // The cells before the step, where those after it go.
                let cell = (all * (r.time + 1) + row) * n + first;
                let old = match r.cell {
                    Cell::Lstm => load(self.read(cell, len), 0, len),
                    _ => load(state(b), first, len),
                };
                let mut to = [[0.0; UNITS]; 6];
                cell_there(r.cell, &z, [&v[0][b], &v[1][b], &v[2][b], &v[3][b]], &bias, &old, &mut to);
                let h = to[4];
                if r.keep && r.cell != Cell::Tanh {
                    let trace = all * n * (r.time + 4) + place * 4 * n + first;
                    for (k, v) in to[..4].iter().enumerate() {
                        self.store(trace + k * n, v, len);
                    }
                }
                if r.cell == Cell::Lstm {
                    self.store(cell, &to[5], len);
                    if r.keep {
                        self.store(all * n * (5 * r.time + 4) + place * n + first, &to[5], len);
                    }
                }
                self.store(place * n + first, &h, len);
                if let Some(starts) = self.apart {
                    // SAFETY: a state for each step of each sequence, and only this task writes these units.
                    unsafe { starts.part(place * n + first, len) }.copy_from_slice(&state(b)[first..][..len]);
                }
                if let Some(next) = self.next {
                    // SAFETY: inside of the states of all sequences, and only this task writes these.
                    unsafe { next.part(row * n + first, len) }.copy_from_slice(&h[..len]);
                }
                if self.step + 1 == r.time {
                    self.store((all * r.time + row) * n + first, &h, len);
                }
            }
        }
    }

    /// The gradients of the gates of step `self.step - 1`, from those of the step after it, or of the
    /// first states if there is none left.
    #[inline(always)]
    fn backward<const FMA: bool>(&self, dir: usize, panel: usize) {
        let r = &self.r;
        let (n, all, g) = (r.hidden, r.sequences(), r.cell.gates());
        let ([kept, grad], first) = (self.given, panel * UNITS);
        let len = UNITS.min(n - first);
        let after = self.step < r.time;
        let states = all * r.time * g * n;
        let extra = states + 3 * all * n;
        for b0 in self.rows.clone().step_by(ROWS) {
            let rows = ROWS.min(self.rows.end - b0);
            let mut carry = [[0.0; UNITS]; ROWS];
            if after {
                let row = |b: usize| &self.near[(dir * r.batch + b0 + b) * g * n..][..g * n];
                carry = products::<FMA>(self.w.of(dir, panel, 0), rows, row);
            }
            for (b, &reached) in carry[..rows].iter().enumerate() {
                let row = dir * r.batch + b0 + b;
                let (h_first, c_first) = (states + row * n + first, states + (all + row) * n + first);
                let direct = states + (2 * all + row) * n + first;
                let mut dh = reached;
                let mut add = |v: Lanes| {
                    for i in 0..UNITS {
                        dh[i] += v[i];
                    }
                };
                if r.cell == Cell::Gru && after {
                    add(load(self.read(direct, len), 0, len));
                }
                let Some(step) = self.step.checked_sub(1) else {
                    self.store(h_first, &dh, len);
                    if r.cell != Cell::Lstm {
                        self.store(c_first, &[0.0; UNITS], len);
                    }
                    continue;
                };
                let t = r.at(dir, step);
                let place = row * r.time + t;
                add(load(grad, place * n + first, len));
                if !after && (r.cell == Cell::Lstm || self.apart.is_none()) {
                    add(load(grad, (all * r.time + row) * n + first, len));
                }
                let (start, own) = match r.cell {
                    Cell::Lstm => (all * (r.time + 3), all * n * (5 * r.time + 4)),
                    _ => (all * (r.time + 2), 0),
                };
                let old = match step.checked_sub(1) {
                    Some(s) => load(kept, own + (row * r.time + r.at(dir, s)) * n + first, len),
                    None => load(kept, (start + row) * n + first, len),
                };
                let now = load(kept, own + place * n + first, len);
                let dc = match (r.cell, after) {
                    (Cell::Lstm, true) => load(self.read(c_first, len), 0, len),
                    (Cell::Lstm, false) => load(grad, (all * (r.time + 1) + row) * n + first, len),
                    _ => [0.0; UNITS],
                };
                let traces = if r.cell == Cell::Tanh { 0 } else { 4 };
                let trace = loads(kept, all * n * (r.time + 4) + place * 4 * n + first, n, traces, len);
                let mut d = [[0.0; UNITS]; 5];
                cell_back(r.cell, &dh, &trace, &now, &old, &dc, &mut d);
                for (k, d) in d.iter().enumerate().take(g) {
                    self.store((place * g + k) * n + first, d, len);
                }
                match r.cell {
                    Cell::Tanh => {}
                    Cell::Gru => {
                        // What reached the product of the last gate went through the reset gate.
                        match self.apart {
                            Some(through) => {
                                for (k, d) in [&d[0], &d[1], &d[3]].into_iter().enumerate() {
                                    // SAFETY: `g * n` values for each step, and only this task writes these units.
                                    unsafe { through.part((place * g + k) * n + first, len) }.copy_from_slice(&d[..len]);
                                }
                            }
                            None => self.store(extra + place * n + first, &d[3], len),
                        }
                        self.store(direct, &d[4], len);
                    }
                    Cell::Lstm => self.store(c_first, &d[4], len),
                }
            }
        }
    }

    /// The panels `from..from + count` over all directions.
    #[inline(always)]
    fn task<const FMA: bool>(&self, back: bool, from: usize, count: usize) {
        for i in from..(from + count).min(self.r.dirs * self.w.count) {
            let (dir, panel) = (i / self.w.count, i % self.w.count);
            if back {
                self.backward::<FMA>(dir, panel);
            } else {
                self.forward::<FMA>(dir, panel);
            }
        }
    }

    fn run(&self, back: bool) {
        if self.rows.len() < self.r.batch || self.dirs.len() < self.r.dirs {
            // Its thread has these sequences for itself.
            return best(self, back, self.dirs.start * self.w.count, self.dirs.len() * self.w.count);
        }
        let panels = self.r.dirs * self.w.count;
        let work = self.w.gates * self.w.inputs * UNITS * self.r.batch;
        let each = TASK.div_ceil(work.max(1)).min(panels);
        threads::run(panels.div_ceil(each), |i| best(self, back, i * each, each));
    }
}

/// Runs `f(rows, dirs)` over all sequences. Threads that share a step wait for each other after it, so each takes whole
/// sequences instead if there is work for most threads and the weights stay in its second cache. Groups are even
/// because [`products`] adds the last row of an odd number in another order.
fn by_sequences(r: &Recurrence, f: impl Fn(Range<usize>, Range<usize>) + Sync) {
    const CACHED: usize = 1 << 17;
    let threads = crate::rayon::current_num_threads();
    let weights = r.cell.gates() * r.hidden * r.hidden;
    let per = (r.sequences().div_ceil(threads)).next_multiple_of(2).min(r.batch.max(1));
    let groups = r.batch.div_ceil(per.max(1));
    let tasks = groups * r.dirs;
    if threads == 1 || weights > CACHED || tasks * 4 < threads * 3 || weights * per * r.time < TASK {
        return f(0..r.batch, 0..r.dirs);
    }
    let sequences = |i: usize| {
        let (dir, first) = (i / groups, i % groups * per);
        f(first..(first + per).min(r.batch), dir..dir + 1);
    };
    // On Rayon's threads, as the large products before and after it. With those of `threads::run` and 4 threads the gradient of
    // an LSTM of 128 units never took under 2.4 ms, and now 1.9 in half of the runs, as in PyTorch.
    threads::spread(tasks, sequences);
}

#[inline(always)]
fn any<const FMA: bool>(s: &Step, back: bool, from: usize, count: usize) {
    s.task::<FMA>(back, from, count);
}
widest_fma!(best, any, (s: &Step, back: bool, from: usize, count: usize));

/// [`Backend::recurrent_kept`].
pub(super) fn recurrent_kept(z: &[f32], w: &[f32], bias: &[f32], state: [&[f32]; 2], r: Recurrence) -> [Buf; 2] {
    let mut all = None;
    let starts = typed(r.sequences() * r.time * r.hidden, |starts: &mut [f32]| {
        all = Some(recurrent(z, w, bias, state, r, Some(&Ptr(starts.as_mut_ptr()))));
    });
    [all.expect("just made"), starts]
}

/// [`Backend::recurrent_kept_grad`].
pub(super) fn recurrent_kept_grad(kept: &[f32], w: &[f32], grad: &[f32], r: Recurrence) -> [Buf; 3] {
    let wide = r.sequences() * r.cell.gates() * r.hidden;
    let (mut all, mut through) = (None, None);
    let sums = typed(2 * wide, |sums: &mut [f32]| {
        let sums = Ptr(sums.as_mut_ptr());
        let len = if r.cell == Cell::Gru { wide * r.time } else { 0 };
        through = Some(typed(len, |through: &mut [f32]| {
            all = Some(recurrent_grad(kept, w, grad, r, Some([&Ptr(through.as_mut_ptr()), &sums])));
        }));
    });
    let all = all.expect("just made");
    let through = if r.cell == Cell::Gru { through.expect("just made") } else { all.clone() };
    [all, through, sums]
}

/// `starts` gets the state before each step.
pub(super) fn recurrent(z: &[f32], w: &[f32], bias: &[f32], state: [&[f32]; 2], r: Recurrence, starts: Option<&Ptr>) -> Buf {
    let (n, all) = (r.hidden, r.sequences());
    let panels = Panels::new(w, r.dirs, r.cell.gates(), n, n, false);
    typed(r.words(), |out: &mut [f32]| {
        let len = all * n;
        let states = &mut out[len * r.time..][..4 * len];
        states[..len].fill(0.0);
        for (k, from) in [state[1], state[0], state[1]].into_iter().enumerate() {
            states[(k + 1) * len..][..len].copy_from_slice(&from[..len]);
        }
        let out = Ptr(out.as_mut_ptr());
        // The states before a step and after it, by turns.
        let both = || {
            let mut near = vec![0.0; 2 * len];
            near[..len].copy_from_slice(&state[0][..len]);
            near
        };
        let given = [z, bias];
        let work = r.cell.gates() * n * n * all;
        let tasks = r.dirs * panels.count;
        // Threads that would share a step if waking them were cheaper.
        let team = crate::rayon::current_num_threads().min(work / SHARE).min(tasks);
        if work < 2 * TASK && team > 1 && r.time > 1 {
            let mut near = both();
            let near = Ptr(near.as_mut_ptr());
            // Tasks taken and done, of all steps. Who takes one waits until those of the steps before are done, and only for
            // threads that are at work, so that it ends with any number of them.
            let (taken, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
            return threads::run(team, |_| {
                loop {
                    let i = taken.fetch_add(1, Ordering::Relaxed);
                    let step = i / tasks;
                    if step >= r.time {
                        break;
                    }
                    let mut spins = 0;
                    while done.load(Ordering::Acquire) < step * tasks {
                        wait(&mut spins);
                    }
                    let (from, to) = (step % 2 * len, (step + 1) % 2 * len);
                    // SAFETY: the tasks of this step only read the first, which those of the step before wrote, and write
                    // the second, each its own units.
                    let (before, next) = unsafe { (&*near.part(from, len), Ptr(near.get().add(to))) };
                    let (rows, dirs) = (0..r.batch, 0..r.dirs);
                    let s = Step { r, step, w: &panels, given, out: &out, near: before, next: Some(&next), apart: starts, rows, dirs };
                    best(&s, false, i % tasks, 1);
                    done.fetch_add(1, Ordering::Release);
                }
            });
        }
        by_sequences(&r, |rows, dirs| {
            let mut near = both();
            let (mut before, mut after) = near.split_at_mut(len);
            for step in 0..r.time {
                let next = Ptr(after.as_mut_ptr());
                let (rows, dirs) = (rows.clone(), dirs.clone());
                Step { r, step, w: &panels, given, out: &out, near: before, next: Some(&next), apart: starts, rows, dirs }.run(false);
                (before, after) = (after, before);
            }
        });
    })
}

/// Waits a moment for another thread.
fn wait(spins: &mut u32) {
    std::hint::spin_loop();
    *spins += 1;
    #[cfg(feature = "std")]
    if *spins > 4096 {
        // It may need this core.
        std::thread::yield_now();
    }
}

/// Adds the first values of each `step` of `from` to `to`.
#[inline(always)]
fn sum_rows<const FMA: bool>(from: &[f32], step: usize, to: &mut [f32]) {
    to.fill(0.0);
    for from in from.chunks(step) {
        for (to, x) in to.iter_mut().zip(from) {
            *to += x;
        }
    }
}
widest_fma!(add_rows, sum_rows, (from: &[f32], step: usize, to: &mut [f32]));

/// `apart` gets what reached the products of the states, only for a GRU, and the sums over time.
pub(super) fn recurrent_grad(kept: &[f32], w: &[f32], grad: &[f32], r: Recurrence, apart: Option<[&Ptr; 2]>) -> Buf {
    let n = r.hidden;
    let panels = Panels::new(w, r.dirs, 1, n, r.cell.gates() * n, true);
    typed(r.grad_words(), |out: &mut [f32]| {
        let out = Ptr(out.as_mut_ptr());
        let (all, g) = (r.sequences(), r.cell.gates());
        let extra = all * (r.time * g + 3);
        by_sequences(&r, |rows, dirs| {
            let mut near = vec![0.0; all * g * n];
            for step in (0..=r.time).rev() {
                let mine = dirs.clone().flat_map(|d| rows.clone().map(move |b| d * r.batch + b));
                for row in mine.filter(|_| step < r.time) {
                    let place = row * r.time + r.at(row / r.batch, step);
                    let to = &mut near[row * g * n..][..g * n];
                    // SAFETY: gradients of the step after this one, already written, of a sequence of this task.
                    unsafe {
                        if let (Cell::Gru, Some([through, _])) = (r.cell, apart) {
                            to.copy_from_slice(through.part(place * g * n, g * n));
                            continue;
                        }
                        to.copy_from_slice(out.part(place * g * n, g * n));
                        if r.cell == Cell::Gru {
                            // What reached the product of the last gate went through the reset gate.
                            to[2 * n..].copy_from_slice(out.part((extra + place) * n, n));
                        }
                    }
                }
                let (rows, dirs) = (rows.clone(), dirs.clone());
                Step { r, step, w: &panels, given: [kept, grad], out: &out, near: &near, next: None, apart: apart.map(|a| a[0]), rows, dirs }.run(true);
            }
            let Some([through, sums]) = apart else { return };
            for row in dirs.flat_map(|d| rows.clone().map(move |b| d * r.batch + b)) {
                let wide = g * n;
                // SAFETY: all steps of a sequence of this task, already written, and its place in the sums.
                let (own, sums) = unsafe { (&*out.part(row * r.time * wide, r.time * wide), sums.part(2 * row * wide, 2 * wide)) };
                let (states, inputs) = sums.split_at_mut(wide);
                if r.cell == Cell::Gru {
                    // SAFETY: as above.
                    add_rows(unsafe { through.part(row * r.time * wide, r.time * wide) }, wide, states);
                    inputs[..2 * n].copy_from_slice(&states[..2 * n]);
                    add_rows(&own[2 * n..], wide, &mut inputs[2 * n..]);
                } else {
                    add_rows(own, wide, states);
                    inputs.copy_from_slice(states);
                }
            }
        });
    })
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    /// Whole sequences to a thread, panels of a step, or threads that share all the steps, a layer gives the same bits.
    #[test]
    fn threads_do_not_change_the_bits() {
        let some = |n: usize, k: usize| (0..n).map(|i| ((i * 7919 + k) % 2003) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>();
        for cell in [Cell::Tanh, Cell::Gru, Cell::Lstm] {
            for batch in [1, 5, 14, 16] {
                for dirs in [1, 2] {
                    // One sequence has work for several threads that stay, and too little to wake them in each step.
                    let (time, hidden, g) = (7, if batch == 1 { 130 } else { 40 }, cell.gates());
                    let r = Recurrence { cell, batch, time, hidden, dirs, reverse: false, keep: true };
                    let all = r.sequences();
                    let (z, w) = (some(all * time * g * hidden, 1), some(dirs * g * hidden * hidden, 2));
                    let (bias, h, c) = (some(dirs * 2 * g * hidden, 3), some(all * hidden, 4), some(all * hidden, 5));
                    let turned = some(dirs * g * hidden * hidden, 6);
                    let grad = some(all * hidden * (time + 2), 7);
                    let run = |threads: usize| {
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                        pool.install(|| {
                            let bits = |b: &Buf, n: usize| crate::backend::cpu::data(b)[..n].iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            let kept = recurrent(&z, &w, &bias, [&h, &c], r, None);
                            let back = recurrent_grad(crate::backend::cpu::data(&kept), &turned, &grad, r, None);
                            let [same, starts] = recurrent_kept(&z, &w, &bias, [&h, &c], r);
                            let kept = bits(&kept, r.words());
                            assert_eq!(kept, bits(&same, r.words()));
                            let apart = recurrent_kept_grad(crate::backend::cpu::data(&same), &turned, &grad, r);
                            let steps = all * time * hidden;
                            let sizes = [steps * g + 2 * all * hidden, steps * g, 2 * all * g * hidden];
                            let apart: Vec<_> = apart.iter().zip(sizes).map(|(b, n)| bits(b, n)).collect();
                            (kept, bits(&back, r.grad_words()), bits(&starts, steps), apart)
                        })
                    };
                    let one = run(1);
                    assert!([2, 3, 4, 10].into_iter().all(|t| run(t) == one), "{batch} sequences, {dirs} directions");
                }
            }
        }
    }
}
