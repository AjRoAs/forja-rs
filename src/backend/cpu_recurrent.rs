//! Recurrent layers on the CPU: [`Backend::recurrent`] and its gradient. The weights are laid out once
//! for the whole sequence, and each step takes the product and the gates of [`UNITS`] units for all
//! sequences in one task, so that what a thread reads again in the next step is still in its cache.

use super::cpu::{Ptr, exp_neg, typed};
use super::simd::widest_fma;
use super::{Buf, Cell, Recurrence, threads};
use std::ops::Range;
use std::prelude::v1::*;

/// Units computed together, one per lane of the widest vectors.
const UNITS: usize = 16;
/// Sequences computed together.
const ROWS: usize = 8;
/// Multiplications that are worth a task.
const TASK: usize = 1 << 16;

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
        for b0 in self.rows.clone().step_by(ROWS) {
            let rows = ROWS.min(self.rows.end - b0);
            let state = |b: usize| &self.near[(dir * r.batch + b0 + b) * n..][..n];
            let mut v = [[[0.0; UNITS]; ROWS]; 4];
            for (gate, v) in v.iter_mut().enumerate().take(g) {
                *v = products::<FMA>(self.w.of(dir, panel, gate), rows, state);
                let bias = load(bias, (2 * dir * g + gate) * n + first, len);
                for v in &mut v[..rows] {
                    for i in 0..UNITS {
                        v[i] += bias[i];
                    }
                }
            }
            for b in 0..rows {
                let row = dir * r.batch + b0 + b;
                let place = row * r.time + t;
                let from = |gate: usize| {
                    let mut z = load(z, (place * g + gate) * n + first, len);
                    let bias = load(bias, ((2 * dir + 1) * g + gate) * n + first, len);
                    for i in 0..UNITS {
                        z[i] += bias[i];
                    }
                    z
                };
                let trace = all * n * (r.time + 4) + place * 4 * n + first;
                let mut h = [0.0; UNITS];
                match r.cell {
                    Cell::Tanh => {
                        let z = from(0);
                        for i in 0..UNITS {
                            h[i] = tanh(z[i] + v[0][b][i]);
                        }
                    }
                    Cell::Gru => {
                        let (zr, zk, zn) = (from(0), from(1), from(2));
                        let old = load(state(b), first, len);
                        let (mut reset, mut keep, mut now) = (h, h, h);
                        for i in 0..UNITS {
                            reset[i] = sigmoid(zr[i] + v[0][b][i]);
                            keep[i] = sigmoid(zk[i] + v[1][b][i]);
                            now[i] = tanh(zn[i] + reset[i] * v[2][b][i]);
                            h[i] = (1.0 - keep[i]) * now[i] + keep[i] * old[i];
                        }
                        if r.keep {
                            for (k, v) in [&reset, &keep, &now, &v[2][b]].into_iter().enumerate() {
                                self.store(trace + k * n, v, len);
                            }
                        }
                    }
                    Cell::Lstm => {
                        let (zi, zf, zg, zo) = (from(0), from(1), from(2), from(3));
                        let cell = (all * (r.time + 1) + row) * n + first;
                        let old = load(self.read(cell, len), 0, len);
                        let (mut i_, mut f, mut g_, mut o, mut c) = (h, h, h, h, h);
                        for i in 0..UNITS {
                            i_[i] = sigmoid(zi[i] + v[0][b][i]);
                            f[i] = sigmoid(zf[i] + v[1][b][i]);
                            g_[i] = tanh(zg[i] + v[2][b][i]);
                            o[i] = sigmoid(zo[i] + v[3][b][i]);
                            c[i] = f[i] * old[i] + i_[i] * g_[i];
                            h[i] = o[i] * tanh(c[i]);
                        }
                        self.store(cell, &c, len);
                        if r.keep {
                            for (k, v) in [&i_, &f, &g_, &o].into_iter().enumerate() {
                                self.store(trace + k * n, v, len);
                            }
                            let cells = all * n * (r.time + 4 + 4 * r.time);
                            self.store(cells + place * n + first, &c, len);
                        }
                    }
                }
                self.store(place * n + first, &h, len);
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
                let add = |to: &mut Lanes, v: &Lanes| {
                    for i in 0..UNITS {
                        to[i] += v[i];
                    }
                };
                if r.cell == Cell::Gru && after {
                    add(&mut dh, &load(self.read(direct, len), 0, len));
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
                add(&mut dh, &load(grad, place * n + first, len));
                if !after {
                    add(&mut dh, &load(grad, (all * r.time + row) * n + first, len));
                }
                let before = |start: usize, own: usize| match step.checked_sub(1) {
                    Some(s) => load(kept, own + (row * r.time + r.at(dir, s)) * n + first, len),
                    None => load(kept, (start + row) * n + first, len),
                };
                let trace = |k: usize| load(kept, all * n * (r.time + 4) + (place * 4 + k) * n + first, len);
                let to = |k: usize| (place * g + k) * n + first;
                match r.cell {
                    Cell::Tanh => {
                        let h = load(kept, place * n + first, len);
                        for i in 0..UNITS {
                            dh[i] *= 1.0 - h[i] * h[i];
                        }
                        self.store(to(0), &dh, len);
                    }
                    Cell::Gru => {
                        let old = before(all * (r.time + 2), 0);
                        let (reset, keep, now, product) = (trace(0), trace(1), trace(2), trace(3));
                        let mut d = [[0.0; UNITS]; 5];
                        for i in 0..UNITS {
                            d[1][i] = dh[i] * (old[i] - now[i]) * (keep[i] * (1.0 - keep[i]));
                            d[2][i] = dh[i] * (1.0 - keep[i]) * (1.0 - now[i] * now[i]);
                            d[0][i] = d[2][i] * product[i] * (reset[i] * (1.0 - reset[i]));
                            d[3][i] = d[2][i] * reset[i];
                            d[4][i] = dh[i] * keep[i];
                        }
                        (0..3).for_each(|k| self.store(to(k), &d[k], len));
                        self.store(extra + place * n + first, &d[3], len);
                        self.store(direct, &d[4], len);
                    }
                    Cell::Lstm => {
                        let cells = all * n * (r.time + 4 + 4 * r.time);
                        let (c, old) = (load(kept, cells + place * n + first, len), before(all * (r.time + 3), cells));
                        let (i_, f, g_, o) = (trace(0), trace(1), trace(2), trace(3));
                        let mut dc = match after {
                            true => load(self.read(c_first, len), 0, len),
                            false => load(grad, (all * (r.time + 1) + row) * n + first, len),
                        };
                        let mut d = [[0.0; UNITS]; 4];
                        for i in 0..UNITS {
                            let y = tanh(c[i]);
                            dc[i] += dh[i] * o[i] * (1.0 - y * y);
                            d[0][i] = dc[i] * g_[i] * (i_[i] * (1.0 - i_[i]));
                            d[1][i] = dc[i] * old[i] * (f[i] * (1.0 - f[i]));
                            d[2][i] = dc[i] * i_[i] * (1.0 - g_[i] * g_[i]);
                            d[3][i] = dh[i] * y * (o[i] * (1.0 - o[i]));
                            dc[i] *= f[i];
                        }
                        (0..4).for_each(|k| self.store(to(k), &d[k], len));
                        self.store(c_first, &dc, len);
                    }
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
    threads::run(tasks, |i| {
        let (dir, first) = (i / groups, i % groups * per);
        f(first..(first + per).min(r.batch), dir..dir + 1);
    });
}

#[inline(always)]
fn any<const FMA: bool>(s: &Step, back: bool, from: usize, count: usize) {
    s.task::<FMA>(back, from, count);
}
widest_fma!(best, any, (s: &Step, back: bool, from: usize, count: usize));

pub(super) fn recurrent(z: &[f32], w: &[f32], bias: &[f32], state: [&[f32]; 2], r: Recurrence) -> Buf {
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
        by_sequences(&r, |rows, dirs| {
            let mut near = vec![0.0; all * n];
            for step in 0..r.time {
                for row in dirs.clone().flat_map(|d| rows.clone().map(move |b| d * r.batch + b)) {
                    let at = step.checked_sub(1).map_or(all * (r.time + 2) + row, |s| row * r.time + r.at(row / r.batch, s));
                    // SAFETY: a state of a sequence of this task, written before this step.
                    near[row * n..][..n].copy_from_slice(unsafe { out.part(at * n, n) });
                }
                let (rows, dirs) = (rows.clone(), dirs.clone());
                Step { r, step, w: &panels, given: [z, bias], out: &out, near: &near, rows, dirs }.run(false);
            }
        });
    })
}

pub(super) fn recurrent_grad(kept: &[f32], w: &[f32], grad: &[f32], r: Recurrence) -> Buf {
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
                        to.copy_from_slice(out.part(place * g * n, g * n));
                        if r.cell == Cell::Gru {
                            // What reached the product of the last gate went through the reset gate.
                            to[2 * n..].copy_from_slice(out.part((extra + place) * n, n));
                        }
                    }
                }
                let (rows, dirs) = (rows.clone(), dirs.clone());
                Step { r, step, w: &panels, given: [kept, grad], out: &out, near: &near, rows, dirs }.run(true);
            }
        });
    })
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    /// Whole sequences to a thread or panels of a step, a layer gives the same bits.
    #[test]
    fn threads_do_not_change_the_bits() {
        let some = |n: usize, k: usize| (0..n).map(|i| ((i * 7919 + k) % 2003) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>();
        for cell in [Cell::Tanh, Cell::Gru, Cell::Lstm] {
            for batch in [1, 5, 14, 16] {
                for dirs in [1, 2] {
                    let (time, hidden, g) = (7, 40, cell.gates());
                    let r = Recurrence { cell, batch, time, hidden, dirs, reverse: false, keep: true };
                    let all = r.sequences();
                    let (z, w) = (some(all * time * g * hidden, 1), some(dirs * g * hidden * hidden, 2));
                    let (bias, h, c) = (some(dirs * 2 * g * hidden, 3), some(all * hidden, 4), some(all * hidden, 5));
                    let turned = some(dirs * g * hidden * hidden, 6);
                    let grad = some(all * hidden * (time + 2), 7);
                    let run = |threads: usize| {
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                        pool.install(|| {
                            let kept = recurrent(&z, &w, &bias, [&h, &c], r);
                            let back = recurrent_grad(crate::backend::cpu::data(&kept), &turned, &grad, r);
                            let bits = |b: &Buf, n: usize| crate::backend::cpu::data(b)[..n].iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            (bits(&kept, r.words()), bits(&back, r.grad_words()))
                        })
                    };
                    let one = run(1);
                    assert!([2, 3, 4, 10].into_iter().all(|t| run(t) == one), "{batch} sequences, {dirs} directions");
                }
            }
        }
    }
}
