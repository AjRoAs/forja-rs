//! Whole layers in a few launches: normalization, the gradients of convolutions, pooling and LSTM.

use super::*;
use crate::backend::Aggregate;
use crate::backend::planar::Planar;

// Positions in [`KERNELS`], in the order of `layers.c`.
const NORM_APPLY: usize = position("norm_apply");
const NORM_SHORT: usize = position("norm_short");
const PAD_2D: usize = position("pad2d");
const FLIP_RUNS: usize = position("flip_runs");
const DEPTHWISE: usize = position("depthwise");
const DEPTHWISE_INPUT: usize = position("depthwise_input");
const DEPTHWISE_WEIGHT: usize = position("depthwise_weight");
const MAX_POOL: usize = position("max_pool");
const POOL_SHARE: usize = position("pool_share");
const POOL_SPREAD: usize = position("pool_spread");
const LSTM_CELL: usize = position("lstm_cell");
const LSTM_WEIGHTS: usize = position("lstm_weights");
const LSTM_STEP: usize = position("lstm_step");
const LSTM: usize = position("lstm");
const GATED_DELTA: usize = position("gated_delta");

/// Longest run of a row that one group normalizes.
const NORM_CHUNK: usize = 8192;
/// Largest hidden size for which one group runs the whole sequence, up to `LSTM_MAX` of `layers.c`:
/// above it, a launch per step spreads the products over the GPU.
const LSTM_ONE_GROUP: usize = 80;
/// Products of one LSTM launch and sequence. Systems reset a GPU that does not answer for seconds.
const LSTM_WORK: usize = 1 << 28;

impl Native {
    pub(super) fn normalize_rows(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Option<Scaling>) -> Option<Buf> {
        let out = self.alloc(rows * n);
        let (scale, shift) = s.map_or((a, a), |s| (s.scale, s.shift.unwrap_or(a)));
        let flags = s.map_or(0, |s| 1 | (s.shift.is_some() as usize) << 1);
        let (channels, inner) = s.map_or((1, 1), |s| (s.channels, s.inner));
        let with = |chunk: usize, parts: usize| {
            params([rows, n, chunk, parts, eps.to_bits() as usize, channels, inner, flags])
        };
        if n <= SHORT_ROW {
            let mems = [out.mem, raw(a), raw(scale), raw(shift)];
            self.launch(NORM_SHORT, &mems, with(n, 1), rows.div_ceil(self.0.driver.group()));
            return Some(Arc::new(out));
        }
        // Few long rows are cut further, down to a few values per item, to occupy the GPU.
        let wanted = (4 * MIN_GROUPS).div_ceil(rows.max(1));
        let chunk = n.div_ceil(wanted).clamp(8 * self.0.driver.group(), NORM_CHUNK).next_multiple_of(4);
        // Shorter runs once the moments come from elsewhere: 5 % less on a Radeon 880M.
        let chunk = if n > chunk { chunk.min(NORM_CHUNK / 2) } else { chunk };
        let parts = n.div_ceil(chunk);
        let mut p = with(chunk, parts);
        p[7] |= ((n.is_multiple_of(4) && (flags == 0 || inner.is_multiple_of(4))) as u32) << 2;
        // One reading for both moments: a long row leaves the cache before a second one.
        let stats = if parts > 1 { Some(self.aggregate_lines(a, &Aggregate::moments(rows, n))?) } else { None };
        let stats = raw(stats.as_ref().unwrap_or(a));
        self.launch(NORM_APPLY, &[out.mem, raw(a), stats, raw(scale), raw(shift)], p, rows * parts);
        Some(Arc::new(out))
    }

    /// Planes of `from` placed at `at` of planes of `to`, with zeros around, or cut where `at` is
    /// negative or they do not fit.
    pub(super) fn padded(&self, a: &Buf, planes: usize, from: [usize; 2], to: [usize; 2], at: [i32; 2]) -> Buf {
        if from == to && at == [0, 0] {
            return a.clone();
        }
        let len = planes * to[0] * to[1];
        let mut p = params([len, to[0], to[1], from[0], from[1]]);
        p[5] = at[0] as u32;
        p[6] = at[1] as u32;
        self.run(PAD_2D, &[raw(a)], p, len)
    }

    /// An implicit product: the windows are read in place and the result lands as `[n, out, lh, lw]`.
    pub(super) fn conv_forward(&self, x: &Buf, weight: &Buf, c: Planar) -> Option<Buf> {
        let (x, windows) = self.windows(x, &c);
        let (l, k) = (c.windows().iter().product::<usize>(), c.taps());
        let [cg, og] = [c.c, c.out].map(|v| v / c.groups);
        let out = Grid { offset: 0, rows: vec![(c.n, c.out * l), (l, 1)], cols: vec![(og, l)] };
        let len = c.n * c.out * l;
        let a = Operand::new(&windows, cg * c.plane())?;
        let b = Operand::new(&Grid::dense(og, k), og * k)?;
        let size = [c.groups, c.n * l, k, og];
        Some(self.conv_product([(raw(&x), a), (raw(weight), b)], Operand::new(&out, og * l)?, size, None, len))
    }

    /// The image, padded, and its windows as a grid: one row per position of the output, one column
    /// per weight of a filter of the first group.
    fn windows(&self, x: &Buf, c: &Planar) -> (Buf, Grid) {
        let [h, w] = c.padded_size();
        let x = self.padded(x, c.n * c.c, c.size, [h, w], [c.padding as i32; 2]);
        let [lh, lw] = c.windows();
        let grid = Grid {
            offset: 0,
            rows: vec![(c.n, c.c * h * w), (lh, c.stride[0] * w), (lw, c.stride[1])],
            cols: vec![(c.c / c.groups, h * w), (c.kernel[0], c.dilation[0] * w), (c.kernel[1], c.dilation[1])],
        };
        (x, grid)
    }

    /// The image `[n, c, h, w]` as products of the output gradient with the kernel, without copying
    /// the windows. The pixels are split by their position modulo the stride: those of one class use
    /// the same taps of the kernel, on consecutive outputs.
    pub(super) fn conv_input_grad(&self, g: &Buf, weight: &Buf, c: Planar) -> Option<Buf> {
        let (s, k, d) = (c.stride, c.kernel, c.dilation);
        let ([h, w], [lh, lw]) = (c.size, c.windows());
        let (plane, kk) = (h * w, k[0] * k[1]);
        let [cg, og] = [c.c, c.out].map(|v| v / c.groups);
        if !c.has_classes() && !Self::in_phases(&c) || c.n * c.c * plane * c.out == 0 {
            return None;
        }
        let len = c.out * cg * kk;
        let weight = self.run(FLIP_RUNS, &[raw(weight)], params([len, kk]), len);
        let margin = c.margin();
        let full = [lh + 2 * margin[0], lw + 2 * margin[1]];
        let area = full[0] * full[1];
        let g = self.padded(g, c.n * c.out, [lh, lw], full, margin.map(|m| m as i32));
        let len = c.n * c.c * plane;
        let out: Buf = Arc::new(self.alloc(len));
        if s[0] > k[0] || s[1] > k[1] {
            // Some pixels are in no window.
            self.launch(CLEAR, &[raw(&out)], params([len]), len.div_ceil(self.0.driver.group()));
        }
        // Without groups the classes across that read the same outputs are matrices of one product.
        let across = c.runs(1, c.groups > 1);
        for (ry, _, y) in c.runs(0, true) {
          for &(rx, count, x) in &across {
            let batch = if c.groups > 1 { [og * area, og * cg * kk, cg * plane] } else { [0, u32::MAX as usize, 1] };
            let ([ph, th], [pw, tw]) = ([y.pixels, y.taps], [x.pixels, x.taps]);
            let a = Grid {
                offset: y.output * full[1] + x.output,
                rows: vec![(c.n, c.out * area), (ph, full[1]), (pw, 1)],
                cols: vec![(og, area), (th, d[0] * full[1]), (tw, d[1])],
            };
            // As `n x k`: the channels of the image, then the inner axis.
            let b = Grid {
                offset: y.tap * k[1] + x.tap,
                rows: vec![(cg, kk)],
                cols: vec![(og, cg * kk), (th, s[0] * k[1]), (tw, s[1])],
            };
            let o = Grid {
                offset: ry * w + rx,
                rows: vec![(c.n, c.c * plane), (ph, s[0] * w), (pw, s[1])],
                cols: vec![(cg, plane)],
            };
            let inputs = [(raw(&g), Operand::new(&a, batch[0])?), (raw(&weight), Operand::new(&b, batch[1])?)];
            let size = [c.groups * count, c.n * ph * pw, og * th * tw, cg];
            self.conv_product(inputs, Operand::new(&o, batch[2])?, size, Some(&out), len);
          }
        }
        Some(out)
    }

    /// Whether the gradient of the image has few launches with any stride.
    pub(super) fn in_phases(c: &Planar) -> bool {
        c.groups == 1 && c.dilation == [1; 2]
    }

    /// The kernel as the product of the output gradient with the windows, read in place.
    pub(super) fn conv_weight_grad(&self, g: &Buf, x: &Buf, c: Planar) -> Option<Buf> {
        let (x, windows) = self.windows(x, &c);
        let (l, k) = (c.windows().iter().product::<usize>(), c.taps());
        let [cg, og] = [c.c, c.out].map(|v| v / c.groups);
        let grad = Grid { offset: 0, rows: vec![(og, l)], cols: vec![(c.n, c.out * l), (l, 1)] };
        let a = Operand::new(&grad, og * l)?;
        let b = Operand::new(&windows.transposed(), cg * c.plane())?;
        let out = Operand::new(&Grid::dense(og, k), og * k)?;
        let size = [c.groups, og, c.n * l, k];
        Some(self.conv_product([(raw(g), a), (raw(&x), b)], out, size, None, c.out * k))
    }

    fn pool_params(w: &Windows, len: usize) -> Params {
        params([len, w.h, w.w, w.kh, w.kw, w.stride, w.lh(), w.lw()])
    }
    pub(super) fn pool_max(&self, x: &Buf, w: Windows) -> Buf {
        // A window of many values that overlaps the next: down, and then across what that left.
        if w.stride == 1 && w.kh.min(w.kw) > 1 && w.kh * w.kw >= 16 {
            let down = self.pool_max(x, Windows { kw: 1, ..w });
            return self.pool_max(&down, Windows { h: w.lh(), kh: 1, ..w });
        }
        let len = w.n * w.c * w.lh() * w.lw();
        self.run(MAX_POOL, &[raw(x)], Self::pool_params(&w, len), len)
    }
    pub(super) fn pool_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Buf {
        if w.stride >= w.kh.max(w.kw) {
            return self.pool_apart(x, y, g, w);
        }
        let len = w.n * w.c * w.lh() * w.lw();
        let share = self.run(POOL_SHARE, &[raw(x), raw(y), raw(g)], Self::pool_params(&w, len), len);
        let len = w.n * w.c * w.h * w.w;
        self.run(POOL_SPREAD, &[raw(x), raw(y), raw(&share)], Self::pool_params(&w, len), len)
    }

    pub(super) fn depthwise_pass(&self, a: &Buf, b: &Buf, f: Fold, pass: Pass) -> Buf {
        let windows: usize = f.windows().iter().product();
        let taps: usize = f.kernel.iter().product();
        let values = |len: usize| {
            let axes = [f.size, f.kernel, f.stride, f.dilation, f.windows()];
            [len, f.c].into_iter().chain(axes.into_iter().flatten())
        };
        match pass {
            Pass::Forward => {
                let len = f.n * f.c * windows;
                self.run(DEPTHWISE, &[raw(a), raw(b)], params(values(len)), len)
            }
            Pass::InputGrad => self.run(DEPTHWISE_INPUT, &[raw(a), raw(b)], params(values(f.len())), f.len()),
            Pass::WeightGrad => {
                // Few weights would leave the GPU idle: their sums are cut into parts.
                let count = f.n * windows;
                let parts = (1usize << 16).div_ceil((f.c * taps).max(1)).clamp(1, count.div_ceil(64).max(1));
                let len = f.c * parts * taps;
                let p = params(values(len).chain([parts, count.div_ceil(parts), f.n]));
                let sums = self.run(DEPTHWISE_WEIGHT, &[raw(a), raw(b)], p, len);
                if parts == 1 {
                    return sums;
                }
                self.reduce(DType::F32, Reduce::Sum, &sums, f.c, parts, taps)
            }
        }
    }

    pub(super) fn delta_sequence(&self, [q, k, v]: [&Buf; 3], [decay, gain]: [&Buf; 2], state: &Buf, d: Delta) -> Buf {
        let Delta { heads, time, dk, dv } = d;
        let mems = [q, k, v, decay, gain, state].map(raw);
        self.run(GATED_DELTA, &mems, params([heads * dv, heads, time, dk, dv]), heads * (time + dk) * dv)
    }

    pub(super) fn lstm_step(&self, z: &Buf, c: &Buf, peephole: Option<&Buf>, batch: usize, hidden: usize) -> Buf {
        let len = 2 * batch * hidden;
        let p = params([len, hidden, peephole.is_some() as usize]);
        self.run(LSTM_CELL, &[raw(z), raw(c), raw(peephole.unwrap_or(c))], p, len)
    }

    pub(super) fn lstm_sequence(&self, z: &Buf, w: &Buf, state: [&Buf; 2], s: Sequence) -> Option<Buf> {
        let Sequence { batch, time, hidden, reverse, dirs } = s;
        let count = batch * dirs;
        if count * time * hidden == 0 {
            return None;
        }
        let r = Recurrence { cell: Cell::Lstm, batch, time, hidden, reverse, dirs, keep: false };
        if self.fits_whole(r) {
            return Some(self.whole_sequence(z, w, None, state, r));
        }
        let weights = 4 * hidden * hidden.next_multiple_of(4);
        let w = self.run(LSTM_WEIGHTS, &[raw(w)], params([dirs * weights, hidden, weights]), dirs * weights);
        let size = count * hidden;
        let out: Buf = Arc::new(self.alloc(size * (time + 2)));
        let state_at = |i: usize| view_params([size, size * (time + i), 1], vec![size], [vec![1]]);
        let copy = size.div_ceil(self.0.driver.group());
        for (i, part) in state.into_iter().enumerate() {
            self.launch(SCATTER, &[raw(&out), raw(part)], state_at(i), copy);
        }
        let mems = [raw(&out), raw(z), raw(&w)];
        let run = |first: usize, steps: usize| params([count, time, hidden, first, steps, reverse as usize, batch, weights]);
        if hidden <= LSTM_ONE_GROUP {
            let steps = (LSTM_WORK / weights).max(1);
            for first in (0..time).step_by(steps) {
                self.launch(LSTM, &mems, run(first, steps.min(time - first)), count);
            }
            return Some(out);
        }
        let units = self.0.driver.group() / 16;
        for step in 0..time {
            self.launch(LSTM_STEP, &mems, run(step, 1), count * hidden.div_ceil(units));
        }
        // The last h, which is also an output, goes with the last c.
        for d in 0..dirs {
            let at = if reverse != (d == 1) { 0 } else { time - 1 };
            let last = View {
                offset: (d * batch * time + at) * hidden,
                sizes: vec![batch, hidden],
                strides: vec![time * hidden, 1],
            };
            let last = self.gather(&out, &last);
            let len = batch * hidden;
            let p = view_params([len, size * time + d * len, 1], vec![len], [vec![1]]);
            self.launch(SCATTER, &[raw(&out), raw(&last)], p, len.div_ceil(self.0.driver.group()));
        }
        Some(out)
    }
}
