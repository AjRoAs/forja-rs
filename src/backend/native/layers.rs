//! Whole layers in a few launches: normalization, the gradients of convolutions, pooling and LSTM.

use super::*;

// Positions in [`KERNELS`], in the order of `layers.c`.
const NORM_STATS: usize = 53;
const NORM_APPLY: usize = 54;
const NORM_SHORT: usize = 55;
const PAD_2D: usize = 56;
const FLIP_RUNS: usize = 57;
const DEPTHWISE: usize = 58;
const DEPTHWISE_INPUT: usize = 59;
const DEPTHWISE_WEIGHT: usize = 60;
const MAX_POOL: usize = 61;
const POOL_SHARE: usize = 62;
const POOL_SPREAD: usize = 63;
const LSTM_CELL: usize = 64;
const LSTM_WEIGHTS: usize = 65;
const LSTM_STEP: usize = 66;
const LSTM: usize = 67;
const SORT_BLOCKS: usize = 68;
const MERGE_BLOCKS: usize = 69;
const WINO_IMAGE: usize = 70;
const WINO_KERNEL: usize = 71;
const WINO_RESULT: usize = 72;
const GATED_DELTA: usize = 74;

/// Longest run of a row that one group normalizes.
const NORM_CHUNK: usize = 8192;
/// Largest hidden size for which one group runs the whole sequence, up to `LSTM_MAX` of `layers.c`:
/// above it, a launch per step spreads the products over the GPU.
const LSTM_ONE_GROUP: usize = 80;
/// Products of one LSTM launch and sequence. Systems reset a GPU that does not answer for seconds.
const LSTM_WORK: usize = 1 << 28;

/// Fewest input channels for a Winograd convolution.
const WINO_CHANNELS: usize = 48;
/// Tiles of 4x4 outputs, over all images, from which it always pays to transform the kernels.
const WINO_TILES: usize = 64;
/// Bytes of transformed kernels that a discrete GPU keeps in its cache.
const WINO_CACHED: usize = 24 << 20;
/// Bytes of transformed image and result at a time. In parts that fit in the cache of the GPU,
/// large images take a quarter less time.
const WINO_PART: usize = 8 << 20;
/// The same for integrated GPUs, where no useful part fits in the cache and larger ones are faster.
const WINO_PART_SHARED: usize = 64 << 20;

/// A convolution over at most two spatial axes.
#[derive(Clone, Copy)]
pub(super) struct Planar {
    n: usize,
    c: usize,
    out: usize,
    groups: usize,
    size: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    /// On all four sides.
    padding: usize,
}

impl From<Conv> for Planar {
    fn from(c: Conv) -> Planar {
        Planar {
            n: c.n,
            c: c.c,
            out: c.out,
            groups: 1,
            size: [c.h, c.w],
            kernel: [c.kh, c.kw],
            stride: [c.stride; 2],
            dilation: [1; 2],
            padding: c.padding,
        }
    }
}

impl Planar {
    /// `None` with three spatial axes.
    pub(super) fn from_fold(f: Fold, out: usize, groups: usize) -> Option<Planar> {
        let last = |v: [usize; 3]| [v[1], v[2]];
        (f.size[0] == 1).then(|| Planar {
            n: f.n,
            c: f.c,
            out,
            groups,
            size: last(f.size),
            kernel: last(f.kernel),
            stride: last(f.stride),
            dilation: last(f.dilation),
            padding: 0,
        })
    }
    fn padded_size(&self) -> [usize; 2] {
        self.size.map(|s| s + 2 * self.padding)
    }
    /// Elements of a padded channel.
    fn plane(&self) -> usize {
        self.padded_size().iter().product()
    }
    fn windows(&self) -> [usize; 2] {
        let size = self.padded_size();
        std::array::from_fn(|i| (size[i] - self.dilation[i] * (self.kernel[i] - 1) - 1) / self.stride[i] + 1)
    }
    /// Weights of a filter.
    fn taps(&self) -> usize {
        self.c / self.groups * self.kernel[0] * self.kernel[1]
    }
    /// The convolution, or the gradient of its image if `back`, for kernels of 3x3 without strides,
    /// dilation or groups.
    fn winograd(&self, back: bool) -> Option<Winograd> {
        let plain = self.kernel == [3; 2] && self.stride == [1; 2] && self.dilation == [1; 2] && self.groups == 1;
        plain.then(|| {
            let [mut from, mut to] = [(self.c, self.size), (self.out, self.windows())];
            let mut padding = self.padding;
            if back {
                // The padding that undoes the first one is negative above 2.
                (from, to, padding) = (to, from, 2usize.wrapping_sub(padding));
            }
            Winograd { n: self.n, from: from.0, to: to.0, size: from.1, into: to.1, padding }
        })
    }
}

/// A 3x3 convolution of stride 1, from `[n, from, size]` to `[n, to, into]`, by the method of
/// Winograd: 4x4 outputs with 36 products instead of 144, after transforming image and kernels.
struct Winograd {
    n: usize,
    from: usize,
    to: usize,
    size: [usize; 2],
    into: [usize; 2],
    /// Wraps around below 0.
    padding: usize,
}

impl Winograd {
    /// Tiles of 4x4 outputs down and across.
    fn tiles(&self) -> [usize; 2] {
        self.into.map(|v| v.div_ceil(4))
    }
    /// Whether it is faster than the direct product, from sweeps on an RTX 5060 Ti and a Radeon
    /// 880M. Few input channels save fewer products than the transforms cost, and with few tiles
    /// the transform of the kernels does not pay unless they stay in the cache.
    fn pays(&self, slow_memory: bool) -> bool {
        let tiles = self.n * self.tiles().iter().product::<usize>();
        let cached = !slow_memory && 4 * 36 * self.from * self.to <= WINO_CACHED;
        self.from >= WINO_CHANNELS && tiles > 0 && (tiles >= WINO_TILES || cached)
    }
}

impl Native {
    /// `None` where the direct product is faster, or with `FORJA_WINOGRAD=0`.
    fn conv_winograd(&self, x: &Buf, weight: &Buf, c: Planar, back: bool) -> Option<Buf> {
        let slow = self.0.driver.slow_memory();
        let c = c.winograd(back).filter(|w| w.pays(slow))?;
        if std::env::var_os("FORJA_WINOGRAD").is_some_and(|v| v == "0") {
            return None;
        }
        let (group, pairs) = (self.0.driver.group(), c.from * c.to);
        let [stride_to, stride_from] = if back { [9, 9 * c.to] } else { [9 * c.from, 9] };
        let kernels = self.alloc(36 * pairs);
        let p = params([pairs, c.from, stride_to, stride_from, back as usize]);
        self.launch(WINO_KERNEL, &[kernels.mem, raw(weight)], p, pairs.div_ceil(group));

        let [down, across] = c.tiles();
        let all = c.n * down * across;
        // As many tiles at a time as fill whole groups of the product.
        let bytes = if slow { WINO_PART_SHARED } else { WINO_PART };
        let step = (bytes / (4 * 36 * (c.from + c.to))).max(1).next_multiple_of(128).min(all);
        let out: Buf = Arc::new(self.alloc(c.n * c.to * c.into[0] * c.into[1]));
        let image = self.alloc(36 * c.from * step);
        let products: Buf = Arc::new(self.alloc(36 * c.to * step));
        for first in (0..all).step_by(step) {
            let tiles = step.min(all - first);
            let transform = |kernel, mems: [u64; 2], channels: usize, [h, w]: [usize; 2], padding: usize| {
                let len = channels * tiles;
                let mut p = params([len, channels, first, tiles, down, across, h, w]);
                p[8] = padding as u32;
                self.launch(kernel, &mems, p, len.div_ceil(group));
            };
            let planes = |channels| Operand::new(&Grid::dense(channels, tiles).transposed(), channels * tiles);
            transform(WINO_IMAGE, [image.mem, raw(x)], c.from, c.size, c.padding);
            let inputs = [(image.mem, planes(c.from)?), (kernels.mem, Operand::new(&Grid::dense(c.to, c.from), pairs)?)];
            self.product(inputs, planes(c.to)?, [36, tiles, c.from, c.to], Some(&products));
            transform(WINO_RESULT, [raw(&out), raw(&products)], c.to, c.into, 0);
        }
        Some(out)
    }

    pub(super) fn normalize_rows(&self, a: &Buf, rows: usize, n: usize, eps: f32, s: Option<Scaling>) -> Buf {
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
            return Arc::new(out);
        }
        // Few long rows are cut further, down to a few values per item, to occupy the GPU.
        let wanted = (4 * MIN_GROUPS).div_ceil(rows.max(1));
        let chunk = n.div_ceil(wanted).clamp(8 * self.0.driver.group(), NORM_CHUNK);
        let parts = n.div_ceil(chunk);
        let p = with(chunk, parts);
        let stats = (parts > 1).then(|| {
            let stats = self.alloc(2 * rows * parts);
            self.launch(NORM_STATS, &[stats.mem, raw(a)], p, rows * parts);
            stats
        });
        let stats = stats.as_ref().map_or(raw(a), |s| s.mem);
        self.launch(NORM_APPLY, &[out.mem, raw(a), stats, raw(scale), raw(shift)], p, rows * parts);
        Arc::new(out)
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
        if let Some(y) = self.conv_winograd(x, weight, c, false) {
            return Some(y);
        }
        let (x, windows) = self.windows(x, &c);
        let (l, k) = (c.windows().iter().product::<usize>(), c.taps());
        let [cg, og] = [c.c, c.out].map(|v| v / c.groups);
        let out = Grid { offset: 0, rows: vec![(c.n, c.out * l), (l, 1)], cols: vec![(og, l)] };
        let len = c.n * c.out * l;
        let a = Operand::new(&windows, cg * c.plane())?;
        let b = Operand::new(&Grid::dense(og, k), og * k)?;
        let into: Buf = Arc::new(self.alloc(len));
        let size = [c.groups, c.n * l, k, og];
        Some(self.product([(raw(&x), a), (raw(weight), b)], Operand::new(&out, og * l)?, size, Some(&into)))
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
        // A product per class. With a large stride windows overlap little, and copies are cheap.
        let simple = (0..2).all(|i| s[i] == 1 || (s[i] == 2 && d[i] == 1));
        if !simple || c.n * c.c * plane * c.out == 0 {
            return None;
        }
        if let Some(y) = self.conv_winograd(g, weight, c, true) {
            return Some(y);
        }
        let len = c.out * cg * kk;
        let weight = self.run(FLIP_RUNS, &[raw(weight)], params([len, kk]), len);
        let margin: [usize; 2] = std::array::from_fn(|i| d[i] * (k[i] / s[i] + 1));
        let full = [lh + 2 * margin[0], lw + 2 * margin[1]];
        let area = full[0] * full[1];
        let g = self.padded(g, c.n * c.out, [lh, lw], full, margin.map(|m| m as i32));
        // For class `r` of axis `i`: pixels, taps, the first tap in the flipped kernel, and the
        // first output they meet, in the padded gradient.
        let class = |i: usize, r: usize| {
            let first = (r + c.padding) % s[i];
            let taps = k[i].saturating_sub(first).div_ceil(s[i]);
            let pixels = c.size[i].saturating_sub(r).div_ceil(s[i]);
            (pixels * taps > 0).then(|| {
                let span = taps - 1;
                (pixels, taps, k[i] - 1 - first - s[i] * span, (r + c.padding) / s[i] + margin[i] - d[i] * span)
            })
        };
        let len = c.n * c.c * plane;
        let out: Buf = Arc::new(self.alloc(len));
        if s[0] > k[0] || s[1] > k[1] {
            // Some pixels are in no window.
            self.launch(CLEAR, &[raw(&out)], params([len]), len.div_ceil(self.0.driver.group()));
        }
        for (ry, rx) in (0..s[0]).flat_map(|y| (0..s[1]).map(move |x| (y, x))) {
            let (Some((ph, th, wy, gy)), Some((pw, tw, wx, gx))) = (class(0, ry), class(1, rx)) else {
                continue;
            };
            let a = Grid {
                offset: gy * full[1] + gx,
                rows: vec![(c.n, c.out * area), (ph, full[1]), (pw, 1)],
                cols: vec![(og, area), (th, d[0] * full[1]), (tw, d[1])],
            };
            // As `n x k`: the channels of the image, then the inner axis.
            let b = Grid {
                offset: wy * k[1] + wx,
                rows: vec![(cg, kk)],
                cols: vec![(og, cg * kk), (th, s[0] * k[1]), (tw, s[1])],
            };
            let o = Grid {
                offset: ry * w + rx,
                rows: vec![(c.n, c.c * plane), (ph, s[0] * w), (pw, s[1])],
                cols: vec![(cg, plane)],
            };
            let inputs = [(raw(&g), Operand::new(&a, og * area)?), (raw(&weight), Operand::new(&b, og * cg * kk)?)];
            let size = [c.groups, c.n * ph * pw, og * th * tw, cg];
            self.product(inputs, Operand::new(&o, cg * plane)?, size, Some(&out));
        }
        Some(out)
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
        Some(self.product([(raw(g), a), (raw(&x), b)], out, [c.groups, og, c.n * l, k], None))
    }

    fn pool_params(w: &Windows, len: usize) -> Params {
        params([len, w.h, w.w, w.kh, w.kw, w.stride, w.lh(), w.lw()])
    }
    pub(super) fn pool_max(&self, x: &Buf, w: Windows) -> Buf {
        let len = w.n * w.c * w.lh() * w.lw();
        self.run(MAX_POOL, &[raw(x)], Self::pool_params(&w, len), len)
    }
    pub(super) fn pool_grad(&self, x: &Buf, y: &Buf, g: &Buf, w: Windows) -> Buf {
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

    /// Sorted blocks, and then runs twice as long after each pass.
    pub(super) fn sort_lines(&self, keys: &Buf, lines: usize, n: usize) -> Buf {
        let block = 4 * self.0.driver.group();
        let groups = lines * n.div_ceil(block);
        let pair = || (self.alloc(lines * n), self.alloc(lines * n));
        let mut sorted = pair();
        self.launch(SORT_BLOCKS, &[sorted.0.mem, sorted.1.mem, raw(keys)], params([n]), groups);
        let mut width = block;
        while width < n {
            let next = pair();
            let mems = [next.0.mem, next.1.mem, sorted.0.mem, sorted.1.mem];
            self.launch(MERGE_BLOCKS, &mems, params([n, width]), groups);
            sorted = next;
            width *= 2;
        }
        Arc::new(sorted.1)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn winograd_runs_where_it_pays() {
        let plain = |n, c: usize, side, out| Planar {
            n,
            c,
            out,
            groups: 1,
            size: [side; 2],
            kernel: [3; 2],
            stride: [1; 2],
            dilation: [1; 2],
            padding: 1,
        };
        let pays = |c: Planar, back, slow| c.winograd(back).is_some_and(|w| w.pays(slow));
        // Discrete and integrated.
        for (c, want) in [
            (plain(1, 128, 512, 128), [true, true]),
            (plain(1, 512, 64, 512), [true, true]),
            (plain(1, 48, 8, 48), [true, false]),
            (plain(1, 1280, 16, 1280), [false, false]),
            (plain(4, 1280, 16, 1280), [true, true]),
            (plain(1, 47, 512, 128), [false, false]),
            (Planar { stride: [1, 2], ..plain(1, 128, 512, 128) }, [false, false]),
            (Planar { dilation: [2, 1], ..plain(1, 128, 512, 128) }, [false, false]),
            (Planar { kernel: [3, 1], ..plain(1, 128, 512, 128) }, [false, false]),
            (Planar { groups: 2, ..plain(1, 128, 512, 128) }, [false, false]),
        ] {
            assert_eq!([false, true].map(|slow| pays(c, false, slow)), want);
        }
        // The gradient of the image starts from the channels of the result.
        assert!(pays(plain(1, 3, 512, 128), true, false) && !pays(plain(1, 128, 512, 3), true, false));
    }
}
