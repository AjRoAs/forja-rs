//! Ranges, grids, masks and random tensors.

use super::*;

impl Tensor {
    /// `start`, `start + step`... up to but without `end`, as `I32`. The step may be negative.
    pub fn arange(start: i32, end: i32, step: i32, device: &Device) -> Tensor {
        assert_ne!(step, 0, "arange with step 0");
        let (from, to) = if step > 0 { (start, end) } else { (end, start) };
        let count = (to as i64 - from as i64)
            .max(0)
            .unsigned_abs()
            .div_ceil(step.unsigned_abs() as u64);
        let values = (0..count as i64)
            .map(|i| (start as i64 + i * step as i64) as i32)
            .collect();
        Tensor::from_i32(values, &[count as usize], device)
    }
    /// The identity matrix of `n` rows.
    pub fn eye(n: usize, device: &Device) -> Tensor {
        Tensor::diag_mask(n, n, 0, device).to_dtype(DType::F32)
    }

    /// A `Bool` matrix, true where `keep` accepts the column minus the row.
    pub(super) fn band(
        rows: usize,
        cols: usize,
        device: &Device,
        keep: impl Fn(i64) -> bool,
    ) -> Tensor {
        let at = |i: usize| keep((i % cols) as i64 - (i / cols) as i64) as i32;
        Tensor::from_i32((0..rows * cols).map(at).collect(), &[rows, cols], device)
            .to_dtype(DType::Bool)
    }
    /// True where [`Tensor::tril`] keeps the element: column minus row at most `k`.
    pub fn tril_mask(rows: usize, cols: usize, k: i64, device: &Device) -> Tensor {
        Tensor::band(rows, cols, device, |d| d <= k)
    }
    /// True where [`Tensor::triu`] keeps the element: column minus row at least `k`.
    pub fn triu_mask(rows: usize, cols: usize, k: i64, device: &Device) -> Tensor {
        Tensor::band(rows, cols, device, |d| d >= k)
    }
    /// True on the diagonal where column minus row is `k`.
    pub fn diag_mask(rows: usize, cols: usize, k: i64, device: &Device) -> Tensor {
        Tensor::band(rows, cols, device, |d| d == k)
    }

    // ---- grids ----

    /// The grid that 1-D coordinates span: tensor `i` holds coordinate `i` of every point. With
    /// `xy` the first two axes swap, as `indexing="xy"` in NumPy and PyTorch. `sparse` leaves the
    /// axes along which a tensor does not change with size 1, ready to broadcast.
    pub fn meshgrid(coordinates: &[&Tensor], xy: bool, sparse: bool) -> Vec<Tensor> {
        assert!(
            coordinates.iter().all(|c| c.rank() == 1),
            "meshgrid needs 1-D coordinates"
        );
        let rank = coordinates.len();
        let place = |i: usize| if xy && rank > 1 && i < 2 { 1 - i } else { i };
        let mut full = vec![0; rank];
        coordinates
            .iter()
            .enumerate()
            .for_each(|(i, c)| full[place(i)] = c.len());
        let one = |(i, c): (usize, &&Tensor)| {
            let mut shape = vec![1; rank];
            shape[place(i)] = c.len();
            let c = c.reshape(&shape);
            if sparse { c } else { c.expand(&full) }
        };
        coordinates.iter().enumerate().map(one).collect()
    }
    /// The position of every element of a tensor of `shape`, as `I32` of shape `[..shape, rank]`.
    pub fn cartesian_grid(shape: &[usize], device: &Device) -> Tensor {
        let axes: Vec<Tensor> = shape
            .iter()
            .map(|&n| Tensor::arange(0, n as i32, 1, device))
            .collect();
        let grid = Tensor::meshgrid(&axes.iter().collect::<Vec<_>>(), false, false);
        Tensor::stack(&grid.iter().collect::<Vec<_>>(), -1)
    }

    /// `on` at the class of each element and `off` elsewhere, along a new axis of `classes` at
    /// `axis` of the result, in `F32`: ONNX `OneHot`. Classes from `-classes` to -1 count from the
    /// end, and the rest of those out of range give `off` everywhere.
    pub fn one_hot_fill(&self, classes: usize, on: f32, off: f32, axis: isize) -> Tensor {
        let n = classes as i32;
        let class = self.detach().to_dtype(DType::I32);
        let class = &class + &(&class.lt(0).to_dtype(DType::I32) * n as f32);
        // NaN is not a class, whatever integer it converts to.
        let class = class.masked_fill(&!&self.is_finite(), -1.0).unsqueeze(axis);
        let mut line = vec![1; class.rank()];
        line[class.axis(axis)] = classes;
        let hit = class.eq(&Tensor::arange(0, n, 1, self.device()).reshape(&line));
        Tensor::full(off, hit.shape(), self.device()).masked_fill(&hit, on)
    }

    // ---- random ----

    /// Normal with the given mean and standard deviation.
    pub fn normal(shape: &[usize], mean: f32, std: f32, rng: &mut Rng, device: &Device) -> Tensor {
        let values = (0..numel(shape))
            .map(|_| mean + std * rng.normal())
            .collect();
        Tensor::from_vec(values, shape, device)
    }
    /// 1 with probability `p`, else 0, in `F32`.
    pub fn bernoulli(shape: &[usize], p: f32, rng: &mut Rng, device: &Device) -> Tensor {
        assert!((0.0..=1.0).contains(&p), "probability {p}");
        let values = (0..numel(shape))
            .map(|_| (rng.uniform() < p) as u8 as f32)
            .collect();
        Tensor::from_vec(values, shape, device)
    }
    /// Uniform in [0, 1), computed on the device from `seed` alone: the same numbers on every one,
    /// without sending them from the host as [`Tensor::uniform`] does. For dropout masks and noise,
    /// not for cryptography. Up to 2^31 elements.
    pub fn uniform_seeded(shape: &[usize], seed: u64, device: &Device) -> Tensor {
        // Element `i` is the finalizer of MurmurHash3 over term `i` of an arithmetic sequence. Its step
        // and a word mixed in halfway come from the seed, so that two seeds share no stretch.
        const MIX: [u32; 2] = [0x85EB_CA6B, 0xC2B2_AE35];
        const SCALE: f32 = 1.0 / (1u32 << 24) as f32;
        let mut words = Rng::new(seed);
        let [start, step, twist] = std::array::from_fn(|_| (words.next_u64() >> 32) as u32);
        let step = step | 1;
        let len = numel(shape);
        assert!(len <= 1 << 31, "{len} random numbers");
        if len == 0 || device.0.host(&device.0.upload(vec![0])).is_some() {
            use crate::rayon::prelude::*;
            let one = |i: usize| {
                let mut x = (i as u32).wrapping_mul(step).wrapping_add(start);
                x = (x ^ (x >> 16)).wrapping_mul(MIX[0]) ^ twist;
                x = (x ^ (x >> 13)).wrapping_mul(MIX[1]);
                ((x ^ (x >> 16)) >> 8) as f32 * SCALE
            };
            let values = (0..len).into_par_iter().with_min_len(1 << 14).map(one).collect();
            return Tensor::from_vec(values, shape, device);
        }
        let word = |w: u32| Tensor::from_i32(vec![w as i32], &[], device);
        // `x >> by`, bringing in zeros.
        let high = |x: &Tensor, by: i32| &(x >> by) & (u32::MAX >> by) as i32;
        let mix = |x: &Tensor, by: i32, c: u32| &(x ^ &high(x, by)) * &word(c);
        let x = Tensor::sequence(len, start, step, device);
        let x = &mix(&x, 16, MIX[0]) ^ &word(twist);
        let x = mix(&x, 13, MIX[1]);
        let x = high(&(&x ^ &high(&x, 16)), 8);
        (&x.to_dtype(DType::F32) * SCALE).reshape(shape)
    }
    /// `start + step * i` for `len` elements, wrapping around, as `I32`. Long ones are computed on
    /// the device.
    pub(crate) fn sequence(len: usize, start: u32, step: u32, device: &Device) -> Tensor {
        const SHORT: usize = 1 << 10;
        let line = |n: usize, start: u32, step: u32| {
            let at = |i: usize| (i as u32).wrapping_mul(step).wrapping_add(start) as i32;
            Tensor::from_i32((0..n).map(at).collect(), &[n], device)
        };
        if len <= SHORT || device.0.host(&device.0.upload(vec![0])).is_some() {
            return line(len, start, step);
        }
        // As the sum of a row and a column, which are short.
        let rows = len.div_ceil(SHORT);
        let down = line(rows, start, step.wrapping_mul(SHORT as u32)).reshape(&[rows, 1]);
        let all = &down + &line(SHORT, 0, step);
        all.reshape(&[rows * SHORT]).narrow(0, 0, len)
    }
    /// Standard normal, computed on the device as [`Tensor::uniform_seeded`]. The last digits are
    /// those of the logarithm and the cosine of each device.
    pub fn normal_seeded(shape: &[usize], seed: u64, device: &Device) -> Tensor {
        let mut seeds = Rng::new(seed);
        let mut draw = || Tensor::uniform_seeded(shape, seeds.next_u64(), device);
        // 1 - u, which is never 0.
        let radius = (&(&(&draw() * -1.0) + 1.0).ln() * -2.0).sqrt();
        &radius * &(&draw() * std::f32::consts::TAU).cos()
    }
    /// `count` classes drawn, with repetition, for each row of weights along the last axis, which
    /// need not add up to 1: `torch.multinomial(replacement=True)`, as `I32`. Runs on the host.
    pub fn categorical(&self, count: usize, rng: &mut Rng) -> Tensor {
        let classes = *self.shape().last().expect("categorical of a scalar");
        let weights = self.to_vec();
        let mut out = Vec::with_capacity(weights.len() / classes.max(1) * count);
        for row in weights.chunks(classes.max(1)) {
            assert!(
                row.iter().all(|w| w.is_finite() && *w >= 0.0),
                "weights are finite and not negative"
            );
            let mut total = 0.0;
            let ends: Vec<f64> = row
                .iter()
                .map(|&w| {
                    total += w as f64;
                    total
                })
                .collect();
            assert!(total > 0.0, "a row of weights that are all 0");
            // The first class whose end is past the point: one of weight 0 never is.
            for _ in 0..count {
                let point = rng.uniform() as f64 * total;
                out.push(ends.partition_point(|&end| end <= point) as i32);
            }
        }
        let mut shape = self.0.shape.clone();
        shape[self.rank() - 1] = count;
        Tensor::from_i32(out, &shape, self.device())
    }
}
