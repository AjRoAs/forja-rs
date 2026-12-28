//! Ranges, grids and masks.

use super::*;

/// `count` numbers from `start` to `end`, from the nearest end so that both are exact.
fn line(start: f32, end: f32, count: usize) -> impl Iterator<Item = f64> {
    let (start, end) = (f64::from(start), f64::from(end));
    let step = (end - start) / count.saturating_sub(1).max(1) as f64;
    (0..count).map(move |i| if 2 * i < count { start + step * i as f64 } else { end - step * (count - 1 - i) as f64 })
}

impl Tensor {
    /// `start`, `start + step`... up to but without `end`, as `I32`. The step may be negative.
    pub fn arange(start: i32, end: i32, step: i32, device: &Device) -> Tensor {
        assert_ne!(step, 0, "arange with step 0");
        let (from, to) = if step > 0 { (start, end) } else { (end, start) };
        let count = (to as i64 - from as i64)
            .max(0)
            .unsigned_abs()
            .div_ceil(step.unsigned_abs() as u64);
        if let Some(y) = Tensor::line(start as u32, step as u32, &[count as usize], DType::I32, device) {
            return y;
        }
        let values = (0..count as i64)
            .map(|i| (start as i64 + i * step as i64) as i32)
            .collect();
        Tensor::from_i32(values, &[count as usize], device)
    }
    /// `count` numbers from `start` to `end`, both included, at equal distances.
    pub fn linspace(start: f32, end: f32, count: usize, device: &Device) -> Tensor {
        let v = line(start, end, count).map(|x| x as f32).collect();
        Tensor::from_vec(v, &[count], device)
    }
    /// `base` to the power of each number of [`Tensor::linspace`].
    pub fn logspace(start: f32, end: f32, count: usize, base: f64, device: &Device) -> Tensor {
        let v = line(start, end, count).map(|x| libm::pow(base, x) as f32).collect();
        Tensor::from_vec(v, &[count], device)
    }
    /// The identity matrix of `n` rows.
    pub fn eye(n: usize, device: &Device) -> Tensor {
        Tensor::direct_band(n, n, [0, 0], DType::F32, device)
            .unwrap_or_else(|| Tensor::diag_mask(n, n, 0, device).to_dtype(DType::F32))
    }

    /// A `Bool` matrix, true where the column minus the row is in `lo..=hi`.
    pub(super) fn band(
        rows: usize,
        cols: usize,
        device: &Device,
        [lo, hi]: [i64; 2],
    ) -> Tensor {
        if let Some(y) = Tensor::direct_band(rows, cols, [lo, hi], DType::Bool, device) {
            return y;
        }
        let at = |i: usize| (lo..=hi).contains(&((i % cols) as i64 - (i / cols) as i64)) as i32;
        Tensor::from_i32((0..rows * cols).map(at).collect(), &[rows, cols], device)
            .to_dtype(DType::Bool)
    }
    /// True where [`Tensor::tril`] keeps the element: column minus row at most `k`.
    pub fn tril_mask(rows: usize, cols: usize, k: i64, device: &Device) -> Tensor {
        Tensor::band(rows, cols, device, [i64::MIN, k])
    }
    /// True where [`Tensor::triu`] keeps the element: column minus row at least `k`.
    pub fn triu_mask(rows: usize, cols: usize, k: i64, device: &Device) -> Tensor {
        Tensor::band(rows, cols, device, [k, i64::MAX])
    }
    /// True on the diagonal where column minus row is `k`.
    pub fn diag_mask(rows: usize, cols: usize, k: i64, device: &Device) -> Tensor {
        Tensor::band(rows, cols, device, [k, k])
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

    /// `start + step * i` for `len` elements, wrapping around, as `I32`. Long ones are computed on
    /// the device.
    pub(crate) fn sequence(len: usize, start: u32, step: u32, device: &Device) -> Tensor {
        if let Some(y) = Tensor::line(start, step, &[len], DType::I32, device) {
            return y;
        }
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
}
