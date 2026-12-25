//! Cholesky and LU of one large matrix on GPUs without a vendor library. The device's matrix product
//! does nearly all the work. The diagonal blocks of Cholesky have a kernel
//! (`backend/gpu/chol_block.wgsl` and `backend/native/chol_block.c`); the panels of LU, with a search
//! for a pivot in every column, are for the host, which only gets those columns.

use super::*;

/// The order of a diagonal block, which fits a workgroup array of 16 KiB.
const BLOCK: usize = 64;

/// The least order for this path, on a card of its own and on a GPU that shares the memory of the
/// CPU. Below it the host is as fast or faster, copies included.
const LEAST: [usize; 2] = [1024, 2048];

fn takes(x: &Tensor, n: usize) -> bool {
    let (count, _, _) = x.matrices("blocked");
    let id = x.device().id();
    let kind = id.split(':').next().unwrap_or("");
    count == 1
        && n >= LEAST[x.device().0.shares_memory() as usize]
        && x.dtype() == DType::F32
        && matches!(kind, "gpu" | "hip" | "opencl")
}

fn run(name: &'static str, inputs: &[&Tensor], params: &[u32], len: usize) -> Option<Tensor> {
    if inputs[0].device().id().starts_with("gpu") {
        let shader = custom::Shader {
            name,
            output: "f32",
            inputs: &["f32"],
            source: &|| include_str!("../backend/gpu/chol_block.wgsl").into(),
        };
        return Tensor::dispatch(&shader, inputs, params, [1, 1, 1], &[len], DType::F32);
    }
    let kernel = custom::Kernel {
        name: name.into(),
        c: Some(include_str!("../backend/native/chol_block.c").into()),
        ..Default::default()
    };
    Tensor::launch(&kernel, inputs, params, &[len], DType::F32)
}

fn square(x: &Tensor, at: usize, rows: usize, cols: usize) -> Tensor {
    x.narrow(0, at, rows).narrow(1, at, cols)
}

/// `l` of one symmetric positive definite matrix, reading only its lower triangle. `None` if a
/// pivot is not positive: the host then names the matrix.
pub(super) fn cholesky(x: &Tensor) -> Option<Tensor> {
    let n = x.shape()[x.rank() - 1];
    if !takes(x, n) {
        return None;
    }
    let dev = x.device();
    let mut a = x.detach().reshape(&[n, n]);
    let mut columns = Vec::new();
    let mut k = 0;
    while k < n {
        let (b, r) = (BLOCK.min(n - k), n - k);
        let top = if r == b {
            a.clone()
        } else {
            square(&a, 0, b, b)
        };
        let out = run("chol_block", &[&top], &[b as u32], 2 * b * b)?;
        let l11 = out.narrow(0, 0, b * b).reshape(&[b, b]);
        let mut column = l11.clone();
        if r > b {
            let inverse = out.narrow(0, b * b, b * b).reshape(&[b, b]);
            let l21 = a.narrow(0, b, r - b).narrow(1, 0, b).matmul(&t(&inverse));
            // The upper triangle is updated too, but only the lower one is read later.
            a = &square(&a, b, r - b, r - b) - &l21.matmul(&t(&l21));
            column = Tensor::cat(&[&l11, &l21], 0);
        }
        if k > 0 {
            column = Tensor::cat(&[&Tensor::zeros(&[k, b], dev), &column], 0);
        }
        columns.push(column);
        k += b;
    }
    let l = Tensor::cat(&columns.iter().collect::<Vec<_>>(), 1).reshape(x.shape());
    let good = l
        .diagonal()
        .to_vec()
        .iter()
        .all(|&d| d > 0.0 && d.is_finite());
    good.then_some(l)
}

/// One panel of [`Lu`]: `b` columns from `k` on. All but `packed` are on the device.
struct Step {
    k: usize,
    b: usize,
    /// `l` and `u` of the panel, `[n - k, b]` by rows, on the host.
    packed: Vec<f32>,
    /// Which of the rows from `k` on goes to each place.
    order: Vec<u32>,
    /// The part of `l` below the diagonal block, and the part of `u` to its right.
    below: Option<(Tensor, Tensor)>,
    /// The inverses of both triangles of the block.
    inverses: [Tensor; 2],
}
/// `p a = l u` for one matrix, in pieces.
pub(super) struct Lu {
    n: usize,
    steps: Vec<Step>,
}

/// The least orders to invert and for the rest, on a card of its own and on a GPU that shares the
/// memory of the CPU, where only the products of an inverse make up for the way there and back.
const LEAST_LU: [[usize; 2]; 2] = [[1024, 2048], [2048, usize::MAX]];

/// `None` where the host alone is as fast, or if a pivot is 0 or not finite.
pub(super) fn lu(x: &Tensor, invert: bool) -> Option<Lu> {
    let (count, m, n) = x.matrices("lu");
    let id = x.device().id();
    let kind = id.split(':').next().unwrap_or("");
    if count != 1
        || m != n
        || n < LEAST_LU[x.device().0.shares_memory() as usize][!invert as usize]
        || x.dtype() != DType::F32
        || !matches!(kind, "gpu" | "hip" | "opencl")
    {
        return None;
    }
    let dev = x.device();
    let mut rest = x.detach().reshape(&[n, n]);
    let mut steps = Vec::new();
    for k in (0..n).step_by(BLOCK) {
        let (r, b) = (n - k, BLOCK.min(n - k));
        let mut packed = rest.narrow(1, 0, b).to_vec();
        let mut pivots = vec![0; b];
        dense::lu(Mat::new(&mut packed, r, b), &mut pivots);
        let good = |i: usize| packed[i * b + i] != 0.0 && packed[i * b + i].is_finite();
        if !(0..b).all(good) {
            return None;
        }
        let order: Vec<u32> = dense::permutation(&pivots, r)
            .iter()
            .map(|&i| i as u32)
            .collect();
        let inverse = |upper: bool| {
            let mut out: Vec<f32> = (0..b * b).map(|i| (i / b == i % b) as u32 as f32).collect();
            let how = Triangle {
                upper,
                unit: !upper,
                ..Default::default()
            };
            let block = Mat::read_only(&packed[..b * b], b, b);
            dense::solve_triangle(block, Mat::new(&mut out, b, b), how);
            Tensor::from_vec(out, &[b, b], dev)
        };
        let inverses = [inverse(false), inverse(true)];
        let below = (r > b).then(|| {
            let l = Tensor::from_vec(packed[b * b..].to_vec(), &[r - b, b], dev);
            let right = rest.narrow(1, b, r - b).index_select(0, &order);
            let u = inverses[0].matmul(&right.narrow(0, 0, b));
            rest = &right.narrow(0, b, r - b) - &l.matmul(&u);
            (l, u)
        });
        steps.push(Step {
            k,
            b,
            packed,
            order,
            below,
            inverses,
        });
    }
    Some(Lu { n, steps })
}

impl Lu {
    /// The rows of `p a`.
    pub fn rows(&self) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..self.n).collect();
        for s in &self.steps {
            let old = rows[s.k..].to_vec();
            for (to, &from) in rows[s.k..].iter_mut().zip(&s.order) {
                *to = old[from as usize];
            }
        }
        rows
    }
    /// The diagonal of `u`.
    pub fn pivots(&self) -> impl Iterator<Item = f64> + '_ {
        let of = |s: &'_ Step| {
            let b = s.b;
            (0..b)
                .map(|i| s.packed[i * b + i] as f64)
                .collect::<Vec<_>>()
        };
        self.steps.iter().flat_map(of)
    }
    /// `x` with `a x = b`.
    pub fn solve(&self, b: &Tensor) -> Tensor {
        let (n, cols) = (self.n, b.len() / self.n);
        let rows: Vec<u32> = self.rows().iter().map(|&r| r as u32).collect();
        let mut rest = b.detach().reshape(&[n, cols]).index_select(0, &rows);
        // The rows of `l` below a block move with the later panels.
        let mut parts = Vec::new();
        for (i, s) in self.steps.iter().enumerate() {
            let y = s.inverses[0].matmul(&rest.narrow(0, 0, s.b));
            if let Some((l, _)) = &s.below {
                let mut order: Vec<u32> = (0..(n - s.k - s.b) as u32).collect();
                for later in &self.steps[i + 1..] {
                    let from = later.k - s.k - s.b;
                    let old = order[from..].to_vec();
                    for (to, &at) in order[from..].iter_mut().zip(&later.order) {
                        *to = old[at as usize];
                    }
                }
                let l = l.index_select(0, &order);
                rest = &rest.narrow(0, s.b, n - s.k - s.b) - &l.matmul(&y);
            }
            parts.push(y);
        }
        let mut x: Option<Tensor> = None;
        for (s, y) in self.steps.iter().zip(parts).rev() {
            let y = match (&s.below, &x) {
                (Some((_, u)), Some(x)) => &y - &u.matmul(x),
                _ => y,
            };
            let part = s.inverses[1].matmul(&y);
            x = Some(match x {
                Some(x) => Tensor::cat(&[&part, &x], 0),
                None => part,
            });
        }
        x.expect("a matrix with rows").reshape(b.shape())
    }
}
