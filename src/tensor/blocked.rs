//! Cholesky and LU of one large matrix on GPUs without a vendor library, by the shaders of
//! `backend/gpu/factor.rs`. Everything here gives `None` where they do not run, and also if a pivot
//! is 0 or not finite: the host then names the matrix, or spreads the NaN as it does.

use super::*;
use crate::backend::gpu::{
    Gpu,
    factor::{BLOCK, MOST_ROWS, MOST_TILED, Right, right_at, row_length, rows_of},
};

/// Smaller matrices are as fast on the host.
const LEAST: usize = 128;

/// The GPU of one square matrix that is for these shaders, and its order.
fn takes(x: &Tensor, most: usize) -> Option<(&Gpu, usize)> {
    let (count, m, n) = x.matrices("blocked");
    let fits = count == 1 && m == n && (LEAST..=most).contains(&n) && x.dtype() == DType::F32;
    let gpu = fits.then(|| x.device().wgpu()).flatten()?;
    gpu.factors().then_some((gpu, n))
}

/// The matrix in `rows` rows of `length`, with an identity below and to the right of it if it is
/// for a Cholesky, or its right sides from column `from` on.
fn lay_out(x: &Tensor, b: Option<&Tensor>, [rows, length, from, cols]: [usize; 4]) -> Option<Tensor> {
    let n = x.shape()[x.rank() - 1];
    let shader = custom::Shader {
        name: "factor_matrix",
        output: "vec4<f32>",
        inputs: &["f32", "f32"],
        source: &|| {
            "@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = (g.x + g.y * p[6]) * 256u + lane; let stride = p[2] / 4u;
    if (i >= p[1] * stride) { return; }
    let n = p[0]; let r = i / stride; let c = i % stride * 4u; var v = vec4<f32>();
    for (var q = 0u; q < 4u; q++) {
        let k = c + q;
        if (k < n && r < n) { v[q] = a[r * n + k]; }
        else if (k >= p[3] && k < p[3] + p[4]) {
            if (p[5] == 1u) { v[q] = b[r * p[4] + k - p[3]]; } else { v[q] = select(0.0, 1.0, k - p[3] == r); }
        }
    }
    o[i] = v;
}"
            .into()
        },
    };
    let groups = (rows * length).div_ceil(4 * 256);
    let across = groups.min(1 << 15);
    let params = [n, rows, length, from, cols, b.is_some() as usize, across].map(|v| v as u32);
    let groups = [across as u32, groups.div_ceil(across) as u32, 1];
    let inputs = [&x.detach(), &b.unwrap_or(x).detach()];
    Tensor::dispatch(&shader, &inputs, &params, groups, &[rows, length], DType::F32)
}

/// `l` of one symmetric positive definite matrix, reading only its lower triangle.
pub(super) fn cholesky(x: &Tensor) -> Option<Tensor> {
    let (gpu, n) = takes(x, MOST_TILED)?;
    let dev = x.device();
    // The shader reads four columns at a time.
    let whole = n.next_multiple_of(4);
    let padded = if n == whole {
        None
    } else {
        Some(lay_out(x, None, [whole, whole, 0, whole])?)
    };
    let l = gpu.cholesky(&dev.settled(padded.as_ref().unwrap_or(x).buffer()), whole);
    let l = Tensor::leaf(dev, l, vec![whole, whole], false);
    let good = |d: &f32| *d > 0.0 && d.is_finite();
    if !l.diagonal().to_vec().iter().all(good) {
        return None;
    }
    let l = if n == whole { l } else { l.narrow(0, 0, n).narrow(1, 0, n) };
    Some(l.reshape(x.shape()))
}

/// `p a = l u` of one matrix, on its device.
pub(super) struct Lu {
    n: usize,
    /// `l` and `u` in one, and the solutions to the right of them.
    packed: Tensor,
    rows: Vec<usize>,
    pivots: Vec<f32>,
    right: Right,
}

/// The factors, and what solves `a x = b` for the right sides `b`, or for an identity.
pub(super) fn lu(x: &Tensor, b: Option<&Tensor>, invert: bool) -> Option<Lu> {
    let (gpu, n) = takes(x, MOST_ROWS)?;
    let right = match b {
        _ if invert => Right::Identity,
        Some(b) if b.dtype() == DType::F32 && !b.is_empty() => Right::Columns(b.len() / n),
        Some(_) => return None,
        None => Right::None,
    };
    let cols = match right {
        Right::None => 0,
        Right::Columns(cols) => cols,
        Right::Identity => n,
    };
    let packed = lay_out(x, b, [n, row_length(n, right), right_at(n), cols])?;
    let dev = x.device();
    let buf = dev.settled(packed.buffer());
    let chosen = Tensor::typed_leaf(dev, gpu.lu(&buf, n, right), vec![n], DType::I32, false);
    let diagonal = packed.narrow(1, 0, n).diagonal();
    let read = Tensor::read_all(&[&diagonal, &chosen]);
    let pivots = read[0].to_vec();
    if !pivots.iter().all(|&p| p != 0.0 && p.is_finite()) {
        return None;
    }
    let chosen: Vec<u32> = read[1].to_vec_i32().iter().map(|&r| r as u32).collect();
    let rows = rows_of(&chosen);
    Some(Lu { n, packed, rows, pivots, right })
}

impl Lu {
    /// The rows of `p a`.
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }
    /// The diagonal of `u`.
    pub fn pivots(&self) -> &[f32] {
        &self.pivots
    }
    /// `l` and `u` in one matrix.
    pub fn factors(&self) -> Tensor {
        self.packed.narrow(1, 0, self.n)
    }
    /// `x` with `a x = b`, or the inverse.
    pub fn solution(&self) -> Tensor {
        let first = self.n.next_multiple_of(BLOCK);
        match self.right {
            Right::None => panic!("a factorization without right sides"),
            Right::Columns(cols) => self.packed.narrow(1, first, cols),
            Right::Identity => {
                let mut place = vec![0; self.n];
                self.rows.iter().enumerate().for_each(|(i, &r)| place[r] = i as u32);
                self.packed.narrow(1, first, self.n).index_select(1, &place)
            }
        }
    }
}
