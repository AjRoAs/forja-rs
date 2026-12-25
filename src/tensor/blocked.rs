//! Cholesky, LU and QR of one large matrix on GPUs, by the kernels of `backend/factor.rs`. On CUDA they
//! come before cuSOLVER, which needs from 1.05 to 1.8 times as long and may not be installed. Everything
//! here gives `None` where they do not run, and also if a pivot is 0 or not finite: the host then names
//! the matrix, or spreads the NaN as it does.

use super::*;
use crate::backend::{
    Buf,
    factor::{BLOCK, GAVE_UP, MOST_ROWS, MOST_TILED, Right, right_at, row_length, rows_of},
};

/// Smaller matrices are as fast on the host.
const LEAST: usize = 128;

/// A GPU that runs those kernels.
enum Engine<'a> {
    #[cfg(feature = "gpu")]
    Wgpu(&'a crate::backend::gpu::Gpu),
    #[cfg(feature = "native")]
    Native(&'a crate::backend::native::Native),
}

impl Engine<'_> {
    fn of(device: &Device) -> Option<Engine<'_>> {
        #[cfg(feature = "gpu")]
        if let Some(g) = device.wgpu().filter(|g| g.factors()) {
            return Some(Engine::Wgpu(g));
        }
        #[cfg(feature = "native")]
        if let Some(n) = device.native().filter(|n| n.factors()) {
            return Some(Engine::Native(n));
        }
        None
    }
    fn cholesky(&self, a: &Buf, n: usize) -> Buf {
        match self {
            #[cfg(feature = "gpu")]
            Engine::Wgpu(g) => g.cholesky(a, n),
            #[cfg(feature = "native")]
            Engine::Native(e) => e.cholesky(a, n),
        }
    }
    fn qr(&self, w: &Buf, n: usize) {
        match self {
            #[cfg(feature = "gpu")]
            Engine::Wgpu(g) => g.qr(w, n),
            #[cfg(feature = "native")]
            Engine::Native(e) => e.qr(w, n),
        }
    }
    fn lu(&self, w: &Buf, n: usize, right: Right) -> Buf {
        match self {
            #[cfg(feature = "gpu")]
            Engine::Wgpu(g) => g.lu(w, n, right),
            #[cfg(feature = "native")]
            Engine::Native(e) => e.lu(w, n, right),
        }
    }
}

/// The GPU of one square matrix that is for these kernels, and its order.
fn takes(x: &Tensor, most: usize) -> Option<(Engine<'_>, usize)> {
    let (count, m, n) = x.matrices("blocked");
    let fits = count == 1 && m == n && (LEAST..=most).contains(&n) && x.dtype() == DType::F32;
    fits.then(|| Engine::of(x.device()))
        .flatten()
        .map(|e| (e, n))
}

/// The matrix in `rows` rows of `length`, with an identity below and to the right of it if it is
/// for a Cholesky, or its right sides from column `from` on.
fn lay_out(
    x: &Tensor,
    b: Option<&Tensor>,
    [rows, length, from, cols]: [usize; 4],
) -> Option<Tensor> {
    let n = x.shape()[x.rank() - 1];
    let inputs = [&x.detach(), &b.unwrap_or(x).detach()];
    let params = [n, rows, length, from, cols, b.is_some() as usize].map(|v| v as u32);
    if !x.device().id().starts_with("gpu") {
        let kernel = custom::Kernel {
            name: "factor_matrix".into(),
            c: Some(
                "KERNEL factor_matrix(GLOBAL float* o, GLOBAL const float* a, GLOBAL const float* b, Params p) {
    ITEM;
    idx n = PARAM(0), r = i / PARAM(2), k = i % PARAM(2);
    float v = 0.0f;
    if (k < n && r < n) v = a[r * n + k];
    else if (k >= PARAM(3) && k - PARAM(3) < PARAM(4))
        v = PARAM(5) ? b[r * PARAM(4) + k - PARAM(3)] : k - PARAM(3) == r ? 1.0f : 0.0f;
    o[i] = v;
}"
                .into(),
            ),
            ..Default::default()
        };
        return Tensor::launch(&kernel, &inputs, &params, &[rows, length], DType::F32);
    }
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
    let params = [&params[..], &[across as u32]].concat();
    let groups = [across as u32, groups.div_ceil(across) as u32, 1];
    Tensor::dispatch(
        &shader,
        &inputs,
        &params,
        groups,
        &[rows, length],
        DType::F32,
    )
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
    let l = if n == whole {
        l
    } else {
        l.narrow(0, 0, n).narrow(1, 0, n)
    };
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
    if chosen[0] == GAVE_UP {
        return None;
    }
    let rows = rows_of(&chosen);
    Some(Lu {
        n,
        packed,
        rows,
        pivots,
        right,
    })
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
                self.rows
                    .iter()
                    .enumerate()
                    .for_each(|(i, &r)| place[r] = i as u32);
                self.packed.narrow(1, first, self.n).index_select(1, &place)
            }
        }
    }
}

/// `q` and `r` of one matrix.
pub(super) fn qr(x: &Tensor) -> Option<(Tensor, Tensor)> {
    let (gpu, n) = takes(x, MOST_ROWS)?;
    let first = right_at(n);
    let w = lay_out(x, None, [n, row_length(n, Right::Identity), first, n])?;
    gpu.qr(&x.device().settled(w.buffer()), n);
    let r = w.narrow(1, 0, n);
    // Squares of very large or very small values leave the range of `f32`: the host scales them.
    let fine = |d: &f32| (1e-12..1e18).contains(&d.abs());
    if !r.diagonal().to_vec().iter().all(fine) {
        return None;
    }
    let q = w.narrow(1, first, n).reshape(x.shape());
    Some((q, r.triu(0).reshape(x.shape())))
}
