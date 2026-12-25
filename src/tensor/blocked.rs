//! Cholesky of one large matrix on GPUs without a vendor library: one kernel factors each diagonal
//! block, and the device's matrix product does the rest. Kernels in `backend/gpu/chol_block.wgsl`
//! and `backend/native/chol_block.c`.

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
