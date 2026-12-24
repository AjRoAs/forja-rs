//! Systems, determinants, inverses and LU of many small matrices on GPUs: one matrix per group, in
//! the memory that the group shares. Kernels in `backend/gpu/gauss.wgsl` and
//! `backend/native/gauss.c`.
//!
//! Every function gives `None` where the kernel does not apply, and also if a matrix has a pivot
//! that is 0 or not finite: the host then names it, or spreads the NaN as it does.

use super::*;

/// The orders that the kernel takes.
const ORDERS: std::ops::RangeInclusive<usize> = 8..=64;
/// Values of a matrix and its right side that fit in the shared memory, and the part of it that
/// every WebGPU device has.
const ROOM: usize = 4352;
const LEAST_ROOM: usize = 4096;

/// `[matrices, words]` with the results of gauss.c, or as much of them as `words`.
fn gauss(x: &Tensor, b: Option<&Tensor>, mode: u32, words: usize) -> Option<Tensor> {
    let (count, m, n) = x.matrices("gauss");
    let rhs = b.map_or(0, |b| b.len() / (count * n).max(1));
    let room = n * (n + rhs);
    // The smallest output with a group of 256 for every matrix.
    let each = (words + 1).max(256);
    let fits = m == n && ORDERS.contains(&n) && (2..=65535).contains(&count);
    let typed = [Some(x), b]
        .into_iter()
        .flatten()
        .all(|t| t.dtype() == DType::F32);
    if !fits || !typed || room > ROOM || count * each > 1 << 28 {
        return None;
    }
    let params = [n, rhs, count, mode as usize, each].map(|v| v as u32);
    let (x, shape) = (x.detach(), [count, each]);
    let inputs = [&x, b.unwrap_or(&x)];
    let y = match x.device().id().split(':').next()? {
        "gpu" => {
            let (name, size) = if room > LEAST_ROOM {
                ("gauss_large", ROOM)
            } else {
                ("gauss", LEAST_ROOM)
            };
            let source =
                || include_str!("../backend/gpu/gauss.wgsl").replace("SIZE", &size.to_string());
            let shader = custom::Shader {
                name,
                output: "f32",
                inputs: &["f32", "f32"],
                source: &source,
            };
            let groups = [count as u32, 1, 1];
            Tensor::dispatch(&shader, &inputs, &params, groups, &shape, DType::F32)?
        }
        "cuda" | "hip" | "opencl" => {
            let kernel = custom::Kernel {
                name: "gauss".into(),
                c: Some(include_str!("../backend/native/gauss.c").into()),
                ..Default::default()
            };
            Tensor::launch(&kernel, &inputs, &params, &shape, DType::F32)?
        }
        _ => return None,
    };
    Some(y)
}
/// The first `words` of every row of a result, if all the pivots were good.
fn checked(y: Tensor, words: usize) -> Option<Tensor> {
    let good = y.narrow(1, words, 1).to_vec();
    good.iter()
        .all(|&g| g == 1.0)
        .then(|| y.narrow(1, 0, words))
}

/// The determinants, and whether every matrix has an inverse to speak of.
pub(super) fn det(x: &Tensor) -> Option<(Vec<f32>, bool)> {
    let y = gauss(x, None, 0, 4)?.narrow(1, 0, 5).to_vec();
    let n = x.shape()[x.rank() - 1];
    let (mut out, mut regular) = (Vec::with_capacity(y.len() / 5), true);
    for &[mantissa, exponent, least, most, good] in y.as_chunks::<5>().0 {
        if good != 1.0 {
            return None;
        }
        regular &= least > most * f32::EPSILON * n as f32;
        out.push(libm::scalbn(mantissa as f64, exponent as i32) as f32);
    }
    Some((out, regular))
}
/// `x` with `a x = b`.
pub(super) fn solve(a: &Tensor, b: &Tensor) -> Option<Tensor> {
    let words = b.len() / a.matrices("solve").0.max(1);
    let y = gauss(a, Some(&b.detach()), 1, words)?;
    Some(checked(y, words)?.reshape(b.shape()))
}
pub(super) fn inverse(x: &Tensor) -> Option<Tensor> {
    let (_, m, n) = x.matrices("inverse");
    Some(checked(gauss(x, None, 2, m * n)?, m * n)?.reshape(x.shape()))
}
/// `l` and `u` in one matrix, and the rows of `p a`.
pub(super) fn lu(x: &Tensor) -> Option<(Tensor, Vec<usize>)> {
    let (_, m, n) = x.matrices("lu");
    let y = gauss(x, None, 3, n * n + n)?;
    let last = y.narrow(1, m * n, n + 1).to_vec();
    let mut rows = Vec::with_capacity(last.len());
    for v in last.chunks_exact(n + 1) {
        if v[n] != 1.0 {
            return None;
        }
        rows.extend(v[..n].iter().map(|&v| v as usize));
    }
    Some((y.narrow(1, 0, m * n).reshape(x.shape()), rows))
}
