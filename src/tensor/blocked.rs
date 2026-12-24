//! Blocked Cholesky and LU on GPUs without a vendor solver: one kernel factors each block of
//! columns, and the device's matrix product updates the rest. Shaders in
//! `backend/gpu/{chol_block,lu_panel,lu_swap}.wgsl` and `backend/native/blocked.c`.

use super::*;

/// Columns per panel. The Cholesky block fits a 16 KiB workgroup array at this size.
const BLOCK: usize = 64;

/// Whether one matrix of order `n` on `x`'s device takes this path.
fn takes(x: &Tensor, n: usize) -> bool {
    let (count, _, _) = x.matrices("blocked");
    let id = x.device().id();
    let kind = id.split(':').next().unwrap_or("");
    count == 1
        && n >= 128
        && x.dtype() == DType::F32
        && matches!(kind, "gpu" | "cuda" | "hip" | "opencl")
}

/// Runs a kernel of this family into a flat tensor of `len` values. `lu_panel` and `lu_inverse`
/// do one panel per workgroup, as many as their last parameter says.
fn run(name: &'static str, inputs: &[&Tensor], params: &[u32], len: usize) -> Option<Tensor> {
    if inputs[0].device().id().starts_with("gpu") {
        let (source, types): (&'static str, &'static [&'static str]) = match name {
            "chol_block" => (include_str!("../backend/gpu/chol_block.wgsl"), &["f32"]),
            "lu_panel" => (include_str!("../backend/gpu/lu_panel.wgsl"), &["f32"]),
            "lu_inverse" => (include_str!("../backend/gpu/lu_inverse.wgsl"), &["f32"]),
            _ => (include_str!("../backend/gpu/lu_swap.wgsl"), &["f32", "f32"]),
        };
        let groups = if name == "lu_swap" {
            let g = len.div_ceil(256) as u32;
            [g.min(32768), g.div_ceil(32768), 1]
        } else if name == "chol_block" {
            [1, 1, 1]
        } else {
            [params[params.len() - 1], 1, 1]
        };
        let shader = custom::Shader {
            name,
            output: "f32",
            inputs: types,
            source: &|| source.into(),
        };
        return Tensor::dispatch(&shader, inputs, params, groups, &[len], DType::F32);
    }
    let kernel = custom::Kernel {
        name: name.into(),
        c: Some(include_str!("../backend/native/blocked.c").into()),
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

/// `l` and `u` of one square matrix in one, the pivots in LAPACK's form, and the inverses of the
/// diagonal blocks of `l` and `u` that [`solve`] uses.
pub(super) struct Lu {
    pub lu: Tensor,
    pub pivots: Vec<usize>,
    blocks: Vec<(usize, Tensor, Tensor)>,
}

/// The inverses of the triangles of `count` outputs of `lu_panel`, `[count, 2 b b]`. In WGSL by
/// another dispatch, which sees the panel's stores (see lu_panel.wgsl).
fn inverses(out: &Tensor, r: usize, b: usize, count: usize) -> Option<Tensor> {
    let each = r * b + b + 2 * b * b;
    if out.device().id().starts_with("gpu") {
        let params = [b, r, count].map(|v| v as u32);
        let both = run("lu_inverse", &[out], &params, count * 2 * b * b)?;
        return Some(both.reshape(&[count, 2 * b * b]));
    }
    Some(out.reshape(&[count, each]).narrow(1, r * b + b, 2 * b * b))
}

/// Many small matrices at once, one workgroup each: `lu` (with the shape of `x`), the rows of
/// `p a` for every matrix, and `x` with `a x = b` if `b` is given, through the inverses of the
/// triangles. `None` unless `x` is `[.., n, n]` with `n` from 16 to 64 on a GPU without cuBLAS.
pub(super) fn lu_batch(
    x: &Tensor,
    b: Option<&Tensor>,
) -> Option<(Tensor, Vec<usize>, Option<Tensor>)> {
    let (count, m, n) = x.matrices("lu");
    let id = x.device().id();
    if count < 2
        || count > 65535
        || m != n
        || !(16..=BLOCK).contains(&n)
        || x.dtype() != DType::F32
        || !(id.starts_with("gpu") || id.starts_with("hip") || id.starts_with("opencl"))
    {
        return None;
    }
    let each = n * n + n + 2 * n * n;
    let params = [n, n, count].map(|v| v as u32);
    let out = run("lu_panel", &[&x.detach()], &params, count * each)?.reshape(&[count, each]);
    let lu = out.narrow(1, 0, n * n).reshape(x.shape());
    let local = out.narrow(1, n * n, n).to_vec();
    let rows: Vec<usize> = local
        .chunks(n)
        .flat_map(|p| {
            let p: Vec<usize> = p.iter().map(|&v| v as usize).collect();
            dense::permutation(&p, n)
        })
        .collect();
    let solution = match b {
        None => None,
        Some(b) => {
            let both = inverses(&out.reshape(&[count * each]), n, n, count)?;
            let inv_l = both.narrow(1, 0, n * n).reshape(&[count, n, n]);
            let inv_u = both.narrow(1, n * n, n * n).reshape(&[count, n, n]);
            let order: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
            let p = Tensor::from_i32(order, &[count, n], x.device()).one_hot(n);
            let flat = b.reshape(&[count, n, b.len() / count / n]);
            let x = inv_u.matmul(&inv_l.matmul(&p.to_dtype(DType::F32).matmul(&flat)));
            Some(x.reshape(b.shape()))
        }
    };
    Some((lu, rows, solution))
}

pub(super) fn lu(x: &Tensor) -> Option<Lu> {
    let n = x.shape()[x.rank() - 1];
    if !takes(x, n) || x.shape()[x.rank() - 2] != n {
        return None;
    }
    // The rows from the current panel down, with every column.
    let mut rest = x.detach().reshape(&[n, n]);
    let (mut done, mut pivots, mut blocks) = (Vec::new(), Vec::new(), Vec::new());
    let mut k = 0;
    while k < n {
        let (b, r) = (BLOCK.min(n - k), n - k);
        let panel = rest.narrow(1, k, b);
        let out = run(
            "lu_panel",
            &[&panel],
            &[r as u32, b as u32, 1],
            r * b + b + 2 * b * b,
        )?;
        let params = [n, k, b, r].map(|v| v as u32);
        let swapped = run("lu_swap", &[&rest, &out], &params, r * n)?.reshape(&[r, n]);
        pivots.push(out.narrow(0, r * b, b));
        let both = inverses(&out, r, b, 1)?;
        let inverse = |at: usize| both.narrow(-1, at, b * b).reshape(&[b, b]);
        blocks.push((k, inverse(0), inverse(b * b)));
        if r == b {
            done.push(swapped);
            break;
        }
        let top = swapped.narrow(0, 0, b);
        let u12 = blocks[blocks.len() - 1]
            .1
            .matmul(&top.narrow(1, k + b, r - b));
        done.push(Tensor::cat(&[&top.narrow(1, 0, k + b), &u12], 1));
        let below = swapped.narrow(0, b, r - b);
        let a22 = &below.narrow(1, k + b, r - b) - &below.narrow(1, k, b).matmul(&u12);
        rest = Tensor::cat(&[&below.narrow(1, 0, k + b), &a22], 1);
        k += b;
    }
    let lu = Tensor::cat(&done.iter().collect::<Vec<_>>(), 0);
    let starts = blocks.iter().map(|b| b.0);
    let local = Tensor::cat(&pivots.iter().collect::<Vec<_>>(), 0).to_vec();
    let sizes = pivots.iter().map(|p| p.len());
    let pivots = starts
        .zip(sizes)
        .flat_map(|(k, len)| std::iter::repeat_n(k, len))
        .zip(local)
        .map(|(k, p)| k + p as usize)
        .collect();
    Some(Lu {
        lu: lu.reshape(x.shape()),
        pivots,
        blocks,
    })
}

/// `x` with `a x = b` from the factors of `a`, `b` `[n, c]`, by blocks of rows.
pub(super) fn solve(f: &Lu, rows: &[usize], b: &Tensor) -> Tensor {
    let n = rows.len();
    let lu = f.lu.reshape(&[n, n]);
    let order: Vec<u32> = rows.iter().map(|&r| r as u32).collect();
    let pb = b.index_select(0, &order);
    let mut y: Option<Tensor> = None;
    for (k, inv_l, _) in &f.blocks {
        let b = inv_l.shape()[0];
        let mut rhs = pb.narrow(0, *k, b);
        if let Some(y) = &y {
            rhs = &rhs - &lu.narrow(0, *k, b).narrow(1, 0, *k).matmul(y);
        }
        let part = inv_l.matmul(&rhs);
        y = Some(match y {
            Some(y) => Tensor::cat(&[&y, &part], 0),
            None => part,
        });
    }
    let y = y.expect("an empty matrix has no blocks");
    let mut x: Option<Tensor> = None;
    for (k, _, inv_u) in f.blocks.iter().rev() {
        let b = inv_u.shape()[0];
        let mut rhs = y.narrow(0, *k, b);
        if let Some(x) = &x {
            rhs = &rhs - &lu.narrow(0, *k, b).narrow(1, k + b, n - k - b).matmul(x);
        }
        let part = inv_u.matmul(&rhs);
        x = Some(match x {
            Some(x) => Tensor::cat(&[&part, &x], 0),
            None => part,
        });
    }
    x.expect("an empty matrix has no blocks")
}
