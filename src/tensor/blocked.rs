//! LU of many small matrices on GPUs without a vendor library, one matrix per workgroup. Shaders in
//! `backend/gpu/{lu_panel,lu_inverse}.wgsl` and `backend/native/blocked.c`.

use super::*;

/// The largest order.
const BLOCK: usize = 64;

/// Runs a kernel of this family into a flat tensor of `len` values. `lu_panel` and `lu_inverse`
/// do one panel per workgroup, as many as their last parameter says.
fn run(name: &'static str, inputs: &[&Tensor], params: &[u32], len: usize) -> Option<Tensor> {
    if inputs[0].device().id().starts_with("gpu") {
        let (source, types): (&'static str, &'static [&'static str]) = match name {
            "lu_panel" => (include_str!("../backend/gpu/lu_panel.wgsl"), &["f32"]),
            _ => (include_str!("../backend/gpu/lu_inverse.wgsl"), &["f32"]),
        };
        let groups = [params[params.len() - 1], 1, 1];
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
    if !(2..=65535).contains(&count)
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
