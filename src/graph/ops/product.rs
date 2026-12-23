//! Matrix products and what is built on them.

use super::*;

pub fn run(c: &Call) -> Out {
    match c.op.as_str() {
        "MatMul" => {
            let (a, b) = (c.t(0)?, c.t(1)?);
            let mut out = matmul(c, &a.to_dtype(DType::F32), &b.to_dtype(DType::F32));
            if math::is_int(a) && math::is_int(b) {
                out = out.to_dtype(DType::I32);
            }
            one(out)
        }
        "Gemm" => gemm(c),
        "Einsum" => {
            let all: Vec<&Tensor> = c.ins.iter().flatten().map(|v| &v.t).collect();
            let y = Tensor::einsum(&c.str("equation", ""), &all);
            one(y.to_dtype(working(c.t(0)?.dtype())))
        }
        "GroupedMatMul" => grouped(c),
        "Det" => {
            let t = c.t(0)?;
            let &[.., rows, n] = t.shape() else {
                return Err(c.fail("a matrix is expected"));
            };
            let v: Vec<f64> = t.to_vec().into_iter().map(f64::from).collect();
            let d = v.chunks_exact((rows * n).max(1));
            let d = d.map(|m| determinant(m.to_vec(), n) as f32).collect();
            one(Tensor::from_vec(d, &t.shape()[..t.rank() - 2], c.dev))
        }
        _ => Ok(None),
    }
}

/// The product as NumPy defines it: a vector is a row on the left and a column on the right.
pub fn matmul(n: &Node, a: &Tensor, b: &Tensor) -> Tensor {
    let (left, right) = (a.rank() == 1, b.rank() == 1);
    let mut a = if left {
        a.reshape(&[1, a.len()])
    } else {
        a.clone()
    };
    let mut b = if right {
        b.reshape(&[b.len(), 1])
    } else {
        b.clone()
    };
    // forja's optimizer folds transposes of the last two axes into these attributes.
    if n.int("transA", 0) == 1 {
        a = a.transpose(-1, -2);
    }
    if n.int("transB", 0) == 1 {
        b = b.transpose(-1, -2);
    }
    let out = a.matmul(&b);
    let mut shape = out.shape().to_vec();
    if right {
        shape.pop();
    }
    if left {
        shape.remove(shape.len() - if right { 1 } else { 2 });
    }
    out.reshape(&shape)
}

fn gemm(c: &Call) -> Out {
    // Opset 29 takes any rank >= 1 for A, as a batch of rows.
    let mut a = c.t(0)?.to_dtype(DType::F32);
    let b = c.t(1)?.to_dtype(DType::F32);
    if c.int("transA", 0) == 1 && a.rank() > 1 {
        a = a.transpose(-1, -2);
    }
    let Some((&k, lead)) = a.shape().split_last() else {
        return Err(c.fail("a matrix is expected"));
    };
    let by_rows = c.int("transB", 0) == 1;
    let cols = b.shape()[if by_rows { 0 } else { 1 }];
    let rows: usize = lead.iter().product();
    let shape = [lead, &[cols]].concat();
    let mut out = if rows == 0 || k == 0 {
        c.full(0.0, &shape)
    } else {
        let a = a.reshape(&[rows, k]);
        let y = if by_rows {
            a.matmul_t(&b)
        } else {
            a.matmul(&b)
        };
        y.reshape(&shape)
    };
    let (alpha, beta) = (c.float("alpha", 1.0), c.float("beta", 1.0));
    if alpha != 1.0 {
        out = &out * alpha;
    }
    if let Some(v) = c.opt(2) {
        out = if beta == 1.0 {
            &out + &v.t
        } else {
            &out + &(&v.t * beta)
        };
    }
    one(if math::is_int(c.t(0)?) {
        out.to_dtype(DType::I32)
    } else {
        out
    })
}

/// `output[m, i] = input[m] @ weights[group[m, i]]`: one product per group, over its rows.
fn grouped(c: &Call) -> Out {
    let (x, w, groups) = (c.t(0)?, c.t(1)?, c.arg(2)?);
    let &[_, picks] = groups.t.shape() else {
        return Err(c.fail("the groups of each row are expected as a matrix"));
    };
    let by_rows = c.int("transB", 0) != 0;
    let (g, cols) = (w.shape()[0], w.shape()[if by_rows { 1 } else { 2 }]);
    let shape = [x.shape()[0], picks, cols];
    let ids = index::from_start(&groups.ints(), g);
    if ids.is_empty() {
        return one(c.full(0.0, &shape));
    }
    let mut parts = Vec::new();
    // Where each selection ends up once the products are stacked by group.
    let mut place = vec![0u32; ids.len()];
    let mut next = 0;
    for k in 0..g {
        let mine = (0..ids.len()).filter(|&i| ids[i] as usize == k);
        let mut rows = Vec::new();
        for i in mine {
            place[i] = next;
            next += 1;
            rows.push((i / picks) as u32);
        }
        if rows.is_empty() {
            continue;
        }
        let weights = w.narrow(0, k, 1).reshape(&w.shape()[1..]);
        let x = x.select(&rows);
        let mut y = if by_rows {
            x.matmul_t(&weights)
        } else {
            x.matmul(&weights)
        };
        if let Some(b) = c.opt(3) {
            y = &y + &b.t.narrow(0, k, 1);
        }
        parts.push(y);
    }
    let all = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0);
    one(all.select(&place).reshape(&shape))
}

/// By elimination with row pivots.
fn determinant(mut m: Vec<f64>, n: usize) -> f64 {
    let mut det = 1.0;
    for k in 0..n {
        let largest = (k..n).max_by(|&i, &j| m[i * n + k].abs().total_cmp(&m[j * n + k].abs()));
        let p = largest.unwrap_or(k);
        let pivot = m[p * n + k];
        if pivot == 0.0 {
            return 0.0;
        }
        if p != k {
            (0..n).for_each(|j| m.swap(k * n + j, p * n + j));
            det = -det;
        }
        det *= pivot;
        for i in k + 1..n {
            let f = m[i * n + k] / pivot;
            for j in k..n {
                m[i * n + j] -= f * m[k * n + j];
            }
        }
    }
    det
}
