//! What is built on the factorizations: triangular systems, least squares, eigenvalues of symmetric
//! matrices, and functions of whole matrices.

use super::*;

impl Tensor {
    /// `x` with `self x = b` where `self` is triangular, and `b` `[.., n, k]`. Only the triangle is
    /// read, the upper one with `upper`, and with `unit` its diagonal counts as ones. Computed on the
    /// host. A 0 on the diagonal gives infinities, as in `torch.linalg.solve_triangular`.
    pub fn solve_triangular(&self, b: &Tensor, upper: bool, unit: bool) -> Tensor {
        self.same_device(b);
        let n = self.order("solve_triangular");
        assert!(b.rank() >= 2 && b.shape()[b.rank() - 2] == n, "solve_triangular of {:?} for {:?}", self.shape(), b.shape());
        let (lane, dtype) = (self.float_lane_with(b), self.promote(b));
        let batch = broadcast_shape(self.batch(), b.batch());
        let whole = |x: &Tensor| x.to_dtype(lane).expand(&[&batch, &x.shape()[x.rank() - 2..]].concat());
        let (a, b) = (whole(self), whole(b));
        let how = Triangle { upper, unit, ..Default::default() };
        let host = |x: &Tensor| x.detach().to_device(&Device::cpu());
        let x = host(&a).solve_triangle(&host(&b), how).to_device(self.device());
        let x = a.twice(&x, &[&a, &b], move |inputs, x, g| {
            let back = Triangle { transposed: true, ..how };
            let gb = if NO_GRAD.get() {
                host(&inputs[0]).solve_triangle(&host(g), back).to_device(g.device())
            } else {
                t(&inputs[0]).solve_triangular(g, !upper, unit)
            };
            let ga = inputs[0].0.requires_grad.then(|| {
                let all = gb.matmul(&t(x)).neg();
                // What is not read has no gradient.
                if upper { all.triu(unit as i64) } else { all.tril(-(unit as i64)) }
            });
            vec![ga, Some(gb)]
        });
        if dtype.is_float() { x.to_dtype(dtype) } else { x }
    }
    /// `x` with `a x = b`, where `self` is the triangle that [`Tensor::cholesky`] gives for `a`.
    pub fn cholesky_solve(&self, b: &Tensor, upper: bool) -> Tensor {
        let (first, last) = if upper { (t(self), self.clone()) } else { (self.clone(), t(self)) };
        last.solve_triangular(&first.solve_triangular(b, false, false), true, false)
    }

    /// `(sign, logarithm)` of the determinant, which may be too large or too small to be a number: -1, 0
    /// or 1, and the logarithm of its absolute value. Both `[..]`. A singular matrix gives 0 and minus
    /// infinity, and its gradient is not finite.
    pub fn slogdet(&self) -> (Tensor, Tensor) {
        let n = self.order("slogdet");
        let x = self.to_float();
        let (lu, rows) = packed_lu(&x);
        let pivots = lu.diagonal().to_vec_f64();
        let count = numel(x.batch());
        let (mut signs, mut logs) = (Vec::with_capacity(count), Vec::with_capacity(count));
        for i in 0..count {
            let pivots = &pivots[i * n..(i + 1) * n];
            let sign = |v: f64| if v == 0.0 { 0.0 } else { 1f64.copysign(v) };
            signs.push(pivots.iter().fold(parity(&rows[i * n..(i + 1) * n]), |s, &v| s * sign(v)));
            logs.push(pivots.iter().map(|v| libm::log(v.abs())).sum::<f64>());
        }
        let here = |v: Vec<f64>| Tensor::from_f64(v, x.batch(), &Device::cpu()).to_dtype(x.dtype());
        let ty = self.float_result();
        let logs = x.on_cpu(here(logs), move |x, y, g| {
            // a^-T
            let g = g.reshape(&[g.shape(), &[1, 1]].concat());
            if !NO_GRAD.get() {
                return Ok(&t(&x.to_device(&Device::cpu()).inverse()?) * &g);
            }
            let lu = lu.to_device(&Device::cpu());
            let eye = Tensor::eye(n, y.device()).to_dtype(y.dtype()).expand(lu.shape());
            Ok(&solve_factored(&lu, &rows, &eye, true) * &g)
        });
        (here(signs).to_device(self.device()).to_dtype(ty), logs.to_dtype(ty))
    }

    /// Square matrices multiplied `n` times by themselves. A negative `n` inverts them first.
    pub fn matrix_power(&self, n: i32) -> Result<Tensor> {
        let order = self.order("matrix_power");
        let mut square = if n < 0 { self.inverse()? } else { self.clone() };
        let mut left = n.unsigned_abs();
        let mut y: Option<Tensor> = None;
        while left > 0 {
            if left & 1 == 1 {
                y = Some(y.map_or_else(|| square.clone(), |y| y.matmul(&square)));
            }
            left >>= 1;
            if left > 0 {
                square = square.matmul(&square);
            }
        }
        Ok(y.unwrap_or_else(|| Tensor::eye(order, self.device()).to_dtype(self.float_result()).expand(self.shape())))
    }

    /// The exponential of square matrices, the sum of `self^k / k!`: `torch.linalg.matrix_exp`. Reads
    /// their size on the host.
    pub fn matrix_exp(&self) -> Tensor {
        let n = self.order("matrix_exp");
        self.as_float(|x| {
            if x.is_empty() {
                return x.clone();
            }
            // How large a matrix may be for that many terms: Bader, Blanes and Casas.
            let (degree, most) = if x.dtype() == DType::F64 { (19, 1.09) } else { (12, 1.46) };
            let norm = x.detach().abs().sum_axis(-2).max().item_f64();
            let halves = if norm.is_finite() && norm > most { libm::ceil(libm::log2(norm / most)) as i32 } else { 0 };
            let x = x.mul_f64(libm::scalbn(1.0, -halves));
            let mut powers = vec![Tensor::eye(n, x.device()).to_dtype(x.dtype()), x.clone()];
            powers.push(x.matmul(&x));
            powers.push(powers[2].matmul(&x));
            let fourth = powers[2].matmul(&powers[2]);
            // The polynomial in the fourth power, whose coefficients are polynomials up to the third.
            let factor = |k: usize| 1.0 / (1..=k).map(|k| k as f64).product::<f64>();
            let block = |j: usize| {
                let terms = (0..4).filter(|i| 4 * j + i <= degree).map(|i| powers[i].mul_f64(factor(4 * j + i)));
                terms.reduce(|a, b| &a + &b).expect("a term")
            };
            let last = degree / 4;
            let y = (0..last).rev().fold(block(last), |y, j| {
                let y = if y.rank() < x.rank() { y.expand(x.shape()) } else { y };
                &y.matmul(&fourth) + &block(j)
            });
            (0..halves).fold(y, |y, _| y.matmul(&y))
        })
    }

    // ---- through the singular values ----

    /// How many singular values are above `rtol` times the largest one, as `I32` `[..]`. Without
    /// `rtol`, above what rounding leaves: the larger size of the matrix times the precision.
    pub fn matrix_rank(&self, rtol: Option<f64>) -> Tensor {
        let (_, s, _) = self.detach().svd();
        let kept = s.gt(&self.least_singular(&s, rtol));
        kept.to_dtype(DType::I32).sum_axis(-1).squeeze(&[-1])
    }
    /// The size below which singular values count as 0, `[.., 1]`.
    fn least_singular(&self, s: &Tensor, rtol: Option<f64>) -> Tensor {
        let (_, m, n) = self.matrices("singular values");
        let precision = if self.float_lane() == DType::F64 { f64::EPSILON } else { f32::EPSILON.into() };
        s.narrow(-1, 0, 1).mul_f64(rtol.unwrap_or(m.max(n) as f64 * precision))
    }

    /// The Moore-Penrose inverse `[.., n, m]`. Singular values up to `rtol` times the largest one count
    /// as 0, by default as in [`Tensor::matrix_rank`].
    pub fn pinv(&self, rtol: Option<f64>) -> Tensor {
        let (_, m, n) = self.matrices("pinv");
        let x = self.to_float();
        if x.is_empty() {
            return t(self).to_dtype(self.float_result());
        }
        let (u, s, vt) = x.detach().svd();
        let zero = s.le(&x.least_singular(&s, rtol));
        let inverse = s.masked_fill(&zero, 1.0).recip().masked_fill(&zero, 0.0);
        let y = (&t(&vt) * &inverse.unsqueeze(-2)).matmul(&t(&u));
        let y = x.twice(&y, &[&x], move |x, y, g| {
            // From dp = -p da p + p p^T da^T (1 - a p) + (1 - p a) da^T p^T p.
            let (a, pt, gt) = (&x[0], t(y), t(g));
            let eye = |n: usize| Tensor::eye(n, y.device()).to_dtype(y.dtype());
            let first = pt.matmul(g).matmul(&pt);
            let second = (&eye(m) - &a.matmul(y)).matmul(&gt).matmul(&y.matmul(&pt));
            let third = pt.matmul(y).matmul(&gt).matmul(&(&eye(n) - &y.matmul(a)));
            vec![Some(&(&second + &third) - &first)]
        });
        y.to_dtype(self.float_result())
    }
    /// The `x` for which `self x` is nearest to `b` `[.., m, k]`, and the smallest one if there are
    /// several, as `torch.linalg.lstsq` with the driver `gelsd`. By [`Tensor::pinv`].
    pub fn lstsq(&self, b: &Tensor, rtol: Option<f64>) -> Tensor {
        self.pinv(rtol).matmul(b)
    }

    /// `(values, vectors)` with `self vectors = vectors diag(values)` for symmetric matrices, of which
    /// only the lower triangle is read: the eigenvalues in increasing order `[.., n]` and an orthogonal
    /// matrix with their vectors as columns. As `torch.linalg.eigh`, up to the sign of each vector.
    /// Computed in `F64` on the host.
    ///
    /// The gradient of the vectors is not finite where two values are equal, that of the values
    /// always is.
    pub fn eigh(&self) -> (Tensor, Tensor) {
        let n = self.order("eigh");
        let x = self.to_float();
        let mut out = x.detach().to_vec_f64();
        let values: Vec<Vec<f64>> = each(&mut out, n * n, |a| symmetric(a, n));
        // The values of each matrix after its vectors, as one result with one gradient.
        let each_len = n * (n + 1);
        let mut all = Vec::with_capacity(values.len() * each_len);
        for (vectors, values) in out.chunks(n.max(1) * n.max(1)).zip(&values) {
            all.extend(vectors);
            all.extend(values);
        }
        let all = Tensor::from_f64(all, &[x.batch(), &[each_len]].concat(), &Device::cpu()).to_dtype(x.dtype());
        let all = x.on_cpu(all, move |_, y, g| {
            let (v, w) = (y.matrix_at(0, n, n), y.matrix_at(n * n, 1, n));
            let (gv, gw) = (g.matrix_at(0, n, n), g.matrix_at(n * n, 1, n));
            let vt = t(&v);
            let turned = vt.matmul(&gv);
            // 0 / 0 is what somebody who only uses the values gets with equal ones.
            let gaps = &w - &t(&w);
            let skew = &(&turned - &t(&turned)) * 0.5;
            let middle = if NO_GRAD.get() { (&skew / &gaps).keep(&skew.ne(0.0)) } else { &skew / &apart(&gaps, "eigh")? };
            let eye = Tensor::eye(n, y.device()).to_dtype(y.dtype());
            let all = v.matmul(&(&middle + &(&eye * &gw))).matmul(&vt);
            // An element below the diagonal stands for the one above it too.
            Ok(&all.tril(0) + &t(&all).tril(-1))
        });
        let ty = self.float_result();
        (all.narrow(-1, n * n, n).to_dtype(ty), all.matrix_at(0, n, n).to_dtype(ty))
    }
}

/// The eigenvalues of a symmetric matrix, in increasing order, and its eigenvectors as columns in place
/// of it.
fn symmetric(a: &mut [f64], n: usize) -> Vec<f64> {
    for i in 0..n {
        for j in i + 1..n {
            a[i * n + j] = a[j * n + i];
        }
    }
    // No eigenvalue is larger than the largest sum of a row. With that added to all, none is negative, and
    // the singular values are the eigenvalues.
    let row = |i: usize| a[i * n..(i + 1) * n].iter().map(|v| v.abs()).sum::<f64>();
    let bound = (0..n).map(row).fold(0.0f64, |m, v| if v > m || v.is_nan() { v } else { m });
    let mut moved = a.to_vec();
    (0..n).for_each(|i| moved[i * (n + 1)] += bound);
    let [_, s, vt] = dense::svd(moved, n, n);
    for i in 0..n {
        for j in 0..n {
            a[j * n + i] = vt[(n - 1 - i) * n + j];
        }
    }
    s.iter().rev().map(|s| s - bound).collect()
}
