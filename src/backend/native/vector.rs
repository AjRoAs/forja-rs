//! Products of matrices and vectors, and of two vectors. They use each value once, so what counts is
//! reading memory at full speed, not reusing what is loaded as the kernels of matrices do.

use super::*;
use crate::backend::vectors::VectorProduct;

const SOURCE: &str = include_str!("vector.c");
/// PTX of [`SOURCE`] for `compute_50`, built by the test `build_vector_ptx`.
const PTX: &str = include_str!("../../../assets/cuda/vector.ptx");

impl Native {
    /// [`Backend::matmul`] where a side of the result is 1. `None` for small ones.
    pub(super) fn vector_product(&self, a: &Buf, b: &Buf, d: &MatMul) -> Option<Buf> {
        let v = VectorProduct::of(d, self.0.driver.group())?;
        let (matrix, vector) = if v.swapped { (b, a) } else { (a, b) };
        let name = if v.by_rows { "vector_rows" } else { "vector_columns" };
        let kernel = Kernel { name: name.into(), c: Some(SOURCE.into()), ptx: Some(PTX.into()), ..Default::default() };
        let kernel = self.kernel(&kernel)?;
        let VectorProduct { batch, count, k, step, parts, .. } = v;
        let out = self.alloc(batch * count * parts);
        let (p, groups) = if v.by_rows {
            (params([batch * count, count, k, step, parts]), batch * count * parts)
        } else {
            let across = count.div_ceil(4 * self.0.driver.group());
            (params([across, batch, count, k, step, parts]), across * batch * parts)
        };
        self.launch(kernel, &[out.mem, raw(matrix), raw(vector)], p, groups);
        let out: Buf = Arc::new(out);
        Some(v.total(out, |out, [outer, n, inner]| self.reduce(DType::F32, Reduce::Sum, out, outer, n, inner)))
    }
}

#[cfg(test)]
pub(super) fn source() -> String {
    custom_source(SOURCE)
}
#[cfg(test)]
pub(super) fn embedded_ptx() -> &'static str {
    PTX
}
