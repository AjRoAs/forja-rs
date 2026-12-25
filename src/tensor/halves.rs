//! Operations on `F16` and `BF16` tensors without converting them first.

use super::*;
use crate::backend::Small;

impl Tensor {
    /// `f` of this tensor, and of `rhs` if it takes two, in one pass with the bits of a conversion to
    /// `F32`, `f` and a conversion back. `None` for other types, for two shapes, where a gradient is
    /// wanted, and where the device has no kernel for it.
    pub(super) fn in_halves(&self, f: Small, rhs: Option<&Tensor>) -> Option<Tensor> {
        let ty = self.dtype();
        let same = rhs.is_none_or(|r| r.dtype() == ty && r.shape() == self.shape());
        if !matches!(ty, DType::F16 | DType::BF16) || !same || self.is_empty() {
            return None;
        }
        if sequence::tracked(&[self]) || rhs.is_some_and(|r| sequence::tracked(&[r])) {
            return None;
        }
        let rhs = rhs.map(|r| &r.0.buf);
        let buf = (self.device().0).halves(f, ty, &self.0.buf, rhs, self.len())?;
        profile::work(0, 2 * self.len() * (2 + rhs.is_some() as usize));
        Some(Tensor::typed_leaf(self.device(), buf, self.0.shape.clone(), ty, false))
    }
}
