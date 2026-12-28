//! Comparisons and choices in one pass: [`Backend::compare`](crate::backend::Backend::compare) and
//! [`Backend::choose`](crate::backend::Backend::choose).

use super::*;
use crate::backend::Relation;

impl Tensor {
    /// `None` where the device compares in several passes.
    pub(super) fn relate(&self, how: Relation, rhs: &Tensor) -> Option<Tensor> {
        self.same_device(rhs);
        let lane = self.device().lane(self.promote(rhs));
        let shape = broadcast_shape(self.shape(), rhs.shape());
        if !matches!(lane, DType::F32 | DType::I32) || numel(&shape) == 0 {
            return None;
        }
        let (a, b) = (self.detach().to_dtype(lane), rhs.detach().to_dtype(lane));
        let [sa, sb] = [&a, &b].map(|t| broadcast_strides(t.shape(), &shape));
        let buf = self
            .device()
            .0
            .compare(lane, how, [&a.0.buf, &b.0.buf], &shape, &sa, &sb)?;
        profile::work(0, 9 * numel(&shape));
        Some(Tensor::typed_leaf(
            self.device(),
            buf,
            shape,
            DType::Bool,
            false,
        ))
    }

    /// `a` where the `Bool` `cond` holds, else `b`, both of the same type of 32 bits. `None` where
    /// the device takes several passes.
    pub(super) fn choose(cond: &Tensor, a: &Tensor, b: &Tensor) -> Option<Tensor> {
        cond.same_device(a);
        a.same_device(b);
        let shape = broadcast_shape(&broadcast_shape(cond.shape(), a.shape()), b.shape());
        if !matches!(a.dtype(), DType::F32 | DType::I32) || numel(&shape) == 0 {
            return None;
        }
        let strides = [cond, a, b].map(|t| broadcast_strides(t.shape(), &shape));
        let strides = strides.each_ref().map(Vec::as_slice);
        let buf = a
            .device()
            .0
            .choose(&cond.0.buf, [&a.0.buf, &b.0.buf], &shape, strides)?;
        profile::work(0, 13 * numel(&shape));
        let cond = cond.detach();
        Some(Tensor::rule::<TWICE>(
            buf,
            shape,
            a.dtype(),
            &[a, b],
            move |x, _, g| {
                let zero = Tensor::zeros(&[], g.device());
                let ga = Tensor::where_(&cond, g, &zero).sum_to(x[0].shape());
                vec![
                    Some(ga),
                    Some(Tensor::where_(&cond, &zero, g).sum_to(x[1].shape())),
                ]
            },
        ))
    }
}
