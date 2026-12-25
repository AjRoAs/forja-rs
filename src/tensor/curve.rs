//! Functions that a backend computes in one pass, with their gradients: [`Curve`] and [`Pair`].

use super::*;
use crate::backend::{Bent, Curve, Pair, Small};

/// `curve` with its constants and 0 for those it does not take.
fn bent(curve: Curve, k: &[f32]) -> Bent {
    let mut all = [0.0; 3];
    all[..k.len()].copy_from_slice(k);
    Bent { curve, k: all }
}

impl Tensor {
    /// `curve` with the constants `k` in one pass, or what `compose` makes of basic operations where
    /// the device has no kernel for it, in `F64` and for integers. The gradient is `slope` times
    /// that of the result, 0 without one.
    pub(super) fn curved(
        &self,
        curve: Curve,
        slope: Option<Curve>,
        k: &[f32],
        compose: impl FnOnce(&Tensor) -> Tensor,
    ) -> Tensor {
        if !self.dtype().is_float() {
            return compose(self);
        }
        if let Some(y) = self.in_halves(Small::Curve(bent(curve, k)), None) {
            return y;
        }
        self.as_float(|x| x.one_pass(curve, slope, k).unwrap_or_else(|| compose(x)))
    }

    pub(super) fn one_pass(&self, curve: Curve, slope: Option<Curve>, k: &[f32]) -> Option<Tensor> {
        if self.dtype() != DType::F32 || self.is_empty() {
            return None;
        }
        let c = bent(curve, k);
        let all = c.k;
        let buf = (self.device().0).curve(c, &self.0.buf, None, self.len())?;
        profile::work(0, 8 * self.len());
        Some(Tensor::op(
            buf,
            self.0.shape.clone(),
            &[self],
            move |x, _, g| {
                vec![Some(match slope {
                    Some(slope) => x[0]
                        .times_slope(slope, all, g)
                        .expect("a device with a curve has its slope"),
                    None => g * 0.0,
                })]
            },
        ))
    }

    /// `g` times `slope` of `self`, without gradients. `None` where `one_pass` is.
    pub(super) fn times_slope(&self, slope: Curve, k: [f32; 3], g: &Tensor) -> Option<Tensor> {
        if self.dtype() != DType::F32 || g.dtype() != DType::F32 || self.is_empty() {
            return None;
        }
        let c = Bent { curve: slope, k };
        let buf = self
            .device()
            .0
            .curve(c, &self.0.buf, Some(&g.0.buf), self.len())?;
        profile::work(0, 12 * self.len());
        Some(Tensor::leaf(
            self.device(),
            buf,
            self.0.shape.clone(),
            false,
        ))
    }

    /// `f` of two tensors that broadcast, in one pass and without gradients. `None` where the device
    /// has no kernel for it, and for types other than `F32`.
    pub(super) fn paired(&self, f: Pair, rhs: &Tensor) -> Option<Tensor> {
        self.same_device(rhs);
        let shape = broadcast_shape(self.shape(), rhs.shape());
        if self.dtype() != DType::F32 || rhs.dtype() != DType::F32 || numel(&shape) == 0 {
            return None;
        }
        let strides = [self, rhs].map(|t| broadcast_strides(t.shape(), &shape));
        self.paired_at(f, rhs, [0, 0], shape, strides)
    }

    fn paired_at(
        &self,
        f: Pair,
        rhs: &Tensor,
        at: [usize; 2],
        shape: Vec<usize>,
        [sa, sb]: [Vec<usize>; 2],
    ) -> Option<Tensor> {
        let buf = self
            .device()
            .0
            .pair(f, [&self.0.buf, &rhs.0.buf], at, &shape, &sa, &sb)?;
        profile::work(0, 12 * numel(&shape));
        Some(Tensor::leaf(self.device(), buf, shape, false))
    }

    /// `self + rhs * s`, as a residual connection has it. The CPU does it in one pass; GPUs join the
    /// two operations by themselves.
    pub fn add_scaled(&self, rhs: &Tensor, s: f32) -> Tensor {
        self.same_device(rhs);
        let plain =
            self.dtype() == DType::F32 && rhs.dtype() == DType::F32 && self.shape() == rhs.shape();
        let host = |t: &Tensor| self.device().0.host(&t.0.buf).is_some();
        if !plain || self.is_empty() || !host(self) || !host(rhs) {
            return self + &(rhs * s);
        }
        let n = self.len();
        let [a, b] = [self, rhs].map(|t| &crate::backend::cpu::data(&t.0.buf)[..n]);
        let buf = crate::backend::cpu::curve::add_scaled(a, b, s);
        profile::work(2 * n, 12 * n);
        Tensor::op(buf, self.0.shape.clone(), &[self, rhs], move |_, _, g| {
            vec![Some(g.clone()), Some(g * s)]
        })
    }

    /// Gated linear unit: the first half of `axis` times the sigmoid of the second.
    pub fn glu(&self, axis: isize) -> Tensor {
        let d = self.axis(axis);
        let half = self.shape()[d] / 2;
        let mut shape = self.0.shape.clone();
        shape[d] = half;
        let compose = |x: &Tensor| {
            &x.narrow(d as isize, 0, half) * &x.narrow(d as isize, half, half).sigmoid()
        };
        if !sequence::plain(&[self]) || self.dtype() != DType::F32 || numel(&shape) == 0 {
            return compose(self);
        }
        let st = strides(self.shape());
        let at = [0, half * st[d]];
        self.paired_at(Pair::Gate, self, at, shape, [st.clone(), st])
            .unwrap_or_else(|| compose(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::View;

    /// Reading a few elements of a small type takes their words, not a conversion of the whole there
    /// and back. With a gradient it converts, because that of a part has another shape.
    #[test]
    fn a_few_small_elements_need_only_their_words() {
        let few = View { offset: 5, sizes: vec![1], strides: vec![1] };
        for dtype in [DType::F16, DType::BF16, DType::Bool, DType::I8] {
            let x = Tensor::ones(&[1000], &Device::cpu()).to_dtype(dtype);
            let (part, first) = x.words_around(&few).unwrap_or_else(|| panic!("{dtype:?}"));
            assert!(part.len() <= 4 && first <= 5 && 5 < first + part.len(), "{dtype:?}");
        }
        let x = Tensor::ones(&[1000], &Device::cpu()).to_dtype(DType::F16).requires_grad();
        assert!(x.words_around(&few).is_none());
        assert!(crate::no_grad(|| x.words_around(&few).is_some()));
    }
}
