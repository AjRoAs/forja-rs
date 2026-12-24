//! What transformer decoders repeat in every layer, in one pass where the backend has it and
//! composed of basic operations where it does not. The fused forms have no gradients of their own,
//! so tensors that track them always take the composition.

use super::*;
use crate::backend::{Attention, Rotary, Sequence};

/// Whether every tensor is in `F32` and none needs a gradient.
pub(super) fn plain(tensors: &[&Tensor]) -> bool {
    tensors.iter().all(|t| t.dtype() == DType::F32) && !tracked(tensors)
}

fn tracked(tensors: &[&Tensor]) -> bool {
    !NO_GRAD.get() && tensors.iter().any(|t| t.0.requires_grad)
}

impl Tensor {
    /// An LSTM layer of `dirs` directions in one pass, when no gradient is wanted: the outputs
    /// `[dirs * batch, time, hidden]` and the last `h` and `c` from the gates
    /// `[dirs * batch, time, 4 * hidden]` (what the input and the biases add to them) and the
    /// recurrent weights `[dirs * 4 * hidden, hidden]`. The second direction runs the other way.
    pub(crate) fn lstm_sequence(
        gates: &Tensor,
        w: &Tensor,
        [h, c]: [&Tensor; 2],
        reverse: bool,
        dirs: usize,
    ) -> Option<[Tensor; 3]> {
        if !plain(&[gates, w, h, c]) {
            return None;
        }
        let (rows, time, hidden) = (gates.shape()[0], gates.shape()[1], w.shape()[1]);
        let s = Sequence { batch: rows / dirs, time, hidden, reverse, dirs };
        let buf = gates.device().0.lstm(&gates.0.buf, &w.0.buf, [&h.0.buf, &c.0.buf], s)?;
        let all = Tensor::leaf(gates.device(), buf, vec![rows * (time + 2), hidden], false);
        let part = |from: usize, len: usize| all.narrow(0, from, len);
        let y = part(0, rows * time).reshape(&[rows, time, hidden]);
        Some([y, part(rows * time, rows), part(rows * (time + 1), rows)])
    }

    /// `x / sqrt(mean(x^2) + eps) * scale` over the last axis, as long as `scale`: RMSNorm.
    pub fn rms_norm(&self, scale: &Tensor, eps: f32) -> Tensor {
        self.same_device(scale);
        let n = *self.shape().last().expect("rms_norm of a scalar");
        assert_eq!(scale.shape(), [n], "rms_norm scale for {:?}", self.shape());
        if plain(&[self, scale]) && !self.is_empty() {
            let backend = &self.device().0;
            if let Some(buf) =
                backend.rms_norm(&self.0.buf, Some(&scale.0.buf), self.len() / n, n, eps)
            {
                return Tensor::leaf(self.device(), buf, self.0.shape.clone(), false);
            }
        }
        &self.rms_normalize(&[-1], eps) * scale
    }

    /// `silu(self) * up`: the gated product of a SwiGLU feed-forward layer.
    pub fn swiglu(&self, up: &Tensor) -> Tensor {
        self.same_device(up);
        assert_eq!(self.shape(), up.shape(), "swiglu needs equal shapes");
        if plain(&[self, up])
            && !self.is_empty()
            && let Some(buf) = self.device().0.swiglu(&self.0.buf, &up.0.buf, self.len())
        {
            return Tensor::leaf(self.device(), buf, self.0.shape.clone(), false);
        }
        &self.silu() * up
    }

    /// The rotary embedding of `[..., time, d]` in one pass, with `cos` and `sin`
    /// `[time, dims / 2]`.
    pub(crate) fn rope(&self, cos: &Tensor, sin: &Tensor, interleaved: bool) -> Option<Tensor> {
        let r = self.rank();
        if r < 2 || self.is_empty() || !plain(&[self, cos, sin]) {
            return None;
        }
        let (time, d) = (self.shape()[r - 2], self.shape()[r - 1]);
        let &[rows, half] = cos.shape() else {
            return None;
        };
        if rows != time || sin.shape() != cos.shape() || 2 * half > d {
            return None;
        }
        let shape = Rotary {
            outer: self.len() / (time * d),
            time,
            d,
            dims: 2 * half,
            interleaved,
        };
        let buf = self
            .device()
            .0
            .rope(&self.0.buf, &cos.0.buf, &sin.0.buf, &shape)?;
        Some(Tensor::leaf(
            self.device(),
            buf,
            self.0.shape.clone(),
            false,
        ))
    }

    /// Attention without a mask in one pass: queries `[batch, heads, tq, d]` over the first `tk`
    /// rows of `k` and `v`, `[batch, kv_heads, room, d]`.
    pub(crate) fn attend(
        &self,
        k: &Tensor,
        v: &Tensor,
        tk: usize,
        causal: bool,
        scale: f32,
    ) -> Option<Tensor> {
        let (&[batch, heads, tq, d], &[b, kv_heads, room, dk]) = (self.shape(), k.shape()) else {
            return None;
        };
        let fits = b == batch && dk == d && tk <= room && kv_heads > 0 && heads % kv_heads == 0;
        let stored = k.dtype() == DType::F32 || k.dtype() == DType::F16 && d.is_multiple_of(2);
        if !fits
            || !stored
            || k.dtype() != v.dtype()
            || k.shape() != v.shape()
            || tracked(&[self, k, v])
        {
            return None;
        }
        if self.dtype() != DType::F32 || self.is_empty() || tk == 0 {
            return None;
        }
        let a = Attention {
            batch,
            heads,
            kv_heads,
            tq,
            tk,
            room,
            d,
            causal,
            scale,
            dtype: k.dtype(),
            half: autocast::active(self.device()),
        };
        let buf = self
            .device()
            .0
            .attention(&self.0.buf, &k.0.buf, &v.0.buf, &a)?;
        // The scores and the sums they weigh.
        let seen = 2 * batch * kv_heads * tk * d;
        let bytes = 8 * self.len() + k.dtype().bytes(seen);
        crate::profile::work(4 * batch * heads * tq * tk * d, bytes);
        Some(Tensor::leaf(
            self.device(),
            buf,
            self.0.shape.clone(),
            false,
        ))
    }

    /// The numbers of 32-bit words of a row along the last axis, if that is a whole number.
    fn row_words(&self) -> Option<usize> {
        let d = *self.shape().last()?;
        let whole = self
            .dtype()
            .bits()
            .is_some_and(|b| (d * b).is_multiple_of(32));
        whole.then(|| self.dtype().words(d))
    }

    /// Where these rows go, in words, when they are rows `at..` along the second last axis of a
    /// tensor of `shape`. `None` if rows are not made of whole words.
    fn rows_view(&self, shape: &[usize], at: usize) -> Option<View> {
        let r = shape.len();
        assert!(
            r >= 2 && self.rank() == r && at + self.shape()[r - 2] <= shape[r - 2],
            "rows past the end of {shape:?}"
        );
        let width = self.row_words()?;
        let mut shape = shape.to_vec();
        shape[r - 1] = width;
        let mut sizes = self.0.shape.clone();
        sizes[r - 1] = width;
        Some(View {
            offset: at * width,
            sizes,
            strides: strides(&shape),
        })
    }

    /// The same rows at the start of a tensor with `room` of them along the second last axis, the
    /// others 0. `None` if rows are not made of whole words.
    pub(crate) fn with_room(&self, room: usize) -> Option<Tensor> {
        let mut shape = self.0.shape.clone();
        let r = shape.len();
        shape[r - 2] = room;
        let view = self.rows_view(&shape, 0)?;
        let buf = self
            .device()
            .0
            .scatter(&self.0.buf, &view, self.dtype().words(numel(&shape)));
        Some(Tensor::typed_leaf(
            self.device(),
            buf,
            shape,
            self.dtype(),
            false,
        ))
    }

    /// Overwrites rows `at..` along the second last axis with those of `rows`, without a copy of the
    /// rest. False, and nothing done, if this tensor shares its data or the backend cannot.
    pub(crate) fn write_rows(&mut self, at: usize, rows: &Tensor) -> bool {
        assert_eq!(rows.dtype(), self.dtype());
        self.same_device(rows);
        let Some(view) = rows.rows_view(self.shape(), at) else {
            return false;
        };
        match Arc::get_mut(&mut self.0) {
            Some(node) => node.device.0.write(&mut node.buf, &rows.0.buf, &view),
            None => false,
        }
    }

    /// Rows `at..at + len` along the second last axis, as they are stored.
    pub(crate) fn rows(&self, at: usize, len: usize) -> Tensor {
        let r = self.rank();
        let Some(width) = self.row_words().filter(|_| len < self.shape()[r - 2]) else {
            return self.narrow(-2, at, len);
        };
        let mut words = self.0.shape.clone();
        words[r - 1] = width;
        let st = strides(&words);
        words[r - 2] = len;
        let buf = self.device().0.gather(
            &self.0.buf,
            &View {
                offset: at * width,
                sizes: words,
                strides: st,
            },
        );
        let mut shape = self.0.shape.clone();
        shape[r - 2] = len;
        Tensor::typed_leaf(self.device(), buf, shape, self.dtype(), false)
    }
}
