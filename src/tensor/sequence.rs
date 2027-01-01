//! What transformer decoders repeat in every layer, in one pass where the backend has it and
//! composed of basic operations where it does not. The fused forms have no gradients of their own,
//! so tensors that track them always take the composition.

use super::*;
use crate::backend::sequences;
use crate::backend::{Attention, AttentionStep, Delta, NormKind, Places, Rotary, RowAttention, RowRope, Sequence};

/// Whether every tensor is in `F32` and none needs a gradient.
pub(super) fn plain(tensors: &[&Tensor]) -> bool {
    tensors.iter().all(|t| t.dtype() == DType::F32) && !tracked(tensors)
}

pub(super) fn tracked(tensors: &[&Tensor]) -> bool {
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
        if scale.dtype() == self.dtype()
            && let Some(y) = self.narrow_norm(NormKind::Rms, eps, Some(scale), None)
        {
            return y;
        }
        if scale.dtype() == self.dtype() && self.dtype().is_float() && self.dtype() != self.float_lane() {
            // Rounded once, not after each step.
            let [x, w] = [self, scale].map(|t| t.to_dtype(DType::F32));
            return x.rms_norm(&w, eps).to_dtype(self.dtype());
        }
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

    /// The gated delta rule, the linear attention of Gated DeltaNet and Qwen3.5: a memory `S` per
    /// head that forgets, corrects what it answers to each key and is read with each query,
    ///
    /// ```text
    /// S = decay[t] * S
    /// S = S + k[t]^T (v[t] - k[t] S) * gain[t]
    /// y[t] = q[t] S
    /// ```
    ///
    /// `q` and `k` are `[heads, time, dk]`, `v` `[heads, time, dv]` and `decay` and `gain`
    /// `[heads, time]`; several sequences are more heads. `state` `[heads, dk, dv]` is what a call
    /// before returned, or zeros. Returns `y` `[heads, time, dv]` and the last `S`: a sequence in
    /// parts gives the same as whole.
    pub fn gated_delta(
        [q, k, v]: [&Tensor; 3],
        [decay, gain]: [&Tensor; 2],
        state: Option<&Tensor>,
    ) -> [Tensor; 2] {
        let (&[heads, time, dk], &[_, _, dv]) = (q.shape(), v.shape()) else {
            panic!("gated_delta of {:?} and {:?}, expected [heads, time, values]", q.shape(), v.shape())
        };
        assert_eq!(k.shape(), q.shape(), "keys and queries of gated_delta");
        assert_eq!(v.shape()[..2], [heads, time], "values of gated_delta");
        assert!(
            decay.shape() == [heads, time] && gain.shape() == [heads, time],
            "gated_delta needs a decay and a gain for each of [{heads}, {time}]"
        );
        let shape = [heads, dk, dv];
        let zeros = state.is_none().then(|| Tensor::zeros(&shape, q.device()));
        let state = state.or(zeros.as_ref()).unwrap();
        assert_eq!(state.shape(), shape, "state of gated_delta");
        let all = [q, k, v, decay, gain, state];
        all.iter().for_each(|t| q.same_device(t));
        if plain(&all) && heads * time * dk * dv > 0 {
            let d = Delta { heads, time, dk, dv };
            let bufs = [&q.0.buf, &k.0.buf, &v.0.buf];
            if let Some(buf) = q.device().0.gated_delta(bufs, [&decay.0.buf, &gain.0.buf], &state.0.buf, d) {
                let steps = heads * time * dk * dv;
                crate::profile::work(7 * steps, 12 * steps);
                let all = Tensor::leaf(q.device(), buf, vec![heads * (time + dk), dv], false);
                let y = all.narrow(0, 0, heads * time).reshape(&[heads, time, dv]);
                return [y, all.narrow(0, heads * time, heads * dk).reshape(&shape)];
            }
        }
        let mut s = state.clone();
        let mut ys = Vec::with_capacity(time);
        for t in 0..time {
            let row = |x: &Tensor| x.narrow(1, t, 1);
            let gate = |x: &Tensor| row(x).reshape(&[heads, 1, 1]);
            s = &s * &gate(decay);
            let k = row(k);
            let change = &(&row(v) - &k.matmul(&s)) * &gate(gain);
            s = &s + &k.transpose(1, 2).matmul(&change);
            ys.push(row(q).matmul(&s));
        }
        let y = match ys.is_empty() {
            true => v.clone(),
            false => Tensor::cat(&ys.iter().collect::<Vec<_>>(), 1),
        };
        [y, s]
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
        let stored = k.attends();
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

    /// [`crate::nn::attention`] with a mask in one pass: `[batch, heads, tq, d]`, or `None` where it
    /// has to be composed.
    pub(crate) fn attend_masked(
        &self,
        k: &Tensor,
        v: &Tensor,
        mask: &Tensor,
        causal: bool,
        scale: f32,
    ) -> Option<Tensor> {
        let (&[batch, heads, tq, d], &[b, kv_heads, tk, dk]) = (self.shape(), k.shape()) else {
            return None;
        };
        let fits = b == batch && dk == d && kv_heads > 0 && heads.is_multiple_of(kv_heads);
        if !fits || k.shape() != v.shape() || !plain(&[self, k, v]) || tracked(&[mask]) || self.is_empty() || tk == 0 {
            return None;
        }
        // The strides of the mask, broadcast to the scores.
        let want = [batch, heads, tq, tk];
        let lead = 4usize.checked_sub(mask.rank())?;
        let own = strides(mask.shape());
        let mut steps = [0; 4];
        for (i, &n) in mask.shape().iter().enumerate() {
            if n != 1 {
                if n != want[lead + i] {
                    return None;
                }
                steps[lead + i] = own[i];
            }
        }
        let a = Attention {
            batch,
            heads,
            kv_heads,
            tq,
            tk,
            room: tk,
            d,
            causal,
            scale,
            dtype: DType::F32,
            half: None,
        };
        let kind = if mask.dtype() == DType::Bool { 1 } else { 2 };
        let p = sequences::masked(&a, kind, steps)?;
        let mask = mask.to_dtype(DType::F32);
        let inputs = [self, k, v, &mask];
        Tensor::launch(sequences::attend_masked(), &inputs, &p, self.shape(), DType::F32).or_else(|| {
            let p = sequences::tiles(&a, kind, steps)?;
            Tensor::launch(sequences::attend_tiles(), &inputs, &p, self.shape(), DType::F32)
        })
    }

    /// Attention in one pass of queries `[1, heads, n, d]` that see rows of their own of `k` and `v`,
    /// `[1, kv_heads, room, d]`: `at` `[n, 2]` has the first one and how many.
    pub(crate) fn attend_rows(&self, k: &Tensor, v: &Tensor, at: &Tensor, scale: f32) -> Option<Tensor> {
        let (&[1, heads, n, d], &[1, kv_heads, room, dk]) = (self.shape(), k.shape()) else {
            return None;
        };
        let stored = k.attends();
        let fits = dk == d && kv_heads > 0 && heads % kv_heads == 0 && at.shape() == [n, 2];
        let same = k.dtype() == v.dtype() && k.shape() == v.shape();
        if !fits || !stored || !same || self.dtype() != DType::F32 || self.is_empty() || tracked(&[self, k, v]) {
            return None;
        }
        let a = RowAttention { heads, kv_heads, n, room, d, scale, dtype: k.dtype() };
        let bufs = [self, k, v, at].map(|t| &t.0.buf);
        let buf = self.device().0.attention_rows(bufs[0], bufs[1], bufs[2], bufs[3], &a)?;
        Some(Tensor::leaf(self.device(), buf, self.0.shape.clone(), false))
    }

    /// [`crate::nn::Projected`] after `cache`, the keys and values `[1, kv_heads, room, d]`, which get
    /// the new ones in place: `[n, heads * d]`, or `None` with nothing done if it has to be composed.
    pub(crate) fn attend_step(
        p: &crate::nn::Projected,
        [k, v]: [&mut Tensor; 2],
        at: Places,
        scale: f32,
    ) -> Option<Tensor> {
        let (&[n, width], &[1, kv_heads, room, d]) = (p.q.shape(), k.shape()) else {
            return None;
        };
        let dtype = k.dtype();
        let stored = dtype == DType::F32 || dtype == DType::F16 && d.is_multiple_of(2);
        let fits = width == p.heads * d && kv_heads == p.kv_heads && p.k.shape() == [n, kv_heads * d];
        if !stored || !fits || v.dtype() != dtype || v.shape() != k.shape() || p.v.shape() != p.k.shape() || p.q.is_empty() {
            return None;
        }
        let mut all = vec![p.q, p.k, p.v];
        all.extend(p.biases.iter().flatten());
        all.extend(p.norms.iter().flat_map(|(w, _)| w));
        all.extend(p.rope.iter().flat_map(|(_, cos, sin)| [cos, sin]));
        if !plain(&all) || all.iter().any(|t| t.device() != k.device()) {
            return None;
        }
        let lengths = |ts: &[&Tensor], want: &[usize]| ts.iter().zip(want).all(|(t, &len)| t.len() == len);
        let whole = p.biases.is_none_or(|b| lengths(&b, &[width, kv_heads * d, kv_heads * d]))
            && p.norms.is_none_or(|(w, _)| lengths(&w, &[d, d]))
            && p.rope.is_none_or(|(_, cos, sin)| {
                let half = cos.len() / n;
                cos.shape() == [n, half] && sin.shape() == [n, half] && 2 * half <= d
            });
        if !whole {
            return None;
        }
        let step = AttentionStep {
            rows: RowAttention { heads: p.heads, kv_heads, n, room, d, scale, dtype },
            qkv: [p.q, p.k, p.v].map(|t| &t.0.buf),
            at,
            biases: p.biases.map(|b| b.map(|t| &t.0.buf)),
            norms: p.norms.map(|(w, eps)| (w.map(|t| &t.0.buf), eps)),
            rope: p.rope.map(|(rope, cos, sin)| RowRope {
                tables: [&cos.0.buf, &sin.0.buf],
                pairs: cos.len() / n,
                interleaved: rope.interleaved,
                first: p.rotate_first,
            }),
        };
        let (k, v) = (Arc::get_mut(&mut k.0)?, Arc::get_mut(&mut v.0)?);
        let buf = p.q.device().0.attention_step(&step, [&mut k.buf, &mut v.buf])?;
        Some(Tensor::leaf(p.q.device(), buf, vec![n, width], false))
    }

    /// Writes rows `[1, heads, n, d]` where the last ones that `at` names are, as
    /// [`Tensor::attend_rows`] reads it. False, and nothing done, as [`Tensor::write_rows`].
    pub(crate) fn write_last_rows(&mut self, rows: &Tensor, at: &Tensor) -> bool {
        let (&[1, heads, room, d], &[1, h, n, dr]) = (self.shape(), rows.shape()) else {
            return false;
        };
        assert!(h == heads && dr == d && rows.dtype() == self.dtype() && at.shape() == [n, 2]);
        let Some(width) = rows.row_words() else {
            return false;
        };
        match Arc::get_mut(&mut self.0) {
            Some(node) => {
                node.device.0.write_rows(&mut node.buf, &rows.0.buf, &at.0.buf, [heads, n, room, width])
            }
            None => false,
        }
    }

    /// Whether the kernels of attention of the device read keys and values stored like these.
    fn attends(&self) -> bool {
        match self.dtype() {
            DType::F32 => true,
            DType::F16 => self.shape().last().is_some_and(|d| d.is_multiple_of(2)),
            other => self.row_words().is_some() && self.device().0.attends_blocks(other),
        }
    }

    /// As a cache keeps it: [`Tensor::to_dtype`], but the device rounds to `Q8_0` itself if it can.
    pub(crate) fn stored_as(&self, dtype: DType) -> Tensor {
        let whole = self.shape().last().is_some_and(|d| d.is_multiple_of(64));
        if dtype == DType::Q8_0 && self.dtype().is_float() && whole && !self.is_empty() {
            let x = self.to_dtype(DType::F32);
            let kernel = crate::backend::flags::to_blocks();
            if let Some(buf) = self.device().0.custom(kernel, &[&x.0.buf], &[], dtype.words(self.len())) {
                return Tensor::typed_leaf(self.device(), buf, self.0.shape.clone(), dtype, false);
            }
        }
        self.to_dtype(dtype)
    }

    /// The numbers of 32-bit words of a row along the last axis, if that is a whole number.
    pub(crate) fn row_words(&self) -> Option<usize> {
        let d = *self.shape().last()?;
        let whole = match self.dtype().bits() {
            Some(b) => (d * b).is_multiple_of(32),
            None => d.is_multiple_of(self.dtype().block().0) && self.dtype().bytes(d).is_multiple_of(4),
        };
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

    /// Zeros of a type that has no bit set in them, in one launch and with nothing uploaded.
    pub(crate) fn zero_bits(shape: &[usize], dtype: DType, device: &Device) -> Tensor {
        let words = Tensor::zeros(&[dtype.words(numel(shape))], device);
        Tensor::typed_leaf(device, words.0.buf.clone(), shape.to_vec(), dtype, false)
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
        if self.dtype().is_quantized() && len == self.shape()[r - 2] {
            // `narrow` would open them.
            return self.detach();
        }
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

/// The gradient of a softmax `y` over rows of `n` values, or of its logarithm, from that of the result, in
/// one pass: composed, it went through memory three times. `None` where the caller has to compose it.
pub(super) fn softmax_slope(y: &Tensor, g: &Tensor, n: usize, log: bool) -> Option<Tensor> {
    if g.dtype() != DType::F32 || y.is_empty() || tracked(&[y, g]) || y.shape() != g.shape() {
        return None;
    }
    let rows = y.len() / n;
    let [Ok(r), Ok(w), Ok(_)] = [rows, n, y.len()].map(u32::try_from) else { return None };
    let fits = |k: usize| n * k <= 4 * sequences::ROWS;
    let together = if fits(16) { 16 } else if fits(4) { 4 } else { 1 };
    let inputs = [&y.detach(), &g.detach()];
    let p = [r, w, log as u32, together];
    Tensor::launch(sequences::softmax_grad(), &inputs, &p, y.shape(), DType::F32).or_else(|| {
        let shader = custom::Shader {
            name: "softmax_grad",
            output: "f32",
            inputs: &["f32", "f32"],
            source: &|| include_str!("../backend/gpu/softmax_grad.wgsl").into(),
        };
        let across = r.min(65535);
        let down = r.div_ceil(across);
        // A group for each short row would be mostly idle.
        if down > 65535 || n < 16 {
            return None;
        }
        Tensor::dispatch(&shader, &inputs, &[across, r, w, log as u32], [across, down, 1], y.shape(), DType::F32)
    })
}

/// The gradient of the rows of `n` values of `x` normalized, `(x - mean) / sqrt(var + eps)`, and then scaled,
/// from that of the result, in one pass. `None` where the caller has to compose it.
pub(super) fn norm_slope(x: &Tensor, g: &Tensor, scale: Option<&Tensor>, n: usize, eps: f32) -> Option<Tensor> {
    let scale = scale.unwrap_or(x);
    let floats = [x, g, scale].iter().all(|t| t.dtype() == DType::F32);
    if !NO_GRAD.get() || !floats || x.is_empty() || x.len() != g.len() {
        return None;
    }
    let rows = x.len() / n;
    let [Ok(r), Ok(w), Ok(_)] = [rows, n, x.len()].map(u32::try_from) else { return None };
    let fits = |k: usize| n * k <= 4 * sequences::ROWS;
    let together = if fits(16) { 16 } else if fits(4) { 4 } else { 1 };
    let scaled = !Arc::ptr_eq(&scale.0, &x.0) as u32;
    let inputs = [&x.detach(), &g.detach(), &scale.detach()];
    let p = [r, w, eps.to_bits(), scaled, together];
    Tensor::launch(sequences::norm_grad(), &inputs, &p, x.shape(), DType::F32).or_else(|| {
        let shader = custom::Shader {
            name: "norm_grad",
            output: "f32",
            inputs: &["f32", "f32", "f32"],
            source: &|| include_str!("../backend/gpu/norm_grad.wgsl").into(),
        };
        let across = r.min(65535);
        let down = r.div_ceil(across);
        // As in `softmax_slope`.
        if down > 65535 || n < 16 {
            return None;
        }
        let p = [across, r, w, eps.to_bits(), scaled];
        Tensor::dispatch(&shader, &inputs, &p, [across, down, 1], x.shape(), DType::F32)
    })
}
