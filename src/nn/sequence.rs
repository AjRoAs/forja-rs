//! Pieces of autoregressive sequence models: rotary position tables and a key/value cache.
//! Attention itself, grouped-query included, is [`attention`](super::attention).

use std::prelude::v1::*;
use super::{AttentionOptions, CausalAlignment, attention_with, attention_with_sinks};
use crate::backend::Places;
use crate::{DType, Device, Tensor};

/// YaRN: the fast pairs of a [`Rope`] keep their angles, the slow ones are scaled by
/// [`Rope::scale`], and a ramp joins the two. `cos` and `sin` are multiplied by `magnitude`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    /// Positions the model was trained with before the extension.
    pub trained: usize,
    /// Turns over `trained` positions above which a pair keeps its angles.
    pub beta_fast: f32,
    /// Turns below which a pair is fully scaled.
    pub beta_slow: f32,
    /// How much of the ramp applies: with 0 every pair is scaled, as without YaRN.
    pub extrapolation: f32,
    /// Multiplies `cos` and `sin`.
    pub magnitude: f32,
    /// Whether the ramp starts and ends at whole pairs, as in the paper; gpt-oss does not.
    pub truncate: bool,
}

impl Yarn {
    /// The paper's settings for a context `factor` times the `trained` one.
    pub fn new(trained: usize, factor: f32) -> Yarn {
        Yarn {
            trained,
            beta_fast: 32.0,
            beta_slow: 1.0,
            extrapolation: 1.0,
            magnitude: Yarn::magnitude(factor, 1.0),
            truncate: true,
        }
    }

    /// `1 + 0.1 * weight * ln(factor)`, or 1 for a factor up to 1.
    pub fn magnitude(factor: f32, weight: f32) -> f32 {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * weight * factor.ln() + 1.0
        }
    }

    /// The part of its own angle that each pair keeps: 1 for the fast ones, 0 for the slow ones.
    fn ramp(&self, dims: usize, base: f32) -> Vec<f32> {
        let pair = |turns: f32| {
            let length = self.trained as f32 / (turns * 2.0 * std::f32::consts::PI);
            dims as f32 * length.ln() / (2.0 * base.ln())
        };
        let (mut low, mut high) = (pair(self.beta_fast), pair(self.beta_slow));
        if self.truncate {
            (low, high) = (low.floor(), high.ceil());
        }
        let (low, high) = (low.max(0.0), high.min(dims as f32 - 1.0));
        let keep = |i: usize| 1.0 - ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
        (0..dims / 2)
            .map(|i| keep(i) * self.extrapolation)
            .collect()
    }
}

/// Rotary position embedding over the first `dims` values of each head.
///
/// The angles are those of ggml: `pos * base^(-2i / dims)`, with the power built by repeated
/// multiplication in `f32` as llama.cpp does; results agree with ggml's to 1e-7.
#[derive(Clone, Debug)]
pub struct Rope {
    /// Values rotated at the start of each head; the rest pass unchanged.
    pub dims: usize,
    /// The base of the powers: 10000 in the paper, 500000 in LLaMA 3.
    pub base: f32,
    /// Linear position scaling: positions are multiplied by it (ggml's `freq_scale`).
    pub scale: f32,
    /// One divisor per pair of values, applied to its angle (ggml's `freq_factors`, the
    /// `rope_freqs.weight` tensor of LLaMA 3.1 and later in GGUF files).
    pub factors: Option<Vec<f32>>,
    /// With it, `scale` applies to the slow pairs only.
    pub yarn: Option<Yarn>,
    /// Rotates neighbouring pairs (GPT-J, ggml's normal mode) instead of the first half with the
    /// second (GPT-NeoX, ggml's `NEOX` mode, used by Qwen, and by LLaMA in Hugging Face layout).
    pub interleaved: bool,
}

impl Rope {
    /// Without scaling, turning the first half of `dims` with the second. Panics if `dims` is odd.
    pub fn new(dims: usize, base: f32) -> Rope {
        assert!(
            dims.is_multiple_of(2),
            "rotary dims must be even, got {dims}"
        );
        Rope {
            dims,
            base,
            scale: 1.0,
            factors: None,
            yarn: None,
            interleaved: false,
        }
    }

    /// Extends the context to `factor` times `trained` positions with YaRN.
    pub fn with_yarn(mut self, trained: usize, factor: f32) -> Rope {
        self.scale = 1.0 / factor;
        self.yarn = Some(Yarn::new(trained, factor));
        self
    }

    /// NTK-aware scaling: a larger base, which stretches the slow pairs by up to `alpha` and leaves
    /// the fast ones almost as they were.
    pub fn with_ntk(mut self, alpha: f32) -> Rope {
        if self.dims > 2 {
            let d = self.dims as f64;
            self.base = (f64::from(self.base) * f64::from(alpha).powf(d / (d - 2.0))) as f32;
        }
        self
    }

    /// Dynamic NTK scaling for a sequence of `length` positions: [`Rope::with_ntk`] with
    /// `factor * length / trained - (factor - 1)`, and no change up to `trained` positions.
    ///
    /// Keys in a cache keep the angles they were made with, so choose `length` once, for the whole
    /// sequence.
    pub fn with_dynamic_ntk(self, factor: f32, trained: usize, length: usize) -> Rope {
        if length <= trained {
            return self;
        }
        self.with_ntk(factor * length as f32 / trained as f32 - (factor - 1.0))
    }

    /// `cos` and `sin` of the angles at `positions`, both `[positions, dims / 2]`.
    pub fn tables(&self, positions: &[usize], device: &Device) -> (Tensor, Tensor) {
        let half = self.dims / 2;
        if let Some(f) = &self.factors {
            assert_eq!(f.len(), half, "{} rope factors for {} pairs", f.len(), half);
        }
        let step = self.base.powf(-2.0 / self.dims as f32);
        let keep = self.yarn.map(|y| y.ramp(self.dims, self.base));
        let magnitude = self.yarn.map_or(1.0, |y| y.magnitude);
        let mut cos = Vec::with_capacity(positions.len() * half);
        let mut sin = Vec::with_capacity(positions.len() * half);
        for &p in positions {
            let mut theta = p as f32;
            for i in 0..half {
                let divided = self.factors.as_ref().map_or(theta, |f| theta / f[i]);
                let mut t = self.scale * divided;
                if let Some(keep) = &keep {
                    // Rounded once, as compilers build ggml: at far positions it shows.
                    t = t.mul_add(1.0 - keep[i], divided * keep[i]);
                }
                cos.push(t.cos() * magnitude);
                sin.push(t.sin() * magnitude);
                theta *= step;
            }
        }
        let shape = [positions.len(), half];
        (
            Tensor::from_vec(cos, &shape, device),
            Tensor::from_vec(sin, &shape, device),
        )
    }

    /// Rotates `x` `[..., time, head]` for positions `start..start + time`.
    pub fn apply(&self, x: &Tensor, start: usize) -> Tensor {
        let t = x.shape()[x.rank().max(2) - 2];
        self.apply_at(x, &(start..start + t).collect::<Vec<_>>())
    }

    /// Rotates `x` `[..., time, head]` for any `positions`, one per entry of `time`.
    pub fn apply_at(&self, x: &Tensor, positions: &[usize]) -> Tensor {
        let r = x.rank();
        assert!(r >= 2, "rope needs [..., time, head], got {:?}", x.shape());
        let (t, d) = (x.shape()[r - 2], x.shape()[r - 1]);
        assert_eq!(
            positions.len(),
            t,
            "{} positions for {t} entries",
            positions.len()
        );
        assert!(self.dims <= d, "rope of {} dims on heads of {d}", self.dims);
        let (cos, sin) = self.tables(positions, x.device());
        self.rotate(x, &cos, &sin)
    }

    /// Rotates `x` `[..., time, head]` with [`Rope::tables`] made before, so that the layers of a
    /// model can share them.
    pub fn rotate(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        let d = *x.shape().last().expect("rope of a scalar");
        if let Some(y) = x.rope(cos, sin, self.interleaved) {
            return y;
        }
        if self.dims == d {
            return super::rotary(x, cos, sin, self.interleaved);
        }
        let rotated = super::rotary(&x.narrow(-1, 0, self.dims), cos, sin, self.interleaved);
        Tensor::cat(&[&rotated, &x.narrow(-1, self.dims, d - self.dims)], -1)
    }
}

/// Queries, keys and values of new positions as their products leave them, and what they still need
/// before attention. Giving it all at once to [`KvCache::attention_of`] or [`KvPool::attention_of`](super::KvPool::attention_of)
/// lets a GPU do in one pass what would take a dozen, with the same values.
#[derive(Clone, Copy)]
pub struct Projected<'a> {
    /// `[positions, heads * head]`.
    pub q: &'a Tensor,
    /// `[positions, kv_heads * head]`.
    pub k: &'a Tensor,
    /// `[positions, kv_heads * head]`.
    pub v: &'a Tensor,
    /// Heads of the queries.
    pub heads: usize,
    /// Heads of the keys and values. Divides `heads`.
    pub kv_heads: usize,
    /// Added to `q`, `k` and `v`.
    pub biases: Option<[&'a Tensor; 3]>,
    /// The RMSNorm of each head of the queries and of the keys: weights `[head]` and epsilon.
    pub norms: Option<([&'a Tensor; 2], f32)>,
    /// The rotation of queries and keys, with its [`Rope::tables`].
    pub rope: Option<(&'a Rope, &'a Tensor, &'a Tensor)>,
    /// Rotates before normalizing.
    pub rotate_first: bool,
}

impl Projected<'_> {
    /// Queries, keys and values ready for attention, `[1, heads, positions, head]`.
    pub fn split(&self) -> [Tensor; 3] {
        let n = self.q.shape()[0];
        let biased = |i: usize, x: &Tensor| self.biases.map_or_else(|| x.clone(), |b| x + b[i]);
        let split = |x: Tensor, heads: usize| {
            let head = x.shape()[1] / heads;
            x.reshape(&[1, n, heads, head]).permute(&[0, 2, 1, 3])
        };
        let ready = |x: Tensor, i: usize| {
            let norm = |x: Tensor| self.norms.map_or_else(|| x.clone(), |(w, eps)| x.rms_norm(w[i], eps));
            let rotate = |x: Tensor| self.rope.map_or_else(|| x.clone(), |(r, cos, sin)| r.rotate(&x, cos, sin));
            if self.rotate_first { norm(rotate(x)) } else { rotate(norm(x)) }
        };
        let q = split(biased(0, self.q), self.heads);
        let k = split(biased(1, self.k), self.kv_heads);
        [ready(q, 0), ready(k, 1), split(biased(2, self.v), self.kv_heads)]
    }

    /// The result `[1, heads, positions, head]` of attention, as `[positions, heads * head]`.
    pub(super) fn join(&self, y: &Tensor) -> Tensor {
        y.permute(&[0, 2, 1, 3]).reshape(self.q.shape())
    }

    pub(super) fn scale(&self, o: &AttentionOptions) -> f32 {
        o.scale.unwrap_or(1.0 / ((self.q.shape()[1] / self.heads) as f32).sqrt())
    }
}

/// Keys and values of the positions already seen, for one attention layer.
///
/// Tensors are `[..., time, head]`, the layout [`attention`](super::attention) takes; new entries
/// are written after the last ones along `time`, into room kept for them, so that a step does not
/// copy the ones before. The cache holds values without autograd history. A clone shares the data
/// until one of the two grows.
///
/// If the memory ends while it takes new positions, inside [`attempt`](crate::attempt), the ones it had stay:
/// [`KvCache::truncate`] to their number takes out what some layers may have added.
#[derive(Clone, Debug, Default)]
pub struct KvCache {
    /// `[..., room, head]`, of which `len` rows count.
    k: Option<Tensor>,
    v: Option<Tensor>,
    len: usize,
    room: usize,
    /// Set once the backend has refused to write to a buffer of ours: then every step makes a new
    /// one.
    fixed: bool,
    /// The type entries are stored in; `None` keeps the type they come in. `F16` halves the
    /// memory, as llama.cpp's default cache does. `Q8_0` takes 3.8 times less than `F32`, for heads of a multiple of 64
    /// values.
    pub dtype: Option<DType>,
}

/// Of a position in `[..., room, head]`.
pub(super) fn row_bytes(t: &Tensor) -> usize {
    t.dtype().bytes(t.len() / t.shape()[t.rank() - 2])
}

impl KvCache {
    /// A cache without positions. It takes its shape and device from the first keys.
    pub fn new() -> KvCache {
        KvCache::default()
    }
    /// A cache that stores its entries as `dtype`.
    pub fn with_dtype(dtype: DType) -> KvCache {
        KvCache {
            dtype: Some(dtype),
            ..KvCache::default()
        }
    }
    /// With these keys and values, `[..., time, head]`, in the type they have: what [`KvCache::get`] gave, to go on
    /// from a file.
    pub fn of(k: Tensor, v: Tensor) -> KvCache {
        assert!(k.rank() >= 2 && k.shape()[..k.rank() - 1] == v.shape()[..v.rank() - 1] && k.dtype() == v.dtype());
        let len = k.shape()[k.rank() - 2];
        KvCache { dtype: Some(k.dtype()), k: Some(k), v: Some(v), len, ..KvCache::default() }
    }
    /// Keys and values with the room there is, `[..., room, head]`, without a copy.
    pub(super) fn whole(&self) -> Option<[Tensor; 2]> {
        Some([self.k.clone()?, self.v.clone()?])
    }
    /// Makes room for `len` positions in the next allocation. Without it the room doubles as the
    /// cache fills up.
    pub fn reserve(&mut self, len: usize) {
        self.room = len;
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether it has no positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Stores `new` after the `len` rows that count of `slot`, which keeps them if the memory ends halfway.
    /// Room is made for `least` rows, if that is enough.
    fn put(&mut self, slot: usize, new: &Tensor, least: usize) {
        let new = match self.dtype {
            Some(d) => new.detach().stored_as(d),
            None => new.detach(),
        };
        assert!(
            !new.dtype().is_quantized() || new.row_words().is_some(),
            "a cache in {:?} needs heads whose blocks are whole words, not of {} values",
            new.dtype(),
            new.shape()[new.rank() - 1]
        );
        let (r, len) = (new.rank(), self.len);
        let need = len + new.shape()[r - 2];
        let old = if slot == 0 { &mut self.k } else { &mut self.v };
        if let Some(t) = old {
            let (a, b) = (t.shape(), new.shape());
            assert!(
                a.len() == r && a[..r - 2] == b[..r - 2] && a[r - 1] == b[r - 1],
                "cache of {a:?} cannot take {b:?}"
            );
            if need <= a[r - 2] && !self.fixed && t.write_rows(len, &new) {
                return;
            }
        }
        // Full, or shared with a clone.
        let least = least.max(self.room).max(old.as_ref().map_or(0, |t| t.shape()[r - 2]));
        // Without its room while there is another.
        *old = old.take_if(|_| len > 0).map(|t| t.rows(0, len));
        if !self.fixed {
            let room = if need <= least { least } else { (2 * need).max(64) };
            if let Some(mut t) = old.as_ref().unwrap_or(&new).with_room(room)
                && (old.is_none() || t.write_rows(len, &new))
            {
                *old = Some(t);
                return;
            }
            self.fixed = true;
        }
        *old = Some(old.as_ref().map_or(new.clone(), |old| Tensor::cat(&[old, &new], -2)));
    }

    fn push(&mut self, k: &Tensor, v: &Tensor) {
        let time = |t: &Tensor| t.shape()[t.rank() - 2];
        assert_eq!(time(k), time(v), "keys and values of different lengths");
        // Both with the same room, also after a time when the memory ended between them.
        self.put(0, k, self.v.as_ref().map_or(0, time));
        self.put(1, v, self.k.as_ref().map_or(0, time));
        self.len += time(k);
    }

    /// Appends `k` and `v` and returns a copy of all the keys and values held, these included.
    /// [`KvCache::attention`] reads them where they are.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> (Tensor, Tensor) {
        self.push(k, v);
        self.get().expect("just filled")
    }

    /// Appends `k` and `v` and returns the attention of `q` over all that is held:
    /// [`attention`](super::attention) without a mask, and without copying the cache where the
    /// backend has it in one pass.
    pub fn attention(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal: bool,
        scale: Option<f32>,
    ) -> Tensor {
        self.push(k, v);
        self.attention_over(q, &AttentionOptions { causal, scale, ..AttentionOptions::default() })
    }

    /// [`KvCache::attention`] with a window or a cap on the scores. Only the rows that the window
    /// reaches are read; the cache keeps the others, so [`KvCache::truncate`] works at any length.
    pub fn attention_with(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        o: &AttentionOptions,
    ) -> Tensor {
        assert_eq!(
            o.alignment,
            CausalAlignment::BottomRight,
            "the queries of a cache are its newest positions"
        );
        self.push(k, v);
        self.attention_over(q, o)
    }

    /// [`KvCache::attention_with`] without anything new: `q` are the queries of the newest positions that it has. For the
    /// layers that read the keys and values of another one, as in Gemma 4.
    ///
    /// Panics if it has none.
    pub fn attention_over(&self, q: &Tensor, o: &AttentionOptions) -> Tensor {
        assert_eq!(o.alignment, CausalAlignment::BottomRight, "the queries of a cache are its newest positions");
        let (Some(k), Some(v)) = (&self.k, &self.v) else { panic!("attention over a cache without positions") };
        if o.softcap.is_none() && o.window.is_none() {
            let factor = o.scale.unwrap_or(1.0 / (*q.shape().last().unwrap() as f32).sqrt());
            if let Some(y) = q.attend(k, v, self.len, o.causal, factor) {
                return y;
            }
        }
        let (k, v, o) = self.seen(q, o);
        attention_with(q, &k, &v, None, &o)
    }

    /// [`KvCache::attention_with`] with the sinks of [`attention_with_sinks`](super::attention_with_sinks).
    pub fn attention_with_sinks(&mut self, q: &Tensor, k: &Tensor, v: &Tensor, sinks: &Tensor, o: &AttentionOptions) -> Tensor {
        assert_eq!(o.alignment, CausalAlignment::BottomRight, "the queries of a cache are its newest positions");
        self.push(k, v);
        let (k, v, o) = self.seen(q, o);
        attention_with_sinks(q, &k, &v, sinks, &o)
    }

    /// The keys and values that the window of the newest positions `q` reaches, and the options for them.
    fn seen(&self, q: &Tensor, o: &AttentionOptions) -> (Tensor, Tensor, AttentionOptions) {
        let tq = q.shape()[q.rank() - 2];
        let reach = o.window.map_or(self.len, |w| self.len.min(w + tq - 1));
        let mut o = *o;
        // Every query sees every row left, up to its own: the window hides nothing.
        if o.window.is_some_and(|w| reach <= w) {
            o.window = None;
            o.causal = true;
        }
        let rows = |t: &Option<Tensor>| t.as_ref().unwrap().rows(self.len - reach, reach);
        (rows(&self.k), rows(&self.v), o)
    }

    /// [`KvCache::attention_with`] from what the products give, as `[positions, heads * head]`.
    pub fn attention_of(&mut self, p: &Projected, o: &AttentionOptions) -> Tensor {
        if o.softcap.is_none()
            && !self.fixed
            && p.q.shape()[0] == 1
            && self.dtype.is_none_or(|d| self.k.as_ref().is_some_and(|k| k.dtype() == d))
            && let (Some(k), Some(v)) = (&mut self.k, &mut self.v)
            && self.len < k.shape()[k.rank() - 2]
        {
            let len = self.len + 1;
            let seen = o.window.map_or(len, |w| w.min(len));
            if let Some(y) = Tensor::attend_step(p, [k, v], Places::One([len - seen, seen]), p.scale(o)) {
                self.len = len;
                return y;
            }
        }
        if let Some(y) = self.attention_of_prompt(p, o) {
            return y;
        }
        let [q, k, v] = p.split();
        p.join(&self.attention_with(&q, &k, &v, o))
    }

    /// Of several positions in as few launches as the backend can. `None`, with nothing appended, if it
    /// has no kernel for them.
    fn attention_of_prompt(&mut self, p: &Projected, o: &AttentionOptions) -> Option<Tensor> {
        let (n, dtype) = (p.q.shape()[0], self.dtype?);
        let need = self.len + n;
        let d = p.k.shape()[1] / p.kv_heads;
        let plain = o.causal && o.softcap.is_none() && o.window.is_none_or(|w| need <= w);
        if !plain || self.fixed || !p.q.device().0.attends_prompts(n, d, dtype) {
            return None;
        }
        let room = |t: &Option<Tensor>| t.as_ref().map_or(0, |t| t.shape()[2]);
        let least = room(&self.k).max(room(&self.v)).max(self.room);
        for slot in [&mut self.k, &mut self.v] {
            if room(slot) < need {
                let room = if need <= least { least } else { (2 * need).max(64) };
                // If the memory ends, the rows without room stay.
                *slot = slot.take_if(|_| self.len > 0).map(|t| t.rows(0, self.len));
                *slot = Some(match slot {
                    Some(t) => t.with_room(room)?,
                    None => Tensor::zero_bits(&[1, p.kv_heads, room, d], dtype, p.q.device()),
                });
            }
        }
        let (Some(k), Some(v)) = (&mut self.k, &mut self.v) else { return None };
        let y = Tensor::attend_step(p, [k, v], Places::After(self.len), p.scale(o))?;
        self.len = need;
        Some(y)
    }

    /// A copy of the keys and values held, if any.
    pub fn get(&self) -> Option<(Tensor, Tensor)> {
        let rows = |t: &Option<Tensor>| Some(t.as_ref()?.rows(0, self.len));
        Some((rows(&self.k)?, rows(&self.v)?))
    }

    /// A copy of `len` positions from `start` on, as they are stored.
    pub fn narrow(&self, start: usize, len: usize) -> KvCache {
        assert!(start + len <= self.len, "positions {start}+{len} of {}", self.len);
        let rows = |t: &Option<Tensor>| t.as_ref().map(|t| t.rows(start, len));
        KvCache { k: rows(&self.k), v: rows(&self.v), len, ..self.clone() }
    }

    /// The positions of these one after another, as they are stored.
    pub fn cat(all: &[&KvCache]) -> KvCache {
        let mut out = all.first().map_or_else(KvCache::new, |c| c.narrow(0, c.len));
        out.reserve(all.iter().map(|c| c.len).sum());
        for (k, v) in all.iter().skip(1).filter_map(|c| c.get()) {
            out.push(&k, &v);
        }
        out.reserve(all.first().map_or(0, |c| c.room));
        out
    }

    /// A copy of the positions held on another device, without the room for more: to keep on the host a
    /// sequence that nobody continues now, and to bring it back.
    pub fn to_device(&self, device: &Device) -> KvCache {
        let Some((k, v)) = self.get() else { return self.clone() };
        let (k, v) = (Some(k.to_device(device)), Some(v.to_device(device)));
        KvCache { k, v, fixed: false, ..self.clone() }
    }

    /// Bytes of the positions held, which [`KvCache::to_device`] copies. There is room for more in the
    /// memory that the cache takes.
    pub fn bytes(&self) -> usize {
        [&self.k, &self.v].into_iter().flatten().map(|t| row_bytes(t) * self.len).sum()
    }

    /// Keeps the first `len` positions, to go back after a rejected guess or to reuse a prefix.
    pub fn truncate(&mut self, len: usize) {
        if len == 0 {
            return self.clear();
        }
        self.len = self.len.min(len);
    }

    /// Forgets every position and releases the memory.
    pub fn clear(&mut self) {
        self.k = None;
        self.v = None;
        self.len = 0;
    }
}
