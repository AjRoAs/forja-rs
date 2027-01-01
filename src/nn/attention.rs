//! Attention with all its options, its masks, its caches, the multi-head layer around it and
//! sinusoidal positions. The plain function is [`attention`].
//!
//! Masks say what a query **may see**: `true` is visible (PyTorch's `attn_mask` convention; Burn's
//! boolean masks mean the opposite).

use std::prelude::v1::*;
use super::{Dropout, KvCache, Linear, Module, Param, attention, dropout};
use crate::{DType, Device, Rng, Tensor};

/// Which keys a causal query sees when there are more keys than queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CausalAlignment {
    /// The last query sees every key: the queries are the newest positions, as with a cache.
    #[default]
    BottomRight,
    /// The first query sees the first key: PyTorch's `is_causal=True`.
    TopLeft,
}

/// What queries see and how scores are computed. The default is plain attention without a mask.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttentionOptions {
    /// Whether each query only sees the keys up to its own position.
    pub causal: bool,
    /// Which position that is, when there are more keys than queries.
    pub alignment: CausalAlignment,
    /// Defaults to `1 / sqrt(d)`.
    pub scale: Option<f32>,
    /// Scores become `cap * tanh(score / cap)`, as in Gemma 2.
    pub softcap: Option<f32>,
    /// Each query sees at most this many keys, ending at its own position (counted from the
    /// bottom right whatever the alignment).
    pub window: Option<usize>,
}

impl AttentionOptions {
    /// The default, but causal.
    pub fn causal() -> AttentionOptions {
        AttentionOptions {
            causal: true,
            ..AttentionOptions::default()
        }
    }

    /// Whether query `i` of `tq` sees key `j` of `tk`.
    fn sees(&self, i: usize, j: usize, tq: usize, tk: usize) -> bool {
        let own = i as i64 + tk as i64 - tq as i64;
        let j = j as i64;
        let edge = match self.alignment {
            CausalAlignment::BottomRight => own,
            CausalAlignment::TopLeft => i as i64,
        };
        (!self.causal || j <= edge) && self.window.is_none_or(|w| j <= own && j > own - w as i64)
    }

    /// Whether [`attention`] computes the same without the general path.
    fn plain(&self, tq: usize, tk: usize) -> bool {
        self.softcap.is_none()
            && self.window.is_none()
            && (!self.causal || self.alignment == CausalAlignment::BottomRight || tq == tk)
    }
}

/// A `Bool` mask `[tq, tk]` of what causal and windowed queries see.
pub fn visibility_mask(tq: usize, tk: usize, o: &AttentionOptions, device: &Device) -> Tensor {
    let seen = (0..tq * tk)
        .map(|n| o.sees(n / tk, n % tk, tq, tk) as i32)
        .collect();
    Tensor::from_i32(seen, &[tq, tk], device).to_dtype(DType::Bool)
}

/// `[length, length]`: each position sees itself and those before.
pub fn autoregressive_mask(length: usize, device: &Device) -> Tensor {
    visibility_mask(length, length, &AttentionOptions::causal(), device)
}

/// ALiBi's per-head slopes, including the paper's ordering for non-power-of-two head counts.
pub fn alibi_slopes(heads: usize) -> Vec<f32> {
    assert!(heads > 0, "ALiBi needs at least one head");
    let power = 1usize << heads.ilog2();
    let slope = |n: usize, i: usize| 2f64.powf(-8.0 * (i as f64 + 1.0) / n as f64) as f32;
    let mut slopes: Vec<_> = (0..power).map(|i| slope(power, i)).collect();
    if heads > power {
        let next = power.checked_mul(2).expect("too many attention heads");
        slopes.extend((0..heads - power).map(|i| slope(next, 2 * i)));
    }
    slopes
}

/// Additive causal ALiBi bias `[1, heads, queries, keys]` for absolute positions beginning at
/// `query_start` and `key_start`. Pass it as the float mask to [`attention_with`] and enable its
/// causal option separately; the bias itself does not hide future keys. Select an attention
/// alignment consistent with the positions, such as bottom-right when queries are the newest keys.
pub fn alibi_bias(
    heads: usize,
    query_start: i64,
    queries: usize,
    key_start: i64,
    keys: usize,
    device: &Device,
) -> Tensor {
    let slopes = Tensor::from_vec(alibi_slopes(heads), &[1, heads, 1, 1], device);
    let relative: Vec<f32> = (0..queries)
        .flat_map(|q| {
            (0..keys).map(move |k| {
                (key_start as i128 + k as i128 - query_start as i128 - q as i128) as f32
            })
        })
        .collect();
    &slopes * &Tensor::from_vec(relative, &[1, 1, queries, keys], device)
}

/// How long [`padding_mask`] makes every row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqLength {
    /// That of the longest sequence.
    Longest,
    /// That of the longest, cut to this.
    Max(usize),
    /// This length, whatever theirs.
    Fixed(usize),
}

/// The sequences padded (or cut) to one length as an `I32` tensor `[batch, length]`, and a `Bool`
/// mask of the same shape that is true on tokens and false on padding.
pub fn padding_mask(
    sequences: &[Vec<u32>],
    pad: u32,
    length: SeqLength,
    device: &Device,
) -> (Tensor, Tensor) {
    let longest = sequences.iter().map(Vec::len).max().unwrap_or(0);
    let length = match length {
        SeqLength::Longest => longest,
        SeqLength::Max(max) => longest.min(max),
        SeqLength::Fixed(n) => n,
    };
    let (mut tokens, mut mask) = (Vec::new(), Vec::new());
    for s in sequences {
        let n = s.len().min(length);
        tokens.extend(s[..n].iter().map(|&t| t as i32));
        tokens.extend(std::iter::repeat_n(pad as i32, length - n));
        mask.extend((0..length).map(|i| (i < n) as i32));
    }
    let shape = [sequences.len(), length];
    (
        Tensor::from_i32(tokens, &shape, device),
        Tensor::from_i32(mask, &shape, device).to_dtype(DType::Bool),
    )
}

/// Attention scores `[batch, heads, tq, tk]` and what each query must not see.
fn scores(
    q: &Tensor,
    k: &Tensor,
    mask: Option<&Tensor>,
    o: &AttentionOptions,
) -> (Tensor, Option<Tensor>) {
    let (heads, kv_heads) = (q.shape()[1], k.shape()[1]);
    let (tq, tk) = (q.shape()[2], k.shape()[2]);
    let k = repeat_heads(k, heads / kv_heads);
    let scale = o
        .scale
        .map_or(1.0 / (q.shape()[3] as f64).sqrt(), f64::from);
    let mut scores = q.matmul(&k.transpose(-1, -2)).mul_f64(scale);
    if let Some(cap) = o.softcap {
        assert!(cap > 0.0, "softcap {cap}");
        scores = scores
            .mul_f64(1.0 / f64::from(cap))
            .tanh()
            .mul_f64(cap.into());
    }
    let shape = scores.shape().to_vec();
    let zero = Tensor::zeros(&[], q.device());
    let mut hidden: Option<Tensor> = None;
    if o.causal || o.window.is_some() {
        let seen = visibility_mask(tq, tk, o, q.device());
        hidden = Some(seen.eq(&zero).expand(&shape));
    }
    if let Some(m) = mask {
        if m.dtype() == DType::Bool {
            let masked = m.eq(&zero).expand(&shape);
            hidden = Some(match hidden {
                Some(h) => Tensor::where_(&h, &h, &masked),
                None => masked,
            });
        } else {
            scores = &scores + &m.to_dtype(scores.dtype());
        }
    }
    (scores, hidden)
}

fn repeat_heads(t: &Tensor, times: usize) -> Tensor {
    if times == 1 {
        return t.clone();
    }
    let s = t.shape();
    t.reshape(&[s[0], s[1], 1, s[2], s[3]])
        .expand(&[s[0], s[1], times, s[2], s[3]])
        .reshape(&[s[0], s[1] * times, s[2], s[3]])
}

/// The softmax of the scores with the hidden keys left out. A query that sees nothing gets zeros
/// (PyTorch gives NaN).
fn weights(scores: Tensor, hidden: Option<&Tensor>, quiet: bool) -> Tensor {
    let soft = |s: &Tensor| {
        if quiet {
            s.quiet_softmax(-1)
        } else {
            s.softmax(-1)
        }
    };
    let Some(hidden) = hidden else {
        return soft(&scores);
    };
    let scores = scores.masked_fill(hidden, f32::NEG_INFINITY);
    let blind = hidden.all_axis(-1).expand(scores.shape());
    soft(&scores.masked_fill(&blind, 0.0)).masked_fill(hidden, 0.0)
}

fn check(q: &Tensor, k: &Tensor) {
    assert!(
        q.rank() == 4 && k.rank() == 4 && q.shape()[1].is_multiple_of(k.shape()[1]),
        "attention of {:?} over {:?}",
        q.shape(),
        k.shape()
    );
}

/// [`attention`] with all the options. `mask` broadcasts to `[batch, heads, tq, tk]`.
pub fn attention_with(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    o: &AttentionOptions,
) -> Tensor {
    check(q, k);
    if mask.is_none() && o.plain(q.shape()[2], k.shape()[2]) {
        return attention(q, k, v, None, o.causal, o.scale);
    }
    let (s, hidden) = scores(q, k, mask, o);
    let w = weights(s, hidden.as_ref(), false);
    w.matmul(&repeat_heads(v, q.shape()[1] / v.shape()[1]))
}

/// [`attention_with`] that also returns the weights `[batch, heads, tq, tk]`.
pub fn attention_weights(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    o: &AttentionOptions,
) -> (Tensor, Tensor) {
    check(q, k);
    let (s, hidden) = scores(q, k, mask, o);
    let w = weights(s, hidden.as_ref(), false);
    (w.matmul(&repeat_heads(v, q.shape()[1] / v.shape()[1])), w)
}

/// [`attention_with`] where each query can also attend to nothing, as in gpt-oss: `sinks` `[heads]` are the scores of
/// that, which are neither scaled nor capped, and its part of the weights adds 0.
pub fn attention_with_sinks(q: &Tensor, k: &Tensor, v: &Tensor, sinks: &Tensor, o: &AttentionOptions) -> Tensor {
    check(q, k);
    let (batch, heads, tq, tk) = (q.shape()[0], q.shape()[1], q.shape()[2], k.shape()[2]);
    assert_eq!(sinks.shape(), [heads], "one sink for each of {heads} heads");
    let (mut s, hidden) = scores(q, k, None, o);
    if let Some(hidden) = hidden {
        s = s.masked_fill(&hidden, f32::NEG_INFINITY);
    }
    // shortcut: it copies the keys and values of a cache in each step; a kernel with sinks would not.
    let sinks = sinks.to_dtype(s.dtype()).reshape(&[1, heads, 1, 1]).expand(&[batch, heads, tq, 1]);
    let w = Tensor::cat(&[&s, &sinks], -1).softmax(-1).narrow(-1, 0, tk);
    w.matmul(&repeat_heads(v, heads / v.shape()[1]))
}

/// Keys and values of a batch whose sequences have different lengths, held at a fixed capacity
/// (Burn's `AttentionCache`). The caller writes them, for example with [`Tensor::slice_assign`].
pub struct BatchCache<'a> {
    /// The positions each sequence holds.
    pub lengths: &'a [usize],
    /// With pages, keys and values are pools `[pages, kv_heads, page, d]` and position `s` of
    /// sequence `b` is at `s % page` of page `pages[b][s / page]`. Every sequence lists as many
    /// pages. Without them, keys and values are `[batch, kv_heads, capacity, d]`.
    pub pages: Option<&'a [Vec<usize>]>,
}

/// Attention over a [`BatchCache`]: `q` `[batch, heads, tq, d]` are the newest `tq` positions of
/// each sequence, and causality and windows count from there.
pub fn attention_cached(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cache: &BatchCache,
    o: &AttentionOptions,
) -> Tensor {
    check(q, k);
    let (batch, tq) = (q.shape()[0], q.shape()[2]);
    assert_eq!(cache.lengths.len(), batch, "lengths for {batch} sequences");
    let gather = |t: &Tensor| match cache.pages {
        None => t.clone(),
        Some(pages) => {
            assert_eq!(pages.len(), batch, "pages for {batch} sequences");
            let per = pages[0].len();
            assert!(pages.iter().all(|p| p.len() == per), "uneven page lists");
            let &[_, heads, page, d] = t.shape() else {
                unreachable!("checked above")
            };
            let flat: Vec<u32> = pages.iter().flatten().map(|&p| p as u32).collect();
            t.index_select(0, &flat)
                .reshape(&[batch, per, heads, page, d])
                .permute(&[0, 2, 1, 3, 4])
                .reshape(&[batch, heads, per * page, d])
        }
    };
    let (k, v) = (gather(k), gather(v));
    let room = k.shape()[2];
    let mut seen = Vec::with_capacity(batch * tq * room);
    for &len in cache.lengths {
        assert!(
            len >= tq && len <= room,
            "length {len} with {tq} queries and room for {room}"
        );
        for i in 0..tq {
            // Where this query sits in its sequence.
            let own = len - tq + i;
            let edge = match o.alignment {
                CausalAlignment::BottomRight => own,
                CausalAlignment::TopLeft => i,
            };
            seen.extend((0..room).map(|j| {
                (j < len
                    && (!o.causal || j <= edge)
                    && o.window.is_none_or(|w| j <= own && j + w > own)) as i32
            }));
        }
    }
    let seen = Tensor::from_i32(seen, &[batch, 1, tq, room], q.device()).to_dtype(DType::Bool);
    let o = AttentionOptions {
        causal: false,
        window: None,
        ..*o
    };
    attention_with(q, &k, &v, Some(&seen), &o)
}

/// What [`MultiHeadAttention`] must not attend to. Both are `Bool` with true for visible.
#[derive(Clone, Copy, Default)]
pub struct Masks<'a> {
    /// `[batch, tk]`: false on padded keys.
    pub padding: Option<&'a Tensor>,
    /// `[tq, tk]` or `[batch, tq, tk]`.
    pub attention: Option<&'a Tensor>,
}

impl Masks<'_> {
    /// Both as one mask that broadcasts to `[batch, heads, tq, tk]`.
    fn combined(&self) -> Option<Tensor> {
        let padding = self.padding.map(|p| {
            let &[b, tk] = p.shape() else {
                panic!("padding mask of {:?}, expected [batch, keys]", p.shape())
            };
            p.to_dtype(DType::Bool).reshape(&[b, 1, 1, tk])
        });
        let attention = self.attention.map(|m| {
            let m = m.to_dtype(DType::Bool);
            match *m.shape() {
                [tq, tk] => m.reshape(&[1, 1, tq, tk]),
                [b, tq, tk] => m.reshape(&[b, 1, tq, tk]),
                _ => panic!("attention mask of {:?}", m.shape()),
            }
        });
        match (padding, attention) {
            (Some(p), Some(a)) => {
                let shape = [
                    p.shape()[0].max(a.shape()[0]),
                    1,
                    a.shape()[2],
                    a.shape()[3],
                ];
                let p = p.expand(&shape);
                Some(Tensor::where_(&p, &a.expand(&shape), &p).to_dtype(DType::Bool))
            }
            (mask, None) | (None, mask) => mask,
        }
    }
}

/// The keys and values of the context of a cross attention, projected once.
#[derive(Default)]
pub struct CrossCache(Option<(Tensor, Tensor)>);

/// Multi-head attention on `[batch, time, size]`, of a sequence on itself or on a context.
pub struct MultiHeadAttention {
    /// Makes the queries.
    pub query: Linear,
    /// Makes the keys.
    pub key: Linear,
    /// Makes the values.
    pub value: Linear,
    /// Joins the heads.
    pub output: Linear,
    /// Applied to the weights while training; 0 unless set.
    pub dropout: Dropout,
    /// How many heads the queries have.
    pub heads: usize,
    /// Fewer than `heads` in grouped-query attention.
    pub kv_heads: usize,
    /// Values of a query in one head.
    pub head_dim: usize,
    /// Uses [`Tensor::quiet_softmax`], with which a query may attend to nothing.
    pub quiet_softmax: bool,
    /// What queries see, besides the masks given in each call.
    pub options: AttentionOptions,
}

impl MultiHeadAttention {
    /// `size` split over `heads`, with biases.
    pub fn new(size: usize, heads: usize, rng: &mut Rng, device: &Device) -> MultiHeadAttention {
        assert_eq!(size % heads, 0, "{size} is not divisible by {heads} heads");
        Self::with_sizes(size, size, heads, heads, size / heads, true, rng, device)
    }

    /// Queries from `[.., size]`, keys and values from `[.., context]`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_sizes(
        size: usize,
        context: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        bias: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> MultiHeadAttention {
        assert_eq!(heads % kv_heads, 0, "{heads} query heads over {kv_heads}");
        MultiHeadAttention {
            query: Linear::new(size, heads * head_dim, bias, rng, device),
            key: Linear::new(context, kv_heads * head_dim, bias, rng, device),
            value: Linear::new(context, kv_heads * head_dim, bias, rng, device),
            output: Linear::new(heads * head_dim, size, bias, rng, device),
            dropout: Dropout::new(0.0, rng),
            heads,
            kv_heads,
            head_dim,
            quiet_softmax: false,
            options: AttentionOptions::default(),
        }
    }

    /// `[batch, time, heads * d]` as `[batch, heads, time, d]`.
    fn split(&self, x: &Tensor, heads: usize) -> Tensor {
        let &[b, t, _] = x.shape() else {
            panic!("expected [batch, time, size], got {:?}", x.shape())
        };
        x.reshape(&[b, t, heads, self.head_dim])
            .permute(&[0, 2, 1, 3])
    }

    /// The queries of `x`, split into heads.
    fn queries(&self, x: &Tensor) -> Tensor {
        self.split(&self.query.forward(x), self.heads)
    }

    /// The keys and values of `context`, split into heads.
    pub fn project(&self, context: &Tensor) -> (Tensor, Tensor) {
        (
            self.split(&self.key.forward(context), self.kv_heads),
            self.split(&self.value.forward(context), self.kv_heads),
        )
    }

    fn join(&self, y: &Tensor) -> Tensor {
        let &[b, h, t, d] = y.shape() else {
            unreachable!("attention gives four axes")
        };
        self.output
            .forward(&y.permute(&[0, 2, 1, 3]).reshape(&[b, t, h * d]))
    }

    fn drops(&self) -> bool {
        self.dropout.training && self.dropout.p > 0.0
    }

    fn run(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        o: &AttentionOptions,
    ) -> Tensor {
        if !self.quiet_softmax && !self.drops() {
            return self.join(&attention_with(q, k, v, mask, o));
        }
        let (s, hidden) = scores(q, k, mask, o);
        let mut w = weights(s, hidden.as_ref(), self.quiet_softmax);
        if self.drops() {
            w = dropout(&w, self.dropout.p, &mut self.dropout.draw());
        }
        self.join(&w.matmul(&repeat_heads(v, self.heads / self.kv_heads)))
    }

    /// Queries from `query`, keys from `key` and values from `value`.
    pub fn attend(&self, query: &Tensor, key: &Tensor, value: &Tensor, masks: Masks) -> Tensor {
        let _layer = crate::profile::layer(self);
        let q = self.queries(query);
        let k = self.split(&self.key.forward(key), self.kv_heads);
        let v = self.split(&self.value.forward(value), self.kv_heads);
        self.run(&q, &k, &v, masks.combined().as_ref(), &self.options)
    }

    /// [`MultiHeadAttention::attend`] with the weights `[batch, heads, tq, tk]`, before any
    /// dropout.
    pub fn attend_with_weights(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        masks: Masks,
    ) -> (Tensor, Tensor) {
        let _layer = crate::profile::layer(self);
        let q = self.queries(query);
        let k = self.split(&self.key.forward(key), self.kv_heads);
        let v = self.split(&self.value.forward(value), self.kv_heads);
        let (s, hidden) = scores(&q, &k, masks.combined().as_ref(), &self.options);
        let w = weights(s, hidden.as_ref(), self.quiet_softmax);
        let y = w.matmul(&repeat_heads(&v, self.heads / self.kv_heads));
        (self.join(&y), w)
    }

    /// Self-attention of the new positions `x` over those in `cache` and themselves, which are
    /// added to it. Causal, and without gradients through the cached positions.
    pub fn step(&self, x: &Tensor, cache: &mut KvCache) -> Tensor {
        let _layer = crate::profile::layer(self);
        let q = self.queries(x);
        let (k, v) = self.project(x);
        let o = AttentionOptions {
            causal: true,
            alignment: CausalAlignment::BottomRight,
            ..self.options
        };
        if o.softcap.is_none() && o.window.is_none() && !self.quiet_softmax && !self.drops() {
            return self.join(&cache.attention(&q, &k, &v, true, o.scale));
        }
        let (k, v) = cache.append(&k, &v);
        self.run(&q, &k, &v, None, &o)
    }

    /// Cross-attention of `x` over `context`, which is projected on the first call only.
    pub fn cross(
        &self,
        x: &Tensor,
        context: &Tensor,
        cache: &mut CrossCache,
        masks: Masks,
    ) -> Tensor {
        let (k, v) = cache.0.get_or_insert_with(|| self.project(context));
        let q = self.queries(x);
        self.run(&q, k, v, masks.combined().as_ref(), &self.options)
    }
}

impl Module for MultiHeadAttention {
    /// Self-attention.
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.attend(x, x, x, Masks::default())
    }
    crate::submodules!(query, key, value, output, dropout);
    fn settings(&self) -> String {
        format!("heads={}, head_dim={}", self.heads, self.head_dim)
    }
}

/// `[length, size]` of sines and cosines, interleaved, of periods from `2 pi` to
/// `2 pi max_timescale`, as in "Attention is all you need".
pub fn sinusoids(length: usize, size: usize, max_timescale: f32, device: &Device) -> Tensor {
    assert!(size.is_multiple_of(2), "sinusoids of odd size {size}");
    let step = -max_timescale.ln() / size as f32;
    let mut data = Vec::with_capacity(length * size);
    for i in 0..length {
        for k in (0..size).step_by(2) {
            let angle = (k as f32 * step).exp() * i as f32;
            data.push(angle.sin());
            data.push(angle.cos());
        }
    }
    Tensor::from_vec(data, &[length, size], device)
}

/// Adds [`sinusoids`] to `[batch, time, size]`.
pub struct PositionalEncoding {
    /// `[longest, size]`; not a parameter.
    pub table: Tensor,
}

impl PositionalEncoding {
    /// A table for up to `longest` positions of `size` values, with the base 10000 of the paper.
    pub fn new(longest: usize, size: usize, device: &Device) -> PositionalEncoding {
        PositionalEncoding {
            table: sinusoids(longest, size, 10_000.0, device),
        }
    }

    /// For positions `start..start + time`, as when generating step by step.
    pub fn forward_at(&self, x: &Tensor, start: usize) -> Tensor {
        let _layer = crate::profile::layer(self);
        let time = x.shape()[x.rank() - 2];
        let table = self.table.narrow(0, start, time);
        x + &table.to_device(x.device()).to_dtype(x.dtype())
    }
}

impl Module for PositionalEncoding {
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        self.forward_at(x, 0)
    }
    fn params(&self) -> Vec<(String, Param)> {
        Vec::new()
    }
}
