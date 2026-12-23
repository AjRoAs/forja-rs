//! Pieces of autoregressive sequence models: rotary position tables and a key/value cache.
//! Attention itself, grouped-query included, is [`attention`](super::attention).

use crate::{DType, Device, Tensor};

/// Rotary position embedding over the first `dims` values of each head.
///
/// The angles are those of ggml: `pos * base^(-2i / dims)`, with the power built by repeated
/// multiplication in `f32` as llama.cpp does; results agree with ggml's to 1e-7.
#[derive(Clone, Debug)]
pub struct Rope {
    /// Values rotated at the start of each head; the rest pass unchanged.
    pub dims: usize,
    pub base: f32,
    /// Linear position scaling: positions are multiplied by it (ggml's `freq_scale`).
    pub scale: f32,
    /// One divisor per pair of values, applied to its angle (ggml's `freq_factors`, the
    /// `rope_freqs.weight` tensor of LLaMA 3.1 and later in GGUF files).
    pub factors: Option<Vec<f32>>,
    /// Rotates neighbouring pairs (GPT-J, ggml's normal mode) instead of the first half with the
    /// second (GPT-NeoX, ggml's `NEOX` mode, used by Qwen, and by LLaMA in Hugging Face layout).
    pub interleaved: bool,
}

impl Rope {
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
            interleaved: false,
        }
    }

    /// `cos` and `sin` of the angles at `positions`, both `[positions, dims / 2]`.
    pub fn tables(&self, positions: &[usize], device: &Device) -> (Tensor, Tensor) {
        let half = self.dims / 2;
        if let Some(f) = &self.factors {
            assert_eq!(f.len(), half, "{} rope factors for {} pairs", f.len(), half);
        }
        let step = self.base.powf(-2.0 / self.dims as f32);
        let mut cos = Vec::with_capacity(positions.len() * half);
        let mut sin = Vec::with_capacity(positions.len() * half);
        for &p in positions {
            let mut theta = p as f32;
            for i in 0..half {
                let divided = self.factors.as_ref().map_or(theta, |f| theta / f[i]);
                let t = self.scale * divided;
                cos.push(t.cos());
                sin.push(t.sin());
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

/// Keys and values of the positions already seen, for one attention layer.
///
/// Tensors are `[..., time, head]`, the layout [`attention`](super::attention) takes; new entries
/// are written after the last ones along `time`, into room kept for them, so that a step does not
/// copy the ones before. The cache holds values without autograd history. A clone shares the data
/// until one of the two grows.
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
    /// memory, as llama.cpp's default cache does.
    pub dtype: Option<DType>,
}

impl KvCache {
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
    /// Makes room for `len` positions in the next allocation. Without it the room doubles as the
    /// cache fills up.
    pub fn reserve(&mut self, len: usize) {
        self.room = len;
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Stores `new` after the `len` rows that count of `slot`.
    fn put(&mut self, slot: Option<Tensor>, new: &Tensor) -> Tensor {
        let new = match self.dtype {
            Some(d) => new.detach().to_dtype(d),
            None => new.detach(),
        };
        let r = new.rank();
        let need = self.len + new.shape()[r - 2];
        let mut old = match slot {
            Some(old) => {
                let (a, b) = (old.shape(), new.shape());
                assert!(
                    a.len() == r && a[..r - 2] == b[..r - 2] && a[r - 1] == b[r - 1],
                    "cache of {a:?} cannot take {b:?}"
                );
                Some(old)
            }
            None => None,
        };
        let room = old.as_ref().map_or(0, |t| t.shape()[r - 2]);
        if let Some(t) = &mut old
            && need <= room
            && !self.fixed
            && t.write_rows(self.len, &new)
        {
            return old.unwrap();
        }
        // Full, or shared with a clone.
        let old = old.filter(|_| self.len > 0).map(|t| t.first_rows(self.len));
        if !self.fixed {
            let room = if need <= room.max(self.room) {
                room.max(self.room)
            } else {
                (2 * need).max(64)
            };
            if let Some(mut t) = old.as_ref().unwrap_or(&new).with_room(room)
                && (old.is_none() || t.write_rows(self.len, &new))
            {
                return t;
            }
            self.fixed = true;
        }
        old.map_or(new.clone(), |old| Tensor::cat(&[&old, &new], -2))
    }

    fn push(&mut self, k: &Tensor, v: &Tensor) {
        let time = |t: &Tensor| t.shape()[t.rank() - 2];
        assert_eq!(time(k), time(v), "keys and values of different lengths");
        let (old_k, old_v) = (self.k.take(), self.v.take());
        self.k = Some(self.put(old_k, k));
        self.v = Some(self.put(old_v, v));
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
        let factor = scale.unwrap_or(1.0 / (*q.shape().last().unwrap() as f32).sqrt());
        let (ks, vs) = (self.k.as_ref().unwrap(), self.v.as_ref().unwrap());
        if let Some(y) = q.attend(ks, vs, self.len, causal, factor) {
            return y;
        }
        let (ks, vs) = self.get().unwrap();
        super::attention(q, &ks, &vs, None, causal, scale)
    }

    /// A copy of the keys and values held, if any.
    pub fn get(&self) -> Option<(Tensor, Tensor)> {
        let rows = |t: &Option<Tensor>| Some(t.as_ref()?.first_rows(self.len));
        Some((rows(&self.k)?, rows(&self.v)?))
    }

    /// Keeps the first `len` positions, to go back after a rejected guess or to reuse a prefix.
    pub fn truncate(&mut self, len: usize) {
        if len == 0 {
            return self.clear();
        }
        self.len = self.len.min(len);
    }

    pub fn clear(&mut self) {
        self.k = None;
        self.v = None;
        self.len = 0;
    }
}
