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
/// are appended along `time`. The cache holds values without autograd history.
#[derive(Clone, Debug, Default)]
pub struct KvCache {
    k: Option<Tensor>,
    v: Option<Tensor>,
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

    /// Positions held.
    pub fn len(&self) -> usize {
        self.k.as_ref().map_or(0, |k| k.shape()[k.rank() - 2])
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends `k` and `v` and returns all the keys and values held, these included.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> (Tensor, Tensor) {
        let store = |t: &Tensor| {
            let t = t.detach();
            match self.dtype {
                Some(d) if d != t.dtype() => t.to_dtype(d),
                _ => t,
            }
        };
        let (k, v) = (store(k), store(v));
        let join = |old: &Option<Tensor>, new: Tensor| match old {
            Some(old) => {
                let (a, b) = (old.shape(), new.shape());
                assert!(
                    a.len() == b.len()
                        && a[..a.len() - 2] == b[..b.len() - 2]
                        && a[a.len() - 1] == b[b.len() - 1],
                    "cache of {a:?} cannot take {b:?}"
                );
                Tensor::cat(&[old, &new], -2)
            }
            None => new,
        };
        let (k, v) = (join(&self.k, k), join(&self.v, v));
        assert_eq!(
            k.shape()[k.rank() - 2],
            v.shape()[v.rank() - 2],
            "keys and values of different lengths"
        );
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        (k, v)
    }

    /// The keys and values held, if any.
    pub fn get(&self) -> Option<(Tensor, Tensor)> {
        Some((self.k.clone()?, self.v.clone()?))
    }

    /// Keeps the first `len` positions, to go back after a rejected guess or to reuse a prefix.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len() {
            return;
        }
        if len == 0 {
            return self.clear();
        }
        self.k = self.k.as_ref().map(|t| t.narrow(-2, 0, len));
        self.v = self.v.as_ref().map(|t| t.narrow(-2, 0, len));
    }

    pub fn clear(&mut self) {
        self.k = None;
        self.v = None;
    }
}
