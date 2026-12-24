//! Random tensors, computed on their device. Element `i` depends on the seed and on `i` alone, so a seed
//! gives the same numbers on every device: see `backend/random.rs`. An [`Rng`] only gives the seed: one
//! draw from it for each tensor, whatever its size.

use super::*;
use crate::backend::random::{self, Draw, Stream};

/// Numbers of a seed with the parameters `p`, drawn on `device`. `input` is what [`Draw::Dropout`]
/// takes. `None` if the device has neither its buffers in the host nor these kernels.
fn draw(what: Draw, p: &[u32], len: usize, input: Option<&Buf>, device: &Device) -> Option<Buf> {
    if device.0.host(&device.0.upload(vec![0])).is_some() {
        let input = input.and_then(|b| device.0.host(b)).unwrap_or_default();
        return Some(random::on_host(what, input, p, len));
    }
    let inputs: Vec<&Buf> = input.into_iter().collect();
    device.0.custom(what.kernel(), &inputs, p, len)
}

/// Whether the device is several, whose tensors a kernel would first have to put together.
fn is_split(device: &Device) -> bool {
    #[cfg(feature = "std")]
    return crate::backend::shard::Shard::of(device).is_some();
    #[cfg(not(feature = "std"))]
    {
        let _ = device;
        false
    }
}

impl Tensor {
    fn drawn(what: Draw, seed: u64, of: [f32; 2], shape: &[usize], device: &Device) -> Tensor {
        let len = numel(shape);
        assert!(len <= 1 << 31, "{len} random numbers");
        if len == 0 {
            return Tensor::from_vec(Vec::new(), shape, device);
        }
        let p = Stream::new(seed).params(of);
        let buf = draw(what, &p, len, None, device).unwrap_or_else(|| {
            let host = random::on_host(what, &[], &p, len);
            device.0.upload(Device::cpu().0.download(&host, len))
        });
        Tensor::of_buffer(device, buf, shape, DType::F32)
    }

    /// Standard normal.
    pub fn randn(shape: &[usize], rng: &mut Rng, device: &Device) -> Tensor {
        Tensor::normal_seeded(shape, rng.next_u64(), device)
    }
    /// Normal with the given mean and standard deviation.
    pub fn normal(shape: &[usize], mean: f32, std: f32, rng: &mut Rng, device: &Device) -> Tensor {
        Tensor::drawn(Draw::Normal, rng.next_u64(), [mean, std], shape, device)
    }
    /// Uniform in [lo, hi).
    pub fn uniform(shape: &[usize], lo: f32, hi: f32, rng: &mut Rng, device: &Device) -> Tensor {
        Tensor::drawn(Draw::Uniform, rng.next_u64(), [lo, hi], shape, device)
    }
    /// 1 with probability `p`, else 0, in `F32`.
    pub fn bernoulli(shape: &[usize], p: f32, rng: &mut Rng, device: &Device) -> Tensor {
        assert!((0.0..=1.0).contains(&p), "probability {p}");
        Tensor::drawn(Draw::Bernoulli, rng.next_u64(), [p, 1.0], shape, device)
    }
    /// Uniform in [0, 1), from `seed` alone. Like all the numbers here, for noise, weights and
    /// dropout, not for cryptography. Up to 2^31 elements.
    pub fn uniform_seeded(shape: &[usize], seed: u64, device: &Device) -> Tensor {
        Tensor::drawn(Draw::Uniform, seed, [0.0, 1.0], shape, device)
    }
    /// Standard normal, from `seed` alone.
    pub fn normal_seeded(shape: &[usize], seed: u64, device: &Device) -> Tensor {
        Tensor::drawn(Draw::Normal, seed, [0.0, 1.0], shape, device)
    }

    /// Zeroes entries with probability `p` and divides the rest by `1 - p`. Which ones depends on
    /// `seed` alone. Infinite and NaN entries that are dropped give NaN, as in PyTorch.
    pub fn dropout_seeded(&self, p: f32, seed: u64) -> Tensor {
        assert!((0.0..1.0).contains(&p), "dropout probability {p}");
        let of = [p, 1.0 / (1.0 - p)];
        let apply = move |x: &Tensor| {
            let p = Stream::new(seed).params(of);
            draw(Draw::Dropout, &p, x.len(), Some(x.buffer()), x.device()).map(|b| x.with_buffer(b))
        };
        // In one pass where that is possible. A product keeps a tensor split over several devices
        // as it is, and a capture records it.
        let direct = self.dtype() == DType::F32 && (1..=1 << 31).contains(&self.len()) && !is_split(self.device());
        let Some(y) = direct.then(|| apply(self)).flatten() else {
            let mask = Tensor::drawn(Draw::Mask, seed, of, self.shape(), self.device());
            return self * &mask.to_dtype(self.dtype());
        };
        // The gradient passes where the values did: the same numbers again, instead of a mask kept.
        Tensor::op(y.buffer().clone(), self.shape().to_vec(), &[self], move |_, _, g| {
            vec![Some(apply(g).expect("a kernel that has run"))]
        })
    }
}
