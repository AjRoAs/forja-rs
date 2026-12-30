//! Random tensors, computed on their device. Element `i` depends on the seed and on `i` alone, so a seed
//! gives the same numbers on every device: see `backend/random.rs`. An [`Rng`] only gives the seed: one
//! draw from it for each tensor, whatever its size.

use super::*;
use crate::backend::Shader;
use crate::backend::random::{self, Draw, Pick, Stream};

/// Numbers of a seed with the parameters `p`, drawn on `device`. `input` is what [`Draw::Dropout`]
/// takes. `None` if the device does not have these kernels.
fn draw(what: Draw, p: &[u32], len: usize, input: Option<&Buf>, device: &Device) -> Option<Buf> {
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

/// `draws` classes for each row of `weights`, by [`Pick`]. `None` if the device has no such kernel.
fn race(weights: &Tensor, classes: usize, draws: usize, s: Stream) -> Option<Buf> {
    /// Parts competing at once below which much of a large GPU is idle, and the most that one of
    /// them goes through.
    const ITEMS: usize = 16384;
    const LONGEST: usize = 1024;
    let lines = weights.len() / classes * draws;
    if lines <= 65535 {
        let whole = Pick {
            classes,
            draws,
            n: classes,
            fan: classes,
            first: true,
        };
        let shader = Shader {
            name: random::WHOLE_LINES,
            output: "i32",
            inputs: &["f32"],
            source: &random::whole_lines,
        };
        let groups = [lines as u32, 1, 1];
        let d = &weights.device().0;
        if let Some(won) = d.dispatch(
            &shader,
            &[weights.buffer()],
            &whole.params(s),
            lines,
            groups,
        ) {
            return Some(won);
        }
    }
    let (mut n, mut from) = (classes, None);
    loop {
        let fan = (n * lines / ITEMS).clamp(32, LONGEST);
        let pick = Pick {
            classes,
            draws,
            n,
            fan,
            first: from.is_none(),
        };
        let inputs = [weights.buffer(), from.as_ref().unwrap_or(weights.buffer())];
        let out = lines * pick.parts();
        let won = weights
            .device()
            .0
            .custom(Pick::kernel(), &inputs, &pick.params(s), out)?;
        n = pick.parts();
        if n == 1 {
            return Some(won);
        }
        from = Some(won);
    }
}

/// The same from the running sums of each row.
fn search_sums(weights: &[f32], classes: usize, draws: usize, rng: &mut Rng) -> Vec<i32> {
    let mut out = Vec::with_capacity(weights.len() / classes * draws);
    for row in weights.chunks(classes) {
        let fine = row.iter().all(|w| w.is_finite() && *w >= 0.0);
        assert!(fine, "weights are finite and not negative");
        let mut total = 0.0;
        let add = |&w: &f32| {
            total += w as f64;
            total
        };
        let ends: Vec<f64> = row.iter().map(add).collect();
        assert!(total > 0.0, "a row of weights that are all 0");
        // The first class whose end is past the point: one of weight 0 never is.
        for _ in 0..draws {
            let point = rng.uniform() as f64 * total;
            out.push(ends.partition_point(|&end| end <= point) as i32);
        }
    }
    out
}

/// In (0, 1), with the 53 bits of an `f64`.
fn open(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}
fn normal(rng: &mut Rng) -> f64 {
    libm::sqrt(-2.0 * libm::log(open(rng))) * libm::cos(std::f64::consts::TAU * open(rng))
}

/// By the method of Marsaglia and Tsang.
fn standard_gamma(a: f64, rng: &mut Rng) -> f64 {
    if !(a > 0.0 && a.is_finite()) {
        return if a == 0.0 { 0.0 } else { f64::NAN };
    }
    if a < 1.0 {
        // In logarithms, because the power underflows for a small concentration.
        let power = libm::log(open(rng)) / a;
        return libm::exp(libm::log(standard_gamma(a + 1.0, rng)) + power);
    }
    let d = a - 1.0 / 3.0;
    let c = 1.0 / libm::sqrt(9.0 * d);
    loop {
        let x = normal(rng);
        let v = 1.0 + c * x;
        if v > 0.0 {
            let v = v * v * v;
            if libm::log(open(rng)) < 0.5 * x * x + d - d * v + d * libm::log(v) {
                return d * v;
            }
        }
    }
}

fn poisson(mean: f64, rng: &mut Rng) -> f64 {
    if !(mean >= 0.0 && mean.is_finite()) {
        return f64::NAN;
    }
    if mean < 10.0 {
        let (least, mut product, mut count) = (libm::exp(-mean), open(rng), 0.0);
        while product > least {
            product *= open(rng);
            count += 1.0;
        }
        return count;
    }
    // Transformed rejection: Hoermann's PTRS.
    let log = libm::log(mean);
    let b = 0.931 + 2.53 * libm::sqrt(mean);
    let a = -0.059 + 0.02483 * b;
    let inverse = 1.1239 + 1.1328 / (b - 3.4);
    let sure = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let (u, v) = (open(rng) - 0.5, open(rng));
        let us = 0.5 - u.abs();
        let k = libm::floor((2.0 * a / us + b) * u + mean + 0.43);
        if us >= 0.07 && v <= sure {
            return k;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        if libm::log(v * inverse / (a / (us * us) + b)) <= k * log - mean - libm::lgamma(k + 1.0) {
            return k;
        }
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

    /// Integers from `lo` up to but without `hi`, all as likely, as `I32`. Drawn on the host.
    pub fn randint(lo: i32, hi: i32, shape: &[usize], rng: &mut Rng, device: &Device) -> Tensor {
        assert!(lo < hi, "integers from {lo} up to {hi}");
        let (mut own, span) = (Rng::new(rng.next_u64()), (hi as i64 - lo as i64) as usize);
        let v = (0..numel(shape)).map(|_| (lo as i64 + own.below(span) as i64) as i32).collect();
        Tensor::from_i32(v, shape, device)
    }
    /// The numbers below `n` in any order, as `I32`. Drawn on the host.
    pub fn randperm(n: usize, rng: &mut Rng, device: &Device) -> Tensor {
        let mut v: Vec<i32> = (0..i32::try_from(n).expect("numbers of 32 bits")).collect();
        Rng::new(rng.next_u64()).shuffle(&mut v);
        Tensor::from_i32(v, &[n], device)
    }
    /// The standard distribution of Gumbel: the class with the largest logit plus one of these is a draw
    /// from their softmax.
    pub fn gumbel(shape: &[usize], rng: &mut Rng, device: &Device) -> Tensor {
        // 0 would give an infinity.
        let u = Tensor::uniform(shape, 0.0, 1.0, rng, device).maximum(1.0 / (1u32 << 25) as f32);
        u.ln().neg().ln().neg()
    }
    /// How many events happen, for each element as the mean: a draw from its Poisson distribution, in the
    /// type of the tensor. Drawn on the host.
    pub fn poisson(&self, rng: &mut Rng) -> Tensor {
        self.sampled(rng, poisson)
    }
    /// A draw from the gamma distribution with each element as its concentration, and rate 1. Drawn on the
    /// host. With the gradient of the concentration: how the draw would move with it at the same probability, as
    /// `torch.distributions.Gamma.rsample`.
    pub fn standard_gamma(&self, rng: &mut Rng) -> Tensor {
        let y = self.sampled(rng, standard_gamma);
        if !self.dtype().is_float() {
            return y;
        }
        let slope = |a: &[Tensor], y: &Tensor, g: &Tensor| {
            let slope = a[0].on_host_with(y, super::special::gamma_quantile_slope);
            vec![Some(g * &slope)]
        };
        Tensor::typed_op(y.0.buf.clone(), y.0.shape.clone(), y.dtype(), &[self], slope)
    }
    fn sampled(&self, rng: &mut Rng, f: fn(f64, &mut Rng) -> f64) -> Tensor {
        let x = self.detach().to_float();
        let mut own = Rng::new(rng.next_u64());
        let v = x.to_vec_f64().into_iter().map(|p| f(p, &mut own)).collect();
        let ty = if self.dtype().is_float() { self.dtype() } else { x.dtype() };
        Tensor::from_f64(v, self.shape(), &Device::cpu()).to_dtype(ty).to_device(self.device())
    }

    /// `count` classes drawn, with repetition, for each row of weights along the last axis, which
    /// need not add up to 1: `torch.multinomial(replacement=True)`, as `I32`. Up to 8 for each row
    /// are drawn on the device; more, on the host. Panics if a weight is negative or not finite, or if
    /// a row has none above 0, for which it reads the result.
    pub fn categorical(&self, count: usize, rng: &mut Rng) -> Tensor {
        /// Each of these goes through the whole row. The host only searches in its sums.
        const FEW: usize = 8;
        let seed = rng.next_u64();
        let mut shape = self.0.shape.clone();
        let classes = std::mem::replace(shape.last_mut().expect("categorical of a scalar"), count);
        let lines = numel(&shape);
        if lines == 0 {
            return Tensor::from_i32(Vec::new(), &shape, self.device());
        }
        assert!(classes > 0, "a row without weights");
        let weights = self.detach().to_dtype(DType::F32);
        if count > FEW
            || lines
                .checked_mul(classes)
                .is_none_or(|n| n > u32::MAX as usize)
        {
            let drawn = search_sums(&weights.to_vec(), classes, count, &mut Rng::new(seed));
            return Tensor::from_i32(drawn, &shape, self.device());
        }
        let stream = Stream::new(seed);
        let drawn = race(&weights, classes, count, stream).unwrap_or_else(|| {
            let host = Tensor::from_vec(weights.to_vec(), weights.shape(), &Device::cpu());
            let drawn = race(&host, classes, count, stream).expect("a CPU form");
            self.device()
                .0
                .upload(host.device().0.download(&drawn, lines))
        });
        let check = |v: i32| {
            assert!(v != random::WRONG, "weights are finite and not negative");
            assert!(v != random::NOBODY, "a row of weights that are all 0");
        };
        let b = &self.device().0;
        if lines <= 1 << 14 {
            b.download(&drawn, lines)
                .into_iter()
                .for_each(|v| check(v as i32));
        } else {
            let least = b.reduce(DType::I32, Reduce::Min, &drawn, 1, lines, 1);
            check(b.download(&least, 1)[0] as i32);
        }
        Tensor::of_buffer(self.device(), drawn, &shape, DType::I32)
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
        let direct = self.dtype() == DType::F32
            && (1..=1 << 31).contains(&self.len())
            && !is_split(self.device());
        let Some(y) = direct.then(|| apply(self)).flatten() else {
            let mask = Tensor::drawn(Draw::Mask, seed, of, self.shape(), self.device());
            return self * &mask.to_dtype(self.dtype());
        };
        // The gradient passes where the values did: the same numbers again, instead of a mask kept.
        Tensor::second(
            y.buffer().clone(),
            self.shape().to_vec(),
            &[self],
            move |_, _, g| {
                let dx = if NO_GRAD.get() { apply(g).expect("a kernel that has run") }
                         else { g.dropout_seeded(p, seed) };
                vec![Some(dx)]
            },
        )
    }
}
