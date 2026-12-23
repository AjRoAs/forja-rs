//! Discrete Fourier transforms and window functions.
//!
//! Complex tensors have a last axis of 2, real and imaginary part; real ones a last axis of 1, as
//! in ONNX. The transforms are products with cosine and sine matrices built on the host: they run
//! on every device and have gradients, at `O(n^2)` per signal, which suits frames of audio
//! rather than long signals.

use super::*;
use std::f64::consts::TAU;

impl Tensor {
    /// The DFT along `axis` of a tensor whose last axis holds 1 (real) or 2 (complex) parts, as
    /// ONNX `DFT`. `length` zero-pads or cuts the signal first. `onesided` keeps the first
    /// `n / 2 + 1` frequencies, which are all there is for a real signal. `inverse` divides by `n`.
    pub fn dft(&self, axis: isize, length: Option<usize>, inverse: bool, onesided: bool) -> Tensor {
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.dft(axis, length, inverse, onesided));
        }
        let r = self.rank();
        let parts = self.shape()[r - 1];
        assert!(r >= 2 && (parts == 1 || parts == 2), "dft needs a last axis of 1 or 2, got {:?}", self.shape());
        let d = self.axis(axis);
        assert!(d < r - 1, "dft along the axis of parts of {:?}", self.shape());
        // Signal last, parts first: [2 or 1, ..., n].
        let mut axes: Vec<usize> = vec![r - 1];
        axes.extend((0..r - 1).filter(|&a| a != d));
        axes.push(d);
        let mut x = self.permute(&axes);
        let have = x.shape()[r - 1];
        let mut inverse_axes = vec![0; r];
        for (i, &a) in axes.iter().enumerate() {
            inverse_axes[a] = i;
        }
        if inverse && onesided {
            // The first `n / 2 + 1` frequencies of a real signal, which the others mirror: the
            // result is that real signal, as `irfft`.
            let n = length.unwrap_or(2 * (have - 1));
            let (cos, sin) = irfft_matrices(n, have, self.device());
            let re = x.narrow(0, 0, 1).matmul_t(&cos);
            let y = if parts == 2 { &re + &x.narrow(0, 1, 1).matmul_t(&sin) } else { re };
            return y.permute(&inverse_axes);
        }
        let n = length.unwrap_or(have);
        if n < have {
            x = x.narrow(-1, 0, n);
        } else if n > have {
            let mut pads = vec![(0, 0); r];
            pads[r - 1] = (0, n - have);
            x = x.pad(&pads);
        }
        let bins = if onesided { n / 2 + 1 } else { n };
        let (cos, sin) = dft_matrices(n, bins, inverse, self.device());
        let re = x.narrow(0, 0, 1);
        let (yr, yi) = if parts == 2 {
            let im = x.narrow(0, 1, 1);
            (&re.matmul_t(&cos) + &im.matmul_t(&sin), &im.matmul_t(&cos) - &re.matmul_t(&sin))
        } else {
            (re.matmul_t(&cos), re.matmul_t(&sin).neg())
        };
        // Back to the order of the input, with the parts last.
        Tensor::cat(&[&yr, &yi], 0).permute(&inverse_axes)
    }

    /// Short-time Fourier transform of real signals `[batch, len]`: frames of `frame` samples
    /// every `step`, each multiplied by `window` if given, as `[batch, frames, bins, 2]`. No
    /// padding is added; `onesided` keeps `frame / 2 + 1` bins.
    pub fn stft(&self, frame: usize, step: usize, window: Option<&Tensor>, onesided: bool) -> Tensor {
        let &[batch, len] = self.shape() else {
            panic!("stft needs [batch, len], got {:?}", self.shape())
        };
        assert!(frame <= len, "frame of {frame} on {len} samples");
        if self.dtype() != DType::F32 {
            return self.as_float(|x| x.stft(frame, step, window, onesided));
        }
        let count = (len - frame) / step + 1;
        let frames = self.reshape(&[batch, 1, len]).windows_nd(&[frame], &[step], &[1]);
        // One product with `[real; imaginary]` rows that already carry the window.
        let bins = if onesided { frame / 2 + 1 } else { frame };
        let (cos, sin) = dft_matrices(frame, bins, false, self.device());
        let mut basis = Tensor::cat(&[&cos, &sin.neg()], 0);
        if let Some(w) = window {
            basis = &basis * &w.to_dtype(DType::F32);
        }
        let y = frames.reshape(&[batch * count, frame]).matmul_t(&basis);
        y.reshape(&[batch, count, 2, bins]).permute(&[0, 1, 3, 2])
    }

    /// Hann window of `n` samples. `periodic` drops the last sample of the symmetric window of
    /// `n + 1`, as spectral analysis wants.
    pub fn hann_window(n: usize, periodic: bool, device: &Device) -> Tensor {
        Tensor::cosine_window(n, periodic, &[0.5, -0.5], device)
    }
    /// Hamming window with PyTorch's coefficients 0.54 and 0.46.
    pub fn hamming_window(n: usize, periodic: bool, device: &Device) -> Tensor {
        Tensor::cosine_window(n, periodic, &[0.54, -0.46], device)
    }
    pub fn blackman_window(n: usize, periodic: bool, device: &Device) -> Tensor {
        Tensor::cosine_window(n, periodic, &[0.42, -0.5, 0.08], device)
    }
    /// The generalized cosine window `sum_k a[k] cos(2 pi k i / N)`, with `N` = `n` if periodic,
    /// else `n - 1`: Hann is `[0.5, -0.5]`.
    pub fn cosine_window(n: usize, periodic: bool, a: &[f64], device: &Device) -> Tensor {
        let span = if periodic { n } else { n.saturating_sub(1) }.max(1) as f64;
        let w = (0..n)
            .map(|i| {
                let t = TAU * i as f64 / span;
                a.iter().enumerate().map(|(k, c)| c * (k as f64 * t).cos()).sum::<f64>() as f32
            })
            .collect();
        Tensor::from_vec(w, &[n], device)
    }
}

/// `[n, bins]` matrices of the inverse of a one-sided spectrum: every frequency but 0 and `n / 2`
/// stands for itself and its mirror, so it counts twice; imaginary parts enter with `-sin`.
fn irfft_matrices(n: usize, bins: usize, device: &Device) -> (Tensor, Tensor) {
    let m = cached((true, n, bins, false), || irfft_values(n, bins));
    (Tensor::from_vec(m.0.clone(), &[n, bins], device), Tensor::from_vec(m.1.clone(), &[n, bins], device))
}

type Pair = Arc<(Vec<f32>, Vec<f32>)>;

/// Matrices already built, by (irfft, n, bins, inverse): their sines and cosines in `f64` cost
/// more than the product that uses them.
fn cached(key: (bool, usize, usize, bool), build: impl FnOnce() -> (Vec<f32>, Vec<f32>)) -> Pair {
    static CACHE: std::sync::Mutex<BTreeMap<(bool, usize, usize, bool), Pair>> = std::sync::Mutex::new(BTreeMap::new());
    if let Some(m) = CACHE.lock().unwrap().get(&key) {
        return m.clone();
    }
    let m = Arc::new(build());
    let mut cache = CACHE.lock().unwrap();
    // A bound, for programs that see many sizes: the cache is only an optimization.
    if cache.values().map(|m| m.0.len()).sum::<usize>() > 1 << 24 {
        cache.clear();
    }
    cache.insert(key, m.clone());
    m
}

fn irfft_values(n: usize, bins: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cos = Vec::with_capacity(n * bins);
    let mut sin = Vec::with_capacity(n * bins);
    for j in 0..n {
        for k in 0..bins {
            // 0 and, for even n, n / 2 have no mirror; past n / 2 there is nothing.
            let w = match k {
                0 => 1.0,
                k if 2 * k < n => 2.0,
                k if 2 * k == n => 1.0,
                _ => 0.0,
            } / n as f64;
            let t = TAU * ((k * j) % n) as f64 / n as f64;
            cos.push((t.cos() * w) as f32);
            sin.push((-t.sin() * w) as f32);
        }
    }
    (cos, sin)
}

/// `[bins, n]` cosines and sines of `2 pi k j / n`, divided by `n` for the inverse, whose sines
/// change sign.
fn dft_matrices(n: usize, bins: usize, inverse: bool, device: &Device) -> (Tensor, Tensor) {
    let m = cached((false, n, bins, inverse), || dft_values(n, bins, inverse));
    (Tensor::from_vec(m.0.clone(), &[bins, n], device), Tensor::from_vec(m.1.clone(), &[bins, n], device))
}

fn dft_values(n: usize, bins: usize, inverse: bool) -> (Vec<f32>, Vec<f32>) {
    let mut cos = Vec::with_capacity(bins * n);
    let mut sin = Vec::with_capacity(bins * n);
    let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
    for k in 0..bins {
        for j in 0..n {
            // Reduced first, so that large products keep their precision.
            let t = TAU * ((k * j) % n) as f64 / n as f64;
            cos.push((t.cos() * scale) as f32);
            sin.push((t.sin() * scale * if inverse { -1.0 } else { 1.0 }) as f32);
        }
    }
    (cos, sin)
}
