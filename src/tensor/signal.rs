//! Discrete Fourier transforms and window functions.
//!
//! Complex tensors have a last axis of 2, real and imaginary part; real ones a last axis of 1, as
//! in ONNX. Every length takes `O(n log n)`: those with prime factors up to 13 go straight to
//! `backend/fft.rs`, and the others through a convolution of a length that does. Short lengths with
//! a large prime factor multiply by a matrix of cosines and sines. So do all up to `MATRIX` on
//! devices without kernels (WebGL), which leave the longer ones to the CPU.

use super::*;
use crate::backend::fft::{self, Kind, Transform};
use std::f64::consts::TAU;

/// Lengths up to which a matrix is as good as [`Tensor::chirp`].
const SHORT: usize = 64;
/// The longest transform by a matrix, which has `4 n^2` elements: 16 MiB.
const MATRIX: usize = 1024;

/// The frames of a short-time Fourier transform, for [`Tensor::stft_with`] and [`Tensor::istft`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stft {
    /// Samples of a frame, and points of its transform.
    pub frame: usize,
    /// Samples from one frame to the next.
    pub step: usize,
    /// Length of the window. A shorter one than `frame` goes in its middle, among zeros.
    pub window: usize,
    /// Frame `t` is centred on sample `t * step`, with the signal reflected at both ends.
    pub center: bool,
    /// Only the first `frame / 2 + 1` frequencies, which determine the others.
    pub onesided: bool,
}

impl Stft {
    /// PyTorch's defaults: a step of a quarter of a frame, a window as long as it, centred and
    /// one-sided.
    pub fn new(frame: usize) -> Stft {
        Stft {
            frame,
            step: (frame / 4).max(1),
            window: frame,
            center: true,
            onesided: true,
        }
    }
    fn bins(&self) -> usize {
        if self.onesided {
            self.frame / 2 + 1
        } else {
            self.frame
        }
    }
    /// The window over a whole frame, in the type of `x`. `None` if all of it is 1.
    fn whole_window(&self, window: Option<&Tensor>, x: &Tensor) -> Option<Tensor> {
        let &Stft {
            frame,
            step,
            window: len,
            ..
        } = self;
        assert!(step > 0 && len > 0 && len <= frame, "{self:?}");
        if window.is_none() && len == frame {
            return None;
        }
        let ones = || Tensor::ones(&[len], x.device());
        let w = window.cloned().unwrap_or_else(ones).to_dtype(x.dtype());
        assert_eq!(w.shape(), [len], "the window of {self:?}");
        let before = (frame - len) / 2;
        Some(w.pad(&[(before, frame - len - before)]))
    }
}

impl Tensor {
    /// The DFT along `axis` of a tensor whose last axis holds 1 (real) or 2 (complex) parts, as
    /// ONNX `DFT`. `length` zero-pads or cuts the signal first. `onesided` keeps the first
    /// `n / 2 + 1` frequencies, which are all there is for a real signal. `inverse` divides by `n`.
    ///
    /// `inverse` and `onesided` take those frequencies and return the real signal of `length`
    /// samples, by default `2 (bins - 1)`: PyTorch's `irfft`.
    pub fn dft(&self, axis: isize, length: Option<usize>, inverse: bool, onesided: bool) -> Tensor {
        if self.dtype() != self.float_lane() {
            return self.as_float(|x| x.dft(axis, length, inverse, onesided));
        }
        let r = self.rank();
        assert!(
            r >= 2 && matches!(self.shape()[r - 1], 1 | 2),
            "dft needs a last axis of 1 or 2, got {:?}",
            self.shape()
        );
        let parts = self.shape()[r - 1];
        let d = self.axis(axis);
        assert!(
            d < r - 1,
            "dft along the axis of parts of {:?}",
            self.shape()
        );
        // The signal next to its parts, and all others in one axis.
        let mut axes: Vec<usize> = (0..r - 1).filter(|&a| a != d).collect();
        axes.extend([d, r - 1]);
        let moved = self.permute(&axes);
        let have = self.shape()[d];
        let count = numel(&moved.shape()[..r - 2]);
        let x = moved.reshape(&[count, have, parts]);
        let half = inverse && onesided;
        let n = length.unwrap_or(if half {
            2 * have.saturating_sub(1)
        } else {
            have
        });
        assert!(n > 0, "dft of no samples: {:?}", self.shape());

        let take = if half { n / 2 + 1 } else { n };
        let x = if have > take { x.narrow(1, 0, take) } else { x };
        // A pad of nothing still copies.
        let x = if have < take {
            x.pad(&[(0, 0), (0, take - have), (0, 0)])
        } else {
            x
        };
        let complex = || {
            if parts == 2 {
                x.clone()
            } else {
                x.pad(&[(0, 0), (0, 0), (0, 1)])
            }
        };
        let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
        let y = if half {
            complex().real_from_half(n, scale).unsqueeze(-1)
        } else if onesided && parts == 1 {
            x.squeeze(&[-1]).half_from_real(scale)
        } else {
            let y = complex().complex_dft(inverse, scale);
            if onesided {
                y.narrow(1, 0, n / 2 + 1)
            } else {
                y
            }
        };

        let mut shape = moved.shape()[..r - 2].to_vec();
        shape.extend(&y.shape()[1..]);
        let mut back = vec![0; r];
        axes.iter().enumerate().for_each(|(i, &a)| back[a] = i);
        y.reshape(&shape).permute(&back)
    }

    /// [`Tensor::dft`] along several axes: `torch.fft.fftn` and its relatives. `lengths` has one for each
    /// axis. With `onesided` only the last of `axes` is cut in half, or, with `inverse`, is the one that
    /// becomes real again.
    pub fn dft_axes(&self, axes: &[isize], lengths: Option<&[usize]>, inverse: bool, onesided: bool) -> Tensor {
        assert!(!axes.is_empty() && lengths.is_none_or(|l| l.len() == axes.len()), "dft over {axes:?} with {lengths:?}");
        let axes: Vec<isize> = axes.iter().map(|&a| self.axis(a) as isize).collect();
        let last = axes.len() - 1;
        let one = |x: Tensor, i: usize| x.dft(axes[i], lengths.map(|l| l[i]), inverse, onesided && i == last);
        // The real side comes first going, and last coming back.
        if inverse { (0..=last).fold(self.clone(), one) } else { (0..=last).rev().fold(self.clone(), one) }
    }
    /// The real transform of a signal that is its own mirrored conjugate, given by its first half `[.., 2]`:
    /// `torch.fft.hfft`, `length` samples along `axis`, by default `2 (bins - 1)`.
    pub fn hfft(&self, axis: isize, length: Option<usize>) -> Tensor {
        let n = length.unwrap_or_else(|| 2 * self.shape()[self.axis(axis)].saturating_sub(1));
        self.conjugate().dft(axis, Some(n), true, true).mul_f64(n as f64)
    }
    /// The inverse of [`Tensor::hfft`]: from a real signal `[.., 1]`, the first half of a complex one.
    pub fn ihfft(&self, axis: isize, length: Option<usize>) -> Tensor {
        let n = length.unwrap_or_else(|| self.shape()[self.axis(axis)]);
        self.dft(axis, Some(n), false, true).conjugate().mul_f64(1.0 / n as f64)
    }
    fn conjugate(&self) -> Tensor {
        assert_eq!(self.shape().last(), Some(&2), "complex numbers are [.., 2], got {:?}", self.shape());
        Tensor::cat(&[&self.narrow(-1, 0, 1), &self.narrow(-1, 1, 1).neg()], -1)
    }
    /// The frequencies of a DFT along `axes` with 0 in the middle, instead of first.
    pub fn fftshift(&self, axes: &[isize]) -> Tensor {
        let half: Vec<isize> = axes.iter().map(|&a| (self.shape()[self.axis(a)] / 2) as isize).collect();
        self.roll(&half, axes)
    }
    /// Undoes [`Tensor::fftshift`].
    pub fn ifftshift(&self, axes: &[isize]) -> Tensor {
        let half: Vec<isize> = axes.iter().map(|&a| -((self.shape()[self.axis(a)] / 2) as isize)).collect();
        self.roll(&half, axes)
    }

    /// Short-time Fourier transform of real signals `[batch, len]`: frames of `frame` samples
    /// every `step`, each multiplied by `window` if given, as `[batch, frames, bins, 2]`. No
    /// padding is added; `onesided` keeps `frame / 2 + 1` bins. [`Tensor::stft_with`] has more
    /// options.
    pub fn stft(
        &self,
        frame: usize,
        step: usize,
        window: Option<&Tensor>,
        onesided: bool,
    ) -> Tensor {
        let s = Stft {
            frame,
            step,
            window: frame,
            center: false,
            onesided,
        };
        self.stft_with(window, &s)
    }

    /// Short-time Fourier transform of real signals `[batch, len]`, as `[batch, frames, bins, 2]`.
    /// Like `torch.stft`, except for the order of frames and bins.
    pub fn stft_with(&self, window: Option<&Tensor>, s: &Stft) -> Tensor {
        let &[batch, len] = self.shape() else {
            panic!("stft needs [batch, len], got {:?}", self.shape())
        };
        if self.dtype() != self.float_lane() {
            return self.as_float(|x| x.stft_with(window, s));
        }
        let half = if s.center { s.frame / 2 } else { 0 };
        assert!(
            len > half && len + 2 * half >= s.frame,
            "{s:?} on {len} samples"
        );
        let window = s.whole_window(window, self);
        let x = if half > 0 {
            self.pad_mode(&[(0, 0), (half, half)], PadMode::Reflect)
        } else {
            self.clone()
        };
        let len = len + 2 * half;
        let count = (len - s.frame) / s.step + 1;
        let frames = x
            .reshape(&[batch, 1, len])
            .windows_nd(&[s.frame], &[s.step], &[1]);
        let mut frames = frames.reshape(&[batch * count, s.frame]);
        if let Some(w) = &window {
            frames = &frames * w;
        }
        let y = if s.onesided {
            frames.half_from_real(1.0)
        } else {
            frames
                .unsqueeze(-1)
                .pad(&[(0, 0), (0, 0), (0, 1)])
                .complex_dft(false, 1.0)
        };
        y.reshape(&[batch, count, s.bins(), 2])
    }

    /// The signals `[batch, len]` whose [`Tensor::stft_with`] is `self`, `[batch, frames, bins, 2]`,
    /// from the same window and options: frames are transformed back, multiplied by the window
    /// again, added where they overlap and divided by the sum of the squares of the windows there.
    /// If no signal has that transform, the one whose transform is closest. As `torch.istft`.
    ///
    /// `len` cuts the result, or fills it with zeros past the last frame. Without it, the result
    /// ends with the last frame, or at its centre if they are centred. Panics where no window
    /// reaches a sample, which nothing can then recover.
    pub fn istft(&self, window: Option<&Tensor>, s: &Stft, len: Option<usize>) -> Tensor {
        let &[batch, count, bins, 2] = self.shape() else {
            panic!(
                "istft needs [batch, frames, bins, 2], got {:?}",
                self.shape()
            )
        };
        if self.dtype() != self.float_lane() {
            return self.as_float(|x| x.istft(window, s, len));
        }
        assert!(
            bins == s.bins() && count > 0,
            "istft of {:?} with {s:?}",
            self.shape()
        );
        let window = s.whole_window(window, self);
        let spectrum = self
            .reshape(&[batch * count, bins, 2])
            .narrow(1, 0, s.frame / 2 + 1);
        let mut frames = spectrum.real_from_half(s.frame, 1.0 / s.frame as f64);
        let whole = s.frame + (count - 1) * s.step;
        let start = if s.center { s.frame / 2 } else { 0 };
        let end = len.map_or(whole - start, |l| start + l);
        assert!(end > start, "{s:?} leaves no sample of {count} frames");
        let used = end.min(whole) - start;
        let kept = (start, used);
        if let Some(y) = overlap::overlap_add(&frames, window.as_ref(), batch, count, s.step, kept) {
            return if end - start > used {
                y.pad(&[(0, 0), (0, end - start - used)])
            } else {
                y
            };
        }
        let mut square = Tensor::ones(&[s.frame], self.device()).to_dtype(self.dtype());
        if let Some(w) = &window {
            frames = &frames * w;
            square = w.square();
        }
        let add = |x: Tensor, n: usize| {
            let x = x.reshape(&[n, count, s.frame]).transpose(1, 2);
            x.fold(&[whole], &[s.frame], &[s.step], &[(0, 0)], &[1])
                .reshape(&[n, whole])
        };
        let weight = add(square.expand(&[count, s.frame]), 1).narrow(1, start, used);
        // Reading it back would break this in browsers; there, the result has infinities instead.
        if cfg!(not(target_arch = "wasm32")) {
            let least = weight.detach().min().item();
            assert!(least > 1e-11, "no window reaches some samples: {s:?}");
        }
        let y = &add(frames, batch).narrow(1, start, used) / &weight;
        y.pad(&[(0, 0), (0, end - start - used)])
    }

    /// The samples of the frequencies of a DFT of `n` points taken every `1 / rate`, in its
    /// order: `0, 1, .. , -2, -1` times `rate / n`. As `torch.fft.fftfreq`.
    pub fn dft_frequencies(n: usize, rate: f32, device: &Device) -> Tensor {
        let at = |k: usize| {
            if 2 * k < n {
                k as f64
            } else {
                k as f64 - n as f64
            }
        };
        let v = (0..n)
            .map(|k| (at(k) * rate as f64 / n as f64) as f32)
            .collect();
        Tensor::from_vec(v, &[n], device)
    }

    // ---- the three transforms, on `F32` or `F64`, none of which divides by `n` ----

    /// Complex signals `[count, n, 2]` to their frequencies, or back, times `scale`.
    fn complex_dft(&self, inverse: bool, scale: f64) -> Tensor {
        let &[count, n, 2] = self.shape() else {
            unreachable!()
        };
        let t = Transform {
            kind: Kind::Complex { inverse },
            n,
            count,
            scale,
        };
        let y = self.fourier(&t, &[count, n, 2]).unwrap_or_else(|| {
            // A smooth length only gets here on a device without kernels.
            let two = Transform {
                n: 2,
                count: 1,
                ..t
            };
            let kernels = || {
                Tensor::zeros(&[1, 2, 2], self.device())
                    .fourier(&two, &[1, 2, 2])
                    .is_some()
            };
            no_grad(|| {
                let rough = n > SHORT && !fft::is_smooth(n);
                if let Some(y) = rough.then(|| self.chirp_at_once(inverse, scale)).flatten() {
                    y
                } else if rough && kernels() {
                    self.chirp(inverse, scale)
                } else if n > MATRIX {
                    let x = self.detach().to_device(&Device::cpu());
                    x.complex_dft(inverse, scale).to_device(self.device())
                } else {
                    self.matrix_dft(inverse, scale)
                }
            })
        });
        // The adjoint of a DFT is the one in the other direction.
        self.twice(&y, &[self], move |_, _, g| {
            vec![Some(g.complex_dft(!inverse, scale))]
        })
    }

    /// Real signals `[count, n]` to their frequencies `[count, n / 2 + 1, 2]`.
    fn half_from_real(&self, scale: f64) -> Tensor {
        let &[count, n] = self.shape() else {
            unreachable!()
        };
        let bins = n / 2 + 1;
        let t = Transform {
            kind: Kind::Real,
            n,
            count,
            scale,
        };
        let y = self.fourier(&t, &[count, bins, 2]).unwrap_or_else(|| {
            let x = self.detach().unsqueeze(-1).pad(&[(0, 0), (0, 0), (0, 1)]);
            x.complex_dft(false, scale).narrow(1, 0, bins)
        });
        self.twice(&y, &[self], move |_, _, g| {
            // `real_from_half` counts twice all frequencies but the first and the last.
            vec![Some((g * &twins(n, 0.5, g)).real_from_half(n, scale))]
        })
    }

    /// The frequencies `[count, n / 2 + 1, 2]` of real signals to those, `[count, n]`.
    fn real_from_half(&self, n: usize, scale: f64) -> Tensor {
        let count = self.shape()[0];
        let t = Transform {
            kind: Kind::Half,
            n,
            count,
            scale,
        };
        let y = self.fourier(&t, &[count, n]).unwrap_or_else(|| {
            // The real part of the sum of all frequencies, each of which stands for its twin.
            let x = &self.detach() * &twins(n, 2.0, self);
            let x = x.pad(&[(0, 0), (0, n - (n / 2 + 1)), (0, 0)]);
            x.complex_dft(true, scale).narrow(2, 0, 1).squeeze(&[-1])
        });
        self.twice(&y, &[self], move |_, _, g| {
            vec![Some(&g.half_from_real(scale) * &twins(n, 2.0, g))]
        })
    }

    /// A transform by `backend/fft.rs`, not recorded, or `None`.
    fn fourier(&self, t: &Transform, shape: &[usize]) -> Option<Tensor> {
        if !fft::is_smooth(t.n) || (!matches!(t.kind, Kind::Complex { .. }) && t.n % 2 == 1) {
            return None;
        }
        if t.count == 0 {
            return Some(Tensor::zeros(shape, self.device()).to_dtype(self.dtype()));
        }
        let buf = fft::run(
            &*self.device().0,
            &self.0.buf,
            self.dtype() == DType::F64,
            t,
        )?;
        Some(Tensor::typed_leaf(
            self.device(),
            buf,
            shape.to_vec(),
            self.dtype(),
            false,
        ))
    }

    /// [`Tensor::chirp`] in one operation of the device, if it has it.
    fn chirp_at_once(&self, inverse: bool, scale: f64) -> Option<Tensor> {
        let &[count, n, 2] = self.shape() else {
            unreachable!()
        };
        if count == 0 {
            return None;
        }
        let wide = self.dtype() == DType::F64;
        let h = (2 * n - 1).next_power_of_two();
        let tables = || {
            let t = chirp_tables(n, h, inverse);
            [&t.0[..], &t.1].concat()
        };
        let buf = fft::chirp(&*self.device().0, &self.0.buf, wide, [n, h, count], inverse, scale, &tables)?;
        Some(Tensor::typed_leaf(self.device(), buf, vec![count, n, 2], self.dtype(), false))
    }

    /// [`Tensor::complex_dft`] of any length, by Bluestein's algorithm. `j k` is
    /// `(j^2 + k^2 - (k - j)^2) / 2`, so the transform is a convolution with
    /// `exp(pi i j^2 / n)`, between two products with its conjugate.
    fn chirp(&self, inverse: bool, scale: f64) -> Tensor {
        let &[_, n, 2] = self.shape() else {
            unreachable!()
        };
        let m = smooth_from(2 * n - 1);
        let tables = chirp_tables(n, m, inverse);
        let chirp = self.constants(&tables.0, &[1, n, 2]);
        let filter = self.constants(&tables.1, &[1, m, 2]);
        let x = self
            .detach()
            .times_complex(&chirp)
            .pad(&[(0, 0), (0, m - n), (0, 0)]);
        let y = x
            .complex_dft(false, 1.0)
            .times_complex(&filter)
            .complex_dft(true, scale / m as f64);
        y.narrow(1, 0, n).times_complex(&chirp)
    }

    /// The product of complex numbers, which are the last axis.
    fn times_complex(&self, b: &Tensor) -> Tensor {
        let part = |x: &Tensor, i: usize| x.narrow(-1, i, 1);
        let (ar, ai, br, bi) = (part(self, 0), part(self, 1), part(b, 0), part(b, 1));
        let (re, im) = (&(&ar * &br) - &(&ai * &bi), &(&ar * &bi) + &(&ai * &br));
        Tensor::cat(&[&re, &im], -1)
    }

    /// [`Tensor::complex_dft`] as a product with the matrix of its definition, `O(n^2)`.
    fn matrix_dft(&self, inverse: bool, scale: f64) -> Tensor {
        let &[count, n, 2] = self.shape() else {
            unreachable!()
        };
        // [re, im] times [[cos, sin], [-sin, cos]], of angles that `inverse` makes positive.
        let mut m = vec![0.0; 4 * n * n];
        for j in 0..n {
            for k in 0..n {
                let (c, s) = fft::root(j * k, n);
                let (c, s) = (c * scale, if inverse { -s } else { s } * scale);
                let at = |i: usize, l: usize| i * 2 * n + l;
                m[at(2 * j, 2 * k)] = c;
                m[at(2 * j, 2 * k + 1)] = s;
                m[at(2 * j + 1, 2 * k)] = -s;
                m[at(2 * j + 1, 2 * k + 1)] = c;
            }
        }
        let y = self
            .detach()
            .reshape(&[count, 2 * n])
            .matmul(&self.constants(&m, &[2 * n, 2 * n]));
        y.reshape(&[count, n, 2])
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
    /// Blackman window with the coefficients 0.42, 0.5 and 0.08.
    pub fn blackman_window(n: usize, periodic: bool, device: &Device) -> Tensor {
        Tensor::cosine_window(n, periodic, &[0.42, -0.5, 0.08], device)
    }
    /// The triangle from 0 to 1 and back.
    pub fn bartlett_window(n: usize, periodic: bool, device: &Device) -> Tensor {
        Tensor::window(n, periodic, |x| 1.0 - x.abs(), device)
    }
    /// The window of Kaiser, narrower the larger `beta` is; PyTorch's default is 12.
    pub fn kaiser_window(n: usize, periodic: bool, beta: f64, device: &Device) -> Tensor {
        let top = super::special::bessel(0, beta);
        let at = |x: f64| super::special::bessel(0, beta * libm::sqrt((1.0 - x * x).max(0.0))) / top;
        Tensor::window(n, periodic, at, device)
    }
    /// `f` from -1 to 1. A window of one sample is 1.
    fn window(n: usize, periodic: bool, f: impl Fn(f64) -> f64, device: &Device) -> Tensor {
        let span = if periodic { n } else { n.saturating_sub(1) }.max(1) as f64;
        let at = |i: usize| if n == 1 { 1.0 } else { f(2.0 * i as f64 / span - 1.0) as f32 };
        Tensor::from_vec((0..n).map(at).collect(), &[n], device)
    }
    /// The generalized cosine window `sum_k a[k] cos(2 pi k i / N)`, with `N` = `n` if periodic,
    /// else `n - 1`: Hann is `[0.5, -0.5]`. A window of one sample is 1, as in PyTorch and SciPy.
    pub fn cosine_window(n: usize, periodic: bool, a: &[f64], device: &Device) -> Tensor {
        if n == 1 {
            return Tensor::ones(&[1], device);
        }
        let span = if periodic { n } else { n.saturating_sub(1) }.max(1) as f64;
        let w = (0..n)
            .map(|i| {
                let t = TAU * i as f64 / span;
                a.iter()
                    .enumerate()
                    .map(|(k, c)| c * (k as f64 * t).cos())
                    .sum::<f64>() as f32
            })
            .collect();
        Tensor::from_vec(w, &[n], device)
    }
}

/// `[n / 2 + 1, 1]`: `v` for the frequencies of a real signal of `n` samples that stand for another
/// one too, 1 for the others.
fn twins(n: usize, v: f64, like: &Tensor) -> Tensor {
    let w: Vec<f64> = (0..n / 2 + 1)
        .map(|k| if k == 0 || 2 * k == n { 1.0 } else { v })
        .collect();
    like.constants(&w, &[w.len(), 1])
}

/// For a transform of `n` points through ones of `m`: the chirp, and the transform of what it is
/// convolved with. The last ones are kept, since they cost more than the transforms.
fn chirp_tables(n: usize, m: usize, inverse: bool) -> Arc<(Vec<f64>, Vec<f64>)> {
    type Kept = Vec<((usize, usize, bool), Arc<(Vec<f64>, Vec<f64>)>)>;
    static KEPT: std::sync::Mutex<Kept> = std::sync::Mutex::new(Vec::new());
    let key = (n, m, inverse);
    if let Some((_, t)) = KEPT.lock().unwrap().iter().find(|t| t.0 == key) {
        return t.clone();
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut chirp = Vec::with_capacity(2 * n);
    let mut around = vec![0.0; 2 * m];
    for j in 0..n {
        // `j^2` modulo `2 n`, which keeps all digits of the angle.
        let square = (j as u128 * j as u128) % (2 * n as u128);
        let (s, c) = (sign * TAU * square as f64 / (2 * n) as f64).sin_cos();
        chirp.extend([c, s]);
        for at in [j, (m - j) % m] {
            (around[2 * at], around[2 * at + 1]) = (c, -s);
        }
    }
    let filter = Tensor::from_f64(around, &[1, m, 2], &Device::cpu()).complex_dft(false, 1.0);
    let t = Arc::new((chirp, filter.to_vec_f64()));
    let mut kept = KEPT.lock().unwrap();
    if kept.len() == 8 {
        kept.remove(0);
    }
    kept.push((key, t.clone()));
    t
}

/// The first length from `n` on that is a power of 2 times 1, 3, 5, 9 or 15.
fn smooth_from(n: usize) -> usize {
    let up = |odd: usize| odd * n.div_ceil(odd).next_power_of_two();
    [1, 3, 5, 9, 15].map(up).into_iter().min().unwrap()
}
