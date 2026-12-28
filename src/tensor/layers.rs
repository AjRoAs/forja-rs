//! What the layers of [`crate::nn`] need beyond convolutions and norms: adaptive and Lp pooling,
//! pixel shuffling, local response normalization and distances between vectors. All of it is
//! composed from basic operations, with PyTorch's definitions.

use super::*;
use crate::backend::Taps;
use crate::PoolOptions;

impl Tensor {
    /// Averages each spatial axis of `[n, c, *size]` down (or up) to `output` positions, as
    /// PyTorch's `adaptive_avg_pool1d` to `3d`: position `i` of `o` averages inputs
    /// `floor(i * size / o)..ceil((i + 1) * size / o)`.
    pub fn adaptive_avg_pool(&self, output: &[usize]) -> Tensor {
        let r = output.len();
        assert!(
            (1..=3).contains(&r) && self.rank() == r + 2,
            "adaptive_avg_pool to {output:?} of {:?}",
            self.shape()
        );
        self.as_float(|x| {
            assert!(!x.shape()[2..].contains(&0), "adaptive_avg_pool of an empty axis");
            // Vulkan has a launch for whole blocks.
            let whole = r == 2 && x.device().id().starts_with("gpu");
            if output.iter().all(|&o| o == 1) && !whole {
                let (n, c) = (x.shape()[0], x.shape()[1]);
                // The last axis at the end, on what little is left: a work item for each of its lines
                // would read far from the others, which integrated GPUs pay with several times the time.
                let last = x.shape()[x.rank() - 1];
                // Sums of long lines share each one among several items. That takes a tenth less time than
                // the two passes on a Radeon 880M, and 3 % less on an RTX 5060 Ti for what is not in its
                // cache; there it takes up to 1.4 times as long for the rest.
                let id = x.device().id();
                let rtx = ["cuda", "opencl"].iter().any(|api| id.starts_with(api));
                let whole = if id.starts_with("hip") || rtx && x.len() > 1 << 24 && n * c >= 256 {
                    x.reshape(&[n, c, numel(&x.shape()[2..])]).mean_axis(-1)
                } else {
                    let line = x.reshape(&[n, c, numel(&x.shape()[2..x.rank() - 1]), last]).mean_axis(2);
                    line.mean_axis(-1)
                };
                return whole.reshape(&[&[n, c][..], output].concat());
            }
            if let Some(y) = x.averaged(output) {
                return y;
            }
            let mut y = x.clone();
            for (d, &o) in output.iter().enumerate() {
                let axis = 2 + d as isize;
                let size = y.shape()[2 + d];
                assert!(size > 0 && o > 0, "adaptive_avg_pool of an empty axis");
                if size == o {
                    continue;
                }
                let mut weights = vec![0.0f64; o * size];
                for i in 0..o {
                    let (start, end) = (i * size / o, ((i + 1) * size).div_ceil(o));
                    weights[i * size + start..i * size + end].fill(1.0 / (end - start) as f64);
                }
                let weights = Tensor::from_f64(weights, &[o, size], y.device()).to_dtype(y.dtype());
                y = y.transpose(axis, -1).matmul_t(&weights).transpose(axis, -1);
            }
            y
        })
    }

    /// [`Tensor::adaptive_avg_pool`] where the backend resamples.
    fn averaged(&self, output: &[usize]) -> Option<Tensor> {
        let taps = |d: usize| {
            let (size, o) = (self.shape()[2 + d], output[d]);
            let lists: Vec<Vec<(usize, f64)>> = (0..o)
                .map(|i| {
                    let (start, end) = (i * size / o, ((i + 1) * size).div_ceil(o));
                    (start..end).map(|at| (at, 1.0 / (end - start) as f64)).collect()
                })
                .collect();
            Taps::new(size, &lists)
        };
        self.by_axes(output.len(), taps, 1.0)
    }

    /// Resamples the `r` last axes with the taps of each one, the last two in one pass, times
    /// `factor`.
    pub(super) fn by_axes(&self, r: usize, taps: impl Fn(usize) -> Taps, factor: f32) -> Option<Tensor> {
        let first = self.rank() - r;
        match r {
            1 => self.resampled(first, vec![taps(0)], factor),
            2 => self.resampled(first, vec![taps(0), taps(1)], factor),
            _ => self.resampled(first + 1, vec![taps(1), taps(2)], factor)?.resampled(first, vec![taps(0)], 1.0),
        }
    }

    /// `(sum x^p)^(1/p)` over the windows of `o`, as `torch.nn.functional.lp_pool1d` and `2d`
    /// (which take no padding or dilation).
    pub fn lp_pool(&self, p: f32, o: &PoolOptions) -> Tensor {
        assert!(p > 0.0, "lp_pool with p = {p}");
        self.as_float(|x| {
            let powers = if p == 2.0 { x.square() } else { x.powf(p) };
            let window = o.kernel.iter().product::<usize>() as f64;
            // A lone kernel size applies to every spatial axis.
            let window = if o.kernel.len() == 1 {
                (o.kernel[0] as f64).powi(x.rank() as i32 - 2)
            } else {
                window
            };
            let sum = powers.avg_pool(o).mul_f64(window);
            if p == 2.0 {
                sum.sqrt()
            } else {
                sum.powf(1.0 / p)
            }
        })
    }

    /// `[n, c * r * r, h, w]` to `[n, c, h * r, w * r]`, as PyTorch's `pixel_shuffle`.
    pub fn pixel_shuffle(&self, r: usize) -> Tensor {
        let &[n, c, h, w] = self.shape() else {
            panic!("pixel_shuffle of {:?}", self.shape())
        };
        assert!(
            r > 0 && c % (r * r) == 0,
            "{c} channels do not split by {r} x {r}"
        );
        let c = c / (r * r);
        self.reshape(&[n, c, r, r, h, w])
            .permute(&[0, 1, 4, 2, 5, 3])
            .reshape(&[n, c, h * r, w * r])
    }

    /// The inverse of [`Tensor::pixel_shuffle`]: `[n, c, h * r, w * r]` to `[n, c * r * r, h, w]`.
    pub fn pixel_unshuffle(&self, r: usize) -> Tensor {
        let &[n, c, h, w] = self.shape() else {
            panic!("pixel_unshuffle of {:?}", self.shape())
        };
        assert!(
            r > 0 && h % r == 0 && w % r == 0,
            "{h} x {w} does not split by {r}"
        );
        let (h, w) = (h / r, w / r);
        self.reshape(&[n, c, h, r, w, r])
            .permute(&[0, 1, 3, 5, 2, 4])
            .reshape(&[n, c * r * r, h, w])
    }

    /// Divides each value by `(k + alpha / size * sum x^2)^beta` over `size` neighbouring
    /// channels (axis 1), as PyTorch's `LocalResponseNorm`. With an even `size` the window has one
    /// channel more before than after, which is where Burn differs.
    pub fn local_response_norm(&self, size: usize, alpha: f32, beta: f32, k: f32) -> Tensor {
        assert!(
            self.rank() >= 2 && size > 0,
            "local_response_norm of {:?}",
            self.shape()
        );
        self.as_float(|x| {
            let channels = x.shape()[1];
            let mut pads = vec![(0, 0); x.rank()];
            pads[1] = (size / 2, (size - 1) / 2);
            let squares = x.square().pad(&pads);
            let mut sum = squares.narrow(1, 0, channels);
            for i in 1..size {
                sum = &sum + &squares.narrow(1, i, channels);
            }
            let below = sum.mul_f64(f64::from(alpha) / size as f64) + k;
            x / &below.powf(beta)
        })
    }

    /// Cosine of the angle between the vectors along `axis`, which is dropped, as
    /// `torch.nn.functional.cosine_similarity`: each norm is taken as at least `eps`.
    pub fn cosine_similarity(&self, rhs: &Tensor, axis: isize, eps: f32) -> Tensor {
        let last = self.axis(axis) + 1 == self.rank();
        if last && self.shape() == rhs.shape() {
            let guard = paired::Guard::Norm(f64::from(eps));
            if let Some(y) = paired::cosine(self, rhs, self.shape()[self.rank() - 1], guard) {
                return y.reshape(&self.shape()[..self.rank() - 1]);
            }
        }
        let unit = |x: &Tensor| {
            let squares = x.square().sum_axis(axis);
            // Under 1e-19 the square of `eps` would be 0, and a zero vector NaN.
            x / &squares.maximum((eps * eps).max(f32::MIN_POSITIVE)).sqrt()
        };
        (&unit(self) * &unit(rhs)).sum_axis(axis).squeeze(&[axis])
    }

    /// The `p`-norm of `self - rhs + eps` over the last axis, which is dropped, as PyTorch's
    /// `PairwiseDistance`.
    pub fn pairwise_distance(&self, rhs: &Tensor, p: f32, eps: f32) -> Tensor {
        if p == 2.0
            && self.shape() == rhs.shape()
            && let Some((&n, outer)) = self.shape().split_last()
            && let Some(y) = paired::distance(self, rhs, n, f64::from(eps))
        {
            return y.reshape(outer);
        }
        let d = &(self - rhs) + eps;
        let y = if p == 2.0 {
            d.square().sum_axis(-1).sqrt()
        } else if p == f32::INFINITY {
            d.abs().max_axis(-1)
        } else if p == f32::NEG_INFINITY {
            d.abs().min_axis(-1)
        } else if p == 0.0 {
            d.ne(0.0).to_dtype(d.dtype()).sum_axis(-1)
        } else {
            d.abs().powf(p).sum_axis(-1).powf(1.0 / p)
        };
        y.squeeze(&[-1])
    }
}
