//! What the layers of [`crate::nn`] need beyond convolutions and norms: adaptive and Lp pooling,
//! pixel shuffling, local response normalization and distances between vectors. All of it is
//! composed from basic operations, with PyTorch's definitions.

use super::*;
use crate::PoolOptions;

impl Tensor {
    /// Averages each spatial axis of `[n, c, *size]` down (or up) to `output` positions, as
    /// PyTorch's `adaptive_avg_pool1d` to `3d`: position `i` of `o` averages inputs
    /// `floor(i * size / o)..ceil((i + 1) * size / o)`. A NaN spreads over the whole axis.
    pub fn adaptive_avg_pool(&self, output: &[usize]) -> Tensor {
        let r = output.len();
        assert!(
            (1..=3).contains(&r) && self.rank() == r + 2,
            "adaptive_avg_pool to {output:?} of {:?}",
            self.shape()
        );
        self.as_float(|x| {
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
        let unit = |x: &Tensor| {
            let squares = x.square().sum_axis(axis);
            x / &squares.maximum(eps * eps).sqrt()
        };
        (&unit(self) * &unit(rhs)).sum_axis(axis).squeeze(&[axis])
    }

    /// The `p`-norm of `self - rhs + eps` over the last axis, which is dropped, as PyTorch's
    /// `PairwiseDistance`.
    pub fn pairwise_distance(&self, rhs: &Tensor, p: f32, eps: f32) -> Tensor {
        let d = &(self - rhs) + eps;
        let y = if p == 2.0 {
            d.square().sum_axis(-1).sqrt()
        } else if p.is_infinite() {
            d.abs().max_axis(-1)
        } else {
            d.abs().powf(p).sum_axis(-1).powf(1.0 / p)
        };
        y.squeeze(&[-1])
    }
}
