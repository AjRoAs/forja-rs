//! Fractional max pooling with explicit or generated random samples.

use super::{Module, Param};
use crate::{DType, Rng, Tensor};
use std::prelude::v1::*;
use std::sync::Mutex;

/// Output dimensions for [`FractionalMaxPool`].
#[derive(Clone, Debug)]
pub enum FractionalPoolOutput {
    /// The size of each spatial axis of the output.
    Size(Vec<usize>),
    /// The output size over the input size of each axis, between 0 and 1, both excluded.
    Ratio(Vec<f32>),
}

/// Fractional max pooling in two or three spatial dimensions. This composed implementation
/// reads the random samples on the host and materializes every pooling window on the device.
pub struct FractionalMaxPool {
    /// The size of the window in each spatial axis.
    pub kernel: Vec<usize>,
    /// The size of the output.
    pub output: FractionalPoolOutput,
    rng: Mutex<Rng>,
}

impl FractionalMaxPool {
    /// With a generator seeded from `rng`. Panics if `kernel` does not have two or three positive sizes, or
    /// if `output` has another number of axes or values out of range.
    pub fn new(kernel: Vec<usize>, output: FractionalPoolOutput, rng: &mut Rng) -> Self {
        assert!(
            matches!(kernel.len(), 2 | 3),
            "fractional pooling requires two or three axes"
        );
        assert!(
            kernel.iter().all(|&k| k > 0),
            "pooling kernel must be positive"
        );
        match &output {
            FractionalPoolOutput::Size(s) => {
                assert!(
                    s.len() == kernel.len() && s.iter().all(|&n| n > 0),
                    "invalid output size"
                );
            }
            FractionalPoolOutput::Ratio(r) => {
                assert!(
                    r.len() == kernel.len() && r.iter().all(|&x| x > 0.0 && x < 1.0),
                    "invalid output ratio"
                );
            }
        }
        Self {
            kernel,
            output,
            rng: Mutex::new(Rng::new(rng.next_u64())),
        }
    }

    /// Generates fresh random samples and returns pooled values and spatial indices.
    pub fn forward_with_indices(&self, x: &Tensor) -> (Tensor, Tensor) {
        let rank = self.kernel.len();
        assert!(
            matches!(rank, 2 | 3),
            "fractional pooling requires two or three axes"
        );
        assert!(
            x.rank() == rank + 1 || x.rank() == rank + 2,
            "invalid pooling input rank"
        );
        let spatial = &x.shape()[x.rank() - rank..];
        let output = match &self.output {
            FractionalPoolOutput::Size(s) => s.clone(),
            FractionalPoolOutput::Ratio(r) => {
                assert!(
                    r.len() == rank && r.iter().all(|&x| x > 0.0 && x < 1.0),
                    "invalid output ratio"
                );
                spatial
                    .iter()
                    .zip(r)
                    .map(|(&n, &r)| (n as f64 * r as f64) as usize)
                    .collect()
            }
        };
        let (_, batch, channels) = dimensions(x, &self.kernel, &output);
        let samples = Tensor::uniform(
            &[batch, channels, rank],
            0.0,
            1.0,
            &mut self.rng.lock().unwrap(),
            x.device(),
        )
        .to_dtype(x.dtype());
        fractional_max_pool_with_samples(x, &self.kernel, &output, &samples)
    }
}

impl Module for FractionalMaxPool {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_with_indices(x).0
    }
    fn params(&self) -> Vec<(String, Param)> {
        Vec::new()
    }
    fn rng(&self) -> Option<&Mutex<Rng>> {
        Some(&self.rng)
    }
}

fn dimensions(x: &Tensor, kernel: &[usize], output: &[usize]) -> (bool, usize, usize) {
    let rank = kernel.len();
    assert!(
        matches!(rank, 2 | 3) && output.len() == rank,
        "fractional pooling requires two or three axes"
    );
    assert!(
        x.rank() == rank + 1 || x.rank() == rank + 2,
        "invalid pooling input rank"
    );
    assert!(
        matches!(x.dtype(), DType::F32 | DType::F64),
        "fractional pooling supports F32 and F64"
    );
    let batched = x.rank() == rank + 2;
    let (batch, channels) = if batched {
        (x.shape()[0], x.shape()[1])
    } else {
        (1, x.shape()[0])
    };
    assert!(
        batch > 0 && channels > 0,
        "empty pooling batches or channels are not supported"
    );
    let spatial = &x.shape()[x.rank() - rank..];
    for axis in 0..rank {
        let (input, pool, out) = (spatial[axis], kernel[axis], output[axis]);
        assert!(
            pool > 0 && out > 0 && pool <= input,
            "invalid fractional pooling dimensions"
        );
        let extent = out
            .checked_add(pool - 1)
            .expect("pooling dimensions overflow");
        assert!(
            if rank == 2 {
                extent <= input
            } else {
                extent < input
            },
            "output and kernel exceed input"
        );
    }
    assert!(
        x.len() <= i32::MAX as usize,
        "pooling input is too large for I32 indices"
    );
    (batched, batch, channels)
}

/// Fractional max pooling with explicit random samples `[batch, channels, spatial_rank]`.
/// Accepts batched or unbatched `F32` and `F64` inputs, with nonzero dimensions and output sizes.
/// The returned `I32` indices are flattened within each spatial plane. Samples must be finite,
/// in `[0, 1)`, and have the same type and device as `x`.
pub fn fractional_max_pool_with_samples(
    x: &Tensor,
    kernel: &[usize],
    output: &[usize],
    samples: &Tensor,
) -> (Tensor, Tensor) {
    let rank = kernel.len();
    let (batched, batch, channels) = dimensions(x, kernel, output);
    assert!(
        samples.device() == x.device() && samples.dtype() == x.dtype(),
        "samples must match input type and device"
    );
    assert_eq!(
        samples.shape(),
        &[batch, channels, rank],
        "invalid sample shape"
    );
    let spatial = &x.shape()[x.rank() - rank..];
    let sample_values = samples.to_vec_f64();
    assert!(
        sample_values.iter().all(|&s| (0.0..1.0).contains(&s)),
        "samples must be finite and in [0, 1)"
    );
    let planes = batch * channels;
    let plane_size: usize = spatial.iter().product();
    let windows: usize = output
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .expect("output too large");
    let width: usize = kernel
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .expect("kernel too large");
    let total = planes
        .checked_mul(windows)
        .and_then(|n| n.checked_mul(width))
        .expect("pooling windows too large");
    assert!(
        total <= i32::MAX as usize,
        "pooling windows exceed I32 indexing"
    );
    let mut positions = Vec::with_capacity(total);
    for p in 0..planes {
        let starts: Vec<Vec<usize>> = (0..rank)
            .map(|axis| {
                // PyTorch's 2D and 3D operators use different sample orders.
                let sample_axis = if rank == 2 { 1 - axis } else { axis };
                let sample = sample_values[p * rank + sample_axis];
                (0..output[axis])
                    .map(|i| {
                        if i + 1 == output[axis] {
                            spatial[axis] - kernel[axis]
                        } else if x.dtype() == DType::F32 {
                            let alpha =
                                (spatial[axis] - kernel[axis]) as f32 / (output[axis] - 1) as f32;
                            (((i as f32 + sample as f32) * alpha) as usize)
                                - ((sample as f32 * alpha) as usize)
                        } else {
                            let alpha =
                                (spatial[axis] - kernel[axis]) as f64 / (output[axis] - 1) as f64;
                            (((i as f64 + sample) * alpha) as usize) - ((sample * alpha) as usize)
                        }
                    })
                    .collect()
            })
            .collect();
        for w in 0..windows {
            let mut out_coords = vec![0; rank];
            let mut rem = w;
            for axis in (0..rank).rev() {
                out_coords[axis] = rem % output[axis];
                rem /= output[axis];
            }
            for k in 0..width {
                let mut rem = k;
                let mut stride = 1;
                let mut index = 0;
                for axis in (0..rank).rev() {
                    let coord = starts[axis][out_coords[axis]] + rem % kernel[axis];
                    index += coord * stride;
                    stride *= spatial[axis];
                    rem /= kernel[axis];
                }
                positions.push(index as i32);
            }
        }
    }
    let idx = Tensor::from_i32(positions, &[planes, windows, width], x.device());
    let window_values = x
        .reshape(&[planes, plane_size])
        .take_along_axis(1, &idx.reshape(&[planes, windows * width]))
        .reshape(&[planes, windows, width]);
    let nan = window_values.is_nan();
    let last = &Tensor::from_i32(vec![(width - 1) as i32], &[], x.device())
        - &nan.flip(&[2]).to_dtype(DType::I32).argmax_axis(2);
    let best = Tensor::where_(&nan.any_axis(2), &last, &window_values.argmax_axis(2));
    let values = window_values.take_along_axis(2, &best);
    let indices = idx.take_along_axis(2, &best);
    let mut shape = if batched {
        vec![batch, channels]
    } else {
        vec![channels]
    };
    shape.extend_from_slice(output);
    (values.reshape(&shape), indices.reshape(&shape))
}
