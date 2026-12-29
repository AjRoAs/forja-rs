//! Batch normalization with statistics and input gradients shared between processes.

use super::{BatchNorm, Module, Param};
use crate::collective::Combine;
use crate::custom::CustomOp;
use crate::process::Group;
use crate::{Device, Tensor, no_grad};
use std::sync::Arc;

/// Batch normalization across a process group, for inputs shaped `[batch, channels, ...]`.
///
/// Each training forward and backward is collective: every process must call them in the same
/// order, including processes with empty local batches. The same gradient-recording mode must be
/// used on every process, and every process must run backward even when its input is not tracked.
/// Training records a graph even if the input and affine parameters are frozen; use `no_grad` on
/// every process when no backward pass is needed.
/// Collective errors panic because `Module::forward` and `Tensor::backward` are infallible APIs.
/// Higher-order derivatives through the synchronized training operation are not supported.
///
/// For uneven batches, loss scaling must happen *before* backward. For example, for a mean over
/// samples, multiply each process's sum of per-sample losses by `group.size() / global_samples`,
/// then call [`Group::reduce`] with `count = 1` on every process, including empty ones. Weighting
/// local mean gradients by batch size only after backward gives incorrect preceding-layer
/// gradients. Training loops that do that are not compatible with uneven synchronized batches.
///
/// `batch_norm` owns the affine parameters, running statistics, momentum, epsilon and training
/// flag. Its parameter names are exposed without a prefix for compatibility with `BatchNorm`.
pub struct SyncBatchNorm {
    /// The parameters, running statistics and settings.
    pub batch_norm: BatchNorm,
    group: Arc<Group>,
}

impl SyncBatchNorm {
    /// For inputs of `channels` channels, synchronized among the processes of `group`. Panics if `channels`
    /// is 0.
    pub fn new(channels: usize, group: Arc<Group>, device: &Device) -> Self {
        assert!(channels > 0, "SyncBatchNorm needs at least one channel");
        Self {
            batch_norm: BatchNorm::new(channels, device),
            group,
        }
    }
}

struct Normalize {
    group: Arc<Group>,
    mean: Tensor,
    inv_std: Tensor,
    count: f64,
    axes: Vec<isize>,
}

impl CustomOp for Normalize {
    fn name(&self) -> &str {
        "sync_batch_norm"
    }

    fn forward(&self, inputs: &[Tensor]) -> Tensor {
        &(&inputs[0] - &self.mean) * &self.inv_std
    }

    fn backward(&self, inputs: &[Tensor], output: &Tensor, grad: &Tensor) -> Vec<Option<Tensor>> {
        let local_sum = grad.sum_axes(&self.axes);
        let local_dot = (grad * output).sum_axes(&self.axes);
        let shape = local_sum.shape().to_vec();
        let channels = local_sum.len();
        let both = Tensor::cat(
            &[
                &local_sum.reshape(&[channels]),
                &local_dot.reshape(&[channels]),
            ],
            0,
        );
        let both = self
            .group
            .all_reduce(&both, Combine::Sum)
            .expect("SyncBatchNorm backward collective failed");
        let sum = both.narrow(0, 0, channels).reshape(&shape);
        let dot = both.narrow(0, channels, channels).reshape(&shape);
        let centered =
            &(grad - &sum.mul_f64(1.0 / self.count)) - &(output * &dot.mul_f64(1.0 / self.count));
        let dx = &centered * &self.inv_std;
        debug_assert_eq!(dx.shape(), inputs[0].shape());
        vec![Some(dx), None]
    }
}

impl Module for SyncBatchNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        if !self.batch_norm.training {
            return self.batch_norm.forward(x);
        }
        assert!(
            x.rank() >= 2 && x.dtype().is_float(),
            "SyncBatchNorm expects floating [batch, channels, ...]"
        );
        let channels = self.batch_norm.weight.get().len();
        assert_eq!(x.shape()[1], channels, "SyncBatchNorm channel count");
        assert_eq!(
            x.device(),
            self.batch_norm.weight.get().device(),
            "SyncBatchNorm device mismatch"
        );
        let record = crate::tensor::grad_enabled();
        let count = u64::try_from(x.len() / channels).expect("SyncBatchNorm batch too large");
        let totals = self
            .group
            .sum(&[count, u64::from(record)])
            .expect("SyncBatchNorm count collective failed");
        assert!(
            totals[1] == 0 || totals[1] == self.group.size() as u64,
            "SyncBatchNorm gradient recording differs between processes"
        );
        let count = totals[0];
        let rank = x.rank();
        let mut channel_shape = vec![1; rank];
        channel_shape[1] = channels;
        let weight = self
            .batch_norm
            .weight
            .get()
            .to_dtype(x.float_lane())
            .reshape(&channel_shape);
        let bias = self
            .batch_norm
            .bias
            .get()
            .to_dtype(x.float_lane())
            .reshape(&channel_shape);
        let wide = x.to_float();
        if count == 0 {
            return (&(&wide * &weight) + &bias).to_dtype(x.dtype());
        }
        assert!(
            count > 1,
            "SyncBatchNorm requires more than one value per channel"
        );
        let axes: Vec<isize> = std::iter::once(0).chain(2..rank as isize).collect();
        let (mean, var, inv_std) = no_grad(|| {
            let local = wide.sum_axes(&axes).reshape(&[channels]);
            let mean = self
                .group
                .all_reduce(&local, Combine::Sum)
                .expect("SyncBatchNorm mean collective failed")
                .mul_f64(1.0 / count as f64);
            let centered = &wide - &mean.reshape(&channel_shape);
            let local_var = centered.square().sum_axes(&axes).reshape(&[channels]);
            let var = self
                .group
                .all_reduce(&local_var, Combine::Sum)
                .expect("SyncBatchNorm variance collective failed")
                .mul_f64(1.0 / count as f64);
            let inv_std = (&var + self.batch_norm.eps)
                .sqrt()
                .recip()
                .reshape(&channel_shape);
            (mean.reshape(&channel_shape), var, inv_std)
        });
        no_grad(|| {
            self.batch_norm.follow(
                &mean.reshape(&[channels]),
                &var.mul_f64(count as f64 / (count - 1) as f64),
            )
        });
        // Keeps this collective in the backward graph even when this process has no input gradient.
        let token = Tensor::zeros(&[], x.device()).requires_grad();
        let norm = Tensor::custom(
            Arc::new(Normalize {
                group: self.group.clone(),
                mean,
                inv_std,
                count: count as f64,
                axes,
            }),
            &[&wide, &token],
        );
        (&(&norm * &weight) + &bias).to_dtype(x.dtype())
    }

    fn params(&self) -> Vec<(String, Param)> {
        self.batch_norm.params()
    }

    fn set_training(&mut self, training: bool) {
        self.batch_norm.set_training(training);
    }
}
