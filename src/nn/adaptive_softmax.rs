//! Adaptive log softmax for large output spaces.

use super::{Linear, Module, Param, scoped};
use crate::{DType, Device, Rng, ScatterReduce, Tensor, no_grad};
use std::prelude::v1::*;

/// One reduced-width cluster of an [`AdaptiveLogSoftmaxWithLoss`].
pub struct AdaptiveSoftmaxTail {
    /// Reduces the features to the width of the cluster.
    pub projection: Linear,
    /// The logits of the classes of the cluster.
    pub output: Linear,
}

impl Module for AdaptiveSoftmaxTail {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.output.forward(&self.projection.forward(x))
    }
    fn params(&self) -> Vec<(String, Param)> {
        let mut params = scoped("0", &self.projection);
        params.extend(scoped("1", &self.output));
        params
    }
    fn children(&self) -> Vec<(String, &dyn Module)> {
        vec![("0".into(), &self.projection), ("1".into(), &self.output)]
    }
    fn children_mut(&mut self) -> Vec<(String, &mut dyn Module)> {
        vec![
            ("0".into(), &mut self.projection),
            ("1".into(), &mut self.output),
        ]
    }
}

/// Target log probabilities and their negative mean.
pub struct AdaptiveSoftmaxOutput {
    /// The log probability of the target of each sample.
    pub output: Tensor,
    /// The mean of `output`, negated.
    pub loss: Tensor,
}

/// Adaptive log softmax with PyTorch-compatible parameter names.
///
/// `forward_loss` reads target indices on the host and evaluates only the clusters present in the
/// batch. `log_prob` and `predict` evaluate every cluster. Cluster projection widths must be
/// nonzero; empty batches produce an empty output and a NaN mean loss.
pub struct AdaptiveLogSoftmaxWithLoss {
    /// The logits of the first classes, and one per cluster after them.
    pub head: Linear,
    /// The clusters, from the most to the least frequent classes.
    pub tail: Vec<AdaptiveSoftmaxTail>,
    features: usize,
    classes: usize,
    cutoffs: Vec<usize>,
}

impl AdaptiveLogSoftmaxWithLoss {
    /// `cutoffs` are the first class of each cluster, increasing and below `classes`. Cluster `i`, from 0, has
    /// `features / div_value^(i + 1)` features. Panics if these are not valid or a cluster has no width.
    pub fn new(
        features: usize,
        classes: usize,
        cutoffs: &[usize],
        div_value: f64,
        head_bias: bool,
        rng: &mut Rng,
        device: &Device,
    ) -> Self {
        assert!(features > 0, "adaptive softmax requires input features");
        assert!(
            classes > 1 && i32::try_from(classes).is_ok(),
            "invalid class count"
        );
        assert!(
            !cutoffs.is_empty()
                && cutoffs[0] > 0
                && cutoffs.windows(2).all(|pair| pair[0] < pair[1])
                && *cutoffs.last().unwrap() < classes,
            "cutoffs must be increasing and between 1 and classes - 1"
        );
        assert!(
            div_value.is_finite() && div_value > 0.0,
            "invalid div_value"
        );
        let mut ends = cutoffs.to_vec();
        ends.push(classes);
        let head_size = cutoffs[0]
            .checked_add(cutoffs.len())
            .expect("head size overflow");
        assert!(
            i32::try_from(head_size).is_ok(),
            "head size exceeds I32 indexing"
        );
        let head = Linear::new(features, head_size, head_bias, rng, device);
        let mut tail = Vec::with_capacity(cutoffs.len());
        for i in 0..cutoffs.len() {
            let width = (features as f64 / div_value.powf((i + 1) as f64)).floor();
            assert!(
                width >= 1.0 && width < usize::MAX as f64,
                "invalid cluster width"
            );
            let width = width as usize;
            tail.push(AdaptiveSoftmaxTail {
                projection: Linear::new(features, width, false, rng, device),
                output: Linear::new(width, ends[i + 1] - ends[i], false, rng, device),
            });
        }
        Self {
            head,
            tail,
            features,
            classes,
            cutoffs: ends,
        }
    }

    fn matrix(&self, input: &Tensor) -> Tensor {
        assert!(
            input.rank() == 2 && input.shape()[1] == self.features,
            "expected [batch, {}], got {:?}",
            self.features,
            input.shape()
        );
        assert!(
            input.dtype().is_float(),
            "adaptive softmax requires floating-point input"
        );
        assert_eq!(
            input.device(),
            self.head.weight.get().device(),
            "input and model devices differ"
        );
        input.clone()
    }

    /// Returns the target log probability for each row and its negative mean.
    pub fn forward_loss(&self, input: &Tensor, target: &Tensor) -> AdaptiveSoftmaxOutput {
        let unbatched = input.rank() == 1;
        let input = if unbatched {
            assert_eq!(input.shape(), [self.features], "invalid input shape");
            assert!(target.shape().is_empty(), "unbatched target must be scalar");
            input.reshape(&[1, self.features])
        } else {
            self.matrix(input)
        };
        let input = self.matrix(&input);
        let batch = input.shape()[0];
        assert!(u32::try_from(batch).is_ok(), "batch is too large");
        if !unbatched {
            assert_eq!(target.shape(), [batch], "one target per row");
        }
        assert!(
            matches!(target.dtype(), DType::I32 | DType::I64),
            "targets must be I32 or I64"
        );
        assert_eq!(
            target.device(),
            input.device(),
            "input and targets must share a device"
        );
        let labels = target.to_vec_i64();
        assert!(
            labels.iter().all(|&x| x >= 0 && x < self.classes as i64),
            "target out of range"
        );
        let shortlist = self.cutoffs[0];
        let mut head_indices = Vec::with_capacity(batch);
        let mut rows = vec![Vec::<u32>::new(); self.tail.len()];
        let mut local = vec![Vec::<i32>::new(); self.tail.len()];
        for (row, &label) in labels.iter().enumerate() {
            let label = label as usize;
            if label < shortlist {
                head_indices.push(label as i32);
            } else {
                let cluster = self
                    .cutoffs
                    .windows(2)
                    .position(|pair| label >= pair[0] && label < pair[1])
                    .unwrap();
                head_indices.push((shortlist + cluster) as i32);
                rows[cluster].push(row as u32);
                local[cluster].push((label - self.cutoffs[cluster]) as i32);
            }
        }
        let head_indices = Tensor::from_i32(head_indices, &[batch, 1], input.device());
        let head = self.head.forward(&input).log_softmax(1);
        let mut output = head.take_along_axis(1, &head_indices).reshape(&[batch]);
        for i in 0..self.tail.len() {
            if rows[i].is_empty() {
                continue;
            }
            let selected = input.index_select(0, &rows[i]);
            let local_indices =
                Tensor::from_i32(local[i].clone(), &[rows[i].len(), 1], input.device());
            let contribution = self.tail[i]
                .forward(&selected)
                .log_softmax(1)
                .take_along_axis(1, &local_indices)
                .reshape(&[rows[i].len()]);
            output = output.index_put(0, &rows[i], &contribution, Some(ScatterReduce::Sum));
        }
        let loss = output.neg().mean();
        let output = if unbatched {
            output.reshape(&[])
        } else {
            output
        };
        AdaptiveSoftmaxOutput { output, loss }
    }

    /// Log probabilities of all classes, `[batch, classes]`.
    pub fn log_prob(&self, input: &Tensor) -> Tensor {
        let input = self.matrix(input);
        let shortlist = self.cutoffs[0];
        let head = self.head.forward(&input).log_softmax(1);
        let mut parts = vec![head.narrow(1, 0, shortlist)];
        for (i, tail) in self.tail.iter().enumerate() {
            let cluster = head.narrow(1, shortlist + i, 1);
            parts.push(&tail.forward(&input).log_softmax(1) + &cluster);
        }
        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 1)
    }

    /// The most probable class of each row.
    pub fn predict(&self, input: &Tensor) -> Tensor {
        no_grad(|| {
            let scores = self.log_prob(input);
            scores.argmax_axis(1).reshape(&[scores.shape()[0]])
        })
    }
}

impl Module for AdaptiveLogSoftmaxWithLoss {
    /// Log probabilities of all classes. Use `forward_loss` to avoid evaluating unused clusters.
    fn forward(&self, input: &Tensor) -> Tensor {
        self.log_prob(input)
    }
    crate::submodules!(head, tail);
}
