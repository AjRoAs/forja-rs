//! Ready-made outputs of a [`Step`](crate::Step).

use crate::{AccuracyInput, Adaptor, LossInput};
use forja::Tensor;

/// One class per sample.
#[derive(Clone)]
pub struct ClassificationOutput {
    /// The mean loss, a scalar.
    pub loss: Tensor,
    /// `[n, classes]`.
    pub logits: Tensor,
    /// The index of the class, `[n]`.
    pub targets: Tensor,
}

/// Any number of classes per sample.
#[derive(Clone)]
pub struct MultiLabelClassificationOutput {
    /// The mean loss, a scalar.
    pub loss: Tensor,
    /// `[n, classes]`.
    pub logits: Tensor,
    /// 0 or 1, `[n, classes]`.
    pub targets: Tensor,
}

/// Numbers to approximate.
#[derive(Clone)]
pub struct RegressionOutput {
    /// The mean loss, a scalar.
    pub loss: Tensor,
    /// `[n, ..]`.
    pub output: Tensor,
    /// `[n, ..]`.
    pub targets: Tensor,
}

/// A class, such as a token, per position of each sequence.
#[derive(Clone)]
pub struct SequenceOutput {
    /// The mean loss, a scalar.
    pub loss: Tensor,
    /// The positions that the loss averages over: without padding, if it leaves it out.
    pub count: usize,
    /// `[n, length, classes]`.
    pub logits: Tensor,
    /// `[n, length]`, if they are not the highest logits: from a beam search, say.
    pub predictions: Option<Tensor>,
    /// `[n, length]`.
    pub targets: Tensor,
}

macro_rules! loss_over_samples {
    ($($output:ty),+) => {$(
        impl Adaptor<LossInput> for $output {
            fn adapt(&self) -> LossInput {
                LossInput {
                    loss: self.loss.clone(),
                    count: self.targets.shape()[0],
                }
            }
        }
    )+};
}
loss_over_samples!(
    ClassificationOutput,
    MultiLabelClassificationOutput,
    RegressionOutput
);

impl Adaptor<LossInput> for SequenceOutput {
    fn adapt(&self) -> LossInput {
        LossInput {
            loss: self.loss.clone(),
            count: self.count,
        }
    }
}

impl Adaptor<AccuracyInput> for ClassificationOutput {
    fn adapt(&self) -> AccuracyInput {
        AccuracyInput {
            logits: self.logits.clone(),
            targets: self.targets.clone(),
        }
    }
}

impl Adaptor<AccuracyInput> for SequenceOutput {
    fn adapt(&self) -> AccuracyInput {
        AccuracyInput {
            logits: self.logits.clone(),
            targets: self.targets.clone(),
        }
    }
}
