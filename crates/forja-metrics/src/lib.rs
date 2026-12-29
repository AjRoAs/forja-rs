//! Metrics for forja-rs.
//!
//! Every metric is a [`Statistic`]: it takes batches and gives the same value as if it had seen all
//! of them at once. A batch goes in two halves, so that a training loop does not stop the device
//! after each one: [`Statistic::reduce`] makes it small where it is, [`Statistic::add`] reads that.
//! [`Statistic::update`] does both.
//!
//! ```
//! use forja::{Device, Tensor};
//! use forja_metrics::{ClassInput, ClassScore, Statistic};
//!
//! let cpu = Device::cpu();
//! let scores = Tensor::from_vec(vec![0.1, 0.9, 0.8, 0.2, 0.3, 0.7], &[3, 2], &cpu);
//! let targets = Tensor::from_i32(vec![1, 0, 0], &[3], &cpu);
//! let mut recall = ClassScore::recall();
//! recall.update(ClassInput { scores, targets });
//! assert_eq!(recall.result(), Some(75.0));
//! ```
//!
//! Classification, error rates, BLEU and ROUGE are percentages, as in Burn. The methods are not
//! called `name`, `value` or `reset` so that they do not clash with those of `forja_train::Metric`,
//! which every statistic implements.

#![warn(missing_docs)]

use forja::{Tensor, no_grad};

mod classification;
mod image;
pub mod perceptual;
mod regression;
mod text;

pub use classification::{Average, ClassInput, ClassScore, Curve, Decision, Mcc, TopKAccuracy};
pub use image::{Dice, ImageMean, MsSsim, PerImage, Psnr, Ssim, ms_ssim, psnr, ssim};
pub use regression::{Logits, MeanError, Perplexity, R2Score};
pub use text::{Bleu, ErrorRate, RougeL, Smoothing, Tokens};

/// A metric accumulated over batches.
pub trait Statistic: Clone + 'static {
    /// What it takes from each batch.
    type Input;
    /// The name in tables and logs.
    fn label(&self) -> String;
    /// The unit of the value, if it has one.
    fn unit_label(&self) -> Option<&'static str> {
        None
    }
    /// Whether a higher value is better.
    fn bigger_is_better(&self) -> bool {
        true
    }
    /// The tensors that [`Statistic::add`] needs from a batch, as small as possible. Nothing is read.
    fn reduce(&self, input: Self::Input) -> Vec<Tensor>;
    /// Adds a batch from what `reduce` gave. Returns the value of that batch alone, if it has one,
    /// and how much it counts in a mean of batches.
    fn add(&mut self, values: &[Tensor]) -> (Option<f64>, f64);
    /// The value over everything since the last [`Statistic::clear`]; `None` if there is nothing to
    /// tell, which is not the same as NaN.
    fn result(&self) -> Option<f64>;
    /// Forgets what has been accumulated.
    fn clear(&mut self);
    /// Whether [`Statistic::result`] costs too much to show while batches arrive.
    fn slow(&self) -> bool {
        false
    }
    /// What `result` depends on, to continue after an interruption.
    fn save(&self) -> Vec<f64>;
    /// Replaces what has been accumulated with what [`Statistic::save`] gave.
    fn restore(&mut self, state: &[f64]);
    /// `reduce` and `add`, without recording gradients. Returns the value of the batch.
    fn update(&mut self, input: Self::Input) -> Option<f64> {
        let values = no_grad(|| self.reduce(input));
        self.add(&values).0
    }
}

/// Predictions and what they should have been, of the same shape.
#[derive(Clone)]
pub struct Pair {
    /// What the model gives.
    pub predictions: Tensor,
    /// What it should have given.
    pub targets: Tensor,
}

impl Pair {
    /// Both tensors, which must have the same shape.
    pub fn new(predictions: Tensor, targets: Tensor) -> Pair {
        Pair {
            predictions,
            targets,
        }
    }

    fn check(&self) {
        assert_eq!(
            self.predictions.shape(),
            self.targets.shape(),
            "predictions and targets of different shapes"
        );
    }
}

/// A sum and what it is divided by.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sum {
    sum: f64,
    weight: f64,
}

impl Sum {
    fn add(&mut self, sum: f64, weight: f64) {
        self.sum += sum;
        self.weight += weight;
    }

    fn mean(&self) -> Option<f64> {
        (self.weight > 0.0).then(|| self.sum / self.weight)
    }

    fn save(&self) -> Vec<f64> {
        vec![self.sum, self.weight]
    }

    fn restore(&mut self, state: &[f64]) {
        if let [sum, weight] = *state {
            *self = Sum { sum, weight };
        }
    }
}
