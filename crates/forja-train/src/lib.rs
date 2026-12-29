//! A training loop for forja-rs, for those who do not want to write it.
//!
//! Nothing in forja-rs needs this crate: a loop by hand is four lines, and its pieces work alone.
//! [`Learner`] is one step (forward and backward on one or several devices, accumulation, clipping,
//! rate and optimizer) and [`Training`] is the whole run: epochs, validation, [`Metric`]s,
//! checkpoints, early stopping, logs and a clean interruption.
//!
//! ```
//! use forja::nn::{Linear, Module, Param};
//! use forja::optim::AdamW;
//! use forja::{Device, Rng, Tensor, loss};
//! use forja_data::{DataLoader, FromFn};
//! use forja_train::{
//!     Accuracy, ClassificationOutput, KeepBest, KeepLast, Learner, Loss, NoImprovement, Split,
//!     Step, Training,
//! };
//!
//! struct Model(Linear);
//!
//! impl Module for Model {
//!     fn forward(&self, x: &Tensor) -> Tensor {
//!         self.0.forward(x)
//!     }
//!     fn params(&self) -> Vec<(String, Param)> {
//!         self.0.params()
//!     }
//! }
//!
//! // What a batch gives: the loss to minimize and what the metrics look at.
//! impl Step<(Tensor, Tensor)> for Model {
//!     type Output = ClassificationOutput;
//!     fn step(&self, (x, targets): (Tensor, Tensor)) -> ClassificationOutput {
//!         let logits = self.forward(&x);
//!         let loss = loss::CrossEntropy::default().forward(&logits, &targets);
//!         ClassificationOutput { loss, logits, targets }
//!     }
//! }
//!
//! # fn main() -> forja_train::Result<()> {
//! let loader = |seed: u64| {
//!     let points = FromFn::new(64, move |i| Rng::new(seed + i as u64).normal());
//!     DataLoader::builder(|xs: Vec<f32>, d: &Device| {
//!         let (n, y) = (xs.len(), xs.iter().map(|x| (*x > 0.0) as i32).collect());
//!         (Tensor::from_vec(xs, &[n, 1], d), Tensor::from_i32(y, &[n], d))
//!     })
//!     .batch_size(16)
//!     .shuffle(seed)
//!     .build(points)
//! };
//! let model = Model(Linear::new(1, 2, true, &mut Rng::new(0), &Device::cpu()));
//! let optimizer = AdamW::new(model.params(), 0.1, 0.0);
//! let mut learner = Learner::new(model, optimizer);
//! # let dir = std::env::temp_dir().join(format!("forja-train-doc-{}", std::process::id()));
//! let report = Training::new(&dir, loader(0), loader(1000))
//!     .epochs(5)
//!     .metric(Loss::new())
//!     .metric(Accuracy::new())
//!     .checkpoints((KeepLast(2), KeepBest::new("Loss", Split::Valid)))
//!     .stop_when(NoImprovement::new("Loss", Split::Valid, 3))
//!     .run(&mut learner)?;
//! let (_epoch, loss) = report.history.best("Loss", &Split::Valid).unwrap();
//! assert!(loss < 0.5);
//! # std::fs::remove_dir_all(dir)?;
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

mod checkpoint;
mod evaluator;
mod history;
mod interrupt;
mod learner;
mod metric;
mod observer;
mod output;
mod rules;
mod scores;
mod system;
mod training;
#[cfg(feature = "tui")]
mod tui;

pub use checkpoint::{Saver, Snapshot, checkpoint_path, saved_epochs};
/// Precision, recall, AUROC, BLEU, SSIM, FID and the rest: each one is a [`Metric`] here.
pub use forja_metrics as metrics;
pub use system::{IterationSpeed, System};
pub use evaluator::Evaluator;
pub use history::{History, Info, Row, Split};
pub use interrupt::Interrupter;
pub use learner::{Failure, Learner, Step};
pub use metric::{
    Accuracy, AccuracyInput, Adaptor, Context, LearningRate, Loss, LossInput, Mean, Metric,
    MetricSet, Reading, format_float,
};
pub use observer::{
    BatchRow, Event, FileLogger, MemoryLogger, Observer, Observers, Plain, Position, Running,
};
pub use output::{
    ClassificationOutput, MultiLabelClassificationOutput, RegressionOutput, SequenceOutput,
};
pub use rules::{Keep, KeepAll, KeepBest, KeepEvery, KeepLast, NoImprovement, StopRule};
pub use training::{Report, Start, Training, display};
#[cfg(feature = "tui")]
pub use tui::Tui;

/// Why a training could not go on.
#[derive(Debug)]
pub enum Error {
    /// A file that could not be read or written.
    Io(std::io::Error),
    /// An error of forja, such as a device without memory.
    Forja(forja::Error),
    /// An error reading the data.
    Data(forja_data::Error),
    /// The model, its backward pass or the optimizer panicked, on one or several devices: out of
    /// memory, wrong shapes and so on.
    Step(Vec<Failure>),
    /// Settings that cannot work, such as a metric that does not exist.
    Config(String),
    /// A checkpoint that cannot be used.
    Checkpoint(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Forja(e) => write!(f, "{e}"),
            Error::Data(e) => write!(f, "data: {e}"),
            Error::Step(failures) => {
                for (i, e) in failures.iter().enumerate() {
                    write!(f, "{}{e}", if i > 0 { "; " } else { "" })?;
                }
                Ok(())
            }
            Error::Config(m) => write!(f, "configuration: {m}"),
            Error::Checkpoint(m) => write!(f, "checkpoint: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<forja::Error> for Error {
    fn from(e: forja::Error) -> Error {
        Error::Forja(e)
    }
}

impl From<forja_data::Error> for Error {
    fn from(e: forja_data::Error) -> Error {
        Error::Data(e)
    }
}

/// A result with the [`Error`] of this crate.
pub type Result<T> = std::result::Result<T, Error>;
