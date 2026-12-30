//! What speech models take instead of a waveform: [`LogMel`] spectrograms, as those of Whisper and NeMo, and the
//! [`Fbank`] of Kaldi, with the [`MelBank`] of filters that both use.
//!
//! Signals are `[batch, samples]` with a single channel, at the rate the model asks for; `forja-data` reads files and
//! changes their rate. All of it is made of forja's operations.

#![warn(missing_docs)]

mod kaldi;
mod log_mel;
mod mel;

pub use kaldi::{Fbank, stack_frames};
pub use log_mel::{Ends, Floor, Last, Log, LogMel, Normalize};
pub use mel::{MelBank, MelScale};

use forja::{DType, Tensor};

/// `[batch, samples]` in a type with room for the powers.
#[track_caller]
fn signals(x: &Tensor) -> Tensor {
    assert!(x.rank() == 2 && x.dtype().is_float(), "signals are floats [batch, samples], got {:?} {:?}", x.dtype(), x.shape());
    if x.dtype() == DType::F64 { x.clone() } else { x.to_dtype(DType::F32) }
}

/// A table with the type of `x`, where it is.
fn like(table: &Tensor, x: &Tensor) -> Tensor {
    table.to_dtype(x.dtype()).to_device(x.device())
}
