//! Tensors, reverse-mode autograd and neural network layers in pure Rust.
//!
//! Every operation, including the ones used by gradients, goes through the small
//! [`backend::Backend`] trait, so a model trains and runs unchanged on any device.
//!
//! Shape errors are programming errors and panic with both shapes in the message.
//! Opening a device and reading files return [`Error`].

pub mod backend;
pub mod blocks;
mod device;
mod dtype;
pub mod graph;
pub mod io;
pub mod nn;
pub mod optim;
pub mod parallel;
mod quant;
mod rng;
mod setup;
mod tensor;

pub use backend::cpu::set_cpu_cache;
pub use blocks::{BlockFormat, BlockWeight};
pub use device::{Device, DeviceInfo, DeviceKind, DeviceMemory, Status};
pub use dtype::DType;
pub use rng::Rng;
pub use setup::Setup;
pub use tensor::autocast::autocast;
pub use tensor::{custom, loss};
pub use tensor::{
    ConvOptions, Coordinates, Grads, GridMode, GridPadding, Interpolation, Nearest, Nms, Operand, PadMode,
    PoolOptions, PrintOptions, Resize, RoiAlign, ScatterReduce, Slice, Stft, Tensor, Tolerance, Unique, no_grad,
    set_print_options,
};

#[derive(Debug)]
pub enum Error {
    Device(String),
    Io(std::io::Error),
    Format(String),
    /// A matrix without the property that an operation needs, such as an inverse.
    Numeric(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Device(m) => write!(f, "device: {m}"),
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Format(m) => write!(f, "format: {m}"),
            Error::Numeric(m) => write!(f, "numeric: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Compiles and runs the README example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
