//! Tensors, reverse-mode autograd and neural network layers in pure Rust.
//!
//! Every operation, including the ones used by gradients, goes through the small
//! [`backend::Backend`] trait, so a model trains and runs unchanged on any device.
//!
//! Shape errors are programming errors and panic with both shapes in the message.
//! Opening a device and reading files return [`Error`]. An operation that a GPU cannot do, for
//! lack of memory above all, panics too, and [`attempt`] turns that into an [`Error`].

#![cfg_attr(not(feature = "std"), no_std)]
// Parts of the kernels serve graphs, calibrations and profiles, which need `std`.
#![cfg_attr(not(feature = "std"), allow(dead_code))]

/// Without the standard library, what forja uses of it comes from this crate under the same name.
#[cfg(not(feature = "std"))]
#[macro_use]
extern crate forja_nostd as std;
#[cfg(feature = "std")]
use {::gemm, ::rayon, forja_nostd as _};
#[cfg(not(feature = "std"))]
use std::{gemm, rayon};

use std::prelude::v1::*;

pub mod backend;
pub mod blocks;
#[cfg(feature = "std")]
pub mod calibrate;
#[cfg(feature = "std")]
pub mod collective;
mod device;
pub mod distribution;
mod dtype;
mod failure;
#[cfg(feature = "std")]
pub mod graph;
#[cfg(feature = "std")]
mod hardware;
pub mod io;
pub mod nn;
pub mod optim;
#[cfg(feature = "std")]
pub mod parallel;
#[cfg(feature = "std")]
pub mod profile;
#[cfg(not(feature = "std"))]
#[path = "profile/off.rs"]
pub mod profile;
#[cfg(feature = "std")]
pub mod placement;
#[cfg(feature = "std")]
pub mod process;
mod quant;
mod rng;
pub mod scheme;
#[cfg(feature = "std")]
mod setup;
#[cfg(feature = "std")]
pub mod shard;
mod tensor;

pub use backend::cpu::set_cpu_cache;
pub use blocks::{BlockFormat, BlockWeight};
#[cfg(feature = "std")]
pub use backend::fusion::Fusion;
pub use device::{Device, DeviceInfo, DeviceKind, DeviceMemory, MemoryUsage, Status};
pub use dtype::DType;
pub use failure::attempt;
#[cfg(feature = "gpu")]
pub use wgpu;
#[cfg(feature = "std")]
pub use hardware::{Physical, Telemetry};
pub use rng::Rng;
pub use scheme::{Calibration, Granularity, QuantParams, QuantRange, QuantScheme, Quantized};
#[cfg(feature = "std")]
pub use setup::Setup;
#[cfg(feature = "std")]
pub use shard::Sharding;
pub use tensor::autocast::autocast;
pub use tensor::{custom, functional, loss};
pub use tensor::{
    Between, ConvOptions, Coordinates, Grads, GridMode, GridPadding, Interpolation, Nearest, Nms, Operand, PadMode,
    PoolOptions, PrintOptions, Resize, RoiAlign, ScatterReduce, Slice, Stft, Tensor, Tolerance, Unique, no_grad,
    set_print_options,
};

#[derive(Debug)]
pub enum Error {
    Device(String),
    /// A device has no room for a buffer. See [`attempt`].
    OutOfMemory(String),
    #[cfg(feature = "std")]
    Io(std::io::Error),
    Format(String),
    /// A matrix without the property that an operation needs, such as an inverse.
    Numeric(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Device(m) => write!(f, "device: {m}"),
            Error::OutOfMemory(m) => write!(f, "out of memory: {m}"),
            #[cfg(feature = "std")]
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Format(m) => write!(f, "format: {m}"),
            Error::Numeric(m) => write!(f, "numeric: {m}"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(feature = "std")]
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
