//! Tensors, reverse-mode autograd and neural network layers in pure Rust.
//!
//! Every operation, including the ones used by gradients, goes through the small
//! [`backend::Backend`] trait, so a model trains and runs unchanged on any device.
//!
//! # Tensors
//!
//! A [`Tensor`] lives on a [`Device`]. Operations are methods or operators, shapes broadcast as in
//! NumPy, and negative axes count from the last. Reductions over one axis keep it with size 1.
//! Cloning a tensor or a device is cheap and shares the data.
//!
//! ```
//! use forja::{Device, Tensor};
//!
//! let device = Device::cpu(); // or Device::best(), or Device::open("cuda:0")?
//! let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2], &device);
//! let y = (&x * 2.0).matmul(&x) + 1.0;
//! assert_eq!(y.to_vec(), [15.0, 21.0, 31.0, 45.0]);
//! assert_eq!(x.sum_axis(-1).shape(), [2, 1]);
//! assert_eq!(x.sum().item(), 10.0);
//! ```
//!
//! [`Tensor::to_vec`] and [`Tensor::item`] wait for the device; the rest only start work on it.
//!
//! # Training
//!
//! [`Tensor::backward`] returns the gradients instead of storing them, so there is nothing to set to
//! zero between steps. Random numbers come from an [`Rng`] that the caller keeps: the same seed gives
//! the same numbers on every device.
//!
//! ```
//! use forja::nn::{Activation, Linear, Module};
//! use forja::{Device, Rng, Tensor, optim::AdamW};
//!
//! struct Mlp {
//!     hidden: Linear,
//!     act: Activation,
//!     out: Linear,
//! }
//!
//! impl Module for Mlp {
//!     fn forward(&self, x: &Tensor) -> Tensor {
//!         self.out.forward(&self.act.forward(&self.hidden.forward(x)))
//!     }
//!     forja::submodules!(hidden, act, out); // writes `params` and the rest
//! }
//!
//! let (device, mut rng) = (Device::cpu(), Rng::new(0));
//! let model = Mlp {
//!     hidden: Linear::new(2, 16, true, &mut rng, &device),
//!     act: Activation::Relu,
//!     out: Linear::new(16, 2, true, &mut rng, &device),
//! };
//! let mut optimizer = AdamW::new(model.params(), 1e-2, 0.0);
//!
//! // Whether two bits differ.
//! let x = Tensor::from_vec(vec![0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2], &device);
//! let classes = [0, 1, 1, 0];
//! let first = model.forward(&x).cross_entropy(&classes).item();
//! for _ in 0..200 {
//!     let loss = model.forward(&x).cross_entropy(&classes);
//!     optimizer.step(&loss.backward());
//! }
//!
//! // Without `no_grad` the result would keep what its gradients need.
//! let last = forja::no_grad(|| model.forward(&x).cross_entropy(&classes)).item();
//! assert!(last < 0.1 * first);
//! ```
//!
//! # Weights
//!
//! Layers use the names and shapes of PyTorch. [`io::save_params`] and [`io::load_params`] keep the
//! parameters of a model, [`io::save_checkpoint`] those and the optimizer, and [`io::Weights`] opens
//! any of the formats forja reads, telling them apart by their contents.
//!
//! ```
//! use forja::{Device, Rng, io, nn::{Linear, Module}};
//!
//! let (device, mut rng) = (Device::cpu(), Rng::new(0));
//! let [saved, other] = [0, 1].map(|_| Linear::new(4, 2, true, &mut rng, &device));
//! let path = std::env::temp_dir().join(format!("forja-guide-{}.safetensors", std::process::id()));
//! io::save_params(&path, &saved.params())?;
//! io::load_params(&path, &other.params())?;
//! assert_eq!(saved.weight.get().to_vec(), other.weight.get().to_vec());
//!
//! let weights = io::Weights::open(&path)?;
//! assert_eq!(weights.tensor("weight")?.shape(), [2, 4]);
//! # drop(weights);
//! # std::fs::remove_file(&path)?;
//! # Ok::<(), forja::Error>(())
//! ```
//!
//! # Errors
//!
//! - Shapes and types that do not match are errors of the program, and panic with both in the message.
//! - Opening a device and reading files return an [`Error`].
//! - An operation that a GPU cannot do, for lack of memory above all, panics too, and [`attempt`]
//!   turns that into an [`Error`].
//!
//! # Where to look
//!
//! | For | See |
//! |---|---|
//! | Operations | [`Tensor`], [`loss`], [`functional`] for second derivatives |
//! | Layers, freezing, LoRA, attention and its caches | [`nn`] |
//! | Optimizers, schedules, gradient clipping | [`optim`] |
//! | Files of weights, in any format | [`io`] |
//! | Devices and what they have free | [`Device`]; [`Setup`] for the options of a program |
//! | Half precision | [`autocast`], [`DType`] |
//! | Quantized weights and activations | [`scheme`], [`blocks`], [`calibrate`], [`Tensor::quantize`] |
//! | ONNX models, and models as graphs | [`graph`] |
//! | A model on several devices | [`placement`] to run it; [`parallel`], [`shard`] and [`process`] to train it |
//! | How long each layer takes | [`profile`] |
//! | How fast data moves between devices, and moving it faster | [`links`], [`stream`] |
//! | What crosses between layers, and the best way to share them out | [`flow`] |
//! | A kernel or an operation from outside | [`custom`] |
//! | Another kind of hardware | [`backend::Backend`] |

#![warn(missing_docs)]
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
pub mod flow;
#[cfg(feature = "std")]
pub mod graph;
#[cfg(feature = "std")]
mod hardware;
pub mod io;
#[cfg(feature = "std")]
pub mod links;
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
#[cfg(feature = "std")]
pub mod stream;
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

/// Why something of this library failed.
#[derive(Debug)]
pub enum Error {
    /// A device that does not exist, cannot be opened or failed while computing.
    Device(String),
    /// A device has no room for a buffer. See [`attempt`].
    OutOfMemory(String),
    /// A file that could not be read or written.
    #[cfg(feature = "std")]
    Io(std::io::Error),
    /// A file or a text whose contents are not what they should be.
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

/// A result with the [`Error`] of this library.
pub type Result<T> = std::result::Result<T, Error>;

/// Compiles and runs the README example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
