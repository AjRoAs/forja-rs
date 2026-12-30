//! Image operations on [`forja::Tensor`]s, on any of its devices.
//!
//! Images are `[n, c, h, w]`, as convolutions take them. What works on values is made of forja's
//! operations, so it has gradients and runs where the image is; [`connected_components`] and
//! [`resize_bytes`] always compute on the host. Overlapping boxes are `Tensor::nms`, in forja itself.
//!
//! ```
//! use forja::{Device, Tensor};
//! use forja_vision::{Connectivity, box_blur, connected_components, rgb_to_gray};
//!
//! let device = Device::cpu();
//! let photo = Tensor::ones(&[1, 3, 8, 8], &device);
//! let gray = box_blur(&rgb_to_gray(&photo), 3);
//! assert_eq!(gray.shape(), [1, 1, 8, 8]);
//!
//! let mask = Tensor::from_vec(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0], &[2, 3], &device);
//! let found = connected_components(&mask, Connectivity::Four);
//! assert_eq!(found.stats[0].len(), 3); // the background and two pixels
//! ```

#![warn(missing_docs)]

mod border;
mod bytes;
mod color;
mod components;
mod filter;
mod host;
mod median;
mod morphology;
#[cfg(feature = "image")]
mod picture;
mod transform;

pub use border::{Border, pad};
pub use bytes::{Kernel, Like, resize_bytes};
pub use color::{gray_to_rgb, hsv_to_rgb, rgb_to_gray, rgb_to_hsv};
pub use components::{Component, Components, Connectivity, connected_components};
pub use filter::{Blur, box_blur, filter2d};
pub use median::median_blur;
pub use morphology::{Element, Morphology, dilate, erode};
#[cfg(feature = "image")]
pub use picture::{Batch, Colors, Layout, Picture};
pub use transform::Affine;

use forja::{DType, Tensor};

/// The type to compare values of `ty` in: those that hold less than 32 bits have no operations of
/// their own.
fn lane(ty: DType) -> DType {
    match ty {
        DType::F64 | DType::I64 | DType::U64 => ty,
        _ if ty.is_float() => DType::F32,
        _ => DType::I32,
    }
}

/// Whether the loops of `host.rs` can take it: devices that compute in 64 bits keep their tensors
/// in host memory.
fn is_host(x: &Tensor) -> bool {
    x.device().computes(DType::F64) && !x.is_tracked()
}

/// The sizes of an `[n, c, h, w]` image.
#[track_caller]
fn sizes(x: &Tensor) -> [usize; 4] {
    match *x.shape() {
        [n, c, h, w] => [n, c, h, w],
        _ => panic!("images are [n, c, h, w], got {:?}", x.shape()),
    }
}
