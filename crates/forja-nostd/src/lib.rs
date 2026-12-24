//! What forja uses of the standard library, for microcontrollers and other targets without it.
//!
//! Without its feature `std`, forja imports this crate under the name `std`, so its code says
//! `std::sync::Mutex` either way:
//!
//! - `core` and `alloc`, under the paths they have in `std`.
//! - [`sync`]: locks that spin. [`thread_local!`]: a single value for the whole program, because
//!   nothing here knows about threads.
//! - [`prelude`]: that of `std`, and the functions of floats ([`num::Float`]) through `libm`.
//! - [`rayon`] and [`gemm`]: the same loops and products on one thread, without SIMD.
//!
//! It needs an allocator and atomic operations on pointers. There are no files, clocks or threads.

#![no_std]

extern crate alloc;
#[cfg(any(test, feature = "threads"))]
extern crate std;

pub mod gemm;
pub mod num;
pub mod rayon;
pub mod sync;
pub mod thread;

pub use alloc::{borrow, boxed, fmt, format, rc, slice, str, string, vec};
pub use core::{
    any, arch, array, cell, char, clone, cmp, convert, default, error, f32, f64, future, hash,
    hint, iter, marker, mem, ops, option, panic, pin, ptr, result, time,
};

pub mod prelude {
    pub mod v1 {
        pub use crate::num::Float;
        pub use alloc::borrow::ToOwned;
        pub use alloc::boxed::Box;
        pub use alloc::string::{String, ToString};
        pub use alloc::vec::Vec;
        pub use core::prelude::v1::*;
    }
}

pub mod collections {
    pub use alloc::collections::*;
    pub use hashbrown::{HashMap, HashSet, hash_map, hash_set};
}

pub mod env {
    pub mod consts {
        pub const ARCH: &str = if cfg!(target_arch = "arm") {
            "arm"
        } else if cfg!(target_arch = "riscv32") {
            "riscv32"
        } else if cfg!(target_arch = "xtensa") {
            "xtensa"
        } else if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else if cfg!(target_arch = "x86_64") {
            "x86_64"
        } else {
            "unknown"
        };
    }
}

/// Checks its arguments and prints nothing: there is nowhere to.
#[macro_export]
macro_rules! eprintln {
    ($($arg:tt)*) => {
        { let _ = ::core::format_args!($($arg)*); }
    };
}

/// Whether the program was compiled for the feature: asking the CPU takes `std`.
#[macro_export]
macro_rules! is_x86_feature_detected {
    ($feature:tt) => {
        ::core::cfg!(target_feature = $feature)
    };
}
