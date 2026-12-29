//! The marks of a profile, for builds without `std`: there is no clock, so they do nothing.

use crate::nn::Module;

/// What a mark returns.
#[must_use = "the scope ends when this is dropped"]
pub struct Scoped;

/// Marks nothing.
#[inline]
pub fn layer<M: Module + ?Sized>(_: &M) -> Scoped {
    Scoped
}

/// Runs `f`.
#[inline]
pub fn scope<T>(_: &str, f: impl FnOnce() -> T) -> T {
    f()
}

/// Marks nothing.
#[inline]
pub fn named(_: &str) -> Scoped {
    Scoped
}

/// Notes nothing.
#[inline]
pub fn work(_flops: usize, _bytes: usize) {}

#[inline]
pub(crate) fn host(_: &'static str) -> Scoped {
    Scoped
}

#[inline]
pub(crate) fn origin() -> u64 {
    0
}

#[inline]
pub(crate) fn gradients(_: u64) -> Scoped {
    Scoped
}
