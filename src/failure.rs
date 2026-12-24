//! Failures of a device, such as a GPU that runs out of memory, as errors: [`attempt`].

use std::prelude::v1::*;
use crate::{Error, Result};
#[cfg(feature = "std")]
use std::cell::Cell;
#[cfg(feature = "std")]
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

#[cfg(feature = "std")]
thread_local!(static ATTEMPTING: Cell<bool> = const { Cell::new(false) });

/// Runs `f` and returns the failures of a device in it as an [`Error`], where they would otherwise
/// panic: [`Error::OutOfMemory`] when a GPU has no room for a result, [`Error::Device`] when a
/// driver fails.
///
/// Every operation on tensors can fail that way, so none returns a [`Result`]: wrap the part of a
/// program that can do something about it, such as trying again with a smaller batch.
///
/// ```
/// use forja::{Device, Error, Tensor, attempt};
/// let device = Device::cpu();
/// let run = |batch: usize| Tensor::ones(&[batch, 16], &device).sum().item();
/// let mut batch = 64;
/// let total = loop {
///     match attempt(|| run(batch)) {
///         Err(Error::OutOfMemory(_)) if batch > 1 => batch /= 2,
///         other => break other?,
///     }
/// };
/// assert_eq!(total, 1024.0);
/// # Ok::<(), Error>(())
/// ```
///
/// - Tensors, layers and the device can be used after an [`Error::OutOfMemory`]. An optimizer step
///   that is cut short leaves some parameters updated and others not.
/// - Any other panic, such as one for shapes that do not match, goes on as if `attempt` were not
///   there. So do failures in threads that `f` starts, unless they call `attempt` themselves.
/// - Operations that a GPU has [put off](crate::Fusion) run before it returns, as far as somebody
///   still holds their results.
/// - It needs `panic = "unwind"`, the default everywhere but in WebAssembly, and the feature `std`:
///   without it `attempt` only runs `f`.
/// - The CPU has no such error: when the memory of the host ends, the system stops the program.
pub fn attempt<T>(f: impl FnOnce() -> T) -> Result<T> {
    caught(|| {
        let out = f();
        #[cfg(feature = "std")]
        crate::backend::fusion::settle_all();
        out
    })
}

/// [`attempt`](crate::attempt) for a backend, or for who calls one: it does not run what was
/// [put off](crate::Fusion), whose failures belong to whoever needs it later.
#[cfg(feature = "std")]
pub fn caught<T>(f: impl FnOnce() -> T) -> Result<T> {
    let before = ATTEMPTING.replace(true);
    let result = catch_unwind(AssertUnwindSafe(f));
    ATTEMPTING.set(before);
    result.map_err(|payload| match payload.downcast::<Error>() {
        Ok(e) => *e,
        Err(other) => resume_unwind(other),
    })
}

/// Nothing stops a panic here.
#[cfg(not(feature = "std"))]
pub(crate) fn caught<T>(f: impl FnOnce() -> T) -> Result<T> {
    Ok(f())
}

/// Ends an operation that the device could not do: a panic with the message of the error, which
/// [`attempt`](crate::attempt) returns. For backends outside forja too, as `backend::fail`.
#[track_caller]
pub fn fail(e: Error) -> ! {
    #[cfg(feature = "std")]
    if ATTEMPTING.get() {
        // Without the message that a panic prints: the caller of `attempt` has the error.
        resume_unwind(Box::new(e));
    }
    panic!("{e}")
}

/// Locks what stays consistent when an operation is cut short, which poisons the mutex.
pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn only_device_failures_become_errors() {
        let out = attempt(|| -> u8 { fail(Error::OutOfMemory("full".into())) });
        assert!(matches!(out, Err(Error::OutOfMemory(m)) if m == "full"));
        // An attempt inside another one does not switch it off.
        let nested = attempt(|| -> u8 {
            assert_eq!(attempt(|| 3).unwrap(), 3);
            fail(Error::Device("lost".into()))
        });
        assert!(matches!(nested, Err(Error::Device(_))));
        let other = catch_unwind(|| attempt(|| panic!("shapes")));
        assert_eq!(*other.unwrap_err().downcast::<&str>().unwrap(), "shapes");
        // Outside, the message of the panic is that of the error.
        let plain = catch_unwind(|| fail(Error::Device("lost".into())));
        assert_eq!(
            *plain.unwrap_err().downcast::<String>().unwrap(),
            "device: lost"
        );
    }
}
