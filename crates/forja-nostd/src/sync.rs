//! Locks that spin, with the methods of those in `std::sync`.
//!
//! They hold for several cores and for schedulers that interrupt a task. Two things block forever:
//! an interrupt handler that needs a lock of the code it interrupted, so handlers must not use
//! tensors, and a task that waits for one of lower priority when the scheduler never runs that one.

use core::cell::UnsafeCell;
use core::fmt;
use core::hint::spin_loop;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

pub use alloc::sync::{Arc, Weak};

pub mod atomic {
    #[cfg(not(target_has_atomic = "64"))]
    pub use super::wide::AtomicU64;
    pub use core::sync::atomic::*;
}

/// No lock is ever poisoned here. The type exists for code that asks.
pub struct PoisonError<G>(G);
pub type LockResult<G> = Result<G, PoisonError<G>>;

impl<G> PoisonError<G> {
    pub fn into_inner(self) -> G {
        self.0
    }
}
impl<G> fmt::Debug for PoisonError<G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PoisonError")
    }
}

#[derive(Default)]
pub struct Mutex<T: ?Sized> {
    locked: AtomicBool,
    value: UnsafeCell<T>,
}

// SAFETY: the lock gives the value to one thread at a time.
unsafe impl<T: ?Sized + Send> Send for Mutex<T> {}
unsafe impl<T: ?Sized + Send> Sync for Mutex<T> {}

pub struct MutexGuard<'a, T: ?Sized> {
    lock: &'a Mutex<T>,
    /// Not `Send`, as that of `std`.
    _here: PhantomData<*const ()>,
}
// SAFETY: a shared guard only gives `&T`.
unsafe impl<T: ?Sized + Sync> Sync for MutexGuard<'_, T> {}

impl<T> Mutex<T> {
    pub const fn new(value: T) -> Mutex<T> {
        Mutex {
            locked: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }
    pub fn into_inner(self) -> LockResult<T> {
        Ok(self.value.into_inner())
    }
}

impl<T: ?Sized> Mutex<T> {
    pub fn lock(&self) -> LockResult<MutexGuard<'_, T>> {
        Ok(self.held())
    }
    pub(crate) fn held(&self) -> MutexGuard<'_, T> {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spin_loop();
        }
        MutexGuard {
            lock: self,
            _here: PhantomData,
        }
    }
    pub fn get_mut(&mut self) -> LockResult<&mut T> {
        Ok(self.value.get_mut())
    }
}

impl<T: ?Sized> fmt::Debug for Mutex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Mutex")
    }
}
impl<T: ?Sized> Deref for MutexGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: the guard holds the lock.
        unsafe { &*self.lock.value.get() }
    }
}
impl<T: ?Sized> DerefMut for MutexGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as above, and the guard is borrowed exclusively.
        unsafe { &mut *self.lock.value.get() }
    }
}
impl<T: ?Sized> Drop for MutexGuard<'_, T> {
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}

/// A [`Mutex`] with the methods of a lock for many readers. A task that already reads blocks if it
/// reads again.
#[derive(Default, Debug)]
pub struct RwLock<T: ?Sized>(Mutex<T>);

impl<T> RwLock<T> {
    pub const fn new(value: T) -> RwLock<T> {
        RwLock(Mutex::new(value))
    }
}
impl<T: ?Sized> RwLock<T> {
    pub fn read(&self) -> LockResult<MutexGuard<'_, T>> {
        self.0.lock()
    }
    pub fn write(&self) -> LockResult<MutexGuard<'_, T>> {
        self.0.lock()
    }
}

const EMPTY: u8 = 0;
const BUSY: u8 = 1;
const FULL: u8 = 2;

/// A value that is written once.
pub struct OnceLock<T> {
    state: AtomicU8,
    value: UnsafeCell<Option<T>>,
}

// SAFETY: one thread writes the value, before the others see it. It may be dropped in another one.
unsafe impl<T: Send> Send for OnceLock<T> {}
unsafe impl<T: Send + Sync> Sync for OnceLock<T> {}

impl<T> OnceLock<T> {
    pub const fn new() -> OnceLock<T> {
        OnceLock {
            state: AtomicU8::new(EMPTY),
            value: UnsafeCell::new(None),
        }
    }

    pub fn get(&self) -> Option<&T> {
        if self.state.load(Ordering::Acquire) != FULL {
            return None;
        }
        // SAFETY: nobody writes a full one.
        unsafe { (*self.value.get()).as_ref() }
    }

    /// Runs `make` unless another thread already has. If it panics the value stays empty.
    pub fn get_or_init(&self, make: impl FnOnce() -> T) -> &T {
        /// Leaves the state at its second field, also when `make` unwinds.
        struct Turn<'a>(&'a AtomicU8, u8);
        impl Drop for Turn<'_> {
            fn drop(&mut self) {
                self.0.store(self.1, Ordering::Release);
            }
        }
        loop {
            if let Some(v) = self.get() {
                return v;
            }
            let turn =
                self.state
                    .compare_exchange(EMPTY, BUSY, Ordering::Acquire, Ordering::Relaxed);
            if turn.is_ok() {
                break;
            }
            spin_loop();
        }
        let mut turn = Turn(&self.state, EMPTY);
        let value = make();
        // SAFETY: only the thread that moved the state to `BUSY` gets here, and nobody reads yet.
        unsafe { *self.value.get() = Some(value) };
        turn.1 = FULL;
        drop(turn);
        self.get().expect("written above")
    }

    pub fn set(&self, value: T) -> Result<(), T> {
        let mut value = Some(value);
        self.get_or_init(|| value.take().expect("called once"));
        value.map_or(Ok(()), Err)
    }

    pub fn into_inner(self) -> Option<T> {
        self.value.into_inner()
    }
}

impl<T> Default for OnceLock<T> {
    fn default() -> OnceLock<T> {
        OnceLock::new()
    }
}
impl<T: fmt::Debug> fmt::Debug for OnceLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("OnceLock").field(&self.get()).finish()
    }
}
impl<T: Clone> Clone for OnceLock<T> {
    fn clone(&self) -> OnceLock<T> {
        self.get()
            .cloned()
            .map_or_else(OnceLock::new, OnceLock::from)
    }
}
impl<T> From<T> for OnceLock<T> {
    fn from(value: T) -> OnceLock<T> {
        OnceLock {
            state: AtomicU8::new(FULL),
            value: UnsafeCell::new(Some(value)),
        }
    }
}

#[cfg(any(test, not(target_has_atomic = "64")))]
mod wide {
    use super::{Mutex, Ordering};

    /// For CPUs whose atomic operations end at 32 bits: a number behind a lock.
    pub struct AtomicU64(Mutex<u64>);

    impl AtomicU64 {
        pub const fn new(value: u64) -> AtomicU64 {
            AtomicU64(Mutex::new(value))
        }
        pub fn load(&self, _: Ordering) -> u64 {
            *self.0.held()
        }
        pub fn store(&self, value: u64, _: Ordering) {
            *self.0.held() = value;
        }
        pub fn fetch_add(&self, more: u64, _: Ordering) -> u64 {
            let mut v = self.0.held();
            let before = *v;
            *v = before.wrapping_add(more);
            before
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::string::String;
    use std::thread::scope;

    #[test]
    fn one_thread_at_a_time() {
        let start = u64::from(u32::MAX) - 10;
        let (n, wide) = (Mutex::new(0u32), wide::AtomicU64::new(0));
        wide.store(start, Ordering::Relaxed);
        scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..10_000 {
                        *n.lock().unwrap() += 1;
                        wide.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(n.into_inner().unwrap(), 40_000);
        assert_eq!(wide.load(Ordering::Relaxed), start + 40_000);
    }

    #[test]
    fn a_value_is_made_once() {
        let (cell, made) = (OnceLock::new(), Mutex::new(0));
        scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let v = cell.get_or_init(|| {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        *made.lock().unwrap() += 1;
                        String::from("made")
                    });
                    assert_eq!(v, "made");
                });
            }
        });
        assert_eq!(*made.lock().unwrap(), 1);
        assert_eq!(cell.set("other".into()), Err("other".into()));
        assert_eq!(cell.clone().into_inner().unwrap(), "made");
    }

    #[test]
    fn a_panic_leaves_locks_usable() {
        let cell: OnceLock<u8> = OnceLock::new();
        let failed = catch_unwind(AssertUnwindSafe(|| {
            cell.get_or_init(|| panic!("no value"));
        }));
        assert!(failed.is_err());
        assert_eq!(cell.get(), None);
        assert_eq!(*cell.get_or_init(|| 7), 7);
        let m = Mutex::new(1);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            let _guard = m.lock().unwrap();
            panic!("while locked")
        }));
        assert!(failed.is_err());
        assert_eq!(*m.lock().unwrap(), 1);
    }
}
