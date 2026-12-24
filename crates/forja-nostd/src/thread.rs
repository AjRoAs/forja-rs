//! `thread_local!` without threads.

/// Declares values of a `Cell` type, as the macro of `std` does. All threads and interrupt handlers
/// share them, unless the feature `threads` is on.
#[cfg(not(any(test, feature = "threads")))]
#[macro_export]
macro_rules! thread_local {
    ($(#[$meta:meta])* $vis:vis static $name:ident: $t:ty = const { $init:expr }) => {
        $(#[$meta])* $vis static $name: $crate::thread::LocalKey<$t> = $crate::thread::LocalKey::new($init);
    };
}
#[cfg(all(feature = "threads", not(test)))]
#[macro_export]
macro_rules! thread_local {
    ($($arg:tt)*) => { $crate::thread::real::thread_local!($($arg)*); };
}
/// The standard library, for the macro above.
#[cfg(all(feature = "threads", not(test)))]
#[doc(hidden)]
pub extern crate std as real;

/// A value that the whole program shares. Every access takes a lock, so that a second core or
/// another task never sees half a value.
pub struct LocalKey<T>(crate::sync::Mutex<T>);

impl<T> LocalKey<T> {
    pub const fn new(value: T) -> LocalKey<T> {
        LocalKey(crate::sync::Mutex::new(value))
    }
}

impl<T> LocalKey<core::cell::Cell<T>> {
    pub fn get(&self) -> T
    where
        T: Copy,
    {
        self.0.held().get()
    }
    pub fn set(&self, value: T) {
        self.0.held().set(value);
    }
    pub fn replace(&self, value: T) -> T {
        self.0.held().replace(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    #[test]
    fn a_shared_value_changes_for_everybody() {
        static X: LocalKey<Cell<u32>> = LocalKey::new(Cell::new(1));
        assert_eq!(X.replace(2), 1);
        std::thread::spawn(|| X.set(X.get() + 1)).join().unwrap();
        assert_eq!(X.get(), 3);
    }
}
