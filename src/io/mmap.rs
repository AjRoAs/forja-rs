//! Read-only memory-mapped files, with no crate dependencies.
//!
//! Only 64-bit Unix and Windows map files: 32-bit address spaces cannot hold large checkpoints,
//! and other targets fall back to [`std::fs::File`] reads in [`super::source::Source`].

use std::fs::File;
use std::io;
use std::ptr::NonNull;

/// A read-only mapping of a whole file. Multiple processes mapping the same file share its clean
/// pages in the operating system's page cache.
pub struct Mapping {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only and stays alive until `Drop` unmaps it.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Maps `file` of `len` bytes read-only. Returns `Err` on unsupported platforms or when the OS
    /// refuses to map the file (for example a pipe or a file larger than `usize::MAX`), so the
    /// caller can fall back to normal reads.
    pub fn open(file: &File, len: u64) -> io::Result<Mapping> {
        if len == 0 {
            return Ok(Mapping {
                ptr: NonNull::<u32>::dangling().as_ptr().cast(),
                len: 0,
            });
        }
        let len = usize::try_from(len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file too large to map"))?;
        os::map(file, len).map(|ptr| Mapping { ptr, len })
    }

    /// Length of the mapped region in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the mapped region has zero bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The mapped file contents as a read-only byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `os::map` returned a readable mapping of `self.len` bytes that stays valid until
        // `Drop`. Concurrent external truncation of the file is outside Rust's memory model, as
        // with every file-backed mmap in safetensors and llama.cpp.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came from `os::map` and are unmapped once here.
            unsafe { os::unmap(self.ptr, self.len) };
        }
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod os {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: c_int = 1;
    const MAP_SHARED: c_int = 1;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    pub fn map(file: &File, len: usize) -> io::Result<*const u8> {
        // SAFETY: `file.as_raw_fd()` is an open descriptor, `len > 0`, and `offset == 0`.
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            Err(io::Error::last_os_error())
        } else {
            Ok(ptr.cast())
        }
    }

    pub unsafe fn unmap(ptr: *const u8, len: usize) {
        unsafe {
            let _ = munmap(ptr as *mut c_void, len);
        }
    }
}

#[cfg(all(windows, target_pointer_width = "64"))]
mod os {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            attrs: *mut c_void,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(base: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub fn map(file: &File, _len: usize) -> io::Result<*const u8> {
        // SAFETY: `file.as_raw_handle()` is an open file handle of non-zero length. The section
        // handle is closed right after `MapViewOfFile`; Windows keeps the section alive while the
        // view is mapped.
        unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            let err = if view.is_null() {
                Some(io::Error::last_os_error())
            } else {
                None
            };
            let _ = CloseHandle(mapping);
            match err {
                Some(e) => Err(e),
                None => Ok(view.cast()),
            }
        }
    }

    pub unsafe fn unmap(ptr: *const u8, _len: usize) {
        unsafe {
            let _ = UnmapViewOfFile(ptr.cast());
        }
    }
}

#[cfg(not(all(any(unix, windows), target_pointer_width = "64")))]
mod os {
    use std::fs::File;
    use std::io;

    pub fn map(_file: &File, _len: usize) -> io::Result<*const u8> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "memory mapping is not supported on this target",
        ))
    }

    pub unsafe fn unmap(_ptr: *const u8, _len: usize) {}
}
