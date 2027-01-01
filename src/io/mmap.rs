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
    /// To tell the system which parts of the file it can forget.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    file: Option<File>,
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
                #[cfg(any(target_os = "linux", target_os = "android"))]
                file: None,
            });
        }
        let len = usize::try_from(len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file too large to map"))?;
        os::map(file, len).map(|ptr| Mapping {
            ptr,
            len,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            file: file.try_clone().ok(),
        })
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

/// A multiple of the pages of the system, which are larger than 4 KiB in some that are not x86.
const PAGE: usize = if cfg!(target_arch = "x86_64") { 4096 } else { 64 * 1024 };

/// Advice to the system about some bytes. It may ignore it, and nothing depends on it but the time.
impl Mapping {
    /// They will be read soon: the system brings them from the file, without waiting.
    pub(crate) fn will_need(&self, bytes: std::ops::Range<usize>) {
        self.advise(bytes, true)
    }

    /// They will not be read for a while: their memory goes before any other.
    pub(crate) fn done_with(&self, bytes: std::ops::Range<usize>) {
        self.advise(bytes, false)
    }

    /// What is around what is read of them is not wanted: the system does not bring it too. Only for what
    /// [`Mapping::will_need`] asks for before it is read, because otherwise each page is read on its own.
    pub(crate) fn exactly(&self, bytes: std::ops::Range<usize>) {
        let (from, to) = (bytes.start.next_multiple_of(PAGE), bytes.end / PAGE * PAGE);
        if from < to && to <= self.len {
            // SAFETY: as in `advise`.
            unsafe { os::scattered(self.ptr.add(from), to - from) };
        }
    }

    fn advise(&self, bytes: std::ops::Range<usize>, soon: bool) {
        assert!(bytes.start <= bytes.end && bytes.end <= self.len);
        // What is wanted takes whole pages; what is not leaves the neighbours alone.
        let (from, to) = match soon {
            true => (bytes.start / PAGE * PAGE, bytes.end),
            false => (bytes.start.next_multiple_of(PAGE), bytes.end / PAGE * PAGE),
        };
        if from < to {
            // SAFETY: inside the mapping, which starts at a page, and reading it is all that anyone does.
            unsafe { os::advise(self.ptr.add(from), to - from, soon) };
            // Where no memory is left the system gives up reading ahead, and then each page is read on its own: what is
            // done with has to go now, not when it is missed. It only forgets what no process has mapped.
            #[cfg(any(target_os = "linux", target_os = "android"))]
            if let Some(file) = self.file.as_ref().filter(|_| !soon) {
                os::forget(file, from, to - from);
            }
        }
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
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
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

    pub unsafe fn advise(ptr: *const u8, len: usize, soon: bool) {
        const MADV_WILLNEED: c_int = 3;
        // The pages of a file that is only read stay in it: this takes them out of this mapping.
        const MADV_DONTNEED: c_int = 4;
        unsafe {
            let _ = madvise(ptr as *mut c_void, len, if soon { MADV_WILLNEED } else { MADV_DONTNEED });
        }
    }

    pub unsafe fn scattered(ptr: *const u8, len: usize) {
        const MADV_RANDOM: c_int = 1;
        unsafe {
            let _ = madvise(ptr as *mut c_void, len, MADV_RANDOM);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn forget(file: &File, at: usize, len: usize) {
        unsafe extern "C" {
            fn posix_fadvise(fd: c_int, at: i64, len: i64, advice: c_int) -> c_int;
        }
        const POSIX_FADV_DONTNEED: c_int = 4;
        // SAFETY: an open descriptor, and it changes nothing that a program sees.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), at as i64, len as i64, POSIX_FADV_DONTNEED);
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
        fn GetCurrentProcess() -> *mut c_void;
        fn PrefetchVirtualMemory(process: *mut c_void, count: usize, ranges: *const Range, flags: u32) -> i32;
        fn VirtualUnlock(base: *mut c_void, bytes: usize) -> i32;
    }

    /// `WIN32_MEMORY_RANGE_ENTRY`.
    #[repr(C)]
    struct Range {
        base: *const c_void,
        bytes: usize,
    }

    pub unsafe fn advise(ptr: *const u8, len: usize, soon: bool) {
        unsafe {
            if soon {
                let _ = PrefetchVirtualMemory(GetCurrentProcess(), 1, &Range { base: ptr.cast(), bytes: len }, 0);
            } else {
                // Pages that are not locked leave the working set, and their memory is the next to be used.
                let _ = VirtualUnlock(ptr as *mut c_void, len);
            }
        }
    }

    /// Windows has no such advice for a part of a file.
    pub unsafe fn scattered(_ptr: *const u8, _len: usize) {}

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

    pub unsafe fn advise(_ptr: *const u8, _len: usize, _soon: bool) {}

    pub unsafe fn scattered(_ptr: *const u8, _len: usize) {}

    pub unsafe fn unmap(_ptr: *const u8, _len: usize) {}
}
