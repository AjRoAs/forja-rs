//! Reads that go around the memory of the system.

use super::{Link, Route, samples};
use crate::{Error, Result};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

/// Such reads start at a multiple of this, into memory aligned to it, and have a multiple of it.
const ALIGN: usize = 4 << 10;
const SIZES: [usize; 5] = [ALIGN, 64 << 10, 1 << 20, 4 << 20, 16 << 20];

/// The flag that asks for them, in the systems where the standard library takes one.
const AROUND: Option<u32> = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    Some(0o40000) // O_DIRECT
} else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
    Some(0o200000)
} else if cfg!(windows) {
    Some(0x2000_0000) // FILE_FLAG_NO_BUFFERING
} else {
    None
};

fn open(path: &Path, flags: u32) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut options, flags as i32);
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::custom_flags(&mut options, flags);
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = flags;
    options.open(path)
}

pub(super) fn measure(path: &Path) -> Result<Link> {
    let mut store = vec![0u8; SIZES[SIZES.len() - 1] + ALIGN];
    let start = store.as_ptr().align_offset(ALIGN);
    let store = &mut store[start..];
    // A file system may refuse the flag when opening or when reading.
    let around = AROUND.and_then(|flag| {
        let mut file = open(path, flag).ok()?;
        file.read_exact(&mut store[..ALIGN]).ok()?;
        Some(file)
    });
    let route = match around {
        Some(_) => Route::Disk,
        None => Route::Cached,
    };
    let mut file = around.map_or_else(|| File::open(path), Ok)?;
    let len = file.metadata()?.len();
    let sizes = SIZES.map(|s| (s, 2 * s as u64 <= len));
    let sizes: Vec<usize> = sizes.iter().filter(|s| s.1).map(|s| s.0).collect();
    if sizes.len() < 2 {
        let why = format!("{}: too short to measure the disk", path.display());
        return Err(Error::Format(why));
    }
    let mut turn = 0u64;
    let taken = samples(&sizes, |bytes| {
        // Another place each time, far from the one before: the disk also reads ahead.
        turn += 1;
        let places = (len - bytes as u64) / ALIGN as u64 + 1;
        let place = turn.wrapping_mul(0x9e37_79b9_7f4a_7c15) % places;
        let begin = Instant::now();
        file.seek(SeekFrom::Start(place * ALIGN as u64))?;
        file.read_exact(&mut store[..bytes])?;
        Ok(begin.elapsed())
    })?;
    Ok(Link::fit(taken, route))
}
