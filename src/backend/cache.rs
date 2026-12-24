//! Compiled kernels on disk, so that a program compiles them only the first time it runs.
//!
//! A file holds one program for one device. Its name is a hash of all that it depends on: the
//! source, the options, the device and the version of its driver. After a change in any of them the
//! old file is not found, and [`prune`] deletes it some day.
//!
//! | Variable | Effect |
//! |---|---|
//! | `FORJA_CACHE_DIR` | The directory, instead of `forja` in the cache directory of the user |
//! | `FORJA_CACHE=0` | Nothing is read or written |
//!
//! Copying the directory to a machine with the same device and driver takes the kernels there.
//! Whoever can write in it can run code on the device, as with the caches of the drivers.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, SystemTime};

const MAGIC: &[u8; 8] = b"forjakc1";

/// Where compiled kernels are kept. `None` if the cache is off or the system has no place for it.
pub fn dir() -> Option<PathBuf> {
    if cfg!(target_arch = "wasm32") || std::env::var_os("FORJA_CACHE").is_some_and(|v| v == "0") {
        return None;
    }
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = var("FORJA_CACHE_DIR") {
        return Some(dir);
    }
    let base = if cfg!(windows) {
        var("LOCALAPPDATA")?
    } else if cfg!(target_vendor = "apple") {
        var("HOME")?.join("Library/Caches")
    } else {
        var("XDG_CACHE_HOME").or_else(|| Some(var("HOME")?.join(".cache")))?
    };
    Some(base.join("forja"))
}

/// FNV-1a in 128 bits.
fn hash<'a>(parts: impl Iterator<Item = &'a [u8]>) -> u128 {
    let mut h = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d_u128;
    let mut add = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ u128::from(b)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
    };
    for p in parts {
        add(p);
        // So that moving text from one part to the next changes the hash.
        add(&(p.len() as u64).to_le_bytes());
    }
    h
}

/// The entry for a program that depends on `parts`.
pub(crate) struct Entry(Option<PathBuf>);

impl Entry {
    pub fn new(api: &str, parts: &[&str]) -> Entry {
        let all = std::iter::once(api)
            .chain(parts.iter().copied())
            .map(str::as_bytes);
        Entry(dir().map(|d| d.join(format!("{api}-{:032x}.bin", hash(all)))))
    }

    /// The program, if it is there and whole.
    pub fn load(&self) -> Option<Vec<u8>> {
        let path = self.0.as_ref()?;
        let mut data = fs::read(path).ok()?;
        let sum = data.get(8..24)?;
        if data[..8] != *MAGIC || hash(std::iter::once(&data[24..])).to_le_bytes() != *sum {
            return None;
        }
        // For `prune`: when the file was last of use. It may belong to somebody else.
        let now = fs::FileTimes::new().set_modified(SystemTime::now());
        let _ = fs::File::options()
            .append(true)
            .open(path)
            .and_then(|f| f.set_times(now));
        Some(data.split_off(24))
    }

    /// Keeps a program. Without room or permission it is compiled again next time.
    pub fn store(&self, program: &[u8]) {
        let Some(path) = &self.0 else { return };
        let write = || -> io::Result<()> {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = path.parent().expect("a file in a directory");
            fs::create_dir_all(dir)?;
            let sum = hash(std::iter::once(program)).to_le_bytes();
            // Renamed when complete, since other programs may be reading.
            let number = NEXT.fetch_add(1, Ordering::Relaxed);
            let part = dir.join(format!("{}-{number}.part", std::process::id()));
            let done = fs::write(&part, [&MAGIC[..], &sum, program].concat())
                .and_then(|()| fs::rename(&part, path));
            if done.is_err() {
                let _ = fs::remove_file(&part);
            }
            done
        };
        let _ = write();
    }
}

/// Deletes the programs that nobody has used for `unused`, and returns how many files and bytes
/// went. With [`Duration::ZERO`], all.
pub fn prune(unused: Duration) -> io::Result<(usize, u64)> {
    let (mut files, mut bytes) = (0, 0);
    let list = match dir().map(fs::read_dir) {
        None => return Ok((0, 0)),
        Some(Err(e)) if e.kind() == io::ErrorKind::NotFound => return Ok((0, 0)),
        Some(list) => list?,
    };
    for entry in list {
        let entry = entry?;
        let name = entry.file_name();
        let ours = name
            .to_str()
            .is_some_and(|n| n.ends_with(".bin") || n.ends_with(".part"));
        let Ok(meta) = entry.metadata() else { continue };
        let age = meta
            .modified()
            .ok()
            .and_then(|t| t.elapsed().ok())
            .unwrap_or_default();
        if ours && meta.is_file() && age >= unused && fs::remove_file(entry.path()).is_ok() {
            files += 1;
            bytes += meta.len();
        }
    }
    Ok((files, bytes))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_program_is_not_loaded() {
        let path = std::env::temp_dir().join(format!("forja-cache-{}.bin", std::process::id()));
        let entry = Entry(Some(path.clone()));
        assert!(entry.load().is_none());
        entry.store(b"program");
        assert_eq!(entry.load().unwrap(), b"program");
        let good = fs::read(&path).unwrap();
        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 1;
            fs::write(&path, &bad).unwrap();
            assert!(entry.load().is_none(), "byte {i}");
            fs::write(&path, &good[..i]).unwrap();
            assert!(entry.load().is_none(), "{i} bytes");
        }
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn every_part_counts() {
        let of = |parts: &[&str]| hash(parts.iter().map(|p| p.as_bytes()));
        assert_ne!(of(&["ab", "c"]), of(&["a", "bc"]));
        assert_ne!(of(&["a"]), of(&["a", ""]));
        // The published value for one byte, before the length that is added after it.
        let mut h = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d_u128 ^ u128::from(b'a');
        h = h.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        assert_eq!(h, 0xd228_cb69_6f1a_8caf_7891_2b70_4e4a_8964);
    }
}
