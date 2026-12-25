//! Compiled kernels on disk, so that a program compiles them only the first time it runs.
//!
//! A file holds one program for one device. Its name is a hash of all that it depends on: the
//! source, the options, the device and the version of its driver. After a change in any of them the
//! old file is not found, and is deleted some day.
//!
//! A thread of its own writes them, so that computing never waits for the disk. What a program has
//! not written when it ends is compiled again next time, unless it calls [`settle`] before. That
//! thread also keeps the directory below its limit, deleting what was used longest ago.
//!
//! | Variable | Effect |
//! |---|---|
//! | `FORJA_CACHE_DIR` | The directory, instead of `forja` in the cache directory of the user |
//! | `FORJA_CACHE_MB` | Its limit, instead of 256 MiB |
//! | `FORJA_CACHE=0` | Nothing is read or written |
//!
//! Copying the directory to a machine with the same device and driver takes the kernels there.
//! Whoever can write in it can run code on the device, as with the caches of the drivers.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::{Duration, SystemTime};

const MAGIC: &[u8; 8] = b"forjakc1";
/// Programs that may wait to be written. With a disk that is slower than that, the rest is lost.
const WAITING: usize = 1024;
/// How exact the time of the last use is. Noting it is a write too.
const HOUR: Duration = Duration::from_secs(3600);
/// Age of a file being written that nobody can be writing any more.
const ORPHAN: Duration = Duration::from_secs(600);
/// Time between two looks at the whole directory, of all programs together, and the part of the
/// limit that one of them writes without looking.
const TIDY: Duration = Duration::from_secs(600);
const TIDY_PART: u64 = 16;
/// The file whose time is that of the last look.
const TIDIED: &str = "tidied";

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
        // When the file was last of use. It may belong to somebody else.
        if fs::metadata(path).is_ok_and(|m| age(&m) >= HOUR) {
            let now = fs::FileTimes::new().set_modified(SystemTime::now());
            let _ = fs::File::options()
                .append(true)
                .open(path)
                .and_then(|f| f.set_times(now));
        }
        Some(data.split_off(24))
    }

    /// Keeps a program, soon. Without room or permission it is compiled again next time.
    pub fn store(&self, program: Vec<u8>) {
        let Some(path) = &self.0 else { return };
        if let Some(writer) = WRITER.get_or_init(start) {
            let _ = writer.try_send(Job::Write(path.clone(), program));
        }
    }
}

enum Job {
    Write(PathBuf, Vec<u8>),
    Settle(SyncSender<()>),
}

static WRITER: OnceLock<Option<SyncSender<Job>>> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);

fn start() -> Option<SyncSender<Job>> {
    let (to, jobs) = sync_channel(WAITING);
    let thread = std::thread::Builder::new().name("forja-cache".into());
    thread.spawn(move || work(jobs)).ok().map(|_| to)
}

fn work(jobs: Receiver<Job>) {
    let mut number = 0;
    // Bytes since this program last looked at the whole directory.
    let mut since = None;
    for job in jobs {
        let (path, program) = match job {
            Job::Write(path, program) => (path, program),
            Job::Settle(done) => {
                let _ = done.send(());
                continue;
            }
        };
        let Some(dir) = path.parent() else { continue };
        let part = dir.join(format!("{}-{number}.part", std::process::id()));
        number += 1;
        let Ok(bytes) = write(&path, &part, &program) else {
            let _ = fs::remove_file(&part);
            continue;
        };
        WRITTEN.fetch_add(bytes, Ordering::Relaxed);
        let limit = limit();
        let much = since.is_some_and(|s| s + bytes > limit / TIDY_PART);
        if much || since.is_none() && is_due(dir) {
            let _ = tidy(dir, limit);
            since = Some(0);
        } else {
            since = Some(since.unwrap_or(0) + bytes);
        }
    }
}

fn write(path: &Path, part: &Path, program: &[u8]) -> io::Result<u64> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let sum = hash(std::iter::once(program)).to_le_bytes();
    let data = [&MAGIC[..], &sum, program].concat();
    // Renamed when complete, since other programs may be reading.
    fs::write(part, &data)?;
    fs::rename(part, path)?;
    Ok(data.len() as u64)
}

/// Waits until everything compiled so far is on disk. For programs that end right after, or that
/// copy the directory.
pub fn settle() {
    if let Some(Some(writer)) = WRITER.get() {
        let (done, wait) = sync_channel(1);
        if writer.send(Job::Settle(done)).is_ok() {
            let _ = wait.recv();
        }
    }
}

/// Bytes that this program has written to the directory.
pub fn written() -> u64 {
    WRITTEN.load(Ordering::Relaxed)
}

fn limit() -> u64 {
    let mb = std::env::var("FORJA_CACHE_MB").ok();
    mb.and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(256)
        .saturating_mul(1 << 20)
}

fn age(meta: &fs::Metadata) -> Duration {
    let since = meta.modified().ok().and_then(|t| t.elapsed().ok());
    since.unwrap_or_default()
}

/// Whether it is time for [`tidy`]. Then it is not for the other programs.
fn is_due(dir: &Path) -> bool {
    let mark = dir.join(TIDIED);
    let due = fs::metadata(&mark).map_or(true, |m| age(&m) >= TIDY);
    // Writing nothing over nothing would not change its time.
    due && fs::File::create(&mark)
        .and_then(|f| f.set_modified(SystemTime::now()))
        .is_ok()
}

struct Kept {
    path: PathBuf,
    bytes: u64,
    age: Duration,
    part: bool,
}

/// The files of the cache in a directory, which may have others.
fn list(dir: &Path) -> io::Result<Vec<Kept>> {
    let list = match fs::read_dir(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        list => list?,
    };
    let mut all = Vec::new();
    for entry in list {
        let entry = entry?;
        let name = entry.file_name();
        let Some(part) = name.to_str().and_then(ours) else {
            continue;
        };
        // Another program may have deleted it meanwhile.
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_file() {
            let (path, bytes, age) = (entry.path(), meta.len(), age(&meta));
            all.push(Kept {
                path,
                bytes,
                age,
                part,
            });
        }
    }
    Ok(all)
}

/// Whether a file is of the cache by its name, and then whether it is one being written.
fn ours(name: &str) -> Option<bool> {
    let (name, kind) = name.rsplit_once('.')?;
    let (first, last) = name.rsplit_once('-')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match kind {
        "bin" => (last.len() == 32 && last.bytes().all(|b| b.is_ascii_hexdigit())).then_some(false),
        "part" => (digits(first) && digits(last)).then_some(true),
        _ => None,
    }
}

/// Deletes what programs left half written and, above `limit` bytes, what was used longest ago, down
/// to three quarters of it.
fn tidy(dir: &Path, limit: u64) -> io::Result<()> {
    let mut all = list(dir)?;
    all.retain(|f| {
        if f.part && f.age >= ORPHAN {
            let _ = fs::remove_file(&f.path);
        }
        !f.part
    });
    let mut total: u64 = all.iter().map(|f| f.bytes).sum();
    if total > limit {
        all.sort_by_key(|f| std::cmp::Reverse(f.age));
        for f in all {
            if total <= limit / 4 * 3 {
                break;
            }
            if fs::remove_file(&f.path).is_ok() {
                total -= f.bytes;
            }
        }
    }
    Ok(())
}

/// Deletes the programs that nobody has used for `unused`, to the hour, and returns how many files
/// and bytes went. With [`Duration::ZERO`], all.
pub fn prune(unused: Duration) -> io::Result<(usize, u64)> {
    let (mut files, mut bytes) = (0, 0);
    let Some(dir) = dir() else { return Ok((0, 0)) };
    for f in list(&dir)? {
        if f.age >= unused && fs::remove_file(&f.path).is_ok() {
            files += 1;
            bytes += f.bytes;
        }
    }
    Ok((files, bytes))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    /// A directory of its own, empty.
    fn place(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("forja-cache-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn name(i: u32) -> String {
        format!("wgpu-{i:032x}.bin")
    }

    #[test]
    fn a_damaged_program_is_not_loaded() {
        let dir = place("damaged");
        let path = dir.join(name(0));
        let entry = Entry(Some(path.clone()));
        assert!(entry.load().is_none());
        entry.store(b"program".to_vec());
        settle();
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
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_oldest_goes_first_and_only_what_is_ours() {
        let dir = place("tidy");
        let make = |name: &str, bytes: usize, minutes: u64| {
            fs::write(dir.join(name), vec![0; bytes]).unwrap();
            let file = fs::File::options()
                .append(true)
                .open(dir.join(name))
                .unwrap();
            file.set_modified(SystemTime::now() - Duration::from_secs(60 * minutes))
                .unwrap();
        };
        // The higher the number, the older.
        for i in 0..10 {
            make(&name(i), 100, 60 * u64::from(i));
        }
        make("12-0.part", 1000, 60);
        make("12-1.part", 1000, 1);
        make("model.bin", 1000, 9000);
        make("my-weights.bin", 1000, 9000);
        make("film-1.part", 1000, 9000);
        let left = || {
            let mut all: Vec<_> = fs::read_dir(&dir).unwrap().flatten().collect();
            all.sort_by_key(|e| e.file_name());
            all.into_iter()
                .map(|e| e.file_name().into_string().unwrap())
                .collect::<Vec<_>>()
        };
        let others = ["12-1.part", "film-1.part", "model.bin", "my-weights.bin"].map(String::from);
        let with = |n| {
            others
                .iter()
                .cloned()
                .chain((0..n).map(name))
                .collect::<Vec<_>>()
        };
        tidy(&dir, 1000).unwrap();
        assert_eq!(left(), with(10));
        tidy(&dir, 800).unwrap();
        assert_eq!(left(), with(6));
        assert!(is_due(&dir) && !is_due(&dir));
        make(TIDIED, 0, 60);
        assert!(is_due(&dir) && !is_due(&dir));
        fs::remove_dir_all(&dir).unwrap();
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
