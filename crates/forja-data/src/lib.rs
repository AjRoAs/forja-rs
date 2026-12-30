//! Datasets and data loading for forja.
//!
//! A [`Dataset`] is random access by index. [`Transform`] adds lazy views (map, shuffle, select,
//! slice, sample, windows) and [`DataLoader`] turns a dataset into batches, on as many threads as
//! asked. The order of an epoch depends only on the seed and the epoch, so a run resumes at the
//! same batch whatever the number of threads.
//!
//! [`augment`] changes batches at random, on the device.
//!
//! Sources with dependencies are behind features: `vision`, `audio`, `text`, `sqlite`, `network`,
//! `parquet`, `huggingface` and `datasets` (`full` for all of them).
//!
//! ```
//! use forja::{Device, Tensor};
//! use forja_data::{DataLoader, InMemory, Transform};
//!
//! let squares = InMemory::new((0..10).collect::<Vec<i32>>()).map(|x| (x * x) as f32);
//! let to_tensor = |items: Vec<f32>, device: &Device| {
//!     let n = items.len();
//!     Tensor::from_vec(items, &[n], device)
//! };
//! let loader = DataLoader::builder(to_tensor).batch_size(4).shuffle(7).build(squares);
//! let mut sizes = Vec::new();
//! for batch in loader.iter() {
//!     sizes.push(batch?.len());
//! }
//! assert_eq!(sizes, [4, 4, 2]);
//! # Ok::<(), forja_data::Error>(())
//! ```

#![warn(missing_docs)]

pub mod augment;
mod dataset;
mod files;
mod frame;
mod loader;
pub mod row;
mod transform;

#[cfg(feature = "network")]
pub mod archive;
#[cfg(feature = "audio")]
pub mod audio;
#[cfg(feature = "datasets")]
pub mod datasets;
#[cfg(feature = "network")]
pub mod download;
#[cfg(feature = "huggingface")]
pub mod huggingface;
#[cfg(feature = "sqlite")]
pub mod sqlite;
#[cfg(feature = "text")]
pub mod text;
#[cfg(feature = "vision")]
pub mod vision;
#[cfg(any(feature = "audio", feature = "text", feature = "vision"))]
mod walk;

pub use dataset::{Dataset, FromFn, InMemory, Iter};
pub use frame::{Frame, FrameDataset};
pub use loader::{
    Batcher, Batches, DataLoader, DataLoaderBuilder, LoaderState, Progress, Shards, split_loader,
};
pub use transform::{
    Concat, Mapped, Selection, SizeConfig, Sliced, Transform, Windows, iota, shuffled_indices,
};

/// Why data could not be read.
#[derive(Debug)]
pub enum Error {
    /// A file that could not be read or written.
    Io(std::io::Error),
    /// Data that cannot be read as what it should be.
    Format(String),
    /// A download failed or did not match its checksum.
    Download(String),
    /// SQLite refused an operation.
    Sql(String),
    /// An item that is not there.
    OutOfBounds {
        /// What was asked for.
        index: usize,
        /// How many items there are.
        len: usize,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Format(m) => write!(f, "format: {m}"),
            Error::Download(m) => write!(f, "download: {m}"),
            Error::Sql(m) => write!(f, "sqlite: {m}"),
            Error::OutOfBounds { index, len } => {
                write!(
                    f,
                    "index {index} out of bounds for a dataset of {len} items"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<csv::Error> for Error {
    fn from(e: csv::Error) -> Self {
        Error::Format(e.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Format(e.to_string())
    }
}

/// A result with the [`Error`] of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Joins `relative`, a name read from untrusted data, to `root`, or fails if it could leave it.
pub fn safe_join(root: &std::path::Path, relative: &str) -> Result<std::path::PathBuf> {
    let mut out = root.to_path_buf();
    let mut any = false;
    for part in relative.split('/') {
        match part {
            "" | "." if !relative.starts_with('/') => continue,
            // Backslashes and colons separate paths or name drives on Windows.
            _ if part.is_empty() || part == ".." || part.contains(['\\', ':', '\0']) => {
                return Err(Error::Format(format!("unsafe path {relative:?}")));
            }
            _ => out.push(part),
        }
        any = true;
    }
    if !any {
        return Err(Error::Format(format!("empty path {relative:?}")));
    }
    Ok(out)
}
