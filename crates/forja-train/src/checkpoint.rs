//! The checkpoints of a run on disk, written on another thread.

use crate::{Error, Interrupter, Result};
use forja::{Tensor, io};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

fn folder(directory: &Path) -> PathBuf {
    directory.join("checkpoints")
}

/// The checkpoint of an epoch in the folder of a run. [`forja::io::load_params`] takes the weights
/// from it, and [`Learner::load`](crate::Learner::load) everything.
pub fn checkpoint_path(directory: impl AsRef<Path>, epoch: usize) -> PathBuf {
    folder(directory.as_ref()).join(format!("epoch-{epoch}.safetensors"))
}

/// Where a run stopped before the end of an epoch.
pub(crate) fn partial_path(directory: &Path) -> PathBuf {
    folder(directory).join("partial.safetensors")
}

/// The epochs with a checkpoint in the folder of a run, in order.
pub fn saved_epochs(directory: impl AsRef<Path>) -> Result<Vec<usize>> {
    let files = match fs::read_dir(folder(directory.as_ref())) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        files => files?,
    };
    let mut epochs = Vec::new();
    for file in files {
        let name = file?.file_name();
        let epoch = name.to_str().and_then(|n| {
            let n = n.strip_prefix("epoch-")?.strip_suffix(".safetensors")?;
            n.parse::<usize>().ok()
        });
        epochs.extend(epoch);
    }
    epochs.sort_unstable();
    Ok(epochs)
}

/// Deletes a file that may not be there.
pub(crate) fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Writes checkpoints on another thread, one at a time: a second one waits for the first, so that
/// at most one copy of old weights stays alive.
pub struct Saver {
    running: Option<JoinHandle<Result<()>>>,
    interrupter: Interrupter,
}

/// What a checkpoint holds.
pub type Snapshot = (BTreeMap<String, Tensor>, BTreeMap<String, String>);

impl Saver {
    /// A write that fails stops the training through `interrupter`.
    pub fn new(directory: &Path, interrupter: Interrupter) -> Result<Saver> {
        fs::create_dir_all(folder(directory))?;
        Ok(Saver {
            running: None,
            interrupter,
        })
    }

    /// Writes `new`, and only once it is on the disk deletes `old`.
    pub fn save(&mut self, new: Option<(PathBuf, Snapshot)>, old: Vec<PathBuf>) -> Result<()> {
        self.wait()?;
        if new.is_none() && old.is_empty() {
            return Ok(());
        }
        let work = move || {
            if let Some((path, (tensors, meta))) = new {
                io::save_with_metadata(&path, &tensors, &meta)?;
                // Windows only flushes a file opened for writing
                File::options().write(true).open(&path)?.sync_all()?;
            }
            old.iter().try_for_each(|path| remove(path))
        };
        let interrupter = self.interrupter.clone();
        let guarded = move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
            let result = result.unwrap_or_else(|_| {
                Err(Error::Checkpoint(
                    "the thread that writes them panicked".into(),
                ))
            });
            if let Err(e) = &result {
                interrupter.stop(&format!("cannot save a checkpoint: {e}"));
            }
            result
        };
        let thread = std::thread::Builder::new().name("forja-checkpoint".into());
        self.running = Some(thread.spawn(guarded)?);
        Ok(())
    }

    /// Waits for the last one, and returns its error.
    pub fn wait(&mut self) -> Result<()> {
        match self.running.take() {
            Some(thread) => thread.join().expect("its panics are caught"),
            None => Ok(()),
        }
    }
}

impl Drop for Saver {
    /// If the training failed, the checkpoint being written is the one to continue from.
    fn drop(&mut self) {
        let _ = self.wait();
    }
}
