//! A file or its contents, read by position.

use crate::{Error, Result};
use std::borrow::Cow;
use std::prelude::v1::*;
#[cfg(feature = "std")]
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Mutex,
};

/// The most that one tensor may take, so that a damaged file cannot ask for all the memory.
#[cfg(target_pointer_width = "32")]
pub const MAX_TENSOR_SIZE: u64 = 2 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "32"))]
pub const MAX_TENSOR_SIZE: u64 = 10 * 1024 * 1024 * 1024;

pub(super) enum Source {
    #[cfg(feature = "std")]
    File(Mutex<std::fs::File>, u64),
    Bytes(Cow<'static, [u8]>),
}

impl Source {
    #[cfg(feature = "std")]
    pub fn open(path: &Path) -> Result<Source> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Source::File(Mutex::new(file), len))
    }

    pub fn len(&self) -> u64 {
        match self {
            #[cfg(feature = "std")]
            Source::File(_, len) => *len,
            Source::Bytes(b) => b.len() as u64,
        }
    }

    pub fn check(&self, offset: u64, len: u64) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len() => Ok(()),
            _ => Err(Error::Format("truncated file".into())),
        }
    }

    pub fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.check(offset, len)?;
        let len =
            usize::try_from(len).map_err(|_| Error::Format("too large for this machine".into()))?;
        match self {
            #[cfg(feature = "std")]
            Source::File(file, _) => {
                let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
                file.seek(SeekFrom::Start(offset))?;
                let mut out = vec![0; len];
                file.read_exact(&mut out)?;
                Ok(out)
            }
            Source::Bytes(b) => Ok(b[offset as usize..][..len].to_vec()),
        }
    }
}
