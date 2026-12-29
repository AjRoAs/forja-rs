//! A file or its contents, read by position.

#[cfg(feature = "std")]
use super::Mapping;
use crate::{DType, Device, Error, Result, Tensor};
use std::borrow::Cow;
use std::prelude::v1::*;
#[cfg(feature = "std")]
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::{Arc, Mutex},
};

/// The most that one tensor may take, so that a damaged file cannot ask for all the memory.
#[cfg(target_pointer_width = "32")]
pub const MAX_TENSOR_SIZE: u64 = 2 * 1024 * 1024 * 1024;
/// The most that one tensor may take, so that a damaged file cannot ask for all the memory.
#[cfg(not(target_pointer_width = "32"))]
pub const MAX_TENSOR_SIZE: u64 = 10 * 1024 * 1024 * 1024;

pub(super) enum Source {
    #[cfg(feature = "std")]
    Mapped(Arc<Mapping>),
    #[cfg(feature = "std")]
    File(Mutex<std::fs::File>, u64),
    Bytes(Cow<'static, [u8]>),
}

impl Source {
    /// Opens `path`, mapping it read-only when the OS supports it so multiple processes share the
    /// same pages and CPU weights are not copied into heap memory. Falls back to normal file reads
    /// if mapping is not supported.
    #[cfg(feature = "std")]
    pub fn open(path: &Path) -> Result<Source> {
        Source::open_with(path, true)
    }

    #[cfg(feature = "std")]
    pub fn open_with(path: &Path, map: bool) -> Result<Source> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        if map && let Ok(mapped) = Mapping::open(&file, len) {
            return Ok(Source::Mapped(Arc::new(mapped)));
        }
        Ok(Source::File(Mutex::new(file), len))
    }

    #[cfg(feature = "std")]
    pub fn is_mapped(&self) -> bool {
        matches!(self, Source::Mapped(_))
    }

    pub fn len(&self) -> u64 {
        match self {
            #[cfg(feature = "std")]
            Source::Mapped(m) => m.len() as u64,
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

    /// Borrowed slice when the whole source is already in memory (mapped or owned bytes).
    pub fn slice(&self, offset: u64, len: u64) -> Result<Option<&[u8]>> {
        self.check(offset, len)?;
        let (offset, len) = (
            usize::try_from(offset).map_err(|_| Error::Format("too large for this machine".into()))?,
            usize::try_from(len).map_err(|_| Error::Format("too large for this machine".into()))?,
        );
        Ok(match self {
            #[cfg(feature = "std")]
            Source::Mapped(m) => Some(&m.as_bytes()[offset..][..len]),
            #[cfg(feature = "std")]
            Source::File(..) => None,
            Source::Bytes(b) => Some(&b[offset..][..len]),
        })
    }

    /// Reads a tensor from `[offset..offset + len]`, sharing the memory mapping on the CPU without
    /// copying when possible and streaming directly to GPUs without intermediate host allocations.
    pub fn tensor(
        &self,
        offset: u64,
        len: u64,
        shape: &[usize],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        self.check(offset, len)?;
        match self {
            #[cfg(feature = "std")]
            Source::Mapped(map) => {
                let offset = usize::try_from(offset)
                    .map_err(|_| Error::Format("too large for this machine".into()))?;
                let len = usize::try_from(len)
                    .map_err(|_| Error::Format("too large for this machine".into()))?;
                Tensor::from_mapped(map, offset, len, shape, dtype, device)
            }
            Source::Bytes(b) => {
                let offset = usize::try_from(offset)
                    .map_err(|_| Error::Format("too large for this machine".into()))?;
                let len = usize::try_from(len)
                    .map_err(|_| Error::Format("too large for this machine".into()))?;
                Ok(Tensor::from_bytes(&b[offset..][..len], shape, dtype, device))
            }
            #[cfg(feature = "std")]
            Source::File(..) => {
                Tensor::from_pieces(shape, dtype, device, &mut |at, out| {
                    self.read_into(offset + at as u64, out)
                })
            }
        }
    }

    /// Reads `out.len()` bytes. Long pieces by several threads: one alone copies what the system already has
    /// in memory slower than a GPU takes it.
    pub fn read_into(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.check(offset, out.len() as u64)?;
        match self {
            #[cfg(feature = "std")]
            Source::Mapped(m) => {
                let src = &m.as_bytes()[offset as usize..][..out.len()];
                copy_slice(src, out);
            }
            #[cfg(feature = "std")]
            Source::File(file, _) => {
                let file = file.lock().unwrap_or_else(|e| e.into_inner());
                #[cfg(unix)]
                {
                    use crate::rayon::prelude::*;
                    use std::os::unix::fs::FileExt;
                    const PIECE: usize = 1 << 20;
                    let file = &*file;
                    out.par_chunks_mut(PIECE)
                        .enumerate()
                        .try_for_each(|(i, part)| file.read_exact_at(part, offset + (i * PIECE) as u64))?;
                }
                #[cfg(not(unix))]
                {
                    let mut file = file;
                    file.seek(SeekFrom::Start(offset))?;
                    file.read_exact(out)?;
                }
            }
            Source::Bytes(b) => out.copy_from_slice(&b[offset as usize..][..out.len()]),
        }
        Ok(())
    }

    pub fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.check(offset, len)?;
        let len =
            usize::try_from(len).map_err(|_| Error::Format("too large for this machine".into()))?;
        match self {
            #[cfg(feature = "std")]
            Source::Mapped(m) => Ok(m.as_bytes()[offset as usize..][..len].to_vec()),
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

#[cfg(feature = "std")]
pub(crate) fn copy_slice(src: &[u8], out: &mut [u8]) {
    const PIECE: usize = 1 << 20;
    if out.len() >= 2 * PIECE {
        use crate::rayon::prelude::*;
        out.par_chunks_mut(PIECE)
            .zip(src.par_chunks(PIECE))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
    } else {
        out.copy_from_slice(src);
    }
}
