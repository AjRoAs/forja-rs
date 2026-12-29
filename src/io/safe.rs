//! Safetensors files read one tensor at a time: [`SafeFile`].

use std::prelude::v1::*;
use super::source::Source;
use super::{SAME, format_err};
use crate::{DType, Device, Error, Result, Tensor};
use safetensors::Dtype;
use safetensors::tensor::Metadata;
use std::borrow::Cow;
use std::collections::BTreeMap;
#[cfg(feature = "std")]
use std::path::Path;

/// The limit of the format's own library.
const MAX_HEADER: u64 = 100_000_000;

struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    offset: u64,
    len: u64,
}

/// An open safetensors file. Opening it reads the list of tensors; the data of each is read when it
/// is asked for.
pub struct SafeFile {
    source: Source,
    tensors: BTreeMap<String, Entry>,
    metadata: BTreeMap<String, String>,
}

impl SafeFile {
    /// Reads the header of a file. Tensors are read when they are asked for.
    #[cfg(feature = "std")]
    pub fn open(path: impl AsRef<Path>) -> Result<SafeFile> {
        SafeFile::new(Source::open(path.as_ref())?)
    }

    #[cfg(feature = "std")]
    pub(super) fn from_source(source: Source) -> Result<SafeFile> {
        SafeFile::new(source)
    }

    /// Whether the underlying file is memory-mapped.
    #[cfg(feature = "std")]
    pub fn is_mapped(&self) -> bool {
        self.source.is_mapped()
    }

    /// [`SafeFile::open`] from the contents of a file: a `Vec`, or a `&'static [u8]` that the program
    /// carries, of which only the tensors asked for are copied.
    pub fn from_bytes(bytes: impl Into<Cow<'static, [u8]>>) -> Result<SafeFile> {
        SafeFile::new(Source::Bytes(bytes.into()))
    }

    fn new(source: Source) -> Result<SafeFile> {
        let size = source
            .read(0, 8)?
            .try_into()
            .map(u64::from_le_bytes)
            .unwrap();
        if size > MAX_HEADER {
            return Err(format_err(
                "not a safetensors file, or one with a header too large",
            ));
        }
        let start = 8 + size;
        let header: Metadata =
            serde_json::from_slice(&source.read(8, size)?).map_err(format_err)?;
        // `SafeTensors::read_metadata` makes these checks, but it needs the whole file.
        let mut infos: Vec<_> = header.tensors().into_iter().collect();
        infos.sort_by_key(|(_, info)| info.data_offsets);
        let (mut tensors, mut end) = (BTreeMap::new(), 0);
        for (name, info) in infos {
            let (from, to) = info.data_offsets;
            let bits = info
                .shape
                .iter()
                .try_fold(info.dtype.bitsize(), |n, &d| n.checked_mul(d));
            let fits = bits.is_some_and(|b| b % 8 == 0 && to.checked_sub(from) == Some(b / 8));
            if from != end || !fits {
                return Err(Error::Format(format!(
                    "{name}: its size does not match its place in the file"
                )));
            }
            end = to;
            let entry = Entry {
                dtype: info.dtype,
                shape: info.shape.clone(),
                offset: start + from as u64,
                len: (to - from) as u64,
            };
            tensors.insert(name, entry);
        }
        if start.checked_add(end as u64) != Some(source.len()) {
            return Err(Error::Format(
                "the tensors do not fill the file: it may be cut short".into(),
            ));
        }
        let metadata = header.metadata().clone().unwrap_or_default();
        Ok(SafeFile {
            source,
            tensors,
            metadata: metadata.into_iter().collect(),
        })
    }

    /// The names of the tensors, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// The shape of a tensor, or `None` if there is none of that name.
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        Some(&self.tensors.get(name)?.shape)
    }

    /// `None` also for the types that forja lacks.
    pub fn dtype(&self, name: &str) -> Option<DType> {
        let dtype = self.tensors.get(name)?.dtype;
        SAME.iter().find(|(d, _)| *d == dtype).map(|&(_, d)| d)
    }

    /// The key-value pairs that describe the file.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Reads one tensor in the type it is stored in.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let e = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Format(format!("no tensor {name}")))?;
        let Some(dtype) = self.dtype(name) else {
            return Err(Error::Format(format!(
                "{name}: unsupported dtype {:?}",
                e.dtype
            )));
        };
        self.source.tensor(e.offset, e.len, &e.shape, dtype, device)
    }
}
