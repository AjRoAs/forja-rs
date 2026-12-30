//! Weights in files. [`Weights`] opens any of them, converts what it reads as a [`Recipe`] says and
//! writes the result. Below it are one reader per format: safetensors here and in [`SafeFile`],
//! GGUF in [`gguf`], PyTorch checkpoints ([`PtFile`]) and Burn's format ([`burnpack`]). [`Remap`]
//! renames, filters and transposes, and [`Imatrix`] reads and writes the importance matrices of
//! llama.cpp. [`Adapter`] reads LoRA adapters of PEFT and of llama.cpp. [`sentence_pieces`] reads the vocabulary of a `tokenizer.model`.

pub mod burnpack;
#[cfg(feature = "std")]
pub mod gguf;
#[cfg(feature = "std")]
mod imatrix;
#[cfg(feature = "std")]
mod lora;
mod low_rank;
#[cfg(feature = "std")]
mod mmap;
#[cfg(feature = "std")]
mod pickle;
#[cfg(feature = "std")]
mod pytorch;
mod recipe;
mod safe;
#[cfg(feature = "std")]
mod sentencepiece;
mod source;
#[cfg(feature = "std")]
mod store;
#[cfg(feature = "std")]
mod weights;

pub use burnpack::BurnPack;
#[cfg(feature = "std")]
pub use imatrix::{Activations, Imatrix};
#[cfg(feature = "std")]
pub use lora::{Adapter, save_lora};
pub use low_rank::LowRank;
#[cfg(feature = "std")]
#[doc(hidden)]
pub use mmap::Mapping;
#[cfg(feature = "std")]
pub(crate) use source::copy_slice;
#[cfg(feature = "std")]
pub use pickle::MAX_PICKLE_SIZE;
#[cfg(feature = "std")]
pub use pytorch::{PtFile, PtFormat, load_pt};
#[cfg(feature = "std")]
pub use recipe::Recipe;
pub use recipe::{LoraWeight, Storage, Weight};
pub use safe::SafeFile;
#[cfg(feature = "std")]
pub use sentencepiece::{Piece, PieceKind, sentence_pieces};
pub use source::MAX_TENSOR_SIZE;
#[cfg(feature = "std")]
pub use store::{Remap, Report, TensorSource};
#[cfg(feature = "std")]
pub use weights::{Info, Weights};

use std::prelude::v1::*;
use crate::nn::Param;
use crate::optim::Optimizer;
use crate::{DType, Device, Error, Result, Tensor};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "std")]
use std::path::Path;

fn format_err(e: impl std::fmt::Display) -> Error {
    Error::Format(e.to_string())
}

/// The types with the same bytes in a file and in forja. `F8_E4M3` is the FN variant, as in
/// PyTorch, and `F4` is E2M1 two per byte.
const SAME: [(Dtype, DType); 18] = [
    (Dtype::F32, DType::F32),
    (Dtype::F16, DType::F16),
    (Dtype::BF16, DType::BF16),
    (Dtype::F64, DType::F64),
    (Dtype::I32, DType::I32),
    (Dtype::U8, DType::U8),
    (Dtype::BOOL, DType::Bool),
    (Dtype::I8, DType::I8),
    (Dtype::I16, DType::I16),
    (Dtype::U16, DType::U16),
    (Dtype::U32, DType::U32),
    (Dtype::I64, DType::I64),
    (Dtype::U64, DType::U64),
    (Dtype::F8_E4M3, DType::F8E4M3FN),
    (Dtype::F8_E4M3FNUZ, DType::F8E4M3FNUZ),
    (Dtype::F8_E5M2, DType::F8E5M2),
    (Dtype::F8_E5M2FNUZ, DType::F8E5M2FNUZ),
    (Dtype::F4, DType::F4E2M1),
];

/// Reads every tensor in the type it is stored in. 64-bit types are stored whole and computed in
/// 32 bits (see [`DType`]).
#[cfg(feature = "std")]
pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<BTreeMap<String, Tensor>> {
    let file = SafeFile::open(path)?;
    file.names()
        .map(|name| Ok((name.to_string(), file.tensor(name, device)?)))
        .collect()
}

/// [`load`] from the contents of a file, for example one that a browser downloaded.
pub fn from_bytes(bytes: &[u8], device: &Device) -> Result<BTreeMap<String, Tensor>> {
    let file = SafeTensors::deserialize(bytes).map_err(format_err)?;
    let mut out = BTreeMap::new();
    for (name, view) in file.tensors() {
        let Some(&(_, dtype)) = SAME.iter().find(|(d, _)| *d == view.dtype()) else {
            let why = format!("{name}: unsupported dtype {:?}", view.dtype());
            return Err(Error::Format(why));
        };
        let t = Tensor::from_bytes(view.data(), view.shape(), dtype, device);
        out.insert(name.to_string(), t);
    }
    Ok(out)
}

/// Writes every tensor in its type. The format has no quantized types nor 4- and 2-bit
/// integers, and an `F4E2M1` tensor must fill whole bytes: others are an error.
#[cfg(feature = "std")]
pub fn save(path: impl AsRef<Path>, tensors: &BTreeMap<String, Tensor>) -> Result<()> {
    write_atomically(path.as_ref(), &to_bytes(tensors)?)
}

/// [`save`] with key-value pairs that describe the file, which [`read_metadata`] returns.
#[cfg(feature = "std")]
pub fn save_with_metadata(
    path: impl AsRef<Path>,
    tensors: &BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    let metadata = metadata.iter().map(|(k, v)| (k.clone(), v.clone()));
    let bytes = serialize(tensors, Some(metadata.collect()))?;
    write_atomically(path.as_ref(), &bytes)
}

/// The metadata of a safetensors file.
#[cfg(feature = "std")]
pub fn read_metadata(path: impl AsRef<Path>) -> Result<BTreeMap<String, String>> {
    Ok(SafeFile::open(path)?.metadata().clone())
}

/// Writes a temporary file next to `path` and renames it, so that an interruption never leaves
/// a half-written file.
#[cfg(feature = "std")]
pub(crate) fn write_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// The file that [`save`] writes. In a browser, move tensors on the GPU to the CPU first with
/// [`Tensor::to_device_async`].
pub fn to_bytes(tensors: &BTreeMap<String, Tensor>) -> Result<Vec<u8>> {
    serialize(tensors, None)
}

fn serialize(
    tensors: &BTreeMap<String, Tensor>,
    metadata: Option<HashMap<String, String>>,
) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        let Some(&(dtype, _)) = SAME.iter().find(|(_, d)| *d == t.dtype()) else {
            let why = format!("{name}: safetensors has no type for {:?}", t.dtype());
            return Err(Error::Format(why));
        };
        if !(t.len() * dtype.bitsize()).is_multiple_of(8) {
            let why = format!(
                "{name}: {} elements of {:?} do not fill whole bytes",
                t.len(),
                t.dtype()
            );
            return Err(Error::Format(why));
        }
        data.push((name, dtype, t.shape().to_vec(), t.to_bytes()));
    }
    let views = data
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            let view = TensorView::new(*dtype, shape.clone(), bytes).map_err(format_err)?;
            Ok((name.as_str(), view))
        })
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize(views, metadata).map_err(format_err)
}

/// Writes the parameters of a model to a safetensors file, with the names of
/// [`Module::params`](crate::nn::Module::params). [`load_params`] reads them back.
#[cfg(feature = "std")]
pub fn save_params(path: impl AsRef<Path>, params: &[(String, Param)]) -> Result<()> {
    save(
        path,
        &params.iter().map(|(n, p)| (n.clone(), p.get())).collect(),
    )
}

/// Loads every parameter by name, converted to the parameter's type. A missing name or a different shape is an error, and then no
/// parameter is changed.
#[cfg(feature = "std")]
pub fn load_params(path: impl AsRef<Path>, params: &[(String, Param)]) -> Result<()> {
    load_params_from_bytes(&std::fs::read(path)?, params)
}

/// [`load_params`] from the contents of a file.
pub fn load_params_from_bytes(bytes: &[u8], params: &[(String, Param)]) -> Result<()> {
    let Some((_, first)) = params.first() else {
        return Ok(());
    };
    let file = from_bytes(bytes, first.get().device())?;
    matching(&file, params)?
        .into_iter()
        .for_each(|(p, t)| p.set(t));
    Ok(())
}

/// The tensor of `file` for every parameter, checked.
fn matching<'a>(
    file: &'a BTreeMap<String, Tensor>,
    params: &'a [(String, Param)],
) -> Result<Vec<(&'a Param, &'a Tensor)>> {
    let mut found = Vec::with_capacity(params.len());
    for (name, p) in params {
        let t = file
            .get(name)
            .ok_or_else(|| Error::Format(format!("missing tensor {name}")))?;
        if t.shape() != p.get().shape() {
            return Err(Error::Format(format!(
                "{name}: file has {:?}, model has {:?}",
                t.shape(),
                p.get().shape()
            )));
        }
        found.push((p, t));
    }
    Ok(found)
}

const OPTIM: &str = "optim.";

/// Saves a training run so that [`load_checkpoint`] continues it with the same weights: the
/// parameters under their names (the file also loads with [`load_params`]), the optimizer state
/// under `optim.`, and `meta` as the file's metadata, for what the loop itself needs, such as the
/// step and [`crate::Rng::state`].
///
/// It writes a temporary file next to `path` and renames it, so an interruption never leaves a
/// half-written checkpoint.
#[cfg(feature = "std")]
pub fn save_checkpoint(
    path: impl AsRef<Path>,
    params: &[(String, Param)],
    optimizer: &dyn Optimizer,
    meta: &BTreeMap<String, String>,
) -> Result<()> {
    save_with_metadata(path, &checkpoint_tensors(params, optimizer), meta)
}

/// The tensors that [`save_checkpoint`] writes, as they are now: later steps do not change them.
/// Another thread can write them with [`save_with_metadata`] while the training goes on.
pub fn checkpoint_tensors(
    params: &[(String, Param)],
    optimizer: &dyn Optimizer,
) -> BTreeMap<String, Tensor> {
    let params = params.iter().map(|(n, p)| (n.clone(), p.get().detach()));
    let state = optimizer.state().into_iter();
    let state = state.map(|(n, t)| (format!("{OPTIM}{n}"), t));
    params.chain(state).collect()
}

/// Restores what [`save_checkpoint`] wrote into `params` and `optimizer`, and returns the metadata.
/// On any error neither changes.
#[cfg(feature = "std")]
pub fn load_checkpoint(
    path: impl AsRef<Path>,
    params: &[(String, Param)],
    optimizer: &mut dyn Optimizer,
) -> Result<BTreeMap<String, String>> {
    let bytes = std::fs::read(path)?;
    let (_, header) = SafeTensors::read_metadata(&bytes).map_err(format_err)?;
    let meta = header.metadata().clone().unwrap_or_default();
    let device = match params.first() {
        Some((_, p)) => p.get().device().clone(),
        None => Device::cpu(),
    };
    let file = from_bytes(&bytes, &device)?;
    let found = matching(&file, params)?;
    let state = file
        .iter()
        .filter_map(|(k, t)| Some((k.strip_prefix(OPTIM)?.to_string(), t.clone())))
        .collect();
    optimizer.load_state(&state)?;
    found.into_iter().for_each(|(p, t)| p.set(t));
    Ok(meta.into_iter().collect())
}
