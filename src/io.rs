//! Safetensors files.

use crate::nn::Param;
use crate::{DType, Device, Error, Result, Tensor};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::BTreeMap;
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
pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<BTreeMap<String, Tensor>> {
    let bytes = std::fs::read(path)?;
    let file = SafeTensors::deserialize(&bytes).map_err(format_err)?;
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
pub fn save(path: impl AsRef<Path>, tensors: &BTreeMap<String, Tensor>) -> Result<()> {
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
    std::fs::write(
        path,
        safetensors::serialize(views, None).map_err(format_err)?,
    )?;
    Ok(())
}

pub fn save_params(path: impl AsRef<Path>, params: &[(String, Param)]) -> Result<()> {
    save(
        path,
        &params.iter().map(|(n, p)| (n.clone(), p.get())).collect(),
    )
}

/// Loads every parameter by name, converted to the parameter's type. A missing name or a different shape is an error, and then no
/// parameter is changed.
pub fn load_params(path: impl AsRef<Path>, params: &[(String, Param)]) -> Result<()> {
    let Some((_, first)) = params.first() else {
        return Ok(());
    };
    let file = load(path, first.get().device())?;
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
    found.into_iter().for_each(|(p, t)| p.set(t));
    Ok(())
}
