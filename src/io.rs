//! Safetensors files.

use crate::nn::Param;
use crate::{DType, Device, Error, Result, Tensor};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::BTreeMap;
use std::path::Path;

fn format_err(e: impl std::fmt::Display) -> Error {
    Error::Format(e.to_string())
}

/// The type with the same bytes in a file, if there is one.
fn native(dtype: Dtype) -> Option<DType> {
    Some(match dtype {
        Dtype::F32 => DType::F32,
        Dtype::F16 => DType::F16,
        Dtype::BF16 => DType::BF16,
        Dtype::I32 => DType::I32,
        Dtype::U8 => DType::U8,
        Dtype::BOOL => DType::Bool,
        _ => return None,
    })
}

/// Reads every tensor in the type it is stored in. F64 becomes `F32` and the other integers `I32`;
/// one that does not fit is an error.
pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<BTreeMap<String, Tensor>> {
    let bytes = std::fs::read(path)?;
    let file = SafeTensors::deserialize(&bytes).map_err(format_err)?;
    let mut out = BTreeMap::new();
    for (name, view) in file.tensors() {
        let (raw, shape) = (view.data(), view.shape());
        if let Some(dtype) = native(view.dtype()) {
            let t = Tensor::from_bytes(raw, shape, dtype, device);
            out.insert(name.to_string(), t);
            continue;
        }
        macro_rules! integers {
            ($t:ty) => {{
                let values = raw.as_chunks().0.iter().map(|&b| <$t>::from_le_bytes(b));
                let values: std::result::Result<Vec<i32>, _> = values.map(i32::try_from).collect();
                let values = values.map_err(|e| Error::Format(format!("{name}: {e}")))?;
                Tensor::from_i32(values, shape, device)
            }};
        }
        let t = match view.dtype() {
            Dtype::F64 => {
                let values = raw.as_chunks().0.iter();
                let values = values.map(|&b| f64::from_le_bytes(b) as f32).collect();
                Tensor::from_vec(values, shape, device)
            }
            Dtype::I8 => integers!(i8),
            Dtype::I16 => integers!(i16),
            Dtype::U16 => integers!(u16),
            Dtype::U32 => integers!(u32),
            Dtype::I64 => integers!(i64),
            Dtype::U64 => integers!(u64),
            other => {
                return Err(Error::Format(format!(
                    "{name}: unsupported dtype {other:?}"
                )));
            }
        };
        out.insert(name.to_string(), t);
    }
    Ok(out)
}

/// Writes every tensor in its type. The format has no quantized types: they are an error.
pub fn save(path: impl AsRef<Path>, tensors: &BTreeMap<String, Tensor>) -> Result<()> {
    let mut data = Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        let dtype = match t.dtype() {
            DType::F32 => Dtype::F32,
            DType::F16 => Dtype::F16,
            DType::BF16 => Dtype::BF16,
            DType::I32 => Dtype::I32,
            DType::U8 => Dtype::U8,
            DType::Bool => Dtype::BOOL,
            other => {
                return Err(Error::Format(format!(
                    "{name}: safetensors has no type for {other:?}"
                )));
            }
        };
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
