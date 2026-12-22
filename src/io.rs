//! Safetensors files.

use crate::nn::Param;
use crate::{Device, Error, Result, Tensor};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::BTreeMap;
use std::path::Path;

fn format_err(e: impl std::fmt::Display) -> Error {
    Error::Format(e.to_string())
}

/// Reads every tensor, widening F16, BF16 and F64 to and from `f32`.
pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<BTreeMap<String, Tensor>> {
    let bytes = std::fs::read(path)?;
    let file = SafeTensors::deserialize(&bytes).map_err(format_err)?;
    let mut out = BTreeMap::new();
    for (name, view) in file.tensors() {
        let raw = view.data();
        let data: Vec<f32> = match view.dtype() {
            Dtype::F32 => raw
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            Dtype::F64 => raw
                .as_chunks()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b) as f32)
                .collect(),
            Dtype::F16 => raw
                .as_chunks()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32())
                .collect(),
            Dtype::BF16 => raw
                .as_chunks()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect(),
            other => {
                return Err(Error::Format(format!(
                    "{name}: unsupported dtype {other:?}"
                )));
            }
        };
        out.insert(
            name.to_string(),
            Tensor::from_vec(data, view.shape(), device),
        );
    }
    Ok(out)
}

pub fn save(path: impl AsRef<Path>, tensors: &BTreeMap<String, Tensor>) -> Result<()> {
    let bytes: Vec<(&String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, t)| {
            (
                n,
                t.shape().to_vec(),
                t.to_vec().iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
        })
        .collect();
    let views = bytes
        .iter()
        .map(|(n, shape, data)| {
            Ok((
                n.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), data).map_err(format_err)?,
            ))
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

/// Loads every parameter by name. A missing name or a different shape is an error, and then no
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
