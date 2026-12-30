//! A linear layer of the quantized checkpoints of Hugging Face.

use std::prelude::v1::*;
use super::{Module, Param};
use crate::blocks::bnb_absmax;
use crate::{BlockFormat, BlockWeight, DType, Device, Error, Result, Tensor};
use std::collections::BTreeMap;

/// How a checkpoint stores its quantized layers. `quantization_config` in `config.json` tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checkpoint {
    /// `quant_method` `gptq`: `qweight`, `qzeros`, `scales` and maybe `g_idx`, with 2, 4 or 8
    /// bits. The zeros are stored minus one.
    Gptq,
    /// `gptq` with `checkpoint_format` `gptq_v2`: the zeros are stored as they are.
    GptqV2,
    /// `quant_method` `awq` with `version` `gemm`: `qweight`, `qzeros` and `scales`, 4 bits.
    Awq,
    /// `quant_method` `bitsandbytes` in 4 bits: `weight` and its `absmax`, `quant_state`...
    BitsAndBytes,
    /// `quant_method` `bitsandbytes` in 8 bits (LLM.int8): `weight` in `I8` and `SCB`, the largest magnitude of each
    /// row. Only the weights: activations are not rounded to 8 bits, as that library does.
    BitsAndBytes8,
    /// NVFP4 of `modelopt` (`weight`, `weight_scale`, `weight_scale_2`) or of `compressed-tensors`
    /// (`weight_packed`, `weight_scale`, `weight_global_scale`). Only the weights: the scales of
    /// quantized activations are ignored.
    NvFp4,
    /// `mxfp8-quantized` of `compressed-tensors`: `weight` in E4M3 and `weight_scale` in E8M0.
    MxFp8,
    /// `mxfp6-pack-quantized`: `weight_packed`, four E2M3 values in three bytes, and
    /// `weight_scale`.
    MxFp6,
}

impl Checkpoint {
    /// What the `config.json` of a model says in `quantization_config`. `None` for a method that is
    /// not one of these.
    pub(crate) fn from_config(config: &serde_json::Value) -> Option<Checkpoint> {
        let quant = &config["quantization_config"];
        let text = |key: &str| quant[key].as_str().unwrap_or_default();
        Some(match text("quant_method") {
            "gptq" if text("checkpoint_format") == "gptq_v2" => Checkpoint::GptqV2,
            "gptq" => Checkpoint::Gptq,
            "awq" => Checkpoint::Awq,
            "bitsandbytes" if quant["load_in_4bit"] == true => Checkpoint::BitsAndBytes,
            "bitsandbytes" if quant["load_in_8bit"] == true => Checkpoint::BitsAndBytes8,
            "modelopt" if text("quant_algo") == "NVFP4" => Checkpoint::NvFp4,
            "compressed-tensors" => match text("format") {
                "nvfp4-pack-quantized" => Checkpoint::NvFp4,
                "mxfp8-quantized" => Checkpoint::MxFp8,
                "mxfp6-pack-quantized" => Checkpoint::MxFp6,
                _ => return None,
            },
            _ => return None,
        })
    }
}

/// A linear layer with a [`BlockWeight`]. The weight does not train, but gradients cross it.
#[derive(Clone)]
pub struct QuantLinear {
    /// `[output, input]`, in blocks.
    pub weight: BlockWeight,
    /// `[output]`.
    pub bias: Option<Param>,
}

impl Module for QuantLinear {
    /// In `F32`, whatever the type of `x`.
    fn forward(&self, x: &Tensor) -> Tensor {
        let _layer = crate::profile::layer(self);
        let y = self.weight.product(x);
        self.bias.as_ref().map_or(y.clone(), |b| &y + &b.get())
    }
    /// Only the bias: the weight is no [`Tensor`].
    fn params(&self) -> Vec<(String, Param)> {
        let bias = self.bias.iter().map(|b| ("bias".to_string(), b.clone()));
        bias.collect()
    }
}

/// The tensors of one layer.
struct Layer<'a> {
    tensors: &'a BTreeMap<String, Tensor>,
    prefix: &'a str,
}

impl<'a> Layer<'a> {
    fn find(&self, name: &str) -> Option<&'a Tensor> {
        self.tensors.get(&format!("{}.{name}", self.prefix))
    }
    fn get(&self, name: &str) -> Result<&'a Tensor> {
        self.find(name)
            .ok_or_else(|| self.error(format!("missing tensor {name}")))
    }
    fn matrix(&self, name: &str) -> Result<(&'a Tensor, [usize; 2])> {
        let t = self.get(name)?;
        match *t.shape() {
            [a, b] => Ok((t, [a, b])),
            _ => Err(self.error(format!("{name} of shape {:?}", t.shape()))),
        }
    }
    /// A tensor of 32-bit words that hold packed codes.
    fn packed(&self, name: &str) -> Result<(Vec<u32>, [usize; 2])> {
        let (t, shape) = self.matrix(name)?;
        if !matches!(t.dtype(), DType::I32 | DType::U32) {
            return Err(self.error(format!("{name} of type {:?}, not I32", t.dtype())));
        }
        let bytes = t.to_bytes();
        let words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b));
        Ok((words.collect(), shape))
    }
    fn error(&self, why: String) -> Error {
        Error::Format(format!("{}: {why}", self.prefix))
    }
}

impl QuantLinear {
    /// Quantizes a weight `[outputs, inputs]`; see [`BlockWeight::quantize`].
    pub fn quantize(
        weight: &Tensor,
        bias: Option<&Tensor>,
        format: BlockFormat,
    ) -> Result<QuantLinear> {
        Ok(QuantLinear {
            weight: BlockWeight::quantize(weight, format)?,
            bias: bias.map(Param::new),
        })
    }

    /// Reads the layer `prefix`, such as `model.layers.0.mlp.up_proj`, from the tensors of a file
    /// ([`crate::io::load`], best on the CPU, since the codes are laid out there again).
    pub fn load(
        tensors: &BTreeMap<String, Tensor>,
        prefix: &str,
        checkpoint: Checkpoint,
        device: &Device,
    ) -> Result<QuantLinear> {
        let layer = Layer { tensors, prefix };
        let weight = match checkpoint {
            Checkpoint::Gptq => gptq(&layer, 1, device),
            Checkpoint::GptqV2 => gptq(&layer, 0, device),
            Checkpoint::Awq => awq(&layer, device),
            Checkpoint::BitsAndBytes => bitsandbytes(&layer, device),
            Checkpoint::BitsAndBytes8 => bitsandbytes8(&layer, device),
            Checkpoint::NvFp4 => nvfp4(&layer, device),
            Checkpoint::MxFp8 => mx(&layer, "weight", BlockFormat::MXFP8_E4M3, device),
            Checkpoint::MxFp6 => mx(&layer, "weight_packed", BlockFormat::MXFP6_E2M3, device),
        }?;
        let bias = match layer.find("bias") {
            Some(b) if b.shape() != [weight.shape()[0]] => {
                return Err(layer.error(format!("bias of shape {:?} for {weight:?}", b.shape())));
            }
            b => b.map(|b| Param::new(&b.to_dtype(DType::F32).to_device(device))),
        };
        Ok(QuantLinear { weight, bias })
    }

    /// The tensors that [`QuantLinear::load`] reads this layer from, on the CPU and with their
    /// names in the file. For the weights of [`crate::calibrate`]: GPTQ in 2, 4 or 8 bits, and AWQ
    /// in 4 bits, for a number of outputs that is a multiple of 8.
    pub fn save(&self, prefix: &str, checkpoint: Checkpoint) -> Result<BTreeMap<String, Tensor>> {
        let bad = |why: String| Error::Format(format!("{prefix}: {why}"));
        let BlockFormat::Grouped { bits } = self.weight.format() else {
            return Err(bad(format!("{:?} is neither GPTQ nor AWQ", self.weight)));
        };
        let mut pieces = match checkpoint {
            Checkpoint::Gptq => gptq_pieces(&self.weight, bits, 1),
            Checkpoint::GptqV2 => gptq_pieces(&self.weight, bits, 0),
            Checkpoint::Awq => awq_pieces(&self.weight, bits).map_err(bad)?,
            _ => return Err(bad(format!("{checkpoint:?} does not store {:?}", self.weight))),
        };
        if let Some(b) = &self.bias {
            pieces.push(("bias", b.get().detach().to_device(&Device::cpu())));
        }
        let named = pieces.into_iter().map(|(n, t)| (format!("{prefix}.{n}"), t));
        Ok(named.collect())
    }
}

/// A tensor of packed codes, as files store them.
fn packed(words: Vec<u32>, shape: [usize; 2]) -> Tensor {
    let words = words.into_iter().map(|w| w as i32).collect();
    Tensor::from_i32(words, &shape, &Device::cpu())
}

/// Row by group to group by row, in half precision.
fn group_scales(scales: &[f32], outputs: usize) -> Tensor {
    let groups = scales.len() / outputs;
    let all = Tensor::from_vec(scales.to_vec(), &[outputs, groups], &Device::cpu());
    let all = all.transpose(0, 1);
    // The ones made here are exact in it. Others may not be.
    let half = all.to_dtype(DType::F16);
    if half.to_vec() == all.to_vec() { half } else { all }
}

/// What [`gptq`] reads.
fn gptq_pieces(w: &BlockWeight, bits: usize, less: u32) -> Vec<(&'static str, Tensor)> {
    let ([outputs, inputs], codes, (group, scales, zeros)) = (w.shape(), w.codes(), w.groups());
    let (per, groups) = (32 / bits, scales.len() / outputs);
    let mask = (1u32 << bits) - 1;
    let mut words = vec![0u32; inputs.div_ceil(per) * outputs];
    let mut g_idx = vec![0i32; inputs];
    for at in 0..inputs {
        let l = w.order().map_or(at, |o| o[at] as usize);
        g_idx[l] = (at / group) as i32;
        for (o, word) in words[l / per * outputs..][..outputs].iter_mut().enumerate() {
            *word |= (codes[o * inputs + at] as u32) << (l % per * bits);
        }
    }
    let width = outputs.div_ceil(per);
    let mut zero_words = vec![0u32; groups * width];
    for (i, &z) in zeros.iter().enumerate() {
        let (o, g) = (i / groups, i % groups);
        let stored = (z as u32).wrapping_sub(less) & mask;
        zero_words[g * width + o / per] |= stored << (o % per * bits);
    }
    vec![
        ("qweight", packed(words, [inputs.div_ceil(per), outputs])),
        ("qzeros", packed(zero_words, [groups, width])),
        ("scales", group_scales(&scales, outputs)),
        ("g_idx", Tensor::from_i32(g_idx, &[inputs], &Device::cpu())),
    ]
}

/// What [`awq`] reads.
fn awq_pieces(
    w: &BlockWeight,
    bits: usize,
) -> std::result::Result<Vec<(&'static str, Tensor)>, String> {
    let ([outputs, inputs], codes, (group, scales, zeros)) = (w.shape(), w.codes(), w.groups());
    if bits != 4 || w.order().is_some() || outputs % 8 != 0 || inputs % group != 0 {
        return Err(format!(
            "AWQ stores 4 bits, whole groups, inputs in order and a multiple of 8 outputs, not {w:?}"
        ));
    }
    let groups = scales.len() / outputs;
    let pack = |rows: usize, code: &dyn Fn(usize, usize) -> u32| {
        let mut words = vec![0u32; rows * outputs / 8];
        for row in 0..rows {
            for o in 0..outputs {
                let e = o % 8;
                words[(row * outputs + o) / 8] |= code(o, row) << (4 * (e / 2 + e % 2 * 4));
            }
        }
        packed(words, [rows, outputs / 8])
    };
    Ok(vec![
        (
            "qweight",
            pack(inputs, &|o, i| codes[o * inputs + i] as u32),
        ),
        ("qzeros", pack(groups, &|o, g| zeros[o * groups + g] as u32)),
        ("scales", group_scales(&scales, outputs)),
    ])
}

/// `scales` as `outputs` rows of one value per group, from the `[groups, outputs]` of the file.
fn by_output(values: &[f32], groups: usize, outputs: usize) -> Vec<f32> {
    (0..groups * outputs)
        .map(|i| values[i % groups * outputs + i / groups])
        .collect()
}

/// The bits of the codes of a GPTQ layer, from the shape of `qweight`, the words that the zeros of
/// a group take, and the inputs if there is a `g_idx`.
pub(crate) fn gptq_bits(
    [rows, outputs]: [usize; 2],
    zero_words: usize,
    inputs: Option<usize>,
) -> Option<usize> {
    [4, 8, 2].into_iter().find(|bits| {
        let per = 32 / bits;
        outputs.div_ceil(per) == zero_words && inputs.is_none_or(|k| k.div_ceil(per) == rows)
    })
}

/// `qweight` is `[inputs / per, outputs]` with `per` codes per word, along the inputs, and
/// `qzeros` `[groups, outputs / per]`, along the outputs. `g_idx` gives the group of every input:
/// with `desc_act` they are not in order, so the columns are sorted by group here.
fn gptq(layer: &Layer, less: u32, device: &Device) -> Result<BlockWeight> {
    let (words, [rows, outputs]) = layer.packed("qweight")?;
    let (zeros, [zero_groups, zero_words]) = layer.packed("qzeros")?;
    let (scales, [groups, scale_outputs]) = layer.matrix("scales")?;
    let inputs = layer.find("g_idx").map(Tensor::len);
    let bits = gptq_bits([rows, outputs], zero_words, inputs).ok_or_else(|| {
        layer.error(format!(
            "qzeros of {zero_words} words for {outputs} outputs: not 2, 4 or 8 bits"
        ))
    })?;
    let per = 32 / bits;
    if zero_groups != groups || scale_outputs != outputs || groups == 0 {
        let why = format!(
            "scales of {:?} for {groups} groups of zeros",
            scales.shape()
        );
        return Err(layer.error(why));
    }
    let (group, order) = match layer.find("g_idx") {
        Some(g) => group_order(&g.to_vec_i32(), groups).map_err(|e| layer.error(e))?,
        None if (rows * per).is_multiple_of(groups) => {
            (rows * per / groups, (0..(rows * per) as u32).collect())
        }
        None => return Err(layer.error(format!("no g_idx and {groups} uneven groups"))),
    };
    let inputs = order.len();
    if inputs.div_ceil(per) != rows {
        return Err(layer.error(format!("g_idx of {inputs} inputs for {rows} words")));
    }
    let mask = (1u32 << bits) - 1;
    let code = |i: usize| {
        let (o, l) = (i / inputs, order[i % inputs] as usize);
        ((words[l / per * outputs + o] >> (l % per * bits)) & mask) as u8
    };
    let codes: Vec<u8> = (0..outputs * inputs).map(code).collect();
    let zero = |i: usize| {
        let (o, g) = (i / groups, i % groups);
        let stored = zeros[g * zero_words + o / per] >> (o % per * bits);
        (stored.wrapping_add(less) & mask) as f32
    };
    let zeros = (0..groups * outputs).map(zero).collect();
    let scales = by_output(&scales.to_vec(), groups, outputs);
    let sorted = order.is_sorted();
    let order = (!sorted).then_some(order);
    let pairs = (scales, zeros);
    BlockWeight::grouped(bits, [outputs, inputs], group, &codes, pairs, order, device)
        .map_err(|e| layer.error(e.to_string()))
}

/// Size of the groups and the inputs sorted by group. Every group but the last must be full.
fn group_order(g_idx: &[i32], groups: usize) -> std::result::Result<(usize, Vec<u32>), String> {
    let mut counts = vec![0usize; groups];
    for &g in g_idx {
        let count = usize::try_from(g).ok().and_then(|g| counts.get_mut(g));
        *count.ok_or_else(|| format!("g_idx names group {g} of {groups}"))? += 1;
    }
    let size = counts[0];
    let (last, full) = counts.split_last().ok_or("no groups")?;
    if full.iter().any(|&c| c != size) || *last > size || *last == 0 {
        return Err(format!("groups of uneven sizes {counts:?}"));
    }
    let mut order: Vec<u32> = (0..g_idx.len() as u32).collect();
    order.sort_by_key(|&i| g_idx[i as usize]);
    Ok((size, order))
}

/// `qweight` is `[inputs, outputs / 8]`, with 8 codes per word along the outputs, and `qzeros`
/// `[groups, outputs / 8]`. A word holds elements 0, 2, 4, 6, 1, 3, 5, 7 from its lowest bits.
fn awq(layer: &Layer, device: &Device) -> Result<BlockWeight> {
    let (words, [inputs, width]) = layer.packed("qweight")?;
    let (zeros, zero_shape) = layer.packed("qzeros")?;
    let (scales, [groups, outputs]) = layer.matrix("scales")?;
    if outputs != 8 * width
        || zero_shape != [groups, width]
        || groups == 0
        || !inputs.is_multiple_of(groups)
    {
        let why = format!(
            "qweight [{inputs}, {width}], qzeros {zero_shape:?} and scales [{groups}, {outputs}] do not match 4-bit AWQ"
        );
        return Err(layer.error(why));
    }
    let nibble = |words: &[u32], row: usize, o: usize| {
        let e = o % 8;
        (words[row * width + o / 8] >> (4 * (e / 2 + e % 2 * 4))) & 15
    };
    let codes: Vec<u8> = (0..outputs * inputs)
        .map(|i| nibble(&words, i % inputs, i / inputs) as u8)
        .collect();
    let zeros = (0..groups * outputs)
        .map(|i| nibble(&zeros, i % groups, i / groups) as f32)
        .collect();
    let scales = by_output(&scales.to_vec(), groups, outputs);
    let pairs = (scales, zeros);
    BlockWeight::grouped(
        4,
        [outputs, inputs],
        inputs / groups,
        &codes,
        pairs,
        None,
        device,
    )
    .map_err(|e| layer.error(e.to_string()))
}

/// Codes from -127 to 127 that count parts of the largest magnitude of the row: a single group with 128 as its zero.
fn bitsandbytes8(layer: &Layer, device: &Device) -> Result<BlockWeight> {
    let codes = layer.get("weight")?;
    let ([n, k], DType::I8) = (layer.matrix("weight")?.1, codes.dtype()) else {
        return Err(layer.error(format!("weight in {:?}, not I8", codes.dtype())));
    };
    // Other orders exist only in memory, for old processors.
    if let Some(format) = layer.find("weight_format").filter(|f| f.to_vec_f64() != [0.0]) {
        return Err(layer.error(format!("weight_format {:?}: only 0, by rows", format.to_vec_f64())));
    }
    let largest = layer.get("SCB")?.to_vec();
    if largest.len() != n || k == 0 {
        return Err(layer.error(format!("SCB of {} values for [{n}, {k}]", largest.len())));
    }
    let codes: Vec<u8> = codes.to_bytes().iter().map(|c| c.wrapping_add(128)).collect();
    let scales = largest.iter().map(|m| m / 127.0).collect();
    BlockWeight::grouped(8, [n, k], k, &codes, (scales, vec![128.0; n]), None, device)
}

fn bitsandbytes(layer: &Layer, device: &Device) -> Result<BlockWeight> {
    let kinds = [("nf4", BlockFormat::NF4), ("fp4", BlockFormat::FP4)];
    let state = kinds.iter().find_map(|(name, format)| {
        let t = layer.find(&format!("weight.quant_state.bitsandbytes__{name}"))?;
        Some((*format, t.to_bytes()))
    });
    let (format, state) = state.ok_or_else(|| {
        layer.error("missing weight.quant_state.bitsandbytes__nf4 or __fp4".into())
    })?;
    let state: serde_json::Value =
        serde_json::from_slice(&state).map_err(|e| layer.error(format!("quant_state: {e}")))?;
    let field = |name: &str| layer.error(format!("quant_state without {name}: {state}"));
    let size = |v: &serde_json::Value| v.as_u64().map(|v| v as usize);
    let shape: Option<Vec<usize>> = state["shape"]
        .as_array()
        .and_then(|s| s.iter().map(size).collect());
    let shape: [usize; 2] = shape
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| field("a matrix shape"))?;
    let block = size(&state["blocksize"]).ok_or_else(|| field("blocksize"))?;
    let absmax = layer.get("weight.absmax")?;
    let absmax = match layer.find("weight.nested_absmax") {
        None => absmax.to_vec(),
        Some(nested) => {
            let map = layer.get("weight.nested_quant_map")?.to_vec();
            let nested_block =
                size(&state["nested_blocksize"]).ok_or_else(|| field("nested_blocksize"))?;
            let offset = state["nested_offset"]
                .as_f64()
                .ok_or_else(|| field("nested_offset"))?;
            bnb_absmax(
                &absmax.to_bytes(),
                &map,
                &nested.to_vec(),
                nested_block,
                offset as f32,
            )
            .map_err(|e| layer.error(e.to_string()))?
        }
    };
    let packed = layer.get("weight")?.to_bytes();
    BlockWeight::bitsandbytes(format, shape, block, &packed, absmax, device)
        .map_err(|e| layer.error(e.to_string()))
}

fn nvfp4(layer: &Layer, device: &Device) -> Result<BlockWeight> {
    let (scales, [n, blocks]) = layer.matrix("weight_scale")?;
    if scales.dtype() != DType::F8E4M3FN {
        return Err(layer.error(format!(
            "weight_scale of type {:?}, not E4M3",
            scales.dtype()
        )));
    }
    // compressed-tensors keeps the factor applied before rounding, modelopt its inverse.
    let (packed, global) = match layer.find("weight_packed") {
        Some(w) => (
            w,
            layer
                .get("weight_global_scale")?
                .to_vec()
                .first()
                .map(|g| 1.0 / g),
        ),
        None => (
            layer.get("weight")?,
            layer.get("weight_scale_2")?.to_vec().first().copied(),
        ),
    };
    let global = global.ok_or_else(|| layer.error("empty global scale".into()))?;
    let (packed, scales) = (packed.to_bytes(), scales.to_bytes());
    BlockWeight::nvfp4_packed([n, blocks * 16], &packed, &scales, global, device)
        .map_err(|e| layer.error(e.to_string()))
}

fn mx(layer: &Layer, name: &str, format: BlockFormat, device: &Device) -> Result<BlockWeight> {
    let (scales, [n, blocks]) = layer.matrix("weight_scale")?;
    if scales.dtype() != DType::U8 {
        return Err(layer.error(format!("weight_scale of type {:?}, not U8", scales.dtype())));
    }
    let mut codes = layer.get(name)?.to_bytes();
    if format.bits() == 6 {
        let four = |b: &[u8; 3]| {
            let v = u32::from_le_bytes([b[0], b[1], b[2], 0]);
            [v & 63, (v >> 6) & 63, (v >> 12) & 63, v >> 18].map(|c| c as u8)
        };
        codes = codes.as_chunks::<3>().0.iter().flat_map(four).collect();
    }
    BlockWeight::mx(format, [n, blocks * 32], &codes, &scales.to_bytes(), device)
        .map_err(|e| layer.error(e.to_string()))
}
