//! How weights are stored in memory: [`Storage`], [`Recipe`] and [`Weight`].

use super::LowRank;
use crate::{BlockFormat, BlockWeight, DType, Device, Error, Result, Tensor};
#[cfg(feature = "std")]
use regex_lite::Regex;
use std::fmt;
use std::prelude::v1::*;
use std::str::FromStr;

/// Every form a weight can be stored in: a [`DType`], quantized or not, or a [`BlockFormat`].
///
/// As text, their names in lowercase, with or without underscores: `f16`, `q4_k`, `iq4_xs`,
/// `mxfp4`, `mxfp8`, `mxfp8_e5m2`, `mxfp6`, `mxfp6_e3m2`, `mxint8`, `nvfp4`, `nf4`, `fp4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Storage {
    /// In a type of tensors, GGUF's included.
    Plain(DType),
    /// In a format of [`BlockWeight`].
    Blocks(BlockFormat),
}

const BLOCKS: [(&str, BlockFormat); 8] = [
    ("mxfp8", BlockFormat::MXFP8_E4M3),
    ("mxfp8_e5m2", BlockFormat::MXFP8_E5M2),
    ("mxfp6", BlockFormat::MXFP6_E2M3),
    ("mxfp6_e3m2", BlockFormat::MXFP6_E3M2),
    ("mxint8", BlockFormat::MXINT8),
    ("nvfp4", BlockFormat::NVFP4),
    ("nf4", BlockFormat::NF4),
    ("fp4", BlockFormat::FP4),
];

fn bad(why: String) -> Error {
    Error::Format(why)
}

impl From<DType> for Storage {
    fn from(d: DType) -> Storage {
        Storage::Plain(d)
    }
}

impl From<BlockFormat> for Storage {
    fn from(f: BlockFormat) -> Storage {
        Storage::Blocks(f)
    }
}

impl fmt::Display for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Storage::Plain(d) => {
                // `Q4K` is `q4_k`, as in llama.cpp.
                let name = format!("{d:?}").to_lowercase();
                match name.strip_suffix('k') {
                    Some(bits) => write!(f, "{bits}_k"),
                    None => f.write_str(&name),
                }
            }
            Storage::Blocks(BlockFormat::Grouped { bits }) => write!(f, "groups of {bits} bits"),
            Storage::Blocks(b) => {
                let name = BLOCKS.iter().find(|(_, format)| format == b);
                f.write_str(name.map_or("?", |(name, _)| name))
            }
        }
    }
}

impl FromStr for Storage {
    type Err = Error;
    fn from_str(name: &str) -> Result<Storage> {
        let plain = |s: &str| s.replace(['_', '-'], "").to_lowercase();
        let wanted = plain(name);
        let blocks = BLOCKS.iter().find(|(n, _)| plain(n) == wanted);
        let found = match blocks {
            Some(&(_, format)) => Some(Storage::Blocks(format)),
            None => DType::ALL
                .into_iter()
                .find(|d| plain(&format!("{d:?}")) == wanted)
                .map(Storage::Plain),
        };
        let found = found.ok_or_else(|| {
            bad(format!(
                "unknown storage type {name:?}: use one such as f32, f16, bf16, q8_0, q4_k, iq4_xs, mxfp8, nvfp4 or nf4"
            ))
        })?;
        found.check()?;
        Ok(found)
    }
}

impl Storage {
    /// Whether weights can be converted to it, and why not.
    fn check(self) -> Result<()> {
        match self {
            Storage::Plain(d) if d.is_float() || d.is_small_float() || d.is_quantized() => Ok(()),
            Storage::Plain(d) => Err(bad(format!("{d:?} holds integers, not weights"))),
            Storage::Blocks(BlockFormat::Grouped { .. }) => Err(bad(
                "GPTQ and AWQ need a calibration: see forja::calibrate".into(),
            )),
            Storage::Blocks(_) => Ok(()),
        }
    }

    /// Whether a weight of this shape can be converted to it, and why not.
    pub(crate) fn check_shape(self, shape: &[usize]) -> Result<()> {
        self.check()?;
        if self.fits(shape) {
            return Ok(());
        }
        Err(bad(format!("{shape:?} does not fill the blocks of {self}")))
    }

    fn is_quantized(self) -> bool {
        !matches!(self, Storage::Plain(d) if !d.is_quantized())
    }

    /// Whether a tensor of this shape fills the blocks.
    fn fits(self, shape: &[usize]) -> bool {
        let row = shape.last().copied().unwrap_or(1);
        match self {
            Storage::Plain(d) if d.is_quantized() => {
                shape.len() > 1 && row.is_multiple_of(d.block().0)
            }
            Storage::Plain(_) => true,
            Storage::Blocks(f) => {
                let block = match f {
                    BlockFormat::NF4 | BlockFormat::FP4 => 1,
                    BlockFormat::NVFP4 => 16,
                    _ => 32,
                };
                shape.len() == 2 && row.is_multiple_of(block)
            }
        }
    }
}

/// What to convert weights to when they are read. An empty recipe keeps the type of the file.
///
/// - [`Recipe::float`] is for every float weight with two or more axes. Vectors (biases, scales of
///   normalizations) are small and keep their type, unless it is `F32`.
/// - [`Recipe::quantize`] is for the matrices of linear layers: tensors with two axes and 4096
///   values or more, whose names end in `weight` and do not mention an embedding or a
///   normalization.
/// - [`Recipe::rule`] decides for the tensors whose names match a pattern, before the other two. The
///   first rule that matches wins.
///
/// A tensor that does not fill the blocks of a quantized type is stored as the float type, `F16`
/// without one; vectors keep theirs. Weights that the file has quantized change only by a rule or
/// by [`Recipe::quantize`], and integers never change.
///
/// ```
/// use forja::{DType, io::Recipe};
/// let recipe = Recipe::new()
///     .float(DType::F16)?
///     .quantize(DType::Q4K)?
///     .rule("lm_head", DType::Q8_0)?;
/// // The same, as a user would write it.
/// let same = Recipe::parse("q4_k,lm_head=q8_0")?.float(DType::F16)?;
/// assert_eq!(recipe.to_string(), same.to_string());
/// # Ok::<(), forja::Error>(())
/// ```
#[cfg(feature = "std")]
#[derive(Clone, Debug, Default)]
pub struct Recipe {
    float: Option<DType>,
    matrices: Option<Storage>,
    rules: Vec<(Regex, Storage)>,
}

/// Matrices with fewer values are not worth quantizing.
#[cfg(feature = "std")]
const SMALL: usize = 4096;

#[cfg(feature = "std")]
impl Recipe {
    /// Leaves every weight as it is, until it gets rules.
    pub fn new() -> Recipe {
        Recipe::default()
    }

    /// `FORMAT`, `PATTERN=FORMAT` or several of them separated by commas: the first form is
    /// [`Recipe::quantize`] and the second [`Recipe::rule`].
    pub fn parse(text: &str) -> Result<Recipe> {
        let mut recipe = Recipe::new();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            recipe = match part.rsplit_once('=') {
                Some((pattern, format)) => recipe.rule(pattern, format.parse::<Storage>()?)?,
                None if recipe.matrices.is_some() => {
                    return Err(bad(format!("{text:?} has two formats without a pattern")));
                }
                None => recipe.quantize(part.parse::<Storage>()?)?,
            };
        }
        Ok(recipe)
    }

    /// The type of float weights: `F32`, `F16`, `BF16` or `F64`.
    pub fn float(mut self, dtype: DType) -> Result<Recipe> {
        if !dtype.is_float() {
            return Err(bad(format!(
                "{dtype:?} is not a float type to compute with"
            )));
        }
        self.float = Some(dtype);
        Ok(self)
    }

    /// The type of the matrices of linear layers.
    pub fn quantize(mut self, to: impl Into<Storage>) -> Result<Recipe> {
        let to = to.into();
        to.check()?;
        self.matrices = Some(to);
        Ok(self)
    }

    /// The type of the tensors whose names match `pattern`, a regular expression.
    pub fn rule(mut self, pattern: &str, to: impl Into<Storage>) -> Result<Recipe> {
        let to = to.into();
        to.check()?;
        let regex =
            Regex::new(pattern).map_err(|e| bad(format!("bad pattern {pattern:?}: {e}")))?;
        self.rules.push((regex, to));
        Ok(self)
    }

    /// What [`Recipe::quantize`] was given. A program whose matrices do not look like those of
    /// linear layers, such as the kernels of a convolution, can make rules for them with it.
    pub fn matrices(&self) -> Option<Storage> {
        self.matrices
    }

    /// Whether it keeps every weight as the file has it.
    pub fn is_empty(&self) -> bool {
        self.float.is_none() && self.matrices.is_none() && self.rules.is_empty()
    }

    /// A tensor in the float type of the recipe, for one that cannot be in blocks.
    pub(super) fn plain(&self, t: Tensor) -> Tensor {
        match self.float {
            Some(d) if t.dtype().is_float() && (t.rank() > 1 || d == DType::F32) => t.to_dtype(d),
            _ => t,
        }
    }

    /// What a tensor stored as `from` is converted to, if anything.
    pub(super) fn target(&self, name: &str, shape: &[usize], from: Storage) -> Option<Storage> {
        if matches!(from, Storage::Plain(d) if !d.is_float() && !d.is_small_float() && !d.is_quantized())
        {
            return None;
        }
        let vector = shape.len() < 2;
        let float = || {
            let to = self.float.filter(|&d| !vector || d == DType::F32);
            to.filter(|_| !from.is_quantized()).map(Storage::Plain)
        };
        let to = match self.rules.iter().find(|(r, _)| r.is_match(name)) {
            Some(&(_, to)) => Some(to),
            None => self.matrices.filter(|_| is_linear(name, shape)),
        };
        let to = match to {
            Some(to) if to.fits(shape) => Some(to),
            Some(_) if vector => float(),
            Some(_) => Some(Storage::Plain(self.float.unwrap_or(DType::F16))),
            None => float(),
        };
        to.filter(|&to| to != from)
    }
}

#[cfg(feature = "std")]
impl fmt::Display for Recipe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut parts = Vec::new();
        parts.extend(self.float.map(|d| format!("floats {}", Storage::Plain(d))));
        parts.extend(self.matrices.map(|s| format!("matrices {s}")));
        parts.extend(self.rules.iter().map(|(r, s)| format!("{r} {s}")));
        if parts.is_empty() {
            return f.write_str("as in the file");
        }
        f.write_str(&parts.join(", "))
    }
}

#[cfg(feature = "std")]
fn is_linear(name: &str, shape: &[usize]) -> bool {
    let name = name.to_lowercase();
    let other = ["emb", "embd", "norm", "wte", "wpe"]
        .iter()
        .any(|n| name.contains(n));
    shape.len() == 2 && shape[0] * shape[1] >= SMALL && name.ends_with("weight") && !other
}

/// A weight in any [`Storage`]. Cloning shares the data.
#[derive(Clone, Debug)]
pub enum Weight {
    /// A tensor of any [`DType`].
    Tensor(Tensor),
    /// A weight in blocks from outside GGUF.
    Blocks(BlockWeight),
    /// One with LoRA adapters that are not added to it, from [`Weight::with_lora`].
    Lora(Box<LoraWeight>),
}

/// A weight and what LoRA adapters add to its products: see [`Weight::with_lora`].
#[derive(Clone, Debug)]
pub struct LoraWeight {
    base: Weight,
    parts: Vec<LowRank>,
}

impl LoraWeight {
    /// The weight without adapters, which shares its data.
    pub fn base(&self) -> &Weight {
        &self.base
    }

    /// The adapters, in the order they were added.
    pub fn parts(&self) -> &[LowRank] {
        &self.parts
    }
}

impl From<Tensor> for Weight {
    fn from(t: Tensor) -> Weight {
        Weight::Tensor(t)
    }
}

impl From<BlockWeight> for Weight {
    fn from(w: BlockWeight) -> Weight {
        Weight::Blocks(w)
    }
}

impl Weight {
    /// `x W^T`, what a linear layer computes: [`Tensor::matmul_t`] or [`BlockWeight::product`].
    pub fn product(&self, x: &Tensor) -> Tensor {
        match self {
            Weight::Tensor(w) => x.matmul_t(w),
            Weight::Blocks(w) => w.product(x),
            Weight::Lora(w) => self.adapted(x, w.base.product(x)),
        }
    }

    /// `y`, the product of `x` with the weight alone, and what its adapters add.
    fn adapted(&self, x: &Tensor, y: Tensor) -> Tensor {
        let Weight::Lora(w) = self else { return y };
        // Summed in `F32`, and in the type of `y` at the end.
        let sum = w.parts.iter().fold(y.to_dtype(DType::F32), |y, l| &y + &l.product(x));
        sum.to_dtype(y.dtype())
    }

    /// The weight without its adapters.
    fn alone(&self) -> &Weight {
        match self {
            Weight::Lora(w) => &w.base,
            _ => self,
        }
    }

    /// [`Weight::product`] of the same `x` and each of these: see [`Tensor::matmul_t_each`].
    pub fn products(all: &[&Weight], x: &Tensor) -> Vec<Tensor> {
        let plain = |w: &&Weight| if let Weight::Tensor(t) = w.alone() { Some(t.clone()) } else { None };
        match all.iter().map(plain).collect::<Option<Vec<_>>>() {
            Some(each) => {
                let each = x.matmul_t_each(&each.iter().collect::<Vec<_>>());
                all.iter().zip(each).map(|(w, y)| w.adapted(x, y)).collect()
            }
            None => all.iter().map(|w| w.product(x)).collect(),
        }
    }

    /// [`Tensor::swiglu`] of the products of `x` with `gate` and `up`: see [`Tensor::matmul_t_swiglu`].
    pub fn swiglu(gate: &Weight, up: &Weight, x: &Tensor) -> Tensor {
        if let (Weight::Tensor(gate), Weight::Tensor(up)) = (gate, up) {
            return x.matmul_t_swiglu(gate, up);
        }
        let [gate, up] = <[Tensor; 2]>::try_from(Weight::products(&[gate, up], x)).expect("two products");
        gate.swiglu(&up)
    }

    /// This weight with a LoRA adapter beside it: [`Weight::product`] adds `scale * B (A x)`, and the weight stays as
    /// it is stored. The data is shared, so another adapter or another scale ([`LowRank::times`]) costs nothing: start
    /// again from [`Weight::without_lora`].
    ///
    /// A quantized weight loses nothing here, while adding the adapter to it ([`Weight::merge`]) rounds the sum.
    pub fn with_lora(&self, lora: &LowRank) -> Result<Weight> {
        let shape = self.shape();
        if shape.len() != 2 {
            return Err(bad(format!("a LoRA apart from a weight {shape:?}: only for matrices")));
        }
        lora.check(&shape)?;
        let mut w = match self {
            Weight::Lora(w) => w.clone(),
            _ => Box::new(LoraWeight { base: self.clone(), parts: Vec::new() }),
        };
        w.parts.push(lora.to_device(self.device()));
        Ok(Weight::Lora(w))
    }

    /// The weight without the adapters of [`Weight::with_lora`].
    pub fn without_lora(&self) -> Weight {
        self.alone().clone()
    }

    /// `W + scale * B A`, stored as this one. A quantized weight is opened and quantized again on the CPU, which rounds
    /// the sum, and it is an error in the formats of GPTQ and AWQ and in the types that need an importance matrix.
    /// Adapters that were beside it are added too.
    pub fn merge(&self, lora: &LowRank) -> Result<Weight> {
        let (storage, device) = (self.storage(), self.device());
        // Before the work, not after it.
        storage.check()?;
        Ok(self.merged(core::slice::from_ref(lora))?.convert(storage)?.to_device(device))
    }

    /// The sum with these adapters and those beside it, in `F32`.
    pub(super) fn merged(&self, parts: &[LowRank]) -> Result<Weight> {
        let shape = self.shape();
        let own = match self {
            Weight::Lora(w) => &w.parts[..],
            _ => &[],
        };
        let start = self.alone().tensor().to_float().to_dtype(DType::F32);
        let sum = own.iter().chain(parts).try_fold(start, |w, l| {
            Ok::<_, Error>(&w + &l.to_device(w.device()).delta(&shape)?)
        })?;
        Ok(Weight::Tensor(sum))
    }

    /// The weight as a tensor: itself, or its values in `F32` when it is in blocks or has adapters beside it.
    pub fn tensor(&self) -> Tensor {
        match self {
            Weight::Tensor(t) => t.clone(),
            Weight::Blocks(w) => w.dequantize(),
            Weight::Lora(_) => match self.merged(&[]) {
                Ok(Weight::Tensor(t)) => t,
                _ => unreachable!("the shapes were checked"),
            },
        }
    }

    /// Where the values are.
    pub fn device(&self) -> &Device {
        match self {
            Weight::Tensor(t) => t.device(),
            Weight::Blocks(w) => w.device(),
            Weight::Lora(w) => w.base.device(),
        }
    }

    /// The shape of its values.
    pub fn shape(&self) -> Vec<usize> {
        match self {
            Weight::Tensor(t) => t.shape().to_vec(),
            Weight::Blocks(w) => w.shape().to_vec(),
            Weight::Lora(w) => w.base.shape(),
        }
    }

    /// How it is stored, without its adapters.
    pub fn storage(&self) -> Storage {
        match self {
            Weight::Tensor(t) => Storage::Plain(t.dtype()),
            Weight::Blocks(w) => Storage::Blocks(w.format()),
            Weight::Lora(w) => w.base.storage(),
        }
    }

    /// Memory of the values.
    pub fn bytes(&self) -> usize {
        match self {
            Weight::Tensor(t) => t.dtype().bytes(t.len()),
            Weight::Blocks(w) => w.bytes(),
            Weight::Lora(w) => {
                w.base.bytes() + w.parts.iter().map(|l| 4 * (l.a().len() + l.b().len())).sum::<usize>()
            }
        }
    }

    /// A copy on another device, stored in the same way.
    pub fn to_device(&self, device: &Device) -> Weight {
        match self {
            Weight::Tensor(t) => Weight::Tensor(t.to_device(device)),
            Weight::Blocks(w) => Weight::Blocks(w.to_device(device)),
            Weight::Lora(w) => Weight::Lora(Box::new(LoraWeight {
                base: w.base.to_device(device),
                parts: w.parts.iter().map(|l| l.to_device(device)).collect(),
            })),
        }
    }

    /// The matrix that gives the outputs `at..at + len`: rows of this one, in the same storage. For
    /// checkpoints that keep several layers in one matrix, such as queries, keys and values.
    ///
    /// The rows of a tensor are copied as they are stored. Those in blocks are quantized again, which
    /// may change them a little and is an error in the formats of GPTQ and AWQ.
    pub fn rows(&self, at: usize, len: usize) -> Result<Weight> {
        let shape = self.shape();
        if shape.len() < 2 || at + len > shape[shape.len() - 2] {
            return Err(bad(format!("no rows {at}..{} in {shape:?}", at + len)));
        }
        match self {
            Weight::Tensor(t) => Ok(t.rows(at, len).to_dtype(t.dtype()).into()),
            Weight::Blocks(w) => {
                let cpu = Weight::from(w.dequantize().to_device(&crate::Device::cpu()).rows(at, len));
                Ok(cpu.convert(self.storage())?.to_device(w.device()))
            }
            Weight::Lora(w) => w.parts.iter().try_fold(w.base.rows(at, len)?, |rows, l| {
                rows.with_lora(&LowRank::new(l.a(), &l.b().narrow(0, at, len), l.scale())?)
            }),
        }
    }

    /// Converts on the CPU, where quantizing runs, and leaves the adapters beside the weight. The types that need an importance matrix are an
    /// error: see [`super::Imatrix::quantize`].
    pub fn convert(&self, to: Storage) -> Result<Weight> {
        to.check()?;
        if self.storage() == to {
            return Ok(self.clone());
        }
        to.check_shape(&self.shape())?;
        if let Weight::Lora(w) = self {
            let base = w.base.convert(to)?;
            return w.parts.iter().try_fold(base, |w, l| w.with_lora(l));
        }
        let t = self.tensor();
        Ok(match to {
            Storage::Plain(d) => {
                missing(d)?;
                Weight::Tensor(t.to_dtype(d))
            }
            Storage::Blocks(f) => Weight::Blocks(BlockWeight::quantize(&t, f)?),
        })
    }
}

/// An error if `dtype` cannot do without importances.
pub(super) fn missing(dtype: DType) -> Result<()> {
    if dtype.needs_importance() {
        return Err(Error::Format(format!(
            "{dtype:?} needs an importance matrix (`Imatrix`), and there is none for this weight"
        )));
    }
    Ok(())
}
