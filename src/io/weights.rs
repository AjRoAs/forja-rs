//! One way to open the weights of a model, whatever file they are in: [`Weights`].

use super::gguf::{self, Gguf};
use super::imatrix::Imatrix;
use super::{Adapter, LowRank};
use super::recipe::{Recipe, Storage, Weight};
use super::source::Source;
use super::{
    BurnPack, Later, PtFile, Remap, SafeFile, TensorSource, burnpack, format_err, write_safetensors,
};
use crate::nn::{Checkpoint, QuantLinear, gptq_bits};
use crate::placement::Placement;
use crate::{BlockFormat, BlockWeight, DType, Device, Error, Result, Tensor};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn bad(why: String) -> Error {
    Error::Format(why)
}

enum File {
    Safe(SafeFile),
    Gguf(Gguf),
    Pt(Box<PtFile>),
    Burn(BurnPack),
}

/// Ends of the names of weights, in the order they are looked for.
const KINDS: [&str; 9] = [
    ".safetensors.index.json",
    ".safetensors",
    ".gguf",
    ".bpk",
    ".bin.index.json",
    ".bin",
    ".pth",
    ".pt",
    ".ckpt",
];
/// The usual names in a directory of Hugging Face, ahead of its other files.
const MAIN: [&str; 3] = ["model", "diffusion_pytorch_model", "pytorch_model"];

impl File {
    /// Tells the format by its first bytes, not by the name.
    fn open(path: &Path, map: bool) -> Result<File> {
        let source = Source::open_with(path, map)?;
        let head = source.read(0, source.len().min(512))?;
        Ok(match kind(&head)? {
            Kind::Gguf => File::Gguf(Gguf::from_source(source)?),
            Kind::Burn => File::Burn(BurnPack::from_source(source)?),
            Kind::Pt => File::Pt(Box::new(PtFile::from_source(source)?)),
            Kind::Safe => File::Safe(SafeFile::from_source(source)?),
        })
    }

    fn is_mapped(&self) -> bool {
        match self {
            File::Safe(f) => f.is_mapped(),
            File::Gguf(f) => f.is_mapped(),
            File::Pt(f) => f.is_mapped(),
            File::Burn(f) => f.is_mapped(),
        }
    }

    fn from_bytes(bytes: Vec<u8>) -> Result<File> {
        Ok(match kind(&bytes)? {
            Kind::Gguf => File::Gguf(Gguf::from_bytes(bytes)?),
            Kind::Burn => File::Burn(BurnPack::from_bytes(bytes)?),
            Kind::Pt => File::Pt(Box::new(PtFile::from_bytes(bytes)?)),
            Kind::Safe => File::Safe(SafeFile::from_bytes(bytes)?),
        })
    }

    fn names(&self) -> Vec<String> {
        match self {
            File::Safe(f) => f.names().map(str::to_string).collect(),
            File::Gguf(f) => f.tensors.keys().cloned().collect(),
            File::Pt(f) => f.names().map(str::to_string).collect(),
            File::Burn(f) => f.names().map(str::to_string).collect(),
        }
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        match self {
            File::Safe(f) => f.shape(name),
            File::Gguf(f) => f.tensors.get(name).map(|t| &t.shape[..]),
            File::Pt(f) => f.shape(name),
            File::Burn(f) => f.shape(name),
        }
    }

    fn dtype(&self, name: &str) -> Option<DType> {
        match self {
            File::Safe(f) => f.dtype(name),
            File::Gguf(f) => f.tensors.get(name)?.dtype(),
            File::Pt(f) => f.dtype(name),
            File::Burn(f) => f.dtype(name),
        }
    }

    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        match self {
            File::Safe(f) => f.tensor(name, device),
            File::Gguf(f) => f.tensor(name, device),
            File::Pt(f) => f.tensor(name, device),
            File::Burn(f) => f.tensor(name, device),
        }
    }
}

enum Kind {
    Safe,
    Gguf,
    Pt,
    Burn,
}

fn kind(head: &[u8]) -> Result<Kind> {
    if head.starts_with(b"GGUF") {
        return Ok(Kind::Gguf);
    }
    if head.starts_with(&burnpack::MAGIC.to_le_bytes()) {
        return Ok(Kind::Burn);
    }
    // The length of a safetensors header may have those two bytes too, but then its JSON follows.
    let pickle = head.first() == Some(&0x80)
        && head.get(1).is_some_and(|v| (1..=5).contains(v))
        && head.get(8) != Some(&b'{');
    if head.starts_with(b"PK\x03\x04") || head.get(257..262) == Some(b"ustar") || pickle {
        return Ok(Kind::Pt);
    }
    // The length of the header, and then its JSON.
    if head.get(8) == Some(&b'{') {
        return Ok(Kind::Safe);
    }
    Err(bad(
        "not safetensors, GGUF, PyTorch nor burnpack (ONNX models open with forja::graph)".into(),
    ))
}

/// What [`Weights::info`] tells without reading the values.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    /// In the file, before [`Remap`] transposes or changes it.
    pub shape: Vec<usize>,
    /// How the file stores it. `None` for a type that forja lacks: reading it is an error.
    pub stored: Option<Storage>,
    /// How [`Weights::weight`] returns it.
    pub loads: Option<Storage>,
}

/// Where a tensor is: the file and its name there. For a linear layer in blocks, the name of the
/// weight the others go with, `layer.weight`, which the file may not have.
#[derive(Clone)]
struct Origin {
    file: usize,
    layer: Option<Checkpoint>,
    /// The norms and the directions that [`Weights::weight_norm`] joins, by their names in the files.
    norm: Option<[String; 2]>,
    /// The tensor of the files that this is a part of.
    cut: Option<Cut>,
}

/// A tensor made of another one: see [`Weights::cut`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cut {
    from: String,
    rows: Option<Range<usize>>,
    transposed: bool,
    matrix: bool,
    swapped: bool,
    shaped: Option<Vec<usize>>,
    times: Option<String>,
}

impl Cut {
    /// The whole tensor `from`, by its name in the files.
    pub fn of(from: impl Into<String>) -> Cut {
        Cut { from: from.into(), ..Cut::default() }
    }
    /// Only these rows: those of the first axis.
    pub fn rows(mut self, rows: Range<usize>) -> Cut {
        self.rows = Some(rows);
        self
    }
    /// The matrix with its axes swapped, after taking the rows.
    pub fn transposed(mut self) -> Cut {
        self.transposed = true;
        self
    }
    /// A convolution with a kernel of one element as the matrix that it is, `[outputs, inputs]`. A matrix stays as it is.
    pub fn matrix(mut self) -> Cut {
        self.matrix = true;
        self
    }
    /// With the second half of its rows before the first.
    pub fn swapped(mut self) -> Cut {
        self.swapped = true;
        self
    }
    /// The same elements in another shape, after everything else.
    pub fn shaped(mut self, shape: &[usize]) -> Cut {
        self.shaped = Some(shape.to_vec());
        self
    }
    /// Multiplied by the tensor `scale` of the files, of one element or one for each row, in `F32`: what the
    /// `F8E4M3FN` of ComfyUI needs.
    pub fn times(mut self, scale: impl Into<String>) -> Cut {
        self.times = Some(scale.into());
        self
    }
    fn is_whole(&self) -> bool {
        *self == Cut::of(&self.from[..])
    }
    /// The type of the part, from that of the tensor.
    fn dtype(&self, own: DType) -> DType {
        if self.times.is_some() { DType::F32 } else { own }
    }

    /// The shape of the part, from that of the tensor.
    fn shape(&self, all: &[usize]) -> Option<Vec<usize>> {
        let mut shape = all.to_vec();
        if let Some(rows) = &self.rows {
            if rows.is_empty() || rows.end > *shape.first()? {
                return None;
            }
            shape[0] = rows.len();
        }
        if self.matrix {
            if shape.len() < 2 || shape[2..].iter().any(|n| *n != 1) {
                return None;
            }
            shape.truncate(2);
        }
        if self.transposed {
            let [a, b] = shape[..] else { return None };
            shape = vec![b, a];
        }
        if self.swapped && !shape.first()?.is_multiple_of(2) {
            return None;
        }
        if let Some(new) = &self.shaped {
            if new.iter().product::<usize>() != shape.iter().product::<usize>() {
                return None;
            }
            shape.clone_from(new);
        }
        Some(shape)
    }
    fn take(&self, mut t: Tensor, scale: Option<Tensor>) -> Tensor {
        if let Some(scale) = scale {
            let mut each = vec![1; t.shape().len()];
            if scale.len() > 1 {
                each[0] = scale.len();
            }
            t = t.to_dtype(DType::F32) * scale.to_dtype(DType::F32).reshape(&each);
        }
        if let Some(rows) = &self.rows {
            t = t.narrow(0, rows.start, rows.len());
        }
        if self.matrix {
            t = t.reshape(&[t.shape()[0], t.shape()[1]]);
        }
        if self.transposed {
            t = t.transpose(0, 1);
        }
        if self.swapped {
            let half = t.shape()[0] / 2;
            t = Tensor::cat(&[&t.narrow(0, half, half), &t.narrow(0, 0, half)], 0);
        }
        if let Some(shape) = &self.shaped { t.reshape(shape) } else { t }
    }
}

/// What adapters change of a weight.
#[derive(Clone, Default)]
struct Changes {
    /// What takes its place.
    whole: Option<Tensor>,
    /// Added to it.
    merged: Vec<LowRank>,
    /// Beside it, where it can be.
    apart: Vec<LowRank>,
}

/// The weights of a model: safetensors, GGUF, PyTorch (`.pt`, `.pth`, `.bin`) or Burn (`.bpk`), in
/// one file or several.
///
/// Opening reads names, shapes and types. Each tensor is read when it is asked for, converted as
/// the [`Recipe`] says and put on the device. The linear layers that Hugging Face stores in several
/// tensors (GPTQ, AWQ, bitsandbytes, NVFP4, MXFP8, MXFP6) appear as a single `layer.weight`.
///
/// ```no_run
/// use forja::{DType, Device, io::{Recipe, Weights}};
/// let weights = Weights::open("model.safetensors.index.json")?
///     .to(&Device::open("cuda:0")?)
///     .recipe(Recipe::parse("q4_k,lm_head=q8_0")?);
/// for name in weights.names() {
///     println!("{name}: {:?}", weights.info(name));
/// }
/// // The matrix of a linear layer, in any storage: `w.product(&x)`.
/// let w = weights.weight("model.layers.0.mlp.up_proj.weight")?;
/// // Anything else is a tensor.
/// let norm = weights.tensor("model.norm.weight")?;
/// weights.save("model.gguf")?;
/// # Ok::<(), forja::Error>(())
/// ```
pub struct Weights {
    files: Vec<File>,
    /// By the names in the files.
    origins: BTreeMap<String, Origin>,
    /// Names given to those of the files.
    names: BTreeMap<String, String>,
    /// By the names in the files.
    changes: BTreeMap<String, Changes>,
    remap: Remap,
    recipe: Recipe,
    imatrix: Option<Arc<Imatrix>>,
    device: Device,
    placement: Option<Placement>,
}

impl Weights {
    /// Opens a file, an index of Hugging Face (`*.index.json`), any part of a GGUF model split by
    /// llama.cpp, or a directory with one of them. A path that does not exist also stands for
    /// itself with an extension of weights: `dir/vae` opens `dir/vae.safetensors`.
    ///
    /// The format is told by the contents of the file. `config.json` in the same directory tells
    /// how quantized layers are stored.
    pub fn open(path: impl AsRef<Path>) -> Result<Weights> {
        Weights::open_mode(path.as_ref(), true)
    }

    /// As [`Weights::open`], but reads tensors with normal file I/O instead of memory mapping.
    pub fn open_copied(path: impl AsRef<Path>) -> Result<Weights> {
        Weights::open_mode(path.as_ref(), false)
    }

    fn open_mode(path: &Path, map: bool) -> Result<Weights> {
        Weights::open_path(path, map).map_err(|e| match e {
            Error::Io(e) => Error::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {e}", path.display()),
            )),
            Error::Format(why) => bad(format!("{}: {why}", path.display())),
            other => other,
        })
    }

    fn open_path(path: &Path, map: bool) -> Result<Weights> {
        let path = find(path)?;
        let dir = path.parent().unwrap_or(Path::new("")).to_path_buf();
        let config = || -> Option<Checkpoint> {
            let text = std::fs::read(dir.join("config.json")).ok()?;
            Checkpoint::from_config(&serde_json::from_slice(&text).ok()?)
        };
        if path.extension().is_some_and(|e| e == "json") {
            let (files, map) = read_index(&path, map)?;
            return Weights::new(files, Some(map), config);
        }
        let parts = split_parts(&path);
        let files = parts
            .iter()
            .map(|p| File::open(p, map))
            .collect::<Result<Vec<_>>>()?;
        Weights::new(files, None, config)
    }

    /// Whether every file behind these weights is memory-mapped.
    pub fn is_mapped(&self) -> bool {
        !self.files.is_empty() && self.files.iter().all(File::is_mapped)
    }

    /// The contents of a single file, for example one that a browser downloaded.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Weights> {
        Weights::new(vec![File::from_bytes(bytes)?], None, || None)
    }

    fn new(
        files: Vec<File>,
        map: Option<BTreeMap<String, usize>>,
        config: impl FnOnce() -> Option<Checkpoint>,
    ) -> Result<Weights> {
        let mut place = BTreeMap::new();
        if let Some(map) = map {
            for (name, file) in map {
                if files[file].shape(&name).is_none() {
                    return Err(bad(format!(
                        "the index says that {name} is in a file that lacks it"
                    )));
                }
                place.insert(name, file);
            }
        } else {
            for (i, f) in files.iter().enumerate() {
                for name in f.names() {
                    if place.insert(name.clone(), i).is_some() {
                        return Err(bad(format!("{name} is in two of the files")));
                    }
                }
            }
        }
        let dtype = |name: &str| files[place[name]].dtype(name);
        let layers = block_layers(&place, &dtype, config)?;
        let mut origins = BTreeMap::new();
        for (name, &file) in &place {
            let inside = name
                .match_indices('.')
                .any(|(i, _)| layers.contains_key(&name[..i]) && is_piece(&name[i + 1..]));
            if !inside {
                origins.insert(
                    name.clone(),
                    Origin {
                        file,
                        layer: None,
                        norm: None,
                        cut: None,
                    },
                );
            }
        }
        for (prefix, (checkpoint, file)) in layers {
            let layer = Some(checkpoint);
            origins.insert(
                format!("{prefix}.weight"),
                Origin {
                    file,
                    layer,
                    norm: None,
                    cut: None,
                },
            );
        }
        let names = origins.keys().map(|n| (n.clone(), n.clone())).collect();
        Ok(Weights {
            files,
            origins,
            names,
            changes: BTreeMap::new(),
            remap: Remap::new(),
            recipe: Recipe::new(),
            imatrix: None,
            device: Device::cpu(),
            placement: None,
        })
    }

    /// The device to read tensors to. The CPU at first.
    pub fn to(mut self, device: &Device) -> Weights {
        self.device = device.clone();
        self.placement = None;
        self
    }

    /// Reads each tensor to the device that `placement` gives for its name, in place of the one of
    /// [`Weights::to`]. [`Setup::place`](crate::Setup::place) does it.
    pub fn place(mut self, placement: Placement) -> Weights {
        self.placement = Some(placement);
        self
    }

    /// The device that a tensor is read to.
    pub fn device_of(&self, name: &str) -> &Device {
        self.placement
            .as_ref()
            .map_or(&self.device, |p| p.device_of(name))
    }

    /// The device that tensors are read to, unless a placement says another.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// How to store what is read, by the names after [`Weights::remap`].
    pub fn recipe(mut self, recipe: Recipe) -> Weights {
        self.recipe = recipe;
        self
    }

    /// What to quantize with, by the names after [`Weights::remap`]. A weight that it lacks is
    /// quantized without importances, and is an error in the types that need them.
    pub fn imatrix(mut self, matrix: impl Into<Arc<Imatrix>>) -> Weights {
        self.imatrix = Some(matrix.into());
        self
    }

    /// Renames, leaves out, transposes and changes tensors, in place of any earlier remap. Those
    /// left out have no name here.
    pub fn remap(mut self, remap: Remap) -> Result<Weights> {
        (self.names, _) = remap.plan(self.origins.keys().cloned().collect())?;
        self.remap = remap;
        Ok(self)
    }

    /// Puts these in the place of the tensors of the files, each one all or a part of one of them: for checkpoints that
    /// keep several layers in one matrix, or other layers than those of the model. What comes after, as
    /// [`Weights::lora`], [`Weights::remap`] and the recipe, sees only them. Those of the files without a name here are
    /// left out.
    ///
    /// An error if one is not there, is in blocks or has another shape. It goes before any other change.
    pub fn cut(mut self, parts: impl IntoIterator<Item = (String, Cut)>) -> Result<Weights> {
        if !self.changes.is_empty() {
            return Err(bad("cut the tensors before adding an adapter".into()));
        }
        let mut origins = BTreeMap::new();
        for (name, cut) in parts {
            let origin = self.origins.get(&cut.from).ok_or_else(|| bad(format!("no tensor {}", cut.from)))?;
            if origin.layer.is_some() || origin.norm.is_some() || origin.cut.is_some() {
                return Err(bad(format!("{}: it cannot be cut", cut.from)));
            }
            let all = self.files[origin.file].shape(&cut.from).unwrap_or_default();
            if cut.shape(all).is_none() {
                return Err(bad(format!("{name}: it is not a part of {} {all:?}", cut.from)));
            }
            if let Some(scale) = &cut.times {
                let size = self.origins.get(scale).and_then(|o| self.files[o.file].shape(scale)).map(|s| s.iter().product::<usize>());
                if size.is_none_or(|n| n != 1 && Some(&n) != all.first()) {
                    return Err(bad(format!("{name}: {scale} is not its scale")));
                }
            }
            let part = Origin { cut: Some(cut), ..origin.clone() };
            if origins.insert(name.clone(), part).is_some() {
                return Err(bad(format!("{name} is twice")));
            }
        }
        self.origins = origins;
        (self.names, _) = self.remap.plan(self.origins.keys().cloned().collect())?;
        Ok(self)
    }

    /// Joins the weights that PyTorch keeps in two halves under weight normalization, `weight_g` and
    /// `weight_v` (or `parametrizations.weight.original0` and `original1`), into the `weight` that
    /// the layer multiplies by: each row of the second scaled to the norm in the first, in `F32`.
    /// Networks of audio are often published like this. [`Weights::remap`] sees the joined names.
    pub fn weight_norm(mut self) -> Result<Weights> {
        const HALVES: [[&str; 2]; 2] = [
            ["weight_g", "weight_v"],
            [
                "parametrizations.weight.original0",
                "parametrizations.weight.original1",
            ],
        ];
        let names: Vec<String> = self.origins.keys().cloned().collect();
        for [norms, rows] in HALVES {
            for g in names.iter().filter(|n| n.ends_with(&format!(".{norms}"))) {
                let layer = &g[..g.len() - norms.len()];
                let (v, joined) = (format!("{layer}{rows}"), format!("{layer}weight"));
                let Some(origin) = self.origins.get(&v).cloned() else {
                    continue;
                };
                if self.changes.contains_key(g) || self.changes.contains_key(&v) {
                    return Err(bad(format!("{joined}: join it before adding an adapter")));
                }
                if self.origins.contains_key(&joined) {
                    return Err(bad(format!("{joined} is also there as {g} and {v}")));
                }
                self.origins.remove(g);
                self.origins.remove(&v);
                let norm = Some([g.clone(), v]);
                self.origins.insert(joined, Origin { norm, ..origin });
            }
        }
        (self.names, _) = self.remap.plan(self.origins.keys().cloned().collect())?;
        Ok(self)
    }

    /// Reads the halves of [`Weights::weight_norm`] and joins them.
    fn join_norm(&self, [g, v]: &[String; 2]) -> Result<Tensor> {
        let read = |name: &str| {
            let file = self.files.iter().find(|f| f.shape(name).is_some());
            file.expect("listed when opened")
                .tensor(name, &Device::cpu())
        };
        let (norms, t) = (read(g)?, read(v)?);
        let rows = t.shape().first().copied().unwrap_or(0);
        if norms.len() != rows || norms.shape().first() != Some(&rows) {
            let (a, b) = (norms.shape(), t.shape());
            return Err(bad(format!(
                "{g} {a:?} is not a norm for each row of {v} {b:?}"
            )));
        }
        let mut values = t.to_vec();
        let row = (values.len() / rows.max(1)).max(1);
        for (row, g) in values.chunks_exact_mut(row).zip(norms.to_vec()) {
            let norm = row
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            // A row of zeros has no direction to scale: PyTorch gives NaN.
            let k = if norm == 0.0 {
                0.0
            } else {
                (f64::from(g) / norm) as f32
            };
            row.iter_mut().for_each(|x| *x *= k);
        }
        Ok(Tensor::from_vec(values, t.shape(), &Device::cpu()))
    }

    /// Adds a LoRA adapter to the weights as they are read, `W + strength * scale * B A`, before the changes of the
    /// [`Remap`] and of the [`Recipe`]. The names of the adapter are those of the files, before [`Weights::remap`]. It
    /// can be called several times, one for each adapter.
    ///
    /// A weight that the file has quantized is quantized again in the same type, which rounds the sum, unless the recipe
    /// asks for another. In the types that need an importance matrix it is an error without [`Weights::imatrix`], and in
    /// those of GPTQ and AWQ always, when the weight is read: use [`Weights::lora_apart`], or a recipe.
    ///
    /// An adapter that names a weight that is not here, or one of another shape, is an error, and then nothing changes.
    pub fn lora(self, adapter: &Adapter, strength: f32) -> Result<Weights> {
        self.adapt(adapter, strength, false)
    }

    /// As [`Weights::lora`], but [`Weights::weight`] returns the matrices with the adapter beside them, a
    /// [`Weight::Lora`], which can change it later and does not quantize again. What is not a matrix, what the remap
    /// changes and what is read with [`Weights::tensor`] or written with [`Weights::save`] has it added.
    pub fn lora_apart(self, adapter: &Adapter, strength: f32) -> Result<Weights> {
        self.adapt(adapter, strength, true)
    }

    fn adapt(mut self, adapter: &Adapter, strength: f32, apart: bool) -> Result<Weights> {
        let mut changes = self.changes.clone();
        for (name, t) in &adapter.whole {
            let shape = self.stored(name)?.0;
            // The rows of an embedding may be more, for new tokens.
            if t.shape().get(1..) != shape.get(1..) || t.rank() != shape.len() {
                return Err(bad(format!("{name}: the adapter has {:?} for a weight {shape:?}", t.shape())));
            }
            let change = changes.entry(name.clone()).or_default();
            if change.whole.replace(t.clone()).is_some() {
                return Err(bad(format!("{name}: two adapters replace it")));
            }
        }
        for (name, pair) in &adapter.pairs {
            let shape = match changes.get(name).and_then(|c| c.whole.as_ref()) {
                Some(t) => t.shape().to_vec(),
                None => self.stored(name)?.0,
            };
            pair.check(&shape).map_err(|e| within(name, e))?;
            let change = changes.entry(name.clone()).or_default();
            let pairs = if apart { &mut change.apart } else { &mut change.merged };
            pairs.push(pair.times(strength));
        }
        self.changes = changes;
        Ok(self)
    }

    /// Tells how the layers with `qweight` are stored, when no `config.json` is at hand.
    pub fn checkpoint(mut self, checkpoint: Checkpoint) -> Weights {
        for origin in self.origins.values_mut() {
            if matches!(
                origin.layer,
                Some(Checkpoint::Gptq | Checkpoint::GptqV2 | Checkpoint::Awq)
            ) {
                origin.layer = Some(checkpoint);
            }
        }
        self
    }

    /// The names of the tensors, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.names.keys().map(String::as_str)
    }

    /// Whether there is a tensor called `name`, after [`Weights::remap`].
    pub fn contains(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    /// The first file, if it is GGUF: its metadata holds the configuration and the tokenizer.
    pub fn gguf(&self) -> Option<&Gguf> {
        match self.files.first() {
            Some(File::Gguf(g)) => Some(g),
            _ => None,
        }
    }

    /// The first file, if it is one of PyTorch: [`PtFile::data`] is what it holds besides tensors.
    pub fn pt(&self) -> Option<&PtFile> {
        match self.files.first() {
            Some(File::Pt(p)) => Some(p),
            _ => None,
        }
    }

    /// The key-value pairs of a safetensors or `.bpk` file.
    pub fn metadata(&self) -> BTreeMap<String, String> {
        match self.files.first() {
            Some(File::Safe(f)) => f.metadata().clone(),
            Some(File::Burn(f)) => f.metadata().clone(),
            _ => BTreeMap::new(),
        }
    }

    /// What is known of a tensor without reading it.
    pub fn info(&self, name: &str) -> Option<Info> {
        let old = self.names.get(name)?;
        let (shape, stored) = match self.changes.get(old).and_then(|c| c.whole.as_ref()) {
            Some(t) => (t.shape().to_vec(), Some(Storage::Plain(t.dtype()))),
            None => self.stored(old).ok()?,
        };
        let loads = stored.map(|s| self.recipe.target(name, &shape, s).unwrap_or(s));
        Some(Info {
            shape,
            stored,
            loads,
        })
    }

    /// The shape and the type of a tensor, by its name in the files.
    fn stored(&self, old: &str) -> Result<(Vec<usize>, Option<Storage>)> {
        let find = || {
            let origin = self.origins.get(old)?;
            Some(match origin.layer {
                None if origin.norm.is_some() => {
                    let [_, v] = origin.norm.as_ref()?;
                    let shape = self.files.iter().find_map(|f| f.shape(v))?;
                    (shape.to_vec(), Some(Storage::Plain(DType::F32)))
                }
                None if let Some(cut) = &origin.cut => {
                    let f = &self.files[origin.file];
                    (cut.shape(f.shape(&cut.from)?)?, f.dtype(&cut.from).map(|d| Storage::Plain(cut.dtype(d))))
                }
                None => {
                    let f = &self.files[origin.file];
                    (f.shape(old)?.to_vec(), f.dtype(old).map(Storage::Plain))
                }
                Some(checkpoint) => {
                    let shape = |piece: &str| {
                        let piece = format!("{}.{piece}", prefix(old));
                        self.files.iter().find_map(|f| f.shape(&piece))
                    };
                    let (shape, format) = match checkpoint {
                        Checkpoint::BitsAndBytes => self.bitsandbytes_info(old)?,
                        _ => layer_info(checkpoint, &shape)?,
                    };
                    (shape.to_vec(), Some(Storage::Blocks(format)))
                }
            })
        };
        find().ok_or_else(|| bad(format!("no tensor {old}")))
    }

    /// The shape of a layer of bitsandbytes is only in the values of its `quant_state`.
    fn bitsandbytes_info(&self, old: &str) -> Option<([usize; 2], BlockFormat)> {
        [("nf4", BlockFormat::NF4), ("fp4", BlockFormat::FP4)]
            .into_iter()
            .find_map(|(kind, format)| {
                let name = format!("{old}.quant_state.bitsandbytes__{kind}");
                let state = self
                    .files
                    .iter()
                    .find_map(|f| f.tensor(&name, &Device::cpu()).ok())?;
                let state: Json = serde_json::from_slice(&state.to_bytes()).ok()?;
                let shape = state["shape"]
                    .as_array()?
                    .iter()
                    .map(|v| Some(v.as_u64()? as usize));
                Some((shape.collect::<Option<Vec<_>>>()?.try_into().ok()?, format))
            })
    }

    /// The tensors of a layer in blocks, on the CPU, by their names in the files.
    fn pieces(&self, old: &str) -> Result<BTreeMap<String, Tensor>> {
        let start = format!("{}.", prefix(old));
        let mut out = BTreeMap::new();
        for f in &self.files {
            for name in f
                .names()
                .into_iter()
                .filter(|n| n.strip_prefix(&start).is_some_and(is_piece))
            {
                let t = f.tensor(&name, &Device::cpu())?;
                out.insert(name, t);
            }
        }
        Ok(out)
    }

    /// Reads a weight as it is stored, on the CPU, and changes it as the adapters and the remap say.
    fn read(&self, name: &str) -> Result<Weight> {
        let old = self
            .names
            .get(name)
            .ok_or_else(|| bad(format!("no tensor {name}")))?;
        let w = match self.changes.get(old) {
            Some(c) => {
                let w = match &c.whole {
                    Some(t) => Weight::Tensor(t.clone()),
                    None => self.original(old)?,
                };
                let parts = [&c.merged[..], &c.apart[..]].concat();
                match parts.is_empty() {
                    true => w,
                    false => {
                        let (merged, stored) = (w.merged(&parts)?, w.storage());
                        // If the recipe changes its type, once is enough.
                        match self.recipe.target(name, &w.shape(), stored) {
                            Some(_) => merged,
                            None => self.store(name, merged, stored)?,
                        }
                    }
                }
            }
            None => self.original(old)?,
        };
        if !self.remap.changes(name) {
            return Ok(w);
        }
        self.remap.change(name, w.tensor()).map(Weight::Tensor)
    }

    /// A weight as the files have it, by its name in them.
    fn original(&self, old: &str) -> Result<Weight> {
        let origin = &self.origins[old];
        let cpu = Device::cpu();
        Ok(match (origin.layer, &origin.norm) {
            (None, Some(halves)) => Weight::Tensor(self.join_norm(halves)?),
            (None, None) if let Some(cut) = &origin.cut => {
                let scale = cut.times.as_ref().map(|s| self.files.iter().find(|f| f.shape(s).is_some()).expect("seen in `cut`").tensor(s, &cpu));
                Weight::Tensor(cut.take(self.files[origin.file].tensor(&cut.from, &cpu)?, scale.transpose()?))
            }
            (None, None) => Weight::Tensor(self.files[origin.file].tensor(old, &cpu)?),
            (Some(checkpoint), _) => {
                let layer = QuantLinear::load(&self.pieces(old)?, prefix(old), checkpoint, &cpu)?;
                Weight::Blocks(layer.weight)
            }
        })
    }

    /// `w` in another storage, with its importances if there are.
    fn store(&self, name: &str, w: Weight, to: Storage) -> Result<Weight> {
        let converted = match (to, &self.imatrix) {
            (Storage::Plain(d), Some(matrix)) if d.is_quantized() => {
                matrix.quantize(name, &w.tensor(), d).map(Weight::Tensor)
            }
            _ => w.convert(to),
        };
        converted.map_err(|e| within(name, e))
    }

    fn converted(&self, name: &str) -> Result<Weight> {
        self.fitted(name, self.read(name)?)
    }

    /// `w` as the recipe says.
    fn fitted(&self, name: &str, w: Weight) -> Result<Weight> {
        match self.recipe.target(name, &w.shape(), w.storage()) {
            Some(to) => self.store(name, w, to),
            None => Ok(w),
        }
    }

    /// The matrix of a linear layer, `[outputs, inputs]`, in whatever storage the recipe gives:
    /// only [`Weight::product`] multiplies by all of them.
    pub fn weight(&self, name: &str) -> Result<Weight> {
        self.weight_on(name, self.device_of(name))
    }

    /// A tensor that nothing changes on its way to the device, if this is one. Devices made of several split
    /// what they get from the host.
    fn as_stored(&self, name: &str, device: &Device) -> Option<Result<Tensor>> {
        let old = self.names.get(name)?;
        let origin = &self.origins[old];
        if self.changes.contains_key(old) || origin.layer.is_some() || origin.norm.is_some() || self.remap.changes(name) || device.members().is_some() {
            return None;
        }
        let old = match &origin.cut {
            Some(cut) if cut.is_whole() => &cut.from,
            Some(_) => return None,
            None => old,
        };
        let file = &self.files[origin.file];
        let stored = Storage::Plain(file.dtype(old)?);
        let same = self.recipe.target(name, file.shape(old)?, stored).is_none_or(|to| to == stored);
        same.then(|| file.tensor(old, device))
    }

    /// [`Weights::weight`] on another device.
    pub fn weight_on(&self, name: &str, device: &Device) -> Result<Weight> {
        if let Some(t) = self.as_stored(name, device) {
            return t.map(Weight::Tensor);
        }
        if let Some(old) = self.names.get(name).filter(|_| !self.remap.changes(name))
            && let Some(c) = self.changes.get(old)
            && c.whole.is_none()
            && c.merged.is_empty()
            && !c.apart.is_empty()
            && self.stored(old)?.0.len() == 2
        {
            let w = self.fitted(name, self.original(old)?)?.to_device(device);
            return c.apart.iter().try_fold(w, |w, l| w.with_lora(l));
        }
        Ok(self.converted(name)?.to_device(device))
    }

    /// A tensor. One in blocks is opened: they are only for [`Weights::weight`], so where the
    /// recipe asks for them it is stored as [`Recipe::float`] says.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        self.tensor_on(name, self.device_of(name))
    }

    /// [`Weights::tensor`] on another device.
    pub fn tensor_on(&self, name: &str, device: &Device) -> Result<Tensor> {
        if let Some(t) = self.as_stored(name, device) {
            return t;
        }
        let info = self.info(name);
        let t = match info.and_then(|i| i.loads) {
            Some(Storage::Blocks(_)) => self.recipe.plain(self.read(name)?.tensor()),
            _ => self.converted(name)?.tensor(),
        };
        Ok(t.to_device(device))
    }

    /// [`Weights::tensor`], or `None` if there is none of that name.
    pub fn find(&self, name: &str) -> Result<Option<Tensor>> {
        self.contains(name).then(|| self.tensor(name)).transpose()
    }

    /// Reads all of them.
    pub fn load(&self) -> Result<BTreeMap<String, Weight>> {
        self.names()
            .map(|n| Ok((n.to_string(), self.weight(n)?)))
            .collect()
    }

    /// The bytes of a tensor as [`Weights::weight`] returns it, without reading it.
    pub fn bytes(&self, name: &str) -> Option<usize> {
        Some(loaded_bytes(&self.info(name)?))
    }

    /// How many tensors [`Weights::weight`] returns in each storage, and their bytes.
    pub fn summary(&self) -> BTreeMap<String, (usize, usize)> {
        let mut out: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for info in self.names().filter_map(|n| self.info(n)) {
            let name = info.loads.map_or("unsupported".into(), |s| s.to_string());
            let entry = out.entry(name).or_default();
            entry.0 += 1;
            entry.1 += loaded_bytes(&info);
        }
        out
    }

    /// Writes every tensor as [`Weights::weight`] returns it, in the format of the extension:
    ///
    /// - `.gguf` holds the types of GGUF, and the metadata if they come from one.
    /// - `.safetensors` holds the types that are not quantized, and layers in blocks under the
    ///   names of Hugging Face, which [`Weights::open`] reads back. `MXFP8_E5M2`, `MXFP6_E3M2` and
    ///   `MXINT8` have no names there.
    /// - `.bpk` holds the types of Burn.
    ///
    /// Each tensor is read, converted and written before the next one, so the file may be larger than the memory; only
    /// layers in blocks, and what a [`Remap`](crate::io::Remap) changes, are all in memory from the start. If the format
    /// lacks a type or anything else fails, `path` stays as it was.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut tensors = BTreeMap::new();
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        if !matches!(extension, "gguf" | "safetensors" | "bpk") {
            return Err(bad(format!(
                "{}: weights are written as .gguf, .safetensors or .bpk",
                path.display()
            )));
        }
        let mut later = BTreeMap::new();
        for name in self.names() {
            // shortcut: a block layer becomes several tensors, whose types only its conversion tells. Describe them before if
            // files of blocks larger than the memory are needed.
            if let Some(Info { shape, loads: Some(Storage::Plain(dtype)), .. }) = self.info(name)
                && !self.remap.changes(name)
            {
                let read = Box::new(move || match self.converted(name)? {
                    Weight::Tensor(t) => Ok(t),
                    _ => Err(bad(format!("{name}: in blocks, where a tensor was expected"))),
                });
                later.insert(name, Later { dtype, shape, read });
                continue;
            }
            match self.converted(name)? {
                Weight::Tensor(t) => {
                    tensors.insert(name.to_string(), t);
                }
                Weight::Lora(_) => unreachable!("only `weight_on` leaves adapters apart"),
                Weight::Blocks(w) if extension == "safetensors" => {
                    let old = &self.names[name];
                    let start = prefix(name);
                    if self.origins[old].layer.is_some()
                        && matches!(w.format(), BlockFormat::Grouped { .. })
                    {
                        // As they were: these codes cannot be made again.
                        for (piece, t) in self.pieces(old)? {
                            tensors.insert(format!("{start}{}", &piece[prefix(old).len()..]), t);
                        }
                        continue;
                    }
                    let pieces = layer_pieces(&w).ok_or_else(|| {
                        let storage = Storage::Blocks(w.format());
                        bad(format!(
                            "{name}: safetensors files have no names for {storage}"
                        ))
                    })?;
                    for (piece, t) in pieces {
                        tensors.insert(format!("{start}.{piece}"), t);
                    }
                }
                Weight::Blocks(w) => {
                    return Err(bad(format!(
                        "{name}: .{extension} has no {}",
                        Storage::Blocks(w.format())
                    )));
                }
            }
        }
        later.extend(Later::all(&tensors));
        match extension {
            "gguf" => {
                let mut metadata = self.gguf().map(|g| g.metadata.clone()).unwrap_or_default();
                if !self.recipe.is_empty() {
                    // The type most tensors had. llama.cpp works it out again.
                    metadata.remove("general.file_type");
                }
                // The parts of a split model are joined.
                metadata.retain(|k, _| !k.starts_with("split."));
                gguf::save_later(path, &metadata, &later)
            }
            "bpk" => burnpack::save_later(path, &later),
            _ => {
                let metadata = self.metadata().into_iter().collect();
                write_safetensors(path, &later, Some(metadata))
            }
        }
    }
}

impl TensorSource for Weights {
    fn names(&self) -> Vec<String> {
        self.names.keys().cloned().collect()
    }
    /// As [`Weights::tensor`], on another device.
    fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        self.tensor_on(name, device)
    }
}

fn loaded_bytes(info: &Info) -> usize {
    let len: usize = info.shape.iter().product();
    match info.loads {
        Some(Storage::Plain(d)) => d.bytes(len),
        Some(Storage::Blocks(f)) => len * f.bits() / 8,
        None => 0,
    }
}

/// An error with the name of the tensor.
fn within(name: &str, e: Error) -> Error {
    match e {
        Error::Format(why) => bad(format!("{name}: {why}")),
        other => other,
    }
}

/// `layer` of `layer.weight`.
fn prefix(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

/// Whether a tensor of a layer is part of its weight. The bias is not, nor is an adapter.
fn is_piece(name: &str) -> bool {
    matches!(name, "weight" | "qweight" | "qzeros" | "scales" | "g_idx" | "SCB")
        || name.starts_with("weight.")
        || name.starts_with("weight_")
}

/// Layers stored in blocks by their prefix, how, and the file of the first tensor.
fn block_layers(
    place: &BTreeMap<String, usize>,
    dtype: &dyn Fn(&str) -> Option<DType>,
    config: impl FnOnce() -> Option<Checkpoint>,
) -> Result<BTreeMap<String, (Checkpoint, usize)>> {
    let mut layers = BTreeMap::new();
    let mut config = Some(config);
    let mut grouped = None;
    for (name, &file) in place {
        let Some((layer, piece)) = name.rsplit_once('.') else {
            continue;
        };
        let is = |piece: &str, ty: DType| {
            let name = format!("{layer}.{piece}");
            place.contains_key(&name) && dtype(&name) == Some(ty)
        };
        let has = |piece: &str| place.contains_key(&format!("{layer}.{piece}"));
        let checkpoint = match piece {
            "qweight" if has("scales") && has("qzeros") => {
                // The same tensors in two layouts, that only the configuration tells apart.
                let known = *grouped.get_or_insert_with(|| config.take().and_then(|c| c()));
                match known {
                    Some(c @ (Checkpoint::Gptq | Checkpoint::GptqV2 | Checkpoint::Awq)) => c,
                    _ => Checkpoint::Gptq,
                }
            }
            "SCB" => Checkpoint::BitsAndBytes8,
            "bitsandbytes__nf4" | "bitsandbytes__fp4" => {
                if let Some(layer) = layer.strip_suffix(".weight.quant_state") {
                    layers.insert(layer.to_string(), (Checkpoint::BitsAndBytes, file));
                }
                continue;
            }
            "weight_scale"
                if is(piece, DType::F8E4M3FN)
                    && (has("weight_scale_2") || has("weight_global_scale")) =>
            {
                Checkpoint::NvFp4
            }
            "weight_scale" if is(piece, DType::U8) && is("weight", DType::F8E4M3FN) => {
                Checkpoint::MxFp8
            }
            "weight_scale" if is(piece, DType::U8) && is("weight_packed", DType::U8) => {
                Checkpoint::MxFp6
            }
            _ => continue,
        };
        layers.insert(layer.to_string(), (checkpoint, file));
    }
    Ok(layers)
}

/// The shape and the format of a layer in blocks, from the shapes of its tensors.
fn layer_info<'a>(
    checkpoint: Checkpoint,
    shape: &dyn Fn(&str) -> Option<&'a [usize]>,
) -> Option<([usize; 2], BlockFormat)> {
    let matrix = |piece: &str| <[usize; 2]>::try_from(shape(piece)?).ok();
    let blocks = |size: usize| matrix("weight_scale").map(|[n, blocks]| [n, blocks * size]);
    Some(match checkpoint {
        Checkpoint::Gptq | Checkpoint::GptqV2 => {
            let ([rows, outputs], [_, words]) = (matrix("qweight")?, matrix("qzeros")?);
            let inputs = shape("g_idx").map(|g| g.iter().product());
            let bits = gptq_bits([rows, outputs], words, inputs)?;
            let inputs = inputs.unwrap_or(rows * 32 / bits);
            ([outputs, inputs], BlockFormat::Grouped { bits })
        }
        Checkpoint::Awq => {
            let [inputs, words] = matrix("qweight")?;
            ([8 * words, inputs], BlockFormat::Grouped { bits: 4 })
        }
        Checkpoint::BitsAndBytes => return None,
        Checkpoint::BitsAndBytes8 => (matrix("weight")?, BlockFormat::Grouped { bits: 8 }),
        Checkpoint::NvFp4 => (blocks(16)?, BlockFormat::NVFP4),
        Checkpoint::MxFp8 => (blocks(32)?, BlockFormat::MXFP8_E4M3),
        Checkpoint::MxFp6 => (blocks(32)?, BlockFormat::MXFP6_E2M3),
    })
}

/// The tensors that [`QuantLinear::load`] reads a weight from, if checkpoints have the format.
fn layer_pieces(w: &BlockWeight) -> Option<Vec<(&'static str, Tensor)>> {
    let ([n, k], cpu) = (w.shape(), Device::cpu());
    let codes = w.codes();
    let pairs = |high_first: bool| -> Vec<u8> {
        let byte = |c: &[u8]| {
            let (a, b) = (c[0], c.get(1).copied().unwrap_or(0));
            if high_first { a << 4 | b } else { a | b << 4 }
        };
        codes.chunks(2).map(byte).collect()
    };
    let tensor =
        |bytes: &[u8], shape: &[usize], dtype| Tensor::from_bytes(bytes, shape, dtype, &cpu);
    let scales = |size: usize, dtype| {
        let bytes = w.scale_bytes().expect("the format has byte scales");
        tensor(&bytes, &[n, k.div_ceil(size)], dtype)
    };
    Some(match w.format() {
        BlockFormat::MXFP8_E4M3 => {
            vec![
                ("weight", tensor(&codes, &[n, k], DType::F8E4M3FN)),
                ("weight_scale", scales(32, DType::U8)),
            ]
        }
        BlockFormat::MXFP6_E2M3 => {
            let three = |c: &[u8]| {
                let v = c
                    .iter()
                    .rev()
                    .fold(0u32, |v, &c| v << 6 | c as u32)
                    .to_le_bytes();
                [v[0], v[1], v[2]]
            };
            let bytes: Vec<u8> = codes.chunks(4).flat_map(three).collect();
            vec![
                ("weight_packed", tensor(&bytes, &[n, k / 4 * 3], DType::U8)),
                ("weight_scale", scales(32, DType::U8)),
            ]
        }
        BlockFormat::NVFP4 => vec![
            ("weight", tensor(&pairs(false), &[n, k / 2], DType::U8)),
            ("weight_scale", scales(16, DType::F8E4M3FN)),
            (
                "weight_scale_2",
                Tensor::from_vec(vec![w.global_scale()], &[], &cpu),
            ),
        ],
        format @ (BlockFormat::NF4 | BlockFormat::FP4) => {
            let bytes = pairs(true);
            let (block, absmax) = w.absmax();
            let (kind, state) = if format == BlockFormat::NF4 {
                ("nf4", "weight.quant_state.bitsandbytes__nf4")
            } else {
                ("fp4", "weight.quant_state.bitsandbytes__fp4")
            };
            let about = serde_json::json!({
                "quant_type": kind, "blocksize": block, "dtype": "float32", "shape": [n, k],
            });
            let about = about.to_string().into_bytes();
            let len = absmax.len();
            vec![
                ("weight", tensor(&bytes, &[bytes.len(), 1], DType::U8)),
                ("weight.absmax", Tensor::from_vec(absmax, &[len], &cpu)),
                (state, tensor(&about, &[about.len()], DType::U8)),
            ]
        }
        _ => return None,
    })
}

// ---- finding files ----

/// The file that `path` stands for.
fn find(path: &Path) -> Result<PathBuf> {
    if path.is_dir() {
        return find_in(path);
    }
    if !path.exists() {
        for end in KINDS {
            let mut name = path.as_os_str().to_owned();
            name.push(end);
            if Path::new(&name).is_file() {
                return Ok(name.into());
            }
        }
    }
    Ok(path.to_path_buf())
}

fn find_in(dir: &Path) -> Result<PathBuf> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        names.extend(entry?.file_name().into_string());
    }
    names.sort();
    for end in KINDS {
        let found: Vec<&String> = names.iter().filter(|n| n.ends_with(end)).collect();
        // `model.fp16.safetensors` is a variant of `model.safetensors`: the shortest name wins.
        let usual = found
            .iter()
            .filter(|n| MAIN.contains(&n.split('.').next().unwrap()));
        let chosen = match (usual.min_by_key(|n| n.len()), &found[..]) {
            (Some(n), _) => n,
            (None, []) => continue,
            (None, [first, ..]) if found.len() == split_parts(Path::new(first)).len() => first,
            _ => return Err(bad(format!("several weights, choose one: {found:?}"))),
        };
        return Ok(dir.join(chosen));
    }
    Err(bad(format!(
        "no weights in the directory: looked for {KINDS:?}"
    )))
}

/// The files of an index of Hugging Face, and the one that has each tensor.
fn read_index(path: &Path, map_files: bool) -> Result<(Vec<File>, BTreeMap<String, usize>)> {
    let index: Json = serde_json::from_slice(&std::fs::read(path)?).map_err(format_err)?;
    let map = index["weight_map"]
        .as_object()
        .ok_or_else(|| bad("no weight_map in the index".into()))?;
    let dir = path.parent().unwrap_or(Path::new(""));
    let mut files: BTreeMap<&str, usize> = BTreeMap::new();
    let mut place = BTreeMap::new();
    let mut opened = Vec::new();
    for (tensor, file) in map {
        let file = file
            .as_str()
            .ok_or_else(|| bad(format!("{tensor}: bad file name in the index")))?;
        let at = match files.get(file) {
            Some(&at) => at,
            None => {
                // Only files beside the index: it may come from anywhere.
                if file.contains(['/', '\\', ':']) || file.starts_with("..") {
                    return Err(bad(format!("{file:?}: the index names a file elsewhere")));
                }
                let open = File::open(&dir.join(file), map_files);
                opened.push(open.map_err(|e| bad(format!("{file}: {e}")))?);
                files.insert(file, opened.len() - 1);
                opened.len() - 1
            }
        };
        place.insert(tensor.clone(), at);
    }
    Ok((opened, place))
}

/// All the parts of a file named `NAME-00001-of-00003.EXT`, or the file alone.
fn split_parts(path: &Path) -> Vec<PathBuf> {
    let alone = || vec![path.to_path_buf()];
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return alone();
    };
    let Some((start, rest)) = name.rfind("-of-").and_then(|at| {
        let (head, tail) = (&name[..at], &name[at + 4..]);
        let digits = head.len() - head.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        (digits == 5 && head[..head.len() - 5].ends_with('-'))
            .then(|| (&head[..head.len() - 5], tail))
    }) else {
        return alone();
    };
    let count = rest.split('.').next().and_then(|n| n.parse::<usize>().ok());
    match count {
        Some(n) if (2..=9999).contains(&n) => (1..=n)
            .map(|i| path.with_file_name(format!("{start}{i:05}-of-{rest}")))
            .collect(),
        _ => alone(),
    }
}
