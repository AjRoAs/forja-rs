//! Importance matrices, in the files of llama.cpp: [`Imatrix`].

use super::gguf::{self, Gguf, Value};
use crate::{DType, Device, Error, Result, Tensor};
use std::collections::BTreeMap;
use std::path::Path;

fn bad(why: impl std::fmt::Display) -> Error {
    Error::Format(format!("imatrix: {why}"))
}

/// What the inputs of a linear layer were over some data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Activations {
    /// Sum of the squares of each input. With several matrices (the experts of a mixture), those of
    /// the first one, then those of the second...
    pub squares: Vec<f32>,
    /// Sum of each input. Empty if the file lacks it: only the newer ones have it.
    pub sums: Vec<f32>,
    /// Rows added to each matrix.
    pub counts: Vec<f32>,
}

/// How much each input of the linear layers of a model matters, measured by running it on typical
/// text: what [`Tensor::quantize`] needs to lose less. Reads and writes the files of
/// `llama-imatrix`, in GGUF and in the older `.dat`.
///
/// ```
/// use forja::{Device, DType, Rng, Tensor, io::Imatrix};
/// let (mut rng, cpu) = (Rng::new(1), Device::cpu());
/// let weight = Tensor::randn(&[8, 256], &mut rng, &cpu);
/// // Tokens per text: it only counts texts, for llama.cpp to show.
/// let mut matrix = Imatrix::new(512);
/// for _ in 0..4 {
///     matrix.add("proj.weight", &Tensor::randn(&[512, 256], &mut rng, &cpu))?;
/// }
/// let small = matrix.quantize("proj.weight", &weight, DType::Q4K)?;
/// # assert_eq!(small.dtype(), DType::Q4K);
/// # Ok::<(), forja::Error>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Imatrix {
    /// By the name of the weight.
    pub entries: BTreeMap<String, Activations>,
    /// Names of the files of text.
    pub datasets: Vec<String>,
    /// Rows per text. 0 in a `.dat`, whose counts are texts instead of rows.
    pub chunk_size: usize,
}

const SQUARES: &str = ".in_sum2";
const SUMS: &str = ".in_sum";
const COUNTS: &str = ".counts";

impl Imatrix {
    pub fn new(chunk_size: usize) -> Imatrix {
        Imatrix {
            chunk_size,
            ..Imatrix::default()
        }
    }

    /// Adds the inputs `[.., inputs]` of the layer whose weight is `name`. An error if there is a
    /// NaN or an infinity among them, or if earlier ones had another size.
    pub fn add(&mut self, name: &str, x: &Tensor) -> Result<()> {
        let width = *x.shape().last().ok_or_else(|| bad("a scalar as input"))?;
        if x.is_empty() {
            return Ok(());
        }
        let rows = x.len() / width;
        let x = x.detach().reshape(&[rows, width]).to_dtype(DType::F32);
        let (squares, sums) = (x.square().sum_axis(0).to_vec(), x.sum_axis(0).to_vec());
        if squares.iter().any(|v| !v.is_finite()) {
            return Err(bad(format!("{name}: NaN or infinity in the inputs")));
        }
        let add = Activations {
            squares,
            sums,
            counts: vec![rows as f32],
        };
        self.join(name, &add)
    }

    fn join(&mut self, name: &str, add: &Activations) -> Result<()> {
        let Some(old) = self.entries.get_mut(name) else {
            self.entries.insert(name.to_string(), add.clone());
            return Ok(());
        };
        if old.squares.len() != add.squares.len() || old.counts.len() != add.counts.len() {
            return Err(bad(format!(
                "{name}: {} inputs of {} matrices after {} of {}",
                add.squares.len(),
                add.counts.len(),
                old.squares.len(),
                old.counts.len(),
            )));
        }
        let sum = |a: &mut [f32], b: &[f32]| a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        sum(&mut old.squares, &add.squares);
        sum(&mut old.counts, &add.counts);
        if old.sums.len() == add.sums.len() {
            sum(&mut old.sums, &add.sums);
        } else {
            old.sums.clear();
        }
        Ok(())
    }

    /// Adds what `other` measured, as if one run had seen the texts of both.
    pub fn merge(&mut self, other: &Imatrix) -> Result<()> {
        // A `.dat` counts texts: one of them weighs as many rows as those of the other file.
        let size = self.chunk_size.max(other.chunk_size);
        let scale = |m: &Imatrix| if m.chunk_size == 0 { size.max(1) } else { 1 } as f32;
        let (ours, theirs) = (scale(self), scale(other));
        let times = |a: &Activations, by: f32| {
            let times = |v: &[f32]| v.iter().map(|v| v * by).collect::<Vec<f32>>();
            Activations {
                squares: times(&a.squares),
                sums: times(&a.sums),
                counts: times(&a.counts),
            }
        };
        let mut joined = Imatrix::new(size);
        for (name, a) in &self.entries {
            joined.entries.insert(name.clone(), times(a, ours));
        }
        for (name, a) in &other.entries {
            joined.join(name, &times(a, theirs))?;
        }
        joined.datasets = [&self.datasets[..], &other.datasets].concat();
        *self = joined;
        Ok(())
    }

    /// The mean of the squares of each input of a layer, for [`Tensor::quantize`]. Those of a matrix
    /// that saw no rows are 1. `None` if the layer was not measured.
    pub fn importance(&self, name: &str) -> Option<Vec<f32>> {
        let a = self.entries.get(name)?;
        let width = a.squares.len() / a.counts.len();
        let mean = |(i, v): (usize, &f32)| match a.counts[i / width] {
            n if n > 0.0 => v / n,
            _ => 1.0,
        };
        Some(a.squares.iter().enumerate().map(mean).collect())
    }

    /// Quantizes the weight `name`, with its importances if it was measured. The weights of a
    /// mixture of experts are `[experts, outputs, inputs]`, each expert with its own.
    pub fn quantize(&self, name: &str, w: &Tensor, dtype: DType) -> Result<Tensor> {
        let Some(q) = self.importance(name) else {
            return missing(dtype).map(|()| w.quantize(dtype, None));
        };
        let width = w.shape().last().copied().unwrap_or(1);
        if q.len() == width {
            return Ok(w.quantize(dtype, Some(&q)));
        }
        let experts = w.shape()[0];
        if w.rank() != 3 || q.len() != experts * width {
            return Err(bad(format!(
                "{name}: {} importances for a weight {:?}",
                q.len(),
                w.shape()
            )));
        }
        let mut bytes = Vec::new();
        for (e, q) in q.chunks_exact(width).enumerate() {
            bytes.extend(w.narrow(0, e, 1).quantize(dtype, Some(q)).to_bytes());
        }
        Ok(Tensor::from_bytes(&bytes, w.shape(), dtype, w.device()))
    }

    /// Texts that the matrix was made with.
    pub fn chunks(&self) -> usize {
        let counts = self.entries.values().flat_map(|a| &a.counts);
        let rows = counts.fold(0.0f32, |m, &v| m.max(v));
        (rows / self.chunk_size.max(1) as f32).round() as usize
    }

    /// Reads a file of `llama-imatrix`, of either format.
    pub fn open(path: impl AsRef<Path>) -> Result<Imatrix> {
        let path = path.as_ref();
        Imatrix::from_bytes(std::fs::read(path)?).map_err(|e| match e {
            Error::Format(why) => Error::Format(format!("{why} ({})", path.display())),
            other => other,
        })
    }

    /// [`Imatrix::open`] from the contents of a file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Imatrix> {
        let m = if bytes.starts_with(b"GGUF") {
            from_gguf(&Gguf::from_bytes(bytes)?)?
        } else {
            from_dat(&bytes)?
        };
        for (name, a) in &m.entries {
            let whole = !a.counts.is_empty()
                && !a.squares.is_empty()
                && a.squares.len().is_multiple_of(a.counts.len())
                && (a.sums.is_empty() || a.sums.len() == a.squares.len());
            if !whole {
                return Err(bad(format!("{name}: sums and counts do not match")));
            }
            let good = |v: &f32| v.is_finite() && *v >= 0.0;
            if !a.squares.iter().all(good) || !a.counts.iter().all(good) {
                return Err(bad(format!("{name}: a sum is negative, infinite or NaN")));
            }
        }
        Ok(m)
    }

    /// Writes the file: `.dat` in the older format and anything else in GGUF.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if self.entries.is_empty() {
            return Err(bad("nothing was measured"));
        }
        if path.extension().is_some_and(|e| e == "dat") {
            return Ok(std::fs::write(path, self.dat())?);
        }
        let mut metadata = BTreeMap::new();
        let mut put = |key: &str, v: Value| metadata.insert(key.to_string(), v);
        let names = self.datasets.iter().cloned().map(Value::String);
        put("general.type", Value::String("imatrix".into()));
        put("imatrix.datasets", Value::Array(names.collect()));
        put("imatrix.chunk_count", Value::U32(self.chunks() as u32));
        // Never 0, which makes no sense in this format: counts of texts are rows of texts of 1.
        let size = self.chunk_size.max(1) as u32;
        put("imatrix.chunk_size", Value::U32(size));
        let mut tensors = BTreeMap::new();
        for (name, a) in &self.entries {
            let matrices = a.counts.len();
            let mut put = |end: &str, v: &[f32]| {
                let shape = [matrices, v.len() / matrices];
                let t = Tensor::from_vec(v.to_vec(), &shape, &Device::cpu());
                tensors.insert(format!("{name}{end}"), t);
            };
            put(SQUARES, &a.squares);
            put(COUNTS, &a.counts);
            if !a.sums.is_empty() {
                put(SUMS, &a.sums);
            }
        }
        gguf::save(path, &metadata, &tensors)
    }

    fn dat(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let int = |out: &mut Vec<u8>, v: usize| out.extend((v as i32).to_le_bytes());
        let text = |out: &mut Vec<u8>, s: &str| {
            int(out, s.len());
            out.extend(s.as_bytes());
        };
        int(&mut out, self.entries.len());
        for (name, a) in &self.entries {
            text(&mut out, name);
            let rows = a.counts.iter().fold(0.0f32, |m, &v| m.max(v));
            let calls = (rows as usize).div_ceil(self.chunk_size.max(1)).max(1);
            int(&mut out, calls);
            int(&mut out, a.squares.len());
            // The format has a single count, so what goes in is the mean of each matrix.
            for v in self.importance(name).unwrap_or_default() {
                out.extend((v * calls as f32).to_le_bytes());
            }
        }
        int(&mut out, self.chunks());
        text(&mut out, self.datasets.last().map_or("", String::as_str));
        out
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

fn from_gguf(g: &Gguf) -> Result<Imatrix> {
    let number = |key: &str| g.get(key).and_then(Value::as_u64);
    let names = g.get("imatrix.datasets").and_then(Value::as_array);
    let names = names.unwrap_or_default().iter();
    let size = number("imatrix.chunk_size").ok_or_else(|| bad("a GGUF file without one"))?;
    let mut m = Imatrix {
        datasets: names.filter_map(Value::as_str).map(String::from).collect(),
        chunk_size: size as usize,
        ..Imatrix::default()
    };
    let read = |name: &str| -> Result<Vec<f32>> { Ok(g.tensor(name, &Device::cpu())?.to_vec()) };
    for name in g.tensors.keys() {
        // `.stats` are figures worked out from the others.
        let Some(layer) = name.strip_suffix(SQUARES) else {
            continue;
        };
        let sums = format!("{layer}{SUMS}");
        let a = Activations {
            squares: read(name)?,
            sums: match g.tensors.contains_key(&sums) {
                true => read(&sums)?,
                false => Vec::new(),
            },
            counts: read(&format!("{layer}{COUNTS}"))?,
        };
        m.entries.insert(layer.to_string(), a);
    }
    if m.entries.is_empty() {
        return Err(bad("no sums in the file"));
    }
    Ok(m)
}

fn from_dat(bytes: &[u8]) -> Result<Imatrix> {
    let mut rest = bytes;
    fn take<'a>(rest: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
        let (head, tail) = rest
            .split_at_checked(n)
            .ok_or_else(|| bad("neither GGUF nor a whole .dat file"))?;
        *rest = tail;
        Ok(head)
    }
    fn int(rest: &mut &[u8]) -> Result<usize> {
        let v = i32::from_le_bytes(take(rest, 4)?.try_into().unwrap());
        usize::try_from(v).map_err(|_| bad("neither GGUF nor .dat"))
    }
    fn text(rest: &mut &[u8]) -> Result<String> {
        let n = int(rest)?;
        String::from_utf8(take(rest, n)?.to_vec()).map_err(bad)
    }
    let mut m = Imatrix::default();
    let entries = int(&mut rest)?;
    if entries == 0 {
        return Err(bad("no entries"));
    }
    for _ in 0..entries {
        let name = text(&mut rest)?;
        let calls = int(&mut rest)?;
        let values = int(&mut rest)?;
        let values = take(&mut rest, values.saturating_mul(4))?;
        let a = Activations {
            squares: values
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            sums: Vec::new(),
            // llama.cpp takes the values as they are when the count is 0.
            counts: vec![calls.max(1) as f32],
        };
        m.entries.insert(name, a);
    }
    // The rest is not in the oldest files: the number of texts, and where they came from.
    if !rest.is_empty() {
        int(&mut rest)?;
        m.datasets = vec![text(&mut rest)?];
        m.datasets.retain(|n| !n.is_empty());
    }
    Ok(m)
}
