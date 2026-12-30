//! GGUF files, the format of llama.cpp: metadata plus tensors, read one at a time.
//!
//! The axes of a GGUF tensor are listed innermost first; here they are reversed, so a weight
//! stored as `[input, output]` in GGUF is a `[output, input]` tensor, the layout of
//! [`Tensor::matmul_t`] and [`crate::nn::Linear`].

use super::pytorch::{position, stream};
use super::Later;
use super::source::Source;
use crate::{DType, Device, Error, Result, Tensor};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"GGUF";
const ALIGNMENT: u64 = 32;

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// An unsigned byte.
    U8(u8),
    /// A signed byte.
    I8(i8),
    /// An unsigned 16-bit integer.
    U16(u16),
    /// A signed 16-bit integer.
    I16(i16),
    /// An unsigned 32-bit integer.
    U32(u32),
    /// A signed 32-bit integer.
    I32(i32),
    /// An unsigned 64-bit integer.
    U64(u64),
    /// A signed 64-bit integer.
    I64(i64),
    /// A 32-bit float.
    F32(f32),
    /// A 64-bit float.
    F64(f64),
    /// A boolean.
    Bool(bool),
    /// A text.
    String(String),
    /// The values of an array all have the same type.
    Array(Vec<Value>),
}

impl Value {
    /// Any integer that is not negative, or a boolean.
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) => u64::try_from(v).ok()?,
            Value::I16(v) => u64::try_from(v).ok()?,
            Value::I32(v) => u64::try_from(v).ok()?,
            Value::I64(v) => u64::try_from(v).ok()?,
            Value::Bool(v) => v as u64,
            _ => return None,
        })
    }
    /// The number, if it is an integer that fits.
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::I8(v) => v as i64,
            Value::I16(v) => v as i64,
            Value::I32(v) => v as i64,
            Value::I64(v) => v,
            _ => i64::try_from(self.as_u64()?).ok()?,
        })
    }
    /// Any number.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    /// The boolean, if it is one.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
            _ => None,
        }
    }
    /// The text, if it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    /// The elements, if it is an array.
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    fn type_id(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::String(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }
}

/// Where a tensor is in the file and how it is stored.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    /// Outermost axis first.
    pub shape: Vec<usize>,
    /// The `ggml_type` number in the file.
    pub ggml_type: u32,
    /// Offset from the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    /// The type the tensor loads as, if forja can hold it.
    pub fn dtype(&self) -> Option<DType> {
        load_type(self.ggml_type)
    }
}

/// ggml type numbers and the forja types with the same bytes.
const SAME: [(u32, DType); 30] = [
    (0, DType::F32),
    (1, DType::F16),
    (2, DType::Q4_0),
    (3, DType::Q4_1),
    (6, DType::Q5_0),
    (7, DType::Q5_1),
    (8, DType::Q8_0),
    (10, DType::Q2K),
    (11, DType::Q3K),
    (12, DType::Q4K),
    (13, DType::Q5K),
    (14, DType::Q6K),
    (16, DType::IQ2_XXS),
    (17, DType::IQ2_XS),
    (18, DType::IQ3_XXS),
    (19, DType::IQ1_S),
    (20, DType::IQ4_NL),
    (21, DType::IQ3_S),
    (22, DType::IQ2_S),
    (23, DType::IQ4_XS),
    (24, DType::I8),
    (25, DType::I16),
    (26, DType::I32),
    (27, DType::I64),
    (28, DType::F64),
    (29, DType::IQ1_M),
    (30, DType::BF16),
    (34, DType::TQ1_0),
    (35, DType::TQ2_0),
    (39, DType::MXFP4),
];

fn load_type(ggml_type: u32) -> Option<DType> {
    SAME.iter().find(|(t, _)| *t == ggml_type).map(|&(_, d)| d)
}

/// The ggml type number of a forja type, for writing.
fn ggml_type(dtype: DType) -> Option<u32> {
    SAME.iter().find(|(_, d)| *d == dtype).map(|&(t, _)| t)
}

/// The name llama.cpp gives a ggml type, for error messages.
fn type_name(t: u32) -> String {
    const NAMES: [&str; 42] = [
        "F32",
        "F16",
        "Q4_0",
        "Q4_1",
        "Q4_2",
        "Q4_3",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "Q8_1",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "Q8_K",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ3_XXS",
        "IQ1_S",
        "IQ4_NL",
        "IQ3_S",
        "IQ2_S",
        "IQ4_XS",
        "I8",
        "I16",
        "I32",
        "I64",
        "F64",
        "IQ1_M",
        "BF16",
        "Q4_0_4_4",
        "Q4_0_4_8",
        "Q4_0_8_8",
        "TQ1_0",
        "TQ2_0",
        "IQ4_NL_4_4",
        "IQ4_NL_4_8",
        "IQ4_NL_8_8",
        "MXFP4",
        "NVFP4",
        "Q1_0",
    ];
    NAMES
        .get(t as usize)
        .map_or_else(|| format!("type {t}"), |n| n.to_string())
}

fn bad(m: impl std::fmt::Display) -> Error {
    Error::Format(format!("gguf: {m}"))
}

/// An open GGUF file. Tensors are read when asked for, so a large model costs only the
/// metadata until then.
pub struct Gguf {
    /// The version of the format.
    pub version: u32,
    /// The settings of the model by their keys, such as `general.architecture`.
    pub metadata: BTreeMap<String, Value>,
    /// What each tensor is, by name, without its contents.
    pub tensors: BTreeMap<String, TensorInfo>,
    source: Source,
    data_start: u64,
}

impl std::fmt::Debug for Gguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Gguf({} keys, {} tensors)",
            self.metadata.len(),
            self.tensors.len()
        )
    }
}

struct Reader<R> {
    r: R,
}

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn len(&mut self) -> Result<usize> {
        let n = self.u64()?;
        // Guards against a corrupt length asking for terabytes.
        if n > 1 << 40 {
            return Err(bad(format!("length {n} is too large")));
        }
        Ok(n as usize)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.len()?;
        let mut b = vec![0; n];
        self.r.read_exact(&mut b)?;
        String::from_utf8(b).map_err(bad)
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(u8::from_le_bytes(self.bytes()?)),
            1 => Value::I8(i8::from_le_bytes(self.bytes()?)),
            2 => Value::U16(u16::from_le_bytes(self.bytes()?)),
            3 => Value::I16(i16::from_le_bytes(self.bytes()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.bytes()?)),
            6 => Value::F32(f32::from_le_bytes(self.bytes()?)),
            7 => Value::Bool(u8::from_le_bytes(self.bytes()?) != 0),
            8 => Value::String(self.string()?),
            9 => {
                let inner = self.u32()?;
                let n = self.len()?;
                let mut a = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    a.push(self.value(inner)?);
                }
                Value::Array(a)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.bytes()?)),
            12 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            t => return Err(bad(format!("unknown value type {t}"))),
        })
    }
}

impl Gguf {
    /// Reads the metadata and the list of tensors. Versions 2 and 3 are supported.
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf> {
        let path = path.as_ref();
        Gguf::new(Source::open(path)?).map_err(|e| match e {
            Error::Format(why) => Error::Format(format!("{why} ({})", path.display())),
            other => other,
        })
    }

    pub(super) fn from_source(source: Source) -> Result<Gguf> {
        Gguf::new(source)
    }

    /// Whether the underlying file is memory-mapped.
    pub fn is_mapped(&self) -> bool {
        self.source.is_mapped()
    }

    /// [`Gguf::open`] from the contents of a file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Gguf> {
        Gguf::new(Source::Bytes(bytes.into()))
    }

    fn new(source: Source) -> Result<Gguf> {
        let mut r = Reader {
            r: stream(&source, 0, source.len()),
        };
        if &r.bytes::<4>()? != MAGIC {
            return Err(bad("not a GGUF file"));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(bad(format!("version {version} is not supported")));
        }
        let (n_tensors, n_kv) = (r.len()?, r.len()?);
        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            metadata.insert(key, r.value(ty)?);
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let rank = r.u32()? as usize;
            if rank > 8 {
                return Err(bad(format!("{name}: {rank} axes")));
            }
            let mut shape = (0..rank).map(|_| r.len()).collect::<Result<Vec<_>>>()?;
            shape.reverse();
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            tensors.insert(
                name,
                TensorInfo {
                    shape,
                    ggml_type,
                    offset,
                },
            );
        }
        // Recent versions of llama.cpp write four axes for every tensor, those left over with size 1.
        // A vector written like that tells such a file from one with images or kernels only.
        let padded = |t: &TensorInfo| t.shape.len() == 4 && t.shape[..3] == [1; 3];
        if tensors.values().all(|t| t.shape.len() == 4) && tensors.values().any(padded) {
            for t in tensors.values_mut() {
                let extra = t.shape[..3].iter().take_while(|&&d| d == 1).count();
                t.shape.drain(..extra);
            }
        }
        let align = metadata
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(ALIGNMENT);
        if align == 0 {
            return Err(bad("alignment 0"));
        }
        let header = position(&r.r);
        Ok(Gguf {
            version,
            metadata,
            tensors,
            source,
            data_start: header.div_ceil(align) * align,
        })
    }

    /// The metadata under `key`, if there is any.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    /// Reads one tensor in the type it is stored in. Types forja does not have, such as `Q8_K`,
    /// are an error.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("no tensor {name}")))?;
        let Some(dtype) = load_type(info.ggml_type) else {
            return Err(bad(format!(
                "{name}: {} is not supported",
                type_name(info.ggml_type)
            )));
        };
        if dtype.is_quantized() && info.shape.last().is_some_and(|w| w % dtype.block().0 != 0) {
            return Err(bad(format!(
                "{name}: rows of {:?} are not whole blocks",
                info.shape
            )));
        }
        let len = info.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        let len = len.filter(|n| n.checked_mul(8).is_some());
        let start = self.data_start.checked_add(info.offset);
        let (Some(len), Some(start)) = (len, start) else {
            return Err(bad(format!("{name}: bad shape or offset")));
        };
        // Before there is memory for it.
        let bytes = dtype.bytes(len) as u64;
        self.source.tensor(start, bytes, &info.shape, dtype, device)
    }

    /// Reads every tensor.
    pub fn load(&self, device: &Device) -> Result<BTreeMap<String, Tensor>> {
        self.tensors
            .keys()
            .map(|name| Ok((name.clone(), self.tensor(name, device)?)))
            .collect()
    }
}

/// Writes a version 3 file with the tensors in their types. Types GGUF does not have, such as
/// `U8`, `Bool` or the 8-bit floats, are an error.
pub fn save(
    path: impl AsRef<Path>,
    metadata: &BTreeMap<String, Value>,
    tensors: &BTreeMap<String, Tensor>,
) -> Result<()> {
    save_later(path.as_ref(), metadata, &Later::all(tensors))
}

/// [`save`] with one tensor in memory at a time.
pub(crate) fn save_later(
    path: &Path,
    metadata: &BTreeMap<String, Value>,
    tensors: &BTreeMap<&str, Later>,
) -> Result<()> {
    super::replace(path, |w| write(w, metadata, tensors))
}

fn write(
    mut w: &mut BufWriter<File>,
    metadata: &BTreeMap<String, Value>,
    tensors: &BTreeMap<&str, Later>,
) -> Result<()> {
    let align = metadata
        .get("general.alignment")
        .and_then(Value::as_u64)
        .unwrap_or(ALIGNMENT);
    fn string(w: &mut impl Write, s: &str) -> Result<()> {
        w.write_all(&(s.len() as u64).to_le_bytes())?;
        Ok(w.write_all(s.as_bytes())?)
    }
    fn value(w: &mut impl Write, v: &Value) -> Result<()> {
        match v {
            Value::U8(x) => w.write_all(&x.to_le_bytes())?,
            Value::I8(x) => w.write_all(&x.to_le_bytes())?,
            Value::U16(x) => w.write_all(&x.to_le_bytes())?,
            Value::I16(x) => w.write_all(&x.to_le_bytes())?,
            Value::U32(x) => w.write_all(&x.to_le_bytes())?,
            Value::I32(x) => w.write_all(&x.to_le_bytes())?,
            Value::U64(x) => w.write_all(&x.to_le_bytes())?,
            Value::I64(x) => w.write_all(&x.to_le_bytes())?,
            Value::F32(x) => w.write_all(&x.to_le_bytes())?,
            Value::F64(x) => w.write_all(&x.to_le_bytes())?,
            Value::Bool(x) => w.write_all(&[*x as u8])?,
            Value::String(s) => string(w, s)?,
            Value::Array(a) => {
                let inner = a.first().map_or(0, Value::type_id);
                if a.iter().any(|x| x.type_id() != inner) {
                    return Err(bad("array with values of different types"));
                }
                w.write_all(&inner.to_le_bytes())?;
                w.write_all(&(a.len() as u64).to_le_bytes())?;
                a.iter().try_for_each(|x| value(w, x))?;
            }
        }
        Ok(())
    }
    w.write_all(MAGIC)?;
    w.write_all(&3u32.to_le_bytes())?;
    w.write_all(&(tensors.len() as u64).to_le_bytes())?;
    w.write_all(&(metadata.len() as u64).to_le_bytes())?;
    for (k, v) in metadata {
        string(&mut w, k)?;
        w.write_all(&v.type_id().to_le_bytes())?;
        value(&mut w, v)?;
    }
    let mut offset = 0u64;
    for (name, t) in tensors {
        let ty = ggml_type(t.dtype)
            .ok_or_else(|| bad(format!("{name}: GGUF has no type for {:?}", t.dtype)))?;
        string(&mut w, name)?;
        w.write_all(&(t.shape.len() as u32).to_le_bytes())?;
        for &d in t.shape.iter().rev() {
            w.write_all(&(d as u64).to_le_bytes())?;
        }
        w.write_all(&ty.to_le_bytes())?;
        w.write_all(&offset.to_le_bytes())?;
        offset = (offset + t.len() as u64).div_ceil(align) * align;
    }
    let mut pos = w.stream_position()?;
    for t in tensors.values() {
        let bytes = t.bytes()?;
        let pad = pos.div_ceil(align) * align - pos;
        w.write_all(&vec![0; pad as usize])?;
        w.write_all(&bytes)?;
        pos += pad + bytes.len() as u64;
    }
    Ok(())
}
