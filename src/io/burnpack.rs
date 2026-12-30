//! Burn's `.bpk` files ([`BurnPack`], [`save`]), to move weights between forja and Burn.
//!
//! A file is `BURN`'s magic number, a version, the length of a CBOR header, that header (names,
//! types, shapes and offsets) and the data, each tensor at a multiple of 256 bytes. The layout
//! follows `burn-pack` of Burn 0.23 (MIT/Apache-2.0).
//!
//! Burn names and lays out some weights unlike PyTorch and forja: its linear weights are
//! `[input, output]`, and its normalizations have `gamma` and `beta`. [`super::Remap`] renames
//! and transposes them.

use std::prelude::v1::*;
use super::Later;
use super::source::{MAX_TENSOR_SIZE, Source};
use crate::{DType, Device, Error, Result, Tensor};
use std::borrow::Cow;
use std::collections::BTreeMap;
#[cfg(feature = "std")]
use std::path::Path;

/// `BURN` as a little-endian number.
pub(super) const MAGIC: u32 = 0x4255_524E;
const VERSION: u16 = 1;
const HEADER: u64 = 10;
const ALIGNMENT: u64 = 256;
const MAX_METADATA: u64 = 100 * 1024 * 1024;
const MAX_TENSORS: usize = 100_000;
const MAX_DEPTH: usize = 128;
const MAX_ITEMS: usize = 5_000_000;

fn bad(why: impl std::fmt::Display) -> Error {
    Error::Format(format!("burnpack: {why}"))
}

/// A number stored beside the tensors, such as a step count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    /// A signed integer.
    Int(i64),
    /// An unsigned integer.
    UInt(u64),
    /// A float.
    Float(f64),
    /// A boolean.
    Bool(bool),
}

/// The names Burn gives to the types that forja also has.
const DTYPES: [(&str, DType); 12] = [
    ("F64", DType::F64),
    ("F32", DType::F32),
    ("F16", DType::F16),
    ("BF16", DType::BF16),
    ("I64", DType::I64),
    ("I32", DType::I32),
    ("I16", DType::I16),
    ("I8", DType::I8),
    ("U64", DType::U64),
    ("U32", DType::U32),
    ("U16", DType::U16),
    ("U8", DType::U8),
];

// ---- CBOR, the part that the header needs ----

#[derive(Debug)]
enum Cbor {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Array(Vec<Cbor>),
    Map(Vec<(Cbor, Cbor)>),
    Null,
}

struct Decoder<'a> {
    bytes: &'a [u8],
    items: usize,
}

impl Decoder<'_> {
    fn take(&mut self, len: u64) -> Result<&[u8]> {
        let len = usize::try_from(len).map_err(|_| bad("truncated header"))?;
        let (head, rest) = self
            .bytes
            .split_at_checked(len)
            .ok_or_else(|| bad("truncated header"))?;
        self.bytes = rest;
        Ok(head)
    }

    /// The argument of an item head, `None` for an indefinite length.
    fn argument(&mut self, info: u8) -> Result<Option<u64>> {
        let len = match info {
            0..24 => return Ok(Some(info as u64)),
            24..28 => 1 << (info - 24),
            31 => return Ok(None),
            _ => return Err(bad("bad header")),
        };
        Ok(Some(
            self.take(len)?.iter().fold(0, |n, &b| n << 8 | b as u64),
        ))
    }

    fn end(&mut self) -> bool {
        let end = self.bytes.first() == Some(&0xff);
        if end {
            self.bytes = &self.bytes[1..];
        }
        end
    }

    fn item(&mut self, depth: usize) -> Result<Cbor> {
        self.items += 1;
        if depth > MAX_DEPTH || self.items > MAX_ITEMS {
            return Err(bad("header too deep or too large"));
        }
        let head = self.take(1)?[0];
        let (major, info) = (head >> 5, head & 31);
        if major == 7 {
            return Ok(match info {
                20 => Cbor::Bool(false),
                21 => Cbor::Bool(true),
                22 | 23 => Cbor::Null,
                25 => {
                    let b = self.take(2)?;
                    Cbor::Float(half::f16::from_be_bytes([b[0], b[1]]).to_f64())
                }
                26 => Cbor::Float(f32::from_be_bytes(self.take(4)?.try_into().unwrap()) as f64),
                27 => Cbor::Float(f64::from_be_bytes(self.take(8)?.try_into().unwrap())),
                _ => return Err(bad("bad header")),
            });
        }
        let arg = self.argument(info)?;
        let definite = |a: Option<u64>| a.ok_or_else(|| bad("bad header"));
        Ok(match major {
            0 => Cbor::UInt(definite(arg)?),
            1 => {
                Cbor::Int(-1 - i64::try_from(definite(arg)?).map_err(|_| bad("integer too small"))?)
            }
            3 => {
                let text = self.take(definite(arg)?)?.to_vec();
                Cbor::Text(String::from_utf8(text).map_err(|_| bad("text is not UTF-8"))?)
            }
            4 => {
                let mut items = Vec::new();
                match arg {
                    Some(n) => {
                        for _ in 0..n {
                            items.push(self.item(depth + 1)?);
                        }
                    }
                    None => {
                        while !self.end() {
                            items.push(self.item(depth + 1)?);
                        }
                    }
                }
                Cbor::Array(items)
            }
            5 => {
                let mut items = Vec::new();
                let mut n = 0;
                while match arg {
                    Some(len) => n < len,
                    None => !self.end(),
                } {
                    items.push((self.item(depth + 1)?, self.item(depth + 1)?));
                    n += 1;
                }
                Cbor::Map(items)
            }
            _ => return Err(bad("unexpected item in the header")),
        })
    }
}

fn head(out: &mut Vec<u8>, major: u8, arg: u64) {
    let m = major << 5;
    match arg {
        0..24 => out.push(m | arg as u8),
        24..0x100 => out.extend([m | 24, arg as u8]),
        0x100..0x1_0000 => {
            out.push(m | 25);
            out.extend((arg as u16).to_be_bytes());
        }
        0x1_0000..0x1_0000_0000 => {
            out.push(m | 26);
            out.extend((arg as u32).to_be_bytes());
        }
        _ => {
            out.push(m | 27);
            out.extend(arg.to_be_bytes());
        }
    }
}

fn text(out: &mut Vec<u8>, s: &str) {
    head(out, 3, s.len() as u64);
    out.extend(s.as_bytes());
}

fn map(v: &Cbor) -> Result<impl Iterator<Item = (&str, &Cbor)>> {
    let Cbor::Map(items) = v else {
        return Err(bad("expected a map"));
    };
    if !items.iter().all(|(k, _)| matches!(k, Cbor::Text(_))) {
        return Err(bad("expected text keys"));
    }
    Ok(items.iter().map(|(k, v)| match k {
        Cbor::Text(k) => (k.as_str(), v),
        _ => unreachable!(),
    }))
}

fn uint(v: &Cbor) -> Result<u64> {
    match v {
        Cbor::UInt(n) => Ok(*n),
        _ => Err(bad("expected an unsigned integer")),
    }
}

// ---- reading ----

struct Entry {
    dtype: DType,
    /// 4 for Burn's `Bool(U32)`, which becomes a byte.
    bool_bytes: u64,
    shape: Vec<usize>,
    offset: u64,
    len: u64,
}

/// An open `.bpk` file. Each tensor's data is read when it is asked for.
pub struct BurnPack {
    source: Source,
    tensors: BTreeMap<String, Entry>,
    metadata: BTreeMap<String, String>,
    scalars: BTreeMap<String, Scalar>,
}

impl BurnPack {
    /// Reads the header of a file. Tensors are read when they are asked for.
    #[cfg(feature = "std")]
    pub fn open(path: impl AsRef<Path>) -> Result<BurnPack> {
        BurnPack::new(Source::open(path.as_ref())?)
    }

    #[cfg(feature = "std")]
    pub(super) fn from_source(source: Source) -> Result<BurnPack> {
        BurnPack::new(source)
    }

    /// Whether the underlying file is memory-mapped.
    #[cfg(feature = "std")]
    pub fn is_mapped(&self) -> bool {
        self.source.is_mapped()
    }

    /// The same for the contents of a file.
    pub fn from_bytes(bytes: impl Into<Cow<'static, [u8]>>) -> Result<BurnPack> {
        BurnPack::new(Source::Bytes(bytes.into()))
    }

    fn new(source: Source) -> Result<BurnPack> {
        let h = source.read(0, HEADER).map_err(|_| bad("no header"))?;
        if h[..4] != MAGIC.to_le_bytes() {
            return Err(bad("not a burnpack file"));
        }
        if u16::from_le_bytes([h[4], h[5]]) > VERSION {
            return Err(bad("newer version of the format"));
        }
        let size = u32::from_le_bytes(h[6..10].try_into().unwrap()) as u64;
        if size > MAX_METADATA {
            return Err(bad("header too large"));
        }
        let header = source.read(HEADER, size)?;
        let header = Decoder {
            bytes: &header,
            items: 0,
        }
        .item(0)?;
        let start = (HEADER + size).next_multiple_of(ALIGNMENT);
        let mut file = BurnPack {
            source,
            tensors: BTreeMap::new(),
            metadata: BTreeMap::new(),
            scalars: BTreeMap::new(),
        };
        for (section, value) in map(&header)? {
            match section {
                "tensors" => {
                    for (name, d) in map(value)? {
                        if file.tensors.len() == MAX_TENSORS {
                            return Err(bad("too many tensors"));
                        }
                        let entry = file
                            .entry(d, start)
                            .map_err(|e| bad(format!("{name}: {e}")))?;
                        file.tensors.insert(name.to_string(), entry);
                    }
                }
                "metadata" => {
                    for (k, v) in map(value)? {
                        let Cbor::Text(v) = v else {
                            return Err(bad("metadata that is not text"));
                        };
                        file.metadata.insert(k.to_string(), v.clone());
                    }
                }
                "scalars" => {
                    for (k, v) in map(value)? {
                        let (kind, v) = map(v)?.next().ok_or_else(|| bad("empty scalar"))?;
                        let scalar = match (kind, v) {
                            ("Int", Cbor::Int(v)) => Scalar::Int(*v),
                            ("Int", Cbor::UInt(v)) => {
                                Scalar::Int(i64::try_from(*v).map_err(|_| bad("scalar too big"))?)
                            }
                            ("UInt", Cbor::UInt(v)) => Scalar::UInt(*v),
                            ("Float", Cbor::Float(v)) => Scalar::Float(*v),
                            ("Bool", Cbor::Bool(v)) => Scalar::Bool(*v),
                            _ => return Err(bad("unknown scalar")),
                        };
                        file.scalars.insert(k.to_string(), scalar);
                    }
                }
                _ => {}
            }
        }
        Ok(file)
    }

    fn entry(&self, descriptor: &Cbor, start: u64) -> Result<Entry> {
        let (mut dtype, mut shape, mut offsets) = (None, None, None);
        for (key, v) in map(descriptor)? {
            match (key, v) {
                ("dtype", Cbor::Text(name)) => {
                    let found = DTYPES.iter().find(|(n, _)| n == name).map(|&(_, d)| d);
                    // `Flex32` is stored as `F32`.
                    let found = found.or((name == "Flex32").then_some(DType::F32));
                    dtype = Some((
                        found.ok_or_else(|| bad(format!("unsupported type {name}")))?,
                        1,
                    ));
                }
                ("dtype", v) => {
                    let (kind, store) = map(v)?.next().ok_or_else(|| bad("bad type"))?;
                    let bytes = match (kind, store) {
                        ("Bool", Cbor::Text(s)) if s == "Native" || s == "U8" => 1,
                        ("Bool", Cbor::Text(s)) if s == "U32" => 4,
                        _ => return Err(bad(format!("unsupported type {kind}"))),
                    };
                    dtype = Some((DType::Bool, bytes));
                }
                ("shape", Cbor::Array(dims)) => {
                    if dims.len() > 64 {
                        return Err(bad("more than 64 dimensions"));
                    }
                    let dims = dims
                        .iter()
                        .map(|d| usize::try_from(uint(d)?).map_err(|_| bad("size too large")))
                        .collect::<Result<Vec<_>>>()?;
                    shape = Some(dims);
                }
                ("data_offsets", Cbor::Array(pair)) => {
                    let [a, b] = &pair[..] else {
                        return Err(bad("bad offsets"));
                    };
                    offsets = Some((uint(a)?, uint(b)?));
                }
                _ => {}
            }
        }
        let ((dtype, bool_bytes), shape, (from, to)) = match (dtype, shape, offsets) {
            (Some(d), Some(s), Some(o)) => (d, s, o),
            _ => return Err(bad("incomplete descriptor")),
        };
        let len = to.checked_sub(from).ok_or_else(|| bad("bad offsets"))?;
        let size = dtype.bytes(1) as u64 * bool_bytes;
        let wide = shape
            .iter()
            .try_fold(size, |n, &s| n.checked_mul(s.max(1) as u64))
            .ok_or_else(|| bad("shape overflows"))?;
        let expected = if shape.contains(&0) { 0 } else { wide };
        if len != expected || len > MAX_TENSOR_SIZE {
            return Err(bad("length does not agree with the shape"));
        }
        let offset = start.checked_add(from).ok_or_else(|| bad("bad offsets"))?;
        self.source.check(offset, len)?;
        Ok(Entry {
            dtype,
            bool_bytes,
            shape,
            offset,
            len,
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

    /// The type of a tensor, or `None` if there is none of that name.
    pub fn dtype(&self, name: &str) -> Option<DType> {
        Some(self.tensors.get(name)?.dtype)
    }

    /// The texts that the file keeps besides the tensors.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// The numbers that the file keeps besides the tensors.
    pub fn scalars(&self) -> &BTreeMap<String, Scalar> {
        &self.scalars
    }

    /// Reads one tensor. An error if there is none of that name.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let e = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("no tensor {name}")))?;
        if e.bool_bytes == 1 {
            return self.source.tensor(e.offset, e.len, &e.shape, e.dtype, device);
        }
        let bytes: Vec<u8> = match self.source.slice(e.offset, e.len)? {
            Some(s) => s.chunks(4).map(|w| (w != [0; 4]) as u8).collect(),
            None => self
                .source
                .read(e.offset, e.len)?
                .chunks(4)
                .map(|w| (w != [0; 4]) as u8)
                .collect(),
        };
        Ok(Tensor::from_bytes(&bytes, &e.shape, e.dtype, device))
    }

    /// Reads every tensor.
    pub fn load(&self, device: &Device) -> Result<BTreeMap<String, Tensor>> {
        self.tensors
            .keys()
            .map(|name| Ok((name.clone(), self.tensor(name, device)?)))
            .collect()
    }
}

// ---- writing ----

/// The file that [`save`] writes.
pub fn to_bytes(
    tensors: &BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
    scalars: &BTreeMap<String, Scalar>,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    write(&Later::all(tensors), metadata, scalars, &mut |bytes| {
        out.extend(bytes);
        Ok(())
    })?;
    Ok(out)
}

/// Gives the file to `to`, a piece after another.
fn write(
    tensors: &BTreeMap<&str, Later>,
    metadata: &BTreeMap<String, String>,
    scalars: &BTreeMap<String, Scalar>,
    to: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut header = Vec::new();
    let sections = 1 + !metadata.is_empty() as u64 + !scalars.is_empty() as u64;
    head(&mut header, 5, sections);
    text(&mut header, "tensors");
    head(&mut header, 5, tensors.len() as u64);
    let mut end = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        let len = t.len() as u64;
        let from = end.next_multiple_of(ALIGNMENT);
        end = from + len;
        offsets.push(from);
        text(&mut header, name);
        head(&mut header, 5, 3);
        text(&mut header, "dtype");
        if t.dtype == DType::Bool {
            head(&mut header, 5, 1);
            text(&mut header, "Bool");
            text(&mut header, "Native");
        } else {
            let found = DTYPES.iter().find(|(_, d)| *d == t.dtype);
            let Some((dtype, _)) = found else {
                return Err(bad(format!("{name}: Burn has no {:?}", t.dtype)));
            };
            text(&mut header, dtype);
        }
        text(&mut header, "shape");
        head(&mut header, 4, t.shape.len() as u64);
        for &s in &t.shape {
            head(&mut header, 0, s as u64);
        }
        text(&mut header, "data_offsets");
        head(&mut header, 4, 2);
        head(&mut header, 0, from);
        head(&mut header, 0, end);
    }
    if !metadata.is_empty() {
        text(&mut header, "metadata");
        head(&mut header, 5, metadata.len() as u64);
        for (k, v) in metadata {
            text(&mut header, k);
            text(&mut header, v);
        }
    }
    if !scalars.is_empty() {
        text(&mut header, "scalars");
        head(&mut header, 5, scalars.len() as u64);
        for (k, v) in scalars {
            text(&mut header, k);
            head(&mut header, 5, 1);
            match *v {
                Scalar::Int(v) => {
                    text(&mut header, "Int");
                    match u64::try_from(v) {
                        Ok(v) => head(&mut header, 0, v),
                        Err(_) => head(&mut header, 1, !v as u64),
                    }
                }
                Scalar::UInt(v) => {
                    text(&mut header, "UInt");
                    head(&mut header, 0, v);
                }
                Scalar::Float(v) => {
                    text(&mut header, "Float");
                    header.push(0xfb);
                    header.extend(v.to_be_bytes());
                }
                Scalar::Bool(v) => {
                    text(&mut header, "Bool");
                    header.push(0xf4 + v as u8);
                }
            }
        }
    }
    if header.len() as u64 > MAX_METADATA || tensors.len() > MAX_TENSORS {
        return Err(bad("too many tensors or too much metadata"));
    }
    let start = (HEADER + header.len() as u64).next_multiple_of(ALIGNMENT) as usize;
    let mut out = Vec::with_capacity(start);
    out.extend(MAGIC.to_le_bytes());
    out.extend(VERSION.to_le_bytes());
    out.extend((header.len() as u32).to_le_bytes());
    out.extend(header);
    out.resize(start, 0);
    to(&out)?;
    let mut at = 0;
    for (t, from) in tensors.values().zip(offsets) {
        to(&vec![0; (from - at) as usize])?;
        to(&t.bytes()?)?;
        at = from + t.len() as u64;
    }
    Ok(())
}

/// Writes a `.bpk` file, through a temporary file so that it is never half-written.
#[cfg(feature = "std")]
pub fn save(path: impl AsRef<Path>, tensors: &BTreeMap<String, Tensor>) -> Result<()> {
    save_later(path.as_ref(), &Later::all(tensors))
}

/// [`save`] with one tensor in memory at a time.
#[cfg(feature = "std")]
pub(crate) fn save_later(path: &std::path::Path, tensors: &BTreeMap<&str, Later>) -> Result<()> {
    use std::io::Write;
    super::replace(path, |file| {
        write(tensors, &BTreeMap::new(), &BTreeMap::new(), &mut |bytes| Ok(file.write_all(bytes)?))
    })
}
