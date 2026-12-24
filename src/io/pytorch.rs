//! PyTorch checkpoints (`.pt`, `.pth`, `.bin`): [`PtFile`].
//!
//! The three containers that `torch.save` has written are read: the zip archive of today, the
//! sequence of pickles of up to 1.5 (`_use_new_zipfile_serialization=False`) and the TAR of 0.1,
//! which old torchvision weights use. Their pickles are read by [`super::pickle`], which builds
//! data and runs nothing.

use super::pickle::{
    Ids, MAX_PICKLE_SIZE, Object, Pickle, Storage, TensorSpec, Value, storage_dtype,
};
use crate::{DType, Device, Error, Result, Tensor};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

/// The largest tensor that is read, as in Burn's reader.
#[cfg(target_pointer_width = "32")]
pub const MAX_TENSOR_SIZE: u64 = 2 * 1024 * 1024 * 1024;
/// The largest tensor that is read, as in Burn's reader.
#[cfg(not(target_pointer_width = "32"))]
pub const MAX_TENSOR_SIZE: u64 = 10 * 1024 * 1024 * 1024;

/// Containers nested deeper than this, or more items than this, are refused.
const MAX_DEPTH: usize = 32;
const MAX_ITEMS: usize = 1_000_000;
const MAX_NAME_BYTES: usize = 64 * 1024 * 1024;

fn bad(why: impl std::fmt::Display) -> Error {
    Error::Format(format!("pt: {why}"))
}

/// A file or its contents, read by position.
pub(super) enum Source {
    File(Mutex<std::fs::File>, u64),
    Bytes(Vec<u8>),
}

impl Source {
    pub fn open(path: &Path) -> Result<Source> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Source::File(Mutex::new(file), len))
    }

    pub fn len(&self) -> u64 {
        match self {
            Source::File(_, len) => *len,
            Source::Bytes(b) => b.len() as u64,
        }
    }

    pub fn check(&self, offset: u64, len: u64) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len() => Ok(()),
            _ => Err(Error::Format("truncated file".into())),
        }
    }

    pub fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.check(offset, len)?;
        let len = usize::try_from(len).map_err(|_| Error::Format("too large for this machine".into()))?;
        match self {
            Source::File(file, _) => {
                let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
                file.seek(SeekFrom::Start(offset))?;
                let mut out = vec![0; len];
                file.read_exact(&mut out)?;
                Ok(out)
            }
            Source::Bytes(b) => Ok(b[offset as usize..][..len].to_vec()),
        }
    }
}

/// Reads a range of a [`Source`] in order.
pub(super) struct Range<'a> {
    source: &'a Source,
    at: u64,
    end: u64,
}

impl Read for Range<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = (out.len() as u64).min(self.end.saturating_sub(self.at));
        if n > 0 {
            let bytes = self
                .source
                .read(self.at, n)
                .map_err(std::io::Error::other)?;
            out[..n as usize].copy_from_slice(&bytes);
            self.at += n;
        }
        Ok(n as usize)
    }
}

pub(super) type Stream<'a> = BufReader<Range<'a>>;

pub(super) fn stream(source: &Source, at: u64, end: u64) -> Stream<'_> {
    BufReader::new(Range { source, at, end })
}

/// Where the next byte of the stream comes from.
pub(super) fn position(s: &Stream) -> u64 {
    s.get_ref().at - s.buffer().len() as u64
}

fn crc32(bytes: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for (i, entry) in t[0].iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg());
            }
            *entry = c;
        }
        for i in 0..256 {
            for k in 1..8 {
                t[k][i] = (t[k - 1][i] >> 8) ^ t[0][(t[k - 1][i] & 255) as usize];
            }
        }
        t
    });
    let mut crc = !0u32;
    let (chunks, rest) = bytes.as_chunks::<8>();
    for c in chunks {
        let v = u64::from_le_bytes(*c) ^ crc as u64;
        crc = (0..8).fold(0, |acc, k| acc ^ t[7 - k][(v >> (8 * k)) as usize & 255]);
    }
    for &b in rest {
        crc = (crc >> 8) ^ t[0][(crc ^ b as u32) as usize & 255];
    }
    !crc
}

/// The bytes of one storage.
#[derive(Clone, Copy)]
struct Record {
    offset: u64,
    len: u64,
    /// Of the whole record, when the container has one.
    crc: Option<u32>,
}

/// The container of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtFormat {
    /// `torch.save` since 1.6.
    Zip,
    /// `torch.save` up to 1.5, and with `_use_new_zipfile_serialization=False`.
    Legacy,
    /// PyTorch 0.1.
    Tar,
}

/// An open PyTorch checkpoint. Opening it reads its structure; each tensor's data is read when
/// it is asked for.
///
/// Nested dicts and lists give dotted names: `{"model": {"w": ...}}` holds `model.w`.
pub struct PtFile {
    source: Source,
    format: PtFormat,
    records: HashMap<String, Record>,
    tensors: BTreeMap<String, TensorSpec>,
    pickle: Pickle,
    root: Value,
}

impl PtFile {
    pub fn open(path: impl AsRef<Path>) -> Result<PtFile> {
        PtFile::new(Source::open(path.as_ref())?)
    }

    /// [`PtFile::open`] from the contents of a file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<PtFile> {
        PtFile::new(Source::Bytes(bytes))
    }

    fn new(source: Source) -> Result<PtFile> {
        let head = source.read(0, source.len().min(512))?;
        let mut pickle = Pickle::default();
        let mut records = HashMap::new();
        let (format, root) = if head.starts_with(b"PK\x03\x04") {
            (PtFormat::Zip, read_zip(&source, &mut pickle, &mut records)?)
        } else if head.get(257..262) == Some(b"ustar") {
            (PtFormat::Tar, read_tar(&source, &mut pickle, &mut records)?)
        } else if head.first() == Some(&0x80) {
            (
                PtFormat::Legacy,
                read_legacy(&source, &mut pickle, &mut records)?,
            )
        } else {
            return Err(bad("not a PyTorch checkpoint"));
        };
        let mut file = PtFile {
            source,
            format,
            records,
            tensors: BTreeMap::new(),
            pickle,
            root,
        };
        let mut found = BTreeMap::new();
        let mut walk = Walk::default();
        walk.tensors(&file.pickle, &file.root, &mut found)?;
        for (name, spec) in &found {
            file.window(spec).map_err(|e| bad(format!("{name}: {e}")))?;
        }
        file.tensors = found;
        Ok(file)
    }

    pub fn format(&self) -> PtFormat {
        self.format
    }

    /// The names of the tensors, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        Some(&self.tensors.get(name)?.shape)
    }

    pub fn dtype(&self, name: &str) -> Option<DType> {
        Some(self.tensors.get(name)?.dtype)
    }

    /// The bytes of the file that a tensor reaches, checked: record, offset and length inside
    /// it, and elements from the start of that window that the strides span.
    fn window(&self, spec: &TensorSpec) -> Result<(Record, u64, u64)> {
        let record = *self
            .records
            .get(&*spec.storage.key)
            .ok_or_else(|| bad("missing storage"))?;
        let size = element_size(spec.dtype);
        // Empty dimensions count as one here: the product of the others must not overflow
        // either, since strides are made of it.
        let bytes = spec
            .shape
            .iter()
            .try_fold(size, |n, &s| n.checked_mul(s.max(1) as u64))
            .ok_or_else(|| bad("shape overflows"))?;
        // A view with zero strides (`expand`) can be far larger than the file holding it.
        let limit = MAX_TENSOR_SIZE.min(self.source.len().max(1 << 28));
        if bytes > limit {
            return Err(bad(format!("{bytes} bytes are over the limit of {limit}")));
        }
        let numel = if spec.shape.contains(&0) {
            0
        } else {
            bytes / size
        };
        if numel == 0 {
            return Ok((record, 0, 0));
        }
        let unit = spec.storage.dtype.map_or(1, element_size);
        let (first, count) = spec.storage.view.unwrap_or((0, spec.storage.numel));
        let past = || bad("tensor past the end of its storage");
        let base = first.checked_mul(unit).ok_or_else(past)?;
        let reach = count.checked_mul(unit).ok_or_else(past)?;
        let span = spec
            .shape
            .iter()
            .zip(&spec.stride)
            .try_fold(1u64, |n, (&s, &st)| {
                n.checked_add((s as u64 - 1).checked_mul(st)?)
            })
            .ok_or_else(past)?;
        let start = spec.offset.checked_mul(size).ok_or_else(past)?;
        let len = span.checked_mul(size).ok_or_else(past)?;
        let end = start.checked_add(len).ok_or_else(past)?;
        if end > reach || base.checked_add(end).is_none_or(|e| e > record.len) {
            return Err(past());
        }
        Ok((record, base + start, len))
    }

    /// The bytes of a tensor in row-major order.
    fn bytes(&self, spec: &TensorSpec) -> Result<Vec<u8>> {
        let (record, start, len) = self.window(spec)?;
        let data = self.source.read(record.offset + start, len)?;
        if let Some(crc) = record.crc
            && len == record.len
            && crc32(&data) != crc
        {
            return Err(bad("corrupt data: the CRC does not match"));
        }
        Ok(gather(
            data,
            &spec.shape,
            &spec.stride,
            element_size(spec.dtype) as usize,
        ))
    }

    /// Reads one tensor.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let spec = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("no tensor {name}")))?;
        let bytes = self.bytes(spec).map_err(|e| bad(format!("{name}: {e}")))?;
        Ok(Tensor::from_bytes(&bytes, &spec.shape, spec.dtype, device))
    }

    /// Reads every tensor. Refuses files whose views add up to far more than the file itself.
    pub fn load(&self, device: &Device) -> Result<BTreeMap<String, Tensor>> {
        let total = self.tensors.values().fold(0u64, |n, s| {
            let numel: u64 = s.shape.iter().map(|&d| d as u64).product();
            n.saturating_add(numel.saturating_mul(element_size(s.dtype)))
        });
        if total > self.source.len().saturating_mul(4).max(1 << 30) {
            return Err(bad(format!(
                "{total} bytes of tensors: load them one by one"
            )));
        }
        self.tensors
            .keys()
            .map(|name| Ok((name.clone(), self.tensor(name, device)?)))
            .collect()
    }

    /// What the file holds besides tensors (epoch, hyperparameters...), with tensors and other
    /// values that JSON cannot say as null.
    pub fn data(&self) -> Result<serde_json::Value> {
        Walk::default().json(&self.pickle, &self.root, 0)
    }
}

/// [`PtFile::open`] and [`PtFile::load`].
pub fn load_pt(path: impl AsRef<Path>, device: &Device) -> Result<BTreeMap<String, Tensor>> {
    PtFile::open(path)?.load(device)
}

fn element_size(dtype: DType) -> u64 {
    dtype.bytes(1) as u64
}

/// Picks the elements of a strided view out of the window of its storage that it spans.
fn gather(data: Vec<u8>, shape: &[usize], stride: &[u64], size: usize) -> Vec<u8> {
    let numel: usize = shape.iter().product();
    let mut contiguous = 1;
    let is_contiguous = shape.iter().zip(stride).rev().all(|(&s, &st)| {
        let ok = s == 1 || st == contiguous;
        contiguous *= s as u64;
        ok
    });
    if numel == 0 || is_contiguous {
        return data;
    }
    let mut out = Vec::with_capacity(numel * size);
    let mut index = vec![0usize; shape.len()];
    let mut at = 0usize;
    for _ in 0..numel {
        out.extend_from_slice(&data[at * size..][..size]);
        for d in (0..shape.len()).rev() {
            index[d] += 1;
            if index[d] < shape[d] {
                at += stride[d] as usize;
                break;
            }
            index[d] = 0;
            at -= (shape[d] - 1) * stride[d] as usize;
        }
    }
    out
}

/// Visits the values of a pickle with limits: containers may be shared many times, or contain
/// themselves.
#[derive(Default)]
struct Walk {
    items: usize,
    name_bytes: usize,
}

impl Walk {
    fn step(&mut self, depth: usize) -> Result<()> {
        self.items += 1;
        if self.items > MAX_ITEMS || depth > MAX_DEPTH {
            return Err(bad("structure too large or too deep"));
        }
        Ok(())
    }

    fn tensors(
        &mut self,
        pickle: &Pickle,
        value: &Value,
        out: &mut BTreeMap<String, TensorSpec>,
    ) -> Result<()> {
        let mut stack = vec![(value.clone(), String::new(), 0)];
        while let Some((value, name, depth)) = stack.pop() {
            self.step(depth)?;
            let Value::Ref(at) = value else {
                continue;
            };
            let children: Vec<(String, &Value)> = match &pickle.arena[at] {
                Object::Tensor(spec) => {
                    out.insert(name, spec.clone());
                    continue;
                }
                Object::Dict(items) => {
                    // The last value of a repeated key is the one that counts.
                    let mut last = BTreeMap::new();
                    for (k, v) in items {
                        match k {
                            Value::Str(s) => last.insert(s.to_string(), v),
                            Value::Int(i) => last.insert(i.to_string(), v),
                            _ => None,
                        };
                    }
                    last.into_iter().collect()
                }
                Object::List(items) | Object::Tuple(items) => items
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i.to_string(), v))
                    .collect(),
                Object::Set(_)
                | Object::Storage(_)
                | Object::EmptyParameter
                | Object::EmptyNamespace => continue,
            };
            if self.items + stack.len() + children.len() > MAX_ITEMS {
                return Err(bad("structure too large"));
            }
            for (key, child) in children {
                let full = if name.is_empty() {
                    key
                } else {
                    format!("{name}.{key}")
                };
                self.name_bytes += full.len();
                if self.name_bytes > MAX_NAME_BYTES {
                    return Err(bad("names too long"));
                }
                stack.push((child.clone(), full, depth + 1));
            }
        }
        Ok(())
    }

    fn json(&mut self, pickle: &Pickle, value: &Value, depth: usize) -> Result<serde_json::Value> {
        use serde_json::Value as J;
        self.step(depth)?;
        let mut text = |s: &str| {
            self.name_bytes += s.len();
            if self.name_bytes > MAX_NAME_BYTES {
                return Err(bad("data too large"));
            }
            Ok(s.to_string())
        };
        Ok(match value {
            Value::Bool(b) => J::Bool(*b),
            Value::Int(i) => J::from(*i),
            Value::Float(f) => J::from(*f),
            Value::Str(s) => J::String(text(s)?),
            Value::Ref(at) => match &pickle.arena[*at] {
                Object::Dict(items) => {
                    let mut map = serde_json::Map::new();
                    for (k, v) in items {
                        let key = match k {
                            Value::Str(s) => s.to_string(),
                            Value::Int(i) => i.to_string(),
                            _ => continue,
                        };
                        self.name_bytes += key.len();
                        if self.name_bytes > MAX_NAME_BYTES {
                            return Err(bad("data too large"));
                        }
                        let v = self.json(pickle, v, depth + 1)?;
                        map.insert(key, v);
                    }
                    J::Object(map)
                }
                Object::List(items) | Object::Tuple(items) | Object::Set(items) => J::Array(
                    items
                        .iter()
                        .map(|v| self.json(pickle, v, depth + 1))
                        .collect::<Result<_>>()?,
                ),
                Object::Storage(_)
                | Object::Tensor(_)
                | Object::EmptyParameter
                | Object::EmptyNamespace => J::Null,
            },
            _ => J::Null,
        })
    }
}

// ---- zip ----

fn le16(b: &[u8], at: usize) -> u64 {
    u16::from_le_bytes([b[at], b[at + 1]]) as u64
}
fn le32(b: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as u64
}
fn le64(b: &[u8], at: usize) -> u64 {
    le32(b, at) | le32(b, at + 4) << 32
}

struct Entry {
    method: u64,
    crc: u32,
    size: u64,
    header: u64,
}

fn zip_directory(source: &Source) -> Result<HashMap<String, Entry>> {
    let tail_len = source.len().min(22 + 65535);
    let tail_at = source.len() - tail_len;
    let tail = source.read(tail_at, tail_len)?;
    let end = (0..tail.len().saturating_sub(21))
        .rev()
        .find(|&i| tail[i..].starts_with(b"PK\x05\x06"))
        .ok_or_else(|| bad("zip without a directory (truncated?)"))?;
    let mut count = le16(&tail, end + 10);
    let mut size = le32(&tail, end + 12);
    let mut offset = le32(&tail, end + 16);
    // torch.save writes the 64-bit record always; take it when it is there.
    let end_at = tail_at + end as u64;
    if end_at >= 20 {
        let locator = source.read(end_at - 20, 20)?;
        if locator.starts_with(b"PK\x06\x07") {
            let record = source.read(le64(&locator, 8), 56)?;
            if !record.starts_with(b"PK\x06\x06") {
                return Err(bad("bad zip64 directory"));
            }
            (count, size, offset) = (le64(&record, 32), le64(&record, 40), le64(&record, 48));
        }
    }
    if size > MAX_PICKLE_SIZE {
        return Err(bad("zip directory too large"));
    }
    let dir = source.read(offset, size)?;
    let mut entries = HashMap::new();
    let mut at = 0;
    for _ in 0..count {
        if dir.len() < at + 46 || !dir[at..].starts_with(b"PK\x01\x02") {
            return Err(bad("bad zip directory"));
        }
        let h = &dir[at..];
        let (name_len, extra_len, comment_len) = (le16(h, 28), le16(h, 30), le16(h, 32));
        let next = 46 + (name_len + extra_len + comment_len) as usize;
        if h.len() < next {
            return Err(bad("bad zip directory"));
        }
        let name = String::from_utf8_lossy(&h[46..46 + name_len as usize]).into_owned();
        let (mut compressed, mut size, mut header) = (le32(h, 20), le32(h, 24), le32(h, 42));
        let mut extra = &h[46 + name_len as usize..][..extra_len as usize];
        while extra.len() >= 4 {
            let len = le16(extra, 2) as usize;
            let Some(mut field) = extra.get(4..4 + len) else {
                return Err(bad("bad zip extra field"));
            };
            if le16(extra, 0) == 1 {
                // Only the values that did not fit, in this order.
                for value in [&mut size, &mut compressed, &mut header] {
                    if *value == u32::MAX as u64 {
                        if field.len() < 8 {
                            return Err(bad("bad zip64 field"));
                        }
                        *value = le64(field, 0);
                        field = &field[8..];
                    }
                }
            }
            extra = &extra[4 + len..];
        }
        let method = le16(h, 10);
        if method == 0 && compressed != size {
            return Err(bad("zip sizes do not agree"));
        }
        let crc = le32(h, 16) as u32;
        entries.insert(
            name,
            Entry {
                method,
                crc,
                size,
                header,
            },
        );
        at += next;
    }
    Ok(entries)
}

fn zip_record(source: &Source, name: &str, e: &Entry) -> Result<Record> {
    if e.method != 0 {
        return Err(bad(format!("{name}: compressed entries are not supported")));
    }
    let local = source.read(e.header, 30)?;
    if !local.starts_with(b"PK\x03\x04") {
        return Err(bad(format!("{name}: bad zip entry")));
    }
    let offset = e
        .header
        .checked_add(30 + le16(&local, 26) + le16(&local, 28))
        .ok_or_else(|| bad("bad zip entry"))?;
    source.check(offset, e.size)?;
    Ok(Record {
        offset,
        len: e.size,
        // 0 is what torch.save writes when CRCs are turned off.
        crc: (e.crc != 0).then_some(e.crc),
    })
}

/// A whole small record, with its CRC checked.
fn zip_bytes(source: &Source, name: &str, e: &Entry) -> Result<Vec<u8>> {
    let record = zip_record(source, name, e)?;
    if record.len > MAX_PICKLE_SIZE {
        return Err(bad(format!("{name}: too large")));
    }
    let data = source.read(record.offset, record.len)?;
    if record.crc.is_some_and(|crc| crc != crc32(&data)) {
        return Err(bad(format!("{name}: corrupt, the CRC does not match")));
    }
    Ok(data)
}

/// Every storage that the pickles read so far refer to.
fn storages(pickle: &Pickle) -> impl Iterator<Item = &Storage> {
    pickle.arena.iter().filter_map(|o| match o {
        Object::Storage(s) => Some(s),
        _ => None,
    })
}

fn read_zip(
    source: &Source,
    pickle: &mut Pickle,
    records: &mut HashMap<String, Record>,
) -> Result<Value> {
    let entries = zip_directory(source)?;
    let (name, entry) = entries
        .iter()
        .filter(|(n, _)| *n == "data.pkl" || n.ends_with("/data.pkl"))
        .min_by_key(|(n, _)| (n.len(), n.as_str()))
        .ok_or_else(|| bad("zip without data.pkl"))?;
    let prefix = &name[..name.len() - "data.pkl".len()];
    if let Some((n, e)) = entries.get_key_value(&format!("{prefix}byteorder"))
        && zip_bytes(source, n, e)? != b"little"
    {
        return Err(bad("big-endian files are not supported"));
    }
    let data = zip_bytes(source, name, entry)?;
    let root = pickle.read(&mut data.as_slice(), &Ids::Storages)?;
    for s in storages(pickle) {
        if !records.contains_key(&*s.key) {
            let (n, e) = entries
                .get_key_value(&format!("{prefix}data/{}", s.key))
                .ok_or_else(|| bad(format!("missing storage {}", s.key)))?;
            records.insert(s.key.to_string(), zip_record(source, n, e)?);
        }
    }
    Ok(root)
}

// ---- legacy ----

/// The number that opens a legacy file, 0x1950a86a20f9469cfc6c.
const MAGIC: [u8; 10] = [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];

fn little_endian(pickle: &Pickle, sys_info: &Value) -> Result<()> {
    match pickle.field(sys_info, "little_endian") {
        Some(Value::Bool(true)) => Ok(()),
        _ => Err(bad("big-endian or without sys_info")),
    }
}

fn read_legacy(
    source: &Source,
    pickle: &mut Pickle,
    records: &mut HashMap<String, Record>,
) -> Result<Value> {
    let mut s = stream(source, 0, source.len());
    // Headers go to a pickle of their own, so that they do not mix with the data.
    let mut header = Pickle::default();
    match header.read(&mut s, &Ids::None)? {
        Value::Big(b) if *b == MAGIC => {}
        _ => return Err(bad("not a PyTorch checkpoint")),
    }
    if !matches!(header.read(&mut s, &Ids::None)?, Value::Int(1001)) {
        return Err(bad("unsupported legacy protocol"));
    }
    let sys_info = header.read(&mut s, &Ids::None)?;
    little_endian(&header, &sys_info)?;
    let root = pickle.read(&mut s, &Ids::Storages)?;
    let keys = header.read(&mut s, &Ids::None)?;

    let declared: HashMap<&str, (u64, u64)> = storages(pickle)
        .map(|s| (&*s.key, (s.numel, s.dtype.map_or(1, element_size))))
        .collect();
    // The data follows: for each key, its number of elements and then the elements.
    let mut at = position(&s);
    for key in header.sequence(&keys)? {
        let Value::Str(key) = key else {
            return Err(bad("storage key that is not a string"));
        };
        let &(numel, size) = declared
            .get(&**key)
            .ok_or_else(|| bad(format!("storage {key} is listed but not used")))?;
        if le64(&source.read(at, 8)?, 0) != numel {
            return Err(bad(format!("storage {key}: length does not agree")));
        }
        let len = numel
            .checked_mul(size)
            .ok_or_else(|| bad("storage overflows"))?;
        source.check(at + 8, len)?;
        let record = Record {
            offset: at + 8,
            len,
            crc: None,
        };
        records.insert(key.to_string(), record);
        at += 8 + len;
    }
    Ok(root)
}

// ---- TAR ----

/// The offset and length of every file in the archive.
fn tar_entries(source: &Source) -> Result<HashMap<String, (u64, u64)>> {
    fn number(field: &[u8]) -> Result<u64> {
        // GNU writes what does not fit in octal as a big-endian number with the top bit set.
        if field[0] & 0x80 != 0 {
            return field[1..]
                .iter()
                .try_fold((field[0] & 0x7f) as u64, |n, &b| {
                    n.checked_mul(256)
                        .map(|n| n | b as u64)
                        .ok_or_else(|| bad("tar number overflows"))
                });
        }
        let text = field.split(|&b| b == 0).next().unwrap_or_default();
        let text = std::str::from_utf8(text)
            .map_err(|_| bad("bad tar header"))?
            .trim();
        u64::from_str_radix(text, 8).map_err(|_| bad("bad tar header"))
    }
    let text = |field: &[u8]| {
        let field = field.split(|&b| b == 0).next().unwrap_or_default();
        String::from_utf8_lossy(field).into_owned()
    };
    let mut entries = HashMap::new();
    let mut at = 0u64;
    let (mut long_name, mut long_size) = (None, None);
    while at + 512 <= source.len() {
        let h = source.read(at, 512)?;
        if h.iter().all(|&b| b == 0) {
            break;
        }
        let sum: u64 = h
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                if (148..156).contains(&i) {
                    32
                } else {
                    b as u64
                }
            })
            .sum();
        if sum != number(&h[148..156])? {
            return Err(bad("corrupt tar header"));
        }
        let kind = h[156];
        let size = match long_size {
            Some(size) if kind != b'x' && kind != b'L' => size,
            _ => number(&h[124..136])?,
        };
        let data = at + 512;
        source.check(data, size)?;
        match kind {
            b'x' | b'L' => {
                if size > 1 << 20 {
                    return Err(bad("tar extended header too large"));
                }
                let bytes = source.read(data, size)?;
                if kind == b'L' {
                    long_name = Some(text(&bytes));
                } else {
                    // Records `length key=value\n`.
                    for line in String::from_utf8_lossy(&bytes).lines() {
                        let record = line.split_once(' ').map_or(line, |(_, r)| r);
                        match record.split_once('=') {
                            Some(("path", v)) => long_name = Some(v.to_string()),
                            Some(("size", v)) => {
                                long_size = Some(v.parse().map_err(|_| bad("bad tar size"))?)
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                let name = long_name.take().unwrap_or_else(|| text(&h[..100]));
                entries.insert(name.trim_start_matches("./").to_string(), (data, size));
                long_size = None;
            }
        }
        at = data
            .checked_add(size.div_ceil(512) * 512)
            .ok_or_else(|| bad("tar size overflows"))?;
    }
    Ok(entries)
}

/// The TAR layout: `storages` holds a count, then for each storage its description, its length
/// and its data, and at the end the views among them; `tensors` holds the shape of each tensor;
/// `pickle` is the saved object, which names tensors by number.
fn read_tar(
    source: &Source,
    pickle: &mut Pickle,
    records: &mut HashMap<String, Record>,
) -> Result<Value> {
    let entries = tar_entries(source)?;
    let open = |name: &str| {
        let &(at, len) = entries
            .get(name)
            .ok_or_else(|| bad(format!("tar without '{name}'")))?;
        Ok::<_, Error>(stream(source, at, at + len))
    };
    let int = |v: &Value| match v {
        Value::Int(i) => Ok(*i),
        _ => Err(bad("expected an integer")),
    };
    fn read_i64(s: &mut Stream) -> Result<u64> {
        let mut b = [0; 8];
        s.read_exact(&mut b).map_err(|_| bad("truncated tar"))?;
        u64::try_from(i64::from_le_bytes(b)).map_err(|_| bad("negative size"))
    }

    let mut header = Pickle::default();
    if entries.contains_key("sys_info") {
        let info = header.read(&mut open("sys_info")?, &Ids::None)?;
        little_endian(&header, &info)?;
    }

    let mut s = open("storages")?;
    let end = s.get_ref().end;
    let mut types: HashMap<i64, Storage> = HashMap::new();
    let count = header.read(&mut s, &Ids::None)?;
    for _ in 0..header.unsigned(&count)? {
        let meta = header.read(&mut s, &Ids::None)?;
        let [key, _location, Value::Global(kind)] = header.tuple(&meta)? else {
            return Err(bad("bad tar storage"));
        };
        let (key, dtype) = (int(key)?, storage_dtype(kind)?);
        let dtype = dtype.ok_or_else(|| bad("untyped storage in a tar file"))?;
        let numel = read_i64(&mut s)?;
        let len = numel
            .checked_mul(element_size(dtype))
            .ok_or_else(|| bad("storage overflows"))?;
        let offset = position(&s);
        if offset.checked_add(len).is_none_or(|e| e > end) {
            return Err(bad("storage past the end of its entry"));
        }
        records.insert(
            key.to_string(),
            Record {
                offset,
                len,
                crc: None,
            },
        );
        types.insert(
            key,
            Storage {
                key: key.to_string().into(),
                dtype: Some(dtype),
                numel,
                view: None,
            },
        );
        s = stream(source, offset + len, end);
    }
    let views = header.read(&mut s, &Ids::None)?;
    for view in header.sequence(&views)? {
        let [target, root, offset, numel] = header.tuple(view)? else {
            return Err(bad("bad tar storage view"));
        };
        let (offset, numel) = (header.unsigned(offset)?, header.unsigned(numel)?);
        let mut storage = types
            .get(&int(root)?)
            .ok_or_else(|| bad("view of an unknown storage"))?
            .clone();
        let (first, reach) = storage.view.unwrap_or((0, storage.numel));
        if offset.checked_add(numel).is_none_or(|e| e > reach) {
            return Err(bad("view outside its storage"));
        }
        storage.view = Some((first + offset, numel));
        types.insert(int(target)?, storage);
    }

    let mut s = open("tensors")?;
    let mut tensors = HashMap::new();
    let count = header.read(&mut s, &Ids::None)?;
    for _ in 0..header.unsigned(&count)? {
        let meta = header.read(&mut s, &Ids::None)?;
        let [key, storage, _kind] = header.tuple(&meta)? else {
            return Err(bad("bad tar tensor"));
        };
        let (key, storage) = (int(key)?, int(storage)?);
        let storage = types
            .get(&storage)
            .ok_or_else(|| bad("tensor of an unknown storage"))?
            .clone();
        // The rank in 4 bytes, and 4 of padding.
        let rank = read_i64(&mut s)? & u32::MAX as u64;
        if rank > 64 {
            return Err(bad("more than 64 dimensions"));
        }
        let shape = (0..rank)
            .map(|_| usize::try_from(read_i64(&mut s)?).map_err(|_| bad("size too large")))
            .collect::<Result<Vec<_>>>()?;
        let stride = (0..rank)
            .map(|_| read_i64(&mut s))
            .collect::<Result<Vec<_>>>()?;
        let offset = read_i64(&mut s)?;
        let dtype = storage.dtype.ok_or_else(|| bad("untyped storage"))?;
        tensors.insert(
            key,
            TensorSpec {
                storage,
                dtype,
                offset,
                shape,
                stride,
            },
        );
    }
    pickle.read(&mut open("pickle")?, &Ids::Tensors(&tensors))
}
