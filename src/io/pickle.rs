//! A pickle reader that builds data and nothing else.
//!
//! Pickle is a small stack language whose `REDUCE` opcode calls any Python function: that is
//! why loading an untrusted file with Python runs its code. Here a `GLOBAL` is only a name, and
//! `REDUCE` accepts the few names with which PyTorch describes tensors, each handled in Rust.
//! Any other is an error. Containers live in an arena and refer to each other by index, so a
//! file can neither overflow the stack with deep nesting nor leak memory with cycles.

use crate::{Error, Result};
use std::collections::HashMap;
use std::io::Read;
use std::rc::Rc;

/// The longest pickle that is read, as in Burn's reader.
pub const MAX_PICKLE_SIZE: u64 = 100 * 1024 * 1024;
const MAX_COPIED: usize = 10_000_000;
// One byte of pickle can push a value or make a container of a hundred bytes: without these
// limits a file of `MAX_PICKLE_SIZE` would take gigabytes. A state dict of 100 000 tensors
// needs a fifth of each.
const MAX_OPCODES: usize = 20_000_000;
const MAX_OBJECTS: usize = 3_000_000;

pub(super) fn bad(why: impl std::fmt::Display) -> Error {
    Error::Format(format!("pickle: {why}"))
}

#[derive(Clone, Debug)]
pub(super) enum Value {
    None,
    Bool(bool),
    Int(i64),
    /// An integer beyond 64 bits, little-endian. Only the legacy magic number is one.
    Big(Rc<[u8]>),
    Float(f64),
    Str(Rc<str>),
    /// Binary data, which no tensor needs.
    Bytes,
    /// `module.name`, never imported.
    Global(Rc<str>),
    /// A container or tensor, by its place in [`Pickle::arena`].
    Ref(usize),
}

#[derive(Debug)]
pub(super) enum Object {
    List(Vec<Value>),
    Tuple(Vec<Value>),
    /// In file order. A repeated key means its last value.
    Dict(Vec<(Value, Value)>),
    Set(Vec<Value>),
    Storage(Storage),
    Tensor(TensorSpec),
    /// A `Parameter` of PyTorch 0.1, created empty and filled by `BUILD`.
    EmptyParameter,
    /// An `argparse.Namespace`, where training scripts keep their arguments, before `BUILD`
    /// makes it a dict.
    EmptyNamespace,
}

#[derive(Clone, Debug)]
pub(super) struct Storage {
    pub key: Rc<str>,
    /// `None` for `UntypedStorage`, whose elements are bytes.
    pub dtype: Option<crate::DType>,
    /// Elements (bytes if untyped) that the persistent id declares.
    pub numel: u64,
    /// The part of the root storage that an old legacy view reaches: offset and length.
    pub view: Option<(u64, u64)>,
}

#[derive(Clone, Debug)]
pub(super) struct TensorSpec {
    pub storage: Storage,
    pub dtype: crate::DType,
    /// In elements of `dtype`, from the start of the storage.
    pub offset: u64,
    pub shape: Vec<usize>,
    pub stride: Vec<u64>,
}

/// What the persistent ids of a file refer to.
pub(super) enum Ids<'a> {
    None,
    /// `('storage', type, key, location, numel[, view])`, in zip and legacy files.
    Storages,
    /// The key of a tensor described apart, in TAR files.
    Tensors(&'a HashMap<i64, TensorSpec>),
}

#[derive(Debug, Default)]
pub(super) struct Pickle {
    pub arena: Vec<Object>,
}

struct Machine<'p, 'r, R> {
    pickle: &'p mut Pickle,
    input: &'r mut R,
    read: u64,
    stack: Vec<Value>,
    marks: Vec<usize>,
    memo: HashMap<u64, Value>,
    /// Entries copied by `OrderedDict(pairs)` calls and namespaces, which can share one long list.
    copied: usize,
}

impl<R: Read> Machine<'_, '_, R> {
    fn bytes(&mut self, len: u64) -> Result<Vec<u8>> {
        self.read = self.read.saturating_add(len);
        if self.read > MAX_PICKLE_SIZE {
            return Err(bad(format!("longer than {MAX_PICKLE_SIZE} bytes")));
        }
        // Grows with what arrives, not with what the file claims.
        let mut out = Vec::new();
        (&mut *self.input).take(len).read_to_end(&mut out)?;
        if out.len() as u64 != len {
            return Err(bad("truncated"));
        }
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.read = self.read.saturating_add(N as u64);
        if self.read > MAX_PICKLE_SIZE {
            return Err(bad(format!("longer than {MAX_PICKLE_SIZE} bytes")));
        }
        let mut out = [0; N];
        self.input
            .read_exact(&mut out)
            .map_err(|_| bad("truncated"))?;
        Ok(out)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u64> {
        Ok(u32::from_le_bytes(self.array()?) as u64)
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn line(&mut self) -> Result<String> {
        let mut out = Vec::new();
        loop {
            match self.byte()? {
                b'\n' => return String::from_utf8(out).map_err(|_| bad("text is not UTF-8")),
                b => out.push(b),
            }
        }
    }

    fn text(&mut self, len: u64) -> Result<Value> {
        let bytes = self.bytes(len)?;
        let text = String::from_utf8(bytes).map_err(|_| bad("text is not UTF-8"))?;
        Ok(Value::Str(text.into()))
    }

    /// Strings of Python 2: text, or bytes when they are not.
    fn string(&mut self, len: u64) -> Result<Value> {
        let bytes = self.bytes(len)?;
        Ok(match String::from_utf8(bytes) {
            Ok(text) => Value::Str(text.into()),
            Err(_) => Value::Bytes,
        })
    }

    fn pop(&mut self) -> Result<Value> {
        if self.marks.last().is_some_and(|&m| m >= self.stack.len()) {
            return Err(bad("pops past a mark"));
        }
        self.stack.pop().ok_or_else(|| bad("stack underflow"))
    }

    fn top(&self) -> Result<&Value> {
        self.stack.last().ok_or_else(|| bad("stack underflow"))
    }

    fn since_mark(&mut self) -> Result<Vec<Value>> {
        let mark = self.marks.pop().ok_or_else(|| bad("no mark"))?;
        Ok(self.stack.split_off(mark))
    }

    fn alloc(&mut self, object: Object) -> Value {
        self.pickle.arena.push(object);
        Value::Ref(self.pickle.arena.len() - 1)
    }

    fn push_new(&mut self, object: Object) {
        let value = self.alloc(object);
        self.stack.push(value);
    }

    fn global(&mut self, module: &str, name: &str) {
        self.stack
            .push(Value::Global(format!("{module}.{name}").into()));
    }

    /// Appends to the list or set on top of the stack.
    fn extend(&mut self, items: Vec<Value>) -> Result<()> {
        let Value::Ref(at) = *self.top()? else {
            return Err(bad("appends to something that is not a list"));
        };
        match &mut self.pickle.arena[at] {
            Object::List(list) | Object::Set(list) => list.extend(items),
            _ => return Err(bad("appends to something that is not a list")),
        }
        Ok(())
    }

    fn set_items(&mut self, items: Vec<Value>) -> Result<()> {
        let Value::Ref(at) = *self.top()? else {
            return Err(bad("sets items of something that is not a dict"));
        };
        let Object::Dict(dict) = &mut self.pickle.arena[at] else {
            return Err(bad("sets items of something that is not a dict"));
        };
        if !items.len().is_multiple_of(2) {
            return Err(bad("a key without a value"));
        }
        let mut items = items.into_iter();
        while let (Some(k), Some(v)) = (items.next(), items.next()) {
            dict.push((k, v));
        }
        Ok(())
    }

    fn put(&mut self, at: u64) -> Result<()> {
        let value = self.top()?.clone();
        self.memo.insert(at, value);
        Ok(())
    }

    fn get(&mut self, at: u64) -> Result<()> {
        let value = self.memo.get(&at).ok_or_else(|| bad("unknown memo"))?;
        self.stack.push(value.clone());
        Ok(())
    }

    fn run(mut self, ids: &Ids) -> Result<Value> {
        for _ in 0..MAX_OPCODES {
            if self.pickle.arena.len() > MAX_OBJECTS {
                return Err(bad("too many objects"));
            }
            let op = self.byte()?;
            match op {
                // PROTO and FRAME say nothing that is needed.
                0x80 => _ = self.byte()?,
                0x95 => _ = self.u64()?,
                b'.' => {
                    let out = self.pop()?;
                    return Ok(out);
                }
                b'(' => self.marks.push(self.stack.len()),
                b'0' => {
                    if self.marks.last() == Some(&self.stack.len()) {
                        self.marks.pop();
                    } else {
                        self.pop()?;
                    }
                }
                b'1' => _ = self.since_mark()?,
                b'2' => {
                    let top = self.top()?.clone();
                    self.stack.push(top);
                }
                b'N' => self.stack.push(Value::None),
                0x88 => self.stack.push(Value::Bool(true)),
                0x89 => self.stack.push(Value::Bool(false)),
                b'J' => {
                    let v = i32::from_le_bytes(self.array()?);
                    self.stack.push(Value::Int(v.into()));
                }
                b'K' => {
                    let v = self.byte()?;
                    self.stack.push(Value::Int(v.into()));
                }
                b'M' => {
                    let v = u16::from_le_bytes(self.array()?);
                    self.stack.push(Value::Int(v.into()));
                }
                b'I' | b'L' => {
                    let line = self.line()?;
                    let value = match line.as_str() {
                        "00" if op == b'I' => Value::Bool(false),
                        "01" if op == b'I' => Value::Bool(true),
                        s => Value::Int(
                            s.trim_end_matches('L')
                                .parse()
                                .map_err(|_| bad("bad integer"))?,
                        ),
                    };
                    self.stack.push(value);
                }
                0x8a | 0x8b => {
                    let len = match op {
                        0x8a => self.byte()? as u64,
                        _ => self.u32()?,
                    };
                    let bytes = self.bytes(len)?;
                    let value = if bytes.len() <= 8 {
                        let negative = bytes.last().is_some_and(|b| b & 0x80 != 0);
                        let mut wide = [if negative { 0xff } else { 0 }; 8];
                        wide[..bytes.len()].copy_from_slice(&bytes);
                        Value::Int(i64::from_le_bytes(wide))
                    } else {
                        Value::Big(bytes.into())
                    };
                    self.stack.push(value);
                }
                b'F' => {
                    let v = self.line()?.parse().map_err(|_| bad("bad float"))?;
                    self.stack.push(Value::Float(v));
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.array()?);
                    self.stack.push(Value::Float(v));
                }
                b'S' => {
                    let line = self.line()?;
                    let quoted = ['\'', '"']
                        .iter()
                        .find_map(|&q| line.strip_prefix(q)?.strip_suffix(q))
                        .ok_or_else(|| bad("string without quotes"))?;
                    self.stack.push(Value::Str(quoted.into()));
                }
                b'V' => {
                    let line = self.line()?;
                    self.stack.push(Value::Str(line.into()));
                }
                b'T' => {
                    let len = self.u32()?;
                    let v = self.string(len)?;
                    self.stack.push(v);
                }
                b'U' => {
                    let len = self.byte()? as u64;
                    let v = self.string(len)?;
                    self.stack.push(v);
                }
                b'X' | 0x8c | 0x8d => {
                    let len = match op {
                        0x8c => self.byte()? as u64,
                        b'X' => self.u32()?,
                        _ => self.u64()?,
                    };
                    let v = self.text(len)?;
                    self.stack.push(v);
                }
                b'B' | b'C' | 0x8e | 0x96 => {
                    let len = match op {
                        b'C' => self.byte()? as u64,
                        b'B' => self.u32()?,
                        _ => self.u64()?,
                    };
                    self.bytes(len)?;
                    self.stack.push(Value::Bytes);
                }
                b']' => self.push_new(Object::List(Vec::new())),
                b'}' => self.push_new(Object::Dict(Vec::new())),
                b')' => self.push_new(Object::Tuple(Vec::new())),
                0x8f => self.push_new(Object::Set(Vec::new())),
                b'l' => {
                    let items = self.since_mark()?;
                    self.push_new(Object::List(items));
                }
                b't' => {
                    let items = self.since_mark()?;
                    self.push_new(Object::Tuple(items));
                }
                0x91 => {
                    let items = self.since_mark()?;
                    self.push_new(Object::Set(items));
                }
                0x85..=0x87 => {
                    let mut items = Vec::new();
                    for _ in 0..op - 0x84 {
                        items.push(self.pop()?);
                    }
                    items.reverse();
                    self.push_new(Object::Tuple(items));
                }
                b'd' => {
                    let items = self.since_mark()?;
                    self.push_new(Object::Dict(Vec::new()));
                    self.set_items(items)?;
                }
                b'a' => {
                    let item = self.pop()?;
                    self.extend(vec![item])?;
                }
                b'e' | 0x90 => {
                    let items = self.since_mark()?;
                    self.extend(items)?;
                }
                b's' => {
                    let value = self.pop()?;
                    let key = self.pop()?;
                    self.set_items(vec![key, value])?;
                }
                b'u' => {
                    let items = self.since_mark()?;
                    self.set_items(items)?;
                }
                b'q' => {
                    let at = self.byte()? as u64;
                    self.put(at)?;
                }
                b'r' => {
                    let at = self.u32()?;
                    self.put(at)?;
                }
                b'p' => {
                    let at = self.line()?.parse().map_err(|_| bad("bad memo"))?;
                    self.put(at)?;
                }
                0x94 => self.put(self.memo.len() as u64)?,
                b'h' => {
                    let at = self.byte()? as u64;
                    self.get(at)?;
                }
                b'j' => {
                    let at = self.u32()?;
                    self.get(at)?;
                }
                b'g' => {
                    let at = self.line()?.parse().map_err(|_| bad("bad memo"))?;
                    self.get(at)?;
                }
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.global(&module, &name);
                }
                0x93 => {
                    let (Value::Str(name), Value::Str(module)) = (self.pop()?, self.pop()?) else {
                        return Err(bad("STACK_GLOBAL without two strings"));
                    };
                    self.global(&module, &name);
                }
                b'R' => {
                    let (args, function) = (self.pop()?, self.pop()?);
                    let out = self.call(function, args)?;
                    self.stack.push(out);
                }
                0x81 => {
                    // NEWOBJ: the empty `Parameter` of the oldest files and the arguments of a
                    // training script.
                    let (args, class) = (self.pop()?, self.pop()?);
                    let class = match &class {
                        Value::Global(name) => name,
                        _ => "?",
                    };
                    let empty = self.pickle.tuple(&args)?.is_empty();
                    self.push_new(match class {
                        "torch.nn.parameter.Parameter" if empty => Object::EmptyParameter,
                        "argparse.Namespace" if empty => Object::EmptyNamespace,
                        _ => return Err(bad(format!("creating a {class} is not allowed"))),
                    });
                }
                b'b' => {
                    let state = self.pop()?;
                    self.build(state)?;
                }
                b'Q' => {
                    let id = self.pop()?;
                    let value = self.persistent(id, ids)?;
                    self.stack.push(value);
                }
                _ => return Err(bad(format!("opcode 0x{op:02x} is not allowed"))),
            }
        }
        Err(bad("too many opcodes"))
    }

    /// `BUILD` restores attributes. Those of a state dict (`_metadata`) and of tensor
    /// subclasses are not weights and are dropped; an empty parameter gets its data.
    fn build(&mut self, state: Value) -> Result<()> {
        let &Value::Ref(at) = self.top()? else {
            return Err(bad("BUILD on an object that is not allowed"));
        };
        match self.pickle.arena[at] {
            Object::Dict(_) | Object::Tensor(_) => Ok(()),
            Object::EmptyParameter => {
                // (data, grad, grad_fn, requires_grad[, volatile]).
                let data = self.pickle.tuple(&state)?.first();
                let Some(&Value::Ref(data)) = data else {
                    return Err(bad("a parameter without data"));
                };
                let Object::Tensor(spec) = &self.pickle.arena[data] else {
                    return Err(bad("a parameter without data"));
                };
                self.pickle.arena[at] = Object::Tensor(spec.clone());
                Ok(())
            }
            Object::EmptyNamespace => {
                let Value::Ref(state) = state else {
                    return Err(bad("a Namespace without a dict"));
                };
                let Object::Dict(items) = &self.pickle.arena[state] else {
                    return Err(bad("a Namespace without a dict"));
                };
                // Many of them can share one long dict.
                self.copied = self.copied.saturating_add(items.len());
                if self.copied > MAX_COPIED {
                    return Err(bad("too many Namespace entries"));
                }
                self.pickle.arena[at] = Object::Dict(items.clone());
                Ok(())
            }
            _ => Err(bad("BUILD on an object that is not allowed")),
        }
    }

    fn call(&mut self, function: Value, args: Value) -> Result<Value> {
        let Value::Global(function) = function else {
            return Err(bad("calls something that is not a global"));
        };
        // Every call that is allowed takes a few arguments. Copying a long tuple on each of
        // many calls would take quadratic time.
        let args = self.pickle.tuple(&args)?;
        if args.len() > 16 {
            return Err(bad(format!("{function}: too many arguments")));
        }
        let args = args.to_vec();
        match &*function {
            "collections.OrderedDict" => {
                let mut dict = Vec::new();
                if let Some(pairs) = args.first() {
                    for pair in self.pickle.sequence(pairs)? {
                        self.copied += 1;
                        if self.copied > MAX_COPIED {
                            return Err(bad("too many OrderedDict entries"));
                        }
                        let [k, v] = self.pickle.sequence(pair)? else {
                            return Err(bad("OrderedDict item is not a pair"));
                        };
                        dict.push((k.clone(), v.clone()));
                    }
                }
                Ok(self.alloc(Object::Dict(dict)))
            }
            "torch.Size" => args.first().cloned().ok_or_else(|| bad("Size of nothing")),
            "torch._utils._rebuild_tensor"
            | "torch._utils._rebuild_tensor_v2"
            | "torch._utils._rebuild_tensor_v3" => {
                let [storage, offset, shape, stride, rest @ ..] = &args[..] else {
                    return Err(bad(format!("{function}: too few arguments")));
                };
                let storage = match storage {
                    Value::Ref(at) => match &self.pickle.arena[*at] {
                        Object::Storage(s) => s.clone(),
                        _ => return Err(bad("a tensor without a storage")),
                    },
                    _ => return Err(bad("a tensor without a storage")),
                };
                let dtype = if function.ends_with("_v3") {
                    // requires_grad, backward_hooks, dtype.
                    match rest.get(2) {
                        Some(Value::Global(name)) => dtype_of(name)?,
                        _ => return Err(bad("_rebuild_tensor_v3 without a dtype")),
                    }
                } else {
                    storage
                        .dtype
                        .ok_or_else(|| bad("untyped storage without a dtype"))?
                };
                let spec = TensorSpec {
                    storage,
                    dtype,
                    offset: self.pickle.unsigned(offset)?,
                    shape: self.pickle.sizes(shape)?,
                    stride: self
                        .pickle
                        .sizes(stride)?
                        .into_iter()
                        .map(|s| s as u64)
                        .collect(),
                };
                if spec.shape.len() != spec.stride.len() {
                    return Err(bad("shape and stride of different ranks"));
                }
                Ok(self.alloc(Object::Tensor(spec)))
            }
            // (data, requires_grad, hooks[, state]): a parameter is its data.
            "torch._utils._rebuild_parameter" | "torch._utils._rebuild_parameter_with_state" => {
                self.a_tensor(args.first())
            }
            // (function, class, args, state): a tensor subclass is its tensor.
            "torch._tensor._rebuild_from_type_v2" => {
                let [Value::Global(inner), _, inner_args, ..] = &args[..] else {
                    return Err(bad("_rebuild_from_type_v2: bad arguments"));
                };
                if !inner.starts_with("torch._utils._rebuild_") {
                    return Err(bad(format!("{inner} is not allowed")));
                }
                // The inner function is one of the above, none of which is this one.
                let out = self.call(Value::Global(inner.clone()), inner_args.clone())?;
                self.a_tensor(Some(&out))
            }
            other => Err(bad(format!("{other} is not allowed"))),
        }
    }

    fn a_tensor(&self, value: Option<&Value>) -> Result<Value> {
        match value {
            Some(v @ Value::Ref(at)) if matches!(self.pickle.arena[*at], Object::Tensor(_)) => {
                Ok(v.clone())
            }
            _ => Err(bad("expected a tensor")),
        }
    }

    fn persistent(&mut self, id: Value, ids: &Ids) -> Result<Value> {
        match ids {
            Ids::None => Err(bad("persistent ids are not allowed here")),
            Ids::Tensors(tensors) => {
                // The files of 0.1 write the number as text.
                let key = match id {
                    Value::Int(key) => key,
                    Value::Str(key) => key.parse().map_err(|_| bad("bad tensor id"))?,
                    _ => return Err(bad("bad tensor id")),
                };
                let spec = tensors.get(&key).ok_or_else(|| bad("unknown tensor id"))?;
                Ok(self.alloc(Object::Tensor(spec.clone())))
            }
            Ids::Storages => {
                let [tag, kind, key, _location, numel, rest @ ..] = self.pickle.tuple(&id)? else {
                    return Err(bad("bad storage id"));
                };
                if !matches!(tag, Value::Str(s) if &**s == "storage") {
                    return Err(bad("persistent id that is not a storage"));
                }
                let dtype = match kind {
                    Value::Global(name) => storage_dtype(name)?,
                    _ => return Err(bad("storage without a type")),
                };
                let key: Rc<str> = match key {
                    Value::Str(s) => s.clone(),
                    Value::Int(i) => i.to_string().into(),
                    _ => return Err(bad("bad storage key")),
                };
                let numel = self.pickle.unsigned(numel)?;
                let (key, view) = match rest.first() {
                    None | Some(Value::None) => (key, None),
                    Some(view) => {
                        let [view_key, offset, size] = self.pickle.tuple(view)? else {
                            return Err(bad("bad storage view"));
                        };
                        // The data belongs to the root storage `key`; the view narrows it.
                        let _ = view_key;
                        let offset = self.pickle.unsigned(offset)?;
                        let size = self.pickle.unsigned(size)?;
                        if offset.checked_add(size).is_none_or(|end| end > numel) {
                            return Err(bad("storage view past its storage"));
                        }
                        (key, Some((offset, size)))
                    }
                };
                Ok(self.alloc(Object::Storage(Storage {
                    key,
                    dtype,
                    numel,
                    view,
                })))
            }
        }
    }
}

/// `torch.FloatStorage` and the rest. `None` for the untyped one.
pub(super) fn storage_dtype(name: &str) -> Result<Option<crate::DType>> {
    use crate::DType::*;
    Ok(Some(match name {
        "torch.FloatStorage" => F32,
        "torch.DoubleStorage" => F64,
        "torch.HalfStorage" => F16,
        "torch.BFloat16Storage" => BF16,
        "torch.LongStorage" => I64,
        "torch.IntStorage" => I32,
        "torch.ShortStorage" => I16,
        "torch.CharStorage" => I8,
        "torch.ByteStorage" => U8,
        "torch.BoolStorage" => Bool,
        "torch.UntypedStorage"
        | "torch.storage.UntypedStorage"
        | "torch._UntypedStorage"
        | "torch.storage._UntypedStorage" => return Ok(None),
        other => return Err(bad(format!("unsupported storage {other}"))),
    }))
}

/// The dtype of `_rebuild_tensor_v3`, a global such as `torch.uint16`.
fn dtype_of(name: &str) -> Result<crate::DType> {
    use crate::DType::*;
    Ok(match name {
        "torch.float32" => F32,
        "torch.float64" => F64,
        "torch.float16" => F16,
        "torch.bfloat16" => BF16,
        "torch.int64" => I64,
        "torch.int32" => I32,
        "torch.int16" => I16,
        "torch.int8" => I8,
        "torch.uint8" => U8,
        "torch.bool" => Bool,
        "torch.uint16" => U16,
        "torch.uint32" => U32,
        "torch.uint64" => U64,
        "torch.float8_e4m3fn" => F8E4M3FN,
        "torch.float8_e4m3fnuz" => F8E4M3FNUZ,
        "torch.float8_e5m2" => F8E5M2,
        "torch.float8_e5m2fnuz" => F8E5M2FNUZ,
        other => return Err(bad(format!("unsupported dtype {other}"))),
    })
}

impl Pickle {
    /// Reads one pickle and leaves the input right after it.
    pub fn read<R: Read>(&mut self, input: &mut R, ids: &Ids) -> Result<Value> {
        Machine {
            pickle: self,
            input,
            read: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
            copied: 0,
        }
        .run(ids)
    }

    pub fn tuple(&self, value: &Value) -> Result<&[Value]> {
        match value {
            Value::Ref(at) => match &self.arena[*at] {
                Object::Tuple(items) => Ok(items),
                _ => Err(bad("expected a tuple")),
            },
            _ => Err(bad("expected a tuple")),
        }
    }

    /// The items of a tuple or a list.
    pub fn sequence(&self, value: &Value) -> Result<&[Value]> {
        match value {
            Value::Ref(at) => match &self.arena[*at] {
                Object::Tuple(items) | Object::List(items) => Ok(items),
                _ => Err(bad("expected a sequence")),
            },
            _ => Err(bad("expected a sequence")),
        }
    }

    pub fn unsigned(&self, value: &Value) -> Result<u64> {
        match value {
            Value::Int(i) if *i >= 0 => Ok(*i as u64),
            _ => Err(bad("expected a non-negative integer")),
        }
    }

    fn sizes(&self, value: &Value) -> Result<Vec<usize>> {
        let items = self.sequence(value)?;
        if items.len() > 64 {
            return Err(bad("more than 64 dimensions"));
        }
        items
            .iter()
            .map(|v| usize::try_from(self.unsigned(v)?).map_err(|_| bad("size too large")))
            .collect()
    }

    /// The value of a string key of a dict.
    pub fn field(&self, dict: &Value, key: &str) -> Option<&Value> {
        let Value::Ref(at) = dict else {
            return None;
        };
        let Object::Dict(items) = &self.arena[*at] else {
            return None;
        };
        items
            .iter()
            .rev()
            .find(|(k, _)| matches!(k, Value::Str(s) if &**s == key))
            .map(|(_, v)| v)
    }
}
