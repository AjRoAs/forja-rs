//! A row of a table as a value that serde can deserialize, shared by CSV frames, Parquet and
//! SQLite.

use serde::de::value::{MapDeserializer, SeqDeserializer};
use serde::de::{DeserializeOwned, Deserializer, IntoDeserializer, Visitor};
use serde::forward_to_deserialize_any;

use crate::{Error, Result};

/// One value of a table; a row is a `Map` from column names.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell {
    /// Nothing.
    Null,
    /// A boolean.
    Bool(bool),
    /// A signed integer.
    Int(i64),
    /// An unsigned integer.
    UInt(u64),
    /// A float.
    Float(f64),
    /// A text.
    Text(String),
    /// Bytes that need not be text.
    Bytes(Vec<u8>),
    /// A list.
    List(Vec<Cell>),
    /// Names with their values, in order.
    Map(Vec<(String, Cell)>),
}

/// Builds an item from a cell, matching struct fields with column names; other columns are
/// ignored.
pub fn from_cell<T: DeserializeOwned>(cell: Cell) -> Result<T> {
    T::deserialize(cell)
}

impl Cell {
    /// The same as JSON, where bytes are a list of numbers.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value;
        match self {
            Cell::Null => Value::Null,
            Cell::Bool(b) => (*b).into(),
            Cell::Int(i) => (*i).into(),
            Cell::UInt(u) => (*u).into(),
            Cell::Float(f) => (*f).into(),
            Cell::Text(s) => s.clone().into(),
            Cell::Bytes(b) => b.clone().into(),
            Cell::List(l) => Value::Array(l.iter().map(Cell::to_json).collect()),
            Cell::Map(m) => {
                Value::Object(m.iter().map(|(k, v)| (k.clone(), v.to_json())).collect())
            }
        }
    }

    /// The cell of a JSON value.
    pub fn from_json(value: serde_json::Value) -> Cell {
        use serde_json::Value;
        match value {
            Value::Null => Cell::Null,
            Value::Bool(b) => Cell::Bool(b),
            Value::Number(n) => match (n.as_i64(), n.as_u64()) {
                (Some(i), _) => Cell::Int(i),
                (None, Some(u)) => Cell::UInt(u),
                _ => Cell::Float(n.as_f64().unwrap_or(f64::NAN)),
            },
            Value::String(s) => Cell::Text(s),
            Value::Array(a) => Cell::List(a.into_iter().map(Cell::from_json).collect()),
            Value::Object(o) => Cell::Map(
                o.into_iter()
                    .map(|(k, v)| (k, Cell::from_json(v)))
                    .collect(),
            ),
        }
    }
}

impl serde::de::Error for Error {
    fn custom<T: std::fmt::Display>(message: T) -> Self {
        Error::Format(message.to_string())
    }
}

impl<'de> IntoDeserializer<'de, Error> for Cell {
    type Deserializer = Cell;

    fn into_deserializer(self) -> Cell {
        self
    }
}

impl<'de> Deserializer<'de> for Cell {
    type Error = Error;

    fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value> {
        match self {
            Cell::Null => v.visit_unit(),
            Cell::Bool(b) => v.visit_bool(b),
            Cell::Int(i) => v.visit_i64(i),
            Cell::UInt(u) => v.visit_u64(u),
            Cell::Float(f) => v.visit_f64(f),
            Cell::Text(s) => v.visit_string(s),
            Cell::Bytes(b) => v.visit_byte_buf(b),
            Cell::List(l) => v.visit_seq(SeqDeserializer::new(l.into_iter())),
            Cell::Map(m) => v.visit_map(MapDeserializer::new(m.into_iter())),
        }
    }

    /// SQLite has no booleans: 0 and 1 stand for them.
    fn deserialize_bool<V: Visitor<'de>>(self, v: V) -> Result<V::Value> {
        match self {
            Cell::Int(i @ (0 | 1)) => v.visit_bool(i == 1),
            other => other.deserialize_any(v),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, v: V) -> Result<V::Value> {
        match self {
            Cell::Null => v.visit_none(),
            other => v.visit_some(other),
        }
    }

    fn deserialize_seq<V: Visitor<'de>>(self, v: V) -> Result<V::Value> {
        match self {
            Cell::Bytes(b) => v.visit_seq(SeqDeserializer::new(b.into_iter())),
            other => other.deserialize_any(v),
        }
    }

    fn deserialize_tuple<V: Visitor<'de>>(self, _len: usize, v: V) -> Result<V::Value> {
        self.deserialize_seq(v)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        v: V,
    ) -> Result<V::Value> {
        v.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        v: V,
    ) -> Result<V::Value> {
        match self {
            Cell::Text(s) => v.visit_enum(s.into_deserializer()),
            // The variant's number, as in a class label.
            Cell::Int(i) => match usize::try_from(i).ok().and_then(|i| variants.get(i)) {
                Some(&variant) => v.visit_enum(variant.into_deserializer()),
                None => Err(Error::Format(format!("{i} is not a variant of {name}"))),
            },
            other => other.deserialize_any(v),
        }
    }

    forward_to_deserialize_any! {
        i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf unit
        unit_struct tuple_struct map struct identifier ignored_any
    }
}
