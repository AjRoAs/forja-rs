//! Model configurations kept as JSON, through the [`config!`](crate::config) macro.

use std::prelude::v1::*;
use super::{Activation, Init};
use crate::{Error, Result};
use serde_json::{Value, json};

/// A type a field of a [`config!`](crate::config) struct can have.
pub trait ConfigValue: Sized {
    /// The value as JSON.
    fn to_value(&self) -> Value;
    /// Reads what [`ConfigValue::to_value`] wrote. An error if it is of another type.
    fn from_value(value: &Value) -> Result<Self>;
}

fn wrong(value: &Value, what: &str) -> Error {
    Error::Format(format!("{value} is not {what}"))
}

macro_rules! integers {
    ($($t:ty),+) => {$(
        impl ConfigValue for $t {
            fn to_value(&self) -> Value {
                json!(self)
            }
            fn from_value(v: &Value) -> Result<Self> {
                v.as_i64()
                    .and_then(|n| <$t>::try_from(n).ok())
                    .or_else(|| v.as_u64().and_then(|n| <$t>::try_from(n).ok()))
                    .ok_or_else(|| wrong(v, stringify!($t)))
            }
        }
    )+};
}
integers!(usize, u32, u64, i32, i64);

impl ConfigValue for f32 {
    fn to_value(&self) -> Value {
        // The shortest decimal that reads back as this `f32`, not the digits of its `f64`.
        self.to_string()
            .parse::<f64>()
            .map_or(Value::Null, |x| json!(x))
    }
    fn from_value(v: &Value) -> Result<Self> {
        v.as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| wrong(v, "a number"))
    }
}

impl ConfigValue for f64 {
    fn to_value(&self) -> Value {
        json!(self)
    }
    fn from_value(v: &Value) -> Result<Self> {
        v.as_f64().ok_or_else(|| wrong(v, "a number"))
    }
}

impl ConfigValue for bool {
    fn to_value(&self) -> Value {
        json!(self)
    }
    fn from_value(v: &Value) -> Result<Self> {
        v.as_bool().ok_or_else(|| wrong(v, "true or false"))
    }
}

impl ConfigValue for String {
    fn to_value(&self) -> Value {
        json!(self)
    }
    fn from_value(v: &Value) -> Result<Self> {
        v.as_str()
            .map(str::to_string)
            .ok_or_else(|| wrong(v, "a text"))
    }
}

impl<T: ConfigValue> ConfigValue for Option<T> {
    fn to_value(&self) -> Value {
        self.as_ref().map_or(Value::Null, T::to_value)
    }
    fn from_value(v: &Value) -> Result<Self> {
        if v.is_null() {
            return Ok(None);
        }
        T::from_value(v).map(Some)
    }
}

impl<T: ConfigValue> ConfigValue for Vec<T> {
    fn to_value(&self) -> Value {
        Value::Array(self.iter().map(T::to_value).collect())
    }
    fn from_value(v: &Value) -> Result<Self> {
        let list = v.as_array().ok_or_else(|| wrong(v, "a list"))?;
        list.iter().map(T::from_value).collect()
    }
}

/// Writes an enum as `"Name"` or `{"Name": {"field": number, ..}}`.
macro_rules! variants {
    (
        $type:ident;
        unit: $($unit:ident),*;
        one: $($one:ident($kind:ty)),*;
        named: $($named:ident { $($field:ident : $ftype:ty),+ }),*
    ) => {
        impl ConfigValue for $type {
            fn to_value(&self) -> Value {
                match *self {
                    $($type::$unit => json!(stringify!($unit)),)*
                    $($type::$one(x) => json!({ stringify!($one): x.to_value() }),)*
                    $($type::$named { $($field),+ } => json!({
                        stringify!($named): { $(stringify!($field): $field.to_value()),+ }
                    }),)*
                }
            }
            fn from_value(v: &Value) -> Result<Self> {
                let what = concat!("a ", stringify!($type));
                if let Some(name) = v.as_str() {
                    return match name {
                        $(stringify!($unit) => Ok($type::$unit),)*
                        _ => Err(wrong(v, what)),
                    };
                }
                let (name, body) = v
                    .as_object()
                    .filter(|o| o.len() == 1)
                    .and_then(|o| o.iter().next())
                    .ok_or_else(|| wrong(v, what))?;
                match name.as_str() {
                    $(stringify!($one) => Ok($type::$one(<$kind>::from_value(body)?)),)*
                    $(stringify!($named) => Ok($type::$named {
                        $($field: <$ftype>::from_value(&body[stringify!($field)])?),+
                    }),)*
                    _ => Err(wrong(v, what)),
                }
            }
        }
    };
}

variants!(
    Activation;
    unit: Identity, Relu, Relu6, Selu, Gelu, GeluTanh, Silu, Mish, Sigmoid, Tanh, HardSwish,
        Softsign, LogSigmoid, Tanhshrink;
    one: LeakyRelu(f32), Elu(f32), Celu(f32), HardShrink(f32), SoftShrink(f32),
        ThresholdedRelu(f32), Softmax(isize_as), LogSoftmax(isize_as), Glu(isize_as);
    named: HardTanh { min: f32, max: f32 }, HardSigmoid { alpha: f32, beta: f32 },
        Softplus { beta: f32, threshold: f32 }, Shrink { lambda: f32, bias: f32 },
        Threshold { threshold: f32, value: f32 }
);

/// The type of the axes in [`Activation`].
#[allow(non_camel_case_types)]
type isize_as = isize;

impl ConfigValue for isize {
    fn to_value(&self) -> Value {
        json!(self)
    }
    fn from_value(v: &Value) -> Result<Self> {
        v.as_i64()
            .and_then(|n| isize::try_from(n).ok())
            .ok_or_else(|| wrong(v, "an axis"))
    }
}

variants!(
    Init;
    unit: Zeros, Ones;
    one: Constant(f32);
    named: Uniform { min: f32, max: f32 }, Normal { mean: f32, std: f32 },
        TruncatedNormal { mean: f32, std: f32, min: f32, max: f32 },
        KaimingUniform { gain: f32, fan_out_only: bool },
        KaimingNormal { gain: f32, fan_out_only: bool }, XavierUniform { gain: f32 },
        XavierNormal { gain: f32 }, Orthogonal { gain: f32 }
);

/// The value of the field `name` of the object `v`, or `default` if it is not there.
#[doc(hidden)]
pub fn config_field<T: ConfigValue>(v: &Value, name: &str, default: Option<T>) -> Result<T> {
    match v.get(name) {
        Some(x) => {
            T::from_value(x).map_err(|e| Error::Format(format!("configuration field {name}: {e}")))
        }
        None => default.ok_or_else(|| Error::Format(format!("configuration without {name}"))),
    }
}

/// An object whose keys are all among `known`: a misspelt field is an error, not a default.
#[doc(hidden)]
pub fn config_object(v: &Value, known: &[&str]) -> Result<()> {
    let object = v.as_object().ok_or_else(|| wrong(v, "an object"))?;
    match object.keys().find(|k| !known.contains(&k.as_str())) {
        Some(k) => Err(Error::Format(format!("unknown configuration field {k}"))),
        None => Ok(()),
    }
}

/// A struct of settings that saves to and loads from JSON. Fields with `= value` may be left out
/// of the file; `new` takes the others, in their order.
///
/// ```
/// forja::config! {
///     pub struct MlpConfig {
///         pub hidden: usize,
///         pub dropout: f32 = 0.1,
///     }
/// }
/// let c = MlpConfig::new(128);
/// assert_eq!(MlpConfig::from_json(&c.to_json()).unwrap(), c);
/// assert_eq!(MlpConfig::from_json(r#"{"hidden": 128}"#).unwrap().dropout, 0.1);
/// assert!(MlpConfig::from_json(r#"{"hiden": 128}"#).is_err());
/// ```
#[macro_export]
macro_rules! config {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $($(#[$fmeta:meta])* $fvis:vis $field:ident : $type:ty $(= $default:expr)?),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq)]
        $vis struct $name {
            $($(#[$fmeta])* $fvis $field: $type,)+
        }

        impl $name {
            $crate::config!(@new [] [] $($field : $type $(= $default)?,)+);

            /// The settings as an indented JSON object.
            #[allow(dead_code)]
            pub fn to_json(&self) -> String {
                format!("{:#}", $crate::nn::ConfigValue::to_value(self))
            }

            /// Reads what `to_json` wrote. Fields with a default may be missing.
            #[allow(dead_code)]
            pub fn from_json(text: &str) -> $crate::Result<Self> {
                let value = $crate::nn::parse_json(text)?;
                <Self as $crate::nn::ConfigValue>::from_value(&value)
            }

            $crate::__config_files!();
        }

        impl $crate::nn::ConfigValue for $name {
            fn to_value(&self) -> $crate::nn::JsonValue {
                let mut map = $crate::nn::JsonMap::new();
                $(map.insert(
                    stringify!($field).to_string(),
                    $crate::nn::ConfigValue::to_value(&self.$field),
                );)+
                $crate::nn::JsonValue::Object(map)
            }

            fn from_value(v: &$crate::nn::JsonValue) -> $crate::Result<Self> {
                $crate::nn::config_object(v, &[$(stringify!($field)),+])?;
                Ok($name {
                    $($field: $crate::nn::config_field(
                        v,
                        stringify!($field),
                        $crate::config!(@default $($default)?),
                    )?,)+
                })
            }
        }
    };
    (@default) => { None };
    (@default $default:expr) => { Some($default) };
    // Sorts the fields into the arguments of `new` and the initializers.
    (@new [$($arg:ident : $atype:ty,)*] [$($init:tt)*]) => {
        /// The settings without a default as arguments, the rest at their defaults.
        #[allow(dead_code, clippy::too_many_arguments)]
        pub fn new($($arg: $atype),*) -> Self {
            Self { $($init)* }
        }
    };
    (@new [$($args:tt)*] [$($init:tt)*] $field:ident : $type:ty = $default:expr, $($rest:tt)*) => {
        $crate::config!(@new [$($args)*] [$($init)* $field: $default,] $($rest)*);
    };
    (@new [$($args:tt)*] [$($init:tt)*] $field:ident : $type:ty, $($rest:tt)*) => {
        $crate::config!(@new [$($args)* $field: $type,] [$($init)* $field,] $($rest)*);
    };
}

/// The methods of [`config!`](crate::config) that use files. A macro, because the features of forja
/// are not those of the crate that calls the other one.
#[cfg(feature = "std")]
#[doc(hidden)]
#[macro_export]
macro_rules! __config_files {
    () => {
        /// Writes the configuration to a JSON file.
        #[allow(dead_code)]
        pub fn save(&self, path: impl AsRef<std::path::Path>) -> $crate::Result<()> {
            Ok(std::fs::write(path, self.to_json())?)
        }

        /// Reads the configuration from a JSON file.
        #[allow(dead_code)]
        pub fn load(path: impl AsRef<std::path::Path>) -> $crate::Result<Self> {
            Self::from_json(&std::fs::read_to_string(path)?)
        }
    };
}
#[cfg(not(feature = "std"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __config_files {
    () => {};
}

/// Reads the text of a configuration.
#[doc(hidden)]
pub fn parse_json(text: &str) -> Result<Value> {
    serde_json::from_str(text).map_err(|e| Error::Format(format!("configuration: {e}")))
}
