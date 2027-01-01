//! How values travel: integers in groups of 7 bits, lists after their length, the rest as in memory.
//! Reading never trusts a length: it takes memory only for bytes that have arrived.

use forja::backend::{
    Accumulate, Aggregate, Attention, Bent, Binary, Cell, Conv, Convolution, Curve, Delta, Fold, MatMul, NormKind, Pair,
    Pass, Recurrence, Reduce, Relation, Rotary, RowAttention, Scan, Selective, Sequence, Small, Sort, Statistic, Taps, Unary, View, Windows,
};
use forja::{DType, Error, Result};

pub fn malformed() -> Error {
    Error::Format("a message of the remote protocol that makes no sense".into())
}

/// What is left of a message.
pub struct Input<'a>(pub &'a [u8]);

impl<'a> Input<'a> {
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n).ok_or_else(malformed)?;
        self.0 = rest;
        Ok(head)
    }
}

pub trait Wire: Sized {
    fn put(&self, to: &mut Vec<u8>);
    fn take(from: &mut Input) -> Result<Self>;
}

impl Wire for u8 {
    fn put(&self, to: &mut Vec<u8>) {
        to.push(*self);
    }
    fn take(from: &mut Input) -> Result<Self> {
        Ok(from.bytes(1)?[0])
    }
}

impl Wire for bool {
    fn put(&self, to: &mut Vec<u8>) {
        to.push(*self as u8);
    }
    fn take(from: &mut Input) -> Result<Self> {
        match u8::take(from)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(malformed()),
        }
    }
}

impl Wire for u64 {
    fn put(&self, to: &mut Vec<u8>) {
        let mut v = *self;
        while v >= 128 {
            to.push(v as u8 | 128);
            v >>= 7;
        }
        to.push(v as u8);
    }
    fn take(from: &mut Input) -> Result<Self> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = u8::take(from)?;
            let part = u64::from(b & 127);
            if part << shift >> shift != part {
                break;
            }
            v |= part << shift;
            if b < 128 {
                return Ok(v);
            }
        }
        Err(malformed())
    }
}

macro_rules! narrower {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            fn put(&self, to: &mut Vec<u8>) {
                (*self as u64).put(to);
            }
            fn take(from: &mut Input) -> Result<Self> {
                <$t>::try_from(u64::take(from)?).map_err(|_| malformed())
            }
        }
    )*};
}
narrower!(u32, usize);

impl Wire for f32 {
    fn put(&self, to: &mut Vec<u8>) {
        to.extend(self.to_bits().to_le_bytes());
    }
    fn take(from: &mut Input) -> Result<Self> {
        let bytes = from.bytes(4)?.try_into().expect("4 bytes");
        Ok(f32::from_bits(u32::from_le_bytes(bytes)))
    }
}

impl Wire for String {
    fn put(&self, to: &mut Vec<u8>) {
        self.len().put(to);
        to.extend(self.as_bytes());
    }
    fn take(from: &mut Input) -> Result<Self> {
        let len = usize::take(from)?;
        let text = std::str::from_utf8(from.bytes(len)?).map_err(|_| malformed())?;
        Ok(text.into())
    }
}

impl<T: Wire> Wire for Vec<T> {
    fn put(&self, to: &mut Vec<u8>) {
        self.len().put(to);
        self.iter().for_each(|v| v.put(to));
    }
    fn take(from: &mut Input) -> Result<Self> {
        // Collecting with errors reserves nothing ahead.
        (0..usize::take(from)?).map(|_| T::take(from)).collect()
    }
}

impl<T: Wire> Wire for Option<T> {
    fn put(&self, to: &mut Vec<u8>) {
        self.is_some().put(to);
        if let Some(v) = self {
            v.put(to);
        }
    }
    fn take(from: &mut Input) -> Result<Self> {
        bool::take(from)?.then(|| T::take(from)).transpose()
    }
}

impl<A: Wire, B: Wire> Wire for (A, B) {
    fn put(&self, to: &mut Vec<u8>) {
        self.0.put(to);
        self.1.put(to);
    }
    fn take(from: &mut Input) -> Result<Self> {
        Ok((A::take(from)?, B::take(from)?))
    }
}

impl<T: Wire, const N: usize> Wire for [T; N] {
    fn put(&self, to: &mut Vec<u8>) {
        self.iter().for_each(|v| v.put(to));
    }
    fn take(from: &mut Input) -> Result<Self> {
        let all: Vec<T> = (0..N).map(|_| T::take(from)).collect::<Result<_>>()?;
        all.try_into().map_err(|_| malformed())
    }
}

/// The words of a tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct Words(pub Vec<u32>);

impl Wire for Words {
    fn put(&self, to: &mut Vec<u8>) {
        put_words(&self.0, to);
    }
    fn take(from: &mut Input) -> Result<Self> {
        let bytes = usize::take(from)?.checked_mul(4).ok_or_else(malformed)?;
        Ok(Words(bytemuck::pod_collect_to_vec(from.bytes(bytes)?)))
    }
}

pub fn put_words(words: &[u32], to: &mut Vec<u8>) {
    words.len().put(to);
    to.extend_from_slice(bytemuck::cast_slice(words));
}

impl Wire for DType {
    fn put(&self, to: &mut Vec<u8>) {
        let at = DType::ALL.iter().position(|t| t == self);
        to.push(at.expect("every type is in the list") as u8);
    }
    fn take(from: &mut Input) -> Result<Self> {
        let at = u8::take(from)? as usize;
        DType::ALL.get(at).copied().ok_or_else(malformed)
    }
}

/// The position in a list.
macro_rules! listed {
    ($($name:ident)*) => {$(
        impl Wire for $name {
            fn put(&self, to: &mut Vec<u8>) {
                to.push(*self as u8);
            }
            fn take(from: &mut Input) -> Result<Self> {
                let at = u8::take(from)? as usize;
                $name::ALL.get(at).copied().ok_or_else(malformed)
            }
        }
    )*};
}
listed!(Curve Pair Relation);

/// Fields one after another.
macro_rules! structs {
    ($($name:ident { $($field:ident),* })*) => {$(
        impl Wire for $name {
            fn put(&self, to: &mut Vec<u8>) {
                $(self.$field.put(to);)*
            }
            fn take(from: &mut Input) -> Result<Self> {
                Ok($name { $($field: Wire::take(from)?),* })
            }
        }
    )*};
}
structs! {
    View { offset, sizes, strides }
    Bent { curve, k }
    MatMul { batch, m, k, n, ta, tb }
    Windows { n, c, h, w, kh, kw, stride }
    Fold { n, c, size, kernel, stride, dilation }
    Sequence { batch, time, hidden, reverse, dirs }
    Recurrence { cell, batch, time, hidden, reverse, dirs, keep }
    Conv { n, c, h, w, out, kh, kw, stride, padding }
    Convolution { n, c, out, groups, size, kernel, stride, dilation, padding }
    Taps { input, first, taps, weights }
    Attention { batch, heads, kv_heads, tq, tk, room, d, causal, scale, dtype, half }
    Rotary { outer, time, d, dims, interleaved }
    Delta { heads, time, dk, dv }
    Selective { batch, time, dim, n }
    RowAttention { heads, kv_heads, n, room, d, scale, dtype }
    Scan { ty, op, outer, n, inner, exclusive, reverse }
    Sort { ty, lines, n, first, count, descending }
    Aggregate { op, from, to, outer, n, inner, by, both }
}

/// A number for each variant, with what it carries.
macro_rules! enums {
    ($($name:ident { $($code:literal $variant:ident $(($value:ident))?),* $(,)? })*) => {$(
        impl Wire for $name {
            fn put(&self, to: &mut Vec<u8>) {
                match self {
                    $($name::$variant $(($value))? => {
                        to.push($code);
                        $($value.put(to);)?
                    })*
                }
            }
            fn take(from: &mut Input) -> Result<Self> {
                Ok(match u8::take(from)? {
                    $($code => $name::$variant $(({
                        let $value = Wire::take(from)?;
                        $value
                    }))?,)*
                    _ => return Err(malformed()),
                })
            }
        }
    )*};
}
enums! {
    Unary {
        0 Neg, 1 Exp, 2 Ln, 3 Sqrt, 4 Abs, 5 Tanh, 6 Sigmoid, 7 Relu, 8 Step, 9 Gelu, 10 GeluGrad,
        11 AddScalar(c), 12 MulScalar(c), 13 PowScalar(c), 14 Sin, 15 Cos, 16 Erf, 17 Erfc, 18 Floor,
    }
    Binary {
        0 Add, 1 Sub, 2 Mul, 3 Div, 4 Eq, 5 Lt, 6 Le, 7 Max, 8 Min, 9 Pow, 10 Keep, 11 Atan2, 12 Rem,
        13 And, 14 Or, 15 Xor, 16 Shl, 17 Shr,
        18 Quotient, 19 Modulo,
    }
    Reduce { 0 Sum, 1 Max, 2 Min, 3 Prod }
    Pass { 0 Forward, 1 InputGrad, 2 WeightGrad }
    Accumulate { 0 Sum, 1 Prod, 2 LogSumExp }
    Cell { 0 Tanh, 1 Gru, 2 Lstm }
    Small { 0 Unary(op), 1 Curve(c), 2 Binary(op) }
    Statistic {
        0 Sum, 1 Max, 2 Min, 3 Prod, 4 Norm1, 5 Norm2, 6 NormP, 7 Var, 8 LogSumExp, 9 NanMax, 10 NanMin,
        11 ArgMax, 12 ArgMin, 13 Any, 14 All,
    }
    NormKind { 0 Layer, 1 Rms, 2 Softmax, 3 LogSoftmax, 4 Unit }
}

/// An enum of messages, written as a number and the fields in order.
macro_rules! messages {
    ($(#[$meta:meta])* pub enum $name:ident { $(
        $(#[$about:meta])* $code:literal $variant:ident { $($field:ident: $ty:ty),* $(,)? }
    )* }) => {
        $(#[$meta])*
        pub enum $name { $($(#[$about])* $variant { $($field: $ty),* }),* }

        #[allow(dead_code)]
        impl $name {
            /// The names of the messages, with the number that each one begins with.
            pub const NAMES: &'static [(u8, &'static str)] = &[$(($code, stringify!($variant))),*];
            /// The number that it begins with.
            pub fn code(&self) -> u8 {
                match self { $($name::$variant { .. } => $code),* }
            }
        }

        impl $crate::wire::Wire for $name {
            fn put(&self, to: &mut Vec<u8>) {
                match self {
                    $($name::$variant { $($field),* } => {
                        to.push($code);
                        $($crate::wire::Wire::put($field, to);)*
                    })*
                }
            }
            fn take(from: &mut $crate::wire::Input) -> forja::Result<Self> {
                Ok(match <u8 as $crate::wire::Wire>::take(from)? {
                    $($code => $name::$variant { $($field: $crate::wire::Wire::take(from)?),* },)*
                    _ => return Err($crate::wire::malformed()),
                })
            }
        }
    };
}
pub(crate) use messages;

#[cfg(test)]
mod tests {
    use super::*;

    fn round<T: Wire + PartialEq + std::fmt::Debug>(v: T) {
        let mut bytes = Vec::new();
        v.put(&mut bytes);
        let mut input = Input(&bytes);
        assert_eq!(T::take(&mut input).unwrap(), v);
        assert!(input.0.is_empty());
        for end in 0..bytes.len() {
            assert!(
                T::take(&mut Input(&bytes[..end])).is_err(),
                "{v:?} cut at {end}"
            );
        }
    }

    #[test]
    fn values_come_back() {
        for v in [
            0,
            1,
            127,
            128,
            300,
            u64::from(u32::MAX),
            u64::MAX - 1,
            u64::MAX,
        ] {
            round(v);
        }
        round(vec![usize::MAX, 0]);
        round(Some(String::from("ñ")));
        round(Words(vec![1, u32::MAX, 0]));
        round([1.5f32, -0.0, f32::INFINITY]);
        DType::ALL.into_iter().for_each(round);
        round(Unary::PowScalar(2.5));
        round(Binary::Shr);
        round(Fold {
            n: 1,
            c: 2,
            size: [3, 4, 5],
            kernel: [1, 2, 3],
            stride: [1, 1, 2],
            dilation: [1, 2, 1],
        });
    }

    #[test]
    fn lengths_that_lie_are_errors() {
        // A list of 2^60 elements in a few bytes.
        let mut bytes = Vec::new();
        (1u64 << 60).put(&mut bytes);
        bytes.extend([1, 2, 3]);
        assert!(Vec::<u8>::take(&mut Input(&bytes)).is_err());
        assert!(Words::take(&mut Input(&bytes)).is_err());
        assert!(String::take(&mut Input(&bytes)).is_err());
        // More bits than fit, and a number that never ends.
        assert!(
            u64::take(&mut Input(&[
                255, 255, 255, 255, 255, 255, 255, 255, 255, 2
            ]))
            .is_err()
        );
        assert!(u64::take(&mut Input(&[128; 20])).is_err());
        assert!(u32::take(&mut Input(&[255, 255, 255, 255, 31])).is_err());
        assert!(bool::take(&mut Input(&[2])).is_err());
        assert!(DType::take(&mut Input(&[200])).is_err());
    }
}
