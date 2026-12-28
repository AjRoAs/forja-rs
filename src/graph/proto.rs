//! The protobuf wire format, only as far as ONNX and SentencePiece files need: varints, fixed 32 and 64-bit
//! values and length-delimited fields. Unknown fields are skipped. [`Message`] writes what ONNX files need.

use crate::{Error, Result};

/// One field of a message.
#[derive(Clone, Copy)]
pub enum Field<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

impl<'a> Field<'a> {
    pub fn int(self) -> i64 {
        match self {
            Field::Varint(v) | Field::Fixed64(v) => v as i64,
            Field::Fixed32(v) => v as i64,
            Field::Bytes(_) => 0,
        }
    }
    pub fn float(self) -> f32 {
        match self {
            Field::Fixed32(v) => f32::from_bits(v),
            Field::Fixed64(v) => f64::from_bits(v) as f32,
            _ => 0.0,
        }
    }
    pub fn bytes(self) -> &'a [u8] {
        match self {
            Field::Bytes(b) => b,
            _ => &[],
        }
    }
    pub fn string(self) -> String {
        String::from_utf8_lossy(self.bytes()).into_owned()
    }
    /// A repeated integer field, packed or not.
    pub fn ints(self, out: &mut Vec<i64>) -> Result<()> {
        match self {
            Field::Bytes(mut b) => {
                while !b.is_empty() {
                    out.push(varint(&mut b)? as i64);
                }
            }
            f => out.push(f.int()),
        }
        Ok(())
    }
    /// A repeated `float` field, packed or not.
    pub fn floats(self, out: &mut Vec<f32>) {
        match self {
            Field::Bytes(b) => {
                out.extend(b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)))
            }
            f => out.push(f.float()),
        }
    }
    /// A repeated `double` field, packed or not.
    pub fn doubles(self, out: &mut Vec<f32>) {
        match self {
            Field::Bytes(b) => out.extend(
                b.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_le_bytes(c) as f32),
            ),
            f => out.push(f.float()),
        }
    }
}

fn bad() -> Error {
    Error::Format("truncated protobuf message".into())
}

fn varint(b: &mut &[u8]) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = b.split_first().ok_or_else(bad)?;
        *b = rest;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte < 0x80 {
            return Ok(v);
        }
    }
    Err(Error::Format("protobuf varint over 64 bits".into()))
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    if b.len() < n {
        return Err(bad());
    }
    let (head, rest) = b.split_at(n);
    *b = rest;
    Ok(head)
}

/// Calls `f` with the number and value of every field of `msg`, in file order.
pub fn fields<'a>(
    mut msg: &'a [u8],
    mut f: impl FnMut(u32, Field<'a>) -> Result<()>,
) -> Result<()> {
    while !msg.is_empty() {
        let key = varint(&mut msg)?;
        let (number, wire) = ((key >> 3) as u32, key & 7);
        let field = match wire {
            0 => Field::Varint(varint(&mut msg)?),
            1 => Field::Fixed64(u64::from_le_bytes(take(&mut msg, 8)?.try_into().unwrap())),
            2 => {
                let n = varint(&mut msg)? as usize;
                Field::Bytes(take(&mut msg, n)?)
            }
            5 => Field::Fixed32(u32::from_le_bytes(take(&mut msg, 4)?.try_into().unwrap())),
            w => {
                return Err(Error::Format(format!(
                    "protobuf wire type {w} is not supported"
                )));
            }
        };
        f(number, field)?;
    }
    Ok(())
}

/// A message being written, field by field.
#[derive(Default)]
pub struct Message(pub Vec<u8>);

impl Message {
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }
    pub fn int(&mut self, number: u32, v: i64) {
        self.varint((number as u64) << 3);
        self.varint(v as u64);
    }
    pub fn float(&mut self, number: u32, v: f32) {
        self.varint((number as u64) << 3 | 5);
        self.0.extend(v.to_le_bytes());
    }
    pub fn bytes(&mut self, number: u32, v: &[u8]) {
        self.varint((number as u64) << 3 | 2);
        self.varint(v.len() as u64);
        self.0.extend(v);
    }
    pub fn string(&mut self, number: u32, v: &str) {
        self.bytes(number, v.as_bytes());
    }
    pub fn message(&mut self, number: u32, v: Message) {
        self.bytes(number, &v.0);
    }
    /// A repeated integer field, packed.
    pub fn ints(&mut self, number: u32, v: impl IntoIterator<Item = i64>) {
        let mut packed = Message::default();
        v.into_iter().for_each(|x| packed.varint(x as u64));
        self.message(number, packed);
    }
    /// A repeated `float` field, packed.
    pub fn floats(&mut self, number: u32, v: &[f32]) {
        let packed: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.bytes(number, &packed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_every_wire_type() {
        // 1: varint 300, 2: "hi", 3: fixed32 1.5, 4: packed varints [1, 2, 150], 5: fixed64 7
        let mut msg = vec![0x08, 0xac, 0x02, 0x12, 2, b'h', b'i', 0x1d];
        msg.extend(1.5f32.to_le_bytes());
        msg.extend([0x22, 4, 1, 2, 0x96, 0x01, 0x29]);
        msg.extend(7u64.to_le_bytes());
        let mut seen = Vec::new();
        fields(&msg, |n, f| {
            match n {
                1 => assert_eq!(f.int(), 300),
                2 => assert_eq!(f.string(), "hi"),
                3 => assert_eq!(f.float(), 1.5),
                4 => {
                    let mut v = Vec::new();
                    f.ints(&mut v)?;
                    assert_eq!(v, [1, 2, 150]);
                }
                5 => assert_eq!(f.int(), 7),
                _ => unreachable!(),
            }
            seen.push(n);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [1, 2, 3, 4, 5]);
        let mut same = Message::default();
        same.int(1, 300);
        same.string(2, "hi");
        same.float(3, 1.5);
        same.ints(4, [1, 2, 150]);
        assert_eq!(same.0, msg[..msg.len() - 9]);
        // Negative numbers take ten bytes, as in any protobuf.
        let mut minus = Message::default();
        minus.int(1, -1);
        assert_eq!(minus.0.len(), 11);
        let check = |_, f: Field| {
            assert_eq!(f.int(), -1);
            Ok(())
        };
        fields(&minus.0, check).unwrap();
        assert!(fields(&msg[..msg.len() - 1], |_, _| Ok(())).is_err());
    }
}
