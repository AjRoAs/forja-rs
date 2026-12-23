//! The part of the FlatBuffers format that TensorFlow Lite models need: a writer, and a reader to
//! look at what a compiler returned.
#![cfg_attr(not(feature = "npu"), allow(dead_code))]

/// Position of an object, counted from the end of the file.
#[derive(Clone, Copy)]
pub(crate) struct Off(usize);

/// A field of a table.
pub(crate) enum Field {
    I8(i8),
    I32(i32),
    F32(f32),
    Bool(bool),
    Off(Off),
}

/// Writes a file from its end to its beginning, so every object is written before the ones that
/// point to it. The bytes are kept in that order and reversed once at the end.
#[derive(Default)]
pub(crate) struct Writer {
    rev: Vec<u8>,
}

/// Every alignment used divides it. The file size is a multiple, so a position counted from the end
/// is as aligned as the one counted from the beginning.
const ALIGN: usize = 16;

impl Writer {
    /// Pads so that the position is a multiple of `align` once `next` more bytes are written.
    fn pad(&mut self, align: usize, next: usize) {
        while !(self.rev.len() + next).is_multiple_of(align) {
            self.rev.push(0);
        }
    }

    fn put(&mut self, bytes: &[u8]) {
        self.rev.extend(bytes.iter().rev());
    }

    /// A 32-bit offset to `to`, which is relative to the offset's own position.
    fn point(&mut self, to: Off) {
        let at = self.rev.len() + 4;
        self.put(&((at - to.0) as u32).to_le_bytes());
    }

    /// A vector of `count` elements given as bytes, aligned to `align` bytes.
    pub fn bytes(&mut self, data: &[u8], count: usize, align: usize) -> Off {
        self.pad(align.max(4), data.len());
        self.put(data);
        self.put(&(count as u32).to_le_bytes());
        Off(self.rev.len())
    }

    pub fn i32s(&mut self, v: &[i32]) -> Off {
        self.bytes(bytemuck::cast_slice(v), v.len(), 4)
    }

    pub fn i64s(&mut self, v: &[i64]) -> Off {
        self.bytes(bytemuck::cast_slice(v), v.len(), 8)
    }

    pub fn f32s(&mut self, v: &[f32]) -> Off {
        self.bytes(bytemuck::cast_slice(v), v.len(), 4)
    }

    pub fn offsets(&mut self, v: &[Off]) -> Off {
        self.pad(4, 0);
        for &o in v.iter().rev() {
            self.point(o);
        }
        self.put(&(v.len() as u32).to_le_bytes());
        Off(self.rev.len())
    }

    pub fn string(&mut self, s: &str) -> Off {
        self.pad(4, s.len() + 1);
        self.rev.push(0);
        self.put(s.as_bytes());
        self.put(&(s.len() as u32).to_le_bytes());
        Off(self.rev.len())
    }

    /// A table with `(slot, value)` fields, where the slot is the field's place in the schema.
    pub fn table(&mut self, fields: &[(usize, Field)]) -> Off {
        let start = self.rev.len();
        let slots = fields.iter().map(|f| f.0 + 1).max().unwrap_or(0);
        let mut at = vec![0; slots];
        for (slot, f) in fields {
            match f {
                Field::I8(v) => self.put(&v.to_le_bytes()),
                Field::Bool(v) => self.rev.push(*v as u8),
                Field::I32(v) => {
                    self.pad(4, 0);
                    self.put(&v.to_le_bytes());
                }
                Field::F32(v) => {
                    self.pad(4, 0);
                    self.put(&v.to_le_bytes());
                }
                Field::Off(o) => {
                    self.pad(4, 0);
                    self.point(*o);
                }
            }
            at[*slot] = self.rev.len();
        }
        self.pad(4, 0);
        // The table starts with the distance back to its list of field positions, which goes
        // right before it.
        let size = 4 + 2 * slots;
        self.put(&(size as i32).to_le_bytes());
        let table = self.rev.len();
        for &a in at.iter().rev() {
            let place = if a == 0 { 0 } else { table - a };
            self.put(&(place as u16).to_le_bytes());
        }
        self.put(&((table - start) as u16).to_le_bytes());
        self.put(&(size as u16).to_le_bytes());
        Off(table)
    }

    pub fn finish(mut self, root: Off, identifier: &[u8; 4]) -> Vec<u8> {
        self.pad(ALIGN, 8);
        self.put(identifier);
        self.point(root);
        self.rev.reverse();
        self.rev
    }
}

/// A table inside a file. Reads outside the file, or of missing fields, give `None`.
#[derive(Clone, Copy)]
pub(crate) struct Table<'a> {
    file: &'a [u8],
    at: usize,
}

fn word(file: &[u8], at: usize) -> Option<u32> {
    let b = file.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes(b.try_into().unwrap()))
}

impl<'a> Table<'a> {
    pub fn root(file: &'a [u8], identifier: &[u8; 4]) -> Option<Table<'a>> {
        (file.get(4..8)? == identifier).then_some(())?;
        let at = word(file, 0)? as usize;
        Some(Table { file, at })
    }

    fn field(&self, slot: usize) -> Option<usize> {
        let half = |at: usize| {
            let b = self.file.get(at..at.checked_add(2)?)?;
            Some(u16::from_le_bytes(b.try_into().unwrap()) as usize)
        };
        let back = word(self.file, self.at)? as i32;
        let list = usize::try_from(self.at as i64 - back as i64).ok()?;
        let entry = 4 + 2 * slot;
        if entry + 2 > half(list)? {
            return None;
        }
        match half(list + entry)? {
            0 => None,
            place => Some(self.at + place),
        }
    }

    pub fn u32(&self, slot: usize) -> Option<u32> {
        word(self.file, self.field(slot)?)
    }

    fn follow(&self, at: usize) -> Option<usize> {
        at.checked_add(word(self.file, at)? as usize)
    }

    /// The bytes of a string or byte vector.
    pub fn bytes(&self, slot: usize) -> Option<&'a [u8]> {
        let v = self.follow(self.field(slot)?)?;
        let len = word(self.file, v)? as usize;
        self.file.get(v + 4..(v + 4).checked_add(len)?)
    }

    pub fn tables(&self, slot: usize) -> Option<Vec<Table<'a>>> {
        let v = self.follow(self.field(slot)?)?;
        let len = word(self.file, v)? as usize;
        self.file
            .get(v + 4..(v + 4).checked_add(len.checked_mul(4)?)?)?;
        (0..len)
            .map(|i| {
                Some(Table {
                    file: self.file,
                    at: self.follow(v + 4 + 4 * i)?,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_reads_back() {
        let mut w = Writer::default();
        let name = w.string("edge");
        let child = w.table(&[(1, Field::Off(name)), (3, Field::I32(-7))]);
        let empty = w.table(&[]);
        let list = w.offsets(&[child, empty]);
        let data = w.bytes(&[1, 2, 3], 3, 16);
        let longs = w.i64s(&[-1]);
        let root = w.table(&[
            (0, Field::I8(5)),
            (2, Field::Off(list)),
            (4, Field::Off(data)),
            (5, Field::Off(longs)),
            (6, Field::Bool(true)),
            (7, Field::F32(0.5)),
        ]);
        let file = w.finish(root, b"TEST");
        assert!(file.len().is_multiple_of(ALIGN));
        assert!(Table::root(&file, b"ELSE").is_none());
        let t = Table::root(&file, b"TEST").unwrap();
        assert_eq!(t.u32(7), Some(0.5f32.to_bits()));
        assert_eq!((t.u32(1), t.u32(99)), (None, None));
        let kids = t.tables(2).unwrap();
        assert_eq!(kids.len(), 2);
        assert_eq!(kids[0].bytes(1), Some(&b"edge"[..]));
        assert_eq!(kids[0].u32(3), Some(-7i32 as u32));
        assert_eq!(kids[1].u32(0), None);
        let bytes = t.bytes(4).unwrap();
        assert_eq!(bytes, [1, 2, 3]);
        // Alignment holds from the start of the file.
        let place = |slot: usize| t.follow(t.field(slot).unwrap()).unwrap() + 4;
        assert_eq!((place(4) % 16, place(5) % 8), (0, 0));
        // Any cut of the file is refused or read in part, never a panic.
        for cut in 0..file.len() {
            if let Some(t) = Table::root(&file[..cut], b"TEST") {
                let _ = (t.u32(7), t.bytes(4), t.tables(2).map(|k| k[0].bytes(1)));
            }
        }
    }
}
