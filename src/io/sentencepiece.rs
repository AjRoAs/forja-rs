//! `tokenizer.model`, the file of SentencePiece: a protobuf `ModelProto`. Only the pieces are read,
//! with the scores that `tokenizer.json` does not have.

use super::format_err;
use crate::Result;
use crate::graph::proto::fields;
use std::path::Path;
use std::prelude::v1::*;

/// What a piece is, with the numbers of SentencePiece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    /// Text.
    Normal = 1,
    /// What stands for text that no piece covers.
    Unknown = 2,
    /// A mark such as the end of a text, which never comes from the text itself.
    Control = 3,
    /// Text that is always one piece.
    UserDefined = 4,
    /// A place in the list without a use.
    Unused = 5,
    /// `<0x0A>`: a byte that no other piece covers.
    Byte = 6,
}

/// One entry of the vocabulary.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    /// The text, with `▁` for a space.
    pub text: String,
    /// The pieces with the highest score are joined first.
    pub score: f32,
    /// What kind of entry it is.
    pub kind: PieceKind,
}

/// The pieces of a `tokenizer.model`, by their ids.
pub fn sentence_pieces(path: impl AsRef<Path>) -> Result<Vec<Piece>> {
    parse(&std::fs::read(path)?)
}

fn parse(file: &[u8]) -> Result<Vec<Piece>> {
    let mut pieces = Vec::new();
    fields(file, |number, field| {
        if number != 1 {
            return Ok(());
        }
        // The defaults of the format.
        let mut piece = Piece { text: String::new(), score: 0.0, kind: PieceKind::Normal };
        fields(field.bytes(), |number, field| {
            match number {
                1 => {
                    let text = std::str::from_utf8(field.bytes());
                    piece.text = text.map_err(|e| format_err(format!("piece {}: {e}", pieces.len())))?.into();
                }
                2 => piece.score = field.float(),
                3 => {
                    piece.kind = match field.int() {
                        1 => PieceKind::Normal,
                        2 => PieceKind::Unknown,
                        3 => PieceKind::Control,
                        4 => PieceKind::UserDefined,
                        5 => PieceKind::Unused,
                        6 => PieceKind::Byte,
                        other => return Err(format_err(format!("piece {} of type {other}", pieces.len()))),
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        pieces.push(piece);
        Ok(())
    })?;
    if pieces.is_empty() {
        return Err(format_err("not a model of SentencePiece: it has no pieces"));
    }
    Ok(pieces)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(number: u8, body: &[u8]) -> Vec<u8> {
        [&[number << 3 | 2, body.len() as u8], body].concat()
    }

    #[test]
    fn pieces_have_text_score_and_kind() {
        let score = |v: f32| [&[2 << 3 | 5][..], &v.to_le_bytes()].concat();
        let unknown = [field(1, b"<unk>"), score(0.0), vec![3 << 3, 2]].concat();
        let normal = [field(1, "\u{2581}t".as_bytes()), score(-1.5)].concat();
        // Field 2 is how it was trained, which does not matter here.
        let file = [field(1, &unknown), field(2, &[8, 1]), field(1, &normal)].concat();
        let piece = |text: &str, score, kind| Piece { text: text.into(), score, kind };
        let want = [
            piece("<unk>", 0.0, PieceKind::Unknown),
            piece("\u{2581}t", -1.5, PieceKind::Normal),
        ];
        assert_eq!(parse(&file).unwrap(), want);

        assert!(parse(&file[..file.len() - 1]).is_err());
        assert!(parse(b"").is_err());
        assert!(parse(&field(1, &[3 << 3, 9])).is_err());
        assert!(parse(&field(1, &field(1, &[0xff]))).is_err());
    }
}
