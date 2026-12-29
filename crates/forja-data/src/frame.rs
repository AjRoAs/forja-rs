//! A small columnar table, the source of dataframe datasets.

use std::marker::PhantomData;
use std::path::Path;

use serde::de::DeserializeOwned;

use crate::row::{Cell, from_cell};
use crate::{Dataset, Error, Result};

/// Named columns of equal length.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    names: Vec<String>,
    columns: Vec<Vec<Cell>>,
    rows: usize,
}

impl Frame {
    /// A table from the name and the values of each column. An error if they differ in length or
    /// two share a name.
    pub fn new(columns: Vec<(String, Vec<Cell>)>) -> Result<Frame> {
        let rows = columns.first().map_or(0, |(_, c)| c.len());
        let (names, columns): (Vec<String>, Vec<Vec<Cell>>) = columns.into_iter().unzip();
        if columns.iter().any(|c| c.len() != rows) {
            return Err(Error::Format("the columns differ in length".into()));
        }
        if let Some(n) = (1..names.len()).find(|&i| names[..i].contains(&names[i])) {
            return Err(Error::Format(format!("two columns named {:?}", names[n])));
        }
        Ok(Frame {
            names,
            columns,
            rows,
        })
    }

    /// Reads a CSV file with a header row. A column whose values all parse as integers, numbers or
    /// `true`/`false` gets that type, else it stays text; an empty field is null.
    pub fn from_csv(path: impl AsRef<Path>, delimiter: u8) -> Result<Frame> {
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(delimiter)
            .from_path(path)?;
        let names: Vec<String> = reader.headers()?.iter().map(String::from).collect();
        let mut text: Vec<Vec<String>> = vec![Vec::new(); names.len()];
        for record in reader.records() {
            for (column, field) in text.iter_mut().zip(record?.iter()) {
                column.push(field.to_string());
            }
        }
        Frame::new(names.into_iter().zip(text.into_iter().map(typed)).collect())
    }

    /// How many rows it has.
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether it has no rows.
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// The names of the columns, in order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The values of a column, or `None` if there is none of that name.
    pub fn column(&self, name: &str) -> Option<&[Cell]> {
        let i = self.names.iter().position(|n| n == name)?;
        Some(&self.columns[i])
    }

    /// Row `index` as a map from column names. Panics if there is no such row.
    pub fn row(&self, index: usize) -> Cell {
        let cells = self.names.iter().zip(&self.columns);
        Cell::Map(cells.map(|(n, c)| (n.clone(), c[index].clone())).collect())
    }
}

fn typed(column: Vec<String>) -> Vec<Cell> {
    fn all(column: &[String], parse: impl Fn(&str) -> Option<Cell>) -> Option<Vec<Cell>> {
        column
            .iter()
            .map(|s| match s.is_empty() {
                true => Some(Cell::Null),
                false => parse(s),
            })
            .collect()
    }
    // A leading zero marks a code, such as a postal one, that a number would not keep.
    let coded = |s: &str| {
        let digits = s.trim_start_matches(['-', '+']).as_bytes();
        digits.len() > 1 && digits[0] == b'0' && digits[1].is_ascii_digit()
    };
    if !column.iter().any(|s| coded(s)) {
        if let Some(c) = all(&column, |s| s.parse().ok().map(Cell::Int)) {
            return c;
        }
        if let Some(c) = all(&column, |s| s.parse().ok().map(Cell::Float)) {
            return c;
        }
    }
    if let Some(c) = all(&column, |s| s.parse().ok().map(Cell::Bool)) {
        return c;
    }
    column
        .into_iter()
        .map(|s| match s.is_empty() {
            true => Cell::Null,
            false => Cell::Text(s),
        })
        .collect()
}

/// The rows of a [`Frame`] as items.
pub struct FrameDataset<I> {
    frame: Frame,
    item: PhantomData<fn() -> I>,
}

impl<I: DeserializeOwned> FrameDataset<I> {
    /// Rows are converted when they are asked for, so an error in one comes out then.
    pub fn new(frame: Frame) -> Self {
        FrameDataset {
            frame,
            item: PhantomData,
        }
    }
}

impl<I: DeserializeOwned> Dataset for FrameDataset<I> {
    type Item = I;

    fn len(&self) -> usize {
        self.frame.len()
    }

    fn get(&self, index: usize) -> Result<I> {
        self.check(index)?;
        from_cell(self.frame.row(index))
    }
}

#[cfg(feature = "parquet")]
mod from_parquet {
    use std::fs::File;

    use parquet::file::reader::SerializedFileReader;
    use parquet::record::{Field, Row};

    use super::*;

    pub(crate) fn error(e: impl std::fmt::Display) -> Error {
        Error::Format(format!("parquet: {e}"))
    }

    fn cell(field: &Field) -> Result<Cell> {
        Ok(match field {
            Field::Null => Cell::Null,
            Field::Bool(v) => Cell::Bool(*v),
            Field::Byte(v) => Cell::Int((*v).into()),
            Field::Short(v) => Cell::Int((*v).into()),
            Field::Int(v) | Field::Date(v) | Field::TimeMillis(v) => Cell::Int((*v).into()),
            Field::Long(v)
            | Field::TimeMicros(v)
            | Field::TimestampMillis(v)
            | Field::TimestampMicros(v) => Cell::Int(*v),
            Field::UByte(v) => Cell::UInt((*v).into()),
            Field::UShort(v) => Cell::UInt((*v).into()),
            Field::UInt(v) => Cell::UInt((*v).into()),
            Field::ULong(v) => Cell::UInt(*v),
            Field::Float16(v) => Cell::Float(f64::from(*v)),
            Field::Float(v) => Cell::Float((*v).into()),
            Field::Double(v) => Cell::Float(*v),
            Field::Str(v) => Cell::Text(v.clone()),
            Field::Bytes(v) => Cell::Bytes(v.data().to_vec()),
            Field::Group(row) => Cell::Map(cells(row)?),
            Field::ListInternal(list) => {
                Cell::List(list.elements().iter().map(cell).collect::<Result<_>>()?)
            }
            Field::MapInternal(map) => {
                let pairs = map.entries().iter().map(|(k, v)| {
                    let key = match cell(k)? {
                        Cell::Text(s) => s,
                        other => other.to_json().to_string(),
                    };
                    Ok((key, cell(v)?))
                });
                Cell::Map(pairs.collect::<Result<_>>()?)
            }
            other => return Err(error(format!("unsupported value {other}"))),
        })
    }

    fn cells(row: &Row) -> Result<Vec<(String, Cell)>> {
        row.get_column_iter()
            .map(|(name, field)| Ok((name.clone(), cell(field)?)))
            .collect()
    }

    /// Calls `each` with the columns of every row of a Parquet file.
    pub(crate) fn for_each_row(
        path: &Path,
        mut each: impl FnMut(Vec<(String, Cell)>) -> Result<()>,
    ) -> Result<()> {
        let reader = SerializedFileReader::new(File::open(path)?).map_err(error)?;
        for row in reader.into_iter() {
            each(cells(&row.map_err(error)?)?)?;
        }
        Ok(())
    }

    impl Frame {
        /// Reads a whole Parquet file into memory.
        pub fn from_parquet(path: impl AsRef<Path>) -> Result<Frame> {
            let mut columns: Vec<(String, Vec<Cell>)> = Vec::new();
            for_each_row(path.as_ref(), |row| {
                if columns.is_empty() {
                    columns = row.iter().map(|(n, _)| (n.clone(), Vec::new())).collect();
                }
                for (column, (_, value)) in columns.iter_mut().zip(row) {
                    column.1.push(value);
                }
                Ok(())
            })?;
            Frame::new(columns)
        }
    }
}
#[cfg(feature = "huggingface")]
pub(crate) use from_parquet::for_each_row;
