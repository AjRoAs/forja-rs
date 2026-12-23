//! Datasets from JSON-lines and CSV files.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::de::DeserializeOwned;

use crate::{Error, InMemory, Result};

impl<I: DeserializeOwned> InMemory<I> {
    /// One JSON value per line; blank lines are skipped.
    pub fn from_json_rows(path: impl AsRef<Path>) -> Result<Self> {
        let mut items = Vec::new();
        for (number, line) in BufReader::new(File::open(path)?).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let item = serde_json::from_str(&line)
                .map_err(|e| Error::Format(format!("line {}: {e}", number + 1)))?;
            items.push(item);
        }
        Ok(InMemory::new(items))
    }

    /// The records of a CSV file, as `reader` is set up (delimiter, headers, quoting).
    pub fn from_csv(path: impl AsRef<Path>, reader: &csv::ReaderBuilder) -> Result<Self> {
        let items = reader
            .from_path(path)?
            .deserialize()
            .collect::<std::result::Result<_, _>>()?;
        Ok(InMemory::new(items))
    }
}
