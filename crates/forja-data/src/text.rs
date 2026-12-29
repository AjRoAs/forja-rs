//! Folders of text files.

use std::path::{Path, PathBuf};

use encoding_rs::{Encoding, GB18030, UTF_8};

use crate::{Dataset, Error, Result};

/// Text from bytes: by the byte order mark, else UTF-8, else GB 18030 (a superset of GBK), else
/// UTF-8 with replacement characters.
pub fn decode(bytes: &[u8]) -> String {
    if let Some((encoding, mark)) = Encoding::for_bom(bytes) {
        return encoding
            .decode_without_bom_handling(&bytes[mark..])
            .0
            .into_owned();
    }
    for encoding in [UTF_8, GB18030] {
        if let Some(text) = encoding.decode_without_bom_handling_and_without_replacement(bytes) {
            return text.into_owned();
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// A text of a [`TextFolder`].
#[derive(Clone, Debug, PartialEq)]
pub struct TextItem {
    /// What the file says: see [`decode`].
    pub text: String,
    /// Position of the class in [`TextFolder::classes`].
    pub label: usize,
    /// The file it comes from.
    pub path: PathBuf,
}

/// `root/.../class/*.txt`, read when asked for.
pub struct TextFolder {
    files: Vec<(PathBuf, usize)>,
    classes: Vec<String>,
}

impl TextFolder {
    /// Classes are the folder names, sorted.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let (files, classes) = crate::walk::class_folders(root.as_ref(), &["txt"])?;
        Ok(TextFolder { files, classes })
    }

    /// Chosen files and their classes, numbered as `classes` lists them.
    pub fn with_items(items: Vec<(PathBuf, String)>, classes: &[&str]) -> Result<Self> {
        let files = items
            .into_iter()
            .map(|(path, class)| {
                let label = classes.iter().position(|c| *c == class);
                label
                    .map(|label| (path, label))
                    .ok_or_else(|| Error::Format(format!("unknown class {class:?}")))
            })
            .collect::<Result<_>>()?;
        let classes = classes.iter().map(|c| c.to_string()).collect();
        Ok(TextFolder { files, classes })
    }

    /// The names of the classes, which the labels number.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }
}

impl Dataset for TextFolder {
    type Item = TextItem;

    fn len(&self) -> usize {
        self.files.len()
    }

    fn get(&self, index: usize) -> Result<TextItem> {
        self.check(index)?;
        let (path, label) = &self.files[index];
        Ok(TextItem {
            text: decode(&std::fs::read(path)?),
            label: *label,
            path: path.clone(),
        })
    }
}
