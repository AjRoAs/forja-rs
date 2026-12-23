//! Files of a folder whose subfolders name the classes.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::{Error, Result};

/// Deeper than any dataset layout; stops a cycle of symbolic links.
const MAX_DEPTH: usize = 32;

fn walk(dir: &Path, depth: usize, extensions: &[&str], out: &mut Vec<PathBuf>) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::Format(format!(
            "{} is nested too deep",
            dir.display()
        )));
    }
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            walk(&path, depth + 1, extensions, out)?;
        } else if has_extension(&path, extensions) {
            out.push(path);
        }
    }
    Ok(())
}

pub(crate) fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| extensions.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

/// The files under `root` with one of `extensions`, sorted by path, each with the number of its
/// parent folder's name among the sorted names.
#[allow(clippy::type_complexity)]
pub(crate) fn class_folders(
    root: &Path,
    extensions: &[&str],
) -> Result<(Vec<(PathBuf, usize)>, Vec<String>)> {
    let mut paths = Vec::new();
    walk(root, 0, extensions, &mut paths)?;
    paths.sort();
    let class = |p: &Path| {
        let parent = p.parent().and_then(Path::file_name).unwrap_or_default();
        parent.to_string_lossy().into_owned()
    };
    let classes: Vec<String> = paths
        .iter()
        .map(|p| class(p))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let files = paths
        .into_iter()
        .map(|p| {
            let label = classes.binary_search(&class(&p)).expect("listed above");
            (p, label)
        })
        .collect();
    Ok((files, classes))
}
