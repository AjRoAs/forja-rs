//! Datasets from huggingface.co, without Python: the Parquet files the Hub converts every
//! dataset into are downloaded, checked against the SHA-256 the Hub lists and copied into one
//! SQLite file with a table per split. Nested columns are flattened (`image` becomes
//! `image_bytes` and `image_path`), as in Burn.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::download::{cache_dir, download_with, get};
use crate::frame::for_each_row;
use crate::row::Cell;
use crate::sqlite::{SqliteDataset, SqliteWriter};
use crate::{Error, Result, safe_join};

const HUB: &str = "https://huggingface.co";

/// The branch where the Hub keeps the Parquet conversion.
const BRANCH: &str = "refs%2Fconvert%2Fparquet";

/// A dataset of the Hub.
pub struct HuggingFace {
    name: String,
    subset: Option<String>,
    token: Option<String>,
    dir: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Entry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
}

/// A Parquet file of the conversion: `config/split/0000.parquet`.
#[derive(Debug, PartialEq)]
struct Part {
    path: String,
    split: String,
    sha256: String,
}

/// Every page of a listing that starts at `url`. `get` gives the body of a page and its headers.
fn listing(url: String, get: impl Fn(&str) -> Result<(Vec<u8>, String)>) -> Result<Vec<Entry>> {
    let mut entries = Vec::new();
    let mut next = Some(url);
    while let Some(url) = next {
        let (body, headers) = get(&url)?;
        let page: Vec<Entry> = serde_json::from_slice(&body)?;
        next = next_page(&headers)?;
        // A page without files that points to another one could go on for ever.
        if page.is_empty() && next.is_some() {
            return Err(Error::Download(format!("{url}: an empty page that is not the last")));
        }
        entries.extend(page);
    }
    Ok(entries)
}

/// The address in `Link: <address>; rel="next"`, which is absent from the last page. The token goes to it, so it has to
/// be of the Hub.
fn next_page(headers: &str) -> Result<Option<String>> {
    let links = headers.lines().filter_map(|l| l.split_once(':')).filter(|(k, _)| k.eq_ignore_ascii_case("link"));
    // An address may have commas, but no angle brackets.
    let mut links = links.flat_map(|(_, v)| v.split('<').skip(1));
    let Some(link) = links.find(|l| l.contains("rel=\"next\"")) else {
        return Ok(None);
    };
    let url = link.split_once('>').map(|(url, _)| url);
    match url.filter(|u| u.strip_prefix(HUB).is_some_and(|rest| rest.starts_with('/'))) {
        Some(url) => Ok(Some(url.to_string())),
        None => Err(Error::Download(format!("unusual address of the next page: {}", link.trim()))),
    }
}

/// The files of one config, in order, from the Hub's listing.
fn parts(entries: Vec<Entry>, subset: Option<&str>) -> Result<(String, Vec<Part>)> {
    let mut all: Vec<(String, Part)> = entries
        .into_iter()
        .filter(|e| e.kind == "file" && e.path.ends_with(".parquet"))
        .filter_map(|e| {
            let mut pieces = e.path.split('/');
            let (config, split) = (pieces.next()?.to_string(), pieces.next()?.to_string());
            pieces.next()?;
            let sha256 = e.lfs?.oid;
            Some((
                config,
                Part {
                    path: e.path,
                    split,
                    sha256,
                },
            ))
        })
        .collect();
    all.sort_by(|a, b| a.1.path.cmp(&b.1.path));
    let mut configs: Vec<&str> = all.iter().map(|(c, _)| c.as_str()).collect();
    configs.sort_unstable();
    configs.dedup();
    let config = match subset {
        Some(s) => configs.iter().find(|&&c| c == s),
        None => configs
            .iter()
            .find(|&&c| c == "default")
            .or(match &configs[..] {
                [only] => Some(only),
                _ => None,
            }),
    };
    let config = config.map(|c| c.to_string()).ok_or_else(|| {
        Error::Download(match configs.is_empty() {
            true => "the dataset has no Parquet conversion".into(),
            false => format!("choose a subset with `subset`: {}", configs.join(", ")),
        })
    })?;
    let parts = all
        .into_iter()
        .filter(|(c, _)| *c == config)
        .map(|(_, p)| p)
        .collect();
    Ok((config, parts))
}

/// Struct columns become `column_field`, level by level.
fn flatten(prefix: &str, cell: Cell, out: &mut Vec<(String, Cell)>) {
    match cell {
        Cell::Map(fields) => {
            for (name, value) in fields {
                flatten(&format!("{prefix}_{name}"), value, out);
            }
        }
        other => out.push((prefix.to_string(), other)),
    }
}

/// Copies Parquet files into the SQLite file `db`, each into the table of its split.
pub fn parquet_to_sqlite(files: &[(String, PathBuf)], db: &Path) -> Result<()> {
    let mut writer = SqliteWriter::create(db, true)?;
    for (split, file) in files {
        for_each_row(file, |row| {
            let mut flat = Vec::with_capacity(row.len());
            for (name, cell) in row {
                flatten(&name, cell, &mut flat);
            }
            writer.write_row(split, &flat).map(drop)
        })?;
    }
    writer.finish()
}

fn check_name(name: &str) -> Result<()> {
    let ok = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
    let part = |p: &str| !p.is_empty() && p != "." && p != ".." && p.chars().all(ok);
    match name.split('/').count() <= 2 && name.split('/').all(part) {
        true => Ok(()),
        false => Err(Error::Download(format!("not a dataset name: {name:?}"))),
    }
}

impl HuggingFace {
    /// The dataset `name`, such as `user/dataset`. Nothing is downloaded, nor the name
    /// checked, until a split is asked for.
    pub fn new(name: &str) -> HuggingFace {
        HuggingFace {
            name: name.to_string(),
            subset: None,
            token: None,
            dir: None,
        }
    }

    /// The config, for datasets with several.
    pub fn subset(mut self, subset: &str) -> Self {
        self.subset = Some(subset.to_string());
        self
    }

    /// An access token, for gated or private datasets.
    pub fn token(mut self, token: &str) -> Self {
        self.token = Some(token.to_string());
        self
    }

    /// Where to keep the files, in place of the cache folder.
    pub fn dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.dir = Some(dir.into());
        self
    }

    /// The SQLite file with every split, downloading it the first time.
    pub fn db_file(&self) -> Result<PathBuf> {
        check_name(&self.name)?;
        let root = match &self.dir {
            Some(d) => d.clone(),
            None => cache_dir()?.join("huggingface"),
        };
        let subset = self.subset.as_deref().unwrap_or("default");
        check_name(subset)?;
        // `--` cannot be confused with a name: the Hub forbids it in them.
        let base = format!("{}--{subset}", self.name.replace('/', "--"));
        let db = root.join(format!("{base}.db"));
        if db.is_file() {
            return Ok(db);
        }
        let token = self.token.as_deref();
        let url = format!(
            "{HUB}/api/datasets/{}/tree/{BRANCH}?recursive=true&limit=1000",
            self.name
        );
        let entries = listing(url, |url| get(url, token))?;
        let (_, parts) = parts(entries, self.subset.as_deref())?;
        let downloads = root.join(format!("{base}.parquet"));
        let mut files = Vec::new();
        for part in parts {
            let file = safe_join(&downloads, &part.path)?;
            // Names with other characters would change the meaning of the URL.
            if part.path.split('/').any(|p| check_name(p).is_err()) {
                return Err(Error::Download(format!("unusual file {:?}", part.path)));
            }
            let url = format!(
                "{HUB}/datasets/{}/resolve/{BRANCH}/{}",
                self.name, part.path
            );
            download_with(&url, &file, &part.sha256, token)?;
            files.push((part.split, file));
        }
        parquet_to_sqlite(&files, &db)?;
        std::fs::remove_dir_all(downloads)?;
        Ok(db)
    }

    /// A split, such as `train` or `test`.
    pub fn dataset<I: DeserializeOwned>(&self, split: &str) -> Result<SqliteDataset<I>> {
        SqliteDataset::open(self.db_file()?, split)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_listing_in_pages() {
        let file = |i: usize| format!(r#"[{{"type":"file","path":"default/train/{i:04}.parquet","lfs":{{"oid":"{i}"}}}}]"#);
        let pages = |url: &str| {
            let i = url.rsplit('=').next().unwrap().parse::<usize>().unwrap();
            let link = format!("link: <{HUB}/api/x?cursor=a,b&limit={}>; rel=\"next\"\r\n", i + 1);
            let link = if i < 2 { link } else { String::new() };
            Ok((file(i).into_bytes(), format!("HTTP/2 200\r\n{link}etag: 1\r\n")))
        };
        let entries = listing(format!("{HUB}/api/x?limit=0"), pages).unwrap();
        let (config, parts) = parts(entries, None).unwrap();
        let sums: Vec<&str> = parts.iter().map(|p| p.sha256.as_str()).collect();
        assert_eq!((config.as_str(), sums), ("default", vec!["0", "1", "2"]));
        // The token is not sent anywhere else.
        for url in ["https://example.com/a", "https://huggingface.co.example.com/a", "/api/x"] {
            assert!(next_page(&format!("Link: <{url}>; rel=\"next\"")).is_err(), "{url}");
        }
        assert_eq!(next_page(&format!("Link: <{HUB}/a>; rel=\"first\"")).unwrap(), None);
        let empty = |_: &str| Ok((b"[]".to_vec(), format!("Link: <{HUB}/a>; rel=\"next\"")));
        assert!(listing(format!("{HUB}/a"), empty).is_err());
    }
}
