//! gzip and tar, for untrusted archives. Only regular files and folders are created, and only
//! inside the destination: absolute names, `..` and links are errors. With no links created, no
//! later entry can be led outside through one.

use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;

use crate::{Error, Result, safe_join};

/// Longest name record accepted (GNU long names and pax headers).
const MAX_NAME: u64 = 1 << 16;

fn gzip(path: &Path) -> Result<impl Read + use<>> {
    Ok(MultiGzDecoder::new(BufReader::new(File::open(path)?)))
}

/// Decompresses a `.gz` file into `dest`, which must not exist, writing at most `limit` bytes.
pub fn gunzip(src: &Path, dest: &Path, limit: u64) -> Result<()> {
    let mut out = File::create_new(dest)?;
    let n = io::copy(&mut gzip(src)?.take(limit.saturating_add(1)), &mut out)?;
    if n > limit {
        let _ = fs::remove_file(dest);
        return Err(Error::Format(format!(
            "{} expands beyond {limit} bytes",
            src.display()
        )));
    }
    Ok(())
}

/// Unpacks a `.tar.gz` into `dir`, an empty or missing folder, writing at most `limit` bytes.
pub fn untar_gz(src: &Path, dir: &Path, limit: u64) -> Result<()> {
    untar(gzip(src)?, dir, limit)
}

fn octal(field: &[u8]) -> Result<u64> {
    // GNU writes sizes of 8 GiB and more in binary, marked by the top bit.
    if field[0] & 0x80 != 0 {
        return field[1..]
            .iter()
            .try_fold(u64::from(field[0] & 0x7f), |n, &b| {
                n.checked_mul(256)
                    .map(|n| n + u64::from(b))
                    .ok_or_else(|| Error::Format("tar: size too large".into()))
            });
    }
    let text: &[u8] = field.split(|&b| b == 0).next().unwrap_or_default();
    let text = std::str::from_utf8(text).unwrap_or("?").trim();
    u64::from_str_radix(text, 8).map_err(|_| Error::Format(format!("tar: bad number {text:?}")))
}

fn text(field: &[u8]) -> Result<&str> {
    let bytes = field.split(|&b| b == 0).next().unwrap_or_default();
    std::str::from_utf8(bytes).map_err(|_| Error::Format("tar: a name is not UTF-8".into()))
}

/// The `path` and `size` records of a pax header.
fn pax(mut data: &[u8], path: &mut Option<String>, size: &mut Option<u64>) -> Result<()> {
    let bad = || Error::Format("tar: bad pax header".into());
    while !data.is_empty() {
        // "length key=value\n", where length counts the whole record.
        let space = data.iter().position(|&b| b == b' ').ok_or_else(bad)?;
        let length: usize = text(&data[..space])?.parse().map_err(|_| bad())?;
        if length <= space + 1 || length > data.len() {
            return Err(bad());
        }
        let record = &data[space + 1..length - 1];
        let equals = record.iter().position(|&b| b == b'=').ok_or_else(bad)?;
        let value = std::str::from_utf8(&record[equals + 1..]);
        match &record[..equals] {
            b"path" => *path = Some(value.map_err(|_| bad())?.to_string()),
            b"size" => *size = Some(value.ok().and_then(|v| v.parse().ok()).ok_or_else(bad)?),
            _ => {}
        }
        data = &data[length..];
    }
    Ok(())
}

fn skip(reader: &mut impl Read, bytes: u64) -> Result<()> {
    if io::copy(&mut reader.take(bytes), &mut io::sink())? != bytes {
        return Err(Error::Format("tar: the archive is cut short".into()));
    }
    Ok(())
}

pub(crate) fn untar(mut reader: impl Read, dir: &Path, limit: u64) -> Result<()> {
    fs::create_dir_all(dir)?;
    let (mut long_name, mut long_size) = (None, None);
    let mut written = 0u64;
    let mut header = [0u8; 512];
    loop {
        reader.read_exact(&mut header)?;
        if header.iter().all(|&b| b == 0) {
            // What follows the end marker is padding; reading it checks the gzip trailer.
            io::copy(&mut reader.take(1 << 20), &mut io::sink())?;
            return Ok(());
        }
        let sum: u64 = header
            .iter()
            .enumerate()
            .map(|(i, &b)| u64::from(if (148..156).contains(&i) { b' ' } else { b }))
            .sum();
        if sum != octal(&header[148..156])? {
            return Err(Error::Format("tar: bad header checksum".into()));
        }
        let kind = header[156];
        let mut size = octal(&header[124..136])?;
        if matches!(kind, b'L' | b'x' | b'g') {
            if size > MAX_NAME {
                return Err(Error::Format("tar: name record too long".into()));
            }
            let mut data = vec![0; size as usize];
            reader.read_exact(&mut data)?;
            skip(&mut reader, size.next_multiple_of(512) - size)?;
            match kind {
                b'L' => long_name = Some(text(&data)?.to_string()),
                b'x' => pax(&data, &mut long_name, &mut long_size)?,
                _ => {}
            }
            continue;
        }
        size = long_size.take().unwrap_or(size);
        let name = match long_name.take() {
            Some(name) => name,
            None => {
                let name = text(&header[..100])?;
                // ustar splits long names in two; GNU uses those bytes for other things.
                match &header[257..263] == b"ustar\0" && header[345] != 0 {
                    true => format!("{}/{name}", text(&header[345..500])?),
                    false => name.to_string(),
                }
            }
        };
        // The folder itself, as `tar -C dir .` writes it.
        let root = matches!(name.as_str(), "." | "./");
        let padding = size
            .checked_next_multiple_of(512)
            .ok_or_else(|| Error::Format("tar: size too large".into()))?
            - size;
        match kind {
            b'5' if root => {}
            b'5' => fs::create_dir_all(safe_join(dir, &name)?)?,
            b'0' | 0 | b'7' => {
                written = written.saturating_add(size);
                if written > limit {
                    return Err(Error::Format(format!("tar: expands beyond {limit} bytes")));
                }
                let path = safe_join(dir, &name)?;
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut out = File::create(path)?;
                if io::copy(&mut (&mut reader).take(size), &mut out)? != size {
                    return Err(Error::Format("tar: the archive is cut short".into()));
                }
                skip(&mut reader, padding)?;
                continue;
            }
            _ => {
                return Err(Error::Format(format!(
                    "tar: {name:?} is a link or a special file"
                )));
            }
        }
        skip(&mut reader, size + padding)?;
    }
}
