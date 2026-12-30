//! Downloads through the system's `curl` (present on Linux, macOS and Windows 10 and later), so
//! that no TLS library has to be compiled. What arrives is untrusted: it is written to a
//! temporary file and only takes its name once its SHA-256 matches.

use std::fs::File;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};

use crate::{Error, Result};

/// Where downloads go: `FORJA_DATA`, or `forja-data` in the user's cache folder.
pub fn cache_dir() -> Result<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = var("FORJA_DATA") {
        return Ok(dir.into());
    }
    let base = if cfg!(windows) {
        var("LOCALAPPDATA").map(PathBuf::from)
    } else if let Some(dir) = var("XDG_CACHE_HOME") {
        Some(dir.into())
    } else {
        let cache = if cfg!(target_os = "macos") {
            "Library/Caches"
        } else {
            ".cache"
        };
        var("HOME").map(|h| PathBuf::from(h).join(cache))
    };
    base.map(|b| b.join("forja-data")).ok_or_else(|| {
        Error::Download("no cache folder: set FORJA_DATA to a folder for downloads".into())
    })
}

/// A name no other download or extraction, of this process or another, is using.
pub(crate) fn temporary(path: &Path) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let mut name = path.as_os_str().to_owned();
    name.push(format!(
        ".tmp-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    name.into()
}

/// The SHA-256 of a file, in lowercase hexadecimal.
pub fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Runs curl; `token` goes through its standard input, so it never shows in the process list.
fn curl(url: &str, token: Option<&str>, output: Option<&Path>, headers: Option<&Path>) -> Result<Vec<u8>> {
    let mut command = Command::new("curl");
    command.args(["--fail", "--location"]);
    // A file downloaded by someone watching shows its progress, and curl its own errors.
    let watched = output.is_some() && std::io::stderr().is_terminal();
    match watched {
        true => command.arg("--progress-bar"),
        false => command.args(["--silent", "--show-error"]),
    };
    command.args(["--retry", "3", "--proto-redir", "=https"]);
    if let Some(path) = output {
        command.arg("--output").arg(path);
    }
    if let Some(path) = headers {
        command.arg("--dump-header").arg(path);
    }
    if token.is_some() {
        command.args(["--header", "@-"]);
    }
    // `--url` keeps a URL that starts with a dash from being read as an option.
    command.arg("--url").arg(url);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(match watched {
            true => Stdio::inherit(),
            false => Stdio::piped(),
        });
    let mut child = command
        .spawn()
        .map_err(|e| Error::Download(format!("cannot run curl: {e}")))?;
    let mut stdin = child.stdin.take().expect("piped");
    if let Some(token) = token {
        if token.contains(['\r', '\n']) {
            return Err(Error::Download("the token has a line break".into()));
        }
        writeln!(stdin, "Authorization: Bearer {token}")?;
    }
    drop(stdin);
    let out = child.wait_with_output()?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(Error::Download(format!("{url}: {}", why.trim())));
    }
    Ok(out.stdout)
}

/// The body of `url`, for small responses such as an API's, and the headers of the response, one per line.
#[cfg(feature = "huggingface")]
pub(crate) fn get(url: &str, token: Option<&str>) -> Result<(Vec<u8>, String)> {
    let headers = temporary(&std::env::temp_dir().join("forja-data-headers"));
    let body = curl(url, token, None, Some(&headers));
    let text = std::fs::read(&headers);
    let _ = std::fs::remove_file(&headers);
    Ok((body?, String::from_utf8_lossy(&text?).into_owned()))
}

/// Downloads `url` to `dest` unless it is there already (it only gets there after matching
/// `checksum`). `checksum` is a SHA-256 in hexadecimal.
pub fn download(url: &str, dest: &Path, checksum: &str) -> Result<()> {
    download_with(url, dest, checksum, None)
}

pub(crate) fn download_with(
    url: &str,
    dest: &Path,
    checksum: &str,
    token: Option<&str>,
) -> Result<()> {
    if dest.is_file() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = temporary(dest);
    let result = curl(url, token, Some(&part), None).and_then(|_| {
        let got = sha256(&part)?;
        if !got.eq_ignore_ascii_case(checksum) {
            return Err(Error::Download(format!(
                "{url}: SHA-256 is {got}, expected {checksum}"
            )));
        }
        Ok(std::fs::rename(&part, dest)?)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    result
}
