//! The checksum of a download. It reads a local file through curl, so it needs no network.

use forja_data::Error;
use forja_data::download::{download, sha256};

#[test]
fn a_download_only_appears_if_its_checksum_matches() {
    let dir = std::env::temp_dir().join(format!("forja-data-download-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("source");
    std::fs::write(&source, b"abc").unwrap();
    let url = format!("file://{}", source.display());
    // The SHA-256 of "abc", from FIPS 180-2.
    let good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(sha256(&source).unwrap(), good);

    let dest = dir.join("sub/dest");
    let wrong = download(&url, &dest, &"0".repeat(64));
    assert!(matches!(wrong, Err(Error::Download(_))), "{wrong:?}");
    assert_eq!(std::fs::read_dir(dir.join("sub")).unwrap().count(), 0);
    download(&url, &dest, good).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), b"abc");
    // Once there, it is not fetched again.
    download("file:///nowhere", &dest, good).unwrap();
    assert!(download("file:///nowhere", &dir.join("other"), good).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
