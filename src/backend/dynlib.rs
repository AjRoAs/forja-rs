//! Vendor libraries opened at run time, so building and starting forja needs none of them.

use crate::{Error, Result};
use libloading::Library;
use std::path::PathBuf;

/// Opens the first library that loads. `FORJA_<KEY>_LIB` overrides the search with one path.
/// Libraries stay loaded for the life of the process.
pub(crate) fn open(key: &str, candidates: &[PathBuf]) -> Result<&'static Library> {
    let forced = std::env::var_os(format!("FORJA_{key}_LIB")).map(PathBuf::from);
    let list = forced.as_ref().map_or(candidates, std::slice::from_ref);
    let mut last = String::from("no candidates");
    for path in list {
        // SAFETY: vendor runtimes; their initializers have no preconditions.
        match unsafe { Library::new(path) } {
            Ok(lib) => return Ok(Box::leak(Box::new(lib))),
            Err(e) => last = e.to_string(),
        }
    }
    Err(Error::Device(format!("{key} runtime not found: {last}")))
}

/// Declares a struct of C functions resolved by name.
macro_rules! api {
    ($name:ident { $($field:ident = $symbol:literal: $ty:ty,)* }) => {
        struct $name { $($field: $ty,)* }
        impl $name {
            fn load(lib: &'static libloading::Library) -> crate::Result<Self> {
                // SAFETY: each type is the signature in the vendor's header.
                unsafe {
                    Ok(Self { $($field: *lib.get::<$ty>($symbol.as_bytes())
                        .map_err(|e| crate::Error::Device(e.to_string()))?,)* })
                }
            }
        }
    };
}
pub(crate) use api;
