//! Downloads the ready-made datasets and prints a digest of each split, to compare with
//! `scripts/check_datasets.py`, which computes the same from other publications of the data.
//! It also loads MNIST from the Hugging Face Hub and compares it with the original files.
//!
//!     FORJA_DATA=/some/dir cargo run --release -p forja-data --features full \
//!         --example check_datasets [mnist cifar10 cifar100 ag_news speech hub]

use std::io::Write;

use forja_data::datasets::{self, Split};
use forja_data::download::{cache_dir, sha256};
use forja_data::huggingface::HuggingFace;
use forja_data::{Dataset, Result};
use serde::Deserialize;

/// Prints the length of a dataset and the SHA-256 of its items written one after another.
fn digest<D: Dataset>(name: &str, data: &D, item: impl Fn(D::Item, &mut Vec<u8>)) -> Result<()> {
    let path = cache_dir()?.join(format!("digest-{}", std::process::id()));
    let mut file = std::io::BufWriter::new(std::fs::File::create(&path)?);
    let mut buffer = Vec::new();
    for x in data.iter() {
        buffer.clear();
        item(x?, &mut buffer);
        file.write_all(&buffer)?;
    }
    file.flush()?;
    println!("{name} {} {}", data.len(), sha256(&path)?);
    std::fs::remove_file(path)?;
    Ok(())
}

fn main() -> Result<()> {
    let mut wanted: Vec<String> = std::env::args().skip(1).collect();
    if wanted.is_empty() {
        wanted = ["mnist", "cifar10", "cifar100", "ag_news", "speech", "hub"]
            .map(String::from)
            .to_vec();
    }
    let splits = [("train", Split::Train), ("test", Split::Test)];
    for set in wanted {
        match set.as_str() {
            "mnist" => {
                for (name, split) in splits {
                    let data = datasets::mnist(split)?;
                    digest(&format!("mnist-{name}"), &data, |x, out| {
                        out.push(x.label);
                        out.extend(x.image);
                    })?;
                }
            }
            "cifar10" | "cifar100" => {
                for (name, split) in splits {
                    let data = match set.as_str() {
                        "cifar10" => datasets::cifar10(split)?,
                        _ => datasets::cifar100(split)?,
                    };
                    digest(&format!("{set}-{name}"), &data, |x, out| {
                        out.push(x.label);
                        out.extend(x.coarse);
                        out.extend(x.image);
                    })?;
                    println!("{set}-classes {}", data.classes().join(","));
                }
            }
            "ag_news" => {
                for (name, split) in splits {
                    let data = datasets::ag_news(split)?;
                    digest(&format!("ag_news-{name}"), &data, |x, out| {
                        let line = format!("{}\x1f{}\x1f{}\x1e", x.label, x.title, x.content);
                        out.extend(line.as_bytes());
                    })?;
                    // As the Hub publishes it: title and text in one column.
                    digest(&format!("ag_news-{name}-joined"), &data, |x, out| {
                        let line = format!("{}\x1f{} {}\x1e", x.label, x.title, x.content);
                        out.extend(line.as_bytes());
                    })?;
                }
            }
            "speech" => {
                for (name, split) in splits
                    .into_iter()
                    .chain([("validation", Split::Validation)])
                {
                    let data = datasets::SpeechCommands::new(split)?;
                    digest(&format!("speech-{name}"), &data, |x, out| {
                        out.push(x.label as u8);
                        for s in x.audio.samples {
                            out.extend(((s * 32768.0) as i16).to_le_bytes());
                        }
                    })?;
                }
            }
            "hub" => {
                #[derive(Deserialize)]
                struct Item {
                    image_bytes: Vec<u8>,
                    label: u8,
                }
                let hub = HuggingFace::new("ylecun/mnist");
                for (name, split) in splits {
                    let from_hub = hub.dataset::<Item>(name)?;
                    let original = datasets::mnist(split)?;
                    assert_eq!(from_hub.len(), original.len());
                    for (a, b) in from_hub.iter().zip(original.iter()) {
                        let (a, b) = (a?, b?);
                        let png = image::load_from_memory(&a.image_bytes).expect("a PNG");
                        assert_eq!((a.label, png.to_luma8().into_raw()), (b.label, b.image));
                    }
                    println!("hub-mnist-{name} {} equal to the original", from_hub.len());
                }
            }
            other => panic!("unknown set {other}"),
        }
    }
    Ok(())
}
