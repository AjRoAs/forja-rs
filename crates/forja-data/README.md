# forja-data

[Español](README.es.md)

Datasets and batch loading for forja-rs. Parity with `burn-dataset` and Burn's `DataLoader` is in [PARIDAD-BURN.md](../../docs/en/PARIDAD-BURN.md).

```rust
use forja::{Device, Tensor};
use forja_data::datasets::{self, MnistItem, Split};
use forja_data::{DataLoader, Result};

fn main() -> Result<()> {
    let device = Device::best();
    let loader = DataLoader::builder(|items: Vec<MnistItem>, d: &Device| {
        let n = items.len();
        let pixels = items.iter().flat_map(|i| &i.image).map(|&p| f32::from(p) / 255.0);
        let labels: Vec<i32> = items.iter().map(|i| i.label.into()).collect();
        (Tensor::from_vec(pixels.collect(), &[n, 784], d), Tensor::from_i32(labels, &[n], d))
    })
    .batch_size(64)
    .shuffle(1)
    .num_workers(4)
    .device(&device)
    .build(datasets::mnist(Split::Train)?);

    for batch in loader.iter() {
        let (_images, _labels) = batch?;
        // To save where it is: `loader.state().to_string()`; to go back: `set_state`.
    }
    Ok(())
}
```

## Features

Without any: `Dataset`, `DataLoader`, `augment` (flip, crop, erase, spectrogram masks, noise and mixup, on the device), transforms, memory, CSV, JSON and `Frame`.

| Feature | Gives | Dependency |
|---|---|---|
| `vision` | `vision::ImageFolder`: PNG, JPEG, BMP, segmentation and COCO | `image` |
| `audio` | `audio::AudioFolder`, WAV | `hound` |
| `text` | `text::TextFolder`: UTF-8, UTF-16 and GB 18030 | `encoding_rs` |
| `sqlite` | `sqlite::SqliteDataset` and `SqliteWriter` | `libloading`, `rmp-serde`; the **system** SQLite library |
| `network` | `download`, `archive` (`.gz`, `.tar.gz`) | `sha2`, `flate2`; the **system** `curl` |
| `parquet` | `Frame::from_parquet` | `parquet` without Arrow |
| `huggingface` | `huggingface::HuggingFace`, without Python | the previous three |
| `datasets` | MNIST, CIFAR-10 and 100, AG News, Speech Commands | `network`, `audio` |

`full` enables them all. Nothing asks for an SDK or a C compiler.

## Order and resuming

The order of an epoch and its batches comes only from the seed and the epoch number. The number of threads and prefetching do not change them. `LoaderState` saves epoch and batch; `set_state` rejects the state of a loader with another seed or with another number of elements or batches. It does not detect that the data changed without changing size.

## Downloads

- They are saved in `FORJA_DATA`, or in `forja-data` inside the user's cache folder.
- Each file has its SHA-256 in the code (those from Hugging Face, the one the Hub gives) and only takes its name if it matches.
- Extraction only creates files and folders inside the destination: absolute paths, `..` and links are an error, and there is a size cap.
- The checksum is verified on download, not every time the file is opened.

## Limits

- `SqliteDataset` needs SQLite installed (`FORJA_SQLITE_LIB` chooses another). On Windows `winsqlite3.dll` is tried; it has not been run.
- It has only been tested on Linux. In the browser there are neither threads nor `curl`.
- Parquet: `zstd` is not there (its crate compiles C).
- `Frame` is not a Polars DataFrame: it does not filter or aggregate.
- CIFAR-10 is read in the order of `data_batch_1..5`, that of torchvision; the Hub's Parquet has the same elements in another order.
- Hugging Face: it fails if the dataset has no Parquet conversion (like `google/speech_commands`). The listing in pages, from 1000 files on, has only been tested with simulated responses.
- `augment` works on batches that are already tensors; there are no random rotations or colour changes (fixed rotations are in `forja-vision`). It has only been run on the CPU.

## Tests

```sh
cargo test --release -p forja-data --features full      # loader on each visible device
python scripts/gen_data_fixtures.py                     # regenerates tests/data (Pillow, PyArrow, msgpack)
cargo run --release -p forja-data --features full --example check_datasets   # downloads about 3 GB
python scripts/check_datasets.py --speech DIR           # the same checksums, from other sources
```
