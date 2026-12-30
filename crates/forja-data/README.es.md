# forja-data

[English](README.md)

Conjuntos de datos y carga de lotes para forja-rs. La paridad con `burn-dataset` y el `DataLoader` de Burn está en [PARIDAD-BURN.md](../../docs/PARIDAD-BURN.md).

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
        // Para guardar dónde va: `loader.state().to_string()`; para volver: `set_state`.
    }
    Ok(())
}
```

## Features

Sin ninguna: `Dataset`, `DataLoader`, `augment` (voltear, recortar, borrar, máscaras de espectrograma, ruido y *mixup*, en el dispositivo), transformaciones, memoria, CSV, JSON y `Frame`.

| Feature | Da | Dependencia |
|---|---|---|
| `vision` | `vision::ImageFolder`: PNG, JPEG, BMP, segmentación y COCO | `image` |
| `audio` | `audio::AudioFolder`, WAV | `hound` |
| `text` | `text::TextFolder`: UTF-8, UTF-16 y GB 18030 | `encoding_rs` |
| `sqlite` | `sqlite::SqliteDataset` y `SqliteWriter` | `libloading`, `rmp-serde`; la biblioteca SQLite **del sistema** |
| `network` | `download`, `archive` (`.gz`, `.tar.gz`) | `sha2`, `flate2`; el `curl` **del sistema** |
| `parquet` | `Frame::from_parquet` | `parquet` sin Arrow |
| `huggingface` | `huggingface::HuggingFace`, sin Python | las tres anteriores |
| `datasets` | MNIST, CIFAR-10 y 100, AG News, Speech Commands | `network`, `audio` |

`full` las activa todas. Nada pide un SDK ni un compilador de C.

## Orden y reanudación

El orden de una época y sus lotes salen solo de la semilla y el número de época. El número de hilos y la carga anticipada no los cambian. `LoaderState` guarda época y lote; `set_state` rechaza el estado de un cargador con otra semilla o con otro número de elementos o lotes. No detecta que los datos hayan cambiado sin cambiar de tamaño.

## Descargas

- Se guardan en `FORJA_DATA`, o en `forja-data` dentro de la carpeta de caché del usuario.
- Cada archivo tiene su SHA-256 en el código (los de Hugging Face, el que da el Hub) y solo toma su nombre si coincide.
- Al descomprimir solo se crean ficheros y carpetas dentro del destino: rutas absolutas, `..` y enlaces son un error, y hay un tope de tamaño.
- La suma se comprueba al descargar, no cada vez que se abre.

## Límites

- `SqliteDataset` necesita SQLite instalado (`FORJA_SQLITE_LIB` elige otra). En Windows se prueba `winsqlite3.dll`; no se ha ejecutado.
- Solo se ha probado en Linux. En el navegador no hay ni hilos ni `curl`.
- Parquet: `zstd` no está (su crate compila C).
- `Frame` no es un DataFrame de Polars: no filtra ni agrega.
- CIFAR-10 se lee en el orden de `data_batch_1..5`, el de torchvision; el Parquet del Hub tiene los mismos elementos en otro orden.
- Hugging Face: falla si el conjunto no tiene conversión a Parquet (como `google/speech_commands`). El listado en páginas, desde 1000 ficheros, solo se ha probado con respuestas simuladas.
- `augment` trabaja con lotes que ya son tensores; no hay giros ni cambios de color al azar (los giros fijos, en `forja-vision`). Solo se ha ejecutado en la CPU.

## Pruebas

```sh
cargo test --release -p forja-data --features full      # loader en cada dispositivo visible
python scripts/gen_data_fixtures.py                     # regenera tests/data (Pillow, PyArrow, msgpack)
cargo run --release -p forja-data --features full --example check_datasets   # descarga unos 3 GB
python scripts/check_datasets.py --speech DIR           # las mismas sumas, de otras fuentes
```
