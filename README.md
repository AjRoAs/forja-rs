# forja

Librería pequeña de tensores, autograd y redes neuronales en Rust. El mismo modelo entrena e infiere en CPU, GPU y NPU.

```rust
use forja::{Device, Rng, Tensor, nn::{Linear, Module}, optim::AdamW};

let device = Device::best(); // o Device::open("cuda:0")?
let mut rng = Rng::new(0);
let model = Linear::new(4, 2, true, &mut rng, &device);
let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);

let x = Tensor::randn(&[8, 4], &mut rng, &device);
let loss = model.forward(&x).cross_entropy(&[0, 1, 0, 1, 0, 1, 0, 1]);
opt.step(&loss.backward());
```

## Hardware

| Dispositivo | Id | Estado |
|---|---|---|
| CPU | `cpu` | Probado en x86-64 |
| GPU por Vulkan | `gpu:N` | Probado en NVIDIA y AMD |
| GPU por Metal o DX12 | `gpu:N` | Sin probar |
| GPU NVIDIA por CUDA | `cuda:N` | Probado |
| GPU AMD por HIP (ROCm) | `hip:N` | Probado en una Radeon integrada |
| GPU por OpenCL | `opencl:N` | Probado en NVIDIA |
| NPU AMD XDNA 2 (Linux) | `xdna` | Probado, solo productos de matrices |
| NPU y GPU Intel | `openvino:NPU`, `openvino:GPU` | Sin probar en Intel, solo productos de matrices |
| NPU Apple | `coreml` | Nunca ejecutado, solo productos de matrices |
| NPU Qualcomm | `qnn` | Probado solo en emulador, solo productos de matrices |

`cargo run --example devices` lista lo que hay en tu máquina. Detalles y requisitos en [docs/BACKENDS.md](docs/BACKENDS.md).

**Rust puro:** se compila con `cargo build`, sin SDK ni compilador de C. Los drivers de cada fabricante se cargan al arrancar, si existen. Los programas que corren dentro del chip no son Rust: WGSL, un archivo en C que compila el driver, PTX y un binario para la NPU de AMD.

## Qué incluye

- **Tensores:** `f32`, densos, con broadcasting.
- **Capas:** `Linear`, `Conv2d`, `LayerNorm`, `Embedding`, `SelfAttention`, `TransformerBlock`, dropout y max-pooling.
- **Optimizadores:** `Sgd` con momento y `AdamW`.
- **Pesos:** safetensors, con nombres y formas de PyTorch para las capas básicas. F16, BF16 y F64 se convierten a `f32`.

## Límites

- No hay cuantización, `f16` nativo, segundas derivadas ni varias GPU a la vez.
- `Conv2d` no tiene grupos ni dilatación. En GPU sus gradientes copian todas las ventanas (en Vulkan, también hacia delante): gastan mucha memoria con imágenes grandes.
- `gelu` es la aproximación tanh, no la versión exacta que PyTorch usa por defecto.
- Las formas incompatibles hacen `panic!`; abrir un dispositivo o leer un archivo devuelve `Result`.

## Pruebas

```sh
cargo test                                      # todos los dispositivos visibles
FORJA_TEST_DEVICES=cuda:0,xdna cargo test       # solo algunos; falla si no existen
cargo test --no-default-features                # solo CPU
```

`tests/torch_parity.rs` compara con PyTorch cada operación, sus gradientes y 8 pasos de entrenamiento de un transformer.

## Documentación

- [Backends](docs/BACKENDS.md): requisitos, estado y cómo probar cada uno.
- [Comparativa con PyTorch y Burn](docs/COMPARATIVA.md): funciones y tiempos.
- [Pendiente](docs/PENDIENTE.md).

## Añadir hardware

Implementa el trait `Backend` (`src/backend/mod.rs`): 12 métodos obligatorios y 6 opcionales (softmax, conv2d con sus dos gradientes y max_pool2d con el suyo, cada uno en una pasada). La CPU los tiene todos; CUDA, HIP y OpenCL, softmax y conv2d hacia delante. El autograd, las capas y los optimizadores no cambian.
