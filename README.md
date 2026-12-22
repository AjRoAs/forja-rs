# forja

Librería pequeña de tensores, autograd y redes neuronales en Rust. El mismo modelo entrena e infiere en CPU y GPU.

```rust
use forja::{Device, Rng, Tensor, nn::{Linear, Module}, optim::AdamW};

let device = Device::best(); // o Device::cpu(), Device::gpu(0)
let mut rng = Rng::new(0);
let model = Linear::new(4, 2, true, &mut rng, &device);
let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);

let x = Tensor::randn(&[8, 4], &mut rng, &device);
let loss = model.forward(&x).cross_entropy(&[0, 1, 0, 1, 0, 1, 0, 1]);
opt.step(&loss.backward());
```

## Hardware

| Dispositivo | Vía | Estado |
|---|---|---|
| CPU x86-64 | `gemm` + Rayon | Probado |
| GPU NVIDIA y AMD, Linux | wgpu / Vulkan | Probado (RTX 5060 Ti, Radeon 880M) |
| GPU en Windows, macOS, Android | wgpu / DX12, Metal, Vulkan | Pasa `cargo check`, sin ejecutar (Linux ARM64 y RISC-V: igual) |
| NPU AMD XDNA (Linux) | ioctl de `amdxdna` | Solo detección |
| NPU Intel (Linux) | sysfs | Solo detección, sin probar |

`cargo run --example devices` lista lo que hay. Si falta una GPU, mira si `VK_ICD_FILENAMES` limita los drivers de Vulkan.

## Qué incluye

- **Tensores:** `f32`, densos, con broadcasting.
- **Capas:** `Linear`, `Conv2d`, `LayerNorm`, `Embedding`, `SelfAttention`, `TransformerBlock`, dropout y max-pooling.
- **Optimizadores:** `Sgd` con momento y `AdamW`.
- **Pesos:** safetensors, con nombres y formas de PyTorch para las capas básicas. F16, BF16 y F64 se convierten a `f32`.

## Límites

- No hay cuantización, `f16` nativo, segundas derivadas ni varias GPU a la vez.
- `Conv2d` no tiene grupos ni dilatación, y copia todas las ventanas: gasta mucha memoria con imágenes grandes.
- `gelu` es la aproximación tanh, no la versión exacta que PyTorch usa por defecto.
- Las formas incompatibles hacen `panic!`; abrir un dispositivo o leer un archivo devuelve `Result`.

## Pruebas

```sh
cargo test                        # CPU y todas las GPU visibles
cargo test --no-default-features  # solo CPU, sin wgpu
python scripts/gen_fixtures.py    # regenera las referencias con PyTorch
```

`tests/torch_parity.rs` compara con PyTorch cada operación, sus gradientes y 8 pasos de entrenamiento de un transformer.

## Rendimiento

Ryzen (Zen 5, 10 núcleos), mejor de 7, en ms. PyTorch 2.16 en la misma CPU.

| Operación | forja CPU | PyTorch CPU | RTX 5060 Ti | Radeon 880M |
|---|---|---|---|---|
| matmul 2048x2048 | 21 | 24 | 4.3 | 14 |
| conv2d 16x32x56x56, 64 filtros 3x3 | 10 | 2.3 | 1.9 | 5.3 |
| softmax 64x256x256 | 5.9 | 0.29 | 0.83 | 15 |
| suma de 4M | 1.1 | 0.52 | 0.21 | 0.89 |

| Entrenamiento | CPU | RTX 5060 Ti | Radeon 880M |
|---|---|---|---|
| `mnist`, 1 época (~98 % de acierto) | 5.7 s | 0.8 s | 2.5 s |
| `chars`, 200 pasos, 620k parámetros | 16.7 s | 2.2 s | 6.8 s |

## Añadir hardware

Implementa el trait `Backend` (`src/backend/mod.rs`): 12 métodos. El autograd, las capas y los optimizadores no cambian.
