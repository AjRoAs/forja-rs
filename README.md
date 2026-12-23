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
| Navegador, por WebGPU | `gpu:0` | Probado en Chrome y Firefox sobre Linux, con [lecturas asíncronas](docs/BACKENDS.md#navegador) |
| Navegador, por WebGL 2 | `webgl` | Probado en Chrome (GPU real) y Firefox (por software) sobre Linux, para inferencia |
| Navegador, CPU en WebAssembly | `cpu` | Probado en Chrome y Firefox, un solo hilo |
| GPU por Metal o DX12 | `gpu:N` | Sin probar |
| GPU NVIDIA por CUDA | `cuda:N` | Probado |
| GPU AMD por HIP (ROCm) | `hip:N` | Probado en una Radeon integrada |
| GPU por OpenCL | `opencl:N` | Probado en NVIDIA |
| NPU AMD XDNA 2 (Linux) | `xdna` | Probado, solo productos de matrices |
| NPU y GPU Intel | `openvino:NPU`, `openvino:GPU` | Sin probar en Intel; productos de matrices y modelos ONNX enteros |
| NPU Apple | `coreml` | Nunca ejecutado, solo productos de matrices |
| NPU Qualcomm | `qnn` | Probado solo en emulador; productos de matrices y modelos ONNX enteros |
| Google Coral (Edge TPU) | `coral:N` | Nunca ejecutado en un Coral; modelos ONNX enteros en 8 bits, solo inferencia |
| CPU con TensorFlow Lite | `tflite` | Probado; los mismos modelos en 8 bits, para comprobarlos sin un Coral |

`cargo run --example devices` lista lo que hay en tu máquina. Detalles y requisitos en [docs/BACKENDS.md](docs/BACKENDS.md).

**Rust puro:** se compila con `cargo build`, sin SDK ni compilador de C. Los drivers de cada fabricante se cargan al arrancar, si existen. Los programas que corren dentro del chip no son Rust: WGSL, un archivo en C que compila el driver, PTX y un binario para la NPU de AMD.

## Qué incluye

- **Tensores:** densos, con broadcasting.
- **Tipos:** `f32`, `f16`, `bf16`, `f64`, los cuatro `float8` de ONNX (E4M3FN y E5M2 con sus variantes FNUZ), `float4` E2M1, enteros con y sin signo de 2, 4, 8, 16, 32 y 64 bits, `bool` y los cuantizados de GGUF `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `TQ1_0` y `TQ2_0`, byte a byte iguales a los de ggml. `layer.weight.convert(DType::Q4K)` cuantiza una capa.
- **Capas:** `Linear`, `Conv2d`, `LayerNorm`, `Embedding`, `SelfAttention`, `TransformerBlock`, dropout y max-pooling.
- **Optimizadores:** `Sgd` con momento y `AdamW`, con recorte de gradientes (`clip_grad_norm`, `clip_grad_value`) y planificadores (`Schedule`: escalones, exponencial, coseno, lineal, calentamiento + coseno), con las fórmulas de PyTorch.
- **Entrenar a escala:** `io::save_checkpoint` y `io::load_checkpoint` guardan modelo, optimizador y lo que pida el bucle (paso, `Rng::state`): el entrenamiento reanudado da los mismos pesos, bit a bit. `Tensor::checkpoint` recalcula activaciones en vez de guardarlas. `linear.add_lora(rango, alpha, rng)` añade un adaptador LoRA como el de PEFT, también sobre pesos cuantizados, y `merge_lora` lo funde. `parallel::DataParallel` entrena en varios dispositivos a la vez, aunque sean de distinto tipo.
- **Modelos ONNX:** `forja::graph` los lee sin dependencias, pliega constantes y normalizaciones, y los ejecuta en cualquier dispositivo. En las NPU de Qualcomm (QNN) e Intel (OpenVINO) el modelo se compila entero, sin volver a la CPU entre operaciones. Ejemplo: `cargo run --release --example onnx_model -- model.onnx --device qnn`. Con `Graph::calibrate`, un modelo pasa a 8 bits para el Google Coral, o a un archivo de TensorFlow Lite con `Graph::to_tflite`.
- **Pesos:** safetensors, con nombres y formas de PyTorch para las capas básicas. Cada tensor conserva su tipo. El formato no admite los bloques GGUF ni los enteros de 2 y 4 bits. `F4E2M1` requiere un número par de elementos.

## Límites

- No hay segundas derivadas. Varias GPU solo con paralelismo de datos: cada una guarda el modelo entero y los gradientes pasan por la CPU en cada paso, así que solo compensa con GPU parecidas y pasos largos.
- `f64`, `i64` y `u64` conservan sus 8 bytes al guardarse, pero las operaciones calculan en `f32` o `i32`. Al cargar valores que pierden precisión se avisa una vez por carril. Los enteros que no caben en `i32` saturan. `matmul_t` lee directamente pesos `f16`, `bf16` y cuantizados.
- Los pesos cuantizados no se entrenan, aunque los gradientes los atraviesan. Todavía no se leen archivos GGUF.
- `Conv2d` no tiene grupos ni dilatación. En GPU sus gradientes copian todas las ventanas (en Vulkan, también hacia delante): gastan mucha memoria con imágenes grandes.
- `gelu` es la aproximación tanh, no la versión exacta que PyTorch usa por defecto.
- Las formas incompatibles hacen `panic!`; abrir un dispositivo o leer un archivo devuelve `Result`.

## Pruebas

```sh
cargo test                                      # todos los dispositivos visibles
FORJA_TEST_DEVICES=cuda:0,xdna cargo test       # solo algunos; falla si no existen
cargo test --no-default-features                # solo CPU
```

`tests/dtypes.rs` compara los formatos cuantizados con ggml. `tests/torch_parity.rs` compara con PyTorch cada operación, sus gradientes y 8 pasos de entrenamiento de un transformer. `tests/training.rs` comprueba que reanudar da los mismos pesos y compara con PyTorch planificadores, recorte de gradientes y LoRA.

## Documentación

- [Backends](docs/BACKENDS.md): requisitos, estado y cómo probar cada uno.
- [Comparativa con PyTorch y Burn](docs/COMPARATIVA.md): funciones y tiempos.
- [Pendiente](docs/PENDIENTE.md).

## Añadir hardware

Implementa el trait `Backend` (`src/backend/mod.rs`): 13 métodos obligatorios y 7 opcionales (producto con pesos empaquetados, softmax, conv2d con sus dos gradientes y max_pool2d con el suyo, cada uno en una pasada). La CPU los tiene todos; CUDA, HIP y OpenCL, softmax y conv2d hacia delante. El autograd, las capas y los optimizadores no cambian.
