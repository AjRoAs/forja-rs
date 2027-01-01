# forja-rs

[English](README.md)

<img src="assets/logo.svg" alt="Logo de forja: un escudo con un martillo que golpea un yunque" width="360">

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

El paquete se llama `forja-rs` y en el código se usa como `forja`:

```toml
[dependencies]
forja = { package = "forja-rs", path = "../forja-rs" }
```

## Hardware

| Dispositivo | Id | Estado |
|---|---|---|
| CPU | `cpu` | Probado en x86-64 |
| Microcontroladores, sin sistema operativo | `cpu` | Probado solo en QEMU, un Cortex-M4F: [EMBEBIDOS.md](docs/EMBEBIDOS.md) |
| GPU por Vulkan | `gpu:N` | Probado en NVIDIA y AMD |
| Navegador, por WebGPU | `gpu:0` | Probado en Chrome y Firefox sobre Linux, con [lecturas asíncronas](docs/BACKENDS.md#navegador) |
| Navegador, por WebGL 2 | `webgl` | Probado en Chrome (GPU real) y Firefox (por software) sobre Linux, para inferencia |
| Navegador, CPU en WebAssembly | `cpu` | Probado en Chrome y Firefox, un solo hilo |
| GPU por DX12 | `gpu:N` | Probado en NVIDIA y en una Radeon integrada, [en Windows](docs/BACKENDS.md#windows) |
| GPU por Metal | `gpu:N` | Sin probar |
| GPU NVIDIA por CUDA | `cuda:N` | Probado |
| GPU AMD por HIP (ROCm) | `hip:N` | Probado en una Radeon integrada |
| GPU por OpenCL | `opencl:N` | Probado en NVIDIA y en una Radeon integrada, [en Windows](docs/BACKENDS.md#windows) |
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
- **Abrir cualquier peso:** `io::Weights::open` reconoce por su contenido safetensors (también en varios archivos), GGUF, `.pt`/`.pth`/`.bin` y `.bpk`, o un directorio de Hugging Face. Da nombres, formas y tipos sin cargar, lee cada tensor cuando se pide, lo cuantiza al leerlo (`io::Recipe`, con reglas por nombre) y guarda el resultado. Las capas GPTQ, AWQ, bitsandbytes, NVFP4 y MX aparecen como un solo peso. También lee los adaptadores LoRA de PEFT y llama.cpp (`io::Adapter`), para fundirlos o dejarlos junto a los pesos. [Cómo se usa](docs/BACKENDS.md#pesos-de-cualquier-formato). Desde la terminal: `cargo run --release --example weights -- MODELO [SALIDA.gguf] --quant q4_k`.
- **Calcular en `f16` o `bf16`:** `forja::autocast(DType::F16, || ...)` usa cuBLAS y cuDNN en CUDA, rocBLAS en HIP y matrices cooperativas en Vulkan, si los hay; los tensores que ya son de ese tipo no necesitan pedirlo. `Device::set_tf32` hace lo mismo con `f32` redondeado. [Dónde y con qué precisión](docs/BACKENDS.md#media-precisión-y-tf32). [Cuánto gana](docs/COMPARATIVA.md#difusión-en-media-precisión).
- **Opciones comunes de los programas:** `forja::Setup` lee `--device`, `--dtype` (`f32`, `tf32`, `f16` o `bf16`) y `--quant`.
- **Un modelo en varios dispositivos:** `--device cuda:0+cpu` llena la GPU y deja el resto en la CPU, `20@cuda:0+cpu` fija cuántos bloques van a la GPU, `auto` lo decide midiendo, y `cuda:0,vae=hip:0` pone cada red de un programa en su sitio. Vale para CPU, GPU de distinto fabricante y NPU, y solo para inferencia. [Cómo se usa](docs/BACKENDS.md#un-modelo-en-varios-dispositivos).
- **Pesos cuantizados de Hugging Face:** `nn::QuantLinear::load` lee una capa GPTQ (2, 4 y 8 bits), AWQ, bitsandbytes (`NF4`, `FP4` y 8 bits), NVFP4, MXFP8 o MXFP6 por el nombre de sus tensores. `BlockWeight::quantize` crea pesos MX, NVFP4, `NF4` y `FP4`, y `forja::calibrate` calibra GPTQ y AWQ, que `QuantLinear::save` guarda para transformers. [Cómo funcionan](docs/BACKENDS.md#pesos-en-bloques-de-fuera-de-gguf).
- **Cuantización de ONNX:** `quantize_linear` y `dequantize_linear`, por tensor, por eje y por bloques.
- **Cuantizar con un esquema propio**, pesos y activaciones: `QuantScheme` elige tipo, simétrico o afín, y una escala por tensor, eje o bloque; `nn::Quantizer` lo aplica a un modelo entero por nombres de capa y `Graph::quantize`, a un modelo ONNX. En CPU, los productos y convoluciones de 8 bits se calculan en enteros. [Cómo se usa](docs/BACKENDS.md#cuantizar-pesos-y-activaciones). `Tensor::fake_quantize` redondea al avanzar y deja pasar el gradiente, para entrenar con cuantización (QAT).
- **Matriz de importancia:** `io::Imatrix` lee, escribe y calcula las de llama.cpp, y todos los formatos de GGUF la usan al cuantizar, con los mismos bytes que ggml.
- **Tipos:** `f32`, `f16`, `bf16`, `f64`, los cuatro `float8` de ONNX (E4M3FN y E5M2 con sus variantes FNUZ), `float4` E2M1, enteros con y sin signo de 2, 4, 8, 16, 32 y 64 bits, `bool` y los cuantizados de GGUF `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `TQ1_0`, `TQ2_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` e `IQ3_S`, byte a byte iguales a los de ggml ([una excepción](docs/BACKENDS.md#formatos-de-rejilla)). `layer.weight.convert(DType::Q4K)` cuantiza una capa, y `layer.weight.quantize(DType::IQ2_XXS, Some(&importancia))` usa una matriz de importancia.
- **Segundas derivadas:** `Tensor::backward_graph` da gradientes que se pueden volver a derivar, y `forja::functional`, `hessian`, `jacobian` y `jvp`. [Qué cubren](docs/BACKENDS.md#segundas-derivadas).
- **Funciones matemáticas:** además de las básicas, especiales (`lgamma`, `erfinv`, Bessel), cuantiles, histogramas y búsquedas, FFT en varios ejes, autovalores de matrices simétricas, pseudoinversa y exponencial de matrices, comparadas con PyTorch en `f32` y `f64`. `forja::distribution` da siete distribuciones con muestras, densidad, entropía y divergencia.
- **Capas:** lineal, convolución, embedding, normalizaciones, pooling, activaciones, atención multicabeza (propia y cruzada), encoder y decoder transformer (también paso a paso), LSTM, GRU y RNN. `nn::Init` para inicializar, LoRA por nombres, congelar parámetros, cambiar el modelo entero a evaluación (`ModuleExt::eval`), imprimirlo (`summary`) y configuraciones en JSON con `forja::config!`. Un modelo propio declara sus capas con `forja::submodules!`, sin macros de `derive`.
- **Para modelos de lenguaje:** `nn::attention` con GQA y máscara causal alineada para caché, `nn::Rope` (ángulos como los de ggml, con escalado lineal, `freq_factors`, YaRN y NTK), `Tensor::rms_norm`, `Tensor::gated_delta` (atención lineal de Qwen3.5), `nn::LatentAttention` (la atención MLA de DeepSeek V2 y V3, que solo guarda en caché su latente), Mamba 1 y 2, RWKV 6 y 7, `nn::Moe`, `Tensor::swiglu` y `nn::KvCache` (`f32`, `f16` o `Q8_0`), que escribe cada token en su sitio y calcula la atención sin copiarse (`KvCache::attention`; con ventana deslizante o tope en las puntuaciones, `KvCache::attention_with`; con los sumideros de gpt-oss, `KvCache::attention_with_sinks`, que sí la copia; para las capas de Gemma 4 que leen las claves y valores de otra, `KvCache::attention_over`). `nn::KvPool` junta las cachés de varias secuencias de distinta longitud, que entran y salen, y calcula un paso de todas en una pasada. `to_device` y `get_on` llevan una caché a la memoria del host y la traen de vuelta. Una secuencia entra en el pool tensor a tensor, así que no está dos veces en memoria. Si se acaba la memoria a mitad de un paso, las cachés conservan lo que tenían. El modelo, el tokenizador y el muestreo están en el crate aparte [inferllm-rs](https://github.com/AjRoAs/inferllm-rs).
- **Optimizadores:** `Sgd` (momento, Nesterov), `Adam`, `AdamW` (AMSGrad, decaimiento cauto), `AdaGrad`, `RmsProp`, `Adafactor`, `Lamb`, `Adan`, `Lion`, `Muon` y `Lbfgs` (con búsqueda de Wolfe), comparados con PyTorch, timm y transformers. También `RAdam`, `NAdam`, `Adamax`, `Adadelta`, `ASGD`, `Rprop`, `Lars` y `Adam8` (estado en 8 bits, como bitsandbytes), [menos probados](docs/PENDIENTE.md). Medias de pesos con `Ema` y `Swa`. Grupos de parámetros con su propio optimizador y tasa (`Groups`, `nn::ParamGroup`). Recorte de gradientes (`clip_grad_norm`, `clip_grad_norm_each`, `clip_grad_value`) y planificadores (`Schedule`: escalones, exponencial, coseno, lineal, calentamiento + coseno, Noam, combinados y `OneCycleLR`; `Plateau` para `ReduceLROnPlateau`).
- **Funciones de pérdida** (`forja::loss`): entropía cruzada con pesos, suavizado y clases ignoradas, BCE, KL, Huber, `smooth_l1`, de margen, tripletes, gaussiana, Poisson y estilo (`gram_matrix`), con las fórmulas de PyTorch; y `Ctc` y `Rnnt` para voz.
- **Precisión mixta:** con parámetros `bf16`/`f16`, `master_weights()` guarda una copia en `f32` para no perder los pasos pequeños, `state_dtype()` guarda las estadísticas del optimizador en un tipo más estrecho y `LossScaler` escala la pérdida como el `GradScaler` de PyTorch.
- **Entrenar a escala:** `io::save_checkpoint` y `io::load_checkpoint` guardan modelo, optimizador y lo que pida el bucle (paso, `Rng::state`): el entrenamiento reanudado da los mismos pesos, bit a bit. `Tensor::checkpoint` recalcula activaciones en vez de guardarlas. `linear.add_lora(rango, alpha, rng)` añade un adaptador LoRA como el de PEFT, también sobre pesos cuantizados, `merge_lora` lo funde y `io::save_lora` lo guarda para PEFT.
- **Entrenar en varios dispositivos**, aunque sean de distinto tipo: por datos (`parallel::DataParallel`), por capas (`parallel::Pipeline`), por tensores (`Device::sharded`) y entre procesos (`process::Group`). NCCL y RCCL se usan si están. [Cuál elegir y qué está probado](docs/BACKENDS.md#entrenar-en-varios-dispositivos).
- **Usar la GPU de otra máquina, opcional:** el crate [`forja-remote`](crates/forja-remote/README.es.md) la abre como un dispositivo más, `remote:HOST:0`, también desde el navegador, y trae el servidor. `Cluster` junta varias máquinas. Entrenar da los mismos pesos que en local, bit a bit. El tráfico va sin cifrar.
- **Modelos ONNX:** `forja::graph` los lee sin dependencias, con subgrafos (`If`, `Loop`, `Scan`), secuencias y funciones, pliega constantes y normalizaciones, y los ejecuta en cualquier dispositivo. Pasa 2156 de los 2228 [tests oficiales](docs/ONNX.md). En las NPU de Qualcomm (QNN) e Intel (OpenVINO) el modelo se compila entero, sin volver a la CPU entre operaciones. Ejemplo: `cargo run --release --example onnx_model -- model.onnx --device qnn`. Si no cabe en la GPU, `--device cuda:0+cpu` (`Session::split`) lo [corta entre varios dispositivos](docs/BACKENDS.md#un-modelo-en-varios-dispositivos). Con `Graph::calibrate`, un modelo pasa a 8 bits para el Google Coral, o a un archivo de TensorFlow Lite con `Graph::to_tflite`.
- **Pesos de PyTorch y de Burn:** `io::PtFile` lee `.pt`/`.pth` (zip, *legacy* y el TAR de 0.1) con un lector de pickle propio que no ejecuta nada (los argumentos de entrenamiento, `argparse.Namespace`, se leen como un diccionario), leyendo cada tensor cuando se pide; `io::BurnPack` e `io::burnpack::save` leen y escriben el `.bpk` de Burn; `io::Remap` renombra, filtra, traspone y carga en parte con un informe. ResNet-18 de torchvision (sus dos `.pth`), all-MiniLM-L6-v2 y bert-tiny dan la salida de PyTorch en CPU, Vulkan, CUDA, HIP y OpenCL (`examples/pt`, `scripts/check_pt_models.py`).
- **Pesos:** safetensors, con nombres y formas de PyTorch para las capas básicas. Cada tensor conserva su tipo. El formato no admite los bloques GGUF ni los enteros de 2 y 4 bits. `F4E2M1` requiere un número par de elementos.
- **Datos:** el crate [`forja-data`](crates/forja-data/README.es.md) da lotes en varios hilos con orden reproducible y reanudable, transformaciones, aumentos en el dispositivo, carpetas de imágenes, audio y texto, SQLite, Parquet, Hugging Face sin Python y MNIST, CIFAR, AG News y Speech Commands.
- **Bucle de entrenamiento, opcional:** el crate [`forja-train`](crates/forja-train/README.es.md) da épocas, validación, métricas, checkpoints (los últimos, los mejores), parada temprana, registros y un panel en el terminal, en uno o varios dispositivos. Un entrenamiento interrumpido sigue en el mismo lote y da los mismos pesos, bit a bit.
- **Aprendizaje por refuerzo, opcional:** el crate [`forja-rl`](crates/forja-rl/README.es.md) da entornos, políticas, memoria de transiciones, entornos en paralelo, DQN, PPO, A2C y SAC. `cargo run --release -p forja-rl --example cartpole` resuelve CartPole en segundos.
- **Fusión automática:** en GPU, las cadenas de operaciones elemento a elemento corren en un solo kernel generado, con los mismos bits que sueltas. `Device::set_fusion` la apaga. [Cómo funciona](docs/BACKENDS.md#fusión-automática).
- **Grafos a partir de código:** `Graph::capture` graba un modelo escrito con las capas de forja-rs y lo compila entero para una NPU, como si viniera de ONNX. [Cómo se usa](docs/BACKENDS.md#modelos-escritos-en-forja-rs-como-grafo).
- **Guardar en ONNX:** `Capture` y `Graph::save_onnx` escriben ese modelo para usarlo en onnxruntime u otro programa, con el lote libre.
- **Medir:** `forja::profile::Profile` dice cuánto tarda cada capa y cada kernel en el reloj del dispositivo, y qué parte de su límite alcanza. Ejemplo: `cargo run --release --example profile -- transformer cuda:0`.
- **Repartir con medidas:** `forja::links` mide la latencia y el ancho de banda entre dispositivos, memoria y disco; `forja::flow`, lo que cruza entre capas y el mejor reparto; y `forja::stream` acelera las copias. [Cómo se usan y qué falta por probar](docs/BACKENDS.md#medir-enlaces-y-elegir-el-reparto).
- **Controlar el dispositivo:** memoria usada y máxima, límite de memoria, temperatura y vatios, qué API llevan a la misma tarjeta, [errores de memoria capturables](docs/BACKENDS.md#medir-errores-y-memoria) y kernels compilados guardados en disco. `Device::external` admite un backend escrito fuera de forja-rs o un dispositivo de `wgpu` que ya abrió el programa.
- **Visión:** el crate [`forja-vision`](crates/forja-vision/README.es.md) da morfología, filtros, color, componentes conexas, transformaciones afines y guardar imágenes, comprobado contra OpenCV, y redimensiona imágenes de 8 bits igual que Pillow y torchvision, bit a bit.
- **Audio:** el crate [`forja-audio`](crates/forja-audio/README.es.md) da filtros mel, los espectrogramas log-mel de Whisper y NeMo y el fbank de Kaldi, comprobados contra librosa, transformers y torchaudio.
- **Métricas:** el crate [`forja-metrics`](crates/forja-metrics/README.es.md) da clasificación, regresión, texto, PSNR, SSIM, Dice, LPIPS, DISTS, FID y A-FINE, por lotes y comprobadas contra scikit-learn, torchmetrics y las implementaciones originales.
- **GGUF:** `io::gguf::Gguf::open` lee los metadatos y luego cada tensor cuando se pide, en su tipo. `io::gguf::save` escribe archivos que llama.cpp carga.

## Límites

- Las segundas derivadas no cubren CTC ni RNN-T.
- Repartir el entrenamiento entre GPU no se ha probado con dos iguales, así que no hay medidas de cuánto acelera. Con dispositivos muy distintos suele ir más lento que solo con el rápido: sirve para lo que no cabe en uno.
- `f64`, `i64` y `u64` calculan en 64 bits en la CPU y en las NPU. Las GPU los guardan enteros pero calculan en `f32` o `i32`: avisan una vez al cargar valores que pierden precisión, y los enteros que no caben saturan. `Device::computes` dice cuál es el caso. Los números de `x * 0.1` son `f32`: con tensores `f64`, usa `x.mul_f64(0.1)`. `matmul_t` lee directamente pesos `f16`, `bf16` y cuantizados.
- Los pesos cuantizados no se entrenan, aunque los gradientes los atraviesan.
- La atención en una pasada solo cubre las llamadas sin máscara explícita (causal o no) y sin gradientes; con máscara o al entrenar se compone. En WebGL, además, la caché se copia entera en cada token.
- `Conv2d` no tiene grupos ni dilatación: para eso está `nn::Conv`.
- `Tensor::gelu` es la aproximación tanh; la exacta, la de PyTorch por defecto, es `gelu_erf` (o `nn::Activation::Gelu`). `nn::TransformerBlock` usa la aproximada; `nn::TransformerEncoder`, la exacta.
- En las máscaras booleanas de forja-rs `true` es visible, como en PyTorch y al revés que en Burn.
- Las formas incompatibles hacen `panic!`; abrir un dispositivo o leer un archivo devuelve `Result`. Si la GPU se queda sin memoria, la operación hace `panic!` salvo dentro de `forja::attempt`, que devuelve el error.

## Pruebas

```sh
cargo test                                      # todos los dispositivos visibles
cargo test --profile quick                      # lo mismo, compila unas 10 veces antes; no sirve para medir velocidad
FORJA_TEST_DEVICES=cuda:0,xdna cargo test       # solo algunos; falla si no existen
cargo test --no-default-features --features std # solo CPU
cargo test --no-default-features                # sin la biblioteca estándar, como en un microcontrolador
```

`tests/dtypes.rs` compara los formatos cuantizados con ggml. `tests/calibrate.rs` compara GPTQ y AWQ con GPTQModel y AutoAWQ, y las matrices de importancia con los archivos de llama.cpp. `tests/blocks.rs` compara los de fuera de GGUF con torchao, microxcaling, bitsandbytes, GPTQModel y ONNX, y ejecuta capas de modelos reales. `tests/quantization.rs` compara los esquemas con torchao y los modelos en 8 bits con onnxruntime. `tests/llm.rs` lee un GGUF escrito por gguf-py con todos los tipos y compara sus valores y la RoPE, también con YaRN, con ggml (`scripts/gen_llm_fixtures.py`), y la atención con caché con la atención entera. `tests/decoder.rs` compara la atención, RMSNorm, SwiGLU y la RoPE en una pasada con bucles en `f64`, y comprueba que escribir en la caché no cambia lo leído antes ni sus clones. `tests/torch_parity.rs` compara con PyTorch cada operación, sus gradientes y 8 pasos de entrenamiento de un transformer. `tests/training.rs` comprueba que reanudar da los mismos pesos y compara con PyTorch planificadores, recorte de gradientes y LoRA.

## Documentación

- La API: `cargo doc --open -p forja-rs`. La primera página es una guía con ejemplos.
- [Instrucciones para agentes](AGENTS.md), y para quien quiera cambiar forja-rs: dónde está cada cosa, reglas, cómo probar y trampas.
- [Microcontroladores y `no_std`](docs/EMBEBIDOS.md): qué funciona, cuánto ocupa y cómo probarlo en QEMU.
- [Backends](docs/BACKENDS.md): requisitos, estado y cómo probar cada uno.
- [Comparativa con PyTorch y Burn](docs/COMPARATIVA.md): funciones y tiempos.
- [Tests de ONNX](docs/ONNX.md): qué operadores pasan.
- [Paridad con Burn](docs/PARIDAD-BURN.md): cada función de Burn y su estado en forja-rs.
- [Usar forja-rs desde un programa de Burn](docs/MIGRAR-DE-BURN.md): el backend `burn-forja`.
- Tiempos de cada operación: [contra PyTorch](docs/OPERACIONES.md), [contra las demás librerías](docs/OPERACIONES-LIBRERIAS.md), [la primera llamada](docs/OPERACIONES-PRIMERA.md) y [cómo se miden](docs/operaciones/LEEME.md).

Qué falta y qué sigue:

- [Hoja de ruta](docs/HOJA_DE_RUTA.md): objetivo, reglas de diseño y fases.
- [Plan](docs/PLAN.md): las etapas para alcanzar a otras librerías, y cuáles están hechas.
- [Tareas](docs/TAREAS.md), con su [detalle](docs/TAREAS-DETALLE.md): lo que está por hacer, por tipo.
- [Pendiente](docs/PENDIENTE.md): hardware sin probar y límites de cada parte.
- [Funciones de otras librerías que faltan](docs/PARIDAD-PENDIENTE.md).
- [Techo de los productos de 8 bits en CUDA](docs/TECHO-PROMPTS-CUDA.md): el estudio detrás de una de las decisiones pendientes.

## Añadir hardware

Implementa el trait `Backend` (`src/backend/mod.rs`): 13 métodos obligatorios y el resto opcionales: versiones en una pasada de lo que, si faltan, se compone con los obligatorios. [BACKENDS.md](docs/BACKENDS.md#operaciones-en-una-pasada) dice cuáles hay y qué backend tiene cada una. El autograd, las capas y los optimizadores no cambian.

## Licencia

[MIT](LICENSE). Lo que viene de otros proyectos conserva la suya: [THIRD_PARTY.md](THIRD_PARTY.md).
