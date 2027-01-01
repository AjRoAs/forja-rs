# forja-rs frente a PyTorch y Burn

[English](en/COMPARATIVA.md)

Diciembre de 2026: PyTorch 2.16.0 y Burn 0.23.0-pre.4. forja-rs es mucho más pequeña que las dos; esta tabla dice qué falta. La lista completa de la API de Burn, función a función, está en [PARIDAD-BURN.md](PARIDAD-BURN.md).

- ✅ incluido
- 🟡 parcial o sin probar en ese hardware
- ❌ no está

## Hardware

| | forja-rs | PyTorch | Burn |
|---|---|---|---|
| CPU | ✅ | ✅ | ✅ |
| CUDA | ✅ | ✅ | ✅ |
| ROCm / HIP | ✅ | ✅ | ✅ |
| Metal | 🟡 sin probar | ✅ MPS | ✅ |
| Vulkan | ✅ | 🟡 solo inferencia, con ExecuTorch | ✅ |
| OpenCL | ✅ | ❌ | ❌ |
| GPU Intel | 🟡 sin probar | ✅ XPU | ✅ Vulkan |
| Navegador (WebGPU) | ✅ Chrome y Firefox en Linux | 🟡 experimental, con ExecuTorch | ✅ |
| Navegador (WebGL 2) | ✅ inferencia; probado en Linux | ❌ | ❌ solo WebGPU, o CPU en WebAssembly |
| NPU AMD | ✅ solo productos de matrices | ❌ | ❌ |
| NPU Intel | 🟡 sin probar; modelos ONNX enteros con OpenVINO | 🟡 solo inferencia, con ExecuTorch | ❌ |
| NPU Apple | 🟡 nunca ejecutado | 🟡 solo inferencia, con ExecuTorch | ❌ |
| NPU Qualcomm | 🟡 solo en emulador; modelos ONNX enteros | 🟡 solo inferencia, con ExecuTorch | ❌ |
| Google Coral (Edge TPU) | 🟡 nunca ejecutado; modelos ONNX enteros en 8 bits | 🟡 solo exportando a TensorFlow Lite con otras herramientas | ❌ |
| Compila sin SDK ni C++ | ✅ | ❌ | 🟡 según el backend: ROCm pide las cabeceras de HIP |
| Dispositivos sin sistema operativo (`no_std`) | 🟡 en CPU, con [entrenamiento y todos los tipos](EMBEBIDOS.md); probado solo en QEMU, y no en Cortex-M0 | 🟡 con ExecuTorch | ✅ en CPU, con `burn-flex`, también en Cortex-M0; sus pruebas compilan para ARM pero se ejecutan en el PC |

ExecuTorch es un proyecto aparte de PyTorch para ejecutar modelos ya entrenados. ❌ significa que no aparece en la documentación oficial; puede haber extensiones de terceros.

## Funciones

| | forja-rs | PyTorch | Burn |
|---|---|---|---|
| Autograd | ✅ | ✅ | ✅ |
| Segundas derivadas | ✅ `backward_graph`, `hessian`, `jacobian` y `jvp`, salvo en CTC y RNN-T ([detalle](BACKENDS.md#segundas-derivadas)) | ✅ | ❌ su documentación dice que solo hay de primer orden |
| Tipos de datos | 🟡 `f32`, `f16`, `bf16`, `f64`, cuatro `float8`, `float4`, enteros de 2 a 64 bits y `bool`; cálculo en `f32`/`i32`, y en `f64`/`i64`/`u64` en CPU y NPU, no en GPU | ✅ | ✅ |
| Pesos GPTQ, AWQ, bitsandbytes, NVFP4 y MX | ✅ lee los de Hugging Face; calibra GPTQ y AWQ | ✅ con una biblioteca por formato | 🟡 cuantiza en MXFP4 y NVFP4; no lee GPTQ, AWQ ni bitsandbytes |
| Cuantización | 🟡 pesos en 22 formatos de GGUF, con matriz de importancia; esquema propio para pesos y activaciones, calibración y modelos enteros, sin guardar sus códigos en archivo; productos enteros solo en CPU; QAT por tensor (`Tensor::fake_quantize`), sin aplicarlo a un modelo entero | ✅ | 🟡 esquema propio, calibración y modelos enteros; sin QAT ni productos enteros, según su libro |
| Compilación o fusión de operaciones | 🟡 fusión automática de cadenas elemento a elemento en GPU, también al entrenar ([tiempos](#fusión-automática)), y captura de un modelo como grafo; en CPU no hay fusión. Grafos ONNX: plegado de constantes y de normalizaciones, `MatMul`+`Add` y traspuestas fusionadas; compilados enteros por QNN y OpenVINO | ✅ | ✅ |
| Perfilado por capa | ✅ por capa y kernel, con gradientes, en el reloj del dispositivo y con el límite de este; se guarda y se compara. Una GPU cada vez | ✅ `torch.profiler` | ✅ `burn-instrument`, también con varias GPU |
| Errores de la GPU capturables | ✅ `forja::attempt` | ✅ `torch.cuda.OutOfMemoryError` | ✅ `Result` en las lecturas |
| Kernels compilados en disco | ✅ HIP, OpenCL, Vulkan y los propios de CUDA | ✅ los de `torch.compile`; los demás ya vienen compilados | ✅, y las variantes elegidas midiendo |
| Varias GPU | 🟡 por datos, por capas (también en tubería), por tensores y entre procesos ([cómo](BACKENDS.md#entrenar-en-varios-dispositivos)); el estado del optimizador se reparte entre procesos (`ShardedOptimizer`, y `Learner::shard_optimizer` en `forja-train`). Sin probar con dos GPU iguales | ✅ | ✅ los tensores repartidos, experimentales |
| Un modelo entre CPU, GPU y NPU, para inferencia | ✅ por bloques, a mano, según la memoria libre o midiendo; y redes distintas a la vez, cada una en su dispositivo | 🟡 `device_map` de accelerate, por memoria y sin medir | 🟡 a mano, moviendo módulos y tensores |
| Reanudar un entrenamiento | ✅ modelo, optimizador y generador en un archivo; reanudado da los mismos pesos, bit a bit. Con `ShardedOptimizer`, en un bucle propio, se guarda además una partición por proceso | ✅ | ✅ |
| Gradientes de solo algunos tensores | ✅ `Tensor::backward_to`; no calcula los demás | ✅ `torch.autograd.grad` | ❌ `backward` los calcula todos; se evita con `detach` |
| Recorte de gradientes | ✅ por la norma conjunta, por la de cada parámetro y por valor | ✅ | ✅ |
| Planificadores de la tasa de aprendizaje | ✅ escalones, exponencial, coseno, lineal, en secuencia, Noam, producto, suma y media, `OneCycleLR` (también el momento) y `ReduceLROnPlateau` (`Plateau`) | ✅ | 🟡 escalones, exponencial, coseno, lineal, en secuencia, Noam y combinados; ❌ `ReduceLROnPlateau`, `OneCycleLR` |
| Grupos de parámetros | ✅ `Groups` y `ParamGroup`: otro optimizador, tasa o decaimiento por grupo, elegido por nombre, patrón o submódulo | ✅ | ✅ |
| Precisión mixta | 🟡 copia maestra en `f32`, estado del optimizador en `bf16`/`f16` y escalado dinámico de la pérdida (`LossScaler`); `autocast` para productos en CUDA, HIP y Vulkan, y para convoluciones (al entrenar, solo en CUDA); sin estado cuantizado | ✅ AMP | 🟡 copia maestra y estado en otro tipo, también cuantizado; sin escalado de la pérdida |
| Recalcular activaciones (*gradient checkpointing*) | ✅ `Tensor::checkpoint` | ✅ | ✅ |
| LoRA | ✅ en las capas lineales, de convolución, de embeddings y recurrentes, también sobre pesos cuantizados (QLoRA) y con dropout, capa a capa o por grupos de nombres. Lee los de PEFT y llama.cpp (`io::Adapter`), los funde o los deja aparte, y guarda los suyos como PEFT (`io::save_lora`) | ✅ con PEFT | ✅ LoRA y QLoRA, a todo el modelo o por grupos de parámetros |
| Importar ONNX | ✅ modelos enteros en cualquier dispositivo o [repartidos entre varios](#un-modelo-onnx-repartido), con subgrafos, secuencias y funciones del archivo; todos los operadores que importa Burn. Sin cadenas de texto; el importador pasa los tipos de 64 bits a 32, también en CPU. Entrenar uno importado (`TrainingSession`), con 131 operadores: sin subgrafos ni cuantizados | ❌ solo exporta | ✅ generando código Rust; el modelo se puede entrenar |
| Guardar en ONNX | ✅ modelos escritos en forja-rs, con el lote libre y los pesos con su nombre ([detalle](BACKENDS.md#guardarlos-como-onnx)); los otros tamaños quedan fijos | ✅ con varios ejes libres | ✅ `OnnxExporter` |
| Abrir cualquier formato con una sola función | ✅ `io::Weights`: safetensors, GGUF, `.pt` y `.bpk`, mapeados en memoria (cero copias en CPU, subida directa a GPU), también partidos, cuantizando al leer con reglas por nombre | ❌ una función o biblioteca por formato | 🟡 `burn-store`: safetensors, `.pt` y `.bpk`, un tipo por formato |
| safetensors | ✅ | ✅ con su librería | ✅ |
| GGUF | ✅ lee y escribe | 🟡 lee, con `transformers`, pasando a `f32` | ❌ |
| Cargar `.pt` | ✅ zip, *legacy* y TAR, sin ejecutar código; tensores leídos cuando se piden | ✅ | ✅ |
| Renombrar, filtrar y cargar en parte | ✅ `io::Remap`, con expresiones regulares | 🟡 a mano o con `strict=False` | ✅ `burn-store` |
| Formato de Burn (`.bpk`) | ✅ lee y escribe | ❌ | ✅ |
| Carga de datos | ✅ `forja-data`: lotes en varios hilos, orden reproducible, reanudación en el mismo lote, carpetas, SQLite, Parquet y Hugging Face sin Python | ✅ `torch.utils.data`; las fuentes, con otras bibliotecas | ✅ `burn-dataset`; Hugging Face con Python |
| Métricas | ✅ las de `burn-train`: clasificación, regresión, texto, imagen, LPIPS, DISTS, FID, A-FINE y las del sistema ([crate `forja-metrics`](../crates/forja-metrics/README.es.md)); iguales por lotes que de una vez | 🟡 con otras bibliotecas (torchmetrics) | ✅ |
| Bucle de entrenamiento con panel | ✅ crate opcional `forja-train`: checkpoints en segundo plano, reanudación bit a bit a mitad de época, parada temprana, varios dispositivos y panel ([sobrecarga](#bucle-de-entrenamiento)) | 🟡 con otras bibliotecas | ✅ |
| Álgebra lineal | ✅ LU, QR, SVD, Cholesky, `solve`, `det` y normas, con gradientes; en la RTX con kernels propios, y en lo demás [según el tamaño](BACKENDS.md#álgebra-lineal) ([tiempos](#álgebra-lineal)). También `eigh`, `pinv`, `lstsq`, `slogdet`, `matrix_exp`, `matrix_power`, `matrix_rank` y sistemas triangulares. Sin `eig` | ✅ | ✅ |
| Visión: morfología, NMS, componentes conexas | ✅ crate `forja-vision` ([tiempos](#visión-contra-opencv)) | 🟡 NMS, con torchvision | ✅ |
| Audio: filtros mel, log-mel de Whisper y NeMo, fbank de Kaldi | ✅ crate `forja-audio`, comprobado en CPU | ✅ con torchaudio y transformers | ❌ |
| Aprendizaje por refuerzo | ✅ crate opcional [`forja-rl`](../crates/forja-rl/README.es.md): entornos, memoria, DQN, PPO, A2C, SAC, entornos en paralelo e inferencia en un hilo; con DQN resuelve CartPole con 10 de 10 semillas | ✅ con TorchRL | ✅ |
| Tensores en otra máquina | ✅ crate opcional [`forja-remote`](../crates/forja-remote/README.es.md): `remote:HOST:N`, también desde el navegador ([tiempos](#un-dispositivo-remoto)), y con copia directa entre servidores. Sin cifrar, y probado solo entre procesos de una máquina | ✅ RPC | ✅ cifrado con Iroh, y con copia directa entre servidores |
| Medir enlaces y tráfico entre capas, y elegir el reparto | ✅ `forja::links` y `forja::flow`, también con ONNX y otras máquinas; sin probar en una red de verdad ([cómo](BACKENDS.md#medir-enlaces-y-elegir-el-reparto)) | sin comprobar | sin comprobar |

## Capas y optimizadores

| | forja-rs | PyTorch | Burn |
|---|---|---|---|
| Lineal, embedding, dropout | ✅; `EmbeddingBag` compuesto con límites documentados, validado en CPU | ✅ | ✅ |
| Activaciones | ✅ todas las de Burn, con los valores y gradientes de PyTorch también en los bordes | ✅ | ✅ |
| Inicializadores | ✅ constante, uniforme, normal, normal truncada, Kaiming, Xavier y ortogonal, aplicados a la capa ya creada | ✅ | ✅ sin normal truncada; también al construir |
| Módulos | ✅ recorrer capas, resumen, congelar, mover de dispositivo, modo de entrenamiento, reparametrizar y configuración en JSON; sin `derive`, con la macro `submodules!` | ✅ | ✅ con `derive` |
| Convolución | ✅ 1D, 2D, 3D, traspuesta y deformable, con grupos y dilatación | ✅ | ✅ |
| Pooling | ✅ máximo (con índices), medio, adaptativo y Lp, de 1D a 3D; `MaxUnpool` y `RoiAlign`. `FractionalMaxPool` 2D/3D compuesto para `f32`/`f64`, validado en CPU | ✅ | ✅ |
| Normalización | ✅ Layer (con o sin sesgo), Batch, Group, Instance, RMS, Lp y respuesta local; `SyncBatchNorm` y `SpectralNorm` validados en CPU. `SyncBatchNorm` exige backward colectivo y no admite segundas derivadas; con lotes desiguales exige escalar la pérdida antes de backward ([detalle](PENDIENTE.md)). Los adaptadores LoRA bajo `SpectralNorm` se fusionan después de `into_inner()`; no se admite su cuantización | ✅ | ✅ |
| Interpolación | ✅ vecino, lineal, cúbica y Lanczos, con antialias; `grid_sample` y `affine_grid` | ✅ | 🟡 sin antialias |
| Índices, orden y máscaras | ✅ `gather`, `scatter`, `topk`, `sort`, `median`, `where`, `unique`, `nonzero`, `gather_nd`, `mask_select`, cortes con paso (`s![1..3, ..;2]`). Los índices no salen del dispositivo; `unique` y las máscaras leen en la CPU cuántos elementos hay | ✅ | 🟡 sin `unique` |
| Matemáticas | ✅ trigonométricas, hiperbólicas y sus inversas, `fmod`, `remainder`, operaciones de bits y potencias enteras exactas, `cummax`, `var`, `cov` | ✅ | ✅ |
| Atención y transformer | ✅ atención propia, cruzada, con GQA y con latente (MLA, `nn::LatentAttention`); máscaras, `softcap`, ventana deslizante, RoPE (con YaRN y NTK), sesgo ALiBi validado en CPU, caché KV, cachés por lotes y páginas, y `KvPool` para secuencias que entran y salen de un lote; encoder y decoder, también paso a paso; en una pasada solo sin máscara ni gradientes | ✅ | ✅ |
| Recurrentes y modelos de estado | ✅ LSTM (también con mirillas), GRU y RNN, de varias capas y bidireccionales, con estado inicial, recorte y otras activaciones; Mamba (`Tensor::selective_scan`, `nn::Mamba` con caché) y Mamba 2 (`Tensor::mamba2_scan`, `nn::Mamba2`), RWKV 6 (`Tensor::wkv`, `nn::RwkvBlock` con caché) y 7 (`Tensor::wkv7`, `nn::Rwkv7Block`) y MoE disperso (`nn::Moe`, `nn::GatedFeedForward`, pérdida de balanceo, y el reparto con sigmoide y sesgo de DeepSeek V3, `nn::SigmoidRouter`) | ✅ RNN/GRU/LSTM; MoE, Mamba y RWKV en bibliotecas aparte | ✅ RNN/GRU/LSTM; ❌ MoE, Mamba y RWKV |
| FFT y ventanas | ✅ FFT rápida de cualquier longitud, real y compleja, STFT y su inversa; en varios ejes, `hfft`; Hann, Hamming, Blackman, Bartlett y Kaiser. En WebGL, con una matriz o en la CPU | ✅ | ✅ |
| Funciones especiales | ✅ `lgamma`, `digamma`, `polygamma`, `erfinv`, `i0`, `i1`, `sinc`, `xlogy`, `igamma`, `zeta` | ✅ y más funciones de Bessel y polinomios | sin comprobar |
| Estadística y búsqueda | ✅ `quantile`, `histogram`, `bincount`, `kthvalue`, `mode`, `searchsorted`, `isin`, `cdist`, medias y sumas sin NaN | ✅ | sin comprobar |
| Distribuciones | ✅ `forja::distribution`: normal, uniforme, categórica, Bernoulli, gamma, beta y Dirichlet, con densidad, entropía y KL; las muestras de las continuas dan gradiente a los parámetros | ✅ muchas más | sin comprobar |
| Operaciones propias | ✅ kernels en Rust, WGSL y C, con gradiente | ✅ | ✅ |
| Funciones de pérdida | ✅ las 18 de Burn (`forja::loss`), con CTC y RNN-T; también `multilabel_margin`, `multilabel_soft_margin`, `triplet_margin_with_distance` y `AdaptiveLogSoftmaxWithLoss`, validadas en CPU; la primera y la última leen los destinos en la CPU | más de 20; RNN-T, con torchaudio | 18 |
| Optimizadores | 19: SGD (con Nesterov), Adam, AdamW (con AMSGrad y decaimiento cauto), AdaGrad, RMSprop, Adafactor, LAMB, Adan, Lion, Muon, L-BFGS, RAdam, NAdam, Adamax, Adadelta, ASGD, Rprop, LARS y Adam de 8 bits; de PyTorch falta SparseAdam | 15 | 11: los de forja-rs hasta L-BFGS |

Las operaciones de la tabla se comprueban contra PyTorch, con gradientes, en `tests/torch_ops.rs` (fixtures de `scripts/gen_ops_fixtures.py`) y `tests/tensor_ops.rs` (`scripts/gen_tensor_fixtures.py`). Las pérdidas, en `tests/losses.rs` (`scripts/gen_loss_fixtures.py`), en `f32` y `f64`; CTC y RNN-T, además, contra la suma de todos los alineamientos posibles. Los casos nuevos de `multilabel_soft_margin` y la distancia personalizada se han comprobado en CPU, en `f32`; falta validarlos en los demás dispositivos. Los planificadores, el recorte de gradientes y LoRA (con las fórmulas de PEFT), en `tests/training.rs` (fixtures de `scripts/gen_train_fixtures.py`). Los optimizadores, los planificadores nuevos, `Plateau` y el escalado de la pérdida, en `tests/optim.rs`: 8 pasos de entrenamiento de un MLP contra PyTorch, timm (LAMB, Adan, Lion) y transformers (Adafactor), en cada dispositivo, y reanudar cada optimizador da los mismos pesos, bit a bit (fixtures de `scripts/gen_optim_fixtures.py`).

## Operadores de ONNX

Los tests oficiales de operadores de ONNX 1.24.0: 2228, de 206 operadores. Cada uno es un modelo pequeño, y desde este cambio los lee el **importador** (`forja::graph`): antes `examples/onnx_ops` calculaba cada operador por su cuenta y el importador solo tenía 77. La lista completa está en [ONNX.md](ONNX.md).

| | 6562e44 | f4580d6 | df30c41 | Tipos nuevos | Con el importador |
|---|---|---|---|---|---|
| Todos los tests | 794 (35,6 %) | 1623 (72,8 %) | 1705 (76,5 %) | 1868 (83,8 %) | **2156 (96,8 %)** |
| Operadores con todos sus tests en verde | 60 de 206 | 133 de 206 | 145 de 206 | 148 de 206 | **191 de 206** |

Los 72 que fallan en CPU (en Vulkan, CUDA y HIP son 76, y en OpenCL, 74; la diferencia son otros `DFT`):

- **26 usan cadenas de texto,** que forja-rs no tiene: `StringConcat`, `StringSplit`, `StringNormalizer`, `RegexFullMatch`, `LabelEncoder` y dos de `Equal`. Burn tampoco importa los cuatro primeros.
- **12 son `LogSoftmax` desarrollado en operaciones sueltas,** en `f32` y `f64`: `1 + 8,5e-18` redondea a 1 incluso en doble precisión. El operador `LogSoftmax` sí pasa.
- **11 son de `Attention` en `bf16` y `f16`:** forja-rs calcula en `f32` y la referencia redondea en cada paso, así que difieren en el último bit.
- **9 son de `ImageDecoder`** (JPEG, PNG, WebP...): exige descodificadores que el núcleo no va a llevar.
- **6 necesitan 64 bits o enteros sin signo de 32:** `BitCast`, `BitShift` y `Pack` con valores que no caben en `i32`, y `Log1p` en `f64` cerca de -1. En CPU los tensores ya calculan en 64 bits y `Tensor::log1p` da el valor correcto; falta que el importador deje de pasarlos a 32.
- **4 son de `float8e8m0`,** un tipo que forja-rs no tiene.
- **4 son `DFT` de 10 puntos:** esperan un 0 con una tolerancia de 1e-7 y la FFT en `f32` da entre 2e-7 y 2e-6, con salidas de hasta 945. La FFT de SciPy en `f32` falla en los mismos casos; la de PyTorch los pasa y falla en el inverso. El producto de matrices que había antes daba el 0 exacto en esos, y no en los dos inversos, que ahora pasan en CPU.

La precisión importa: `log_softmax` y `logsumexp` dejan fuera de la suma el término del máximo y usan `ln_1p`, así que `log_softmax([0, -18, -20])` da `-1,7e-8` como en `float64`; PyTorch en `f32` da 0.

## Tiempos

Cada operación contra PyTorch está en [OPERACIONES.md](OPERACIONES.md); contra JAX, ONNX Runtime, Burn, CuPy, SciPy y ggml, en
[OPERACIONES-LIBRERIAS.md](OPERACIONES-LIBRERIAS.md), con un resumen por dispositivo.

Mejor de 7 medidas, en milisegundos. Menos es mejor. Ryzen Zen 5 de 10 núcleos y RTX 5060 Ti. Cada medida termina leyendo un elemento del resultado, así que incluye esperar a la GPU, en forja-rs (`examples/bench`) y en PyTorch (sin TF32).

| Operación | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA | forja-rs Vulkan |
|---|---|---|---|---|---|
| Matrices 2048x2048 | **20** | 26 | 1,39 | **1,13** | 4,3 |
| conv2d, 64 filtros 3x3 | **2,1** | 2,5 | 0,21 | 0,22 | 0,24 |
| conv2d con los dos gradientes | 11,3 | **8,4** | 0,97 | **0,84** | 0,98 |
| max_pool2d 2x2 con gradiente | 1,1 | **0,94** | **0,07** | 0,11 | 0,17 |
| softmax 64x256x256 | **0,31** | 0,36 | 0,034 | **0,028** | 0,86 |
| Suma de 4 millones (`a + b`) | 0,61 | **0,48** | 0,035 | **0,024** | 0,17 |

conv2d es de 16x32x56x56, y max_pool2d de esa misma entrada. Las columnas de CUDA son de una medida posterior: la mejor de 600 pasadas en 3 rondas alternadas. Las filas de CPU de conv2d, max_pool2d, softmax y la suma son también posteriores, con la máquina en reposo (`scripts/bench_quiet.py --final`); la suma de PyTorch es la mejor de 100 pasadas.

**En CUDA van a la par:** PyTorch queda 1,2 veces por delante en matrices y softmax, y forja-rs gana en max_pool2d. En CPU forja-rs gana en productos de matrices (sin volver a medir), conv2d y [softmax](#softmax-en-cpu); pierde en la suma (1,3 veces) y, medidos de nuevo, en los gradientes de conv2d (1,3 veces: eran 9,0 ms y ahora son 11,3) y de max_pool2d (1,2 veces: eran 0,95 ms), que softmax no toca. Con Burn se han comparado programas enteros: sus ejemplos, cambiando solo el backend. En CUDA van de 2 veces más rápidos a 1,8 más lentos, en Vulkan pierden casi siempre (hasta 3 veces) y en CPU van de 1,4 a 3,7 veces más rápidos, medidos con la máquina cargada ([tabla](MIGRAR-DE-BURN.md#precisión-y-tiempos)).

En CUDA, HIP y OpenCL, conv2d es un producto implícito: el núcleo del producto lee las ventanas en su sitio y escribe el resultado ya como `[n, out, lh, lw]`. Sus gradientes, y las convoluciones con grupos o dilatación, también. Las de 3x3 con paso 1 y 48 canales o más van [por Winograd](#convoluciones-de-3x3-contra-tf32).

### softmax en CPU

En milisegundos: la mediana de cuatro rondas alternadas, cada una la mejor de 100 pasadas seguidas, con la máquina en reposo (`scripts/bench_quiet.py --final`); PyTorch 2.16 con 10 hilos. «Antes» es el mismo programa sin los dos cambios de abajo.

| Forma | antes | forja-rs | PyTorch | forja-rs / PyTorch |
|---|---|---|---|---|
| softmax 64x256x256 | 0,42 | **0,22** | 0,29 | 0,74 |
| log_softmax 64x256x256 | 0,44 | **0,26** | 0,32 | 0,81 |
| softmax 64x256x256, eje del medio | 0,57 | **0,45** | 0,53 | 0,84 |
| softmax 4096x1000 | 0,42 | **0,21** | 0,31 | 0,68 |
| softmax 8x4x64x2048 | 0,44 | **0,24** | 0,31 | 0,77 |
| softmax 100000x10 | 0,59 | **0,12** | 1,57 | 0,08 |
| softmax 1024x1024 | 0,074 | **0,051** | 0,11 | 0,46 |
| softmax 6144x1024 | 0,90 | **0,46** | 0,66 | 0,70 |
| softmax 8192x1024 | 1,35 | **0,77** | 2,1 | 0,36 |
| softmax 16x1024x1024 | 3,07 | **1,90** | 4,9 | 0,39 |

- **Cada hilo, siempre el mismo tramo del tensor.** Era la mitad de la diferencia y no es de softmax: lo usan todas las operaciones elemento a elemento ([hilos en CPU](BACKENDS.md#operaciones-en-una-pasada)). `a + b` con 4 millones de valores baja de 0,75 a 0,57 ms (PyTorch 0,49), `x + x` de 0,33 a 0,12, y `layer_norm` 2x4096x320 de 0,58 a 0,27. Una época de MNIST, de 3,2 a 3,0 s.
- **AVX-512 con máscaras y escritura sin pasar por la caché** ([detalle](BACKENDS.md#operaciones-en-una-pasada)). Sin AVX-512 queda el cálculo de antes, con el reparto nuevo.
- **Recién arrancado tarda más:** la fila de la tabla general, 0,31 ms, es la mejor de 7 pasadas tras crear el tensor en un solo hilo, con los demás núcleos dormidos. PyTorch pasa de 0,29 a 0,36 por lo mismo.
- **Sigue por detrás:** `exp` de 4 millones de valores, 0,66 ms contra 0,32, y sumar el resultado (`softmax` y `sum`, 0,77 contra 0,44).

### Capas en Vulkan

Milisegundos en la RTX 5060 Ti, antes (convoluciones con los productos directos y todo lo demás compuesto) y ahora (`src/backend/gpu/{conv,winograd,layers}.rs`). El mejor de 2 rondas por turnos, con una segunda copia de la versión anterior como control; «antes» es la mejor de las dos copias. `examples/bench -- --layers gpu:0`; contra PyTorch, en [la tabla de operaciones](OPERACIONES.md).

| Operación | Antes | Ahora | Con gradientes, antes | Con gradientes, ahora |
|---|---|---|---|---|
| conv2d 3x3, 16x32x56x56 a 64 | 0,40 | **0,24** | 4,8 | **0,98** |
| conv2d 3x3, 2x320x64x64 a 320 | 2,1 | **0,68** | 13,4 | **2,2** |
| conv2d 3x3 con paso 2, 2x320x64x64 a 320 | 0,93 | **0,56** | 4,1 | **2,0** |
| conv2d 1x1, 2x640x32x32 a 1280 | 0,60 | **0,42** | 2,9 | **1,7** |
| conv2d 3x3, 1x128x512x512 a 128 | 10,6 | **3,7** | 167 | **14,0** |
| conv2d 3x3, 1x512x256x256 a 512 | 40,4 | **10,4** | 256 | **39,7** |
| conv2d 3x3, 2x1280x16x16 a 1280 | 2,07 | **1,87** | 11,1 | **5,4** |
| max_pool2d 2x2, 16x32x56x56 | 0,10 | **0,06** | 0,40 | **0,17** |
| max_pool2d 3x3 con paso 2, 16x32x56x56 | 0,13 | **0,08** | 0,47 | **0,17** |
| GroupNorm 2x320x64x64, 32 grupos | 0,53 | **0,11** | | |
| GroupNorm 1x128x512x512, 32 grupos | 5,9 | **1,2** | | |
| LayerNorm 2x4096x320 | 0,47 | **0,09** | | |

- **Voz** (`--speech`, el mejor de 2 rondas): convolución por canales de Conformer 0,65 -> 0,11 ms, la de 16 grupos de wav2vec2 6,9 -> 0,78, y los 4 LSTM bidireccionales de pyannote 206 -> 12,0.
- **MNIST** (`examples/mnist`): de 0,7 a 0,6 s por época, sin contar la primera, que compila.
- **Radeon 880M:** una ronda, antes de los últimos ajustes, que casi no le afectan: 2x320x64x64 con gradientes 63 -> 22 ms, 1x128x512x512 con gradientes 1880 -> 329, wav2vec2 51 -> 4,8 y los LSTM de pyannote 775 -> 29. La versión anterior perdía el dispositivo en las imágenes grandes.

### Capas en CUDA

Milisegundos en la RTX 5060 Ti: mediana de 3 rondas alternadas del percentil 10 de 200 pasadas, con carga de 17 a 37 en la CPU y otros procesos usando la GPU a ratos. PyTorch 2.16 en `f32`, sin TF32. Tamaños de redes de imagen y difusión (`examples/bench -- --layers` y `scripts/bench_ops.py --layers` miden casi los mismos).

| Operación | forja-rs | PyTorch | forja-rs / PyTorch |
|---|---|---|---|
| conv2d 3x3, 2x320x64x64 a 320 | **0,54** | 1,84 | 0,29 |
| la misma, con el gradiente de la imagen | **1,14** | 3,26 | 0,35 |
| la misma, con el gradiente del núcleo | 3,42 | **2,98** | 1,15 |
| conv2d 3x3 con paso 2, 2x320x64x64 a 320 | 0,62 | 0,62 | 1,00 |
| la misma, con el gradiente de la imagen | 1,35 | **1,02** | 1,32 |
| conv2d 1x1, 2x640x32x32 a 1280 | **0,33** | 0,42 | 0,79 |
| conv2d 3x3, 1x256x512x512 a 256 | **9,5** | 23,3 | 0,41 |
| conv2d 3x3, 2x1280x16x16 a 1280 | **1,87** | 4,31 | 0,43 |
| conv2d 3x3, 16x64x56x56 a 64 | **0,29** | 0,34 | 0,84 |
| max_pool2d 3x3 con paso 2, 16x32x56x56 | **0,018** | 0,032 | 0,56 |
| la misma con gradiente | **0,10** | 0,20 | 0,49 |
| GroupNorm 2x320x64x64, 32 grupos | **0,038** | 0,053 | 0,72 |
| GroupNorm 1x128x512x512, 32 grupos | 1,16 | 1,14 | 1,02 |
| softmax 16x1024x1024 | 0,50 | **0,37** | 1,37 |
| softmax 100000x10 | 0,038 | **0,028** | 1,36 |
| LSTM de 512, 20 pasos | **0,14** | 0,37 | 0,39 |

Las cinco filas de conv2d 3x3 con paso 1, salvo la del gradiente del núcleo, son posteriores, ya con Winograd: la mejor de 2 rondas del percentil 10 de 60 pasadas, con carga de 11 a 12.

- **TF32:** PyTorch lo trae activado de fábrica en las convoluciones: usa los tensor cores, con 10 bits de mantisa. La tabla es contra `f32`; contra TF32, [más abajo](#convoluciones-de-3x3-contra-tf32).
- **En un modelo entero:** SD Turbo en CUDA baja de 0,42 a 0,285 s con Winograd (U-Net de 0,131 a 0,116, VAE de 0,276 a 0,158). diffusers en `f32`, con TF32 en sus convoluciones, tarda 0,273 (U-Net 0,089, VAE 0,171). DiT no cambia, porque casi todo es producto de matrices. MNIST entrena entre un 10 y un 25 % más rápido en CUDA, OpenCL y HIP que antes de tener las capas en una pasada.
- **HIP (Radeon 880M), antes y ahora:** convolución por canales 3,8 y 0,46 ms; con grupos, 42 y 5,2; GroupNorm 4,9 y 0,33; LSTM de pyannote, 509 y 27.

### Convoluciones de 3x3 contra TF32

Winograd F(4x4, 3x3) en CUDA, HIP y OpenCL: cada bloque de 4x4 salidas cuesta 36 productos en vez de 144. RTX 5060 Ti, milisegundos, mínimo de 60 pasadas en 2 rondas alternadas, con carga de 11 a 12 (`scripts/bench_ops.py cuda --layers --tf32` mide varias de estas).

| conv2d 3x3 | forja-rs directa | forja-rs Winograd | PyTorch TF32 | PyTorch `f32` | Winograd / TF32 |
|---|---:|---:|---:|---:|---:|
| 1x128x512x512 a 128 | 6,3 | **3,3** | 4,0 | 10,3 | 0,82 |
| 1x256x512x512 a 256 | 23,4 | **9,5** | 14,1 | 21,9 | 0,67 |
| 1x512x256x256 a 512 | 22,3 | **7,9** | 13,2 | 25,1 | 0,60 |
| 1x512x64x64 a 512 | 1,56 | **0,61** | 0,95 | 2,41 | 0,64 |
| 2x320x64x64 a 320 | 1,46 | **0,54** | 0,72 | 1,83 | 0,75 |
| 2x640x32x32 a 640 | 1,50 | **0,59** | 0,80 | 1,90 | 0,74 |
| 16x64x56x56 a 64 | 0,39 | **0,28** | 0,33 | 0,34 | 0,85 |
| 2x1280x16x16 a 1280 | 1,87 | no se usa | **1,02** | 4,30 | 1,83 |

- **Donde pierde:** con muchos canales y pocos píxeles. Los núcleos transformados ocupan 4 veces más (236 MB con 1280 canales) y leerlos cuesta tanto como se ahorra, así que ahí sigue el producto directo. Es lo que le queda a la U-Net de SD.
- **Precisión:** el error máximo contra `f64`, relativo a la mayor salida, es de 2,0e-6 con 128 canales y entrada centrada, y llega a 7e-6 con 512 y 1280; el producto directo, a 4,4e-6. Con media distinta de 0 queda igual o mejor que el directo. Los puntos habituales (0, ±1, ±2) dan 1,2e-5 donde los de aquí (0, ±3/4, ±3/2) dan 2,2e-6.
- **Imagen final:** SD Turbo y DiT quedan a 1/255 como máximo de la de diffusers en CUDA (79,6 y 75,0 dB), igual que sin Winograd. SD Turbo, también en OpenCL y HIP.
- **Gradiente de la imagen:** usa el mismo camino. Con 2x320x64x64, ida y vuelta bajan de 3,0 a 1,1 ms (PyTorch: 1,5 en TF32 y 3,2 en `f32`). El del núcleo sigue siendo directo.
- **Otros dispositivos, directa y Winograd:** 1x512x64x64 a 512 pasa de 24 a 8 ms en HIP (Radeon 880M, con mucho ruido por la carga) y de 1,70 a 0,62 en OpenCL (en la misma NVIDIA).
- **Contra `f16`:** `autocast` tarda 4,1 ms en la primera fila y 8,7 en la tercera, más que Winograd en `f32`. Con 1280 canales gana `f16`: 0,61.

### Transformadas de Fourier

`examples/bench -- --fft` y `scripts/bench_fft.py`, en `f32` y milisegundos. Mínimo de 7 repeticiones en 3 rondas alternadas (2 en CUDA). La CPU va con **un solo hilo** en los dos, sobre el mismo núcleo, porque la máquina tenía entre 7 y 19 de carga.

| | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA |
|---|---|---|---|---|
| 3000 complejas de 400 | 6,2 | **2,6** | 0,12 | **0,04** |
| 3000 reales de 400 | 2,5 | **1,1** | 0,07 | **0,03** |
| 1 compleja de 65536 | 0,60 | 0,53 | 0,04 | **0,02** |
| 1 real de 65536 | **0,41** | 1,4 | 0,04 | **0,02** |
| 1 compleja de 1048576 | 22 | **17** | 0,16 | **0,06** |
| 1 real de 1048576 | **14** | 20 | 0,11 | **0,04** |
| 1 real de 1000000 | **6,8** | 22 | 0,13 | **0,05** |
| 1 real de 100003, que es primo | 12 | 11 | 0,61 | **0,05** |
| STFT de 30 s a 16 kHz, 400/160 (Whisper) | **5,1** | 9,9 | 0,12 | **0,07** |
| la inversa | 14 | **11** | 1,3 | **0,14** |

- **Precisión:** en `f32`, el error relativo cuadrático de más de 140 longitudes entre 1 y 100100 llega a 6,9e-7 en Vulkan, el peor de los dispositivos en que se miró (CPU, Vulkan, CUDA y HIP), y en `f64` no pasa de 2e-15 al ir y volver.
- **Esta tabla es anterior a los kernels actuales** (25-12-2026) y no se ha repetido. Los tiempos al día de la FFT, la STFT y su inversa están en [OPERACIONES.md](OPERACIONES.md); cómo son ahora, en [BACKENDS.md](BACKENDS.md#transformadas-de-fourier).

### Álgebra lineal

`examples/ops` y `scripts/bench_every_op.py`, en `f32` y milisegundos. La CPU, con 20 hilos y la máquina en silencio (forja 6530ca4, 25-12-2026). La RTX es **orientativa**: con la máquina cargada, mejor de dos o más tandas del mismo día y con código posterior (tarjeta `t_699dcd24`). De PyTorch 2.16, el mejor tiempo de varias tandas. La tabla completa es [OPERACIONES.md](OPERACIONES.md).

| | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA |
|---|---|---|---|---|
| Cholesky de 1024x1024 | **1,48** | 2,40 | **0,28** | 0,29 |
| `solve` de 1024x1024 | **3,00** | 4,70 | **1,22** | 2,02 |
| LU de 1024x1024 | **3,50** | 4,67 | **1,25** | 1,97 |
| QR de 1024x1024 | **10,4** | 25,3 | **2,22** | 5,31 |
| Inversa de 1024x1024 | **7,52** | 13,6 | **1,55** | 2,74 |
| SVD de 512x512 | **10,3** | 19,8 | **9,5** (a) | 15,5 |
| SVD de 1024x1024 | **46,4** | 115 | **42,5** (a) | 54,0 |
| `solve` de 4096x4096 | **124** | 173 | 13,4 | 13,3 |
| QR de 4096x4096 | **488** | 1081 | 33,1 | **31,7** |
| Cholesky de 256 de 64x64 | **0,33** | 1,64 | **0,10** | 0,16 |
| LU de 256 de 64x64 | **0,49** (b) | 1,31 | **0,16** | 0,33 |
| SVD de 256 de 32x32 | **6,17** | 29,8 | 0,97 | **0,94** |

(a) La calcula en gran parte la CPU: medida con la máquina en silencio.
(b) Con la máquina cargada; por turnos con PyTorch, que tardó 1,38.

- **SVD:** pasa por una matriz bidiagonal que se resuelve por mitades (`src/tensor/bidiagonal.rs`). Con las rotaciones de Jacobi de antes, la de 1024 tardaba 11,8 s con un hilo. En las GPU la calcula la CPU, salvo los lotes de hasta 32x32 y las matrices grandes en CUDA, que van con cuSOLVER.
- **RTX por OpenCL:** como CUDA. **Por Vulkan,** igual hasta 2048; en 4096, LU, `det` y `solve` tardan entre 1,1 y 1,3 veces lo que PyTorch con CUDA, y QR 1,3, porque los productos van más despacio que en CUDA (`matmul` de 4096: 11,8 contra 8,2 ms).

### Visión contra OpenCV

`forja-vision` (`--example vision_bench`) y `scripts/bench_vision.py`: imagen `f32` de 1080x1920 con 3 canales, en milisegundos. En CPU, un hilo y el mínimo de 3 rondas alternadas; la columna de CUDA es una ronda. OpenCV 5.1.0; la NMS es de torchvision.

| | forja-rs CPU | OpenCV | forja-rs CUDA |
|---|---|---|---|
| Dilatar con un rectángulo de 3 | 11 | **3,3** | 2,3 |
| Dilatar con una elipse de 15 | 52 | **33** | 14 |
| Desenfoque de caja de 3 | 16 | **4,8** | 3,2 |
| Mediana de 3 | 37 | **4,7** | 11 |
| Mediana de 5 | 137 | **25** | 47 |
| RGB a HSV | 8,3 | **1,9** | 2,8 |
| Girar, bilineal | 262 | **17** | 36 |
| Unas 12000 componentes conexas | **14** | 24 | 11 |
| NMS de 10000 cajas | **27** | 429 | 18 |

- **OpenCV gana en los filtros y el color**, entre 1,6 y 8 veces, y en los giros, 16.
- **Con 20 hilos la distancia crece**, porque OpenCV reparte mejor: en una ronda, dilatar con un rectángulo de 3 tarda 9,7 ms contra 1,9, y girar, 211 contra 4,7. La mediana de 5 empata (29 contra 26).
- **Girar** es `grid_sample`. La fila es de cuando se componía de lecturas por índice; con el kernel propio de la CPU la distancia con OpenCV es de 5 veces, con 1 y con 4 hilos (30-12-2026, otra máquina).
- Las imágenes de las componentes conexas no son la misma, sino del mismo tipo (12038 y 11620 componentes).

### CTC y RNN-T

Desde los logits y con su gradiente. Milisegundos, mediana de 3 rondas alternadas con carga de 7 a 8 (`examples/bench -- --losses` y `scripts/bench_ops.py --losses`). RNN-T en PyTorch es el de torchaudio.

| Pérdida | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA | forja-rs Vulkan |
|---|---|---|---|---|---|
| CTC, 500 pasos, lote 16, 32 clases, 100 etiquetas | **11** | 16 | 11 | **0,65** | 13 |
| CTC, 1500 pasos, lote 1, 32 clases, 200 etiquetas | **10** | 33 | 13 | **1,3** | 12 |
| CTC, 250 pasos, lote 16, 5000 clases, 50 etiquetas | 48 | 46 | 5,4 | **2,7** | 18 |
| RNN-T, 200 pasos, lote 8, 512 clases, 40 etiquetas | **75** | 2005 | 11 | 10 | 63 |
| RNN-T, 100 pasos, lote 4, 4096 clases, 20 etiquetas | **74** | 1920 | 10 | **4,7** | 65 |

La GPU elige las probabilidades que importan y la recurrencia se hace en la CPU, en `f64` y con un hilo por secuencia. Por eso en CUDA pierde contra PyTorch, que la hace en la GPU: entre 2 y 16 veces en CTC. A cambio es el mismo código en todos los dispositivos. No usa logaritmos en cada paso, sino números con el exponente aparte, que no se quedan en 0 aunque el alineamiento tenga probabilidad `e^-40000`.

### Bucle de entrenamiento

Lo que cuesta `forja-train` frente al bucle a mano, con el mismo modelo, datos y pasos. Una época de MNIST, la mejor ronda de 40 en CUDA y de 15 en CPU, intercaladas (`cargo run --release -p forja-train --example overhead -- cuda:0 40`). La máquina estaba a carga 16-50: por eso se da la mejor ronda y no la mediana, que sale entre un 50 % y un 180 % por encima.

| Bucle | CNN, 469 lotes de 128, CUDA | Una capa lineal, 1875 lotes de 32, CUDA | CNN, CPU | Una capa lineal, CPU |
|---|---|---|---|---|
| A mano | 0,500 s | 0,415 s | 4,08 s | 0,109 s |
| `Learner::step` | 0,491 s | 0,439 s (+12 us por lote) | 3,85 s | 0,121 s (+7 us) |
| `Training`, sin métricas | 0,487 s | 0,457 s (+22 us) | 3,76 s | 0,112 s (+2 us) |
| `Training`, con pérdida, acierto y tasa | 0,506 s (+12 us) | 0,503 s (+47 us) | 3,90 s | 0,118 s (+5 us) |

La capa lineal es el peor caso: casi todo su tiempo es preparar el lote. En la CNN la diferencia no se distingue del ruido (de -8 % a +1 %).

Repetido con la CNN en otro momento, a carga 11-27, comparando cada bucle con el de mano de su misma ronda (mediana de los cocientes; 40 rondas en CUDA y 20 en Vulkan, las dos en la RTX 5060 Ti):

| Bucle | CUDA | Vulkan |
|---|---|---|
| `Learner::step` | x0,997 | x1,015 |
| `Training`, sin métricas | x0,991 | x1,028 |
| `Training`, con pérdida, acierto y tasa | x1,016 | x1,001 |

### Índices, orden y muestreo en CUDA

Antes pasaban por la CPU; ahora se quedan en la GPU. Milisegundos en la RTX 5060 Ti, mediana de 3 rondas alternadas (forja-rs antes, forja-rs y PyTorch 2.16), con otros procesos cargando la CPU.

| Operación | forja-rs antes | forja-rs | PyTorch |
|---|---|---|---|
| `take_along_axis` 1024x1024 | 17 | 0,16 | **0,03** |
| `take_along_axis` 64x10 | 0,027 | 0,069 | **0,020** |
| `scatter_along_axis` 1024x1024 | 20 | 0,24 | **0,05** |
| la misma, sumando | 21 | 1,0 | **0,06** |
| `scatter_reduce` con máximo, 1024x1024 | 358 | 1,4 | **0,09** |
| `take_along_axis` 1024x1024 con gradiente | 19 | 1,1 | **0,11** |
| `take_axis` 2048 filas de 50000x512 con gradiente | 0,52 | **0,45** | 0,68 |
| `grid_sample` 2x32x128x128 | 2,2 | 0,67 | **0,06** |
| la misma con gradientes | 3,2 | 1,4 | **0,62** |
| `max_unpool` 8x64x32x32 a 64x64 | 7,3 | 1,7 | **0,05** |

- **PyTorch gana en todas menos una** de esta tabla, que es anterior a los cambios de `gather` y `scatter`; los tiempos de ahora están en [OPERACIONES.md](OPERACIONES.md). `take_along_axis` y `scatter` calculan las posiciones con unas nueve operaciones encadenadas, un caso para la fusión de operaciones (`t_90eb5d8d`). Para combinar filas repetidas ordena primero los índices, y así el resultado no depende del reparto entre hilos.
- **Con muy pocos índices, forja-rs es ahora más lenta que antes** (fila de 64x10): calcular las posiciones en la GPU son varias pasadas.

### Ordenar y acumular en CUDA

Milisegundos en la RTX 5060 Ti: el mejor de 2 rondas de forja-rs contra una de PyTorch 2.16, con otros programas en marcha. Son tamaños que no están en [OPERACIONES.md](OPERACIONES.md). Cómo se hace: [BACKENDS.md](BACKENDS.md#operaciones-en-una-pasada).

| Operación | forja-rs | PyTorch |
|---|---|---|
| `topk` 40 de 151936 | **0,032** | 0,104 |
| `topk` 300 de 27300 | **0,031** | 0,097 |
| `sort` de 1048576 | 0,198 | **0,165** |
| `sort` de 1000 filas de 1000 | **0,077** | 0,152 |
| `sort` de 32 filas de 4096 | **0,039** | 0,083 |
| `sort` de 64 filas de 10 | **0,011** | 0,085 |
| `cumsum` de 1000 filas de 1000 | **0,021** | 0,038 |
| `cumsum` de 32 filas de 4096 | **0,010** | 0,024 |
| `cumsum` de 64 filas de 10 | **0,010** | 0,025 |
| `cummax` de 1000 filas de 1000 | 0,066 | **0,048** |

### `argmax_axis` en una pasada

`argmax_axis` y `argmin_axis` componían unas quince operaciones; ahora son un núcleo propio (`Backend::arg_extreme`). Microsegundos, mediana de 3 rondas alternadas, cada una con el percentil 10 de 200 ejecuciones que terminan leyendo un elemento. RTX 5060 Ti, Radeon 880M (HIP), carga de 12 a 14 en 10 núcleos: las diferencias pequeñas no significan nada. PyTorch 2.16 usa 10 hilos en CPU. `examples/bench -- --argmax` y `scripts/bench_ops.py --argmax`.

| Forma (eje) | CPU antes | CPU | PyTorch CPU | CUDA antes | CUDA | PyTorch CUDA | Vulkan antes | Vulkan | HIP antes | HIP | OpenCL antes | OpenCL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128x10 (1) | 12 | **1,8** | 5,3 | 53 | **13** | 13 | 133 | 52 | 55 | 15 | 80 | 15 |
| 64x1000 (1) | 198 | **18** | 53 | 57 | 18 | **13** | 160 | 63 | 116 | 28 | 68 | 19 |
| 8x32000 (1) | 492 | **45** | 74 | 84 | 34 | **16** | 236 | 83 | 326 | 76 | 150 | 35 |
| 1x4000000 (1) | 13244 | **2511** | 3095 | 3483 | 94 | **28** | 7357 | 243 | 7203 | 662 | 3210 | 166 |
| 1000x256 (0) | 483 | 113 | **106** | 60 | **20** | 49 | 171 | 71 | 315 | 47 | 92 | 29 |
| `I32` 128x10 (1) | 49 | **2,5** | 6,8 | 33 | 15 | **13** | 89 | 51 | 46 | 26 | 76 | 15 |

- **Ya cuesta casi lo mismo que `max_axis`** (13 contra 10 us en CUDA y 1,8 contra 1,3 en CPU con 128x10). En filas muy largas PyTorch CUDA sigue por delante porque la reducción de forja-rs, también la de `max_axis`, va en varias pasadas.
- **Las reducciones de `I32` en CPU** repartían una tarea de Rayon por fila: `max_axis` de 128x10 tardaba de 17 a 21 us y ahora poco más de 1.
- **WebGL** no tiene el núcleo y sigue componiendo.
- **`Accuracy` de `forja-train`** sigue leyendo enteros los lotes de hasta 16384 valores (`READ_WHOLE`). Medidos los dos caminos otra vez: en CUDA, con 32x10, leer cuesta 14 us y contar en el dispositivo 28; en CPU, 1 y 3. Se igualan entre 12800 y 16384 valores, y con 256x1000 contar en el dispositivo gana (32 contra 450 us en CUDA).

### Operaciones de la fase 2 en modelos de voz

Las que usa transcribe-rs, a sus tamaños (`examples/bench -- --speech` y `scripts/bench_ops.py`). Milisegundos, mínimo de 7 repeticiones tras 2 de calentamiento. En CPU se tomó el mínimo de 5 rondas alternadas (2 para wav2vec2 tras descartar una variante); en CUDA, una ronda. El LSTM de forja-rs se volvió a medir sin gradientes (3 rondas en CPU, 1 en CUDA); se omite su dato anterior porque registraba el grafo. Con carga de 26 a 41 en 10 núcleos, los tiempos de CPU son orientativos: las diferencias pequeñas no demuestran una mejora.

| Operación | forja-rs CPU antes | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA |
|---|---|---|---|---|---|
| conv1d por canales 1024x1000, k 9 (Conformer) | 7,5 | **0,94** | 0,64 | 0,06 | 0,06 |
| la misma con los dos gradientes | 23 | **1,9** | 2,8 | **0,23** | 0,35 |
| conv1d 512x1000, k 3, dilatación 3 (ECAPA) | 7,9 | 6,7 | **4,7** | **0,18** | 0,26 |
| la misma con los dos gradientes | 22 | 19 | **16** | **0,58** | 0,62 |
| conv1d 768x500, k 128, 16 grupos (wav2vec2) | 77 | 32 | 33 | **0,61** | 1,4 |
| la misma con los dos gradientes | 322 | 140 | **124** | **2,2** | 3,6 |
| GroupNorm 512x3200, 512 grupos | 1,9 | 0,77 | **0,09** | **0,03** | 0,05 |
| GroupNorm 8x256x1000, 32 grupos | 3,3 | 1,2 | **0,20** | **0,04** | 0,05 |
| LSTM de 4 capas bidireccionales de 128, 589 pasos (pyannote) | — | 78 | **23** | 8,1 | 7,9 |

- **Convolución por canales:** la CPU tiene ahora un núcleo propio para ella y sus dos gradientes (`Backend::depthwise`, opcional), sin copiar ventanas. Es 8 veces más rápida que antes y, con gradientes, más que PyTorch.
- **Normalización:** `Backend::normalize` fusiona la normalización por filas, y en CUDA, HIP y OpenCL `normalize_scaled` aplica también la escala y el sesgo en la misma pasada si no hay gradientes. En CPU se aplican aparte y PyTorch sigue entre 6 y 9 veces por delante.
- **STFT:** ahora usa la [FFT rápida](#transformadas-de-fourier).
- **Convolución con grupos o dilatación:** en CPU sigue copiando sus ventanas. En CUDA, HIP y OpenCL `Backend::convolve` las lee en su sitio, también para los gradientes: la de wav2vec2 baja de 3,3 a 0,61 ms.
- **LSTM:** sin gradientes, `Backend::lstm` ejecuta la capa entera con sus dos direcciones: de 337 a 8,1 ms, a la par de cuDNN. Hasta 80 unidades, un solo grupo recorre toda la secuencia; por encima, un lanzamiento por paso reparte el producto por la GPU. Con mirillas usa `lstm_cell`; con gradientes, otras activaciones o recorte se sigue componiendo, y es mucho más lento.
- **Columnas de CUDA:** medianas de 5 rondas alternadas, con carga de 16 a 46 y la GPU libre al empezar cada una.

### Fusión automática

Tiempo con fusión dividido entre el tiempo sin ella: **menos de 1 es más rápido**. `examples/fusion` alterna las dos formas en el mismo proceso, con todos los kernels ya compilados (`FORJA_FUSION=wait`). Los resultados son idénticos en todas las casillas.

| | CUDA (RTX) | Vulkan (RTX) | OpenCL (RTX) | HIP (Radeon) | Vulkan (Radeon) |
|---|---|---|---|---|---|
| Transformer 128x3, 1x16, inferencia | 0,77 | 0,79 | 0,86 | 0,98 | 0,83 |
| Transformer 128x3, 32x64, inferencia | 0,88 | 0,90 | 0,93 (a) | 0,94 | 0,88 |
| Transformer 384x6, 16x256, inferencia | 0,86 | 0,90 | 0,89 | 0,94 | 0,91 |
| CNN residual 16x3, 1x32x32, inferencia | 0,76 | 0,74 | 0,71 | 0,76 | 0,72 |
| CNN residual 64x4, 32x32x32, inferencia | 0,81 | 0,66 | 0,68 | 0,72 | 0,67 |
| Transformer 128x3, 1x16, entrenando | 0,62 | 0,54 | 0,64 | 0,73 | 0,55 |
| Transformer 128x3, 32x64, entrenando | 0,71 | 0,70 | 0,71 | 0,82 | 0,80 |
| Transformer 384x6, 16x256, entrenando | 0,91 | 0,82 | 0,90 | 1,00 (a) | 0,85 |
| CNN residual 16x3, 1x32x32, entrenando | 0,78 | 0,69 | 0,83 | 0,76 (a) | 0,70 (a) |
| CNN residual 64x4, 32x32x32, entrenando | 0,92 | 0,92 | 0,90 | 0,80 | 0,84 |

- **Precisión de la tabla:** dos pasadas por dispositivo, con otros procesos en la máquina (carga de 7 a 28). Cada pasada queda a 0,03 del valor de su casilla de media, y a 0,14 como mucho. Las marcadas con (a) pasaron de 1 en alguna pasada; su valor es la mediana de 3 o 4 repeticiones más largas, junto a un control sin fusión en ninguno de los dos lados (0,92-1,04).
- **Programas cortos, modo por defecto** (200 pasos de las redes pequeñas en inferencia, 11 repeticiones): transformer 1,02 en CUDA y 0,99 en Vulkan; CNN 1,03 y 1,05. Con 3000 pasos la CNN baja a 0,77-0,97 en CUDA y a 0,80-0,84 en Vulkan.
- **transcribe-rs no cambia:** 8 modelos en Vulkan (RTX), 41 parejas cada uno, entre 0,97 y 1,03 y con el mismo texto. Casi todo su tiempo son productos y operaciones que ya iban en una pasada. No usa CUDA, así que ahí no está medido.

### Entre dispositivos, con forja-rs

| | CPU | CUDA | OpenCL | Vulkan (RTX) | HIP (Radeon) | Vulkan (Radeon) | NPU AMD |
|---|---|---|---|---|---|---|---|
| Matrices 1024x1024 (ms) | 2,6 | 0,18 | 0,19 | 0,69 | 1,3 | 2,3 | 1,9 |
| Matrices 2048x2048 (ms) | 20 | 1,37 | 1,38 | 4,3 | 9,5 | 14 | 17-19 |
| MNIST, 1 época (s) | 2,4 | 0,4 | 0,5 | 0,8 | 2,9 | 2,5 | 5,6 |

Las 7 llegan al 98 % de acierto en MNIST. La CPU bajó de 4,6 a 2,4 s al calcular en una pasada los gradientes de conv2d y max_pool2d; la NPU, que hace en la CPU todo menos los productos grandes, se midió antes de ese cambio.

### En el navegador

La misma época de MNIST con `scripts/web.py test`, en la Radeon 880M y con otros procesos cargando la máquina: los tiempos son orientativos. La referencia es la CPU nativa, con los mismos pesos iniciales y lotes.

| | Entrenar (s) | Acierto | Diferencia en los logits, con los mismos pesos | Predicciones distintas, de 10.000 |
|---|---|---|---|---|
| CPU nativa (referencia) | 4,9 | 97,90 % | | |
| Vulkan nativo | 3,6 | 97,89 % | 3,9e-7 | 0 |
| WebGPU, Chrome 159 | 3,2-4,5 | 97,89 % | 3,9e-7 | 0 |
| WebGPU, Firefox 162 | 4,7-11 | 97,89 % | 3,9e-7 | 0 |
| CPU en WebAssembly, Chrome 159 | 45-62 | 97,90 % | 2,6e-7 | 0 |
| CPU en WebAssembly, Firefox 162 | 69-80 | 97,90 % | 2,6e-7 | 0 |

- **WebGPU en Chrome va a la par de Vulkan nativo** al entrenar, y Firefox algo por detrás. Los errores frente a la referencia son los mismos, cifra por cifra, que los de Vulkan nativo.
- **Entrenando, dos dispositivos se separan poco a poco** porque se acumula el redondeo: hasta 0,006 en la pérdida relativa al final de la época. En los 20 primeros pasos la diferencia es de 1e-6.
- **La CPU en WebAssembly es unas 10 veces más lenta o más** que la nativa: usa un hilo, no 20, y SIMD de 128 bits.

### En el navegador, sin WebGPU

`scripts/browser_classify.mjs`: una imagen de 224x224, en milisegundos. Mejor pasada de 20, rango de varias rondas. La máquina tenía otros procesos en marcha (carga superior a 15), así que cuentan las diferencias grandes, no los decimales.

| | ResNet-18 | MobileNetV2 | Diferencia máxima con la CPU nativa |
|---|---|---|---|
| CPU en WebAssembly, 1 hilo, Chrome 159 | 168-251 | 51-76 | 7e-7 |
| WebGL 2, Radeon 880M, Chrome 159 | **19-26** | **15-21** | 8e-7 |
| WebGL 2, RTX 5060 Ti, Chrome 159 | **12-13** | **10** | 8e-7 |
| CPU en WebAssembly, 1 hilo, Firefox 162 | 203-251 | 95-99 | 7e-7 |
| WebGL 2 por software (llvmpipe), Firefox 162 | 303-339 | 249-342 | 9e-7 |

La diferencia es relativa al logit mayor. La CPU nativa coincide con timm (PyTorch) hasta 6e-6 en valor absoluto. La primera pasada con WebGL llega a tardar 2,5 s en Chrome y 5,5 s en Firefox, porque compila los shaders.

**A quién sirve** (diciembre de 2026, uso mundial):

| | WebGPU | WebGL 2 |
|---|---|---|
| Can I use, por versión del navegador | 86,7 % completo y 3,3 % parcial | 97,3 % |
| Web3D Survey, midiendo si funciona de verdad | 82,8 % | 97,6 % |

Entre el 10 y el 17 % de los navegadores no tiene WebGPU, y la mayoría sí tiene WebGL 2: en Web3D Survey, unos 15 de esos 17 puntos. Por sistema, según Web3D Survey, WebGPU falta sobre todo en Linux (funciona en el 18 %) y Android (75 %). Parte de ese WebGL va por software: el 5,1 % de todos los navegadores avisa de rendimiento reducido.

### Modelos ONNX enteros, contra onnxruntime

**Redes de convoluciones en CPU, con los canales en bloques** ([cómo](BACKENDS.md#convoluciones-en-bloques-de-canales-en-cpu)). Mejor tiempo por imagen en milisegundos, con el turno de `bench_quiet.py --final --all`: de 4 a 8 rondas alternadas de forja-rs, su versión anterior y onnxruntime 1.32. Procesador Zen 5 de 4 + 6 núcleos, 27-12-2026. `Sin bloques` es de antes de que los hubiera (25-12-2026):

| Modelo | Hilos | Sin bloques | Ahora | onnxruntime | Veces |
|---|---|---|---|---|---|
| resnet18-v1-7 | 1 | 36,9 | 24,7 | 24,7 | 1,00 |
| resnet18-v1-7 | 10 | 11,7 | **4,2** | 4,2 | 0,99 |
| mobilenetv2-12 | 1 | 10,7 | **4,8** | 5,2 | 0,92 |
| mobilenetv2-12 | 10 | 8,6 | **1,2** | 1,35 | 0,92 |
| squeezenet1.1 | 1 | 7,5 | 4,8 | 4,8 | 1,01 |
| squeezenet1.1 | 10 | 5,6 | **0,94** | 1,15 | 0,81 |
| emotion-ferplus-8 | 1 | 15,6 | **11,8** | 11,9 | 0,99 |
| emotion-ferplus-8 | 10 | 5,1 | **2,5** | 2,9 | 0,85 |
| super-resolution-10 | 1 | 56,9 | **44,5** | 55,6 | 0,80 |
| super-resolution-10 | 10 | 12,0 | **7,1** | 10,1 | 0,71 |
| shufflenet-v2-12 | 1 | 4,6 | **2,35** | 2,97 | 0,79 |
| shufflenet-v2-12 | 10 | 5,5 | **0,81** | 1,33 | 0,61 |

shufflenet mezcla los canales con `Reshape` y `Transpose` entre convoluciones. Hasta el 27-12-2026 cada mezcla cortaba el tramo en bloques, y la imagen entraba y salía 15 veces (3,4 ms con un hilo y 2,9 con 10). Ahora la convolución siguiente lee cada canal de donde esté, sin copiarlo; onnxruntime sí sale de los bloques en cada mezcla.

**Lo mismo sin AVX-512**, en ese procesador: los dos programas creen que no lo tiene, porque se intercepta `cpuid`. `Antes` es sin bloques, que era lo que había con AVX2:

| Modelo | Hilos | Antes | Ahora | onnxruntime | Veces |
|---|---|---|---|---|---|
| resnet18-v1-7 | 1 | 37,6 | 28,0 | 27,8 | 1,01 |
| resnet18-v1-7 | 10 | 11,7 | 4,2 | 4,1 | 1,02 |
| mobilenetv2-12 | 1 | 10,6 | 5,5 | 5,4 | 1,02 |
| mobilenetv2-12 | 10 | 8,6 | 1,3 | 1,3 | 1,02 |
| squeezenet1.1 | 1 | 7,6 | 5,6 | **5,3** | 1,06 |
| squeezenet1.1 | 10 | 5,5 | **1,05** | 1,18 | 0,89 |
| emotion-ferplus-8 | 1 | 15,3 | **12,9** | 13,0 | 0,99 |
| emotion-ferplus-8 | 10 | 4,9 | **2,1** | 2,2 | 0,95 |
| super-resolution-10 | 10 | 11,4 | **7,3** | 10,8 | 0,67 |
| shufflenet-v2-12 | 1 | 4,6 | **2,5** | 2,8 | 0,89 |
| shufflenet-v2-12 | 10 | 5,5 | **0,91** | 1,26 | 0,72 |

Un procesador que solo tenga AVX2 puede dar otras razones: este hace las operaciones de 512 bits en dos mitades. ARM no está medido.

**Convoluciones por grupos.** El model zoo no tiene, así que son redes inventadas de 9 a 13 convoluciones sobre 28x28, con AVX-512:

| Red | Hilos | Antes | Ahora | onnxruntime | Veces |
|---|---|---|---|---|---|
| 32 grupos de 4 (ResNeXt) | 1 / 10 | 4,3 / 1,9 | **3,2 / 0,70** | 3,8 / 1,03 | 0,85 / 0,68 |
| 32 grupos de 8 | 1 / 10 | 8,7 / 3,2 | **7,0 / 1,20** | 7,9 / 1,53 | 0,89 / 0,78 |
| 10 grupos de 16 (RegNet) | 1 / 10 | 6,1 / 2,2 | 5,0 / 0,93 | **4,7 / 0,85** | 1,08 / 1,09 |
| 7 grupos de 24 | 1 / 10 | 7,3 / 2,7 | **6,0 / 0,98** | 6,5 / 1,36 | 0,92 / 0,72 |
| 2 grupos de 128 (AlexNet) | 1 / 10 | 23,3 / 5,5 | 18,0 / 2,6 | 17,3 / 2,7 | 1,04 / 0,98 |
| 3 grupos de 1x1 y mezcla (ShuffleNet v1) | 1 / 10 | 1,1 / 1,3 | 0,78 / **0,29** | 0,77 / 0,49 | 1,02 / 0,60 |

En los grupos de 16 los núcleos van igual que los de onnxruntime (64 y 66 productos por ns en 3x3, 73 y 72 en 1x1); no se ha localizado de dónde sale el resto.

**Las tablas que siguen son anteriores a los bloques.** Mediana de 20 ejecuciones con una imagen, en milisegundos; mejor de dos rondas alternadas, con la máquina cargada (carga media de 22 a 40), así que son aproximados. `forja → OpenVINO` es `forja::graph` compilando el modelo entero con el plugin de CPU de OpenVINO 2026 en `f32`.

| Modelo | forja-rs CPU | forja-rs → OpenVINO | onnxruntime CPU | OpenVINO directo |
|---|---|---|---|---|
| mnist-12 | 0,09 | 0,06 | **0,05** | 0,09 |
| squeezenet1.1 | 14,5 | 2,2 | 5,1 | **1,6** |
| resnet18-v1 | 28 | 9,5 | 14 | **9,0** |
| mobilenetv2-12 | 43 | 2,0 | 3,9 | **1,9** |

- **Pasar el grafo entero a OpenVINO no cuesta casi nada:** forja-rs queda a menos de un 40 % de OpenVINO directo, y por delante de onnxruntime.
- **El intérprete de forja-rs en CPU perdía** de 2 a 11 veces frente a onnxruntime, porque iba nodo a nodo. Con los bloques ya no (tabla de arriba).

Otros modelos del model zoo, en tiempo de CPU del proceso con un hilo (en milisegundos), que la carga de la máquina altera menos que el tiempo real: entre 45 y 85 durante la medida. Dos rondas; con diferencias de hasta un 50 % entre ellas, son aproximados.

| Modelo | forja-rs | onnxruntime | Veces |
|---|---|---|---|
| BERT-SQuAD (256 tokens) | 1217-1781 | 923-933 | 1,3-1,9 |
| super-resolution | 187-226 | 156-177 | 1,2-1,3 |
| emotion-ferplus | 62-64 | 29-32 | 2,0-2,1 |
| shufflenet-v2 | 26 | 10-12 | 2,2-2,6 |
| tiny-yolov3 | 183-263 | 88-104 | 1,8-3,0 |
| SSD-MobileNet v1 (con `Loop`) | 128-177 | 66-73 | 1,8-2,7 |
| FasterRCNN (una ronda) | 6679 | 3065 | 2,2 |
| MaskRCNN (una ronda) | 7274 | 3958 | 1,8 |

Los modelos en 8 bits tienen [su propia tabla](#modelos-en-8-bits).

- **El intérprete no es el freno:** 0,43 µs por nodo, operación incluida (5000 nodos de un elemento). En BERT son 0,3 ms.

### Modelos en 8 bits

**Velocidad.** Milisegundos de CPU por imagen con un hilo, forja-rs y onnxruntime 1.32 alternados en 12 rondas, con carga de 20 a 28. Mínimo de cada uno, y mediana del cociente de cada ronda:

| Modelo | forja-rs | onnxruntime | Veces |
|---|---|---|---|
| mobilenetv2 del model zoo, `QuantizeLinear` | 12,0 | **4,4** | 2,5 (antes, 28-32) |
| mobilenetv2 del model zoo, `QLinearConv` | 9,2 | **4,5** | 2,6 |
| mobilenetv2, cuantizado por onnxruntime | 11,1 | **3,2** | 2,8 |
| resnet18, cuantizado por onnxruntime | 22,8 | **13,2** | 1,8 |
| mobilenetv2 en `f32`, antes de [los bloques](#modelos-onnx-enteros-contra-onnxruntime) | 18,5 | **8,7** | 2,7 |
| resnet18 en `f32`, antes de los bloques | 88,1 | **46,3** | 2,2 |

**Precisión.** Acierto en 500 fotos de la validación de Imagenette (10 clases de ImageNet, elegidas entre las 1000), con 100 de entrenamiento para calibrar:

| Modelo | `f32` | 8 bits, forja-rs | sin atípicos (`1e-4`) | 8 bits, onnxruntime |
|---|---|---|---|---|
| mobilenetv2 | 64,0 % | 64,4 % | 64,6 % | 64,2 % |
| resnet18 | 64,8 % | 64,8 % | 65,6 % | 65,0 % |

- **Las diferencias no significan nada:** con 500 fotos, el error típico de cada cifra es de 2 puntos. Sí dicen que pasar a 8 bits no cuesta acierto medible.
- **Mismos resultados que onnxruntime:** con el mismo archivo en 8 bits, las 24 salidas comparadas (12 fotos por modelo) son iguales, y el acierto en las 500 también.
- **Dejar fuera los atípicos** sube la coincidencia con `f32` en mobilenetv2 (del 90,0 al 93,4 % de las fotos) y no en resnet18 (del 95,8 al 95,2 %). Calibrar tarda de 8 a 11 veces más.
- **Contra torchao:** mismas escalas (hasta el redondeo de `f32`) y mismos códigos en 48 combinaciones de tipo y bloques, salvo en empates, porque torchao multiplica por el inverso de la escala.
- **En GPU no compensa por velocidad:** se calcula en `f32` con los valores redondeados.

Para repetirlo: `scripts/bench_quantized.py` y `examples/onnx_quantized.rs`.

### Pesos guardados, contra ggml

Una capa de 4096x4096 por 1, 16 y 256 filas de activaciones, en milisegundos. CPU: forja-rs y ggml (llama.cpp b13548) por turnos dentro del mismo programa, con 4 hilos cada uno; los de rejilla, con una matriz de importancia de unos. Se reproduce con `cargo run --release --example ggml -- DIR --threads 4 --quiet 5`.

La máquina no estaba en reposo. Solo cuentan las ráfagas en las que los demás procesos usaron menos de 5 de los 10 núcleos: 8 por lado, de 60 ms cada una. Con 10 hilos no hubo huecos bastantes para la tabla entera. El cociente es forja-rs entre ggml: menos de 1, gana forja-rs.

| Pesos | MiB | forja-rs CPU | ggml CPU | Cociente, mejor tiempo | Cociente, medianas | forja-rs CUDA |
|---|---|---|---|---|---|---|
| `f32` | 64 | 0,82 / 2,07 / 28 | 0,92 / 3,42 / 53 | 0,89 / 0,61 / 0,54 | 0,87 / 0,61 / 0,59 | 0,29 / 0,29 / 0,70 |
| `f16` | 32 | 0,29 / 1,70 / 25 | 0,40 / 3,34 / 47 | 0,74 / 0,51 / 0,53 | 0,81 / 0,58 / 0,54 | 0,04 / 0,09 / 0,93 |
| `bf16` | 32 | 0,24 / 1,41 / 25 | 0,30 / 1,55 / 24 | 0,80 / 0,91 / 1,04 | 0,72 / 1,00 / 1,02 | 0,02 / 0,07 / 0,93 |
| `Q8_0` | 17 | 0,17 / 0,73 / 10 | 0,18 / 1,26 / 31 | 0,94 / 0,58 / 0,33 | 1,03 / 0,39 / 0,28 | 0,03 / 0,07 / 0,88 |
| `Q4_0` | 9 | 0,13 / 0,62 / 9,20 | 0,18 / 1,43 / 46 | 0,72 / 0,44 / 0,20 | 0,72 / 0,37 / 0,22 | 0,03 / 0,08 / 0,86 |
| `Q4_1` | 10 | 0,14 / 0,71 / 9,73 | 0,18 / 2,96 / 58 | 0,80 / 0,24 / 0,17 | 0,80 / 0,24 / 0,18 | 0,04 / 0,09 / 0,87 |
| `Q5_0` | 11 | 0,15 / 0,68 / 8,90 | 0,22 / 1,63 / 29 | 0,71 / 0,41 / 0,31 | 0,73 / 0,35 / 0,20 | 0,04 / 0,08 / 0,87 |
| `Q5_1` | 12 | 0,17 / 0,73 / 9,74 | 0,24 / 3,44 / 59 | 0,73 / 0,21 / 0,16 | 0,83 / 0,21 / 0,17 | 0,04 / 0,09 / 0,87 |
| `Q2_K` | 5,3 | 0,11 / 0,69 / 9,04 | 0,11 / 0,77 / 12 | 1,05 / 0,90 / 0,77 | 1,00 / 0,82 / 0,96 | 0,04 / 0,09 / 0,85 |
| `Q3_K` | 6,9 | 0,13 / 0,60 / 10 | 0,15 / 1,11 / 10 | 0,86 / 0,54 / 0,99 | 0,92 / 0,52 / 1,00 | 0,06 / 0,11 / 0,86 |
| `IQ4_NL` | 9,0 | 0,14 / 0,65 / 9,49 | 0,19 / 1,72 / 35 | 0,75 / 0,38 / 0,27 | 0,72 / 0,28 / 0,25 | 0,05 / 0,09 / 0,86 |
| `IQ4_XS` | 8,5 | 0,13 / 0,56 / 8,35 | 0,17 / 0,68 / 9,22 | 0,73 / 0,83 / 0,91 | 0,75 / 0,81 / 0,91 | 0,06 / 0,18 / 0,86 |
| `MXFP4` | 8,5 | 0,15 / 0,63 / 9,15 | 0,19 / 3,02 / 51 | 0,81 / 0,21 / 0,18 | 0,82 / 0,21 / 0,18 | 0,05 / 0,10 / 0,86 |
| `TQ1_0` | 3,4 | 0,15 / 0,57 / 6,94 | 0,15 / 2,35 / 37 | 1,06 / 0,24 / 0,19 | 0,99 / 0,23 / 0,19 | 0,04 / 0,10 / 0,84 |
| `TQ2_0` | 4,1 | 0,06 / 0,49 / 7,13 | 0,06 / 0,94 / 16 | 0,93 / 0,53 / 0,46 | 0,87 / 0,47 / 0,44 | 0,03 / 0,08 / 0,84 |
| `IQ1_S` | 3,1 | 0,26 / 0,74 / 7,70 | 0,25 / 1,02 / 8,13 | 1,02 / 0,72 / 0,95 | 1,17 / 0,66 / 0,80 | 0,04 / 0,09 / 0,85 |
| `IQ1_M` | 3,5 | 0,19 / 0,61 / 10 | 0,22 / 1,47 / 9,80 | 0,85 / 0,41 / 1,02 | 0,81 / 0,44 / 0,82 | 0,05 / 0,10 / 0,84 |
| `IQ2_XXS` | 4,1 | 0,21 / 0,58 / 7,38 | 0,24 / 0,98 / 7,66 | 0,85 / 0,59 / 0,96 | 0,79 / 0,54 / 0,85 | 0,05 / 0,12 / 0,85 |
| `IQ2_XS` | 4,6 | 0,25 / 0,75 / 9,43 | 0,27 / 1,22 / 11 | 0,92 / 0,61 / 0,88 | 0,90 / 0,62 / 0,97 | 0,05 / 0,10 / 0,85 |
| `IQ2_S` | 5,1 | 0,19 / 0,77 / 9,11 | 0,22 / 1,22 / 11 | 0,86 / 0,63 / 0,84 | 0,85 / 0,56 / 0,98 | 0,06 / 0,10 / 0,85 |
| `IQ3_XXS` | 6,1 | 0,18 / 0,56 / 8,10 | 0,36 / 1,04 / 9,71 | 0,51 / 0,55 / 0,83 | 0,53 / 0,49 / 0,93 | 0,06 / 0,10 / 0,85 |
| `IQ3_S` | 6,9 | 0,19 / 0,52 / 6,54 | 0,44 / 0,98 / 6,67 | 0,43 / 0,53 / 0,98 | 0,43 / 0,50 / 0,79 | 0,06 / 0,10 / 0,86 |
| `Q4_K` | 9 | 0,08 / 0,55 / 7,74 | 0,10 / 0,62 / 11 | 0,85 / 0,88 / 0,73 | 0,93 / 0,78 / 0,75 | 0,06 / 0,11 / 0,86 |
| `Q5_K` | 11 | 0,14 / 0,59 / 7,91 | 0,18 / 0,74 / 8,18 | 0,81 / 0,79 / 0,97 | 0,73 / 0,69 / 0,86 | 0,06 / 0,12 / 0,87 |
| `Q6_K` | 13 | 0,12 / 0,73 / 8,92 | 0,14 / 1,10 / 9,09 | 0,89 / 0,66 / 0,98 | 0,98 / 0,60 / 0,96 | 0,04 / 0,09 / 0,87 |

Los tiempos de CUDA son de `t_48d4d7e7` (24-12-2026, RTX 5060 Ti); los de `f32`, de una sesión anterior. Lo que tarda en cuantizar la capa con 20 hilos también:

| Pesos | Cuantizar, forja-rs / ggml (s) |
|---|---|
| `IQ1_S` | **0,25** / 0,32 |
| `IQ1_M` | **0,31** / 0,36 |
| `IQ2_XXS` | 0,41 / **0,37** |
| `IQ2_XS` | 0,68 / **0,46** |
| `IQ2_S` | 0,25 / 0,25 |
| `IQ3_XXS` | **0,45** / 0,95 |
| `IQ3_S` | **0,32** / 0,64 |

- **Ningún formato va más de 1,1 veces más lento que ggml** en el mejor tiempo. Los más justos son `TQ1_0` (1,06) y `Q2_K` (1,05) con una fila, y `bf16` (1,04) con 256. En medianas solo lo pasa `IQ1_S` con una fila: 1,17, y 1,03 en otra tanda.
- **Donde más gana:** desde 16 filas en los formatos en bloques de 32 y los ternarios, entre 2 y 6 veces. En los demás, con 256 filas van a la par: ambos hacen el mismo trabajo por peso.
- **`bf16`:** ggml redondea también las activaciones a `bf16` y su resultado se aparta 2e-3 del exacto. forja-rs las deja en `f32`, y por eso con 256 filas no baja de empatar: hace dos multiplicaciones donde ggml hace una. En huecos sueltos con 10 hilos salió hasta 1,15.
- **Generar texto** (Qwen3-0.6B, 4 hilos, mediana de 7 rondas con carga 20-25 y mucha dispersión): de 0,83 a 1,04 veces la velocidad de llama.cpp con `Q8_0`, y de 0,86 a 1,07 con `Q4_K_M`. Es de una versión algo anterior de estos kernels.
- **Precisión:** los bytes cuantizados son idénticos a los de ggml, también con ceros, bloques constantes y escalas que se redondean a 0; la única excepción es [un error de ggml en `IQ3_S`](BACKENDS.md#formatos-de-rejilla) que forja-rs no copia. En CPU, los productos también redondean las activaciones a 8 bits, con la escala de los bloques de 32 en `f16` como ggml: error de hasta el 1 % del valor mayor (1,1 % con `Q2_K` y los ternarios, igual que ggml), y el resultado coincide con el de ggml hasta 1e-6 en todos los formatos (antes de redondear esa escala a `f16`, hasta 1,5e-3 en los de bloques de 32). En GPU no se redondean.
- **CUDA** no se ha comparado con ggml operación a operación; con llama.cpp entero, en los [resultados de inferllm-rs](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#sin-servidor). Con 16 filas, los pesos cuantizados tardan ahora entre 0,07 y 0,18 ms; antes, entre 0,46 y 0,49, porque se abrían a `f32` desde 9 filas. En las NVIDIA sin tensor cores se abren [desde 129](BACKENDS.md#operaciones-en-una-pasada) (49 en `f16` y `bf16`), en una copia temporal de hasta 256 MiB.

### Pesos en bloques de fuera de GGUF

La misma capa de 4096x4096, por 1, 4, 16 y 256 filas de activaciones, en milisegundos. Las activaciones no se redondean: el resultado es el de los pesos abiertos en `f32`. La referencia es la biblioteca de cada formato: bitsandbytes 0.51, GPTQModel 7.15 (la que usa transformers) y torchao 0.18, con PyTorch 2.16. Se reproduce con `examples/bench -- --blocks` y `scripts/bench_blocks.py`.

En CUDA (RTX 5060 Ti), mejor de dos rondas alternadas:

| Pesos | MiB | forja-rs | Referencia |
|---|---|---|---|
| `f32` | 64 | 0,30 / 0,30 / **0,30 / 0,70** | **0,18 / 0,20** / 0,35 / 0,94 |
| `NF4` | 9,0 | **0,05 / 0,15 / 0,46 / 1,01** | 0,10 / 0,22 / 0,63 / 1,17 |
| `FP4` | 9,0 | **0,04 / 0,15 / 0,46 / 1,00** | 0,10 / 0,22 / 0,61 / 1,20 |
| GPTQ, 4 bits | 9,0 | **0,05 / 0,15 / 0,45** / 0,99 | 0,45 / 0,45 / 0,55 / **0,92** |
| `NVFP4` | 9,0 | **0,06 / 0,19 / 0,51 / 1,00** | 5,02 / 5,06 / 5,20 / 5,90 |
| `MXFP8_E4M3` | 16,5 | **0,05 / 0,16 / 0,50 / 1,01** | 0,73 / 0,79 / 0,99 / 1,60 |
| `MXFP8_E5M2` | 16,5 | **0,05 / 0,17 / 0,50 / 1,01** | 0,78 / 0,78 / 0,92 / 1,50 |
| `MXFP6_E3M2` | 12,5 | **0,05 / 0,16 / 0,48 / 0,99** | 6,80 / 6,80 / 6,96 / 7,49 |
| `MXFP6_E2M3` | 12,5 | **0,05 / 0,16 / 0,49 / 0,99** | 9,10 / 9,17 / 9,25 / 9,86 |
| `MXINT8` | 16,5 | 0,05 / 0,17 / 0,51 / 1,02 | torchao no lo tiene |

En CPU, mejor de 4 rondas alternadas, con carga 5-10 de otros procesos al empezar cada una:

| Pesos | forja-rs, 10 hilos | Referencia, 10 hilos | forja-rs, 1 hilo | Referencia, 1 hilo |
|---|---|---|---|---|
| `f32` | **1,44** / 2,36 / **3,42** / 19,1 | 1,93 / **2,26** / 4,29 / **18,0** | **1,42** / 8,21 / 12,6 / **85,0** | 2,07 / **4,96** / **8,78** / 97,8 |
| `NF4` | **0,30** / **0,59** / **1,23** / **12,6** | 6,21 / 7,02 / 8,35 / 25,9 | **2,22** / **5,69** / **11,0** / **87,8** | 7,00 / 9,92 / 14,2 / 107 |
| `FP4` | **0,32** / **0,66** / **1,45** / **13,4** | 5,84 / 6,76 / 8,59 / 24,2 | **1,93** / **5,07** / **11,1** / **97,2** | 7,00 / 10,3 / 13,9 / 108 |
| GPTQ, 4 bits | **0,32** / **0,79** / **1,43** / **13,8** | 6,43 / 8,53 / 10,1 / 27,6 | **2,02** / **5,26** / **10,5** / **101** | 12,3 / 20,3 / 24,0 / 111 |
| `NVFP4` | **0,60** / **0,95** / **1,75** / **13,9** | 65,0 / 65,6 / 67,3 / 89,2 | **4,38** / **7,32** / **13,8** / **95,3** | 115 / 112 / 115 / 207 |
| `MXFP8_E4M3` | **0,54** / **0,96** / **1,69** / **14,6** | 15,3 / 15,8 / 18,3 / 33,3 | **3,90** / **6,94** / **12,6** / **100** | 50,1 / 53,7 / 57,2 / 159 |
| `MXFP8_E5M2` | **0,59** / **1,13** / **1,82** / **14,0** | 12,3 / 12,9 / 14,3 / 30,3 | **3,63** / **6,57** / **13,7** / **89,0** | 17,5 / 20,8 / 24,1 / 128 |
| `MXFP6_E3M2` | **0,50** / **0,81** / **1,53** / **14,1** | 89,1 / 92,0 / 92,6 / 107 | **3,19** / **6,11** / **10,2** / **86,1** | 207 / 207 / 210 / 313 |
| `MXFP6_E2M3` | **0,51** / **1,06** / **1,71** / **13,6** | 104 / 102 / 106 / 122 | **3,12** / **5,78** / **11,4** / **87,2** | 298 / 296 / 305 / 374 |
| `MXINT8` | 0,61 / 0,95 / 1,55 / 14,0 | — | 4,00 / 6,86 / 11,8 / 105 | — |

- **torchao no compite:** no tiene un producto para estos pesos solos, así que abre la matriz entera y multiplica. Sus núcleos rápidos exigen cuantizar también las activaciones y una GPU con esas instrucciones; no se han medido.
- **GPTQModel gana** en CUDA con 256 filas, y en otra ronda también con 16 (0,40 contra 0,45).
- **Desde 17 filas** las GPU abren los pesos en una copia temporal en `f32`, de hasta 256 MiB. El cruce está hacia 20 filas en la RTX 5060 Ti y 32 en la Radeon 880M.

### Difusión en media precisión

`autocast` en CUDA (RTX 5060 Ti), contra diffusers 0.43.0 con PyTorch 2.16.0, una imagen. Segundos de la mejor de 24-32 pasadas en 3-4 rondas alternadas (el `f16` de forja-rs, justo después), con otros procesos usando de 7 a 19 núcleos. Entre paréntesis, GB de VRAM del proceso con todas las redes cargadas. Detalle por etapas y en los demás dispositivos, en [imagine-rs](https://github.com/AjRoAs/imagine-rs).

| | forja-rs `f32` | forja-rs `f16` | PyTorch `f32` | PyTorch TF32 (de fábrica) | PyTorch `f16` |
|---|---:|---:|---:|---:|---:|
| SD Turbo, 512x512, 1 paso | **0,26** (6,6) | 0,21 (4,3) | 0,53 (8,3) | 0,27 (7,9) | **0,13** (4,0) |
| DiT-XL/2, 256x256, 10 pasos | 0,57 (4,0) | 0,26 (2,3) | 0,64 (4,1) | **0,54** (4,3) | **0,18** (2,2) |

- **En `f32` van a la par, y en `f16` gana PyTorch** por 1,5-1,6 veces.
- **Lo que queda en SD** está sobre todo en el VAE (0,14 contra 0,09 s): sumas, normalizaciones y ventanas, que siguen en `f32` o pasan por memoria.
- **Precisión:** en `f16` y `bf16` forja-rs queda más cerca de la imagen de referencia que PyTorch en el mismo tipo ([tabla](https://github.com/AjRoAs/imagine-rs/blob/main/README.md#dispositivo-tipo-y-cuantización)), porque solo redondea los operandos de los productos.
- **LLM:** en inferllm-rs, `--dtype f16` lee un prompt de 512 tokens de 1,6 a 2,6 veces más rápido (Qwen3-0.6B `f32`: de 8.000 a 20.700 tokens/s; Qwen3-4B `Q4_K_M`: de 1.050 a 2.140). Al generar solo gana con pesos sin cuantizar.

### Entrenar en varios dispositivos

**Mismos números.** `examples/parallel` entrena el mismo transformer (8 bloques de 512, lotes de 16 x 64) de siete formas, y todas dan la misma pérdida con cinco decimales al empezar y tras 8 pasos. Probado con tres parejas: la RTX 5060 Ti por CUDA con ella misma, con la RTX por Vulkan y con la Radeon 880M por HIP.

**Memoria máxima en cada dispositivo**, en MiB, con la RTX abierta dos veces (`cuda:0,cuda:00`):

| Forma | Primero | Segundo |
|---|---:|---:|
| Todo en uno | 1209 | 0 |
| `data`: copia del modelo y parte del lote | 799 | 549 |
| `spread`: igual, con el optimizador repartido | 651 | 651 |
| `layers`: la mitad de los bloques en cada uno | 602 | 615 |
| `pipeline`: igual, con el lote en 4 trozos | 523 | 390 |
| `tensors`: media matriz en cada uno | 777 | 777 |
| `processes`: como `data`, en dos procesos | 944 | 944 |

**Velocidad: no hay cifra que dar.** Esta máquina no tiene dos GPU parecidas, y con las que hay repartir siempre fue más lento que usar solo la RTX.

**Suma entre procesos por TCP** (`Group::all_reduce`) contra gloo, el de PyTorch 2.16 para CPU. En milisegundos, mediana de 12, rango de tres rondas alternadas con carga de 28 a 35:

| Números `f32` | 2 procesos: forja-rs / gloo | 4 procesos: forja-rs / gloo |
|---|---|---|
| 1 | **0,012-0,015** / 0,047-0,058 | **0,018-0,071** / 0,086-0,145 |
| 65 536 | **0,12-0,18** / 0,17-0,48 | 0,35-4,9 / 0,64-1,3 |
| 1 048 576 | 1,5-2,0 / **1,2-1,3** | 2,9-3,9 / **2,3-3,4** |
| 25 000 000 | 48-53 / **29-34** | 79-105 / **63-83** |

### Un dispositivo remoto

Una época de MNIST en la RTX 5060 Ti por CUDA, en local y desde otro proceso de la misma máquina, con la distancia simulada. Segundos en 3 rondas, con la GPU compartida y carga de 33 a 44:

| Local | Otro proceso | A 10 ms |
|---:|---:|---:|
| 0,68-1,21 | 1,01-1,24 | 1,12-1,27 |

Los pesos son los mismos, bit a bit. La mejor época remota tarda 1,5 veces lo que la mejor local, y la distancia apenas añade. Cuesta más leer un valor (un viaje) y mover tensores grandes (de 4 a 6 veces más lento): [tabla entera](../crates/forja-remote/README.es.md#lo-que-cuesta-la-distancia). No se ha comparado con `burn-remote` ni con el RPC de PyTorch.

### Un modelo repartido

`--device N@cuda:0+cpu` en inferllm-rs contra llama.cpp b13548 con el mismo reparto, en tokens/s y con la proporción de cada ronda. RTX 5060 Ti y CPU, 6 hilos por programa, con otros procesos ocupando 14-19 de los 20 hilos:

| Modelo | Capas en la GPU | Rondas | Leer 128 tokens: inferllm-rs / llama.cpp | Generar: inferllm-rs / llama.cpp |
|---|---|---:|---|---|
| Qwen3-8B `f32`, 32,8 GB | 12 de 36 | 2 | 9,4 / 34 y 15 / 40 (0,27 y 0,37) | 0,85 / 2,1 y 1,2 / 2,7 (0,40 y 0,44) |
| Qwen3-8B `Q8_0` | 18 de 36 | 3 | 32 / 82 (0,23 a 0,42) | 3,7 / 1,8 (1,37 a 2,05) |
| Llama 3.2 1B `f32` | 8 de 16 | 3 | 60 / 157 (0,27 a 0,43) | 7,5 / 2,5 (1,21 a 2,99) |
| Llama 3.2 1B `f32`, repetido | 8 de 16 | 3 | 63 / 154 (0,31 a 0,41) | 8,4 / 7,3 (0,51 a 2,89) |

- **llama.cpp lee el prompt 2,5 a 4 veces más rápido,** igual que con todo en la CPU: la causa principal son los productos en CPU, no el reparto. Y con Qwen3-8B en `f32` también genera más del doble de rápido. En las otras filas, generar queda dentro del ruido.
- **`auto`** va a la par del mejor dispositivo solo (0,99 y 1,03 de mediana, con el control en 1,00), también cuando la CPU y la GPU se llevan un 20 %. [Detalle](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#modelo-repartido-entre-dispositivos).
- **Las copias cuestan poco:** llevar y traer el estado de un token (4 KB) tarda 42-60 µs en la Radeon por Vulkan, contra 0,3-9 ms por bloque.
- **Partes a la vez,** SD Turbo, 16 imágenes seguidas, segundos por imagen en 2-3 rondas alternadas: todo en la RTX **0,37-0,46**; con el texto en la XDNA, 0,49-0,70; con el VAE en la Radeon, 2,1-2,2. En esta máquina repartir las partes libera memoria de la RTX, pero no acelera.

### Un modelo ONNX repartido

`Session::split` ([cómo corta](BACKENDS.md#un-modelo-en-varios-dispositivos)). PyTorch no ejecuta ONNX y Burn genera el código del modelo en un solo dispositivo, así que aquí forja-rs se compara consigo misma.

**Los mismos valores.** Error máximo contra onnxruntime, con la mitad de los bloques en la RTX (CUDA) y la otra mitad en la CPU:

| Modelo | Valores hasta | Repartido | Todo en la RTX |
|---|---:|---:|---:|
| resnet18-v1-7 | 14 | 8,6e-6 | 7,7e-6 |
| bertsquad-12 | 9 | 1,3e-5 | 1,4e-5 |
| gpt2-10 | 238 | 1,1e-4 (4,5e-7 relativo) | 9,5e-5 |

**Cabe lo que cuenta.** Con `Device::limit_memory` en lo justo que forja-rs calcula, 14 modelos del model zoo corren enteros, y con sitio para el 60 % de los pesos corren repartidos con la CPU o en ella: 112 de 112 ejecuciones en CUDA, HIP, Vulkan y OpenCL.

**Lo que cuesta cortar un modelo que cabe.** Tiempo del reparto dividido por el de cada dispositivo solo, en 3 rondas de 30 pasadas alternadas. La máquina estaba muy cargada, con la RTX compartida, así que solo valen las proporciones:

| Modelo y reparto | Contra la CPU sola | Contra la RTX sola |
|---|---|---|
| bertsquad-12, mitad final en la RTX y resto en la CPU | 0,61-0,66 | 2,1-3,8 |
| resnet18, mitad final en la RTX y resto en la CPU | 0,81-0,90 | 2,5-6,9 |
| resnet18, principio en la RTX y 3 últimos bloques en la CPU | **0,26-0,50** | 1,3-2,2 |
| gpt2-10 (8 tokens), mitad final en la RTX y resto en la CPU | 1,15-2,8 | 0,64-0,91 |
| bertsquad-12, mitad final en la RTX y resto en la Radeon | 0,75-0,90 contra la Radeon | 1,2-1,6 |

- **Repartir solo compensa si el modelo no cabe.** En esas rondas siempre perdió contra el mejor dispositivo solo.
- **En una red convolucional conviene dar a la GPU el principio,** donde está el cálculo: `auto` lo prueba; `cuda:0+cpu` llena desde el final, como en el resto de modelos, y para lo contrario hay que escribir `3@cpu+cuda:0`.
- **GPT-2 con 8 tokens** son cientos de operaciones muy pequeñas: con la RTX ocupada por otros programas, la CPU sola fue más rápida que ella.

**`auto` contra el mejor dispositivo solo.** Radeon y CPU, 7 modelos, 20 rondas de 80 pasadas en orden aleatorio: mediana de 1,014 veces el tiempo del mejor, con una segunda copia del mismo modelo como control en 1,014. 18 rondas quedan en 1,04 o menos. Las otras dos dan 1,07: en una el control se va a 1,10, y en la otra la Radeon y la CPU empatan. Siempre eligió un solo dispositivo.

Con la RTX, que otros programas ocupaban a ratos hasta el 100 %, eligió el de mejor mediana en 16 de 19 rondas. En las otras tres el elegido tardó de 1,3 a 1,7 veces más: `auto` mide una vez, al preparar el modelo, y no se entera si la carga cambia después. Sin medir con la RTX libre.

## Productos por dispositivo, cuantización y formato

Regla 5 de la [hoja de ruta](HOJA_DE_RUTA.md#reglas-de-diseño): todo producto, en cualquier dispositivo, cuantización y formato. Aquí solo cuenta lo ejecutado de verdad con un modelo real. ✅ funciona, ❌ falla, — sin probar.

**Dispositivos.** `gpu:0` es la RTX 5060 Ti por Vulkan y `hip:0` la Radeon 880M.

| Producto | cpu | cuda:0 | gpu:0 | opencl:0 | hip:0 | xdna |
|---|---|---|---|---|---|---|
| inferllm-rs (Qwen3-0.6B) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| inferllm-rs, GPTQ, AWQ y bitsandbytes publicados (4) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| imagine-rs, DiT-XL/2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ 34 dB |
| imagine-rs, SD Turbo | ✅ | ✅ | ✅ 81 dB | ✅ | ✅ | ✅ |
| speak-rs, translate-rs (1) | ✅ | ✅ | ✅ | — | ✅ | — |
| view-rs (1) | ✅ | ✅ | ✅ | — | — | — |
| transcribe-rs (1) | ✅ | — | ✅ | — | — | — |

(1) Según su documentación; no se ha repetido aquí. Estos productos aún no usan `io::Weights` ni `Setup`.

**Tipos y cuantización**, cargando pesos `f32` y convirtiéndolos al leer:

| Producto | `f32` | `f16` | `bf16` | `q8_0` | `q4_k` | `iq4_xs` | `mxfp4` | `mxfp8` | `nvfp4` | `nf4` |
|---|---|---|---|---|---|---|---|---|---|---|
| inferllm-rs, diferencia media de log-probabilidad | 0 | 0,001 | 0,008 | 0,04 (2) | 0,60 | 0,53 | 0,62 | 0,15 | 0,63 | 0,53 |
| imagine-rs, SD Turbo, PSNR en dB | 80 | 65 | 44 | 33 | 19 (3) | — | — | 21 | — | 16 |
| imagine-rs, DiT-XL/2, PSNR en dB | 70 | 52 | 33 | 21 | 22 (3) | — | — | 15 | — | 18 |

En CPU. inferllm-rs se compara con sus pesos `f32`, en las 5 opciones más probables de cada posición de un texto; imagine-rs, con diffusers en `f32`. Los demás dispositivos dan casi lo mismo, salvo:

- **CUDA con `f16` y `bf16`** calcula además en ese tipo: SD 54 y 37 dB, DiT 49 y 35.
- **DiT con `q8_0`:** 27 dB en GPU, que no redondean las activaciones a 8 bits.
- **XDNA** calcula en `bf16`: DiT en `f32` baja de 70 a 34 dB y SD de 80 a 69.

(2) El archivo `f32` sale de uno `Q8_0`, así que volver a ese tipo no pierde nada: en GPU la diferencia es 0. (3) Con el resto en `f16`. Por debajo de unos 30 dB la imagen es correcta, pero con otra composición.

**Formatos de archivo:**

| Producto | safetensors | GGUF | `.pt`, `.pth`, `.bin` | `.bpk` |
|---|---|---|---|---|
| inferllm-rs | ✅ (4) | ✅ | ✅ (5) | — |
| imagine-rs | ✅ | — | ✅ DiT original | — |
| forja-rs, `io::Weights` (`tests/weights.rs`) | ✅ | ✅ | ✅ | ✅ |

(4) Directorios de Hugging Face, con `config.json` y `tokenizer.json`. Qwen3-0.6B y Llama 3.2 1B dan el mismo texto que desde GGUF, y los modelos GPTQ, AWQ y bitsandbytes (NF4), el mismo que transformers en `f32`. NVFP4 y MXFP8 generan texto correcto en CUDA, sin comparar ([resultados](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#directorios-de-hugging-face)).

(5) `pytorch_model.bin` en un directorio de Hugging Face, probado con los pesos de Qwen3-0.6B guardados con `torch.save`.

## Fuentes

- PyTorch: paquete 2.16.0 instalado y [backends de ExecuTorch](https://docs.pytorch.org/executorch/main/backends-overview.html).
- Uso de navegadores: [Can I use](https://caniuse.com/webgpu) y Web3D Survey ([WebGPU](https://web3dsurvey.com/webgpu), [WebGL 2](https://web3dsurvey.com/webgl2)), consultados el 22 de diciembre de 2026.
- Burn: README, manual y API pública de todos sus crates en 0.23.0-pre.4 (`aa816f6`), sacada con `scripts/burn_api.py`.
