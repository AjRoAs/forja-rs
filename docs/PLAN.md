# Plan para cerrar los huecos con otras librerías

Escrito el 28-12-2026 sobre `9388cbd`. Es una propuesta: nada está en marcha y cada etapa empieza cuando Alberto la elige. Compara con PyTorch, tinygrad, Burn, Candle, ggml, MAX (Mojo), PaddlePaddle, MLX y TensorFlow. La velocidad no está aquí: sigue en [TAREAS.md](TAREAS.md).

## Orden

| Etapa | Qué da | Depende de | Riesgo | Tiempo del agente |
|---|---|---|---|---|
| [1. Funciones que faltan](#1-funciones-que-faltan) ✅ | Unas 70 funciones de PyTorch | — | Bajo | 2-3 h |
| [2. Exportar a ONNX](#2-exportar-a-onnx) ✅ | Usar en otros programas los modelos de forja-rs | — | Bajo | 2-3 h |
| [3. Segundas derivadas](#3-segundas-derivadas) ✅ | Hessianos, `jvp`, penalización del gradiente | — | **Alto** | 3-6 h |
| [4. Entrenamiento](#4-entrenamiento) 🟡 | QAT, Adam de 8 bits, EMA, ajustar modelos ONNX, capas y optimizadores | 1 | Medio | 4-7 h |
| [5. Pesos y LLM](#5-pesos-y-llm) 🟡 | Mapear archivos, MoE, Mamba, servidor completo (puntos 1–3 en forja-rs hechos; 4–6 en `inferllm-rs`) | — | Medio | 4-7 h |
| [6. Python y C](#6-python-y-c) | Usar forja-rs sin Rust | Decisión A | Medio | 2-4 h |
| [7. Tipos](#7-tipos) | Enteros coherentes, 64 bits en GPU, complejos, dispersos | Decisiones B y C | **Alto** | 6-12 h |
| [8. Compilar y fusionar](#8-compilar-y-fusionar) | Modelos enteros más rápidos en CPU y GPU | 2 | **Alto** | 5-10 h |
| [9. Hardware y publicación](#9-hardware-y-publicación) | Mac, Intel, Windows, ARM, varias GPU | Equipos | — | Según el equipo |

Los tiempos son estimaciones de lo que tarda el agente, incluidas compilaciones y pruebas. La única parte medida es la suite con los productos: unos 28 minutos por pasada con la RTX libre.

Las etapas 1, 2 y 3 son independientes. La recomendación es hacerlas en ese orden: las dos primeras dan mucho con poco riesgo.

## Reglas para todas

- Una etapa cada vez, en una rama propia, con un commit por punto.
- Cada función se compara con PyTorch (`scripts/gen_*_fixtures.py`), con su gradiente y con NaN, infinitos, formas vacías y enteros grandes.
- Una función se compone con las que hay. Solo lleva kernel propio si una medida lo justifica.
- Se integra en `main` local con la suite en verde en los 7 dispositivos y `llvmpipe`, y con los tests de los productos. Subir a GitHub se pregunta.
- Al cerrar una etapa se actualizan este archivo, COMPARATIVA y PENDIENTE.

## 1. Funciones que faltan

**Hecha** el 28-12-2026. `tests/more_ops.rs` compara los resultados y los gradientes con PyTorch en los 7 dispositivos. Límites en [PENDIENTE.md](PENDIENTE.md#álgebra-lineal-señal-y-visión-lo-que-falta).

- **Nombres distintos de PyTorch:** `masked_scatter` ya existía como `mask_scatter`; `fftn` es `dft_axes`; `repeat_interleave` con una lista es `repeat_each`; `reshape` con -1 es `reshape_infer`.
- **Tolerancias:** 1e-5 del mayor valor en `f32` (5e-5 donde el gradiente lleva una inversa al cuadrado o una diferencia de autovalores) y 1e-11 en `f64`. Las especiales se miran además elemento a elemento. `i0` e `i1` admiten `2|x|` unidades más, porque Vulkan permite a su exponencial un error de `3 + 2|x|`.
- **Donde PyTorch no es la referencia:** su `trigamma` se aparta 5e-10 del valor exacto y su `gammainc`, 2e-10 (comprobado con 40 cifras). Se usan su función zeta y SciPy.

Lo que sigue es el plan tal como se escribió.

En `src/tensor/`. Las del primer grupo se componen con operaciones que ya existen.

1. **Básicas:** `lerp`, `addcmul`, `addcdiv`, `nan_to_num`, `heaviside`, `copysign`, `frexp`, `ldexp`, `gcd`, `lcm`, `kron`, `tensordot`, `linspace`, `logspace`, `diff`, `trapezoid`, `rot90`, `repeat_interleave`, `reshape` con -1.
2. **Estadística y búsqueda:** `quantile`, `histogram`, `bincount`, `kthvalue`, `mode`, `nanmean`, `nansum`, `cdist`, `pdist`, `searchsorted`, `bucketize`, `isin`, `unique_consecutive`, `masked_scatter`. Usan `sort` y las escrituras por posiciones, que ya son exactas con enteros.
3. **Especiales:** `lgamma`, `digamma`, `polygamma`, `erfinv`, `i0`, `i1`, `sinc`, `xlogy`, `igamma`, `zeta`. Bessel y polinomios ortogonales, solo si alguien los pide.
4. **Señal:** FFT en varios ejes (repitiendo `Tensor::dft`), `hfft`, `fftshift`, ventanas de Kaiser y Bartlett.
5. **Álgebra:** `solve_triangular`, `cholesky_solve`, `slogdet`, `matrix_power`, `matrix_exp`, `matrix_rank`, `pinv`, `lstsq` y `eigh`. `eig` espera a los números complejos.
6. **Azar:** `randint`, `randperm`, Poisson, gamma, Gumbel, y distribuciones con `log_prob`, entropía y divergencia KL: normal, uniforme, categórica, Bernoulli, gamma, beta y Dirichlet.

**Hecho cuando** cada función coincide con PyTorch en los 7 dispositivos. La tolerancia de las especiales y las factorizaciones se justifica con una cuenta.

**Ojo:** el gradiente de `eigh` no existe con autovalores repetidos; se documenta como en PyTorch.

## 2. Exportar a ONNX

**Hecha** el 28-12-2026: [cómo se usa y qué se comprobó](BACKENDS.md#guardarlos-como-onnx). Lo que sigue es el plan tal como se escribió.

`Graph::capture` ya graba un modelo con operadores de ONNX (`src/graph/capture.rs`). Falta escribir el archivo: `src/graph/proto.rs` solo lee.

1. Escritor de protobuf y `Graph::save_onnx`, con pesos fuera del archivo cuando pase de 2 GB, el límite de protobuf.
2. Nombres de entradas, salidas y pesos tomados del modelo.
3. Entradas en más tipos que `F32` e `I32`.
4. Tamaños dinámicos: una captura fija las formas. Primera versión, solo el eje del lote, comprobado con dos capturas de tamaño distinto.
5. Operadores del usuario en el importador: registrar uno propio o sustituir uno de serie.

**Hecho cuando** una red de convoluciones, un transformer y un LSTM exportados pasan `onnx.checker`, dan lo mismo en onnxruntime dentro de la tolerancia de `f32`, y forja-rs los vuelve a leer.

## 3. Segundas derivadas

**Hecha** el 28-12-2026. [Cómo se usa y qué queda fuera](BACKENDS.md#segundas-derivadas).

- **Comprobado con PyTorch** (`tests/second.rs`): 231 casos con las derivadas cruzadas y la del gradiente de salida, en `f64` en la CPU y en `f32` en los 7 dispositivos. Una red de convoluciones y otra de atención, con penalización del gradiente, dan los mismos pesos en cada uno de cuatro pasos.
- **Tamaños y tipos:** otros 43 casos en `f32`, `f16` y `bf16` coinciden con `f64`, con tamaños a los dos lados de donde cambia el kernel.
- **Auditoría:** con `backward` sustituido por el modo nuevo pasan 581 tests de los que ya había, en la CPU. Los 16 que no son lo que queda fuera, los empates del *pooling*, el número de kernels lanzados y los últimos dígitos.
- **`backward` normal no cuesta más:** en una red densa, una de convoluciones y una de atención hace las mismas reservas en la CPU, llega a la misma memoria máxima en CUDA y tarda entre 0,95 y 1,00 veces lo de antes.

Lo que sigue es el plan tal como se escribió.

Hoy `Tensor::walk_back` (`src/tensor.rs`) calcula los gradientes dentro de `no_grad`. Cada operación recibe sus entradas y devuelve gradientes hechos con operaciones normales, así que buena parte ya se podría derivar otra vez.

**El peligro es un resultado falso sin aviso.** Donde el gradiente usa un kernel propio, el resultado no tiene historia y la segunda derivada saldría 0. Un recuento automático y aproximado encuentra 94 funciones de gradiente; al menos 8 tocan los datos directamente. Además hay gradientes en una pasada (normalizaciones, recurrentes, pérdidas) que habrá que recomponer.

1. **Modo nuevo** `backward_graph`, que no apaga la grabación. El modo normal no cambia, ni en resultado ni en memoria.
2. **Error antes que ceros:** al empezar, toda operación se considera no derivable dos veces y da un error con su nombre. Se marca como apta solo cuando pasa su prueba.
3. **Operaciones, por orden:** aritmética, reducciones y movimiento; producto de matrices; activaciones y `softmax`; convolución; normalizaciones; atención; recurrentes.
4. **Encima de eso:** `hessian`, `jacobian`, y `jvp` como derivada de una derivada.
5. **`vmap`** no entra. La alternativa es pasar los datos como un lote. Se reconsidera si un modelo real lo necesita.
6. **Aparte, pequeño:** avisar con el gradiente de un tensor (*hooks*) y no calcular el de los parámetros congelados.

**Hecho cuando** cada operación marcada coincide con `torch.autograd.gradgradcheck` en `f64` en la CPU y con PyTorch en `f32` en los demás; una red con penalización del gradiente entrena igual que en PyTorch; y entrenar en modo normal no tarda más ni gasta más memoria.

**Punto de control:** al acabar la aritmética y el producto de matrices se para y se decide si seguir.

## 4. Entrenamiento

**A medias** el 29-12-2026: hechos los puntos 1 y 2, probados en la CPU; el 3, por tensor; y del 4, `TrainingSession` con 131 operadores, comparada con PyTorch en modelos completos en la CPU. Del 5 están las capas y las cuatro pérdidas, probadas en la CPU. Del 6, el estado repartido entre procesos (ZeRO-1), también en `forja-train` (`Learner::shard_optimizer`), probado con tres procesos en una misma tarjeta con CUDA, OpenCL y `gpu:0`. El 7 está hecho y probado en la CPU el 30-12-2026.

Los gradientes salen mientras se calculan los siguientes (`Group::backward`), probado y medido en la CPU.

**Falta para cerrarla:** probar `Group::backward`, `TrainingSession`, las capas y pérdidas nuevas, y PPO, A2C y SAC, en los demás dispositivos; y probar ZeRO-1 en HIP y con una tarjeta por proceso ([detalle](PENDIENTE.md)).

1. **Optimizadores:** RAdam, NAdam, Adamax, Adadelta, ASGD, Rprop y LARS. SparseAdam espera a los tensores dispersos. Media móvil de pesos (EMA y SWA).
2. **Adam de 8 bits** contra `bitsandbytes`, con reanudación bit a bit ([detalle](PARIDAD-PENDIENTE.md)).
3. **QAT:** redondear al avanzar y dejar pasar el gradiente. Parte de `QuantScheme`, que ya define los formatos.
4. **Ajustar un modelo ONNX importado:** `Session` corre sin gradientes y con pesos constantes ([detalle](PARIDAD-PENDIENTE.md)).
5. **Capas:** `SyncBatchNorm`, `EmbeddingBag`, `ChannelShuffle`, `AlphaDropout`, `SpectralNorm`, `Maxout`, `FractionalMaxPool`, ALiBi. **Pérdidas:** las cuatro que faltan de PyTorch.
6. **Varios procesos:** repartir el estado del optimizador (ZeRO) y enviar gradientes mientras se calculan los siguientes. Se programa y se prueba con varios procesos en una tarjeta, por la memoria del programa; cuánto acelera no se puede medir sin dos GPU.
7. **Refuerzo:** PPO, A2C y SAC, en `forja-rl`.

**Hecho cuando** cada punto da la misma trayectoria que su referencia y se reanuda bit a bit.

## 5. Pesos y LLM

**Hecha** el 29-12-2026 (rama `stage5-pesos-llm` en `forja-rs` e `inferllm-rs`).

- **Mapeo en memoria (`forja-rs`: `io::Weights`, `SafeFile`, `Gguf`, `BurnPack`, `PtFile`, `io::load`):** `Weights::open` mapea en solo lectura sin dependencias externas (64 bits Unix `mmap` / Windows `CreateFileMappingW` + `MapViewOfFile`, con respaldo por lectura normal en otros destinos y `Weights::open_copied` para desactivarlo). En CPU los tensores alineados a 4 bytes apuntan directo al archivo (`Tensor::is_mapped()`), sin copiar a memoria privada y con copia al escribir si un optimizador los actualiza; en GPU se suben desde la vista mapeada sin copias intermedias en el host. Medido con 64 MiB (`cargo test --test weights bench_mmap_memory_and_time -- --ignored --nocapture`): en CPU la memoria privada baja de 66,6 a 2,5 MiB (26×) y la carga de 38,4 a 1,5 ms en safetensors (33,4 a 1,3 ms en GGUF); en CUDA, Vulkan y DX12 la carga baja un 20–55 %.
- **MoE (`forja-rs`: `nn::Moe`, `nn::GatedFeedForward`, `nn::route`, `nn::Routing::balance_loss`):** reparto disperso a los `top_k` expertos visitados, experto compartido opcional y pérdida de balanceo; comprobado en `tests/moe.rs` contra PyTorch 2.16 (`f64` en CPU a 1e-11 y `f32` en 6 dispositivos), con casos límite y segundas derivadas.
- **Mamba y RWKV (`forja-rs`: `Tensor::selective_scan`, `nn::Mamba`, `nn::MambaCache`, `Tensor::wkv`, `nn::RwkvBlock`, `nn::RwkvCache`):** recorridos lineales compuestos por barrido asociativo paralelo en ⌈log₂ L⌉ pasos, y el de Mamba en una pasada en CPU cuando nadie pide gradientes; comprobados en `tests/ssm.rs` contra PyTorch 2.16 (`f64` en CPU a 1e-11 y `f32` en 6 dispositivos), con equivalencia paso a paso en caché, casos límite y segundas derivadas.
- **Arquitecturas MoE y Mamba (`inferllm-rs`: `src/mamba.rs`, `src/model.rs`, `src/source.rs`, `src/source/config.rs`):** soporte de `mixtral`, `qwen2_moe`, `qwen3_moe` (expertos apilados y por experto, más experto compartido opcional) y `mamba` (recorrido selectivo + estado incremental en sesión y `Batch`), más conversión a GGUF. Comprobados contra `transformers` 5.x en `f64` (`tests/small_models.rs` y `tests/batch.rs`, CPU y CUDA, error `< 1e-4` en CPU y `< 2e-4` en CUDA).
- **Servidor OpenAI (`inferllm-rs`: `src/sample.rs`, `src/grammar.rs`, `src/batch.rs`, `src/server.rs`):** `logprobs` y `top_logprobs` (en `/v1/chat/completions` y `/v1/completions`, entero y en streaming), `presence_penalty`, `frequency_penalty`, `logit_bias`, decodificación restringida byte a byte (GBNF, `response_format: json_object` y `json_schema`) y `tools` / `tool_choice` (`none`, `auto`, `required`, función concreta, `role: "tool"` y `finish_reason: "tool_calls"`). Comprobado de extremo a extremo sobre HTTP real en `tests/server.rs`.
- **Decodificación especulativa (`inferllm-rs`: `src/speculate.rs`, `Model::forward_all`, `--draft` / `--draft-tokens` en CLI):** verificación por lotes de `lookahead` tokens con rebobinado exacto de caché KV en ambos modelos y muestreo por rechazo (Leviathan et al.) para `temperature > 0`. Comprobado en `tests/speculate.rs` (CPU y CUDA): a `temperature == 0` produce secuencias idénticas token a token a `generate` tanto con borrador propio (100 % de aceptación) como con un borrador menor de 1 capa.

Lo que sigue es el plan tal como se escribió.

Los tres primeros van en forja-rs; el resto, en `inferllm-rs`.

1. **Mapear el archivo en memoria** en `io::Weights`: varios procesos comparten los pesos y la carga no los duplica. Medir memoria y tiempo antes y después.
2. **MoE:** capa con reparto de tokens entre expertos.
3. **Mamba:** recorrido selectivo como operación, primero compuesto. RWKV, después.
4. **Arquitecturas:** una con MoE y una con Mamba, para probar lo anterior con modelos reales. El resto, según lo que se use.
5. **Servidor:** `logprobs`, penalizaciones y `logit_bias`; luego salida con gramática o esquema JSON; luego herramientas. Imágenes y sonido, al final.
6. **Decodificación especulativa** con un modelo pequeño: con temperatura 0 el texto debe ser idéntico.

**Hecho cuando** cada arquitectura da el mismo texto que transformers o llama.cpp, y el servidor pasa pruebas con el cliente de OpenAI.

## 6. Python y C

Dos crates aparte: el núcleo no gana dependencias.

1. **C:** abrir un dispositivo, cargar un modelo ONNX, ejecutarlo y leer los errores.
2. **Python:** lo mismo, y además tensores, gradientes, capas y optimizadores. Intercambio con NumPy y PyTorch sin copiar cuando sea posible (DLPack).

**Hecho cuando** un MNIST se entrena desde Python con los mismos pesos que en Rust, y un programa en C ejecuta un modelo exportado en la etapa 2.

## 7. Tipos

Lo más invasivo: toca todos los backends y puede cambiar resultados en los productos.

1. **Enteros coherentes** (decisión B): `mean`, `matmul`, `cat`, `masked_fill` y otras cambian hoy el tipo.
2. **64 bits en GPU:** CUDA y HIP primero; OpenCL si la tarjeta lo admite. WebGPU no puede.
3. **Complejos** (decisión C): `C64` como pares de `f32`, para FFT, aritmética, módulo y ángulo. Después, `eig`.
4. **Dispersos** (decisión C): formato COO y CSR, producto por denso, y SparseAdam.
5. **Cuantizados como tensores:** cambiar forma, seleccionar y unir sin abrirlos.

**Hecho cuando** coincide con PyTorch y ningún producto cambia su salida. Donde cambie a propósito, se dice cuál.

## 8. Compilar y fusionar

Primero medir: cada punto se hace solo si un modelo real mejora más que el ruido.

1. Que un producto o una convolución absorba la activación que lo sigue, en GPU.
2. Fusión en la CPU.
3. Compilar para CPU y GPU un modelo capturado, reservando la memoria de una vez y repitiendo los lanzamientos.
4. Modelos enteros en la NPU de AMD, que hoy solo hace productos (`t_a50188b2`).

## 9. Hardware y publicación

No se puede hacer en esta máquina. Los pasos están en [PENDIENTE.md](PENDIENTE.md#probar-en-hardware-que-no-tenemos).

| Equipo | Qué cierra |
|---|---|
| Mac con Apple Silicon | Metal, Core ML y ARM |
| Dos GPU iguales, NVIDIA o AMD | NCCL o RCCL, y cuánto acelera el reparto |
| PC con Windows y tarjeta de AMD | HIP en Windows |
| Intel Core Ultra o Arc | NPU y GPU de Intel |
| Portátil o móvil Snapdragon | NPU de Qualcomm |

**Publicar:** el repositorio es público, con licencia MIT. Faltan el nombre en crates.io, la integración continua y la documentación en inglés.

## Decisiones de Alberto

| | Pregunta | Recomendación |
|---|---|---|
| **A** | ¿Hace falta usar forja-rs desde Python o C? | C sí, pequeña. Python, solo si alguien la va a usar: es una segunda API que mantener |
| **B** | ¿Los enteros conservan su tipo? | Sí, como Burn y PyTorch, salvo en `/`. Cambia resultados: revisar los productos |
| **C** | ¿Complejos y dispersos? | Complejos, si se quiere `eig` o señal. Dispersos no: ningún producto los pide |
| **D** | ¿Se publicará el proyecto? | Decidido en diciembre de 2026: sí, con licencia MIT |

## Lo que no se hará

Salvo que cambie la necesidad: TPU de Google y NPU chinas, sin acceso al hardware; cadenas de texto y tensores irregulares, que ningún producto usa; Cortex-M0, que obliga a cambiar el conteo de referencias de todo el núcleo.
