# Funciones de otras librerías que forja-rs no tiene

Solo documentación: desde el 27-12-2026 nadie trabaja en esto y no tiene tarea abierta salvo los enteros grandes, en [TAREAS.md](TAREAS.md#1-errores). Lo que ya está
hecho y cada función de Burn, una a una, en [PARIDAD-BURN.md](PARIDAD-BURN.md).

- **De dónde sale:** de leer el código de Burn 0.23.0-pre.4 y el de forja-rs el 24-12-2026. Antes de empezar un grupo,
  comprueba que el hueco sigue ahí.
- **PARIDAD-BURN.md es más optimista:** su tabla es anterior a esa lectura y da por «equivalentes» algunas de las
  funciones de esta lista. Donde se contradigan, vale esta.
- **Arreglos sin integrar:** la misma lectura encontró errores y corrigió varios en la rama `backup/t_f54636f8`.
- **El código `t_…`** de cada título es la tarjeta que tenía. Sirve para `python scripts/burn_parity.py --card CÓDIGO`
  en los tres grupos que salen en la tabla de huecos de PARIDAD-BURN.md: `t_1a6dd5e5`, `t_c3bc3d7f` y `t_9de9f3c6`.

**Lo más importante:** el primer grupo no es solo una diferencia con Burn. Con enteros mayores de 2^24, forja-rs da
resultados falsos sin avisar.

## Enteros: calcular y devolver en el tipo de la entrada (como Burn)

`t_2a9aa866`

**Problema.** En Burn una operación sobre `Int` devuelve `Int` y calcula exacto. En forja casi todas pasan por la vía de coma flotante y devuelven F32, sin error:
- `/` entre enteros da 3,5 en vez de 3.
- `mean`, `matmul`, `einsum` y las normas ±inf devuelven F32.
- Las constantes de más de 2^24 hacen que el tensor salga en F32.
- `one_hot` no cuenta las clases negativas desde el final.
- `slice_assign`, `masked_fill`, `cat` de una sola parte, `zeros_like` y `full_like` cambian Bool, U8, I8 e I16 a I32.
- `arange` solo acepta i32.
- `item` devuelve f32.
- Las constantes de un tensor F64 se redondean a f32.
- `scatter` con Mul, Min o Max sobre enteros calcula en F32.

Por encima de 2^24 el resultado es falso en silencio.

**Decidir primero.** Hay dos caminos:
- (a) Seguir a Burn y a PyTorch: el tipo del resultado es el de la entrada y los enteros truncan.
- (b) Conservar el F32 y añadir variantes enteras con otro nombre.

La recomendación es (a). Cambia el comportamiento: revisa los productos (inferllm-rs, imagine-rs, transcribe-rs, speak-rs, view-rs, translate-rs) con `cargo check` y sus tests.

**Dónde tocar.**
- `src/tensor/` (`result()`, `promote`, `lane()`), `src/tensor/math.rs`, `create.rs`, `positions.rs` y `slice.rs`.
- En GPU calculan en 32 bits. Para I32 hacen falta kernels de enteros en `cpu.rs`, WGSL (`gpu.rs`), `kernels.c` y `webgl.rs`, o bien que la CPU haga la parte exacta. Documenta cuál de las dos eliges.

**Hecho cuando:**
- Hay casos con enteros grandes (mayores que 2^24) y con negativos en `tests/cases/tensor.rs`, contra PyTorch.
- Pasa en cpu, gpu:0, gpu:1, cuda:0, hip:0, opencl:0, xdna, el emulador QNN y WebGL.
- `cargo test --release --no-default-features` y `cargo clippy --all-targets` limpios.
- PARIDAD-BURN, COMPARATIVA y PENDIENTE al día.

## Tensores: reshape con -1, índices en el dispositivo, lecturas asíncronas con Result y cuantizados como Tensor

`t_07bb6d00`

**Huecos:**
- **`reshape`** no acepta -1 (dimensión inferida) ni 0 (copiar la de la entrada). Burn sí.
- **`select_assign`/`index_put`** solo aceptan `&[u32]` del host. Burn acepta un tensor `Int` en el dispositivo. Leerlo bloquea y en el navegador falla. Usa `Index` de `src/tensor/positions.rs`.
- **Lecturas asíncronas.** La única que devuelve `Result` es `download_async`. Burn devuelve `Result` en `into_data_async`, `try_into_scalar_async` y `Transaction::execute_async`.
- **Cuantizados.** Un tensor cuantizado (`Quantized`) no es un `Tensor`: no se le puede cambiar la forma, seleccionar, sumar ni multiplicar. En Burn sí. Hay que decidir si `Tensor` gana un modo cuantizado (QFloat) o si las operaciones de forma se hacen sobre los códigos.
- **`QuantScheme`.** Rechaza las escalas UE8M0. Falta `QuantPropagation::Propagate`.

**Decidir primero** el diseño de los cuantizados. Es lo que más toca: `src/scheme.rs`, `src/tensor/quantize.rs` y las cuatro implementaciones de tipos de almacenamiento.

**Hecho cuando:**
- Hay casos contra PyTorch y contra Burn (`crates/burn-forja/tests/against_burn.rs`).
- Pasa en los 7 dispositivos y en WebGPU (`scripts/web.py test`), porque `select_assign` debe funcionar en el navegador.
- clippy limpio.
- PARIDAD-BURN al día.

## Capas: opciones de Burn que faltan (recurrentes, atención, normalización, padding Same, LoRA)

`t_e20d583f`

**Huecos** (cada uno leído en los dos códigos):
- **Recurrentes.**
  - Sin `bias = false` ni `batch_first = false`.
  - `Init` toma el fan de las puertas apiladas y no el de cada puerta.
- **Atención.**
  - No se pueden dar a la vez una máscara Bool y un sesgo aditivo.
  - `attention_cached` no acepta máscara ni sesgo.
  - Falta la caché autorregresiva del encoder y del decoder (`forward_autoregressive_inference`, `MhaCache`).
  - No hay pesos con dropout activo.
  - Falta `min_float` en `CrossAttention`.
- **Activaciones y normalización.**
  - `Activation` no tiene `PRelu` ni `SwiGlu`.
  - `Normalization` no tiene `Identity`, épsilon, momento ni `affine = false`.
  - `batch_norm_train` no devuelve la media ni la varianza del lote.
- **Relleno.** Falta `Same` en `PoolOptions` y como ajuste de la capa.
- **Inicializadores.** `Init::apply_to` no toca el sesgo.
- **LoRA y reparametrización.**
  - LoRA no cubre las recurrentes ni las capas del usuario.
  - LoRA no tiene tipo para sus factores (`set_dtype`).
  - Falta `materialize` para fundir LoRA en los pesos.
  - La reparametrización no vive en el parámetro.
  - `fork` no es una sola llamada.

**Dónde tocar.** `src/nn/{recurrent,attention,transformer,more,layers,lora}.rs`, `src/tensor/conv.rs` y `src/nn.rs` (`Module`).

**Referencias.**
- PyTorch: `scripts/gen_nn_fixtures.py` y `tests/nn_layers.rs`.
- Burn: `crates/burn-forja/tests/against_burn.rs`. Ejecuta las mismas capas en Burn y en forja; añade allí cada opción nueva.

**Hecho cuando:**
- Pasa en los 7 dispositivos y en el emulador QNN.
- clippy limpio.
- `burn_backend_tests.py` sin fallos nuevos.
- PARIDAD-BURN y COMPARATIVA al día.

## Optimizadores y gradientes: opciones de Burn que faltan

`t_a7fcacd0`

**Huecos:**
- **Muon:** sin amortiguación (`dampening`) del momento.
- **Adafactor:** el decaimiento de pesos de Burn (`1 - lr*wd`) no se puede expresar.
- **L-BFGS:**
  - `minimize` devuelve la pérdida de antes y no la de después.
  - `tolerance_change` no llega a la búsqueda de línea.
  - No enmascara los parámetros sin gradiente.
- **BCE:** `weight` por clase indexado por el objetivo, con objetivos 1-D.
- **Precisión del optimizador:**
  - No se elige el tipo en que se calcula la actualización (F64).
  - `WeightStorage` no es extensible.
- **Optimizadores y programas propios:**
  - No hay un trait para escribir la actualización de un solo tensor.
  - `Schedule` es cerrado: falta una variante con función propia.
- **Varios dispositivos:** falta `step_multi`, que suma por `ParamId` los gradientes de varios dispositivos.
- **Recorte:** `norm + 1e-6` frente al `min_positive` de Burn.
- **Puntos de control:** falta activar el checkpointing de todo el modelo desde el dispositivo (`Balanced`).
- **CustomOp:** no guarda estado del forward para el backward.

Arreglado en la rama `backup/t_f54636f8`, **sin integrar en `main`**:
- `clip_grad_norm` y `Lbfgs` cuentan una sola vez un parámetro compartido.
- `Learner` respeta el ritmo de cada grupo (`Optimizer::rates`).

**Dónde tocar.** `src/optim.rs`, `src/optim/*.rs`, `src/tensor/train.rs` y `src/tensor/custom.rs`.

**Referencias.** Trayectorias con `scripts/gen_optim_fixtures.py` (PyTorch) y `crates/burn-forja/tests/against_burn.rs` (Burn). Añade allí cada opción.

**Hecho cuando:**
- Pasa en los 7 dispositivos.
- clippy limpio.
- PARIDAD-BURN al día.

## Estado del optimizador cuantizado (8 bits por bloques) y un tipo por estadística

`t_1a6dd5e5`

Hueco que deja `t_577d5344` frente a Burn (`OptimizerStateStorage`, `StatisticCodec`, `AccumulatorStorage`, `AdamMomentStorage`; línea `medias estado:` de `scripts/burn_parity.txt`).

**Qué hay**
`state_dtype(dtype)` en cada optimizador por parámetro (`src/optim.rs`, macro `per_parameter!`, `Slots::step`): guarda todos los buffers en un tipo flotante (`F32`, `F16`, `BF16`, float8) y los vuelve a `F32` para calcular. Probado contra una referencia en `scripts/gen_optim_fixtures.py` (`adamw_bf16_state`).

**Qué falta**
1. **Estadísticas cuantizadas**: Adam de 8 bits por bloques (bitsandbytes `Adam8bit`: cuantización dinámica por bloques de 256/2048, mapa no lineal; Burn: `QuantScheme` como `StatisticCodec`). Decidir primero: ¿reusar `DType::Q8_0` (escala por 32, simétrico, malo para `exp_avg_sq` ≥ 0 con mucho rango) o un formato propio de `blocks.rs` (`BlockWeight`, tabla dinámica como bitsandbytes)? Medir el error de trayectoria de cada opción contra Adam en `f32`.
2. **Un tipo por estadística** (Burn `AdamMomentStorage::new(first, second).with_maximum(..)`): p. ej. `exp_avg` en 8 bits y `exp_avg_sq` en `bf16`.
3. Todo entra en `Optimizer::state` / `io::save_checkpoint` y reanudar sigue siendo bit a bit (`tests/optim.rs::every_optimizer_resumes_bit_for_bit`).

**Hecho cuando**
- Oráculo: `bitsandbytes.optim.Adam8bit` (CPU si el wheel lo permite, si no CUDA) con la misma trayectoria de 8 pasos del MLP de `tests/optim.rs`, tolerancia justificada por el redondeo de 8 bits.
- cpu, gpu:0, cuda:0, hip:0, opencl:0; `cargo test --release --no-default-features` y `cargo clippy --all-targets` limpios.
- Memoria del estado medida (bytes por parámetro) en la tabla de docs/COMPARATIVA.md; mover la línea `medias estado:` a `equiv` y regenerar docs/PARIDAD-BURN.md.

## Archivos de pesos: lo que Burn lee, comprueba o guarda y forja no

`t_d42619fb`

**Huecos encontrados** (leyendo los dos códigos):
- **Pesos cuantizados.** Un modelo cuantizado con `nn::Quantizer` se guarda abierto a F32. Un `.bpk` con un tensor QFloat no se abre entero ("unsupported type").
- **Archivos de PyTorch.** No se lee `torch.save(model)` (NEWOBJ de una clase `nn.Module`). Un objeto Python desconocido junto a los pesos es un error, y Burn lo guarda como Opaque. Tampoco se leen las entradas ZIP comprimidas ni un pickle suelto (`FileFormat::Pickle`). No hay metadatos (`format_version`, `pytorch_version`).
- **Comprobaciones al cargar.** No se rechazan tensores que sobran (`allow_unused`). No hay `validate`/`allow_partial` separados. Falta `DTypeMismatch`: 1,7 en un parámetro I32 se guarda sin aviso. Falta `overwrite(false)`. Los límites del lector (`ReaderLimits`) están fijos.
- **Cómo se agrupan y adaptan los tensores.** Metadatos de safetensors en memoria. Grupos de tensores cuantizados (`TensorGrouping`). Adaptadores que reciben el tipo del módulo dueño. Filtros por función y no solo por expresión regular.

Arreglado en la rama `backup/t_f54636f8`, **sin integrar en `main`**: `io::save` escribe de forma atómica.

**Dónde tocar.** `src/io/{pickle,pytorch,burnpack,store}.rs`, `src/io.rs` y `src/nn/quantizer.rs`.

**Referencias.**
- Fixtures con `scripts/gen_pt_fixtures.py` y `scripts/burn_pack_oracle` (el burn-pack real).
- Archivos publicados de verdad (torchvision, Hugging Face), no solo generados.
- Fuzz del analizador.

**Decidir primero.** Si cargar un `torch.save(model)` debe ejecutar algo. Debe ser que no: reconstruye solo el state_dict, como Burn.

**Hecho cuando:**
- `tests/store.rs` tiene un caso por hueco, y cada caso falla con el código de antes.
- Los productos compilan.
- PARIDAD-BURN, COMPARATIVA y PENDIENTE al día.

## Métricas y bucle de entrenamiento: diferencias con Burn (forja-train, forja-metrics, forja-rl)

`t_277be10b`

**Huecos:**
- **Adaptadores:** aplican siempre sigmoid o softmax. Falta `with_sigmoid` y la entrada en probabilidades.
- **Exactitud y puntuaciones:**
  - `Accuracy` no ignora el relleno.
  - En la media macro de F-beta, una clase ausente cuenta como 0; en Burn queda fuera.
  - BLEU y ROUGE no cortan en el primer token de relleno.
- **Perplejidad:** `ClassificationOutput` no alimenta `Perplexity`.
- **Normalización de las métricas perceptuales:** sin `normalize = false` en LPIPS, A-FINE, DISTS y FID. Las redes de LPIPS y los cabezales CLIP/A-FINE son privados.
- **Acumulación de gradientes:** Burn suma y forja hace la media.
- **Ritmo de aprendizaje:** falta un ritmo por grupo en `LearningRate` y en los metadatos.
- **Hooks del bucle:**
  - `OnOptimizerStep`.
  - Estrategia de entrenamiento propia.
  - `TrainStep::optimize`.
  - Puntos de guardado propios (`Checkpointer`).
- **Dirección de las métricas:** no se elige la dirección en la parada temprana ni en los puntos de guardado.
- **Errores e interrupciones:**
  - No hay errores de métrica con nombre y fase.
  - `Interrupter` no puede parar con un error.
- **Registro y presentación:**
  - Falta un registro global a fichero.
  - Las métricas de texto no se guardan.
  - El panel no puede quedar abierto al terminar.
  - Los decimales no se eligen (`FormatOptions`).
  - Falta un nombre propio para dos copias de una misma métrica.
- **forja-rl:**
  - Un episodio truncado no debe hacer bootstrap.
  - `update_policy`.
  - `ActionDistribution`.

**Decidir antes de tocar.** MS-SSIM (sigue a torchmetrics), DISTS y FID (siguen a pytorch-fid) dan otros números que Burn por decisión. Deja la decisión escrita en la fila. Si añades el modo de Burn, que sea opcional.

Arreglado en la rama `backup/t_f54636f8`, **sin integrar en `main`**: una sola columna de puntuaciones se toma como binaria.

**Referencias.**
- `scripts/gen_metric_fixtures.py` (torchmetrics, scikit-learn, jiwer…).
- `crates/burn-forja/tests/against_burn.rs` para comparar con Burn.

**Hecho cuando:**
- forja-train, forja-metrics y forja-rl pasan en los 7 dispositivos.
- clippy limpio.
- PARIDAD-BURN al día.

## Datos, visión, señal y álgebra: opciones y convenciones de Burn que faltan

`t_c16e9526`

**Huecos:**
- **Datos** (`crates/forja-data`).
  - Faltan `split_chunks` por lotes enteros, `DataLoader` como trait propio y una estrategia de lote que vea los elementos ya leídos.
  - El cargador también difiere: `iter()` sigue la época en curso y no empieza otra.
  - En la base de datos y Hugging Face: SQLite no admite NULL como NaN ni enteros como bool; faltan `db_file` y `split`; no hay `data_dir`/`cache_dir`, y el cargador de Hugging Face solo lee la rama Parquet.
  - Otros conjuntos: `FakeDataset`; `DatasetError` que envuelva otro error; el silencio de speech_commands; CIFAR en HWC.
- **Visión** (`crates/forja-vision`):
  - Cruz con el ancla fuera del centro.
  - NMS: `score >= umbral` y `0` = sin límite.
  - Imágenes de 2 canales.
  - Más formatos de imagen.
  - `GramMatrixLoss`.
- **Señal:** `istft` no debe hacer panic donde ninguna ventana llega; Burn acota el divisor.
- **Álgebra lineal:**
  - QR completo de una matriz alta con gradiente.
  - `solve` con vectores por lotes y difusión.
  - `cosine_similarity` con `eps` opcional.

**Convenciones que difieren por decisión** (se documentan, no se cambian):
- Gradiente simétrico de Cholesky.
- Signos de QR (LAPACK).
- Ventana de Hamming 0,54 (PyTorch).

Arreglado en la rama `backup/t_f54636f8`, **sin integrar en `main`**:
- El borde de `dilate` en I16.
- Ventanas de tamaño 1.
- `pairwise_distance` con p = 0 y p = -inf.

**Referencias.**
- `scripts/gen_{vision,signal,linalg}_fixtures.py` y `scripts/check_datasets.py`.
- `crates/burn-forja/tests/against_burn.rs` para comparar con Burn.

**Hecho cuando:**
- Pasa en los 7 dispositivos.
- clippy limpio.
- PARIDAD-BURN al día.

## Grafos: tamaños dinámicos, operadores del usuario y exportar a ONNX

`t_71b25600`

**Huecos:**
- **Tamaños dinámicos.** Una `Session` queda atada a las formas de `Graph::specialize`. El código de burn-onnx lee los tamaños al ejecutar.
- **Operadores del usuario.** El importador rechaza todo operador fuera de sus listas. burn-onnx permite registrar uno propio o sustituir uno de serie (`register_custom_op`, `register_op_override`). Hay que conectar `custom::register` al importador.
- **Guardar un grafo capturado.** `Graph` no se serializa y no hay escritor de ONNX. Burn tiene `GraphIr` serializable y `OnnxExporter`, con ejes dinámicos.
- **Tipos al capturar.** `Graph::capture` solo acepta entradas F32 e I32.

Lo cubren otras tarjetas, que no deben duplicarse:
- 64 bits en el importador: t_8197f778.
- Entrenar un modelo importado: t_02f7586b.
- Grafos repartidos entre dispositivos: t_f475bb9d, que está en marcha y toca `src/graph/session.rs`. Haz rebase después de que se integre.

Arreglado en la rama `backup/t_f54636f8`, **sin integrar en `main`**:
- `Attention` con `qk_matmul_output_mode` 0 y `softcap`.
- `LpPool`/`GlobalLpPool` con `p` real (opset 1).
- `Upsample` de opset 1.

**Dónde tocar.** `src/graph/` (`run.rs`, `session.rs`, `onnx.rs`, `capture.rs`) y un escritor de protobuf nuevo junto a `proto.rs`.

**Referencias.**
- `examples/onnx_ops` sobre los 2228 tests de nodos.
- Los modelos del model zoo con onnxruntime.
- Un grafo exportado por forja debe pasar `onnx.checker` y dar lo mismo en onnxruntime.

**Hecho cuando:**
- `onnx_ops` no pierde ningún test en cpu, gpu:0 ni cuda:0.
- clippy limpio.
- PARIDAD-BURN y COMPARATIVA al día.

## ONNX: entrenar un modelo importado

`t_02f7586b`

Es lo único que el código generado por `burn-onnx` aporta y el intérprete de forja no: su modelo es un módulo normal y se puede ajustar. En forja, `Session` ejecuta dentro de `no_grad` (`src/graph/run.rs`, `eval`) y los pesos son constantes.

**A decidir primero:** API. Propuesta: los pesos en coma flotante del grafo salen como `Param` con el nombre del archivo, `Session` los usa en vez de sus constantes y una ejecución con gradientes no entra en `no_grad`.

- `Graph::optimize` funde pesos (normalizaciones, convoluciones): para entrenar hay que partir del grafo sin optimizar o limitar las pasadas.
- `BatchNormalization` y `Dropout` exportados para inferencia no cambian de modo solos: documentarlo.
- Solo en CPU y GPU; los motores de grafo de las NPU quedan fuera.
- Los operadores que leen valores en el host (`NonMaxSuppression`, `Unique`, `TreeEnsemble`...) no dan gradiente: error claro, no un cero silencioso.

**Hecho cuando** los gradientes de los pesos de mnist-12 y resnet18-v1-7 coinciden con PyTorch en cpu, gpu:0, cuda:0, hip:0 y opencl:0, un ajuste de mnist-12 baja la pérdida, y la inferencia no va más lenta que antes.

## Dispositivo y medidas: capacidades, enlaces, ventana de perfilado y modos de compilar de Burn

`t_e69d7146`

**Huecos** (Device, Profile y Peaks, frente a burn-tensor, burn-backend y burn-instrument):
- **Capacidades y límites del dispositivo** (`Device::capabilities`). `DeviceInfo` solo tiene nombre, PCI, driver y arquitectura.
- **Identidad del dispositivo:** LUID, fabricante, id del registro de macOS.
- **Medidas:**
  - Enlace entre dos dispositivos y con el host (`measure_link`, `transfer_route`).
  - Picos por tamaño y por tipo de dato.
  - `memory_busy_percent`.
  - `Instrument`: calentamiento, muestras y tipo configurables. `Peaks::findings`/`trusted`.
- **Perfilado:**
  - Ventana de perfilado que se abre en un punto y se cierra en otro, incluso desde otro hilo.
  - Desglose de esperas (`total_wait`, `outside_wait`).
- **Compilar y entornos:**
  - Modo que solo compila, o compila y afina, sin ejecutar (`Device::mode`). Ya se decidió no hacerlo en t_88cfe822: o se vuelve a decidir con datos o la fila queda en «no» con motivo.
  - Entornos de caché con nombre (`ComputeEnvironment`, bundles).
- **wgpu:** opciones de wgpu (tipo de adaptador, API gráfica).
- **Memoria:** el motivo de `memory_persistent_allocations` era falso en CUDA/HIP (segmentos compartidos).
- **Varias GPU:** `ReshardingTally` pierde el reparto de origen y destino.

**Fuera de esta tarjeta:**
- Varias GPU: t_c3bc3d7f.
- Remoto: t_9de9f3c6.
- Repetir tramos: t_b9bfa84e.

**Dónde tocar.** `src/profile*`, `src/backend/{mod,gpu}.rs`, `src/backend/native/`, `src/backend/cache.rs` y `src/device*`.

**Hecho cuando:**
- Las medidas nuevas coinciden con nsys en CUDA.
- Pasa en los 7 dispositivos.
- clippy limpio.
- PARIDAD-BURN y BACKENDS al día.

## Varias GPU: tiempos por miembro, reglas de reparto que faltan y prueba con dos GPU iguales

`t_c3bc3d7f`

Lo que queda de t_bac63bb1 (colectivas, `Device::sharded`, `parallel::Pipeline`, `process::Group`; ver docs/BACKENDS.md, «Entrenar en varios dispositivos»).

1. **Perfilado (se puede hacer ya).** `profile::Profile` mira un dispositivo. Falta el tiempo de cada miembro de un `Device::sharded` y el de cada colectiva, como `CollectiveTime` y `MemberTime` de `burn-instrument` (Burn aa816f6). Hoy `Device::exchanged` solo da número de intercambios y bytes.
2. **Reglas de reparto (se puede hacer ya)** en `src/backend/shard.rs`. Reúnen los tensores antes de calcular: `convolve` (grupos, 1D y 3D), `depthwise`, `lstm`, `fold`, `reduce_groups`, `normalize_scaled` y los kernels propios. Burn deja registrar una regla para una operación propia (`CustomOpRule`). Decidir antes cuáles hacen falta: medir con `Device::exchanged` en un modelo real.
3. **Estado del optimizador repartido entre procesos (ZeRO).** Dentro de un proceso ya está (`DataParallel::spread`); entre procesos cada uno guarda el estado entero.
4. **Hardware (bloqueado):** dos GPU iguales para probar la copia por el enlace entre tarjetas, NCCL con un proceso por tarjeta, y RCCL, que no se ha ejecutado nunca. Medir entonces si el reparto acelera.

**Hecha cuando:** los tests de `tests/shard.rs` y `tests/parallel.rs` cubren lo nuevo en cpu, gpu:0, cuda:0, hip:0 y opencl:0; `scripts/burn_parity.py --card t_c3bc3d7f` queda vacío; clippy limpio; BACKENDS, COMPARATIVA y PENDIENTE al día. Sin GPU iguales, el punto 4 sigue «sin probar».

## Remoto: copia directa entre servidores, cierre ordenado y telemetría por operación

`t_9de9f3c6`

Lo que `burn-remote` (0.23.0-pre.4, commit aa816f6) tiene y `crates/forja-remote` no. Ninguna de las tres cosas hace falta para usar un dispositivo remoto.

1. **Copia directa entre dos servidores.** Hoy un tensor que va del servidor A al B pasa por el programa cliente (`Device::receive` solo evita la red entre dispositivos del MISMO servidor). En Burn los servidores se conectan entre sí. Decidir antes: cómo se autoriza a B a leer de A sin darle el token del cliente (un permiso de un solo uso por tensor, creado por A), y que un cliente no pueda usar un servidor para abrir conexiones a cualquier dirección de su red (lista de servidores permitidos en `Server`, vacía por defecto).
2. **Cierre ordenado.** `Serving::stop` corta las conexiones. Falta dejar de aceptar clientes y esperar, con un tope, a que los que hay terminen (`DrainStatus` en Burn).
3. **Telemetría por tipo de operación.** `Traffic` y `Event` dan bytes, peticiones, esperas, entradas y salidas de clientes. Falta el desglose por operación y por fase de cada copia. No debe frenar el cálculo.

Hecho cuando: copia A->B de 256 MiB sin que el tráfico del cliente pase de unos kB, con gradientes a través de la copia; un permiso usado dos veces o caducado se rechaza; un servidor sin lista no abre conexiones; el cierre ordenado termina con clientes activos y con clientes parados; y el coste de la telemetría, medido con `examples/remote_bench`, queda dentro del ruido. Pruebas en cpu, cuda:0, gpu:0, hip:0 y opencl:0; subir `VERSION` si cambia el formato; actualizar README del crate, `scripts/burn_parity.txt` (alias `@remotodos`), COMPARATIVA y PENDIENTE.
