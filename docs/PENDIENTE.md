# Pendiente

[English](en/PENDIENTE.md)

Las tareas pendientes, por tipo, están en [TAREAS.md](TAREAS.md); el tablero kanban se dejó de usar el 27-12-2026. Lo que sigue está documentado aquí y no lo hace nadie:

- probar en hardware que no tenemos (la sección siguiente);
- [funciones de otras librerías que faltan](PARIDAD-PENDIENTE.md).

## Probar en hardware que no tenemos

| Qué | Hace falta | Qué puede fallar |
|---|---|---|
| Core ML | Mac con Apple Silicon | Nunca se ha ejecutado |
| Metal | Mac | Nunca se ha ejecutado |
| QNN | Portátil Snapdragon X o móvil Snapdragon | Precisión fp16, permisos y librerías stub/skel |
| NPU Intel | Core Ultra | Precisión y tamaño mínimo rentable |
| GPU Intel | Arc o integrada | Solo se ha ejecutado en una NVIDIA |
| HIP en Windows | Tarjeta de AMD y el HIP SDK | Nunca ha compilado un kernel: el driver no trae HIPRTC |
| Google Coral | Coral USB, M.2 o PCIe, y `edgetpu_compiler` | Nunca se ha ejecutado, ni compilado un modelo: que el compilador deje operaciones en la CPU, versiones de las librerías |
| ARM64 | Cualquier placa o Mac | Solo compila |
| Microcontroladores | Placa con Cortex-M4F o M7F, 1 MB de flash y 128 KB de RAM | Solo se ha ejecutado en QEMU: tiempos, pila y memoria de verdad |

Los pasos están en [BACKENDS.md](BACKENDS.md#cómo-probar-cada-uno).

**Cuándo darlo por probado**

- **Core ML, Metal, HIP en Windows y GPU Intel:** `FORJA_TEST_DEVICES=<id> cargo test` en verde. Core ML compila para macOS e iOS, y coremltools acepta el modelo que genera.
- **Grafos enteros en QNN y en la NPU de Intel:** `cargo run --release --example onnx_model -- MODELO --device qnn` (u `openvino:NPU`) con mnist-12, squeezenet1.1, resnet18-v1 y mobilenetv2-12 da `programs()==1`, `host_nodes()==0` y la salida de la referencia dentro de `fp16`. Hoy pasan en el emulador x86 de QNN y en el plugin de CPU de OpenVINO. El emulador puede rechazar grafos que el chip acepta y al revés (`FORJA_GRAPH_LOG=1`). `MAX_FIRST` en `qnn.rs` parte las matrices de más de 4 MiB por un límite del emulador: un chip puede necesitar otro valor.
- **Google Coral, sin el chip:** exportar esos cuatro modelos con `--example onnx_model -- MODELO --tflite F` y pasarlos por `edgetpu_compiler -s F`, un programa cerrado de Google que nadie ha autorizado a ejecutar aquí. Dudas: la versión 3 de `MUL`, las constantes con difusión, `TRANSPOSE` y `PAD`.
- **Google Coral, con el chip:** `FORJA_TEST_DEVICES=coral:0 cargo test --test coral --test graph` en verde, y `--example coral` con casi el acierto de `tflite` en MNIST (98,93 %).
- **Windows x64:** los tests corren en CPU, CUDA, OpenCL, Vulkan y DX12 ([resultados](BACKENDS.md#windows)); falta HIP, y saber por qué el OpenCL de NVIDIA dice a veces que no hay memoria con la tarjeta vacía.
- **DX12, lo que falta** (los tests pasan en la Radeon 860M y en la RTX 5070 Laptop):
  - Medir su velocidad frente a Vulkan en las dos tarjetas.
  - Pasar `burn-forja` y provocar una falta de memoria real.
  - Acortar la primera ejecución: FXC tarda segundos en los kernels grandes. Con la caché vacía, un solo test de `linalg` (`small_batches_in_several_groups`) tardó 335 s en la RTX; no se ha medido qué parte es compilar.
  - Repetir los tests en el navegador (WebGPU): `0389a3c` también cambia cómo leen `F16` y `TQ1_0` los kernels WGSL de todos los `gpu:N`. Tampoco se han pasado `opencl:0` (RTX) ni HIP. El mensaje del commit dice «OpenCL (RTX)», pero lo que se pasó fue `opencl:1`, la Radeon.
  - Compilar para el navegador y para Linux: no se ha hecho desde que la feature `gpu` trae `libloading`.
  - Pasar la suite en Intel y en WARP, el dispositivo por software de Windows. Usan el `fused` por software, que solo se ha comprobado en la Radeon.
  - Saber por qué ese `fused` falla en NVIDIA unas 250 veces por millón de polinomios, si paso a paso los mismos números salen bien. Allí se usa su `mad`, así que hoy no afecta.
  - Los dispositivos de `Gpu::from_wgpu` sin `PASSTHROUGH_SHADERS` siguen con el compilador de wgpu y sus errores de NaN, -0 y orden de las sumas.
  - El seno, el coseno y la tangente por encima de 1e5 no se comprueban, como en Vulkan: en la Radeon, el seno de 1e10 daba 0.
- **macOS y Linux ARM64:** solo pasan `cargo check` desde Linux; falta ejecutar los tests en ellos, a mano o con integración continua.
- **Dos GPU iguales:** la copia entre tarjetas, NCCL con un proceso por tarjeta y RCCL ([detalle](PARIDAD-PENDIENTE.md)).
- **WebGPU en la Radeon 880M:** `python scripts/web.py test`. En la RTX pasa con Chrome 159 y Firefox 162; en la Radeon no se ha repetido desde el 23-12-2026.

Al terminar, cambiar el estado en `src/device.rs` de `Untested` a `Tested` y actualizar README, BACKENDS y COMPARATIVA.

## Por implementar

1. **Velocidad en CUDA** ([tiempos](COMPARATIVA.md#capas-en-cuda)): las capas van a la par de PyTorch en `f32`. Quedan por detrás `take_along_axis` y `scatter` (de 3 a 16 veces, medidos antes de sus últimos cambios) y, con poca diferencia, `sort` de un millón de elementos (1,2 veces) y `cummax` de 1000x1000 (1,4 veces); con 4 y 16 millones van por delante o a la par. En Vulkan, en la misma RTX, `cumsum` y `cumprod` de 16 millones tardan 1,08 y 1,07 veces lo que PyTorch en CUDA: leer un elemento cuesta 0,029 ms en Vulkan y 0,006 en CUDA, y sin esa lectura empatan.
   - **Convoluciones contra TF32:** Winograd gana en las de 3x3 menos cuando hay muchos canales y pocos píxeles (1280 canales a 16x16: 1,8 veces más lenta). La 3x3 con paso 2 (1,85 veces) y la 1x1 (1,16) también pierden contra TF32, no contra `f32` exacto; el gradiente de la 7x7 con paso 2 pierde contra los dos.
   - **Gradientes de convolución en `f32` con paso mayor que 1:** cuDNN solo es rápido con motores que no repiten los bits, y no se usan. El de la imagen se puede escribir como una convolución de paso 1 por cada fase del paso.
2. **Velocidad de las convoluciones en Vulkan y WebGPU** (`t_1629ba8f`; en `f16`, `t_d7d7940d`): las capas de 1 y 2 ejes van ya en una pasada, y las de 3x3 con paso 1 y sus gradientes por Winograd, a 0,8-1,2 veces el tiempo de PyTorch en CUDA con TF32. Quedan de 1,2 a 3,8 veces por detrás las de 1x1, con paso 2, 1-D, por grupos y dilatadas, y a 19 las de 3 ejes ([tabla](OPERACIONES.md)). El gradiente de la imagen con paso mayor que 2 y las de 3 ejes siguen copiando ventanas. En CPU softmax queda 1,3 veces por detrás de PyTorch, limitado por la memoria y no por el cálculo.
   - **Pesos cuantizados en Vulkan con 16 filas o más** (`t_c07b2c16`): la meta es igualar o superar a llama.cpp b13548 con TF32. Medido el 29-12-2026 con 22 formatos, 4096 x 4096 y 8 capas encadenadas, con la CPU ocupada ([tablas](operaciones/ggml-vulkan-tf32-5070-860m.md)). Velocidad media frente a llama.cpp; más de 1 gana forja:

     | GPU | 16 filas | 256 filas | 256 filas, con copia `f16` |
     |---|---|---|---|
     | Radeon 860M | 0,92 (gana en 10 de 22) | 1,01 (13 de 22) | 1,50 (22 de 22) |
     | RTX 5070 Laptop | 0,75 (1 de 22) | 0,58 (0 de 22) | 0,75 (1 de 22) |

     - **RTX, lo principal:** abrir los pesos dentro de la carga de matrices de `VK_NV_cooperative_matrix2`, como llama.cpp (`mul_mm_cm2.comp` y `dequant_funcs_cm2.glsl`): `coopMatLoadTensorNV` recibe una función por formato. Hace falta un shader GLSL compilado a SPIR-V, como `flexible.comp`. Empezar por `Q4K`, cuyas escalas llama.cpp lee antes y deja en memoria de grupo, y medirlo antes de escribir los demás formatos.
     - **RTX, el producto en sí:** con la copia `f16` ya no se abre nada y aun así va a 0,75. llama.cpp acumula en `f16`; forja suma en `f16` tramos de 256 productos y los tramos en `f32`. Falta saber cuánto cuesta esa diferencia y cuánta precisión se pierde sin ella. Preparar las activaciones cuesta además unos 0,028 ms por capa.
     - **RTX con 16 filas:** los kernels de `Q4K` suman 0,073 ms por capa y la medida completa da 0,133, frente a 0,105 de llama.cpp. Falta averiguar a qué se debe el resto.
     - **Radeon sin copia:** los formatos de rejilla. Con 256 filas, `IQ1_*`, `IQ2_*` e `IQ3_*` van entre 0,48 y 0,77, y `Q2K` a 0,84. Con 16 filas también pierden `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q3K` y `Q8_0`; este último ganó por poco al repetirlo tras `449edd0`.
     - **La copia `f16`** (`FORJA_VULKAN_PACKED_MIB`) está apagada por defecto porque gasta 32 MiB más por matriz de 4096 x 4096. Falta decidir si se activa sola cuando sobra memoria.
     - **Medidas y tests:** repetir la tabla con la máquina en reposo; medir la RTX después de `449edd0`, y medir la Radeon 880M y la RTX 5060 Ti. Los tests del núcleo y de `forja-train` pasan en CPU y en las dos GPU por Vulkan (830 en cada una, sobre un árbol equivalente a `6db6963`); falta CUDA, OpenCL y los demás crates.
     - **Al medir:** datos que no sean cero, capas distintas encadenadas y todos los acumuladores escritos. Sin eso, las pruebas aisladas dieron tiempos falsos ([detalle](BACKENDS.md#productos-en-vulkan-y-webgpu-con-pesos-guardados)).
   - **`max_pool2d` con NaN:** el gradiente de una ventana con un NaN se pierde; PyTorch lo da a la posición del NaN. Los valores coinciden.
3. **Tipos de datos, lo que falta:**
   - De los pesos en bloques (`BlockWeight`):
     - Cuantizar las activaciones, como hacen NVFP4 y MXFP8 en hardware reciente. Hoy se leen los pesos y se ignora `input_scale`.
     - GPTQ de 3 bits, AWQ de llm-awq y grupos que no sean múltiplos de 16 ni la fila entera: dan error.
     - Leer una capa sin pasar por la CPU y guardarla en su formato.
     - Un kernel de WebGL. Hoy abre los pesos en la CPU en cada producto.
     - Comprobar los kernels WGSL con WebGPU en un navegador.
   - **`forja::calibrate`:** la factorización de GPTQ y el redondeo columna a columna corren en la CPU; falta medir modelos de más de 1.000 millones de parámetros.
   - Avisar a llama.cpp del error de `IQ3_S` con tramos de ceros ([detalle](BACKENDS.md#formatos-de-rejilla)).
   - Repetir con la máquina en reposo y 10 hilos la [tabla contra ggml](COMPARATIVA.md#pesos-guardados-contra-ggml): se midió con 4, entre otros procesos.
   - Productos en CPU sin AVX-512, y en ARM: los kernels rápidos para pocas filas solo existen para AVX-512, y no se han comparado con ggml en un procesador que no lo tenga.
   - Productos `int8` dentro de las NPU. Hoy la de AMD recibe los pesos `bf16` tal cual; los cuantizados se pasan antes a `f32`.
   - Convolución, atención y demás operaciones con pesos cuantizados sin pasarlos a `f32`.
   - **Calcular en 64 bits en GPU.** La CPU y las NPU ya lo hacen con `F64`, `I64` y `U64` ([BACKENDS.md](BACKENDS.md#calcular-en-64-bits)). CUDA y HIP tienen `double`; OpenCL, solo con `cl_khr_fp64`; WGSL no lo tiene. También en CPU quedan en 32 bits: los pesos de `roi_align`, las ventanas (`hann_window`...), las tablas de `nn::Rope`, los coeficientes de los optimizadores y los productos de matrices de enteros. Los 6 `LogSoftmax` expandidos en `float64` de ONNX no tienen arreglo: escriben `log(1 + 8,5e-18)`, que también en `f64` es 0. `Tensor::log_softmax` sí da el valor correcto.
   - **El importador de ONNX en 64 bits.** `forja::graph` pasa `double`, `int64` y `uint64` a `f32` e `i32` en todos los dispositivos, aunque la CPU ya calcule en 64. De los tests de ONNX lo necesitan 6 ([lista](COMPARATIVA.md#operadores-de-onnx)).
   - Productos con pesos `float8`/`float4` sin ensancharlos (hoy `matmul_t` los pasa a `f32`), y el tipo `float8e8m0` (4 pruebas de `Cast`).
   - **Filas de media precisión y TF32 por detrás de PyTorch** (`t_e078508a`; medidas del 27-12 en `docs/operaciones`). Veces más lento que el modo más rápido de PyTorch: en CUDA, ninguna fila pasa de 1,05; en HIP con `set_tf32`, la dilatada y la conv `bf16` (1,11) y dos 3x3 (1,06-1,07); en OpenCL, las 3x3 `f16` y `bf16` de paso 1 (1,38-1,40 con 2x320 y 1,13 con 1x512), la 3x3 con paso 2 (1,12, y 1,10 en `f16`) y varios productos (hasta 1,15); en Vulkan sobre la Radeon, nueve, de 1,16 a 1,92 (`bf16` y las 3x3 `f16`, donde PyTorch usa el Winograd `f16` de MIOpen, menos preciso); en Vulkan sobre la RTX, de 1,05 a 2,14, y las que duran menos de 0,3 ms pagan unos 0,02-0,03 ms de envío; en la CPU, la conv `bf16` (1,15 contra la tabla; por turnos, 0,85) y `f16 sum last axis` (1,11).
   - **Calcular en `f16` fuera de CUDA.** Ya van los productos y las convoluciones sin grupos en HIP (rocBLAS o kernels propios en RDNA 3), en Vulkan (matrices cooperativas) y en OpenCL sobre NVIDIA (kernels propios). Falta adaptar WMMA a RDNA 4 y reducir el coste de copiar ventanas en la Radeon 880M. En la RTX, `f16` de 1024 a 2048 sigue entre 1,3 y 2,3 veces por detrás de PyTorch con CUDA en OpenCL y Vulkan. Faltan fuera de CUDA los gradientes de las convoluciones y las que tienen grupos; la CPU tiene AVX512-BF16.
   - **Productos sin `io::Weights` ni `Setup`:** speak-rs, view-rs, translate-rs, upscale-rs y transcribe-rs.
   - **`io::Weights`:** cuantiza con la CPU. Guarda los tensores de uno en uno, salvo los de las capas de bloques y los que cambia un `Remap`, que están todos en memoria.
4. **Grafos enteros, lo que falta** (ver [BACKENDS.md](BACKENDS.md#modelos-enteros-en-la-npu)):
   - **NPU de AMD:** sigue haciendo solo productos. Un grafo entero necesita programas del AI Engine (mlir-aie) para convolución, activaciones y pooling, y encadenarlos sin pasar por la memoria del host.
   - **Core ML:** no recibe grafos; habría que generar un `mlprogram` entero en lugar de un producto suelto.
   - **QNN y OpenVINO en hardware real:** solo se han ejecutado en el emulador x86 de QNN y en el plugin de CPU de OpenVINO. En el chip de Qualcomm el grafo calcula en `fp16`.
   - **Modelos de lenguaje:** `Gather` de embeddings, `Where`, máscaras y la caché KV se quedan en la CPU; un transformer entero aún no va de una pieza a la NPU.
   - **Captura de modelos escritos en forja-rs** (`Graph::capture`): sin gradientes ni lecturas de valores a mitad de camino, y sin probar en una NPU real.
   - **Formas variables:** cada forma de entrada es otro grafo especializado y otra compilación.
   - **Velocidad en CPU:** las redes de convoluciones ya igualan a onnxruntime ([COMPARATIVA.md](COMPARATIVA.md#modelos-onnx-enteros-contra-onnxruntime)) con AVX-512 y con AVX2 (squeezenet con un hilo, 1,06 veces). Los mismos núcleos para ARM (NEON) solo se han probado en un emulador: falta medirlos y ajustarlos en un chip. Los grupos de 16 canales (RegNet) quedan a 1,08 veces. Los transformers y los detectores siguen nodo a nodo, de 1,3 a 3 veces por detrás en la última medida.
   - **Modelos en 8 bits:** en CPU ya se calculan en enteros, de 1,8 a 2,8 veces por detrás de onnxruntime ([tiempos](COMPARATIVA.md#modelos-en-8-bits), tarjeta `t_b8994898`). Falta un núcleo para ARM (`sdot`), otro para GPU, y guardar en archivo los códigos de un `QuantScheme`. `QLinearAveragePool`, `QLinearSoftmax` y los demás operadores de `com.microsoft` que no están en [la lista](BACKENDS.md#cuantizar-pesos-y-activaciones) no se importan.
   - **Entrenar un modelo importado:** `TrainingSession` admite 131 operadores de ONNX, con las redes recurrentes, `Resize`, `TopK`, los `Scatter` y `Attention`, comparados con PyTorch uno a uno y en modelos completos, solo en la CPU; `Session` sigue ejecutando sin gradientes. Faltan los subgrafos (`If`, `Loop`, `Scan`), los cuantizados y las variantes de atención de vista previa, que dan un error.
   - **Subgrafos en las NPU:** `If`, `Loop` y `Scan` se ejecutan nodo a nodo; solo se compila lo que queda fuera de ellos y tiene forma conocida.
   - **Fusión automática, lo que falta** ([cómo funciona](BACKENDS.md#fusión-automática)): solo existe en CUDA, HIP, OpenCL y wgpu, no en CPU ni en WebGL. Un producto o una convolución no absorben la activación que los sigue, y los tipos de 8, 16 y 64 bits cortan la cadena. Lanzar de una vez un tramo repetido es la tarjeta `t_b9bfa84e`.
5. **Integración continua** en Windows, macOS y Linux ARM64.
   - **Sin `std`, lo que falta** ([EMBEBIDOS.md](EMBEBIDOS.md)):
     - Cortex-M0 y M0+, que no tienen las operaciones atómicas de `Arc`. Burn usa `portable-atomic`.
     - Ocupar menos flash: con un `dyn Backend` se enlazan todas las operaciones, unos 660 KB.
     - Leer los pesos desde la flash sin copiarlos a la RAM.
     - GGUF y grafos ONNX.
     - Núcleos con las instrucciones DSP de Arm para pesos de 8 bits.
6. **Capas que faltan:** ver [COMPARATIVA.md](COMPARATIVA.md). La fase 2 está completa; de ONNX faltan las cadenas de texto, `ImageDecoder` y lo que exige 64 bits.
   - De `nn`, lo que queda sin camino rápido: la atención con máscara (relleno, ventana, `softcap`) siempre se compone, y `MultiHeadAttention` usa tres proyecciones separadas. Las capas recurrentes con otras activaciones o recorte no usan `lstm_cell`. No se ha medido la velocidad de las capas nuevas.
   - `nn::LatentAttention`, `nn::Mamba2` y `Tensor::wkv7` no tienen kernel propio ni se han medido, y solo se han probado en CPU y en Vulkan por software. `wkv7` va posición a posición: una secuencia larga son muchos lanzamientos en una GPU. Ninguna toma máscara de relleno.
   - `SyncBatchNorm` sincroniza estadísticas y gradientes entre procesos y se ha contrastado en CPU, incluso con lotes desiguales y reanudación; faltan las pruebas en GPU y las segundas derivadas. Todos los procesos deben ejecutar forward y backward en el mismo orden. Para lotes desiguales hay que escalar la pérdida antes de backward; el reparto por tamaño de lote de `Group::reduce` después de backward no basta.
7. **Velocidad de las operaciones de la fase 2** ([tiempos](COMPARATIVA.md#operaciones-de-la-fase-2-en-modelos-de-voz)). En CUDA van a la par de PyTorch. Queda, en CPU, GroupNorm (6 a 9 veces). De las FFT, las recurrentes, la atención y las pérdidas, frente al modo más rápido de PyTorch (medidas orientativas del 25-12-2026):
   - **Vulkan, filas cortas** (27-12-2026): una operación mínima con su lectura tarda 0,024 ms por wgpu en la RTX y 0,008 por CUDA; en la Radeon 880M, 0,041 y 0,008 por HIP. Con esos 16 y 33 µs de más, el tiempo de PyTorch no se alcanza en las filas que siguen aunque los kernels tarden lo mismo. En µs, forja / PyTorch / PyTorch más esa diferencia:
     - RTX: `nll` 31 / 15 / 31; FFT prima 29 / 15 / 31; FFT de 1024x1000 41 / 23 / 39; `cross_entropy` 52 / 39 / 55; FFT de 1 M 63 / 51 / 67; FFT de 4096x1024 198 / 180 / 196. Dos tienen además un kernel más lento: FFT real, 62 / 36 / 52, y `multi_margin`, 48 / 27 / 43. En la FFT no cambió nada: permutar la memoria de grupo como en CUDA (37 µs de kernel en los dos casos), escribir uno a uno los pasos de carga y descarga (37) ni leer y escribir los puntos de dos en dos (39). Grabar las órdenes por debajo de wgpu ahorraría unos 9 µs por envío, y aun así no llegarían `nll`, `multi_margin`, `cross_entropy`, la FFT real, la prima ni la de 1024x1000.
     - Radeon: `nll` 54 / 28 / 61; FFT prima 76 / 64 / 97; `margin_ranking` 46 / 40 / 73; gradiente de `nll` 320 / 293 / 326.
   - **FFT de 1 M de puntos en la RTX:** a la par, pero la fila engaña. Los tiempos van a saltos, unos 43 µs o unos 48 a 52, en forja y en PyTorch. La mediana de 100 a 300 pasadas es 48 µs en CUDA, 50 en OpenCL y 51 en PyTorch, y el mínimo, de 42 a 47 en los tres. La tabla toma la mejor de 15, y ahí PyTorch cae más a menudo en el tiempo corto: 1,06 en CUDA y de 1,05 a 1,12 en OpenCL. Leer el resultado con `cuMemcpyDtoHAsync` detrás del último kernel, como hace PyTorch, no cambió ni la fila ni la mediana.
   - **Gradiente de la GRU de 128 unidades en Vulkan:** 0,236 ms contra 0,210 de PyTorch, 1,12 veces (antes, 1,46). Los kernels suman 0,20 ms: secuencia 57 µs, su gradiente 51, los cuatro productos 72 y el resto 22. Lo demás es wgpu: una operación mínima con su lectura tarda 28 µs, contra 8 en CUDA y 11 en OpenCL, y cada lanzamiento más, de 3,5 a 4 µs contra 1,7 y 2,5. Con el envío de CUDA la fila bajaría de 0,21. El LSTM en Vulkan (0,297 contra 0,316) y la GRU en OpenCL (0,214 contra 0,210) ya cumplen.
   - **LSTM de 128 en la CPU:** el gradiente, 1,03 veces con 1 hilo y 0,92 con 10. Con 4 hilos depende de en qué núcleos los ponga el sistema: tanto forja como PyTorch tardan unos 1,95 ms o unos 3,0. forja cae en el tiempo corto en la mitad de las pasadas (antes, en ninguna) y PyTorch en un 60 %, así que las medianas van de 0,97 a 1,42 según la tanda; en los mismos cuatro núcleos, 0,89. Una sola secuencia: 0,65 con 4 hilos y 1,04 con 1 en la mejor de 15 pasadas. En un bucle de 1,5 s, 0,87 y 1,10, esta última medida antes de colocar los pesos por bloques.
   - **HIP en la Radeon 880M, CUDA y OpenCL en la RTX:** todas las filas medidas cumplen.
   - **Radeon 880M, el resto de la tabla:** se midió sin dar a los dos programas el mismo reposo ([por qué importa](operaciones/LEEME.md#medir)). Hay que repetir con `--rest=10` las filas de HIP y Vulkan que salen por detrás antes de tocar sus kernels: en la 5x5 el calor solo cambiaba el tiempo de 5,3 a 6,9 ms.
   - **CPU** (27-12-2026): todas las filas cumplen. La FFT de 1024x1000 varía mucho entre rondas: de 0,21 a 0,35 ms, y PyTorch de 0,24 a 0,30. En dos tandas de cinco rondas alternas, 0,79 y 1,03 por la mejor de cada una y 1,11 por la mediana.
8. **Entrenar a escala, lo que falta** (la fase 7 está hecha):
   - **Varias GPU, lo que falta** ([cómo funciona](BACKENDS.md#entrenar-en-varios-dispositivos), [detalle](PARIDAD-PENDIENTE.md)):
     - **Probarlo con dos GPU iguales.** La copia de tarjeta a tarjeta y NCCL solo se han ejecutado con una RTX abierta varias veces, y RCCL nunca. No hay ninguna medida de cuánto acelera el reparto.
     - Enviar los gradientes durante la pasada hacia atrás (`Group::backward`) está hecho y probado en la CPU: falta probarlo y medirlo en GPU. No lo usan `ShardedOptimizer::step`, la acumulación de lotes ni los procesos con varias copias.
     - Tensores repartidos: las convoluciones con grupos, de una o tres dimensiones, las capas recurrentes y los kernels propios reúnen los tensores antes de calcular.
     - `process::ShardedOptimizer` reparte el estado entre procesos por parámetros completos (ZeRO-1), probado en CPU. El modelo y los gradientes siguen replicados; `Learner::shard_optimizer` lo hace en `forja-train`, con un solo checkpoint, probado en CPU y con tres procesos en una misma tarjeta con CUDA, OpenCL y `gpu:0`; falta HIP (sin HIPRTC en esta máquina) y una tarjeta por proceso. Un parámetro grande no se divide, no admite `Groups`, y en un bucle propio el checkpoint necesita una partición por proceso.
     - `auto` elige por el tiempo de la pasada hacia delante, también para entrenar.
   - **Repartir en inferencia, lo que queda.** Las copias entre GPU pasan por la CPU. De los modelos ONNX repartidos (`Session::split`) falta partir un nodo que no cabe solo, ajustar la memoria de los que tienen valores de tamaño desconocido (hoy se suma 1 GiB fijo) y que `auto` pruebe las NPU. `auto` mide un token por bloque, así que no optimiza la lectura de prompts, y para una red entera (`Setup::whole`) elige por la velocidad de los productos, sin mirar si cabe. Tarjeta: `t_993601e6` (prompts largos de las capas de la CPU, en la GPU).
   - **Precisión mixta, lo que queda.** Hay copia maestra en `f32` (`master_weights()`), estado en `bf16`/`f16` (`state_dtype()`) y escalado de la pérdida (`LossScaler`). `autocast` cubre productos y convoluciones, con sus gradientes en CUDA; faltan los gradientes de las convoluciones en los demás dispositivos. `Adam8` guarda su estado en 8 bits por bloques; los demás optimizadores, no.
   - **Optimizadores:** de PyTorch falta SparseAdam, que espera a los tensores dispersos. Los ocho últimos (`RAdam` a `Adam8`) solo se han probado en la CPU.
   - **Entrenar un modelo ONNX importado:** los gradientes de mnist-12, de una ResNet-18 estrecha y de un modelo pequeño de texto coinciden con los de PyTorch en la CPU. Falta probarlo en los demás dispositivos y con el archivo `resnet18-v1-7`. `BatchNormalization` se entrena con las estadísticas del archivo.
   - **LoRA** en las GPU: los adaptadores de las capas recurrentes, que PEFT no tiene, y `lora_dropout` solo se han probado en la CPU. En las recurrentes no hay dropout, y `io::save_lora` no puede guardarlas en el formato de PEFT: para ellas, `io::save_params(lora_params(...))`. Los factores siempre son `f32`.
   - **CTC y RNN-T en la GPU** (tarjeta `t_0408a9ab`). La recurrencia se hace en la CPU: con un modelo en CUDA, CTC cuesta de 5 a 13 ms por paso y en PyTorch de 0,65 a 2,7 ([tiempos](COMPARATIVA.md#ctc-y-rnn-t)).
   - **Pérdidas nuevas:** `multilabel_margin`, `multilabel_soft_margin`, `triplet_margin_with_distance` y `AdaptiveLogSoftmaxWithLoss` se han comprobado en CPU; falta repetirlos en los demás dispositivos. `multilabel_margin` y la softmax adaptativa leen los destinos en la CPU; la distancia personalizada exige entradas de igual forma. La softmax adaptativa exige proyecciones de ancho no nulo y `predict` evalúa todos los grupos.
9. **Aceleradores externos, lo que falta** (Google Coral está implementado sin probar: [BACKENDS.md](BACKENDS.md#google-coral-edge-tpu)):
   - Pasar un modelo por `edgetpu_compiler` y ver qué operaciones deja en la CPU. No necesita el chip.
   - Pasar a Coral modelos ONNX ya cuantizados con sus propias escalas: hoy forja-rs los ejecuta, pero para TensorFlow Lite cuantiza a partir del modelo en `f32`.
   - Calibrar descartando valores extremos: ahora usa el mínimo y el máximo vistos.
   - Hailo: solo se detecta. Su compilador es cerrado y pide registro.
10. **Navegador, lo que falta:**
   - **Firefox con WebGPU** falla a ratos en `scripts/web.py` («GPU readback failed»), en una prueba distinta cada vez, también con versiones anteriores. Causa sin conocer (`t_4dcf42fd`).
   - WebGL 2 solo se ha probado en Linux: faltan Android, Safari y Windows, y Firefox con una GPU real.
   - La división en WebGL 2 no redondea como la de la CPU (`tests/behavior.rs` falla en la Radeon): mueve empates al cuantizar (tarjeta t_fe4b76a9).
   - La división en Vulkan da 0 con divisores mayores de 8,5e37, porque el hardware calcula `1 / y` y ese inverso es subnormal. Tampoco conserva los subnormales.
   - `optim::Lbfgs`, `optim::LossScaler` y `Tensor::categorical` leen valores y no tienen versión `_async`: en WebGPU hacen `panic!`. Los dos primeros deciden el paso siguiente con lo que leen.
   - Ordenar `F64`, `I64` y `U64` en la GPU: hoy pasan por la CPU, y en WebGPU hacen `panic!`. Harían falta dos pasadas de `argsort`, una por palabra.
   - WebGL sigue ordenando y agrupando en la CPU. Ordenar por mezclas solo lee, así que cabría en un fragment shader; escribir en posiciones arbitrarias, no.
   - Hilos en la CPU: hacen falta `SharedArrayBuffer`, las cabeceras COOP y COEP y compilar la biblioteca estándar con atómicos. La opción de wgpu que usamos no vale con atómicos.
   - Probar Safari, Windows, macOS y Android.
11. **Modelos de lenguaje, lo que falta de velocidad (fase 3b hecha).** Con Qwen3-0.6B `Q8_0` inferllm-rs genera a unas 0,8-0,9 veces la velocidad de llama.cpp en CPU y a 1,08 en CUDA ([resultados](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#velocidad-y-memoria)). La caché se escribe en su sitio, y la atención, RMSNorm, SwiGLU y RoPE van en una pasada ([lista de núcleos fusionados](BACKENDS.md#operaciones-en-una-pasada)). Queda:
   - **Leer el prompt en CUDA:** con 512 tokens, a 0,95 de llama.cpp en el modelo de 0,6B, 0,66 en el de 4B y 0,65 en el de 8B. Con el resto del prompt como está, el techo siendo exactos es 1,13, 0,79 y 0,76.
     - **Techo con tres bytes por activación:** una prueba mínima (tres productos, sumas y conversión, leyendo de la memoria del grupo) da 14,5 ciclos por tesela de 16x8x32. En productos grandes, `Q8_0` va a 18-18,5. `Q4_K` va a 19,5 con un techo de 15-16, y `Q6_K` a 31-33 con un techo de 27: tiene dos escalas por cada 32 pesos y necesita el doble de productos. **`Q8_0` sigue a un 25 % de su techo, sin prueba de que no se pueda bajar.**
     - **Límite con precisión exacta** ([TECHO-PROMPTS-CUDA.md](TECHO-PROMPTS-CUDA.md), `scripts/mma_s8_ceiling.py`): tres bytes necesitan 3 mma por tesela, 12 ciclos como mínimo. Por eso 1,0 no se alcanza en 4B ni en 8B: el techo realista es 0,75-0,87, y 0,97-1,01 solo si la conversión fuera gratis. En 0.6B el techo es 1,14. Dos bytes dan un techo de 1,02-1,24 y uno, 1,4-2,0.
     - **El reloj:** con estos productos la RTX 5060 Ti va a unos 2,6 GHz y no a 2,73, así que en TMAC/s el techo es menor que los 26,8 calculados antes.
     - **Dónde se va el tiempo:** repartir los datos dentro del grupo cuesta entre 3 y 4 ciclos por tesela. Quitar las esperas entre warps no ahorra nada, y leer de L1 en vez de L2, menos de uno.
     - **Qué frena los productos:** sin leer los datos de la memoria de la GPU, `Q8_0` baja 1,8 ciclos y `Q4_K` 3,3 (medida orientativa, un kernel recortado con resultados falsos). El kernel ya usa los 128 registros por hilo que hay: guardar la cabecera de un bloque para leer menos lo hizo entre un 3 y un 7 % más lento.
     - **Fuera de los productos queda poco:** la GPU está parada 0,2-0,3 ms por prompt en el 0,6B y el 4B. En el 8B es 1 ms de 191: 0,8 son subir los embeddings, cuya tabla está en la RAM.
     - **Lo probado sin ganar nada:** otras teselas (las de menos registros tardan entre un 23 y un 65 % más), otros momentos para leer y guardar, otro orden de las cargas, un kernel sin el reparto de las teselas que sobran, y leer las activaciones de la caché L1 sin pasar por la memoria del grupo (un 40-55 % más lento).
     - **Con dos bytes, a petición:** `Device::set_tf32` (`--dtype tf32`). Con Dory 2.0 4B en una RTX 5070 Laptop, de 0,93 a 1,17 de llama.cpp. Los tres modelos de arriba no se han vuelto a medir.
     - **Con menos bytes, en un prototipo:** 0,98, 0,70 y 0,70 con dos, y 1,04, 0,81 y 0,74 con uno ([medidas y pérdida](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#menos-bits-por-activación)).
   - **Generar en CUDA:** va entre 1,00 y 1,34 veces la velocidad de llama.cpp, de 0,5B a 8B y con 1, 4 o 16 textos a la vez ([tabla](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#sin-servidor)). Falta medir modelos enteros en otros formatos además de `Q8_0` y `Q4_K_M`.
   - **Desde cuántas filas se abren los pesos:** un solo límite por API para todos los formatos y tamaños. Las NVIDIA con tensor cores ya no los abren en matrices grandes. En OpenCL solo se ha medido en la RTX.
   - **Varias secuencias a la vez (`nn::KvPool`, hecho):** el tope de puntuaciones (Gemma 2) se compone secuencia a secuencia. Los tramos de la caché no se encogen hasta que se vacía entera o hace falta sitio.
   - **Caché en `Q8_0`:** falta probarla y medirla en una GPU real. No tiene los kernels que juntan un paso entero en un lanzamiento (`attend_step`) ni los de prompts con tensor cores: con ella, cada capa son más lanzamientos.
   - **WebGL:** no tiene ninguno de los núcleos nuevos, y la caché se copia entera en cada token.
   - **Ventana deslizante y tope de puntuaciones (Gemma 2 y 3):** `KvCache::attention_with` usa la composición de operaciones, no la atención en una pasada, cuando la ventana recorta o hay tope. La caché guarda todas las posiciones, también las que la ventana ya no alcanza.
   - **Sumideros de atención (gpt-oss):** `nn::attention_with_sinks`, también en `KvCache` y `KvPool`, es siempre la composición de operaciones y copia la caché en cada paso. No hay un kernel que los tenga.
12. **Paridad con Burn.** [PARIDAD-BURN.md](PARIDAD-BURN.md) lista cada función de Burn y su estado en forja-rs. Lo que falta, por grupos, en [PARIDAD-PENDIENTE.md](PARIDAD-PENDIENTE.md). Los huecos de una tarjeta: `python scripts/burn_parity.py --card ID`. Salieron del inventario y no estaban apuntados:
   - **`burn-forja`, el backend para programas de Burn** ([guía](MIGRAR-DE-BURN.md)):
     - Pasar a Burn 0.23 estable cuando salga. Hoy pide exactamente la 0.23.0-pre.4: la 0.22.1 no admite backends de fuera.
     - Normalización por lotes al entrenar: Burn la compone él mismo (`batch_norm_train`) sin preguntarle al backend. En CUDA, su ejemplo `mnist` va hasta 1,8 veces más lento que con el backend de Burn.
     - Vulkan: `mnist` va de 2 a 3 veces más despacio que con el backend Vulkan de Burn. Puede influir la reserva de buffers, que se vacía entera al pasarse del tope: sin confirmar (tarjeta `t_fff5980f`).
     - Los tensores cuantizados viven en la CPU con los formatos de Burn y se abren en `f32` en el dispositivo.
     - En las NPU no se han ejecutado los tests de Burn, solo el entrenamiento de una red pequeña en la de esta máquina.
13. **Medir y controlar el dispositivo** ([cómo se usa](BACKENDS.md#medir-errores-y-memoria)). Lo que falta:
   - **Trabajo en la CPU por cuenta de una GPU** (SVD, CTC, lectura de índices): sale como tiempo sin kernels, sin decir de qué capa.
   - **Varias GPU:** `Profile` mira un dispositivo y un hilo; `DataParallel` hay que perfilarlo réplica a réplica, y de un `Device::sharded` solo se sabe cuánto intercambia (`Device::exchanged`), no cuánto tarda ([detalle](PARIDAD-PENDIENTE.md)).
   - **Vulkan se vuelve hasta 3 veces más lento** mientras se perfila, porque cada kernel va en su propio pase.
   - **Telemetría** de Intel, y de AMD en Windows.
   - **Sin ejecutar:** `apple-amx`, y los errores de memoria en Metal, DX12 y navegadores.
14. **Donde otra librería va más rápida** ([tabla](OPERACIONES-LIBRERIAS.md), 25-12-2026; la meta se cuenta contra PyTorch):
   - **Productos con pesos guardados contra ggml (3a0c1aa, 26-12):** detrás en casi todos en las GPU: 1,77 veces de media en CUDA, 1,72 en Vulkan sobre la RTX y 1,88 sobre la Radeon 880M; en la CPU, por delante (0,64). El 25-12 CUDA estaba en 2,70. Con 256 filas en CUDA, `Q8_0` tarda 1,7 veces más, y `f16` y `Q2K` 4,9 (`t_3f53b140`); en Vulkan sobre la RTX, `f16` 10,6 y `bf16` 7,1.
   - **JAX en CUDA:** gradientes que XLA junta en una pasada (`layer_norm`, `softmax`), GRU de 1024 y `svd` de 2048 y 4096.
   - **JAX en la CPU:** Adan y Lion (de 4,6 a 7 veces), `svd` de muchas matrices pequeñas (unas 3) y transponer `f16` y `bf16` (2,5).
   - **CuPy:** ordenar 4 millones (2,5 veces) y `solve`, `det` e `inverse` de 512 a 4096 (de 1,2 a 1,7).
   - **Vulkan sobre la Radeon 880M (26-12):** detrás de ggml en 67 de 75 productos, antes de los kernels del 29-12 (`t_c07b2c16`). Con 256 filas, `Q3K` tarda 8,02 ms frente a 1,772 y `MXFP4` 6,765 frente a 1,509.
   - **Burn en Vulkan sobre la Radeon 880M (26-12):** más rápido que forja en transponer y unir `f16` y `bf16` (de 4,6 a 9,5 veces), transponer `f32` (3,7), convolución por canales 7x7 en `f16` (4,5), convolución traspuesta 4x4 (4,3), atención (de 1,8 a 2,7) y `make zeros` y `full` (2,9). Los tiempos de forja son del 25-12 (6530ca4).

## Segundas derivadas: lo que falta

- **CTC y RNN-T** dan error. PyTorch tampoco deriva dos veces su CTC.
- **`det` de una matriz singular** de más de 64 filas da error.
- **Orden 3:** comprobado en la CPU contra diferencias, en las operaciones de `tests/second.rs`. Falta en GPU, y no se ha probado ninguno mayor.
- **Memoria y tiempo de `backward_graph`:** medidos solo en la CPU (30-12-2026, 4 hilos, 4 capas de 1024 con lotes de 512): 1,2 veces el tiempo de `backward` y 1,4 veces la memoria máxima del proceso; derivar otra vez lo lleva a 2,8 y 1,9.

## Álgebra lineal, señal y visión: lo que falta

Tiempos en [COMPARATIVA.md](COMPARATIVA.md#transformadas-de-fourier).

- **Una matriz grande en la RTX por Vulkan u OpenCL:** `qr` de 4096 va 1,4 veces por detrás de PyTorch con CUDA en Vulkan, y `solve` y `det` de 4096 entre 1,2 y 1,5 en los dos (con la máquina cargada). `svd` y `qr` de matrices rectangulares se calculan en la CPU.
- **Factorizar en la GPU** (`src/backend/factor.rs`): solo probado en una NVIDIA, y solo ahí se usa. Faltan otras GPU dedicadas, y elegir en silencio el orden mínimo (`LEAST` en `src/tensor/blocked.rs`).
- **Lotes de 32x32 en Vulkan sobre la RTX:** `cholesky`, `solve` y `det` van entre 1,4 y 1,9 veces por detrás de PyTorch con CUDA. Los kernels tardan de 20 a 40 µs; el resto es esperar a la GPU, unos 45 µs por lectura, y hacen falta dos.
- **Autovalores de matrices no simétricas** (`eig`): no están; necesitan números complejos.
- **`eigh`, `solve_triangular`, `slogdet` y, en `F64`, las funciones especiales** se calculan en la CPU. Contra PyTorch 2.14 con 4 hilos (30-12-2026): `eigh` de 512, 46 ms y 9,5; `slogdet` de 512, 2,5 y 0,7; `solve_triangular` de 512, 0,9 y 0,5; `erfinv` de un millón en `F64`, 35 y 0,9; `lgamma` y `digamma`, entre 1,5 y 2,3 veces por detrás.
- **`zeta`** no tiene el gradiente de su primer argumento, y pedirlo es un error. Da NaN de -16 hacia abajo.
- **El gradiente del primer argumento de `igamma`**, y con él el de las muestras de `Gamma`, `Beta` y `Dirichlet`, se calcula en la CPU y no se puede volver a derivar.
- **FFT en WebGL:** no tiene kernels; es un producto con matrices hasta 1024 y se hace en la CPU desde ahí.
- **`grid_sample`**, y con él `Affine::warp`: en CPU va 5 veces por detrás de OpenCV con 1 y con 4 hilos, y 3,5 por detrás de PyTorch con uno (30-12-2026, 3x720x1280; antes de tener kernel propio eran 16).
- **`median_blur` en GPU:** guarda `size²` copias de la imagen.

## Adaptadores, multimodal y MoE: lo que falta para `inferllm-rs`

Los adaptadores LoRA (`io::Adapter`, `Weights::lora` y `Weights::lora_apart`) y `forja_vision::resize_bytes` ya están, probados solo en la CPU. En un Qwen2 pequeño, los logits con el adaptador, fundido o aparte, se separan menos de 3e-5 de los de PEFT y de los de llama.cpp (con su caché en `f32`), con un máximo de 9,9. `inferllm-rs` los abre con `--lora`. Falta, por orden:

- **LoRA en las GPU:** `tests/lora_files.rs` en CUDA, HIP, OpenCL y `gpu:0`.
- **`forja-audio` en las GPU**, y usarlo en transcribe-rs en vez de su `fbank.rs`. Su fbank de Kaldi hace los triángulos rectos en Hz y Kaldi los hace rectos en mels: con ruido blanco, las características se separan hasta 0,013.
- **Repartir los tokens entre expertos sin leer los índices, en GPU:** falta medir si compensa un kernel, con `cargo run --release --example moe_dispatch -- cuda:0`: es la diferencia entre las columnas `moe` y `known`. En la CPU no compensa. Allí lo caro era sumar la salida de cada experto por separado, y ya se juntan todas de una vez: con 128 expertos en `Q8_0` del tamaño de los de Qwen3-30B-A3B y 512 tokens, una capa pasa de 245 a 149 ms (4 hilos de un Xeon a 2,1 GHz; los productos solos son 124).
- **Lo que `io::Adapter` rechaza con un error:** DoRA, aLoRA, LoRA con sesgo, tokens entrenados, capas repetidas, los inicios que cambian el modelo de partida (PiSSA, OLoRA, CorDA, LoftQ...) y, en GGUF, las normalizaciones entrenadas, que llama.cpp ignora.

## Datos: lo que falta en `forja-data`

Detalle en su [README](../crates/forja-data/README.es.md#límites).

- Parquet con `zstd`: su crate compila C.
- El listado del Hub en páginas se ha probado con respuestas simuladas, no con un conjunto real de más de 1000 ficheros.
- `SqliteDataset` y las descargas solo se han ejecutado en Linux.
- El navegador no tiene ni hilos ni `curl`.

## Bucle de entrenamiento: lo que falta en `forja-train`

Detalle en su [README](../crates/forja-train/README.es.md#límites).

- **Métricas en el navegador:** las de `forja-metrics` leen tensores al acumular y no tienen versión
  `_async`, así que no funcionan en WebGPU. BLEU y ROUGE no tokenizan: separan por espacios.
- **Pesos de A-FINE:** son CC BY-NC-SA 4.0; no hay otros de uso comercial.
- Probarlo en macOS. En Windows pasan sus tests en CPU; las señales y el panel solo se han usado en Linux.

## Refuerzo: lo que falta en `forja-rl`

Detalle en su [README](../crates/forja-rl/README.es.md#límites).

- Probar PPO, A2C y SAC en GPU: solo se han ejecutado en la CPU.
- Los checkpoints no guardan el estado de los entornos: reanudar no repite bit a bit, aunque lleven la memoria (`save_memory`).
- **Operaciones sencillas de tamaño medio en CPU** (es del núcleo): `a * b + a` con 100 000 valores tarda 0,030 ms en los hilos de Rayon y 0,010 en el grupo de hilos propio (`threads::run`), que no duerme entre un bucle y el siguiente; con funciones caras (`tanh` de un millón de valores) ese grupo pierde, porque usa un hilo por núcleo y no dos.

## Dispositivos remotos: lo que falta en `forja-remote`

Detalle en su [README](../crates/forja-remote/README.es.md#lo-que-falta).

- **Copia directa entre servidores** (`Server::peer`): hecha y probada en la CPU, entre procesos de una máquina. Falta en GPU y con una red.
- **Sin probar:** dos máquinas con una red de verdad, un servidor en Windows o macOS, y las NPU.
- **Cifrado:** no lo hay; hace falta un túnel SSH, una VPN o un proxy con TLS.
- **Medir en reposo**, y contra `burn-remote`.
- **`Cluster`, `discover` y `group`:** probados en una máquina. Falta una red de verdad. `Flow::measure` no ve una transposición que la CPU de otra máquina deja para después. Un reparto entre procesos de un `Group` no sale de `Flow::best`, que reparte entre dispositivos de un programa.

## Carga de pesos: lo que no se lee

- Mapeo en memoria: los tensores de `Bool`, los no alineados a 4 bytes o cuya longitud en bytes no sea múltiplo de 4, los `.pt` no contiguos y los sistemas de 32 bits se copian en memoria privada.
- `.pt`: archivos big-endian, pickles sueltos sin tensores, tensores dispersos, cuantizados o complejos, módulos enteros (`torch.save(model)`) y TorchScript. Se rechazan con un error.
- `.pt`: un global que no sea de tensores, salvo `argparse.Namespace`, que se lee como un diccionario, hace fallar el archivo entero, como con `weights_only=True`.
- `.bpk`: los tipos cuantizados de Burn. Al escribir, los tipos que Burn no tiene (8 bits en coma flotante, 4 y 2 bits, GGUF) son un error.
- `.pt`: forja-rs no escribe el formato de PyTorch.

## Sin explicar

- **XDNA:** qué ensucia la primera línea de caché de los resultados. El fallo está corregido, la causa no se conoce.
- **XDNA al reanudar:** falta aislar cuándo el firmware rechaza el mapeo del contexto (`0x106`, estado `0x4000003`; [diagnóstico](BACKENDS.md#amd-xdna-2)).
