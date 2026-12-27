# Tiempos de cada operación

Un fichero por programa y dispositivo, `nombre<TAB>milisegundos`. `scripts/ops_table.py` los junta en
[OPERACIONES.md](../OPERACIONES.md) (contra PyTorch) y en [OPERACIONES-LIBRERIAS.md](../OPERACIONES-LIBRERIAS.md) (contra todas).

| Fichero | Qué es |
|---|---|
| `forja-*` | `examples/ops`, con `FORJA_FUSION=off`; `forja-*-fusion`, con `wait`. Cuenta el más rápido de los dos. Medidos el 25-12-2026 en 6530ca4; las filas `f64` de la CPU son anteriores. Las 50 filas `f32` de convoluciones, pooling, muestreo y ampliar de `forja-cuda`, `-opencl-rtx`, `-hip-880m` y `-cpu` son del 26-12-2026 en 1b78901. Productos, `grad linear` y todas las filas `f16` y `bf16`, del 27-12-2026: ver abajo |
| `forja-cuda-tf32` | Lo mismo con `--tf32` y cuDNN: solo convoluciones de `f32`. Se compara con PyTorch en TF32, que trae cuDNN incluido. Los productos `f32`, del 27-12-2026 |
| `forja-vulkan-rtx-tf32`, `forja-opencl-rtx-tf32` | Productos `f32` con `--tf32`, como los de PyTorch en TF32. Sin ellos la tabla comparaba nuestro `f32` exacto con su TF32 |
| Convoluciones de `forja-opencl-rtx-tf32`, y las `f16` y `bf16` de `forja-opencl-rtx` | La mejor de tres rondas `--final` del 27-12-2026, por turnos con ef81519, con `FORJA_FUSION=off` |
| `forja-hip-880m-tf32` | Convoluciones `f16` y `bf16` con `--tf32`, que en HIP no cambia el `f32`: permite el Winograd de MIOpen en `f16`, menos preciso, que es el que usa PyTorch |
| 3x3 `f16` y `bf16` de `forja-vulkan-rtx-tf32`, y `forja-vulkan-880m-tf32` | Con `--tf32`, por Winograd en `f16` (a54cee7, tres rondas). En la Radeon es tan preciso como el de MIOpen; en la RTX, menos que el cuDNN de PyTorch cuando la magnitud está en pocos canales ([BACKENDS.md](../BACKENDS.md#convoluciones-en-las-unidades-de-matrices-de-vulkan)). Las exactas están en `forja-vulkan-rtx` |
| `torch-cuda`, `-tf32`, `-tuned` | PyTorch 2.16.0+cu132 en la RTX 5060 Ti: `f32` de verdad, con TF32, y con TF32 y cuDNN probando algoritmos |
| `torch-hip-880m`, `-tuned` | PyTorch 2.11.0+rocm7.13.0 en la Radeon 880M; `-tuned` deja que MIOpen busque |
| `torch-cpu` | PyTorch 2.16.0 en la CPU, 10 hilos |
| `first-*` | La primera llamada de cada operación en un proceso (`--first`) |
| `jax-*`, `jax-cuda-tf32` | JAX 0.12.2 con optax 0.2.9, `scripts/bench_ops_jax.py`; en `f32` de verdad y con TF32 |
| `ort-*`, `ort-cuda-tf32` | ONNX Runtime 1.32.0, `scripts/bench_ops_ort.py`; igual |
| `burn-*` | Burn 0.23.0-pre.4 (no hay 0.23 final), `scripts/burn_ops`, con fusión y autoajuste. En la CPU, Flex, su opción por defecto |
| `cupy-cuda`, `scipy-cpu` | CuPy 14.3.0; SciPy 1.18.1 y NumPy 2.5.5, `scripts/bench_ops_scipy.py` |
| `ggml-*`, `forja-ggml-*` | Productos con pesos cuantizados: ggml de llama.cpp b13548 y forja, por turnos en el mismo programa, `scripts/ops_ggml.py` |
| `forja-xdna`, `xrt-xdna` | La NPU con forja, y un bloque de 512 con el runtime de AMD |

**`fft`, `recurrent`, `attention`, `loss`, sus gradientes, `grad softmax`, `grad cross_entropy` y `matmul scores`** son del
27-12-2026, con `--final`: la mejor de cuatro a siete rondas entre f4f9240 y 8429abb; `fft complex 1024x1000` en la CPU, de diez más,
alternadas con PyTorch, que en ellas no mejoró su tiempo de la tabla. Otro programa ocupaba
15 GB de la RTX, y las filas que no cabían siguen siendo las de 6530ca4, anteriores a sus kernels actuales. En los tres
programas de la RTX: `matmul scores`, LSTM de 1024 unidades y los dos gradientes de RNN-T. En CUDA y Vulkan, además,
`grad cross_entropy`. Solo en Vulkan: `grad softmax`, GRU de 1024 y CTC de 5000 clases.

**Reducciones salvo mediana, normas, lógica, sumas y máximos de enteros, sumas y normas de 16 bits, gradientes de `layer_norm` y `batch_norm`** (27-12-2026): mejor tiempo válido por modo de dos rondas `--final` en b8e5532 y una más en 8e81a1a en CPU y Radeon. `grad batch_norm` solo salió en las dos primeras (filtro corregido en 34fb0f6). Se conservan los datos anteriores donde faltó una medida válida, incluso si se pudo medir el otro modo. No se cuentan como medidas nuevas: de 54 filas se midieron 54 en CPU, HIP y Vulkan 880M, 51 en CUDA y OpenCL y 34 en Vulkan RTX. Otro programa ocupaba 15 GB de la RTX 5060 Ti. En los tres backends faltaron ambos gradientes y `local_response`; en Vulkan también faltaron reducciones y normas grandes. Las referencias son las de la tabla anterior.

**Índices, movimiento, `make`, `elem where`, `greater` y `masked_fill`** en la CPU y la Radeon 880M (HIP y Vulkan): el mejor
tiempo entre los de 6530ca4 y dos rondas del 27-12-2026 en 7c167d9. Ese día la máquina iba más lenta para todos, con la memoria
de intercambio llena: por turnos, el programa del día anterior y PyTorch empeoraban igual. En la CPU, `move split` cambia mucho de una tanda a otra, porque la limita la memoria: de 0,59 a 0,80
en forja y de 0,62 a 0,72 en PyTorch. Alternando los dos en un mismo turno, la mediana es 0,79 y 0,84. **En la RTX** esas filas siguen siendo las de 6530ca4, anteriores
a los últimos kernels: otro programa ocupaba 15 GB y `examples/ops` no cabía. Lo medido fila a fila está en
[BACKENDS.md](../BACKENDS.md), «Copias de dos en dos palabras en Vulkan».

**`index nonzero`, `mask_select` y `mask_scatter` en la CPU** son del 27-12-2026, la mejor de siete rondas `--final --all`. Los 5,48 ms
anteriores de `nonzero` eran de otra máscara: al cambiar la semilla de `examples/ops` (f88300a), sus aciertos pasaron de 8.386.838 a
8.388.657, más de 32 MiB, y sin reutilizar memoria la misma versión tardaba de 9 a 20 ms.

**Productos, `grad linear`, convoluciones `f16` y `bf16` y las demás filas de 16 bits**, en todos los dispositivos (27-12-2026): la mejor de
dos rondas `--final --all` en 169e5f9, con la RTX libre y, en CUDA, la cuDNN 9.28.1 de PyTorch. En la Radeon y la CPU, donde una fila
podía salir un 10-28 % peor de una tanda a otra con el mismo programa, cuentan también de tres a seis rondas por turnos, y PyTorch se
volvió a medir en ellas: sus tiempos bajaron hasta un 23 % (la 7x7 `f16` en HIP) y son los que están en `torch-hip-880m-tuned` y `torch-cpu`.

**`conv2d 5x5` en Vulkan**, RTX y 880M (27-12-2026): la mejor de tres rondas `--final` alternadas con el binario de 8429abb, que daba
1,93 y 19,96 ms. Las otras 34 filas de convoluciones, en esas mismas rondas, no cambiaron.

**`conv2d 5x5`, `conv2d 7x7 stride 2` y `grad conv2d 3x3 2x320` en HIP, con sus tiempos de PyTorch, y `pool avg 3x3 stride 1` en todos los
dispositivos** (27-12-2026): la mejor de seis procesos por lado, por turnos, `--final --all`; en HIP con `--rest=10`, y en los demás
tres rondas o más con `--rest=3`.

## Medir

```
unset VK_ICD_FILENAMES
FORJA_FUSION=off python scripts/bench_quiet.py --final target/release/examples/ops cuda:0 elem act
python scripts/bench_quiet.py --final python scripts/bench_every_op.py cuda --tf32 matmul
FORJA_CUDNN_LIB=DIR/libcudnn.so.9 LD_LIBRARY_PATH=DIR FORJA_FUSION=off python scripts/bench_quiet.py --final target/release/examples/ops cuda:0 --tf32 conv
python scripts/ops_table.py --check CUDA matmul       # lo que va por detrás
python scripts/ops_regress.py forja-cuda cuda:0 elem   # falla si algo empeora más de un 10 %
```

- En las GPU, el turno deja seguir a los compiladores. Las filas que dependen de la CPU (`small`, `linalg` en Vulkan y OpenCL,
  CTC, la primera llamada) necesitan `bench_quiet.py --all`: sin él, `linalg solve 1024` en OpenCL salió en 116 ms, y con él en 10,8.
- Los tiempos de las tablas se toman con `bench_quiet.py --final`, en tandas de un minuto como mucho; sin él son una pista,
  con otros programas en marcha.
- **En la Radeon 880M, el mismo reposo para los dos lados: `--rest=10`** en `examples/ops` y en `bench_every_op.py`. Comparte
  disipador y consumo con la CPU: con trabajo seguido se limita por temperatura (91 °C) y la 5x5 pasa de 5,3 a 6,9 ms, igual en
  forja que en PyTorch. PyTorch con `--tuned` pasaba de 8 a 12 s buscando algoritmo con la GPU parada y medía en frío; forja
  arranca en 0,4 s y medía en caliente. Por eso la 5x5 salía entre 5,4 y 8,0 ms según el proceso, y PyTorch entre 5,0 y 5,7.
  Las demás filas de esta GPU son anteriores a `--rest`.
- Los nombres que siguen al dispositivo son prefijos. Una familia solo crea sus tensores si se pide.
- `--sizes` escribe cuántos elementos tiene cada resultado, sin medir: los dos programas deben coincidir. Una fila nueva
  va en los dos, con el mismo nombre: `examples/ops/more.rs` y `scripts/bench_every_op_more.py`.
- `ops_regress.py` repite dos veces las filas que parecen peores y cuenta la mejor. Con `--save` guarda los tiempos nuevos.
- `gpu:0` es la RTX y `gpu:1` la Radeon solo sin `VK_ICD_FILENAMES`. El programa escribe el nombre por la salida de
  errores: comprobarlo antes de guardar los tiempos.

## Las demás librerías

```
uv venv vjax && uv pip install --python vjax/bin/python "jax[cuda13]==0.12.2" optax
uv venv vort && uv pip install --python vort/bin/python "onnxruntime-gpu[cuda,cudnn]==1.32.0" onnx numpy
target/release/examples/ops cpu --values > forja.txt                                     # los resultados de forja
uv venv vcupy && uv pip install --python vcupy/bin/python "cupy-cuda13x[ctk]==14.3.0" scipy
(cd scripts/burn_ops && cargo build --release)                                           # espacio de trabajo propio
vjax/bin/python scripts/bench_ops_jax.py cuda --check forja.txt > jax.txt                # nombre<TAB>ok, o la diferencia
python scripts/ops_turns.py docs/operaciones/jax-cuda.txt jax.txt --all -- vjax/bin/python scripts/bench_ops_jax.py cuda
scripts/burn_ops/target/release/burn_ops cuda --values > burn.txt                        # Burn no lee ficheros: se compara aparte
python scripts/ops_common.py compare forja.txt burn.txt 10                               # 10: usa TF32
python scripts/ops_ggml.py LLAMA_CPP target/release/examples/ggml cuda:0 cuda
```

- **Nada se mide sin comprobarlo antes.** Con `--check` los scripts repiten las entradas de forja (`scripts/ops_common.py` copia
  su generador de números) y comparan el número de elementos, la media, la media sin signo y 64 valores. Solo las filas que
  coinciden tienen tiempo. Con generadores aleatorios distintos se comparan las dos medias, no cada muestra. `WRITERS`
  compara solo la media sin signo y `SIGNS` admite cambios de signo. Las tolerancias están en `LOOSE`; con TF32 son diez veces mayores.
- `ops_turns.py` reparte las filas en turnos de `bench_quiet.py --final` y guarda el mejor tiempo de cada una. Hay que repetir con
  `--all` hasta que casi ninguna fila mejore, también en CUDA: con compiladores en marcha `relu` en JAX salió en 0,52 ms, y sin
  ellos en 0,38. En la última ronda mejoraban más de un 5 %: en CUDA 0 filas de CuPy, 4 de Burn, 11 de ONNX Runtime y 27 de JAX; en la CPU
  4 de SciPy, 15 de ONNX Runtime, 16 de JAX y 46 de Burn (de 472); en Vulkan, 30 de Burn (de 448).
- Cada tiempo es el mejor de hasta 15, después de dos que no cuentan. Compilar (`jit`, crear la sesión) queda fuera.
- **TF32.** ONNX Runtime lo usa en CUDA si no se le dice lo contrario: un producto de 512 se aparta 3,2e-2 del exacto, y 3,3e-5 con
  `use_tf32=0`. JAX, según la tarjeta. Los dos se miden de las dos maneras, y en la tabla cuenta la más rápida, como en PyTorch.
- **JAX** junta en un kernel todo lo que va dentro de `jit`, así que sus funciones de una o dos líneas de `jnp` (pérdidas,
  `layer_norm`) y sus gradientes salen en menos pasadas. Las filas `small 100 …` llaman 100 veces a una función compilada:
  compilar la cadena entera la dejaría en un kernel.
- **ONNX Runtime:** una fila existe si la hace un solo nodo de ONNX o de `com.microsoft`. En CUDA, «no existe» es también que no hay
  kernel para CUDA y la haría en la CPU. No hay gradientes ni optimizadores.
- **`grad layer_norm` en JAX con CPU está mal calculado** con `jit`: se aparta 4,09 del valor en `f64`, y falla en los 64 valores
  mirados. Sin `jit`, y en forja, el error es menor de 1e-6. Sale como «distinto».
- **Burn** usa TF32 en CUDA y en Vulkan si nadie lo cambia (`allow_tf32: true` en `cubek`), y así se mide. Su `linalg lu` elige por eso
  otros pivotes, y P·L·U se aparta de la matriz 0,07 con 1024 y 0,18 con 4096: sale como «distinto». En Vulkan sobre la RTX sus
  operaciones en `bf16` dan otros valores o tiran el programa. `gather_nd` pide un buffer de 4 GiB y falla.
- **CuPy, SciPy y NumPy:** solo aquello para lo que se usan (productos, álgebra lineal y Fourier; en CUDA también ordenar,
  acumulados, índices y aleatorios). «–» en las demás filas no quiere decir que no las tengan.
- **Hilos en la CPU:** cada librería con los suyos por defecto (forja, JAX y Burn, 20; ONNX Runtime, 10), y SciPy con 10, como PyTorch.
- **ggml:** pesos de 4096x4096. En las GPU, 8 capas encadenadas, como en un modelo; en la CPU, una capa y 10 hilos en los dos lados.
  En CUDA y en Vulkan sobre la RTX, forja se mide en `f32` exacto y con TF32, y cuenta la más rápida. ggml redondea las activaciones a 8 bits
  con pesos cuantizados, así que los resultados se comparan con un margen del 5 % del mayor. `MXFP4` en CUDA pasa de ese margen desde
  unas 30 filas (0,1 del mayor en una capa): sale como «distinto». Todo apunta a ggml, porque forja coincide con ggml en la CPU
  (5e-7) y en Vulkan (4e-3).
- **Los tiempos de forja frente a ggml** son de `3a0c1aa` en los cuatro dispositivos, dos rondas el 26-12-2026 (`forja-ggml-*.txt` se borró antes). Los de
  ggml b13548 son los mejores de esas rondas y de las del 25 y el 26-12.
- **Vulkan en la Radeon 880M:** ggml y forja en `gpu:1`, ambos RADV GFX1150.
  `python scripts/ops_ggml.py LLAMA_CPP target/release/examples/ggml gpu:1 vulkan-880m`.
  En Burn (`vulkan-880m`, Mesa 25.2.8), cuatro comprobaciones de `grad conv2d` provocaron reinicios del anillo gráfico
  de amdgpu (`ring gfx_0.0.0 timeout`): 3×3 con 2×320×64×64 y 1×512×128×128, 1×1 con 16×256×56×56 y 3×3 dilatada
  con 8×256×64×64. Figuran como «falla». **No repetirlas**: `burn_ops` excluye todos los `grad conv` en esa GPU,
  incluso con filtro explícito y `--values`. Las otras seis filas de esa familia quedan «sin medir» por precaución.
  Las demás filas de Burn coinciden con forja y se midieron con `--final --all` en tres rondas;
  en la última, 24 de 444 bajaron más de un 5 %.
  `linalg qr 4096` y `linalg svd 4096` no terminan en un turno de 60 s. Como en la RTX, sus operaciones en `bf16` dan otros valores
  («distinto») o NaN («falla»), y `gather_nd` falla.

## PyTorch en la Radeon 880M

AMD publica ruedas para este chip (`gfx1150`), así que no hace falta `HSA_OVERRIDE_GFX_VERSION`:

```
uv venv --python 3.12 vrocm
uv pip install --python vrocm/bin/python --index-url https://repo.amd.com/rocm/whl/gfx1150/ \
    torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0 numpy
vrocm/bin/python scripts/check_torch_device.py cuda   # compara 48 operaciones con la CPU en f64
```

Todas dan bien. La menos precisa es `svd` (rocSOLVER): se aparta 6e-5 en una matriz de 512, y la CPU en `f32`, 2e-6. Su
tiempo cuenta como referencia, pero hace menos trabajo.

`grad conv2d dilated` tarda 4,7 s y `conv2d dilated` 1,3 s: MIOpen no tiene un algoritmo propio para ellas en este chip y
las hace como producto de matrices.

## Lo que no se mide

- Productos y convoluciones `f16` en la CPU: PyTorch tarda minutos (48,8 s en `matmul f16 2048`).
- `f64` en las GPU: forja lo calcula en `f32` ahí, y PyTorch en `f64`.
- `matmul i32` en CUDA y ROCm: PyTorch no lo tiene.
- LAMB, Adan y Lion no están en PyTorch; Muon con una matriz de 4096 son seis productos, que ya tienen fila.

## NPU de AMD (XDNA 2) contra el runtime de AMD

El kernel de `assets/npu` es el producto `whole_array` de mlir-aie 1.5.0. Compilado otra vez sale igual byte a byte, así que
se puede ejecutar el mismo programa con XRT 2.25 y ver cuánto pone el chip y cuánto forja. Milisegundos, el mejor de dos rondas:

| Producto `f32` | Solo el chip | forja en la NPU | forja en la CPU |
|---|---|---|---|
| 1024 | 1,2 | 2,7 | 2,7 |
| 2048 | 9,6 | 15,7 | 29,1 |
| 4096 | 77 | 92,5 | 228 |
| 16x1024x1024 por 1024x4096 | 77 | 198 | 219 |

- «Solo el chip» son 0,15 ms por bloque de 512 (medidos con 8 órdenes en cola) por el número de bloques: es un cálculo,
  no una medida de punta a punta.
- La variante con `bfp16` baja a 0,12-0,13 ms por bloque, con cuatro veces el error (8,7e-3 contra 2,2e-3).
- `bf16 matmul 2048` tarda 23-24 ms, más que en `f32`, aunque `bf16` es el tipo del chip.

## Kernels que los productos aún tienen fuera

Cada uno contra la operación de forja, en la CPU, alternando y con el turno. La razón es tiempo de forja / tiempo del
producto: por debajo de 1, el kernel del producto ya sobra.

| Kernel | Razón | Qué falta en forja |
|---|---|---|
| transcribe-rs `quant_cpu.rs`: Q8_0, Q6_K; y Q4_K, Q5_K de `fast_linear.rs` | 0,16-0,89 | Nada: se pueden quitar |
| transcribe-rs, `f32` y `f16` con 1 a 16 filas | 0,09-0,88 | Nada |
| transcribe-rs `gemm_cpu`, 375 filas | 1,16-1,78 (`f32`), 0,92-1,15 (`f16`) | `matmul_t` de muchas filas |
| transcribe-rs `layer_norm`, `softmax`, `gelu`, `silu`, `sigmoid`, `glu` | 0,23-0,85 | Nada |
| transcribe-rs `conv2d_host` | 0,08-0,83 | Nada |
| transcribe-rs `attention`, 8 cabezas | 1,35-2,1 | Atención sin transponer las cabezas |
| transcribe-rs `depthwise_conv_rows` | 1,3-3,1 | Convolución por canales sobre `[tiempo, canales]` |
| transcribe-rs `add_scaled` | 1,1-1,5 | `a + b * s` en una pasada |
| speak-rs `qwen3/encoder.rs`, 15 diccionarios | 0,5 | Nada: `matmul_t`, `argmin_axis` y `take_axis` |
| speak-rs `dsp.rs`, `spectrum` | 2,1-2,5 | `hypot`, casi la mitad del tiempo |
| speak-rs `dsp.rs`, `inverse` | 1,6-2,7 | `istft` con tramas de 20 muestras |
| speak-rs `dsp.rs`, `harmonic_source` | 94-98 | `resize`: monta una matriz `[salida, entrada]` |

No se midieron los demás usos de Rayon de transcribe-rs (`parakeet.rs`, `gigaam.rs`, `voxtral_realtime.rs`, `qwen3_asr.rs`) ni
los de view-rs y translate-rs.
