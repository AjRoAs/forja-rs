# Backends

Tres niveles de comprobación:

- **Probado:** pasa todos los tests en hardware real de ese tipo.
- **Parcial:** el código se ha ejecutado, pero no en el hardware al que va dirigido.
- **Sin ejecutar:** solo compila.

| Backend | Nivel | Dónde se ha ejecutado | Archivo |
|---|---|---|---|
| CPU | Probado | Ryzen Zen 5, x86-64 | `src/backend/cpu.rs` |
| Vulkan | Probado | RTX 5060 Ti, Radeon 880M, llvmpipe | `src/backend/gpu.rs` |
| Metal, DX12 | Sin ejecutar | | `src/backend/gpu.rs` |
| CUDA | Probado | RTX 5060 Ti | `src/backend/native/` |
| HIP | Probado | Radeon 880M (gfx1150), ROCm 7.2.4 | `src/backend/native/` |
| OpenCL | Probado | RTX 5060 Ti | `src/backend/native/` |
| AMD XDNA 2 | Probado | Ryzen AI (Strix), Linux 7.0 | `src/backend/xdna.rs` |
| OpenVINO | Parcial | Plugin de CPU en un Ryzen y plugin de GPU en la RTX 5060 Ti | `src/backend/openvino.rs` |
| Qualcomm QNN | Parcial | Emulador HTP para x86 (`onnxruntime-qnn` 2.9.0) | `src/backend/qnn.rs` |
| Core ML | Sin ejecutar | coremltools acepta el modelo generado | `src/backend/coreml.rs` |

`cargo check` pasa para Linux ARM64 y RISC-V, Windows x64 y ARM64, macOS, iOS y Android. También para el navegador (wasm32), con la CPU y con WebGPU. Fuera de Linux x86-64 no se ha ejecutado nada.

## Cómo probar cada uno

En la máquina con el hardware:

```sh
cargo run --example devices
FORJA_TEST_DEVICES=<id> cargo test
cargo run --release --example bench <id>
cargo run --release --example mnist <id> 1
```

| Id | Qué hace falta instalado | Variable para indicar la librería |
|---|---|---|
| `gpu:N` | Driver de Vulkan, Metal o DX12 | |
| `cuda:N` | Driver de NVIDIA, sin toolkit | `FORJA_CUDA_LIB` |
| `hip:N` | ROCm 6 o 7 en `/opt/rocm` o `ROCM_PATH`; en Windows, el driver de AMD (sin probar) | `FORJA_HIP_LIB`, `FORJA_HIPRTC_LIB` |
| `opencl:N` | Driver OpenCL 1.2 | `FORJA_OPENCL_LIB` |
| `xdna` | Driver `amdxdna` y permiso sobre `/dev/accel/accel0`; no usa XRT | |
| `openvino:NPU` | OpenVINO con su API de C y el driver de la NPU | `FORJA_OPENVINO_LIB` |
| `coreml` | Nada, viene con macOS y iOS | |
| `qnn` | `libQnnHtp.so` o `QnnHtp.dll`, con sus librerías stub y skel | `FORJA_QNN_LIB` |

`cargo test` sin filtro abre todos los dispositivos a la vez. Con poca memoria de vídeo libre falla con `alloc returned error 2`: pruébalos de uno en uno.

Si falta una GPU en Vulkan, mira si `VK_ICD_FILENAMES` limita los drivers.

## Cómo funcionan las NPU

- Solo aceleran **productos de matrices grandes**. El resto se calcula en la CPU, así que un modelo pequeño no gana nada: `mnist` tarda lo mismo con `xdna` que con `cpu`.
- **Pierden precisión.** La de AMD redondea las entradas a bf16 (error relativo de 2,3e-3). La de Qualcomm calcula en fp16; el emulador, en f32. En las de Intel y Apple depende de su runtime.
- La de AMD recibe los pesos `bf16` sin convertirlos. En el resto, y con los demás tipos, se pasan antes a `f32`.
- `Device::best()` nunca elige una NPU por eso mismo.
- OpenVINO, Core ML y QNN compilan un grafo por cada forma de matriz: la primera vez es lenta. El tamaño mínimo para usarlas es una estimación, sin medir.
- Core ML decide por su cuenta si usa el Neural Engine o la CPU. Para saberlo hace falta Instruments, de Xcode.

### AMD XDNA 2

- Trabaja en bloques de 512x512. Frente a 10 núcleos Zen 5 pierde con un bloque, empata con dos y gana desde cuatro: 1024x1024 en 1,9 ms, contra 2,6 ms en la CPU.
- Convive con otros programas, pero los frena: con la NPU ocupada, un servidor de embeddings pasó de 0,16 a 1,23 s por petición.
- El número de contextos es limitado. Con muchos programas abiertos, `CREATE_HWCTX` da `Invalid argument`.
- Vaciar la caché antes de cada comando es obligatorio. Sin eso, 16 valores del resultado salen mal de vez en cuando. No sabemos qué escribe en esa línea; `tests/xdna_bursts.rs` lo vigila.
- No sirve para XDNA 1 (Phoenix, Hawk Point).

## Kernels propios

Un producto añade su kernel sin tocar forja: `forja::custom::Kernel` lleva el mismo cálculo en las formas que tenga, y `Tensor::launch` usa la del dispositivo o devuelve `None` para que el producto componga la operación con las de forja. `CustomOp` le añade el gradiente, `Tensor::custom` la mete en el grafo y `custom::register` la deja disponible por nombre. El ejemplo completo está en `examples/custom_kernel`.

| Forma | Dispositivos |
|---|---|
| Función de Rust | `cpu`, y las NPU, que calculan en la CPU todo lo que no son productos |
| WGSL | `gpu:N` (Vulkan, Metal, DX12) |
| C con las macros de `kernels.c` | `hip:N` y `opencl:N`, compilado al usarlo; `cuda:N` si encuentra NVRTC (`FORJA_NVRTC_LIB`) |
| PTX | `cuda:N` |

Las operaciones nuevas del trait `Backend` son variantes de `Unary` (`Sin`, `Cos`, `Erf`, `Erfc`, `Floor`), `Binary` (`Max`, `Min`, `Pow`, `Keep`) y `Reduce` (`Min`, `Prod`). `fold` recibe ahora ventanas de 1 a 3 ejes con dilatación (`Fold`), y `custom` es opcional. También son opcionales `normalize` (media y varianza de cada fila en una pasada), `depthwise` (convolución por canales y sus dos gradientes) y `lstm_cell` (un paso del LSTM sin gradientes): de momento solo los tiene la CPU, y sin ellos se compone. Todo lo demás de la fase 2 (convoluciones de cualquier rango, pooling, normalizaciones, interpolación, índices, recurrentes, FFT) se compone con eso.

## Archivos generados

| Archivo | Se regenera con |
|---|---|
| `assets/cuda/kernels.ptx` | `FORJA_NVRTC_LIB=/ruta/libnvrtc.so.12 cargo test build_ptx -- --ignored` |
| `assets/npu/*` | `python scripts/build_npu_kernels.py`, con mlir-aie 1.5.0 y Peano |
| `tests/data/ggml.safetensors` | `python scripts/gen_ggml_fixtures.py DIR`, con las bibliotecas de llama.cpp en `DIR` |
| `tests/data/torch.safetensors` | `python scripts/gen_fixtures.py`, con PyTorch |
| `tests/data/torch_ops.safetensors` | `python scripts/gen_ops_fixtures.py`, con PyTorch |
| `docs/ONNX.md` | `python scripts/onnx_node_tests.py DIR` (con `onnx`) y `cargo run --release --example onnx_ops -- DIR --report docs/ONNX.md` |

Un test falla si `kernels.c` cambia y el PTX no.

## Tipos elementales

CPU, Vulkan, CUDA, HIP y OpenCL convierten los 22 tipos elementales. Los de 2 y 4 bits empiezan por los bits bajos de cada byte. `to_dtype` sigue `ml_dtypes`; `to_dtype_saturated` limita el rango de float8 y float4 como `Cast` de ONNX. `F64`, `I64` y `U64` ocupan dos palabras, pero no amplían la precisión de las operaciones.

PyTorch 2.16 en CPU satura E4M3FN y usa `0x7f` para NaN positivo en E5M2, mientras que `ml_dtypes` 0.7 usa `0x7e`. Al decodificar NaN también difieren los bits de carga útil. Se usa la representación de `ml_dtypes`; en la conversión saturada OpenCL puede cambiar el signo de NaN.

## Código de terceros

- La secuencia de comandos de `xdna.rs` sigue el módulo `direct` de taconite 0.1.1 (Apache-2.0).
- Los cuantizadores de `src/quant.rs` siguen los de referencia de ggml (MIT).
- `assets/npu` se compila a partir de un diseño de mlir-aie (Apache-2.0 con excepción LLVM).
