# Backends

Tres niveles de comprobación:

- **Probado:** pasa todos los tests en hardware real de ese tipo. En el navegador, las 207 comprobaciones de `examples/web`, que son otras; en WebGPU, 30 de ellas necesitan la CPU.
- **Parcial:** el código se ha ejecutado, pero no en el hardware al que va dirigido.
- **Sin ejecutar:** solo compila.

| Backend | Nivel | Dónde se ha ejecutado | Archivo |
|---|---|---|---|
| CPU | Probado | Ryzen Zen 5, x86-64 | `src/backend/cpu.rs` |
| Vulkan | Probado | RTX 5060 Ti, Radeon 880M, llvmpipe | `src/backend/gpu.rs` |
| WebGPU (navegador) | Probado | Radeon 880M con Chrome 159 y Firefox 162, en Linux | `src/backend/gpu.rs` |
| CPU en WebAssembly | Probado | Chrome 159 y Firefox 162, un hilo | `src/backend/cpu.rs` |
| WebGL 2 (navegador) | Probado, para inferencia | Radeon 880M con Chrome 159; llvmpipe con Firefox 162, en Linux | `src/backend/webgl.rs` |
| Metal, DX12 | Sin ejecutar | | `src/backend/gpu.rs` |
| CUDA | Probado | RTX 5060 Ti | `src/backend/native/` |
| HIP | Probado | Radeon 880M (gfx1150), ROCm 7.2.4 | `src/backend/native/` |
| OpenCL | Probado | RTX 5060 Ti | `src/backend/native/` |
| AMD XDNA 2 | Probado | Ryzen AI (Strix), Linux 7.0 | `src/backend/xdna.rs` |
| OpenVINO | Parcial | Plugin de CPU en un Ryzen y plugin de GPU en la RTX 5060 Ti | `src/backend/openvino.rs` |
| Qualcomm QNN | Parcial | Emulador HTP para x86 (`onnxruntime-qnn` 2.9.0) | `src/backend/qnn.rs` |
| Core ML | Sin ejecutar | coremltools acepta el modelo generado | `src/backend/coreml.rs` |

`cargo check` pasa para Linux ARM64 y RISC-V, Windows x64 y ARM64, macOS, iOS y Android. De todo eso, fuera de Linux x86-64, no se ha ejecutado nada.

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

## Navegador

forja compila a WebAssembly y usa WebGPU con los mismos kernels WGSL que Vulkan. Sin WebGPU usa [WebGL 2](#webgl-2-sin-webgpu), y sin ninguno de los dos, la CPU en WebAssembly. `Device::open_async("best")` elige en ese orden.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <la de Cargo.lock>
python scripts/web.py serve    # http://127.0.0.1:8000
python scripts/web.py test --chrome RUTA --firefox RUTA
```

El navegador no deja esperar a la GPU, así que abrirla y leer de ella es asíncrono:

| En el resto | En el navegador |
|---|---|
| `Device::open("gpu:0")`, `Device::list()` | `Device::open_async("gpu:0").await`, `Device::list_async().await` |
| `to_vec`, `to_vec_i32`, `item`, `argmax` | `to_vec_async`, `to_vec_i32_async`, `item_async`, `argmax_async` |
| `to_device` | `to_device_async` |
| `io::load`, `io::save`, `io::load_params` | `io::from_bytes`, `io::to_bytes`, `io::load_params_from_bytes` |

Las versiones `_async` también funcionan fuera del navegador, pero allí bloquean. Las operaciones, el autograd y los optimizadores no cambian.

- **Operaciones que leen valores a mitad de camino:** en WebGPU hacen `panic!`. Son `take_along_axis`, `scatter_along_axis`, `scatter_reduce`, `topk`, `sort`, `unique`, `grid_sample`, `deform_conv`, `roi_align`, `max_unpool`, los índices de max-pooling por columnas, `optim::clip_grad_norm` y cuantizar. Pasa antes el tensor a la CPU con `to_device_async`.
- **Checkpoints:** `io::save_checkpoint` y `io::load_checkpoint` usan archivos, que el navegador no tiene; guarda los pesos con `io::to_bytes`.
- **`no_grad` y `.await`:** no pongas un `.await` dentro de `no_grad`; calcula dentro y lee fuera.
- **Los fallos de la GPU llegan tarde:** saltan en la siguiente lectura, no en la operación que falla.
- **Entrena en un worker** (`examples/web/worker.js`). La CPU usa un solo hilo y congelaría la página.
- **Lee algo cada pocos pasos** al entrenar: es lo que evita acumular trabajo sin límite en la cola.
- **SIMD:** compila con `RUSTFLAGS="-C target-feature=+simd128"`, como hace `scripts/web.py`.

En Linux, los dos navegadores se probaron activando WebGPU a mano: en Chrome 159 con `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan`, y en Firefox 162 con `dom.webgpu.enabled` y `gfx.webgpu.ignore-blocklist`. Safari, Windows, macOS y móviles están sin probar.

### WebGL 2, sin WebGPU

`Device::open("webgl")`, con la opción `webgl` de Cargo (activa por defecto; fuera del navegador no hace nada). WebGL no tiene compute shaders: cada operación dibuja un triángulo sobre una textura, y un fragment shader calcula cuatro valores por píxel.

- **No necesita la API asíncrona.** `to_vec`, `item` y las operaciones que leen valores a mitad de camino funcionan como fuera del navegador.
- **Pensado para inferencia.** Los gradientes salen bien, pero solo son rápidos los pasos hacia delante.
- **La primera pasada es lenta:** compila los shaders. Haz una de calentamiento.
- **Los pesos ocupan el doble** si se usan en productos o convoluciones: se guarda también su copia reordenada.
- **Pesos cuantizados:** se convierten a `f32` en la CPU una vez, así que no ahorran memoria de vídeo. Lo mismo con los tipos menos comunes (`F64`, `I8`, `F8E4M3FN`...).
- **Kernels propios:** no hay forma para GLSL; `Tensor::launch` devuelve `None` y el producto compone la operación.
- **WebGL por software:** muchos navegadores lo emulan en la CPU, y va más lento que WebAssembly. `Device::best()` lo descarta si reconoce el nombre (SwiftShader, llvmpipe, Basic Render).

Los tests de `tests/` también se ejecutan en un navegador, con el `wasm-bindgen-test-runner` que instala `wasm-bindgen-cli`:

```sh
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner WASM_BINDGEN_USE_BROWSER=1
export CHROMEDRIVER=RUTA    # o GECKODRIVER
FORJA_TEST_DEVICES=webgl cargo test --release --target wasm32-unknown-unknown \
    --no-default-features --features gpu,webgl --test torch_parity
```

`webdriver.json` apaga WebGPU. Pon siempre `FORJA_TEST_DEVICES`: sin él, un navegador sin WebGL pasa los tests solo con la CPU. En Linux, Firefox sin pantalla (`-headless`) no abrió WebGL aquí; con Xvfb, sí.

`scripts/browser_classify.mjs` ejecuta ResNet-18 y MobileNetV2 en un navegador y compara con la CPU nativa. Los tiempos están en la [comparativa](COMPARATIVA.md#en-el-navegador-sin-webgpu).

## Cómo funcionan las NPU

- Con tensores sueltos solo aceleran **productos de matrices grandes**. El resto se calcula en la CPU, así que un modelo pequeño no gana nada: `mnist` tarda lo mismo con `xdna` que con `cpu`. Un modelo ONNX entero sí va de una vez a QNN y OpenVINO: ver [Modelos enteros](#modelos-enteros-en-la-npu).
- **Pierden precisión.** La de AMD redondea las entradas a bf16 (error relativo de 2,3e-3). La de Qualcomm calcula en fp16; el emulador, en f32. En las de Intel y Apple depende de su runtime.
- La de AMD recibe los pesos `bf16` sin convertirlos. En el resto, y con los demás tipos, se pasan antes a `f32`.
- `Device::best()` nunca elige una NPU por eso mismo.
- OpenVINO, Core ML y QNN compilan un grafo por cada forma de matriz: la primera vez es lenta. El tamaño mínimo para usarlas es una estimación, sin medir.
- Core ML decide por su cuenta si usa el Neural Engine o la CPU. Para saberlo hace falta Instruments, de Xcode.

### Modelos enteros en la NPU

`forja::graph` lee un modelo ONNX, fija la forma de las entradas, calcula en la CPU todo lo que solo depende de constantes, simplifica el grafo y lo ejecuta. En QNN y OpenVINO, que compilan grafos, cada tramo de nodos que el runtime admite se compila en **un solo programa**: los valores intermedios no vuelven a la CPU entre operaciones. Lo que no admite se ejecuta con las operaciones de forja.

```rust
let g = Graph::load_onnx("model.onnx")?.specialize(&[&[1, 3, 224, 224]])?.optimized();
let s = Session::new(&g, &Device::open("qnn")?)?; // s.programs(), s.host_nodes()
let y = s.run(&[x])?;
```

| Modelo (model zoo de ONNX) | Nodos (tras optimizar) | QNN, emulador HTP | OpenVINO, plugin de CPU | Error máximo frente a la referencia |
|---|---|---|---|---|
| mnist-12 | 12 (8) | 1 programa | 1 programa | 2,7e-5 |
| squeezenet1.1-7 | 66 (65) | 1 programa | 1 programa | 2,1e-5 |
| resnet18-v1-7 | 69 (49) | 1 programa | 1 programa | 1,2e-5 |
| mobilenetv2-12 | 105 (100) | 1 programa | 1 programa | 1,3e-5 |

- **Operaciones que se compilan:** `Conv` (también por grupos y en profundidad), `Gemm`, `MatMul`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `ReduceMean`, `Relu`, `Clip`, `Sigmoid`, `Tanh`, `HardSwish`, `Gelu`, `Exp`, `Log`, `Sqrt`, `Abs`, `Neg`, las aritméticas con broadcasting, `Max`, `Min`, `Concat`, `Reshape` y parientes, `Transpose`, `Softmax` en el último eje y `LayerNormalization`. OpenVINO además `Erf` y convoluciones y pooling 1D y 3D, sin probar.
- **En CPU y GPU** el grafo va nodo a nodo con las operaciones de forja. Los 4 modelos coinciden con la referencia (error ≤ 3e-5) en `cpu`, `gpu:0` (Vulkan), `cuda:0` y en el resto de dispositivos de `tests/graph.rs`.
- **QNN trabaja en NHWC.** Cada imagen se guarda en la disposición en que se produce y se traspone solo donde un consumidor necesita la otra.
- **El emulador de QNN** rellena con ceros los bordes de `MaxPool`: forja añade el relleno aparte con el menor `f32`. Tampoco tiene `Gelu` ni `Erf` en coma flotante: forja los compone (`erf` con el polinomio 7.1.26 de Abramowitz y Stegun, error < 1,5e-7). Y rechaza al finalizar algunos grafos que admite por partes (un producto de dos activaciones que salen de `Exp` o `Sqrt`); entonces forja parte el tramo en mitades hasta que compilan. `FORJA_GRAPH_LOG=1` muestra los rechazos.
- **OpenVINO en CPU** calcula en `bf16` si el procesador lo tiene (Zen 5 sí): error de 0,2 en resnet18. forja le pide `f32`. En NPU y GPU usa su precisión por defecto.
- **Sin probar en hardware:** QNN solo en el emulador x86 (calcula en `f32`; el chip, en `fp16`) y OpenVINO solo con su plugin de CPU. La NPU de AMD sigue haciendo solo productos: para grafos enteros hacen falta programas del AI Engine para cada operación.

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
| `tests/data/graph_ops.onnx` y `graph_ops/` | `python scripts/gen_graph_fixtures.py`, con `onnx` y `onnxruntime` |
| `tests/data/mnist-12/` | Copiado de `mnist-12` del [model zoo de ONNX](https://github.com/onnx/models), con su `test_data_set_0` |
| `docs/ONNX.md` | `python scripts/onnx_node_tests.py DIR` (con `onnx`) y `cargo run --release --example onnx_ops -- DIR --report docs/ONNX.md` |

Un test falla si `kernels.c` cambia y el PTX no.

## Tipos elementales

CPU, Vulkan, CUDA, HIP y OpenCL convierten los 22 tipos elementales. Los de 2 y 4 bits empiezan por los bits bajos de cada byte. `to_dtype` sigue `ml_dtypes`; `to_dtype_saturated` limita el rango de float8 y float4 como `Cast` de ONNX. `F64`, `I64` y `U64` ocupan dos palabras, pero no amplían la precisión de las operaciones.

PyTorch 2.16 en CPU satura E4M3FN y usa `0x7f` para NaN positivo en E5M2, mientras que `ml_dtypes` 0.7 usa `0x7e`. Al decodificar NaN también difieren los bits de carga útil. Se usa la representación de `ml_dtypes`; en la conversión saturada OpenCL puede cambiar el signo de NaN.

## Código de terceros

- La secuencia de comandos de `xdna.rs` sigue el módulo `direct` de taconite 0.1.1 (Apache-2.0).
- Los cuantizadores de `src/quant.rs` siguen los de referencia de ggml (MIT).
- `assets/npu` se compila a partir de un diseño de mlir-aie (Apache-2.0 con excepción LLVM).
- `tests/data/mnist-12` es el modelo `mnist-12` del model zoo de ONNX (Apache-2.0).
- Las disposiciones de pesos y parámetros de las operaciones de QNN siguen el proveedor de QNN de onnxruntime (MIT).
