# Backends

[English](en/BACKENDS.md)

Tres niveles de comprobación:

- **Probado:** pasa todos los tests en hardware real de ese tipo. En el navegador, las comprobaciones de `examples/web`, que son otras: pasan todas, también en WebGPU.
- **Parcial:** el código se ha ejecutado, pero no en el hardware al que va dirigido.
- **Sin ejecutar:** solo compila.

| Backend | Nivel | Dónde se ha ejecutado | Archivo |
|---|---|---|---|
| CPU | Probado | Ryzen Zen 5, x86-64 | `src/backend/cpu.rs` |
| Vulkan | Probado | RTX 5060 Ti, Radeon 880M, llvmpipe | `src/backend/gpu.rs` |
| WebGPU (navegador) | Probado | RTX 5060 Ti con Chrome 159 y Firefox 162, en Linux; en la Radeon 880M, solo una versión del 23-12-2026 | `src/backend/gpu.rs` |
| CPU en WebAssembly | Probado | Chrome 159 y Firefox 162, un hilo | `src/backend/cpu.rs` |
| WebGL 2 (navegador) | Probado, para inferencia | Radeon 880M con Chrome 159; llvmpipe con Firefox 162, en Linux | `src/backend/webgl.rs` |
| DX12 | Probado | [Radeon 860M y RTX 5070 Laptop, en Windows](#windows) | `src/backend/gpu.rs` |
| Metal | Sin ejecutar | | `src/backend/gpu.rs` |
| CUDA | Probado | RTX 5060 Ti | `src/backend/native/` |
| HIP | Probado | Radeon 880M (gfx1150), ROCm 7.2.4 | `src/backend/native/` |
| OpenCL | Probado | RTX 5060 Ti | `src/backend/native/` |
| AMD XDNA 2 | Probado | Ryzen AI (Strix), Linux 7.0 | `src/backend/xdna.rs` |
| OpenVINO | Parcial | Plugin de CPU en un Ryzen y plugin de GPU en la RTX 5060 Ti | `src/backend/openvino.rs` |
| Qualcomm QNN | Parcial | Emulador HTP para x86 (`onnxruntime-qnn` 2.9.0) | `src/backend/qnn.rs` |
| Google Coral (Edge TPU) | Sin ejecutar | Los mismos modelos en 8 bits, en la CPU con TensorFlow Lite 2.19.1 (dispositivo `tflite`) | `src/backend/coral.rs` |
| Core ML | Sin ejecutar | coremltools acepta el modelo generado | `src/backend/coreml.rs` |

`cargo check` pasa para Linux ARM64 y RISC-V, Windows x64 y ARM64, macOS, iOS y Android. De todo eso, fuera de Linux x86-64, solo se ha ejecutado Windows x64.

### Windows

Medido el 28 y el 29-12-2026 en Windows 11, con una RTX 5070 Laptop (driver 617.42) y una Radeon 860M integrada (gfx1152, driver 26.12.1). Los tests de `tests/` y los de la librería, dispositivo por dispositivo:

| Dispositivo | Pasan | Fallan | Qué falla |
|---|---|---|---|
| `cpu` | 763 | 0 | |
| `gpu:1`, Radeon por Vulkan | 763 | 0 | |
| `gpu:0`, RTX por Vulkan | 763 | 0 | |
| `opencl:0`, RTX | 763 | 0 | |
| `opencl:1`, Radeon | 763 | 0 | |
| `cuda:0` | 751 | 12 | `fusion` sin NVRTC; con él pasa entero |

`burn-forja` pasa en la RTX (CUDA, OpenCL y Vulkan) y en la Radeon por Vulkan, pero se pasó antes de los últimos arreglos. Dos tests fallan a ratos:

- **`only_device_failures_become_errors`** (3 de 21 pasadas con `opencl:1`): el OpenCL de NVIDIA responde `error -4`, sin memoria, con la tarjeta vacía. El error es de otro test que usa todas las tarjetas a la vez. No se sabe la causa.
- **`a_short_kernel_takes_some_time`** en CUDA: compara tiempos de unos 6 µs, y fallaba con otros programas en la tarjeta.

- **Números de OpenCL:** forja-rs ordena las tarjetas por su dirección PCI. Windows da los drivers en otro orden si el programa ha abierto antes Vulkan, y hasta el 29-12-2026 `opencl:0` podía ser una tarjeta en `Device::list` y otra en `Device::open`. Al final salen otros dos dispositivos, las mismas tarjetas a través de Direct3D 12: no los uses, allí fallan las operaciones.
- **Números de `gpu:N`:** van primero las tarjetas por Vulkan y luego por DX12, también por dirección PCI, y al final las que no la dan, como la Radeon por Vulkan. Hasta el 1-1-2027 seguían el orden de Windows, que cambia si el programa ha abierto antes CUDA u OpenCL: `gpu:0` era la Radeon en un proceso y la RTX en otro, y entrenar daba otros pesos. En esta máquina los números se han intercambiado, y las tablas ya llevan los nuevos.
- **OpenCL en la Radeon:** el driver compila kernels que piden más de sus 32 KiB por grupo y falla al lanzarlos (`error -5`). Un kernel nuevo debe mirar `Backend::group_memory`.
- **CUDA sin NVRTC:** el driver no lo trae. Todo funciona, pero no se fusionan operaciones y TF32 en las convoluciones 3x3 usa los kernels de `f32`. Para tenerlo, la carpeta con `nvrtc64_*.dll` y `nvrtc-builtins64_*.dll` debe estar en el `PATH`; `FORJA_NVRTC_LIB` sola no basta, porque la primera busca a la segunda.
- **HIP:** el driver de AMD trae `amdhip64_7.dll`, pero no HIPRTC, que compila los kernels y viene en el HIP SDK. Sin él, `hip:0` aparece como detectado y no se elige. Con él no se ha probado.
- **DX12:** pasa en las dos tarjetas, `gpu:3` (Radeon) y `gpu:2` (RTX): 795 tests en cada una, sin `coral`, `webgl` ni `xdna_bursts`. forja-rs [compila sus kernels sin wgpu](#compilar-para-dx12-sin-el-compilador-de-wgpu). No se ha medido su velocidad ni se ha pasado `burn-forja` ([lo que falta](PENDIENTE.md#probar-en-hardware-que-no-tenemos)).

El compilador de Vulkan de AMD para Windows se toma tres libertades que Mesa no se toma. forja-rs las evita en `gpu/direct.rs`, solo con ese driver:

| Qué hace | Qué salía mal | Cómo se evita |
|---|---|---|
| Supone que no hay NaN | `select(y, 0.0, y < 0.0)` daba un número con un NaN | `SignedZeroInfNanPreserve` |
| Cambia el orden de las sumas | `(1.0 + x) - 1.0` daba `x` | `NoContraction` |
| Junta las lecturas de un bucle que recorre un buffer hacia atrás, con un inicio menor que 0 | Leía 0: la FFT real inversa de 1372 y de 2000 puntos daba resultados falsos | El shader acota cada índice, en vez de la tarjeta |

En productos, convoluciones, softmax, FFT y ordenaciones el coste de las tres queda dentro del ruido (2 rondas, perfil `quick`, 29-12-2026). Los shaders sin comprobaciones de índices no llevan la tercera: si uno nuevo lee hacia atrás dentro de un bucle, acota el índice a mano, como `fft/wgsl.rs`. Con `FORJA_DIRECT=0` no se aplica ninguna.

Ese driver da 32 KiB de memoria por grupo. Los shaders de ordenar y de sumas acumuladas pedían 34, así que no se usaban; ahora caben. Sobre 1024 x 4096 en la Radeon, `cumsum` baja de 22-26 ms a 0,6-0,8, y `cummax` de 30-44 a 1,0-1,3.

Los kernels se buscan por líneas dentro de los archivos: `.gitattributes` obliga a descargarlos con LF. Con CRLF fallaba más de la mitad de esos tests en CUDA.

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
| `hip:N` | ROCm 6 o 7 en `/opt/rocm` o `ROCM_PATH`; en Windows, el HIP SDK de AMD (sin probar) | `FORJA_HIP_LIB`, `FORJA_HIPRTC_LIB` |
| `opencl:N` | Driver OpenCL 1.2 | `FORJA_OPENCL_LIB` |
| `xdna` | Driver `amdxdna` y permiso sobre `/dev/accel/accel0`; no usa XRT | |
| `openvino:NPU` | OpenVINO con su API de C y el driver de la NPU | `FORJA_OPENVINO_LIB` |
| `coreml` | Nada, viene con macOS y iOS | |
| `qnn` | `libQnnHtp.so` o `QnnHtp.dll`, con sus librerías stub y skel | `FORJA_QNN_LIB` |
| `coral:N` | Ver [Google Coral](#google-coral-edge-tpu) | `FORJA_EDGETPU_LIB`, `FORJA_TFLITE_LIB`, `FORJA_EDGETPU_COMPILER` |
| `tflite` | `libtensorflowlite_c` | `FORJA_TFLITE_LIB` |

`cargo test` sin filtro abre todos los dispositivos a la vez. Con poca memoria de vídeo libre falla con `out of memory`: pruébalos de uno en uno.

Si falta una GPU en Vulkan, mira si `VK_ICD_FILENAMES` limita los drivers.

## Navegador

forja-rs compila a WebAssembly y usa WebGPU con los mismos kernels WGSL que Vulkan. Sin WebGPU usa [WebGL 2](#webgl-2-sin-webgpu), y sin ninguno de los dos, la CPU en WebAssembly. `Device::open_async("best")` elige en ese orden.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <la de Cargo.lock>
python scripts/web.py serve    # http://127.0.0.1:8000
python scripts/web.py test --chrome RUTA --firefox RUTA
python scripts/web.py test --chrome RUTA --run ops@remote:cuda:0   # en un servidor de forja-remote
```

El navegador no deja esperar a la GPU, así que abrirla y leer de ella es asíncrono:

| En el resto | En el navegador |
|---|---|
| `Device::open("gpu:0")`, `Device::list()` | `Device::open_async("gpu:0").await`, `Device::list_async().await` |
| `to_vec`, `to_vec_i32`, `item`, `argmax` | `to_vec_async`, `to_vec_i32_async`, `item_async`, `argmax_async` |
| `to_device` | `to_device_async` |
| `Tensor::read_all`, `argwhere`, `nonzero`, `mask_select`, `mask_scatter`, `unique`, `roi_align`, `quantize`, `loss::Ctc::forward`, `loss::Rnnt::forward` | Los mismos, con `_async` |
| `optim::clip_grad_norm` | `optim::clip_grad_norm_async`: recorta en el acto y solo espera para devolver la norma |
| `io::load`, `io::save`, `io::load_params` | `io::from_bytes`, `io::to_bytes`, `io::load_params_from_bytes` |

Las versiones `_async` también funcionan fuera del navegador, pero allí bloquean. Las operaciones, el autograd y los optimizadores no cambian.

- **Operaciones que leen valores:** los índices, el orden y los muestreos (`topk`, `sort`, `take_along_axis`, `scatter_reduce`, `grid_sample`, `deform_conv`, `max_unpool`...) se calculan enteros en la GPU. Solo leen las que no saben cuánto van a calcular, o devuelven un número, sin mirar los valores: usa su versión `_async` (tabla de arriba). Sin ella, en WebGPU hacen `panic!`.
- **Sin versión `_async`:** `lu`, `cholesky`, `qr`, `svd`, `solve`, `det`, `Tensor::nms` y `forja_vision::connected_components`, que calculan en la CPU; `optim::Lbfgs`, `optim::LossScaler` (`Grads::is_finite`), `Tensor::categorical`, `all_close`, mostrar un tensor con `{}`, y ordenar (`sort`, `topk`, `median`) tensores `F64`, `I64` o `U64`, que se ordenan en la CPU para no perder cifras. Pasa antes los valores a la CPU con `to_device_async`.
- **Índices fuera de rango:** en la CPU hacen `panic!`. Una GPU toma el válido más cercano, porque comprobarlo obligaría a esperarla.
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

`forja::graph` lee un modelo ONNX, fija la forma de las entradas, calcula en la CPU todo lo que solo depende de constantes, simplifica el grafo y lo ejecuta. En QNN y OpenVINO, que compilan grafos, cada tramo de nodos que el runtime admite se compila en **un solo programa**: los valores intermedios no vuelven a la CPU entre operaciones. Lo que no admite se ejecuta con las operaciones de forja-rs.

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
- **En CPU y GPU** el grafo va nodo a nodo con las operaciones de forja-rs, salvo las redes de convoluciones en CPU ([bloques de canales](#convoluciones-en-bloques-de-canales-en-cpu)). Los 4 modelos coinciden con la referencia (error ≤ 3e-5) en `cpu`, `gpu:0` (Vulkan), `cuda:0` y en el resto de dispositivos de `tests/graph.rs`.
- **QNN trabaja en NHWC.** Cada imagen se guarda en la disposición en que se produce y se traspone solo donde un consumidor necesita la otra.
- **El emulador de QNN** rellena con ceros los bordes de `MaxPool`: forja-rs añade el relleno aparte con el menor `f32`. Tampoco tiene `Gelu` ni `Erf` en coma flotante: forja-rs los compone (`erf` con el polinomio 7.1.26 de Abramowitz y Stegun, error < 1,5e-7). Y rechaza al finalizar algunos grafos que admite por partes (un producto de dos activaciones que salen de `Exp` o `Sqrt`); entonces forja-rs parte el tramo en mitades hasta que compilan. `FORJA_GRAPH_LOG=1` muestra los rechazos.
- **OpenVINO en CPU** calcula en `bf16` si el procesador lo tiene (Zen 5 sí): error de 0,2 en resnet18. forja-rs le pide `f32`. En NPU y GPU usa su precisión por defecto.
- **Sin probar en hardware:** QNN solo en el emulador x86 (calcula en `f32`; el chip, en `fp16`) y OpenVINO solo con su plugin de CPU. La NPU de AMD sigue haciendo solo productos: para grafos enteros hacen falta programas del AI Engine para cada operación.

### Convoluciones en bloques de canales, en CPU

`Session` calcula los tramos de convoluciones con la imagen en bloques de canales, como onnxruntime (NCHWc): cada píxel de un bloque es un registro. El paso está en `src/graph/blocked.rs`, los núcleos en `src/backend/cpu_blocked.rs` y `cpu_blocked/kernels.rs`, y cada tipo de registro en `cpu_blocked/vectors.rs`.

| Instrucciones | Canales por bloque | Estado |
|---|---|---|
| AVX-512 | 16 | probado y medido (Zen 5) |
| AVX2 y FMA | 8 | probado y medido en el mismo Zen 5, con AVX-512 oculto |
| NEON (ARM de 64 bits) | 8 | los tests pasan en el emulador QEMU; **sin probar en un chip ni medir** |

`FORJA_BLOCKS` pone el máximo de canales por bloque: `8` prueba los de AVX2 donde hay AVX-512, y `0` los apaga.

- **Qué entra:** nodos seguidos de `Conv` (normal, por canales o por grupos, con pesos constantes y dos ejes), `Relu`, `Clip`, `LeakyRelu`, `Add` y `Mul` de imágenes iguales, `MaxPool`, `AveragePool`, `GlobalAveragePool`, y lo que solo elige canales: `Concat`, `Split` y la mezcla de ShuffleNet (`Reshape`, `Transpose`, `Reshape`). resnet18, squeezenet, mobilenetv2 y shufflenet van en un solo tramo, menos la capa final. `Session::describe()` los enumera.
- **Qué se gana:** los pesos se ordenan una vez, al crear la sesión. La imagen solo cambia de disposición al entrar y al salir. El sesgo, la suma de un atajo y la activación se hacen con los resultados aún en registros. La memoria intermedia es del paso, alineada a 64 bytes, y se guarda de una ejecución a otra: una por cada hilo que use la sesión a la vez.
- **Elegir canales no copia nada:** el resultado de `Concat`, `Split` o una mezcla es una lista de dónde está cada canal. Una convolución de paso 1 que mira todos los canales los lee de ahí; con pesos ya empaquetados, cuesta de un 1 a un 4 % más que si estuvieran juntos. Solo las demás operaciones (una convolución por canales, un pooling, una salida) los juntan antes, con permutaciones de registros. onnxruntime, en cambio, sale de los bloques en cada `Split` y cada mezcla.
- **Grupos de varios canales:** si varios caben en un bloque (de 2, 4, 8 o 16 canales de salida, y las entradas las dividen), van juntos en un registro y cada producto permuta la entrada. Si no, cada grupo es una convolución con sus propios bloques. Cuando esos bloques quedarían a menos de la mitad (grupos de 3, 5 o 6 canales con AVX-512), la convolución sigue como antes: ahí da lo mismo.
- **Los bordes van en vertical:** los píxeles a los que se les sale la ventana por un lado pierden la misma parte del núcleo que los de su columna, y se calculan de varios en varios hacia abajo. De uno en uno, la CPU esperaba a cada suma. Con 8 canales por bloque, 128 canales por pasada en lugar de 16 y los bordes así, una convolución de 512 canales en 7x7 va un 39 % más rápida.
- **Cuándo no:** si el tramo hace menos de 24 productos por cada valor que entra o sale, contando bloques enteros. Ahí cambiar la disposición cuesta más de lo que ahorra: una convolución suelta de 8 canales de 1x1 iba 8 veces más lenta.
- **Sin AVX2 ni NEON** (wasm, x86 antiguos), con `Session::node_by_node` y fuera de los grafos, todo sigue como antes. `Tensor` no conoce esta disposición.
- **Valores:** los mismos hasta 1e-6 del mayor en los modelos de [la comparativa](COMPARATIVA.md#modelos-onnx-enteros-contra-onnxruntime). `tests/blocked.rs` lo compara con el camino nodo a nodo, con tamaños impares, NaN e infinitos, y repite todo con bloques de 8 y sin bloques.
- **Al tocar los núcleos,** mirar `objdump`: un bucle con iteradores en lugar de índices mandó los registros a la pila y costó un 9 % en mobilenetv2 sin que fallara nada.

### Modelos escritos en forja-rs, como grafo

`Graph::capture` graba lo que calcula una función y devuelve el mismo `Graph` que sale de un ONNX, así que un modelo escrito con las capas de forja-rs también va entero a la NPU.

```rust
let d = Device::capture();              // calcula en la CPU y graba
let model = MyModel::new(&d);           // y aquí se cargan sus pesos
let g = Graph::capture(&[x], |x| vec![model.forward(&x[0])])?.optimized();
let s = Session::new(&g, &Device::open("qnn")?)?;
```

- **Qué queda fijo:** las formas de las entradas y todo lo que no depende de ellas (pesos, tablas, máscaras), que pasa a ser constante.
- **Qué da error**, en vez de un grafo que no es el modelo: leer valores calculados a mitad de camino (`item`, decidir según un resultado) y lo que no existe en ONNX (`erfc`, `atan2`, desplazamientos de bits y la mayoría de los gradientes).
- **Comprobado** (`tests/capture.rs`): un transformer y una red convolucional con `BatchNorm` salen como **un solo programa** en QNN (emulador x86) y en OpenVINO (plugin de CPU), y 34 operaciones sueltas dan lo mismo desde el grafo que directamente en todos los dispositivos. Sin probar en una NPU real por esta vía.
- **Los pesos en 16 bits o cuantizados** entran en el grafo ya convertidos a `f32`.
- **Las entradas** pueden ser de cualquier tipo de 8 bits o más que exista en ONNX. Dentro se calcula en `F32` e `I32`.

#### Guardarlos como ONNX

```rust
let g = Capture::new()
    .inputs(&["image"]).outputs(&["scores"])
    .weights(&model.params())           // los pesos conservan su nombre
    .any_batch()                        // el primer eje admite cualquier tamaño
    .run(&[x], |x| vec![model.forward(&x[0])])?;
g.save_onnx("model.onnx")?;
```

- **`any_batch`** graba el modelo con tres tamaños de lote. Lo que crece con el lote se calcula en el grafo a partir de la entrada. Si cambia otra cosa (una media sobre el lote, el número de operaciones), da error en vez de un modelo falso. Para ejecutarlo en forja-rs hay que pasar antes por `specialize`.
- **El resto de tamaños queda fijo.** Un LSTM se guarda desenrollado, para la longitud con que se grabó.
- **Pesos aparte:** si no caben en el archivo (ONNX acaba en 2 GiB) van a `model.onnx.data`. `save_onnx_with` elige el límite. Probado con límites pequeños, no con un modelo de más de 2 GiB.
- **Un ONNX leído se puede volver a guardar**, antes de `specialize`. Lo que forja-rs no lee tampoco lo guarda: texto, y secuencias como entrada o salida, dan error. Los pesos `F64` pierden las cifras que no caben en `f32`.
- **Comprobado** con onnx 1.24 y onnxruntime 1.32 en CPU (`examples/onnx_export` y `scripts/check_onnx_export.py`): una red de convoluciones, un transformer y un LSTM bidireccional de dos capas pasan `onnx.checker` y dan lo mismo con lotes de 1, 3 y 4, con error máximo de 4,5e-7. De los 2228 tests de operadores se guardan 2169: 1630 dan los mismos bits que el original, 1 difiere (pesos `F64`) y 538 no los ejecuta onnxruntime tampoco sin pasar por forja-rs. Leídos otra vez por forja-rs, no se pierde ninguno.

#### Operadores del programa

`Graph::set_operator("com.example.Swirl", |node, inputs| ...)` calcula con código propio un operador que forja-rs no tiene, o sustituye uno que sí tiene, también dentro de bucles y ramas. Se llama antes de `specialize`. Ninguna optimización ni motor de NPU toca esos nodos, y al guardar recuperan su nombre.

### Modelos ONNX en CPU y GPU

El importador (`src/graph/onnx.rs`) lee todos los operadores que importa `burn-onnx` y algunos más. Cada operador está en `src/graph/ops/`, compuesto con las operaciones de forja-rs, y los que ejecutan subgrafos o secuencias en `src/graph/control.rs`.

- **Subgrafos:** `If`, `Loop`, `Scan` y `SequenceMap` leen valores de fuera como entradas del nodo. Un `If` con condición constante se sustituye por su rama. Lo que depende de los datos (el número de cajas de un detector) no tiene forma fija y se resuelve al ejecutar.
- **Enteros:** los que se conocen en el host se calculan ahí, exactos en 64 bits: formas, índices y contadores no esperan a la GPU. En el dispositivo van en `i32`.
- **Secuencias y opcionales** como entrada o salida: `Session::run_items`.
- **Aleatorios:** misma distribución que onnxruntime, no los mismos números. Con `seed` se repiten.

| Modelo (model zoo) | Contiene | Error máximo en CPU | Valores hasta |
|---|---|---|---|
| ssd_mobilenet_v1_12 | 2 `Loop`, con 3 `If` y 90 `NonMaxSuppression` dentro | 3,4e-6 | 1 (75 en las clases, exactas) |
| tiny-yolov3-11 | supresión de cajas | 5,3e-4 | 903 |
| FasterRCNN-12 | 2426 nodos, `RoiAlign`, `NonMaxSuppression` | 1,2e-4 | 796 |
| MaskRCNN-12 | 3337 nodos | 1,2e-4 | 727 |
| bertsquad-12 | transformer | 1,3e-5 | 9 |
| gpt2-10 | transformer | 9,2e-5 | 238 |
| emotion-ferplus-8, shufflenet-v2-12, super-resolution-10 | convoluciones | 1,1e-5 | 14 |
| mobilenetv2-12-qdq | 8 bits | 0 | 15 |

La referencia es onnxruntime 1.32 sin optimizar el grafo, con una foto de COCO (`scripts/onnx_zoo_tests.py`). En esa foto tiny-yolov3 no pasa el umbral con ninguna caja, así que ahí la supresión se prueba vacía. `mobilenetv2-12-int8` no se importa: usa `com.microsoft.QLinearAdd`.

**Por qué no se genera código, como `burn-onnx`.** Un modelo generado se puede leer, editar y entrenar, y sirve sin `std`. Pero hay que compilar un crate por modelo, y no iría más rápido: el intérprete gasta 0,43 µs por nodo, 0,3 ms de los 1200 o más de CPU que cuesta BERT. Con el intérprete el modelo se elige al ejecutar, que es lo que necesitan los productos. Lo que se pierde es entrenar el modelo importado, y para eso basta con que `Session` admita gradientes ([PENDIENTE.md](PENDIENTE.md)).

**Precisión en Vulkan y OpenCL.** Estos modelos destaparon tres fallos de los sombreadores: `powf` daba NaN con bases negativas (GPT-2 entero salía NaN), `log` perdía cifras cerca de 1 y la división no redondeaba al más cercano, lo que movía los empates al cuantizar. OpenCL tenía el último. La corrección de la división en WGSL va en un `fma`: escrita como `q + r / y`, Mesa la reescribe como `(x + r) / y` y se pierde. `tests/behavior.rs` los comprueba en todos los dispositivos; en WebGL 2 la división aún no pasa.

### Google Coral (Edge TPU)

**Nunca se ha ejecutado en un Coral, ni ha pasado por el compilador de Google.** Está implementado y comprobado hasta donde se puede sin ellos.

Solo hace inferencia, en 8 bits y con modelos enteros. Una operación suelta con `coral:0` se calcula en la CPU.

```rust
let mut g = Graph::load_onnx("model.onnx")?.specialize(&[&[1, 3, 224, 224]])?.optimized();
g.calibrate(&muestras)?;                             // unas 100-200 entradas reales
let s = Session::new(&g, &Device::open("coral:0")?)?; // o "tflite", sin el chip
```

**Cómo llega un modelo al chip**

1. `Graph::calibrate` ejecuta el modelo en `f32` con las muestras y anota el rango de cada valor.
2. forja-rs escribe el modelo en 8 bits como archivo de TensorFlow Lite (`src/graph/tflite.rs`, sin dependencias).
3. `edgetpu_compiler` lo traduce. Es de Google, cerrado, y solo existe para Linux x86-64.
4. TensorFlow Lite lo ejecuta, con `libedgetpu` para hablar con el chip por USB o PCIe.

**Qué instalar**

- **`libedgetpu`:** el repositorio de Google está archivado. El fork [feranick/libedgetpu](https://github.com/feranick/libedgetpu/releases) publica paquetes para Linux, Windows y macOS.
- **`libtensorflowlite_c`:** Google no la publica compilada. Tiene que ser de **la misma versión de TensorFlow** que `libedgetpu`: comparten estructuras de C++. Para la 2.19.1:
  ```sh
  git clone --depth 1 --branch v2.19.1 https://github.com/tensorflow/tensorflow
  cmake -S tensorflow/tensorflow/lite/c -B build -DCMAKE_BUILD_TYPE=Release \
      -DTFLITE_C_BUILD_SHARED_LIBS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  cmake --build build -j
  ```
- **`edgetpu_compiler`:** el repositorio apt de la documentación de Coral ya no responde (diciembre de 2026). El binario sigue en [google-coral/edgetpu](https://github.com/google-coral/edgetpu/tree/master/compiler/x86_64).
- **Permisos en USB:** las reglas udev del paquete de `libedgetpu` y tu usuario en el grupo `plugdev`.

**Comprobarlo con un Coral**

```sh
cargo run --example devices                           # tiene que salir coral:0
FORJA_GRAPH_LOG=1 cargo run --release --example coral -- --mnist data/mnist
FORJA_TEST_DEVICES=coral:0 cargo test --test coral --test graph
```

El ejemplo compara el modelo en 8 bits con el de `f32` sobre MNIST. Con `tflite` da 98,93 % de acierto frente a 98,91 %, y el mismo dígito en el 99,98 % de 10 000 imágenes: el Coral debería dar casi lo mismo. `FORJA_GRAPH_LOG=1` muestra qué operaciones ha dejado el compilador en la CPU.

**En una Raspberry Pi**, donde no hay compilador: `--example coral -- --export m.tflite`, compila `m.tflite` en un PC y ejecuta el resultado con `--compiled m_edgetpu.tflite`. En tu código son `Graph::to_tflite` y `coral::Model`, que también abre los modelos ya compilados que publica Coral. En esos archivos las imágenes van en NHWC.

**Comprobado sin el chip**

| Modelo | Programas | Error en 8 bits con `tflite` | Error de onnxruntime en 8 bits |
|---|---|---|---|
| mnist-12 | 1 | 3,8 % | (no se pudo cuantizar) |
| squeezenet1.1-7 | 1 | 4,3 % | 4,2 % |
| resnet18-v1-7 | 1 | 10,3 % | 8,9 % |
| mobilenetv2-12 | 1 | 7,4 % | 7,4 % |

Es el error máximo respecto a la referencia en `f32`, relativo a su mayor valor, con una entrada aleatoria que es también la de calibración. onnxruntime, otro cuantizador con la misma calibración, se equivoca casi igual: es el error propio de los 8 bits. En `tests/coral.rs`, cada operación por separado queda a 4 pasos de cuantización o menos.

**A tener en cuenta**

- **Calibra con datos reales y variados.** Lo que se sale del rango visto se recorta. Con una sola imagen, el modelo de MNIST baja al 53 %.
- **Operaciones:** `Conv` (normal y por canales), `Gemm`, `MatMul` por una matriz constante, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `ReduceMean`, `Relu`, `Clip`, `Sigmoid`, `Tanh`, `HardSwish`, `Softmax`, `Add`, `Sub`, `Mul`, `Div` por una constante, `Max`, `Min`, `Concat`, `Reshape` y parientes, y `Transpose`. El resto (`Exp`, `LayerNormalization`, productos de dos activaciones, convolución con grupos) va a la CPU en `f32`.
- **`Softmax` y `Sigmoid` tienen pasos fijos de 1/256.** Con muchas clases parecidas, quédate con los valores de antes del `Softmax`.
- **Unos 8 MB de memoria interna.** Lo que no cabe se lee del PC en cada inferencia, y va más lento.
- **Lote de 1 y formas fijas.**

**Por qué así**

- **`libedgetpu` y no USB directo.** Ya hay drivers en Rust puro ([coral-usb](https://docs.rs/crate/coral-usb/latest), [cay](https://github.com/rayanht/cay)), pero son solo para USB y dicen estar probados en hardware que aquí no tenemos. `libedgetpu` cubre también PCIe y M.2. Si hiciera falta quitar las librerías de Google, el cambio se limita a `coral::Model`.
- **El compilador de Google y no uno propio.** [tinycoral](https://github.com/frederikrogalski/tinycoral) ha descifrado las instrucciones del chip y genera productos y convoluciones; seguir ese camino es un proyecto aparte.

**Hailo y otros:** forja-rs reconoce un Hailo en el bus PCIe y lo lista, sin poder usarlo. Su runtime (HailoRT) es libre, con API en C y encajaría en `graph::Engine` igual que el Coral. El problema es el compilador: cerrado, solo x86-64 y con registro en su web, así que no se puede automatizar ni probar aquí.

### AMD XDNA 2

- Trabaja en bloques de 512x512. Frente a 10 núcleos Zen 5 pierde con un bloque, empata con dos y gana desde cuatro: 1024x1024 en 1,9 ms, contra 2,6 ms en la CPU.
- Convive con otros programas, pero los frena: con la NPU ocupada, un servidor de embeddings pasó de 0,16 a 1,23 s por petición.
- El número de contextos es limitado. Con muchos programas abiertos, `CREATE_HWCTX` da `Invalid argument`.
- **Fallo al reanudar en Linux 7.0:** si `journalctl -k` muestra `aie2_hwctx_restart: Map host buf failed` y `Resume failed: -22`, el firmware rechazó volver a mapear la memoria del contexto antes de configurar el cálculo. En [el protocolo del controlador](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/aie2_msg_priv.h), `0x106` es `MAP_HOST_BUFFER` y `0x4000003` es `INVALID_PARAM`. El mensaje no identifica el parámetro ni el proceso responsable. Tras el fallo puede no abrirse `xdna` hasta reiniciar.
- Vaciar la caché antes de cada comando es obligatorio. Sin eso, 16 valores del resultado salen mal de vez en cuando. No sabemos qué escribe en esa línea; `tests/xdna_bursts.rs` lo vigila.
- No sirve para XDNA 1 (Phoenix, Hawk Point).

## Kernels propios

Un producto añade su kernel sin tocar forja-rs: `forja::custom::Kernel` lleva el mismo cálculo en las formas que tenga, y `Tensor::launch` usa la del dispositivo o devuelve `None` para que el producto componga la operación con las de forja-rs. `CustomOp` le añade el gradiente, `Tensor::custom` la mete en el grafo y `custom::register` la deja disponible por nombre. El ejemplo completo está en `examples/custom_kernel`.

| Forma | Dispositivos |
|---|---|
| Función de Rust | `cpu`, y las NPU, que calculan en la CPU todo lo que no son productos |
| WGSL | `gpu:N` (Vulkan, Metal, DX12) |
| C con las macros de `kernels.c` | `hip:N` y `opencl:N`, compilado al usarlo; `cuda:N` si encuentra NVRTC (`FORJA_NVRTC_LIB`) |
| PTX | `cuda:N` |

Las operaciones nuevas del trait `Backend` son variantes de `Unary` (`Sin`, `Cos`, `Erf`, `Erfc`, `Floor`), `Binary` (`Max`, `Min`, `Pow`, `Keep`) y `Reduce` (`Min`, `Prod`). `fold` recibe ahora ventanas de 1 a 3 ejes con dilatación (`Fold`), y `custom` es opcional. Los demás métodos opcionales están en la tabla siguiente: sin ellos se compone. Todo lo demás de la fase 2 (convoluciones de cualquier rango, pooling, normalizaciones, interpolación, índices, recurrentes, FFT) se compone con eso.

## Medir, errores y memoria

**Dónde se va el tiempo.** `profile::Profile` lo reparte por capa y por kernel, con sus gradientes. `examples/profile` lo hace con el CNN de MNIST y con un transformer.

```rust
let profile = Profile::new(&device).model(&model);
let (loss, report) = profile.run(|| step(&model))?;   // una vez, con marcas
println!("{report}");
let report = profile.measure(|| step(&model))?;       // además: sin marcas, y límites del dispositivo
report.save("antes.json")?;                           // y luego report.compare(&Report::load(..)?)
```

| Dispositivo | De dónde salen los tiempos |
|---|---|
| `cuda:N` | Eventos alrededor de cada kernel. Los lanzamientos se retienen de 64 en 64 para que corran seguidos: si no, el tiempo que la GPU espera al programa contaría como cálculo |
| `hip:N` | El reloj de la GPU, que un kernel mínimo apunta antes y después de cada uno. También se retienen de 64 en 64 |
| `opencl:N` | Los eventos de una segunda cola, que solo existe mientras se perfila |
| `gpu:N` | Marcas de tiempo de Vulkan, con un pase por kernel |
| `cpu` y las NPU | El reloj del programa, en cada operación del backend |

- **Por qué HIP no usa sus eventos:** `hipEventElapsedTime` da otra respuesta cada vez que se le pregunta por los mismos dos eventos, a veces negativa y a veces de varios milisegundos (`scripts/hip_event_clock.c` lo enseña sin forja-rs). Salían capas a 0,000 ms.
- **Otros hilos pueden usar la GPU mientras se perfila.** Nada se retiene mientras alguno espera a la GPU. Todo código nuevo del backend que pueda esperar (copiar, reservar, liberar, cargar un kernel, llamar a una biblioteca) empieza con `let _free = self.unheld();`: sin eso, los dos hilos se quedan parados para siempre. Un kernel suyo que caiga entre las marcas de uno del perfil sí cuenta en el tiempo de este. Lo que cuestan las propias marcas (2,7 µs en una RTX 5060 Ti) se mide al empezar y se resta; con otros hilos o programas en la GPU sale algo menor, y los kernels hasta unos 2 µs más largos.
- **La suma cuadra:** los kernels suman `busy`, y con `idle` (sin kernels) dan `wall`.
- **Precisión en CUDA:** contra `nsys`, en la misma ejecución de un transformer (15.000 kernels), la suma sale un 3 % corta. Con otros programas usando la GPU salió un 14 % y un 25 % larga: para medir en serio, la GPU sola. En los demás dispositivos no se ha comparado con otra herramienta. El 25 de diciembre de 2026, con la máquina muy cargada, 5 rondas dieron de un 8 % a un 24 % de más.
- **Kernels de menos de unos 5 µs en CUDA:** el tiempo de cada uno puede desviarse alrededor de 1 µs, porque las marcas añaden 2,6 µs y se restan. El error no crece con el kernel: con otros dos hilos usando la GPU, el mínimo de un producto de 64x64 (1,2 µs) salió entre 0,2 y 2,2 veces el medido a solas, y el de 256x256 (7 µs), entre 1,02 y 1,16. Un tiempo de 0 quiere decir «menos de lo que se puede medir» (RTX 5060 Ti, 1000 muestras de cada uno).
- **Con marcas el programa va más lento**, sobre todo en Vulkan. El tiempo bueno del total es `clean`.

**Errores.** Una operación que la GPU no puede hacer termina en `panic!`. Dentro de `forja::attempt` devuelve `Error::OutOfMemory` o `Error::Device`, y los tensores y el dispositivo se pueden seguir usando. Antes de rendirse, forja-rs suelta los buffers que guardaba y lo intenta otra vez. Los errores de forma siguen siendo `panic!`.

```rust
let y = loop {
    match attempt(|| model.forward(&batch(size))) {
        Err(Error::OutOfMemory(_)) if size > 1 => size /= 2,
        other => break other?,
    }
};
```

**Memoria.** `Device::memory_usage` da la usada, la guardada y el máximo. `Device::limit_memory` pone un tope y `Device::release_memory` devuelve al sistema la que no se usa. En OpenCL, forja-rs cuenta además contra el total de la tarjeta.

**OpenCL sin memoria.** El driver de NVIDIA no da memoria a un buffer al crearlo, sino al enviar el primer kernel que lo usa. Si no cabe, descarta ese kernel y los que iban en el mismo envío (en una traza, 43 kernels de seis hilos), pero `clEnqueueNDRangeKernel` ya había devuelto 0 y la lectura siguiente puede devolver 0 con valores falsos: solo lo dicen los eventos.

- **Arreglo:** forja-rs escribe una palabra en cada buffer nuevo, por una cola aparte (`OpenCl::commit`). Cuesta unos 5 µs, y solo cuando el pool no tiene uno que reutilizar. Si no hay sitio, falla quien lo pide, con `Error::OutOfMemory`. El mismo error da un kernel que no cabe, que el driver presenta como inexistente (-46) o como una compilación fallida sin mensaje.
- **Lo que no cubre:** si el driver descarta un envío por otra causa, forja-rs no lo ve. Pedir un evento por kernel lo diría, pero lanzar cuesta el doble (de 1,9 a 3,7 µs). Con la tarjeta llena no apareció ningún otro descarte.
- **Las demás API no tienen el hueco:** CUDA, HIP y Vulkan dan la memoria al reservarla. Probado con la tarjeta llena (RTX en CUDA y Vulkan, Radeon 880M en HIP): solo errores.

**Hardware.** `Device::physical` junta las API de una misma tarjeta (`gpu:0` y `cuda:0`) y `Device::telemetry` da uso, temperatura y vatios: NVIDIA con NVML; AMD y la CPU, en Linux. `cargo run --example devices` lo muestra todo.

### HIP: un solo ROCm

Puede haber dos versiones instaladas a la vez: en esta máquina, la 7.2.4 en `/opt/rocm/lib`, sin rocBLAS, y la 7.14 en `/opt/rocm/core/lib`, con rocBLAS y MIOpen. **No se pueden mezclar:** los kernels que trae la rocBLAS 7.14 no se lanzan con el HIP 7.2, y el proceso termina con SIGSEGV (visto con una matriz por vector en `f16`).

- **Todas las bibliotecas salen del mismo directorio:** HIP, hipRTC, rocBLAS, MIOpen y RCCL. Se elige entre `lib` y `core/lib` de `ROCM_PATH` (o `/opt/rocm`), y va primero el que tenga rocBLAS. `FORJA_HIP_LIB` fija el archivo de HIP, y con él el directorio de las demás.
- **`LD_LIBRARY_PATH`** puede llevar a HIP a un compilador de otra versión, y entonces falla la primera copia a la tarjeta («write returned error 1»). Por eso se cargan antes `libhsa-runtime64` y `libamd_comgr` del directorio elegido.
- **7.14 contra 7.2,** en 444 filas de `examples/ops` en la Radeon 880M: media 0,99 (una ronda). Las filas que salían peores y se repitieron en 6 rondas alternadas quedaron entre 0,92 y 1,05.
- **Logaritmo propio** (`native/hip_log.c`): el último bit del `logf` de ROCm 7.14 depende de lo que haya alrededor, y una operación daba otros bits sola que fusionada.

### HIP: abrirlo antes de crear hilos

**Abre `hip:N`, o llama a `Device::list`, antes de lanzar otros hilos.** Si no, el programa puede terminar con SIGSEGV en código que no tiene ningún error. Es raro: con `tests/tensor_ops`, 8 a la vez, 2 de 800 ejecuciones un día y 0 de 1500 otro.

- **Causa:** un fallo de ROCm (visto en 7.2.4 y en su rama `develop` del 24 de diciembre de 2026). La primera llamada a `hipInit` libera dos veces la misma página: `release_mmio`, en `libhsakmt/src/fmm.c`, llama a `munmap` y luego a `hsakmt_fmm_release`, que repite el `munmap`. Si entre las dos otro hilo recibe esa dirección, pierde la página.
- **Comprobarlo sin forja-rs:** `scripts/hip_init_race.c`. Cayeron 6 de 500 ejecuciones con `hipInit` a la vez que otros hilos, 0 de 500 sin llamarlo y 0 de 500 llamándolo antes. Repítelo al actualizar ROCm.
- **forja-rs no lo corrige:** ocurre dentro del runtime, y en sus fuentes no hay variable de entorno que lo quite. Solo quedaría cambiar en memoria la tabla de funciones de la librería de AMD, y eso se descartó. Está avisado en [ROCR-Runtime #360](https://github.com/ROCm/ROCR-Runtime/issues/360).
- **Al terminar el programa** el runtime repite el doble `munmap`. No se ha visto caer ninguno ahí.

### HIP: variables de entorno al arrancar

**Corregido en forja-rs, no hay que hacer nada.** La primera llamada a HIP podía terminar el programa con SIGSEGV en `getenv`, en cualquier otro hilo. Se vio dos veces en la suite, en tests distintos.

- **Causa:** `librocprofiler-register` añade cuatro variables `GLOG_*` con `setenv`. Con cada nombre nuevo, glibc puede mover la lista de variables y liberar la anterior, que otro hilo puede estar leyendo. Pasa en ROCm 7.2.4 y 7.14. AMD lo quitó después ([PR 11620](https://github.com/ROCm/rocm-systems/pull/11620)).
- **OpenCL de AMD, igual:** entra por `hsa_init` y llama a los mismos cuatro `setenv` (`rocm-opencl` 7.2.4 en la Radeon 880M: cayeron 41 de 50 aperturas antes del arreglo y 0 de 50 después).
- **Arreglo** (`native/variables.rs`): antes de llamar a ROCm, forja-rs publica una copia de la lista con esas cuatro variables y no libera la anterior. ROCm las encuentra puestas y no cambia nada. Sirve también si los hilos son del programa o de otra biblioteca.
- **Comprobarlo sin forja-rs:** `scripts/hip_env_race.c`. Con otros hilos en `getenv` cayeron 97 de 100 ejecuciones en 7.2.4 y 98 de 100 en 7.14; con las variables ya puestas, 0 de 100 en las dos. Desde glibc 2.41 `setenv` ya no libera la lista.
- **Las demás API no lo tienen:** en la suite entera, CUDA, OpenCL de NVIDIA, Vulkan y XDNA no cambian el entorno.
- **Lo que no cubre:** un programa que llama a HIP por su cuenta antes que forja-rs, y `ROCPROFILER_REGISTER_LOG_DIR` o `ROCPROFILER_REGISTER_vmodule`, que añaden otras variables.

### HIP: RCCL se abre con HIP

**Corregido en forja-rs, no hay que hacer nada.** Entrenar con varios procesos en `hip:N` cerraba el programa siempre.

- **Causa:** si RCCL se carga cuando HIP ya está en uso, formar un grupo termina en SIGSEGV dentro de `hipFuncGetAttributes`, en vez de devolver un error. Visto en ROCm 7.14 con la Radeon 880M. `scripts/rccl_late.c` lo enseña sin forja-rs: 18 de 18 cierres al abrirla tarde y 0 de 15 al abrirla antes.
- **Arreglo:** forja-rs la abre junto con HIP, antes de usarlo. Cuesta 3 ms y 9 MB.
- **Una tarjeta por proceso:** con dos procesos en la misma, RCCL se queda esperando para siempre. forja-rs compara la dirección de cada tarjeta y, si se repite, pasa los datos por la memoria del programa.
- **Lo que no cubre:** un programa que usa HIP por su cuenta antes que forja-rs.

### Vulkan: abrir dispositivos con el driver de NVIDIA

Dos fallos del driver 595.112.07, vistos con `scripts/vulkan_open_race.c`, un programa en C sin forja-rs ni `wgpu` que no envía ningún trabajo (RTX 5060 Ti, con otro programa ocupando 15 de 16 GB):

- **Se cuelga al descargarse.** Si un programa suelta su última instancia de Vulkan mientras termina un hilo, los dos se esperan para siempre: 6 de 7 pasadas con 4 hilos, y 0 de 21 con una instancia abierta todo el rato. forja-rs conserva la suya desde la primera vez que busca dispositivos. Un programa que abra Vulkan por su cuenta debería hacer lo mismo.
- **A veces pierde el dispositivo al abrirlo** (`VK_ERROR_DEVICE_LOST`, y `Xid 32` en el registro del sistema): 4 de 3780 aperturas, también con un solo hilo. forja-rs lo intenta hasta 3 veces.

### Vulkan por software (llvmpipe)

Ejecuta los hilos de un grupo por bloques, uno detrás de otro, así que enseña barreras que faltan y que las tarjetas disimulan. Así apareció una en los valores singulares de matrices pequeñas. Conviene pasarle la suite:

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json FORJA_TEST_DEVICES=gpu:0 cargo test --profile quick
```

Fallan 4 tests por cómo redondea (Mesa 25.2.8). Son diferencias en las últimas cifras. Los dos últimos venían del camino sin los shaders de ordenar, que desde el 29-12-2026 caben en su memoria; falta repetirlo:

| Test | Qué da |
|---|---|
| `long_and_unlikely_alignments` | 1800,0001 en vez de 1800 |
| `a_variance_that_is_nearly_right` | un gradiente con error de 9e-6: depende de un `fma` exacto, y llvmpipe redondea dos veces |
| `gradients_go_back_to_where_values_came_from` | sumas acumuladas distintas en la séptima cifra |
| `running_extremes_match_a_loop` | el otro cero cuando compiten 0 y -0 |

### WebGPU en Firefox con una tarjeta de NVIDIA

Firefox 162 en Linux deja de abrir dispositivos tras 25 en la misma página: «Not enough memory left», 4 de 4 veces, con una página sin forja-rs que destruye cada uno. Con la tarjeta de bajo consumo abre 40 de 40. Medido con 0,7 GB libres en la RTX. Una página debe abrir el dispositivo una vez y conservarlo. `scripts/web.py` avisa cuando el error es de este tipo. Los 343 tests pasan en Firefox, en unos 200 s.

### Kernels compilados en disco

HIP, OpenCL, Vulkan y DX12 compilan al arrancar. forja-rs guarda el resultado en `~/.cache/forja` y lo busca por fuente, opciones, tarjeta y versión del driver. `FORJA_CACHE_DIR` cambia el sitio, `FORJA_CACHE=0` lo apaga y `backend::cache::prune` borra lo que nadie usa.

- **Un fichero por programa compilado.** En Vulkan, uno por kernel (de 1,5 a 20 KB). Hasta el 25 de diciembre de 2026 Vulkan los juntaba todos en un fichero de más de 100 MB y lo reescribía con cada kernel nuevo: un solo test escribió 9,1 GB y tardó 92 s, contra 1,8 MB y 1,8 s ahora (RTX 5060 Ti, 1 ronda, máquina cargada).
- **Escribe un hilo aparte**, así que el cálculo no espera al disco. Lo que falte por escribir cuando el programa acaba se compila otra vez en el siguiente; `backend::cache::settle` espera a que esté todo.
- **Tope de 256 MiB** (`FORJA_CACHE_MB` lo cambia). Al pasarlo se borra lo que lleva más tiempo sin usarse. También se borran los `.part` de programas cortados, a los 10 minutos. Se mira cada 10 minutos entre todos los programas, así que el tope se puede pasar un rato.
- **llvmpipe no guarda nada:** su driver no entrega los kernels compilados.

Segundos hasta terminar el primer paso de MNIST, 3 rondas, con carga de 17 a 18:

| | Sin cachés | Solo la de forja-rs | Solo la del driver |
|---|---|---|---|
| `hip:0` | 9,6 a 13,8 | 0,5 a 0,7 | 0,10 a 0,16 |
| `opencl:0` (NVIDIA) | 10,3 a 10,7 | 5,0 a 6,6 | 0,3 a 0,8 |
| `gpu:0` (RTX, Vulkan) | 1,0 a 1,2 | 0,3 a 0,5 | 0,5 a 1,0 |
| `gpu:1` (Radeon, Vulkan) | 0,3 a 0,4 | 0,2 a 0,3 | 0,25 a 0,28 |

Los drivers ya tienen su propia caché: la de forja-rs sirve donde falta o se borra, como en un contenedor, y para llevar los kernels a otra máquina igual.

## Fusión automática

En CUDA, HIP, OpenCL y wgpu, las operaciones elemento a elemento no se ejecutan al llamarlas. Esperan a que alguien necesite el resultado y entonces toda la cadena corre en **un kernel generado** (`src/backend/fusion.rs`). La CPU, las NPU y WebGL ejecutan cada operación al llamarla, como antes.

| Entra en la cadena | Corta la cadena |
|---|---|
| aritmética, funciones, comparaciones, máscaras, `f32` ↔ `i32`, broadcasting, copias de vistas y una reducción al final | productos, convoluciones, softmax, kernels propios, índices, leer valores, 32 operaciones o quedarse sin buffers |

- **Da los mismos bits que sin fusión**, y `tests/fusion.rs` lo comprueba operación a operación y con cadenas al azar. Para eso el kernel impide que el compilador junte un producto y una suma con un solo redondeo. Excepción: `atan2`, `asinh` y `acosh` van sueltos en CUDA, porque NVRTC 12 (el del PTX de forja-rs) y el 13 los calculan distinto.
- **Un resultado que nadie lee no se calcula.** Si alguien guarda un valor intermedio, lo escribe el mismo kernel.
- **Cuándo se compila:** compilar un kernel cuesta desde 1 ms, si está en una caché de disco, hasta más de 1 s la primera vez en HIP. La cadena va suelta hasta que el tiempo perdido, estimado a la baja, iguala lo que tardó la última compilación. Un programa muy corto no compila nada.
- **Lo que cuesta mientras tanto:** aplazar una operación que luego va suelta son unos 0,2 µs. Hasta el primer kernel solo se aplaza una de cada cuatro ráfagas de 64 operaciones, así que un programa corto pierde poco: en redes pequeñas y 200 pasos, de nada a un 3 % en CUDA y hasta un 5 % en Vulkan, contando los primeros kernels que compila.
- **Por qué no en otro hilo:** los drivers de NVIDIA se desmontan al acabar el proceso sin esperar a ese hilo. Con la caché fría cayeron 27 de 90 programas cortos en OpenCL, y algunos dejaron kernels rotos en la caché de disco del driver.
- **Control:** `Device::set_fusion(Fusion::Off | On | Wait)` o `FORJA_FUSION=off|wait`. `Wait` compila cada kernel la primera vez, para pruebas y medidas. `Device::fusion_counts` dice cuánto se ha fusionado.
- **En CUDA necesita NVRTC** (`FORJA_NVRTC_LIB`). Sin él, todo va suelto.
- **Esperas y errores:** `Device::sync`, `Device::flush` y `forja::attempt` ejecutan antes lo pendiente cuyo resultado alguien conserva. Así un fallo de memoria sale en el `attempt` que pidió la operación, no al leerla después. Si una operación pendiente falla, se vuelve a intentar cuando alguien la lea.
- **En el perfilador** un kernel fusionado sale como `chain of N`, y su tiempo se reparte entre las capas según cuántas de las N operaciones pidió cada una.
- **Medir:** `examples/fusion` alterna las dos formas en el mismo proceso. [Tiempos](COMPARATIVA.md#fusión-automática).

**Elegir kernels midiendo en cada máquina (*autotune*) se descartó.** En 84 casos de producto con pesos empaquetados, las reglas fijas pierden un 1 % de media frente a la mejor opción en CUDA y en HIP. En Vulkan con la NVIDIA perdían un 14 %, siempre en el mismo sentido, y bastó corregir dos umbrales. En la Radeon por Vulkan, con otros procesos en marcha, la medida cambiaba de ganador al azar: guardarla habría fijado la opción mala.

## Operaciones en una pasada

Núcleos fusionados a mano. Son métodos opcionales de `Backend`: si uno devuelve `None` (o `false`), la operación se compone con las obligatorias. Las NPU usan los de la CPU, y WebGL no tiene ninguno de la segunda mitad de la tabla.

| Método | Qué junta | CPU | CUDA, HIP, OpenCL | WGSL |
|---|---|---|---|---|
| `matmul_packed` | desempaquetar los pesos y multiplicar | ✅ | ✅ | ✅ |
| `aggregate` | cualquier número por línea: sumas, extremos, producto, normas, varianza, `logsumexp`, posiciones, `any` y `all`, en el tipo guardado | ✅ | ✅ | ✅ |
| `norm_rows` | `layer_norm`, `rms_norm`, `softmax` y su logaritmo en `f16` y `bf16`, sin pasar por `f32`; `vector_normalize` (L2, último eje), también en `f32` | ✅ salvo `vector_normalize` | ✅ | ✅ |
| `softmax` | máximo, exponencial, suma y división | ✅ | ✅ | ✅ último eje |
| `concat` | dos rellenos y una suma | ✅ | | ✅ |
| `conv2d` | ventanas y producto | ✅ | ✅ | ✅ |
| `matmul_half`, `conv` | productos y convoluciones en `f16`, `bf16` o TF32 ([media precisión](#media-precisión-y-tf32)) | | CUDA con cuBLAS y cuDNN, HIP con rocBLAS | Vulkan con matrices cooperativas |
| `conv2d_input_grad`, `conv2d_weight_grad`, `max_pool2d`, `max_pool2d_grad`, `depthwise`, `normalize`, `lstm_cell` | ver el trait | ✅ | ✅ | ✅ |
| `convolve` | convolución con grupos, dilatación o pasos distintos, y sus gradientes, hasta 2 ejes | | ✅ | ✅ |
| `convolution` | cualquier convolución de 1 a 3 ejes con su relleno, y sus dos gradientes; la traspuesta es uno de ellos | | ✅ | |
| `resample` | ampliar o reducir una imagen por los dos ejes, media por ventanas y sus gradientes | ✅ | ✅ | ✅ |
| `normalize_scaled` | normalizar, escala y sesgo por canal | ✅ | ✅ | ✅ |
| `lstm` | una capa entera, con sus dos direcciones | | ✅ | ✅ |
| `write` | escribir filas en un buffer que ya existe | ✅ | ✅ | ✅ |
| `attention` | productos, escala, máscara causal y softmax; GQA, caché con hueco libre, `f32` o `f16` | ✅ | ✅ | ✅ |
| `attention_rows` y `write_rows` | lo mismo, y escribir en la caché, para una consulta de cada secuencia, cada una con sus propias filas | ✅ | ✅ | ✅ |
| `attention_step` | un paso de `attention_rows` desde los productos: sesgos, normas por cabeza, rotación y escribir en la caché | | ✅ | |
| `rms_norm` | cuadrado, media, raíz, división y escala | ✅ | ✅ | ✅ |
| `add_rms_norm` | la suma residual y la `rms_norm` que la lee; lo pide la fusión, no el modelo | | ✅ | |
| `upload_with` | subir lo que llega por trozos, como los pesos de un archivo, sin copias intermedias | | CUDA | |
| `matmul_packed_each` | hasta 3 productos de las mismas activaciones, como q, k y v | | CUDA y GPU con memoria propia | |
| `matmul_packed_swiglu` | los productos con dos matrices de pesos y el `swiglu` de ambos | | CUDA, más de 64 filas | |
| `rope` | recortes, cuatro productos, dos sumas y unión | ✅ | ✅ | ✅ |
| `swiglu` | sigmoide y dos productos | ✅ | ✅ | ✅ |
| `gated_delta` | por cada paso, siete operaciones: olvidar, leer con la clave, corregir y leer con la consulta | ✅ | ✅ | ✅ |
| `selective_scan` | exponencial, productos y `log2(n)` pasadas sobre tensores de `[n, canales, estado]` | ✅ | | |
| `curve` | hasta 25 pasadas: activaciones, trigonométricas inversas, hiperbólicas, redondeos, `log1p`, `expm1`, y cada una con su pendiente por el gradiente | ✅ | ✅ | ✅ |
| `halves` (`f16` y `bf16` elemento a elemento) | convertir a `f32`, calcular y convertir | ✅ | ✅ | ✅ |
| `pair` | `hypot`, `remainder`, `div_trunc`, `logaddexp`, `prelu` y `glu` | ✅ | ✅ | ✅ |
| `compare` | comparar, pasar a entero y empaquetar en `Bool` | ✅ | ✅ | ✅ |
| `choose` (`where_`, `masked_fill`) | dos máscaras, su contraria y la unión de bits | ✅ | ✅ | ✅ |
| `binary_into` | un tensor nuevo en `x + y`, `x - y`, `x * y` y `x / y` cuando el programa cede `x` y nadie más lo usa | ✅ | — | — |
| `argsort` | ordenar en la CPU | ✅ | ✅ | ✅ |
| `sort` (`sort`, `topk`, `median`) | claves, posiciones y volver a leer los valores; solo da los elementos pedidos | ✅ | ✅ | ✅ |
| `scan` (`cumsum`, `cumprod`, `logcumsumexp`) | `log2(n)` pasadas de recorte, relleno y suma | ✅ | ✅ | ✅ |
| `running_extreme` (`cummax`, `cummin`) | lo mismo, con las posiciones | ✅ | ✅ | ✅ |
| `number_runs` y `undo_sort` (`unique`) | leer en la CPU la línea ordenada y numerar los distintos | ✅ | ✅ | ✅ |
| `arg_extreme` (`argmax_axis`, `argmin_axis`) | máximo, comparaciones y otro máximo sobre las posiciones | ✅ | ✅ | ✅ |
| `group` y `reduce_groups`, `last_writer` | leer los índices en la CPU para combinar o escribir filas | | ✅ | ✅ |

- **Una matriz por ella misma traspuesta** (`x.matmul_transposed(&x, ..)`, la covarianza): las GPU calculan los bloques de la diagonal hacia abajo y escriben cada uno también en su sitio simétrico.
  - Se reconoce porque los dos operandos son el mismo buffer. Una copia de la matriz usa el producto normal.
  - `halves_pay` pone el límite: desde 1024 filas y 512 columnas. Con 768 por 512 tardaba un tercio más que cuBLAS en la RTX 5060 Ti. Falta medirlo en la Radeon.
- **`matmul_packed` en CUDA, HIP y OpenCL** (`src/backend/native/packed.c`): cada peso se lee y se abre una vez para hasta 16 filas de activaciones. Hay un programa por formato y número de filas (1, 4, 8 o 16), y solo se carga al usarlo.
  - **Lo que decide la velocidad** es cuántas líneas de caché toca cada lectura. Los hilos que corren juntos se reparten el mismo tramo de 32 pesos en vez de leer un tramo cada uno.
  - **Con una sola fila en GPU integradas** se usa el recorrido contrario, un tramo por hilo: en la Radeon 880M genera de un 11 a un 14 % más rápido.
  - **Cuándo se abren los pesos a `f32`:** desde 129 filas de activaciones en CUDA (49 en `f16` y `bf16`) y desde 33 en OpenCL y en GPU integradas. Son límites de compromiso: en CUDA, `Q8_0` aún gana con 192 filas y `Q4_K` ya pierde hacia 128.
- **En las NVIDIA con tensor cores** (`src/backend/native/stream.c`; las demás GPU siguen con `packed.c`):
  - **Lecturas adelantadas:** cada hilo pide los pesos siguientes antes de multiplicar los que ya tiene, y lee una sola vez la cabecera de cada bloque.
  - **Con una fila** multiplica en `f32`.
  - **`Q8_0` con filas de 4096 o más y hasta 4 de activaciones:** cada hilo lee un bloque entero, en vez de 4 bytes de muchos. Así se piden seguidos 1088 bytes de la misma fila, y la lectura llega a 400-415 GB/s de los 448 de la tarjeta.
  - **Con más filas** pasa cada activación a un entero de 24 bits, relativo al mayor valor de su fila, y lo corta en tres bytes. Los tensor cores multiplican bytes con signo sin redondear, cuatro veces más por ciclo que en `f16`. No es media precisión: el error frente a `f64` es del orden del de un producto en `f32`, y `large_products_keep_the_precision_of_f32` lo comprueba con todos los formatos. Los bits sí cambian. Una fila con un infinito o un NaN da NaN entera.
  - **Con más de 64 filas** (leer un prompt) cada grupo hace una tesela de 128 filas de activaciones por 128 de pesos (`TILES`). Los datos pasan por la memoria del grupo, y cada *warp* avisa de hasta dónde ha llegado en vez de parar a todos con una barrera. Las activaciones van con 23 bits, para que las sumas quepan en 32. Las teselas que sobran al repartir entre los núcleos se dividen, para no dejar núcleos parados. `Q2_K` no cabe y sigue como antes.
  - **Con TF32 encendido** (`Device::set_tf32`, apagado por defecto) esas teselas (`ROUNDED`) dejan fuera el tercer byte. Los bytes llevan signo, así que quitarlo redondea: cada activación se aparta como mucho 1/32638 de la mayor de su fila, y una fila con un valor enorme pierde más en los pequeños. Con 64 filas o menos no cambia nada. Solo en CUDA; en Vulkan, TF32 usa las matrices cooperativas.
  - **La atención de un prompt** (`prompt.c`) son dos lanzamientos: `prompt_rows` prepara las filas y escribe la caché, y `attend_prompt` hace el resto con los tensor cores. Solo con caché `f16`, cabezas de 64 o 128 valores y 8 consultas o más. Cada valor `f32` va como suma de dos `f16`; el error frente a `f64` es el de las operaciones sueltas (`prompts_keep_their_digits`).
  - **Los pesos no se abren a `f32`** con ningún número de filas: los tensor cores los multiplican más rápido como están.
  - **Los tres bytes se guardan** mientras el buffer de las activaciones no cambie: q, k y v usan las mismas.
  - **Matrices pequeñas** (menos de un millón de pesos hasta 16 filas; con más filas, el límite baja en proporción): siguen en `packed.c`, porque cortar las activaciones cuesta unos 3 µs.
- **Reducciones** (`src/backend/aggregate.rs`, `native/aggregate.c`, `gpu/aggregate.rs`, `cpu_aggregate.rs`): una pasada que lee `f32`, `f16`, `bf16`, `i32` o `Bool` como están guardados. Cada hilo reúne un estado y los estados se juntan en cualquier orden, así que una línea larga se parte y otro lanzamiento junta las partes.
  - **Los hilos vecinos leen palabras vecinas.** Antes cada uno sumaba 64 elementos seguidos, y los de un grupo leían a la vez de 64 líneas de caché distintas: en la Radeon 880M, unas 25 veces más lento.
  - **Un kernel por estadística, tipo y sentido**, para no decidir nada dentro del bucle. El precio es compilar más: la primera reducción de cada clase cuesta más que antes, sobre todo en HIP. Después salen de la [caché de disco](#kernels-compilados-en-disco).
  - **Con fusión, los mismos bits:** la cadena que acaba en una reducción usa ese mismo kernel, que calcula los elementos en vez de leerlos.
  - **Una estadística nueva** es una variante de `Statistic`, al final, y su `add`, `join` y `finish` en C, WGSL y Rust. Los kernels la conocen por su posición.
  - **Columnas (un eje que no es el último):** cada hilo recorre un trozo de 256, 128 o 64 elementos, el mayor que deje 65536 hilos (`COLUMN`, `ITEMS`), y pide ocho valores antes de usar el primero.
  - **En la CPU, un hilo por núcleo** si lo que se lee no cabe en las cachés (`read_chunks`, desde 8 M de palabras): ahí solo cuenta la memoria. `logsumexp` y las normas de potencia siguen con dos. Todas las líneas largas van en un solo bucle, y las sumas de `f16` y `bf16`, en registros AVX-512 sin abrirlas antes en memoria.
- **Normas por filas en GPU: cada fila se lee una vez.** Los hilos de un equipo guardan su parte en registros para las dos o tres pasadas que necesita la cuenta. Leerla de nuevo costaba entre un 6 y un 49 % en la Radeon 880M. En WGSL lo hace `gpu/norms.rs`, también en `f32`; en CUDA, HIP y OpenCL, `norm_apply`, `rms_norm` y `softmax_rows` para `f32` y `norms.c` para los demás tipos.
  - **Grupos largos** (`group_norm`, `instance_norm`): la media y la varianza salen de una sola lectura con `aggregate`, y otra pasada normaliza. Son dos lecturas y una escritura; antes, tres lecturas.
- **`BatchNorm` entrenando** lee los datos una vez para la media y la varianza, y junta después las de cada imagen. Con menos de 16 posiciones por canal usa la composición.
- **Lógica de `Bool`** (`src/backend/flags.rs`): `&`, `|`, `^` y `!` van por palabras de cuatro elementos; `is_nan`, `is_inf`, `is_finite` e `is_close` miran los bits en una pasada.
- **`curve` y `pair`:** las fórmulas están una sola vez, en `src/backend/curve.rs`, para CUDA, HIP, OpenCL, WGSL y los kernels fusionados. La CPU tiene las suyas en `cpu_curve.rs`, sin saltos, para que se calculen 16 números a la vez. Una función nueva es una línea en la tabla, una rama en la CPU y un caso en `tests/curves.rs`. Hay que regenerar `curves.ptx`.
  - **Logaritmos en HIP:** los de ROCm calculan con el doble de cifras, y en la Radeon 880M tardaban más que su memoria. `log1p`, `asinh`, `acosh` y `atanh` usan allí las fórmulas de la CPU.
  - **Potencias en HIP:** el `powf` de ROCm 7.2.4 también tardaba más que la memoria (16,8 M de valores: 2,48 ms; PyTorch, que trae ROCm 7.13, 1,98). `native/hip_pow.c` lo sustituye en todo programa que eleva a una potencia: 2,00 ms, y un error máximo de 1,08 ulp contra 1,33.
- **Activaciones de varios tensores** (`src/backend/activations.rs`, `native/activations.c`, `cpu_activations.rs`): una pasada para `quiet_softmax`, `softmin`, `clamp` con tensores de un número, y los gradientes de `prelu`, `logaddexp`, `glu`, `clamp` y `softmax` por cualquier eje. Van por `Backend::custom`, sin métodos nuevos en el trait. Los repartos entre dispositivos las componen.
  - **`f16` y `bf16`:** los mismos kernels, con el tipo y el número de elementos en los dos últimos parámetros. Cada elemento se ensancha, se calcula en `f32` y se redondea una vez: los bits de convertir, calcular y convertir, en una pasada. También la ida de `prelu`, `logaddexp` y `glu` (`act_two`, `act_glu`), que en `f32` hace `Backend::pair`. La CPU lo hace por bloques que caben en la primera caché; ensanchar el tensor entero era más lento que convertir. El gradiente de un softmax usa la salida ya redondeada, como PyTorch en `half`, así que no da los bits de la composición. El de los pesos de `prelu` y los que suman sobre ejes repetidos de `logaddexp` se suman en `f32`.
  - **Sin una pasada en 16 bits:** en WGSL un hilo escribe palabras enteras, así que las líneas solo van en una pasada si son filas de longitud par. En la CPU, los bloques de más de 65536 elementos de líneas que no son filas: un bloque es de un hilo, y `softmin` de 4096x1024 por el primer eje tardaba 5,5 ms en vez de 3,6. Ambos se convierten a `f32`. Además, la ida de `softmin` en 16 bits por Vulkan niega y luego hace `softmax`, que allí es más rápida que este shader (0,078 ms frente a 0,088 con 4096x1024 en `bf16`); su vuelta sí va en una pasada.
  - **`softmin`** es el softmax de `-x` en el mismo kernel, y su gradiente también (`act_rows_slope` por filas en GPU): antes negaba y luego hacía `softmax`.
  - **`softmax` y `quiet_softmax` por un eje que no es el último:** en GPU, una pasada solo con líneas de hasta 256 valores (`TALL` en `src/tensor/activate.rs`). Cada hilo recorre una línea entera, y con pocas líneas largas la GPU queda casi vacía: el gradiente de 4096x1024 por el primer eje tardaba 1,54 ms en una pasada y 0,31 compuesto, en la RTX 5060 Ti por CUDA.
  - **En `F64`** las calcula la CPU, igual que las curvas (`cpu_wide_curve.rs`); también `glu` y `softmin`. `softmax` sigue compuesta de ida.
  - **Sin probar en HIP ni en la Radeon.**
- **`halves`:** operaciones elemento a elemento sobre `f16` y `bf16` sin convertir antes el tensor: se abre cada valor, se calcula en `f32` y se redondea una vez. Da los mismos bits que convertir, calcular y convertir, que eran tres o cuatro pasadas. Cubre las funciones de un tensor y, entre dos de la misma forma, suma, resta, producto, cociente, máximo y mínimo. Con otras formas o en WebGL se sigue convirtiendo. Con gradiente también van en una pasada las curvas y las funciones cuya derivada sale de la entrada en otra; las demás se convierten. Cada hilo hace dos elementos: con uno, la RTX 5060 Ti tardaba 0,27 ms en vez de 0,20 en `gelu`. Los kernels están en `src/backend/halves.rs`, y hay que regenerar `halves.ptx`.
- **Mover elementos de 8 y 16 bits** (`src/backend/movement.rs`, `native/movement.c`): vistas, transposiciones, `flip`, uniones y entradas de un eje mueven `f16`, `bf16`, `Bool` y enteros cortos tal como están guardados. Antes se convertían a 32 bits, se movían y se volvían a convertir.
  - **Una transposición** gira cuadrados de 2x2 o 4x4 elementos, así que cada palabra se lee y se escribe una vez. Pide líneas de palabras enteras; si no, va elemento a elemento.
  - **La función que sigue a una transposición** de `f16` o `bf16` se calcula en el mismo kernel, con la fusión activada (`halves_turned`). Girar solo ya tarda casi lo que una copia: la segunda pasada era lo que sobraba.
  - **Medida orientativa** en la RTX 5060 Ti por CUDA, con otros programas en marcha: unir, de 1,75 a 0,35 ms; transponer y sumar, de 1,24 a 0,27. En la Radeon 880M, transponer `f16` y sumar con fusión tarda 3,96 ms por HIP y 3,20 por Vulkan, frente a 4,96 en PyTorch. `tests/movement.rs` comprueba también `bf16` en las dos API.
- **Copias de dos en dos palabras en Vulkan** (`src/backend/gpu/pairs.rs`): `take_axis` (también una tabla de embeddings), los bordes de `pad_mode`, `slice_assign` y `unfold` de paso 1 escriben dos palabras por hilo cuando las filas tienen longitud y principio pares; si no, van palabra a palabra. En `unfold`, el principio de la ventana puede ser impar.
  - **Kernel y envío en la RTX 5060 Ti**, con un programa mínimo de wgpu, medida orientativa, antes y ahora en ms: `embedding` 0,413 y 0,368; `slice_assign` 0,463 y 0,372; bordes 0,42 y 0,376; `unfold` de dos imágenes 0,96 y 0,66. La Radeon 880M tarda lo mismo de las dos formas.
  - **La operación entera en la RTX**, por turnos con PyTorch, antes, ahora y PyTorch en ms: `slice_assign` 0,450, 0,373 y 0,427; `pad` reflejado 0,402, 0,377 y 0,367, con el borde 0,403, 0,375 y 0,362, circular 0,405, 0,377 y 0,375; `unfold` de dos imágenes 0,947, 0,660 y 0,850. `embedding` queda en 0,378 frente a 0,358. `cat` va de cuatro en cuatro palabras si las filas lo permiten: gana hasta un 5 %.
  - **No sirve para todo:** `triu` tarda igual, y repetir una fila (`expand`) va mejor palabra a palabra.
  - **En CUDA, HIP y OpenCL** `move_select` ya copiaba así, pero arrancaba también la mitad de hilos que no hacía nada. Sin ellos, `embedding` baja de 0,378 a 0,354 ms en CUDA y de 0,381 a 0,355 en OpenCL (medida orientativa).
  - **Lo que no llega a PyTorch en la RTX, y por qué.** Mejor de cuatro rondas con `--final`, ms:

    | Fila | PyTorch | CUDA, total y kernel | Vulkan, total y kernel | Razón |
    |---|---|---|---|---|
    | un solo número | 0,009 | 0,007 y 0,000 | 0,023 y 0,002 | 2,58 |
    | `eye` 4096 | 0,163 | 0,158 y 0,141 | 0,179 y 0,152 | 1,10 |
    | `meshgrid` 4096 | 0,163 | 0,163 y 0,145 | 0,186 y 0,151 | 1,14 |
    | `select` del eje central | 0,184 | 0,178 y 0,160 | 0,197 y 0,171 | 1,07 |
    | `select` del último eje | 0,200 | 0,191 y 0,182 | 0,231 y 0,205 | 1,16 |
    | corte de paso 2 | 0,100 | 0,096 y 0,090 | 0,123 y 0,115 | 1,23 |
    | `triu`, `tril` | 0,274 | 0,267 y 0,254 | 0,296 y 0,269 | 1,08 |
    | `split` y sumar | 0,100 | 0,094 y 0,088 | 0,126 y 0,119 | 1,26 |
    | `expand` | 0,165 | 0,170 y 0,150 | 0,196 y 0,165 | 1,19 |
    | `narrow` | 0,282 | 0,278 y 0,260 | 0,299 y 0,263 | 1,06 |
    | `diagonal` | 0,012 | 0,009 y 0,000 | 0,025 y 0,002 | 2,05 |
    | mayor que | 0,350 | 0,340 y 0,344 | 0,372 y 0,349 | 1,06 |

    En casi todas el kernel ya tarda menos que PyTorch entero, y lo que falta es enviar y esperar (0,02-0,04 ms). En `split`, el paso 2 y el último eje, el kernel también es más lento que el de CUDA. Un programa mínimo de wgpu con 12, 9 y 6 formas de cada uno (de una, dos y cuatro palabras, grupos de 64, 128 y 256) tampoco baja de 0,120, 0,127 y 0,218.
  - **`diagonal` en la Radeon por Vulkan** (0,077 frente a 0,058): operar sobre un número y leerlo ya cuesta 0,039, y en HIP 0,009. El kernel tarda 0,038, menos que el de HIP (0,053).
- **`mask_scatter` en la CPU** (`replaced` en `src/tensor/direct.rs`): cuenta cada parte de la máscara, y cada hilo escribe la suya sabiendo por qué valor empieza. Antes hacía una lista de posiciones y escribía una a una con un solo hilo: 16,8 millones de elementos pasan de 64,7 a 7,4 ms (PyTorch, 59). También es el gradiente de `mask_select`.
- **Resultados de una máscara en la CPU** (`nonzero`, `argwhere`, `mask_select`): toman memoria ya usada con `cpu::scratch_near`, que acepta un buffer hasta un octavo más largo, porque el número de aciertos casi nunca se repite. Pedirla al sistema tardaba más que buscar: glibc no guarda bloques de más de 32 MiB. `argwhere` escribe las filas de una pasada con todos los hilos (8 millones de aciertos en tres ejes: de 100 a 8 ms).
- **Filas cortas en la CPU** (`strip` en `src/backend/cpu.rs`): las operaciones entre dos tensores usan los registros más anchos en tramos de menos de 1024 elementos. En los tramos largos de tensores grandes tardaban un 6 % más, así que siguen como estaban.
- **Subir datos en Vulkan** (`src/backend/gpu/upload.rs`): desde 2 MiB van por partes de 4 MiB, en 8 buffers mapeados que se reutilizan. Crear 64 MiB en el programa, subirlos y leer un número pasa de 36 a 15,5 ms en la RTX 5060 Ti y de 13,6 a 8,2 en la Radeon 880M (medidas orientativas). La copia a la memoria mapeada en la RTX va a 5,4 GB/s con 1 hilo o con 16, así que no la limita la CPU. En navegadores sigue el camino anterior.
- **Lo mínimo que cuesta una operación en Vulkan:** con wgpu a secas, un kernel de 4096 valores y leer un número son 0,031 ms en la RTX 5060 Ti. PyTorch hace `diagonal` por CUDA en 0,014, así que las filas tan pequeñas no pueden igualarlo.
- **Leer una parte de un resultado no lanza ningún kernel.** Un trozo seguido (`y.narrow(0, 5, 3)`, `y.reshape(..).narrow(..)`) no se copia hasta que hace falta, también con la fusión en su modo normal. `item` y `to_vec` leen esas palabras directamente (`Backend::download_part`) y `cat` las une desde donde están. Con `FORJA_FUSION=off` se copia, como antes. A cambio, ese trozo mantiene viva la memoria del resultado entero mientras nadie lo use, igual que una vista de PyTorch.
- **Pérdidas que devuelven un número** (`paired_sum`, `paired_margin`): cada grupo de 256 hilos suma lo suyo antes de escribir. Con hasta 8192 valores basta un lanzamiento; con más, dos en vez de tres. Medida orientativa en la RTX 5060 Ti por CUDA: `margin_ranking`, de 24 a 10 µs; `multi_margin`, de 32 a 26. En `multi_margin` y su gradiente un grupo lleva filas enteras, y lee una sola vez lo que vale para toda la fila: el gradiente baja de 0,084 a 0,059 ms en la RTX por CUDA. Cada hilo toma 8 valores de la fila en una GPU integrada y 16 en las demás. En la Radeon 880M ya manda la memoria: leer y escribir 16,8 MB tarda 0,52 ms (64 GB/s) de cinco maneras distintas. En Vulkan, `multi_margin`, su gradiente y `cross_entropy` leen y escriben cuatro valores a la vez (`gpu/spots.rs`, `class_rows_fours.wgsl`) si el número de clases es múltiplo de 4, y el gradiente de `nll` borra primero y escribe después un valor por fila: en la RTX, de 0,092 a 0,058 ms.
- **Productos pequeños en un lanzamiento** (`small_product.rs`, `native/small_product.c`): el kernel de las matrices grandes parte el eje interior y suma las partes en un segundo lanzamiento, que en `64x256` por `256x256` es la mitad del tiempo. Este hace teselas de 16x16 y cada grupo suma las suyas. Se usa en CUDA, OpenCL y Vulkan, en tarjetas con memoria propia, si filas y columnas son múltiplos de 16, el eje interior va de 32 a 512 y no hay más de 2^22 multiplicaciones: desde `256x256` pierde. Medida orientativa en la RTX 5060 Ti, por producto, antes y ahora: CUDA 8,3 y 4,6 µs (PyTorch, 7,0); Vulkan 9,8 y 6,5; OpenCL 9,1 y 6,0. Las GPU integradas siguen con el otro, sin medir.
- **Vulkan, operaciones pequeñas:** los *bind groups* que se piden dos veces se guardan mientras existan sus buffers (`gpu/groups.rs`; guardarlos todos salía más caro que crearlos en los pasos de un optimizador, que cambian de parámetros); las reducciones de una línea de más de 2048 elementos usan grupos de 256 hilos en vez de 64; y una fila contra una matriz (`imagen + [n]`, `einsum i,j->ij`) va de cuatro en cuatro (`Of::Row`) si `n` es múltiplo de 4. Sin probar en la Radeon 880M, que estaba colgada.
- **División de enteros** (`Binary::Quotient` y `Binary::Modulo`, solo `i32`): una pasada. En la CPU va por `f64`, que ahí es exacto, porque ningún procesador divide enteros en vectores. Dividir por 0 da 0 en todos los dispositivos.
- **`layer_norm` con gradientes:** una pasada de ida y otra de vuelta (`norm_grad`, en `native/class_rows.c`, `gpu/norm_grad.wgsl` y `cpu_class_rows.rs`). Compuesto eran tres y unas doce. El kernel lee la entrada, el gradiente y la escala, y calcula la media y la desviación de cada fila. La escala, si se entrena, cuesta dos pasadas más. Tras un cambio hay que regenerar `sequences.ptx`.
- **Un número por canal en Vulkan** (`prelu`, `imagen + sesgo`): también va de cuatro en cuatro elementos si lo que hay detrás del eje es múltiplo de 4 (`Of::Each`, `gpu/dense.rs`). `prelu` baja de 0,49 a 0,40 ms en la RTX 5060 Ti; en la Radeon 880M no cambia.
- **Esperar a la GPU en Vulkan:** se mira sin parar durante 5 ms y solo después se duerme. Despertar cuesta unos 0,1 ms, y una operación sobre 16,8 millones de valores dura 0,4 en la RTX 5060 Ti.
- **Seno en Vulkan:** es el del driver. WGSL solo lo garantiza entre -π y π: la Radeon 880M da 0 para `sin(1e10)`.
- **`write`** es la única operación que cambia un buffer. Solo lo hace si nadie más lo tiene: si no, devuelve `false` y `KvCache` crea otro. Así los tensores siguen siendo inmutables para quien los usa.
- **`attention_rows` y `write_rows`** son para generar varias secuencias a la vez (`nn::KvPool`). Las cachés de todas comparten dos tensores por capa y cada una ocupa un tramo de filas, que crece a la mitad más cuando se llena. Un paso son los mismos lanzamientos con 16 secuencias que con una. La ventana deslizante va dentro; el tope de puntuaciones y WebGL usan la composición.
- **Caché en `Q8_0`** (`KvCache::with_dtype(DType::Q8_0)`): bloques de 32 valores a lo largo de cada cabeza, 34 bytes. Las filas se escriben en su sitio y se copian por palabras, así que la cabeza tiene que ser múltiplo de 64 valores; si no, falla con un mensaje. El kernel de atención abre cada fila según la lee, en la CPU, en WGSL y en C (`Backend::attends_blocks`), y el dispositivo redondea él los valores nuevos (`flag_to_blocks` en `backend/flags.rs`, con los bytes de la CPU). Con 8 posiciones nuevas o más, como con `F16`, la capa se abre entera en la GPU mientras se calcula. En un dispositivo remoto o repartido, siempre. Probado en CPU y en Vulkan por software (llvmpipe); sin probar ni medir en una GPU real. En CUDA, HIP y OpenCL solo se ha comprobado que el kernel compila y que sus funciones abren y redondean bien: PoCL, el OpenCL de CPU, falla también con los kernels de atención en `F32`. `KvCache::narrow` y `KvCache::cat` cortan y juntan cachés sin volver a redondear.
- **Pocos lanzamientos por paso** (`src/backend/native/decoder.c`, `joined.c`, `early.rs`). Cada lanzamiento cuesta alrededor de 1 µs aunque no haga casi nada. Una capa de Qwen2.5 pasa de 22-26 a 8, con los mismos bits:
  - **`nn::Projected`** con `KvCache::attention_of` o `KvPool::attention_of` da a la GPU todo lo que va de los productos a la atención. Donde no hay kernel, se compone.
  - **`Tensor::matmul_t_each`** e `io::Weight::products` multiplican varios pesos por las mismas activaciones. Una matriz pequeña ocupa pocos grupos y deja libre casi toda la GPU; juntas la llenan. Los kernels son los de `packed.c`. Los que faltan en `joined.ptx` se compilan si hay NVRTC; si no, van uno a uno.
  - **Los resultados grandes viajan mientras se calculan,** solo en CUDA. Un producto de 512 KiB o más se lanza en 8 partes, y al leerlo cada parte se copia en cuanto termina. Con 16 textos, los logits son 9,7 MB por paso.
  - **`tests/launches.rs`** falla si una capa vuelve a lanzar de más.
- **`attention`** tiene dos caminos en GPU. Con pocas consultas (menos de 8 por cabeza en CUDA, HIP y OpenCL; menos de 32 en WGSL), un grupo de trabajo por consulta. Con más, dos productos de matrices que leen la caché donde está y un softmax entre ellos. En WGSL, si las puntuaciones no caben en un búfer (2 GiB en la Radeon 880M), se hacen por grupos de consultas; con máscara causal todavía no. En `f16` y `bf16`, en CUDA, HIP y OpenCL, las puntuaciones se calculan de 1 GiB en 1 GiB: por cabezas, o por consultas de una sola.
- **`softmax` en CPU con AVX-512** (`src/backend/cpu_softmax.rs`; sin él, el mismo cálculo vectorizado por el compilador): las filas de hasta 16 valores caben en un registro y no pasan por memoria, y el resto de las demás se hace con máscaras en vez de valor a valor, que con 10 clases era la fila entera (5 veces más lento). Desde 5·2²⁰ valores el resultado se escribe sin pasar por la caché, juntando el final de cada fila con el principio de la siguiente para no dejar líneas a medias: lo leído y lo escrito ya no caben en ella, y escribir por la vía normal trae antes de memoria cada línea que se va a pisar. Con 16 millones de valores tarda 1,9 ms en vez de 2,9.
- **Acumulados** (`native/order.c`, `gpu/order_shaders.rs`, `cpu_scan.rs`). En GPU cada grupo toma 16 elementos por hilo de una línea, y las líneas cortas comparten grupo. Las largas necesitan el total de lo anterior:
  - **En una pasada**, donde los grupos arrancan en orden y siguen mientras otros los esperan: CUDA, y Vulkan en NVIDIA y AMD. Cada parte publica su total y suma los de las 31 anteriores siempre en el mismo orden, así que el resultado no cambia de una vez a otra. Ninguna API lo promete, aunque los programas de ordenación más usados cuentan con ello.
  - **En dos pasadas** en HIP, OpenCL y el resto: los totales de cada parte, su acumulado y otra vuelta.
- **Ordenar.** Hasta 1024 elementos por línea, mezclas en la memoria del grupo. Si se piden pocos de una línea larga (hasta 512), primero los mejores de cada bloque de 1024 y luego los mejores de esos. Hasta 8192, los bloques ordenados se mezclan de dos en dos. El resto, por dígitos de 8 bits en cuatro pasadas. Los empates conservan su orden, los dos ceros son iguales y todos los NaN van después de infinito. En la CPU, `topk` no ordena la línea: guarda los mejores y salta de 32 en 32 los que no pueden entrar.
- **Navegadores:** estos shaders piden 34 KB de memoria de grupo, y WebGPU solo garantiza 16. Donde no caben, todo vuelve a la composición y a la mezcla de antes.
- **Convoluciones en WGSL** (`src/backend/gpu/conv.rs`), con grupos, dilatación, pasos y gradientes: la imagen se copia una vez, con su relleno y los canales de 4 en 4, y las ventanas se leen ahí. Copiarlas todas ocupaba `kh * kw` veces la imagen: 2,4 GB en el VAE de SD Turbo, más de lo que admite wgpu.
  - **Cuándo:** desde 131.072 valores de ventana. En la RTX, con 119.000 copiarlas costaba menos y con 295.000 ya no; entre medias no se ha medido. Por debajo se copian las ventanas, también en los gradientes.
  - **Tamaño del bloque:** cada hilo calcula 8 píxeles por 8 filtros, o 4 por 16 si hay 125 filtros o más y, en GPU con memoria propia, más de 1024 píxeles. Los píxeles y los filtros de un hilo van de 8 en 8, para que los hilos que corren juntos lean vectores contiguos: con eso el producto pasa de 7,5 a unos 10 TFLOPS en la RTX 5060 Ti.
  - **Pocos grupos de trabajo:** con menos de 192, parte de una GPU con memoria propia no hace nada. Los canales se parten entonces hasta llegar a unos 1280 grupos y se suman después. En la RTX, 2x1280x8x8 baja de 2,57 a 1,25 ms y 1x640x16x16 de 1,19 a 0,72. En la Radeon unas formas ganaban y otras perdían, y no se hace.
  - **Pasos fijos:** si ni las ventanas ni el núcleo ni el resultado tienen huecos se usa una variante sin pasos variables. Con ellos, las imágenes grandes tardaban hasta un 20 % más.
  - **Grupos:** cada grupo es una imagen aparte con su núcleo, en el mismo lanzamiento.
  - **Gradiente de la imagen:** la misma convolución, con el gradiente de la salida como imagen y el núcleo al revés. Con paso 2, un lanzamiento por paridad de los píxeles.
  - **Gradiente del núcleo:** cada hilo suma, sobre las ventanas de todas las imágenes, un peso de 8 canales por hasta 16 filtros. Si el núcleo es pequeño, las ventanas se reparten entre más hilos y se suman después. En los grandes, y solo en GPUs con memoria propia, el reparto depende de los 13.824 hilos que la RTX 5060 Ti parece tener en marcha a la vez (deducido de los tiempos, no de un dato de NVIDIA):
    - **Si un número entero de partes da justo esos hilos, se usa ese.** De 128 a 256 canales, 3x3 con paso 2 y 16.384 ventanas, 6 partes tardan 1,3 ms, 3 tardan 2,3 y 7 tardan 2,1.
    - **Si no, 8 hilos vecinos se turnan las ventanas de cada fila** y suman entre ellos al final, con 2 KB de memoria de grupo. Así leen pocas líneas de caché y no hace falta la pasada que suma las partes. Una versión previa con 16 KB tardaba 0,63 ms en vez de 0,43. Hacen falta filas de 24 ventanas o más, y casi múltiplos de 8: con 28 se quedan hilos parados.
    - **En los demás casos,** tres partes desde 1536 ventanas.
    - **Qué lo frena:** las lecturas de la imagen. Leyendo siempre las mismas posiciones, el núcleo de 320 a 320 canales baja de 0,46 a 0,31 ms.
  - **Sin las comprobaciones de wgpu** (`IN_PLACE`): estos núcleos no se salen de sus buffers y sus bucles terminan, y sin ellas tardan entre un 3 y un 8 % menos.
  - **La ida empieza antes:** se envía a la GPU en cuanto está grabada, mientras el programa prepara los gradientes. Ahorra unos 0,02 ms por paso.
  - **Resultado:** ida y vuelta de 3x3 con paso 2, 2x320x64x64, bajan de 1,51 a 1,34 ms, 1,02 veces PyTorch en CUDA con `f32` exacto (1,31) y 1,63 veces con TF32 (0,82). Mejor de 6 rondas alternadas, con carga de unos 45.
  - **Un solo filtro** (o un solo canal, en el gradiente de la imagen) tiene su variante: la de 4 filtros haría cuatro veces el trabajo.
- **Las demás convoluciones en WGSL** (`src/backend/gpu/tiled.rs`): sin copiar ni rellenar la imagen, de uno a tres ejes, con sus dos gradientes. Van por el producto de matrices de `gpu/product.rs`, que lee de donde estén los valores. El plan se elige por la forma y el pase:
  - **Pocas cuentas** (hasta 262.144 productos y 2048 posiciones): un solo núcleo, cada valor suma los suyos.
  - **Un núcleo por canal**, con paso y dilatación 1 y hasta 8 filas: cada hilo da 8 filas (o 4 columnas, si el núcleo tiene una sola fila) y comparte lo que lee.
  - **Winograd**, con las transformadas de `native/conv.c`: de 2 a 5 coeficientes por eje, con dilatación o con cualquier paso (cada resto del paso es un canal más; CUDA, HIP y OpenCL solo hasta 2), y conv1d y conv3d. Si ahorra al menos el 39 % de los productos, desde 24 canales y 64 bloques, o menos bloques si los núcleos transformados ocupan hasta 24 MiB en una GPU con memoria propia. Trabaja en partes de 16 MiB, y de 64 en las integradas.
  - **Winograd sin salir del grupo** (`gpu/inside.rs`, 27-12-2026): bloques de 8x8 en un solo lanzamiento, para la ida y el gradiente de la imagen con núcleos de 3 a 7 por lado, sin paso, dilatación ni grupos. Cada grupo transforma lo que lee, multiplica y deshace la transformada en su memoria (8 KB).
    - **Por qué:** con 5 coeficientes, los bloques de 6x6 transformados ocupan 9 veces la imagen. En la Radeon 880M esas dos transformadas por memoria eran el 54 % del tiempo, y Winograd tardaba más que el producto directo.
    - **Cuándo:** en las integradas, todo desde 15 posiciones de núcleo (4x4 y 3x5 hasta 128 canales) y 3x3 de 48 a 64 canales; en las demás, 5x5 y mayores con pocos canales (hasta 32, o 96 con imágenes grandes). Con menos de 24 canales, siempre. Mínimo 8 canales. Los límites están en `Inside::pays`.
    - **Valores:** error de 4e-6 a 8e-6 del mayor resultado, contra 2e-6 de los bloques de 6 y de MIOpen en la misma forma. Los productos se suman de ocho en ocho canales: de uno en uno el error es el doble, y de cuatro en cuatro el compilador de la Radeon deshace el orden.
  - **Winograd por memoria en GPU integradas:** solo si ahorra 120 productos por cada valor que transforma. No se aplica con paso ni con núcleos de tres ejes, donde el directo es aún más lento.
  - **Producto directo:** núcleos de 1x1, y donde un lado tiene menos de 64 canales. Con 64 o más y núcleos mayores van por `gpu/conv.rs`, que con paso 2 tarda 0,54 ms donde el directo tarda 0,69 (3x3, 2x320x64x64, RTX 5060 Ti).
  - **Teselas del producto en GPUs con memoria propia:** con 192 valores o menos en el eje interior se leen de 8 en 8 y no de 16 en 16, y de 129 a 160 columnas van en un solo grupo. El gradiente del núcleo de 7x7 con paso 2 baja de 1,59 a 1,34 ms.
  - **Pocos filtros** (`gpu/patches.rs`, hasta 16 contando las fases, solo en GPUs con memoria propia): cada grupo lee una vez un trozo de 8x32 posiciones, de dos en dos canales, y lo comparte. El gradiente de la imagen en 7x7 con paso 2 baja de 3,3 a 1,6 ms. Con 8 canales a la vez tardaba 4,5: lo que ocupa un grupo decide cuántos corren a la vez.
  - **Probado y descartado:** copiar antes las ventanas, para que el producto lea filas seguidas. No ganó en ninguna forma.
  - **Valores de Winograd:** error de 1e-6 a 5e-6 contra `f64`. Vale lo dicho abajo sobre infinitos y NaN, y `FORJA_WINOGRAD=0` también la apaga.
- **Coste fijo de Vulkan** (RTX 5060 Ti, wgpu 31): leer un número que ya existe cuesta 0,017 ms y sumar 1 a un solo elemento 0,028; en CUDA, 0,005 y 0,008. Una operación que PyTorch hace en menos de 0,025 ms no se puede igualar cambiando su núcleo: la convolución 3x3 de 28x28 tarda 0,031, y PyTorch 0,016.
- **WebGPU, 25-12-2026:** Chrome 159 y Firefox 162 pasan las 343 operaciones de `examples/web` y entrenan MNIST en la RTX. Con `VK_ICD_FILENAMES` puesta a la de NVIDIA, Chrome da WebGPU a SwiftShader sin avisar.
- **Agrupar índices en WGSL:** se ordenan solo por los bytes que tiene el número de filas, 2 pasadas en vez de 4 hasta 65.535.
- **Pooling en WGSL** (`src/backend/gpu/windows.rs`): el máximo con paso 1 da 4 filas por hilo, que comparten lo que leen; las ventanas de más de 36 valores van primero hacia abajo y luego a lo ancho. Valores y posiciones salen de un solo lanzamiento. `max_unpool` escribe cada valor en su sitio y marca los ocupados: si alguno se repite, tres lanzamientos más buscan el último. No se lee nada para saberlo, porque los navegadores no pueden esperar a la GPU. El gradiente de `grid_sample`, que en CUDA, HIP y OpenCL va igual (`native/window.c`), calcula en un núcleo qué filas toca cada punto y con qué peso, y otro las pesa y las suma en orden. Los puntos de fuera van a una fila aparte: en el píxel 0, un solo hilo los recorría todos mientras el resto esperaba, y tardaba un 50 % más. Son un solo lanzamiento el gradiente del máximo con ventanas contiguas, las medias de bloques enteros (en GPUs con memoria propia) y `roi_align` con muestras fijas, que ya no trae las cajas al host y las recorre canal a canal, porque un plano cabe en la caché de la GPU y todos los canales de una imagen no (0,16 ms contra 0,21). La media global lee a 413 GB/s de los 448 de la RTX 5060 Ti: ahí está su límite. En CUDA y OpenCL, si hay pocas ventanas y son grandes, dos hilos se reparten cada una (`resample_team`): con uno solo quedaba sitio en la GPU mientras todos esperaban a la memoria (0,59 ms contra 0,55 en la media adaptativa 7x7).
- **LSTM en WGSL, un lanzamiento por paso:** los hilos que corren juntos llevan los mismos pesos para varias secuencias y los leen una sola vez. Releerlos para cada secuencia era casi todo el tiempo.
- **Recurrentes en NVIDIA** (CUDA, OpenCL y Vulkan) **y en AMD** (HIP y Vulkan). Las demás GPU siguen con un lanzamiento por paso y los pesos en memoria de grupo.
  - **En la Radeon 880M** (27-12-2026): los dos kernels de abajo ganan al anterior en todos los tamaños que se probaron, de 8 a 512 unidades y de 1 a 512 secuencias. Con 16 secuencias de 64 pasos y 128 unidades, el gradiente de la GRU baja de 3,5 a 0,81 ms en Vulkan y de 2,4 a 0,77 en HIP. En Vulkan no hay límite de 384 filas. Dos excepciones van por bloques: la GRU de más de 64 unidades con más de 48 secuencias y sin gradiente, en Vulkan, y la LSTM de más de 64 unidades con gradiente, en HIP, donde el compilador se queda sin registros y tardaba de 2 a 4 veces más. Sin probar en una Radeon con memoria propia.
  - **Capas pequeñas, una secuencia entera por lanzamiento** (`native/recurrent_whole.c`, `gpu/recurrent_whole.rs`): hasta 128 unidades y 384 filas de pesos entre todas las secuencias. Un grupo por secuencia; cada elemento guarda sus filas de pesos en registros de un paso al siguiente, como hace cuDNN. En Vulkan las unidades tienen que ser múltiplo de 4. En CUDA y OpenCL hay kernels para 64 y para 128 unidades, y las que faltan son ceros: preguntar en cada paso qué columnas hay era un tercio del LSTM de 128. Al entrenar (`Backend::recurrent_kept` y `recurrent_kept_grad`) dejan ya en orden lo que multiplica el gradiente de los pesos, y sumado en el tiempo el de los sesgos: antes lo juntaban varias copias. En Vulkan la pasada de ida lee los pesos traspuestos aunque cueste un lanzamiento: sin trasponer, las filas tardaban del 6 al 10 % más.
  - **Gradiente de los pesos en Vulkan** (`gpu/turned.rs`): `a^T b` con resultado pequeño y eje interior largo lee los operandos de la caché, sin copiarlos a memoria de grupo, y suma sus partes dentro del grupo. Entre el 67 y el 89 % del tiempo del producto general en las formas que lo usan; fuera de ellas puede tardar un 62 % más.
  - **Capas grandes, un lanzamiento por paso** (`native/recurrent_tiles.c`, `gpu/recurrent_tiles.rs`): cada elemento multiplica bloques de 4 filas por 4 secuencias y lee pesos y estados de la caché, sin copiarlos a memoria de grupo. Unidades múltiplo de 4. Más allá de la última columna los pesos son 0 y el índice se recorta: con una condición por lectura, un paso en OpenCL tardaba 1,3 veces más.
  - **Capas grandes con TF32, en las unidades de matrices** (`native/recurrent_units.{c,rs}`, `gpu/recurrent_units.rs`): de 256 a 1024 unidades. Los pesos pasan una vez a teselas de 16x16 en `f16`, con una potencia de 2 por fila, y cada grupo escala los estados de sus 16 secuencias: quedan tres cifras de cada una, sea cual sea su tamaño. Un paso tarda entre 0,4 y 0,8 veces lo de antes. Detrás de un servidor remoto no hay TF32.
  - **Lecturas por adelantado en `recurrent_tiles.c`:** 4 bloques en CUDA y 8 en OpenCL. Con el valor del otro, cada uno tarda del 5 al 9 % más.
  - **En WGSL sin condiciones en el bucle:** con una por lectura, un paso tardaba unas 2,6 veces más. Los pesos se rellenan con ceros y los índices se recortan.
- **Recurrentes en la CPU** (`cpu_recurrent.rs`), tres repartos según el trabajo: cada hilo con secuencias enteras, en los hilos de Rayon como los productos de su gradiente; cada paso repartido entre hilos; o, si un paso es muy poco para despertarlos, hilos que siguen juntos toda la secuencia y solo se esperan entre pasos (una secuencia de 100 pasos y 128 unidades baja de 0,23 a 0,13 ms). Las cuentas de una celda van en funciones aparte: dentro del bucle de las secuencias el compilador las hacía sin AVX-512 o recogiendo valores sueltos.
- **FFT en memoria de grupo** (`src/backend/fft/`):
  - **Longitudes comunes** (`fixed.rs`, solo CUDA, HIP y OpenCL): un kernel por longitud y modo, con los sitios ya calculados.
  - **Señales largas**, potencias de 2 entre 4096 y 4 194 304 puntos: dos lanzamientos, primero las columnas y luego las filas. Los elementos vecinos llevan columnas vecinas, para escribir líneas de caché enteras; sin eso el segundo lanzamiento tardaba el doble. En memoria de grupo, el mismo punto de todas las columnas va junto: una columna detrás de otra, separadas por una potencia de 2, chocaban en el mismo banco y 1 M de puntos tardaba un quinto más. En Vulkan piden 32 KiB de memoria de grupo.
- **Atención de muchas consultas en Vulkan** (`gpu/tiles.rs`): el kernel `attend_tiles` de CUDA, en WGSL. Las puntuaciones no salen del grupo. Solo en NVIDIA, con `d` múltiplo de 16 hasta 64 y 47 KiB de memoria de grupo; el resto sigue con dos productos y un softmax.
- **Winograd en CUDA, HIP y OpenCL:** las convoluciones de 3x3 con paso 1, sin grupos ni dilatación, y su gradiente de la imagen van por F(4x4, 3x3) ([tiempos y precisión](COMPARATIVA.md#convoluciones-de-3x3-contra-tf32)).
  - **Cuándo:** desde 48 canales de entrada y 64 bloques de 4x4 salidas entre todas las imágenes. En GPU con memoria propia, también con menos bloques si los núcleos transformados ocupan hasta 24 MiB. Los umbrales salen de una RTX 5060 Ti y una Radeon 880M; con otras cachés pueden no ser los mejores.
  - **Memoria:** la imagen se transforma por partes de unos 8 MiB, que caben en la caché de la GPU (3,3 ms en vez de 4,3 con 128 canales de 512x512), o de 64 en las integradas. Los núcleos transformados ocupan 4 veces los originales mientras dura la operación.
  - **HIP integrado, `f32`:** `native/miopen.rs` busca `libMIOpen.so.1` en [el directorio de ROCm](#hip-un-solo-rocm) (`FORJA_MIOPEN_LIB` fija el archivo). Solo acepta Winograd determinista sin memoria de trabajo. La primera llamada por forma busca el algoritmo y puede compilarlo. A partir de 2²⁸ productos prueba 3×3 de paso 1 con sus dos gradientes, 5×5 de paso 1 hacia delante y para el gradiente de la imagen, y 7×7 de paso 2 con tres canales de entrada solo hacia delante. Si falta la biblioteca o no ofrece ese algoritmo, usa los kernels propios; `FORJA_WINOGRAD=0` desactiva también este camino.
  - **MIOpen busca el reparto del gradiente del núcleo.** Por defecto usa tantos grupos de trabajo como unidades tiene la GPU, 12 en la Radeon 880M; con 11, el de 3×3 con 2x320x64x64 baja de 4,65 a 4,3 ms. forja se lo pide con `miopenSetTuningPolicy`, como acaba haciendo PyTorch con `benchmark`. Cuesta de 1,2 a 1,9 s más la primera vez por forma, y queda guardado en `~/.config/miopen` para los procesos siguientes. Con un MIOpen que no tenga esa función sigue el reparto por defecto.
  - **Pocos canales de entrada, por franjas** (`strip_pass`, `conv_strips` en `native/conv.c`): 3×3 de paso 1 en grupos de 4, 8 o 16 canales con otras tantas salidas, con el gradiente de la imagen, y 7×7 de paso 2 con tres canales y salidas múltiplo de ocho. Cada hilo calcula cuatro filas de todas las salidas del grupo con un solo trozo de la imagen en registros, sin memoria compartida. Con 32 grupos de 8 (16x256x56x56), de 1,00 a 0,40 ms en CUDA, de 1,03 a 0,27 en OpenCL y de 4,3 a 1,65 en la Radeon 880M; PyTorch, 0,96 y 2,06. En GPU con memoria propia no se usa si los grupos de trabajo quedan medio vacíos (imágenes de 14x14). El giro del núcleo va en kernels aparte: elegirlo al ejecutar costaba el doble.
  - **Qué cambia en los valores:** el error se reparte por el bloque. Una salida muy pequeña al lado de otras muy grandes pierde dígitos, y un infinito o NaN en la imagen llena de NaN sus bloques de 4x4, no solo las ventanas que lo tocan. `FORJA_WINOGRAD=0` vuelve al producto directo.
  - **Más formas** (`native/conv.c` y `native/conv.rs`): también con dilatación, de una y de tres dimensiones, con núcleos de 2 o 3 por eje, y con paso 2 si el núcleo es de 4. Los dos gradientes van igual. Con paso 2, los píxeles pares y los impares son canales distintos. La 3x3 con paso 2 sigue siendo un producto directo: en la RTX tardaba 0,38 ms contra 0,64.
- **Media de ventanas con bordes en una pasada:** el divisor es el producto de una cuenta por eje, así que va en los pesos de `resample`. Antes una segunda pasada dividía la imagen entera. Con 3×3 de paso 1 y 16x64x224x224, antes y ahora en ms: CUDA 2,21 y 1,11; OpenCL 2,25 y 1,13; Vulkan 2,19 y 1,15 en la RTX y 13,0 y 6,6 en la Radeon 880M; HIP 13,4 y 7,1; CPU 17,6 y 10,1. En HIP, calcular ocho salidas por hilo, como con 2 lecturas por eje, fue más lento (9,6).
- **`resample`:** cada posición de salida suma un tramo de posiciones de entrada con sus pesos, que se calculan en la CPU. Un peso de 0 no lee nada, así que un NaN solo llega a las salidas que lo usan. En GPU, hasta 4 pesos por eje, cada hilo calcula 4 filas seguidas y reutiliza las que comparten. En las integradas, con 1 o 2 pesos y un resultado de ancho múltiplo de 4 y alto par, da dos filas de cuatro valores contiguos (`resample_four`): ampliar al doble baja de 19 a 15,5 ms en la Radeon 880M, donde casi todo el tiempo es escribir. `Tensor::resize_axes` amplía los dos ejes de una vez; `Tensor::resize` sigue siendo de uno.
- **Tres dimensiones sin `convolution`** (CPU, Vulkan): los pesos de la profundidad pasan a ser más canales de una convolución de dos. La imagen se copia una vez por cada uno, no por cada ventana.
- **Winograd en CPU** (`src/backend/cpu_winograd.rs`): lo mismo en las convoluciones de 3x3 con paso 1, desde 96 canales de entrada y de salida y 64 bloques por imagen. Los gradientes siguen siendo directos.
  - **Velocidad contra la directa:** con un hilo, de 1,7 a 3,2 veces más rápida desde 256 canales y de 1,2 a 1,7 con 96-192. Con 10 hilos y la máquina ocupada (carga 40-50), entre 1,1 y 2,3. Con 64 canales gana con un hilo y pierde con diez.
  - **Reparto:** si hay filas de bloques de sobra, cada hilo hace los tres pasos con las suyas, sin esperar a los demás. Si no, los hilos se reparten cada paso, para leer una sola vez los núcleos transformados.
  - **`FORJA_WINOGRAD=0`** también la apaga aquí, y vale lo dicho arriba sobre los valores: error de unas 2e-6 del mayor resultado, y un infinito o NaN se extiende a su bloque.
- **Gradiente de la imagen en una convolución:** es un producto del gradiente de la salida con el núcleo al revés, sin copiar ventanas. Con paso 2 son cuatro, uno por paridad de los píxeles. Con pasos mayores las ventanas se solapan poco: se copian y se suman.
- **Dónde están:** los núcleos de capas de CUDA, HIP y OpenCL, en `native/layers.c`, que se compila junto a `kernels.c`; quien los lanza, en `native/layers.rs`. Los de WGSL, en `gpu/conv.rs` y `gpu/layers.rs`. La geometría de las convoluciones es común a todos: `planar.rs`.
- **`gated_delta`** (`Tensor::gated_delta`) es la atención lineal de Gated DeltaNet y Qwen3.5. En GPU, cada hilo recorre toda la secuencia con una columna de la memoria de una cabeza, porque las columnas no dependen unas de otras. En CPU, una tarea por cabeza.
- **`selective_scan`** (`Tensor::selective_scan`) es el recorrido de Mamba. En CPU, cada hilo lleva 64 canales por toda la secuencia, con sus estados en la caché de primer nivel. En las GPU es siempre la composición.
- **`attention`, `rms_norm`, `rope`, `swiglu`, `gated_delta`, `selective_scan`, `normalize_scaled`, `norm_rows`, `lstm_cell` y `lstm` no tienen gradientes:** un tensor que los pide usa siempre la composición.
- **Hilos en CPU:** los productos con pesos empaquetados y la atención usan un grupo de hilos propio (`src/backend/threads.rs`), uno por núcleo físico, que sigue atento 200 µs después de cada bucle. Despertar a los de Rayon costaba buena parte de cada producto. `RAYON_NUM_THREADS` también lo limita, y dentro de un grupo de Rayon elegido por el programa se usa ese. Cada hilo empieza por su parte de las tareas y después ayuda a los demás por el final de la suya. Así, un producto repetido con los mismos pesos puede encontrarlos aún en la caché de su núcleo. Las operaciones elemento a elemento, las conversiones de tipo y softmax siguen en los hilos de Rayon, pero con ese mismo reparto (`threads::spread`): el hilo `i` empieza siempre por el tramo `i` del tensor. Con el reparto de Rayon, lo que una operación dejaba en la caché de un núcleo lo leía otro en la siguiente, y en un procesador con dos grupos de núcleos que no comparten caché (4 + 6 en este Zen 5) eso es ir a memoria: sumar 4 millones de valores tardaba 1,4 veces más, y softmax, 2. Los productos `f32` de menos de 2^20 multiplicaciones, con pesos que caben en la caché de un núcleo, se hacen en el hilo que llama: repartidos ganaban unos microsegundos y tenían a los demás girando. Con eso, y sin comprobar los índices en paralelo si son pocos, el DQN de CartPole gasta 1,3 s de CPU en vez de 5,3, en 1,28 s de reloj en vez de 1,55 (4 hilos, 30-12-2026).
- **Muchos productos pequeños que no dependen entre sí** (`Device::at_once`), como los expertos de un token: cada hilo hace una tarea entera, con sus bucles en serie. Repartir entre los hilos cada producto de 3 µs hacía que 4 hilos rindieran como 1,4. Si una tarea cuesta más que lo que toca a cada hilo, van en orden, y también con gradientes, con un perfil en marcha y en los demás dispositivos. `nn::Moe` no lo usa: `Module` no exige `Sync`.
- **Funciones cortas en la CPU:** con menos de 32.768 elementos casi todo va en un hilo. Las funciones caras (`gelu`, `tanh`, `exp`...), `softmax` y `layer_norm` usan ese grupo de hilos a partir de unos 5 µs de trabajo (`for_rows_worth`). Los valores no cambian. Dentro de un grupo de Rayon, o si otro hilo ya lo está usando, van en uno.

### Productos en Vulkan y WebGPU con pesos guardados

`src/backend/gpu/few.rs` (hasta 2 filas de activaciones, o 4 con `Q2_K` a `Q6_K` y los ternarios) y `src/backend/gpu/packed.rs` (más filas). Los pesos nunca se abren antes en `f32`: con 16 filas o más, en la Radeon tardaba entre 1,4 y 60 veces más.

- **Con una fila manda leer los pesos.** Cada hilo se lleva todos los valores que salen de las mismas palabras, lee cada escala una vez y multiplica por ella después de sumar.
- **Las tablas (`IQ4_NL`, `IQ4_XS`, `MXFP4`) van en memoria de grupo.** Como constante de WGSL el producto tardaba entre 4 y 6 veces más.
- **Palabras sin alinear, sin saltos:** con un `if` el compilador no ve que dos lecturas vecinas usan la misma palabra.
- **Con muchas filas** las activaciones se recorren en tramos que caben en la caché de la GPU. Sin eso, en la Radeon 256 filas tardaban 11 veces más que 64.
- **El resultado es exacto en `f32`.** llama.cpp redondea las activaciones a `f16` o a 8 bits: por eso con muchas filas va más rápido (matrices cooperativas) y se aparta entre 2e-3 y 6e-3.

Con TF32 encendido (`Device::set_tf32`) y desde 9 filas, los pesos cuantizados van por las matrices cooperativas (`src/backend/gpu/packed_units.rs`):

- **Por defecto los pesos no se copian a `f16`:** los subgrupos de un grupo de trabajo abren juntos en memoria de grupo los que van a usar y se los reparten.
- **En la RTX y con 32 filas o menos, el producto se parte a lo largo de `k`** y otro kernel suma las partes. Sin partir hay demasiado pocos grupos para llenar la GPU.
- **Hay que medir con capas distintas encadenadas y datos que no sean cero.** Con un solo peso repetido, que ya está en la caché, el mismo kernel parecía el doble de rápido. En una prueba aislada, el producto de `flexible.comp` en la RTX tardaba 0,17 ms con matrices a cero y capas independientes, y 0,25 con datos y capas encadenadas. Los acumuladores que no se escriben desaparecen al compilar, y con ellos sus productos.
- **`FORJA_VULKAN_PACKED_MIB`** da a cada dispositivo, al abrirlo, un presupuesto en MiB para guardar copias en `f16` de los pesos, que se usan desde 64 filas. Por defecto es cero. Una matriz de 4096 x 4096 pide 32 MiB además de los pesos cuantizados, y la primera multiplicación paga la conversión.
- **Con `VK_NV_cooperative_matrix2`** esas copias van por `flexible.comp`, que suma en `f16` tramos de 256 productos y los tramos en `f32`. Los operandos van divididos hasta quedar por debajo de 4, así que un tramo no se desborda.
- **Frente a llama.cpp** en la RTX falta abrir los pesos cuantizados dentro de la propia carga de `VK_NV_cooperative_matrix2`, como hace él. Medidas: [Vulkan en una RTX 5070 y una Radeon 860M](operaciones/ggml-vulkan-tf32-5070-860m.md).

### Productos en CPU con pesos guardados

`A W^T`, con los pesos por filas, elige un camino según el tipo, las filas de `A` y las instrucciones del procesador:

| Pesos | Filas de `A` | Con | Cómo | Archivo |
|---|---|---|---|---|
| `f32`, `f16`, `bf16` | hasta 256 | AVX-512 | bloques de 4 filas de pesos por 6 de `A`, sin empaquetar | `cpu_float.rs` |
| `f32`, `f16`, `bf16` | hasta 32 | AVX2 | 1 fila de pesos por 4 de `A` | `cpu_float.rs` |
| cuantizados | hasta 7 | AVX-512 con VNNI, VBMI y GFNI (Zen 4, Ice Lake) | 256 códigos de cada vez | `cpu_wide_dots.rs` |
| cuantizados, menos los de rejilla y `TQ1_0` | hasta 7 | AVX-512 con VNNI, sin VBMI ni GFNI (Cascade Lake) | 256 códigos de cada vez, abiertos con permutaciones y desplazamientos | `cpu_wide_dots.rs`, `rows_older` |
| cuantizados | desde 8 | AVX-512 VNNI | 8 filas de pesos abiertas por 16 de `A` | `cpu_packed.rs` |
| cuantizados | cualquiera | AVX2 | 32 códigos de cada vez | `cpu_packed.rs` |

En los demás casos, y en ARM y WebAssembly, los de coma flotante van por `gemm` y los cuantizados por un bucle sin instrucciones propias.

Con pesos cuantizados, la CPU redondea las activaciones a 8 bits por grupo. También lo hace cuando XDNA le deja un producto pequeño. La escala conserva los NaN: una activación no finita da resultados no finitos en su fila sin cambiar las otras (`what_is_not_finite_stays_in_its_row`).

- **Con una fila manda abrir los pesos:** `gf2p8affine` saca un campo de bits en un paso, y las rejillas de `IQ2_XXS`, `IQ3_XXS` e `IQ3_S` se leen de registros con `vpermi2b`, sin una lectura por punto. Las de `IQ2_XS`, `IQ2_S`, `IQ1_S` e `IQ1_M`, con números de 9 a 11 bits, se leen de una tabla en memoria.
- **Sin VBMI ni GFNI** se piden los pesos 2 KiB antes de usarlos: con una fila, el procesador no los adelantaba lo bastante. Escribir va de 1,05 a 1,3 veces llama.cpp en un Cascade Lake ([medidas](https://github.com/ajroas/inferllm-rs/blob/main/docs/RESULTADOS.md)). **Con VBMI y GFNI** también, hasta con 7 filas: en un Xeon con AMX de 4 núcleos, con pesos que vienen de la memoria, una fila pasa a ir de 1,3 a 2,1 veces más deprisa y 4 filas, de 1,3 a 1,7; si ya están en la caché no cambia más que el ruido. Con 8 filas o más no se pide: al desempaquetar ganaba de 0 a 11 %. En un Zen 4 no se ha medido. Los pesos `f16`, `bf16` y `f32` sí, en todos los AVX-512.
- **`bf16` no pierde precisión:** ggml redondea también las activaciones a `bf16` para usar AVX512-BF16, y su resultado se aparta 2e-3 del exacto. Aquí las activaciones siguen en `f32`.
- **Al tocar `cpu_wide_dots.rs`:** nada de cierres dentro de iteradores (`for_each`, `map`): si se compilan aparte pierden el juego de instrucciones, y cada una pasa a ser una llamada (13 veces más lento).

## Números aleatorios

`Tensor::{randn, normal, uniform, bernoulli, categorical}`, `uniform_seeded`, `normal_seeded` y `nn::dropout` sacan los números en el dispositivo, en un solo kernel (`src/backend/random.rs`; en CUDA, `assets/cuda/random.ptx`). El elemento `i` depende de la semilla y de `i`, nada más.

- **Mismos bits en todos los dispositivos** con la misma semilla, también en la normal: el logaritmo, la raíz, el seno y el coseno están escritos con sumas, productos y `fma`, que todos redondean igual. Un controlador que redondee `fma` dos veces daría otros últimos dígitos: llvmpipe lo hace, y por eso allí los calcula la CPU.
- **`Rng` da solo la semilla:** cada tensor gasta un número suyo, sea cual sea su tamaño.
- **Cambio de diciembre de 2026:** una semilla da números distintos que en versiones anteriores, también en los pesos iniciales de las capas y en el dropout. Un entrenamiento reanudado desde un checkpoint anterior sigue, pero no repite el que se habría hecho sin parar. Los pesos guardados no cambian.
- **`categorical`:** hasta 8 clases por fila, en el dispositivo: cada clase espera un tiempo al azar, más corto cuanto mayor es su peso, y gana la primera. Con más, en la CPU. Lee el resultado para rechazar pesos negativos o no finitos.
- **`categorical`, cómo se reparte:** en Vulkan, un grupo de 128 hilos por fila y una sola pasada, hasta 65.535 filas. En CUDA, HIP y OpenCL, y en Vulkan con más filas, cada fila se corta en trozos de hasta 1024 clases y sus ganadoras compiten otra vez. Trozos vecinos leen clases vecinas: con un tramo seguido para cada uno, la caché de la Radeon 880M no daba abasto y tardaba 10 veces más.
- **Vulkan en la RTX 5060 Ti contra CUDA:** llenar 16,8 millones de valores ocupa a la GPU 0,156 ms en los dos. Vulkan tarda unos 0,03 más en total, casi igual dure lo que dure la operación, así que pesa más en las cortas (`f16`). **La mayor parte es de wgpu, no de Vulkan:** el mismo `relu` y su lectura cuestan 4-5 µs más que en CUDA con Vulkan directo (1,01 veces) y 22-23 con wgpu a secas (1,06). wgpu gasta unos 5 µs en grabar y otros 5 en enviar, y parte cada envío en 4 o 5 búferes de órdenes, que le cuestan a la GPU hasta 10 µs. Grabar las órdenes con `ash` dentro del codificador de wgpu (`as_hal_mut`) lo dejaría en 13-14 µs, y enviarlas también con `ash` en 8; forja no lo hace. No cambian nada otra forma de esperar, quitar las comprobaciones del sombreador ni la cola de solo cómputo. Por eso estos kernels usan grupos de 128 hilos (con 64 eran 0,19 ms) y un kernel grande sale en cuanto se pide si la GPU no tiene nada que hacer.
- **Pesos menores de 1,2e-38** cuentan como 0 en `categorical`, porque algunas GPU los toman por 0.
- **No sirven para criptografía.** El generador es el final de MurmurHash3 sobre una sucesión aritmética; pasa SmallCrush de TestU01 en 7 configuraciones. BigCrush no se ha ejecutado.

## Segundas derivadas

```rust
let y = model.forward(&x);
let dx = y.sum().backward_graph()?.remove(&x).unwrap();   // un gradiente que se puede derivar
let loss = &perdida + &(&dx.square().sum() * 0.1);        // penalización del gradiente
let grads = loss.backward();
```

- **`forja::functional`** da `jacobian`, `hessian` y `jvp` de una función. Los dos primeros hacen una pasada hacia atrás por elemento.
- **`Tensor::on_gradient`** avisa con el gradiente de un tensor y permite cambiarlo.
- **Da error, con el nombre de la operación y antes de calcular nada,** en CTC, RNN-T y las operaciones propias (`CustomOp`) que no se declaran aptas con `differentiable_twice`. También donde no existe la derivada: `svd` y `eigh` con dos valores iguales.
- **Diferencias con `backward`:** los últimos dígitos, porque se calcula con fórmulas y no con un kernel; los empates en `max_pool`, donde aquí todo el gradiente va al primero, como en PyTorch; y la entropía cruzada binaria con una probabilidad exacta de 0 o 1 que acierta, cuyo gradiente es 0, también como en PyTorch.
- **Con un infinito en la entrada** de `softmax`, en Vulkan toda la fila del gradiente es NaN, como en PyTorch.
- **Memoria:** gasta más que `backward`, porque guarda los pasos intermedios de los gradientes. En las recurrentes, las puertas de todos los pasos.

## Transformadas de Fourier

`src/backend/fft.rs` genera un kernel por pasada y factor, en Rust, WGSL y C (`assets/cuda/fft.ptx` para CUDA).

- **Longitudes con factores primos hasta 13:** FFT de Stockham. Una señal real de longitud par usa una compleja de la mitad.
- **Otras longitudes:** hasta 64, producto con la matriz de senos; por encima, algoritmo de Bluestein, que hace una convolución con longitudes buenas.
- **En la CPU, una señal cada vez** (`fft/alone.rs`), desde 256 puntos hasta 4096: como matriz, primero sus columnas y luego sus filas, sin salir de la caché L1. Antes iban 16 señales juntas, y con 1024 puntos sus dos buffers de 128 KiB no cabían. Las longitudes primas que se convierten en una de estas van igual.
- **Ninguna llamada dentro de una pasada:** un `map` o un `zip` en una función con `#[target_feature]` puede quedarse como llamada, con los registros pasando por la memoria. Quitarlas dobló la velocidad en el perfil `quick`. Se ven con `objdump -d` buscando `call`.
- **WebGL:** no tiene estos kernels. Usa la matriz, de coste `O(n²)`, hasta 1024, y calcula en la CPU las longitudes mayores.
- **`istft` en un navegador** no comprueba que la ventana cubra todas las muestras, porque tendría que leer de la GPU: donde no llega, salen infinitos o NaN. En el resto hace `panic!`.

## Álgebra lineal

Dónde se calcula cada cosa en `f32`. Lo que no está en la tabla, `f64` y los gradientes van en la CPU (`src/tensor/dense.rs`, `bidiagonal.rs`), y el resultado vuelve al dispositivo.

| | Una matriz grande | Muchas pequeñas |
|---|---|---|
| **CUDA** | `cholesky`, `lu`, `solve`, `inverse`, `det` y `qr` desde orden 128, con los kernels propios; `svd`, con cuSOLVER | con el kernel propio, `cholesky`, `lu`, `solve`, `det` e `inverse` de orden 8 a 64 y `svd` hasta 32x32; de 65 a 127, con cuBLAS o cuSOLVER |
| **RTX por Vulkan u OpenCL** | `cholesky`, `lu`, `solve`, `inverse`, `det` y `qr` desde orden 128 | `cholesky`, `lu`, `solve`, `inverse` y `det` de orden 8 a 64, y `svd` hasta 32x32 |
| **GPU que comparte memoria con la CPU** | en la CPU, que es más rápida | igual que la fila anterior |

- **Primera llamada en CUDA:** NVRTC compila los kernels de una matriz grande, 1,3 s para `solve` de 1024 y 0,16 para `cholesky`. Después quedan en disco (`~/.cache/forja`) y la primera llamada de cada programa tarda de 4 a 6 ms.
- **Kernel propio para lotes** (`src/tensor/small.rs`): cada hilo guarda una fila en sus registros y cada grupo lleva 8 matrices (4 desde orden 33). Se genera un kernel por operación y número de columnas (de cuatro en cuatro), así que el primer uso de cada tamaño compila. En `svd`, a partir de 8 matrices, cada hilo lleva una columna y la gira con la de otro (Jacobi de un lado).
- **Una matriz grande** (`src/backend/factor.rs`, `src/tensor/blocked.rs`): en la RTX, por CUDA, Vulkan y OpenCL, `cholesky`, `lu`, `solve`, `inverse`, `det` y `qr` (solo matrices cuadradas) se hacen enteros en la GPU desde orden 128 (Cholesky hasta 19200, los demás hasta 8192). Los kernels se escriben una vez en C y se traducen a WGSL. Cholesky, y la vuelta atrás de `solve` con hasta 4 columnas, son un solo lanzamiento cuyos grupos esperan a los bloques que necesitan; ninguna API garantiza que eso avance, así que la espera tiene un final y entonces lo hace la CPU. Un pivote nulo o no finito también pasa a la CPU, y en `qr` una diagonal de `r` menor que 1e-12 o mayor que 1e18, porque los cuadrados se salen de `f32`. En las demás GPU sin biblioteca, y donde faltan los subgrupos o `@coherent`, factoriza la CPU.
- **Si un pivote es 0 o no es finito,** se repite en la CPU, que dice qué matriz falla. De un lote de `svd` solo van a la CPU las matrices con una columna vacía o un valor singular 1e10 veces menor que el primero.
- **Precisión de `svd` por lotes en GPU:** se calcula en `f32`, como en PyTorch; en la CPU, las matrices pequeñas se calculan en `f64`. Con 256 matrices al azar de hasta 32x32, los vectores se apartan como mucho 1,3e-6 de ser ortogonales.
- **cuSOLVER en CUDA** queda para la `svd` de una matriz grande y como respaldo: tarjetas anteriores a Turing, equipos sin NVRTC y órdenes mayores que los de arriba. `FORJA_CUSOLVER_LIB` elige la biblioteca; sus dependencias tienen que estar en `LD_LIBRARY_PATH`.
- **Rendimiento con la CPU ocupada:** lo que va en la CPU usa todos los hilos y puede tardar cinco veces más si otros programas la cargan.

Tiempos en [COMPARATIVA.md](COMPARATIVA.md#álgebra-lineal).

Una matriz que no cumple lo necesario (singular en `solve`, no definida positiva en `cholesky`) da `Error::Numeric`.

## Media precisión y TF32

**Tensores en `f16` o `bf16`.** Los productos y convoluciones entre ellos se calculan en ese tipo, sin pedir nada, donde el dispositivo es más rápido así. Se suma en `f32` y el resultado sale en el tipo de los operandos. `Device::half_products` dice si lo es, y `Setup::describe` lo escribe.

**`autocast(DType::F16, || ...)`** hace lo mismo con tensores en `f32`: redondea a `f16` (o `bf16`) los operandos de productos, convoluciones y atención, y devuelve `f32`. Las normalizaciones, sumas y softmax siguen en `f32`, así que el modelo no cambia.

**TF32** redondea a 10 bits de mantisa los operandos `f32` de productos y convoluciones grandes, y suma en `f32`. Se enciende por dispositivo con `Device::set_tf32(true)` o con `--dtype tf32` en los programas que usan `Setup`.

- **Apagado por defecto,** en matrices y en convoluciones. PyTorch lo tiene apagado en matrices y encendido en convoluciones (`torch.backends.cudnn.allow_tf32`).
- **Precisión:** cada producto conserva unos 3 dígitos en vez de 7. `tests/half.rs` admite un error de 2,5 · 2⁻¹¹ de la suma de los valores absolutos en matrices, y de 3 · 2⁻¹¹ en convoluciones.
- **Vale para todo el programa,** porque hay un solo dispositivo por identificador. Por eso un cliente de `forja-remote` no puede encenderlo.

| Dispositivo | Con qué | `f16`, `bf16` | TF32 |
|---|---|---|---|
| CUDA | cuBLAS (productos) y cuDNN (convoluciones y gradientes) | ✅ | ✅ |
| HIP | rocBLAS o kernels propios en RDNA 3: productos y convoluciones sin grupos hacia delante ([cuáles](#convoluciones-en-f16-en-hip)); MIOpen en convoluciones de dos ejes | ✅ | |
| CPU con AVX512-BF16 | `vdpbf16ps` (`cpu_brain.rs`): productos, y convoluciones de paso 1 sin grupos hacia delante, de tensores que ya son `bf16` | solo `bf16` | |
| Vulkan | matrices cooperativas (`VK_KHR_cooperative_matrix`): productos, y convoluciones sin grupos hacia delante ([cuáles](#convoluciones-en-las-unidades-de-matrices-de-vulkan)) | ✅ | ✅ |
| OpenCL en NVIDIA (Ampere o posterior), y CUDA sin cuBLAS | kernels propios (`native/units.c`): productos, y convoluciones sin grupos hacia delante | ✅ | ✅ |
| Los demás | se calcula en `f32` | | |

- **Bibliotecas:** se cargan al usarlas por primera vez y ninguna es obligatoria. Se buscan en `FORJA_CUBLAS_LIB`, `FORJA_CUDNN_LIB` y `FORJA_ROCBLAS_LIB`, en la ruta del sistema y en la carpeta de CUDA o de ROCm. Sin ellas se usan los kernels de forja-rs.
- **Kernels propios para los *tensor cores*:** `native/units.c` usa la instrucción `mma.sync` escrita en ensamblador, que aceptan NVRTC y el compilador de OpenCL de NVIDIA. El PTX va incrustado (`assets/cuda/units.ptx`, para `compute_80`; lo rehace `build_units_ptx`), porque sin cuBLAS casi nunca hay NVRTC.
  - **Cómo multiplica:** un *warp* de 32 hilos hace una tesela de 64x64 y lee los operandos donde están, 16 bytes por hilo, sin copiarlos y sin memoria compartida. Pide los valores siguientes antes de usar los que tiene. Las lecturas no llevan condición: con ella, las convoluciones tardaban hasta un 20 % más.
  - **Velocidad** (OpenCL, RTX 5060 Ti, medida orientativa; en ms, antes / ahora / PyTorch con cuBLAS): `f16` 1024, 0,109 / 0,066 / 0,061; 2048, 0,497 / 0,423 / 0,367; lineal 16x1024 a 4096, 3,63 / 2,94 / 2,83. cuBLAS va primero si está.
  - **Convoluciones** (`native/units_conv.c`): la imagen se copia una vez con los canales de cada posición juntos, y las ventanas se leen de ahí sin copiarlas. Solo se copian las posiciones que alguna ventana lee. Las 1x1 de paso 1 no copian nada. Si hay pocas teselas, el eje interior se corta en partes que se suman después, para no dejar la GPU parada. Se usa sin cuDNN, desde 32 filtros. En OpenCL (RTX 5060 Ti, ms, antes / ahora / PyTorch con TF32 o en `f16`): paso 2 de 2x320x64x64, 0,372 / 0,255 / 0,227; en `f16`, 0,206 / 0,145 / 0,132; 1x1 de 16x256x56x56, 1,02 / 0,60 / 0,99; en `f16`, 0,548 / 0,334 / 0,702; 5x5 de 8x64x128x128, 1,41 / 1,34 / 1,52. Con 3 canales o menos y núcleos anchos (5x5, 7x7), cada sitio de la copia guarda los valores que una ventana lee de una línea: la 7x7 de 3 canales baja de 1,08 a 0,72 ms en CUDA (PyTorch, 0,89), y por eso con 3 canales y 48 filtros o más va antes que cuDNN. En `f16` y `bf16`, con más de 256 canales o filtros, el 3x3 de paso 1 va por Winograd en `f32`; en CUDA con cuBLAS, los demás núcleos de 2 a 9 posiciones copian las ventanas. El kernel se compila para cada forma, así que en CUDA hace falta NVRTC.
  - **`FORJA_OWN_PRODUCTS=1`** los elige aunque haya biblioteca, para probarlos o medirlos.
- **HIP sin rocBLAS:** si el controlador identifica la arquitectura como `gfx11` (probado en la Radeon 880M), `native/wave.c` usa WMMA con suma en `f32` a partir de 128 filas y columnas y con eje interior múltiplo de 16. Para los demás tamaños, `native/units.c` suma pares de productos. No se usa el mismo reparto en RDNA 4: cambió el formato de los operandos. En HIP `set_tf32(true)` devuelve `false` incluso al forzar los kernels propios, y `f32` sigue exacto.
- **HIP con MIOpen, `f16` y `bf16`:** a partir de 2²⁸ productos y con dos ejes, MIOpen prueba sus algoritmos la primera vez que ve una forma y se usa el más rápido. Su Winograd en `f16` redondea por dentro: se aparta hasta 5e-4 de la suma de magnitudes, y los demás caminos 3e-7. PyTorch lo usa siempre; forja-rs, solo después de `set_tf32(true)`. En la Radeon 880M (ms, medida orientativa, exacto / con `set_tf32` / PyTorch ajustado): 3x3 2x320, 2,34 / 1,06-1,25 / 1,13; 3x3 1x512, 13,3 / 7,7-8,2 / 8,09; 7x7, 3,59 / 2,1-2,3 / 2,39. No se le pide el modo determinista, que descarta sus kernels más rápidos: `tests/half.rs` comprueba que 20 repeticiones dan los mismos bits. **La versión cuenta:** la dilatada de 8x256 tarda 6,1-6,9 ms con MIOpen de ROCm 7.14 y 5,3-5,8 con la 7.13 que trae PyTorch (PyTorch, 5,4); la 1x1, 1,70-1,84 y 1,63-1,67 (PyTorch, 1,6).
- **CPU, `bf16`:** contra PyTorch, por turnos: matrices de 1024, 1,49 ms contra 1,53; de 2048, 10,7 contra 12,5; 3x3 2x320, 9,5 contra 10,5. `half_products(BF16)` sigue en `false`, así que `autocast` no cambia. Los números menores que 1,2e-38 cuentan como cero.
- **`f32` exacto en CUDA:** los productos grandes con un eje interior de 128 o más van por cuBLAS, salvo los lotes de varias matrices con 2^19 valores de resultado o más y al menos 128 columnas, en los que ganan los kernels de forja-rs. En convoluciones casi siempre ganan los kernels de forja-rs; cuDNN hace las de un canal por grupo en dos ejes, hacia delante. Con TF32 y en media precisión es al revés: cuDNN hace todas menos las de núcleo 3 en las que gana Winograd (TF32) y algunos gradientes. Las transpuestas en `f32` siguen la misma regla.
- **TF32 sin cuDNN** (`native/cost.rs`): se estima lo que tarda cada camino y los *tensor cores* solo se usan si ganan con margen; si no, la convolución va en `f32` exacto. En 1037 formas (núcleos de 1 a 7, paso 1 y 2, de 16 a 512 canales, de 1 a 32 imágenes; RTX 5060 Ti), encender TF32 tarda de media 0,77 veces lo que exacto en OpenCL y 0,78 en CUDA. Ninguna fila sale más de un 5 % más lenta de forma repetida; las de menos de 40 µs varían hasta un 20 % entre dos medidas de lo mismo. Antes lo eran 467 y 465, la peor 16 veces.
  - **El margen deja fuera algunas que ganarían:** la 1x1 con paso 2 de 8x512x128x128 tarda 1,48 ms, y por los *tensor cores* 1,27.
  - **Los números son de una RTX 5060 Ti.** En otras tarjetas se ajustan por el número de núcleos, sin probar.
  - **Con cuDNN** se siguen usando sus convoluciones, salvo cuando la estimación propia es menos de la mitad: 0,97 veces el tiempo anterior de media.
- **Un motor de cuDNN descartado en `f16`:** el 47 escribe 0 donde toca menos infinito, también cuando la suma no cabe en `f16`. Pasa en la 9.28.1 y en la 9.29.0, en 145 de 780 formas probadas, todas de pocos canales; en `bf16`, en ninguna. forja-rs no lo usa en `f16`. PyTorch 2.16 sí, y en esas 145 formas también da 0.
- **Winograd de cuDNN, descartado en TF32:** con números enteros pequeños se desviaba hasta 0,29, donde los demás motores dan el valor exacto. Además era más lento en las dos formas de 230 en que cuDNN lo proponía, ambas 5x5 con pocos canales: 35 µs contra 20 y 53 contra 16 (9.28.1, RTX 5060 Ti).
- **La versión de cuDNN cuenta:** en la 3x3 `f16` de 2x320x64x64 la 9.29.0 elige un motor de 347 µs y la 9.28.1, la que trae PyTorch 2.16, uno de 320. forja-rs tarda 0,390 ms con la primera y 0,364 con la segunda; PyTorch, 0,364 (RTX 5060 Ti, tres rondas alternadas).
- **Siempre los mismos bits:** cuDNN tiene motores que pueden dar otros en cada ejecución. forja-rs no los usa, porque un entrenamiento reanudado tiene que coincidir con uno seguido. PyTorch sí los usa, y por eso algunos gradientes en `f32` con paso mayor que 1 son más lentos aquí.
- **Vulkan:** hacen falta teselas de 16x16 con operandos `f16` y suma `f32`. Probado en una RTX 5060 Ti y en una Radeon 880M. Los valores de `bf16` y `f32` no caben en `f16`, así que cada fila y cada columna se divide por una potencia de dos y el resultado se multiplica por ella.
- **Resultados pequeños con un eje interior largo** (`native/long_product.{c,rs}`: hasta 32x32, desde 4096): solo cuenta leer la memoria. 32x65536x32 en `f32` exacto baja de 0,077 a 0,040 ms en OpenCL y de 0,055 a 0,039 en CUDA (RTX 5060 Ti). En una GPU integrada, solo hasta 2²¹ valores: con más, la Radeon 880M iba más lenta.
- **`f32` exacto en Vulkan y WebGPU:** `src/backend/gpu/product.rs`. Cada grupo copia a su memoria compartida un bloque de cada matriz y lo reutiliza, como el kernel de CUDA y HIP. Las formas de los bloques salen de barridos en las dos tarjetas.
- **`f16` o `bf16`:** `f16` es más preciso y se desborda por encima de 65504; `bf16` tiene el rango de `f32` y 8 bits de precisión.
- **Pesos cuantizados:** con pocas filas se leen empaquetados, como siempre; con muchas se abren en el tipo de `autocast`.

### Convoluciones en las unidades de matrices de Vulkan

Hay tres caminos:

| Camino | Cuándo | Cómo |
|---|---|---|
| Por píxeles (`gpu/pixels.rs`), solo `f16` | RTX: desde 2048 valores por filtro, las 1x1 y las primeras capas de pocos canales. Radeon: ver abajo | guarda antes la imagen con los canales de cada píxel juntos y carga 16 ventanas seguidas directas a las unidades |
| Directo (`gpu/implicit.rs`) | RTX: las demás. Radeon: núcleos de más de 9 posiciones o con dilatación | cada grupo trae a su memoria compartida las ventanas que necesita, 16 valores de fondo cada vez, y las multiplica |
| Con copia (`gpu/units.rs`) | Radeon: los demás núcleos | escribe todas las ventanas en un buffer y hace un producto de matrices |

- **Los pesos se reordenan** por posición del núcleo. Con canales múltiplos de 16, cada paso calcula una sola posición en vez de 16.
- **Radeon (integradas), `f16`:** `src/backend/gpu/pixels.rs` guarda antes la imagen con los canales de cada píxel juntos, y 16 ventanas seguidas se cargan directas a las unidades de matrices. Se usa con canales múltiplos de 16 y líneas que llenan las teselas al menos en 7/8. Las 1x1 sin relleno leen la imagen tal como está. Los grupos recorren todos los filtros sobre una franja de 256 KiB de la imagen antes de pasar a la siguiente; sin franjas, cada fila de grupos la vuelve a traer de la memoria. En la 880M (ms, mejor de 5 rondas alternadas / mejor PyTorch): 3x3 2x320, 1,82 / 1,13; 3x3 1x512, 11,2 / 8,09; paso 2, 0,86 / 0,73; 1x1, 2,00 / 1,64; dilatada, 4,86 / 5,52; conv1d, 5,31 / 8,67; conv3d, 5,21 / 5,29.
- **Pocos canales y núcleos grandes en la Radeon** (la primera capa de una red de imágenes): `units_lines` guarda juntos los valores que cada ventana lee de una línea, que comparten las ventanas de arriba y de abajo. 7x7 con 3 canales, de 5,65 a 2,74 ms (PyTorch, 2,89 por defecto y 2,39 ajustado).
- **En la RTX, por píxeles:** el grupo pide las teselas siguientes antes de multiplicar las que tiene, si el filtro tiene 512 valores o más. No usa franjas: de 256 KiB en adelante daban igual o peor. En ms, antes / ahora / PyTorch en CUDA: 7x7, 0,68 / 0,56 / 0,89; paso 2, 0,193 / 0,175 / 0,132; 1x512, 2,19 / 1,95 / 1,82.
- **3x3 de `f16` y `bf16` con `set_tf32`, por Winograd** (`gpu/rough.rs`): 4x4 valores de la imagen dan 2x2 del resultado, y los valores transformados se redondean a `f16` para multiplicarlos en las unidades de matrices. Solo con paso 1, relleno 1, canales múltiplos de 16 y ancho múltiplo de 16; en la Radeon, solo `bf16`, porque en `f16` tarda más que el camino por píxeles. En ms, sin `set_tf32` / con él / PyTorch: en la RTX, `f16` 2x320 0,48 / 0,33 / 0,36, 1x512 1,93 / 1,36 / 1,82 y `bf16` 2x320 0,55 / 0,34 / 0,36; en la Radeon, `bf16` 3,8 / 2,4 / 2,0.
  - **Precisión:** con datos normales se aparta hasta 2e-4 de la suma de magnitudes en `f16`, como MIOpen. Si casi toda la magnitud está en un solo canal, hasta 6e-3 (MIOpen, 7e-3). **cuDNN, que es lo que usa PyTorch en la RTX, no pierde esto:** 5e-4 en el mismo caso. Por eso no se usa sin pedirlo. Un infinito en la imagen da NaN también en los vecinos de su tesela.
  - **Descartado:** con teselas de 6x6 a 4x4 es aún más rápido (RTX, 0,25 y 0,90 ms; Radeon, 1x512, 6,2 contra 10,7), pero en ese caso se equivoca hasta en un 4 %, y con 64 canales pasa de lo que promete TF32.
- **Productos `f16` en la RTX:** si la segunda matriz pasa de 16 MB y la primera no tiene más de 1024 filas, se lee donde está. Copiarla a teselas la sacaba de la caché: 128x2880 por 4096 baja de 0,24 a 0,12 ms.
- **Productos en la Radeon:** también por franjas, de 1 MiB de la segunda matriz: la lineal `f16` de 16x1024 a 4096 baja de 36,7 a 18,6 ms (PyTorch, 26,1).
- **`bf16` y TF32** leen la imagen una vez más por posición, para buscar la escala de cada ventana. Con menos de 16 canales siguen en `f32`; también las 3x3 de paso 1, sin dilatación: en TF32 con hasta 320 canales, y en la Radeon con cualquiera.
- **La Radeon redondea al sumar:** sus unidades dan 4,8e-7 donde la suma exacta es 0.

### Dónde se va el tiempo de lo que sigue por detrás de PyTorch

Tiempo del kernel principal solo, sin copias ni envío, contra la operación entera (27-12-2026, `bench_quiet.py --final --all`, perfil `quick`, `forja::profile`, ms). **Si el kernel solo ya pasa de PyTorch, quitar copias no basta.**

| Fila | Dispositivo | Kernel | Entera | PyTorch | Qué falta |
|---|---|---|---|---|---|
| matmul `f16` 1024 | Vulkan RTX | 0,075 | 0,101 | 0,061 | el kernel |
| matmul `f16` 2048 | Vulkan RTX / OpenCL | 0,387 / 0,416 | 0,482 / 0,422 | 0,367 | el kernel; en Vulkan, también copias y envío |
| matmul `bf16` 2048 | Vulkan RTX / OpenCL | 0,390 / 0,420 | 0,522 / 0,426 | 0,360 | el kernel; en Vulkan, también las escalas |
| 3x3 `f16` 2x320, exacta | Vulkan RTX | 0,428 | 0,479 | 0,364 | el kernel; con `set_tf32`, 0,33 por Winograd |
| 3x3 `f16` 2x320, paso 2 | Vulkan RTX / OpenCL | 0,123 / 0,146 | 0,180 / 0,204 | 0,132 | copias y envío / el kernel |
| conv3d `f16` | Vulkan RTX | 0,942 | 0,968 | 0,794 | el kernel |
| 32x65536x32 `f32` | Vulkan RTX | 0,039 | 0,072 | 0,038 (TF32) | el envío de tres kernels |
| 3x3 `f16` 2x320 | Vulkan 880M | 1,77 | 1,77 | 1,02 | Winograd en `f16` (MIOpen), que usa teselas de 2x3; con las de 2x2, 2,67 |
| 3x3 `f16` 1x512 | Vulkan 880M | 10,2 | 10,7 | 6,73 | lo mismo; con las de 2x2, 10,7 |
| 1x1 `f16` | Vulkan 880M | 2,08 | 2,13 | 1,61 | el kernel |
| 7x7 `f16` | Vulkan 880M | 1,66 | 2,72 | 1,84 | 1,02 de copiar la imagen por líneas |
| matmul `bf16` 1024 / 2048 | Vulkan 880M | 0,325 / 2,37 | 0,591 / 3,15 | 0,406 / 2,14 | escalas y copias / también el kernel |

- **`bf16` en Vulkan es nativo en la RTX desde el 27-12-2026** (ver [abajo](#matrices-de-un-grupo-entero-en-vulkan)). En la Radeon pasa por `f16` con escalas: Mesa 25.2 no ofrece `VK_KHR_shader_bfloat16`.
- **No son límites del hardware** las filas en las que falta el kernel en OpenCL y en Vulkan sobre la RTX: cuBLAS y cuDNN van más rápido en la misma tarjeta. Lo probado hasta ahora: de 1 a 8 subgrupos por grupo, leer las matrices en su sitio, 17 formas de bloque, cargar por adelantado y franjas.

### Matrices de un grupo entero en Vulkan

`f16` y `bf16` en tarjetas de NVIDIA con `VK_NV_cooperative_matrix2` (`src/backend/gpu/flexible.rs`). La matriz cooperativa abarca todo el grupo de 256 hilos, y el controlador lee los operandos en su sitio y los reparte. Antes se copiaban a teselas de 16x16.

- **wgpu 31 no conoce esa extensión ni `VK_KHR_shader_bfloat16`.** El dispositivo se abre con ellas a través de `wgpu-hal` (`open_with_callback`), y los shaders son SPIR-V ya compilado, en `assets/vulkan`. Si el controlador no las tiene, todo sigue por las unidades de 16x16.
- **Tras editar `flexible.comp` o `flexible_conv.comp`:** `FORJA_GLSLANG=/ruta/glslang cargo test build_flexible_spirv -- --ignored`, con glslang 16 o posterior. El test `embedded_flexible_spirv_is_current` avisa si falta.
- **Convoluciones:** la imagen y los filtros se copian con los canales de cada posición juntos. Las de 1x1 son un producto de matrices, sin copias. El número de canales es una constante del shader, porque leído de los parámetros el kernel tarda cuatro veces más. Por eso cada número de canales compila un kernel: unos 0,25 s la primera vez, y luego sale de la caché.
- **Dos líneas de ventanas por grupo**, de 32 cada una, con 128 hilos: comparten la lectura de los filtros. De 75 formas probadas es la más rápida en cuatro convoluciones 2D.
- **Los lados de las matrices tienen que ser múltiplos de lo que admite la tarjeta** (32x16 con 128 hilos y 32x32 con 256, en la RTX 5060 Ti). Con otros no hay ningún error: el kernel parece casi el doble de rápido y da números equivocados. Al probar una forma nueva hay que comparar los valores, no solo el tiempo.
- **Las posiciones de lectura, sin condiciones:** elegir con un `?:` la segunda línea costaba un 10 % en la 3x3 de 1x512x128x128.
- **Redondeo:** cada resultado se redondea una vez, al par más cercano, también si acaba en infinito o en un número subnormal (`products_round_once`).

**Los buffers de Vulkan empiezan ahora en múltiplos de 64 bytes en NVIDIA.** wgpu los coloca a múltiplos de 16, y un buffer de 48 bytes sacaba de las líneas de la caché a todos los siguientes: los productos tardaban entre un 3 y un 15 % más, según el orden de las reservas. `Gpu::storage` declara también el uso `UNIFORM`, con el que el controlador exige 64, y todos los tamaños son múltiplos de 256.

### Lanzar en Vulkan sin el codificador de wgpu

En Linux y Windows, `gpu:N` graba y envía él mismo sus kernels (`src/backend/gpu/direct.rs`). wgpu sigue abriendo el dispositivo y repartiendo la memoria.

- **Por qué:** cada espera costaba unos 20 µs de más. Medido en la RTX 5060 Ti con el mismo kernel de `f16` 1024, de principio a fin: 0,065 ms con Vulkan a secas y 0,088 con wgpu.
- **Para comparar:** `FORJA_DIRECT=0` vuelve al codificador de wgpu en el mismo programa.
- **Quién sigue con wgpu:** los dispositivos de `Gpu::from_wgpu`, que comparten buffers con el programa, los navegadores, macOS, Android y las tarjetas sin Vulkan 1.3 o sin `VK_KHR_push_descriptor`.
- **Regla al tocarlo:** ningún buffer que escriba un kernel puede pasar después por el codificador de wgpu. wgpu no ve esas escrituras y borraría el buffer antes de su primer uso.
- **Las barreras** salen de lo que cada shader declara que lee y escribe. Un binding que solo se lee tiene que declararse `read`, o costará una barrera de más.
- **La capa de validación de Khronos no sirve para comprobarlas:** la 1.3.275, con la validación de sincronización activada, no dijo nada al quitar una barrera a propósito. Los tests sí: fallaron 13 de 16 en `decoder` y 22 de 30 en `half`.

### Compilar para DX12 sin el compilador de wgpu

En Windows, `gpu:N` por DX12 traduce sus kernels con naga y los compila él mismo (`src/backend/gpu/strict.rs`). wgpu recibe el código ya hecho.

- **Por qué:** wgpu no deja pedir aritmética IEEE, ni a FXC ni a DXC. Sin ella el compilador reordena sumas y olvida NaN y -0, y fallaban 28 tests en una Radeon 860M y 22 en una RTX 5070 Laptop.
- **Compilador:** `d3dcompiler_47.dll`, que viene con Windows. Un `dxcompiler.dll` en el `PATH` no cambia nada.
- **Índices variables:** FXC lee `v[i]` de un vector de `float` como un producto escalar, y un NaN vecino lo contamina. `exact` lee los bits en su lugar.
- **`fma` puede redondear dos veces en DX12.** Los números aleatorios, que prometen los mismos bits en todas partes, y la varianza de `paired.rs` usan `fused`. En una NVIDIA es su `mad` con números sueltos cuyo valor el driver no conoce; en las demás, una versión exacta por software. Cada una da 0 fallos de 8 millones en su tarjeta, y la versión por software falla en la NVIDIA unas 250 veces por millón de polinomios.
- **Cocientes:** el último bit se corrige con enteros, sin `fma`.
- **`F16` en la Radeon:** el driver junta `f16tof32` con el producto que sigue y convierte -0 en 0. Fuera de NVIDIA, `half_value` lo lee con enteros.
- **Derivada de `gelu` con tanh:** `1 + tanh` cerca de -1 solo conserva los últimos dígitos, y la Radeon los redondea distinto en cada kernel. En DX12 sale de `e^(-2u)` (`REST_OF_TANH`).
- **Quién sigue con el compilador de wgpu:** los dispositivos de `Gpu::from_wgpu` abiertos sin `PASSTHROUGH_SHADERS`.
- **La primera ejecución es lenta:** FXC tarda segundos en los kernels grandes. Las siguientes leen `FORJA_CACHE_DIR`.

### Convoluciones en `f16` en HIP

Manda el número de filtros, porque la copia de una ventana se amortiza multiplicándola por todos ellos. Barrido en una Radeon 880M, hacia delante y sin grupos:

| Camino | Cuándo | Cómo |
|---|---|---|
| WMMA (`native/wave_conv.c`) | RDNA 3, 3x3x3 de paso y dilatación 1, 64 o 128 filtros y al menos 64 canales múltiplos de 16, desde 2²⁰ productos | agrupa los canales de cada píxel y lee de ahí los fragmentos de 16 valores, sin escribir las ventanas |
| Directo (`native/implicit.rs`) | de 8 a 128 filtros, con núcleo de más de un elemento, excepto 3x3x3 de paso y dilatación 1 con más de 48 canales | cada grupo trae sus ventanas a la memoria compartida y las multiplica con la instrucción de AMD que suma dos productos de `f16` en `f32` |
| Con copia (`native/half.rs`) | más de 128 filtros, o núcleos de hasta 9 posiciones que no van por el directo | escribe las ventanas y las multiplica rocBLAS o el kernel propio; en 1x1 sin salto ni relleno no hace falta copiar |
| En `f32` | lo demás, incluido 3x3x3 de paso 1 con más de 48 canales si no entra en WMMA | los kernels de siempre |

`bf16` usa los mismos caminos salvo el directo de `implicit.rs`.

La memoria liberada se guarda para reutilizarla. En CUDA y HIP los tensores se cortan de segmentos (2 MiB para los de hasta 1 MiB, 64 MiB para los de hasta 8 MiB, y uno propio para los mayores), y al soltarse se unen con sus vecinos libres, así que el hueco sirve para cualquier tamaño (`src/backend/native/pool.rs`). Antes un buffer solo servía para otro de su tamaño, y SD Turbo en `f32` ocupaba 10,1 GB en vez de 6,7. `Device::release_memory` devuelve los segmentos sin ningún tensor vivo: `MemoryUsage::idle` puede no llegar a 0. En OpenCL un buffer no se puede partir y sigue sirviendo solo para su tamaño. El límite de lo guardado es, en CUDA, HIP y OpenCL, el doble del máximo que el programa llegó a usar a la vez; en Vulkan, hasta ese máximo (antes, 512 MiB en todos, que sigue siendo el mínimo): cada `cuMemFree` espera a la GPU, y SD Turbo en `bf16` pasaba así 3,0 de cada 5,9 s. A cambio, el proceso no devuelve esa memoria a otros programas hasta que termina o le falta. En Vulkan, un buffer que se suelta sigue ocupando hasta que termina el trabajo en cola que lo usa, y mientras tanto se crean otros: SD Turbo pasaba así de 14 GB, y ahora ronda los 4,4. Si aun así se sueltan más de 512 MiB, forja-rs espera a la GPU antes de pedir otro. En navegadores, que no pueden esperar, se guardan 512 MiB como máximo.

## Un modelo en varios dispositivos

Para inferencia (para entrenar, ver [abajo](#entrenar-en-varios-dispositivos)). Se puede cortar un modelo escrito en Rust, cortar un grafo ONNX o dar un dispositivo a cada red, y todo se combina:

| `--device` | Qué hace |
|---|---|
| `cuda:0+cpu` | Llena la GPU desde el final del modelo y deja lo que no cabe en la CPU, aunque tampoco quepa en la RAM si los pesos están mapeados (ver [`Pager`](#pesos-que-no-caben-en-la-ram)) |
| `20@cuda:0+cpu` | Los 20 últimos bloques y la salida en la GPU, como `-ngl 21` de llama.cpp (que cuenta la salida) |
| `8@cuda:0+4@gpu:1+cpu` | Los que hagan falta, de cualquier tipo |
| `auto` | Mide los bloques en cada GPU y en la CPU, y elige |
| `cuda:0,text=xdna,vae=hip:0` | Cada red del programa en su dispositivo |

**Cortar un modelo por bloques: `Setup::place`.** El programa dice cómo se llaman los pesos de cada bloque (`placement::Blocks`), y a partir de ahí `Weights` lee cada tensor directamente a su dispositivo. El modelo solo tiene que llamar a `x.to_device(..)` antes de cada bloque, que no cuesta nada si no cambia de dispositivo: solo hay copias en las fronteras.

- **Memoria:** cuenta los pesos en el tipo en que se cargan, lo que declare el programa por bloque (la caché) y 512 MiB para calcular, contra `Device::free_memory`, que respeta `Device::limit_memory`. Los dispositivos que usan la memoria del sistema (CPU, NPU y GPU integradas) la comparten, y se cuenta una vez.
- **Pesos atados:** una tabla que es también la matriz de salida se copia en los dos dispositivos solo si el modelo queda cortado.
- **Sin memoria conocida** (Metal, DX12) hay que escribir el número de bloques.
- **`auto`** carga el primer bloque en cada dispositivo, mide lo que tarda y lo que cuesta llevar y traer el estado, y elige el reparto más rápido de los que caben. Si el modelo cabe entero en uno, solo lo corta si espera ganar más de un 5 %. No prueba las NPU, y usa cada tarjeta por una sola API. `Placement::measured` devuelve los tiempos.

**Cortar un modelo ONNX: `Session::split`** (o `Setup::session`, con lo que diga `--device`). Un grafo no tiene bloques con nombre, así que forja-rs los busca (`src/graph/split.rs`):

```rust
let g = Graph::load_onnx("model.onnx")?.specialize(&[&[1, 3, 224, 224]])?.optimized();
let s = Session::split(&g, &Devices::parse("20@cuda:0+cpu")?)?; // s.parts() dice qué va dónde
```

- **Qué es un bloque:** nodos seguidos con hasta 1/32 de los pesos, o uno solo si pesa más, cortados donde cruzan menos bytes. `20@` cuenta estos bloques. `Graph::blocks` los lista con sus pesos y lo que cruza, y también `examples/onnx_model --blocks`. BERT sale en 38 y resnet18 en 13. Cambian si se optimiza el grafo.
- **Dónde no se corta:** donde cruza una secuencia o un valor de tamaño desconocido hasta ejecutar. Un grafo sin pesos es un solo bloque.
- **Memoria:** cuenta los pesos (los que comparten varios bloques, una vez por dispositivo), el triple de los valores vivos a la vez y 64 MiB. Suma 1 GiB si hay valores de tamaño desconocido: FasterRCNN reserva 448 MiB de una vez para sus regiones. Por eso un detector pequeño puede ir a la CPU aunque quepa en la GPU; con `N@` manda el usuario.
- **`auto`** mide cada bloque y el modelo entero en cada dispositivo, con entradas inventadas. Prueba a dejar en la GPU rápida el final o el principio, porque en una red convolucional los pesos están al final y el cálculo al principio. Si el modelo cabe en un dispositivo, solo lo corta cuando el reparto, ya montado y medido, gana más de un 5 %. Tarda en preparar entre 1 y 25 s con los modelos de abajo. Si el grafo no corre con esas entradas (pide secuencias), llena los dispositivos por orden de velocidad. `Session::measured` devuelve los tiempos.
- **Salidas:** en el dispositivo del último trozo.
- **8 bits:** la CPU junta operaciones enteras y las GPU no, así que un modelo QDQ repartido da valores entre los de una y otra. En `mobilenetv2-12-qdq` la CPU sola ya se separa 1,9 (de 14,7) de la referencia sin optimizar, y repartido también.

**Redes distintas a la vez: `Setup::part` y `parallel::stage`.** `stage` ejecuta cada red en su hilo y pasa los resultados en orden: mientras la segunda trabaja con un elemento, la primera prepara el siguiente. Con un solo elemento no hay nada que solapar. Una red que no se puede cortar pide `Setup::whole`, que rechaza `cuda:0+cpu`.

**Una tabla que se queda en la CPU: `Blocks::host`.** Los pesos de antes de los bloques de los que cada paso usa unas filas, como los embeddings por capa de Gemma 4. No cuentan en la memoria de ningún dispositivo, y el programa los lee con `Weights::tensor_on`.

**Una parte de cada bloque en la CPU: `Blocks::apart`.** Los pesos que señala (en un modelo de expertos, los expertos) calculan en la CPU, desde su archivo, y el resto del bloque sigue en la GPU. Se dice en cuántos bloques, los primeros. Con `None` y `cuda:0+cpu` salen los justos para que lo demás quepa en la GPU, y si ni así cabe, van también bloques enteros a la CPU. Con `auto` hay que decir el número. Probado con Vulkan por software (llvmpipe): los resultados son los mismos, pero la velocidad en una GPU de verdad no se ha medido.

**Cuándo compensa.** Para meter un modelo que no cabe, siempre que la alternativa sea la CPU sola. Si cabe en la GPU rápida, cortarlo lo hace más lento: los bloques van uno detrás de otro y manda el dispositivo lento. [Tiempos](COMPARATIVA.md#un-modelo-repartido).

## Medir enlaces y elegir el reparto

Para saber qué frena a un modelo repartido y dónde cortarlo. Vale para dispositivos de esta máquina y para los de otras, con `forja-remote`.

| Pieza | Qué da |
|---|---|
| `links::Link`, `links::Links` | Latencia y ancho de banda entre dispositivos, en su memoria y desde un archivo, y lo que tarda en pasar un tamaño dado |
| `flow::Flow` | Por bloque: lo que pesa, los bytes que le entran y lo que tarda en cada dispositivo. `Flow::measure` para modelos en Rust, `Flow::graph` para ONNX |
| `Flow::best`, `Flow::estimate` | El mejor reparto con la memoria que hay, y lo que tardaría otro. `Plan::bottleneck` dice qué lo frena |
| `flow::share` | Cuántas muestras del lote dar a cada dispositivo si no son igual de rápidos |
| `stream::Stream` | Copiar en menos tiempo: por otro camino, en trozos o juntando tensores cortos |
| `process::Group::links` | La red entre los procesos de un grupo |

```rust,ignore
let links = Links::measure(&devices)?;
let flow = Flow::graph(&graph, &devices)?;
let plan = flow.best(&links, Goal::Latency)?;
println!("{links}\n{flow}\n{plan}");
let session = Session::split(&graph, &plan.devices()?)?;
```

Ejemplos: `cargo run --release --example links -- cuda:0,gpu:1 --file model.safetensors` y, entre máquinas, `cargo run --release -p forja-remote --example cluster -- gpu-a gpu-b`.

- **Cómo se mide un enlace:** copias de 8 bytes a 64 MB, la mejor de varias de cada tamaño, y la recta `latencia + bytes / ancho` que menos se separa de ellas en proporción. `Link::error` dice cuánto se separa la peor, y `Link::samples` guarda los tiempos. Se deja de crecer cuando una copia pasa de un cuarto de segundo.
- **Disco:** en Linux y Windows se lee sin pasar por la caché del sistema, si el sistema de archivos deja. Si no, `Link::route` es `Cached`, y el resultado puede ser el de la memoria.
- **Qué busca `Flow::best`:** prueba todos los repartos en que cada dispositivo lleva un tramo seguido de bloques o ninguno, así que el resultado es exacto para los tiempos medidos. `Goal::Latency` busca la pasada más corta, y `Goal::Throughput`, más pasadas por segundo con todos a la vez, como en `Pipeline`. Admite hasta 10 dispositivos.
- **Diferencia con `auto`:** `auto` llena los dispositivos por orden de velocidad y cuenta cada copia como ida y vuelta al host. `Flow::best` usa el enlace medido entre cada par, y también sirve con dispositivos remotos.
- **Memoria del sistema:** la CPU y una GPU integrada solo se combinan si el modelo entero cabe en ella.
- **Por token:** mide con la entrada de un token. `Flow::items` divide lo que se imprime cuando una pasada lleva varios.
- **Trozos:** solo ayudan si el tensor para en otro dispositivo por el camino, porque entonces una copia sale mientras llega la siguiente. `Stream::plan` los propone solo si espera ganar un 20 %.
- **`Stream::rounded` cambia los valores:** manda los `f32` en 16 bits. Nunca se elige solo.
- **Tarjetas en reposo:** una RTX 5070 Laptop trabaja 35 veces más despacio los primeros 100 o 200 ms. Por eso cada dispositivo trabaja 300 ms antes de medirlo, también con `auto` y al repartir un grafo. En `auto` y en la pasada entera del grafo, después de una primera pasada, que compila los kernels.
- **Probado:** en CPU en Linux, entre procesos y servidores de una misma máquina, y en Windows con una RTX 5070 Laptop (CUDA y Vulkan) y una Radeon 860M (Vulkan y OpenCL), con lectura directa del disco. Entre las dos tarjetas los datos pasan por el anfitrión.
- **Sin probar:** la copia directa entre dos tarjetas de la misma API, una red de verdad y la lectura directa del disco en ARM64.

## Entrenar en varios dispositivos

| Si… | Usa | Cada dispositivo guarda |
|---|---|---|
| el modelo cabe en cada GPU | `parallel::DataParallel` | el modelo entero, y trabaja con una parte del lote |
| cabe el modelo, pero no el estado del optimizador | `DataParallel::spread` | además, el estado de algunos parámetros |
| el modelo no cabe | `parallel::Pipeline` | unas capas; todos trabajan a la vez, cada uno con un trozo del lote |
| no cabe, y basta con que funcione | `Tensor::to_device` entre capas | unas capas; trabajan por turnos |
| no caben ni unas pocas capas | `Device::sharded` y `Param::shard` | una parte de cada matriz |
| hay varias máquinas, o un proceso por GPU | `process::Group` | lo que diga cada proceso; con `Learner::processes`, como `DataParallel` |

Ejemplo de todas, con el mismo modelo: `cargo run --release --example parallel -- pipeline cuda:0,cuda:1`.

**Los gradientes cruzan los dispositivos.** `Tensor::to_device` ya no corta la historia: si quieres el valor suelto, llama antes a `detach()`. El optimizador da el paso de cada parámetro donde este esté, venga de donde venga su gradiente.

**Por dónde van los datos**, de más a menos directo:

1. **NCCL o RCCL**, para `all_reduce`, `reduce_scatter` y `all_gather` entre tarjetas del mismo fabricante. forja-rs las carga al usarlas si están (`FORJA_NCCL_LIB`, `FORJA_RCCL_LIB`). NCCL se instala con `pip install nvidia-nccl-cu12`.
2. **Copia de tarjeta a tarjeta** (`cuMemcpyPeer`, `hipMemcpyPeer`), entre dos de CUDA o dos de HIP. `Device::is_peer` lo dice.
3. **Por la memoria del programa**, en los demás casos: CUDA con Vulkan, una GPU con la CPU.

**Tensores repartidos (`forja::shard`).** `Device::sharded(&[a, b])` abre un dispositivo hecho de varios. Lo que se crea en él está entero en todos, y `Param::shard(Sharding::Split { axis })` lo corta. Cada operación corre en cada miembro con su parte. Si no puede, los miembros se pasan antes lo que les falta, así que el resultado siempre es correcto; solo cuesta más.

- **Ver qué se intercambia:** `Device::exchanged` da las operaciones, las veces y los bytes. `Device::refuse_gathers(true)` convierte en error reunir un tensor, para encontrar dónde pasa.
- **Qué cortar:** el peso de una capa lineal es `[salidas, entradas]`. En un par de capas, corta la primera por salidas y la segunda por entradas: entre ellas no se pasa nada, y al final se suma una vez.
- **Reúnen siempre:** convoluciones con grupos, de una o tres dimensiones, capas recurrentes y kernels propios.
- **En `f32`:** `autocast` no hace nada en un dispositivo repartido.

**Varios procesos (`forja::process`).** `process::launch(n)` arranca `n` copias del programa en esta máquina; entre máquinas valen las variables de `torchrun` (`RANK`, `WORLD_SIZE`, `MASTER_ADDR` y `MASTER_PORT`). Se comunican por TCP.

- **Sin cifrar ni identificarse,** como en PyTorch: solo en redes de confianza. Con `forja_remote::group`, cada proceso demuestra antes que conoce el token; sigue sin cifrar.
- **Si un proceso falla o se desvía,** los demás dan un error en vez de quedarse esperando: antes de cada operación comprueban que todos están en la misma. Si uno muere con una operación de NCCL ya lanzada, los otros sí pueden quedarse esperando a la GPU.
- **Mismos pesos en todos,** bit a bit, con dispositivos del mismo tipo. Con tipos distintos cada uno redondea a su manera: `Training` los iguala al final de cada época, y en un bucle propio hay que llamar a `Group::sync`.
- **Con `forja-train`:** cada proceso lee solo su parte de los datos, las métricas son las de todos, y el proceso 0 escribe los archivos, en una carpeta que todos puedan leer.

**Estado del optimizador entre procesos (ZeRO-1).** Con `forja-train` basta una llamada:

```rust,ignore
let learner = Learner::new(model, optimizer).processes(group)?.shard_optimizer()?;
```

El checkpoint es un solo archivo, igual que sin repartir: se carga con reparto o sin él, y con otro número de procesos. El recorte de gradientes, la acumulación y la reanudación funcionan igual. Al guardar, el estado de cada parámetro pasa por todos los procesos, aunque solo lo conserva el 0. Con tres procesos en una misma tarjeta da los mismos pesos y el mismo checkpoint, bit a bit, que sin repartir en CUDA, OpenCL y `gpu:0`, y también en CPU; falta HIP.

**Enviar los gradientes mientras se calculan los siguientes.** `Group::backward(&params, Some(&perdida), muestras)` hace a la vez `perdida.backward()` y `Group::reduce`: cada mensaje, de hasta 4 millones de elementos, sale cuando están sus gradientes. `forja-train` lo usa solo cuando cada proceso tiene una copia del modelo y hay un paso por lote (sin `accumulate`). Con operaciones propias en el grafo, como `SyncBatchNorm`, que pueden hablar con los demás al volver, los gradientes esperan al final. Medido el 30-12-2026 con dos procesos de un hilo en un Xeon a 2,1 GHz, por la memoria de la misma máquina, y 8 capas lineales; en ms por pasada:

| Capas, filas | Después | Durante | Sin enviar |
|---|---|---|---|
| 1024 × 1024, 64 | 77,6 | 56,6 | 22,9 |
| 2048 × 2048, 64 | 297 | 180 | 96 |
| 2048 × 2048, 512 | 726 | 565 | 543 |

No se ha medido en GPU ni por una red.

En un bucle propio, `process::ShardedOptimizer` asigna parámetros completos a cada proceso (ZeRO-1). Todos mantienen el modelo y los gradientes; cada uno guarda y actualiza solo su parte del estado y difunde los pesos actualizados. La comparación con AdamW y la reanudación se han comprobado en CPU con cuatro procesos, también con un lote local vacío; falta probarlo en GPU.

```rust,ignore
group.sync(&model.params())?;
let mut optim = ShardedOptimizer::new(group.clone(), model.params(), |p| AdamW::new(p, 0.001, 0.01))?;
let mut grads = loss.backward();
optim.step(&mut grads, local_batch_size)?;
let my_state = optim.local_state()?; // guardar una partición por rank
```

Todos los procesos deben llamar a `new`, `step` y `load_local_state` en el mismo orden y con la misma configuración. Para reanudar, restaurar el modelo, la configuración, las tasas y los generadores, y cargar colectivamente la partición de cada rank. No admite cambiar el número de procesos, ni la forma, tipo o congelación de los parámetros durante la ejecución; no divide un parámetro entre procesos. Solo admite optimizadores con actualizaciones independientes por parámetro, no L-BFGS ni `Groups` (tampoco con `forja-train`), y su `step` no solapa comunicación y backward. Tras un error de comunicación durante el paso, descartar el grupo y reanudar desde el checkpoint.

**Qué está probado:**

| | Estado |
|---|---|
| Colectivas, tubería y procesos contra `torch.distributed`, con gradientes | ✅ CPU, CUDA, HIP, OpenCL y Vulkan, también mezclados con la CPU |
| 70 operaciones con sus entradas repartidas de todas las formas, con gradientes, contra un solo dispositivo | ✅ los mismos |
| NCCL 2.32.7 | 🟡 con cuatro procesos, y con cuatro miembros de un proceso, en una sola RTX (`NCCL_MULTI_RANK_GPU_ENABLE=1`). La prueba con cuatro procesos ocupa unos 7 GB de VRAM; si faltan, NCCL falla con «unhandled cuda error» |
| Copia de tarjeta a tarjeta | 🟡 con una misma tarjeta abierta dos veces (`cuda:0` y `cuda:00`), en CUDA y en HIP |
| Dos GPU iguales y el enlace entre ellas | ❌ sin probar |
| RCCL | ❌ sin probar: solo se ha formado un grupo de un miembro, sin forja-rs. Faltan dos tarjetas de AMD |
| Varias máquinas | ❌ sin probar: solo procesos de la misma |

## Dispositivos de otra máquina

El crate [`forja-remote`](../crates/forja-remote/README.es.md) presta los dispositivos de una máquina a programas de otras: `forja-serve` en una, y `forja_remote::enable()` con `Device::open("remote:HOST:0")` en la otra. Su README explica la seguridad, lo que cuesta y lo que está probado.

**Un método nuevo de `Backend` se añade también allí:** el mensaje en `call.rs`, sus límites y su ejecución en `check.rs` y el envío en `client.rs`. Si falta, falla `every_method_reaches_the_server`. Los límites importan: el servidor ejecuta lo que pida un cliente, y los kernels de CUDA, HIP y OpenCL no vigilan los suyos.

**Para backends propios:** `Device::provide` añade una clase de identificador a `Device::open`, y `Backend::receive` copia un tensor de otro dispositivo sin pasar por el programa.

## Pesos de cualquier formato

```rust
let setup = Setup::from_args(&mut args)?;            // --device, --dtype, --quant, --imatrix
let w = setup.open("modelo/")?;                      // archivo, índice, parte o directorio
let capa = w.weight("layers.0.mlp.up.weight")?;      // en el tipo que diga la receta
let y = setup.run(|| capa.product(&x));              // x W^T, con cualquier almacenamiento
w.save("modelo.gguf")?;
```

- **Qué abre:** safetensors, GGUF, PyTorch y `.bpk`, reconocidos por su contenido y no por el nombre; índices `*.index.json`; modelos partidos (`-00001-of-00003`), por cualquiera de sus partes. En un directorio busca los nombres habituales de Hugging Face y, si hay varios candidatos, pide elegir. ONNX se abre con `forja::graph`: es un grafo, no una lista de pesos.
- **Mapeo en memoria:** `Weights::open` (y los lectores `SafeFile`, `Gguf`, `BurnPack`, `PtFile` e `io::load`) mapean los archivos en solo lectura en sistemas de 64 bits (Unix y Windows), compartiendo páginas entre procesos. En CPU, los tensores alineados a 4 bytes y de longitud múltiplo de 4 (salvo `Bool`) apuntan directamente al mapeo sin copiar (`Tensor::is_mapped()`); si un optimizador los actualiza, copian al escribir. En GPU se suben desde el mapeo sin búferes intermedios en el host. `Weights::open_copied` desactiva el mapeo.

### Pesos que no caben en la RAM

El sistema lee del archivo los pesos mapeados que faltan, pero echa los que llevan más tiempo sin usarse, y en un modelo que repite sus bloques en orden esos son los siguientes: con que sobre un poco, cada pasada relee el archivo entero. `io::Pager` (`src/io/paging.rs`) deja fijos los bloques que caben y solo relee los demás, separados entre sí:

- **`Pager::new(bloques, sitio)`** da `None` si todo cabe. Solo cuentan los tensores mapeados.
- **`enter(i)`** antes de cada bloque: pide los dos siguientes que se leen y suelta el anterior. No espera ni cambia ningún valor.
- **`io::Residents`** es para los modelos que en cada pasada usan solo unas partes, como los expertos: se quedan las más usadas, y las demás se piden con `ask` y se sueltan con `used`. Un uso pierde la mitad de su peso cuando cada parte lleva 64 de media. `resize` cambia el sitio según la memoria libre. Lleva la cuenta `io::Uses`, que sirve también para copias en una GPU: allí traer una parte cuesta, así que `change` solo cambia las que se usan claramente más, y cuando se le pide.
- **Sin lectura alrededor** (`MADV_RANDOM`, solo en Unix) en esas partes: al tocar una página, el sistema traía también las de expertos que no se usan.
- **Hay que soltarlos en el acto** (`MADV_DONTNEED` y `POSIX_FADV_DONTNEED` en Linux). Marcarlos solo como fríos llenaba la memoria, y entonces Linux deja de leer por adelantado y va página a página.
- **Memoria libre:** en Linux cuenta también el límite de los `cgroup` (contenedores, servicios), versiones 1 y 2, con los archivos en caché como libres.
- **Probado** en Linux con `cgroup` v1. La v2, con archivos de prueba. En Windows (`PrefetchVirtualMemory`, `VirtualUnlock`) compila y no se ha ejecutado; en macOS, ni compilado.
- **`Recipe`:** `--dtype` se aplica a los tensores de dos o más ejes; los vectores (sesgos, normas) conservan su tipo. `--quant` se aplica a las matrices de las capas lineales, por nombre y forma: no toca embeddings ni normas. `PATRÓN=FORMATO` decide por nombre y manda sobre lo anterior. Un tensor que no llena los bloques del formato queda en el tipo de `--dtype`, o en `f16`.
- **`weight` o `tensor`:** los formatos en bloques (MX, NVFP4, `NF4`, `FP4`, GPTQ, AWQ) solo multiplican, así que `Weights::tensor` los abre y `Weights::weight` los deja como están.
- **Guardar:** `.gguf` admite los tipos de GGUF; `.safetensors`, los no cuantizados y los bloques que tienen nombre en Hugging Face; `.bpk`, los de Burn. Si el formato no admite un tipo da error antes de escribir. Guardar reúne todos los tensores en memoria.
- **Cuantizar** corre en la CPU. `Weights::imatrix` o `--imatrix ARCHIVO` dan la [matriz de importancia](#matriz-de-importancia); un peso que no esté en ella se cuantiza sin importancias, o da error en los formatos que la exigen.
- **Tensores dentro de otros**, como los modelos de un solo fichero que guardan tres matrices en una: `Weights::cut` da a cada parte su nombre (`io::Cut`: filas, traspuesta, o una convolución de 1x1 como matriz). Lo que viene después, como las LoRA o la cuantización, solo ve las partes.
- **Normalización de pesos** (`weight_norm` de PyTorch, habitual en redes de audio): `Weights::weight_norm` une `weight_g` y `weight_v`, o `parametrizations.weight.original0` y `original1`, en `weight`. Solo por filas (`dim=0`).
- **Convoluciones y `--quant`:** la receta solo cuantiza matrices. Un programa que quiera cuantizar también sus núcleos los pone con los canales al final (`Remap::map`) y añade una regla con `Recipe::matrices`, como hace speak-rs.
- **Adaptadores LoRA:** `Adapter::open` lee un directorio de PEFT o un GGUF de llama.cpp. `Weights::lora(&adaptador, fuerza)` lo funde al leer cada tensor: uno cuantizado se abre, se suma y se vuelve a cuantizar una sola vez, en su tipo o en el de la receta; en GPTQ y AWQ es un error. `Weights::lora_apart` lo deja junto al peso, que sirve con cualquier almacenamiento y permite cambiarlo o quitarlo (`Weight::without_lora`, `Weight::with_lora`) sin volver a leer el archivo. Con `LowRank::by_rows`, cada fila del producto lleva su fuerza, y así una sola pasada sirve a textos con adaptadores distintos. Los nombres tienen que ser los del modelo abierto: `Adapter::rename` los cambia.
- **GGUF recientes:** `llama-quantize` b13548 escribe cuatro ejes en todos los tensores, con unos de relleno. Al leer se quitan si todos tienen cuatro y alguno es un vector.

## Archivos generados

| Archivo | Se regenera con |
|---|---|
| `assets/cuda/kernels.ptx` | `FORJA_NVRTC_LIB=/ruta/libnvrtc.so.12 cargo test build_ptx -- --ignored` |
| `assets/cuda/decoder.ptx` | `cargo test --lib build_decoder_ptx -- --ignored`, con NVRTC 12, tras cambiar `decoder.c` o lo que toma de `kernels.c` |
| `assets/cuda/joined.ptx` | `cargo test --lib build_joined_ptx -- --ignored`, con NVRTC 12, tras cambiar `joined.c` o lo mismo que para `packed.ptx` |
| `assets/cuda/prompt.ptx` | `cargo test --lib build_prompt_ptx -- --ignored`, con NVRTC 12, tras cambiar `prompt.c` o el principio de `kernels.c` |
| `assets/cuda/stream.ptx` | `cargo test --lib build_stream_ptx -- --ignored`, con NVRTC 12, tras cambiar `stream.c` o lo mismo que para `packed.ptx` |
| `assets/cuda/packed.ptx` | `cargo test --lib build_packed_ptx -- --ignored`, con NVRTC 12, tras cambiar `packed.c`, `grids.c` o los tipos de `kernels.c` |
| `assets/npu/*` | `python scripts/build_npu_kernels.py`, con mlir-aie 1.5.0 y Peano |
| `tests/data/blocks.safetensors` | `python scripts/gen_block_fixtures.py MICROXCALING GPTQ AWQ`; los paquetes y modelos están al principio del script |
| `assets/cuda/half.ptx` | `cargo test --lib build_half_ptx -- --ignored`, con NVRTC 12 |
| `assets/cuda/vector.ptx` | `cargo test --lib build_vector_ptx -- --ignored`, con NVRTC 12 |
| `assets/cuda/blocks.ptx` | `cargo test --lib build_blocks_ptx -- --ignored`, con NVRTC 12 |
| `assets/cuda/activations.ptx` | `cargo test --lib build_activations_ptx -- --ignored`, con NVRTC 12, tras cambiar `activations.c` |
| `assets/cuda/curves.ptx`, `choices.ptx`, `halves.ptx` | `cargo test --lib build_parted_ptx -- --ignored`, con NVRTC 12 |
| `assets/cuda/aggregate.ptx`, `norms.ptx`, `flags.ptx` | `cargo test --lib build_aggregate_ptx -- --ignored`, y `build_norms_ptx` y `build_flags_ptx`, con NVRTC 12. `norms.c` usa el principio de `aggregate.c`: al cambiarlo, los dos |
| `assets/cuda/order.ptx` | `cargo test --lib build_order_ptx -- --ignored`, con NVRTC 12 |
| `assets/cuda/peaks.ptx` | `cargo test --lib build_peaks_ptx -- --ignored`, con NVRTC 12 |
| `assets/cuda/fft.ptx` | `cargo test --lib build_fft_ptx -- --ignored`, con NVRTC 12 |
| `assets/cuda/recurrent.ptx`, `recurrent_units.ptx` | `cargo test --lib build_recurrent_ptx -- --ignored`, y `build_recurrent_units_ptx`, con NVRTC 12 |
| `assets/cuda/random.ptx` | `cargo test --lib build_random_ptx -- --ignored`, con NVRTC 12 |
| `tests/data/torch_linalg.safetensors`, `torch_signal.safetensors` | `python scripts/gen_linalg_fixtures.py` y `gen_signal_fixtures.py` |
| `tests/data/torch_nms.safetensors`, `crates/forja-vision/tests/data/vision.safetensors` | `python scripts/gen_vision_fixtures.py`, con OpenCV, SciPy y torchvision |
| `crates/forja-vision/tests/data/resize.safetensors` | `python scripts/gen_resize_fixtures.py`, con Pillow 13 y torchvision |
| `crates/forja-audio/tests/data/audio.safetensors` | `python scripts/gen_audio_fixtures.py`, con librosa, torchaudio y transformers |
| `tests/data/lora/*` | `python scripts/gen_lora_fixtures.py`, con PEFT y gguf |
| `tests/data/onnx_train.safetensors` | `python scripts/gen_onnx_train_fixtures.py`, con PyTorch y onnx |
| `crates/forja-metrics/tests/data/*` | `python scripts/gen_metric_fixtures.py`, con scikit-learn, torchmetrics, jiwer, sacrebleu, rouge-score y pytorch-fid; `--perceptual PESOS AFINE`, con `lpips`, `DISTS-pytorch` y el código de A-FINE |
| `src/quant/grids.rs`, `src/backend/native/grids.c` | `python scripts/gen_ggml_grids.py DIR`, con `ggml-common.h` y `ggml-quants.c` de llama.cpp b13548 en `DIR`; después, el PTX |
| `tests/data/ggml.safetensors` | `python scripts/gen_ggml_fixtures.py DIR`, con las bibliotecas de llama.cpp en `DIR` |
| `tests/data/calibrate_gptq.safetensors`, `calibrate_awq.safetensors` | `python scripts/gen_calibrate_fixtures.py gptq` y `awq`, cada uno en su entorno; las versiones están al principio del script |
| `tests/data/imatrix.gguf`, `imatrix.dat` | `FORJA_IMATRIX_OUT=a.gguf cargo test --test calibrate -- --ignored`; después `llama-imatrix -m MODELO --in-file a.gguf -o imatrix.gguf`, y otra vez con `--output-format dat`. Pide un modelo, cualquiera, aunque no lo usa |
| `tests/data/torch.safetensors` | `python scripts/gen_fixtures.py`, con PyTorch |
| `tests/data/torch_ops.safetensors` | `python scripts/gen_ops_fixtures.py`, con PyTorch |
| `tests/data/torch_tensor.safetensors` | `python scripts/gen_tensor_fixtures.py`, con PyTorch |
| `tests/data/moe.safetensors`, `tests/data/ssm.safetensors` | `python scripts/gen_moe_fixtures.py` y `gen_ssm_fixtures.py`, con PyTorch |
| `tests/data/graph_ops.onnx` y `graph_ops/` | `python scripts/gen_graph_fixtures.py`, con `onnx` y `onnxruntime` |
| `tests/data/graph_control.onnx` y `graph_control/` | `python scripts/gen_control_fixtures.py`, con `onnx` y `onnxruntime` |
| `tests/data/graph_extra.onnx`, `graph_extra/` y `graph_random.onnx` | `python scripts/gen_extra_fixtures.py`, con `onnx` y `onnxruntime` |
| `tests/data/fake_edgetpu_compiler.sh` | Escrito a mano: sustituye a `edgetpu_compiler` en los tests |
| `tests/data/mnist-12/` | Copiado de `mnist-12` del [model zoo de ONNX](https://github.com/onnx/models), con su `test_data_set_0` |
| `docs/ONNX.md` | `python scripts/onnx_node_tests.py DIR` (con `onnx`, `ml_dtypes` y `pillow`) y `cargo run --release --example onnx_ops -- DIR --report docs/ONNX.md` |

Un test falla si `kernels.c` o `layers.c` cambian y el PTX no. Lo mismo con `backend/blocks.rs` y `blocks.ptx`, y con `backend/random.rs` y `random.ptx`, con `order.c` y `order.ptx`, y con `aggregate.c`, `norms.c` y `backend/flags.rs` y los suyos.

## Pesos en bloques de fuera de GGUF

MX, NVFP4, bitsandbytes, GPTQ y AWQ no son un `DType`: guardan códigos, escalas y ceros en tensores separados, con grupos de cualquier tamaño, y valores como los de E4M3 o NF4 no son enteros pequeños. Los cubre un solo tipo, `BlockWeight`: `valor = escala * (tabla[código] - cero)`. Hay un kernel por ancho de código (2, 4, 6 y 8 bits).

- **Dispositivos:** kernels en CPU (AVX-512, AVX2 o genérico), Vulkan, CUDA, HIP y OpenCL. Las NPU usan el de la CPU. WebGL abre los pesos en la CPU en cada producto: funciona, pero es lento.
- **Bloques de bitsandbytes:** recorren el tensor entero, no cada fila. Si no encajan en las filas (por ejemplo, 50 entradas), los pesos se abren en cada producto.
- **`desc_act` de GPTQ:** las columnas se ordenan por grupo al cargar, y el producto ordena la entrada igual.
- **WebGPU:** carga los pesos en la CPU y pásalos con `to_device`. `codes`, `scale_bytes` y copiar desde la GPU leen valores, y allí hacen `panic!`.

## Cuantizar pesos y activaciones

Para formatos fijos están los `DType` de GGUF y `BlockWeight`. Para elegir uno mismo, `QuantScheme` (`src/scheme.rs`).

```rust
// Un tensor: rango, escalas y códigos. `quantize_dynamic` hace los tres pasos.
let esquema = QuantScheme::symmetric(DType::I8).per_axis(0);   // o affine, per_block(&[32])...
let rango = esquema.range(&w, Calibration::MinMax);
let q = w.quantize_with(&esquema, &esquema.params(&rango));

// Un modelo: pesos en I8 y entradas en U8, con escalas sacadas de muestras.
Quantizer::new(QuantScheme::symmetric(DType::I8).per_axis(0))
    .inputs(QuantScheme::affine(DType::U8))
    .group(ParamGroup::glob("encoder.*weight"))                // opcional
    .calibrate(&modelo, || muestras.iter().for_each(|x| drop(modelo.forward(x))))?;

// Un modelo ONNX.
g.optimize();
g.calibrate(&muestras)?;
let s = Session::new(&g.quantize(|nodo| nodo.op == "Gemm")?, &cpu)?;  // los `Gemm` se quedan en F32
```

- **Entradas:** `quantize` calcula sus escalas en cada pasada (dinámica); `calibrate` las fija con muestras (estática), y lo que se salga de su rango se recorta.
- **Valores atípicos:** `Calibration::Outliers(1e-4)` deja fuera esa parte de los valores. Ordena todos en la CPU, así que calibrar tarda varias veces más. En grafos, `Graph::calibrate_by`; sirve también para Coral.
- **En enteros, solo en CPU y NPU**, y con 8 bits en los dos lados: pesos con una escala por salida o para todo, y entrada con una para todo o, en productos, por fila. Lo demás se abre a `F32`: mismo resultado, sin ganar velocidad. **En GPU cuantizar solo ahorra memoria.**
- **Capas:** `Linear`, `Conv`, `Conv2d` y `Embedding` leen los códigos. Cualquier otra abre su peso a `F32` en cada pasada, más lento que sin cuantizar.
- **Entrenar:** un peso cuantizado no se entrena, y el gradiente lo atraviesa. Burn tampoco tiene entrenamiento con cuantización (QAT).
- **Guardar:** `io::save_params` escribe el peso abierto en `F32`, y al cargarlo en un modelo cuantizado se cuantiza otra vez. Los códigos de un `QuantScheme` no tienen formato de archivo propio.
- **Grafos:** `Session` cambia en CPU cada `DequantizeLinear` → operación → `QuantizeLinear` por una operación entera (`src/graph/integer.rs`). También lee los operadores de `com.microsoft` del formato antiguo de onnxruntime: `QLinearAdd`, `QLinearMul`, `QLinearConcat`, `QLinearSigmoid`, `QLinearLeakyRelu`, `QLinearGlobalAveragePool` y `QGemm`.

Los núcleos están en `src/backend/integer.rs`: AVX-512 VNNI si lo hay, y si no, un bucle portable que se compila para AVX2. No hay versión propia para ARM. Precisión y tiempos, en la [comparativa](COMPARATIVA.md#modelos-en-8-bits).

## Tipos elementales

CPU, Vulkan, CUDA, HIP y OpenCL convierten los 22 tipos elementales. Los de 2 y 4 bits empiezan por los bits bajos de cada byte. `to_dtype` sigue `ml_dtypes`; `to_dtype_saturated` limita el rango de float8 y float4 como `Cast` de ONNX. `F64`, `I64` y `U64` ocupan dos palabras.

PyTorch 2.16 en CPU satura E4M3FN y usa `0x7f` para NaN positivo en E5M2, mientras que `ml_dtypes` 0.7 usa `0x7e`. Al decodificar NaN también difieren los bits de carga útil. Se usa la representación de `ml_dtypes`; en la conversión saturada OpenCL puede cambiar el signo de NaN.

## Calcular en 64 bits

`Device::computes(DType::F64)` dice si un dispositivo calcula en 64 bits. La CPU y las NPU, que hacen en la CPU todo menos los productos grandes en `f32`, calculan en `F64`, `I64` y `U64`. Las GPU no: redondean a `F32` o saturan a `I32`.

| | CPU y NPU | GPU |
|---|---|---|
| `f64 + f64` | `F64`, calculado en `f64` | `F64`, calculado en `f32` |
| `f64 + f32` | `F64`, como PyTorch | `F32` |
| `i64 + i64`, `u64 + u64` | `I64`, `U64`; dan la vuelta al desbordar | `I32`, saturado |
| `u64 + i64` | `I64` | `I32` |
| `i64` a `I32` | satura | satura |
| `i64` a `I8`, `U8`, `I16`, `U16`, `U32` | da la vuelta | satura en `I32` y luego da la vuelta |

- **Comprobado** en `tests/wide.rs`: los casos de PyTorch de los demás tests repetidos en `float64`, con gradientes, a 1e-12; 17 funciones a 4e-15 relativo en todo su rango; enteros bit a bit con PyTorch y NumPy; y 20 pasos de entrenamiento a 1e-13.
- **Números:** los operadores toman `f32`, así que `x * 0.1` multiplica por el `f32` más cercano a 0,1. Con tensores `F64` usa `x.mul_f64(0.1)` y `x.add_f64(0.1)`. `x / 3.0`, las comparaciones, `pow`, `maximum`, `clamp` y `masked_fill` conservan todas las cifras.
- **Leer y crear:** `Tensor::from_f64`, `from_i64`, `to_vec_f64`, `to_vec_i64` e `item_f64`. `to_vec` sigue dando `f32`.
- **Entrenar:** los parámetros `F64` y el estado del optimizador se calculan en `f64`; el ritmo de aprendizaje y los demás coeficientes son `f32`.
- **Implementación:** `src/backend/cpu_wide.rs`, sin tocar los kernels de GPU. Un backend nuevo cuyos tensores estén en memoria del host lo activa con `Backend::computes_64`.
- **Sigue en 32 bits:** los pesos de `roi_align`, las ventanas como `hann_window`, las tablas de `nn::Rope` y los productos de matrices de enteros, que dan `F32`.

## Formatos de rejilla

`IQ1_*`, `IQ2_*` e `IQ3_*` guardan, en vez de cada código, el número de una combinación de 8 (o 4) dentro de una tabla. Las seis tablas ocupan 9 KB empaquetadas por niveles, y todos los kernels comparten una copia: memoria global en CUDA y HIP, `__constant` en OpenCL y un buffer de almacenamiento en WebGPU. `ksigns_iq2xs` no se guarda, porque el octavo signo es la paridad de los otros siete.

- **Matriz de importancia:** `IQ1_S`, `IQ2_XXS` e `IQ2_XS` la exigen, como en ggml, y sin ella fallan con un mensaje; los otros cuatro la usan si está.
- **Una diferencia con ggml, a propósito:** si un bloque de `IQ3_S` tiene 32 ceros seguidos (un tramo entero) y después otros valores, ggml b13548 escribe el resto del bloque 32 posiciones antes de su sitio y esos pesos se pierden. forja-rs los escribe donde tocan. Los archivos GGUF ya hechos se leen igual que en ggml. Sigue en llama.cpp `70138320c` (2026-12-23); está avisado en el issue [#32401](https://github.com/ggml-org/llama.cpp/issues/32401) y lo corrige el PR [#32676](https://github.com/ggml-org/llama.cpp/pull/32676), sin fusionar.

## Matriz de importancia

Dice cuánto cuenta el error de cada columna de un peso: la media de los cuadrados de la entrada que multiplica, medida con texto típico. `Tensor::quantize(tipo, Some(&importancia))` recibe un valor por elemento de la última dimensión.

- **Formatos:** todos los de GGUF que tienen algo que elegir, con los mismos bytes que ggml b13548. `Q8_0`, `MXFP4`, `TQ1_0` y `TQ2_0` dan lo mismo con ella que sin ella, también en ggml.
- **Archivos:** `io::Imatrix` lee y escribe los de `llama-imatrix`, en GGUF y en el `.dat` antiguo. El `.dat` guarda textos en vez de filas y no tiene las sumas sin elevar al cuadrado.
- **Calcularla:** `Imatrix::add(nombre, &entrada)` por cada producto; `merge` junta varias. En un modelo con expertos, cada uno tiene sus importancias.

## Calibrar GPTQ y AWQ

`forja::calibrate` elige los códigos con las entradas de cada capa; `QuantLinear::save` los guarda con los nombres de Hugging Face, y `config()` y `awq_config()` dan el `quantization_config`.

- **GPTQ:** `Gram` acumula `X^T X` en el dispositivo y `Gptq::quantize` redondea en la CPU. Da los pasos de la formulación habitual con una sola factorización: con `H = R R^T` y `R` triangular superior, cada columna compensa los errores de las anteriores. `Order::Groups` (por defecto) es el `act_group_aware` de GPTQModel; `Order::Energy`, `desc_act`.
- **AWQ:** `awq_scales` y `awq_clip` hacen las dos búsquedas de AutoAWQ. Mover los factores a la capa anterior es cosa del producto, que sabe cuál es.
- **Escalas en `f16`:** se redondean antes de elegir los códigos, no al guardar. Los archivos las llevan en `f16`.
- **Límites:** 2, 4 y 8 bits, y grupos múltiplos de 16 o la fila entera. AWQ se guarda solo en 4 bits y con un número de salidas múltiplo de 8.
- **Comprobado** en `tests/calibrate.rs`: GPTQ contra una versión de libro en `f64` y contra GPTQModel 7.15; AWQ contra AutoAWQ 0.2.9, paso a paso. Con modelos enteros, en los [resultados de inferllm-rs](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#gptq-y-awq).

## Código de terceros

Qué viene de otros proyectos o sigue su código, y con qué licencia: [THIRD_PARTY.md](../THIRD_PARTY.md). Lo nuevo se apunta ahí.
