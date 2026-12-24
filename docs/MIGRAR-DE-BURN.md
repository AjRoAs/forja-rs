# Usar forja-rs desde un programa de Burn

`crates/burn-forja` es un backend de Burn. El programa sigue usando las capas, los optimizadores, el `Learner` y los datasets de Burn; forja-rs hace los cálculos. forja-rs no depende de Burn: el crate tiene su propio workspace.

## Cambiar de dispositivo

Hace falta **Burn 0.23.0-pre.4 exacta**. La última estable, 0.22.1, no admite backends de fuera.

```toml
[dependencies]
burn = { version = "=0.23.0-pre.4", features = ["external", "train", "vision"] }
burn-forja = { path = "../forja-rs/crates/burn-forja" }
```

```rust
use burn::tensor::Device;
use burn_forja::{Forja, ForjaDevice};

// Antes: let device = Device::cuda(0);
let device = Device::external::<Forja>(ForjaDevice::Cuda(0))?;
```

| `ForjaDevice` | Texto | Qué es |
|---|---|---|
| `Cpu` | `cpu` | CPU |
| `Gpu(0)` | `gpu:0` | Vulkan, Metal o DX12 |
| `Cuda(0)`, `Hip(0)`, `OpenCl(0)` | `cuda:0`, `hip:0`, `opencl:0` | sin SDK al compilar |
| `Xdna`, `Qnn`, `CoreMl` | `xdna`, `qnn`, `coreml` | NPU para productos grandes; el resto, en la CPU. Piden la feature `npu` |

`"cuda:0".parse::<ForjaDevice>()` sirve para leerlo de la línea de órdenes, `ForjaDevice::list()` da los de la máquina y `ForjaDevice::default()` es la primera GPU, o la CPU si no hay.

**Crea el dispositivo una vez y clónalo.** Cada llamada a `Device::external` da un dispositivo distinto, y Burn no mezcla tensores de dos.

## Lo que hay que mirar

- **`Device::default()` nunca es forja-rs.** Burn elige entre los backends que lleva dentro. Un programa que lo use en otro sitio falla con «not on the same device». Pasa con los cargadores de datos sin dispositivo, como en el ejemplo `custom-training-loop`:

  ```rust
  DataLoaderBuilder::new(batcher)
      .batch_size(64)
      .set_device(device.clone()) // añadir
      .build(MnistDataset::train())
  ```

  Con `SupervisedTraining` no hace falta: el `Learner` ya lo pone.
- **64 bits.** La CPU y las NPU calculan en `f64`, `i64` y `u64`. Las GPU guardan esos tipos enteros, pero calculan en 32 bits: `f64` se redondea y los enteros saturan. `device.supports_dtype` responde que no.
- **Pesos cuantizados.** Funcionan, con los formatos y el redondeo de Burn, pero no ahorran nada: los códigos se quedan en la CPU y el dispositivo recibe los valores en `f32`. Para eso, usa forja-rs directamente (`Tensor::quantize`, GGUF).
- **Fusión:** Burn no fusiona operaciones en un backend de fuera. En GPU las junta forja-rs por dentro ([cómo](BACKENDS.md#fusión-automática)); los tiempos de abajo son de antes.
- **Normalización por lotes al entrenar.** Burn la compone él mismo en un backend de fuera, con unas 20 pasadas por los datos.

## Qué se ha comprobado

`scripts/burn_backend_tests.py` ejecuta sobre forja-rs los tests con los que Burn prueba sus backends: operaciones, gradientes, atención, cuantización y media precisión.

| Dispositivo | Pasan | Fallan |
|---|---|---|
| `cpu` | 4688 | 4 |
| `cuda:0` | 4690 | 2 |
| `gpu:0` (Vulkan, NVIDIA) | 4688 | 4 |
| `gpu:1` (Vulkan, Radeon 880M) | 4688 | 4 |
| `hip:0`, `opencl:0` | 4690 | 2 |

Los que fallan:

| Test | Dónde | Motivo |
|---|---|---|
| `interpolate3d::trilinear_does_not_mix_neighboring_nan_columns`, en `f32` y `f16` | todos | forja-rs interpola con un producto por una matriz de pesos, donde 0 × NaN = NaN: un NaN se extiende a toda su línea |
| `sign::should_preserve_sign_of_f32_subnormals`, en `f32` y `f16` | `gpu:0`, `gpu:1` | el controlador de Vulkan trata como 0 los números menores de 1,2e-38 |
| `powi::should_support_powi_i64_exponents_outside_i32` y `..._u64_exponent_above_i64_max` | `cpu` | Burn recorta el exponente a 32 bits, así que 3^(2^32) le da 1. forja-rs da el resultado exacto módulo 2^64 |

Burn salta otros 21, marcados `ignore` en su código. En las GPU, además, los tests de 64 bits terminan sin comprobar nada, porque forja-rs dice que no calcula en esos tipos.

`crates/burn-forja/tests/train.rs` entrena la misma red, con los mismos pesos iniciales, en el backend de CPU de Burn y en cada dispositivo de forja-rs: las pérdidas de 12 pasos coinciden con menos de 0,002 de diferencia.

## Precisión y tiempos

Los ejemplos de Burn entrenados con cada backend, 23-12-2026. Segundos por época, sin contar la primera, que incluye compilar los núcleos. Ryzen Zen 5 de 10 núcleos y RTX 5060 Ti, también en Vulkan.

| Ejemplo | | forja-rs | Burn |
|---|---|---|---|
| `custom-training-loop` (convoluciones, lotes de 64) | CUDA | **4,1-5,3** | 8,6-9,7 |
| | Vulkan | 20-25 | **7,5-11** |
| | CPU | **21** | 77 |
| `mnist` (con normalización por lotes, lotes de 256) | CUDA | 23-25 | **16-19** |
| | Vulkan | 46-61 | **14-46** |
| | CPU | **736** | 1322 |
| `text-classification` (transformer, AG News) | CUDA | 59-64 | **48-63** |
| | Vulkan | 101-175 | **47-54** |
| | CPU | sin medir | sin medir |

**Son orientativos.** Se midieron antes de que forja-rs hiciera en CUDA las convoluciones con grupos, sus gradientes y las normalizaciones en una pasada. La máquina compilaba otras cosas durante todas las medidas, con una carga de 7 a 50 para 20 hilos, distinta en cada una. En CPU hay una sola medida por casilla. En `custom-training-loop` con CUDA, otra tanda anterior dio 5,7 a Burn, casi lo mismo que forja-rs.

Precisión en validación, con una o dos ejecuciones por casilla y sin fijar la semilla. En los dos primeros ejemplos los rangos se solapan o casi; en `text-classification` forja-rs queda alrededor de 1 punto por debajo, y con una ejecución por dispositivo no se sabe si es azar:

| Ejemplo | forja-rs | Burn |
|---|---|---|
| `custom-training-loop`, 3 épocas en GPU | 97,1-97,2 % | 97,2-97,3 % |
| `mnist`, 3 épocas en GPU | 97,5-97,9 % | 97,7-97,8 % |
| `text-classification`, 5 épocas en GPU | 66,3-66,4 % | 67,1-67,7 % |

- **El arranque es más rápido con forja-rs.** Burn compila y afina sus núcleos la primera vez que se ejecuta un programa recién compilado: en `custom-training-loop` con CUDA, una época pasó de 9 a 42-59 s, y la primera de todas tardó 252 s.
- **Vulkan es el punto flojo de forja-rs:** entrena de 2 a 3 veces más despacio que Burn.

Cambios en los ejemplos: el dispositivo y las dependencias, más `set_device` en los dos cargadores de `custom-training-loop`.

## Código de Burn anterior a la 0.22

Hasta la 0.21, los tensores y los módulos llevaban el backend como parámetro de tipo. burn-forja no sirve ahí: hay que pasar el código a la API actual, con cualquier backend.

| Antes | Ahora |
|---|---|
| `Tensor<B, 2>`, `Tensor<B, 1, Int>` | `Tensor<2>`, `Tensor<1, Int>` |
| `struct Model<B: Backend> { fc: Linear<B> }` | `struct Model { fc: Linear }` |
| `fn new(device: &B::Device)` | `fn new(device: &Device)` |
| `type B = Autodiff<Wgpu>` | `let device = device.autodiff()` |
| `B::seed(42)` | `device.seed(42)` |
| `NdArray`, `LibTorch` | ya no existen después de la 0.22 |

**No hay una capa para el código antiguo, y no compensa hacerla.** El contrato de los backends de la 0.18 es otro, así que sería un segundo crate que mantener para una versión sin soporte. El único producto de la familia que usaba esa versión, transcribe-rs, ya tiene su rama sobre forja-rs sin Burn.

## Pasar a una versión nueva de Burn

1. Cambia la versión en `crates/burn-forja/Cargo.toml`, en las cinco líneas.
2. `cargo test --release` dentro de `crates/burn-forja`. Los errores de compilación dicen qué ha cambiado en el contrato.
3. Clona Burn en esa versión y ejecuta `python3 scripts/burn_backend_tests.py CLON cpu cuda:0 gpu:0`. El script modifica el clon, y falla con un mensaje claro si no encuentra lo que tiene que cambiar.
