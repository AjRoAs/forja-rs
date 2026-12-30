# Usar forja-rs desde un programa de Burn

[English](en/MIGRAR-DE-BURN.md)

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
- **Fusión.** Burn no fusiona operaciones en un backend de fuera. Lo hace forja-rs por su cuenta en CUDA, HIP, OpenCL y Vulkan ([cómo](BACKENDS.md#fusión-automática)).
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

Los ejemplos de Burn entrenados con cada backend, 24-12-2026. Segundos por época, sin contar la primera, que incluye compilar los núcleos. Ryzen Zen 5 de 10 núcleos y RTX 5060 Ti, también en Vulkan. En GPU, dos rondas alternas de 3 épocas: la primera / la segunda.

| Ejemplo | | forja-rs | Burn |
|---|---|---|---|
| `custom-training-loop` (convoluciones, lotes de 64) | CUDA | **2,2-2,6** / **5,4** | 5,2-5,4 / 10-13 |
| | Vulkan | **6,6-10** / 28-31 | 12-13 / **12-26** |
| | CPU | **21** | 77 |
| `mnist` (con normalización por lotes, lotes de 256) | CUDA | 17-20 / 23-30 | **13-20** / **13-20** |
| | Vulkan | 29-37 / 60-99 | **13-14** / **26-30** |
| | CPU | **736** | 1322 |
| `text-classification` (transformer, AG News) | CUDA | **27-28** / 59-76 | 35-44 / sin memoria |
| | Vulkan | 97-98 / 109-117 | sin memoria / **46-89** |
| | CPU, segundos por paso | **2,0-4,2** | 5,9-6,1 |

**Son orientativos.** La máquina y la GPU trabajaban a la vez para otros programas, con una carga de 7 a 36 para 20 hilos. La segunda ronda pilló más carga que la primera, así que solo se comparan casillas de la misma ronda. «Sin memoria» es una ejecución de Burn que falló porque otro programa ocupaba la tarjeta. Las épocas de CPU son del 23-12, con una sola medida.

- **CUDA:** forja-rs va unas 2 veces más rápido en `custom-training-loop`, 1,3 en `text-classification` (una sola ronda) y hasta 1,8 veces más lento en `mnist`.
- **Vulkan es el punto flojo de forja-rs:** `mnist` va de 2 a 3 veces más despacio que con Burn, y en `text-classification` también pierde. En `custom-training-loop` ganó una ronda y perdió la otra.
- **El arranque es más rápido con forja-rs.** Burn compila y afina sus núcleos la primera vez que se ejecuta un programa recién compilado: el primer `mnist` en CUDA tardó 224 s en total, con épocas de 13-20.

### Precisión en validación

| Ejemplo | forja-rs | Burn |
|---|---|---|
| `custom-training-loop`, 3 épocas en GPU | 97,0-97,3 % | 97,2-97,3 % |
| `mnist`, 3 épocas en GPU | 97,7-97,8 % | 97,6-97,9 % |
| `text-classification`, 3 épocas en GPU | 60,4-62,8 % | 57,0-60,7 % |

`text-classification` cambia varios puntos de una ejecución a otra, porque el ejemplo no fija la semilla. Con 5 épocas, tres ejecuciones en CUDA y Vulkan dieron 64,2-66,4 % con forja-rs y otras tres, 67,1-69,4 % con Burn. Para saber si era azar se entrenó el mismo modelo con los mismos lotes en el mismo orden:

| Prueba, en CUDA | Resultado |
|---|---|
| Mismos pesos iniciales, sin dropout, 300 pasos, 2 semillas | la pérdida de cada paso difiere en menos de 0,01 |
| Mismos pesos iniciales, con dropout, 3000 pasos, 2 semillas | 64,4 y 64,8 % con forja-rs; 64,7 y 64,6 % con Burn |
| Cada uno con sus pesos iniciales, 3000 pasos, 7 semillas | media de 67,6 % los dos; de 64,4 a 69,1 % y de 65,1 a 70,6 % |

### Cambios en los ejemplos

El dispositivo y las dependencias, más `set_device` en los dos cargadores de `custom-training-loop`.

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
