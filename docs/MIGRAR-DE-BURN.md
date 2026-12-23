# Usar forja desde un programa de Burn

`crates/burn-forja` es un backend de Burn. El programa sigue usando las capas, los optimizadores, el `Learner` y los datasets de Burn; forja hace los cálculos. forja no depende de Burn: el crate tiene su propio workspace.

## Cambiar de dispositivo

Hace falta **Burn 0.23.0-pre.4 exacta**. La última estable, 0.22.1, no admite backends de fuera.

```toml
[dependencies]
burn = { version = "=0.23.0-pre.4", features = ["external", "train", "vision"] }
burn-forja = { path = "../forja/crates/burn-forja" }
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

- **`Device::default()` nunca es forja.** Burn elige entre los backends que lleva dentro. Un programa que lo use en otro sitio falla con «not on the same device». Pasa con los cargadores de datos sin dispositivo, como en el ejemplo `custom-training-loop`:

  ```rust
  DataLoaderBuilder::new(batcher)
      .batch_size(64)
      .set_device(device.clone()) // añadir
      .build(MnistDataset::train())
  ```

  Con `SupervisedTraining` no hace falta: el `Learner` ya lo pone.
- **64 bits.** La CPU y las NPU calculan en `f64`, `i64` y `u64`. Las GPU guardan esos tipos enteros, pero calculan en 32 bits: `f64` se redondea y los enteros saturan. `device.supports_dtype` responde que no.
- **Pesos cuantizados.** Funcionan, con los formatos y el redondeo de Burn, pero no ahorran nada: los códigos se quedan en la CPU y el dispositivo recibe los valores en `f32`. Para eso, usa forja directamente (`Tensor::quantize`, GGUF).
- **Sin fusión.** Burn fusiona operaciones en sus backends de GPU; en los de fuera, no.
- **Índices.** En GPU, `select_assign`, `gather_nd`, `scatter_nd`, las máscaras y `scatter` con más de 4 valores por fila leen los índices en la CPU, y eso espera a la GPU.

## Qué se ha comprobado

`scripts/burn_backend_tests.py` ejecuta sobre forja los tests con los que Burn prueba sus backends: operaciones, gradientes, atención, cuantización y media precisión.

| Dispositivo | Pasan | Fallan |
|---|---|---|
| `cpu` | 4688 | 4 |
| `cuda:0` | 4690 | 2 |
| `gpu:0` (Vulkan, NVIDIA) | 4688 | 4 |

Los que fallan:

| Test | Dónde | Motivo |
|---|---|---|
| `interpolate3d::trilinear_does_not_mix_neighboring_nan_columns`, en `f32` y `f16` | todos | forja interpola con un producto por una matriz de pesos, donde 0 × NaN = NaN: un NaN se extiende a toda su línea |
| `sign::should_preserve_sign_of_f32_subnormals`, en `f32` y `f16` | `gpu:0` | el controlador de Vulkan trata como 0 los números menores de 1,2e-38 |
| `powi::should_support_powi_i64_exponents_outside_i32` y `..._u64_exponent_above_i64_max` | `cpu` | Burn recorta el exponente a 32 bits, así que 3^(2^32) le da 1. forja da el resultado exacto módulo 2^64 |

Burn salta otros 21, marcados `ignore` en su código. En las GPU, además, los tests de 64 bits terminan sin comprobar nada, porque forja dice que no calcula en esos tipos.

`crates/burn-forja/tests/train.rs` entrena la misma red, con los mismos pesos iniciales, en el backend de CPU de Burn y en cada dispositivo de forja: las pérdidas de 12 pasos coinciden con menos de 0,002 de diferencia.

@TIEMPOS@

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

**No hay una capa para el código antiguo, y no compensa hacerla.** El contrato de los backends de la 0.18 es otro, así que sería un segundo crate que mantener para una versión sin soporte. El único producto de la familia que usaba esa versión, transcribe-rs, ya tiene su rama sobre forja sin Burn.

## Pasar a una versión nueva de Burn

1. Cambia la versión en `crates/burn-forja/Cargo.toml`, en las cinco líneas.
2. `cargo test --release` dentro de `crates/burn-forja`. Los errores de compilación dicen qué ha cambiado en el contrato.
3. Clona Burn en esa versión y ejecuta `python3 scripts/burn_backend_tests.py CLON cpu cuda:0 gpu:0`. El script modifica el clon, y falla con un mensaje claro si no encuentra lo que tiene que cambiar.
