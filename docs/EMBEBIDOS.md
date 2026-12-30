# Microcontroladores y `no_std`

[English](en/EMBEBIDOS.md)

Sin su feature `std`, forja-rs compila sin la biblioteca estándar: tensores, capas y pesos en la CPU de un microcontrolador, en un solo hilo.

**Nunca se ha ejecutado en una placa real.** Lo probado corre en QEMU, que emula un Cortex-M4F (placa MPS2 AN386). QEMU comprueba resultados y memoria, no tiempos.

## Usarlo

```toml
[dependencies]
forja = { package = "forja-rs", path = "../forja-rs", default-features = false }
```

```rust,ignore
let device = Device::cpu();
let model = MiModelo::new(&mut Rng::new(0), &device);
io::load_params_from_bytes(include_bytes!("modelo.safetensors"), &model.params())?;
let y = no_grad(|| model.forward(&x));
```

El programa pone el asignador de memoria (`#[global_allocator]`) y el `#[panic_handler]`. Quien use `forja::submodules!` o `forja::config!` importa antes `alloc::{format, string::{String, ToString}, vec::Vec}`.

[`examples/embedded`](../examples/embedded) es un programa completo:

```sh
rustup target add thumbv7em-none-eabihf
cd examples/embedded
cargo run --release                 # MNIST en la placa emulada
cargo run --release --bin cases     # los casos de PyTorch de tests/cases
```

## Qué hay sin `std`

| Sí | No |
|---|---|
| Tensores, autograd, capas, pérdidas y optimizadores | GPU, NPU y navegador |
| Todos los tipos, también los cuantizados | Archivos: los pesos llegan como bytes |
| safetensors y `.bpk`, leer y escribir en memoria | GGUF, `.pt`, `io::Weights`, `io::Recipe` e `io::Remap` |
| `config!` desde y hacia texto | `forja::graph` (ONNX) |
| Álgebra lineal, FFT y convoluciones | `calibrate`, `profile`, `parallel`, `placement` y `Setup` |

Cambia también:

- **Productos:** un bucle propio sin SIMD ni copias, en lugar de `gemm`.
- **`exp`, `sin` y demás:** salen de `libm`, iguales en cualquier CPU.
- **`forja::attempt`** solo ejecuta la función: no hay `panic` que capturar.
- **`no_grad` y `autocast`** valen para todo el programa, no por hilo. Con un RTOS, no los uses en una tarea mientras otra entrena.
- **Las interrupciones no deben usar tensores:** los cerrojos esperan en un bucle, y una interrupción que pida uno ya tomado no acaba nunca.
- **Los avisos** (por ejemplo, un `f64` que pierde precisión) no se imprimen.

## En qué chips

Hace falta un asignador y operaciones atómicas de comparar e intercambiar.

| Objetivo | Chips | Estado |
|---|---|---|
| `thumbv7em-none-eabihf` | Cortex-M4F y M7F | Ejecutado en QEMU (M4F) |
| `thumbv7m-none-eabi` | Cortex-M3 | Solo compila |
| `thumbv8m.main-none-eabihf` | Cortex-M33 y M55 | Solo compila |
| `riscv32imac-unknown-none-elf` | RISC-V de 32 bits | Solo compila |
| `thumbv6m-none-eabi` | Cortex-M0 y M0+ | **No compila:** no tiene esas operaciones atómicas. Burn sí, con `portable-atomic` |

## Lo medido

Red de MNIST de 5.994 parámetros (dos convoluciones y una capa lineal), entrenada con `examples/mnist_small.rs`. La referencia es PyTorch en `f64`.

| Dónde | Imágenes | Misma clase que PyTorch | Mayor diferencia en las salidas |
|---|---|---|---|
| Cortex-M4F en QEMU | 4.000 | 4.000 | 1,7e-5 |
| PC sin `std` | 4.000 | 4.000 | 1,7e-5, **los mismos bits que la placa** |
| PC con `std` | 4.000 | 4.000 | 9,5e-6 |

- **Acierta** 3.926 de las 4.000, igual que PyTorch.
- **Con `std` los bits no coinciden**, porque el PC usa SIMD y multiplicación con suma fusionada.
- **Los 299 casos de PyTorch** de `tests/cases`, con sus gradientes, también pasan en la placa emulada.
- El repositorio guarda 100 de las imágenes. Las 4.000 se pasaron una vez, con `scripts/gen_embedded_fixtures.py DIR 4000`.

**Memoria:** 70 KB de RAM como máximo, más la pila, que no se ha medido. 25 KB son del modelo: los pesos se copian de la flash a la RAM.

**Flash:** depende de cómo se compile. De cada cifra, 107 KB son los pesos y las imágenes del ejemplo.

| `opt-level` | Flash | Instrucciones por imagen |
|---|---|---|
| `3` | 1.311 KB | 1,77 millones |
| `"s"`, y `3` en `forja-nostd` (el del ejemplo) | 768 KB | 1,78 millones |
| `"z"`, y `3` en `forja-nostd` | 654 KB | 2,17 millones |
| `"s"` en todo | 765 KB | 6,08 millones |

`forja-nostd` contiene los productos de matrices, donde se va casi todo el tiempo. Las instrucciones las cuenta QEMU: no son ciclos, y no dicen cuánto tardaría un chip.

**Por qué ocupa tanto:** el dispositivo es un `dyn Backend`, así que el enlazador conserva todas sus operaciones aunque el modelo use cuatro.

## Cómo está hecho

El crate [`forja-nostd`](../crates/forja-nostd) reúne lo que forja-rs usa de la biblioteca estándar, de Rayon y de `gemm`. Sin la feature `std` se importa con el nombre `std`, así que el resto del código es el mismo. Un archivo nuevo solo tiene que:

- empezar con `use std::prelude::v1::*;`, salvo que ya tenga `use super::*;`,
- usar `crate::rayon` y `crate::gemm`,
- poner tras `#[cfg(feature = "std")]` lo que toque archivos, hilos o relojes.

## Comprobarlo

```sh
python scripts/embedded.py                      # compila, ejecuta en QEMU y compara con esta máquina
cargo test --profile quick --no-default-features  # la suite sin `std`, en esta máquina
```

El primero necesita `qemu-system-arm` (paquete `qemu-system-arm` en Ubuntu).
