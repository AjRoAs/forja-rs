# Microcontrollers and `no_std`

[Español](../EMBEBIDOS.md)

Without its `std` feature, forja-rs compiles without the standard library: tensors, layers and weights on the CPU of a microcontroller, in a single thread.

**It has never been run on a real board.** What has been tested runs in QEMU, which emulates a Cortex-M4F (MPS2 AN386 board). QEMU checks results and memory, not timings.

## Using it

```toml
[dependencies]
forja = { package = "forja-rs", path = "../forja-rs", default-features = false }
```

```rust,ignore
let device = Device::cpu();
let model = MyModel::new(&mut Rng::new(0), &device);
io::load_params_from_bytes(include_bytes!("model.safetensors"), &model.params())?;
let y = no_grad(|| model.forward(&x));
```

The program provides the memory allocator (`#[global_allocator]`) and the `#[panic_handler]`. Whoever uses `forja::submodules!` or `forja::config!` first imports `alloc::{format, string::{String, ToString}, vec::Vec}`.

[`examples/embedded`](../../examples/embedded) is a complete program:

```sh
rustup target add thumbv7em-none-eabihf
cd examples/embedded
cargo run --release                 # MNIST on the emulated board
cargo run --release --bin cases     # the PyTorch cases in tests/cases
```

## What there is without `std`

| Yes | No |
|---|---|
| Tensors, autograd, layers, losses and optimizers | GPU, NPU and browser |
| All types, including the quantized ones | Files: the weights arrive as bytes |
| safetensors and `.bpk`, reading and writing in memory | GGUF, `.pt`, `io::Weights`, `io::Recipe` and `io::Remap` |
| `config!` from and to text | `forja::graph` (ONNX) |
| Linear algebra, FFT and convolutions | `calibrate`, `profile`, `parallel`, `placement` and `Setup` |

This also changes:

- **Products:** an own loop without SIMD or copies, instead of `gemm`.
- **`exp`, `sin` and the rest:** they come from `libm`, the same on any CPU.
- **`forja::attempt`** only runs the function: there is no `panic` to catch.
- **`no_grad` and `autocast`** apply to the whole program, not per thread. With an RTOS, do not use them in one task while another one trains.
- **Interrupts must not use tensors:** the locks wait in a loop, and an interrupt that asks for one already taken never finishes.
- **Warnings** (for example, an `f64` that loses precision) are not printed.

## On which chips

An allocator and atomic compare-and-swap operations are needed.

| Target | Chips | Status |
|---|---|---|
| `thumbv7em-none-eabihf` | Cortex-M4F and M7F | Run in QEMU (M4F) |
| `thumbv7m-none-eabi` | Cortex-M3 | Only compiles |
| `thumbv8m.main-none-eabihf` | Cortex-M33 and M55 | Only compiles |
| `riscv32imac-unknown-none-elf` | 32-bit RISC-V | Only compiles |
| `thumbv6m-none-eabi` | Cortex-M0 and M0+ | **Does not compile:** it does not have those atomic operations. Burn does, with `portable-atomic` |

## What was measured

MNIST network with 5,994 parameters (two convolutions and one linear layer), trained with `examples/mnist_small.rs`. The reference is PyTorch in `f64`.

| Where | Images | Same class as PyTorch | Largest difference in the outputs |
|---|---|---|---|
| Cortex-M4F in QEMU | 4,000 | 4,000 | 1.7e-5 |
| PC without `std` | 4,000 | 4,000 | 1.7e-5, **the same bits as the board** |
| PC with `std` | 4,000 | 4,000 | 9.5e-6 |

- **It gets right** 3,926 of the 4,000, the same as PyTorch.
- **With `std` the bits do not match**, because the PC uses SIMD and fused multiply-add.
- **The 299 PyTorch cases** in `tests/cases`, with their gradients, also pass on the emulated board.
- The repository keeps 100 of the images. The 4,000 were run once, with `scripts/gen_embedded_fixtures.py DIR 4000`.

**Memory:** 70 KB of RAM at most, plus the stack, which has not been measured. 25 KB belong to the model: the weights are copied from flash to RAM.

**Flash:** depends on how it is compiled. Of each figure, 107 KB are the weights and images of the example.

| `opt-level` | Flash | Instructions per image |
|---|---|---|
| `3` | 1,311 KB | 1.77 million |
| `"s"`, and `3` in `forja-nostd` (the one in the example) | 768 KB | 1.78 million |
| `"z"`, and `3` in `forja-nostd` | 654 KB | 2.17 million |
| `"s"` everywhere | 765 KB | 6.08 million |

`forja-nostd` contains the matrix products, where almost all the time goes. The instructions are counted by QEMU: they are not cycles, and they do not say how long a chip would take.

**Why it takes so much space:** the device is a `dyn Backend`, so the linker keeps all its operations even if the model uses four.

## How it is built

The [`forja-nostd`](../../crates/forja-nostd) crate gathers what forja-rs uses from the standard library, from Rayon and from `gemm`. Without the `std` feature it is imported under the name `std`, so the rest of the code is the same. A new file only has to:

- start with `use std::prelude::v1::*;`, unless it already has `use super::*;`,
- use `crate::rayon` and `crate::gemm`,
- put behind `#[cfg(feature = "std")]` whatever touches files, threads or clocks.

## Checking it

```sh
python scripts/embedded.py                      # compiles, runs in QEMU and compares with this machine
cargo test --profile quick --no-default-features  # the suite without `std`, on this machine
```

The first one needs `qemu-system-arm` (`qemu-system-arm` package on Ubuntu).
