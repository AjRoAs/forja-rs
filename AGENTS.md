# Instructions for agents

forja-rs is a tensor, autograd and neural network library in Rust, imported as `forja`. This file is for
whoever changes it, and [its last section](#using-forja-from-another-program) for whoever only calls it.

## Rules

1. **No products here.** Models, tokenizers and samplers live in their own repositories (`inferllm-rs`,
   `transcribe-rs`...), which find this one at `../forja-rs`. What several of them need belongs here.
2. **A silent wrong number is the worst bug.** If an operation cannot be exact, or a gradient would lose its
   history, fail with a message instead.
3. **Compose first.** A new operation is made of those that exist. It gets a kernel of its own only when a
   measurement shows that it pays, and the composition stays as the fallback and as the test.
4. **Every device.** Code outside `src/backend/` never asks which device it runs on to get a right result.
5. **Compare with a reference** (PyTorch, ONNX, ggml...), gradients included, with NaN, infinities, empty
   shapes and sizes on both sides of every limit where the kernel changes. Never loosen a tolerance to pass:
   find the cause, and justify any tolerance with a calculation.
6. **Say what was not run.** Untested hardware is documented as untested.
7. **No new dependencies** in the core without asking. It must build with `cargo build` alone, without SDKs.

Code, comments, API documentation and commit messages are in English. The documents are in both languages: each
`README.md` in English with a `README.es.md`, and `docs/` in Spanish with `docs/en/`. Change both, and run
`python scripts/check_docs.py`. Only in Spanish: the plans (`PLAN`, `TAREAS*`, `HOJA_DE_RUTA`, `PARIDAD-PENDIENTE`,
`TECHO-PROMPTS-CUDA`) and `docs/operaciones/`.

## Where things are

| Path | What |
|---|---|
| `src/tensor.rs`, `src/tensor/` | `Tensor`: operations by topic, each with its gradient |
| `src/nn.rs`, `src/nn/` | Layers, `Module`, `Param`, LoRA, attention caches |
| `src/optim.rs`, `src/optim/` | Optimizers, schedules, clipping, loss scaling |
| `src/io.rs`, `src/io/` | safetensors, GGUF, `.pt`, `.bpk`; `Weights` opens any of them |
| `src/graph/` | ONNX: import, optimize, run, capture, export |
| `src/backend/mod.rs` | The `Backend` trait: 13 required methods, the rest optional |
| `src/backend/cpu*.rs` | CPU |
| `src/backend/gpu.rs`, `gpu/` | Vulkan, Metal, DX12 and WebGPU, in WGSL |
| `src/backend/native/` | CUDA, HIP and OpenCL, from the same C sources |
| `src/device.rs` | `Device`: ids, opening, listing |
| `crates/` | Optional crates: audio, data, metrics, training loop, RL, vision, remote devices, Burn backend, `no_std` |
| `tests/` | One file per subject; its first lines say which. Fixtures in `tests/data`, written by `scripts/gen_*.py` |
| `site/` | The web page, in English and in `es/` in Spanish: change both. `.github/workflows/pages.yml` adds `assets/*.svg` and publishes it |
| `docs/BACKENDS.md` | How each backend works, and why. Search it before touching one |
| `docs/PLAN.md`, `docs/TAREAS.md`, `docs/PENDIENTE.md` | What comes next, open tasks, known limits |

`crates/burn-forja` and `examples/embedded` are workspaces of their own: run cargo from inside them.

## Build and test

The whole suite takes long to build. Build once, only what the change touches, and use the `quick` profile:

```sh
cargo check                                                       # first, always
FORJA_TEST_DEVICES=cpu cargo test --profile quick --test tensor_ops   # one file, one device
FORJA_TEST_DEVICES=cuda:0,gpu:0 cargo test --profile quick --test linalg
cargo test --profile quick -p forja-train                         # an optional crate
cargo test --profile quick --no-default-features                  # without `std`
cargo clippy --all-targets
```

In PowerShell, set the variable first: `$env:FORJA_TEST_DEVICES = "cpu"`.

- **Without `FORJA_TEST_DEVICES`** a test runs on every device it finds, and may run out of video memory. With
  it, a device that does not exist is an error. `cargo run --example devices` lists the ids.
- **Test on every kind of device that the change reaches,** not only on the CPU. Say which ones were missing.
- **Never measure speed with `quick`.** Use `--release` and `scripts/bench_quiet.py`; see
  `docs/operaciones/LEEME.md`.
- **On Windows** some results differ from Linux: `docs/BACKENDS.md`, section «Windows».

## Traps

- **AMD's Vulkan compiler on Windows** reads 0 where an unrolled loop goes through a buffer backwards. Shaders
  without index checks must bound that index themselves: `docs/BACKENDS.md`, section «Windows».
- **C kernels and PTX.** CUDA runs PTX stored in `assets/cuda`, which carries a hash of its source. After
  editing a `.c` file in `src/backend/native/`, or the Rust that generates one, regenerate it: the table is in
  `docs/BACKENDS.md`, «Archivos generados». It needs NVRTC. Never edit the hash by hand.
- **`cargo fmt` rewrites more than 200 files,** because most were not written with it, and hides the real change.
  Do not run it as part of another change: follow the style of each file.
- **Sources are searched by lines.** `.gitattributes` keeps LF; CRLF breaks the kernels.
- **Local memory.** A Radeon gives an OpenCL work group 32 KiB. A kernel that takes more builds, and fails when
  launched.
- **Profiles hold launches back.** Code in `native/` that may wait for the GPU (copy, allocate, free, load a
  kernel, call a library) starts with `let _free = self.unheld();`, or two threads block forever.
- **`no_std`.** Files of the core start with `use std::prelude::v1::*;`, and files, threads and clocks go behind
  `#[cfg(feature = "std")]`. See `docs/EMBEBIDOS.md`.
- **Browsers cannot wait.** Reading values there needs the `_async` form.
- **Generated documents.** `ONNX.md`, `PARIDAD-BURN.md` and `OPERACIONES*.md`, in `docs/` and `docs/en/`, come from
  scripts named in their first lines. Change the script or its data, not the file.

## Adding things

**An operation:** write it in the file of its topic in `src/tensor/`, composed from others, so its gradients
come for free. Add its PyTorch values to the matching `scripts/gen_*_fixtures.py` and a test on all devices.

**A one-pass kernel:** add an optional method to `Backend` that returns `None` by default, and call it from the
operation with the composition as fallback. Test both against each other, and second derivatives in
`tests/second.rs`.

**A layer:** implement `Module`, with the parameter names and layouts of PyTorch so that its weights load.

**A public item:** document it. The first line says what it does; then shapes, when it panics or fails, and how
it differs from PyTorch if it does. The compiler warns about those without documentation: leave no warnings,
and build with the features that hide some (`-p forja-data --features full`, `-p forja-vision --all-features`).

## Before finishing

1. `cargo check` without warnings, `cargo clippy --all-targets` without new ones, and the tests of what
   changed, on the devices there are.
2. Update what the change makes false: `README.md` (what it includes, limits), `docs/COMPARATIVA.md`,
   `docs/PENDIENTE.md`, and the README of the crate, in both languages.
3. Code, tables or data from another project: add its notice to `THIRD_PARTY.md`.
4. Commit only your own files: others may be working in the same checkout. Look at `git status` first, and use
   a worktree if the tree does not build because of someone else's changes.
5. Commit or push only when asked.

## Using forja from another program

```toml
[dependencies]
forja = { package = "forja-rs", path = "../forja-rs" }
```

`cargo doc --open -p forja-rs` has the whole API, and its first page is a guide with examples that are tested.
What surprises those who come from PyTorch:

- **Shapes that do not match panic;** opening devices and reading files return `Result`. A GPU without memory
  panics too, unless the call is inside `forja::attempt`.
- **Gradients are returned,** not stored: `let grads = loss.backward();`, then `optimizer.step(&grads)`. There
  is no `zero_grad`.
- **Random numbers need a generator:** pass `&mut Rng::new(seed)`. The same seed gives the same bits on every
  device.
- **`item` and `to_vec` wait for the device.** Avoid them inside loops.
- **`Tensor::gelu` is the tanh approximation;** PyTorch's default is `gelu_erf`.
- **`true` in a mask means visible.**
- **Take the device from the user** with `forja::Setup` or `Device::open(id)`; `Device::best()` picks one.
- **Do not write readers, quantizers or kernels in a product** if forja has them: `io::Weights` opens every
  format, and `forja::custom` adds a kernel from outside.
