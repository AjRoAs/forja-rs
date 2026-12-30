# Using forja-rs from a Burn program

[Español](../MIGRAR-DE-BURN.md)

`crates/burn-forja` is a Burn backend. The program keeps using Burn's layers, optimizers, `Learner` and datasets; forja-rs does the computations. forja-rs does not depend on Burn: the crate has its own workspace.

## Changing device

You need **exactly Burn 0.23.0-pre.4**. The latest stable release, 0.22.1, does not accept outside backends.

```toml
[dependencies]
burn = { version = "=0.23.0-pre.4", features = ["external", "train", "vision"] }
burn-forja = { path = "../forja-rs/crates/burn-forja" }
```

```rust
use burn::tensor::Device;
use burn_forja::{Forja, ForjaDevice};

// Before: let device = Device::cuda(0);
let device = Device::external::<Forja>(ForjaDevice::Cuda(0))?;
```

| `ForjaDevice` | Text | What it is |
|---|---|---|
| `Cpu` | `cpu` | CPU |
| `Gpu(0)` | `gpu:0` | Vulkan, Metal or DX12 |
| `Cuda(0)`, `Hip(0)`, `OpenCl(0)` | `cuda:0`, `hip:0`, `opencl:0` | no SDK when compiling |
| `Xdna`, `Qnn`, `CoreMl` | `xdna`, `qnn`, `coreml` | NPU for large products; the rest, on the CPU. They require the `npu` feature |

`"cuda:0".parse::<ForjaDevice>()` serves to read it from the command line, `ForjaDevice::list()` gives the ones on the machine and `ForjaDevice::default()` is the first GPU, or the CPU if there is none.

**Create the device once and clone it.** Each call to `Device::external` gives a different device, and Burn does not mix tensors from two.

## What to watch out for

- **`Device::default()` is never forja-rs.** Burn chooses among the backends it carries inside. A program that uses it somewhere else fails with "not on the same device". It happens with data loaders without a device, as in the `custom-training-loop` example:

  ```rust
  DataLoaderBuilder::new(batcher)
      .batch_size(64)
      .set_device(device.clone()) // add
      .build(MnistDataset::train())
  ```

  With `SupervisedTraining` it is not needed: the `Learner` already sets it.
- **64 bits.** The CPU and the NPUs compute in `f64`, `i64` and `u64`. The GPUs store those types whole, but compute in 32 bits: `f64` is rounded and integers saturate. `device.supports_dtype` answers no.
- **Quantized weights.** They work, with Burn's formats and rounding, but they save nothing: the codes stay on the CPU and the device receives the values in `f32`. For that, use forja-rs directly (`Tensor::quantize`, GGUF).
- **Fusion.** Burn does not fuse operations in an outside backend. forja-rs does it on its own on CUDA, HIP, OpenCL and Vulkan ([how](BACKENDS.md#automatic-fusion)).
- **Batch normalization in training.** Burn composes it itself in an outside backend, with about 20 passes over the data.

## What has been checked

`scripts/burn_backend_tests.py` runs on forja-rs the tests with which Burn tests its backends: operations, gradients, attention, quantization and half precision.

| Device | Pass | Fail |
|---|---|---|
| `cpu` | 4688 | 4 |
| `cuda:0` | 4690 | 2 |
| `gpu:0` (Vulkan, NVIDIA) | 4688 | 4 |
| `gpu:1` (Vulkan, Radeon 880M) | 4688 | 4 |
| `hip:0`, `opencl:0` | 4690 | 2 |

The ones that fail:

| Test | Where | Reason |
|---|---|---|
| `interpolate3d::trilinear_does_not_mix_neighboring_nan_columns`, in `f32` and `f16` | all | forja-rs interpolates with a product by a weight matrix, where 0 × NaN = NaN: a NaN spreads to its whole line |
| `sign::should_preserve_sign_of_f32_subnormals`, in `f32` and `f16` | `gpu:0`, `gpu:1` | the Vulkan driver treats numbers smaller than 1.2e-38 as 0 |
| `powi::should_support_powi_i64_exponents_outside_i32` and `..._u64_exponent_above_i64_max` | `cpu` | Burn clips the exponent to 32 bits, so 3^(2^32) gives it 1. forja-rs gives the exact result modulo 2^64 |

Burn skips another 21, marked `ignore` in its code. On the GPUs, in addition, the 64-bit tests finish without checking anything, because forja-rs says it does not compute in those types.

`crates/burn-forja/tests/train.rs` trains the same network, with the same initial weights, on Burn's CPU backend and on each forja-rs device: the losses of 12 steps agree with less than 0.002 of difference.

## Accuracy and timings

Burn's examples trained with each backend, 24-12-2026. Seconds per epoch, not counting the first one, which includes compiling the kernels. 10-core Zen 5 Ryzen and RTX 5060 Ti, also on Vulkan. On GPU, two alternating rounds of 3 epochs: the first / the second.

| Example | | forja-rs | Burn |
|---|---|---|---|
| `custom-training-loop` (convolutions, batches of 64) | CUDA | **2.2-2.6** / **5.4** | 5.2-5.4 / 10-13 |
| | Vulkan | **6.6-10** / 28-31 | 12-13 / **12-26** |
| | CPU | **21** | 77 |
| `mnist` (with batch normalization, batches of 256) | CUDA | 17-20 / 23-30 | **13-20** / **13-20** |
| | Vulkan | 29-37 / 60-99 | **13-14** / **26-30** |
| | CPU | **736** | 1322 |
| `text-classification` (transformer, AG News) | CUDA | **27-28** / 59-76 | 35-44 / out of memory |
| | Vulkan | 97-98 / 109-117 | out of memory / **46-89** |
| | CPU, seconds per step | **2.0-4.2** | 5.9-6.1 |

**They are only indicative.** The machine and the GPU were working at the same time for other programs, with a load of 7 to 36 for 20 threads. The second round caught more load than the first, so only cells of the same round are compared. "Out of memory" is a Burn run that failed because another program was occupying the card. The CPU epochs are from 23-12, with a single measurement.

- **CUDA:** forja-rs is about 2 times faster in `custom-training-loop`, 1.3 in `text-classification` (a single round) and up to 1.8 times slower in `mnist`.
- **Vulkan is the weak point of forja-rs:** `mnist` runs 2 to 3 times slower than with Burn, and it also loses in `text-classification`. In `custom-training-loop` it won one round and lost the other.
- **Startup is faster with forja-rs.** Burn compiles and tunes its kernels the first time a freshly compiled program runs: the first `mnist` on CUDA took 224 s in total, with epochs of 13-20.

### Validation accuracy

| Example | forja-rs | Burn |
|---|---|---|
| `custom-training-loop`, 3 epochs on GPU | 97.0-97.3% | 97.2-97.3% |
| `mnist`, 3 epochs on GPU | 97.7-97.8% | 97.6-97.9% |
| `text-classification`, 3 epochs on GPU | 60.4-62.8% | 57.0-60.7% |

`text-classification` changes by several points from one run to another, because the example does not set the seed. With 5 epochs, three runs on CUDA and Vulkan gave 64.2-66.4% with forja-rs and another three, 67.1-69.4% with Burn. To find out whether it was chance, the same model was trained with the same batches in the same order:

| Trial, on CUDA | Result |
|---|---|
| Same initial weights, no dropout, 300 steps, 2 seeds | the loss of each step differs by less than 0.01 |
| Same initial weights, with dropout, 3000 steps, 2 seeds | 64.4 and 64.8% with forja-rs; 64.7 and 64.6% with Burn |
| Each with its own initial weights, 3000 steps, 7 seeds | mean of 67.6% both; from 64.4 to 69.1% and from 65.1 to 70.6% |

### Changes in the examples

The device and the dependencies, plus `set_device` in the two loaders of `custom-training-loop`.

## Burn code older than 0.22

Up to 0.21, tensors and modules carried the backend as a type parameter. burn-forja is no use there: the code has to be moved to the current API, with any backend.

| Before | Now |
|---|---|
| `Tensor<B, 2>`, `Tensor<B, 1, Int>` | `Tensor<2>`, `Tensor<1, Int>` |
| `struct Model<B: Backend> { fc: Linear<B> }` | `struct Model { fc: Linear }` |
| `fn new(device: &B::Device)` | `fn new(device: &Device)` |
| `type B = Autodiff<Wgpu>` | `let device = device.autodiff()` |
| `B::seed(42)` | `device.seed(42)` |
| `NdArray`, `LibTorch` | they no longer exist after 0.22 |

**There is no layer for the old code, and it is not worth making one.** The backend contract of 0.18 is different, so it would be a second crate to maintain for an unsupported version. The only product of the family that used that version, transcribe-rs, already has its branch on forja-rs without Burn.

## Moving to a new version of Burn

1. Change the version in `crates/burn-forja/Cargo.toml`, in the five lines.
2. `cargo test --release` inside `crates/burn-forja`. The compile errors say what has changed in the contract.
3. Clone Burn at that version and run `python3 scripts/burn_backend_tests.py CLONE cpu cuda:0 gpu:0`. The script modifies the clone, and fails with a clear message if it does not find what it has to change.
