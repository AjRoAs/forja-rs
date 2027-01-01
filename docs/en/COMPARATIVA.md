# forja-rs versus PyTorch and Burn

[Español](../COMPARATIVA.md)

December 2026: PyTorch 2.16.0 and Burn 0.23.0-pre.4. forja-rs is much smaller than both; this table says what is missing. The complete list of Burn's API, function by function, is in [PARIDAD-BURN.md](PARIDAD-BURN.md).

- ✅ included
- 🟡 partial or untested on that hardware
- ❌ not there

## Hardware

| | forja-rs | PyTorch | Burn |
|---|---|---|---|
| CPU | ✅ | ✅ | ✅ |
| CUDA | ✅ | ✅ | ✅ |
| ROCm / HIP | ✅ | ✅ | ✅ |
| Metal | 🟡 untested | ✅ MPS | ✅ |
| Vulkan | ✅ | 🟡 inference only, with ExecuTorch | ✅ |
| OpenCL | ✅ | ❌ | ❌ |
| Intel GPU | 🟡 untested | ✅ XPU | ✅ Vulkan |
| Browser (WebGPU) | ✅ Chrome and Firefox on Linux | 🟡 experimental, with ExecuTorch | ✅ |
| Browser (WebGL 2) | ✅ inference; tested on Linux | ❌ | ❌ WebGPU only, or CPU in WebAssembly |
| AMD NPU | ✅ matrix products only | ❌ | ❌ |
| Intel NPU | 🟡 untested; whole ONNX models with OpenVINO | 🟡 inference only, with ExecuTorch | ❌ |
| Apple NPU | 🟡 never run | 🟡 inference only, with ExecuTorch | ❌ |
| Qualcomm NPU | 🟡 only in an emulator; whole ONNX models | 🟡 inference only, with ExecuTorch | ❌ |
| Google Coral (Edge TPU) | 🟡 never run; whole 8-bit ONNX models | 🟡 only by exporting to TensorFlow Lite with other tools | ❌ |
| Builds without SDKs or C++ | ✅ | ❌ | 🟡 depends on the backend: ROCm needs the HIP headers |
| Devices without an operating system (`no_std`) | 🟡 on CPU, with [training and all types](EMBEBIDOS.md); tested only in QEMU, and not on Cortex-M0 | 🟡 with ExecuTorch | ✅ on CPU, with `burn-flex`, also on Cortex-M0; its tests compile for ARM but run on the PC |

ExecuTorch is a project separate from PyTorch to run already trained models. ❌ means that it does not appear in the official documentation; there may be third-party extensions.

## Features

| | forja-rs | PyTorch | Burn |
|---|---|---|---|
| Autograd | ✅ | ✅ | ✅ |
| Second derivatives | ✅ `backward_graph`, `hessian`, `jacobian` and `jvp`, except in CTC and RNN-T ([detail](BACKENDS.md#second-derivatives)) | ✅ | ❌ its documentation says there are only first-order ones |
| Data types | 🟡 `f32`, `f16`, `bf16`, `f64`, four `float8`, `float4`, integers from 2 to 64 bits and `bool`; computation in `f32`/`i32`, and in `f64`/`i64`/`u64` on CPU and NPU, not on GPU | ✅ | ✅ |
| GPTQ, AWQ, bitsandbytes, NVFP4 and MX weights | ✅ reads the Hugging Face ones; calibrates GPTQ and AWQ | ✅ with one library per format | 🟡 quantizes to MXFP4 and NVFP4; does not read GPTQ, AWQ or bitsandbytes |
| Quantization | 🟡 weights in 22 GGUF formats, with importance matrix; own scheme for weights and activations, calibration and whole models, without saving their codes to a file; integer products on CPU only; per-tensor QAT (`Tensor::fake_quantize`), without applying it to a whole model | ✅ | 🟡 own scheme, calibration and whole models; no QAT or integer products, according to its book |
| Operation compilation or fusion | 🟡 automatic fusion of elementwise chains on GPU, also when training ([times](#automatic-fusion)), and capture of a model as a graph; there is no fusion on CPU. ONNX graphs: folding of constants and normalizations, `MatMul`+`Add` and transposes fused; compiled whole by QNN and OpenVINO | ✅ | ✅ |
| Per-layer profiling | ✅ per layer and kernel, with gradients, on the device clock and within its limit; it can be saved and compared. One GPU at a time | ✅ `torch.profiler` | ✅ `burn-instrument`, also with several GPUs |
| Catchable GPU errors | ✅ `forja::attempt` | ✅ `torch.cuda.OutOfMemoryError` | ✅ `Result` in reads |
| Compiled kernels on disk | ✅ HIP, OpenCL, Vulkan and CUDA's own | ✅ those of `torch.compile`; the others already come compiled | ✅, and the variants chosen by measuring |
| Several GPUs | 🟡 by data, by layers (also pipelined), by tensors and across processes ([how](BACKENDS.md#training-on-several-devices)); the optimizer state is split across processes (`ShardedOptimizer`, and `Learner::shard_optimizer` in `forja-train`). Untested with two identical GPUs | ✅ | ✅ split tensors, experimental |
| One model across CPU, GPU and NPU, for inference | ✅ by blocks, by hand, according to free memory or by measuring; and different networks at once, each on its own device | 🟡 accelerate's `device_map`, by memory and without measuring | 🟡 by hand, moving modules and tensors |
| Resume a training run | ✅ model, optimizer and generator in one file; resumed it gives the same weights, bit for bit. With `ShardedOptimizer`, in your own loop, one shard per process is also saved | ✅ | ✅ |
| Gradients of only some tensors | ✅ `Tensor::backward_to`; does not compute the others | ✅ `torch.autograd.grad` | ❌ `backward` computes all of them; avoided with `detach` |
| Gradient clipping | ✅ by the joint norm, by each parameter's norm and by value | ✅ | ✅ |
| Learning rate schedulers | ✅ step, exponential, cosine, linear, sequential, Noam, product, sum and mean, `OneCycleLR` (momentum too) and `ReduceLROnPlateau` (`Plateau`) | ✅ | 🟡 step, exponential, cosine, linear, sequential, Noam and combined; ❌ `ReduceLROnPlateau`, `OneCycleLR` |
| Parameter groups | ✅ `Groups` and `ParamGroup`: another optimizer, rate or decay per group, chosen by name, pattern or submodule | ✅ | ✅ |
| Mixed precision | 🟡 master copy in `f32`, optimizer state in `bf16`/`f16` and dynamic loss scaling (`LossScaler`); `autocast` for products on CUDA, HIP and Vulkan, and for convolutions (when training, on CUDA only); no quantized state | ✅ AMP | 🟡 master copy and state in another type, also quantized; no loss scaling |
| Activation recomputation (*gradient checkpointing*) | ✅ `Tensor::checkpoint` | ✅ | ✅ |
| LoRA | ✅ on linear, convolution, embedding and recurrent layers, also over quantized weights (QLoRA) and with dropout, layer by layer or by name groups. Reads those of PEFT and llama.cpp (`io::Adapter`), merges them or keeps them apart, and saves its own as PEFT does (`io::save_lora`) | ✅ with PEFT | ✅ LoRA and QLoRA, on the whole model or by parameter groups |
| Import ONNX | ✅ whole models on any device or [split across several](#a-split-onnx-model), with subgraphs, sequences and functions of the file; all the operators that Burn imports. No text strings; the importer turns 64-bit types into 32-bit ones, on CPU too. Training an imported one (`TrainingSession`), with 131 operators: no subgraphs or quantized ones | ❌ export only | ✅ by generating Rust code; the model can be trained |
| Save to ONNX | ✅ models written in forja-rs, with a free batch size and the weights with their names ([detail](BACKENDS.md#saving-them-as-onnx)); the other sizes are fixed | ✅ with several free axes | ✅ `OnnxExporter` |
| Open any format with a single function | ✅ `io::Weights`: safetensors, GGUF, `.pt` and `.bpk`, memory-mapped (zero copies on CPU, direct upload to GPU), also split ones, quantizing on read with rules by name | ❌ one function or library per format | 🟡 `burn-store`: safetensors, `.pt` and `.bpk`, one type per format |
| safetensors | ✅ | ✅ with its library | ✅ |
| GGUF | ✅ reads and writes | 🟡 reads, with `transformers`, converting to `f32` | ❌ |
| Load `.pt` | ✅ zip, *legacy* and TAR, without executing code; tensors read when requested | ✅ | ✅ |
| Rename, filter and partially load | ✅ `io::Remap`, with regular expressions | 🟡 by hand or with `strict=False` | ✅ `burn-store` |
| Burn format (`.bpk`) | ✅ reads and writes | ❌ | ✅ |
| Data loading | ✅ `forja-data`: batches on several threads, reproducible order, resumption at the same batch, folders, SQLite, Parquet and Hugging Face without Python | ✅ `torch.utils.data`; the sources, with other libraries | ✅ `burn-dataset`; Hugging Face with Python |
| Metrics | ✅ those of `burn-train`: classification, regression, text, image, LPIPS, DISTS, FID, A-FINE and system ones ([crate `forja-metrics`](../../crates/forja-metrics/README.md)); the same by batches as all at once | 🟡 with other libraries (torchmetrics) | ✅ |
| Training loop with dashboard | ✅ optional crate `forja-train`: background checkpoints, bit-for-bit resumption mid-epoch, early stopping, several devices and dashboard ([overhead](#training-loop)) | 🟡 with other libraries | ✅ |
| Linear algebra | ✅ LU, QR, SVD, Cholesky, `solve`, `det` and norms, with gradients; on the RTX with its own kernels, and on the rest [depending on size](BACKENDS.md#linear-algebra) ([times](#linear-algebra)). Also `eigh`, `pinv`, `lstsq`, `slogdet`, `matrix_exp`, `matrix_power`, `matrix_rank` and triangular systems. No `eig` | ✅ | ✅ |
| Vision: morphology, NMS, connected components | ✅ crate `forja-vision` ([times](#vision-against-opencv)) | 🟡 NMS, with torchvision | ✅ |
| Audio: mel filters, Whisper's and NeMo's log-mel, Kaldi's fbank | ✅ crate `forja-audio`, checked on CPU | ✅ with torchaudio and transformers | ❌ |
| Reinforcement learning | ✅ optional crate [`forja-rl`](../../crates/forja-rl/README.md): environments, memory, DQN, PPO, A2C, SAC, parallel environments and inference on a thread; with DQN it solves CartPole with 10 of 10 seeds | ✅ with TorchRL | ✅ |
| Tensors on another machine | ✅ optional crate [`forja-remote`](../../crates/forja-remote/README.md): `remote:HOST:N`, also from the browser ([times](#a-remote-device)), and with direct copy between servers. Unencrypted, and tested only between processes on one machine | ✅ RPC | ✅ encrypted with Iroh, and with direct copy between servers |
| Measuring links and traffic between layers, and choosing the split | ✅ `forja::links` and `forja::flow`, also with ONNX and other machines; untested on a real network ([how](BACKENDS.md#measuring-links-and-choosing-the-split)) | not checked | not checked |

## Layers and optimizers

| | forja-rs | PyTorch | Burn |
|---|---|---|---|
| Linear, embedding, dropout | ✅; composed `EmbeddingBag` with documented limits, validated on CPU | ✅ | ✅ |
| Activations | ✅ all of Burn's, with PyTorch's values and gradients at the edges too | ✅ | ✅ |
| Initializers | ✅ constant, uniform, normal, truncated normal, Kaiming, Xavier and orthogonal, applied to the already created layer | ✅ | ✅ no truncated normal; also at construction |
| Modules | ✅ traverse layers, summary, freeze, move between devices, training mode, reparameterize and JSON configuration; without `derive`, with the `submodules!` macro | ✅ | ✅ with `derive` |
| Convolution | ✅ 1D, 2D, 3D, transposed and deformable, with groups and dilation | ✅ | ✅ |
| Pooling | ✅ max (with indices), average, adaptive and Lp, from 1D to 3D; `MaxUnpool` and `RoiAlign`. Composed `FractionalMaxPool` 2D/3D for `f32`/`f64`, validated on CPU | ✅ | ✅ |
| Normalization | ✅ Layer (with or without bias), Batch, Group, Instance, RMS, Lp and local response; `SyncBatchNorm` and `SpectralNorm` validated on CPU. `SyncBatchNorm` requires a collective backward and does not support second derivatives; with uneven batches it requires scaling the loss before backward ([detail](PENDIENTE.md)). LoRA adapters under `SpectralNorm` are merged after `into_inner()`; their quantization is not supported | ✅ | ✅ |
| Interpolation | ✅ nearest, linear, cubic and Lanczos, with antialias; `grid_sample` and `affine_grid` | ✅ | 🟡 no antialias |
| Indices, sorting and masks | ✅ `gather`, `scatter`, `topk`, `sort`, `median`, `where`, `unique`, `nonzero`, `gather_nd`, `mask_select`, strided slices (`s![1..3, ..;2]`). Indices do not leave the device; `unique` and masks read on the CPU how many elements there are | ✅ | 🟡 no `unique` |
| Math | ✅ trigonometric, hyperbolic and their inverses, `fmod`, `remainder`, bit operations and exact integer powers, `cummax`, `var`, `cov` | ✅ | ✅ |
| Attention and transformer | ✅ self-attention, cross-attention, GQA and latent attention (MLA, `nn::LatentAttention`); masks, `softcap`, sliding window, RoPE (with YaRN and NTK), ALiBi bias validated on CPU, KV cache, batched and paged caches, and `KvPool` for sequences that enter and leave a batch; encoder and decoder, also step by step; in one pass only without mask or gradients | ✅ | ✅ |
| Recurrent and state models | ✅ LSTM (also with peepholes), GRU and RNN, multilayer and bidirectional, with initial state, clipping and other activations; Mamba (`Tensor::selective_scan`, `nn::Mamba` with cache) and Mamba 2 (`Tensor::mamba2_scan`, `nn::Mamba2`), RWKV 6 (`Tensor::wkv`, `nn::RwkvBlock` with cache) and 7 (`Tensor::wkv7`, `nn::Rwkv7Block`) and sparse MoE (`nn::Moe`, `nn::GatedFeedForward`, balancing loss, and the routing with sigmoid and bias of DeepSeek V3, `nn::SigmoidRouter`) | ✅ RNN/GRU/LSTM; MoE, Mamba and RWKV in separate libraries | ✅ RNN/GRU/LSTM; ❌ MoE, Mamba and RWKV |
| FFT and windows | ✅ fast FFT of any length, real and complex, STFT and its inverse; over several axes, `hfft`; Hann, Hamming, Blackman, Bartlett and Kaiser. On WebGL, with a matrix or on the CPU | ✅ | ✅ |
| Special functions | ✅ `lgamma`, `digamma`, `polygamma`, `erfinv`, `i0`, `i1`, `sinc`, `xlogy`, `igamma`, `zeta` | ✅ and more Bessel functions and polynomials | not checked |
| Statistics and search | ✅ `quantile`, `histogram`, `bincount`, `kthvalue`, `mode`, `searchsorted`, `isin`, `cdist`, NaN-free means and sums | ✅ | not checked |
| Distributions | ✅ `forja::distribution`: normal, uniform, categorical, Bernoulli, gamma, beta and Dirichlet, with density, entropy and KL; samples of the continuous ones give gradients to the parameters | ✅ many more | not checked |
| Custom operations | ✅ kernels in Rust, WGSL and C, with gradient | ✅ | ✅ |
| Loss functions | ✅ Burn's 18 (`forja::loss`), with CTC and RNN-T; also `multilabel_margin`, `multilabel_soft_margin`, `triplet_margin_with_distance` and `AdaptiveLogSoftmaxWithLoss`, validated on CPU; the first and the last read the targets on the CPU | more than 20; RNN-T, with torchaudio | 18 |
| Optimizers | 19: SGD (with Nesterov), Adam, AdamW (with AMSGrad and cautious decay), AdaGrad, RMSprop, Adafactor, LAMB, Adan, Lion, Muon, L-BFGS, RAdam, NAdam, Adamax, Adadelta, ASGD, Rprop, LARS and 8-bit Adam; of PyTorch's, SparseAdam is missing | 15 | 11: those of forja-rs up to L-BFGS |

The operations in the table are checked against PyTorch, with gradients, in `tests/torch_ops.rs` (fixtures from `scripts/gen_ops_fixtures.py`) and `tests/tensor_ops.rs` (`scripts/gen_tensor_fixtures.py`). The losses, in `tests/losses.rs` (`scripts/gen_loss_fixtures.py`), in `f32` and `f64`; CTC and RNN-T, in addition, against the sum of all possible alignments. The new cases of `multilabel_soft_margin` and the custom distance have been checked on CPU, in `f32`; validating them on the other devices is still pending. The schedulers, gradient clipping and LoRA (with PEFT's formulas), in `tests/training.rs` (fixtures from `scripts/gen_train_fixtures.py`). The optimizers, the new schedulers, `Plateau` and loss scaling, in `tests/optim.rs`: 8 training steps of an MLP against PyTorch, timm (LAMB, Adan, Lion) and transformers (Adafactor), on each device, and resuming each optimizer gives the same weights, bit for bit (fixtures from `scripts/gen_optim_fixtures.py`).

## ONNX operators

The official operator tests of ONNX 1.24.0: 2228, for 206 operators. Each one is a small model, and since this change the **importer** (`forja::graph`) reads them: before, `examples/onnx_ops` computed each operator on its own and the importer had only 77. The complete list is in [ONNX.md](ONNX.md).

| | 6562e44 | f4580d6 | df30c41 | New types | With the importer |
|---|---|---|---|---|---|
| All tests | 794 (35.6%) | 1623 (72.8%) | 1705 (76.5%) | 1868 (83.8%) | **2156 (96.8%)** |
| Operators with all their tests passing | 60 of 206 | 133 of 206 | 145 of 206 | 148 of 206 | **191 of 206** |

The 72 that fail on CPU (on Vulkan, CUDA and HIP there are 76, and on OpenCL, 74; the difference is other `DFT`s):

- **26 use text strings,** which forja-rs does not have: `StringConcat`, `StringSplit`, `StringNormalizer`, `RegexFullMatch`, `LabelEncoder` and two of `Equal`. Burn does not import the first four either.
- **12 are `LogSoftmax` expanded into separate operations,** in `f32` and `f64`: `1 + 8,5e-18` rounds to 1 even in double precision. The `LogSoftmax` operator does pass.
- **11 are for `Attention` in `bf16` and `f16`:** forja-rs computes in `f32` and the reference rounds at each step, so they differ in the last bit.
- **9 are for `ImageDecoder`** (JPEG, PNG, WebP...): it requires decoders that the core is not going to carry.
- **6 need 64 bits or 32-bit unsigned integers:** `BitCast`, `BitShift` and `Pack` with values that do not fit in `i32`, and `Log1p` in `f64` near -1. On CPU tensors already compute in 64 bits and `Tensor::log1p` gives the correct value; what is missing is for the importer to stop converting them to 32.
- **4 are for `float8e8m0`,** a type that forja-rs does not have.
- **4 are 10-point `DFT`s:** they expect a 0 with a tolerance of 1e-7 and the FFT in `f32` gives between 2e-7 and 2e-6, with outputs of up to 945. SciPy's FFT in `f32` fails in the same cases; PyTorch's passes them and fails on the inverse. The matrix product that was there before gave the exact 0 on those, and not on the two inverses, which now pass on CPU.

Precision matters: `log_softmax` and `logsumexp` leave the max term out of the sum and use `ln_1p`, so `log_softmax([0, -18, -20])` gives `-1,7e-8` as in `float64`; PyTorch in `f32` gives 0.

## Times

Each operation against PyTorch is in [OPERACIONES.md](OPERACIONES.md); against JAX, ONNX Runtime, Burn, CuPy, SciPy and ggml, in
[OPERACIONES-LIBRERIAS.md](OPERACIONES-LIBRERIAS.md), with a summary per device.

Best of 7 measurements, in milliseconds. Lower is better. 10-core Ryzen Zen 5 and RTX 5060 Ti. Each measurement ends by reading one element of the result, so it includes waiting for the GPU, in forja-rs (`examples/bench`) and in PyTorch (without TF32).

| Operation | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA | forja-rs Vulkan |
|---|---|---|---|---|---|
| Matrices 2048x2048 | **20** | 26 | 1.39 | **1.13** | 4.3 |
| conv2d, 64 filters 3x3 | **2.1** | 2.5 | 0.21 | 0.22 | 0.24 |
| conv2d with both gradients | 11.3 | **8.4** | 0.97 | **0.84** | 0.98 |
| max_pool2d 2x2 with gradient | 1.1 | **0.94** | **0.07** | 0.11 | 0.17 |
| softmax 64x256x256 | **0.31** | 0.36 | 0.034 | **0.028** | 0.86 |
| Sum of 4 million (`a + b`) | 0.61 | **0.48** | 0.035 | **0.024** | 0.17 |

conv2d is 16x32x56x56, and max_pool2d is on that same input. The CUDA columns are from a later measurement: the best of 600 passes in 3 alternating rounds. The CPU rows for conv2d, max_pool2d, softmax and the sum are also later, with the machine idle (`scripts/bench_quiet.py --final`); PyTorch's sum is the best of 100 passes.

**On CUDA they are on par:** PyTorch stays 1.2 times ahead on matrices and softmax, and forja-rs wins on max_pool2d. On CPU forja-rs wins on matrix products (not measured again), conv2d and [softmax](#softmax-on-cpu); it loses on the sum (1.3 times) and, measured again, on the gradients of conv2d (1.3 times: they were 9.0 ms and are now 11.3) and of max_pool2d (1.2 times: they were 0.95 ms), which softmax does not touch. Against Burn whole programs have been compared: its examples, changing only the backend. On CUDA they range from 2 times faster to 1.8 times slower, on Vulkan they almost always lose (up to 3 times) and on CPU they are 1.4 to 3.7 times faster, measured with the machine loaded ([table](MIGRAR-DE-BURN.md#accuracy-and-timings)).

On CUDA, HIP and OpenCL, conv2d is an implicit product: the product kernel reads the windows in place and writes the result already as `[n, out, lh, lw]`. So do its gradients, and convolutions with groups or dilation. The 3x3 ones with stride 1 and 48 channels or more go [through Winograd](#3x3-convolutions-against-tf32).

### softmax on CPU

In milliseconds: the median of four alternating rounds, each one the best of 100 consecutive passes, with the machine idle (`scripts/bench_quiet.py --final`); PyTorch 2.16 with 10 threads. "Before" is the same program without the two changes below.

| Shape | before | forja-rs | PyTorch | forja-rs / PyTorch |
|---|---|---|---|---|
| softmax 64x256x256 | 0.42 | **0.22** | 0.29 | 0.74 |
| log_softmax 64x256x256 | 0.44 | **0.26** | 0.32 | 0.81 |
| softmax 64x256x256, middle axis | 0.57 | **0.45** | 0.53 | 0.84 |
| softmax 4096x1000 | 0.42 | **0.21** | 0.31 | 0.68 |
| softmax 8x4x64x2048 | 0.44 | **0.24** | 0.31 | 0.77 |
| softmax 100000x10 | 0.59 | **0.12** | 1.57 | 0.08 |
| softmax 1024x1024 | 0.074 | **0.051** | 0.11 | 0.46 |
| softmax 6144x1024 | 0.90 | **0.46** | 0.66 | 0.70 |
| softmax 8192x1024 | 1.35 | **0.77** | 2.1 | 0.36 |
| softmax 16x1024x1024 | 3.07 | **1.90** | 4.9 | 0.39 |

- **Each thread, always the same stretch of the tensor.** It was half of the difference and it is not specific to softmax: all elementwise operations use it ([threads on CPU](BACKENDS.md#one-pass-operations)). `a + b` with 4 million values drops from 0.75 to 0.57 ms (PyTorch 0.49), `x + x` from 0.33 to 0.12, and `layer_norm` 2x4096x320 from 0.58 to 0.27. One MNIST epoch, from 3.2 to 3.0 s.
- **AVX-512 with masks and writes that bypass the cache** ([detail](BACKENDS.md#one-pass-operations)). Without AVX-512 the previous computation remains, with the new split.
- **Right after startup it takes longer:** the row in the general table, 0.31 ms, is the best of 7 passes after creating the tensor on a single thread, with the other cores asleep. PyTorch goes from 0.29 to 0.36 for the same reason.
- **Still behind:** `exp` of 4 million values, 0.66 ms against 0.32, and summing the result (`softmax` and `sum`, 0.77 against 0.44).

### Layers on Vulkan

Milliseconds on the RTX 5060 Ti, before (convolutions with direct products and everything else composed) and now (`src/backend/gpu/{conv,winograd,layers}.rs`). The best of 2 rounds in turns, with a second copy of the previous version as a control; "before" is the best of the two copies. `examples/bench -- --layers gpu:0`; against PyTorch, in [the operations table](OPERACIONES.md).

| Operation | Before | Now | With gradients, before | With gradients, now |
|---|---|---|---|---|
| conv2d 3x3, 16x32x56x56 to 64 | 0.40 | **0.24** | 4.8 | **0.98** |
| conv2d 3x3, 2x320x64x64 to 320 | 2.1 | **0.68** | 13.4 | **2.2** |
| conv2d 3x3 with stride 2, 2x320x64x64 to 320 | 0.93 | **0.56** | 4.1 | **2.0** |
| conv2d 1x1, 2x640x32x32 to 1280 | 0.60 | **0.42** | 2.9 | **1.7** |
| conv2d 3x3, 1x128x512x512 to 128 | 10.6 | **3.7** | 167 | **14.0** |
| conv2d 3x3, 1x512x256x256 to 512 | 40.4 | **10.4** | 256 | **39.7** |
| conv2d 3x3, 2x1280x16x16 to 1280 | 2.07 | **1.87** | 11.1 | **5.4** |
| max_pool2d 2x2, 16x32x56x56 | 0.10 | **0.06** | 0.40 | **0.17** |
| max_pool2d 3x3 with stride 2, 16x32x56x56 | 0.13 | **0.08** | 0.47 | **0.17** |
| GroupNorm 2x320x64x64, 32 groups | 0.53 | **0.11** | | |
| GroupNorm 1x128x512x512, 32 groups | 5.9 | **1.2** | | |
| LayerNorm 2x4096x320 | 0.47 | **0.09** | | |

- **Speech** (`--speech`, the best of 2 rounds): Conformer depthwise convolution 0.65 -> 0.11 ms, the 16-group one of wav2vec2 6.9 -> 0.78, and pyannote's 4 bidirectional LSTMs 206 -> 12.0.
- **MNIST** (`examples/mnist`): from 0.7 to 0.6 s per epoch, not counting the first one, which compiles.
- **Radeon 880M:** one round, before the latest adjustments, which barely affect it: 2x320x64x64 with gradients 63 -> 22 ms, 1x128x512x512 with gradients 1880 -> 329, wav2vec2 51 -> 4.8 and pyannote's LSTMs 775 -> 29. The previous version lost the device on the large images.

### Layers on CUDA

Milliseconds on the RTX 5060 Ti: median of 3 alternating rounds of the 10th percentile of 200 passes, with a CPU load of 17 to 37 and other processes using the GPU at times. PyTorch 2.16 in `f32`, without TF32. Sizes from image and diffusion networks (`examples/bench -- --layers` and `scripts/bench_ops.py --layers` measure almost the same ones).

| Operation | forja-rs | PyTorch | forja-rs / PyTorch |
|---|---|---|---|
| conv2d 3x3, 2x320x64x64 to 320 | **0.54** | 1.84 | 0.29 |
| the same, with the image gradient | **1.14** | 3.26 | 0.35 |
| the same, with the kernel gradient | 3.42 | **2.98** | 1.15 |
| conv2d 3x3 with stride 2, 2x320x64x64 to 320 | 0.62 | 0.62 | 1.00 |
| the same, with the image gradient | 1.35 | **1.02** | 1.32 |
| conv2d 1x1, 2x640x32x32 to 1280 | **0.33** | 0.42 | 0.79 |
| conv2d 3x3, 1x256x512x512 to 256 | **9.5** | 23.3 | 0.41 |
| conv2d 3x3, 2x1280x16x16 to 1280 | **1.87** | 4.31 | 0.43 |
| conv2d 3x3, 16x64x56x56 to 64 | **0.29** | 0.34 | 0.84 |
| max_pool2d 3x3 with stride 2, 16x32x56x56 | **0.018** | 0.032 | 0.56 |
| the same with gradient | **0.10** | 0.20 | 0.49 |
| GroupNorm 2x320x64x64, 32 groups | **0.038** | 0.053 | 0.72 |
| GroupNorm 1x128x512x512, 32 groups | 1.16 | 1.14 | 1.02 |
| softmax 16x1024x1024 | 0.50 | **0.37** | 1.37 |
| softmax 100000x10 | 0.038 | **0.028** | 1.36 |
| LSTM of 512, 20 steps | **0.14** | 0.37 | 0.39 |

The five rows of conv2d 3x3 with stride 1, except the kernel gradient one, are later, already with Winograd: the best of 2 rounds of the 10th percentile of 60 passes, with a load of 11 to 12.

- **TF32:** PyTorch has it enabled by default in convolutions: it uses the tensor cores, with a 10-bit mantissa. The table is against `f32`; against TF32, [further below](#3x3-convolutions-against-tf32).
- **In a whole model:** SD Turbo on CUDA drops from 0.42 to 0.285 s with Winograd (U-Net from 0.131 to 0.116, VAE from 0.276 to 0.158). diffusers in `f32`, with TF32 in its convolutions, takes 0.273 (U-Net 0.089, VAE 0.171). DiT does not change, because almost all of it is matrix product. MNIST trains between 10 and 25% faster on CUDA, OpenCL and HIP than before having the one-pass layers.
- **HIP (Radeon 880M), before and now:** depthwise convolution 3.8 and 0.46 ms; with groups, 42 and 5.2; GroupNorm 4.9 and 0.33; pyannote's LSTM, 509 and 27.

### 3x3 convolutions against TF32

Winograd F(4x4, 3x3) on CUDA, HIP and OpenCL: each block of 4x4 outputs costs 36 products instead of 144. RTX 5060 Ti, milliseconds, minimum of 60 passes in 2 alternating rounds, with a load of 11 to 12 (`scripts/bench_ops.py cuda --layers --tf32` measures several of these).

| conv2d 3x3 | forja-rs direct | forja-rs Winograd | PyTorch TF32 | PyTorch `f32` | Winograd / TF32 |
|---|---:|---:|---:|---:|---:|
| 1x128x512x512 to 128 | 6.3 | **3.3** | 4.0 | 10.3 | 0.82 |
| 1x256x512x512 to 256 | 23.4 | **9.5** | 14.1 | 21.9 | 0.67 |
| 1x512x256x256 to 512 | 22.3 | **7.9** | 13.2 | 25.1 | 0.60 |
| 1x512x64x64 to 512 | 1.56 | **0.61** | 0.95 | 2.41 | 0.64 |
| 2x320x64x64 to 320 | 1.46 | **0.54** | 0.72 | 1.83 | 0.75 |
| 2x640x32x32 to 640 | 1.50 | **0.59** | 0.80 | 1.90 | 0.74 |
| 16x64x56x56 to 64 | 0.39 | **0.28** | 0.33 | 0.34 | 0.85 |
| 2x1280x16x16 to 1280 | 1.87 | not used | **1.02** | 4.30 | 1.83 |

- **Where it loses:** with many channels and few pixels. The transformed kernels take 4 times more space (236 MB with 1280 channels) and reading them costs as much as is saved, so the direct product stays there. It is what remains for SD's U-Net.
- **Precision:** the maximum error against `f64`, relative to the largest output, is 2.0e-6 with 128 channels and centered input, and reaches 7e-6 with 512 and 1280; the direct product, 4.4e-6. With a mean other than 0 it is equal to or better than the direct one. The usual points (0, ±1, ±2) give 1.2e-5 where the ones here (0, ±3/4, ±3/2) give 2.2e-6.
- **Final image:** SD Turbo and DiT are at most 1/255 away from the diffusers one on CUDA (79.6 and 75.0 dB), the same as without Winograd. SD Turbo, also on OpenCL and HIP.
- **Image gradient:** uses the same path. With 2x320x64x64, forward and backward drop from 3.0 to 1.1 ms (PyTorch: 1.5 in TF32 and 3.2 in `f32`). The kernel one is still direct.
- **Other devices, direct and Winograd:** 1x512x64x64 to 512 goes from 24 to 8 ms on HIP (Radeon 880M, with a lot of noise from the load) and from 1.70 to 0.62 on OpenCL (on the same NVIDIA).
- **Against `f16`:** `autocast` takes 4.1 ms in the first row and 8.7 in the third, more than Winograd in `f32`. With 1280 channels `f16` wins: 0.61.

### Fourier transforms

`examples/bench -- --fft` and `scripts/bench_fft.py`, in `f32` and milliseconds. Minimum of 7 repetitions in 3 alternating rounds (2 on CUDA). The CPU runs with **a single thread** in both, on the same core, because the machine had a load of between 7 and 19.

| | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA |
|---|---|---|---|---|
| 3000 complex of 400 | 6.2 | **2.6** | 0.12 | **0.04** |
| 3000 real of 400 | 2.5 | **1.1** | 0.07 | **0.03** |
| 1 complex of 65536 | 0.60 | 0.53 | 0.04 | **0.02** |
| 1 real of 65536 | **0.41** | 1.4 | 0.04 | **0.02** |
| 1 complex of 1048576 | 22 | **17** | 0.16 | **0.06** |
| 1 real of 1048576 | **14** | 20 | 0.11 | **0.04** |
| 1 real of 1000000 | **6.8** | 22 | 0.13 | **0.05** |
| 1 real of 100003, which is prime | 12 | 11 | 0.61 | **0.05** |
| STFT of 30 s at 16 kHz, 400/160 (Whisper) | **5.1** | 9.9 | 0.12 | **0.07** |
| the inverse | 14 | **11** | 1.3 | **0.14** |

- **Precision:** in `f32`, the relative root mean square error of more than 140 lengths between 1 and 100100 reaches 6.9e-7 on Vulkan, the worst of the devices looked at (CPU, Vulkan, CUDA and HIP), and in `f64` it does not exceed 2e-15 on a round trip.
- **This table predates the current kernels** (25-12-2026) and has not been repeated. The up-to-date times of the FFT, the STFT and its inverse are in [OPERACIONES.md](OPERACIONES.md); how they work now, in [BACKENDS.md](BACKENDS.md#fourier-transforms).

### Linear algebra

`examples/ops` and `scripts/bench_every_op.py`, in `f32` and milliseconds. The CPU, with 20 threads and the machine quiet (forja 6530ca4, 25-12-2026). The RTX is **indicative**: with the machine loaded, best of two or more series of runs from the same day and with later code (card `t_699dcd24`). From PyTorch 2.16, the best time of several series of runs. The full table is [OPERACIONES.md](OPERACIONES.md).

| | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA |
|---|---|---|---|---|
| Cholesky of 1024x1024 | **1.48** | 2.40 | **0.28** | 0.29 |
| `solve` of 1024x1024 | **3.00** | 4.70 | **1.22** | 2.02 |
| LU of 1024x1024 | **3.50** | 4.67 | **1.25** | 1.97 |
| QR of 1024x1024 | **10.4** | 25.3 | **2.22** | 5.31 |
| Inverse of 1024x1024 | **7.52** | 13.6 | **1.55** | 2.74 |
| SVD of 512x512 | **10.3** | 19.8 | **9.5** (a) | 15.5 |
| SVD of 1024x1024 | **46.4** | 115 | **42.5** (a) | 54.0 |
| `solve` of 4096x4096 | **124** | 173 | 13.4 | 13.3 |
| QR of 4096x4096 | **488** | 1081 | 33.1 | **31.7** |
| Cholesky of 256 of 64x64 | **0.33** | 1.64 | **0.10** | 0.16 |
| LU of 256 of 64x64 | **0.49** (b) | 1.31 | **0.16** | 0.33 |
| SVD of 256 of 32x32 | **6.17** | 29.8 | 0.97 | **0.94** |

(a) Computed largely by the CPU: measured with the machine quiet.
(b) With the machine loaded; in turns with PyTorch, which took 1.38.

- **SVD:** goes through a bidiagonal matrix that is solved by halves (`src/tensor/bidiagonal.rs`). With the previous Jacobi rotations, the 1024 one took 11.8 s with one thread. On GPUs the CPU computes it, except batches of up to 32x32 and large matrices on CUDA, which go with cuSOLVER.
- **RTX through OpenCL:** like CUDA. **Through Vulkan,** the same up to 2048; at 4096, LU, `det` and `solve` take between 1.1 and 1.3 times what PyTorch with CUDA takes, and QR 1.3, because the products are slower than on CUDA (`matmul` of 4096: 11.8 against 8.2 ms).

### Vision against OpenCV

`forja-vision` (`--example vision_bench`) and `scripts/bench_vision.py`: `f32` image of 1080x1920 with 3 channels, in milliseconds. On CPU, one thread and the minimum of 3 alternating rounds; the CUDA column is one round. OpenCV 5.1.0; the NMS is torchvision's.

| | forja-rs CPU | OpenCV | forja-rs CUDA |
|---|---|---|---|
| Dilate with a rectangle of 3 | 11 | **3.3** | 2.3 |
| Dilate with an ellipse of 15 | 52 | **33** | 14 |
| Box blur of 3 | 16 | **4.8** | 3.2 |
| Median of 3 | 37 | **4.7** | 11 |
| Median of 5 | 137 | **25** | 47 |
| RGB to HSV | 8.3 | **1.9** | 2.8 |
| Rotate, bilinear | 262 | **17** | 36 |
| About 12000 connected components | **14** | 24 | 11 |
| NMS of 10000 boxes | **27** | 429 | 18 |

- **OpenCV wins on filters and color**, by 1.6 to 8 times, and on rotations, by 16.
- **With 20 threads the gap grows**, because OpenCV splits the work better: in one round, dilating with a rectangle of 3 takes 9.7 ms against 1.9, and rotating, 211 against 4.7. The median of 5 is a tie (29 against 26).
- **Rotate** is `grid_sample`. The row is from when it was composed of reads by index; with the CPU kernel of its own the gap with OpenCV is 5 times, with 1 and with 4 threads (2026-12-30, another machine).
- The connected component images are not the same one, but of the same kind (12038 and 11620 components).

### CTC and RNN-T

From the logits and with its gradient. Milliseconds, median of 3 alternating rounds with a load of 7 to 8 (`examples/bench -- --losses` and `scripts/bench_ops.py --losses`). RNN-T in PyTorch is torchaudio's.

| Loss | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA | forja-rs Vulkan |
|---|---|---|---|---|---|
| CTC, 500 steps, batch 16, 32 classes, 100 labels | **11** | 16 | 11 | **0.65** | 13 |
| CTC, 1500 steps, batch 1, 32 classes, 200 labels | **10** | 33 | 13 | **1.3** | 12 |
| CTC, 250 steps, batch 16, 5000 classes, 50 labels | 48 | 46 | 5.4 | **2.7** | 18 |
| RNN-T, 200 steps, batch 8, 512 classes, 40 labels | **75** | 2005 | 11 | 10 | 63 |
| RNN-T, 100 steps, batch 4, 4096 classes, 20 labels | **74** | 1920 | 10 | **4.7** | 65 |

The GPU picks the probabilities that matter and the recurrence is done on the CPU, in `f64` and with one thread per sequence. That is why on CUDA it loses against PyTorch, which does it on the GPU: between 2 and 16 times in CTC. In exchange it is the same code on all devices. It does not use logarithms at each step, but numbers with a separate exponent, which do not become 0 even if the alignment has probability `e^-40000`.

### Training loop

What `forja-train` costs compared to the hand-written loop, with the same model, data and steps. One MNIST epoch, the best round of 40 on CUDA and of 15 on CPU, interleaved (`cargo run --release -p forja-train --example overhead -- cuda:0 40`). The machine was at a load of 16-50: that is why the best round is given and not the median, which comes out between 50% and 180% higher.

| Loop | CNN, 469 batches of 128, CUDA | One linear layer, 1875 batches of 32, CUDA | CNN, CPU | One linear layer, CPU |
|---|---|---|---|---|
| By hand | 0.500 s | 0.415 s | 4.08 s | 0.109 s |
| `Learner::step` | 0.491 s | 0.439 s (+12 us per batch) | 3.85 s | 0.121 s (+7 us) |
| `Training`, without metrics | 0.487 s | 0.457 s (+22 us) | 3.76 s | 0.112 s (+2 us) |
| `Training`, with loss, accuracy and rate | 0.506 s (+12 us) | 0.503 s (+47 us) | 3.90 s | 0.118 s (+5 us) |

The linear layer is the worst case: almost all of its time is preparing the batch. In the CNN the difference cannot be told apart from the noise (from -8% to +1%).

Repeated with the CNN at another time, at a load of 11-27, comparing each loop with the hand-written one of its own round (median of the ratios; 40 rounds on CUDA and 20 on Vulkan, both on the RTX 5060 Ti):

| Loop | CUDA | Vulkan |
|---|---|---|
| `Learner::step` | x0.997 | x1.015 |
| `Training`, without metrics | x0.991 | x1.028 |
| `Training`, with loss, accuracy and rate | x1.016 | x1.001 |

### Indices, sorting and sampling on CUDA

Before they went through the CPU; now they stay on the GPU. Milliseconds on the RTX 5060 Ti, median of 3 alternating rounds (forja-rs before, forja-rs and PyTorch 2.16), with other processes loading the CPU.

| Operation | forja-rs before | forja-rs | PyTorch |
|---|---|---|---|
| `take_along_axis` 1024x1024 | 17 | 0.16 | **0.03** |
| `take_along_axis` 64x10 | 0.027 | 0.069 | **0.020** |
| `scatter_along_axis` 1024x1024 | 20 | 0.24 | **0.05** |
| the same, adding | 21 | 1.0 | **0.06** |
| `scatter_reduce` with max, 1024x1024 | 358 | 1.4 | **0.09** |
| `take_along_axis` 1024x1024 with gradient | 19 | 1.1 | **0.11** |
| `take_axis` 2048 rows of 50000x512 with gradient | 0.52 | **0.45** | 0.68 |
| `grid_sample` 2x32x128x128 | 2.2 | 0.67 | **0.06** |
| the same with gradients | 3.2 | 1.4 | **0.62** |
| `max_unpool` 8x64x32x32 to 64x64 | 7.3 | 1.7 | **0.05** |

- **PyTorch wins in all but one** in this table, which predates the changes to `gather` and `scatter`; the current times are in [OPERACIONES.md](OPERACIONES.md). `take_along_axis` and `scatter` compute the positions with about nine chained operations, a case for operation fusion (`t_90eb5d8d`). To combine repeated rows it sorts the indices first, so the result does not depend on the split across threads.
- **With very few indices, forja-rs is now slower than before** (64x10 row): computing the positions on the GPU takes several passes.

### Sorting and accumulating on CUDA

Milliseconds on the RTX 5060 Ti: the best of 2 rounds of forja-rs against one of PyTorch 2.16, with other programs running. These are sizes that are not in [OPERACIONES.md](OPERACIONES.md). How it is done: [BACKENDS.md](BACKENDS.md#one-pass-operations).

| Operation | forja-rs | PyTorch |
|---|---|---|
| `topk` 40 of 151936 | **0.032** | 0.104 |
| `topk` 300 of 27300 | **0.031** | 0.097 |
| `sort` of 1048576 | 0.198 | **0.165** |
| `sort` of 1000 rows of 1000 | **0.077** | 0.152 |
| `sort` of 32 rows of 4096 | **0.039** | 0.083 |
| `sort` of 64 rows of 10 | **0.011** | 0.085 |
| `cumsum` of 1000 rows of 1000 | **0.021** | 0.038 |
| `cumsum` of 32 rows of 4096 | **0.010** | 0.024 |
| `cumsum` of 64 rows of 10 | **0.010** | 0.025 |
| `cummax` of 1000 rows of 1000 | 0.066 | **0.048** |

### `argmax_axis` in one pass

`argmax_axis` and `argmin_axis` composed about fifteen operations; now they are a kernel of their own (`Backend::arg_extreme`). Microseconds, median of 3 alternating rounds, each with the 10th percentile of 200 runs that end by reading one element. RTX 5060 Ti, Radeon 880M (HIP), load of 12 to 14 on 10 cores: small differences mean nothing. PyTorch 2.16 uses 10 threads on CPU. `examples/bench -- --argmax` and `scripts/bench_ops.py --argmax`.

| Shape (axis) | CPU before | CPU | PyTorch CPU | CUDA before | CUDA | PyTorch CUDA | Vulkan before | Vulkan | HIP before | HIP | OpenCL before | OpenCL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128x10 (1) | 12 | **1.8** | 5.3 | 53 | **13** | 13 | 133 | 52 | 55 | 15 | 80 | 15 |
| 64x1000 (1) | 198 | **18** | 53 | 57 | 18 | **13** | 160 | 63 | 116 | 28 | 68 | 19 |
| 8x32000 (1) | 492 | **45** | 74 | 84 | 34 | **16** | 236 | 83 | 326 | 76 | 150 | 35 |
| 1x4000000 (1) | 13244 | **2511** | 3095 | 3483 | 94 | **28** | 7357 | 243 | 7203 | 662 | 3210 | 166 |
| 1000x256 (0) | 483 | 113 | **106** | 60 | **20** | 49 | 171 | 71 | 315 | 47 | 92 | 29 |
| `I32` 128x10 (1) | 49 | **2.5** | 6.8 | 33 | 15 | **13** | 89 | 51 | 46 | 26 | 76 | 15 |

- **It now costs almost the same as `max_axis`** (13 against 10 us on CUDA and 1.8 against 1.3 on CPU with 128x10). On very long rows PyTorch CUDA is still ahead because forja-rs's reduction, that of `max_axis` too, takes several passes.
- **`I32` reductions on CPU** spawned one Rayon task per row: `max_axis` of 128x10 took 17 to 21 us and now a little over 1.
- **WebGL** does not have the kernel and still composes.
- **`Accuracy` in `forja-train`** still reads back whole the batches of up to 16384 values (`READ_WHOLE`). Both paths measured again: on CUDA, with 32x10, reading costs 14 us and counting on the device 28; on CPU, 1 and 3. They break even between 12800 and 16384 values, and with 256x1000 counting on the device wins (32 against 450 us on CUDA).

### Phase 2 operations in speech models

The ones transcribe-rs uses, at its sizes (`examples/bench -- --speech` and `scripts/bench_ops.py`). Milliseconds, minimum of 7 repetitions after 2 warm-up ones. On CPU the minimum of 5 alternating rounds was taken (2 for wav2vec2 after discarding one variant); on CUDA, one round. The forja-rs LSTM was measured again without gradients (3 rounds on CPU, 1 on CUDA); its previous figure is omitted because it recorded the graph. With a load of 26 to 41 on 10 cores, the CPU times are only indicative: small differences do not demonstrate an improvement.

| Operation | forja-rs CPU before | forja-rs CPU | PyTorch CPU | forja-rs CUDA | PyTorch CUDA |
|---|---|---|---|---|---|
| depthwise conv1d 1024x1000, k 9 (Conformer) | 7.5 | **0.94** | 0.64 | 0.06 | 0.06 |
| the same with both gradients | 23 | **1.9** | 2.8 | **0.23** | 0.35 |
| conv1d 512x1000, k 3, dilation 3 (ECAPA) | 7.9 | 6.7 | **4.7** | **0.18** | 0.26 |
| the same with both gradients | 22 | 19 | **16** | **0.58** | 0.62 |
| conv1d 768x500, k 128, 16 groups (wav2vec2) | 77 | 32 | 33 | **0.61** | 1.4 |
| the same with both gradients | 322 | 140 | **124** | **2.2** | 3.6 |
| GroupNorm 512x3200, 512 groups | 1.9 | 0.77 | **0.09** | **0.03** | 0.05 |
| GroupNorm 8x256x1000, 32 groups | 3.3 | 1.2 | **0.20** | **0.04** | 0.05 |
| LSTM, 4 bidirectional layers of 128, 589 steps (pyannote) | — | 78 | **23** | 8.1 | 7.9 |

- **Depthwise convolution:** the CPU now has its own kernel for it and its two gradients (`Backend::depthwise`, optional), without copying windows. It is 8 times faster than before and, with gradients, faster than PyTorch.
- **Normalization:** `Backend::normalize` fuses row-wise normalization, and on CUDA, HIP and OpenCL `normalize_scaled` also applies the scale and the bias in the same pass if there are no gradients. On CPU they are applied separately and PyTorch is still between 6 and 9 times ahead.
- **STFT:** it now uses the [fast FFT](#fourier-transforms).
- **Convolution with groups or dilation:** on CPU it still copies its windows. On CUDA, HIP and OpenCL `Backend::convolve` reads them in place, for the gradients too: the wav2vec2 one drops from 3.3 to 0.61 ms.
- **LSTM:** without gradients, `Backend::lstm` runs the whole layer with its two directions: from 337 to 8.1 ms, on par with cuDNN. Up to 80 units, a single group walks the whole sequence; above that, one launch per step splits the product across the GPU. With peepholes it uses `lstm_cell`; with gradients, other activations or clipping it is still composed, and is much slower.
- **CUDA columns:** medians of 5 alternating rounds, with a load of 16 to 46 and the GPU free at the start of each one.

### Automatic fusion

Time with fusion divided by time without it: **less than 1 is faster**. `examples/fusion` alternates the two ways in the same process, with all kernels already compiled (`FORJA_FUSION=wait`). The results are identical in all cells.

| | CUDA (RTX) | Vulkan (RTX) | OpenCL (RTX) | HIP (Radeon) | Vulkan (Radeon) |
|---|---|---|---|---|---|
| Transformer 128x3, 1x16, inference | 0.77 | 0.79 | 0.86 | 0.98 | 0.83 |
| Transformer 128x3, 32x64, inference | 0.88 | 0.90 | 0.93 (a) | 0.94 | 0.88 |
| Transformer 384x6, 16x256, inference | 0.86 | 0.90 | 0.89 | 0.94 | 0.91 |
| Residual CNN 16x3, 1x32x32, inference | 0.76 | 0.74 | 0.71 | 0.76 | 0.72 |
| Residual CNN 64x4, 32x32x32, inference | 0.81 | 0.66 | 0.68 | 0.72 | 0.67 |
| Transformer 128x3, 1x16, training | 0.62 | 0.54 | 0.64 | 0.73 | 0.55 |
| Transformer 128x3, 32x64, training | 0.71 | 0.70 | 0.71 | 0.82 | 0.80 |
| Transformer 384x6, 16x256, training | 0.91 | 0.82 | 0.90 | 1.00 (a) | 0.85 |
| Residual CNN 16x3, 1x32x32, training | 0.78 | 0.69 | 0.83 | 0.76 (a) | 0.70 (a) |
| Residual CNN 64x4, 32x32x32, training | 0.92 | 0.92 | 0.90 | 0.80 | 0.84 |

- **Precision of the table:** two passes per device, with other processes on the machine (load of 7 to 28). Each pass is within 0.03 of the value in its cell on average, and within 0.14 at most. The ones marked with (a) went above 1 in some pass; their value is the median of 3 or 4 longer repetitions, next to a control with fusion on neither side (0.92-1.04).
- **Short programs, default mode** (200 steps of the small networks in inference, 11 repetitions): transformer 1.02 on CUDA and 0.99 on Vulkan; CNN 1.03 and 1.05. With 3000 steps the CNN drops to 0.77-0.97 on CUDA and to 0.80-0.84 on Vulkan.
- **transcribe-rs does not change:** 8 models on Vulkan (RTX), 41 pairs each, between 0.97 and 1.03 and with the same text. Almost all of its time is products and operations that already ran in one pass. It does not use CUDA, so it is not measured there.

### Across devices, with forja-rs

| | CPU | CUDA | OpenCL | Vulkan (RTX) | HIP (Radeon) | Vulkan (Radeon) | AMD NPU |
|---|---|---|---|---|---|---|---|
| Matrices 1024x1024 (ms) | 2.6 | 0.18 | 0.19 | 0.69 | 1.3 | 2.3 | 1.9 |
| Matrices 2048x2048 (ms) | 20 | 1.37 | 1.38 | 4.3 | 9.5 | 14 | 17-19 |
| MNIST, 1 epoch (s) | 2.4 | 0.4 | 0.5 | 0.8 | 2.9 | 2.5 | 5.6 |

All 7 reach 98% accuracy on MNIST. The CPU dropped from 4.6 to 2.4 s when the gradients of conv2d and max_pool2d were computed in one pass; the NPU, which does everything except the large products on the CPU, was measured before that change.

### In the browser

The same MNIST epoch with `scripts/web.py test`, on the Radeon 880M and with other processes loading the machine: the times are only indicative. The reference is the native CPU, with the same initial weights and batches.

| | Training (s) | Accuracy | Difference in the logits, with the same weights | Different predictions, out of 10,000 |
|---|---|---|---|---|
| Native CPU (reference) | 4.9 | 97.90% | | |
| Native Vulkan | 3.6 | 97.89% | 3.9e-7 | 0 |
| WebGPU, Chrome 159 | 3.2-4.5 | 97.89% | 3.9e-7 | 0 |
| WebGPU, Firefox 162 | 4.7-11 | 97.89% | 3.9e-7 | 0 |
| CPU in WebAssembly, Chrome 159 | 45-62 | 97.90% | 2.6e-7 | 0 |
| CPU in WebAssembly, Firefox 162 | 69-80 | 97.90% | 2.6e-7 | 0 |

- **WebGPU in Chrome is on par with native Vulkan** when training, and Firefox somewhat behind. The errors against the reference are the same, digit for digit, as those of native Vulkan.
- **In training, two devices drift apart little by little** because rounding accumulates: up to 0.006 in relative loss at the end of the epoch. In the first 20 steps the difference is 1e-6.
- **The CPU in WebAssembly is about 10 times slower or more** than the native one: it uses one thread, not 20, and 128-bit SIMD.

### In the browser, without WebGPU

`scripts/browser_classify.mjs`: one 224x224 image, in milliseconds. Best pass of 20, range over several rounds. The machine had other processes running (load above 15), so the large differences count, not the decimals.

| | ResNet-18 | MobileNetV2 | Maximum difference from the native CPU |
|---|---|---|---|
| CPU in WebAssembly, 1 thread, Chrome 159 | 168-251 | 51-76 | 7e-7 |
| WebGL 2, Radeon 880M, Chrome 159 | **19-26** | **15-21** | 8e-7 |
| WebGL 2, RTX 5060 Ti, Chrome 159 | **12-13** | **10** | 8e-7 |
| CPU in WebAssembly, 1 thread, Firefox 162 | 203-251 | 95-99 | 7e-7 |
| Software WebGL 2 (llvmpipe), Firefox 162 | 303-339 | 249-342 | 9e-7 |

The difference is relative to the largest logit. The native CPU matches timm (PyTorch) to within 6e-6 in absolute value. The first pass with WebGL takes up to 2.5 s in Chrome and 5.5 s in Firefox, because it compiles the shaders.

**Who it serves** (December 2026, worldwide usage):

| | WebGPU | WebGL 2 |
|---|---|---|
| Can I use, by browser version | 86.7% full and 3.3% partial | 97.3% |
| Web3D Survey, measuring whether it actually works | 82.8% | 97.6% |

Between 10 and 17% of browsers do not have WebGPU, and most of them do have WebGL 2: in Web3D Survey, about 15 of those 17 points. By system, according to Web3D Survey, WebGPU is missing above all on Linux (it works on 18%) and Android (75%). Part of that WebGL runs in software: 5.1% of all browsers report reduced performance.

### Whole ONNX models, against onnxruntime

**Convolutional networks on CPU, with channels in blocks** ([how](BACKENDS.md#convolutions-in-channel-blocks-on-cpu)). Best time per image in milliseconds, with the turn of `bench_quiet.py --final --all`: 4 to 8 alternating rounds of forja-rs, its previous version and onnxruntime 1.32. Zen 5 processor with 4 + 6 cores, 27-12-2026. `Without blocks` is from before there were any (25-12-2026):

| Model | Threads | Without blocks | Now | onnxruntime | Ratio |
|---|---|---|---|---|---|
| resnet18-v1-7 | 1 | 36.9 | 24.7 | 24.7 | 1.00 |
| resnet18-v1-7 | 10 | 11.7 | **4.2** | 4.2 | 0.99 |
| mobilenetv2-12 | 1 | 10.7 | **4.8** | 5.2 | 0.92 |
| mobilenetv2-12 | 10 | 8.6 | **1.2** | 1.35 | 0.92 |
| squeezenet1.1 | 1 | 7.5 | 4.8 | 4.8 | 1.01 |
| squeezenet1.1 | 10 | 5.6 | **0.94** | 1.15 | 0.81 |
| emotion-ferplus-8 | 1 | 15.6 | **11.8** | 11.9 | 0.99 |
| emotion-ferplus-8 | 10 | 5.1 | **2.5** | 2.9 | 0.85 |
| super-resolution-10 | 1 | 56.9 | **44.5** | 55.6 | 0.80 |
| super-resolution-10 | 10 | 12.0 | **7.1** | 10.1 | 0.71 |
| shufflenet-v2-12 | 1 | 4.6 | **2.35** | 2.97 | 0.79 |
| shufflenet-v2-12 | 10 | 5.5 | **0.81** | 1.33 | 0.61 |

shufflenet shuffles the channels with `Reshape` and `Transpose` between convolutions. Until 27-12-2026 each shuffle cut the blocked stretch, and the image went in and out 15 times (3.4 ms with one thread and 2.9 with 10). Now the following convolution reads each channel from wherever it is, without copying it; onnxruntime does leave the blocks at each shuffle.

**The same without AVX-512**, on that processor: both programs believe it does not have it, because `cpuid` is intercepted. `Before` is without blocks, which was what there was with AVX2:

| Model | Threads | Before | Now | onnxruntime | Ratio |
|---|---|---|---|---|---|
| resnet18-v1-7 | 1 | 37.6 | 28.0 | 27.8 | 1.01 |
| resnet18-v1-7 | 10 | 11.7 | 4.2 | 4.1 | 1.02 |
| mobilenetv2-12 | 1 | 10.6 | 5.5 | 5.4 | 1.02 |
| mobilenetv2-12 | 10 | 8.6 | 1.3 | 1.3 | 1.02 |
| squeezenet1.1 | 1 | 7.6 | 5.6 | **5.3** | 1.06 |
| squeezenet1.1 | 10 | 5.5 | **1.05** | 1.18 | 0.89 |
| emotion-ferplus-8 | 1 | 15.3 | **12.9** | 13.0 | 0.99 |
| emotion-ferplus-8 | 10 | 4.9 | **2.1** | 2.2 | 0.95 |
| super-resolution-10 | 10 | 11.4 | **7.3** | 10.8 | 0.67 |
| shufflenet-v2-12 | 1 | 4.6 | **2.5** | 2.8 | 0.89 |
| shufflenet-v2-12 | 10 | 5.5 | **0.91** | 1.26 | 0.72 |

A processor that has only AVX2 may give other ratios: this one does 512-bit operations in two halves. ARM is not measured.

**Grouped convolutions.** The model zoo has none, so these are made-up networks of 9 to 13 convolutions over 28x28, with AVX-512:

| Network | Threads | Before | Now | onnxruntime | Ratio |
|---|---|---|---|---|---|
| 32 groups of 4 (ResNeXt) | 1 / 10 | 4.3 / 1.9 | **3.2 / 0.70** | 3.8 / 1.03 | 0.85 / 0.68 |
| 32 groups of 8 | 1 / 10 | 8.7 / 3.2 | **7.0 / 1.20** | 7.9 / 1.53 | 0.89 / 0.78 |
| 10 groups of 16 (RegNet) | 1 / 10 | 6.1 / 2.2 | 5.0 / 0.93 | **4.7 / 0.85** | 1.08 / 1.09 |
| 7 groups of 24 | 1 / 10 | 7.3 / 2.7 | **6.0 / 0.98** | 6.5 / 1.36 | 0.92 / 0.72 |
| 2 groups of 128 (AlexNet) | 1 / 10 | 23.3 / 5.5 | 18.0 / 2.6 | 17.3 / 2.7 | 1.04 / 0.98 |
| 3 groups of 1x1 and shuffle (ShuffleNet v1) | 1 / 10 | 1.1 / 1.3 | 0.78 / **0.29** | 0.77 / 0.49 | 1.02 / 0.60 |

In the groups of 16 the kernels run the same as onnxruntime's (64 and 66 products per ns in 3x3, 73 and 72 in 1x1); where the rest comes from has not been located.

**The tables that follow predate the blocks.** Median of 20 runs with one image, in milliseconds; best of two alternating rounds, with the machine loaded (average load of 22 to 40), so they are approximate. `forja → OpenVINO` is `forja::graph` compiling the whole model with the CPU plugin of OpenVINO 2026 in `f32`.

| Model | forja-rs CPU | forja-rs → OpenVINO | onnxruntime CPU | Direct OpenVINO |
|---|---|---|---|---|
| mnist-12 | 0.09 | 0.06 | **0.05** | 0.09 |
| squeezenet1.1 | 14.5 | 2.2 | 5.1 | **1.6** |
| resnet18-v1 | 28 | 9.5 | 14 | **9.0** |
| mobilenetv2-12 | 43 | 2.0 | 3.9 | **1.9** |

- **Passing the whole graph to OpenVINO costs almost nothing:** forja-rs is within less than 40% of direct OpenVINO, and ahead of onnxruntime.
- **The forja-rs interpreter on CPU lost** by 2 to 11 times against onnxruntime, because it went node by node. With the blocks it no longer does (table above).

Other models from the model zoo, in process CPU time with one thread (in milliseconds), which machine load disturbs less than wall-clock time: between 45 and 85 during the measurement. Two rounds; with differences of up to 50% between them, they are approximate.

| Model | forja-rs | onnxruntime | Ratio |
|---|---|---|---|
| BERT-SQuAD (256 tokens) | 1217-1781 | 923-933 | 1.3-1.9 |
| super-resolution | 187-226 | 156-177 | 1.2-1.3 |
| emotion-ferplus | 62-64 | 29-32 | 2.0-2.1 |
| shufflenet-v2 | 26 | 10-12 | 2.2-2.6 |
| tiny-yolov3 | 183-263 | 88-104 | 1.8-3.0 |
| SSD-MobileNet v1 (with `Loop`) | 128-177 | 66-73 | 1.8-2.7 |
| FasterRCNN (one round) | 6679 | 3065 | 2.2 |
| MaskRCNN (one round) | 7274 | 3958 | 1.8 |

The 8-bit models have [their own table](#8-bit-models).

- **The interpreter is not the bottleneck:** 0.43 µs per node, operation included (5000 nodes of one element). In BERT that is 0.3 ms.

### 8-bit models

**Speed.** CPU milliseconds per image with one thread, forja-rs and onnxruntime 1.32 alternated over 12 rounds, with a load of 20 to 28. Minimum of each one, and median of the ratio of each round:

| Model | forja-rs | onnxruntime | Ratio |
|---|---|---|---|
| mobilenetv2 from the model zoo, `QuantizeLinear` | 12.0 | **4.4** | 2.5 (before, 28-32) |
| mobilenetv2 from the model zoo, `QLinearConv` | 9.2 | **4.5** | 2.6 |
| mobilenetv2, quantized by onnxruntime | 11.1 | **3.2** | 2.8 |
| resnet18, quantized by onnxruntime | 22.8 | **13.2** | 1.8 |
| mobilenetv2 in `f32`, before [the blocks](#whole-onnx-models-against-onnxruntime) | 18.5 | **8.7** | 2.7 |
| resnet18 in `f32`, before the blocks | 88.1 | **46.3** | 2.2 |

**Accuracy.** Accuracy on 500 photos from the Imagenette validation set (10 classes of ImageNet, chosen among the 1000), with 100 training ones for calibration:

| Model | `f32` | 8 bits, forja-rs | without outliers (`1e-4`) | 8 bits, onnxruntime |
|---|---|---|---|---|
| mobilenetv2 | 64.0% | 64.4% | 64.6% | 64.2% |
| resnet18 | 64.8% | 64.8% | 65.6% | 65.0% |

- **The differences mean nothing:** with 500 photos, the standard error of each figure is 2 points. They do say that moving to 8 bits costs no measurable accuracy.
- **Same results as onnxruntime:** with the same 8-bit file, the 24 outputs compared (12 photos per model) are equal, and so is the accuracy on the 500.
- **Leaving out the outliers** raises the agreement with `f32` in mobilenetv2 (from 90.0 to 93.4% of the photos) and not in resnet18 (from 95.8 to 95.2%). Calibrating takes 8 to 11 times longer.
- **Against torchao:** same scales (up to `f32` rounding) and same codes in 48 combinations of type and blocks, except on ties, because torchao multiplies by the inverse of the scale.
- **On GPU it does not pay off in speed:** it computes in `f32` with the rounded values.

To repeat it: `scripts/bench_quantized.py` and `examples/onnx_quantized.rs`.

### Stored weights, against ggml

A 4096x4096 layer times 1, 16 and 256 rows of activations, in milliseconds. CPU: forja-rs and ggml (llama.cpp b13548) taking turns inside the same program, with 4 threads each; the grid ones, with an importance matrix of ones. It is reproduced with `cargo run --release --example ggml -- DIR --threads 4 --quiet 5`.

The machine was not idle. Only the bursts in which the other processes used less than 5 of the 10 cores count: 8 per side, of 60 ms each. With 10 threads there were not enough gaps for the whole table. The ratio is forja-rs over ggml: less than 1, forja-rs wins.

| Weights | MiB | forja-rs CPU | ggml CPU | Ratio, best time | Ratio, medians | forja-rs CUDA |
|---|---|---|---|---|---|---|
| `f32` | 64 | 0.82 / 2.07 / 28 | 0.92 / 3.42 / 53 | 0.89 / 0.61 / 0.54 | 0.87 / 0.61 / 0.59 | 0.29 / 0.29 / 0.70 |
| `f16` | 32 | 0.29 / 1.70 / 25 | 0.40 / 3.34 / 47 | 0.74 / 0.51 / 0.53 | 0.81 / 0.58 / 0.54 | 0.04 / 0.09 / 0.93 |
| `bf16` | 32 | 0.24 / 1.41 / 25 | 0.30 / 1.55 / 24 | 0.80 / 0.91 / 1.04 | 0.72 / 1.00 / 1.02 | 0.02 / 0.07 / 0.93 |
| `Q8_0` | 17 | 0.17 / 0.73 / 10 | 0.18 / 1.26 / 31 | 0.94 / 0.58 / 0.33 | 1.03 / 0.39 / 0.28 | 0.03 / 0.07 / 0.88 |
| `Q4_0` | 9 | 0.13 / 0.62 / 9.20 | 0.18 / 1.43 / 46 | 0.72 / 0.44 / 0.20 | 0.72 / 0.37 / 0.22 | 0.03 / 0.08 / 0.86 |
| `Q4_1` | 10 | 0.14 / 0.71 / 9.73 | 0.18 / 2.96 / 58 | 0.80 / 0.24 / 0.17 | 0.80 / 0.24 / 0.18 | 0.04 / 0.09 / 0.87 |
| `Q5_0` | 11 | 0.15 / 0.68 / 8.90 | 0.22 / 1.63 / 29 | 0.71 / 0.41 / 0.31 | 0.73 / 0.35 / 0.20 | 0.04 / 0.08 / 0.87 |
| `Q5_1` | 12 | 0.17 / 0.73 / 9.74 | 0.24 / 3.44 / 59 | 0.73 / 0.21 / 0.16 | 0.83 / 0.21 / 0.17 | 0.04 / 0.09 / 0.87 |
| `Q2_K` | 5.3 | 0.11 / 0.69 / 9.04 | 0.11 / 0.77 / 12 | 1.05 / 0.90 / 0.77 | 1.00 / 0.82 / 0.96 | 0.04 / 0.09 / 0.85 |
| `Q3_K` | 6.9 | 0.13 / 0.60 / 10 | 0.15 / 1.11 / 10 | 0.86 / 0.54 / 0.99 | 0.92 / 0.52 / 1.00 | 0.06 / 0.11 / 0.86 |
| `IQ4_NL` | 9.0 | 0.14 / 0.65 / 9.49 | 0.19 / 1.72 / 35 | 0.75 / 0.38 / 0.27 | 0.72 / 0.28 / 0.25 | 0.05 / 0.09 / 0.86 |
| `IQ4_XS` | 8.5 | 0.13 / 0.56 / 8.35 | 0.17 / 0.68 / 9.22 | 0.73 / 0.83 / 0.91 | 0.75 / 0.81 / 0.91 | 0.06 / 0.18 / 0.86 |
| `MXFP4` | 8.5 | 0.15 / 0.63 / 9.15 | 0.19 / 3.02 / 51 | 0.81 / 0.21 / 0.18 | 0.82 / 0.21 / 0.18 | 0.05 / 0.10 / 0.86 |
| `TQ1_0` | 3.4 | 0.15 / 0.57 / 6.94 | 0.15 / 2.35 / 37 | 1.06 / 0.24 / 0.19 | 0.99 / 0.23 / 0.19 | 0.04 / 0.10 / 0.84 |
| `TQ2_0` | 4.1 | 0.06 / 0.49 / 7.13 | 0.06 / 0.94 / 16 | 0.93 / 0.53 / 0.46 | 0.87 / 0.47 / 0.44 | 0.03 / 0.08 / 0.84 |
| `IQ1_S` | 3.1 | 0.26 / 0.74 / 7.70 | 0.25 / 1.02 / 8.13 | 1.02 / 0.72 / 0.95 | 1.17 / 0.66 / 0.80 | 0.04 / 0.09 / 0.85 |
| `IQ1_M` | 3.5 | 0.19 / 0.61 / 10 | 0.22 / 1.47 / 9.80 | 0.85 / 0.41 / 1.02 | 0.81 / 0.44 / 0.82 | 0.05 / 0.10 / 0.84 |
| `IQ2_XXS` | 4.1 | 0.21 / 0.58 / 7.38 | 0.24 / 0.98 / 7.66 | 0.85 / 0.59 / 0.96 | 0.79 / 0.54 / 0.85 | 0.05 / 0.12 / 0.85 |
| `IQ2_XS` | 4.6 | 0.25 / 0.75 / 9.43 | 0.27 / 1.22 / 11 | 0.92 / 0.61 / 0.88 | 0.90 / 0.62 / 0.97 | 0.05 / 0.10 / 0.85 |
| `IQ2_S` | 5.1 | 0.19 / 0.77 / 9.11 | 0.22 / 1.22 / 11 | 0.86 / 0.63 / 0.84 | 0.85 / 0.56 / 0.98 | 0.06 / 0.10 / 0.85 |
| `IQ3_XXS` | 6.1 | 0.18 / 0.56 / 8.10 | 0.36 / 1.04 / 9.71 | 0.51 / 0.55 / 0.83 | 0.53 / 0.49 / 0.93 | 0.06 / 0.10 / 0.85 |
| `IQ3_S` | 6.9 | 0.19 / 0.52 / 6.54 | 0.44 / 0.98 / 6.67 | 0.43 / 0.53 / 0.98 | 0.43 / 0.50 / 0.79 | 0.06 / 0.10 / 0.86 |
| `Q4_K` | 9 | 0.08 / 0.55 / 7.74 | 0.10 / 0.62 / 11 | 0.85 / 0.88 / 0.73 | 0.93 / 0.78 / 0.75 | 0.06 / 0.11 / 0.86 |
| `Q5_K` | 11 | 0.14 / 0.59 / 7.91 | 0.18 / 0.74 / 8.18 | 0.81 / 0.79 / 0.97 | 0.73 / 0.69 / 0.86 | 0.06 / 0.12 / 0.87 |
| `Q6_K` | 13 | 0.12 / 0.73 / 8.92 | 0.14 / 1.10 / 9.09 | 0.89 / 0.66 / 0.98 | 0.98 / 0.60 / 0.96 | 0.04 / 0.09 / 0.87 |

The CUDA times are from `t_48d4d7e7` (24-12-2026, RTX 5060 Ti); the `f32` ones, from an earlier session. The time it takes to quantize the layer with 20 threads as well:

| Weights | Quantizing, forja-rs / ggml (s) |
|---|---|
| `IQ1_S` | **0.25** / 0.32 |
| `IQ1_M` | **0.31** / 0.36 |
| `IQ2_XXS` | 0.41 / **0.37** |
| `IQ2_XS` | 0.68 / **0.46** |
| `IQ2_S` | 0.25 / 0.25 |
| `IQ3_XXS` | **0.45** / 0.95 |
| `IQ3_S` | **0.32** / 0.64 |

- **No format is more than 1.1 times slower than ggml** in best time. The tightest ones are `TQ1_0` (1.06) and `Q2_K` (1.05) with one row, and `bf16` (1.04) with 256. In medians only `IQ1_S` with one row exceeds it: 1.17, and 1.03 in another batch of runs.
- **Where it wins the most:** from 16 rows in the formats with blocks of 32 and the ternary ones, between 2 and 6 times. In the others, with 256 rows they are on par: both do the same work per weight.
- **`bf16`:** ggml also rounds the activations to `bf16` and its result is off by 2e-3 from the exact one. forja-rs leaves them in `f32`, and so with 256 rows it cannot do better than a tie: it does two multiplications where ggml does one. In stray gaps with 10 threads it came out up to 1.15.
- **Generating text** (Qwen3-0.6B, 4 threads, median of 7 rounds with load 20-25 and a lot of spread): from 0.83 to 1.04 times the speed of llama.cpp with `Q8_0`, and from 0.86 to 1.07 with `Q4_K_M`. It is from a somewhat earlier version of these kernels.
- **Precision:** the quantized bytes are identical to those of ggml, also with zeros, constant blocks and scales that round to 0; the only exception is [a ggml bug in `IQ3_S`](BACKENDS.md#grid-formats) that forja-rs does not copy. On CPU, the products also round the activations to 8 bits, with the scale of the blocks of 32 in `f16` like ggml: error of up to 1% of the largest value (1.1% with `Q2_K` and the ternary ones, the same as ggml), and the result matches that of ggml to within 1e-6 in all formats (before rounding that scale to `f16`, up to 1.5e-3 in the ones with blocks of 32). On GPU they are not rounded.
- **CUDA** has not been compared with ggml operation by operation; with the whole of llama.cpp, in the [inferllm-rs results](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#sin-servidor). With 16 rows, quantized weights now take between 0.07 and 0.18 ms; before, between 0.46 and 0.49, because they were opened to `f32` from 9 rows. On NVIDIA cards without tensor cores they are opened [from 129](BACKENDS.md#one-pass-operations) (49 in `f16` and `bf16`), in a temporary copy of up to 256 MiB.

### Block weights from outside GGUF

The same 4096x4096 layer, times 1, 4, 16 and 256 rows of activations, in milliseconds. The activations are not rounded: the result is that of the weights opened in `f32`. The reference is the library of each format: bitsandbytes 0.51, GPTQModel 7.15 (the one transformers uses) and torchao 0.18, with PyTorch 2.16. It is reproduced with `examples/bench -- --blocks` and `scripts/bench_blocks.py`.

On CUDA (RTX 5060 Ti), best of two alternating rounds:

| Weights | MiB | forja-rs | Reference |
|---|---|---|---|
| `f32` | 64 | 0.30 / 0.30 / **0.30 / 0.70** | **0.18 / 0.20** / 0.35 / 0.94 |
| `NF4` | 9.0 | **0.05 / 0.15 / 0.46 / 1.01** | 0.10 / 0.22 / 0.63 / 1.17 |
| `FP4` | 9.0 | **0.04 / 0.15 / 0.46 / 1.00** | 0.10 / 0.22 / 0.61 / 1.20 |
| GPTQ, 4 bits | 9.0 | **0.05 / 0.15 / 0.45** / 0.99 | 0.45 / 0.45 / 0.55 / **0.92** |
| `NVFP4` | 9.0 | **0.06 / 0.19 / 0.51 / 1.00** | 5.02 / 5.06 / 5.20 / 5.90 |
| `MXFP8_E4M3` | 16.5 | **0.05 / 0.16 / 0.50 / 1.01** | 0.73 / 0.79 / 0.99 / 1.60 |
| `MXFP8_E5M2` | 16.5 | **0.05 / 0.17 / 0.50 / 1.01** | 0.78 / 0.78 / 0.92 / 1.50 |
| `MXFP6_E3M2` | 12.5 | **0.05 / 0.16 / 0.48 / 0.99** | 6.80 / 6.80 / 6.96 / 7.49 |
| `MXFP6_E2M3` | 12.5 | **0.05 / 0.16 / 0.49 / 0.99** | 9.10 / 9.17 / 9.25 / 9.86 |
| `MXINT8` | 16.5 | 0.05 / 0.17 / 0.51 / 1.02 | torchao does not have it |

On CPU, best of 4 alternating rounds, with load 5-10 from other processes at the start of each one:

| Weights | forja-rs, 10 threads | Reference, 10 threads | forja-rs, 1 thread | Reference, 1 thread |
|---|---|---|---|---|
| `f32` | **1.44** / 2.36 / **3.42** / 19.1 | 1.93 / **2.26** / 4.29 / **18.0** | **1.42** / 8.21 / 12.6 / **85.0** | 2.07 / **4.96** / **8.78** / 97.8 |
| `NF4` | **0.30** / **0.59** / **1.23** / **12.6** | 6.21 / 7.02 / 8.35 / 25.9 | **2.22** / **5.69** / **11.0** / **87.8** | 7.00 / 9.92 / 14.2 / 107 |
| `FP4` | **0.32** / **0.66** / **1.45** / **13.4** | 5.84 / 6.76 / 8.59 / 24.2 | **1.93** / **5.07** / **11.1** / **97.2** | 7.00 / 10.3 / 13.9 / 108 |
| GPTQ, 4 bits | **0.32** / **0.79** / **1.43** / **13.8** | 6.43 / 8.53 / 10.1 / 27.6 | **2.02** / **5.26** / **10.5** / **101** | 12.3 / 20.3 / 24.0 / 111 |
| `NVFP4` | **0.60** / **0.95** / **1.75** / **13.9** | 65.0 / 65.6 / 67.3 / 89.2 | **4.38** / **7.32** / **13.8** / **95.3** | 115 / 112 / 115 / 207 |
| `MXFP8_E4M3` | **0.54** / **0.96** / **1.69** / **14.6** | 15.3 / 15.8 / 18.3 / 33.3 | **3.90** / **6.94** / **12.6** / **100** | 50.1 / 53.7 / 57.2 / 159 |
| `MXFP8_E5M2` | **0.59** / **1.13** / **1.82** / **14.0** | 12.3 / 12.9 / 14.3 / 30.3 | **3.63** / **6.57** / **13.7** / **89.0** | 17.5 / 20.8 / 24.1 / 128 |
| `MXFP6_E3M2` | **0.50** / **0.81** / **1.53** / **14.1** | 89.1 / 92.0 / 92.6 / 107 | **3.19** / **6.11** / **10.2** / **86.1** | 207 / 207 / 210 / 313 |
| `MXFP6_E2M3` | **0.51** / **1.06** / **1.71** / **13.6** | 104 / 102 / 106 / 122 | **3.12** / **5.78** / **11.4** / **87.2** | 298 / 296 / 305 / 374 |
| `MXINT8` | 0.61 / 0.95 / 1.55 / 14.0 | — | 4.00 / 6.86 / 11.8 / 105 | — |

- **torchao does not compete:** it has no product for these weights alone, so it opens the whole matrix and multiplies. Its fast kernels require quantizing the activations too and a GPU with those instructions; they have not been measured.
- **GPTQModel wins** on CUDA with 256 rows, and in another round also with 16 (0.40 against 0.45).
- **From 17 rows** GPUs open the weights into a temporary copy in `f32`, of up to 256 MiB. The crossover is around 20 rows on the RTX 5060 Ti and 32 on the Radeon 880M.

### Diffusion in half precision

`autocast` on CUDA (RTX 5060 Ti), against diffusers 0.43.0 with PyTorch 2.16.0, one image. Seconds of the best of 24-32 passes in 3-4 alternating rounds (forja-rs `f16`, right after), with other processes using 7 to 19 cores. In parentheses, GB of VRAM of the process with all networks loaded. Breakdown by stage and on the other devices, in [imagine-rs](https://github.com/AjRoAs/imagine-rs).

| | forja-rs `f32` | forja-rs `f16` | PyTorch `f32` | PyTorch TF32 (out of the box) | PyTorch `f16` |
|---|---:|---:|---:|---:|---:|
| SD Turbo, 512x512, 1 step | **0.26** (6.6) | 0.21 (4.3) | 0.53 (8.3) | 0.27 (7.9) | **0.13** (4.0) |
| DiT-XL/2, 256x256, 10 steps | 0.57 (4.0) | 0.26 (2.3) | 0.64 (4.1) | **0.54** (4.3) | **0.18** (2.2) |

- **In `f32` they are on par, and in `f16` PyTorch wins** by 1.5-1.6 times.
- **What is left in SD** is mostly in the VAE (0.14 against 0.09 s): sums, normalizations and windows, which stay in `f32` or go through memory.
- **Precision:** in `f16` and `bf16` forja-rs stays closer to the reference image than PyTorch in the same type ([table](https://github.com/AjRoAs/imagine-rs/blob/main/README.md#dispositivo-tipo-y-cuantización)), because it only rounds the operands of the products.
- **LLM:** in inferllm-rs, `--dtype f16` reads a prompt of 512 tokens 1.6 to 2.6 times faster (Qwen3-0.6B `f32`: from 8,000 to 20,700 tokens/s; Qwen3-4B `Q4_K_M`: from 1,050 to 2,140). When generating it only wins with unquantized weights.

### Training on several devices

**Same numbers.** `examples/parallel` trains the same transformer (8 blocks of 512, batches of 16 x 64) in seven ways, and all give the same loss to five decimals at the start and after 8 steps. Tested with three pairs: the RTX 5060 Ti through CUDA with itself, with the RTX through Vulkan and with the Radeon 880M through HIP.

**Peak memory on each device**, in MiB, with the RTX opened twice (`cuda:0,cuda:00`):

| Way | First | Second |
|---|---:|---:|
| All in one | 1209 | 0 |
| `data`: copy of the model and part of the batch | 799 | 549 |
| `spread`: same, with the optimizer split | 651 | 651 |
| `layers`: half of the blocks on each one | 602 | 615 |
| `pipeline`: same, with the batch in 4 pieces | 523 | 390 |
| `tensors`: half a matrix on each one | 777 | 777 |
| `processes`: like `data`, in two processes | 944 | 944 |

**Speed: there is no figure to give.** This machine does not have two similar GPUs, and with the ones there are, splitting was always slower than using only the RTX.

**Sum across processes over TCP** (`Group::all_reduce`) against gloo, that of PyTorch 2.16 for CPU. In milliseconds, median of 12, range of three alternating rounds with load from 28 to 35:

| `f32` numbers | 2 processes: forja-rs / gloo | 4 processes: forja-rs / gloo |
|---|---|---|
| 1 | **0.012-0.015** / 0.047-0.058 | **0.018-0.071** / 0.086-0.145 |
| 65,536 | **0.12-0.18** / 0.17-0.48 | 0.35-4.9 / 0.64-1.3 |
| 1,048,576 | 1.5-2.0 / **1.2-1.3** | 2.9-3.9 / **2.3-3.4** |
| 25,000,000 | 48-53 / **29-34** | 79-105 / **63-83** |

### A remote device

One epoch of MNIST on the RTX 5060 Ti through CUDA, locally and from another process on the same machine, with the distance simulated. Seconds in 3 rounds, with the GPU shared and load from 33 to 44:

| Local | Another process | At 10 ms |
|---:|---:|---:|
| 0.68-1.21 | 1.01-1.24 | 1.12-1.27 |

The weights are the same, bit for bit. The best remote epoch takes 1.5 times as long as the best local one, and the distance adds little. It costs more to read a value (one round trip) and to move large tensors (4 to 6 times slower): [full table](../../crates/forja-remote/README.md#what-distance-costs). It has not been compared with `burn-remote` or with PyTorch's RPC.

### A split model

`--device N@cuda:0+cpu` in inferllm-rs against llama.cpp b13548 with the same split, in tokens/s and with the ratio of each round. RTX 5060 Ti and CPU, 6 threads per program, with other processes occupying 14-19 of the 20 threads:

| Model | Layers on the GPU | Rounds | Reading 128 tokens: inferllm-rs / llama.cpp | Generating: inferllm-rs / llama.cpp |
|---|---|---:|---|---|
| Qwen3-8B `f32`, 32.8 GB | 12 of 36 | 2 | 9.4 / 34 and 15 / 40 (0.27 and 0.37) | 0.85 / 2.1 and 1.2 / 2.7 (0.40 and 0.44) |
| Qwen3-8B `Q8_0` | 18 of 36 | 3 | 32 / 82 (0.23 to 0.42) | 3.7 / 1.8 (1.37 to 2.05) |
| Llama 3.2 1B `f32` | 8 of 16 | 3 | 60 / 157 (0.27 to 0.43) | 7.5 / 2.5 (1.21 to 2.99) |
| Llama 3.2 1B `f32`, repeated | 8 of 16 | 3 | 63 / 154 (0.31 to 0.41) | 8.4 / 7.3 (0.51 to 2.89) |

- **llama.cpp reads the prompt 2.5 to 4 times faster,** the same as with everything on the CPU: the main cause is the products on CPU, not the split. And with Qwen3-8B in `f32` it also generates more than twice as fast. In the other rows, generating stays within the noise.
- **`auto`** is on par with the best single device (0.99 and 1.03 median, with the control at 1.00), also when the CPU and the GPU are within 20% of each other. [Detail](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#modelo-repartido-entre-dispositivos).
- **The copies cost little:** taking the state of a token (4 KB) there and back takes 42-60 µs on the Radeon through Vulkan, against 0.3-9 ms per block.
- **Parts at once,** SD Turbo, 16 images in a row, seconds per image in 2-3 alternating rounds: everything on the RTX **0.37-0.46**; with the text on the XDNA, 0.49-0.70; with the VAE on the Radeon, 2.1-2.2. On this machine splitting the parts frees memory on the RTX, but does not speed things up.

### A split ONNX model

`Session::split` ([how it cuts](BACKENDS.md#a-model-on-several-devices)). PyTorch does not run ONNX and Burn generates the model's code on a single device, so here forja-rs is compared with itself.

**The same values.** Maximum error against onnxruntime, with half of the blocks on the RTX (CUDA) and the other half on the CPU:

| Model | Values up to | Split | All on the RTX |
|---|---:|---:|---:|
| resnet18-v1-7 | 14 | 8.6e-6 | 7.7e-6 |
| bertsquad-12 | 9 | 1.3e-5 | 1.4e-5 |
| gpt2-10 | 238 | 1.1e-4 (4.5e-7 relative) | 9.5e-5 |

**What counts fits.** With `Device::limit_memory` set to just what forja-rs calculates, 14 models from the model zoo run whole, and with room for 60% of the weights they run split with the CPU or on it: 112 of 112 runs on CUDA, HIP, Vulkan and OpenCL.

**What it costs to cut a model that fits.** Time of the split divided by that of each single device, in 3 rounds of 30 alternating passes. The machine was heavily loaded, with the RTX shared, so only the ratios are valid:

| Model and split | Against the CPU alone | Against the RTX alone |
|---|---|---|
| bertsquad-12, final half on the RTX and the rest on the CPU | 0.61-0.66 | 2.1-3.8 |
| resnet18, final half on the RTX and the rest on the CPU | 0.81-0.90 | 2.5-6.9 |
| resnet18, beginning on the RTX and last 3 blocks on the CPU | **0.26-0.50** | 1.3-2.2 |
| gpt2-10 (8 tokens), final half on the RTX and the rest on the CPU | 1.15-2.8 | 0.64-0.91 |
| bertsquad-12, final half on the RTX and the rest on the Radeon | 0.75-0.90 against the Radeon | 1.2-1.6 |

- **Splitting only pays off if the model does not fit.** In those rounds it always lost against the best single device.
- **In a convolutional network it is better to give the GPU the beginning,** where the computation is: `auto` tries it; `cuda:0+cpu` fills from the end, as in the other models, and for the opposite you have to write `3@cpu+cuda:0`.
- **GPT-2 with 8 tokens** is hundreds of very small operations: with the RTX busy with other programs, the CPU alone was faster than it.

**`auto` against the best single device.** Radeon and CPU, 7 models, 20 rounds of 80 passes in random order: median of 1.014 times the time of the best one, with a second copy of the same model as control at 1.014. 18 rounds are at 1.04 or less. The other two give 1.07: in one the control goes to 1.10, and in the other the Radeon and the CPU tie. It always chose a single device.

With the RTX, which other programs occupied at times up to 100%, it chose the one with the best median in 16 of 19 rounds. In the other three the chosen one took 1.3 to 1.7 times longer: `auto` measures once, when preparing the model, and does not find out if the load changes later. Not measured with the RTX free.

## Products by device, quantization and format

Rule 5 of the [roadmap](../HOJA_DE_RUTA.md#reglas-de-diseño): every product, on any device, quantization and format. Only what was actually run with a real model counts here. ✅ works, ❌ fails, — untested.

**Devices.** `gpu:0` is the RTX 5060 Ti through Vulkan and `hip:0` the Radeon 880M.

| Product | cpu | cuda:0 | gpu:0 | opencl:0 | hip:0 | xdna |
|---|---|---|---|---|---|---|
| inferllm-rs (Qwen3-0.6B) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| inferllm-rs, published GPTQ, AWQ and bitsandbytes (4) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| imagine-rs, DiT-XL/2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ 34 dB |
| imagine-rs, SD Turbo | ✅ | ✅ | ✅ 81 dB | ✅ | ✅ | ✅ |
| speak-rs, translate-rs (1) | ✅ | ✅ | ✅ | — | ✅ | — |
| view-rs (1) | ✅ | ✅ | ✅ | — | — | — |
| transcribe-rs (1) | ✅ | — | ✅ | — | — | — |

(1) According to their documentation; it has not been repeated here. These products do not use `io::Weights` or `Setup` yet.

**Types and quantization**, loading `f32` weights and converting them on read:

| Product | `f32` | `f16` | `bf16` | `q8_0` | `q4_k` | `iq4_xs` | `mxfp4` | `mxfp8` | `nvfp4` | `nf4` |
|---|---|---|---|---|---|---|---|---|---|---|
| inferllm-rs, mean log-probability difference | 0 | 0.001 | 0.008 | 0.04 (2) | 0.60 | 0.53 | 0.62 | 0.15 | 0.63 | 0.53 |
| imagine-rs, SD Turbo, PSNR in dB | 80 | 65 | 44 | 33 | 19 (3) | — | — | 21 | — | 16 |
| imagine-rs, DiT-XL/2, PSNR in dB | 70 | 52 | 33 | 21 | 22 (3) | — | — | 15 | — | 18 |

On CPU. inferllm-rs is compared with its `f32` weights, on the 5 most probable options at each position of a text; imagine-rs, with diffusers in `f32`. The other devices give almost the same, except:

- **CUDA with `f16` and `bf16`** also computes in that type: SD 54 and 37 dB, DiT 49 and 35.
- **DiT with `q8_0`:** 27 dB on GPUs, which do not round the activations to 8 bits.
- **XDNA** computes in `bf16`: DiT in `f32` drops from 70 to 34 dB and SD from 80 to 69.

(2) The `f32` file comes from a `Q8_0` one, so going back to that type loses nothing: on GPU the difference is 0. (3) With the rest in `f16`. Below about 30 dB the image is correct, but with a different composition.

**File formats:**

| Product | safetensors | GGUF | `.pt`, `.pth`, `.bin` | `.bpk` |
|---|---|---|---|---|
| inferllm-rs | ✅ (4) | ✅ | ✅ (5) | — |
| imagine-rs | ✅ | — | ✅ original DiT | — |
| forja-rs, `io::Weights` (`tests/weights.rs`) | ✅ | ✅ | ✅ | ✅ |

(4) Hugging Face directories, with `config.json` and `tokenizer.json`. Qwen3-0.6B and Llama 3.2 1B give the same text as from GGUF, and the GPTQ, AWQ and bitsandbytes (NF4) models, the same as transformers in `f32`. NVFP4 and MXFP8 generate correct text on CUDA, without comparison ([results](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#directorios-de-hugging-face)).

(5) `pytorch_model.bin` in a Hugging Face directory, tested with the Qwen3-0.6B weights saved with `torch.save`.

## Sources

- PyTorch: installed 2.16.0 package and [ExecuTorch backends](https://docs.pytorch.org/executorch/main/backends-overview.html).
- Browser usage: [Can I use](https://caniuse.com/webgpu) and Web3D Survey ([WebGPU](https://web3dsurvey.com/webgpu), [WebGL 2](https://web3dsurvey.com/webgl2)), consulted on December 22, 2026.
- Burn: README, book and public API of all its crates at 0.23.0-pre.4 (`aa816f6`), extracted with `scripts/burn_api.py`.
