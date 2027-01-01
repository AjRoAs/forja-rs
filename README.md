# forja-rs

[Español](README.es.md)

<img src="assets/logo.svg" alt="forja logo: a shield with a hammer striking an anvil" width="360">

Small tensor, autograd and neural network library in Rust. The same model trains and runs inference on CPU, GPU and NPU.

```rust
use forja::{Device, Rng, Tensor, nn::{Linear, Module}, optim::AdamW};

let device = Device::best(); // or Device::open("cuda:0")?
let mut rng = Rng::new(0);
let model = Linear::new(4, 2, true, &mut rng, &device);
let mut opt = AdamW::new(model.params(), 1e-3, 1e-2);

let x = Tensor::randn(&[8, 4], &mut rng, &device);
let loss = model.forward(&x).cross_entropy(&[0, 1, 0, 1, 0, 1, 0, 1]);
opt.step(&loss.backward());
```

The package is called `forja-rs`, and code uses it as `forja`:

```toml
[dependencies]
forja = { package = "forja-rs", path = "../forja-rs" }
```

## Hardware

| Device | Id | Status |
|---|---|---|
| CPU | `cpu` | Tested on x86-64 |
| Microcontrollers, without an operating system | `cpu` | Tested only in QEMU, a Cortex-M4F: [EMBEBIDOS.md](docs/en/EMBEBIDOS.md) |
| GPU via Vulkan | `gpu:N` | Tested on NVIDIA and AMD |
| Browser, via WebGPU | `gpu:0` | Tested in Chrome and Firefox on Linux, with [asynchronous reads](docs/en/BACKENDS.md#browser) |
| Browser, via WebGL 2 | `webgl` | Tested in Chrome (real GPU) and Firefox (in software) on Linux, for inference |
| Browser, CPU in WebAssembly | `cpu` | Tested in Chrome and Firefox, a single thread |
| GPU via DX12 | `gpu:N` | Tested on NVIDIA and on an integrated Radeon, [on Windows](docs/en/BACKENDS.md#windows) |
| GPU via Metal | `gpu:N` | Untested |
| NVIDIA GPU via CUDA | `cuda:N` | Tested |
| AMD GPU via HIP (ROCm) | `hip:N` | Tested on an integrated Radeon |
| GPU via OpenCL | `opencl:N` | Tested on NVIDIA and on an integrated Radeon, [on Windows](docs/en/BACKENDS.md#windows) |
| AMD XDNA 2 NPU (Linux) | `xdna` | Tested, matrix products only |
| Intel NPU and GPU | `openvino:NPU`, `openvino:GPU` | Untested on Intel; matrix products and whole ONNX models |
| Apple NPU | `coreml` | Never run, matrix products only |
| Qualcomm NPU | `qnn` | Tested only in an emulator; matrix products and whole ONNX models |
| Google Coral (Edge TPU) | `coral:N` | Never run on a Coral; whole ONNX models in 8 bits, inference only |
| CPU with TensorFlow Lite | `tflite` | Tested; the same models in 8 bits, to check them without a Coral |

`cargo run --example devices` lists what your machine has. Details and requirements in [docs/BACKENDS.md](docs/en/BACKENDS.md).

**Pure Rust:** it builds with `cargo build`, without SDKs or a C compiler. Each vendor's drivers are loaded at startup, if they exist. The programs that run inside the chip are not Rust: WGSL, a C file that the driver compiles, PTX and a binary for the AMD NPU.

## What it includes

- **Tensors:** dense, with broadcasting.
- **Open any weights:** `io::Weights::open` recognizes by their content safetensors (also split across several files), GGUF, `.pt`/`.pth`/`.bin` and `.bpk`, or a Hugging Face directory. It gives names, shapes and types without loading, reads each tensor when requested, quantizes it while reading (`io::Recipe`, with rules by name) and saves the result. GPTQ, AWQ, bitsandbytes, NVFP4 and MX layers appear as a single weight. It also reads the LoRA adapters of PEFT and llama.cpp (`io::Adapter`), to merge them or to keep them beside the weights. [How to use it](docs/en/BACKENDS.md#weights-of-any-format). From the terminal: `cargo run --release --example weights -- MODEL [OUTPUT.gguf] --quant q4_k`.
- **Compute in `f16` or `bf16`:** `forja::autocast(DType::F16, || ...)` uses cuBLAS and cuDNN on CUDA, rocBLAS on HIP and cooperative matrices on Vulkan, if they are present; tensors that are already of that type do not need to ask for it. `Device::set_tf32` does the same with rounded `f32`. [Where and with what precision](docs/en/BACKENDS.md#half-precision-and-tf32). [How much it gains](docs/en/COMPARATIVA.md#diffusion-in-half-precision).
- **Common program options:** `forja::Setup` reads `--device`, `--dtype` (`f32`, `tf32`, `f16` or `bf16`) and `--quant`.
- **One model on several devices:** `--device cuda:0+cpu` fills the GPU and leaves the rest on the CPU, `20@cuda:0+cpu` sets how many blocks go to the GPU, `auto` decides by measuring, and `cuda:0,vae=hip:0` puts each network of a program in its place. It works for CPU, GPUs from different vendors and NPU, and only for inference. [How to use it](docs/en/BACKENDS.md#a-model-on-several-devices).
- **Quantized weights from Hugging Face:** `nn::QuantLinear::load` reads a GPTQ (2, 4 and 8 bits), AWQ, bitsandbytes (`NF4`, `FP4` and 8 bits), NVFP4, MXFP8 or MXFP6 layer by the names of its tensors. `BlockWeight::quantize` creates MX, NVFP4, `NF4` and `FP4` weights, and `forja::calibrate` calibrates GPTQ and AWQ, which `QuantLinear::save` saves for transformers. [How they work](docs/en/BACKENDS.md#block-weights-from-outside-gguf).
- **ONNX quantization:** `quantize_linear` and `dequantize_linear`, per tensor, per axis and per block.
- **Quantize with your own scheme**, weights and activations: `QuantScheme` chooses the type, symmetric or affine, and one scale per tensor, axis or block; `nn::Quantizer` applies it to a whole model by layer names and `Graph::quantize`, to an ONNX model. On CPU, 8-bit products and convolutions are computed in integers. [How to use it](docs/en/BACKENDS.md#quantizing-weights-and-activations). `Tensor::fake_quantize` rounds in the forward pass and lets the gradient through, to train with quantization (QAT).
- **Importance matrix:** `io::Imatrix` reads, writes and computes those of llama.cpp, and all GGUF formats use it when quantizing, with the same bytes as ggml.
- **Types:** `f32`, `f16`, `bf16`, `f64`, the four ONNX `float8` (E4M3FN and E5M2 with their FNUZ variants), `float4` E2M1, signed and unsigned integers of 2, 4, 8, 16, 32 and 64 bits, `bool` and the GGUF quantized types `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `TQ1_0`, `TQ2_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` and `IQ3_S`, byte for byte identical to those of ggml ([one exception](docs/en/BACKENDS.md#grid-formats)). `layer.weight.convert(DType::Q4K)` quantizes a layer, and `layer.weight.quantize(DType::IQ2_XXS, Some(&importance))` uses an importance matrix.
- **Second derivatives:** `Tensor::backward_graph` gives gradients that can be differentiated again, and `forja::functional`, `hessian`, `jacobian` and `jvp`. [What they cover](docs/en/BACKENDS.md#second-derivatives).
- **Math functions:** besides the basic ones, special functions (`lgamma`, `erfinv`, Bessel), quantiles, histograms and searches, FFT over several axes, eigenvalues of symmetric matrices, pseudoinverse and matrix exponential, compared with PyTorch in `f32` and `f64`. `forja::distribution` gives seven distributions with samples, density, entropy and divergence.
- **Layers:** linear, convolution, embedding, normalizations, pooling, activations, multi-head attention (self and cross), transformer encoder and decoder (also step by step), LSTM, GRU and RNN. `nn::Init` to initialize, LoRA by names, freeze parameters, switch the whole model to evaluation (`ModuleExt::eval`), print it (`summary`) and configurations in JSON with `forja::config!`. A custom model declares its layers with `forja::submodules!`, without `derive` macros.
- **For language models:** `nn::attention` with GQA and a causal mask aligned for the cache, `nn::Rope` (angles like those of ggml, with linear scaling, `freq_factors`, YaRN and NTK), `Tensor::rms_norm`, `Tensor::gated_delta` (the linear attention of Qwen3.5), `nn::LatentAttention` (the MLA attention of DeepSeek V2 and V3, which only caches its latent), Mamba 1 and 2, RWKV 6 and 7, `nn::Moe`, `Tensor::swiglu` and `nn::KvCache` (`f32`, `f16` or `Q8_0`), which writes each token in its place and computes attention without copying the cache (`KvCache::attention`; with a sliding window or a cap on the scores, `KvCache::attention_with`; with the sinks of gpt-oss, `KvCache::attention_with_sinks`, which does copy it; for the layers of Gemma 4 that read the keys and values of another one, `KvCache::attention_over`). `nn::KvPool` gathers the caches of several sequences of different length, which come and go, and computes one step of all of them in one pass. `to_device` and `get_on` take a cache to the host and back. A sequence enters the pool one tensor at a time, so it is not twice in memory. If the memory ends in the middle of a step, the caches keep what they had. The model, the tokenizer and the sampling are in the separate crate [inferllm-rs](https://github.com/AjRoAs/inferllm-rs).
- **Optimizers:** `Sgd` (momentum, Nesterov), `Adam`, `AdamW` (AMSGrad, cautious decay), `AdaGrad`, `RmsProp`, `Adafactor`, `Lamb`, `Adan`, `Lion`, `Muon` and `Lbfgs` (with Wolfe search), compared with PyTorch, timm and transformers. Also `RAdam`, `NAdam`, `Adamax`, `Adadelta`, `ASGD`, `Rprop`, `Lars` and `Adam8` (8-bit state, like bitsandbytes), [less tested](docs/en/PENDIENTE.md). Weight averages with `Ema` and `Swa`. Parameter groups with their own optimizer and rate (`Groups`, `nn::ParamGroup`). Gradient clipping (`clip_grad_norm`, `clip_grad_norm_each`, `clip_grad_value`) and schedulers (`Schedule`: steps, exponential, cosine, linear, warmup + cosine, Noam, combined and `OneCycleLR`; `Plateau` for `ReduceLROnPlateau`).
- **Loss functions** (`forja::loss`): cross entropy with weights, smoothing and ignored classes, BCE, KL, Huber, `smooth_l1`, margin, triplet, Gaussian, Poisson and style (`gram_matrix`), with the PyTorch formulas; and `Ctc` and `Rnnt` for speech.
- **Mixed precision:** with `bf16`/`f16` parameters, `master_weights()` keeps a copy in `f32` so as not to lose small steps, `state_dtype()` keeps the optimizer statistics in a narrower type and `LossScaler` scales the loss like PyTorch's `GradScaler`.
- **Train at scale:** `io::save_checkpoint` and `io::load_checkpoint` save model, optimizer and whatever the loop asks for (step, `Rng::state`): resumed training gives the same weights, bit for bit. `Tensor::checkpoint` recomputes activations instead of storing them. `linear.add_lora(rank, alpha, rng)` adds a LoRA adapter like that of PEFT, also over quantized weights, `merge_lora` merges it, and `io::save_lora` saves it for PEFT.
- **Train on several devices**, even of different types: by data (`parallel::DataParallel`), by layers (`parallel::Pipeline`), by tensors (`Device::sharded`) and across processes (`process::Group`). NCCL and RCCL are used if present. [Which to choose and what is tested](docs/en/BACKENDS.md#training-on-several-devices).
- **Use another machine's GPU, optional:** the crate [`forja-remote`](crates/forja-remote/README.md) opens it as one more device, `remote:HOST:0`, also from the browser, and includes the server. `Cluster` joins several machines. Training gives the same weights as locally, bit for bit. Traffic is unencrypted.
- **ONNX models:** `forja::graph` reads them without dependencies, with subgraphs (`If`, `Loop`, `Scan`), sequences and functions, folds constants and normalizations, and runs them on any device. It passes 2156 of the 2228 [official tests](docs/en/ONNX.md). On the Qualcomm (QNN) and Intel (OpenVINO) NPUs the model is compiled whole, without returning to the CPU between operations. Example: `cargo run --release --example onnx_model -- model.onnx --device qnn`. If it does not fit on the GPU, `--device cuda:0+cpu` (`Session::split`) [cuts it across several devices](docs/en/BACKENDS.md#a-model-on-several-devices). With `Graph::calibrate`, a model goes to 8 bits for the Google Coral, or to a TensorFlow Lite file with `Graph::to_tflite`.
- **PyTorch and Burn weights:** `io::PtFile` reads `.pt`/`.pth` (zip, *legacy* and the TAR of 0.1) with its own pickle reader that executes nothing (training arguments, `argparse.Namespace`, are read as a dictionary), reading each tensor when requested; `io::BurnPack` and `io::burnpack::save` read and write Burn's `.bpk`; `io::Remap` renames, filters, transposes and partially loads with a report. torchvision's ResNet-18 (its two `.pth`), all-MiniLM-L6-v2 and bert-tiny give the PyTorch output on CPU, Vulkan, CUDA, HIP and OpenCL (`examples/pt`, `scripts/check_pt_models.py`).
- **Weights:** safetensors, with PyTorch names and shapes for the basic layers. Each tensor keeps its type. The format does not allow GGUF blocks or 2- and 4-bit integers. `F4E2M1` requires an even number of elements.
- **Data:** the crate [`forja-data`](crates/forja-data/README.md) gives batches on several threads with a reproducible and resumable order, transforms, augmentations on the device, folders of images, audio and text, SQLite, Parquet, Hugging Face without Python, and MNIST, CIFAR, AG News and Speech Commands.
- **Training loop, optional:** the crate [`forja-train`](crates/forja-train/README.md) gives epochs, validation, metrics, checkpoints (the latest, the best), early stopping, logs and a terminal dashboard, on one or several devices. Interrupted training continues at the same batch and gives the same weights, bit for bit.
- **Reinforcement learning, optional:** the crate [`forja-rl`](crates/forja-rl/README.md) gives environments, policies, transition memory, parallel environments, DQN, PPO, A2C and SAC. `cargo run --release -p forja-rl --example cartpole` solves CartPole in seconds.
- **Automatic fusion:** on GPU, chains of elementwise operations run in a single generated kernel, with the same bits as run separately. `Device::set_fusion` turns it off. [How it works](docs/en/BACKENDS.md#automatic-fusion).
- **Graphs from code:** `Graph::capture` records a model written with forja-rs layers and compiles it whole for an NPU, as if it came from ONNX. [How to use it](docs/en/BACKENDS.md#models-written-in-forja-rs-as-a-graph).
- **Save to ONNX:** `Capture` and `Graph::save_onnx` write that model to use it in onnxruntime or another program, with a free batch size.
- **Measure:** `forja::profile::Profile` tells how long each layer and each kernel takes on the device clock, and what fraction of its limit it reaches. Example: `cargo run --release --example profile -- transformer cuda:0`.
- **Split by measuring:** `forja::links` measures the latency and bandwidth between devices, memory and disk; `forja::flow`, what crosses between layers and the best split; and `forja::stream` speeds up copies. [How to use them and what is untested](docs/en/BACKENDS.md#measuring-links-and-choosing-the-split).
- **Control the device:** used and peak memory, memory limit, temperature and watts, which APIs lead to the same card, [catchable memory errors](docs/en/BACKENDS.md#measuring-errors-and-memory) and compiled kernels saved to disk. `Device::external` accepts a backend written outside forja-rs or a `wgpu` device that the program already opened.
- **Vision:** the crate [`forja-vision`](crates/forja-vision/README.md) gives morphology, filters, color, connected components, affine transforms and image saving, checked against OpenCV, and resizes 8-bit images bit for bit as Pillow and torchvision.
- **Audio:** the crate [`forja-audio`](crates/forja-audio/README.md) gives mel filters, the log-mel spectrograms of Whisper and NeMo and Kaldi's fbank, checked against librosa, transformers and torchaudio.
- **Metrics:** the crate [`forja-metrics`](crates/forja-metrics/README.md) gives classification, regression, text, PSNR, SSIM, Dice, LPIPS, DISTS, FID and A-FINE, in batches and checked against scikit-learn, torchmetrics and the original implementations.
- **GGUF:** `io::gguf::Gguf::open` reads the metadata and then each tensor when requested, in its type. `io::gguf::save` writes files that llama.cpp loads.

## Limits

- Second derivatives do not cover CTC or RNN-T.
- Splitting training across GPUs has not been tested with two identical ones, so there are no measurements of how much it speeds up. With very different devices it is usually slower than with the fast one alone: it is useful for what does not fit on one.
- `f64`, `i64` and `u64` compute in 64 bits on the CPU and on NPUs. GPUs store them whole but compute in `f32` or `i32`: they warn once when loading values that lose precision, and integers that do not fit saturate. `Device::computes` tells which is the case. The numbers in `x * 0.1` are `f32`: with `f64` tensors, use `x.mul_f64(0.1)`. `matmul_t` reads `f16`, `bf16` and quantized weights directly.
- Quantized weights are not trained, although gradients pass through them.
- One-pass attention only covers calls without an explicit mask (causal or not) and without gradients; with a mask or when training it is composed. On WebGL, in addition, the whole cache is copied at every token.
- `Conv2d` has no groups or dilation: use `nn::Conv` for that.
- `Tensor::gelu` is the tanh approximation; the exact one, PyTorch's default, is `gelu_erf` (or `nn::Activation::Gelu`). `nn::TransformerBlock` uses the approximate one; `nn::TransformerEncoder`, the exact one.
- In forja-rs boolean masks `true` is visible, as in PyTorch and the opposite of Burn.
- Incompatible shapes `panic!`; opening a device or reading a file returns `Result`. If the GPU runs out of memory, the operation does `panic!` except inside `forja::attempt`, which returns the error.

## Tests

```sh
cargo test                                      # all visible devices
cargo test --profile quick                      # the same, builds about 10 times sooner; no good for measuring speed
FORJA_TEST_DEVICES=cuda:0,xdna cargo test       # only some; fails if they do not exist
cargo test --no-default-features --features std # CPU only
cargo test --no-default-features                # without the standard library, as on a microcontroller
```

`tests/dtypes.rs` compares the quantized formats with ggml. `tests/calibrate.rs` compares GPTQ and AWQ with GPTQModel and AutoAWQ, and the importance matrices with the llama.cpp files. `tests/blocks.rs` compares those outside GGUF with torchao, microxcaling, bitsandbytes, GPTQModel and ONNX, and runs layers of real models. `tests/quantization.rs` compares the schemes with torchao and the 8-bit models with onnxruntime. `tests/llm.rs` reads a GGUF written by gguf-py with all types and compares its values and the RoPE, also with YaRN, with ggml (`scripts/gen_llm_fixtures.py`), and cached attention with full attention. `tests/decoder.rs` compares one-pass attention, RMSNorm, SwiGLU and RoPE with loops in `f64`, and checks that writing to the cache does not change what was read before, or its clones. `tests/torch_parity.rs` compares with PyTorch each operation, its gradients and 8 training steps of a transformer. `tests/training.rs` checks that resuming gives the same weights and compares schedulers, gradient clipping and LoRA with PyTorch.

## Documentation

- The API: `cargo doc --open -p forja-rs`. The first page is a guide with examples.
- [Instructions for agents](AGENTS.md), and for whoever wants to change forja-rs: where everything is, rules, how to test and traps.
- [Microcontrollers and `no_std`](docs/en/EMBEBIDOS.md): what works, how much space it takes and how to test it in QEMU.
- [Backends](docs/en/BACKENDS.md): requirements, status and how to test each one.
- [Comparison with PyTorch and Burn](docs/en/COMPARATIVA.md): features and timings.
- [ONNX tests](docs/en/ONNX.md): which operators pass.
- [Parity with Burn](docs/en/PARIDAD-BURN.md): each Burn feature and its status in forja-rs.
- [Using forja-rs from a Burn program](docs/en/MIGRAR-DE-BURN.md): the `burn-forja` backend.
- Timings of each operation: [against PyTorch](docs/en/OPERACIONES.md), [against the other libraries](docs/en/OPERACIONES-LIBRERIAS.md), [the first call](docs/en/OPERACIONES-PRIMERA.md) and [how they are measured](docs/operaciones/LEEME.md).

What is missing and what comes next (all but Pending, and how the timings are measured, are only in Spanish):

- [Roadmap](docs/HOJA_DE_RUTA.md): goal, design rules and phases.
- [Plan](docs/PLAN.md): the stages to catch up with other libraries, and which are done.
- [Tasks](docs/TAREAS.md), with their [detail](docs/TAREAS-DETALLE.md): what remains to be done, by type.
- [Pending](docs/en/PENDIENTE.md): untested hardware and limits of each part.
- [Features of other libraries that are missing](docs/PARIDAD-PENDIENTE.md).
- [Ceiling of 8-bit products on CUDA](docs/TECHO-PROMPTS-CUDA.md): the study behind one of the pending decisions.

## Adding hardware

Implement the `Backend` trait (`src/backend/mod.rs`): 13 required methods and the rest optional: one-pass versions of what, if they are missing, is composed from the required ones. [BACKENDS.md](docs/en/BACKENDS.md#one-pass-operations) says which ones there are and which backend has each. Autograd, layers and optimizers do not change.

## License

[MIT](LICENSE). What comes from other projects keeps its own: [THIRD_PARTY.md](THIRD_PARTY.md).
