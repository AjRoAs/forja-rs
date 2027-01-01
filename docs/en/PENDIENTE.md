# Pending

[Español](../PENDIENTE.md)

Pending tasks, by type, are in [TAREAS.md](../TAREAS.md); the kanban board was retired on 27-12-2026. What follows is documented here and nobody is doing it:

- testing on hardware we do not have (the next section);
- [features of other libraries that are missing](../PARIDAD-PENDIENTE.md).

## Testing on hardware we do not have

| What | Needs | What can fail |
|---|---|---|
| Core ML | Mac with Apple Silicon | It has never been run |
| Metal | Mac | It has never been run |
| QNN | Snapdragon X laptop or Snapdragon phone | fp16 precision, permissions and stub/skel libraries |
| Intel NPU | Core Ultra | Precision and minimum size that pays off |
| Intel GPU | Arc or integrated | It has only been run on an NVIDIA |
| HIP on Windows | AMD card and the HIP SDK | It has never compiled a kernel: the driver does not ship HIPRTC |
| Google Coral | Coral USB, M.2 or PCIe, and `edgetpu_compiler` | It has never been run, nor has a model been compiled: the compiler leaving operations on the CPU, library versions |
| ARM64 | Any board or Mac | It only compiles |
| Microcontrollers | Board with a Cortex-M4F or M7F, 1 MB of flash and 128 KB of RAM | It has only been run on QEMU: real timings, stack and memory |

The steps are in [BACKENDS.md](BACKENDS.md#how-to-test-each-one).

**When to consider it tested**

- **Core ML, Metal, HIP on Windows and Intel GPU:** `FORJA_TEST_DEVICES=<id> cargo test` green. Core ML compiles for macOS and iOS, and coremltools accepts the model it generates.
- **Whole graphs on QNN and on the Intel NPU:** `cargo run --release --example onnx_model -- MODEL --device qnn` (or `openvino:NPU`) with mnist-12, squeezenet1.1, resnet18-v1 and mobilenetv2-12 gives `programs()==1`, `host_nodes()==0` and the reference output within `fp16`. Today they pass on the QNN x86 emulator and on the OpenVINO CPU plugin. The emulator can reject graphs that the chip accepts and the other way around (`FORJA_GRAPH_LOG=1`). `MAX_FIRST` in `qnn.rs` splits matrices over 4 MiB because of a limit of the emulator: a chip may need a different value.
- **Google Coral, without the chip:** export those four models with `--example onnx_model -- MODEL --tflite F` and run them through `edgetpu_compiler -s F`, a closed-source Google program that nobody has authorized running here. Open doubts: version 3 of `MUL`, constants with broadcasting, `TRANSPOSE` and `PAD`.
- **Google Coral, with the chip:** `FORJA_TEST_DEVICES=coral:0 cargo test --test coral --test graph` green, and `--example coral` with nearly the accuracy of `tflite` on MNIST (98.93%).
- **Windows x64:** the tests run on CPU, CUDA, OpenCL, Vulkan and DX12 ([results](BACKENDS.md#windows)); HIP is missing, and so is knowing why NVIDIA's OpenCL sometimes says there is no memory with the card empty.
- **DX12, what is left** (the tests pass on the Radeon 860M and on the RTX 5070 Laptop):
  - Measure its speed against Vulkan on both cards.
  - Run `burn-forja` and provoke a real out-of-memory.
  - Shorten the first run: FXC takes seconds on the big kernels. With an empty cache, a single `linalg` test (`small_batches_in_several_groups`) took 335 s on the RTX; what part of that is compiling has not been measured.
  - Repeat the tests in the browser (WebGPU): `0389a3c` also changes how the WGSL kernels of every `gpu:N` read `F16` and `TQ1_0`. `opencl:0` (RTX) and HIP have not been run either. The commit message says "OpenCL (RTX)", but what was run was `opencl:1`, the Radeon.
  - Compile for the browser and for Linux: it has not been done since the `gpu` feature brings in `libloading`.
  - Run the suite on Intel and on WARP, the Windows software device. They use the software `fused`, which has only been checked on the Radeon.
  - Find out why that `fused` fails on NVIDIA about 250 times per million polynomials, when step by step the same numbers come out right. Its `mad` is used there, so today it has no effect.
  - The `Gpu::from_wgpu` devices without `PASSTHROUGH_SHADERS` still use the wgpu compiler, with its errors in NaN, -0 and order of sums.
  - Sine, cosine and tangent above 1e5 are not checked, as in Vulkan: on the Radeon, the sine of 1e10 gave 0.
- **macOS and Linux ARM64:** they only pass `cargo check` from Linux; running the tests on them is still to be done, by hand or with continuous integration.
- **Two identical GPUs:** card-to-card copy, NCCL with one process per card and RCCL ([detail](../PARIDAD-PENDIENTE.md)).
- **WebGPU on the Radeon 880M:** `python scripts/web.py test`. On the RTX it passes with Chrome 159 and Firefox 162; on the Radeon it has not been repeated since 23-12-2026.

When done, change the state in `src/device.rs` from `Untested` to `Tested` and update README, BACKENDS and COMPARATIVA.

## To be implemented

1. **Speed on CUDA** ([timings](COMPARATIVA.md#layers-on-cuda)): the layers are level with PyTorch in `f32`. Still behind are `take_along_axis` and `scatter` (3 to 16 times, measured before their latest changes) and, by a small margin, `sort` of a million elements (1.2 times) and `cummax` of 1000x1000 (1.4 times); with 4 and 16 million they are ahead or level. On Vulkan, on the same RTX, `cumsum` and `cumprod` of 16 million take 1.08 and 1.07 times what PyTorch takes on CUDA: reading one element costs 0.029 ms on Vulkan and 0.006 on CUDA, and without that read they tie.
   - **Convolutions against TF32:** Winograd wins on the 3x3 ones except when there are many channels and few pixels (1280 channels at 16x16: 1.8 times slower). The 3x3 with stride 2 (1.85 times) and the 1x1 (1.16) also lose against TF32, not against exact `f32`; the gradient of the 7x7 with stride 2 loses against both.
   - **Convolution gradients in `f32` with stride greater than 1:** cuDNN is only fast with engines that do not repeat the bits, and they are not used. The image gradient can be written as one stride-1 convolution per phase of the stride.
2. **Speed of convolutions on Vulkan and WebGPU** (`t_1629ba8f`; in `f16`, `t_d7d7940d`): 1- and 2-axis layers now run in one pass, and the 3x3 ones with stride 1 and their gradients through Winograd, at 0.8-1.2 times the time of PyTorch on CUDA with TF32. Still 1.2 to 3.8 times behind are the 1x1, stride-2, 1-D, grouped and dilated ones, and 19 times behind the 3-axis ones ([table](OPERACIONES.md)). The image gradient with stride greater than 2 and the 3-axis ones still copy windows. On CPU softmax is 1.3 times behind PyTorch, limited by memory and not by computation.
   - **Quantized weights on Vulkan with 16 rows or more** (`t_c07b2c16`): the goal is to match or beat llama.cpp b13548 with TF32. Measured on 29-12-2026 with 22 formats, 4096 x 4096 and 8 chained layers, with the CPU busy ([tables](../operaciones/ggml-vulkan-tf32-5070-860m.md)). Mean speed relative to llama.cpp; more than 1 means forja wins:

     | GPU | 16 rows | 256 rows | 256 rows, with `f16` copy |
     |---|---|---|---|
     | Radeon 860M | 0.92 (wins in 10 of 22) | 1.01 (13 of 22) | 1.50 (22 of 22) |
     | RTX 5070 Laptop | 0.75 (1 of 22) | 0.58 (0 of 22) | 0.75 (1 of 22) |

     - **RTX, the main thing:** unpack the weights inside the `VK_NV_cooperative_matrix2` matrix load, like llama.cpp (`mul_mm_cm2.comp` and `dequant_funcs_cm2.glsl`): `coopMatLoadTensorNV` receives one function per format. It needs a GLSL shader compiled to SPIR-V, like `flexible.comp`. Start with `Q4K`, whose scales llama.cpp reads beforehand and leaves in workgroup memory, and measure it before writing the other formats.
     - **RTX, the product itself:** with the `f16` copy nothing is unpacked any more and it still runs at 0.75. llama.cpp accumulates in `f16`; forja adds stretches of 256 products in `f16` and the stretches in `f32`. What is still unknown is how much that difference costs and how much precision is lost without it. Preparing the activations also costs about 0.028 ms per layer.
     - **RTX with 16 rows:** the `Q4K` kernels add up to 0.073 ms per layer and the full measurement gives 0.133, against 0.105 for llama.cpp. What causes the rest is still to be found.
     - **Radeon without copy:** the lattice formats. With 256 rows, `IQ1_*`, `IQ2_*` and `IQ3_*` run between 0.48 and 0.77, and `Q2K` at 0.84. With 16 rows `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q3K` and `Q8_0` also lose; the last one won by a little when repeated after `449edd0`.
     - **The `f16` copy** (`FORJA_VULKAN_PACKED_MIB`) is off by default because it spends 32 MiB more per 4096 x 4096 matrix. Whether it turns itself on when there is spare memory is still to be decided.
     - **Measurements and tests:** repeat the table with the machine idle; measure the RTX after `449edd0`, and measure the Radeon 880M and the RTX 5060 Ti. The core and `forja-train` tests pass on CPU and on both GPUs through Vulkan (830 on each, on a tree equivalent to `6db6963`); CUDA, OpenCL and the other crates are missing.
     - **When measuring:** non-zero data, different layers chained and all accumulators written. Without that, isolated benchmarks gave false timings ([detail](BACKENDS.md#products-on-vulkan-and-webgpu-with-stored-weights)).
   - **`max_pool2d` with NaN:** the gradient of a window with a NaN is lost; PyTorch gives it to the position of the NaN. The values match.
3. **Data types, what is missing:**
   - Of the block weights (`BlockWeight`):
     - Quantize the activations, as NVFP4 and MXFP8 do on recent hardware. Today the weights are read and `input_scale` is ignored.
     - 3-bit GPTQ, llm-awq AWQ and groups that are neither multiples of 16 nor the whole row: they give an error.
     - Read a layer without going through the CPU and save it in its format.
     - A WebGL kernel. Today it unpacks the weights on the CPU on every product.
     - Check the WGSL kernels with WebGPU in a browser.
   - **`forja::calibrate`:** the GPTQ factorization and the column-by-column rounding run on the CPU; measuring models of more than 1,000 million parameters is still to be done.
   - Report to llama.cpp the `IQ3_S` error with stretches of zeros ([detail](BACKENDS.md#grid-formats)).
   - Repeat with the machine idle and 10 threads the [table against ggml](COMPARATIVA.md#stored-weights-against-ggml): it was measured with 4, among other processes.
   - Products on CPU without AVX-512, and on ARM: the fast kernels for few rows only exist for AVX-512, and they have not been compared with ggml on a processor that lacks it.
   - `int8` products inside the NPUs. Today AMD's receives the `bf16` weights as they are; quantized ones are converted to `f32` first.
   - Convolution, attention and other operations with quantized weights without converting them to `f32`.
   - **Computing in 64 bits on GPU.** The CPU and the NPUs already do it with `F64`, `I64` and `U64` ([BACKENDS.md](BACKENDS.md#computing-in-64-bits)). CUDA and HIP have `double`; OpenCL, only with `cl_khr_fp64`; WGSL does not have it. On CPU too, these stay in 32 bits: the `roi_align` weights, the windows (`hann_window`...), the `nn::Rope` tables, the optimizer coefficients and integer matrix products. The 6 ONNX `LogSoftmax` expanded in `float64` have no fix: they write `log(1 + 8,5e-18)`, which is 0 in `f64` too. `Tensor::log_softmax` does give the correct value.
   - **The ONNX importer in 64 bits.** `forja::graph` converts `double`, `int64` and `uint64` to `f32` and `i32` on all devices, even though the CPU already computes in 64. Of the ONNX tests, 6 need it ([list](COMPARATIVA.md#onnx-operators)).
   - Products with `float8`/`float4` weights without widening them (today `matmul_t` converts them to `f32`), and the `float8e8m0` type (4 `Cast` tests).
   - **Half-precision and TF32 rows behind PyTorch** (`t_e078508a`; measurements of 27-12 in `docs/operaciones`). Times slower than PyTorch's fastest mode: on CUDA, no row goes above 1.05; on HIP with `set_tf32`, the dilated one and the `bf16` conv (1.11) and two 3x3 (1.06-1.07); on OpenCL, the stride-1 3x3 `f16` and `bf16` (1.38-1.40 with 2x320 and 1.13 with 1x512), the 3x3 with stride 2 (1.12, and 1.10 in `f16`) and several products (up to 1.15); on Vulkan on the Radeon, nine, from 1.16 to 1.92 (`bf16` and the 3x3 `f16`, where PyTorch uses MIOpen's `f16` Winograd, less precise); on Vulkan on the RTX, from 1.05 to 2.14, and those that take less than 0.3 ms pay some 0.02-0.03 ms of submission; on the CPU, the `bf16` conv (1.15 against the table; taking turns, 0.85) and `f16 sum last axis` (1.11).
   - **Computing in `f16` outside CUDA.** Products and ungrouped convolutions already do on HIP (rocBLAS or own kernels on RDNA 3), on Vulkan (cooperative matrices) and on OpenCL over NVIDIA (own kernels). Still to do: adapt WMMA to RDNA 4 and reduce the cost of copying windows on the Radeon 880M. On the RTX, `f16` from 1024 to 2048 is still 1.3 to 2.3 times behind PyTorch with CUDA on OpenCL and Vulkan. Outside CUDA, the convolution gradients and the grouped convolutions are missing; the CPU has AVX512-BF16.
   - **Products without `io::Weights` or `Setup`:** speak-rs, view-rs, translate-rs, upscale-rs and transcribe-rs.
   - **`io::Weights`:** it quantizes with the CPU. It saves the tensors one at a time, except those of block layers and those that a `Remap` changes, which are all in memory.
4. **Whole graphs, what is missing** (see [BACKENDS.md](BACKENDS.md#whole-models-on-the-npu)):
   - **AMD NPU:** it still does only products. A whole graph needs AI Engine programs (mlir-aie) for convolution, activations and pooling, and chaining them without going through host memory.
   - **Core ML:** it does not receive graphs; an entire `mlprogram` would have to be generated instead of a single product.
   - **QNN and OpenVINO on real hardware:** they have only been run on the QNN x86 emulator and on the OpenVINO CPU plugin. On the Qualcomm chip the graph computes in `fp16`.
   - **Language models:** embedding `Gather`, `Where`, masks and the KV cache stay on the CPU; a whole transformer does not yet go to the NPU in one piece.
   - **Capture of models written in forja-rs** (`Graph::capture`): no gradients or value reads halfway, and untested on a real NPU.
   - **Variable shapes:** each input shape is another specialized graph and another compilation.
   - **Speed on CPU:** convolutional networks now match onnxruntime ([COMPARATIVA.md](COMPARATIVA.md#whole-onnx-models-against-onnxruntime)) with AVX-512 and with AVX2 (squeezenet with one thread, 1.06 times). The same kernels for ARM (NEON) have only been tested on an emulator: measuring and tuning them on a chip is still to be done. Groups of 16 channels (RegNet) are at 1.08 times. Transformers and detectors still run node by node, 1.3 to 3 times behind in the last measurement.
   - **8-bit models:** on CPU they are already computed in integers, 1.8 to 2.8 times behind onnxruntime ([timings](COMPARATIVA.md#8-bit-models), card `t_b8994898`). Still missing are a kernel for ARM (`sdot`), another for GPU, and saving the codes of a `QuantScheme` to file. `QLinearAveragePool`, `QLinearSoftmax` and the other `com.microsoft` operators that are not in [the list](BACKENDS.md#quantizing-weights-and-activations) are not imported.
   - **Training an imported model:** `TrainingSession` supports 131 ONNX operators, with recurrent networks, `Resize`, `TopK`, the `Scatter` ones and `Attention`, compared with PyTorch one by one and in whole models, only on the CPU; `Session` still runs without gradients. Subgraphs (`If`, `Loop`, `Scan`), the quantized ones and the preview variants of attention are missing, and give an error.
   - **Subgraphs on the NPUs:** `If`, `Loop` and `Scan` run node by node; only what lies outside them and has a known shape is compiled.
   - **Automatic fusion, what is missing** ([how it works](BACKENDS.md#automatic-fusion)): it only exists on CUDA, HIP, OpenCL and wgpu, not on CPU or WebGL. A product or a convolution does not absorb the activation that follows it, and 8-, 16- and 64-bit types cut the chain. Launching a repeated stretch at once is card `t_b9bfa84e`.
5. **Continuous integration** on Windows, macOS and Linux ARM64.
   - **Without `std`, what is missing** ([EMBEBIDOS.md](EMBEBIDOS.md)):
     - Cortex-M0 and M0+, which lack the atomic operations of `Arc`. Burn uses `portable-atomic`.
     - Take less flash: with a `dyn Backend` all operations are linked in, about 660 KB.
     - Read the weights from flash without copying them to RAM.
     - GGUF and ONNX graphs.
     - Kernels with Arm's DSP instructions for 8-bit weights.
6. **Missing layers:** see [COMPARATIVA.md](COMPARATIVA.md). Phase 2 is complete; of ONNX, text strings, `ImageDecoder` and whatever requires 64 bits are missing.
   - In `nn`, what is left without a fast path: attention with a mask (padding, window, `softcap`) is always composed, and `MultiHeadAttention` uses three separate projections. Recurrent layers with other activations or clipping do not use `lstm_cell`. The speed of the new layers has not been measured.
   - `nn::LatentAttention`, `nn::Mamba2` and `Tensor::wkv7` have no kernel of their own and have not been measured, and they have only been tested on the CPU and on software Vulkan. `wkv7` goes position by position: a long sequence takes many launches on a GPU. None of them takes a padding mask.
   - `SyncBatchNorm` synchronizes statistics and gradients between processes and has been checked against a reference on CPU, including uneven batches and resuming; the GPU tests and the second derivatives are missing. All processes must run forward and backward in the same order. For uneven batches the loss has to be scaled before backward; the batch-size weighting of `Group::reduce` after backward is not enough.
7. **Speed of the phase 2 operations** ([timings](COMPARATIVA.md#phase-2-operations-in-speech-models)). On CUDA they are level with PyTorch. What remains, on CPU, is GroupNorm (6 to 9 times). Of the FFTs, the recurrent layers, attention and the losses, against PyTorch's fastest mode (indicative measurements of 25-12-2026):
   - **Vulkan, short rows** (27-12-2026): a minimal operation with its read takes 0.024 ms through wgpu on the RTX and 0.008 through CUDA; on the Radeon 880M, 0.041 and 0.008 through HIP. With those extra 16 and 33 µs, PyTorch's time is not reached in the rows below even if the kernels take the same. In µs, forja / PyTorch / PyTorch plus that difference:
     - RTX: `nll` 31 / 15 / 31; prime FFT 29 / 15 / 31; 1024x1000 FFT 41 / 23 / 39; `cross_entropy` 52 / 39 / 55; 1 M FFT 63 / 51 / 67; 4096x1024 FFT 198 / 180 / 196. Two also have a slower kernel: real FFT, 62 / 36 / 52, and `multi_margin`, 48 / 27 / 43. In the FFT nothing made a difference: permuting workgroup memory as in CUDA (37 µs of kernel in both cases), writing out the load and store steps one by one (37), or reading and writing the points two at a time (39). Recording the commands underneath wgpu would save about 9 µs per submission, and even so `nll`, `multi_margin`, `cross_entropy`, the real FFT, the prime one and the 1024x1000 one would not get there.
     - Radeon: `nll` 54 / 28 / 61; prime FFT 76 / 64 / 97; `margin_ranking` 46 / 40 / 73; `nll` gradient 320 / 293 / 326.
   - **FFT of 1 M points on the RTX:** level, but the row is misleading. The timings come in jumps, about 43 µs or about 48 to 52, in forja and in PyTorch. The median of 100 to 300 runs is 48 µs on CUDA, 50 on OpenCL and 51 on PyTorch, and the minimum, 42 to 47 on all three. The table takes the best of 15, and there PyTorch lands more often on the short time: 1.06 on CUDA and 1.05 to 1.12 on OpenCL. Reading the result with `cuMemcpyDtoHAsync` behind the last kernel, as PyTorch does, changed neither the row nor the median.
   - **Gradient of the 128-unit GRU on Vulkan:** 0.236 ms against 0.210 for PyTorch, 1.12 times (before, 1.46). The kernels add up to 0.20 ms: sequence 57 µs, its gradient 51, the four products 72 and the rest 22. The remainder is wgpu: a minimal operation with its read takes 28 µs, against 8 on CUDA and 11 on OpenCL, and each additional launch, 3.5 to 4 µs against 1.7 and 2.5. With CUDA's submission the row would drop below 0.21. The LSTM on Vulkan (0.297 against 0.316) and the GRU on OpenCL (0.214 against 0.210) already meet the goal.
   - **128 LSTM on the CPU:** the gradient, 1.03 times with 1 thread and 0.92 with 10. With 4 threads it depends on which cores the system puts them on: both forja and PyTorch take about 1.95 ms or about 3.0. forja lands on the short time in half of the runs (before, in none) and PyTorch in 60%, so the medians go from 0.97 to 1.42 depending on the session; on the same four cores, 0.89. A single sequence: 0.65 with 4 threads and 1.04 with 1 in the best of 15 runs. In a 1.5 s loop, 0.87 and 1.10, the latter measured before laying the weights out in blocks.
   - **HIP on the Radeon 880M, CUDA and OpenCL on the RTX:** all measured rows meet the goal.
   - **Radeon 880M, the rest of the table:** it was measured without giving the two programs the same rest ([why it matters](../operaciones/LEEME.md#medir)). The HIP and Vulkan rows that come out behind have to be repeated with `--rest=10` before touching their kernels: in the 5x5, heat alone changed the time from 5.3 to 6.9 ms.
   - **CPU** (27-12-2026): all rows meet the goal. The 1024x1000 FFT varies a lot between rounds: from 0.21 to 0.35 ms, and PyTorch from 0.24 to 0.30. In two sessions of five alternating rounds, 0.79 and 1.03 by the best of each and 1.11 by the median.
8. **Training at scale, what is missing** (phase 7 is done):
   - **Multiple GPUs, what is missing** ([how it works](BACKENDS.md#training-on-several-devices), [detail](../PARIDAD-PENDIENTE.md)):
     - **Test it with two identical GPUs.** The card-to-card copy and NCCL have only been run with one RTX opened several times, and RCCL never. There is no measurement of how much the split speeds things up.
     - Sending the gradients during the backward pass (`Group::backward`) is done and tested on the CPU: it still has to be tested and measured on a GPU. `ShardedOptimizer::step`, accumulating batches and processes with several copies do not use it.
     - Sharded tensors: grouped, one- or three-dimensional convolutions, recurrent layers and own kernels gather the tensors before computing.
     - `process::ShardedOptimizer` splits the state between processes by whole parameters (ZeRO-1), tested on CPU. The model and gradients remain replicated; `Learner::shard_optimizer` does it in `forja-train`, with a single checkpoint, tested on CPU and with three processes on one card with CUDA, OpenCL and `gpu:0`; HIP is missing (no HIPRTC on this machine), and so is one card per process. A large parameter is not divided, it does not support `Groups`, and in a custom loop the checkpoint needs one partition per process.
     - `auto` chooses by the time of the forward pass, for training too.
   - **Splitting for inference, what is left.** Copies between GPUs go through the CPU. For split ONNX models (`Session::split`), still missing are splitting a node that does not fit alone, adjusting the memory of those with values of unknown size (today a fixed 1 GiB is added) and having `auto` try the NPUs. `auto` measures one token per block, so it does not optimize prompt reading, and for a whole network (`Setup::whole`) it chooses by the speed of the products, without checking whether it fits. Card: `t_993601e6` (long prompts of the CPU layers, on the GPU).
   - **Mixed precision, what is left.** There is a master copy in `f32` (`master_weights()`), state in `bf16`/`f16` (`state_dtype()`) and loss scaling (`LossScaler`). `autocast` covers products and convolutions, with their gradients on CUDA; the convolution gradients are missing on the other devices. `Adam8` keeps its state in 8 bits in blocks; the other optimizers do not.
   - **Optimizers:** of PyTorch's, SparseAdam is missing, which waits for sparse tensors. The last eight (`RAdam` to `Adam8`) have only been tested on the CPU.
   - **Training an imported ONNX model:** the gradients of mnist-12, of a narrow ResNet-18 and of a small text model match those of PyTorch on the CPU. It has not been tried on the other devices nor with the file `resnet18-v1-7`. `BatchNormalization` is trained with the statistics of the file.
   - **LoRA** on the GPUs: the adapters of the recurrent layers, which PEFT does not have, and `lora_dropout` have only been tried on the CPU. Recurrent layers have no dropout, and `io::save_lora` cannot save them in PEFT's format: for them, `io::save_params(lora_params(...))`. The factors are always `f32`.
   - **CTC and RNN-T on the GPU** (card `t_0408a9ab`). The recurrence is done on the CPU: with a model on CUDA, CTC costs 5 to 13 ms per step and in PyTorch 0.65 to 2.7 ([timings](COMPARATIVA.md#ctc-and-rnn-t)).
   - **New losses:** `multilabel_margin`, `multilabel_soft_margin`, `triplet_margin_with_distance` and `AdaptiveLogSoftmaxWithLoss` have been checked on CPU; repeating them on the other devices is still to be done. `multilabel_margin` and the adaptive softmax read the targets on the CPU; the custom distance requires inputs of equal shape. The adaptive softmax requires projections of non-zero width and `predict` evaluates all groups.
9. **External accelerators, what is missing** (Google Coral is implemented, untested: [BACKENDS.md](BACKENDS.md#google-coral-edge-tpu)):
   - Run a model through `edgetpu_compiler` and see which operations it leaves on the CPU. It does not need the chip.
   - Pass to Coral ONNX models already quantized with their own scales: today forja-rs runs them, but for TensorFlow Lite it quantizes from the `f32` model.
   - Calibrate discarding outliers: it now uses the minimum and maximum seen.
   - Hailo: it is only detected. Its compiler is closed-source and requires registration.
10. **Browser, what is missing:**
   - **Firefox with WebGPU** fails intermittently in `scripts/web.py` ("GPU readback failed"), in a different test each time, also with earlier versions. Cause unknown (`t_4dcf42fd`).
   - WebGL 2 has only been tested on Linux: Android, Safari and Windows are missing, and Firefox with a real GPU.
   - Division on WebGL 2 does not round like the CPU's (`tests/behavior.rs` fails on the Radeon): it moves ties when quantizing (card t_fe4b76a9).
   - Division on Vulkan gives 0 with divisors greater than 8.5e37, because the hardware computes `1 / y` and that reciprocal is subnormal. It does not preserve subnormals either.
   - `optim::Lbfgs`, `optim::LossScaler` and `Tensor::categorical` read values and have no `_async` version: on WebGPU they `panic!`. The first two decide the next step with what they read.
   - Sorting `F64`, `I64` and `U64` on the GPU: today they go through the CPU, and on WebGPU they `panic!`. It would take two `argsort` passes, one per word.
   - WebGL still sorts and groups on the CPU. Merge sort only reads, so it would fit in a fragment shader; writing to arbitrary positions would not.
   - Threads on the CPU: they need `SharedArrayBuffer`, the COOP and COEP headers and compiling the standard library with atomics. The wgpu option we use does not work with atomics.
   - Test Safari, Windows, macOS and Android.
11. **Language models, what is missing in speed (phase 3b done).** With Qwen3-0.6B `Q8_0` inferllm-rs generates at about 0.8-0.9 times the speed of llama.cpp on CPU and at 1.08 on CUDA ([results](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#velocidad-y-memoria)). The cache is written in place, and attention, RMSNorm, SwiGLU and RoPE run in one pass ([list of fused kernels](BACKENDS.md#one-pass-operations)). What is left:
   - **Reading the prompt on CUDA:** with 512 tokens, at 0.95 of llama.cpp on the 0.6B model, 0.66 on the 4B and 0.65 on the 8B. With the rest of the prompt as it is, the ceiling while staying exact is 1.13, 0.79 and 0.76.
     - **Ceiling with three bytes per activation:** a minimal test (three products, sums and conversion, reading from workgroup memory) gives 14.5 cycles per 16x8x32 tile. In large products, `Q8_0` runs at 18-18.5. `Q4_K` runs at 19.5 with a ceiling of 15-16, and `Q6_K` at 31-33 with a ceiling of 27: it has two scales per 32 weights and needs twice as many products. **`Q8_0` is still 25% off its ceiling, with no proof that it cannot be lowered.**
     - **Limit with exact precision** ([TECHO-PROMPTS-CUDA.md](../TECHO-PROMPTS-CUDA.md), `scripts/mma_s8_ceiling.py`): three bytes need 3 mma per tile, 12 cycles at the very least. That is why 1.0 is not reached on 4B or 8B: the realistic ceiling is 0.75-0.87, and 0.97-1.01 only if the conversion were free. On 0.6B the ceiling is 1.14. Two bytes give a ceiling of 1.02-1.24 and one, 1.4-2.0.
     - **The clock:** with these products the RTX 5060 Ti runs at about 2.6 GHz and not 2.73, so in TMAC/s the ceiling is lower than the 26.8 computed before.
     - **Where the time goes:** distributing the data within the workgroup costs 3 to 4 cycles per tile. Removing the waits between warps saves nothing, and reading from L1 instead of L2, less than one.
     - **What slows the products down:** without reading the data from GPU memory, `Q8_0` drops 1.8 cycles and `Q4_K` 3.3 (indicative measurement, a cut-down kernel with false results). The kernel already uses the 128 registers per thread there are: keeping the header of a block to read less made it 3 to 7% slower.
     - **Outside the products little is left:** the GPU is idle 0.2-0.3 ms per prompt on the 0.6B and the 4B. On the 8B it is 1 ms of 191: 0.8 are uploading the embeddings, whose table is in RAM.
     - **What was tried without gaining anything:** other tiles (those with fewer registers take 23 to 65% longer), other moments to read and store, another order of the loads, a kernel without the distribution of the leftover tiles, and reading the activations from the L1 cache without going through workgroup memory (40-55% slower).
     - **With two bytes, on request:** `Device::set_tf32` (`--dtype tf32`). With Dory 2.0 4B on an RTX 5070 Laptop, from 0.93 to 1.17 of llama.cpp. The three models above have not been measured again.
     - **With fewer bytes, in a prototype:** 0.98, 0.70 and 0.70 with two, and 1.04, 0.81 and 0.74 with one ([measurements and loss](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#menos-bits-por-activación)).
   - **Generation on CUDA:** it runs between 1.00 and 1.34 times the speed of llama.cpp, from 0.5B to 8B and with 1, 4 or 16 texts at once ([table](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#sin-servidor)). Measuring whole models in formats other than `Q8_0` and `Q4_K_M` is still to be done.
   - **From how many rows the weights are unpacked:** a single limit per API for all formats and sizes. NVIDIA cards with tensor cores no longer unpack them on large matrices. On OpenCL it has only been measured on the RTX.
   - **Several sequences at once (`nn::KvPool`, done):** the score cap (Gemma 2) is composed sequence by sequence. The cache stretches do not shrink until it is emptied entirely or room is needed.
   - **Cache in `Q8_0`:** it has to be tested and measured on a real GPU. It lacks the kernels that join a whole step in one launch (`attend_step`) and those of prompts with tensor cores: with it, each layer takes more launches.
   - **WebGL:** it has none of the new kernels, and the whole cache is copied on every token.
   - **Sliding window and score cap (Gemma 2 and 3):** `KvCache::attention_with` uses the composition of operations, not the one-pass attention, when the window trims or there is a cap. The cache keeps all positions, including those the window no longer reaches.
   - **Attention sinks (gpt-oss):** `nn::attention_with_sinks`, also in `KvCache` and `KvPool`, is always the composition of operations and copies the cache in each step. There is no kernel with them.
12. **Parity with Burn.** [PARIDAD-BURN.md](PARIDAD-BURN.md) lists each Burn function and its state in forja-rs. What is missing, by groups, is in [PARIDAD-PENDIENTE.md](../PARIDAD-PENDIENTE.md). The gaps of a card: `python scripts/burn_parity.py --card ID`. These came out of the inventory and were not written down:
   - **`burn-forja`, the backend for Burn programs** ([guide](MIGRAR-DE-BURN.md)):
     - Move to stable Burn 0.23 when it comes out. Today it requires exactly 0.23.0-pre.4: 0.22.1 does not allow outside backends.
     - Batch normalization in training: Burn composes it itself (`batch_norm_train`) without asking the backend. On CUDA, its `mnist` example runs up to 1.8 times slower than with Burn's backend.
     - Vulkan: `mnist` runs 2 to 3 times slower than with Burn's Vulkan backend. The buffer pool, which is emptied entirely on going over the cap, may play a part: unconfirmed (card `t_fff5980f`).
     - Quantized tensors live on the CPU in Burn's formats and are unpacked to `f32` on the device.
     - The Burn tests have not been run on the NPUs, only the training of a small network on this machine's.
13. **Measuring and controlling the device** ([how to use it](BACKENDS.md#measuring-errors-and-memory)). What is missing:
   - **Work on the CPU on behalf of a GPU** (SVD, CTC, index reads): it shows up as time without kernels, without saying which layer it belongs to.
   - **Multiple GPUs:** `Profile` looks at one device and one thread; `DataParallel` has to be profiled replica by replica, and for a `Device::sharded` only how much it exchanges is known (`Device::exchanged`), not how long it takes ([detail](../PARIDAD-PENDIENTE.md)).
   - **Vulkan becomes up to 3 times slower** while being profiled, because each kernel goes in its own pass.
   - **Telemetry** for Intel, and for AMD on Windows.
   - **Not run:** `apple-amx`, and the memory errors on Metal, DX12 and browsers.
14. **Where another library is faster** ([table](OPERACIONES-LIBRERIAS.md), 25-12-2026; the goal is counted against PyTorch):
   - **Products with stored weights against ggml (3a0c1aa, 26-12):** behind in almost all on the GPUs: 1.77 times on average on CUDA, 1.72 on Vulkan on the RTX and 1.88 on the Radeon 880M; on the CPU, ahead (0.64). On 25-12 CUDA was at 2.70. With 256 rows on CUDA, `Q8_0` takes 1.7 times longer, and `f16` and `Q2K` 4.9 (`t_3f53b140`); on Vulkan on the RTX, `f16` 10.6 and `bf16` 7.1.
   - **JAX on CUDA:** gradients that XLA merges into one pass (`layer_norm`, `softmax`), 1024 GRU and `svd` of 2048 and 4096.
   - **JAX on the CPU:** Adan and Lion (4.6 to 7 times), `svd` of many small matrices (about 3) and transposing `f16` and `bf16` (2.5).
   - **CuPy:** sorting 4 million (2.5 times) and `solve`, `det` and `inverse` from 512 to 4096 (1.2 to 1.7).
   - **Vulkan on the Radeon 880M (26-12):** behind ggml in 67 of 75 products, before the kernels of 29-12 (`t_c07b2c16`). With 256 rows, `Q3K` takes 8.02 ms against 1.772 and `MXFP4` 6.765 against 1.509.
   - **Burn on Vulkan on the Radeon 880M (26-12):** faster than forja at transposing and concatenating `f16` and `bf16` (4.6 to 9.5 times), transposing `f32` (3.7), 7x7 depthwise convolution in `f16` (4.5), 4x4 transposed convolution (4.3), attention (1.8 to 2.7) and `make zeros` and `full` (2.9). The forja timings are from 25-12 (6530ca4).

## Second derivatives: what is missing

- **CTC and RNN-T** give an error. PyTorch does not differentiate its CTC twice either.
- **`det` of a singular matrix** of more than 64 rows gives an error.
- **Order 3:** checked on the CPU against differences, for the operations of `tests/second.rs`. The GPUs are missing, and no higher order has been tried.
- **Memory and time of `backward_graph`:** measured on the CPU only (2026-12-30, 4 threads, 4 layers of 1024 with batches of 512): 1.2 times the time of `backward` and 1.4 times the peak memory of the process; deriving again takes it to 2.8 and 1.9.

## Linear algebra, signal and vision: what is missing

Timings in [COMPARATIVA.md](COMPARATIVA.md#fourier-transforms).

- **One large matrix on the RTX through Vulkan or OpenCL:** `qr` of 4096 is 1.4 times behind PyTorch with CUDA on Vulkan, and `solve` and `det` of 4096 between 1.2 and 1.5 on both (with the machine loaded). `svd` and `qr` of rectangular matrices are computed on the CPU.
- **Factorizing on the GPU** (`src/backend/factor.rs`): only tested on an NVIDIA, and only used there. Other dedicated GPUs are missing, as is silently choosing the minimum order (`LEAST` in `src/tensor/blocked.rs`).
- **Batches of 32x32 on Vulkan on the RTX:** `cholesky`, `solve` and `det` are between 1.4 and 1.9 times behind PyTorch with CUDA. The kernels take 20 to 40 µs; the rest is waiting for the GPU, about 45 µs per read, and two are needed.
- **Eigenvalues of non-symmetric matrices** (`eig`): not there; they need complex numbers.
- **`eigh`, `solve_triangular`, `slogdet` and, in `F64`, the special functions** are computed on the CPU. Against PyTorch 2.14 with 4 threads (2026-12-30): `eigh` of 512, 46 ms and 9.5; `slogdet` of 512, 2.5 and 0.7; `solve_triangular` of 512, 0.9 and 0.5; `erfinv` of a million in `F64`, 35 and 0.9; `lgamma` and `digamma`, between 1.5 and 2.3 times behind.
- **`zeta`** has no gradient for its first argument, and asking for it is an error. It gives NaN from -16 downward.
- **The gradient of the first argument of `igamma`**, and with it that of the samples of `Gamma`, `Beta` and `Dirichlet`, is computed on the CPU and cannot be derived again.
- **FFT on WebGL:** it has no kernels; it is a product with matrices up to 1024 and is done on the CPU from there on.
- **`grid_sample`**, and with it `Affine::warp`: on CPU it is 5 times behind OpenCV with 1 and with 4 threads, and 3.5 behind PyTorch with one (2026-12-30, 3x720x1280; before it had a kernel of its own it was 16).
- **`median_blur` on GPU:** it keeps `size²` copies of the image.

## Adapters, multimodal and MoE: what is missing for `inferllm-rs`

LoRA adapters (`io::Adapter`, `Weights::lora` and `Weights::lora_apart`) and `forja_vision::resize_bytes` are done, tried only on the CPU. On a small Qwen2, the logits with the adapter, merged or apart, are less than 3e-5 away from those of PEFT and of llama.cpp (with its cache in `f32`), with a maximum of 9.9. `inferllm-rs` opens them with `--lora`. What is missing, in order:

- **LoRA on the GPUs:** `tests/lora_files.rs` on CUDA, HIP, OpenCL and `gpu:0`.
- **`forja-audio` on the GPUs**, and using it in transcribe-rs instead of its `fbank.rs`. Its Kaldi fbank makes the triangles straight in Hz, and Kaldi makes them straight in mels: with white noise, the features differ by up to 0.013.
- **Sending tokens to experts without reading the indices, on GPU:** whether a kernel pays has still to be measured, with `cargo run --release --example moe_dispatch -- cuda:0`: it is the difference between the columns `moe` and `known`. On the CPU it does not pay. What was expensive there was adding the output of each expert on its own, and now all of them are put back at once: with 128 experts in `Q8_0` of the size of those of Qwen3-30B-A3B and 512 tokens, a layer goes from 245 to 149 ms (4 threads of a Xeon at 2.1 GHz; the products alone are 124). `inferllm-rs` has a loop of its own, with the sum as before.
- **What `io::Adapter` rejects with an error:** DoRA, aLoRA, LoRA with bias, trained tokens, repeated layers, the initializations that change the base model (PiSSA, OLoRA, CorDA, LoftQ...) and, in GGUF, trained normalizations, which llama.cpp ignores.

## Data: what is missing in `forja-data`

Detail in its [README](../../crates/forja-data/README.md#limits).

- Parquet with `zstd`: its crate compiles C.
- The Hub's listing in pages has been tested with simulated responses, not with a real dataset of more than 1000 files.
- `SqliteDataset` and the downloads have only been run on Linux.
- The browser has neither threads nor `curl`.

## Training loop: what is missing in `forja-train`

Detail in its [README](../../crates/forja-train/README.md#limits).

- **Metrics in the browser:** those of `forja-metrics` read tensors while accumulating and have no
  `_async` version, so they do not work on WebGPU. BLEU and ROUGE do not tokenize: they split on spaces.
- **A-FINE weights:** they are CC BY-NC-SA 4.0; there are no others for commercial use.
- Test it on macOS. On Windows its tests pass on CPU; the signals and the dashboard have only been used on Linux.

## Reinforcement learning: what is missing in `forja-rl`

Detail in its [README](../../crates/forja-rl/README.md#limits).

- Testing PPO, A2C and SAC on GPUs: they have only been run on the CPU.
- Checkpoints do not save the state of the environments: resuming does not repeat bit for bit, even if they have the memory (`save_memory`).
- **Simple operations of medium size on CPU** (this belongs to the core): `a * b + a` with 100 000 values takes 0.030 ms on Rayon's threads and 0.010 on our own group of threads (`threads::run`), which does not sleep between one loop and the next; with expensive functions (`tanh` of a million values) that group loses, because it uses one thread per core and not two.

## Remote devices: what is missing in `forja-remote`

Detail in its [README](../../crates/forja-remote/README.md#what-is-missing).

- **Direct copy between servers** (`Server::peer`): done and tested on the CPU, between processes on one machine. Missing on GPU and with a network.
- **Untested:** two machines with a real network, a server on Windows or macOS, and the NPUs.
- **Encryption:** there is none; an SSH tunnel, a VPN or a proxy with TLS is needed.
- **Measure when idle**, and against `burn-remote`.
- **`Cluster`, `discover` and `group`:** tested on one machine. Missing: a real network. `Flow::measure` does not see a transposition that the CPU of another machine leaves for later. A split among the processes of a `Group` does not come from `Flow::best`, which shares out among devices of one program.

## Weight loading: what is not read

- Memory mapping: `Bool` tensors, those not aligned to 4 bytes or whose length in bytes is not a multiple of 4, non-contiguous `.pt` ones and 32-bit systems are copied into private memory.
- `.pt`: big-endian files, loose pickles without tensors, sparse, quantized or complex tensors, whole modules (`torch.save(model)`) and TorchScript. They are rejected with an error.
- `.pt`: a global that is not for tensors, except `argparse.Namespace`, which is read as a dictionary, makes the whole file fail, as with `weights_only=True`.
- `.bpk`: Burn's quantized types. On writing, the types Burn does not have (8-bit floating point, 4 and 2 bits, GGUF) are an error.
- `.pt`: forja-rs does not write the PyTorch format.

## Unexplained

- **XDNA:** what dirties the first cache line of the results. The failure is fixed, the cause is not known.
- **XDNA on resume:** isolating when the firmware rejects the context mapping (`0x106`, state `0x4000003`; [diagnosis](BACKENDS.md#amd-xdna-2)) is still to be done.
