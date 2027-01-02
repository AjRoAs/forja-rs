# Backends

[Español](../BACKENDS.md)

Three levels of verification:

- **Tested:** passes all the tests on real hardware of that type. In the browser, the checks of `examples/web`, which are different ones: all of them pass, also on WebGPU.
- **Partial:** the code has run, but not on the hardware it is meant for.
- **Never run:** it only compiles.

| Backend | Level | Where it has run | File |
|---|---|---|---|
| CPU | Tested | Ryzen Zen 5, x86-64 | `src/backend/cpu.rs` |
| Vulkan | Tested | RTX 5060 Ti, Radeon 880M, llvmpipe | `src/backend/gpu.rs` |
| WebGPU (browser) | Tested | RTX 5060 Ti with Chrome 159 and Firefox 162, on Linux; on the Radeon 880M, only a version from 23-12-2026 | `src/backend/gpu.rs` |
| CPU on WebAssembly | Tested | Chrome 159 and Firefox 162, one thread | `src/backend/cpu.rs` |
| WebGL 2 (browser) | Tested, for inference | Radeon 880M with Chrome 159; llvmpipe with Firefox 162, on Linux | `src/backend/webgl.rs` |
| DX12 | Tested | [Radeon 860M and RTX 5070 Laptop, on Windows](#windows) | `src/backend/gpu.rs` |
| Metal | Never run | | `src/backend/gpu.rs` |
| CUDA | Tested | RTX 5060 Ti | `src/backend/native/` |
| HIP | Tested | Radeon 880M (gfx1150), ROCm 7.2.4 | `src/backend/native/` |
| OpenCL | Tested | RTX 5060 Ti | `src/backend/native/` |
| AMD XDNA 2 | Tested | Ryzen AI (Strix), Linux 7.0 | `src/backend/xdna.rs` |
| OpenVINO | Partial | CPU plugin on a Ryzen and GPU plugin on the RTX 5060 Ti | `src/backend/openvino.rs` |
| Qualcomm QNN | Partial | HTP emulator for x86 (`onnxruntime-qnn` 2.9.0) | `src/backend/qnn.rs` |
| Google Coral (Edge TPU) | Never run | The same models in 8 bits, on the CPU with TensorFlow Lite 2.19.1 (device `tflite`) | `src/backend/coral.rs` |
| Core ML | Never run | coremltools accepts the generated model | `src/backend/coreml.rs` |

`cargo check` passes for Linux ARM64 and RISC-V, Windows x64 and ARM64, macOS, iOS and Android. Of all that, outside Linux x86-64, only Windows x64 has been run.

### Windows

Measured on 28 and 29-12-2026 on Windows 11, with an RTX 5070 Laptop (driver 617.42) and an integrated Radeon 860M (gfx1152, driver 26.12.1). The tests in `tests/` and those of the library, device by device:

| Device | Pass | Fail | What fails |
|---|---|---|---|
| `cpu` | 763 | 0 | |
| `gpu:1`, Radeon through Vulkan | 763 | 0 | |
| `gpu:0`, RTX through Vulkan | 763 | 0 | |
| `opencl:0`, RTX | 763 | 0 | |
| `opencl:1`, Radeon | 763 | 0 | |
| `cuda:0` | 751 | 12 | `fusion` without NVRTC; with it, it passes entirely |

`burn-forja` passes on the RTX (CUDA, OpenCL and Vulkan) and on the Radeon through Vulkan, but it was run before the latest fixes. Two tests fail intermittently:

- **`only_device_failures_become_errors`** (3 of 21 runs with `opencl:1`): NVIDIA's OpenCL answers `error -4`, out of memory, with the card empty. The error comes from another test that uses all the cards at once. The cause is unknown.
- **`a_short_kernel_takes_some_time`** on CUDA: it compares times of about 6 µs, and it failed with other programs on the card.

- **OpenCL numbers:** forja-rs sorts the cards by their PCI address. Windows gives the drivers in a different order if the program has opened Vulkan before, and until 29-12-2026 `opencl:0` could be one card in `Device::list` and another in `Device::open`. Two more devices appear at the end, the same cards through Direct3D 12: do not use them, operations fail there.
- **`gpu:N` numbers:** the cards through Vulkan come first and then those through DX12, also by PCI address, and last those that do not tell it, like the Radeon through Vulkan. Until 1-1-2027 they followed the order of Windows, which changes if the program has opened CUDA or OpenCL before: `gpu:0` was the Radeon in one process and the RTX in another, and training gave other weights. On this machine the numbers have swapped, and the tables already have the new ones.
- **OpenCL on the Radeon:** the driver compiles kernels that ask for more than its 32 KiB per group and fails when launching them (`error -5`). A new kernel must look at `Backend::group_memory`.
- **CUDA without NVRTC:** the driver does not include it. Everything works, but operations are not fused and TF32 in 3x3 convolutions uses the `f32` kernels. To have it, the folder with `nvrtc64_*.dll` and `nvrtc-builtins64_*.dll` must be in the `PATH`; `FORJA_NVRTC_LIB` alone is not enough, because the first one looks for the second.
- **HIP:** AMD's driver includes `amdhip64_7.dll`, but not HIPRTC, which compiles the kernels and comes in the HIP SDK. Without it, `hip:0` shows up as detected and is not chosen. With it, it has not been tested.
- **DX12:** passes on both cards, `gpu:3` (Radeon) and `gpu:2` (RTX): 795 tests on each, without `coral`, `webgl` or `xdna_bursts`. forja-rs [compiles its kernels without wgpu](#compiling-for-dx12-without-the-wgpu-compiler). Its speed has not been measured, and `burn-forja` has not been run ([what is left](PENDIENTE.md#testing-on-hardware-we-do-not-have)).

AMD's Vulkan compiler for Windows takes three liberties that Mesa does not take. forja-rs avoids them in `gpu/direct.rs`, only with that driver:

| What it does | What went wrong | How it is avoided |
|---|---|---|
| Assumes there are no NaNs | `select(y, 0.0, y < 0.0)` gave a number for a NaN | `SignedZeroInfNanPreserve` |
| Changes the order of additions | `(1.0 + x) - 1.0` gave `x` | `NoContraction` |
| Merges the reads of a loop that goes through a buffer backwards, with a start below 0 | It read 0: the inverse real FFT of 1372 and of 2000 points gave false results | The shader bounds each index, instead of the card |

In matrix products, convolutions, softmax, FFT and sorts, the cost of the three stays within the noise (2 rounds, `quick` profile, 29-12-2026). Shaders without index checks do not get the third one: if a new one reads backwards inside a loop, bound the index by hand, as `fft/wgsl.rs` does. With `FORJA_DIRECT=0` none of them is applied.

That driver gives 32 KiB of memory per group. The sort and cumulative sum shaders asked for 34, so they were not used; now they fit. On 1024 x 4096 on the Radeon, `cumsum` goes down from 22-26 ms to 0.6-0.8, and `cummax` from 30-44 to 1.0-1.3.

Kernels are searched by lines inside the files: `.gitattributes` forces them to be checked out with LF. With CRLF more than half of those tests failed on CUDA.

## How to test each one

On the machine with the hardware:

```sh
cargo run --example devices
FORJA_TEST_DEVICES=<id> cargo test
cargo run --release --example bench <id>
cargo run --release --example mnist <id> 1
```

| Id | What needs to be installed | Variable to point to the library |
|---|---|---|
| `gpu:N` | Vulkan, Metal or DX12 driver | |
| `cuda:N` | NVIDIA driver, without toolkit | `FORJA_CUDA_LIB` |
| `hip:N` | ROCm 6 or 7 in `/opt/rocm` or `ROCM_PATH`; on Windows, AMD's HIP SDK (untested) | `FORJA_HIP_LIB`, `FORJA_HIPRTC_LIB` |
| `opencl:N` | OpenCL 1.2 driver | `FORJA_OPENCL_LIB` |
| `xdna` | `amdxdna` driver and permission on `/dev/accel/accel0`; does not use XRT | |
| `openvino:NPU` | OpenVINO with its C API and the NPU driver | `FORJA_OPENVINO_LIB` |
| `coreml` | Nothing, it comes with macOS and iOS | |
| `qnn` | `libQnnHtp.so` or `QnnHtp.dll`, with its stub and skel libraries | `FORJA_QNN_LIB` |
| `coral:N` | See [Google Coral](#google-coral-edge-tpu) | `FORJA_EDGETPU_LIB`, `FORJA_TFLITE_LIB`, `FORJA_EDGETPU_COMPILER` |
| `tflite` | `libtensorflowlite_c` | `FORJA_TFLITE_LIB` |

`cargo test` without a filter opens all the devices at once. With little free video memory it fails with `out of memory`: test them one at a time.

If a GPU is missing on Vulkan, check whether `VK_ICD_FILENAMES` limits the drivers.

## Browser

forja-rs compiles to WebAssembly and uses WebGPU with the same WGSL kernels as Vulkan. Without WebGPU it uses [WebGL 2](#webgl-2-without-webgpu), and without either of the two, the CPU on WebAssembly. `Device::open_async("best")` chooses in that order.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <the one in Cargo.lock>
python scripts/web.py serve    # http://127.0.0.1:8000
python scripts/web.py test --chrome PATH --firefox PATH
python scripts/web.py test --chrome PATH --run ops@remote:cuda:0   # on a forja-remote server
```

The browser does not allow waiting for the GPU, so opening it and reading from it is asynchronous:

| Everywhere else | In the browser |
|---|---|
| `Device::open("gpu:0")`, `Device::list()` | `Device::open_async("gpu:0").await`, `Device::list_async().await` |
| `to_vec`, `to_vec_i32`, `item`, `argmax` | `to_vec_async`, `to_vec_i32_async`, `item_async`, `argmax_async` |
| `to_device` | `to_device_async` |
| `Tensor::read_all`, `argwhere`, `nonzero`, `mask_select`, `mask_scatter`, `unique`, `roi_align`, `quantize`, `loss::Ctc::forward`, `loss::Rnnt::forward` | The same ones, with `_async` |
| `optim::clip_grad_norm` | `optim::clip_grad_norm_async`: clips immediately and only waits to return the norm |
| `io::load`, `io::save`, `io::load_params` | `io::from_bytes`, `io::to_bytes`, `io::load_params_from_bytes` |

The `_async` versions also work outside the browser, but there they block. Operations, autograd and optimizers do not change.

- **Operations that read values:** indexing, ordering and sampling (`topk`, `sort`, `take_along_axis`, `scatter_reduce`, `grid_sample`, `deform_conv`, `max_unpool`...) are computed entirely on the GPU. The only ones that read are those that do not know how much they are going to compute, or return a number, without looking at the values: use their `_async` version (table above). Without it, on WebGPU they `panic!`.
- **Without an `_async` version:** `lu`, `cholesky`, `qr`, `svd`, `solve`, `det`, `Tensor::nms` and `forja_vision::connected_components`, which compute on the CPU; `optim::Lbfgs`, `optim::LossScaler` (`Grads::is_finite`), `Tensor::categorical`, `all_close`, displaying a tensor with `{}`, and sorting (`sort`, `topk`, `median`) `F64`, `I64` or `U64` tensors, which are sorted on the CPU so as not to lose digits. Move the values to the CPU first with `to_device_async`.
- **Out-of-range indices:** on the CPU they `panic!`. A GPU takes the nearest valid one, because checking it would force waiting for it.
- **Checkpoints:** `io::save_checkpoint` and `io::load_checkpoint` use files, which the browser does not have; save the weights with `io::to_bytes`.
- **`no_grad` and `.await`:** do not put an `.await` inside `no_grad`; compute inside and read outside.
- **GPU failures arrive late:** they surface at the next read, not at the operation that fails.
- **Train in a worker** (`examples/web/worker.js`). The CPU uses a single thread and would freeze the page.
- **Read something every few steps** when training: it is what keeps work from piling up without limit in the queue.
- **SIMD:** compile with `RUSTFLAGS="-C target-feature=+simd128"`, as `scripts/web.py` does.

On Linux, both browsers were tested by enabling WebGPU by hand: in Chrome 159 with `--enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan`, and in Firefox 162 with `dom.webgpu.enabled` and `gfx.webgpu.ignore-blocklist`. Safari, Windows, macOS and mobile are untested.

### WebGL 2, without WebGPU

`Device::open("webgl")`, with the `webgl` Cargo feature (on by default; outside the browser it does nothing). WebGL has no compute shaders: each operation draws a triangle over a texture, and a fragment shader computes four values per pixel.

- **It does not need the asynchronous API.** `to_vec`, `item` and the operations that read values midway work as outside the browser.
- **Meant for inference.** Gradients come out right, but only the forward passes are fast.
- **The first pass is slow:** it compiles the shaders. Do a warm-up one.
- **Weights take twice the space** if they are used in matrix products or convolutions: their reordered copy is also kept.
- **Quantized weights:** they are converted to `f32` on the CPU once, so they do not save video memory. The same with the less common types (`F64`, `I8`, `F8E4M3FN`...).
- **Custom kernels:** there is no form for GLSL; `Tensor::launch` returns `None` and the product composes the operation.
- **Software WebGL:** many browsers emulate it on the CPU, and it is slower than WebAssembly. `Device::best()` discards it if it recognizes the name (SwiftShader, llvmpipe, Basic Render).

The tests in `tests/` also run in a browser, with the `wasm-bindgen-test-runner` that `wasm-bindgen-cli` installs:

```sh
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner WASM_BINDGEN_USE_BROWSER=1
export CHROMEDRIVER=PATH    # or GECKODRIVER
FORJA_TEST_DEVICES=webgl cargo test --release --target wasm32-unknown-unknown \
    --no-default-features --features gpu,webgl --test torch_parity
```

`webdriver.json` turns off WebGPU. Always set `FORJA_TEST_DEVICES`: without it, a browser without WebGL passes the tests with the CPU only. On Linux, headless Firefox (`-headless`) did not open WebGL here; with Xvfb, it did.

`scripts/browser_classify.mjs` runs ResNet-18 and MobileNetV2 in a browser and compares with the native CPU. The timings are in the [comparison](COMPARATIVA.md#in-the-browser-without-webgpu).

## How the NPUs work

- With loose tensors they only accelerate **large matrix products**. The rest is computed on the CPU, so a small model gains nothing: `mnist` takes the same with `xdna` as with `cpu`. A whole ONNX model does go in one go to QNN and OpenVINO: see [Whole models](#whole-models-on-the-npu).
- **They lose precision.** AMD's rounds the inputs to bf16 (relative error of 2.3e-3). Qualcomm's computes in fp16; the emulator, in f32. On Intel's and Apple's it depends on their runtime.
- AMD's receives `bf16` weights without converting them. On the others, and with the other types, they are converted to `f32` first.
- `Device::best()` never chooses an NPU for that same reason.
- OpenVINO, Core ML and QNN compile one graph for each matrix shape: the first time is slow. The minimum size for using them is an estimate, not measured.
- Core ML decides on its own whether to use the Neural Engine or the CPU. Finding out requires Instruments, from Xcode.

### Whole models on the NPU

`forja::graph` reads an ONNX model, fixes the shape of the inputs, computes on the CPU everything that depends only on constants, simplifies the graph and runs it. On QNN and OpenVINO, which compile graphs, each stretch of nodes that the runtime accepts is compiled into **a single program**: intermediate values do not return to the CPU between operations. What it does not accept runs with forja-rs operations.

```rust
let g = Graph::load_onnx("model.onnx")?.specialize(&[&[1, 3, 224, 224]])?.optimized();
let s = Session::new(&g, &Device::open("qnn")?)?; // s.programs(), s.host_nodes()
let y = s.run(&[x])?;
```

| Model (ONNX model zoo) | Nodes (after optimizing) | QNN, HTP emulator | OpenVINO, CPU plugin | Maximum error against the reference |
|---|---|---|---|---|
| mnist-12 | 12 (8) | 1 program | 1 program | 2.7e-5 |
| squeezenet1.1-7 | 66 (65) | 1 program | 1 program | 2.1e-5 |
| resnet18-v1-7 | 69 (49) | 1 program | 1 program | 1.2e-5 |
| mobilenetv2-12 | 105 (100) | 1 program | 1 program | 1.3e-5 |

- **Operations that are compiled:** `Conv` (also grouped and depthwise), `Gemm`, `MatMul`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `ReduceMean`, `Relu`, `Clip`, `Sigmoid`, `Tanh`, `HardSwish`, `Gelu`, `Exp`, `Log`, `Sqrt`, `Abs`, `Neg`, the arithmetic ones with broadcasting, `Max`, `Min`, `Concat`, `Reshape` and relatives, `Transpose`, `Softmax` on the last axis and `LayerNormalization`. OpenVINO also `Erf` and 1D and 3D convolutions and pooling, untested.
- **On CPU and GPU** the graph goes node by node with forja-rs operations, except convolutional networks on CPU ([channel blocks](#convolutions-in-channel-blocks-on-cpu)). The 4 models match the reference (error ≤ 3e-5) on `cpu`, `gpu:0` (Vulkan), `cuda:0` and on the rest of the devices of `tests/graph.rs`.
- **QNN works in NHWC.** Each image is kept in the layout in which it is produced and is transposed only where a consumer needs the other one.
- **The QNN emulator** pads the borders of `MaxPool` with zeros: forja-rs adds the padding separately with the lowest `f32`. It also has no `Gelu` or `Erf` in floating point: forja-rs composes them (`erf` with polynomial 7.1.26 from Abramowitz and Stegun, error < 1.5e-7). And it rejects at finalization some graphs that it accepts in parts (a product of two activations that come out of `Exp` or `Sqrt`); then forja-rs splits the stretch into halves until they compile. `FORJA_GRAPH_LOG=1` shows the rejections.
- **OpenVINO on CPU** computes in `bf16` if the processor has it (Zen 5 does): error of 0.2 on resnet18. forja-rs asks it for `f32`. On NPU and GPU it uses its default precision.
- **Untested on hardware:** QNN only on the x86 emulator (it computes in `f32`; the chip, in `fp16`) and OpenVINO only with its CPU plugin. AMD's NPU still does only products: whole graphs need AI Engine programs for each operation.

### Convolutions in channel blocks, on CPU

`Session` computes the convolution stretches with the image in channel blocks, like onnxruntime (NCHWc): each pixel of a block is a register. The pass is in `src/graph/blocked.rs`, the kernels in `src/backend/cpu_blocked.rs` and `cpu_blocked/kernels.rs`, and each register type in `cpu_blocked/vectors.rs`.

| Instructions | Channels per block | Status |
|---|---|---|
| AVX-512 | 16 | tested and measured (Zen 5) |
| AVX2 and FMA | 8 | tested and measured on the same Zen 5, with AVX-512 hidden |
| NEON (64-bit ARM) | 8 | the tests pass on the QEMU emulator; **not tested on a chip or measured** |

`FORJA_BLOCKS` sets the maximum number of channels per block: `8` tests the AVX2 ones where there is AVX-512, and `0` turns them off.

- **What goes in:** consecutive nodes of `Conv` (normal, depthwise or grouped, with constant weights and two axes), `Relu`, `Clip`, `LeakyRelu`, `Add` and `Mul` of equal images, `MaxPool`, `AveragePool`, `GlobalAveragePool`, and what only selects channels: `Concat`, `Split` and the ShuffleNet shuffle (`Reshape`, `Transpose`, `Reshape`). resnet18, squeezenet, mobilenetv2 and shufflenet go in a single stretch, except the final layer. `Session::describe()` lists them.
- **What is gained:** the weights are reordered once, when the session is created. The image changes layout only on the way in and on the way out. The bias, the sum of a shortcut and the activation are done with the results still in registers. The intermediate memory belongs to the pass, is aligned to 64 bytes, and is kept from one run to the next: one for each thread that uses the session at once.
- **Selecting channels copies nothing:** the result of `Concat`, `Split` or a shuffle is a list of where each channel is. A stride 1 convolution that looks at all the channels reads them from there; with already packed weights, it costs from 1 to 4% more than if they were together. Only the other operations (a depthwise convolution, a pooling, an output) gather them first, with register permutations. onnxruntime, by contrast, leaves the blocks at each `Split` and each shuffle.
- **Groups of several channels:** if several fit in one block (of 2, 4, 8 or 16 output channels, and the inputs divide them), they go together in one register and each product permutes the input. If not, each group is a convolution with its own blocks. When those blocks would be less than half full (groups of 3, 5 or 6 channels with AVX-512), the convolution continues as before: there it makes no difference.
- **The borders go vertically:** the pixels whose window sticks out on one side lose the same part of the kernel as those in their column, and are computed several at a time going down. One at a time, the CPU waited for each addition. With 8 channels per block, 128 channels per pass instead of 16 and the borders done this way, a 512-channel 7x7 convolution is 39% faster.
- **When not:** if the stretch does fewer than 24 products for each value that goes in or out, counting whole blocks. There, changing the layout costs more than it saves: a lone 8-channel 1x1 convolution was 8 times slower.
- **Without AVX2 or NEON** (wasm, old x86), with `Session::node_by_node` and outside graphs, everything stays as before. `Tensor` does not know this layout.
- **Values:** the same to within 1e-6 of the largest on the models of [the comparison](COMPARATIVA.md#whole-onnx-models-against-onnxruntime). `tests/blocked.rs` compares it with the node-by-node path, with odd sizes, NaN and infinities, and repeats everything with blocks of 8 and without blocks.
- **When touching the kernels,** look at `objdump`: a loop with iterators instead of indices sent the registers to the stack and cost 9% on mobilenetv2 without anything failing.

### Models written in forja-rs, as a graph

`Graph::capture` records what a function computes and returns the same `Graph` that comes out of an ONNX, so a model written with forja-rs layers also goes whole to the NPU.

```rust
let d = Device::capture();              // computes on the CPU and records
let model = MyModel::new(&d);           // and its weights are loaded here
let g = Graph::capture(&[x], |x| vec![model.forward(&x[0])])?.optimized();
let s = Session::new(&g, &Device::open("qnn")?)?;
```

- **What becomes fixed:** the shapes of the inputs and everything that does not depend on them (weights, tables, masks), which becomes constant.
- **What gives an error**, instead of a graph that is not the model: reading values computed midway (`item`, deciding based on a result) and what does not exist in ONNX (`erfc`, `atan2`, bit shifts and most of the gradients).
- **Verified** (`tests/capture.rs`): a transformer and a convolutional network with `BatchNorm` come out as **a single program** on QNN (x86 emulator) and on OpenVINO (CPU plugin), and 34 individual operations give the same from the graph as directly on all devices. Untested on a real NPU through this path.
- **16-bit or quantized weights** enter the graph already converted to `f32`.
- **The inputs** can be of any type of 8 bits or more that exists in ONNX. Inside, computation is in `F32` and `I32`.

#### Saving them as ONNX

```rust
let g = Capture::new()
    .inputs(&["image"]).outputs(&["scores"])
    .weights(&model.params())           // the weights keep their names
    .any_batch()                        // the first axis accepts any size
    .run(&[x], |x| vec![model.forward(&x[0])])?;
g.save_onnx("model.onnx")?;
```

- **`any_batch`** records the model with three batch sizes. What grows with the batch is computed in the graph from the input. If something else changes (a mean over the batch, the number of operations), it gives an error instead of a false model. To run it in forja-rs you have to go through `specialize` first.
- **The rest of the sizes are fixed.** An LSTM is saved unrolled, for the length it was recorded with.
- **Separate weights:** if they do not fit in the file (ONNX ends at 2 GiB) they go to `model.onnx.data`. `save_onnx_with` chooses the limit. Tested with small limits, not with a model of more than 2 GiB.
- **An ONNX that was read can be saved again**, before `specialize`. What forja-rs does not read it does not save either: text, and sequences as input or output, give an error. `F64` weights lose the digits that do not fit in `f32`.
- **Verified** with onnx 1.24 and onnxruntime 1.32 on CPU (`examples/onnx_export` and `scripts/check_onnx_export.py`): a convolutional network, a transformer and a two-layer bidirectional LSTM pass `onnx.checker` and give the same with batches of 1, 3 and 4, with a maximum error of 4.5e-7. Of the 2228 operator tests, 2169 are saved: 1630 give the same bits as the original, 1 differs (`F64` weights) and 538 onnxruntime does not run even without going through forja-rs. Read again by forja-rs, none is lost.

#### Operators of the program

`Graph::set_operator("com.example.Swirl", |node, inputs| ...)` computes with custom code an operator that forja-rs does not have, or replaces one that it does have, also inside loops and branches. It is called before `specialize`. No optimization or NPU engine touches those nodes, and on saving they get their name back.

### ONNX models on CPU and GPU

The importer (`src/graph/onnx.rs`) reads all the operators that `burn-onnx` imports and a few more. Each operator is in `src/graph/ops/`, composed with forja-rs operations, and those that run subgraphs or sequences are in `src/graph/control.rs`.

- **Subgraphs:** `If`, `Loop`, `Scan` and `SequenceMap` read outside values as inputs of the node. An `If` with a constant condition is replaced by its branch. What depends on the data (the number of boxes of a detector) has no fixed shape and is resolved at run time.
- **Integers:** those known on the host are computed there, exact in 64 bits: shapes, indices and counters do not wait for the GPU. On the device they are `i32`.
- **Sequences and optionals** as input or output: `Session::run_items`.
- **Random operators:** same distribution as onnxruntime, not the same numbers. With `seed` they repeat.

| Model (model zoo) | Contains | Maximum error on CPU | Values up to |
|---|---|---|---|
| ssd_mobilenet_v1_12 | 2 `Loop`, with 3 `If` and 90 `NonMaxSuppression` inside | 3.4e-6 | 1 (75 in the classes, exact) |
| tiny-yolov3-11 | box suppression | 5.3e-4 | 903 |
| FasterRCNN-12 | 2426 nodes, `RoiAlign`, `NonMaxSuppression` | 1.2e-4 | 796 |
| MaskRCNN-12 | 3337 nodes | 1.2e-4 | 727 |
| bertsquad-12 | transformer | 1.3e-5 | 9 |
| gpt2-10 | transformer | 9.2e-5 | 238 |
| emotion-ferplus-8, shufflenet-v2-12, super-resolution-10 | convolutions | 1.1e-5 | 14 |
| mobilenetv2-12-qdq | 8 bits | 0 | 15 |

The reference is onnxruntime 1.32 without graph optimization, with a COCO photo (`scripts/onnx_zoo_tests.py`). On that photo tiny-yolov3 does not pass the threshold with any box, so there the suppression is tested empty. `mobilenetv2-12-int8` is not imported: it uses `com.microsoft.QLinearAdd`.

**Why code is not generated, as `burn-onnx` does.** A generated model can be read, edited and trained, and works without `std`. But one crate per model has to be compiled, and it would not be faster: the interpreter spends 0.43 µs per node, 0.3 ms of the 1200 or more of CPU that BERT costs. With the interpreter the model is chosen at run time, which is what the products need. What is lost is training the imported model, and for that it is enough for `Session` to accept gradients ([PENDIENTE.md](PENDIENTE.md)).

**Precision on Vulkan and OpenCL.** These models uncovered three shader bugs: `powf` gave NaN with negative bases (all of GPT-2 came out NaN), `log` lost digits near 1 and division did not round to nearest, which moved the ties when quantizing. OpenCL had the last one. The division correction in WGSL goes in an `fma`: written as `q + r / y`, Mesa rewrites it as `(x + r) / y` and it is lost. `tests/behavior.rs` checks them on all devices; on WebGL 2 division does not pass yet.

### Google Coral (Edge TPU)

**It has never run on a Coral, nor gone through Google's compiler.** It is implemented and verified as far as is possible without them.

It only does inference, in 8 bits and with whole models. A single operation with `coral:0` is computed on the CPU.

```rust
let mut g = Graph::load_onnx("model.onnx")?.specialize(&[&[1, 3, 224, 224]])?.optimized();
g.calibrate(&muestras)?;                             // some 100-200 real inputs
let s = Session::new(&g, &Device::open("coral:0")?)?; // or "tflite", without the chip
```

**How a model reaches the chip**

1. `Graph::calibrate` runs the model in `f32` with the samples and records the range of each value.
2. forja-rs writes the model in 8 bits as a TensorFlow Lite file (`src/graph/tflite.rs`, without dependencies).
3. `edgetpu_compiler` translates it. It is Google's, closed, and exists only for Linux x86-64.
4. TensorFlow Lite runs it, with `libedgetpu` to talk to the chip over USB or PCIe.

**What to install**

- **`libedgetpu`:** Google's repository is archived. The fork [feranick/libedgetpu](https://github.com/feranick/libedgetpu/releases) publishes packages for Linux, Windows and macOS.
- **`libtensorflowlite_c`:** Google does not publish it compiled. It has to be from **the same TensorFlow version** as `libedgetpu`: they share C++ structures. For 2.19.1:
  ```sh
  git clone --depth 1 --branch v2.19.1 https://github.com/tensorflow/tensorflow
  cmake -S tensorflow/tensorflow/lite/c -B build -DCMAKE_BUILD_TYPE=Release \
      -DTFLITE_C_BUILD_SHARED_LIBS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  cmake --build build -j
  ```
- **`edgetpu_compiler`:** the apt repository in the Coral documentation no longer responds (December 2026). The binary is still in [google-coral/edgetpu](https://github.com/google-coral/edgetpu/tree/master/compiler/x86_64).
- **USB permissions:** the udev rules of the `libedgetpu` package and your user in the `plugdev` group.

**Verifying it with a Coral**

```sh
cargo run --example devices                           # coral:0 must show up
FORJA_GRAPH_LOG=1 cargo run --release --example coral -- --mnist data/mnist
FORJA_TEST_DEVICES=coral:0 cargo test --test coral --test graph
```

The example compares the 8-bit model with the `f32` one on MNIST. With `tflite` it gives 98.93% accuracy against 98.91%, and the same digit on 99.98% of 10,000 images: the Coral should give almost the same. `FORJA_GRAPH_LOG=1` shows which operations the compiler has left on the CPU.

**On a Raspberry Pi**, where there is no compiler: `--example coral -- --export m.tflite`, compile `m.tflite` on a PC and run the result with `--compiled m_edgetpu.tflite`. In your code these are `Graph::to_tflite` and `coral::Model`, which also opens the already compiled models that Coral publishes. In those files the images are in NHWC.

**Verified without the chip**

| Model | Programs | Error in 8 bits with `tflite` | onnxruntime error in 8 bits |
|---|---|---|---|
| mnist-12 | 1 | 3.8% | (could not be quantized) |
| squeezenet1.1-7 | 1 | 4.3% | 4.2% |
| resnet18-v1-7 | 1 | 10.3% | 8.9% |
| mobilenetv2-12 | 1 | 7.4% | 7.4% |

It is the maximum error with respect to the `f32` reference, relative to its largest value, with a random input that is also the calibration one. onnxruntime, another quantizer with the same calibration, is wrong by almost the same: it is the error inherent to 8 bits. In `tests/coral.rs`, each operation on its own stays within 4 quantization steps or fewer.

**Keep in mind**

- **Calibrate with real and varied data.** What falls outside the seen range is clipped. With a single image, the MNIST model drops to 53%.
- **Operations:** `Conv` (normal and depthwise), `Gemm`, `MatMul` by a constant matrix, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `ReduceMean`, `Relu`, `Clip`, `Sigmoid`, `Tanh`, `HardSwish`, `Softmax`, `Add`, `Sub`, `Mul`, `Div` by a constant, `Max`, `Min`, `Concat`, `Reshape` and relatives, and `Transpose`. The rest (`Exp`, `LayerNormalization`, products of two activations, grouped convolution) go to the CPU in `f32`.
- **`Softmax` and `Sigmoid` have fixed steps of 1/256.** With many similar classes, keep the values from before the `Softmax`.
- **About 8 MB of internal memory.** What does not fit is read from the PC at each inference, and it is slower.
- **Batch of 1 and fixed shapes.**

**Why this way**

- **`libedgetpu` and not direct USB.** There are already drivers in pure Rust ([coral-usb](https://docs.rs/crate/coral-usb/latest), [cay](https://github.com/rayanht/cay)), but they are only for USB and say they are tested on hardware we do not have here. `libedgetpu` also covers PCIe and M.2. If removing Google's libraries became necessary, the change is limited to `coral::Model`.
- **Google's compiler and not our own.** [tinycoral](https://github.com/frederikrogalski/tinycoral) has deciphered the chip's instructions and generates products and convolutions; following that path is a separate project.

**Hailo and others:** forja-rs recognizes a Hailo on the PCIe bus and lists it, without being able to use it. Its runtime (HailoRT) is free software, with a C API, and would fit into `graph::Engine` just like the Coral. The problem is the compiler: closed, x86-64 only and requiring registration on their website, so it cannot be automated or tested here.

### AMD XDNA 2

- It works in blocks of 512x512. Against 10 Zen 5 cores it loses with one block, ties with two and wins from four: 1024x1024 in 1.9 ms, against 2.6 ms on the CPU.
- It coexists with other programs, but slows them down: with the NPU busy, an embeddings server went from 0.16 to 1.23 s per request.
- The number of contexts is limited. With many programs open, `CREATE_HWCTX` gives `Invalid argument`.
- **Resume failure on Linux 7.0:** if `journalctl -k` shows `aie2_hwctx_restart: Map host buf failed` and `Resume failed: -22`, the firmware refused to map the context memory again before configuring the compute. In [the driver protocol](https://github.com/torvalds/linux/blob/v7.0/drivers/accel/amdxdna/aie2_msg_priv.h), `0x106` is `MAP_HOST_BUFFER` and `0x4000003` is `INVALID_PARAM`. The message identifies neither the parameter nor the process responsible. After the failure, `xdna` may not open until a reboot.
- Flushing the cache before each command is mandatory. Without it, 16 values of the result come out wrong from time to time. We do not know what writes to that line; `tests/xdna_bursts.rs` watches for it.
- It does not work for XDNA 1 (Phoenix, Hawk Point).

## Custom kernels

A product adds its kernel without touching forja-rs: `forja::custom::Kernel` carries the same computation in whatever forms it has, and `Tensor::launch` uses the device's one or returns `None` so that the product composes the operation with those of forja-rs. `CustomOp` adds the gradient to it, `Tensor::custom` puts it in the graph and `custom::register` makes it available by name. The full example is in `examples/custom_kernel`.

| Form | Devices |
|---|---|
| Rust function | `cpu`, and the NPUs, which compute on the CPU everything that is not products |
| WGSL | `gpu:N` (Vulkan, Metal, DX12) |
| C with the macros of `kernels.c` | `hip:N` and `opencl:N`, compiled on use; `cuda:N` if it finds NVRTC (`FORJA_NVRTC_LIB`) |
| PTX | `cuda:N` |

The new operations of the `Backend` trait are variants of `Unary` (`Sin`, `Cos`, `Erf`, `Erfc`, `Floor`), `Binary` (`Max`, `Min`, `Pow`, `Keep`) and `Reduce` (`Min`, `Prod`). `fold` now receives windows of 1 to 3 axes with dilation (`Fold`), and `custom` is optional. The other optional methods are in the following table: without them it is composed. Everything else from phase 2 (convolutions of any rank, pooling, normalizations, interpolation, indexing, recurrent layers, FFT) is composed with that.

## Measuring, errors and memory

**Where the time goes.** `profile::Profile` breaks it down by layer and by kernel, with their gradients. `examples/profile` does it with the MNIST CNN and with a transformer.

```rust
let profile = Profile::new(&device).model(&model);
let (loss, report) = profile.run(|| step(&model))?;   // once, with marks
println!("{report}");
let report = profile.measure(|| step(&model))?;       // also: without marks, and device limits
report.save("antes.json")?;                           // and then report.compare(&Report::load(..)?)
```

| Device | Where the times come from |
|---|---|
| `cuda:N` | Events around each kernel. Launches are held back in groups of 64 so that they run back to back: otherwise, the time the GPU waits for the program would count as computation |
| `hip:N` | The GPU clock, which a minimal kernel records before and after each one. They are also held back in groups of 64 |
| `opencl:N` | The events of a second queue, which only exists while profiling |
| `gpu:N` | Vulkan timestamps, with one pass per kernel |
| `cpu` and the NPUs | The program clock, at each backend operation |

- **Why HIP does not use its events:** `hipEventElapsedTime` gives a different answer each time it is asked about the same two events, sometimes negative and sometimes several milliseconds (`scripts/hip_event_clock.c` shows it without forja-rs). Layers came out at 0.000 ms.
- **Other threads can use the GPU while profiling.** Nothing is held back while any of them waits for the GPU. All new backend code that may wait (copy, allocate, free, load a kernel, call a library) starts with `let _free = self.unheld();`: without it, the two threads block forever. A kernel of theirs that falls between the marks of one in the profile does count in the latter's time. What the marks themselves cost (2.7 µs on an RTX 5060 Ti) is measured at the start and subtracted; with other threads or programs on the GPU it comes out somewhat lower, and the kernels up to about 2 µs longer.
- **The sum adds up:** the kernels sum to `busy`, and with `idle` (no kernels) they give `wall`.
- **Precision on CUDA:** against `nsys`, in the same run of a transformer (15,000 kernels), the sum comes out 3% short. With other programs using the GPU it came out 14% and 25% long: to measure seriously, the GPU alone. On the other devices it has not been compared with another tool. On 25 December 2026, with the machine heavily loaded, 5 rounds gave from 8% to 24% too much.
- **Kernels under about 5 µs on CUDA:** the time of each one can deviate by about 1 µs, because the marks add 2.6 µs and are subtracted. The error does not grow with the kernel: with two other threads using the GPU, the minimum of a 64x64 product (1.2 µs) came out between 0.2 and 2.2 times the one measured alone, and that of 256x256 (7 µs), between 1.02 and 1.16. A time of 0 means "less than what can be measured" (RTX 5060 Ti, 1000 samples of each).
- **With marks the program runs slower**, especially on Vulkan. The good total time is `clean`.

**Errors.** An operation that the GPU cannot do ends in `panic!`. Inside `forja::attempt` it returns `Error::OutOfMemory` or `Error::Device`, and the tensors and the device can still be used. Before giving up, forja-rs releases the buffers it was keeping and tries again. Shape errors are still `panic!`.

```rust
let y = loop {
    match attempt(|| model.forward(&batch(size))) {
        Err(Error::OutOfMemory(_)) if size > 1 => size /= 2,
        other => break other?,
    }
};
```

**Memory.** `Device::memory_usage` gives the used, the cached and the peak. `Device::limit_memory` sets a cap and `Device::release_memory` returns the unused memory to the system. On OpenCL, forja-rs also counts against the card's total.

**OpenCL out of memory.** NVIDIA's driver does not give memory to a buffer when creating it, but when sending the first kernel that uses it. If it does not fit, it discards that kernel and those that went in the same submission (in one trace, 43 kernels from six threads), but `clEnqueueNDRangeKernel` had already returned 0 and the next read may return 0 with false values: only the events tell.

- **Fix:** forja-rs writes one word to each new buffer, through a separate queue (`OpenCl::commit`). It costs about 5 µs, and only when the pool has none to reuse. If there is no room, whoever asks for it fails, with `Error::OutOfMemory`. The same error comes from a kernel that does not fit, which the driver presents as nonexistent (-46) or as a failed compilation without a message.
- **What it does not cover:** if the driver discards a submission for another reason, forja-rs does not see it. Asking for one event per kernel would tell, but launching costs twice as much (from 1.9 to 3.7 µs). With the card full no other discard appeared.
- **The other APIs do not have the gap:** CUDA, HIP and Vulkan give the memory when allocating it. Tested with the card full (RTX on CUDA and Vulkan, Radeon 880M on HIP): only errors.

**Hardware.** `Device::physical` groups the APIs of the same card (`gpu:0` and `cuda:0`) and `Device::telemetry` gives usage, temperature and watts: NVIDIA with NVML; AMD and the CPU, on Linux. `cargo run --example devices` shows it all.

### HIP: a single ROCm

There can be two versions installed at once: on this machine, 7.2.4 in `/opt/rocm/lib`, without rocBLAS, and 7.14 in `/opt/rocm/core/lib`, with rocBLAS and MIOpen. **They cannot be mixed:** the kernels that rocBLAS 7.14 ships do not launch with HIP 7.2, and the process ends with SIGSEGV (seen with a matrix by vector product in `f16`).

- **All the libraries come from the same directory:** HIP, hipRTC, rocBLAS, MIOpen and RCCL. It is chosen between `lib` and `core/lib` of `ROCM_PATH` (or `/opt/rocm`), and the one with rocBLAS goes first. `FORJA_HIP_LIB` sets the HIP file, and with it the directory of the others.
- **`LD_LIBRARY_PATH`** can lead HIP to a compiler of another version, and then the first copy to the card fails ("write returned error 1"). That is why `libhsa-runtime64` and `libamd_comgr` from the chosen directory are loaded first.
- **7.14 against 7.2,** in 444 rows of `examples/ops` on the Radeon 880M: mean 0.99 (one round). The rows that came out worse and were repeated in 6 alternated rounds ended up between 0.92 and 1.05.
- **Own logarithm** (`native/hip_log.c`): the last bit of ROCm 7.14's `logf` depends on what is around it, and an operation gave different bits alone than fused.

### HIP: open it before creating threads

**Open `hip:N`, or call `Device::list`, before launching other threads.** Otherwise, the program can end with SIGSEGV in code that has no error at all. It is rare: with `tests/tensor_ops`, 8 at a time, 2 of 800 runs one day and 0 of 1500 another.

- **Cause:** a ROCm bug (seen in 7.2.4 and in its `develop` branch of 24 December 2026). The first call to `hipInit` frees the same page twice: `release_mmio`, in `libhsakmt/src/fmm.c`, calls `munmap` and then `hsakmt_fmm_release`, which repeats the `munmap`. If between the two another thread receives that address, it loses the page.
- **Verifying it without forja-rs:** `scripts/hip_init_race.c`. 6 of 500 runs crashed with `hipInit` at the same time as other threads, 0 of 500 without calling it and 0 of 500 calling it beforehand. Repeat it when updating ROCm.
- **forja-rs does not fix it:** it happens inside the runtime, and in its sources there is no environment variable that removes it. The only option left would be to change in memory the function table of AMD's library, and that was ruled out. It is reported in [ROCR-Runtime #360](https://github.com/ROCm/ROCR-Runtime/issues/360).
- **When the program ends** the runtime repeats the double `munmap`. None has been seen crashing there.

### HIP: environment variables at startup

**Fixed in forja-rs, nothing needs to be done.** The first call to HIP could end the program with SIGSEGV in `getenv`, in any other thread. It was seen twice in the suite, in different tests.

- **Cause:** `librocprofiler-register` adds four `GLOG_*` variables with `setenv`. With each new name, glibc may move the list of variables and free the previous one, which another thread may be reading. It happens in ROCm 7.2.4 and 7.14. AMD removed it later ([PR 11620](https://github.com/ROCm/rocm-systems/pull/11620)).
- **AMD's OpenCL, the same:** it enters through `hsa_init` and calls the same four `setenv` (`rocm-opencl` 7.2.4 on the Radeon 880M: 41 of 50 openings crashed before the fix and 0 of 50 after).
- **Fix** (`native/variables.rs`): before calling ROCm, forja-rs publishes a copy of the list with those four variables and does not free the previous one. ROCm finds them set and changes nothing. It also works if the threads belong to the program or to another library.
- **Verifying it without forja-rs:** `scripts/hip_env_race.c`. With other threads in `getenv`, 97 of 100 runs crashed on 7.2.4 and 98 of 100 on 7.14; with the variables already set, 0 of 100 on both. Since glibc 2.41 `setenv` no longer frees the list.
- **The other APIs do not have it:** in the whole suite, CUDA, NVIDIA's OpenCL, Vulkan and XDNA do not change the environment.
- **What it does not cover:** a program that calls HIP on its own before forja-rs, and `ROCPROFILER_REGISTER_LOG_DIR` or `ROCPROFILER_REGISTER_vmodule`, which add other variables.

### HIP: RCCL is opened together with HIP

**Fixed in forja-rs, nothing to do.** Training with several processes on `hip:N` always crashed the program.

- **Cause:** if RCCL is loaded when HIP is already in use, forming a group ends in SIGSEGV inside `hipFuncGetAttributes`, instead of returning an error. Seen on ROCm 7.14 with the Radeon 880M. `scripts/rccl_late.c` shows it without forja-rs: 18 of 18 crashes when opening it late and 0 of 15 when opening it first.
- **Fix:** forja-rs opens it together with HIP, before using HIP. It costs 3 ms and 9 MB.
- **One card per process:** with two processes on the same one, RCCL waits forever. forja-rs compares the address of each card and, if one repeats, passes the data through program memory.
- **What it does not cover:** a program that uses HIP on its own before forja-rs.

### Vulkan: opening devices with the NVIDIA driver

Two bugs of driver 595.112.07, seen with `scripts/vulkan_open_race.c`, a C program without forja-rs or `wgpu` that submits no work (RTX 5060 Ti, with another program using 15 of 16 GB):

- **It hangs on unload.** If a program releases its last Vulkan instance while a thread is finishing, the two wait for each other forever: 6 of 7 runs with 4 threads, and 0 of 21 with one instance open the whole time. forja-rs keeps its own from the first time it looks for devices. A program that opens Vulkan on its own should do the same.
- **It sometimes loses the device on opening** (`VK_ERROR_DEVICE_LOST`, and `Xid 32` in the system log): 4 of 3780 openings, also with a single thread. forja-rs tries up to 3 times.

### Software Vulkan (llvmpipe)

It runs the threads of a group in blocks, one after another, so it exposes missing barriers that cards hide. That is how one showed up in the singular values of small matrices. It is worth running the suite on it:

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json FORJA_TEST_DEVICES=gpu:0 cargo test --profile quick
```

4 tests fail because of how it rounds (Mesa 25.2.8). The differences are in the last digits. The last two came from the path without the sort shaders, which since 29-12-2026 fit in its memory; it has yet to be repeated:

| Test | What it gives |
|---|---|
| `long_and_unlikely_alignments` | 1800.0001 instead of 1800 |
| `a_variance_that_is_nearly_right` | a gradient with an error of 9e-6: it depends on an exact `fma`, and llvmpipe rounds twice |
| `gradients_go_back_to_where_values_came_from` | cumulative sums that differ in the seventh digit |
| `running_extremes_match_a_loop` | the other zero when 0 and -0 compete |

### WebGPU in Firefox with an NVIDIA card

Firefox 162 on Linux stops opening devices after 25 in the same page: "Not enough memory left", 4 of 4 times, with a page without forja-rs that destroys each one. With the low-power card it opens 40 of 40. Measured with 0.7 GB free on the RTX. A page should open the device once and keep it. `scripts/web.py` warns when the error is of this type. All 343 tests pass in Firefox, in about 200 s.

### Compiled kernels on disk

HIP, OpenCL, Vulkan and DX12 compile at startup. forja-rs stores the result in `~/.cache/forja` and looks it up by source, options, card and driver version. `FORJA_CACHE_DIR` changes the location, `FORJA_CACHE=0` turns it off and `backend::cache::prune` deletes what nobody uses.

- **One file per compiled program.** On Vulkan, one per kernel (1.5 to 20 KB). Until December 25, 2026 Vulkan put them all together in one file of more than 100 MB and rewrote it with each new kernel: a single test wrote 9.1 GB and took 92 s, against 1.8 MB and 1.8 s now (RTX 5060 Ti, 1 round, loaded machine).
- **A separate thread writes**, so computation does not wait for the disk. Whatever has not been written when the program ends is compiled again in the next one; `backend::cache::settle` waits until everything is written.
- **Cap of 256 MiB** (`FORJA_CACHE_MB` changes it). When it is exceeded, whatever has gone unused the longest is deleted. The `.part` files of interrupted programs are also deleted, after 10 minutes. This is checked every 10 minutes across all programs, so the cap can be exceeded for a while.
- **llvmpipe stores nothing:** its driver does not hand over the compiled kernels.

Seconds to finish the first MNIST step, 3 rounds, with a load of 17 to 18:

| | No caches | Only forja-rs's | Only the driver's |
|---|---|---|---|
| `hip:0` | 9.6 to 13.8 | 0.5 to 0.7 | 0.10 to 0.16 |
| `opencl:0` (NVIDIA) | 10.3 to 10.7 | 5.0 to 6.6 | 0.3 to 0.8 |
| `gpu:0` (RTX, Vulkan) | 1.0 to 1.2 | 0.3 to 0.5 | 0.5 to 1.0 |
| `gpu:1` (Radeon, Vulkan) | 0.3 to 0.4 | 0.2 to 0.3 | 0.25 to 0.28 |

Drivers already have their own cache: forja-rs's helps where that one is missing or gets deleted, as in a container, and for taking the kernels to another identical machine.

## Automatic fusion

On CUDA, HIP, OpenCL and wgpu, elementwise operations do not run when called. They wait until someone needs the result, and then the whole chain runs in **one generated kernel** (`src/backend/fusion.rs`). The CPU, NPUs and WebGL run each operation when called, as before.

| Joins the chain | Cuts the chain |
|---|---|
| arithmetic, functions, comparisons, masks, `f32` ↔ `i32`, broadcasting, copies of views and one reduction at the end | matrix products, convolutions, softmax, custom kernels, indexing, reading values, 32 operations or running out of buffers |

- **It gives the same bits as without fusion**, and `tests/fusion.rs` checks it operation by operation and with random chains. For that, the kernel prevents the compiler from joining a multiplication and an addition with a single rounding. Exception: `atan2`, `asinh` and `acosh` run on their own on CUDA, because NVRTC 12 (the one for forja-rs's PTX) and 13 compute them differently.
- **A result that nobody reads is not computed.** If someone keeps an intermediate value, the same kernel writes it.
- **When it compiles:** compiling a kernel costs from 1 ms, if it is in a disk cache, to more than 1 s the first time on HIP. The chain runs unfused until the lost time, estimated low, equals what the last compilation took. A very short program compiles nothing.
- **What it costs in the meantime:** deferring an operation that then runs on its own is about 0.2 µs. Until the first kernel, only one in four bursts of 64 operations is deferred, so a short program loses little: on small networks and 200 steps, from nothing to 3% on CUDA and up to 5% on Vulkan, counting the first kernels it compiles.
- **Why not in another thread:** NVIDIA drivers tear down when the process ends without waiting for that thread. With a cold cache, 27 of 90 short programs crashed on OpenCL, and some left broken kernels in the driver's disk cache.
- **Control:** `Device::set_fusion(Fusion::Off | On | Wait)` or `FORJA_FUSION=off|wait`. `Wait` compiles each kernel the first time, for tests and measurements. `Device::fusion_counts` says how much has been fused.
- **On CUDA it needs NVRTC** (`FORJA_NVRTC_LIB`). Without it, everything runs unfused.
- **Waits and errors:** `Device::sync`, `Device::flush` and `forja::attempt` first run the pending work whose result someone keeps. So a memory failure shows up in the `attempt` that requested the operation, not when reading it later. If a pending operation fails, it is tried again when someone reads it.
- **In the profiler** a fused kernel appears as `chain of N`, and its time is split among the layers according to how many of the N operations each one requested.
- **Measuring:** `examples/fusion` alternates the two ways in the same process. [Times](COMPARATIVA.md#automatic-fusion).

**Choosing kernels by measuring on each machine (*autotune*) was ruled out.** In 84 cases of matrix product with packed weights, the fixed rules lose 1% on average against the best option on CUDA and HIP. On Vulkan with the NVIDIA they lost 14%, always in the same direction, and correcting two thresholds was enough. On the Radeon through Vulkan, with other processes running, the measurement changed winners at random: saving it would have locked in the bad option.

## One-pass operations

Hand-fused kernels. They are optional methods of `Backend`: if one returns `None` (or `false`), the operation is composed from the required ones. NPUs use those of the CPU, and WebGL has none from the second half of the table.

| Method | What it joins | CPU | CUDA, HIP, OpenCL | WGSL |
|---|---|---|---|---|
| `matmul_packed` | unpacking the weights and multiplying | ✅ | ✅ | ✅ |
| `aggregate` | any number per line: sums, extremes, product, norms, variance, `logsumexp`, positions, `any` and `all`, in the stored type | ✅ | ✅ | ✅ |
| `norm_rows` | `layer_norm`, `rms_norm`, `softmax` and its logarithm in `f16` and `bf16`, without going through `f32`; `vector_normalize` (L2, last axis), also in `f32` | ✅ except `vector_normalize` | ✅ | ✅ |
| `softmax` | maximum, exponential, sum and division | ✅ | ✅ | ✅ last axis |
| `concat` | two pads and one addition | ✅ | | ✅ |
| `conv2d` | windows and matrix product | ✅ | ✅ | ✅ |
| `matmul_half`, `conv` | matrix products and convolutions in `f16`, `bf16` or TF32 ([half precision](#half-precision-and-tf32)) | | CUDA with cuBLAS and cuDNN, HIP with rocBLAS | Vulkan with cooperative matrices |
| `conv2d_input_grad`, `conv2d_weight_grad`, `max_pool2d`, `max_pool2d_grad`, `depthwise`, `normalize`, `lstm_cell` | see the trait | ✅ | ✅ | ✅ |
| `convolve` | convolution with groups, dilation or differing strides, and its gradients, up to 2 axes | | ✅ | ✅ |
| `convolution` | any convolution of 1 to 3 axes with its padding, and its two gradients; the transposed one is one of them | | ✅ | |
| `resample` | upscaling or downscaling an image along both axes, window averaging and their gradients | ✅ | ✅ | ✅ |
| `normalize_scaled` | normalize, per-channel scale and bias | ✅ | ✅ | ✅ |
| `lstm` | a whole layer, with both its directions | | ✅ | ✅ |
| `write` | writing rows into a buffer that already exists | ✅ | ✅ | ✅ |
| `attention` | matrix products, scale, causal mask and softmax; GQA, cache with free space, `f32` or `f16` | ✅ | ✅ | ✅ |
| `attention_rows` and `write_rows` | the same, and writing into the cache, for one query from each sequence, each with its own rows | ✅ | ✅ | ✅ |
| `attention_step` | one step of `attention_rows` from the matrix products onward: biases, per-head norms, rotation and writing into the cache | | ✅ | |
| `rms_norm` | square, mean, square root, division and scale | ✅ | ✅ | ✅ |
| `add_rms_norm` | the residual addition and the `rms_norm` that reads it; fusion requests it, not the model | | ✅ | |
| `upload_with` | uploading what arrives in chunks, such as the weights of a file, without intermediate copies | | CUDA | |
| `matmul_packed_each` | up to 3 matrix products of the same activations, such as q, k and v | | CUDA and GPUs with their own memory | |
| `matmul_packed_swiglu` | the matrix products with two weight matrices and the `swiglu` of both | | CUDA, more than 64 rows | |
| `rope` | slices, four multiplications, two additions and concatenation | ✅ | ✅ | ✅ |
| `swiglu` | sigmoid and two multiplications | ✅ | ✅ | ✅ |
| `gated_delta` | for each step, seven operations: forget, read with the key, correct and read with the query | ✅ | ✅ | ✅ |
| `selective_scan` | exponential, products and `log2(n)` passes over tensors of `[n, channels, state]` | ✅ | | |
| `curve` | up to 25 passes: activations, inverse trigonometric, hyperbolic, roundings, `log1p`, `expm1`, and each with its slope for the gradient | ✅ | ✅ | ✅ |
| `halves` (`f16` and `bf16` elementwise) | convert to `f32`, compute and convert | ✅ | ✅ | ✅ |
| `pair` | `hypot`, `remainder`, `div_trunc`, `logaddexp`, `prelu` and `glu` | ✅ | ✅ | ✅ |
| `compare` | compare, convert to integer and pack into `Bool` | ✅ | ✅ | ✅ |
| `choose` (`where_`, `masked_fill`) | two masks, the opposite one and the bitwise union | ✅ | ✅ | ✅ |
| `binary_into` | a new tensor in `x + y`, `x - y`, `x * y` and `x / y` when the program gives up `x` and nobody else uses it | ✅ | — | — |
| `argsort` | sorting on the CPU | ✅ | ✅ | ✅ |
| `sort` (`sort`, `topk`, `median`) | keys, positions and reading the values back; returns only the requested elements | ✅ | ✅ | ✅ |
| `scan` (`cumsum`, `cumprod`, `logcumsumexp`) | `log2(n)` passes of slice, pad and add | ✅ | ✅ | ✅ |
| `running_extreme` (`cummax`, `cummin`) | the same, with the positions | ✅ | ✅ | ✅ |
| `number_runs` and `undo_sort` (`unique`) | reading the sorted line on the CPU and numbering the distinct values | ✅ | ✅ | ✅ |
| `arg_extreme` (`argmax_axis`, `argmin_axis`) | maximum, comparisons and another maximum over the positions | ✅ | ✅ | ✅ |
| `group` and `reduce_groups`, `last_writer` | reading the indices on the CPU to combine or write rows | | ✅ | ✅ |

- **A matrix times its own transpose** (`x.matmul_transposed(&x, ..)`, the covariance): GPUs compute the blocks from the diagonal down and write each one also in its symmetric place.
  - It is recognized because both operands are the same buffer. A copy of the matrix uses the normal matrix product.
  - `halves_pay` sets the limit: from 1024 rows and 512 columns. At 768 by 512 it took a third longer than cuBLAS on the RTX 5060 Ti. It has yet to be measured on the Radeon.
- **`matmul_packed` on CUDA, HIP and OpenCL** (`src/backend/native/packed.c`): each weight is read and unpacked once for up to 16 rows of activations. There is one program per format and number of rows (1, 4, 8 or 16), and it is only loaded when used.
  - **What decides the speed** is how many cache lines each read touches. The threads that run together split the same stretch of 32 weights instead of each reading its own stretch.
  - **With a single row on integrated GPUs** the opposite traversal is used, one stretch per thread: on the Radeon 880M it generates 11 to 14% faster.
  - **When the weights are unpacked to `f32`:** from 129 rows of activations on CUDA (49 in `f16` and `bf16`) and from 33 on OpenCL and integrated GPUs. These are compromise limits: on CUDA, `Q8_0` still wins at 192 rows and `Q4_K` already loses around 128.
- **On NVIDIA cards with tensor cores** (`src/backend/native/stream.c`; the other GPUs stay on `packed.c`):
  - **Read-ahead:** each thread requests the next weights before multiplying the ones it already has, and reads each block header only once.
  - **With one row** it multiplies in `f32`.
  - **`Q8_0` with rows of 4096 or more and up to 4 rows of activations:** each thread reads a whole block, instead of 4 bytes from many. This way 1088 consecutive bytes of the same row are requested, and reading reaches 400-415 GB/s of the card's 448.
  - **With more rows** it turns each activation into a 24-bit integer, relative to the largest value of its row, and cuts it into three bytes. Tensor cores multiply signed bytes without rounding, four times more per cycle than in `f16`. It is not half precision: the error against `f64` is of the order of that of an `f32` matrix product, and `large_products_keep_the_precision_of_f32` checks it with all formats. The bits do change. A row with an infinity or a NaN gives NaN for the whole row.
  - **With more than 64 rows** (reading a prompt) each group does a tile of 128 rows of activations by 128 of weights (`TILES`). The data goes through group memory, and each *warp* signals how far it has got instead of stopping all of them with a barrier. Activations use 23 bits, so that the sums fit in 32. The tiles left over after splitting among the cores are divided, so that no cores sit idle. `Q2_K` does not fit and stays as before.
  - **With TF32 on** (`Device::set_tf32`, off by default) those tiles (`ROUNDED`) leave out the third byte. The bytes are signed, so dropping it rounds: each activation moves by at most 1/32638 of the largest one of its row, and a row with one huge value loses more in the small ones. Nothing changes with 64 rows or fewer. Only on CUDA; on Vulkan, TF32 uses the cooperative matrices.
  - **The attention of a prompt** (`prompt.c`) takes two launches: `prompt_rows` prepares the rows and writes the cache, and `attend_prompt` does the rest with the tensor cores. Only with an `f16` cache, heads of 64 or 128 values and 8 queries or more. Each `f32` value goes as the sum of two `f16`; the error against `f64` is that of the separate operations (`prompts_keep_their_digits`).
  - **The weights are not unpacked to `f32`** for any number of rows: tensor cores multiply them faster as they are.
  - **The three bytes are kept** as long as the activation buffer does not change: q, k and v use the same ones.
  - **Small matrices** (less than a million weights up to 16 rows; with more rows, the limit drops proportionally): they stay on `packed.c`, because cutting the activations costs about 3 µs.
- **Reductions** (`src/backend/aggregate.rs`, `native/aggregate.c`, `gpu/aggregate.rs`, `cpu_aggregate.rs`): one pass that reads `f32`, `f16`, `bf16`, `i32` or `Bool` as they are stored. Each thread gathers a state and the states are joined in any order, so a long line is split and another launch joins the parts.
  - **Neighboring threads read neighboring words.** Before, each one summed 64 consecutive elements, and those of a group read from 64 different cache lines at once: on the Radeon 880M, about 25 times slower.
  - **One kernel per statistic, type and direction**, so as not to decide anything inside the loop. The price is more compiling: the first reduction of each kind costs more than before, above all on HIP. After that they come from the [disk cache](#compiled-kernels-on-disk).
  - **With fusion, the same bits:** the chain that ends in a reduction uses that same kernel, which computes the elements instead of reading them.
  - **A new statistic** is a variant of `Statistic`, at the end, and its `add`, `join` and `finish` in C, WGSL and Rust. The kernels know it by its position.
  - **Columns (an axis that is not the last):** each thread traverses a chunk of 256, 128 or 64 elements, the largest that leaves 65536 threads (`COLUMN`, `ITEMS`), and requests eight values before using the first one.
  - **On the CPU, one thread per core** if what is read does not fit in the caches (`read_chunks`, from 8 M words): there only memory counts. `logsumexp` and the power norms stay with two. All long lines go in a single loop, and the `f16` and `bf16` sums go in AVX-512 registers without unpacking them in memory first.
- **Row norms on GPU: each row is read once.** The threads of a team keep their part in registers for the two or three passes the calculation needs. Reading it again cost between 6 and 49% on the Radeon 880M. In WGSL `gpu/norms.rs` does it, also in `f32`; on CUDA, HIP and OpenCL, `norm_apply`, `rms_norm` and `softmax_rows` for `f32` and `norms.c` for the other types.
  - **Long groups** (`group_norm`, `instance_norm`): the mean and variance come out of a single read with `aggregate`, and another pass normalizes. That is two reads and one write; before, three reads.
- **`BatchNorm` in training** reads the data once for the mean and variance, and then joins those of each image. With fewer than 16 positions per channel it uses the composition.
- **`Bool` logic** (`src/backend/flags.rs`): `&`, `|`, `^` and `!` go by words of four elements; `is_nan`, `is_inf`, `is_finite` and `is_close` look at the bits in one pass.
- **`curve` and `pair`:** the formulas exist only once, in `src/backend/curve.rs`, for CUDA, HIP, OpenCL, WGSL and the fused kernels. The CPU has its own in `cpu_curve.rs`, without branches, so that 16 numbers are computed at a time. A new function is one line in the table, one branch on the CPU and one case in `tests/curves.rs`. `curves.ptx` must be regenerated.
  - **Logarithms on HIP:** ROCm's compute with twice the digits, and on the Radeon 880M they took longer than its memory. `log1p`, `asinh`, `acosh` and `atanh` use the CPU formulas there.
  - **Powers on HIP:** the `powf` of ROCm 7.2.4 also took longer than memory (16.8 M values: 2.48 ms; PyTorch, which ships ROCm 7.13, 1.98). `native/hip_pow.c` replaces it in every program that raises to a power: 2.00 ms, and a maximum error of 1.08 ulp against 1.33.
- **Activations of several tensors** (`src/backend/activations.rs`, `native/activations.c`, `cpu_activations.rs`): one pass for `quiet_softmax`, `softmin`, `clamp` with one-number tensors, and the gradients of `prelu`, `logaddexp`, `glu`, `clamp` and `softmax` along any axis. They go through `Backend::custom`, without new methods in the trait. The splits across devices compose them.
  - **`f16` and `bf16`:** the same kernels, with the type and the number of elements in the last two parameters. Each element is widened, computed in `f32` and rounded once: the bits of convert, compute and convert, in one pass. Also the forward of `prelu`, `logaddexp` and `glu` (`act_two`, `act_glu`), which `Backend::pair` does in `f32`. The CPU does it in blocks that fit in the first cache; widening the whole tensor was slower than converting. The gradient of a softmax uses the already rounded output, like PyTorch in `half`, so it does not give the bits of the composition. That of the `prelu` weights and those of `logaddexp` that sum over repeated axes are summed in `f32`.
  - **Without one pass in 16 bits:** in WGSL a thread writes whole words, so lines only go in one pass if they are rows of even length. On the CPU, blocks of more than 65536 elements of lines that are not rows: a block belongs to one thread, and `softmin` of 4096x1024 along the first axis took 5.5 ms instead of 3.6. Both are converted to `f32`. Also, the forward of `softmin` in 16 bits on Vulkan negates and then does `softmax`, which there is faster than this shader (0.078 ms against 0.088 with 4096x1024 in `bf16`); its backward does go in one pass.
  - **`softmin`** is the softmax of `-x` in the same kernel, and so is its gradient (`act_rows_slope` by rows on GPU): before, it negated and then did `softmax`.
  - **`softmax` and `quiet_softmax` along an axis that is not the last:** on GPU, one pass only with lines of up to 256 values (`TALL` in `src/tensor/activate.rs`). Each thread traverses a whole line, and with few long lines the GPU is left almost empty: the gradient of 4096x1024 along the first axis took 1.54 ms in one pass and 0.31 composed, on the RTX 5060 Ti through CUDA.
  - **In `F64`** the CPU computes them, the same as the curves (`cpu_wide_curve.rs`); also `glu` and `softmin`. `softmax` is still composed in the forward.
  - **Untested on HIP and on the Radeon.**
- **`halves`:** elementwise operations on `f16` and `bf16` without converting the tensor first: each value is unpacked, computed in `f32` and rounded once. It gives the same bits as convert, compute and convert, which were three or four passes. It covers the functions of one tensor and, between two of the same shape, addition, subtraction, multiplication, division, maximum and minimum. With other shapes or on WebGL it still converts. With gradient, the curves and the functions whose derivative comes from the input in another pass also go in one pass; the others are converted. Each thread does two elements: with one, the RTX 5060 Ti took 0.27 ms instead of 0.20 in `gelu`. The kernels are in `src/backend/halves.rs`, and `halves.ptx` must be regenerated.
- **Moving 8-bit and 16-bit elements** (`src/backend/movement.rs`, `native/movement.c`): views, transposes, `flip`, concatenations and one-axis inputs move `f16`, `bf16`, `Bool` and short integers as they are stored. Before, they were converted to 32 bits, moved and converted back.
  - **A transpose** rotates squares of 2x2 or 4x4 elements, so each word is read and written once. It requires lines of whole words; otherwise, it goes element by element.
  - **The function that follows a transpose** of `f16` or `bf16` is computed in the same kernel, with fusion on (`halves_turned`). Rotating alone already takes almost as long as a copy: the second pass was the excess.
  - **Indicative measurement** on the RTX 5060 Ti through CUDA, with other programs running: concatenating, from 1.75 to 0.35 ms; transposing and adding, from 1.24 to 0.27. On the Radeon 880M, transposing `f16` and adding with fusion takes 3.96 ms through HIP and 3.20 through Vulkan, against 4.96 in PyTorch. `tests/movement.rs` also checks `bf16` on both APIs.
- **Two-word copies on Vulkan** (`src/backend/gpu/pairs.rs`): `take_axis` (also an embedding table), the borders of `pad_mode`, `slice_assign` and `unfold` with stride 1 write two words per thread when rows have an even length and start; otherwise, they go word by word. In `unfold`, the start of the window can be odd.
  - **Kernel and submission on the RTX 5060 Ti**, with a minimal wgpu program, indicative measurement, before and now in ms: `embedding` 0.413 and 0.368; `slice_assign` 0.463 and 0.372; borders 0.42 and 0.376; `unfold` of two images 0.96 and 0.66. The Radeon 880M takes the same both ways.
  - **The whole operation on the RTX**, taking turns with PyTorch, before, now and PyTorch in ms: `slice_assign` 0.450, 0.373 and 0.427; reflected `pad` 0.402, 0.377 and 0.367, replicated 0.403, 0.375 and 0.362, circular 0.405, 0.377 and 0.375; `unfold` of two images 0.947, 0.660 and 0.850. `embedding` stays at 0.378 against 0.358. `cat` goes four words at a time if the rows allow it: it gains up to 5%.
  - **It does not help everything:** `triu` takes the same, and repeating a row (`expand`) does better word by word.
  - **On CUDA, HIP and OpenCL** `move_select` already copied this way, but it also started half of the threads that did nothing. Without them, `embedding` drops from 0.378 to 0.354 ms on CUDA and from 0.381 to 0.355 on OpenCL (indicative measurement).
  - **What does not reach PyTorch on the RTX, and why.** Best of four rounds with `--final`, ms:

    | Row | PyTorch | CUDA, total and kernel | Vulkan, total and kernel | Ratio |
    |---|---|---|---|---|
    | a single number | 0.009 | 0.007 and 0.000 | 0.023 and 0.002 | 2.58 |
    | `eye` 4096 | 0.163 | 0.158 and 0.141 | 0.179 and 0.152 | 1.10 |
    | `meshgrid` 4096 | 0.163 | 0.163 and 0.145 | 0.186 and 0.151 | 1.14 |
    | `select` on the middle axis | 0.184 | 0.178 and 0.160 | 0.197 and 0.171 | 1.07 |
    | `select` on the last axis | 0.200 | 0.191 and 0.182 | 0.231 and 0.205 | 1.16 |
    | slice with stride 2 | 0.100 | 0.096 and 0.090 | 0.123 and 0.115 | 1.23 |
    | `triu`, `tril` | 0.274 | 0.267 and 0.254 | 0.296 and 0.269 | 1.08 |
    | `split` and add | 0.100 | 0.094 and 0.088 | 0.126 and 0.119 | 1.26 |
    | `expand` | 0.165 | 0.170 and 0.150 | 0.196 and 0.165 | 1.19 |
    | `narrow` | 0.282 | 0.278 and 0.260 | 0.299 and 0.263 | 1.06 |
    | `diagonal` | 0.012 | 0.009 and 0.000 | 0.025 and 0.002 | 2.05 |
    | greater than | 0.350 | 0.340 and 0.344 | 0.372 and 0.349 | 1.06 |

    In almost all of them the kernel already takes less than the whole of PyTorch, and what is left is submitting and waiting (0.02-0.04 ms). In `split`, stride 2 and the last axis, the kernel is also slower than CUDA's. A minimal wgpu program with 12, 9 and 6 forms of each one (of one, two and four words, groups of 64, 128 and 256) does not get below 0.120, 0.127 and 0.218 either.
  - **`diagonal` on the Radeon through Vulkan** (0.077 against 0.058): operating on one number and reading it already costs 0.039, and on HIP 0.009. The kernel takes 0.038, less than HIP's (0.053).
- **`mask_scatter` on the CPU** (`replaced` in `src/tensor/direct.rs`): it counts each part of the mask, and each thread writes its own knowing which value it starts at. Before, it made a list of positions and wrote them one by one with a single thread: 16.8 million elements go from 64.7 to 7.4 ms (PyTorch, 59). It is also the gradient of `mask_select`.
- **Results of a mask on the CPU** (`nonzero`, `argwhere`, `mask_select`): they take already used memory with `cpu::scratch_near`, which accepts a buffer up to one eighth longer, because the number of hits almost never repeats. Asking the system for it took longer than searching: glibc does not keep blocks of more than 32 MiB. `argwhere` writes the rows in one pass with all threads (8 million hits on three axes: from 100 to 8 ms).
- **Short rows on the CPU** (`strip` in `src/backend/cpu.rs`): operations between two tensors use the widest registers in stretches of fewer than 1024 elements. In the long stretches of large tensors they took 6% longer, so those stay as they were.
- **Uploading data on Vulkan** (`src/backend/gpu/upload.rs`): from 2 MiB on, it goes in parts of 4 MiB, in 8 mapped buffers that are reused. Creating 64 MiB in the program, uploading them and reading one number goes from 36 to 15.5 ms on the RTX 5060 Ti and from 13.6 to 8.2 on the Radeon 880M (indicative measurements). The copy into mapped memory on the RTX runs at 5.4 GB/s with 1 thread or with 16, so the CPU does not limit it. Browsers still take the previous path.
- **The minimum an operation costs on Vulkan:** with plain wgpu, a kernel of 4096 values and reading one number take 0.031 ms on the RTX 5060 Ti. PyTorch does `diagonal` through CUDA in 0.014, so rows that small cannot match it.
- **Reading a part of a result launches no kernel.** A contiguous piece (`y.narrow(0, 5, 3)`, `y.reshape(..).narrow(..)`) is not copied until needed, also with fusion in its normal mode. `item` and `to_vec` read those words directly (`Backend::download_part`) and `cat` joins them from where they are. With `FORJA_FUSION=off` it is copied, as before. In exchange, that piece keeps the memory of the whole result alive while nobody uses it, the same as a PyTorch view.
- **Losses that return one number** (`paired_sum`, `paired_margin`): each group of 256 threads sums its own before writing. With up to 8192 values one launch is enough; with more, two instead of three. Indicative measurement on the RTX 5060 Ti through CUDA: `margin_ranking`, from 24 to 10 µs; `multi_margin`, from 32 to 26. In `multi_margin` and its gradient a group takes whole rows, and reads only once what applies to the whole row: the gradient drops from 0.084 to 0.059 ms on the RTX through CUDA. Each thread takes 8 values of the row on an integrated GPU and 16 on the others. On the Radeon 880M memory already dominates: reading and writing 16.8 MB takes 0.52 ms (64 GB/s) in five different ways. On Vulkan, `multi_margin`, its gradient and `cross_entropy` read and write four values at a time (`gpu/spots.rs`, `class_rows_fours.wgsl`) if the number of classes is a multiple of 4, and the gradient of `nll` clears first and then writes one value per row: on the RTX, from 0.092 to 0.058 ms.
- **Small matrix products in one launch** (`small_product.rs`, `native/small_product.c`): the kernel for large matrices splits the inner axis and sums the parts in a second launch, which in `64x256` by `256x256` is half of the time. This one does 16x16 tiles and each group sums its own. It is used on CUDA, OpenCL and Vulkan, on cards with their own memory, if rows and columns are multiples of 16, the inner axis is from 32 to 512 and there are no more than 2^22 multiplications: from `256x256` on it loses. Indicative measurement on the RTX 5060 Ti, per matrix product, before and now: CUDA 8.3 and 4.6 µs (PyTorch, 7.0); Vulkan 9.8 and 6.5; OpenCL 9.1 and 6.0. Integrated GPUs stay with the other one, unmeasured.
- **Vulkan, small operations:** *bind groups* that are requested twice are kept while their buffers exist (`gpu/groups.rs`; keeping all of them turned out more expensive than creating them in the steps of an optimizer, which change parameters); reductions of a line of more than 2048 elements use groups of 256 threads instead of 64; and a row against a matrix (`image + [n]`, `einsum i,j->ij`) goes four at a time (`Of::Row`) if `n` is a multiple of 4. Untested on the Radeon 880M, which was hung.
- **Integer division** (`Binary::Quotient` and `Binary::Modulo`, `i32` only): one pass. On the CPU it goes through `f64`, which is exact there, because no processor divides integers in vectors. Dividing by 0 gives 0 on all devices.
- **`layer_norm` with gradients:** one forward pass and one backward pass (`norm_grad`, in `native/class_rows.c`, `gpu/norm_grad.wgsl` and `cpu_class_rows.rs`). Composed it was three and about twelve. The kernel reads the input, the gradient and the scale, and computes the mean and deviation of each row. The scale, if trained, costs two more passes. After a change `sequences.ptx` must be regenerated.
- **One number per channel on Vulkan** (`prelu`, `image + bias`): it also goes four elements at a time if what is behind the axis is a multiple of 4 (`Of::Each`, `gpu/dense.rs`). `prelu` drops from 0.49 to 0.40 ms on the RTX 5060 Ti; on the Radeon 880M it does not change.
- **Waiting for the GPU on Vulkan:** it polls without stopping for 5 ms and only then sleeps. Waking up costs about 0.1 ms, and an operation on 16.8 million values lasts 0.4 on the RTX 5060 Ti.
- **Sine on Vulkan:** it is the driver's. WGSL only guarantees it between -π and π: the Radeon 880M gives 0 for `sin(1e10)`.
- **`write`** is the only operation that changes a buffer. It only does so if nobody else holds it: otherwise, it returns `false` and `KvCache` creates another one. So tensors remain immutable for whoever uses them.
- **`attention_rows` and `write_rows`** are for generating several sequences at once (`nn::KvPool`). The caches of all of them share two tensors per layer and each one occupies a stretch of rows, which grows by half again when it fills up. One step is the same launches with 16 sequences as with one. The sliding window is included; the score cap and WebGL use the composition.
- **Cache in `Q8_0`** (`KvCache::with_dtype(DType::Q8_0)`): blocks of 32 values along each head, 34 bytes. Rows are written in place and copied by words, so the head has to be a multiple of 64 values; otherwise it fails with a message. The attention kernel opens each row as it reads it, on the CPU, in WGSL and in C (`Backend::attends_blocks`), and the device rounds the new values itself (`flag_to_blocks` in `backend/flags.rs`, with the bytes of the CPU). With 8 new positions or more, as with `F16`, the layer is opened whole on the GPU while it is computed. On a remote or shared-out device, always. Tested on CPU and on software Vulkan (llvmpipe); not tested or measured on a real GPU. For CUDA, HIP and OpenCL it was only checked that the kernel compiles and that its functions open and round well: PoCL, the OpenCL for CPUs, also fails with the attention kernels in `F32`. `KvCache::narrow` and `KvCache::cat` cut and join caches without rounding again.
- **Few launches per step** (`src/backend/native/decoder.c`, `joined.c`, `early.rs`). Each launch costs around 1 µs even if it does almost nothing. A Qwen2.5 layer goes from 22-26 to 8, with the same bits:
  - **`nn::Projected`** with `KvCache::attention_of` or `KvPool::attention_of` gives the GPU everything that goes from the matrix products to the attention. Where there is no kernel, it is composed.
  - **`Tensor::matmul_t_each`** and `io::Weight::products` multiply several weights by the same activations. A small matrix occupies few groups and leaves almost the whole GPU free; together they fill it. The kernels are those of `packed.c`. Those missing from `joined.ptx` are compiled if there is NVRTC; otherwise, they go one by one.
  - **Large results travel while they are computed,** only on CUDA. A matrix product of 512 KiB or more is launched in 8 parts, and when reading it each part is copied as soon as it finishes. With 16 texts, the logits are 9.7 MB per step.
  - **`tests/launches.rs`** fails if a layer goes back to launching too many times.
- **`attention`** has two paths on GPU. With few queries (fewer than 8 per head on CUDA, HIP and OpenCL; fewer than 32 in WGSL), one workgroup per query. With more, two matrix products that read the cache where it is and a softmax between them. In WGSL, when the scores do not fit in a buffer (2 GiB on the Radeon 880M), some queries at a time; not yet with a causal mask. In `f16` and `bf16`, on CUDA, HIP and OpenCL, the scores are worked out 1 GiB at a time: by heads, or by queries of a single one.
- **`softmax` on CPU with AVX-512** (`src/backend/cpu_softmax.rs`; without it, the same calculation vectorized by the compiler): rows of up to 16 values fit in one register and do not go through memory, and the remainder of the others is done with masks instead of value by value, which with 10 classes was the whole row (5 times slower). From 5·2²⁰ values on, the result is written without going through the cache, joining the end of each row with the start of the next one so as not to leave lines half written: what is read and what is written no longer fit in it, and writing the normal way first brings from memory each line that is going to be overwritten. With 16 million values it takes 1.9 ms instead of 2.9.
- **Cumulatives** (`native/order.c`, `gpu/order_shaders.rs`, `cpu_scan.rs`). On GPU each group takes 16 elements per thread of a line, and short lines share a group. Long ones need the total of what came before:
  - **In one pass**, where groups start in order and keep running while others wait for them: CUDA, and Vulkan on NVIDIA and AMD. Each part publishes its total and adds those of the 31 previous ones always in the same order, so the result does not change from one run to another. No API promises it, although the most widely used sorting programs count on it.
  - **In two passes** on HIP, OpenCL and the rest: the totals of each part, their cumulative sum and another round.
- **Sorting.** Up to 1024 elements per line, merges in group memory. If few are requested from a long line (up to 512), first the best of each block of 1024 and then the best of those. Up to 8192, the sorted blocks are merged two at a time. The rest, by 8-bit digits in four passes. Ties keep their order, the two zeros are equal and all NaNs go after infinity. On the CPU, `topk` does not sort the line: it keeps the best ones and skips, 32 at a time, those that cannot get in.
- **Browsers:** these shaders request 34 KB of group memory, and WebGPU only guarantees 16. Where they do not fit, everything goes back to the composition and the previous merge.
- **Convolutions in WGSL** (`src/backend/gpu/conv.rs`), with groups, dilation, strides and gradients: the image is copied once, with its padding and the channels 4 by 4, and the windows are read from there. Copying them all took `kh * kw` times the image: 2.4 GB in the SD Turbo VAE, more than wgpu allows.
  - **When:** from 131,072 window values. On the RTX, with 119,000 copying them cost less and with 295,000 no longer; in between has not been measured. Below that the windows are copied, also in the gradients.
  - **Block size:** each thread computes 8 pixels by 8 filters, or 4 by 16 if there are 125 filters or more and, on GPUs with their own memory, more than 1024 pixels. The pixels and filters of a thread go 8 by 8, so that the threads that run together read contiguous vectors: with that the matrix product goes from 7.5 to about 10 TFLOPS on the RTX 5060 Ti.
  - **Few workgroups:** with fewer than 192, part of a GPU with its own memory does nothing. The channels are then split until reaching about 1280 groups and summed afterwards. On the RTX, 2x1280x8x8 drops from 2.57 to 1.25 ms and 1x640x16x16 from 1.19 to 0.72. On the Radeon some shapes won and others lost, and it is not done.
  - **Fixed strides:** if neither the windows nor the kernel nor the result have gaps, a variant without variable strides is used. With them, large images took up to 20% longer.
  - **Groups:** each group is a separate image with its kernel, in the same launch.
  - **Image gradient:** the same convolution, with the output gradient as the image and the kernel flipped. With stride 2, one launch per pixel parity.
  - **Kernel gradient:** each thread sums, over the windows of all images, a weight of 8 channels by up to 16 filters. If the kernel is small, the windows are split among more threads and summed afterwards. In the large ones, and only on GPUs with their own memory, the split depends on the 13,824 threads that the RTX 5060 Ti seems to have running at once (deduced from the timings, not from NVIDIA data):
    - **If a whole number of parts gives exactly those threads, that one is used.** From 128 to 256 channels, 3x3 with stride 2 and 16,384 windows, 6 parts take 1.3 ms, 3 take 2.3 and 7 take 2.1.
    - **Otherwise, 8 neighboring threads take turns on the windows of each row** and sum among themselves at the end, with 2 KB of group memory. This way they read few cache lines and the pass that sums the parts is not needed. An earlier version with 16 KB took 0.63 ms instead of 0.43. It needs rows of 24 windows or more, and nearly multiples of 8: with 28, threads sit idle.
    - **In the other cases,** three parts from 1536 windows.
    - **What slows it down:** the image reads. Always reading the same positions, the kernel from 320 to 320 channels drops from 0.46 to 0.31 ms.
  - **Without wgpu's checks** (`IN_PLACE`): these kernels do not go out of their buffers and their loops terminate, and without the checks they take 3 to 8% less.
  - **The forward starts earlier:** it is submitted to the GPU as soon as it is recorded, while the program prepares the gradients. It saves about 0.02 ms per step.
  - **Result:** forward and backward of 3x3 with stride 2, 2x320x64x64, drop from 1.51 to 1.34 ms, 1.02 times PyTorch on CUDA with exact `f32` (1.31) and 1.63 times with TF32 (0.82). Best of 6 alternated rounds, with a load of about 45.
  - **A single filter** (or a single channel, in the image gradient) has its variant: the 4-filter one would do four times the work.
- **The other convolutions in WGSL** (`src/backend/gpu/tiled.rs`): without copying or padding the image, from one to three axes, with their two gradients. They go through the matrix product of `gpu/product.rs`, which reads the values wherever they are. The plan is chosen by the shape and the pass:
  - **Little arithmetic** (up to 262,144 multiplications and 2048 positions): a single kernel, each value sums its own.
  - **One kernel per channel**, with stride and dilation 1 and up to 8 rows: each thread produces 8 rows (or 4 columns, if the kernel has a single row) and shares what it reads.
  - **Winograd**, with the transforms of `native/conv.c`: 2 to 5 coefficients per axis, with dilation or with any stride (each remainder of the stride is one more channel; CUDA, HIP and OpenCL only up to 2), and conv1d and conv3d. If it saves at least 39% of the multiplications, from 24 channels and 64 blocks, or fewer blocks if the transformed kernels take up to 24 MiB on a GPU with its own memory. It works in parts of 16 MiB, and of 64 on integrated ones.
  - **Winograd without leaving the group** (`gpu/inside.rs`, 27-12-2026): 8x8 blocks in a single launch, for the forward and the image gradient with kernels of 3 to 7 per side, without stride, dilation or groups. Each group transforms what it reads, multiplies and undoes the transform in its memory (8 KB).
    - **Why:** with 5 coefficients, the transformed 6x6 blocks take 9 times the image. On the Radeon 880M those two transforms through memory were 54% of the time, and Winograd took longer than the direct product.
    - **When:** on integrated ones, everything from 15 kernel positions (4x4 and 3x5 up to 128 channels) and 3x3 from 48 to 64 channels; on the others, 5x5 and larger with few channels (up to 32, or 96 with large images). With fewer than 24 channels, always. Minimum 8 channels. The limits are in `Inside::pays`.
    - **Values:** error of 4e-6 to 8e-6 of the largest result, against 2e-6 for the blocks of 6 and for MIOpen on the same shape. The products are summed eight channels at a time: one at a time the error is double, and four at a time the Radeon compiler undoes the order.
  - **Winograd through memory on integrated GPUs:** only if it saves 120 multiplications for each value it transforms. It is not applied with stride or with three-axis kernels, where the direct one is even slower.
  - **Direct product:** 1x1 kernels, and where one side has fewer than 64 channels. With 64 or more and larger kernels they go through `gpu/conv.rs`, which with stride 2 takes 0.54 ms where the direct one takes 0.69 (3x3, 2x320x64x64, RTX 5060 Ti).
  - **Product tiles on GPUs with their own memory:** with 192 values or fewer on the inner axis they are read 8 by 8 and not 16 by 16, and from 129 to 160 columns go in a single group. The gradient of the 7x7 kernel with stride 2 drops from 1.59 to 1.34 ms.
  - **Few filters** (`gpu/patches.rs`, up to 16 counting the phases, only on GPUs with their own memory): each group reads once a chunk of 8x32 positions, two channels at a time, and shares it. The image gradient in 7x7 with stride 2 drops from 3.3 to 1.6 ms. With 8 channels at once it took 4.5: what a group occupies decides how many run at once.
  - **Tried and discarded:** copying the windows first, so that the product reads contiguous rows. It did not win on any shape.
  - **Winograd values:** error of 1e-6 to 5e-6 against `f64`. What is said below about infinities and NaN applies, and `FORJA_WINOGRAD=0` also turns it off.
- **Fixed cost of Vulkan** (RTX 5060 Ti, wgpu 31): reading a number that already exists costs 0.017 ms and adding 1 to a single element 0.028; on CUDA, 0.005 and 0.008. An operation that PyTorch does in less than 0.025 ms cannot be matched by changing its kernel: the 3x3 convolution of 28x28 takes 0.031, and PyTorch 0.016.
- **WebGPU, 25-12-2026:** Chrome 159 and Firefox 162 pass the 343 operations of `examples/web` and train MNIST on the RTX. With `VK_ICD_FILENAMES` set to the NVIDIA one, Chrome gives WebGPU to SwiftShader without warning.
- **Grouping indices in WGSL:** they are sorted only by the bytes that the number of rows has, 2 passes instead of 4 up to 65,535.
- **Pooling in WGSL** (`src/backend/gpu/windows.rs`): max with stride 1 produces 4 rows per thread, which share what they read; windows of more than 36 values go downward first and then across. Values and positions come out of a single launch. `max_unpool` writes each value in its place and marks the occupied ones: if any repeats, three more launches look for the last one. Nothing is read to know it, because browsers cannot wait for the GPU. The gradient of `grid_sample`, which goes the same way on CUDA, HIP and OpenCL (`native/window.c`), computes in one kernel which rows each point touches and with what weight, and another weights them and sums them in order. The outside points go to a separate row: at pixel 0, a single thread traversed all of them while the rest waited, and it took 50% longer. A single launch each: the max gradient with contiguous windows, the means of whole blocks (on GPUs with their own memory) and `roi_align` with fixed samples, which no longer brings the boxes to the host and traverses them channel by channel, because one plane fits in the GPU cache and all the channels of an image do not (0.16 ms against 0.21). The global average reads at 413 GB/s of the RTX 5060 Ti's 448: that is its limit. On CUDA and OpenCL, if there are few windows and they are large, two threads split each one (`resample_team`): with a single one there was room left on the GPU while all of them waited for memory (0.59 ms against 0.55 in the 7x7 adaptive average).
- **LSTM in WGSL, one launch per step:** the threads that run together take the same weights for several sequences and read them only once. Rereading them for each sequence was almost all the time.
- **Recurrent layers on NVIDIA** (CUDA, OpenCL and Vulkan) **and on AMD** (HIP and Vulkan). The other GPUs stay with one launch per step and the weights in group memory.
  - **On the Radeon 880M** (27-12-2026): the two kernels below beat the previous one at all sizes that were tried, from 8 to 512 units and from 1 to 512 sequences. With 16 sequences of 64 steps and 128 units, the GRU gradient drops from 3.5 to 0.81 ms on Vulkan and from 2.4 to 0.77 on HIP. On Vulkan there is no limit of 384 rows. Two exceptions go by blocks: the GRU of more than 64 units with more than 48 sequences and without gradient, on Vulkan, and the LSTM of more than 64 units with gradient, on HIP, where the compiler runs out of registers and it took 2 to 4 times longer. Untested on a Radeon with its own memory.
  - **Small layers, a whole sequence per launch** (`native/recurrent_whole.c`, `gpu/recurrent_whole.rs`): up to 128 units and 384 weight rows across all sequences. One group per sequence; each element keeps its weight rows in registers from one step to the next, as cuDNN does. On Vulkan the units have to be a multiple of 4. On CUDA and OpenCL there are kernels for 64 and for 128 units, and the missing ones are zeros: asking at each step which columns exist was a third of the 128 LSTM. In training (`Backend::recurrent_kept` and `recurrent_kept_grad`) they leave already in order what the weight gradient multiplies, and the bias gradient summed over time: before, several copies gathered it. On Vulkan the forward pass reads the weights transposed even though it costs one launch: without transposing, the rows took 6 to 10% longer.
  - **Weight gradient on Vulkan** (`gpu/turned.rs`): `a^T b` with a small result and a long inner axis reads the operands from the cache, without copying them to group memory, and sums its parts inside the group. Between 67 and 89% of the time of the general matrix product on the shapes that use it; outside them it can take 62% longer.
  - **Large layers, one launch per step** (`native/recurrent_tiles.c`, `gpu/recurrent_tiles.rs`): each element multiplies blocks of 4 rows by 4 sequences and reads weights and states from the cache, without copying them to group memory. Units a multiple of 4. Beyond the last column the weights are 0 and the index is clamped: with one condition per read, a step on OpenCL took 1.3 times longer.
  - **Large layers with TF32, in the matrix units** (`native/recurrent_units.{c,rs}`, `gpu/recurrent_units.rs`): from 256 to 1024 units. The weights are converted once into 16x16 tiles in `f16`, with a power of 2 per row, and each group scales the states of its 16 sequences: three digits of each one remain, whatever its size. A step takes between 0.4 and 0.8 times what it did before. Behind a remote server there is no TF32.
  - **Read-ahead in `recurrent_tiles.c`:** 4 blocks on CUDA and 8 on OpenCL. With the other's value, each one takes 5 to 9% longer.
  - **In WGSL without conditions in the loop:** with one per read, a step took about 2.6 times longer. The weights are padded with zeros and the indices are clamped.
- **Recurrent layers on the CPU** (`cpu_recurrent.rs`), three splits according to the work: each thread with whole sequences, on the Rayon threads like the matrix products of its gradient; each step split among threads; or, if a step is too little to wake them, threads that stay together for the whole sequence and only wait for each other between steps (a sequence of 100 steps and 128 units drops from 0.23 to 0.13 ms). The arithmetic of a cell goes in separate functions: inside the sequence loop the compiler did it without AVX-512 or gathering scattered values.
- **FFT in group memory** (`src/backend/fft/`):
  - **Common lengths** (`fixed.rs`, only CUDA, HIP and OpenCL): one kernel per length and mode, with the positions already computed.
  - **Long signals**, powers of 2 between 4096 and 4,194,304 points: two launches, first the columns and then the rows. Neighboring elements take neighboring columns, so as to write whole cache lines; without that the second launch took twice as long. In group memory, the same point of all columns goes together: one column after another, separated by a power of 2, they collided in the same bank and 1 M points took a fifth longer. On Vulkan they request 32 KiB of group memory.
- **Attention with many queries on Vulkan** (`gpu/tiles.rs`): CUDA's `attend_tiles` kernel, in WGSL. The scores do not leave the group. Only on NVIDIA, with `d` a multiple of 16 up to 64 and 47 KiB of group memory; the rest stays with two matrix products and a softmax.
- **Winograd on CUDA, HIP and OpenCL:** 3x3 convolutions with stride 1, without groups or dilation, and their image gradient go through F(4x4, 3x3) ([times and precision](COMPARATIVA.md#3x3-convolutions-against-tf32)).
  - **When:** from 48 input channels and 64 blocks of 4x4 outputs across all images. On GPUs with their own memory, also with fewer blocks if the transformed kernels take up to 24 MiB. The thresholds come from an RTX 5060 Ti and a Radeon 880M; with other caches they may not be the best.
  - **Memory:** the image is transformed in parts of about 8 MiB, which fit in the GPU cache (3.3 ms instead of 4.3 with 128 channels of 512x512), or of 64 on integrated ones. The transformed kernels take 4 times the originals while the operation lasts.
  - **Integrated HIP, `f32`:** `native/miopen.rs` looks for `libMIOpen.so.1` in [the ROCm directory](#hip-a-single-rocm) (`FORJA_MIOPEN_LIB` sets the file). It only accepts deterministic Winograd without workspace memory. The first call per shape searches for the algorithm and may compile it. From 2²⁸ multiplications on it tries 3×3 with stride 1 with its two gradients, 5×5 with stride 1 forward and for the image gradient, and 7×7 with stride 2 with three input channels forward only. If the library is missing or does not offer that algorithm, it uses its own kernels; `FORJA_WINOGRAD=0` also disables this path.
  - **MIOpen searches for the split of the kernel gradient.** By default it uses as many workgroups as the GPU has units, 12 on the Radeon 880M; with 11, the 3×3 one with 2x320x64x64 drops from 4.65 to 4.3 ms. forja asks it to with `miopenSetTuningPolicy`, as PyTorch ends up doing with `benchmark`. It costs 1.2 to 1.9 s more the first time per shape, and is saved in `~/.config/miopen` for later processes. With a MIOpen that does not have that function the default split stays.
  - **Few input channels, by strips** (`strip_pass`, `conv_strips` in `native/conv.c`): 3×3 with stride 1 in groups of 4, 8 or 16 channels with as many outputs, with the image gradient, and 7×7 with stride 2 with three channels and a multiple of eight outputs. Each thread computes four rows of all the outputs of the group with a single chunk of the image in registers, without shared memory. With 32 groups of 8 (16x256x56x56), from 1.00 to 0.40 ms on CUDA, from 1.03 to 0.27 on OpenCL and from 4.3 to 1.65 on the Radeon 880M; PyTorch, 0.96 and 2.06. On GPUs with their own memory it is not used if the workgroups end up half empty (14x14 images). The kernel flip goes in separate kernels: choosing it at run time cost double.
  - **What changes in the values:** the error spreads over the block. A very small output next to very large ones loses digits, and an infinity or NaN in the image fills its 4x4 blocks with NaN, not only the windows that touch it. `FORJA_WINOGRAD=0` goes back to the direct product.
  - **More shapes** (`native/conv.c` and `native/conv.rs`): also with dilation, of one and three dimensions, with kernels of 2 or 3 per axis, and with stride 2 if the kernel is 4. The two gradients go the same way. With stride 2, even and odd pixels are different channels. The 3x3 with stride 2 is still a direct product: on the RTX it took 0.38 ms against 0.64.
- **Window average with borders in one pass:** the divisor is the product of a per-axis count, so it goes in the `resample` weights. Before, a second pass divided the whole image. With 3×3 with stride 1 and 16x64x224x224, before and now in ms: CUDA 2.21 and 1.11; OpenCL 2.25 and 1.13; Vulkan 2.19 and 1.15 on the RTX and 13.0 and 6.6 on the Radeon 880M; HIP 13.4 and 7.1; CPU 17.6 and 10.1. On HIP, computing eight outputs per thread, as with 2 reads per axis, was slower (9.6).
- **`resample`:** each output position sums a stretch of input positions with their weights, which are computed on the CPU. A weight of 0 reads nothing, so a NaN only reaches the outputs that use it. On GPU, up to 4 weights per axis, each thread computes 4 consecutive rows and reuses those they share. On integrated ones, with 1 or 2 weights and a result with width a multiple of 4 and even height, it produces two rows of four contiguous values (`resample_four`): upscaling by two drops from 19 to 15.5 ms on the Radeon 880M, where almost all the time is writing. `Tensor::resize_axes` upscales both axes at once; `Tensor::resize` is still for one.
- **Three dimensions without `convolution`** (CPU, Vulkan): the depth weights become more channels of a two-dimensional convolution. The image is copied once for each one, not for each window.
- **Winograd on CPU** (`src/backend/cpu_winograd.rs`): the same for 3x3 convolutions with stride 1, from 96 input and output channels and 64 blocks per image. The gradients are still direct.
  - **Speed against the direct one:** with one thread, 1.7 to 3.2 times faster from 256 channels and 1.2 to 1.7 with 96-192. With 10 threads and the machine busy (load 40-50), between 1.1 and 2.3. With 64 channels it wins with one thread and loses with ten.
  - **Split:** if there are block rows to spare, each thread does the three steps with its own, without waiting for the others. If not, the threads split each step, so as to read the transformed kernels only once.
  - **`FORJA_WINOGRAD=0`** also turns it off here, and what is said above about the values applies: error of about 2e-6 of the largest result, and an infinity or NaN spreads to its block.
- **Image gradient in a convolution:** it is a matrix product of the output gradient with the kernel flipped, without copying windows. With stride 2 there are four, one per pixel parity. With larger strides the windows overlap little: they are copied and summed.
- **Where they are:** the layer kernels of CUDA, HIP and OpenCL, in `native/layers.c`, which is compiled together with `kernels.c`; whatever launches them, in `native/layers.rs`. Those of WGSL, in `gpu/conv.rs` and `gpu/layers.rs`. The geometry of the convolutions is common to all: `planar.rs`.
- **`gated_delta`** (`Tensor::gated_delta`) is the linear attention of Gated DeltaNet and Qwen3.5. On GPU, each thread traverses the whole sequence with one column of the memory of one head, because the columns do not depend on each other. On CPU, one task per head.
- **`selective_scan`** (`Tensor::selective_scan`) is the scan of Mamba. On CPU, each thread takes 64 channels through the whole sequence, with their states in the first-level cache. On GPUs it is always the composition.
- **`attention`, `rms_norm`, `rope`, `swiglu`, `gated_delta`, `selective_scan`, `normalize_scaled`, `norm_rows`, `lstm_cell` and `lstm` have no gradients:** a tensor that requires them always uses the composition.
- **Threads on CPU:** matrix products with packed weights and attention use a thread pool of their own (`src/backend/threads.rs`), one per physical core, which stays alert for 200 µs after each loop. Waking up Rayon's cost a good part of each matrix product. `RAYON_NUM_THREADS` also limits it, and inside a Rayon pool chosen by the program that one is used. Each thread starts with its share of the tasks and then helps the others from the end of theirs. This way, a repeated matrix product with the same weights may find them still in its core's cache. Elementwise operations, type conversions and softmax stay on the Rayon threads, but with that same split (`threads::spread`): thread `i` always starts with stretch `i` of the tensor. With Rayon's split, what one operation left in a core's cache was read by another in the next one, and on a processor with two groups of cores that do not share cache (4 + 6 on this Zen 5) that means going to memory: summing 4 million values took 1.4 times longer, and softmax, 2. `f32` products of fewer than 2^20 multiplications, with weights that fit in the cache of one core, run on the calling thread: split, they gained a few microseconds and kept the others spinning. With that, and without checking the indices in parallel when there are few, the CartPole DQN takes 1.3 s of CPU instead of 5.3, in 1.28 s of wall time instead of 1.55 (4 threads, 2026-12-30).
- **Many small products that do not depend on each other** (`Device::at_once`), such as the experts of a token: each thread does a whole task, with its loops in series. Sharing each product of 3 µs among the threads made 4 threads perform like 1.4. If a task costs more than the share of each thread, they go in order, and also with gradients, while a profile runs and on the other devices. `nn::Moe` does not use it: `Module` does not require `Sync`.
- **Short functions on the CPU:** with fewer than 32,768 elements almost everything goes on one thread. Expensive functions (`gelu`, `tanh`, `exp`...), `softmax` and `layer_norm` use that thread pool from about 5 µs of work (`for_rows_worth`). The values do not change. Inside a Rayon pool, or if another thread is already using it, they go on one.

### Products on Vulkan and WebGPU with stored weights

`src/backend/gpu/few.rs` (up to 2 rows of activations, or 4 with `Q2_K` to `Q6_K` and the ternaries) and `src/backend/gpu/packed.rs` (more rows). The weights are never unpacked to `f32` first: with 16 rows or more, on the Radeon it took between 1.4 and 60 times longer.

- **With one row, reading the weights dominates.** Each thread takes all the values that come out of the same words, reads each scale once and multiplies by it after adding.
- **The tables (`IQ4_NL`, `IQ4_XS`, `MXFP4`) go in workgroup memory.** As a WGSL constant the product took between 4 and 6 times longer.
- **Unaligned words, without branches:** with an `if` the compiler does not see that two neighboring reads use the same word.
- **With many rows** the activations are traversed in stretches that fit in the GPU cache. Without that, on the Radeon 256 rows took 11 times longer than 64.
- **The result is exact in `f32`.** llama.cpp rounds the activations to `f16` or to 8 bits: that is why with many rows it is faster (cooperative matrices) and deviates between 2e-3 and 6e-3.

With TF32 on (`Device::set_tf32`) and from 9 rows, quantized weights go through the cooperative matrices (`src/backend/gpu/packed_units.rs`):

- **By default the weights are not copied to `f16`:** the subgroups of a workgroup together unpack into workgroup memory the ones they are going to use and split them among themselves.
- **On the RTX and with 32 rows or fewer, the product is split along `k`** and another kernel adds the parts. Without splitting there are too few groups to fill the GPU.
- **Measurements must use different chained layers and data that is not zero.** With a single repeated weight, which is already in the cache, the same kernel looked twice as fast. In an isolated test, the product of `flexible.comp` on the RTX took 0.17 ms with zero matrices and independent layers, and 0.25 with data and chained layers. Accumulators that are not written disappear at compile time, and with them their products.
- **`FORJA_VULKAN_PACKED_MIB`** gives each device, when it is opened, a budget in MiB to keep `f16` copies of the weights, which are used from 64 rows. The default is zero. A 4096 x 4096 matrix asks for 32 MiB on top of the quantized weights, and the first multiplication pays for the conversion.
- **With `VK_NV_cooperative_matrix2`** those copies go through `flexible.comp`, which adds stretches of 256 products in `f16` and the stretches in `f32`. The operands are divided until they are below 4, so a stretch does not overflow.
- **Compared with llama.cpp** on the RTX, what is missing is unpacking the quantized weights inside the `VK_NV_cooperative_matrix2` load itself, as it does. Measurements: [Vulkan on an RTX 5070 and a Radeon 860M](../operaciones/ggml-vulkan-tf32-5070-860m.md).

### Products on CPU with stored weights

`A W^T`, with the weights by rows, picks a path according to the type, the rows of `A` and the processor's instructions:

| Weights | Rows of `A` | With | How | File |
|---|---|---|---|---|
| `f32`, `f16`, `bf16` | up to 256 | AVX-512 | blocks of 4 rows of weights by 6 of `A`, without packing | `cpu_float.rs` |
| `f32`, `f16`, `bf16` | up to 32 | AVX2 | 1 row of weights by 4 of `A` | `cpu_float.rs` |
| quantized | up to 7 | AVX-512 with VNNI, VBMI and GFNI (Zen 4, Ice Lake) | 256 codes at a time | `cpu_wide_dots.rs` |
| quantized, except the lattices and `TQ1_0` | up to 7 | AVX-512 with VNNI, without VBMI or GFNI (Cascade Lake) | 256 codes at a time, unpacked with permutations and shifts | `cpu_wide_dots.rs`, `rows_older` |
| quantized | from 8 | AVX-512 VNNI | 8 unpacked rows of weights by 16 of `A` | `cpu_packed.rs` |
| quantized | any | AVX2 | 32 codes at a time | `cpu_packed.rs` |

In the other cases, and on ARM and WebAssembly, the floating-point ones go through `gemm` and the quantized ones through a loop without its own instructions.

With quantized weights, the CPU rounds the activations to 8 bits per group. It also does so when XDNA leaves it a small product. The scale preserves NaNs: a non-finite activation gives non-finite results in its row without changing the others (`what_is_not_finite_stays_in_its_row`).

- **With one row, unpacking the weights dominates:** `gf2p8affine` extracts a bit field in one step, and the lattices of `IQ2_XXS`, `IQ3_XXS` and `IQ3_S` are read from registers with `vpermi2b`, without one read per point. Those of `IQ2_XS`, `IQ2_S`, `IQ1_S` and `IQ1_M`, with numbers of 9 to 11 bits, are read from a table in memory.
- **Without VBMI or GFNI** the weights are requested 2 KiB before they are used: with one row, the processor did not fetch them early enough. Writing runs at 1.05 to 1.3 times llama.cpp on a Cascade Lake ([measurements](https://github.com/ajroas/inferllm-rs/blob/main/docs/RESULTADOS.md), in Spanish). **With VBMI and GFNI** too, for up to 7 rows: on a 4-core Xeon with AMX, with weights that come from memory, one row runs 1.3 to 2.1 times as fast and 4 rows 1.3 to 1.7; if they are already in the caches nothing changes beyond the noise. With 8 rows or more there is no request: unpacking gained 0 to 11 %. It has not been measured on a Zen 4. The `f16`, `bf16` and `f32` weights do, on every AVX-512.
- **`bf16` loses no precision:** ggml also rounds the activations to `bf16` to use AVX512-BF16, and its result deviates 2e-3 from the exact one. Here the activations stay in `f32`.
- **When touching `cpu_wide_dots.rs`:** no closures inside iterators (`for_each`, `map`): if they are compiled separately they lose the instruction set, and each one becomes a call (13 times slower).

## Random numbers

`Tensor::{randn, normal, uniform, bernoulli, categorical}`, `uniform_seeded`, `normal_seeded` and `nn::dropout` draw the numbers on the device, in a single kernel (`src/backend/random.rs`; on CUDA, `assets/cuda/random.ptx`). Element `i` depends on the seed and on `i`, nothing else.

- **Same bits on all devices** with the same seed, also in the normal: the logarithm, the square root, the sine and the cosine are written with additions, products and `fma`, which all of them round the same way. A driver that rounds `fma` twice would give other last digits: llvmpipe does, and that is why there the CPU computes them.
- **`Rng` gives only the seed:** each tensor spends one number of its own, whatever its size.
- **Change of December 2026:** a seed gives different numbers than in earlier versions, also in the initial weights of the layers and in dropout. A training resumed from an earlier checkpoint continues, but does not repeat the one that would have been done without stopping. Saved weights do not change.
- **`categorical`:** up to 8 classes per row, on the device: each class waits a random time, shorter the larger its weight, and the first one wins. With more, on the CPU. It reads the result to reject negative or non-finite weights.
- **`categorical`, how it is split:** on Vulkan, a group of 128 threads per row and a single pass, up to 65,535 rows. On CUDA, HIP and OpenCL, and on Vulkan with more rows, each row is cut into chunks of up to 1024 classes and their winners compete again. Neighboring chunks read neighboring classes: with one contiguous stretch for each, the cache of the Radeon 880M could not keep up and it took 10 times longer.
- **Vulkan on the RTX 5060 Ti versus CUDA:** filling 16.8 million values keeps the GPU busy 0.156 ms on both. Vulkan takes about 0.03 more in total, almost the same however long the operation lasts, so it weighs more in short ones (`f16`). **Most of it is wgpu's, not Vulkan's:** the same `relu` and its readback cost 4-5 µs more than on CUDA with direct Vulkan (1.01 times) and 22-23 with plain wgpu (1.06). wgpu spends about 5 µs recording and another 5 submitting, and splits each submission into 4 or 5 command buffers, which cost the GPU up to 10 µs. Recording the commands with `ash` inside the wgpu encoder (`as_hal_mut`) would leave it at 13-14 µs, and also submitting them with `ash` at 8; forja does not do it. Another way of waiting, removing the shader checks or the compute-only queue change nothing. That is why these kernels use groups of 128 threads (with 64 it was 0.19 ms) and a large kernel is launched as soon as it is requested if the GPU has nothing to do.
- **Weights smaller than 1.2e-38** count as 0 in `categorical`, because some GPUs take them as 0.
- **They are no good for cryptography.** The generator is the finalizer of MurmurHash3 over an arithmetic sequence; it passes TestU01's SmallCrush in 7 configurations. BigCrush has not been run.

## Second derivatives

```rust
let y = model.forward(&x);
let dx = y.sum().backward_graph()?.remove(&x).unwrap();   // a gradient that can be differentiated
let loss = &base_loss + &(&dx.square().sum() * 0.1);        // gradient penalty
let grads = loss.backward();
```

- **`forja::functional`** gives `jacobian`, `hessian` and `jvp` of a function. The first two do one backward pass per element.
- **`Tensor::on_gradient`** notifies with the gradient of a tensor and allows changing it.
- **It returns an error, with the name of the operation and before computing anything,** in CTC, RNN-T and custom operations (`CustomOp`) that are not declared fit with `differentiable_twice`. Also where the derivative does not exist: `svd` and `eigh` with two equal values.
- **Differences from `backward`:** the last digits, because it is computed with formulas and not with a kernel; ties in `max_pool`, where here all the gradient goes to the first one, as in PyTorch; and binary cross-entropy with a probability of exactly 0 or 1 that is right, whose gradient is 0, also as in PyTorch.
- **With an infinity in the input** of `softmax`, on Vulkan the whole row of the gradient is NaN, as in PyTorch.
- **Memory:** it uses more than `backward`, because it keeps the intermediate steps of the gradients. In recurrent layers, the gates of all the steps.

## Fourier transforms

`src/backend/fft.rs` generates one kernel per pass and factor, in Rust, WGSL and C (`assets/cuda/fft.ptx` for CUDA).

- **Lengths with prime factors up to 13:** Stockham FFT. A real signal of even length uses a complex one of half the size.
- **Other lengths:** up to 64, product with the matrix of sines; above that, Bluestein's algorithm, which does a convolution with good lengths.
- **On the CPU, one signal at a time** (`fft/alone.rs`), from 256 points to 4096: as a matrix, first its columns and then its rows, without leaving the L1 cache. Before, 16 signals went together, and with 1024 points their two 128 KiB buffers did not fit. Prime lengths that turn into one of these go the same way.
- **No calls inside a pass:** a `map` or a `zip` in a function with `#[target_feature]` can remain as a call, with the registers going through memory. Removing them doubled the speed in the `quick` profile. They can be seen with `objdump -d` by searching for `call`.
- **WebGL:** does not have these kernels. It uses the matrix, with `O(n²)` cost, up to 1024, and computes longer lengths on the CPU.
- **`istft` in a browser** does not check that the window covers all the samples, because it would have to read from the GPU: where it does not reach, infinities or NaN come out. Elsewhere it does `panic!`.

## Linear algebra

Where each thing is computed in `f32`. What is not in the table, `f64` and the gradients go on the CPU (`src/tensor/dense.rs`, `bidiagonal.rs`), and the result returns to the device.

| | One large matrix | Many small ones |
|---|---|---|
| **CUDA** | `cholesky`, `lu`, `solve`, `inverse`, `det` and `qr` from order 128, with own kernels; `svd`, with cuSOLVER | with the own kernel, `cholesky`, `lu`, `solve`, `det` and `inverse` of order 8 to 64 and `svd` up to 32x32; from 65 to 127, with cuBLAS or cuSOLVER |
| **RTX through Vulkan or OpenCL** | `cholesky`, `lu`, `solve`, `inverse`, `det` and `qr` from order 128 | `cholesky`, `lu`, `solve`, `inverse` and `det` of order 8 to 64, and `svd` up to 32x32 |
| **GPU that shares memory with the CPU** | on the CPU, which is faster | same as the previous row |

- **First call on CUDA:** NVRTC compiles the kernels for a large matrix, 1.3 s for `solve` of 1024 and 0.16 for `cholesky`. Afterwards they stay on disk (`~/.cache/forja`) and the first call of each program takes 4 to 6 ms.
- **Own kernel for batches** (`src/tensor/small.rs`): each thread keeps a row in its registers and each group carries 8 matrices (4 from order 33). One kernel is generated per operation and number of columns (in steps of four), so the first use of each size compiles. In `svd`, from 8 matrices on, each thread carries a column and rotates it with another's (one-sided Jacobi).
- **One large matrix** (`src/backend/factor.rs`, `src/tensor/blocked.rs`): on the RTX, through CUDA, Vulkan and OpenCL, `cholesky`, `lu`, `solve`, `inverse`, `det` and `qr` (square matrices only) are done entirely on the GPU from order 128 (Cholesky up to 19200, the others up to 8192). The kernels are written once in C and translated to WGSL. Cholesky, and the back substitution of `solve` with up to 4 columns, are a single launch whose groups wait for the blocks they need; no API guarantees that this makes progress, so the wait has an end and then the CPU does it. A zero or non-finite pivot also goes to the CPU, and in `qr` a diagonal of `r` smaller than 1e-12 or larger than 1e18, because the squares go out of `f32`. On the other GPUs without a library, and where subgroups or `@coherent` are missing, the CPU factorizes.
- **If a pivot is 0 or is not finite,** it is repeated on the CPU, which says which matrix fails. From a batch of `svd` only the matrices with an empty column or a singular value 1e10 times smaller than the first one go to the CPU.
- **Precision of batched `svd` on GPU:** it is computed in `f32`, as in PyTorch; on the CPU, small matrices are computed in `f64`. With 256 random matrices of up to 32x32, the vectors deviate at most 1.3e-6 from being orthogonal.
- **cuSOLVER on CUDA** remains for the `svd` of a large matrix and as a fallback: cards older than Turing, machines without NVRTC and orders larger than those above. `FORJA_CUSOLVER_LIB` chooses the library; its dependencies have to be in `LD_LIBRARY_PATH`.
- **Performance with a busy CPU:** what goes on the CPU uses all the threads and can take five times longer if other programs load it.

Timings in [COMPARATIVA.md](COMPARATIVA.md#linear-algebra).

A matrix that does not meet what is required (singular in `solve`, not positive definite in `cholesky`) gives `Error::Numeric`.

## Half precision and TF32

**Tensors in `f16` or `bf16`.** Products and convolutions between them are computed in that type, without asking for anything, where the device is faster that way. The addition is in `f32` and the result comes out in the type of the operands. `Device::half_products` says whether it is, and `Setup::describe` writes it.

**`autocast(DType::F16, || ...)`** does the same with tensors in `f32`: it rounds to `f16` (or `bf16`) the operands of products, convolutions and attention, and returns `f32`. Normalizations, sums and softmax stay in `f32`, so the model does not change.

**TF32** rounds to 10 bits of mantissa the `f32` operands of large products and convolutions, and adds in `f32`. It is turned on per device with `Device::set_tf32(true)` or with `--dtype tf32` in the programs that use `Setup`.

- **Off by default,** in matrices and in convolutions. PyTorch has it off in matrices and on in convolutions (`torch.backends.cudnn.allow_tf32`).
- **Precision:** each product keeps about 3 digits instead of 7. `tests/half.rs` allows an error of 2.5 · 2⁻¹¹ of the sum of the absolute values in matrices, and of 3 · 2⁻¹¹ in convolutions.
- **It applies to the whole program,** because there is a single device per id. That is why a `forja-remote` client cannot turn it on.

| Device | With what | `f16`, `bf16` | TF32 |
|---|---|---|---|
| CUDA | cuBLAS (products) and cuDNN (convolutions and gradients) | ✅ | ✅ |
| HIP | rocBLAS or own kernels on RDNA 3: products and forward convolutions without groups ([which](#f16-convolutions-on-hip)); MIOpen in two-axis convolutions | ✅ | |
| CPU with AVX512-BF16 | `vdpbf16ps` (`cpu_brain.rs`): products, and forward stride-1 convolutions without groups, of tensors that are already `bf16` | only `bf16` | |
| Vulkan | cooperative matrices (`VK_KHR_cooperative_matrix`): products, and forward convolutions without groups ([which](#convolutions-on-vulkans-matrix-units)) | ✅ | ✅ |
| OpenCL on NVIDIA (Ampere or later), and CUDA without cuBLAS | own kernels (`native/units.c`): products, and forward convolutions without groups | ✅ | ✅ |
| The others | computed in `f32` | | |

- **Libraries:** they are loaded on first use and none is mandatory. They are looked for in `FORJA_CUBLAS_LIB`, `FORJA_CUDNN_LIB` and `FORJA_ROCBLAS_LIB`, in the system path and in the CUDA or ROCm folder. Without them the forja-rs kernels are used.
- **Own kernels for the *tensor cores*:** `native/units.c` uses the `mma.sync` instruction written in assembly, which NVRTC and NVIDIA's OpenCL compiler accept. The PTX is embedded (`assets/cuda/units.ptx`, for `compute_80`; `build_units_ptx` regenerates it), because without cuBLAS there is almost never NVRTC.
  - **How it multiplies:** a *warp* of 32 threads does a 64x64 tile and reads the operands where they are, 16 bytes per thread, without copying them and without shared memory. It requests the next values before using the ones it has. The reads carry no condition: with it, convolutions took up to 20% longer.
  - **Speed** (OpenCL, RTX 5060 Ti, indicative measurement; in ms, before / now / PyTorch with cuBLAS): `f16` 1024, 0.109 / 0.066 / 0.061; 2048, 0.497 / 0.423 / 0.367; linear 16x1024 to 4096, 3.63 / 2.94 / 2.83. cuBLAS goes first if it is there.
  - **Convolutions** (`native/units_conv.c`): the image is copied once with the channels of each position together, and the windows are read from there without copying them. Only the positions that some window reads are copied. Stride-1 1x1 ones copy nothing. If there are few tiles, the inner axis is cut into parts that are added afterwards, so as not to leave the GPU idle. It is used without cuDNN, from 32 filters. On OpenCL (RTX 5060 Ti, ms, before / now / PyTorch with TF32 or in `f16`): stride 2 of 2x320x64x64, 0.372 / 0.255 / 0.227; in `f16`, 0.206 / 0.145 / 0.132; 1x1 of 16x256x56x56, 1.02 / 0.60 / 0.99; in `f16`, 0.548 / 0.334 / 0.702; 5x5 of 8x64x128x128, 1.41 / 1.34 / 1.52. With 3 channels or fewer and wide kernels (5x5, 7x7), each site of the copy holds the values that a window reads from a line: the 3-channel 7x7 drops from 1.08 to 0.72 ms on CUDA (PyTorch, 0.89), and that is why with 3 channels and 48 filters or more it goes ahead of cuDNN. In `f16` and `bf16`, with more than 256 channels or filters, the stride-1 3x3 goes through Winograd in `f32`; on CUDA with cuBLAS, the other kernels of 2 to 9 positions copy the windows. The kernel is compiled for each shape, so on CUDA NVRTC is needed.
  - **`FORJA_OWN_PRODUCTS=1`** chooses them even if there is a library, to test or measure them.
- **HIP without rocBLAS:** if the driver identifies the architecture as `gfx11` (tested on the Radeon 880M), `native/wave.c` uses WMMA with `f32` addition from 128 rows and columns and with an inner axis that is a multiple of 16. For the other sizes, `native/units.c` adds pairs of products. The same distribution is not used on RDNA 4: the operand format changed. On HIP `set_tf32(true)` returns `false` even when forcing the own kernels, and `f32` stays exact.
- **HIP with MIOpen, `f16` and `bf16`:** from 2²⁸ products and with two axes, MIOpen tries its algorithms the first time it sees a shape and the fastest one is used. Its Winograd in `f16` rounds internally: it deviates up to 5e-4 of the sum of magnitudes, and the other paths 3e-7. PyTorch always uses it; forja-rs, only after `set_tf32(true)`. On the Radeon 880M (ms, indicative measurement, exact / with `set_tf32` / tuned PyTorch): 3x3 2x320, 2.34 / 1.06-1.25 / 1.13; 3x3 1x512, 13.3 / 7.7-8.2 / 8.09; 7x7, 3.59 / 2.1-2.3 / 2.39. Deterministic mode is not requested from it, since it discards its fastest kernels: `tests/half.rs` checks that 20 repetitions give the same bits. **The version matters:** the dilated 8x256 one takes 6.1-6.9 ms with MIOpen from ROCm 7.14 and 5.3-5.8 with the 7.13 that PyTorch ships (PyTorch, 5.4); the 1x1, 1.70-1.84 and 1.63-1.67 (PyTorch, 1.6).
- **CPU, `bf16`:** against PyTorch, taking turns: matrices of 1024, 1.49 ms versus 1.53; of 2048, 10.7 versus 12.5; 3x3 2x320, 9.5 versus 10.5. `half_products(BF16)` is still `false`, so `autocast` does not change. Numbers smaller than 1.2e-38 count as zero.
- **Exact `f32` on CUDA:** large products with an inner axis of 128 or more go through cuBLAS, except batches of several matrices with 2^19 result values or more and at least 128 columns, in which the forja-rs kernels win. In convolutions the forja-rs kernels almost always win; cuDNN does the forward ones with one channel per group on two axes. With TF32 and in half precision it is the other way around: cuDNN does all of them except the ones with kernel 3 in which Winograd wins (TF32) and some gradients. Transposed ones in `f32` follow the same rule.
- **TF32 without cuDNN** (`native/cost.rs`): the time each path takes is estimated and the *tensor cores* are only used if they win by a margin; otherwise, the convolution goes in exact `f32`. In 1037 shapes (kernels of 1 to 7, stride 1 and 2, from 16 to 512 channels, from 1 to 32 images; RTX 5060 Ti), turning TF32 on takes on average 0.77 times what exact takes on OpenCL and 0.78 on CUDA. No row comes out more than 5% slower repeatedly; those under 40 µs vary up to 20% between two measurements of the same thing. Before, 467 and 465 were, the worst 16 times.
  - **The margin leaves out some that would win:** the stride-2 1x1 of 8x512x128x128 takes 1.48 ms, and 1.27 through the *tensor cores*.
  - **The numbers are from an RTX 5060 Ti.** On other cards they are adjusted by the number of cores, untested.
  - **With cuDNN** its convolutions are still used, except when the own estimate is less than half: 0.97 times the previous time on average.
- **A cuDNN engine rejected in `f16`:** number 47 writes 0 where minus infinity should be, also when the sum does not fit in `f16`. It happens in 9.28.1 and in 9.29.0, in 145 of 780 shapes tested, all with few channels; in `bf16`, in none. forja-rs does not use it in `f16`. PyTorch 2.16 does, and in those 145 shapes it also gives 0.
- **cuDNN's Winograd, rejected in TF32:** with small integers it was off by up to 0.29, where the other engines give the exact value. It was also slower in the two shapes out of 230 in which cuDNN proposed it, both 5x5 with few channels: 35 µs versus 20 and 53 versus 16 (9.28.1, RTX 5060 Ti).
- **The cuDNN version matters:** in the `f16` 3x3 of 2x320x64x64, 9.29.0 chooses an engine of 347 µs and 9.28.1, the one PyTorch 2.16 ships, one of 320. forja-rs takes 0.390 ms with the former and 0.364 with the latter; PyTorch, 0.364 (RTX 5060 Ti, three alternating rounds).
- **Always the same bits:** cuDNN has engines that can give different ones on each run. forja-rs does not use them, because a resumed training has to match an uninterrupted one. PyTorch does use them, and that is why some gradients in `f32` with stride greater than 1 are slower here.
- **Vulkan:** 16x16 tiles with `f16` operands and `f32` addition are needed. Tested on an RTX 5060 Ti and on a Radeon 880M. The values of `bf16` and `f32` do not fit in `f16`, so each row and each column is divided by a power of two and the result is multiplied by it.
- **Small results with a long inner axis** (`native/long_product.{c,rs}`: up to 32x32, from 4096): only reading memory counts. 32x65536x32 in exact `f32` drops from 0.077 to 0.040 ms on OpenCL and from 0.055 to 0.039 on CUDA (RTX 5060 Ti). On an integrated GPU, only up to 2²¹ values: with more, the Radeon 880M was slower.
- **Exact `f32` on Vulkan and WebGPU:** `src/backend/gpu/product.rs`. Each group copies into its shared memory a block of each matrix and reuses it, like the CUDA and HIP kernel. The block shapes come from sweeps on the two cards.
- **`f16` or `bf16`:** `f16` is more precise and overflows above 65504; `bf16` has the range of `f32` and 8 bits of precision.
- **Quantized weights:** with few rows they are read packed, as always; with many they are unpacked in the `autocast` type.

### Convolutions on Vulkan's matrix units

There are three paths:

| Path | When | How |
|---|---|---|
| By pixels (`gpu/pixels.rs`), only `f16` | RTX: from 2048 values per filter, the 1x1 ones and the first layers with few channels. Radeon: see below | first stores the image with the channels of each pixel together and loads 16 consecutive windows straight into the units |
| Direct (`gpu/implicit.rs`) | RTX: the others. Radeon: kernels of more than 9 positions or with dilation | each group brings into its shared memory the windows it needs, 16 depth values at a time, and multiplies them |
| With copy (`gpu/units.rs`) | Radeon: the other kernels | writes all the windows to a buffer and does a matrix product |

- **The weights are reordered** by kernel position. With channels that are multiples of 16, each step computes a single position instead of 16.
- **Radeon (integrated), `f16`:** `src/backend/gpu/pixels.rs` first stores the image with the channels of each pixel together, and 16 consecutive windows are loaded straight into the matrix units. It is used with channels that are multiples of 16 and lines that fill the tiles at least 7/8. The 1x1 ones without padding read the image as it is. The groups go through all the filters over a 256 KiB band of the image before moving to the next one; without bands, each row of groups brings it from memory again. On the 880M (ms, best of 5 alternating rounds / best PyTorch): 3x3 2x320, 1.82 / 1.13; 3x3 1x512, 11.2 / 8.09; stride 2, 0.86 / 0.73; 1x1, 2.00 / 1.64; dilated, 4.86 / 5.52; conv1d, 5.31 / 8.67; conv3d, 5.21 / 5.29.
- **Few channels and large kernels on the Radeon** (the first layer of an image network): `units_lines` stores together the values that each window reads from a line, which are shared by the windows above and below. 7x7 with 3 channels, from 5.65 to 2.74 ms (PyTorch, 2.89 by default and 2.39 tuned).
- **On the RTX, by pixels:** the group requests the next tiles before multiplying the ones it has, if the filter has 512 values or more. It does not use bands: from 256 KiB up they were the same or worse. In ms, before / now / PyTorch on CUDA: 7x7, 0.68 / 0.56 / 0.89; stride 2, 0.193 / 0.175 / 0.132; 1x512, 2.19 / 1.95 / 1.82.
- **3x3 of `f16` and `bf16` with `set_tf32`, through Winograd** (`gpu/rough.rs`): 4x4 values of the image give 2x2 of the result, and the transformed values are rounded to `f16` to multiply them on the matrix units. Only with stride 1, padding 1, channels that are multiples of 16 and width a multiple of 16; on the Radeon, only `bf16`, because in `f16` it takes longer than the path by pixels. In ms, without `set_tf32` / with it / PyTorch: on the RTX, `f16` 2x320 0.48 / 0.33 / 0.36, 1x512 1.93 / 1.36 / 1.82 and `bf16` 2x320 0.55 / 0.34 / 0.36; on the Radeon, `bf16` 3.8 / 2.4 / 2.0.
  - **Precision:** with normal data it deviates up to 2e-4 of the sum of magnitudes in `f16`, like MIOpen. If almost all the magnitude is in a single channel, up to 6e-3 (MIOpen, 7e-3). **cuDNN, which is what PyTorch uses on the RTX, does not lose this:** 5e-4 in the same case. That is why it is not used without asking for it. An infinity in the image gives NaN also in the neighbors of its tile.
  - **Rejected:** with 6x6-to-4x4 tiles it is even faster (RTX, 0.25 and 0.90 ms; Radeon, 1x512, 6.2 versus 10.7), but in that case it is wrong by up to 4%, and with 64 channels it goes beyond what TF32 promises.
- **`f16` products on the RTX:** if the second matrix exceeds 16 MB and the first has no more than 1024 rows, it is read where it is. Copying it into tiles pushed it out of the cache: 128x2880 by 4096 drops from 0.24 to 0.12 ms.
- **Products on the Radeon:** also by bands, of 1 MiB of the second matrix: the `f16` linear of 16x1024 to 4096 drops from 36.7 to 18.6 ms (PyTorch, 26.1).
- **`bf16` and TF32** read the image one more time per position, to find the scale of each window. With fewer than 16 channels they stay in `f32`; so do the stride-1 3x3 ones without dilation: in TF32 with up to 320 channels, and on the Radeon with any.
- **The Radeon rounds when adding:** its units give 4.8e-7 where the exact sum is 0.

### Where the time goes in what still trails PyTorch

Time of the main kernel alone, without copies or submission, against the whole operation (27-12-2026, `bench_quiet.py --final --all`, `quick` profile, `forja::profile`, ms). **If the kernel alone already exceeds PyTorch, removing copies is not enough.**

| Row | Device | Kernel | Whole | PyTorch | What is missing |
|---|---|---|---|---|---|
| matmul `f16` 1024 | Vulkan RTX | 0.075 | 0.101 | 0.061 | the kernel |
| matmul `f16` 2048 | Vulkan RTX / OpenCL | 0.387 / 0.416 | 0.482 / 0.422 | 0.367 | the kernel; on Vulkan, also copies and submission |
| matmul `bf16` 2048 | Vulkan RTX / OpenCL | 0.390 / 0.420 | 0.522 / 0.426 | 0.360 | the kernel; on Vulkan, also the scales |
| 3x3 `f16` 2x320, exact | Vulkan RTX | 0.428 | 0.479 | 0.364 | the kernel; with `set_tf32`, 0.33 through Winograd |
| 3x3 `f16` 2x320, stride 2 | Vulkan RTX / OpenCL | 0.123 / 0.146 | 0.180 / 0.204 | 0.132 | copies and submission / the kernel |
| conv3d `f16` | Vulkan RTX | 0.942 | 0.968 | 0.794 | the kernel |
| 32x65536x32 `f32` | Vulkan RTX | 0.039 | 0.072 | 0.038 (TF32) | the submission of three kernels |
| 3x3 `f16` 2x320 | Vulkan 880M | 1.77 | 1.77 | 1.02 | Winograd in `f16` (MIOpen), which uses 2x3 tiles; with 2x2 tiles, 2.67 |
| 3x3 `f16` 1x512 | Vulkan 880M | 10.2 | 10.7 | 6.73 | the same; with 2x2 tiles, 10.7 |
| 1x1 `f16` | Vulkan 880M | 2.08 | 2.13 | 1.61 | the kernel |
| 7x7 `f16` | Vulkan 880M | 1.66 | 2.72 | 1.84 | 1.02 from copying the image by lines |
| matmul `bf16` 1024 / 2048 | Vulkan 880M | 0.325 / 2.37 | 0.591 / 3.15 | 0.406 / 2.14 | scales and copies / also the kernel |

- **`bf16` on Vulkan is native on the RTX since 27-12-2026** (see [below](#whole-group-matrices-in-vulkan)). On the Radeon it goes through `f16` with scales: Mesa 25.2 does not offer `VK_KHR_shader_bfloat16`.
- **They are not hardware limits,** the rows where the kernel is missing on OpenCL and on Vulkan on the RTX: cuBLAS and cuDNN run faster on the same card. Tried so far: 1 to 8 subgroups per group, reading the matrices in place, 17 block shapes, loading ahead and stripes.

### Whole-group matrices in Vulkan

`f16` and `bf16` on NVIDIA cards with `VK_NV_cooperative_matrix2` (`src/backend/gpu/flexible.rs`). The cooperative matrix spans the whole group of 256 threads, and the driver reads the operands in place and splits them. Before, they were copied into 16x16 tiles.

- **wgpu 31 does not know that extension or `VK_KHR_shader_bfloat16`.** The device is opened with them through `wgpu-hal` (`open_with_callback`), and the shaders are already compiled SPIR-V, in `assets/vulkan`. If the driver does not have them, everything still goes through the 16x16 units.
- **After editing `flexible.comp` or `flexible_conv.comp`:** `FORJA_GLSLANG=/path/glslang cargo test build_flexible_spirv -- --ignored`, with glslang 16 or later. The test `embedded_flexible_spirv_is_current` warns if it is missing.
- **Convolutions:** the image and the filters are copied with the channels of each position together. The 1x1 ones are a matrix product, without copies. The number of channels is a shader constant, because when read from the parameters the kernel takes four times longer. So each number of channels compiles a kernel: about 0.25 s the first time, and then it comes from the cache.
- **Two lines of windows per group**, of 32 each, with 128 threads: they share the reading of the filters. Out of 75 shapes tried it is the fastest in four 2D convolutions.
- **The sides of the matrices must be multiples of what the card admits** (32x16 with 128 threads and 32x32 with 256, on the RTX 5060 Ti). With others there is no error at all: the kernel seems almost twice as fast and gives wrong numbers. When trying a new shape you must compare the values, not only the time.
- **Read positions, without conditions:** choosing the second line with a `?:` cost 10% in the 3x3 of 1x512x128x128.
- **Rounding:** each result is rounded once, to nearest even, also if it ends up as infinity or a subnormal number (`products_round_once`).

**Vulkan buffers now start at multiples of 64 bytes on NVIDIA.** wgpu places them at multiples of 16, and a 48-byte buffer threw all the following ones off the cache lines: products took between 3 and 15% longer, depending on the order of the allocations. `Gpu::storage` also declares the `UNIFORM` usage, with which the driver requires 64, and all sizes are multiples of 256.

### Launching on Vulkan without the wgpu encoder

On Linux and Windows, `gpu:N` records and submits its kernels itself (`src/backend/gpu/direct.rs`). wgpu still opens the device and allocates the memory.

- **Why:** each wait cost about 20 µs extra. Measured on the RTX 5060 Ti with the same `f16` 1024 kernel, from start to end: 0.065 ms with plain Vulkan and 0.088 with wgpu.
- **To compare:** `FORJA_DIRECT=0` goes back to the wgpu encoder in the same program.
- **Who stays on wgpu:** the devices from `Gpu::from_wgpu`, which share buffers with the program, browsers, macOS, Android and cards without Vulkan 1.3 or without `VK_KHR_push_descriptor`.
- **Rule when touching it:** no buffer that a kernel writes may later go through the wgpu encoder. wgpu does not see those writes and would clear the buffer before its first use.
- **The barriers** come from what each shader declares that it reads and writes. A binding that is only read must be declared `read`, or it will cost an extra barrier.
- **The Khronos validation layer is no use for checking them:** 1.3.275, with synchronization validation enabled, said nothing when a barrier was removed on purpose. The tests did: 13 of 16 failed in `decoder` and 22 of 30 in `half`.

### Compiling for DX12 without the wgpu compiler

On Windows, `gpu:N` through DX12 translates its kernels with naga and compiles them itself (`src/backend/gpu/strict.rs`). wgpu receives the finished code.

- **Why:** wgpu does not let you ask for IEEE arithmetic, neither from FXC nor from DXC. Without it the compiler reorders sums and forgets NaN and -0, and 28 tests failed on a Radeon 860M and 22 on an RTX 5070 Laptop.
- **Compiler:** `d3dcompiler_47.dll`, which ships with Windows. A `dxcompiler.dll` in the `PATH` changes nothing.
- **Variable indices:** FXC reads `v[i]` of a `float` vector as a dot product, and a neighboring NaN contaminates it. `exact` reads the bits instead.
- **`fma` may round twice on DX12.** The random numbers, which promise the same bits everywhere, and the variance of `paired.rs` use `fused`. On an NVIDIA it is its `mad` with standalone numbers whose value the driver does not know; on the others, an exact software version. Each gives 0 failures out of 8 million on its card, and the software version fails on the NVIDIA about 250 times per million polynomials.
- **Quotients:** the last bit is corrected with integers, without `fma`.
- **`F16` on the Radeon:** the driver merges `f16tof32` with the product that follows and turns -0 into 0. Outside NVIDIA, `half_value` reads it with integers.
- **Derivative of `gelu` with tanh:** `1 + tanh` near -1 keeps only the last digits, and the Radeon rounds them differently in each kernel. On DX12 it comes from `e^(-2u)` (`REST_OF_TANH`).
- **Who stays on the wgpu compiler:** the devices from `Gpu::from_wgpu` opened without `PASSTHROUGH_SHADERS`.
- **The first run is slow:** FXC takes seconds on large kernels. Later ones read `FORJA_CACHE_DIR`.

### `f16` convolutions on HIP

The number of filters decides, because the copy of a window is amortized by multiplying it by all of them. Sweep on a Radeon 880M, forward pass and without groups:

| Path | When | How |
|---|---|---|
| WMMA (`native/wave_conv.c`) | RDNA 3, 3x3x3 of stride and dilation 1, 64 or 128 filters and at least 64 channels in multiples of 16, from 2²⁰ products | groups the channels of each pixel and reads from there the fragments of 16 values, without writing the windows |
| Direct (`native/implicit.rs`) | 8 to 128 filters, with a kernel of more than one element, except 3x3x3 of stride and dilation 1 with more than 48 channels | each group brings its windows into shared memory and multiplies them with the AMD instruction that adds two `f16` products in `f32` |
| With copy (`native/half.rs`) | more than 128 filters, or kernels of up to 9 positions that do not go through the direct path | writes the windows and rocBLAS or the in-house kernel multiplies them; in 1x1 without stride or padding there is no need to copy |
| In `f32` | everything else, including 3x3x3 of stride 1 with more than 48 channels if it does not fit WMMA | the usual kernels |

`bf16` uses the same paths except the direct one of `implicit.rs`.

Freed memory is kept for reuse. On CUDA and HIP tensors are cut from segments (2 MiB for those up to 1 MiB, 64 MiB for those up to 8 MiB, and one of their own for larger ones), and when released they merge with their free neighbors, so the gap serves any size (`src/backend/native/pool.rs`). Before, a buffer only served another of its size, and SD Turbo in `f32` took 10.1 GB instead of 6.7. `Device::release_memory` returns the segments without any live tensor: `MemoryUsage::idle` may not reach 0. On OpenCL a buffer cannot be split and still serves only its size. The limit of what is kept is, on CUDA, HIP and OpenCL, twice the maximum that the program ever used at once; on Vulkan, up to that maximum (before, 512 MiB on all, which is still the minimum): each `cuMemFree` waits for the GPU, and SD Turbo in `bf16` spent 3.0 of every 5.9 s that way. In exchange, the process does not return that memory to other programs until it ends or runs short. On Vulkan, a released buffer stays occupied until the queued work that uses it finishes, and meanwhile others are created: SD Turbo went past 14 GB that way, and now stays around 4.4. If even so more than 512 MiB are released, forja-rs waits for the GPU before asking for another. In browsers, which cannot wait, at most 512 MiB are kept.

## A model on several devices

For inference (for training, see [below](#training-on-several-devices)). You can cut a model written in Rust, cut an ONNX graph or give each network its own device, and all of it combines:

| `--device` | What it does |
|---|---|
| `cuda:0+cpu` | Fills the GPU from the end of the model and leaves what does not fit on the CPU, even if it does not fit in RAM either, when the weights are mapped (see [`Pager`](#weights-that-do-not-fit-in-ram)) |
| `20@cuda:0+cpu` | The last 20 blocks and the output on the GPU, like `-ngl 21` in llama.cpp (which counts the output) |
| `8@cuda:0+4@gpu:1+cpu` | As many as needed, of any type |
| `auto` | Measures the blocks on each GPU and on the CPU, and chooses |
| `cuda:0,text=xdna,vae=hip:0` | Each network of the program on its device |

**Cutting a model by blocks: `Setup::place`.** The program says what the weights of each block are called (`placement::Blocks`), and from then on `Weights` reads each tensor directly to its device. The model only has to call `x.to_device(..)` before each block, which costs nothing if the device does not change: there are copies only at the boundaries.

- **Memory:** it counts the weights in the type they are loaded in, what the program declares per block (the cache) and 512 MiB for computing, against `Device::free_memory`, which respects `Device::limit_memory`. The devices that use system memory (CPU, NPU and integrated GPUs) share it, and it is counted once.
- **Tied weights:** a table that is also the output matrix is copied to both devices only if the model ends up cut.
- **Without known memory** (Metal, DX12) you must write the number of blocks.
- **`auto`** loads the first block on each device, measures how long it takes and what it costs to move the state there and back, and chooses the fastest split among those that fit. If the whole model fits on one, it cuts it only if it expects to gain more than 5%. It does not try the NPUs, and uses each card through a single API. `Placement::measured` returns the times.

**Cutting an ONNX model: `Session::split`** (or `Setup::session`, with whatever `--device` says). A graph has no named blocks, so forja-rs looks for them (`src/graph/split.rs`):

```rust
let g = Graph::load_onnx("model.onnx")?.specialize(&[&[1, 3, 224, 224]])?.optimized();
let s = Session::split(&g, &Devices::parse("20@cuda:0+cpu")?)?; // s.parts() says what goes where
```

- **What a block is:** consecutive nodes with up to 1/32 of the weights, or a single one if it weighs more, cut where the fewest bytes cross. `20@` counts these blocks. `Graph::blocks` lists them with their weights and what crosses, and so does `examples/onnx_model --blocks`. BERT comes out as 38 and resnet18 as 13. They change if the graph is optimized.
- **Where it is not cut:** where a sequence or a value of a size unknown until run time crosses. A graph without weights is a single block.
- **Memory:** it counts the weights (those shared by several blocks, once per device), three times the values alive at once and 64 MiB. It adds 1 GiB if there are values of unknown size: FasterRCNN reserves 448 MiB in one go for its regions. So a small detector may go to the CPU even if it fits on the GPU; with `N@` the user decides.
- **`auto`** measures each block and the whole model on each device, with made-up inputs. It tries leaving the end or the beginning on the fast GPU, because in a convolutional network the weights are at the end and the computation at the beginning. If the model fits on one device, it cuts it only when the split, already assembled and measured, gains more than 5%. It takes between 1 and 25 s to prepare with the models below. If the graph does not run with those inputs (it asks for sequences), it fills the devices in order of speed. `Session::measured` returns the times.
- **Outputs:** on the device of the last part.
- **8 bits:** the CPU fuses integer operations and the GPUs do not, so a split QDQ model gives values between those of one and the other. In `mobilenetv2-12-qdq` the CPU alone already deviates by 1.9 (out of 14.7) from the unoptimized reference, and so does the split one.

**Different networks at once: `Setup::part` and `parallel::stage`.** `stage` runs each network in its own thread and passes the results in order: while the second works on one item, the first prepares the next. With a single item there is nothing to overlap. A network that cannot be cut asks for `Setup::whole`, which rejects `cuda:0+cpu`.

**A table that stays on the CPU: `Blocks::host`.** The weights used before the blocks of which each step takes a few rows, such as Gemma 4's embeddings of each layer. They do not count in the memory of any device, and the program reads them with `Weights::tensor_on`.

**A part of each block on the CPU: `Blocks::apart`.** The weights that it points at (in a model of experts, the experts) compute on the CPU, from their file, and the rest of the block stays on the GPU. You say in how many blocks, the first ones. With `None` and `cuda:0+cpu`, only as many leave as needed for the rest to fit on the GPU, and if it does not fit even then, whole blocks go to the CPU too. With `auto` the number has to be given. Tested with a software Vulkan (llvmpipe): the results are the same, but the speed on a real GPU has not been measured.

**When it pays.** To fit a model that does not fit, whenever the alternative is the CPU alone. If it fits on the fast GPU, cutting it makes it slower: the blocks run one after another and the slow device sets the pace. [Timings](COMPARATIVA.md#a-split-model).

## Measuring links and choosing the split

To know what holds a split model back and where to cut it. It works for the devices of this machine and for those of others, with `forja-remote`.

| Piece | What it gives |
|---|---|
| `links::Link`, `links::Links` | Latency and bandwidth between devices, in their memory and from a file, and how long a given size takes to move |
| `flow::Flow` | By block: its weight, the bytes that enter it and how long it takes on each device. `Flow::measure` for models in Rust, `Flow::graph` for ONNX |
| `Flow::best`, `Flow::estimate` | The best split with the memory there is, and what another one would take. `Plan::bottleneck` says what holds it back |
| `flow::share` | How many samples of the batch to give each device if they are not equally fast |
| `stream::Stream` | Copying in less time: another way, in pieces or joining short tensors |
| `process::Group::links` | The network between the processes of a group |

```rust,ignore
let links = Links::measure(&devices)?;
let flow = Flow::graph(&graph, &devices)?;
let plan = flow.best(&links, Goal::Latency)?;
println!("{links}\n{flow}\n{plan}");
let session = Session::split(&graph, &plan.devices()?)?;
```

Examples: `cargo run --release --example links -- cuda:0,gpu:1 --file model.safetensors` and, across machines, `cargo run --release -p forja-remote --example cluster -- gpu-a gpu-b`.

- **How a link is measured:** copies from 8 bytes to 64 MB, the best of several for each size, and the line `latency + bytes / bandwidth` that is closest to them in proportion. `Link::error` says how far the worst one is, and `Link::samples` keeps the times. It stops growing once a copy takes more than a quarter of a second.
- **Disk:** on Linux and Windows it is read without going through the cache of the system, if the file system allows it. If not, `Link::route` is `Cached`, and the result may be that of memory.
- **What `Flow::best` looks for:** it tries every split in which each device takes one run of neighbouring blocks or none, so the result is exact for the measured times. `Goal::Latency` looks for the shortest pass, and `Goal::Throughput` for more passes per second with all of them at once, as in `Pipeline`. It takes up to 10 devices.
- **Difference from `auto`:** `auto` fills the devices in order of speed and counts each copy as a round trip to the host. `Flow::best` uses the measured link between each pair, and also works with remote devices.
- **System memory:** the CPU and an integrated GPU are combined only if the whole model fits in it.
- **By token:** measure with the input of one token. `Flow::items` divides what is printed when a pass has several.
- **Pieces:** they only help if the tensor stops at another device on the way, because then one copy leaves while the next one arrives. `Stream::plan` proposes them only if it expects to gain 20 %.
- **`Stream::rounded` changes the values:** it sends `f32` in 16 bits. It is never chosen by itself.
- **Cards at rest:** an RTX 5070 Laptop runs 35 times slower for the first 100 or 200 ms. That is why every device works for 300 ms before it is measured, also with `auto` and when a graph is split. In `auto` and in the pass of the whole graph, after a first pass, which compiles the kernels.
- **Tested:** on CPU on Linux, between processes and servers of one machine, and on Windows with an RTX 5070 Laptop (CUDA and Vulkan) and a Radeon 860M (Vulkan and OpenCL), with direct disk reads. Between the two cards the data goes through the host.
- **Untested:** direct copies between two cards of the same API, a real network, and direct disk reads on ARM64.

## Training on several devices

| If… | Use | Each device holds |
|---|---|---|
| the model fits on each GPU | `parallel::DataParallel` | the whole model, and works on a part of the batch |
| the model fits, but not the optimizer state | `DataParallel::spread` | in addition, the state of some parameters |
| the model does not fit | `parallel::Pipeline` | some layers; all work at once, each on a piece of the batch |
| it does not fit, and it is enough that it works | `Tensor::to_device` between layers | some layers; they take turns |
| not even a few layers fit | `Device::sharded` and `Param::shard` | a part of each matrix |
| there are several machines, or one process per GPU | `process::Group` | whatever each process says; with `Learner::processes`, like `DataParallel` |

Example of all of them, with the same model: `cargo run --release --example parallel -- pipeline cuda:0,cuda:1`.

**Gradients cross devices.** `Tensor::to_device` no longer cuts the history: if you want the bare value, call `detach()` first. The optimizer takes the step of each parameter wherever it is, wherever its gradient comes from.

**Which way the data goes**, from most to least direct:

1. **NCCL or RCCL**, for `all_reduce`, `reduce_scatter` and `all_gather` between cards from the same vendor. forja-rs loads them when used if they are present (`FORJA_NCCL_LIB`, `FORJA_RCCL_LIB`). NCCL is installed with `pip install nvidia-nccl-cu12`.
2. **Card-to-card copy** (`cuMemcpyPeer`, `hipMemcpyPeer`), between two CUDA or two HIP. `Device::is_peer` says so.
3. **Through the program's memory**, in the other cases: CUDA with Vulkan, a GPU with the CPU.

**Sharded tensors (`forja::shard`).** `Device::sharded(&[a, b])` opens a device made of several. What is created on it is whole on all of them, and `Param::shard(Sharding::Split { axis })` cuts it. Each operation runs on each member with its part. If it cannot, the members first pass each other what they lack, so the result is always correct; it only costs more.

- **Seeing what is exchanged:** `Device::exchanged` gives the operations, the times and the bytes. `Device::refuse_gathers(true)` turns gathering a tensor into an error, to find where it happens.
- **What to cut:** the weight of a linear layer is `[outputs, inputs]`. In a pair of layers, cut the first by outputs and the second by inputs: nothing is passed between them, and there is one sum at the end.
- **Always gather:** convolutions with groups, of one or three dimensions, recurrent layers and custom kernels.
- **In `f32`:** `autocast` does nothing on a sharded device.

**Several processes (`forja::process`).** `process::launch(n)` starts `n` copies of the program on this machine; across machines the `torchrun` variables work (`RANK`, `WORLD_SIZE`, `MASTER_ADDR` and `MASTER_PORT`). They communicate over TCP.

- **No encryption or authentication,** as in PyTorch: only on trusted networks. With `forja_remote::group`, each process first proves that it knows the token; it is still unencrypted.
- **If a process fails or diverges,** the others return an error instead of hanging: before each operation they check that all are on the same one. If one dies with an NCCL operation already launched, the others can indeed hang waiting for the GPU.
- **Same weights on all,** bit for bit, with devices of the same type. With different types each rounds its own way: `Training` equalizes them at the end of each epoch, and in your own loop you must call `Group::sync`.
- **With `forja-train`:** each process reads only its part of the data, the metrics are those of all, and process 0 writes the files, in a folder that all can read.

**Optimizer state across processes (ZeRO-1).** With `forja-train` one call is enough:

```rust,ignore
let learner = Learner::new(model, optimizer).processes(group)?.shard_optimizer()?;
```

The checkpoint is a single file, the same as without sharding: it loads with sharding or without, and with a different number of processes. Gradient clipping, accumulation and resuming work the same. When saving, the state of each parameter passes through all processes, although only process 0 keeps it. With three processes on one card it gives the same weights and the same checkpoint, bit for bit, as without sharding on CUDA, OpenCL and `gpu:0`, and also on CPU; HIP is missing.

**Sending the gradients while the next ones are calculated.** `Group::backward(&params, Some(&loss), samples)` does `loss.backward()` and `Group::reduce` at once: each message, of up to 4 million elements, leaves when its gradients are there. `forja-train` uses it on its own when each process has one copy of the model and there is a step for each batch (no `accumulate`). With custom operations in the graph, such as `SyncBatchNorm`, which may talk to the others on the way back, the gradients wait until the end. Measured on 30-12-2026 with two processes of one thread on a Xeon at 2.1 GHz, through the memory of the same machine, and 8 linear layers; in ms per pass:

| Layers, rows | After | During | Without sending |
|---|---|---|---|
| 1024 × 1024, 64 | 77.6 | 56.6 | 22.9 |
| 2048 × 2048, 64 | 297 | 180 | 96 |
| 2048 × 2048, 512 | 726 | 565 | 543 |

It has not been measured on a GPU or through a network.

In your own loop, `process::ShardedOptimizer` assigns complete parameters to each process (ZeRO-1). All keep the model and the gradients; each one stores and updates only its part of the state and broadcasts the updated weights. The comparison with AdamW and resuming have been checked on CPU with four processes, also with an empty local batch; it still has to be tested on GPU.

```rust,ignore
group.sync(&model.params())?;
let mut optim = ShardedOptimizer::new(group.clone(), model.params(), |p| AdamW::new(p, 0.001, 0.01))?;
let mut grads = loss.backward();
optim.step(&mut grads, local_batch_size)?;
let my_state = optim.local_state()?; // save one partition per rank
```

All processes must call `new`, `step` and `load_local_state` in the same order and with the same configuration. To resume, restore the model, the configuration, the rates and the generators, and load the partition of each rank collectively. It does not support changing the number of processes, or the shape, type or freezing of the parameters during the run; it does not split a parameter across processes. It only supports optimizers with independent per-parameter updates, not L-BFGS or `Groups` (with `forja-train` either), and its `step` does not overlap communication and backward. After a communication error during the step, discard the group and resume from the checkpoint.

**What is tested:**

| | Status |
|---|---|
| Collectives, pipeline and processes against `torch.distributed`, with gradients | ✅ CPU, CUDA, HIP, OpenCL and Vulkan, also mixed with the CPU |
| 70 operations with their inputs sharded in every way, with gradients, against a single device | ✅ the same |
| NCCL 2.32.7 | 🟡 with four processes, and with four members of one process, on a single RTX (`NCCL_MULTI_RANK_GPU_ENABLE=1`). The test with four processes takes about 7 GB of VRAM; if short, NCCL fails with "unhandled cuda error" |
| Card-to-card copy | 🟡 with one same card opened twice (`cuda:0` and `cuda:00`), on CUDA and on HIP |
| Two identical GPUs and the link between them | ❌ untested |
| RCCL | ❌ untested: only a group of one member has been formed, without forja-rs. Two AMD cards are missing |
| Several machines | ❌ untested: only processes on the same one |

## Devices on another machine

The crate [`forja-remote`](../../crates/forja-remote/README.md) lends the devices of one machine to programs on others: `forja-serve` on one, and `forja_remote::enable()` with `Device::open("remote:HOST:0")` on the other. Its README explains the security, what it costs and what is tested.

**A new `Backend` method is added there too:** the message in `call.rs`, its limits and execution in `check.rs` and the sending in `client.rs`. If it is missing, `every_method_reaches_the_server` fails. The limits matter: the server runs whatever a client asks, and the CUDA, HIP and OpenCL kernels do not check theirs.

**For your own backends:** `Device::provide` adds a kind of id to `Device::open`, and `Backend::receive` copies a tensor from another device without going through the program.

## Weights of any format

```rust
let setup = Setup::from_args(&mut args)?;            // --device, --dtype, --quant, --imatrix
let w = setup.open("modelo/")?;                      // file, index, shard or directory
let capa = w.weight("layers.0.mlp.up.weight")?;      // in the type the recipe says
let y = setup.run(|| capa.product(&x));              // x W^T, with any storage
w.save("modelo.gguf")?;
```

- **What it opens:** safetensors, GGUF, PyTorch and `.bpk`, recognized by their content and not by the name; `*.index.json` indices; split models (`-00001-of-00003`), through any of their parts. In a directory it looks for the usual Hugging Face names and, if there are several candidates, asks you to choose. ONNX is opened with `forja::graph`: it is a graph, not a list of weights.
- **Memory mapping:** `Weights::open` (and the `SafeFile`, `Gguf`, `BurnPack`, `PtFile` and `io::load` readers) map the files read-only on 64-bit systems (Unix and Windows), sharing pages between processes. On CPU, tensors aligned to 4 bytes and with a length that is a multiple of 4 (except `Bool`) point directly to the mapping without copying (`Tensor::is_mapped()`); if an optimizer updates them, they copy on write. On GPU they are uploaded from the mapping without intermediate buffers on the host. `Weights::open_copied` disables the mapping.

### Weights that do not fit in RAM

The system reads the mapped weights that are missing from the file, but it evicts those unused for the longest time, and in a model that repeats its blocks in order those are the next ones: with a little too much, every pass reads the whole file again. `io::Pager` (`src/io/paging.rs`) keeps the blocks that fit and reads again only the others, spaced apart:

- **`Pager::new(blocks, room)`** gives `None` if everything fits. Only mapped tensors count.
- **`enter(i)`** before each block: requests the next two that are read and releases the previous one. It does not wait or change any value.
- **`io::Residents`** is for models that use only some parts in each pass, such as experts: the most used ones stay, and the others are requested with `ask` and released with `used`. A use loses half its weight once each part has had 64 on average. `resize` changes the room as the free memory changes. `io::Uses` keeps the count, and also serves for copies on a GPU: bringing a part there costs, so `change` only swaps those that are used clearly more, and when it is asked to.
- **No reading around** (`MADV_RANDOM`, only on Unix) in those parts: when a page was touched, the system also brought those of experts that are not used.
- **They have to be released at once** (`MADV_DONTNEED` and `POSIX_FADV_DONTNEED` on Linux). Only marking them as cold filled the memory, and then Linux stops reading ahead and goes page by page.
- **Free memory:** on Linux it also counts the limit of the `cgroup`s (containers, services), versions 1 and 2, with cached files as free.
- **Tested** on Linux with `cgroup` v1. The v2, with test files. On Windows (`PrefetchVirtualMemory`, `VirtualUnlock`) it compiles and has not been run; on macOS, not even compiled.
- **`Recipe`:** `--dtype` applies to tensors with two or more axes; vectors (biases, norms) keep their type. `--quant` applies to the matrices of linear layers, by name and shape: it does not touch embeddings or norms. `PATTERN=FORMAT` decides by name and overrides the above. A tensor that does not fill the blocks of the format stays in the `--dtype` type, or in `f16`.
- **`weight` or `tensor`:** the block formats (MX, NVFP4, `NF4`, `FP4`, GPTQ, AWQ) only multiply, so `Weights::tensor` opens them up and `Weights::weight` leaves them as they are.
- **Saving:** `.gguf` supports the GGUF types; `.safetensors`, the non-quantized ones and the blocks that have a name on Hugging Face; `.bpk`, those of Burn. If the format does not support a type it returns an error before writing. Saving gathers all the tensors in memory.
- **Quantizing** runs on the CPU. `Weights::imatrix` or `--imatrix FILE` provide the [importance matrix](#importance-matrix); a weight that is not in it is quantized without importances, or returns an error in the formats that require it.
- **Tensors inside others**, as in models of a single file that keep three matrices in one: `Weights::cut` names each part (`io::Cut`: rows, transposed, or a 1x1 convolution as a matrix). What comes after, such as LoRA or quantization, sees only the parts.
- **Weight normalization** (PyTorch's `weight_norm`, common in audio networks): `Weights::weight_norm` joins `weight_g` and `weight_v`, or `parametrizations.weight.original0` and `original1`, into `weight`. Only by rows (`dim=0`).
- **Convolutions and `--quant`:** the recipe only quantizes matrices. A program that also wants to quantize its kernels puts them with the channels last (`Remap::map`) and adds a rule with `Recipe::matrices`, as speak-rs does.
- **LoRA adapters:** `Adapter::open` reads a PEFT directory or a GGUF of llama.cpp. `Weights::lora(&adapter, strength)` merges it while reading each tensor: a quantized one is unpacked, added and quantized again only once, in its type or in that of the recipe; in GPTQ and AWQ it is an error. `Weights::lora_apart` keeps it beside the weight, which works with any storage and allows changing or removing it (`Weight::without_lora`, `Weight::with_lora`) without reading the file again. With `LowRank::by_rows` each row of the product has its own strength, so a single pass serves texts with different adapters. The names have to be those of the open model: `Adapter::rename` changes them.
- **Recent GGUF:** `llama-quantize` b13548 writes four axes in all tensors, with padding ones. On reading they are removed if all have four and one of them is a vector.

## Generated files

| File | Regenerated with |
|---|---|
| `assets/cuda/kernels.ptx` | `FORJA_NVRTC_LIB=/path/libnvrtc.so.12 cargo test build_ptx -- --ignored` |
| `assets/cuda/decoder.ptx` | `cargo test --lib build_decoder_ptx -- --ignored`, with NVRTC 12, after changing `decoder.c` or what it takes from `kernels.c` |
| `assets/cuda/joined.ptx` | `cargo test --lib build_joined_ptx -- --ignored`, with NVRTC 12, after changing `joined.c` or the same as for `packed.ptx` |
| `assets/cuda/prompt.ptx` | `cargo test --lib build_prompt_ptx -- --ignored`, with NVRTC 12, after changing `prompt.c` or the beginning of `kernels.c` |
| `assets/cuda/stream.ptx` | `cargo test --lib build_stream_ptx -- --ignored`, with NVRTC 12, after changing `stream.c` or the same as for `packed.ptx` |
| `assets/cuda/packed.ptx` | `cargo test --lib build_packed_ptx -- --ignored`, with NVRTC 12, after changing `packed.c`, `grids.c` or the types of `kernels.c` |
| `assets/npu/*` | `python scripts/build_npu_kernels.py`, with mlir-aie 1.5.0 and Peano |
| `tests/data/blocks.safetensors` | `python scripts/gen_block_fixtures.py MICROXCALING GPTQ AWQ`; the packages and models are at the top of the script |
| `assets/cuda/half.ptx` | `cargo test --lib build_half_ptx -- --ignored`, with NVRTC 12 |
| `assets/cuda/vector.ptx` | `cargo test --lib build_vector_ptx -- --ignored`, with NVRTC 12 |
| `assets/cuda/blocks.ptx` | `cargo test --lib build_blocks_ptx -- --ignored`, with NVRTC 12 |
| `assets/cuda/activations.ptx` | `cargo test --lib build_activations_ptx -- --ignored`, with NVRTC 12, after changing `activations.c` |
| `assets/cuda/curves.ptx`, `choices.ptx`, `halves.ptx` | `cargo test --lib build_parted_ptx -- --ignored`, with NVRTC 12 |
| `assets/cuda/aggregate.ptx`, `norms.ptx`, `flags.ptx` | `cargo test --lib build_aggregate_ptx -- --ignored`, and `build_norms_ptx` and `build_flags_ptx`, with NVRTC 12. `norms.c` uses the beginning of `aggregate.c`: when changing it, both |
| `assets/cuda/order.ptx` | `cargo test --lib build_order_ptx -- --ignored`, with NVRTC 12 |
| `assets/cuda/peaks.ptx` | `cargo test --lib build_peaks_ptx -- --ignored`, with NVRTC 12 |
| `assets/cuda/fft.ptx` | `cargo test --lib build_fft_ptx -- --ignored`, with NVRTC 12 |
| `assets/cuda/recurrent.ptx`, `recurrent_units.ptx` | `cargo test --lib build_recurrent_ptx -- --ignored`, and `build_recurrent_units_ptx`, with NVRTC 12 |
| `assets/cuda/random.ptx` | `cargo test --lib build_random_ptx -- --ignored`, with NVRTC 12 |
| `tests/data/torch_linalg.safetensors`, `torch_signal.safetensors` | `python scripts/gen_linalg_fixtures.py` and `gen_signal_fixtures.py` |
| `tests/data/torch_nms.safetensors`, `crates/forja-vision/tests/data/vision.safetensors` | `python scripts/gen_vision_fixtures.py`, with OpenCV, SciPy and torchvision |
| `crates/forja-vision/tests/data/resize.safetensors` | `python scripts/gen_resize_fixtures.py`, with Pillow 13 and torchvision |
| `crates/forja-audio/tests/data/audio.safetensors` | `python scripts/gen_audio_fixtures.py`, with librosa, torchaudio and transformers |
| `tests/data/lora/*` | `python scripts/gen_lora_fixtures.py`, with PEFT and gguf |
| `tests/data/onnx_train.safetensors` | `python scripts/gen_onnx_train_fixtures.py`, with PyTorch and onnx |
| `crates/forja-metrics/tests/data/*` | `python scripts/gen_metric_fixtures.py`, with scikit-learn, torchmetrics, jiwer, sacrebleu, rouge-score and pytorch-fid; `--perceptual WEIGHTS AFINE`, with `lpips`, `DISTS-pytorch` and the A-FINE code |
| `src/quant/grids.rs`, `src/backend/native/grids.c` | `python scripts/gen_ggml_grids.py DIR`, with `ggml-common.h` and `ggml-quants.c` from llama.cpp b13548 in `DIR`; then the PTX |
| `tests/data/ggml.safetensors` | `python scripts/gen_ggml_fixtures.py DIR`, with the llama.cpp libraries in `DIR` |
| `tests/data/calibrate_gptq.safetensors`, `calibrate_awq.safetensors` | `python scripts/gen_calibrate_fixtures.py gptq` and `awq`, each in its own environment; the versions are at the top of the script |
| `tests/data/imatrix.gguf`, `imatrix.dat` | `FORJA_IMATRIX_OUT=a.gguf cargo test --test calibrate -- --ignored`; then `llama-imatrix -m MODEL --in-file a.gguf -o imatrix.gguf`, and again with `--output-format dat`. It asks for a model, any one, although it does not use it |
| `tests/data/torch.safetensors` | `python scripts/gen_fixtures.py`, with PyTorch |
| `tests/data/torch_ops.safetensors` | `python scripts/gen_ops_fixtures.py`, with PyTorch |
| `tests/data/torch_tensor.safetensors` | `python scripts/gen_tensor_fixtures.py`, with PyTorch |
| `tests/data/moe.safetensors`, `tests/data/ssm.safetensors` | `python scripts/gen_moe_fixtures.py` and `gen_ssm_fixtures.py`, with PyTorch |
| `tests/data/graph_ops.onnx` and `graph_ops/` | `python scripts/gen_graph_fixtures.py`, with `onnx` and `onnxruntime` |
| `tests/data/graph_control.onnx` and `graph_control/` | `python scripts/gen_control_fixtures.py`, with `onnx` and `onnxruntime` |
| `tests/data/graph_extra.onnx`, `graph_extra/` and `graph_random.onnx` | `python scripts/gen_extra_fixtures.py`, with `onnx` and `onnxruntime` |
| `tests/data/fake_edgetpu_compiler.sh` | Written by hand: stands in for `edgetpu_compiler` in the tests |
| `tests/data/mnist-12/` | Copied from `mnist-12` of the [ONNX model zoo](https://github.com/onnx/models), with its `test_data_set_0` |
| `docs/ONNX.md` | `python scripts/onnx_node_tests.py DIR` (with `onnx`, `ml_dtypes` and `pillow`) and `cargo run --release --example onnx_ops -- DIR --report docs/ONNX.md` |

A test fails if `kernels.c` or `layers.c` change and the PTX does not. The same with `backend/blocks.rs` and `blocks.ptx`, and with `backend/random.rs` and `random.ptx`, with `order.c` and `order.ptx`, and with `aggregate.c`, `norms.c` and `backend/flags.rs` and theirs.

## Block weights from outside GGUF

MX, NVFP4, bitsandbytes, GPTQ and AWQ are not a `DType`: they store codes, scales and zeros in separate tensors, with groups of any size, and values such as those of E4M3 or NF4 are not small integers. A single type covers them, `BlockWeight`: `value = scale * (table[code] - zero)`. There is one kernel per code width (2, 4, 6 and 8 bits).

- **Devices:** kernels on CPU (AVX-512, AVX2 or generic), Vulkan, CUDA, HIP and OpenCL. The NPUs use the CPU one. WebGL opens up the weights on the CPU in each product: it works, but it is slow.
- **bitsandbytes blocks:** they run over the whole tensor, not each row. If they do not line up with the rows (for example, 50 inputs), the weights are opened up in each product.
- **GPTQ `desc_act`:** the columns are sorted by group at load, and the product sorts the input the same way.
- **WebGPU:** load the weights on the CPU and move them with `to_device`. `codes`, `scale_bytes` and copying from the GPU read values, and there they `panic!`.

## Quantizing weights and activations

For fixed formats there are the GGUF `DType`s and `BlockWeight`. To choose one yourself, `QuantScheme` (`src/scheme.rs`).

```rust
// A tensor: range, scales and codes. `quantize_dynamic` does the three steps.
let esquema = QuantScheme::symmetric(DType::I8).per_axis(0);   // or affine, per_block(&[32])...
let rango = esquema.range(&w, Calibration::MinMax);
let q = w.quantize_with(&esquema, &esquema.params(&rango));

// A model: weights in I8 and inputs in U8, with scales taken from samples.
Quantizer::new(QuantScheme::symmetric(DType::I8).per_axis(0))
    .inputs(QuantScheme::affine(DType::U8))
    .group(ParamGroup::glob("encoder.*weight"))                // optional
    .calibrate(&modelo, || muestras.iter().for_each(|x| drop(modelo.forward(x))))?;

// An ONNX model.
g.optimize();
g.calibrate(&muestras)?;
let s = Session::new(&g.quantize(|nodo| nodo.op == "Gemm")?, &cpu)?;  // the `Gemm` nodes stay in F32
```

- **Inputs:** `quantize` computes their scales in each pass (dynamic); `calibrate` fixes them with samples (static), and whatever falls outside their range is clipped.
- **Outliers:** `Calibration::Outliers(1e-4)` leaves out that fraction of the values. It sorts all of them on the CPU, so calibrating takes several times longer. In graphs, `Graph::calibrate_by`; it also works for Coral.
- **In integers, only on CPU and NPU**, and with 8 bits on both sides: weights with one scale per output or for everything, and input with one for everything or, in products, per row. The rest is opened up to `F32`: same result, without gaining speed. **On GPU quantizing only saves memory.**
- **Layers:** `Linear`, `Conv`, `Conv2d` and `Embedding` read the codes. Any other opens up its weight to `F32` in each pass, slower than without quantizing.
- **Training:** a quantized weight is not trained, and the gradient passes through it. Burn has no quantization-aware training (QAT) either.
- **Saving:** `io::save_params` writes the weight opened up in `F32`, and when loading it into a quantized model it is quantized again. The codes of a `QuantScheme` have no file format of their own.
- **Graphs:** on CPU, `Session` replaces each `DequantizeLinear` → operation → `QuantizeLinear` with an integer operation (`src/graph/integer.rs`). It also reads the `com.microsoft` operators of the old onnxruntime format: `QLinearAdd`, `QLinearMul`, `QLinearConcat`, `QLinearSigmoid`, `QLinearLeakyRelu`, `QLinearGlobalAveragePool` and `QGemm`.

The kernels are in `src/backend/integer.rs`: AVX-512 VNNI if available, and otherwise a portable loop that is compiled for AVX2. There is no dedicated version for ARM. Accuracy and timings, in the [comparison](COMPARATIVA.md#8-bit-models).

## Element types

CPU, Vulkan, CUDA, HIP and OpenCL convert the 22 element types. The 2-bit and 4-bit ones start at the low bits of each byte. `to_dtype` follows `ml_dtypes`; `to_dtype_saturated` limits the range of float8 and float4 like ONNX's `Cast`. `F64`, `I64` and `U64` take two words.

PyTorch 2.16 on CPU saturates E4M3FN and uses `0x7f` for positive NaN in E5M2, while `ml_dtypes` 0.7 uses `0x7e`. When decoding NaN the payload bits also differ. The `ml_dtypes` representation is used; in saturated conversion OpenCL may change the sign of NaN.

## Computing in 64 bits

`Device::computes(DType::F64)` says whether a device computes in 64 bits. The CPU and the NPUs, which do everything on the CPU except the large products in `f32`, compute in `F64`, `I64` and `U64`. The GPUs do not: they round to `F32` or saturate to `I32`.

| | CPU and NPU | GPU |
|---|---|---|
| `f64 + f64` | `F64`, computed in `f64` | `F64`, computed in `f32` |
| `f64 + f32` | `F64`, like PyTorch | `F32` |
| `i64 + i64`, `u64 + u64` | `I64`, `U64`; wrap around on overflow | `I32`, saturated |
| `u64 + i64` | `I64` | `I32` |
| `i64` to `I32` | saturates | saturates |
| `i64` to `I8`, `U8`, `I16`, `U16`, `U32` | wraps around | saturates at `I32` and then wraps around |

- **Checked** in `tests/wide.rs`: the PyTorch cases of the other tests repeated in `float64`, with gradients, to 1e-12; 17 functions to 4e-15 relative over their whole range; integers bit for bit with PyTorch and NumPy; and 20 training steps to 1e-13.
- **Numbers:** the operators take `f32`, so `x * 0.1` multiplies by the `f32` closest to 0.1. With `F64` tensors use `x.mul_f64(0.1)` and `x.add_f64(0.1)`. `x / 3.0`, comparisons, `pow`, `maximum`, `clamp` and `masked_fill` keep all the digits.
- **Reading and creating:** `Tensor::from_f64`, `from_i64`, `to_vec_f64`, `to_vec_i64` and `item_f64`. `to_vec` still gives `f32`.
- **Training:** `F64` parameters and the optimizer state are computed in `f64`; the learning rate and the other coefficients are `f32`.
- **Implementation:** `src/backend/cpu_wide.rs`, without touching the GPU kernels. A new backend whose tensors are in host memory enables it with `Backend::computes_64`.
- **Still in 32 bits:** the weights of `roi_align`, windows such as `hann_window`, the `nn::Rope` tables and integer matrix products, which give `F32`.

## Grid formats

`IQ1_*`, `IQ2_*` and `IQ3_*` store, instead of each code, the number of a combination of 8 (or 4) within a table. The six tables take 9 KB packed by levels, and all kernels share one copy: global memory on CUDA and HIP, `__constant` on OpenCL and a storage buffer on WebGPU. `ksigns_iq2xs` is not stored, because the eighth sign is the parity of the other seven.

- **Importance matrix:** `IQ1_S`, `IQ2_XXS` and `IQ2_XS` require it, as in ggml, and without it they fail with a message; the other four use it if present.
- **A difference from ggml, on purpose:** if an `IQ3_S` block has 32 consecutive zeros (a whole stretch) and then other values, ggml b13548 writes the rest of the block 32 positions before its place and those weights are lost. forja-rs writes them where they belong. Already made GGUF files are read the same as in ggml. It is still in llama.cpp `70138320c` (2026-12-23); it is reported in issue [#32401](https://github.com/ggml-org/llama.cpp/issues/32401) and PR [#32676](https://github.com/ggml-org/llama.cpp/pull/32676) fixes it, not merged.

## Importance matrix

It says how much the error of each column of a weight counts: the mean of the squares of the input it multiplies, measured with typical text. `Tensor::quantize(tipo, Some(&importancia))` receives one value per element of the last dimension.

- **Formats:** all the GGUF ones that have something to choose, with the same bytes as ggml b13548. `Q8_0`, `MXFP4`, `TQ1_0` and `TQ2_0` give the same with it as without it, also in ggml.
- **Files:** `io::Imatrix` reads and writes those of `llama-imatrix`, in GGUF and in the old `.dat`. The `.dat` stores texts instead of rows and does not have the sums without squaring.
- **Computing it:** `Imatrix::add(nombre, &entrada)` for each product; `merge` joins several. In a model with experts, each one has its own importances.

## Calibrating GPTQ and AWQ

`forja::calibrate` chooses the codes with the inputs of each layer; `QuantLinear::save` stores them with the Hugging Face names, and `config()` and `awq_config()` give the `quantization_config`.

- **GPTQ:** `Gram` accumulates `X^T X` on the device and `Gptq::quantize` rounds on the CPU. It gives the steps of the usual formulation with a single factorization: with `H = R R^T` and `R` upper triangular, each column compensates the errors of the previous ones. `Order::Groups` (default) is GPTQModel's `act_group_aware`; `Order::Energy`, `desc_act`.
- **AWQ:** `awq_scales` and `awq_clip` do the two AutoAWQ searches. Moving the factors to the previous layer is up to the product, which knows which one it is.
- **Scales in `f16`:** they are rounded before choosing the codes, not when saving. The files carry them in `f16`.
- **Limits:** 2, 4 and 8 bits, and groups that are multiples of 16 or the whole row. AWQ is saved only in 4 bits and with a number of outputs that is a multiple of 8.
- **Checked** in `tests/calibrate.rs`: GPTQ against a textbook version in `f64` and against GPTQModel 7.15; AWQ against AutoAWQ 0.2.9, step by step. With whole models, in the [results of inferllm-rs](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md#gptq-y-awq).

## Third-party code

What comes from other projects or follows their code, and under which license: [THIRD_PARTY.md](../../THIRD_PARTY.md). Whatever is new goes there.
