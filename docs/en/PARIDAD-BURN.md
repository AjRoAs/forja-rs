# Parity with Burn

[Español](../PARIDAD-BURN.md)

Written by `scripts/burn_parity.py`; do not edit by hand.

Reference: burn 0.23.0-pre.4 aa816f6 and burn-onnx 0.23.0-pre.4 b07c50d (version and commit).

## Summary

| Section | Missing | Partial | Equivalent | Same | Not applicable | Total |
|---|---|---|---|---|---|---|
| [burn](#burn) | 0 | 0 | 0 | 0 | 1 | 1 |
| [burn-tensor](#burn-tensor) | 0 | 2 | 116 | 15 | 43 | 176 |
| [burn-std](#burn-std) | 0 | 0 | 50 | 1 | 46 | 97 |
| [burn-core](#burn-core) | 0 | 0 | 55 | 3 | 14 | 72 |
| [burn-nn](#burn-nn) | 0 | 0 | 194 | 10 | 3 | 207 |
| [burn-optim](#burn-optim) | 0 | 4 | 87 | 0 | 21 | 112 |
| [burn-train](#burn-train) | 0 | 0 | 193 | 20 | 19 | 232 |
| [burn-dataset](#burn-dataset) | 0 | 0 | 48 | 5 | 0 | 53 |
| [burn-store](#burn-store) | 0 | 0 | 28 | 0 | 10 | 38 |
| [burn-vision](#burn-vision) | 0 | 0 | 29 | 0 | 8 | 37 |
| [burn-signal](#burn-signal) | 0 | 0 | 6 | 4 | 2 | 12 |
| [burn-linalg](#burn-linalg) | 0 | 0 | 19 | 9 | 1 | 29 |
| [burn-rl](#burn-rl) | 0 | 0 | 5 | 12 | 0 | 17 |
| [burn-shard](#burn-shard) | 0 | 5 | 11 | 0 | 0 | 16 |
| [burn-remote](#burn-remote) | 1 | 9 | 19 | 0 | 13 | 42 |
| [burn-router](#burn-router) | 0 | 3 | 4 | 0 | 38 | 45 |
| [burn-fusion](#burn-fusion) | 0 | 0 | 28 | 0 | 16 | 44 |
| [burn-capture](#burn-capture) | 0 | 0 | 11 | 0 | 0 | 11 |
| [burn-ir](#burn-ir) | 0 | 0 | 15 | 0 | 131 | 146 |
| [burn-instrument](#burn-instrument) | 0 | 9 | 27 | 0 | 0 | 36 |
| [burn-pack](#burn-pack) | 0 | 0 | 8 | 0 | 14 | 22 |
| [pytorch-reader](#pytorch-reader) | 0 | 0 | 8 | 2 | 9 | 19 |
| [burn-dispatch](#burn-dispatch) | 0 | 0 | 0 | 0 | 28 | 28 |
| [burn-autodiff](#burn-autodiff) | 0 | 0 | 9 | 0 | 21 | 30 |
| [burn-backend-extension](#burn-backend-extension) | 0 | 0 | 0 | 0 | 1 | 1 |
| [burn-backend](#burn-backend) | 0 | 0 | 43 | 0 | 98 | 141 |
| [feature](#feature) | 0 | 0 | 38 | 2 | 8 | 48 |
| [onnx](#onnx) | 0 | 0 | 0 | 187 | 27 | 214 |
| **Items** | 1 | 32 | 1051 | 270 | 572 | 1926 |
| **With methods, fields and variants** | 3 | 185 | 5320 | 524 | 2539 | 8571 |

- **Same:** forja-rs has it with the same name, or that of the Rust operator.
- **Equivalent:** a single call, operator or type of forja-rs does the same under another name.
- **Partial:** forja-rs covers part of it; the row says what is missing.
- **Missing:** no function does it, although several may compose it.
- **Not applicable:** an internal piece of Burn, or a different design decision; the row gives the reason.

An **item** is a type, trait, function or macro. Its methods, fields and variants take its state unless they have a row of their own (`Type::method`). "Same" and "equivalent" come from reading the code of both; the card of each area checks them and, at the end, the audit.

## Gaps by card

| Card | | Rows | Items | Loose methods and options |
|---|---|---|---|---|
| `t_1a6dd5e5` | Quantized optimizer state and one type per statistic | 1 | 4 | 0 |
| `t_b9bfa84e` | Repeating a stretch without enqueuing each operation again | 2 | 5 | 0 |
| `t_c3bc3d7f` | Multiple GPUs: per-member timings and missing splitting rules | 2 | 14 | 0 |
| `t_9de9f3c6` | Remote: copy between servers, orderly shutdown and telemetry | 3 | 10 | 0 |

Those of one card: `python scripts/burn_parity.py --card ID`.

## How to update it

- **When a gap closes:** move its names in `scripts/burn_parity.txt` from `falta` or `medias` to `igual` or `equiv`, put its text in English in `scripts/burn_parity.en.tsv` and run `python scripts/burn_parity.py`. It fails if something is left without a state, if a gap has no card or if a name that forja-rs does not define is cited.
- **With another version of Burn:** `scripts/burn_api.py` takes the list again from the JSON of rustdoc (`build` and then `list`), and the comparison points at what changed.
- **Not in the list:** the methods of implemented Rust traits (`Add`, `Clone`, `From`), what is marked `doc(hidden)` and what depends on features that are not compiled here (`rocm`, `metal`, `wgpu-msl`, `cpu`, `x86-v4`, `apple-amx`), which are in the section [feature](#feature).

## burn

It only re-exports the other crates; here is what remains its own.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| not applicable | `cubecl/*` | CubeCL is Burn's kernel language. In forja-rs a custom kernel is given in Rust, WGSL and C: `custom::Kernel` and `Tensor::launch` |  |

## burn-tensor

In forja-rs the rank and the type of a tensor are dynamic, and operations take references.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| partial | `Graph`, `capture` | `Graph::capture` records and `Session` replays; launching the stretch all at once, like CUDA graphs, is missing | `t_b9bfa84e` |
| equivalent | `transaction::Transaction` | `Tensor::read_all` and `Tensor::read_all_async`: several tensors with a single wait |  |
| equivalent | `Tensor::{add_scalar, deg2rad, div_scalar, mul_scalar, rad2deg, sub_scalar}` | the `+ - * /` operators with an `f32` |  |
| equivalent | `Tensor::log` | `Tensor::ln` |  |
| equivalent | `Tensor::{argmax, argmin}` | `Tensor::argmax_axis`, `Tensor::argmin_axis` |  |
| equivalent | `Tensor::{max_dim, mean_dim, min_dim, prod_dim, sum_dim}` | `Tensor::sum_axis`, `Tensor::mean_axis`, `Tensor::max_axis`, `Tensor::min_axis`, `Tensor::prod_axis` |  |
| equivalent | `Tensor::{mean_dims, sum_dims}` | `Tensor::sum_axes`, `Tensor::mean_axes` |  |
| equivalent | `Tensor::var_bias` | `Tensor::var_axes` |  |
| equivalent | `Tensor::{argsort, argsort_descending, sort, sort_descending, sort_descending_with_indices, sort_with_indices}` | `Tensor::sort`, which returns values and indices |  |
| equivalent | `Tensor::{argtopk, topk, topk_with_indices}` | `Tensor::topk`, which returns values and indices |  |
| equivalent | `Tensor::gather` | `Tensor::take_along_axis` |  |
| equivalent | `Tensor::scatter` | `Tensor::scatter_along_axis` and `Tensor::scatter_reduce` |  |
| equivalent | `Tensor::select` | `Tensor::take_axis`, with the indices in a tensor that does not leave the device; `Tensor::index_select` with host indices |  |
| equivalent | `Tensor::repeat_dim` | `Tensor::repeat` |  |
| equivalent | `Tensor::{equal, greater, greater_equal, lower, lower_equal, not_equal}` | `Tensor::eq`, `Tensor::ne`, `Tensor::gt`, `Tensor::ge`, `Tensor::lt`, `Tensor::le` |  |
| equivalent | `Tensor::{equal_elem, equal_scalar, greater_elem, greater_equal_elem, greater_equal_scalar, greater_scalar, lower_elem, lower_equal_elem, lower_equal_scalar, lower_scalar, not_equal_elem, not_equal_scalar}` | `Tensor::eq`, `Tensor::ne`, `Tensor::gt`, `Tensor::ge`, `Tensor::lt` and `Tensor::le` accept a number |  |
| equivalent | `Tensor::{mask_fill, mask_where}` | `Tensor::masked_fill`, `Tensor::where_` |  |
| equivalent | `Tensor::{max_pair, min_pair}` | `Tensor::maximum`, `Tensor::minimum` |  |
| equivalent | `Tensor::{clamp_max, clamp_min}` | `Tensor::clamp` with an infinite bound |  |
| equivalent | `Tensor::powf` | `Tensor::pow` |  |
| equivalent | `Tensor::{powf_scalar, powi_scalar}` | `Tensor::pow` accepts a number; `Tensor::powf` is faster with non-negative bases |  |
| equivalent | `Tensor::powi` | `Tensor::pow`, exact with integers |  |
| equivalent | `Tensor::{swap_dims, t, transpose}` | `Tensor::transpose` |  |
| equivalent | `Tensor::movedim` | `Tensor::permute` |  |
| equivalent | `Tensor::{flatten, squeeze, squeeze_dim, squeeze_dims, unsqueeze, unsqueeze_dim, unsqueeze_dims}` | `Tensor::reshape` |  |
| equivalent | `Tensor::unfold` | `Tensor::as_strided` |  |
| equivalent | `Tensor::grid_sample_2d` | `Tensor::grid_sample` |  |
| equivalent | `Tensor::dims` | `Tensor::shape` |  |
| equivalent | `Tensor::{bool, cast, dequantize, float, int}` | `Tensor::to_dtype` |  |
| equivalent | `Tensor::{empty, empty_like, full_like, ones_like, zeros_like}` | `Tensor::zeros`, `Tensor::ones` and `Tensor::full` with `x.shape()` |  |
| equivalent | `Tensor::{from_bool, from_data, from_floats, from_ints}` | `Tensor::from_vec`, `Tensor::from_i32`, `Tensor::from_bytes` |  |
| equivalent | `Tensor::{into_data, into_data_as, into_data_dtype, to_data, to_data_as, to_data_dtype}` | `Tensor::to_vec`, `Tensor::to_vec_i32`, `Tensor::to_bytes` |  |
| equivalent | `Tensor::{into_data_async, into_scalar, into_scalar_async, to_data_async}` | `Tensor::to_vec_async`, `Tensor::item`, `Tensor::item_async` |  |
| equivalent | `Tensor::{try_into_data, try_into_data_as, try_into_data_dtype, try_into_scalar, try_into_vec_as, try_to_data, try_to_data_as, try_to_data_dtype, try_to_vec_as}` | `attempt` around the read, or around the whole stretch: it turns device failures into `Error::OutOfMemory` or `Error::Device` |  |
| equivalent | `Tensor::try_into_scalar_async` | `Tensor::try_to_vec_async` |  |
| equivalent | `Tensor::{random, random_like}` | `Tensor::randn`, `Tensor::uniform`, with an explicit `Rng` |  |
| equivalent | `Tensor::{autodiff, from_inner, require_grad, set_require_grad}` | `Tensor::requires_grad` |  |
| equivalent | `Tensor::{inner, without_autodiff}` | `Tensor::detach` |  |
| equivalent | `Tensor::{is_autodiff, is_require_grad, is_tracked}` | `Tensor::is_tracked` and `Tensor::is_leaf` |  |
| equivalent | `Tensor::{grad, grad_remove, grad_replace}` | `Grads::get`, `Grads::remove`, `Grads::insert` |  |
| equivalent | `Tensor::{gradient_checkpointing_strategy, with_gradient_checkpointing_strategy}` | `Tensor::checkpoint`: you choose the stretch by hand, not per operation |  |
| equivalent | `Tensor::pad` | `Tensor::pad_mode`, `Tensor::pad` and `Tensor::pad_value` |  |
| equivalent | `Tensor::{slice, slice_dim}` | `Tensor::slice` with `s!`; on a single axis, `Tensor::narrow` |  |
| equivalent | `Tensor::take` | `Tensor::take_axis` |  |
| equivalent | `Tensor::{quantize, quantize_dynamic}` | `Tensor::quantize_with` and `Tensor::quantize_dynamic` with a `QuantScheme`, for weights and activations; they give a `Quantized`, not a `Tensor` |  |
| equivalent | `Tensor::{fmod, fmod_scalar, remainder, remainder_scalar, round_to}` | `Tensor::fmod`, `Tensor::remainder` (with a tensor or a number) and `Tensor::round_to` |  |
| equivalent | `Tensor::{bitwise_and, bitwise_and_scalar, bitwise_left_shift, bitwise_left_shift_scalar, bitwise_not, bitwise_or, bitwise_or_scalar, bitwise_right_shift, bitwise_right_shift_scalar, bitwise_xor, bitwise_xor_scalar}` | the `& \| ^ ! << >>` operators, with a tensor or an `i32` |  |
| equivalent | `Tensor::{all, all_dim, any, any_dim, bool_and, bool_not, bool_or, bool_xor}` | the `& \| ^ !` operators on `Bool`; `Tensor::any`, `Tensor::all`, `Tensor::any_axis` and `Tensor::all_axis` |  |
| equivalent | `Tensor::{all_close, contains_nan, is_close, is_finite, is_inf, is_nan}` | `Tensor::is_nan`, `Tensor::is_inf`, `Tensor::is_finite`, `Tensor::is_close` and `Tensor::all_close`; contains_nan is `Tensor::is_nan` and `Tensor::any` |  |
| equivalent | `Tensor::{max, max_abs, max_abs_dim, max_abs_dims, max_dims, min, min_dims, nan_max, nan_max_dim, nan_min, nan_min_dim, prod, prod_dims}` | `Tensor::max`, `Tensor::max_axes`, `Tensor::nan_max`, `Tensor::nan_max_axis` and their counterparts; max_abs is `Tensor::abs` and the maximum |  |
| equivalent | `Tensor::{max_dim_with_indices, min_dim_with_indices}` | `Tensor::max_with_indices` and `Tensor::min_with_indices` |  |
| equivalent | `Tensor::{cov, cummax, cummin, median, median_with_indices, var, var_mean, var_mean_bias}` | `Tensor::cummax`, `Tensor::cummin` and `Tensor::median` return values and indices; `Tensor::var`, `Tensor::var_mean` and `Tensor::cov` take the correction (1 or 0) |  |
| equivalent | `Tensor::{arange, arange_step, cartesian_grid, diag_mask, eye, one_hot_fill, tril_mask, triu_mask}` | `Tensor::arange`, `Tensor::eye`, `Tensor::tril_mask`, `Tensor::triu_mask`, `Tensor::diag_mask`, `Tensor::cartesian_grid` and `Tensor::one_hot_fill`. In forja-rs masks, true is what is kept; in Burn masks, what is masked out |  |
| equivalent | `Tensor::{argwhere, argwhere_async, gather_nd, mask_scatter, mask_scatter_async, mask_select, mask_select_async, nonzero, nonzero_async, scatter_nd}` | `Tensor::argwhere`, `Tensor::nonzero`, `Tensor::mask_select`, `Tensor::mask_scatter` (with an async version), `Tensor::gather_nd` and `Tensor::scatter_nd` |  |
| equivalent | `Tensor::{select_assign, select_dim, slice_assign, slice_fill}` | `Tensor::index_put`, with host indices, `Tensor::slice_assign`, `Tensor::slice_fill` and `Tensor::index_axis` |  |
| equivalent | `Tensor::{chunk, iter_dim, roll, roll_dim, split, split_with_sizes, stack, sum_dims_squeeze}` | `Tensor::split`, `Tensor::split_sizes`, `Tensor::chunk`, `Tensor::iter_axis`, `Tensor::stack` and `Tensor::roll`; sum_dims_squeeze is `Tensor::sum_axes` and `Tensor::squeeze` |  |
| equivalent | `Tensor::categorical` | `Tensor::categorical`, which samples on the host |  |
| equivalent | `Tensor::{all_gather, all_reduce, all_to_all, broadcast, reduce_scatter}` | `collective::all_gather`, `collective::all_reduce`, `collective::all_to_all`, `collective::broadcast` and `collective::reduce_scatter`, with gradients; between processes, the methods of `process::Group` |  |
| equivalent | `Tensor::{from_shards, into_shards, shard_dims, sharding}` | `Tensor::from_shards`, `Tensor::shards`, `Tensor::shard`, `Param::shard` and `Tensor::sharding` |  |
| equivalent | `Tensor::{is_distributed, set_distributed}` | tensors are not marked one by one: `Group::reduce` and `DataParallel::reduce` sum the gradients when `backward` finishes |  |
| equivalent | `einsum`, `EinsumOperand` | `Tensor::einsum` |  |
| equivalent | `Gradients` | `Grads` |  |
| equivalent | `read_sync`, `try_read_sync` | `Tensor::to_vec` |  |
| equivalent | `DimIter` | `Tensor::iter_axis` |  |
| equivalent | `PrintOptions`, `set_print_options` | `PrintOptions` and `set_print_options`; printed with `{}` |  |
| equivalent | `DEFAULT_ATOL`, `DEFAULT_RTOL`, `check_closeness` | `Tensor::closeness` gives the percentage per tolerance; `Tensor::is_close` takes both without default values |  |
| equivalent | `cartesian_grid`, `GridIndexing`, `GridOptions`, `GridSparsity`, `IndexPos`, `meshgrid`, `meshgrid_stack` | `Tensor::cartesian_grid` and `Tensor::meshgrid`, with `Tensor::stack` to join them |  |
| equivalent | `affine_grid_2d` | `Tensor::affine_grid`, also in 3D |  |
| equivalent | `gelu`, `gelu_approximate` | `Tensor::gelu_erf` and `Tensor::gelu`: the names are the reverse of Burn's |  |
| equivalent | `hardtanh`, `relu6` | `Tensor::clamp` |  |
| equivalent | `DEFAULT_SOFTPLUS_THRESHOLD`, `softplus`, `softplus_with_threshold` | `Tensor::softplus` and `Tensor::softplus_with` (beta and threshold; the threshold is passed as an argument, 20 in Burn) |  |
| equivalent | `celu`, `hard_shrink`, `log_sigmoid`, `prelu`, `quiet_softmax`, `selu`, `shrink`, `soft_shrink`, `softmin`, `softsign`, `tanhshrink`, `threshold`, `thresholded_relu` | `Tensor` methods of the same name (`Tensor::celu`, `Tensor::prelu`, `Tensor::shrink`, `Tensor::quiet_softmax`...) |  |
| equivalent | `conv1d`, `conv2d`, `conv3d` | `Tensor::conv`, `Tensor::conv2d` |  |
| equivalent | `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d` | `Tensor::conv_transpose` |  |
| equivalent | `deform_conv2d` | `Tensor::deform_conv` |  |
| equivalent | `avg_pool1d`, `avg_pool2d`, `avg_pool3d` | `Tensor::avg_pool` |  |
| equivalent | `max_pool1d`, `max_pool2d`, `max_pool3d` | `Tensor::max_pool` |  |
| equivalent | `max_pool1d_with_indices`, `max_pool2d_with_indices`, `max_pool3d_with_indices` | `Tensor::max_pool_with_indices` |  |
| equivalent | `fold4d`, `unfold4d` | `Tensor::unfold`, `Tensor::fold` |  |
| equivalent | `embedding` | `Tensor::take_axis` |  |
| equivalent | `linear` | `Tensor::matmul_t` |  |
| equivalent | `layer_norm` | `Tensor::normalize` |  |
| equivalent | `BatchNormTrainOutput`, `batch_norm`, `batch_norm_train` | `nn::BatchNorm` |  |
| equivalent | `interpolate`, `interpolate3d` | `Tensor::resize`, one axis per call, with more coordinate modes and antialiasing |  |
| equivalent | `attention`, `attention_fallback` | `nn::attention` and `nn::attention_with` (`AttentionOptions`: `softcap`, `window`, `CausalAlignment`) |  |
| equivalent | `AttentionCache` | `nn::BatchCache` and `nn::attention_cached`: per-row lengths and pages; the lengths are given on the host |  |
| equivalent | `adaptive_avg_pool1d`, `adaptive_avg_pool2d`, `adaptive_avg_pool3d` | `Tensor::adaptive_avg_pool`, a single method for 1, 2 and 3 axes |  |
| equivalent | `cross_entropy_with_logits` | `CrossEntropy::forward_soft` |  |
| equivalent | `ctc_loss` | `loss::Ctc` |  |
| equivalent | `CalibrationRange`, `QuantizationParameters`, `compute_q_params`, `compute_range` | `QuantRange`, `QuantParams`, `QuantScheme::params` and `QuantScheme::range` |  |
| equivalent | `Device` | `Device` |  |
| equivalent | `Device::{cuda, flex, new, vulkan, webgpu, wgpu}` | `Device::open` with `cuda:N`, `gpu:N` or `cpu` |  |
| equivalent | `Device::enumerate` | `Device::list` |  |
| equivalent | `Device::{enumerate_physical, hardware_identities}` | `Device::physical`, which groups the APIs of each card by PCI address |  |
| equivalent | `Device::{capabilities, description}` | `Device::list`: `DeviceInfo` with hardware type, driver, architecture and PCI address |  |
| equivalent | `Device::supports_dtype` | `Device::computes`; all types can be stored on all devices |  |
| equivalent | `Device::{capture, capture_scope}` | `Device::capture` creates the recording device and `Graph::capture` returns the graph of a function |  |
| equivalent | `Device::{memory_cleanup, release}` | `Device::release_memory` returns the free buffers; the driver context stays open until the program ends |  |
| equivalent | `Device::measure_memory` | `Device::memory_usage` gives what this program has in use, what it has stored and the peak; `Device::free_memory`, what remains on the device |  |
| equivalent | `Device::{measure_device_peaks, measure_host_link, measure_link, measure_peaks}` | `profile::Peaks::measure`: compute, memory, and upload and download; between two devices the data goes through the host |  |
| equivalent | `Device::measure_telemetry` | `Device::telemetry` |  |
| equivalent | `Device::{open_profile_window, profile, profile_with}` | `profile::Profile::run` |  |
| equivalent | `Device::seed` | `Rng::new`: the generator is a value, not device state |  |
| equivalent | `Device::remote_options` | `forja_remote::enable` and `Device::open` with the identifier remote:HOST:N, or `Host::connect` with `Options` |  |
| equivalent | `Device::{shard_members, shard_options}` | `Device::members`; opened with `Device::sharded` |  |
| equivalent | `Device::wgpu_options` | `backend::gpu::Gpu::from_wgpu` with `backend::gpu::Options` |  |
| equivalent | `DeviceFilter`, `DeviceIndex`, `DeviceKind`, `DeviceType`, `Devices` | `DeviceKind`, `DeviceInfo` and the text identifier |  |
| equivalent | `AdapterLuid`, `DeviceIdentity`, `PciAddress`, `PciVendor`, `PhysicalDevice`, `PhysicalGpu` | `Physical` and the `pci` field of `DeviceInfo` |  |
| equivalent | `MemoryConfiguration`, `WgpuBackend`, `WgpuOptions`, `WgpuSetupOptions` | `backend::gpu::Options` (kernels per submission, stored bytes and cache); the graphics API is chosen by the program when it opens its wgpu device |  |
| equivalent | `WgpuInitError`, `WgpuSetup`, `wgpu` | `backend::gpu::Gpu::from_wgpu` computes on a wgpu device that the program already opened, and `Tensor::wgpu_buffer` gives the buffer of a tensor without copying it |  |
| equivalent | `BuildStamp`, `ComputeEnvironment`, `EnvironmentBundle`, `EnvironmentSummary`, `PruneOptions`, `PruneTally`, `Pruned`, `RecordPruning`, `BundleDescription`, `ReadBundle` | `backend::cache`: a directory with one file per program and device, which can be copied to another machine as is, and `backend::cache::prune` |  |
| equivalent | `ProfileDuration`, `ProfileTicks`, `TimingMethod`, `ProfileWindow` | `profile::Profile` and `profile::Report`, always with the device clock |  |
| equivalent | `RemoteHost`, `RemoteOptions`, `RemoteServer` | `Host`, `Options` and `Server`, from the forja-remote crate |  |
| equivalent | `ShardOptions`, `DistributedContext` | `Device::sharded` takes the list of devices, `Device::refuse_gathers` forbids gathering, and `DataParallel` handles the gradient sum |  |
| same | `Tensor` | `Tensor` |  |
| same | `Tensor::{abs, backward, cat, ceil, clamp, cos, cumprod, cumsum, detach, device, dtype, einsum, erf, exp, expand, expm1, flip, floor, full, len, log1p, matmul, mean, narrow, one_hot, ones, permute, rank, recip, repeat, reshape, round, shape, sign, sin, sqrt, square, sum, tanh, tril, triu, trunc, zeros}` | same name |  |
| same | `Tensor::{add, div, mul, neg, sub}` | the `+ - * /` operators |  |
| same | `Tensor::to_device` | same name |  |
| same | `Tensor::{acos, acosh, asin, asinh, atan, atan2, atanh, cosh, hypot, sinh, tan}` | `Tensor::atan2`, `Tensor::hypot` and the others, with the same name |  |
| same | `Tensor::{cross, dot}` | same name |  |
| same | `bf16`, `f16` | types of the `half` crate; in a tensor, `DType::F16` and `DType::BF16` |  |
| same | `elu`, `glu`, `hard_sigmoid`, `hard_swish`, `leaky_relu`, `log_softmax`, `mish`, `relu`, `sigmoid`, `silu`, `softmax`, `tanh` | same name |  |
| same | `Device::{flush, sync}` | `Device::sync`, `Device::flush` |  |
| same | `Device::external` | `Device::external` |  |
| not applicable | `Tensor::capture_id` | internal number of a tensor in the capture. In forja-rs the outputs are what the captured function returns |  |
| not applicable | `Tensor::{can_mut, extract, inplace}` | forja-rs tensors are immutable and taken by reference, so there is no need to take the value out to operate |  |
| not applicable | `Tensor::{from_bridge, from_dispatch, from_primitive, into_bridge, into_dispatch, new, try_into_primitive}` | access to the backend's internal tensors; a custom kernel uses `Tensor::launch` |  |
| not applicable | `Bool`, `BridgeTensor`, `Float`, `Int`, `Kind`, `TensorKind`, `Cast`, `Autodiff`, `Basic`, `FloatMath`, `Numeric`, `Ordered`, `kind::Transaction` | types and traits that mark the kind of tensor at compile time; in forja-rs the type is a value, `DType` |  |
| not applicable | `BroadcastArgs`, `MovedimArgs`, `ReshapeArgs`, `ZeroDimPlaceholders`, `IntoPadding`, `indexing/*` | argument conversions; forja-rs takes `&[usize]` and `isize` |  |
| not applicable | `BackendPrimitive`, `PrimitiveConversionError` | access to the internal tensors of a Burn backend |  |
| not applicable | `AllocationProperty`, `BackTrace`, `DeviceId` | internal pieces of CubeCL |  |
| not applicable | `flex32` | CubeCL type to let the GPU choose precision; in forja-rs you choose `F16`, `BF16` or `F32` |  |
| not applicable | `assert_shape`, `debug_assert_shape` | with dynamic rank, `assert_eq!(x.shape(), ..)` is enough |  |
| not applicable | `TensorCreationOptions` | each forja-rs constructor takes the device, and the type comes from the data (`Tensor::from_vec`, `Tensor::from_i32`, `Tensor::from_f64`, `Tensor::from_bytes`) or from `Tensor::to_dtype` |  |
| not applicable | `avg_pool2d_backward`, `avg_pool3d_backward`, `conv2d_weight_backward`, `max_pool2d_with_indices_backward`, `max_pool3d_with_indices_backward` | gradients that forja-rs computes inside `Tensor::backward` |  |
| not applicable | `avg_pool_output_size`, `conv_output_size`, `conv_transpose_output_size`, `interpolate3d_output_size`, `interpolate_output_size`, `max_pool_output_size` | shape computation; in forja-rs `ConvOptions` and `PoolOptions` do it internally |  |
| not applicable | `Device::{autodiff, gradient_checkpointing, gradient_checkpointing_strategy, inner, is_autodiff, without_autodiff}` | in forja-rs differentiation is enabled on the tensor, with `Tensor::requires_grad`, not on the device |  |
| not applicable | `Device::{configure, settings}` | default type of the device: it is global state, which changes the result of code that does not mention it. In forja-rs the type is that of the tensor |  |
| not applicable | `Device::memory_persistent_allocations` | separates the weights from the pieces that Burn carves out of large blocks; in forja-rs each tensor has its own buffer |  |
| not applicable | `Device::staging` | pinned memory to upload faster: measured, `cuda:0` uploads at 6.9 GB/s from ordinary memory, close to the bus limit of this machine (PCIe 4.0 with 4 lanes, 7.9) |  |
| not applicable | `Device::mode` | compiling the kernels without running them: one warm-up step is enough, and the disk cache keeps them for later startups |  |
| not applicable | `Device::as_dispatch` | access to Burn's internal piece |  |
| not applicable | `DeviceConfig` | default type of the device, see `Device::configure` |  |
| not applicable | `TunePruning` | saving to disk the variants chosen by measuring, see `autotune` |  |
| not applicable | `ExecutionModeGuard`, `ExecutionStatisticsReader` | compiling without running, see `Device::mode` |  |

## burn-std

Basic types that Burn re-exports.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `DType::{F64, I64, U64}` | `DType::F64`, `DType::I64` and `DType::U64`; operations compute in them on CPU and NPU, and in 32 bits on GPU: see `Device::computes` |  |
| equivalent | `TensorData` | vectors of 32 or 64 bits, or bytes, with `Tensor::from_vec`, `Tensor::from_f64`, `Tensor::to_vec`, `Tensor::to_vec_f64`, `Tensor::from_bytes` |  |
| equivalent | `Tolerance`, `TensorData::{assert_approx_eq, assert_eq, assert_within_range, assert_within_range_inclusive, check_approx_eq, check_eq}` | `Tolerance`, `Tensor::check_close`, `Tensor::assert_close` and `Tensor::assert_within` |  |
| equivalent | `ExecutionError` | `Error::OutOfMemory` and `Error::Device`, with `attempt` |  |
| equivalent | `Distribution`, `DistributionSampler`, `DistributionSamplerKind` | `Tensor::uniform`, `Tensor::randn`, `Tensor::normal` and `Tensor::bernoulli` |  |
| equivalent | `RandomKey` | `Rng`, which is saved with `Rng::state` |  |
| equivalent | `download_file_as_bytes` | `download::download` from forja-data: to a file, with a progress bar on a terminal and SHA-256 |  |
| equivalent | `AttentionModuleOptions`, `CausalAlignment` | `nn::AttentionOptions` and `nn::CausalAlignment` |  |
| equivalent | `AvgPoolOptions`, `MaxPoolOptions` | `PoolOptions` |  |
| equivalent | `ConvOptions`, `ConvTransposeOptions`, `DeformConvOptions`, `PaddedConvOptions` | `ConvOptions`, with different padding on each side |  |
| equivalent | `UnfoldOptions` | the arguments of `Tensor::unfold` |  |
| equivalent | `GridSampleMode`, `GridSampleOptions`, `GridSamplePaddingMode` | `GridMode`, `GridPadding`; also, cubic |  |
| equivalent | `CoordinateTransformMode` | `Coordinates`, with 6 modes |  |
| equivalent | `InterpolateMode` | `Interpolation`; Burn's Lanczos is `Interpolation::Lanczos` with `exclude_outside` |  |
| equivalent | `InterpolateMode::{Bicubic, Bilinear, Nearest, NearestExact}` | `Interpolation::Cubic`, `Interpolation::Linear`, `Nearest::Floor`, `Nearest::RoundPreferCeil` |  |
| equivalent | `Interpolate3dOptions`, `InterpolateOptions` | `Resize` and the arguments of `Tensor::resize` |  |
| equivalent | `IndexingUpdateOp` | `ScatterReduce`, which also has the mean |  |
| equivalent | `PadMode` | `PadMode`, which also has `Circular` |  |
| equivalent | `s`, `SliceOps`, `Slice`, `SliceArg`, `SliceIter` | `Slice` and `s!` |  |
| equivalent | `IntRange`, `IntRangeArg`, `IntRangeError` | `Tensor::arange` takes start, end and step |  |
| equivalent | `DistributedConfig`, `ReduceOperation`, `ReshardingTally`, `Sharding`, `Shards` | `Sharding` (`Whole`, `Split`, `Shared` and `Sum`), `collective::Combine`, `Tensor::from_shards` and `Device::exchanged` |  |
| equivalent | `BlockLayout`, `Calibration`, `QParamTensor`, `QParams`, `BlockExtent`, `BlockScale`, `BlockSize`, `QuantScheme`, `QuantStore`, `QuantValue`, `ScaleDtype` | `QuantScheme` with `Granularity` (tensor, axis or blocks of any shape), type of the codes and of the scale, and `Calibration`. One level of scales; the two of NVFP4 are in `BlockFormat` |  |
| same | `DType` | `DType`, with more types |  |
| not applicable | `DType::{Flex32, QFloat, finfo, is_int, is_uint, name}` | `Flex32` is from CubeCL; quantized types are normal types in forja-rs and the rest are queries on the `enum` |  |
| not applicable | `BoolDType`, `BoolStore`, `FloatDType`, `IntDType` | subsets of `DType` to tell them apart at compile time |  |
| not applicable | `DataError`, `TensorReadError`, `DeviceError`, `ShardingError`, `ShardsError` | errors of operations that in forja-rs are `panic!` or do not exist; see `ExecutionError` |  |
| not applicable | `DeviceSettings` | default type of the device, see `Device::configure` |  |
| not applicable | `BurnConfig`, `config` | global configuration from a file; forja-rs has no global state to configure |  |
| not applicable | `Element`, `ElementAdd`, `ElementComparison`, `ElementConversion`, `ElementEq`, `ElementLimits`, `ElementOrdered`, `ElementRandom`, `ToElement`, `Scalar` | generic number conversion; forja-rs uses `f32`, `i32` and bytes |  |
| not applicable | `ParamId` | parameters are identified by their name |  |
| not applicable | `TensorContainer` | internal gradient container; `Grads` |  |
| not applicable | `MetadataError`, `SmallVec`, `calculate_matmul_output`, `shape` | CubeCL shapes; in forja-rs a shape is `&[usize]` |  |
| not applicable | `QuantAcc`, `QuantConfig`, `QuantPropagation` | they say whether the result of operating with a quantized tensor comes out quantized. In forja-rs it always comes out in `F32`, as with Burn's default value |  |
| not applicable | `DecodedScales`, `QPARAM_ALIGN`, `QuantizedBytes`, `QuantizedPart`, `QuantizedPartsError`, `check_quantized_parts`, `coarser_scales_size`, `coarser_shape`, `inner_level`, `level_shape`, `params_shape`, `quantizable`, `quantized_data_len`, `scale_size`, `scale_to_dtype` | memory layout of Burn's quantized types; that of forja-rs is that of each format |  |

## burn-core

Modules, parameters, records and data loading.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `Module` | `nn::Module`: implemented by hand with `forward` and `params`, without `derive` |  |
| equivalent | `Module::{map, visit}` | `Module::params` and `Param::set` |  |
| equivalent | `Module::{into_record, load_file, load_record, save_file, try_load_file, try_load_record}` | `io::save_params`, `io::load_params` |  |
| equivalent | `Module::into_record_group` | `io::Remap::include` over `Module::params`, and `io::Remap::apply` before saving |  |
| equivalent | `Module::{collect_devices, devices, fork, num_params, to_device}` | `to_device`, `devices` and `num_params` methods of `ModuleExt`; fork is creating another model on the device and `copy_params_from` |  |
| equivalent | `Module::{freeze, freeze_group, no_grad, set_require_grad, set_require_grad_group, unfreeze, unfreeze_group}` | `ModuleExt` (`freeze`, `unfreeze`, `set_require_grad_group`...): a frozen parameter receives no gradient |  |
| equivalent | `Module::{train, valid}` | `train` and `eval` methods of `ModuleExt`, for all layers at once |  |
| equivalent | `Module::{quantize_weights, quantize_weights_group}` | `nn::Quantizer`, with `Quantizer::group` to select by name; it also rounds the layer inputs, on the fly or with calibrated scales |  |
| equivalent | `Module::{apply_lora, apply_qlora}` | `nn::apply_lora` with `LoraConfig` (name group and `quantize`) on `Linear`, `Conv`, `Conv2d` and `Embedding` |  |
| equivalent | `Module::apply_reparameterization` | `nn::Reparameterized`, which wraps the model |  |
| equivalent | `Lora`, `QLora`, `LoraAdapter` | `nn::Lora`, `nn::LoraConfig` (rank, `std`, name group, `quantize`) and `nn::LoraTarget` |  |
| equivalent | `Reparameterization`, `Reparameterizer` | `nn::Reparameterization` and `nn::Reparameterized` |  |
| equivalent | `Attribute`, `Content`, `DisplaySettings`, `ModuleDisplay`, `ModuleDisplayDefault`, `extract_type_name` | `ModuleExt::summary`, `Module::kind` and `Module::settings` |  |
| equivalent | `ModuleMapper`, `ModuleVisitor` | `ModuleExt::visit` walks the layers with their path and class; to change parameters, `Module::params` with `Param::set` or `Param::convert` |  |
| equivalent | `Config`, `ConfigError`, `config_to_json` | the `config!` macro (JSON with `to_json`, `from_json`, `save` and `load`); errors are `Error::Format` |  |
| equivalent | `Param` | `nn::Param` |  |
| equivalent | `Param::{base, consume, from_bool, from_data, from_tensor, initialized, into_value, val}` | `Param::new`, `Param::get` |  |
| equivalent | `Param::{map, with_value}` | `Param::set` |  |
| equivalent | `Param::set_require_grad` | `Param::set_require_grad` |  |
| equivalent | `Param::adapter` | `Linear::lora` |  |
| equivalent | `Param::reparameterization` | `nn::Reparameterized` |  |
| equivalent | `ParamMapper`, `Param::{load_mapper, save_mapper, transform_for_load, transform_for_save}` | `io::Remap::map` when loading (`io::Remap::load`) and before saving (`io::Remap::apply`); it is not attached to the parameter |  |
| equivalent | `RunningState` | a `Param` outside the optimizer, like `BatchNorm::running_mean` |  |
| equivalent | `ParamGroup` | `nn::ParamGroup`: by name (`ParamGroup::names`), by parts of the name (`ParamGroup::containing`), by pattern with `*` (`ParamGroup::glob`), by function (`ParamGroup::matching`) and by identity (`ParamGroup::of`, `ParamGroup::params`), with `ParamGroup::or` and `ParamGroup::except` |  |
| equivalent | `Quantizer` | `nn::Quantizer` |  |
| equivalent | `ModuleRecord`, `RecordError` | `io::load_params`, and `io::Remap::allow_partial` if keys are missing or left over |  |
| equivalent | `ModuleRecord::{cast_to_module_dtype, from_bytes, into_bytes, is_empty, len, load, save}` | `io::from_bytes`, `io::to_bytes`, `io::load`, `io::save`; on load it converts to the parameter's type |  |
| equivalent | `DTypePolicy` | `io::Remap::keep_file_dtype`; without it, it converts to the parameter's type |  |
| equivalent | `DataLoader`, `BatchDataLoader`, `MultiThreadDataLoader` | a single `DataLoader`, with `num_workers` 0 or more; the order does not depend on the number of threads |  |
| equivalent | `DataLoader::{expected_num_items, iter, num_items, slice, to_device}` | `DataLoader::to_device`, `DataLoader::slice`, `DataLoader::num_items`, `DataLoader::epoch_items`, `DataLoader::iter` |  |
| equivalent | `split_dataloader` | `split_loader` |  |
| equivalent | `DataLoaderBuilder::{new, set_device}` | `DataLoaderBuilder::device` and `DataLoader::builder` |  |
| equivalent | `MultiThreadDataLoader::with_prefetch` | `DataLoaderBuilder::prefetch` |  |
| equivalent | `Progress::{aggregate, items_processed, new, resolve_total, total, unit}` | `Progress` with `items` and `total`, which here is known in advance |  |
| equivalent | `DataLoaderIterator` | `Batches`, with `Batches::progress` |  |
| equivalent | `BatchStrategy`, `FixBatchStrategy` | `DataLoaderBuilder::strategy`, which cuts the indices of the epoch into batches; the fixed options are `batch_size` and `drop_last` |  |
| equivalent | `HiddenSignal`, `InputSignal`, `LayerParallelism`, `LayerSequence`, `OutputSignal`, `DistributedLayer`, `DistributedLayeredModel`, `HeldStage`, `StagedLayers`, `InputPart`, `MiddlePart`, `OutputPart`, `PipelineParts`, `InferencePipeline`, `DeviceMemory`, `LayerMemory`, `LayerPlacement`, `LayerStage`, `OutputMemory`, `PipelineSchedule`, `PipelineShape`, `StagePass`, `AutodiffSignal` | `parallel::Pipeline`, with one function per part instead of one trait per layer type: `Pipeline::run` for inference and `Pipeline::backward` for training. `placement::Placement` and `placement::Blocks` place the blocks according to memory, and `parallel::Order` and `parallel::Pass` give the order. Without a pipeline, `Tensor::to_device` between layers is enough |  |
| same | `Progress`, `Batcher`, `DataLoaderBuilder` | same name |  |
| not applicable | `Module::materialize` | forja-rs parameters are created when the layer is built, not when it is used |  |
| not applicable | `Param::{init_mapper, is_initialized, lazy_device, lazy_dtype, lazy_shape, uninitialized}` | lazy initialization: in forja-rs parameters exist from the start |  |
| not applicable | `Param::{from_mapped_value, id}` | identified by name |  |
| not applicable | `Parameter`, `ParameterValue`, `Ignored`, `Flag`, `list_param_ids` | pieces of Burn's `derive` |  |
| not applicable | `ParamGroupError` | forja-rs does not compile regular expressions: `ParamGroup::matching` takes the function that evaluates them |  |
| not applicable | `Message` | internal messages between Burn's threads |  |
| not applicable | `Cuda`, `ExtensionType`, `Wgpu`, `cuda`, `empty`, `Devices`, `serde` | names that Burn re-exports for its macros and extensions |  |

## burn-nn

The layers of forja-rs are `struct`s with public fields; the options that in Burn go in `XConfig` are arguments of `new` or fields.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `Elu`, `EluConfig`, `GLU`, `HardSigmoid`, `HardSigmoidConfig`, `HardSwish`, `LeakyRelu`, `LeakyReluConfig`, `Mish`, `Relu`, `Sigmoid`, `SiLU`, `Tanh` | the `Tensor` method of the same name; there is no layer for each activation |  |
| equivalent | `Gelu` | `Tensor::gelu_erf` and, approximated, `Tensor::gelu` |  |
| equivalent | `Hardtanh`, `HardtanhConfig`, `Relu6` | `Tensor::clamp` |  |
| equivalent | `Softplus`, `SoftplusConfig` | `Activation::Softplus` |  |
| equivalent | `Celu`, `CeluConfig`, `HardShrink`, `HardShrinkConfig`, `LogSigmoid`, `PRelu`, `PReluConfig`, `RRelu`, `RReluConfig`, `Selu`, `Shrink`, `ShrinkConfig`, `SoftShrink`, `SoftShrinkConfig`, `Softsign`, `Tanhshrink`, `Threshold`, `ThresholdConfig`, `ThresholdedRelu`, `ThresholdedReluConfig` | variants of `nn::Activation`; with weights or randomness, `nn::PRelu` and `nn::RRelu` |  |
| equivalent | `SwiGlu`, `SwiGluConfig` | `nn::SwiGlu` |  |
| equivalent | `Activation`, `ActivationConfig`, `Normalization`, `NormalizationConfig` | `nn::Activation`, `nn::Normalization` and `nn::NormKind`, readable from `config!` |  |
| equivalent | `Initializer` | `nn::Init`: the same distributions and also truncated normal |  |
| equivalent | `Initializer::{Constant, Normal, Ones, Uniform, Zeros}` | `Param::new` with `Tensor::full`, `Tensor::randn`, `Tensor::ones`, `Tensor::uniform` or `Tensor::zeros` |  |
| equivalent | `SwiGluConfig::{initializer, with_initializer}`, `MultiHeadAttentionConfig::{initializer, with_initializer}`, `Conv1dConfig::{initializer, with_initializer}`, `Conv2dConfig::{initializer, with_initializer}`, `Conv3dConfig::{initializer, with_initializer}`, `ConvTranspose1dConfig::{initializer, with_initializer}`, `ConvTranspose2dConfig::{initializer, with_initializer}`, `ConvTranspose3dConfig::{initializer, with_initializer}`, `DeformConv2dConfig::{initializer, with_initializer}`, `EmbeddingConfig::{initializer, with_initializer}`, `LinearConfig::{initializer, with_initializer}`, `BiRnnConfig::{initializer, with_initializer}`, `RnnConfig::{initializer, with_initializer}`, `BiGruConfig::{initializer, with_initializer}`, `GruConfig::{initializer, with_initializer}`, `BiLstmConfig::{initializer, with_initializer}`, `LstmConfig::{initializer, with_initializer}`, `TransformerDecoderConfig::{initializer, with_initializer}`, `TransformerEncoderConfig::{initializer, with_initializer}`, `PositionWiseFeedForwardConfig::{initializer, with_initializer}` | applied to the already created layer with `Init::apply` or `Init::apply_to`; without that, PyTorch's initialization |  |
| equivalent | `Reduction` | `loss::Reduction`; Auto is the mean, except in `kl_div`, where it is `Reduction::BatchMean`. The mean over axes, with `Tensor::mean_axes` on `Reduction::None` |  |
| equivalent | `CrossEntropyLoss`, `CrossEntropyLossConfig` | `loss::CrossEntropy`: smoothing, weights and ignored classes (pad_tokens and ignore_index go together in `ignore`), also for images; from probabilities instead of logits, `CrossEntropy::nll` of their logarithm |  |
| equivalent | `BinaryCrossEntropyLoss`, `BinaryCrossEntropyLossConfig` | `loss::bce`, `loss::bce_with_logits` and `loss::smooth_labels`. With several classes Burn splits the smoothing among all of them; here you choose it with `classes` |  |
| equivalent | `CTCLoss`, `CTCLossConfig` | `loss::Ctc` |  |
| equivalent | `RNNTLoss`, `RNNTLossConfig` | `loss::Rnnt` |  |
| equivalent | `MseLoss` | `loss::mse`, and `Tensor::mse` for the mean |  |
| equivalent | `LpLoss`, `LpLossConfig` | `loss::lp` |  |
| equivalent | `HuberLoss`, `HuberLossConfig` | `loss::huber` |  |
| equivalent | `SmoothL1Loss`, `SmoothL1LossConfig` | `loss::smooth_l1` |  |
| equivalent | `GaussianNLLLoss`, `GaussianNLLLossConfig` | `loss::gaussian_nll`; a variance smaller than `eps` keeps its gradient, as in PyTorch |  |
| equivalent | `PoissonNllLoss`, `PoissonNllLossConfig` | `loss::poisson_nll` |  |
| equivalent | `KLDivLoss`, `KLDivLossConfig` | `loss::kl_div` |  |
| equivalent | `HingeEmbeddingLoss`, `HingeEmbeddingLossConfig` | `loss::hinge_embedding` |  |
| equivalent | `MarginRankingLoss`, `MarginRankingLossConfig` | `loss::margin_ranking` |  |
| equivalent | `MultiMarginLoss`, `MultiMarginLossConfig` | `loss::multi_margin` |  |
| equivalent | `SoftMarginLoss` | `loss::soft_margin` |  |
| equivalent | `TripletMarginLoss`, `TripletMarginLossConfig` | `loss::triplet_margin`; it adds 1e-6 to the differences, like PyTorch, and Burn does not |  |
| equivalent | `CosineEmbeddingLoss`, `CosineEmbeddingLossConfig` | `loss::cosine_embedding` |  |
| equivalent | `MhaInput`, `MhaOutput`, `MultiHeadAttention`, `MultiHeadAttentionConfig` | `nn::MultiHeadAttention` and `nn::Masks`; in forja-rs masks true is visible, the reverse of Burn |  |
| equivalent | `CrossAttention`, `CrossAttentionCache`, `CrossAttentionConfig` | `nn::MultiHeadAttention::with_sizes`, `MultiHeadAttention::cross` and `nn::CrossCache` |  |
| equivalent | `MhaCache` | `nn::KvCache` (self) and `nn::CrossCache` (cross) |  |
| equivalent | `TensorCache` | `nn::KvCache` |  |
| equivalent | `GeneratePaddingMask`, `SeqLengthOption`, `generate_autoregressive_mask`, `generate_padding_mask` | `nn::padding_mask`, `nn::SeqLength` and `nn::autoregressive_mask`; true is visible |  |
| equivalent | `PositionalEncoding`, `PositionalEncodingConfig`, `generate_sinusoids` | `nn::PositionalEncoding` and `nn::sinusoids` |  |
| equivalent | `RotaryEncoding`, `RotaryEncodingConfig` | `nn::Rope`, with the positions as an argument instead of a fixed-size table |  |
| equivalent | `TransformerEncoder`, `TransformerEncoderConfig`, `TransformerEncoderInput`, `TransformerEncoderLayer`, `PositionWiseFeedForward`, `PositionWiseFeedForwardConfig` | `nn::TransformerEncoder`, `nn::TransformerEncoderLayer`, `nn::FeedForward` and `nn::TransformerConfig` |  |
| equivalent | `TransformerEncoderAutoregressiveCache`, `TransformerEncoderLayerAutoregressiveCache` | `TransformerEncoder::cache` (one `KvCache` per layer) and `TransformerEncoder::step` |  |
| equivalent | `TransformerDecoder`, `TransformerDecoderAutoregressiveCache`, `TransformerDecoderConfig`, `TransformerDecoderInput`, `TransformerDecoderLayer`, `TransformerDecoderLayerAutoregressiveCache` | `nn::TransformerDecoder`, `nn::TransformerDecoderLayer`, `nn::DecoderCache` and `TransformerDecoder::step` |  |
| equivalent | `Conv1d`, `Conv1dConfig`, `Conv2d`, `Conv2dConfig`, `Conv3d`, `Conv3dConfig` | `nn::Conv`, `nn::Conv2d` |  |
| equivalent | `ConvTranspose1d`, `ConvTranspose1dConfig`, `ConvTranspose2d`, `ConvTranspose2dConfig`, `ConvTranspose3d`, `ConvTranspose3dConfig` | `nn::ConvTranspose` |  |
| equivalent | `DeformConv2d`, `DeformConv2dConfig` | `nn::DeformConv2d` |  |
| equivalent | `PaddingConfig1d`, `PaddingConfig2d`, `PaddingConfig3d` | `ConvOptions::padding`; Same with `ConvOptions::same` and Valid without padding |  |
| equivalent | `PaddingConfig1d::{Explicit, Valid}`, `PaddingConfig2d::{Explicit, Valid}`, `PaddingConfig3d::{Explicit, Valid}` | `ConvOptions::padding` |  |
| equivalent | `AvgPool1d`, `AvgPool1dConfig`, `AvgPool2d`, `AvgPool2dConfig`, `AvgPool3d`, `AvgPool3dConfig` | `Tensor::avg_pool` with `PoolOptions` |  |
| equivalent | `MaxPool1d`, `MaxPool1dConfig`, `MaxPool2d`, `MaxPool2dConfig`, `MaxPool3d`, `MaxPool3dConfig` | `Tensor::max_pool` with `PoolOptions` |  |
| equivalent | `LpPool1d`, `LpPool1dConfig`, `LpPool2d`, `LpPool2dConfig` | `nn::LpPool` and `Tensor::lp_pool` |  |
| equivalent | `AdaptiveAvgPool1d`, `AdaptiveAvgPool1dConfig`, `AdaptiveAvgPool2d`, `AdaptiveAvgPool2dConfig`, `AdaptiveAvgPool3d`, `AdaptiveAvgPool3dConfig` | `nn::AdaptiveAvgPool` |  |
| equivalent | `Fold4d`, `Fold4dConfig`, `Unfold4d`, `Unfold4dConfig` | `Tensor::fold`, `Tensor::unfold` |  |
| equivalent | `Interpolate1d`, `Interpolate1dConfig`, `Interpolate2d`, `Interpolate2dConfig`, `Interpolate3d`, `Interpolate3dConfig` | `Tensor::resize`, one axis per call |  |
| equivalent | `InterpolateMode` | `Interpolation`; Burn's Lanczos is `Interpolation::Lanczos` with `exclude_outside` |  |
| equivalent | `InterpolateMode::{Cubic, Linear, Nearest, NearestExact}` | `Interpolation::Cubic`, `Interpolation::Linear`, `Interpolation::Nearest` |  |
| equivalent | `PixelShuffle`, `PixelShuffleConfig`, `PixelUnshuffle`, `PixelUnshuffleConfig` | `nn::PixelShuffle`, `nn::PixelUnshuffle` and the `Tensor` methods |  |
| equivalent | `CosineSimilarity`, `CosineSimilarityConfig`, `PairwiseDistance`, `PairwiseDistanceConfig` | `nn::CosineSimilarity` and `nn::PairwiseDistance` |  |
| equivalent | `Embedding`, `EmbeddingConfig` | `nn::Embedding`: `lookup` with a tensor of indices, `forward` with host indices |  |
| equivalent | `Dropout`, `DropoutConfig` | `nn::dropout`, with an explicit `Rng` |  |
| equivalent | `GaussianNoise`, `GaussianNoiseConfig` | `nn::GaussianNoise` |  |
| equivalent | `InstanceNorm`, `InstanceNormConfig` | `nn::GroupNorm` with one group per channel |  |
| equivalent | `LayerNormConfig::{bias, with_bias}` | `LayerNorm::without_bias` |  |
| equivalent | `LocalResponseNorm`, `LocalResponseNormConfig` | `nn::LocalResponseNorm`, with PyTorch's window (with an even size it differs from Burn by one channel) |  |
| equivalent | `BiLstm`, `BiLstmConfig`, `Lstm`, `LstmConfig` | `nn::Lstm`: initial state with `run_from`, and clipping, activations and `input_forget` in `CellOptions` |  |
| equivalent | `RnnState`, `LstmState`, `OptionalInitialLstmState` | the `h` and `c` tensors of `nn::lstm` |  |
| equivalent | `BiGru`, `BiGruConfig`, `Gru`, `GruConfig` | `nn::Gru`, multi-layer and bidirectional |  |
| equivalent | `BiRnn`, `BiRnnConfig`, `Rnn`, `RnnConfig` | `nn::Rnn`, multi-layer and bidirectional |  |
| same | `Linear`, `LinearConfig` | `nn::Linear` |  |
| same | `BatchNorm`, `BatchNormConfig` | `nn::BatchNorm` |  |
| same | `GroupNorm`, `GroupNormConfig` | `nn::GroupNorm`; without parameters, `nn::group_norm` |  |
| same | `LayerNorm`, `LayerNormConfig` | `nn::LayerNorm` |  |
| same | `RmsNorm`, `RmsNormConfig` | `nn::RmsNorm` |  |
| not applicable | `LinearLayout`, `SwiGluConfig::{layout, with_layout}`, `LinearConfig::{layout, with_layout}` | forja-rs always stores `[salida, entrada]`, like PyTorch |  |
| not applicable | `Identity` | with normal `struct`s it is enough not to call the layer |  |
| not applicable | `GateController` | internal piece of Burn's recurrent layers |  |

## burn-optim

forja-rs has the eleven optimizers of Burn, parameter groups, mixed precision and loss scaling; `tests/optim.rs` compares each one with PyTorch, timm or transformers.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| partial | `AccumulatorStorage`, `AdamMomentStorage`, `StatisticCodec`, `OptimizerStateStorage` | `state_dtype` stores the statistics in a floating-point type, the same for all; storing them quantized and choosing one type per statistic is missing | `t_1a6dd5e5` |
| equivalent | `GradientClipping`, `GradientClippingConfig` | `optim::clip_grad_norm`, `optim::clip_grad_norm_each`, `optim::clip_grad_value` |  |
| equivalent | `GradientClipping::Norm`, `GradientClippingConfig::Norm` | `optim::clip_grad_norm_each` |  |
| equivalent | `GradientClipping::{GlobalNorm, Value, clip_gradient}`, `GradientClippingConfig::{GlobalNorm, Value, init}` | `optim::clip_grad_norm`, `optim::clip_grad_value` |  |
| equivalent | `DynLrScheduler`, `LrScheduler`, `LrSchedulerConfig` | `Schedule`, a function of the step with no state to save |  |
| equivalent | `LrSchedulerConfig::{Composed, Noam}` | `Schedule::Product`, `Schedule::Sum`, `Schedule::Mean`, `Schedule::Noam` |  |
| equivalent | `ConstantLr`, `CosineAnnealingLrScheduler`, `CosineAnnealingLrSchedulerConfig`, `ExponentialLrScheduler`, `ExponentialLrSchedulerConfig`, `LinearLrScheduler`, `LinearLrSchedulerConfig`, `SequentialLrScheduler`, `SequentialLrSchedulerConfig`, `StepLrScheduler`, `StepLrSchedulerConfig` | `Schedule::Constant`, `Schedule::Cosine`, `Schedule::Exponential`, `Schedule::Linear`, `Schedule::Step`, `Schedule::Then` |  |
| equivalent | `ComposedLrScheduler`, `ComposedLrSchedulerConfig`, `SchedulerReduction` | `Schedule::Product`, `Schedule::Sum`, `Schedule::Mean`; the product multiplies the scheduler factors by the base rate |  |
| equivalent | `NoamLrScheduler`, `NoamLrSchedulerConfig` | `Schedule::Noam`, with the base rate as a factor |  |
| equivalent | `ModuleLrScheduler`, `ModuleLrSchedulerConfig`, `ModuleLearningRate` | one `Schedule` per group: `Groups::group_mut` and its `Optimizer::set_lr` |  |
| equivalent | `Momentum`, `MomentumConfig`, `MomentumState`, `Sgd`, `SgdConfig`, `SgdState` | `Sgd` with `Sgd::momentum`, `Sgd::dampening`, `Sgd::nesterov` and `Sgd::weight_decay`, like PyTorch's SGD |  |
| equivalent | `AdaptiveMomentumState`, `MomentRecord`, `AdamW`, `AdamWConfig`, `AdamWState` | `AdamW` with `AdamW::amsgrad` and the cautious decay `AdamW::cautious` |  |
| equivalent | `Adam`, `AdamConfig`, `AdamState` | `Adam` with `Adam::weight_decay` and `Adam::amsgrad` |  |
| equivalent | `WeightDecay`, `WeightDecayConfig`, `WeightDecayState` | the `weight_decay` field of `Sgd`, `Adam`, `AdaGrad` and `RmsProp`, which adds to the gradient the weight times that factor |  |
| equivalent | `Adafactor`, `AdafactorConfig`, `AdafactorState` | `Adafactor`, like that of transformers; its weight decay uses the scaled rate and Burn's uses `lr` |  |
| equivalent | `AccumulatorRecord`, `AdaGrad`, `AdaGradConfig`, `AdaGradState` | `AdaGrad` |  |
| equivalent | `Adan`, `AdanConfig`, `AdanState`, `AdaptiveNesterovMomentumState` | `Adan` |  |
| equivalent | `Lamb`, `LambConfig`, `LambState` | `Lamb` |  |
| equivalent | `LBFGS`, `LBFGSConfig`, `LBFGSState`, `LineSearchFn` | `Lbfgs`: `Lbfgs::minimize` with `Lbfgs::strong_wolfe`, and `Optimizer::step` for one iteration per batch |  |
| equivalent | `Lion`, `LionConfig`, `LionState` | `Lion` |  |
| equivalent | `AdjustLrFn`, `Muon`, `MuonConfig`, `MuonState` | `Muon` and `MuonLr`; the Newton-Schulz iteration runs in `f32` |  |
| equivalent | `CenteredState`, `RmsProp`, `RmsPropConfig`, `RmsPropMomentum`, `RmsPropMomentumState`, `RmsPropState`, `SquareAvgState` | `RmsProp` with `RmsProp::momentum` and `RmsProp::centered` |  |
| equivalent | `Optimizer` | the `optim::Optimizer` trait |  |
| equivalent | `OptimizerGroupSettings`, `ModuleOptimizer`, `OptimizerRecord` | `Groups`, with `Optimizer::state`, `Optimizer::load_state` and `io::save_checkpoint`; each group clips its own with `optim::clip_grad_norm` over its parameters |  |
| equivalent | `OptimizerPrecision`, `OptimizerManagedState`, `DirectWeights`, `FullMasterWeights`, `WeightStorage`, `ModuleOptimizer::with_precision` | `master_weights` and `state_dtype` of each optimizer; without them the step is rounded to the parameter's type |  |
| equivalent | `GradientsAccumulator`, `GradientsParams` | `Grads`, with `Grads::add` and `Grads::scale` to accumulate |  |
| equivalent | `GradientsParams::to_device`, `Optimizer::to_device` | `Grads::to_device`; the optimizer state follows its parameter on the next step |  |
| equivalent | `MultiGradientsParams`, `GradAdaptor`, `ModuleOptimizer::step_multi` | `Optimizer::step` accepts gradients from several devices in the same `Grads`, and each parameter takes the step on its own |  |
| equivalent | `TrainingPipeline` | `Pipeline::backward` |  |
| not applicable | `LearningRate`, `LrDecayState` | type alias |  |
| not applicable | `LrSchedulerClone`, `LrSchedulerRecord`, `CosineAnnealingLrSchedulerState`, `ExponentialLrSchedulerState`, `LinearLrSchedulerState`, `NoamLrSchedulerState`, `StepLrSchedulerState` | a stateless scheduler has nothing to save |  |
| not applicable | `optim::RecordState`, `optim::StateMappable`, `MappableOptimizer`, `DynOptimizer`, `DynState`, `mappable::StateMappable`, `OptimizerStateMapper`, `state::RecordState`, `StateSink`, `StateSource`, `join_index`, `join_path` | how Burn saves the state of an optimizer; in forja-rs it is `Optimizer::state` |  |

## burn-train

In the `crates/forja-train` crate, which is optional: the hand-written loop of `examples/mnist` still works.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `format_float` | `format_float`, which also writes 0 without an exponent and switches to scientific notation from 10 million |  |
| equivalent | `SupervisedTraining` | `Training`; `Learner` takes one step and `Training` does the whole training |  |
| equivalent | `SupervisedTraining::gradient_checkpointing` | `Tensor::checkpoint`, in the layers the model chooses |  |
| equivalent | `Learner::fork` | `Learner::new` accepts a `DataParallel`, and `Learner::shares` splits the batch |  |
| equivalent | `Learner::{load_scheduler, lr_step}` | `Learner::schedule`, `Learner::plateau` and `Learner::rates`; what they save goes in the checkpoint |  |
| equivalent | `LearnerModel`, `InferenceStep`, `TrainStep` | `Step`: the same method trains and validates, and a model can have one for each batch type |  |
| equivalent | `TrainOutput` | `Step::step` returns the output, and `Learner::backward` computes the gradients of its loss |  |
| equivalent | `OnOptimizerStep`, `OptimizerStepOutput` | `Learner::edit_grads` before the step; the rate is in `Context::lr` |  |
| equivalent | `TrainLoader`, `ValidLoader` | `DataLoader`; `DataLoader::shard` cuts it for several devices |  |
| equivalent | `EvaluationResult`, `LearnerSummary`, `LearnerSummaryConfig`, `summary::MetricEntry`, `MetricSummary`, `SummaryMetrics`, `LearningResult`, `EpochSummary` | `Report`, with the `History` of all epochs, which is printed as a table and read from the folder with `History::read` |  |
| equivalent | `Interruption` | `Interrupter::reason` |  |
| equivalent | `Evaluator`, `EvaluatorBuilder`, `EvaluationName` | `Evaluator`, with one name per test set |  |
| equivalent | `Checkpoint`, `Checkpointer`, `FileCheckpointer`, `LearningCheckpointer` | `Learner::save`, `Learner::load` and `checkpoint_path`: a single safetensors file with model, optimizer, scheduler, data, metrics and dropout generators |  |
| equivalent | `AsyncCheckpointer` | `Training` writes each checkpoint on another thread |  |
| equivalent | `CheckpointingAction`, `CheckpointingStrategy` | `Keep`, which says which epochs to keep |  |
| equivalent | `KeepLastNCheckpoints`, `MetricCheckpointingStrategy` | `KeepLast` and `KeepBest`; also `KeepEvery` and `KeepAll` |  |
| equivalent | `ComposedCheckpointingStrategy`, `ComposedCheckpointingStrategyBuilder` | a tuple of `Keep`: whatever any of them wants is kept |  |
| equivalent | `CloneEarlyStoppingStrategy`, `EarlyStoppingStrategy` | `StopRule` |  |
| equivalent | `MetricEarlyStoppingStrategy`, `StoppingCondition` | `NoImprovement`, with `NoImprovement::warmup` |  |
| equivalent | `CheckpointerError`, `TrainingError`, `MultiDeviceStepError`, `EventProcessorError`, `EventProcessorFailure`, `MetricError` | a single `Error` |  |
| equivalent | `WorkerFailure` | `Failure`, one per device in `Error::Step` |  |
| equivalent | `MultiDevicesTrainStep`, `MultiTrainOutput`, `ExecutionStrategy` | `Learner::new` accepts a `DataParallel`; the metrics receive each piece of the batch |  |
| equivalent | `EvalMetricRegistration`, `EvalTextMetricRegistration`, `TrainMetricRegistration`, `TrainTextMetricRegistration`, `MetricRegistration`, `TextMetricRegistration` | `Training::metric`, `Training::metric_train`, `Training::metric_valid` and `Evaluator::metric`, one call per metric |  |
| equivalent | `MetricMetadata` | `Context` |  |
| equivalent | `MetricAttributes`, `MetricDefinition`, `NumericAttributes` | `Metric::unit` and `Metric::higher_is_better`, which `Info` gathers |  |
| equivalent | `base::MetricEntry`, `NumericEntry`, `SerializedEntry`, `MetricState` | `Reading`, and `Metric::text` for what is not a number |  |
| equivalent | `Numeric`, `FormatOptions`, `NumericMetricState` | `Mean`; `Metric::value` and `Metric::running` give the epoch value and the one shown midway |  |
| equivalent | `PredictionAccumulatorState` | a metric keeps the tensors it receives in `Metric::update` and computes in `Metric::value` |  |
| equivalent | `MetricId`, `MetricName` | the name of the metric, which cannot be repeated |  |
| equivalent | `LossMetric`, `LearningRateMetric` | `Loss` and `LearningRate` |  |
| equivalent | `Aggregate`, `Direction` | `History::value` gives the epoch mean and `Info::higher_is_better` the direction |  |
| equivalent | `EventStore`, `EventStoreClient` | `History::best`, `History::value` and `History::last` |  |
| equivalent | `ProgressSnapshot`, `EvaluationItem`, `EvaluatorEvent`, `LearnerEvent`, `TrainingItem`, `Event`, `MetricsUpdate`, `NumericMetricUpdate` | `Event`, with `Position`, `BatchRow` and `Running` |  |
| equivalent | `Logger`, `MetricLogger`, `EvaluationProgressLogger`, `TrainingProgressLogger`, `MetricsRenderer`, `MetricsRendererEvaluation`, `MetricsRendererTraining` | `Observer`, a trait with one method |  |
| equivalent | `FileApplicationLoggerInstaller`, `FileLogger`, `FileMetricLogger` | `FileLogger`: two tables, per epoch and per batch, and a text log |  |
| equivalent | `InMemoryLogger`, `InMemoryMetricLogger` | `MemoryLogger` |  |
| equivalent | `CliMetricsRenderer`, `default_renderer` | `Plain`, the output without a terminal; with the `tui` feature and a terminal the dashboard is used |  |
| equivalent | `TuiMetricsRendererWrapper` | `Tui` |  |
| equivalent | `ItemLazy` | `Metric::measure` leaves the values on the device and many batches are read together |  |
| equivalent | `ModuleSharder`, `MultiDeviceOptim`, `Learner::grad_sharded`, `ExecutionStrategy::{DistributedDataParallel, ddp}` | `Learner::processes` trains across processes, `DataParallel::spread` splits the optimizer's parameters, and with `Param::shard` the gradients and the state come out already split |  |
| equivalent | `AccuracyMetric` | `Accuracy`, from forja-train |  |
| equivalent | `TopKAccuracyInput`, `TopKAccuracyMetric` | `TopKAccuracy`, from the forja-metrics crate, with `ClassInput`; each metric of that crate is a forja-train `Metric` |  |
| equivalent | `FBetaScoreMetric`, `HammingScore`, `HammingScoreInput`, `PrecisionMetric`, `RecallMetric` | `ClassScore`; the decision is `Decision` and the inputs `ClassInput` |  |
| equivalent | `ClassReduction`, `ConfusionStatsInput`, `ConfusionStatsState` | `ClassInput`, `ClassScore` and `Average` |  |
| equivalent | `MatthewsCorrelationCoefficientMetric` | `Mcc` |  |
| equivalent | `AucPrMetric`, `AurocMetric` | `Curve::auroc` and `Curve::auc_pr` |  |
| equivalent | `MaeMetric`, `MseMetric`, `RegressionInput` | `MeanError`, with `Pair` |  |
| equivalent | `R2ScoreMetric` | `R2Score` |  |
| equivalent | `PerplexityInput`, `PerplexityMetric` | `Perplexity`, with `Logits` |  |
| equivalent | `BleuInput`, `BleuScore`, `BleuSmoothing` | `Bleu` and `Smoothing`, with `Tokens` or text |  |
| equivalent | `RougeLInput`, `RougeLScore` | `RougeL` |  |
| equivalent | `CerInput`, `CharErrorRate`, `WerInput`, `WordErrorRate` | `ErrorRate::cer` and `ErrorRate::wer` |  |
| equivalent | `IterationSpeedMetric` | `IterationSpeed` |  |
| equivalent | `CpuTemperature`, `CpuUse`, `CudaMetric`, `CpuMemory` | `System`: CPU usage and temperature, memory, and usage, memory, temperature and power of any GPU |  |
| equivalent | `DiceInput`, `DiceMetric`, `DiceMetricConfig` | `Dice`, with `Pair` |  |
| equivalent | `PsnrInput`, `PsnrMetric`, `PsnrMetricConfig` | `psnr` and `Psnr`; the mean over a training run is `ImageMean` |  |
| equivalent | `SsimInput`, `SsimMetric`, `SsimMetricConfig` | `ssim` and `Ssim`, like torchmetrics: with the image reflected at the borders |  |
| equivalent | `MsSsimInput`, `MsSsimMetric`, `MsSsimMetricConfig` | `ms_ssim` and `MsSsim` |  |
| equivalent | `AlexFeatureExtractor`, `Lpips`, `LpipsAlex`, `LpipsConfig`, `LpipsNet`, `LpipsSqueeze`, `LpipsVgg`, `FireModule`, `SqueezeFeatureExtractor`, `VggFeatureExtractor` | `Lpips` and `LpipsNet`; the networks are internal to the crate |  |
| equivalent | `get_backbone_weights_url`, `get_lpips_weights_url`, `load_pretrained_weights`, `try_load_pretrained_weights` | `fetch`, `Weights` and the `download`s of each metric, with SHA-256 |  |
| equivalent | `Dists`, `DistsConfig` | `Dists` |  |
| equivalent | `InceptionV3FeatureExtractor`, `Fid`, `FidConfig` | `Fid` and `InceptionV3` |  |
| equivalent | `ClipOutput`, `ClipVisualEncoder`, `ClipVisualEncoderConfig`, `AfineDHead`, `AfineDHeadConfig`, `AfineQHead`, `AfineQHeadConfig`, `Afine`, `AfineConfig` | `Afine`; its weights are for non-commercial use |  |
| equivalent | `OffPolicyConfig` | `OffPolicyConfig`; the evaluation interval and episodes are `RlTraining::epoch_steps` and `RlTraining::eval_episodes` |  |
| equivalent | `AgentEnvLoop` | `EnvLoop` |  |
| equivalent | `AgentEnvBaseLoop` | `LockstepLoop`, which also serves several environments with a single pass of the policy |  |
| equivalent | `AgentEnvAsyncLoop`, `AsyncAgentEnvLoopConfig`, `MultiAgentEnvLoop` | `AsyncEnvLoop`, with one or several environments |  |
| equivalent | `RLTraining` | `RlTraining`, in the forja-rl crate |  |
| equivalent | `OffPolicyStrategy`, `RLStrategies` | `RlTraining::off_policy` |  |
| equivalent | `CustomRLStrategy`, `RLStrategy` | `Strategy` and `RlTraining::strategy` |  |
| equivalent | `RLResult` | `Report`; the policy stays in the `PolicyLearner` |  |
| equivalent | `RLCheckpointer` | `RlTraining::checkpoints`, with `PolicyLearner::save` and `PolicyLearner::load` |  |
| equivalent | `AgentEvaluationEvent`, `RLEvent`, `RLEventProcessor` | `Monitor`, and the same `Event`s as forja-train |  |
| equivalent | `AgentMetricRegistration`, `AgentTextMetricRegistration`, `EpisodeMetricRegistration`, `EpisodeTextMetricRegistration` | `RlTraining::metric_train`, `RlTraining::metric_agent` and `RlTraining::metric_episode` |  |
| same | `Interrupter`, `Learner`, `ClassificationOutput`, `MultiLabelClassificationOutput`, `RegressionOutput`, `SequenceOutput`, `Adaptor`, `Metric`, `LossInput`, `Split` | same name |  |
| same | `AccuracyInput` | same name |  |
| same | `TimeStep`, `Trajectory`, `EpisodeSummary`, `CumulativeRewardInput`, `CumulativeRewardMetric`, `EpisodeLengthInput`, `EpisodeLengthMetric`, `ExplorationRateInput`, `ExplorationRateMetric` | same name |  |
| not applicable | `AsyncLogger` | writing a few lines a few times per second does not slow down training; a custom `Observer` can start its own thread |  |
| not applicable | `SupervisedTrainingEventProcessor`, `AsyncProcessorEvaluation`, `AsyncProcessorTraining`, `EventProcessorEvaluation`, `EventProcessorTraining` | the thread that computes Burn's metrics; in forja-rs they are read in groups on the training thread |  |
| not applicable | `EvaluatorComponentTypes`, `EvaluatorComponentTypesMarker`, `TrainingComponents` | internal types that tie Burn's generics together |  |
| not applicable | `CustomLearningStrategy`, `SupervisedLearningStrategy`, `TrainingStrategy` | changing the loop from inside; in forja-rs you write another one with `Learner::step` or with `Learner::backward` and `Learner::update` |  |
| not applicable | `ApplicationLoggerInstaller` | installs a global `tracing` logger; forja-rs uses none |  |
| not applicable | `RLAgentRecord`, `RLComponentsMarker`, `RLComponentsTypes`, `RLEventProcessorType`, `RLPolicyRecord`, `RLComponents` | types that tie Burn's generics together |  |

## burn-dataset

In the `crates/forja-data` crate, with each source behind a feature.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `Dataset::{get, get_many, is_empty, iter, len}` | `Dataset::get`, `Dataset::get_many`, `Dataset::len`, `Dataset::iter`; an out-of-range index is an error and not a `panic` |  |
| equivalent | `SizeConfig::{Default, source}` | `SizeConfig::Source` |  |
| equivalent | `InMemDataset`, `InMemDataset::{from_csv, from_dataset, from_json_rows, new}` | `InMemory`, with `InMemory::from_csv` and `InMemory::from_json_rows` |  |
| equivalent | `FakeDataset` | `FromFn`: the items are computed by a function of the index |  |
| equivalent | `DatasetIterator` | `Iter` |  |
| equivalent | `DataframeDatasetError`, `DatasetError`, `Result`, `SqliteDatasetError`, `RowError`, `TextLoaderError`, `ImporterError`, `ImageLoaderError` | a single `Error` and its `Result` |  |
| equivalent | `Mapper`, `MapperDataset` | `Transform::map`, with a function |  |
| equivalent | `ComposedDataset` | `Concat` |  |
| equivalent | `PartialDataset` | `Transform::slice` and `Transform::split` |  |
| equivalent | `SelectionDataset`, `ShuffledDataset` | `Transform::select` and `Transform::shuffled`, which give a `Selection` |  |
| equivalent | `SamplerDataset`, `SamplerDatasetOptions` | `Transform::sample`, which samples when it is built, and `DataLoaderBuilder::sample`, which samples again each epoch |  |
| equivalent | `RngSource` | a 64-bit seed; it is not seeded from the system, so everything can be repeated |  |
| equivalent | `Window`, `Windows`, `WindowsDataset`, `WindowsIterator` | `Transform::windows` |  |
| equivalent | `DataframeDataset` | `FrameDataset` over its own `Frame`, read from CSV or Parquet; it does not take a Polars DataFrame |  |
| equivalent | `SqliteDataset` | `SqliteDataset`, with the system library; it reads the files that Burn writes |  |
| equivalent | `SqliteDataset::{db_file, from_db_file, split}` | `SqliteDataset::open` |  |
| equivalent | `SqliteDatasetStorage`, `SqliteDatasetWriter` | `SqliteWriter`, with the file path: `SqliteWriter::write` and `SqliteWriter::finish` |  |
| equivalent | `HuggingfaceDatasetLoader` | `HuggingFace`: downloads the Parquet from the Hub, checks its SHA-256 and converts it to SQLite, without Python |  |
| equivalent | `MnistDataset`, `MnistItem` | `datasets::mnist` and `MnistItem`, with the pixels as bytes |  |
| equivalent | `CifarDataset`, `CifarType` | `datasets::cifar10` and `datasets::cifar100`, from the original binary files |  |
| equivalent | `AgNewsDataset`, `AgNewsItem` | `datasets::ag_news` and `AgNewsItem`, with the class as a number |  |
| equivalent | `SpeechCommandClass`, `SpeechCommandsDataset`, `SpeechItem`, `SpeechItemRaw` | `SpeechCommands` and `SPEECH_WORDS`, from the official v0.02 archive and with torchaudio's splits |  |
| equivalent | `TextData`, `TextDatasetItem`, `TextFolderDataset` | `TextFolder` and `TextItem` |  |
| equivalent | `Annotation`, `ImageDatasetItem`, `ImageFolderDataset`, `PixelData`, `PixelDepth`, `SegmentationMask` | `ImageFolder`, `ImageItem`, `Pixels` and `Annotation` |  |
| equivalent | `ImageFolderDataset::{new_classification, new_classification_with, new_classification_with_items}` | `ImageFolder::classification`, `ImageFolder::classification_with`, `ImageFolder::classification_items` |  |
| equivalent | `ImageFolderDataset::{new_coco_detection, new_multilabel_classification_with_items, new_segmentation_with_items}` | `ImageFolder::multilabel_items`, `ImageFolder::segmentation_items`, `ImageFolder::coco_detection` |  |
| same | `Dataset`, `SizeConfig`, `iota`, `shuffled_indices`, `BoundingBox` | same name |  |
| not applicable | `HuggingfaceDatasetLoader::{with_huggingface_cache_dir, with_huggingface_data_dir, with_trust_remote_code, with_use_python_venv}` | options of the Python library |  |
| not applicable | `ImporterError::{FailToDownloadPythonDependencies, PythonNotInstalled, VenvNotInitialized}` | Burn downloads from Hugging Face with Python; forja-rs reads the Parquet without it |  |
| not applicable | `SpeechCommandClass::{Other, Silence}`, `SpeechItemRaw::is_unknown` | classes of the Hugging Face version, which is no longer published in Parquet; the official archive only has the 35 words |  |

## burn-store

Loading and saving weights.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `SafetensorsEntry`, `SafetensorsStore`, `SafetensorsStoreError` | `io::load`, `io::save` and `io::Remap` to rename, filter, transpose and load partially |  |
| equivalent | `SafetensorsStore::{File, Memory, from_bytes, from_file, get_bytes, overwrite}` | `io::load`, `io::save`, `io::from_bytes`, `io::to_bytes` |  |
| equivalent | `SafetensorsStore::{clear_metadata, default_metadata, metadata}` | `io::save_with_metadata` and `io::read_metadata` |  |
| equivalent | `from_pytorch`, `PytorchStore`, `PytorchStoreError` | `io::PtFile` with `io::Remap` |  |
| equivalent | `BurnToPyTorchAdapter`, `PyTorchToBurnAdapter` | the names and shapes of forja-rs are already PyTorch's; to and from Burn, `io::Remap::rename` and `io::Remap::transpose` |  |
| equivalent | `BurnpackStore` | `io::BurnPack` and `io::burnpack::save` |  |
| equivalent | `PathFilter`, `KeyRemapper`, `map_indices_contiguous`, `map_indices_contiguous_except` | `io::Remap::include`, `io::Remap::exclude`, `io::Remap::rename`, `io::Remap::contiguous_indices` and `io::Remap::contiguous_indices_except` |  |
| equivalent | `ChainAdapter`, `IdentityAdapter`, `ModuleAdapter`, `ModuleContext` | `io::Remap::map`, by name pattern and chainable |  |
| equivalent | `FloatCastAdapter`, `HalfPrecisionAdapter` | `Param::convert`; on load, it converts to the parameter's type |  |
| equivalent | `Applier`, `ApplyError`, `ApplyResult` | `io::Report`, which `io::Remap::load` returns |  |
| equivalent | `Collector`, `ModuleSnapshot`, `ModuleStore` | `Module::params` with `io::save_params` and `io::load_params` |  |
| equivalent | `NoGrouping`, `QuantizedGroup`, `TensorGrouping` | `nn::QuantLinear` brings together codes and scales from GPTQ, AWQ, bitsandbytes and NVFP4; there is no mechanism for custom groupings |  |
| not applicable | `SafetensorsDtype` | type of the `safetensors` crate |  |
| not applicable | `MaybeSendSync`, `data_len`, `deferred`, `from_data`, `from_tensor`, `into_data`, `map_data`, `to_data`, `StoreTensor` | internal lazy reading; in forja-rs `io::gguf` reads each tensor when it is requested |  |

## burn-vision

In the `crates/forja-vision` crate, except `Tensor::nms`, which the ONNX importer also uses.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `ColorConversion` | `color::rgb_to_gray`, `gray_to_rgb`, `rgb_to_hsv` and `hsv_to_rgb` |  |
| equivalent | `BoxBlur`, `BoxBlurConfig`, `MedianBlur`, `MedianBlurConfig`, `filter2d`, `median` | `filter2d`, `box_blur`, `median_blur` and `Blur`, which applies them at random to a whole batch with the `Rng` passed to it |  |
| equivalent | `BorderType`, `MorphOptions`, `MorphOptionsBuilder`, `Morphology` | `erode` and `dilate` with `Morphology` and `Border`; the images are `[n, c, h, w]`, and not `[h, w, c]` |  |
| equivalent | `KernelShape`, `create_structuring_element`, `Point`, `Size` | `Element::rectangle`, `Element::cross`, `Element::ellipse` and `Element::anchored`, with rows before columns |  |
| equivalent | `ConnectedStats`, `ConnectedStatsOptions`, `Connectivity`, `ConnectedComponents` | `connected_components`, which always numbers from 1 without gaps and gives the boxes (`Component`); computed on the CPU |  |
| equivalent | `NmsOptions`, `Nms` | `Tensor::nms` and `Nms`, in the core; computed on the CPU |  |
| equivalent | `BatchDisplayOpts`, `ColorDisplayOpts`, `ImageDimOrder`, `TensorDisplayOptions`, `save_tensor_as_image` | `Picture`, with `Layout`, `Colors` and `Batch`, and the `image` feature. A single channel comes out in gray and not in red, and without `range` the values go from 0 to 1 instead of being normalized |  |
| equivalent | `Transform2D` | `Affine::warp`, with the same coordinates from -1 to 1, and `Affine::warp_pixels`, in pixels |  |
| equivalent | `GramMatrixLoss`, `GramMatrixLossConfig` | `loss::gram_matrix`, the loss of one layer. The network (VGG-19) and the weights of each layer are provided by whoever uses it: a model does not go in forja-rs |  |
| not applicable | `dispatch_bool_dtype`, `dispatch_int_dtype`, `BoolVisionOps`, `ConnectedStatsPrimitive`, `ConnectedStatsPrimitiveMetadata`, `FloatVisionOps`, `IntVisionOps`, `VisionBackend` | what a Burn backend implements |  |

## burn-signal

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `cfft`, `ifft`, `irfft`, `rfft` | `Tensor::dft`, of any length and over any axis |  |
| equivalent | `StftOptions`, `stft` | `Tensor::stft_with` and `Stft`; `Tensor::stft` is the uncentered case |  |
| same | `istft` | same name |  |
| same | `blackman_window`, `hamming_window`, `hann_window` | same name |  |
| not applicable | `register_fft_ops`, `SignalOps` | what a Burn backend implements |  |

## burn-linalg

They are methods of `Tensor`. Where each factorization is computed: docs/BACKENDS.md.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `cosine_similarity` | `Tensor::cosine_similarity`, which removes the axis, like PyTorch |  |
| equivalent | `diag` | `Tensor::diagonal` |  |
| equivalent | `outer`, `outer_dim` | `Tensor::outer`, with the axis |  |
| equivalent | `Norm`, `l0_norm`, `l0_norm_dims`, `l1_norm`, `l1_norm_dims`, `l2_norm`, `l2_norm_dims`, `lp_norm`, `lp_norm_dims`, `max_abs_norm`, `max_abs_norm_dims`, `min_abs_norm`, `min_abs_norm_dims`, `vector_norm_dims` | `Tensor::vector_norm`, with p as a number (0, 1, 2, infinity...) and the axes |  |
| equivalent | `vector_normalize` | `Tensor::vector_normalize` |  |
| same | `cholesky`, `det`, `lu`, `matvec`, `qr`, `solve`, `svd`, `trace`, `vector_norm` | same name |  |
| not applicable | `LinalgOps` | what a Burn backend implements |  |

## burn-rl

In the optional crate `crates/forja-rl`.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `LearnerTransitionBatch` | `TransitionBatch` |  |
| equivalent | `RLTrainOutput` | `PolicyLearner::train` gives its output, and `PolicyLearner::state`, the weights |  |
| equivalent | `ToAction`, `ToObservation` | Rust type conversions: the observation comes from the environment state, and its action from that of the policy |  |
| equivalent | `SliceAccess` | `Batchable`: the memory stores the values and builds the tensor when the batch is drawn |  |
| same | `Environment`, `EnvironmentInit`, `StepResult`, `AsyncPolicy`, `ActionContext`, `Batchable`, `Policy`, `PolicyLearner`, `PolicyState`, `Transition`, `TransitionBatch`, `TransitionBuffer` | same name |  |

## burn-shard

Experimental in Burn too.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| partial | `CollectiveOpHandler`, `CollectiveOpRegistry`, `CustomOpPlan`, `CustomOpRule`, `ShardCustomOps` | custom kernels run on `Device::sharded` by gathering their inputs first; being able to give a splitting rule for them is missing | `t_c3bc3d7f` |
| equivalent | `ShardBackend`, `CollectiveMember`, `MemberDevice`, `ShardError`, `ShardedComputeDevice`, `SplitGathers`, `ConvPass`, `Linearity`, `OpKind`, `ReducedDims`, `ReductionKind` | `Device::sharded`: a device made of several. The rules are in its backend, one per operation, and do not depend on a registry |  |

## burn-remote

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| missing | `DrainStatus` | stop accepting clients and wait for those present | `t_9de9f3c6` |
| partial | `OpClass`, `TelemetryEvent`, `TelemetryProbe`, `TelemetrySubscription`, `TrafficAggregator`, `classify` | `Traffic` and `Event` give bytes, requests and waits; the breakdown by operation type is missing | `t_9de9f3c6` |
| partial | `TensorRef`, `TransferPhase`, `TransferScope` | `Backend::receive` copies between devices of one server; direct copy between two servers and its phases are missing | `t_9de9f3c6` |
| equivalent | `RemoteBackend`, `RemoteChannel`, `RemoteDevice`, `BackendServer` | the forja-remote crate: `Host` and `Options` on the client, `Server` and `Serving` on the server |  |
| equivalent | `Credential`, `EmptyToken`, `TokenAuthorizer` | `Token`, which does not travel: each side proves that it knows it. A short or empty one is an error |  |
| equivalent | `AllowAll`, `AuthorizationRequest`, `ClientId`, `PeerAuthorizer` | `Server::authorize` takes a `Caller` and returns an `Access`; without a token only the machine itself gets in |  |
| equivalent | `CustomOpClient` | `Server::kernel` and `Server::trust_kernels`; the client uses `Tensor::launch` |  |
| equivalent | `DeviceQueryError`, `DeviceQueryId` | `Host::offers`, `Device::free_memory` and `Device::memory_usage` |  |
| equivalent | `ConnectError`, `ServeError` | `Error::Device`, with the reason in the text |  |
| equivalent | `ServerLogging` | `Server::watch` with `Event`; the forja-serve program writes them |  |
| equivalent | `Transport`, `WebSocketTransport` | TCP, and WebSocket for the browser, on the same port; the transport cannot be changed |  |
| not applicable | `FusionSnapshot`, `GraphOp` | sending already fused graphs: the server fuses the operations it receives |  |
| not applicable | `Endpoint`, `EndpointAddr`, `EndpointId`, `RelayUrl`, `IrohHost`, `IrohIdentity`, `BURN_REMOTE_ALPN`, `RemoteProtocol`, `InvalidRelays`, `IrohRelays`, `IrohTransport` | Iroh peer-to-peer transport: it depends on a very large library; TCP and WebSocket are enough, and an SSH tunnel or a VPN encrypts and gets through routers |  |

## burn-router

Piece with which Burn mixes devices: it forwards each operation to its backend.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| partial | `RouterGraph`, `Graph`, `TensorInterpreter` | `Graph::capture` records and `Session` replays; launching the stretch all at once is missing | `t_b9bfa84e` |
| equivalent | `BackendRouter`, `MultiBackendBridge`, `RouterChannel`, `RouterClient` | `Host`, from the forja-remote crate, sends the operations to another process; `Tensor::to_device` moves tensors between devices of any kind |  |
| not applicable | `binary_bool_ops`, `binary_float_cmp_ops`, `binary_float_ops`, `binary_int_cmp_ops`, `binary_int_ops`, `TensorHandle`, `Client`, `RouterClientRegistration`, `get_client`, `register_scoped_client`, `ExternalBridge`, `ExternalChannel`, `ExternalClient`, `ExternalDevice`, `ExternalDeviceError`, `RouterFuser`, `RouterFusionRuntime`, `RouterGraphExecution`, `RouterGraphExecutionState`, `InterpreterContext`, `reduce_float2int_dim_ops`, `reduce_float_dim_ops`, `reduce_int_dim_ops`, `scalar_float2int_ops`, `scalar_float_cmp_ops`, `scalar_float_dim_ops`, `scalar_float_ops`, `scalar_int_cmp_ops`, `scalar_int_dim_ops`, `scalar_int_ops`, `RouterTensor`, `unary_float_ops`, `unary_int_ops` | internal infrastructure; in forja-rs each tensor carries its `Device` and calls the `Backend` trait directly |  |
| not applicable | `CustomOpConflict`, `CustomOpHandler`, `CustomOpRegistry`, `HandlerSource`, `CustomOperation` | custom operations through the router; `custom::register` and `custom::lookup` |  |

## burn-fusion

The traits are internal: what counts is the function they provide, fusing separate operations.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `Client`, `FuserProperties`, `FuserStatus`, `Fusion`, `FusionBackend`, `FusionDevice`, `FusionHandle`, `FusionRuntime`, `NumOperations`, `OperationFuser`, `OperationRan`, `Optimization`, `get_client`, `GlobalFusionClient`, `TensorSpec`, `BlockOperations`, `FusionObservation`, `FusionObserver`, `UnfusedOp`, `Collective`, `CollectivePart`, `Context`, `ScalarId`, `Operation`, `FallbackOp`, `OrderedExecution`, `MultiStream`, `FusionTensor` | `Fusion`, `Device::set_fusion` and `Device::fusion_counts`: kernels generated in CUDA, HIP, OpenCL and WGSL. No queue: each pending result remembers its operation |  |
| not applicable | `binary_float_cmp_ops`, `binary_float_ops`, `binary_int_cmp_ops`, `binary_int_ops`, `IrBackend`, `memory_checks`, `NoOp`, `reduce_ops`, `scalar_float2int_ops`, `scalar_float_cmp_ops`, `scalar_float_ops`, `scalar_int_cmp_ops`, `scalar_int_ops`, `StreamId`, `unary_float_ops`, `unary_int_ops` | macros and pieces for writing Burn's fusion |  |

## burn-capture

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `CaptureBackend`, `CaptureBridge`, `CaptureChannel`, `CaptureClient`, `CaptureDevice`, `CaptureError`, `CaptureScope`, `CaptureTensor`, `CapturedGraph`, `CompletedCaptureScope`, `IntoCaptureOutputs` | `Device::capture` and `Graph::capture`, which gives a `graph::Graph` for `Session` |  |

## burn-ir

Intermediate representation of Burn's operations.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `CapturedGraphId`, `GraphBindings`, `GraphBoundary`, `GraphId`, `GraphIr`, `ActivationOperationIr`, `BaseOperationIr`, `BoolOperationIr`, `FloatOperationIr`, `InitOperationIr`, `IntOperationIr`, `ModuleOperationIr`, `NumericOperationIr`, `OperationIr`, `TensorIr` | `graph::Graph`, `graph::Node` and `graph::Value`, with ONNX names; they come from a file or from `Graph::capture` |  |
| not applicable | `HandleKind`, `IrBackend`, `TensorHandle`, `IrError`, `Handle`, `HandleContainer`, `TensorError`, `AdaptiveAvgPool1dBackwardOpIr`, `AdaptiveAvgPool1dOpIr`, `AdaptiveAvgPool2dBackwardOpIr`, `AdaptiveAvgPool2dOpIr`, `AdaptiveAvgPool3dBackwardOpIr`, `AdaptiveAvgPool3dOpIr`, `ArangeOpIr`, `AttentionBackwardOpIr`, `AttentionOpIr`, `AttentionOptionsIr`, `AttentionWithLogsumexpOpIr`, `AvgPool1dBackwardOpIr`, `AvgPool1dOpIr`, `AvgPool2dBackwardOpIr`, `AvgPool2dOpIr`, `AvgPool3dBackwardOpIr`, `AvgPool3dOpIr`, `BatchNormOpIr`, `BinaryOpIr`, `CastOpIr`, `CatOpIr`, `ClampOpIr`, `Conv1dBiasBackwardOpIr`, `Conv1dOpIr`, `Conv1dOptionsIr`, `Conv1dWeightBackwardOpIr`, `Conv1dXBackwardOpIr`, `Conv2dBiasBackwardOpIr`, `Conv2dOpIr`, `Conv2dOptionsIr`, `Conv2dWeightBackwardOpIr`, `Conv2dXBackwardOpIr`, `Conv3dBiasBackwardOpIr`, `Conv3dOpIr`, `Conv3dOptionsIr`, `Conv3dWeightBackwardOpIr`, `Conv3dXBackwardOpIr`, `ConvTranspose1dBiasBackwardOpIr`, `ConvTranspose1dOpIr`, `ConvTranspose1dOptionsIr`, `ConvTranspose1dWeightBackwardOpIr`, `ConvTranspose2dBiasBackwardOpIr`, `ConvTranspose2dOpIr`, `ConvTranspose2dOptionsIr`, `ConvTranspose2dWeightBackwardOpIr`, `ConvTranspose3dBiasBackwardOpIr`, `ConvTranspose3dOpIr`, `ConvTranspose3dOptionsIr`, `ConvTranspose3dWeightBackwardOpIr`, `CoordinateTransformModeIr`, `CreationOpIr`, `CrossOpIr`, `CtcLossBackwardOpIr`, `CtcLossOpIr`, `CustomOpIr`, `DeformConv2dBackwardOpIr`, `DeformConv2dOpIr`, `DeformableConv2dOptionsIr`, `DequantizeOpIr`, `DimOpIr`, `EmbeddingBackwardOpIr`, `EmbeddingOpIr`, `FlipOpIr`, `FullOpIr`, `GatherNdOpIr`, `GatherOpIr`, `GridSample2dOpIr`, `GridSampleModeIr`, `GridSampleOptionsIr`, `GridSamplePaddingModeIr`, `HardSigmoidOpIr`, `InterpolateBackwardOpIr`, `InterpolateModeIr`, `InterpolateOpIr`, `InterpolateOptionsIr`, `IrVisitorMut`, `LayerNormOpIr`, `LinearBiasBackwardOpIr`, `LinearOpIr`, `LinearWeightBackwardOpIr`, `LinearXBackwardOpIr`, `MaskFillOpIr`, `MaskWhereOpIr`, `MatmulOpIr`, `MaxPool1dOpIr`, `MaxPool1dWithIndicesBackwardOpIr`, `MaxPool1dWithIndicesOpIr`, `MaxPool2dOpIr`, `MaxPool2dWithIndicesBackwardOpIr`, `MaxPool2dWithIndicesOpIr`, `MaxPool3dOpIr`, `MaxPool3dWithIndicesBackwardOpIr`, `MaxPool3dWithIndicesOpIr`, `OperationOutput`, `PadModeIr`, `PadOpIr`, `PermuteOpIr`, `QuantizationParametersIr`, `QuantizeOpIr`, `RandomOpIr`, `ReduceDimOpIr`, `ReduceDimWithIndicesOpIr`, `ReduceDimsOpIr`, `ReduceOpIr`, `RepeatDimOpIr`, `ScalarOpIr`, `ScatterNdOpIr`, `ScatterOpIr`, `SelectAssignOpIr`, `SelectOpIr`, `ShapeOpIr`, `SliceAssignOpIr`, `SliceOpIr`, `SortOpIr`, `SortWithIndicesOpIr`, `SwapDimsOpIr`, `TopKWithIndicesOpIr`, `UnaryOpIr`, `Unfold4dOpIr`, `Unfold4dOptionsIr`, `UnfoldOpIr`, `ScalarIr`, `TensorId`, `TensorStatus` | one type per Burn operation. forja-rs keeps the name and the attributes in `graph::Node` |  |

## burn-instrument

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| partial | `CollectiveMemberTime`, `CollectiveOrigin`, `CollectivePath`, `CollectiveTime`, `MemberSchedule`, `MemberTime`, `PerMember`, `Unplaced`, `bounds_at_lead` | `Device::exchanged` counts the exchanges of each operation and their bytes; the time of each member is missing | `t_c3bc3d7f` |
| equivalent | `Bounds`, `Breakdown`, `Component`, `Kernel`, `Variant`, `ComponentPath`, `BoundsScope`, `ComponentObservation`, `ComponentObserver`, `Declaration`, `Observing`, `Tag`, `bounds_scope`, `observing` | `profile::Profile` and `profile::Report`: time of each layer and kernel, forward and backward, and what part of the device limit it reaches |  |
| equivalent | `MEASUREMENT_FILE_VERSION`, `Measurement`, `MeasurementFileError` | `profile::Report::save`, `profile::Report::load` and `profile::Report::compare` |  |
| equivalent | `ComputePeak`, `PeakFinding`, `Peaks` | `profile::Peaks` |  |
| equivalent | `tensor_bytes`, `tensor_dims`, `Instrument`, `compute`, `role_label` | `profile::layer`, `profile::scope` and `profile::work`; the `nn` layers already announce themselves |  |
| equivalent | `FusedElsewhere`, `FusedShare` | `profile::Report` splits the time of a fused kernel among the layers of its operations |  |

## burn-pack

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `EXTENSION`, `AtomicFile`, `Error`, `Scalar`, `ScalarConversionError`, `Reader`, `Tensor`, `Writer` | `io::BurnPack`, `io::burnpack::save`, `io::burnpack::to_bytes`, `io::burnpack::Scalar` and `Error::Format`; it always writes through a temporary file |  |
| not applicable | `FORMAT_VERSION`, `HEADER_SIZE`, `Header`, `MAGIC_NUMBER`, `MAX_CBOR_RECURSION_DEPTH`, `MAX_FILE_SIZE`, `MAX_METADATA_SIZE`, `MAX_TENSOR_COUNT`, `MAX_TENSOR_SIZE`, `TENSOR_ALIGNMENT`, `aligned_data_section_start`, `ReaderLimits` | format details; forja-rs applies its limits, which are fixed |  |
| not applicable | `Bytes`, `Shape` | CubeCL types |  |

## pytorch-reader

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `Error`, `FileFormat`, `PickleValue`, `PytorchError`, `PytorchMetadata`, `PytorchReader`, `DType`, `Tensor` | `io::PtFile` (`format`, `names`, `shape`, `dtype`, `tensor`, `data`), `io::PtFormat` and `Error::Format`; it does not read a standalone pickle |  |
| same | `MAX_PICKLE_SIZE`, `MAX_TENSOR_SIZE` | same name |  |
| not applicable | `OpCode`, `PickleError`, `ByteOrder` | internals of the reader; forja-rs only reads little-endian files |  |
| not applicable | `BurnModuleAdapter`, `DefaultAdapter`, `NestedValue`, `DefaultMapAccess`, `DefaultSeqAccess`, `Deserializer` | how Burn converts the content into its modules |  |

## burn-dispatch

Chooses the backend of each tensor at run time.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| not applicable | `Dispatch`, `DispatchGraph`, `Cube`, `Flex`, `flex`, `AutoCompiler`, `CubeDevice`, `CudaDevice`, `FlexDevice`, `WgpuDeviceKind`, `init_setup_async`, `AutoGraphicsApi`, `RuntimeOptions`, `WgpuDevice`, `try_init_device`, `try_init_setup`, `try_init_setup_async`, `External`, `AutodiffDevice`, `CAPABILITIES_QUERY`, `DispatchDevice`, `DispatchDeviceId`, `GradientCheckpointingStrategy`, `BackendTensor`, `DispatchAutodiffContext`, `DispatchKindConversion`, `DispatchTensor`, `DispatchTensorKind` | internal infrastructure; in forja-rs `Device` does it, which holds an `Arc<dyn Backend>` |  |

## burn-autodiff

Differentiation as a layer over any backend, and the way to write your own gradients.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `Backward`, `binary`, `unary`, `Ops`, `OpsKind`, `OpsPrep` | `custom::CustomOp`, a custom operation with its gradient |  |
| equivalent | `BalancedCheckpointing`, `CheckpointStrategy`, `NoCheckpointing` | `Tensor::checkpoint` |  |
| not applicable | `Autodiff`, `Checkpointer`, `RetroForward`, `BackwardStates`, `CheckpointingError`, `DistributedRegistration`, `GradID`, `Gradients`, `NodeId`, `ComputePropertyDone`, `Init`, `MemoryBound`, `MemoryBoundRetroForward`, `NodeGuard`, `Tracked`, `UnTracked`, `broadcast_shape`, `DifferentiableTransfer`, `retro_binary`, `retro_unary`, `retro_unary_scalar` | pieces of Burn's graph; that of forja-rs is inside `Tensor` |  |

## burn-backend-extension

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| not applicable | `backend_extension` | macro to add operations to Burn's backends; in forja-rs, `custom::CustomOp` |  |

## burn-backend

The contract that each Burn backend fulfills. The one in forja-rs is the `Backend` trait, with 13 required methods; the rest is composed. The `crates/burn-forja` crate implements this contract on top of forja-rs, and with it Burn programs run on its devices: see `docs/MIGRAR-DE-BURN.md`.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `DistributedParamId`, `DistributedParams`, `close_distributed_sync_server`, `get_distributed_sync_client`, `start_distributed_sync_server`, `DistributedOps`, `GradientCallback`, `CollectiveOps`, `DimSplit`, `EmulatedCollectives` | the `collective` module chooses among NCCL or RCCL, card-to-card copy and going through the host; there is no gradient server: `DataParallel::reduce` and `Group::reduce` sum them after `backward` |  |
| equivalent | `EnvironmentId`, `EnvironmentOrigin`, `SaveOptions`, `SavedContent`, `EnvironmentError` | `backend::cache` |  |
| equivalent | `ProfileOptions`, `ProfileToken`, `profile_system_time`, `profile_with_tokens` | `profile::Clock` and `profile::Span` |  |
| equivalent | `DeviceTelemetry` | `Telemetry` |  |
| equivalent | `LinkKey`, `LinkRoute`, `ThroughputError`, `ThroughputKey`, `ThroughputMode`, `ThroughputValue`, `measure_device_peaks`, `measure_link_throughput`, `measure_peak_throughput`, `transfer_route`, `HostTransfer`, `MatmulTile`, `measurement::MemoryAccess`, `Peak`, `PeakError`, `PeakKey` | `profile::Peaks` |  |
| equivalent | `MemoryPoolUsage`, `MemoryReport`, `SlicedPoolReport` | `MemoryUsage` |  |
| equivalent | `DTypeUsage`, `DTypeUsageSet`, `DeviceDescription`, `HardwareKind` | `DeviceInfo`, `DeviceKind` and `Device::computes` |  |
| not applicable | `BoolTensor`, `tensor::Device`, `FloatTensor`, `IntTensor`, `QuantizedTensor`, `DeviceHandle`, `SplitPolicy`, `HashMap`, `device/*`, `AutodiffBackend`, `Backend`, `BackendGraph`, `BackendTypes`, `GraphUnsupported`, `cubecl::Device`, `cubecl::MemoryAccess`, `RuntimeId`, `DeviceOps`, `get_device_settings`, `get_or_init_device_settings`, `set_default_dtypes`, `ActivationOps`, `BoolTensorOps`, `IntTensorOps`, `AttentionCache`, `AttentionShapes`, `attention_backward_default`, `attention_fallback`, `attention_fallback_over_cache`, `attention_with_logsumexp_default`, `AttentionBackward`, `BatchNormTrain`, `BatchNormTrainBackward`, `Conv2dBackward`, `Conv3dBackward`, `DeformConv2dBackward`, `InterpolateBackward`, `MaxPool1dBackward`, `MaxPool1dWithIndices`, `MaxPool2dBackward`, `MaxPool2dWithIndices`, `MaxPool3dBackward`, `MaxPool3dWithIndices`, `ModuleOps`, `calculate_conv_output_shape`, `calculate_conv_output_size`, `calculate_conv_output_size_asymmetric`, `calculate_conv_output_sizes`, `calculate_conv_padding`, `calculate_conv_transpose_output_shape`, `calculate_conv_transpose_output_size`, `calculate_padding_out`, `calculate_pool_output_shape`, `calculate_pool_output_size`, `pad_asymmetric_conv_input`, `ctc_grad_from_alpha_beta_default`, `ctc_loss_backward_default`, `ctc_loss_default`, `float_grid_sample_2d_ref`, `calculate_unfold_shape`, `calculate_unfold_windows`, `QTensorOps`, `ReadFuture`, `FloatTensorOps`, `TransactionOps`, `TransactionPrimitive`, `TransactionPrimitiveData`, `TensorMetadata`, `TensorPrimitive`, `reader/*`, `RouterDeviceType`, `CubeCapabilities`, `RACED_PRIORITY`, `ordered_group`, `raced_group`, `with_roofline_bounds`, `dtype_to_elem_type`, `dtype_to_storage_type`, `elem_type_to_dtype`, `reduce_operation_to_cubecl`, `dequant_op_flow`, `dequant_op_quant`, `doc_tensor`, `QuantConversion`, `QuantJoin`, `join`, `relevel`, `QuantizationParametersPrimitive`, `compute_q_params`, `compute_range` | internal contract for backend authors; `Backend` |  |
| not applicable | `AutotuneStatistics` | how many variants have been measured, see `autotune` |  |
| not applicable | `CompilationStatistics` | how many kernels have been compiled: the files that appear in `backend::cache::dir` |  |
| not applicable | `ExecutionMode`, `ExecutionModeToken`, `ExecutionStatistics`, `ProcessMode`, `StreamMode`, `UnknownExecutionMode` | compiling without running, see `Device::mode` |  |

## feature

The features of `burn/Cargo.toml`. In forja-rs: `std`, `gpu`, `webgl`, `native` and `npu`, all enabled by default because none requires an SDK.

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| equivalent | `std` | `std` feature: without it, it compiles in `no_std` ([EMBEBIDOS.md](EMBEBIDOS.md)), tested in QEMU. Not on Cortex-M0, which Burn does support |  |
| equivalent | `instrument`, `persistence` | `profile::Profile` and `backend::cache`, always compiled: when off they cost nothing measurable |  |
| equivalent | `audio`, `dataset`, `network`, `sqlite` | `network`, `datasets`, `audio` and `sqlite` features of forja-data |  |
| equivalent | `train`, `tui` | the forja-train crate and its `tui` feature |  |
| equivalent | `metrics` | `System` from forja-train, always compiled: CPU, memory and GPU usage |  |
| equivalent | `optim` | the `optim` module, always |  |
| equivalent | `store` | `io` module, with `io::Remap` |  |
| equivalent | `safetensors` | `io` module, always |  |
| equivalent | `pytorch` | `io::PtFile`, always included |  |
| equivalent | `linalg`, `signal` | always included |  |
| equivalent | `vision` | the forja-vision crate |  |
| equivalent | `rl` | the forja-rl crate |  |
| equivalent | `autodiff` | always included |  |
| equivalent | `capture`, `fusion` | always enabled: `Device::set_fusion` and `Graph::capture` |  |
| equivalent | `rayon`, `simd` | always enabled: the `gemm` crate, own kernels and Rayon |  |
| equivalent | `x86-v4` | always enabled and chosen at run time: that of `gemm` and own kernels with AVX-512 |  |
| equivalent | `remote`, `remote-server`, `remote-websocket` | the forja-remote crate, with all three things always included |  |
| equivalent | `cuda`, `rocm` | `native` feature: `cuda:N`, `hip:N` and also `opencl:N`, without an SDK at compile time |  |
| equivalent | `vulkan`, `webgpu`, `wgpu` | `gpu` feature: `gpu:N` with Vulkan, Metal, DX12 or WebGPU |  |
| equivalent | `metal`, `wgpu-msl` | `gpu` feature, through wgpu; untested on a Mac |  |
| equivalent | `cpu`, `flex` | `cpu`, always included |  |
| equivalent | `extension` | `custom::CustomOp` and `Tensor::launch` |  |
| equivalent | `shard` | `Device::sharded` is always compiled |  |
| same | `apple-amx` | the feature of the same name; it has only been checked that it compiles |  |
| same | `external` | `Device::external`, without a feature |  |
| not applicable | `default`, `doc` | composition of other features |  |
| not applicable | `sqlite-bundled` | in Burn it is already an alias of `sqlite`; forja-data loads the system library |  |
| not applicable | `cubecl`, `template` | kernels in Burn's language; in forja-rs, `custom::Kernel` |  |
| not applicable | `ir` | access to Burn's internal representation |  |
| not applicable | `autotune`, `autotune-checks` | choosing kernels by measuring on each machine. Measured: fixed rules lose 1% against the best option on CUDA and HIP, and with the machine busy the measurement chooses badly |  |

## onnx

| State | In Burn | In forja-rs | Card |
|---|---|---|---|
| same | `Abs`, `Acos`, `Acosh`, `Add`, `AffineGrid`, `And`, `ArgMax`, `ArgMin`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Attention`, `AveragePool1d`, `AveragePool2d`, `AveragePool3d`, `BatchNormalization`, `Bernoulli`, `BitShift`, `BitwiseAnd`, `BitwiseNot`, `BitwiseOr`, `BitwiseXor`, `BlackmanWindow`, `Cast`, `CastLike`, `Ceil`, `Celu`, `CenterCropPad`, `Clip`, `Col2Im`, `Compress`, `Concat`, `Constant`, `ConstantOfShape`, `Conv1d`, `Conv2d`, `Conv3d`, `ConvInteger`, `ConvTranspose1d`, `ConvTranspose2d`, `ConvTranspose3d`, `Cos`, `Cosh`, `CumProd`, `CumSum`, `DeformConv`, `DepthToSpace`, `DequantizeLinear`, `Det`, `DFT`, `Div`, `Dropout`, `DynamicQuantizeLinear`, `Einsum`, `Elu`, `Equal`, `Erf`, `Exp`, `Expand`, `EyeLike`, `Flatten`, `Floor`, `Gather`, `GatherElements`, `GatherND`, `Gelu`, `Gemm`, `GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, `Greater`, `GreaterOrEqual`, `GridSample`, `GroupNormalization`, `GRU`, `HammingWindow`, `HannWindow`, `Hardmax`, `HardSigmoid`, `HardSwish`, `Identity`, `If`, `ImageScaler`, `Imputer`, `InstanceNormalization`, `IsInf`, `IsNaN`, `LayerNormalization`, `LeakyRelu`, `Less`, `LessOrEqual`, `Linear`, `Log`, `LogSoftmax`, `Loop`, `LpNormalization`, `LpPool1d`, `LpPool2d`, `LRN`, `LSTM`, `MatMul`, `MatMulInteger`, `Max`, `MaxPool1d`, `MaxPool2d`, `Mean`, `MeanVarianceNormalization`, `MelWeightMatrix`, `Min`, `Mish`, `Mod`, `Mul`, `Multinomial`, `Neg`, `NonMaxSuppression`, `NonZero`, `Not`, `OneHot`, `OneHotEncoder`, `Or`, `Pad`, `Pow`, `PRelu`, `QLinearConv`, `QLinearMatMul`, `QuantizeLinear`, `RMSNormalization`, `RNN`, `RandomNormal`, `RandomNormalLike`, `RandomUniform`, `RandomUniformLike`, `Range`, `Reciprocal`, `ReduceL`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMean`, `ReduceMin`, `ReduceProd`, `ReduceSum`, `ReduceSumSquare`, `Relu`, `Reshape`, `Resize`, `ReverseSequence`, `Round`, `Scaler`, `Scan`, `Scatter`, `ScatterElements`, `ScatterND`, `Selu`, `Shape`, `Shrink`, `Sigmoid`, `Sign`, `Sin`, `Sinh`, `Size`, `Slice`, `Softmax`, `Softplus`, `Softsign`, `SpaceToDepth`, `Split`, `Sqrt`, `Squeeze`, `STFT`, `Sub`, `Sum`, `SVMRegressor`, `SwiGLU`, `Swish`, `Tan`, `Tanh`, `ThresholdedRelu`, `Tile`, `TopK`, `Transpose`, `Trilu`, `Upsample`, `Where`, `Xor`, `Unsqueeze` | `graph::Graph` imports it and runs it; what fails of each one is in [ONNX.md](ONNX.md) |  |
| not applicable | `Im`, `ImageDecoder`, `MaxRoiPool`, `RegexFullMatch`, `StringConcat`, `StringNormalizer`, `StringSplit` | burn-onnx does not import it; neither does forja-rs |  |
| not applicable | `ConcatFromSequence`, `MaxUnpool`, `NegativeLogLikelihoodLoss`, `Optional`, `OptionalGetElement`, `OptionalHasElement`, `RoiAlign`, `RotaryEmbedding`, `SequenceAt`, `SequenceConstruct`, `SequenceEmpty`, `SequenceErase`, `SequenceInsert`, `SequenceLength`, `SequenceMap`, `SoftmaxCrossEntropyLoss`, `SplitToSequence`, `TensorScatter`, `TfIdfVectorizer`, `Unique` | burn-onnx does not import it; forja-rs does |  |
