# Paridad con Burn

Generado por `scripts/burn_parity.py`; no editar a mano. Es la fuente de verdad de las tarjetas de paridad del tablero `forja`.

Referencia: burn 0.23.0-pre.4 aa816f6 y burn-onnx 0.23.0-pre.4 b07c50d (versión y commit).

## Resumen

| Sección | Falta | A medias | Equivalente | Igual | No aplica | Total |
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
| **Elementos** | 1 | 32 | 1051 | 270 | 572 | 1926 |
| **Con métodos, campos y variantes** | 3 | 185 | 5320 | 524 | 2539 | 8571 |

- **Igual:** forja-rs lo tiene con el mismo nombre o el del operador de Rust.
- **Equivalente:** una sola llamada, operador o tipo de forja-rs hace lo mismo con otro nombre.
- **A medias:** forja-rs cubre parte; la fila dice qué falta.
- **Falta:** no hay una función que lo haga, aunque se pueda componer con varias.
- **No aplica:** pieza interna de Burn o decisión de diseño distinta; la fila da el motivo.

Un **elemento** es un tipo, trait, función o macro. Sus métodos, campos y variantes toman su estado salvo que tengan fila propia (`Tipo::método`). «Igual» y «equivalente» salen de leer el código de los dos; quien los comprueba es la tarjeta de cada área y, al final, la auditoría.

## Huecos por tarjeta

| Tarjeta | | Filas | Elementos | Métodos y opciones sueltos |
|---|---|---|---|---|
| `t_1a6dd5e5` | Estado del optimizador cuantizado y un tipo por estadística | 1 | 4 | 0 |
| `t_b9bfa84e` | Repetir un tramo sin volver a encolar cada operación | 2 | 5 | 0 |
| `t_c3bc3d7f` | Varias GPU: tiempos por miembro y reglas de reparto que faltan | 2 | 14 | 0 |
| `t_9de9f3c6` | Remoto: copia entre servidores, cierre ordenado y telemetría | 3 | 10 | 0 |

Los de una tarjeta: `python scripts/burn_parity.py --card ID`.

## Cómo se actualiza

- **Al cerrar un hueco:** mover sus nombres en `scripts/burn_parity.txt` de `falta` o `medias` a `igual` o `equiv` y ejecutar `python scripts/burn_parity.py`. Falla si algo se queda sin estado, si un hueco no tiene tarjeta o si se cita un nombre que forja-rs no define.
- **Con otra versión de Burn:** `scripts/burn_api.py` vuelve a sacar la lista del JSON de rustdoc (`build` y luego `list`), y el comparador señala lo que cambió.
- **No salen en la lista:** los métodos de traits de Rust implementados (`Add`, `Clone`, `From`), lo marcado `doc(hidden)` y lo que depende de features que no se compilan aquí (`rocm`, `metal`, `wgpu-msl`, `cpu`, `x86-v4`, `apple-amx`), que están en la sección [feature](#feature).

## burn

Solo reexporta los demás crates; aquí queda lo que es suyo.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| no aplica | `cubecl/*` | CubeCL es el lenguaje de kernels de Burn. En forja-rs un kernel propio se da en Rust, WGSL y C: `custom::Kernel` y `Tensor::launch` |  |

## burn-tensor

En forja-rs el rango y el tipo de un tensor son dinámicos, y las operaciones toman referencias.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| a medias | `Graph`, `capture` | `Graph::capture` graba y `Session` repite; falta lanzar el tramo de una vez, como los grafos de CUDA | `t_b9bfa84e` |
| equivalente | `transaction::Transaction` | `Tensor::read_all` y `Tensor::read_all_async`: varios tensores con una sola espera |  |
| equivalente | `Tensor::{add_scalar, deg2rad, div_scalar, mul_scalar, rad2deg, sub_scalar}` | los operadores `+ - * /` con un `f32` |  |
| equivalente | `Tensor::log` | `Tensor::ln` |  |
| equivalente | `Tensor::{argmax, argmin}` | `Tensor::argmax_axis`, `Tensor::argmin_axis` |  |
| equivalente | `Tensor::{max_dim, mean_dim, min_dim, prod_dim, sum_dim}` | `Tensor::sum_axis`, `Tensor::mean_axis`, `Tensor::max_axis`, `Tensor::min_axis`, `Tensor::prod_axis` |  |
| equivalente | `Tensor::{mean_dims, sum_dims}` | `Tensor::sum_axes`, `Tensor::mean_axes` |  |
| equivalente | `Tensor::var_bias` | `Tensor::var_axes` |  |
| equivalente | `Tensor::{argsort, argsort_descending, sort, sort_descending, sort_descending_with_indices, sort_with_indices}` | `Tensor::sort`, que devuelve valores e índices |  |
| equivalente | `Tensor::{argtopk, topk, topk_with_indices}` | `Tensor::topk`, que devuelve valores e índices |  |
| equivalente | `Tensor::gather` | `Tensor::take_along_axis` |  |
| equivalente | `Tensor::scatter` | `Tensor::scatter_along_axis` y `Tensor::scatter_reduce` |  |
| equivalente | `Tensor::select` | `Tensor::take_axis`, con los índices en un tensor que no sale del dispositivo; `Tensor::index_select` con índices del host |  |
| equivalente | `Tensor::repeat_dim` | `Tensor::repeat` |  |
| equivalente | `Tensor::{equal, greater, greater_equal, lower, lower_equal, not_equal}` | `Tensor::eq`, `Tensor::ne`, `Tensor::gt`, `Tensor::ge`, `Tensor::lt`, `Tensor::le` |  |
| equivalente | `Tensor::{equal_elem, equal_scalar, greater_elem, greater_equal_elem, greater_equal_scalar, greater_scalar, lower_elem, lower_equal_elem, lower_equal_scalar, lower_scalar, not_equal_elem, not_equal_scalar}` | `Tensor::eq`, `Tensor::ne`, `Tensor::gt`, `Tensor::ge`, `Tensor::lt` y `Tensor::le` aceptan un número |  |
| equivalente | `Tensor::{mask_fill, mask_where}` | `Tensor::masked_fill`, `Tensor::where_` |  |
| equivalente | `Tensor::{max_pair, min_pair}` | `Tensor::maximum`, `Tensor::minimum` |  |
| equivalente | `Tensor::{clamp_max, clamp_min}` | `Tensor::clamp` con un límite infinito |  |
| equivalente | `Tensor::powf` | `Tensor::pow` |  |
| equivalente | `Tensor::{powf_scalar, powi_scalar}` | `Tensor::pow` acepta un número; `Tensor::powf` es más rápido con bases no negativas |  |
| equivalente | `Tensor::powi` | `Tensor::pow`, exacto con enteros |  |
| equivalente | `Tensor::{swap_dims, t, transpose}` | `Tensor::transpose` |  |
| equivalente | `Tensor::movedim` | `Tensor::permute` |  |
| equivalente | `Tensor::{flatten, squeeze, squeeze_dim, squeeze_dims, unsqueeze, unsqueeze_dim, unsqueeze_dims}` | `Tensor::reshape` |  |
| equivalente | `Tensor::unfold` | `Tensor::as_strided` |  |
| equivalente | `Tensor::grid_sample_2d` | `Tensor::grid_sample` |  |
| equivalente | `Tensor::dims` | `Tensor::shape` |  |
| equivalente | `Tensor::{bool, cast, dequantize, float, int}` | `Tensor::to_dtype` |  |
| equivalente | `Tensor::{empty, empty_like, full_like, ones_like, zeros_like}` | `Tensor::zeros`, `Tensor::ones` y `Tensor::full` con `x.shape()` |  |
| equivalente | `Tensor::{from_bool, from_data, from_floats, from_ints}` | `Tensor::from_vec`, `Tensor::from_i32`, `Tensor::from_bytes` |  |
| equivalente | `Tensor::{into_data, into_data_as, into_data_dtype, to_data, to_data_as, to_data_dtype}` | `Tensor::to_vec`, `Tensor::to_vec_i32`, `Tensor::to_bytes` |  |
| equivalente | `Tensor::{into_data_async, into_scalar, into_scalar_async, to_data_async}` | `Tensor::to_vec_async`, `Tensor::item`, `Tensor::item_async` |  |
| equivalente | `Tensor::{try_into_data, try_into_data_as, try_into_data_dtype, try_into_scalar, try_into_vec_as, try_to_data, try_to_data_as, try_to_data_dtype, try_to_vec_as}` | `attempt` alrededor de la lectura, o del tramo entero: convierte en `Error::OutOfMemory` o `Error::Device` los fallos del dispositivo |  |
| equivalente | `Tensor::try_into_scalar_async` | `Tensor::try_to_vec_async` |  |
| equivalente | `Tensor::{random, random_like}` | `Tensor::randn`, `Tensor::uniform`, con un `Rng` explícito |  |
| equivalente | `Tensor::{autodiff, from_inner, require_grad, set_require_grad}` | `Tensor::requires_grad` |  |
| equivalente | `Tensor::{inner, without_autodiff}` | `Tensor::detach` |  |
| equivalente | `Tensor::{is_autodiff, is_require_grad, is_tracked}` | `Tensor::is_tracked` y `Tensor::is_leaf` |  |
| equivalente | `Tensor::{grad, grad_remove, grad_replace}` | `Grads::get`, `Grads::remove`, `Grads::insert` |  |
| equivalente | `Tensor::{gradient_checkpointing_strategy, with_gradient_checkpointing_strategy}` | `Tensor::checkpoint`: se elige el tramo a mano, no por operación |  |
| equivalente | `Tensor::pad` | `Tensor::pad_mode`, `Tensor::pad` y `Tensor::pad_value` |  |
| equivalente | `Tensor::{slice, slice_dim}` | `Tensor::slice` con `s!`; en un solo eje, `Tensor::narrow` |  |
| equivalente | `Tensor::take` | `Tensor::take_axis` |  |
| equivalente | `Tensor::{quantize, quantize_dynamic}` | `Tensor::quantize_with` y `Tensor::quantize_dynamic` con un `QuantScheme`, para pesos y activaciones; dan un `Quantized`, no un `Tensor` |  |
| equivalente | `Tensor::{fmod, fmod_scalar, remainder, remainder_scalar, round_to}` | `Tensor::fmod`, `Tensor::remainder` (con un tensor o un número) y `Tensor::round_to` |  |
| equivalente | `Tensor::{bitwise_and, bitwise_and_scalar, bitwise_left_shift, bitwise_left_shift_scalar, bitwise_not, bitwise_or, bitwise_or_scalar, bitwise_right_shift, bitwise_right_shift_scalar, bitwise_xor, bitwise_xor_scalar}` | los operadores `& \| ^ ! << >>`, con un tensor o un `i32` |  |
| equivalente | `Tensor::{all, all_dim, any, any_dim, bool_and, bool_not, bool_or, bool_xor}` | los operadores `& \| ^ !` sobre `Bool`; `Tensor::any`, `Tensor::all`, `Tensor::any_axis` y `Tensor::all_axis` |  |
| equivalente | `Tensor::{all_close, contains_nan, is_close, is_finite, is_inf, is_nan}` | `Tensor::is_nan`, `Tensor::is_inf`, `Tensor::is_finite`, `Tensor::is_close` y `Tensor::all_close`; contains_nan es `Tensor::is_nan` y `Tensor::any` |  |
| equivalente | `Tensor::{max, max_abs, max_abs_dim, max_abs_dims, max_dims, min, min_dims, nan_max, nan_max_dim, nan_min, nan_min_dim, prod, prod_dims}` | `Tensor::max`, `Tensor::max_axes`, `Tensor::nan_max`, `Tensor::nan_max_axis` y sus parejas; max_abs es `Tensor::abs` y el máximo |  |
| equivalente | `Tensor::{max_dim_with_indices, min_dim_with_indices}` | `Tensor::max_with_indices` y `Tensor::min_with_indices` |  |
| equivalente | `Tensor::{cov, cummax, cummin, median, median_with_indices, var, var_mean, var_mean_bias}` | `Tensor::cummax`, `Tensor::cummin` y `Tensor::median` devuelven valores e índices; `Tensor::var`, `Tensor::var_mean` y `Tensor::cov` reciben la corrección (1 o 0) |  |
| equivalente | `Tensor::{arange, arange_step, cartesian_grid, diag_mask, eye, one_hot_fill, tril_mask, triu_mask}` | `Tensor::arange`, `Tensor::eye`, `Tensor::tril_mask`, `Tensor::triu_mask`, `Tensor::diag_mask`, `Tensor::cartesian_grid` y `Tensor::one_hot_fill`. En las máscaras de forja-rs es cierto lo que se conserva; en las de Burn, lo que se tapa |  |
| equivalente | `Tensor::{argwhere, argwhere_async, gather_nd, mask_scatter, mask_scatter_async, mask_select, mask_select_async, nonzero, nonzero_async, scatter_nd}` | `Tensor::argwhere`, `Tensor::nonzero`, `Tensor::mask_select`, `Tensor::mask_scatter` (con versión asíncrona), `Tensor::gather_nd` y `Tensor::scatter_nd` |  |
| equivalente | `Tensor::{select_assign, select_dim, slice_assign, slice_fill}` | `Tensor::index_put`, con índices del host, `Tensor::slice_assign`, `Tensor::slice_fill` y `Tensor::index_axis` |  |
| equivalente | `Tensor::{chunk, iter_dim, roll, roll_dim, split, split_with_sizes, stack, sum_dims_squeeze}` | `Tensor::split`, `Tensor::split_sizes`, `Tensor::chunk`, `Tensor::iter_axis`, `Tensor::stack` y `Tensor::roll`; sum_dims_squeeze es `Tensor::sum_axes` y `Tensor::squeeze` |  |
| equivalente | `Tensor::categorical` | `Tensor::categorical`, que sortea en el host |  |
| equivalente | `Tensor::{all_gather, all_reduce, all_to_all, broadcast, reduce_scatter}` | `collective::all_gather`, `collective::all_reduce`, `collective::all_to_all`, `collective::broadcast` y `collective::reduce_scatter`, con gradientes; entre procesos, los métodos de `process::Group` |  |
| equivalente | `Tensor::{from_shards, into_shards, shard_dims, sharding}` | `Tensor::from_shards`, `Tensor::shards`, `Tensor::shard`, `Param::shard` y `Tensor::sharding` |  |
| equivalente | `Tensor::{is_distributed, set_distributed}` | no se marca cada tensor: `Group::reduce` y `DataParallel::reduce` suman los gradientes al terminar `backward` |  |
| equivalente | `einsum`, `EinsumOperand` | `Tensor::einsum` |  |
| equivalente | `Gradients` | `Grads` |  |
| equivalente | `read_sync`, `try_read_sync` | `Tensor::to_vec` |  |
| equivalente | `DimIter` | `Tensor::iter_axis` |  |
| equivalente | `PrintOptions`, `set_print_options` | `PrintOptions` y `set_print_options`; se imprime con `{}` |  |
| equivalente | `DEFAULT_ATOL`, `DEFAULT_RTOL`, `check_closeness` | `Tensor::closeness` da el porcentaje por tolerancia; `Tensor::is_close` recibe las dos sin valores por defecto |  |
| equivalente | `cartesian_grid`, `GridIndexing`, `GridOptions`, `GridSparsity`, `IndexPos`, `meshgrid`, `meshgrid_stack` | `Tensor::cartesian_grid` y `Tensor::meshgrid`, con `Tensor::stack` para juntarlas |  |
| equivalente | `affine_grid_2d` | `Tensor::affine_grid`, también en 3D |  |
| equivalente | `gelu`, `gelu_approximate` | `Tensor::gelu_erf` y `Tensor::gelu`: los nombres están al revés que en Burn |  |
| equivalente | `hardtanh`, `relu6` | `Tensor::clamp` |  |
| equivalente | `DEFAULT_SOFTPLUS_THRESHOLD`, `softplus`, `softplus_with_threshold` | `Tensor::softplus` y `Tensor::softplus_with` (beta y umbral; el umbral se pasa como argumento, 20 en Burn) |  |
| equivalente | `celu`, `hard_shrink`, `log_sigmoid`, `prelu`, `quiet_softmax`, `selu`, `shrink`, `soft_shrink`, `softmin`, `softsign`, `tanhshrink`, `threshold`, `thresholded_relu` | métodos de `Tensor` del mismo nombre (`Tensor::celu`, `Tensor::prelu`, `Tensor::shrink`, `Tensor::quiet_softmax`...) |  |
| equivalente | `conv1d`, `conv2d`, `conv3d` | `Tensor::conv`, `Tensor::conv2d` |  |
| equivalente | `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d` | `Tensor::conv_transpose` |  |
| equivalente | `deform_conv2d` | `Tensor::deform_conv` |  |
| equivalente | `avg_pool1d`, `avg_pool2d`, `avg_pool3d` | `Tensor::avg_pool` |  |
| equivalente | `max_pool1d`, `max_pool2d`, `max_pool3d` | `Tensor::max_pool` |  |
| equivalente | `max_pool1d_with_indices`, `max_pool2d_with_indices`, `max_pool3d_with_indices` | `Tensor::max_pool_with_indices` |  |
| equivalente | `fold4d`, `unfold4d` | `Tensor::unfold`, `Tensor::fold` |  |
| equivalente | `embedding` | `Tensor::take_axis` |  |
| equivalente | `linear` | `Tensor::matmul_t` |  |
| equivalente | `layer_norm` | `Tensor::normalize` |  |
| equivalente | `BatchNormTrainOutput`, `batch_norm`, `batch_norm_train` | `nn::BatchNorm` |  |
| equivalente | `interpolate`, `interpolate3d` | `Tensor::resize`, un eje por llamada, con más modos de coordenadas y antialias |  |
| equivalente | `attention`, `attention_fallback` | `nn::attention` y `nn::attention_with` (`AttentionOptions`: `softcap`, `window`, `CausalAlignment`) |  |
| equivalente | `AttentionCache` | `nn::BatchCache` y `nn::attention_cached`: longitudes por fila y páginas; las longitudes se dan en el host |  |
| equivalente | `adaptive_avg_pool1d`, `adaptive_avg_pool2d`, `adaptive_avg_pool3d` | `Tensor::adaptive_avg_pool`, un solo método para 1, 2 y 3 ejes |  |
| equivalente | `cross_entropy_with_logits` | `CrossEntropy::forward_soft` |  |
| equivalente | `ctc_loss` | `loss::Ctc` |  |
| equivalente | `CalibrationRange`, `QuantizationParameters`, `compute_q_params`, `compute_range` | `QuantRange`, `QuantParams`, `QuantScheme::params` y `QuantScheme::range` |  |
| equivalente | `Device` | `Device` |  |
| equivalente | `Device::{cuda, flex, new, vulkan, webgpu, wgpu}` | `Device::open` con `cuda:N`, `gpu:N` o `cpu` |  |
| equivalente | `Device::enumerate` | `Device::list` |  |
| equivalente | `Device::{enumerate_physical, hardware_identities}` | `Device::physical`, que junta por dirección PCI las API de cada tarjeta |  |
| equivalente | `Device::{capabilities, description}` | `Device::list`: `DeviceInfo` con tipo de hardware, controlador, arquitectura y dirección PCI |  |
| equivalente | `Device::supports_dtype` | `Device::computes`; todos los tipos se pueden guardar en todos los dispositivos |  |
| equivalente | `Device::{capture, capture_scope}` | `Device::capture` crea el dispositivo que graba y `Graph::capture` devuelve el grafo de una función |  |
| equivalente | `Device::{memory_cleanup, release}` | `Device::release_memory` devuelve los buffers libres; el contexto del driver sigue abierto hasta que acaba el programa |  |
| equivalente | `Device::measure_memory` | `Device::memory_usage` da lo usado, lo guardado y el máximo de este programa; `Device::free_memory`, lo que queda en el dispositivo |  |
| equivalente | `Device::{measure_device_peaks, measure_host_link, measure_link, measure_peaks}` | `profile::Peaks::measure`: cálculo, memoria, y subida y bajada; entre dos dispositivos los datos pasan por el host |  |
| equivalente | `Device::measure_telemetry` | `Device::telemetry` |  |
| equivalente | `Device::{open_profile_window, profile, profile_with}` | `profile::Profile::run` |  |
| equivalente | `Device::seed` | `Rng::new`: el generador es un valor, no un estado del dispositivo |  |
| equivalente | `Device::remote_options` | `forja_remote::enable` y `Device::open` con el identificador remote:HOST:N, o `Host::connect` con `Options` |  |
| equivalente | `Device::{shard_members, shard_options}` | `Device::members`; se abre con `Device::sharded` |  |
| equivalente | `Device::wgpu_options` | `backend::gpu::Gpu::from_wgpu` con `backend::gpu::Options` |  |
| equivalente | `DeviceFilter`, `DeviceIndex`, `DeviceKind`, `DeviceType`, `Devices` | `DeviceKind`, `DeviceInfo` y el identificador de texto |  |
| equivalente | `AdapterLuid`, `DeviceIdentity`, `PciAddress`, `PciVendor`, `PhysicalDevice`, `PhysicalGpu` | `Physical` y el campo `pci` de `DeviceInfo` |  |
| equivalente | `MemoryConfiguration`, `WgpuBackend`, `WgpuOptions`, `WgpuSetupOptions` | `backend::gpu::Options` (kernels por envío, bytes guardados y caché); la API gráfica la elige el programa al abrir su dispositivo de wgpu |  |
| equivalente | `WgpuInitError`, `WgpuSetup`, `wgpu` | `backend::gpu::Gpu::from_wgpu` calcula en un dispositivo de wgpu que ya abrió el programa, y `Tensor::wgpu_buffer` da el buffer de un tensor sin copiarlo |  |
| equivalente | `BuildStamp`, `ComputeEnvironment`, `EnvironmentBundle`, `EnvironmentSummary`, `PruneOptions`, `PruneTally`, `Pruned`, `RecordPruning`, `BundleDescription`, `ReadBundle` | `backend::cache`: un directorio con un archivo por programa y dispositivo, que se copia a otra máquina tal cual, y `backend::cache::prune` |  |
| equivalente | `ProfileDuration`, `ProfileTicks`, `TimingMethod`, `ProfileWindow` | `profile::Profile` y `profile::Report`, siempre con el reloj del dispositivo |  |
| equivalente | `RemoteHost`, `RemoteOptions`, `RemoteServer` | `Host`, `Options` y `Server`, del crate forja-remote |  |
| equivalente | `ShardOptions`, `DistributedContext` | `Device::sharded` recibe la lista de dispositivos, `Device::refuse_gathers` prohíbe reunir, y `DataParallel` lleva la suma de gradientes |  |
| igual | `Tensor` | `Tensor` |  |
| igual | `Tensor::{abs, backward, cat, ceil, clamp, cos, cumprod, cumsum, detach, device, dtype, einsum, erf, exp, expand, expm1, flip, floor, full, len, log1p, matmul, mean, narrow, one_hot, ones, permute, rank, recip, repeat, reshape, round, shape, sign, sin, sqrt, square, sum, tanh, tril, triu, trunc, zeros}` | mismo nombre |  |
| igual | `Tensor::{add, div, mul, neg, sub}` | los operadores `+ - * /` |  |
| igual | `Tensor::to_device` | mismo nombre |  |
| igual | `Tensor::{acos, acosh, asin, asinh, atan, atan2, atanh, cosh, hypot, sinh, tan}` | `Tensor::atan2`, `Tensor::hypot` y las demás, con el mismo nombre |  |
| igual | `Tensor::{cross, dot}` | mismo nombre |  |
| igual | `bf16`, `f16` | tipos del crate `half`; en un tensor, `DType::F16` y `DType::BF16` |  |
| igual | `elu`, `glu`, `hard_sigmoid`, `hard_swish`, `leaky_relu`, `log_softmax`, `mish`, `relu`, `sigmoid`, `silu`, `softmax`, `tanh` | mismo nombre |  |
| igual | `Device::{flush, sync}` | `Device::sync`, `Device::flush` |  |
| igual | `Device::external` | `Device::external` |  |
| no aplica | `Tensor::capture_id` | número interno de un tensor en la captura. En forja-rs las salidas son lo que devuelve la función que se captura |  |
| no aplica | `Tensor::{can_mut, extract, inplace}` | los tensores de forja-rs son inmutables y se toman por referencia, así que no hay que sacar el valor para operar |  |
| no aplica | `Tensor::{from_bridge, from_dispatch, from_primitive, into_bridge, into_dispatch, new, try_into_primitive}` | paso a los tensores internos del backend; un kernel propio usa `Tensor::launch` |  |
| no aplica | `Bool`, `BridgeTensor`, `Float`, `Int`, `Kind`, `TensorKind`, `Cast`, `Autodiff`, `Basic`, `FloatMath`, `Numeric`, `Ordered`, `kind::Transaction` | tipos y traits que marcan la clase de tensor en compilación; en forja-rs el tipo es un valor, `DType` |  |
| no aplica | `BroadcastArgs`, `MovedimArgs`, `ReshapeArgs`, `ZeroDimPlaceholders`, `IntoPadding`, `indexing/*` | conversiones de argumentos; forja-rs toma `&[usize]` e `isize` |  |
| no aplica | `BackendPrimitive`, `PrimitiveConversionError` | acceso a los tensores internos de un backend de Burn |  |
| no aplica | `AllocationProperty`, `BackTrace`, `DeviceId` | piezas internas de CubeCL |  |
| no aplica | `flex32` | tipo de CubeCL para que la GPU elija precisión; en forja-rs se elige `F16`, `BF16` o `F32` |  |
| no aplica | `assert_shape`, `debug_assert_shape` | con rango dinámico basta `assert_eq!(x.shape(), ..)` |  |
| no aplica | `TensorCreationOptions` | cada constructor de forja-rs toma el dispositivo, y el tipo sale de los datos (`Tensor::from_vec`, `Tensor::from_i32`, `Tensor::from_f64`, `Tensor::from_bytes`) o de `Tensor::to_dtype` |  |
| no aplica | `avg_pool2d_backward`, `avg_pool3d_backward`, `conv2d_weight_backward`, `max_pool2d_with_indices_backward`, `max_pool3d_with_indices_backward` | gradientes que forja-rs calcula dentro de `Tensor::backward` |  |
| no aplica | `avg_pool_output_size`, `conv_output_size`, `conv_transpose_output_size`, `interpolate3d_output_size`, `interpolate_output_size`, `max_pool_output_size` | cálculo de formas; en forja-rs lo hacen `ConvOptions` y `PoolOptions` por dentro |  |
| no aplica | `Device::{autodiff, gradient_checkpointing, gradient_checkpointing_strategy, inner, is_autodiff, without_autodiff}` | en forja-rs la derivación se activa en el tensor, con `Tensor::requires_grad`, no en el dispositivo |  |
| no aplica | `Device::{configure, settings}` | tipo por defecto del dispositivo: es estado global, que cambia el resultado de código que no lo menciona. En forja-rs el tipo es el del tensor |  |
| no aplica | `Device::memory_persistent_allocations` | separa los pesos de los trozos que Burn reparte de bloques grandes; en forja-rs cada tensor tiene su buffer |  |
| no aplica | `Device::staging` | memoria fijada para subir más deprisa: medido, `cuda:0` sube a 6,9 GB/s desde memoria corriente, cerca del límite del bus de esta máquina (PCIe 4.0 con 4 líneas, 7,9) |  |
| no aplica | `Device::mode` | compilar los kernels sin ejecutarlos: basta un paso de calentamiento, y la caché en disco los guarda para los arranques siguientes |  |
| no aplica | `Device::as_dispatch` | paso a la pieza interna de Burn |  |
| no aplica | `DeviceConfig` | tipo por defecto del dispositivo, ver `Device::configure` |  |
| no aplica | `TunePruning` | guardar en disco las variantes elegidas midiendo, ver `autotune` |  |
| no aplica | `ExecutionModeGuard`, `ExecutionStatisticsReader` | compilar sin ejecutar, ver `Device::mode` |  |

## burn-std

Tipos básicos que Burn reexporta.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `DType::{F64, I64, U64}` | `DType::F64`, `DType::I64` y `DType::U64`; las operaciones calculan en ellos en CPU y NPU, y en 32 bits en GPU: ver `Device::computes` |  |
| equivalente | `TensorData` | vectores de 32 o 64 bits, o bytes, con `Tensor::from_vec`, `Tensor::from_f64`, `Tensor::to_vec`, `Tensor::to_vec_f64`, `Tensor::from_bytes` |  |
| equivalente | `Tolerance`, `TensorData::{assert_approx_eq, assert_eq, assert_within_range, assert_within_range_inclusive, check_approx_eq, check_eq}` | `Tolerance`, `Tensor::check_close`, `Tensor::assert_close` y `Tensor::assert_within` |  |
| equivalente | `ExecutionError` | `Error::OutOfMemory` y `Error::Device`, con `attempt` |  |
| equivalente | `Distribution`, `DistributionSampler`, `DistributionSamplerKind` | `Tensor::uniform`, `Tensor::randn`, `Tensor::normal` y `Tensor::bernoulli` |  |
| equivalente | `RandomKey` | `Rng`, que se guarda con `Rng::state` |  |
| equivalente | `download_file_as_bytes` | `download::download` de forja-data: a un fichero, con barra de progreso en un terminal y SHA-256 |  |
| equivalente | `AttentionModuleOptions`, `CausalAlignment` | `nn::AttentionOptions` y `nn::CausalAlignment` |  |
| equivalente | `AvgPoolOptions`, `MaxPoolOptions` | `PoolOptions` |  |
| equivalente | `ConvOptions`, `ConvTransposeOptions`, `DeformConvOptions`, `PaddedConvOptions` | `ConvOptions`, con relleno distinto a cada lado |  |
| equivalente | `UnfoldOptions` | los argumentos de `Tensor::unfold` |  |
| equivalente | `GridSampleMode`, `GridSampleOptions`, `GridSamplePaddingMode` | `GridMode`, `GridPadding`; además, cúbico |  |
| equivalente | `CoordinateTransformMode` | `Coordinates`, con 6 modos |  |
| equivalente | `InterpolateMode` | `Interpolation`; el Lanczos de Burn es `Interpolation::Lanczos` con `exclude_outside` |  |
| equivalente | `InterpolateMode::{Bicubic, Bilinear, Nearest, NearestExact}` | `Interpolation::Cubic`, `Interpolation::Linear`, `Nearest::Floor`, `Nearest::RoundPreferCeil` |  |
| equivalente | `Interpolate3dOptions`, `InterpolateOptions` | `Resize` y los argumentos de `Tensor::resize` |  |
| equivalente | `IndexingUpdateOp` | `ScatterReduce`, que además tiene la media |  |
| equivalente | `PadMode` | `PadMode`, que además tiene `Circular` |  |
| equivalente | `s`, `SliceOps`, `Slice`, `SliceArg`, `SliceIter` | `Slice` y `s!` |  |
| equivalente | `IntRange`, `IntRangeArg`, `IntRangeError` | `Tensor::arange` recibe inicio, fin y paso |  |
| equivalente | `DistributedConfig`, `ReduceOperation`, `ReshardingTally`, `Sharding`, `Shards` | `Sharding` (`Whole`, `Split`, `Shared` y `Sum`), `collective::Combine`, `Tensor::from_shards` y `Device::exchanged` |  |
| equivalente | `BlockLayout`, `Calibration`, `QParamTensor`, `QParams`, `BlockExtent`, `BlockScale`, `BlockSize`, `QuantScheme`, `QuantStore`, `QuantValue`, `ScaleDtype` | `QuantScheme` con `Granularity` (tensor, eje o bloques de cualquier forma), tipo de los códigos y de la escala, y `Calibration`. Un nivel de escalas; los dos de NVFP4 están en `BlockFormat` |  |
| igual | `DType` | `DType`, con más tipos |  |
| no aplica | `DType::{Flex32, QFloat, finfo, is_int, is_uint, name}` | `Flex32` es de CubeCL; los cuantizados son tipos normales en forja-rs y el resto son consultas sobre el `enum` |  |
| no aplica | `BoolDType`, `BoolStore`, `FloatDType`, `IntDType` | subconjuntos de `DType` para distinguirlos en compilación |  |
| no aplica | `DataError`, `TensorReadError`, `DeviceError`, `ShardingError`, `ShardsError` | errores de operaciones que en forja-rs son `panic!` o no existen; ver `ExecutionError` |  |
| no aplica | `DeviceSettings` | tipo por defecto del dispositivo, ver `Device::configure` |  |
| no aplica | `BurnConfig`, `config` | configuración global desde un archivo; forja-rs no tiene estado global que configurar |  |
| no aplica | `Element`, `ElementAdd`, `ElementComparison`, `ElementConversion`, `ElementEq`, `ElementLimits`, `ElementOrdered`, `ElementRandom`, `ToElement`, `Scalar` | conversión genérica de números; forja-rs usa `f32`, `i32` y bytes |  |
| no aplica | `ParamId` | los parámetros se identifican por su nombre |  |
| no aplica | `TensorContainer` | contenedor interno de gradientes; `Grads` |  |
| no aplica | `MetadataError`, `SmallVec`, `calculate_matmul_output`, `shape` | formas de CubeCL; en forja-rs una forma es `&[usize]` |  |
| no aplica | `QuantAcc`, `QuantConfig`, `QuantPropagation` | dicen si el resultado de operar con un tensor cuantizado sale cuantizado. En forja-rs siempre sale en `F32`, como con el valor por defecto de Burn |  |
| no aplica | `DecodedScales`, `QPARAM_ALIGN`, `QuantizedBytes`, `QuantizedPart`, `QuantizedPartsError`, `check_quantized_parts`, `coarser_scales_size`, `coarser_shape`, `inner_level`, `level_shape`, `params_shape`, `quantizable`, `quantized_data_len`, `scale_size`, `scale_to_dtype` | disposición en memoria de los cuantizados de Burn; la de forja-rs es la de cada formato |  |

## burn-core

Módulos, parámetros, registros y carga de datos.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `Module` | `nn::Module`: se implementa a mano con `forward` y `params`, sin `derive` |  |
| equivalente | `Module::{map, visit}` | `Module::params` y `Param::set` |  |
| equivalente | `Module::{into_record, load_file, load_record, save_file, try_load_file, try_load_record}` | `io::save_params`, `io::load_params` |  |
| equivalente | `Module::into_record_group` | `io::Remap::include` sobre `Module::params`, y `io::Remap::apply` antes de guardar |  |
| equivalente | `Module::{collect_devices, devices, fork, num_params, to_device}` | métodos `to_device`, `devices` y `num_params` de `ModuleExt`; fork es crear otro modelo en el dispositivo y `copy_params_from` |  |
| equivalente | `Module::{freeze, freeze_group, no_grad, set_require_grad, set_require_grad_group, unfreeze, unfreeze_group}` | `ModuleExt` (`freeze`, `unfreeze`, `set_require_grad_group`...): el parámetro congelado no recibe gradiente |  |
| equivalente | `Module::{train, valid}` | métodos `train` y `eval` de `ModuleExt`, para todas las capas a la vez |  |
| equivalente | `Module::{quantize_weights, quantize_weights_group}` | `nn::Quantizer`, con `Quantizer::group` para elegir por nombre; también redondea las entradas de las capas, al vuelo o con escalas calibradas |  |
| equivalente | `Module::{apply_lora, apply_qlora}` | `nn::apply_lora` con `LoraConfig` (grupo de nombres y `quantize`) en `Linear`, `Conv`, `Conv2d` y `Embedding` |  |
| equivalente | `Module::apply_reparameterization` | `nn::Reparameterized`, que envuelve el modelo |  |
| equivalente | `Lora`, `QLora`, `LoraAdapter` | `nn::Lora`, `nn::LoraConfig` (rango, `std`, grupo de nombres, `quantize`) y `nn::LoraTarget` |  |
| equivalente | `Reparameterization`, `Reparameterizer` | `nn::Reparameterization` y `nn::Reparameterized` |  |
| equivalente | `Attribute`, `Content`, `DisplaySettings`, `ModuleDisplay`, `ModuleDisplayDefault`, `extract_type_name` | `ModuleExt::summary`, `Module::kind` y `Module::settings` |  |
| equivalente | `ModuleMapper`, `ModuleVisitor` | `ModuleExt::visit` recorre las capas con su ruta y clase; para cambiar parámetros, `Module::params` con `Param::set` o `Param::convert` |  |
| equivalente | `Config`, `ConfigError`, `config_to_json` | la macro `config!` (JSON con `to_json`, `from_json`, `save` y `load`); los errores son `Error::Format` |  |
| equivalente | `Param` | `nn::Param` |  |
| equivalente | `Param::{base, consume, from_bool, from_data, from_tensor, initialized, into_value, val}` | `Param::new`, `Param::get` |  |
| equivalente | `Param::{map, with_value}` | `Param::set` |  |
| equivalente | `Param::set_require_grad` | `Param::set_require_grad` |  |
| equivalente | `Param::adapter` | `Linear::lora` |  |
| equivalente | `Param::reparameterization` | `nn::Reparameterized` |  |
| equivalente | `ParamMapper`, `Param::{load_mapper, save_mapper, transform_for_load, transform_for_save}` | `io::Remap::map` al cargar (`io::Remap::load`) y antes de guardar (`io::Remap::apply`); no va unido al parámetro |  |
| equivalente | `RunningState` | un `Param` fuera del optimizador, como `BatchNorm::running_mean` |  |
| equivalente | `ParamGroup` | `nn::ParamGroup`: por nombre (`ParamGroup::names`), por partes del nombre (`ParamGroup::containing`), por patrón con `*` (`ParamGroup::glob`), por función (`ParamGroup::matching`) y por identidad (`ParamGroup::of`, `ParamGroup::params`), con `ParamGroup::or` y `ParamGroup::except` |  |
| equivalente | `Quantizer` | `nn::Quantizer` |  |
| equivalente | `ModuleRecord`, `RecordError` | `io::load_params`, y `io::Remap::allow_partial` si faltan o sobran claves |  |
| equivalente | `ModuleRecord::{cast_to_module_dtype, from_bytes, into_bytes, is_empty, len, load, save}` | `io::from_bytes`, `io::to_bytes`, `io::load`, `io::save`; al cargar se convierte al tipo del parámetro |  |
| equivalente | `DTypePolicy` | `io::Remap::keep_file_dtype`; sin él se convierte al tipo del parámetro |  |
| equivalente | `DataLoader`, `BatchDataLoader`, `MultiThreadDataLoader` | un solo `DataLoader`, con `num_workers` 0 o más; el orden no depende del número de hilos |  |
| equivalente | `DataLoader::{expected_num_items, iter, num_items, slice, to_device}` | `DataLoader::to_device`, `DataLoader::slice`, `DataLoader::num_items`, `DataLoader::epoch_items`, `DataLoader::iter` |  |
| equivalente | `split_dataloader` | `split_loader` |  |
| equivalente | `DataLoaderBuilder::{new, set_device}` | `DataLoaderBuilder::device` y `DataLoader::builder` |  |
| equivalente | `MultiThreadDataLoader::with_prefetch` | `DataLoaderBuilder::prefetch` |  |
| equivalente | `Progress::{aggregate, items_processed, new, resolve_total, total, unit}` | `Progress` con `items` y `total`, que aquí se sabe de antemano |  |
| equivalente | `DataLoaderIterator` | `Batches`, con `Batches::progress` |  |
| equivalente | `BatchStrategy`, `FixBatchStrategy` | `DataLoaderBuilder::strategy`, que corta los índices de la época en lotes; lo fijo es `batch_size` y `drop_last` |  |
| equivalente | `HiddenSignal`, `InputSignal`, `LayerParallelism`, `LayerSequence`, `OutputSignal`, `DistributedLayer`, `DistributedLayeredModel`, `HeldStage`, `StagedLayers`, `InputPart`, `MiddlePart`, `OutputPart`, `PipelineParts`, `InferencePipeline`, `DeviceMemory`, `LayerMemory`, `LayerPlacement`, `LayerStage`, `OutputMemory`, `PipelineSchedule`, `PipelineShape`, `StagePass`, `AutodiffSignal` | `parallel::Pipeline`, con una función por parte en lugar de un trait por tipo de capa: `Pipeline::run` para inferencia y `Pipeline::backward` para entrenar. `placement::Placement` y `placement::Blocks` colocan los bloques según la memoria, y `parallel::Order` y `parallel::Pass` dan el orden. Sin tubería basta `Tensor::to_device` entre capas |  |
| igual | `Progress`, `Batcher`, `DataLoaderBuilder` | mismo nombre |  |
| no aplica | `Module::materialize` | los parámetros de forja-rs se crean al construir la capa, no al usarlos |  |
| no aplica | `Param::{init_mapper, is_initialized, lazy_device, lazy_dtype, lazy_shape, uninitialized}` | inicialización diferida: en forja-rs los parámetros existen desde el principio |  |
| no aplica | `Param::{from_mapped_value, id}` | se identifican por nombre |  |
| no aplica | `Parameter`, `ParameterValue`, `Ignored`, `Flag`, `list_param_ids` | piezas del `derive` de Burn |  |
| no aplica | `ParamGroupError` | forja-rs no compila expresiones regulares: `ParamGroup::matching` recibe la función que las evalúa |  |
| no aplica | `Message` | mensajes internos entre los hilos de Burn |  |
| no aplica | `Cuda`, `ExtensionType`, `Wgpu`, `cuda`, `empty`, `Devices`, `serde` | nombres que Burn reexporta para sus macros y extensiones |  |

## burn-nn

Las capas de forja-rs son `struct` con campos públicos; las opciones que en Burn van en `XConfig` son argumentos de `new` o campos.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `Elu`, `EluConfig`, `GLU`, `HardSigmoid`, `HardSigmoidConfig`, `HardSwish`, `LeakyRelu`, `LeakyReluConfig`, `Mish`, `Relu`, `Sigmoid`, `SiLU`, `Tanh` | el método de `Tensor` del mismo nombre; no hay una capa para cada activación |  |
| equivalente | `Gelu` | `Tensor::gelu_erf` y, aproximada, `Tensor::gelu` |  |
| equivalente | `Hardtanh`, `HardtanhConfig`, `Relu6` | `Tensor::clamp` |  |
| equivalente | `Softplus`, `SoftplusConfig` | `Activation::Softplus` |  |
| equivalente | `Celu`, `CeluConfig`, `HardShrink`, `HardShrinkConfig`, `LogSigmoid`, `PRelu`, `PReluConfig`, `RRelu`, `RReluConfig`, `Selu`, `Shrink`, `ShrinkConfig`, `SoftShrink`, `SoftShrinkConfig`, `Softsign`, `Tanhshrink`, `Threshold`, `ThresholdConfig`, `ThresholdedRelu`, `ThresholdedReluConfig` | variantes de `nn::Activation`; con pesos o azar, `nn::PRelu` y `nn::RRelu` |  |
| equivalente | `SwiGlu`, `SwiGluConfig` | `nn::SwiGlu` |  |
| equivalente | `Activation`, `ActivationConfig`, `Normalization`, `NormalizationConfig` | `nn::Activation`, `nn::Normalization` y `nn::NormKind`, legibles desde `config!` |  |
| equivalente | `Initializer` | `nn::Init`: las mismas distribuciones y además normal truncada |  |
| equivalente | `Initializer::{Constant, Normal, Ones, Uniform, Zeros}` | `Param::new` con `Tensor::full`, `Tensor::randn`, `Tensor::ones`, `Tensor::uniform` o `Tensor::zeros` |  |
| equivalente | `SwiGluConfig::{initializer, with_initializer}`, `MultiHeadAttentionConfig::{initializer, with_initializer}`, `Conv1dConfig::{initializer, with_initializer}`, `Conv2dConfig::{initializer, with_initializer}`, `Conv3dConfig::{initializer, with_initializer}`, `ConvTranspose1dConfig::{initializer, with_initializer}`, `ConvTranspose2dConfig::{initializer, with_initializer}`, `ConvTranspose3dConfig::{initializer, with_initializer}`, `DeformConv2dConfig::{initializer, with_initializer}`, `EmbeddingConfig::{initializer, with_initializer}`, `LinearConfig::{initializer, with_initializer}`, `BiRnnConfig::{initializer, with_initializer}`, `RnnConfig::{initializer, with_initializer}`, `BiGruConfig::{initializer, with_initializer}`, `GruConfig::{initializer, with_initializer}`, `BiLstmConfig::{initializer, with_initializer}`, `LstmConfig::{initializer, with_initializer}`, `TransformerDecoderConfig::{initializer, with_initializer}`, `TransformerEncoderConfig::{initializer, with_initializer}`, `PositionWiseFeedForwardConfig::{initializer, with_initializer}` | se aplica a la capa ya creada con `Init::apply` o `Init::apply_to`; sin eso, la inicialización de PyTorch |  |
| equivalente | `Reduction` | `loss::Reduction`; Auto es la media, salvo en `kl_div`, donde es `Reduction::BatchMean`. La media por ejes, con `Tensor::mean_axes` sobre `Reduction::None` |  |
| equivalente | `CrossEntropyLoss`, `CrossEntropyLossConfig` | `loss::CrossEntropy`: suavizado, pesos y clases ignoradas (pad_tokens e ignore_index van juntas en `ignore`), también en imágenes; de probabilidades en vez de logits, `CrossEntropy::nll` de su logaritmo |  |
| equivalente | `BinaryCrossEntropyLoss`, `BinaryCrossEntropyLossConfig` | `loss::bce`, `loss::bce_with_logits` y `loss::smooth_labels`. Con varias clases Burn reparte el suavizado entre todas; aquí se elige con `classes` |  |
| equivalente | `CTCLoss`, `CTCLossConfig` | `loss::Ctc` |  |
| equivalente | `RNNTLoss`, `RNNTLossConfig` | `loss::Rnnt` |  |
| equivalente | `MseLoss` | `loss::mse`, y `Tensor::mse` para la media |  |
| equivalente | `LpLoss`, `LpLossConfig` | `loss::lp` |  |
| equivalente | `HuberLoss`, `HuberLossConfig` | `loss::huber` |  |
| equivalente | `SmoothL1Loss`, `SmoothL1LossConfig` | `loss::smooth_l1` |  |
| equivalente | `GaussianNLLLoss`, `GaussianNLLLossConfig` | `loss::gaussian_nll`; una varianza menor que `eps` conserva su gradiente, como en PyTorch |  |
| equivalente | `PoissonNllLoss`, `PoissonNllLossConfig` | `loss::poisson_nll` |  |
| equivalente | `KLDivLoss`, `KLDivLossConfig` | `loss::kl_div` |  |
| equivalente | `HingeEmbeddingLoss`, `HingeEmbeddingLossConfig` | `loss::hinge_embedding` |  |
| equivalente | `MarginRankingLoss`, `MarginRankingLossConfig` | `loss::margin_ranking` |  |
| equivalente | `MultiMarginLoss`, `MultiMarginLossConfig` | `loss::multi_margin` |  |
| equivalente | `SoftMarginLoss` | `loss::soft_margin` |  |
| equivalente | `TripletMarginLoss`, `TripletMarginLossConfig` | `loss::triplet_margin`; suma 1e-6 a las diferencias, como PyTorch, y Burn no |  |
| equivalente | `CosineEmbeddingLoss`, `CosineEmbeddingLossConfig` | `loss::cosine_embedding` |  |
| equivalente | `MhaInput`, `MhaOutput`, `MultiHeadAttention`, `MultiHeadAttentionConfig` | `nn::MultiHeadAttention` y `nn::Masks`; en las máscaras de forja-rs true es visible, al revés que en Burn |  |
| equivalente | `CrossAttention`, `CrossAttentionCache`, `CrossAttentionConfig` | `nn::MultiHeadAttention::with_sizes`, `MultiHeadAttention::cross` y `nn::CrossCache` |  |
| equivalente | `MhaCache` | `nn::KvCache` (propia) y `nn::CrossCache` (cruzada) |  |
| equivalente | `TensorCache` | `nn::KvCache` |  |
| equivalente | `GeneratePaddingMask`, `SeqLengthOption`, `generate_autoregressive_mask`, `generate_padding_mask` | `nn::padding_mask`, `nn::SeqLength` y `nn::autoregressive_mask`; true es visible |  |
| equivalente | `PositionalEncoding`, `PositionalEncodingConfig`, `generate_sinusoids` | `nn::PositionalEncoding` y `nn::sinusoids` |  |
| equivalente | `RotaryEncoding`, `RotaryEncodingConfig` | `nn::Rope`, con las posiciones como argumento en vez de una tabla de tamaño fijo |  |
| equivalente | `TransformerEncoder`, `TransformerEncoderConfig`, `TransformerEncoderInput`, `TransformerEncoderLayer`, `PositionWiseFeedForward`, `PositionWiseFeedForwardConfig` | `nn::TransformerEncoder`, `nn::TransformerEncoderLayer`, `nn::FeedForward` y `nn::TransformerConfig` |  |
| equivalente | `TransformerEncoderAutoregressiveCache`, `TransformerEncoderLayerAutoregressiveCache` | `TransformerEncoder::cache` (un `KvCache` por capa) y `TransformerEncoder::step` |  |
| equivalente | `TransformerDecoder`, `TransformerDecoderAutoregressiveCache`, `TransformerDecoderConfig`, `TransformerDecoderInput`, `TransformerDecoderLayer`, `TransformerDecoderLayerAutoregressiveCache` | `nn::TransformerDecoder`, `nn::TransformerDecoderLayer`, `nn::DecoderCache` y `TransformerDecoder::step` |  |
| equivalente | `Conv1d`, `Conv1dConfig`, `Conv2d`, `Conv2dConfig`, `Conv3d`, `Conv3dConfig` | `nn::Conv`, `nn::Conv2d` |  |
| equivalente | `ConvTranspose1d`, `ConvTranspose1dConfig`, `ConvTranspose2d`, `ConvTranspose2dConfig`, `ConvTranspose3d`, `ConvTranspose3dConfig` | `nn::ConvTranspose` |  |
| equivalente | `DeformConv2d`, `DeformConv2dConfig` | `nn::DeformConv2d` |  |
| equivalente | `PaddingConfig1d`, `PaddingConfig2d`, `PaddingConfig3d` | `ConvOptions::padding`; Same con `ConvOptions::same` y Valid sin relleno |  |
| equivalente | `PaddingConfig1d::{Explicit, Valid}`, `PaddingConfig2d::{Explicit, Valid}`, `PaddingConfig3d::{Explicit, Valid}` | `ConvOptions::padding` |  |
| equivalente | `AvgPool1d`, `AvgPool1dConfig`, `AvgPool2d`, `AvgPool2dConfig`, `AvgPool3d`, `AvgPool3dConfig` | `Tensor::avg_pool` con `PoolOptions` |  |
| equivalente | `MaxPool1d`, `MaxPool1dConfig`, `MaxPool2d`, `MaxPool2dConfig`, `MaxPool3d`, `MaxPool3dConfig` | `Tensor::max_pool` con `PoolOptions` |  |
| equivalente | `LpPool1d`, `LpPool1dConfig`, `LpPool2d`, `LpPool2dConfig` | `nn::LpPool` y `Tensor::lp_pool` |  |
| equivalente | `AdaptiveAvgPool1d`, `AdaptiveAvgPool1dConfig`, `AdaptiveAvgPool2d`, `AdaptiveAvgPool2dConfig`, `AdaptiveAvgPool3d`, `AdaptiveAvgPool3dConfig` | `nn::AdaptiveAvgPool` |  |
| equivalente | `Fold4d`, `Fold4dConfig`, `Unfold4d`, `Unfold4dConfig` | `Tensor::fold`, `Tensor::unfold` |  |
| equivalente | `Interpolate1d`, `Interpolate1dConfig`, `Interpolate2d`, `Interpolate2dConfig`, `Interpolate3d`, `Interpolate3dConfig` | `Tensor::resize`, un eje por llamada |  |
| equivalente | `InterpolateMode` | `Interpolation`; el Lanczos de Burn es `Interpolation::Lanczos` con `exclude_outside` |  |
| equivalente | `InterpolateMode::{Cubic, Linear, Nearest, NearestExact}` | `Interpolation::Cubic`, `Interpolation::Linear`, `Interpolation::Nearest` |  |
| equivalente | `PixelShuffle`, `PixelShuffleConfig`, `PixelUnshuffle`, `PixelUnshuffleConfig` | `nn::PixelShuffle`, `nn::PixelUnshuffle` y los métodos de `Tensor` |  |
| equivalente | `CosineSimilarity`, `CosineSimilarityConfig`, `PairwiseDistance`, `PairwiseDistanceConfig` | `nn::CosineSimilarity` y `nn::PairwiseDistance` |  |
| equivalente | `Embedding`, `EmbeddingConfig` | `nn::Embedding`: `lookup` con un tensor de índices, `forward` con índices del host |  |
| equivalente | `Dropout`, `DropoutConfig` | `nn::dropout`, con un `Rng` explícito |  |
| equivalente | `GaussianNoise`, `GaussianNoiseConfig` | `nn::GaussianNoise` |  |
| equivalente | `InstanceNorm`, `InstanceNormConfig` | `nn::GroupNorm` con un grupo por canal |  |
| equivalente | `LayerNormConfig::{bias, with_bias}` | `LayerNorm::without_bias` |  |
| equivalente | `LocalResponseNorm`, `LocalResponseNormConfig` | `nn::LocalResponseNorm`, con la ventana de PyTorch (con tamaño par difiere de Burn en un canal) |  |
| equivalente | `BiLstm`, `BiLstmConfig`, `Lstm`, `LstmConfig` | `nn::Lstm`: estado inicial con `run_from`, y recorte, activaciones e `input_forget` en `CellOptions` |  |
| equivalente | `RnnState`, `LstmState`, `OptionalInitialLstmState` | los tensores `h` y `c` de `nn::lstm` |  |
| equivalente | `BiGru`, `BiGruConfig`, `Gru`, `GruConfig` | `nn::Gru`, de varias capas y bidireccional |  |
| equivalente | `BiRnn`, `BiRnnConfig`, `Rnn`, `RnnConfig` | `nn::Rnn`, de varias capas y bidireccional |  |
| igual | `Linear`, `LinearConfig` | `nn::Linear` |  |
| igual | `BatchNorm`, `BatchNormConfig` | `nn::BatchNorm` |  |
| igual | `GroupNorm`, `GroupNormConfig` | `nn::GroupNorm`; sin parámetros, `nn::group_norm` |  |
| igual | `LayerNorm`, `LayerNormConfig` | `nn::LayerNorm` |  |
| igual | `RmsNorm`, `RmsNormConfig` | `nn::RmsNorm` |  |
| no aplica | `LinearLayout`, `SwiGluConfig::{layout, with_layout}`, `LinearConfig::{layout, with_layout}` | forja-rs guarda siempre `[salida, entrada]`, como PyTorch |  |
| no aplica | `Identity` | con `struct` normales basta no llamar a la capa |  |
| no aplica | `GateController` | pieza interna de las capas recurrentes de Burn |  |

## burn-optim

forja-rs tiene los once optimizadores de Burn, grupos de parámetros, precisión mixta y escalado de la pérdida; `tests/optim.rs` compara cada uno con PyTorch, timm o transformers.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| a medias | `AccumulatorStorage`, `AdamMomentStorage`, `StatisticCodec`, `OptimizerStateStorage` | `state_dtype` guarda las estadísticas en un tipo flotante, el mismo para todas; falta guardarlas cuantizadas y elegir un tipo por estadística | `t_1a6dd5e5` |
| equivalente | `GradientClipping`, `GradientClippingConfig` | `optim::clip_grad_norm`, `optim::clip_grad_norm_each`, `optim::clip_grad_value` |  |
| equivalente | `GradientClipping::Norm`, `GradientClippingConfig::Norm` | `optim::clip_grad_norm_each` |  |
| equivalente | `GradientClipping::{GlobalNorm, Value, clip_gradient}`, `GradientClippingConfig::{GlobalNorm, Value, init}` | `optim::clip_grad_norm`, `optim::clip_grad_value` |  |
| equivalente | `DynLrScheduler`, `LrScheduler`, `LrSchedulerConfig` | `Schedule`, una función del paso sin estado que guardar |  |
| equivalente | `LrSchedulerConfig::{Composed, Noam}` | `Schedule::Product`, `Schedule::Sum`, `Schedule::Mean`, `Schedule::Noam` |  |
| equivalente | `ConstantLr`, `CosineAnnealingLrScheduler`, `CosineAnnealingLrSchedulerConfig`, `ExponentialLrScheduler`, `ExponentialLrSchedulerConfig`, `LinearLrScheduler`, `LinearLrSchedulerConfig`, `SequentialLrScheduler`, `SequentialLrSchedulerConfig`, `StepLrScheduler`, `StepLrSchedulerConfig` | `Schedule::Constant`, `Schedule::Cosine`, `Schedule::Exponential`, `Schedule::Linear`, `Schedule::Step`, `Schedule::Then` |  |
| equivalente | `ComposedLrScheduler`, `ComposedLrSchedulerConfig`, `SchedulerReduction` | `Schedule::Product`, `Schedule::Sum`, `Schedule::Mean`; el producto multiplica los factores de los planificadores por la tasa base |  |
| equivalente | `NoamLrScheduler`, `NoamLrSchedulerConfig` | `Schedule::Noam`, con la tasa base como factor |  |
| equivalente | `ModuleLrScheduler`, `ModuleLrSchedulerConfig`, `ModuleLearningRate` | un `Schedule` por grupo: `Groups::group_mut` y su `Optimizer::set_lr` |  |
| equivalente | `Momentum`, `MomentumConfig`, `MomentumState`, `Sgd`, `SgdConfig`, `SgdState` | `Sgd` con `Sgd::momentum`, `Sgd::dampening`, `Sgd::nesterov` y `Sgd::weight_decay`, como el SGD de PyTorch |  |
| equivalente | `AdaptiveMomentumState`, `MomentRecord`, `AdamW`, `AdamWConfig`, `AdamWState` | `AdamW` con `AdamW::amsgrad` y el decaimiento cauto `AdamW::cautious` |  |
| equivalente | `Adam`, `AdamConfig`, `AdamState` | `Adam` con `Adam::weight_decay` y `Adam::amsgrad` |  |
| equivalente | `WeightDecay`, `WeightDecayConfig`, `WeightDecayState` | el campo `weight_decay` de `Sgd`, `Adam`, `AdaGrad` y `RmsProp`, que suma al gradiente el peso por ese factor |  |
| equivalente | `Adafactor`, `AdafactorConfig`, `AdafactorState` | `Adafactor`, como el de transformers; su decaimiento de pesos usa la tasa escalada y el de Burn usa `lr` |  |
| equivalente | `AccumulatorRecord`, `AdaGrad`, `AdaGradConfig`, `AdaGradState` | `AdaGrad` |  |
| equivalente | `Adan`, `AdanConfig`, `AdanState`, `AdaptiveNesterovMomentumState` | `Adan` |  |
| equivalente | `Lamb`, `LambConfig`, `LambState` | `Lamb` |  |
| equivalente | `LBFGS`, `LBFGSConfig`, `LBFGSState`, `LineSearchFn` | `Lbfgs`: `Lbfgs::minimize` con `Lbfgs::strong_wolfe`, y `Optimizer::step` para una iteración por lote |  |
| equivalente | `Lion`, `LionConfig`, `LionState` | `Lion` |  |
| equivalente | `AdjustLrFn`, `Muon`, `MuonConfig`, `MuonState` | `Muon` y `MuonLr`; la iteración de Newton-Schulz va en `f32` |  |
| equivalente | `CenteredState`, `RmsProp`, `RmsPropConfig`, `RmsPropMomentum`, `RmsPropMomentumState`, `RmsPropState`, `SquareAvgState` | `RmsProp` con `RmsProp::momentum` y `RmsProp::centered` |  |
| equivalente | `Optimizer` | el trait `optim::Optimizer` |  |
| equivalente | `OptimizerGroupSettings`, `ModuleOptimizer`, `OptimizerRecord` | `Groups`, con `Optimizer::state`, `Optimizer::load_state` e `io::save_checkpoint`; cada grupo recorta lo suyo con `optim::clip_grad_norm` sobre sus parámetros |  |
| equivalente | `OptimizerPrecision`, `OptimizerManagedState`, `DirectWeights`, `FullMasterWeights`, `WeightStorage`, `ModuleOptimizer::with_precision` | `master_weights` y `state_dtype` de cada optimizador; sin ellos el paso se redondea al tipo del parámetro |  |
| equivalente | `GradientsAccumulator`, `GradientsParams` | `Grads`, con `Grads::add` y `Grads::scale` para acumular |  |
| equivalente | `GradientsParams::to_device`, `Optimizer::to_device` | `Grads::to_device`; el estado del optimizador sigue a su parámetro en el paso siguiente |  |
| equivalente | `MultiGradientsParams`, `GradAdaptor`, `ModuleOptimizer::step_multi` | `Optimizer::step` acepta en un mismo `Grads` gradientes de varios dispositivos, y cada parámetro da el paso en el suyo |  |
| equivalente | `TrainingPipeline` | `Pipeline::backward` |  |
| no aplica | `LearningRate`, `LrDecayState` | alias de tipos |  |
| no aplica | `LrSchedulerClone`, `LrSchedulerRecord`, `CosineAnnealingLrSchedulerState`, `ExponentialLrSchedulerState`, `LinearLrSchedulerState`, `NoamLrSchedulerState`, `StepLrSchedulerState` | un planificador sin estado no tiene nada que guardar |  |
| no aplica | `optim::RecordState`, `optim::StateMappable`, `MappableOptimizer`, `DynOptimizer`, `DynState`, `mappable::StateMappable`, `OptimizerStateMapper`, `state::RecordState`, `StateSink`, `StateSource`, `join_index`, `join_path` | cómo guarda Burn el estado de un optimizador; en forja-rs es `Optimizer::state` |  |

## burn-train

En el crate `crates/forja-train`, que es opcional: el bucle a mano de `examples/mnist` sigue valiendo.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `format_float` | `format_float`, que además escribe 0 sin exponente y pasa a notación científica desde 10 millones |  |
| equivalente | `SupervisedTraining` | `Training`; `Learner` da un paso y `Training` el entrenamiento entero |  |
| equivalente | `SupervisedTraining::gradient_checkpointing` | `Tensor::checkpoint`, en las capas que elija el modelo |  |
| equivalente | `Learner::fork` | `Learner::new` acepta un `DataParallel`, y `Learner::shares` reparte el lote |  |
| equivalente | `Learner::{load_scheduler, lr_step}` | `Learner::schedule`, `Learner::plateau` y `Learner::rates`; lo que guardan va en el checkpoint |  |
| equivalente | `LearnerModel`, `InferenceStep`, `TrainStep` | `Step`: el mismo método entrena y valida, y un modelo puede tener uno por cada tipo de lote |  |
| equivalente | `TrainOutput` | `Step::step` devuelve la salida, y `Learner::backward` calcula los gradientes de su pérdida |  |
| equivalente | `OnOptimizerStep`, `OptimizerStepOutput` | `Learner::edit_grads` antes del paso; la tasa está en `Context::lr` |  |
| equivalente | `TrainLoader`, `ValidLoader` | `DataLoader`; `DataLoader::shard` lo corta para varios dispositivos |  |
| equivalente | `EvaluationResult`, `LearnerSummary`, `LearnerSummaryConfig`, `summary::MetricEntry`, `MetricSummary`, `SummaryMetrics`, `LearningResult`, `EpochSummary` | `Report`, con el `History` de todas las épocas, que se imprime como tabla y se lee de la carpeta con `History::read` |  |
| equivalente | `Interruption` | `Interrupter::reason` |  |
| equivalente | `Evaluator`, `EvaluatorBuilder`, `EvaluationName` | `Evaluator`, con un nombre por conjunto de prueba |  |
| equivalente | `Checkpoint`, `Checkpointer`, `FileCheckpointer`, `LearningCheckpointer` | `Learner::save`, `Learner::load` y `checkpoint_path`: un solo archivo safetensors con modelo, optimizador, planificador, datos, métricas y generadores de dropout |  |
| equivalente | `AsyncCheckpointer` | `Training` escribe cada checkpoint en otro hilo |  |
| equivalente | `CheckpointingAction`, `CheckpointingStrategy` | `Keep`, que dice qué épocas conservar |  |
| equivalente | `KeepLastNCheckpoints`, `MetricCheckpointingStrategy` | `KeepLast` y `KeepBest`; además `KeepEvery` y `KeepAll` |  |
| equivalente | `ComposedCheckpointingStrategy`, `ComposedCheckpointingStrategyBuilder` | una tupla de `Keep`: se conserva lo que quiera cualquiera de ellas |  |
| equivalente | `CloneEarlyStoppingStrategy`, `EarlyStoppingStrategy` | `StopRule` |  |
| equivalente | `MetricEarlyStoppingStrategy`, `StoppingCondition` | `NoImprovement`, con `NoImprovement::warmup` |  |
| equivalente | `CheckpointerError`, `TrainingError`, `MultiDeviceStepError`, `EventProcessorError`, `EventProcessorFailure`, `MetricError` | un solo `Error` |  |
| equivalente | `WorkerFailure` | `Failure`, uno por dispositivo en `Error::Step` |  |
| equivalente | `MultiDevicesTrainStep`, `MultiTrainOutput`, `ExecutionStrategy` | `Learner::new` acepta un `DataParallel`; las métricas reciben cada trozo del lote |  |
| equivalente | `EvalMetricRegistration`, `EvalTextMetricRegistration`, `TrainMetricRegistration`, `TrainTextMetricRegistration`, `MetricRegistration`, `TextMetricRegistration` | `Training::metric`, `Training::metric_train`, `Training::metric_valid` y `Evaluator::metric`, una llamada por métrica |  |
| equivalente | `MetricMetadata` | `Context` |  |
| equivalente | `MetricAttributes`, `MetricDefinition`, `NumericAttributes` | `Metric::unit` y `Metric::higher_is_better`, que `Info` reúne |  |
| equivalente | `base::MetricEntry`, `NumericEntry`, `SerializedEntry`, `MetricState` | `Reading`, y `Metric::text` para lo que no es un número |  |
| equivalente | `Numeric`, `FormatOptions`, `NumericMetricState` | `Mean`; `Metric::value` y `Metric::running` dan el valor de la época y el que se enseña a mitad |  |
| equivalente | `PredictionAccumulatorState` | una métrica guarda los tensores que recibe en `Metric::update` y calcula en `Metric::value` |  |
| equivalente | `MetricId`, `MetricName` | el nombre de la métrica, que no se puede repetir |  |
| equivalente | `LossMetric`, `LearningRateMetric` | `Loss` y `LearningRate` |  |
| equivalente | `Aggregate`, `Direction` | `History::value` da la media de la época y `Info::higher_is_better` el sentido |  |
| equivalente | `EventStore`, `EventStoreClient` | `History::best`, `History::value` y `History::last` |  |
| equivalente | `ProgressSnapshot`, `EvaluationItem`, `EvaluatorEvent`, `LearnerEvent`, `TrainingItem`, `Event`, `MetricsUpdate`, `NumericMetricUpdate` | `Event`, con `Position`, `BatchRow` y `Running` |  |
| equivalente | `Logger`, `MetricLogger`, `EvaluationProgressLogger`, `TrainingProgressLogger`, `MetricsRenderer`, `MetricsRendererEvaluation`, `MetricsRendererTraining` | `Observer`, un trait con un método |  |
| equivalente | `FileApplicationLoggerInstaller`, `FileLogger`, `FileMetricLogger` | `FileLogger`: dos tablas, por época y por lote, y un registro de texto |  |
| equivalente | `InMemoryLogger`, `InMemoryMetricLogger` | `MemoryLogger` |  |
| equivalente | `CliMetricsRenderer`, `default_renderer` | `Plain`, la salida sin terminal; con la feature `tui` y un terminal se usa el panel |  |
| equivalente | `TuiMetricsRendererWrapper` | `Tui` |  |
| equivalente | `ItemLazy` | `Metric::measure` deja los valores en el dispositivo y muchos lotes se leen juntos |  |
| equivalente | `ModuleSharder`, `MultiDeviceOptim`, `Learner::grad_sharded`, `ExecutionStrategy::{DistributedDataParallel, ddp}` | `Learner::processes` entrena entre procesos, `DataParallel::spread` reparte los parámetros del optimizador, y con `Param::shard` los gradientes y el estado salen ya repartidos |  |
| equivalente | `AccuracyMetric` | `Accuracy`, de forja-train |  |
| equivalente | `TopKAccuracyInput`, `TopKAccuracyMetric` | `TopKAccuracy`, del crate forja-metrics, con `ClassInput`; cada métrica de ese crate es una `Metric` de forja-train |  |
| equivalente | `FBetaScoreMetric`, `HammingScore`, `HammingScoreInput`, `PrecisionMetric`, `RecallMetric` | `ClassScore`; la decisión es `Decision` y las entradas `ClassInput` |  |
| equivalente | `ClassReduction`, `ConfusionStatsInput`, `ConfusionStatsState` | `ClassInput`, `ClassScore` y `Average` |  |
| equivalente | `MatthewsCorrelationCoefficientMetric` | `Mcc` |  |
| equivalente | `AucPrMetric`, `AurocMetric` | `Curve::auroc` y `Curve::auc_pr` |  |
| equivalente | `MaeMetric`, `MseMetric`, `RegressionInput` | `MeanError`, con `Pair` |  |
| equivalente | `R2ScoreMetric` | `R2Score` |  |
| equivalente | `PerplexityInput`, `PerplexityMetric` | `Perplexity`, con `Logits` |  |
| equivalente | `BleuInput`, `BleuScore`, `BleuSmoothing` | `Bleu` y `Smoothing`, con `Tokens` o texto |  |
| equivalente | `RougeLInput`, `RougeLScore` | `RougeL` |  |
| equivalente | `CerInput`, `CharErrorRate`, `WerInput`, `WordErrorRate` | `ErrorRate::cer` y `ErrorRate::wer` |  |
| equivalente | `IterationSpeedMetric` | `IterationSpeed` |  |
| equivalente | `CpuTemperature`, `CpuUse`, `CudaMetric`, `CpuMemory` | `System`: uso y temperatura de la CPU, memoria, y uso, memoria, temperatura y potencia de cualquier GPU |  |
| equivalente | `DiceInput`, `DiceMetric`, `DiceMetricConfig` | `Dice`, con `Pair` |  |
| equivalente | `PsnrInput`, `PsnrMetric`, `PsnrMetricConfig` | `psnr` y `Psnr`; la media de un entrenamiento es `ImageMean` |  |
| equivalente | `SsimInput`, `SsimMetric`, `SsimMetricConfig` | `ssim` y `Ssim`, como torchmetrics: con la imagen reflejada en los bordes |  |
| equivalente | `MsSsimInput`, `MsSsimMetric`, `MsSsimMetricConfig` | `ms_ssim` y `MsSsim` |  |
| equivalente | `AlexFeatureExtractor`, `Lpips`, `LpipsAlex`, `LpipsConfig`, `LpipsNet`, `LpipsSqueeze`, `LpipsVgg`, `FireModule`, `SqueezeFeatureExtractor`, `VggFeatureExtractor` | `Lpips` y `LpipsNet`; las redes son internas del crate |  |
| equivalente | `get_backbone_weights_url`, `get_lpips_weights_url`, `load_pretrained_weights`, `try_load_pretrained_weights` | `fetch`, `Weights` y los `download` de cada métrica, con SHA-256 |  |
| equivalente | `Dists`, `DistsConfig` | `Dists` |  |
| equivalente | `InceptionV3FeatureExtractor`, `Fid`, `FidConfig` | `Fid` e `InceptionV3` |  |
| equivalente | `ClipOutput`, `ClipVisualEncoder`, `ClipVisualEncoderConfig`, `AfineDHead`, `AfineDHeadConfig`, `AfineQHead`, `AfineQHeadConfig`, `Afine`, `AfineConfig` | `Afine`; sus pesos son de uso no comercial |  |
| equivalente | `OffPolicyConfig` | `OffPolicyConfig`; el intervalo y los episodios de evaluación son `RlTraining::epoch_steps` y `RlTraining::eval_episodes` |  |
| equivalente | `AgentEnvLoop` | `EnvLoop` |  |
| equivalente | `AgentEnvBaseLoop` | `LockstepLoop`, que además sirve a varios entornos con una sola pasada de la política |  |
| equivalente | `AgentEnvAsyncLoop`, `AsyncAgentEnvLoopConfig`, `MultiAgentEnvLoop` | `AsyncEnvLoop`, con uno o varios entornos |  |
| equivalente | `RLTraining` | `RlTraining`, en el crate forja-rl |  |
| equivalente | `OffPolicyStrategy`, `RLStrategies` | `RlTraining::off_policy` |  |
| equivalente | `CustomRLStrategy`, `RLStrategy` | `Strategy` y `RlTraining::strategy` |  |
| equivalente | `RLResult` | `Report`; la política queda en el `PolicyLearner` |  |
| equivalente | `RLCheckpointer` | `RlTraining::checkpoints`, con `PolicyLearner::save` y `PolicyLearner::load` |  |
| equivalente | `AgentEvaluationEvent`, `RLEvent`, `RLEventProcessor` | `Monitor`, y los mismos `Event` que forja-train |  |
| equivalente | `AgentMetricRegistration`, `AgentTextMetricRegistration`, `EpisodeMetricRegistration`, `EpisodeTextMetricRegistration` | `RlTraining::metric_train`, `RlTraining::metric_agent` y `RlTraining::metric_episode` |  |
| igual | `Interrupter`, `Learner`, `ClassificationOutput`, `MultiLabelClassificationOutput`, `RegressionOutput`, `SequenceOutput`, `Adaptor`, `Metric`, `LossInput`, `Split` | mismo nombre |  |
| igual | `AccuracyInput` | mismo nombre |  |
| igual | `TimeStep`, `Trajectory`, `EpisodeSummary`, `CumulativeRewardInput`, `CumulativeRewardMetric`, `EpisodeLengthInput`, `EpisodeLengthMetric`, `ExplorationRateInput`, `ExplorationRateMetric` | mismo nombre |  |
| no aplica | `AsyncLogger` | escribir unas líneas unas pocas veces por segundo no frena el entrenamiento; un `Observer` propio puede abrir su hilo |  |
| no aplica | `SupervisedTrainingEventProcessor`, `AsyncProcessorEvaluation`, `AsyncProcessorTraining`, `EventProcessorEvaluation`, `EventProcessorTraining` | el hilo que calcula las métricas de Burn; en forja-rs se leen por grupos en el del entrenamiento |  |
| no aplica | `EvaluatorComponentTypes`, `EvaluatorComponentTypesMarker`, `TrainingComponents` | tipos internos que atan los genéricos de Burn |  |
| no aplica | `CustomLearningStrategy`, `SupervisedLearningStrategy`, `TrainingStrategy` | cambiar el bucle por dentro; en forja-rs se escribe otro con `Learner::step` o con `Learner::backward` y `Learner::update` |  |
| no aplica | `ApplicationLoggerInstaller` | instala un registro global de `tracing`; forja-rs no usa ninguno |  |
| no aplica | `RLAgentRecord`, `RLComponentsMarker`, `RLComponentsTypes`, `RLEventProcessorType`, `RLPolicyRecord`, `RLComponents` | tipos que atan los genéricos de Burn |  |

## burn-dataset

En el crate `crates/forja-data`, con cada fuente detrás de una feature.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `Dataset::{get, get_many, is_empty, iter, len}` | `Dataset::get`, `Dataset::get_many`, `Dataset::len`, `Dataset::iter`; un índice fuera de rango es un error y no un `panic` |  |
| equivalente | `SizeConfig::{Default, source}` | `SizeConfig::Source` |  |
| equivalente | `InMemDataset`, `InMemDataset::{from_csv, from_dataset, from_json_rows, new}` | `InMemory`, con `InMemory::from_csv` e `InMemory::from_json_rows` |  |
| equivalente | `FakeDataset` | `FromFn`: los elementos los calcula una función del índice |  |
| equivalente | `DatasetIterator` | `Iter` |  |
| equivalente | `DataframeDatasetError`, `DatasetError`, `Result`, `SqliteDatasetError`, `RowError`, `TextLoaderError`, `ImporterError`, `ImageLoaderError` | un solo `Error` y su `Result` |  |
| equivalente | `Mapper`, `MapperDataset` | `Transform::map`, con una función |  |
| equivalente | `ComposedDataset` | `Concat` |  |
| equivalente | `PartialDataset` | `Transform::slice` y `Transform::split` |  |
| equivalente | `SelectionDataset`, `ShuffledDataset` | `Transform::select` y `Transform::shuffled`, que dan una `Selection` |  |
| equivalente | `SamplerDataset`, `SamplerDatasetOptions` | `Transform::sample`, que sortea al construirlo, y `DataLoaderBuilder::sample`, que sortea de nuevo cada época |  |
| equivalente | `RngSource` | una semilla de 64 bits; no se siembra del sistema, así que todo se puede repetir |  |
| equivalente | `Window`, `Windows`, `WindowsDataset`, `WindowsIterator` | `Transform::windows` |  |
| equivalente | `DataframeDataset` | `FrameDataset` sobre un `Frame` propio, leído de CSV o Parquet; no recibe un DataFrame de Polars |  |
| equivalente | `SqliteDataset` | `SqliteDataset`, con la biblioteca del sistema; lee los ficheros que escribe Burn |  |
| equivalente | `SqliteDataset::{db_file, from_db_file, split}` | `SqliteDataset::open` |  |
| equivalente | `SqliteDatasetStorage`, `SqliteDatasetWriter` | `SqliteWriter`, con la ruta del fichero: `SqliteWriter::write` y `SqliteWriter::finish` |  |
| equivalente | `HuggingfaceDatasetLoader` | `HuggingFace`: descarga el Parquet del Hub, comprueba su SHA-256 y lo pasa a SQLite, sin Python |  |
| equivalente | `MnistDataset`, `MnistItem` | `datasets::mnist` y `MnistItem`, con los píxeles en bytes |  |
| equivalente | `CifarDataset`, `CifarType` | `datasets::cifar10` y `datasets::cifar100`, de los ficheros binarios originales |  |
| equivalente | `AgNewsDataset`, `AgNewsItem` | `datasets::ag_news` y `AgNewsItem`, con la clase como número |  |
| equivalente | `SpeechCommandClass`, `SpeechCommandsDataset`, `SpeechItem`, `SpeechItemRaw` | `SpeechCommands` y `SPEECH_WORDS`, del archivo oficial v0.02 y con las particiones de torchaudio |  |
| equivalente | `TextData`, `TextDatasetItem`, `TextFolderDataset` | `TextFolder` y `TextItem` |  |
| equivalente | `Annotation`, `ImageDatasetItem`, `ImageFolderDataset`, `PixelData`, `PixelDepth`, `SegmentationMask` | `ImageFolder`, `ImageItem`, `Pixels` y `Annotation` |  |
| equivalente | `ImageFolderDataset::{new_classification, new_classification_with, new_classification_with_items}` | `ImageFolder::classification`, `ImageFolder::classification_with`, `ImageFolder::classification_items` |  |
| equivalente | `ImageFolderDataset::{new_coco_detection, new_multilabel_classification_with_items, new_segmentation_with_items}` | `ImageFolder::multilabel_items`, `ImageFolder::segmentation_items`, `ImageFolder::coco_detection` |  |
| igual | `Dataset`, `SizeConfig`, `iota`, `shuffled_indices`, `BoundingBox` | mismo nombre |  |
| no aplica | `HuggingfaceDatasetLoader::{with_huggingface_cache_dir, with_huggingface_data_dir, with_trust_remote_code, with_use_python_venv}` | opciones de la biblioteca de Python |  |
| no aplica | `ImporterError::{FailToDownloadPythonDependencies, PythonNotInstalled, VenvNotInitialized}` | Burn descarga de Hugging Face con Python; forja-rs lee el Parquet sin él |  |
| no aplica | `SpeechCommandClass::{Other, Silence}`, `SpeechItemRaw::is_unknown` | clases de la versión de Hugging Face, que ya no se publica en Parquet; el archivo oficial solo trae las 35 palabras |  |

## burn-store

Carga y guardado de pesos.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `SafetensorsEntry`, `SafetensorsStore`, `SafetensorsStoreError` | `io::load`, `io::save` e `io::Remap` para renombrar, filtrar, transponer y cargar en parte |  |
| equivalente | `SafetensorsStore::{File, Memory, from_bytes, from_file, get_bytes, overwrite}` | `io::load`, `io::save`, `io::from_bytes`, `io::to_bytes` |  |
| equivalente | `SafetensorsStore::{clear_metadata, default_metadata, metadata}` | `io::save_with_metadata` e `io::read_metadata` |  |
| equivalente | `from_pytorch`, `PytorchStore`, `PytorchStoreError` | `io::PtFile` con `io::Remap` |  |
| equivalente | `BurnToPyTorchAdapter`, `PyTorchToBurnAdapter` | los nombres y formas de forja-rs ya son los de PyTorch; hacia y desde Burn, `io::Remap::rename` e `io::Remap::transpose` |  |
| equivalente | `BurnpackStore` | `io::BurnPack` e `io::burnpack::save` |  |
| equivalente | `PathFilter`, `KeyRemapper`, `map_indices_contiguous`, `map_indices_contiguous_except` | `io::Remap::include`, `io::Remap::exclude`, `io::Remap::rename`, `io::Remap::contiguous_indices` e `io::Remap::contiguous_indices_except` |  |
| equivalente | `ChainAdapter`, `IdentityAdapter`, `ModuleAdapter`, `ModuleContext` | `io::Remap::map`, por patrón del nombre y encadenable |  |
| equivalente | `FloatCastAdapter`, `HalfPrecisionAdapter` | `Param::convert`; al cargar, se convierte al tipo del parámetro |  |
| equivalente | `Applier`, `ApplyError`, `ApplyResult` | `io::Report`, que devuelve `io::Remap::load` |  |
| equivalente | `Collector`, `ModuleSnapshot`, `ModuleStore` | `Module::params` con `io::save_params` y `io::load_params` |  |
| equivalente | `NoGrouping`, `QuantizedGroup`, `TensorGrouping` | `nn::QuantLinear` junta códigos y escalas de GPTQ, AWQ, bitsandbytes y NVFP4; no hay un mecanismo para agrupaciones propias |  |
| no aplica | `SafetensorsDtype` | tipo del crate `safetensors` |  |
| no aplica | `MaybeSendSync`, `data_len`, `deferred`, `from_data`, `from_tensor`, `into_data`, `map_data`, `to_data`, `StoreTensor` | lectura diferida interna; en forja-rs `io::gguf` lee cada tensor cuando se pide |  |

## burn-vision

En el crate `crates/forja-vision`, salvo `Tensor::nms`, que también usa el importador de ONNX.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `ColorConversion` | `color::rgb_to_gray`, `gray_to_rgb`, `rgb_to_hsv` y `hsv_to_rgb` |  |
| equivalente | `BoxBlur`, `BoxBlurConfig`, `MedianBlur`, `MedianBlurConfig`, `filter2d`, `median` | `filter2d`, `box_blur`, `median_blur` y `Blur`, que los aplica al azar a un lote entero con el `Rng` que se le pase |  |
| equivalente | `BorderType`, `MorphOptions`, `MorphOptionsBuilder`, `Morphology` | `erode` y `dilate` con `Morphology` y `Border`; las imágenes son `[n, c, h, w]`, y no `[h, w, c]` |  |
| equivalente | `KernelShape`, `create_structuring_element`, `Point`, `Size` | `Element::rectangle`, `Element::cross`, `Element::ellipse` y `Element::anchored`, con filas antes que columnas |  |
| equivalente | `ConnectedStats`, `ConnectedStatsOptions`, `Connectivity`, `ConnectedComponents` | `connected_components`, que siempre numera desde 1 sin saltos y da las cajas (`Component`); se calcula en la CPU |  |
| equivalente | `NmsOptions`, `Nms` | `Tensor::nms` y `Nms`, en el núcleo; se calcula en la CPU |  |
| equivalente | `BatchDisplayOpts`, `ColorDisplayOpts`, `ImageDimOrder`, `TensorDisplayOptions`, `save_tensor_as_image` | `Picture`, con `Layout`, `Colors` y `Batch`, y la feature `image`. Un canal sale en gris y no en rojo, y sin `range` los valores van de 0 a 1 en vez de normalizarse |  |
| equivalente | `Transform2D` | `Affine::warp`, con las mismas coordenadas de -1 a 1, y `Affine::warp_pixels`, en píxeles |  |
| equivalente | `GramMatrixLoss`, `GramMatrixLossConfig` | `loss::gram_matrix`, la pérdida de una capa. La red (VGG-19) y los pesos de cada capa los pone quien la usa: un modelo no va en forja-rs |  |
| no aplica | `dispatch_bool_dtype`, `dispatch_int_dtype`, `BoolVisionOps`, `ConnectedStatsPrimitive`, `ConnectedStatsPrimitiveMetadata`, `FloatVisionOps`, `IntVisionOps`, `VisionBackend` | lo que implementa un backend de Burn |  |

## burn-signal

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `cfft`, `ifft`, `irfft`, `rfft` | `Tensor::dft`, de cualquier longitud y sobre cualquier eje |  |
| equivalente | `StftOptions`, `stft` | `Tensor::stft_with` y `Stft`; `Tensor::stft` es el caso sin centrar |  |
| igual | `istft` | mismo nombre |  |
| igual | `blackman_window`, `hamming_window`, `hann_window` | mismo nombre |  |
| no aplica | `register_fft_ops`, `SignalOps` | lo que implementa un backend de Burn |  |

## burn-linalg

Son métodos de `Tensor`. Dónde se calcula cada factorización: docs/BACKENDS.md.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `cosine_similarity` | `Tensor::cosine_similarity`, que quita el eje, como PyTorch |  |
| equivalente | `diag` | `Tensor::diagonal` |  |
| equivalente | `outer`, `outer_dim` | `Tensor::outer`, con el eje |  |
| equivalente | `Norm`, `l0_norm`, `l0_norm_dims`, `l1_norm`, `l1_norm_dims`, `l2_norm`, `l2_norm_dims`, `lp_norm`, `lp_norm_dims`, `max_abs_norm`, `max_abs_norm_dims`, `min_abs_norm`, `min_abs_norm_dims`, `vector_norm_dims` | `Tensor::vector_norm`, con la p como número (0, 1, 2, infinito...) y los ejes |  |
| equivalente | `vector_normalize` | `Tensor::vector_normalize` |  |
| igual | `cholesky`, `det`, `lu`, `matvec`, `qr`, `solve`, `svd`, `trace`, `vector_norm` | mismo nombre |  |
| no aplica | `LinalgOps` | lo que implementa un backend de Burn |  |

## burn-rl

En el crate opcional `crates/forja-rl`.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `LearnerTransitionBatch` | `TransitionBatch` |  |
| equivalente | `RLTrainOutput` | `PolicyLearner::train` da su salida, y `PolicyLearner::state`, los pesos |  |
| equivalente | `ToAction`, `ToObservation` | las conversiones de tipos de Rust: la observación sale del estado del entorno, y su acción de la de la política |  |
| equivalente | `SliceAccess` | `Batchable`: la memoria guarda los valores y arma el tensor al sacar el lote |  |
| igual | `Environment`, `EnvironmentInit`, `StepResult`, `AsyncPolicy`, `ActionContext`, `Batchable`, `Policy`, `PolicyLearner`, `PolicyState`, `Transition`, `TransitionBatch`, `TransitionBuffer` | mismo nombre |  |

## burn-shard

Experimental también en Burn.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| a medias | `CollectiveOpHandler`, `CollectiveOpRegistry`, `CustomOpPlan`, `CustomOpRule`, `ShardCustomOps` | los kernels propios corren en `Device::sharded` reuniendo antes sus entradas; falta poder dar una regla de reparto para ellos | `t_c3bc3d7f` |
| equivalente | `ShardBackend`, `CollectiveMember`, `MemberDevice`, `ShardError`, `ShardedComputeDevice`, `SplitGathers`, `ConvPass`, `Linearity`, `OpKind`, `ReducedDims`, `ReductionKind` | `Device::sharded`: un dispositivo hecho de varios. Las reglas están en su backend, una por operación, y no dependen de un registro |  |

## burn-remote

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| falta | `DrainStatus` | dejar de aceptar clientes y esperar a los que hay | `t_9de9f3c6` |
| a medias | `OpClass`, `TelemetryEvent`, `TelemetryProbe`, `TelemetrySubscription`, `TrafficAggregator`, `classify` | `Traffic` y `Event` dan bytes, peticiones y esperas; falta el desglose por tipo de operación | `t_9de9f3c6` |
| a medias | `TensorRef`, `TransferPhase`, `TransferScope` | `Backend::receive` copia entre dispositivos de un servidor; falta la copia directa entre dos servidores y sus fases | `t_9de9f3c6` |
| equivalente | `RemoteBackend`, `RemoteChannel`, `RemoteDevice`, `BackendServer` | el crate forja-remote: `Host` y `Options` en el cliente, `Server` y `Serving` en el servidor |  |
| equivalente | `Credential`, `EmptyToken`, `TokenAuthorizer` | `Token`, que no viaja: cada lado demuestra que lo conoce. Uno corto o vacío es un error |  |
| equivalente | `AllowAll`, `AuthorizationRequest`, `ClientId`, `PeerAuthorizer` | `Server::authorize` recibe un `Caller` y devuelve un `Access`; sin token solo entra la propia máquina |  |
| equivalente | `CustomOpClient` | `Server::kernel` y `Server::trust_kernels`; el cliente usa `Tensor::launch` |  |
| equivalente | `DeviceQueryError`, `DeviceQueryId` | `Host::offers`, `Device::free_memory` y `Device::memory_usage` |  |
| equivalente | `ConnectError`, `ServeError` | `Error::Device`, con el motivo en el texto |  |
| equivalente | `ServerLogging` | `Server::watch` con `Event`; el programa forja-serve los escribe |  |
| equivalente | `Transport`, `WebSocketTransport` | TCP, y WebSocket para el navegador, en el mismo puerto; el transporte no se puede cambiar |  |
| no aplica | `FusionSnapshot`, `GraphOp` | envío de grafos ya fusionados: el servidor fusiona las operaciones que recibe |  |
| no aplica | `Endpoint`, `EndpointAddr`, `EndpointId`, `RelayUrl`, `IrohHost`, `IrohIdentity`, `BURN_REMOTE_ALPN`, `RemoteProtocol`, `InvalidRelays`, `IrohRelays`, `IrohTransport` | transporte entre pares de Iroh: depende de una biblioteca muy grande; TCP y WebSocket bastan, y un túnel SSH o una VPN cifran y cruzan los routers |  |

## burn-router

Pieza con la que Burn mezcla dispositivos: reenvía cada operación a su backend.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| a medias | `RouterGraph`, `Graph`, `TensorInterpreter` | `Graph::capture` graba y `Session` repite; falta lanzar el tramo de una vez | `t_b9bfa84e` |
| equivalente | `BackendRouter`, `MultiBackendBridge`, `RouterChannel`, `RouterClient` | `Host`, del crate forja-remote, envía las operaciones a otro proceso; `Tensor::to_device` pasa tensores entre dispositivos de cualquier clase |  |
| no aplica | `binary_bool_ops`, `binary_float_cmp_ops`, `binary_float_ops`, `binary_int_cmp_ops`, `binary_int_ops`, `TensorHandle`, `Client`, `RouterClientRegistration`, `get_client`, `register_scoped_client`, `ExternalBridge`, `ExternalChannel`, `ExternalClient`, `ExternalDevice`, `ExternalDeviceError`, `RouterFuser`, `RouterFusionRuntime`, `RouterGraphExecution`, `RouterGraphExecutionState`, `InterpreterContext`, `reduce_float2int_dim_ops`, `reduce_float_dim_ops`, `reduce_int_dim_ops`, `scalar_float2int_ops`, `scalar_float_cmp_ops`, `scalar_float_dim_ops`, `scalar_float_ops`, `scalar_int_cmp_ops`, `scalar_int_dim_ops`, `scalar_int_ops`, `RouterTensor`, `unary_float_ops`, `unary_int_ops` | infraestructura interna; en forja-rs cada tensor lleva su `Device` y llama directamente al trait `Backend` |  |
| no aplica | `CustomOpConflict`, `CustomOpHandler`, `CustomOpRegistry`, `HandlerSource`, `CustomOperation` | operaciones propias a través del enrutador; `custom::register` y `custom::lookup` |  |

## burn-fusion

Los traits son internos: cuenta la función que dan, fusionar operaciones sueltas.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `Client`, `FuserProperties`, `FuserStatus`, `Fusion`, `FusionBackend`, `FusionDevice`, `FusionHandle`, `FusionRuntime`, `NumOperations`, `OperationFuser`, `OperationRan`, `Optimization`, `get_client`, `GlobalFusionClient`, `TensorSpec`, `BlockOperations`, `FusionObservation`, `FusionObserver`, `UnfusedOp`, `Collective`, `CollectivePart`, `Context`, `ScalarId`, `Operation`, `FallbackOp`, `OrderedExecution`, `MultiStream`, `FusionTensor` | `Fusion`, `Device::set_fusion` y `Device::fusion_counts`: kernels generados en CUDA, HIP, OpenCL y WGSL. Sin cola: cada resultado pendiente recuerda su operación |  |
| no aplica | `binary_float_cmp_ops`, `binary_float_ops`, `binary_int_cmp_ops`, `binary_int_ops`, `IrBackend`, `memory_checks`, `NoOp`, `reduce_ops`, `scalar_float2int_ops`, `scalar_float_cmp_ops`, `scalar_float_ops`, `scalar_int_cmp_ops`, `scalar_int_ops`, `StreamId`, `unary_float_ops`, `unary_int_ops` | macros y piezas para escribir la fusión de Burn |  |

## burn-capture

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `CaptureBackend`, `CaptureBridge`, `CaptureChannel`, `CaptureClient`, `CaptureDevice`, `CaptureError`, `CaptureScope`, `CaptureTensor`, `CapturedGraph`, `CompletedCaptureScope`, `IntoCaptureOutputs` | `Device::capture` y `Graph::capture`, que da un `graph::Graph` para `Session` |  |

## burn-ir

Representación intermedia de las operaciones de Burn.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `CapturedGraphId`, `GraphBindings`, `GraphBoundary`, `GraphId`, `GraphIr`, `ActivationOperationIr`, `BaseOperationIr`, `BoolOperationIr`, `FloatOperationIr`, `InitOperationIr`, `IntOperationIr`, `ModuleOperationIr`, `NumericOperationIr`, `OperationIr`, `TensorIr` | `graph::Graph`, `graph::Node` y `graph::Value`, con nombres de ONNX; salen de un archivo o de `Graph::capture` |  |
| no aplica | `HandleKind`, `IrBackend`, `TensorHandle`, `IrError`, `Handle`, `HandleContainer`, `TensorError`, `AdaptiveAvgPool1dBackwardOpIr`, `AdaptiveAvgPool1dOpIr`, `AdaptiveAvgPool2dBackwardOpIr`, `AdaptiveAvgPool2dOpIr`, `AdaptiveAvgPool3dBackwardOpIr`, `AdaptiveAvgPool3dOpIr`, `ArangeOpIr`, `AttentionBackwardOpIr`, `AttentionOpIr`, `AttentionOptionsIr`, `AttentionWithLogsumexpOpIr`, `AvgPool1dBackwardOpIr`, `AvgPool1dOpIr`, `AvgPool2dBackwardOpIr`, `AvgPool2dOpIr`, `AvgPool3dBackwardOpIr`, `AvgPool3dOpIr`, `BatchNormOpIr`, `BinaryOpIr`, `CastOpIr`, `CatOpIr`, `ClampOpIr`, `Conv1dBiasBackwardOpIr`, `Conv1dOpIr`, `Conv1dOptionsIr`, `Conv1dWeightBackwardOpIr`, `Conv1dXBackwardOpIr`, `Conv2dBiasBackwardOpIr`, `Conv2dOpIr`, `Conv2dOptionsIr`, `Conv2dWeightBackwardOpIr`, `Conv2dXBackwardOpIr`, `Conv3dBiasBackwardOpIr`, `Conv3dOpIr`, `Conv3dOptionsIr`, `Conv3dWeightBackwardOpIr`, `Conv3dXBackwardOpIr`, `ConvTranspose1dBiasBackwardOpIr`, `ConvTranspose1dOpIr`, `ConvTranspose1dOptionsIr`, `ConvTranspose1dWeightBackwardOpIr`, `ConvTranspose2dBiasBackwardOpIr`, `ConvTranspose2dOpIr`, `ConvTranspose2dOptionsIr`, `ConvTranspose2dWeightBackwardOpIr`, `ConvTranspose3dBiasBackwardOpIr`, `ConvTranspose3dOpIr`, `ConvTranspose3dOptionsIr`, `ConvTranspose3dWeightBackwardOpIr`, `CoordinateTransformModeIr`, `CreationOpIr`, `CrossOpIr`, `CtcLossBackwardOpIr`, `CtcLossOpIr`, `CustomOpIr`, `DeformConv2dBackwardOpIr`, `DeformConv2dOpIr`, `DeformableConv2dOptionsIr`, `DequantizeOpIr`, `DimOpIr`, `EmbeddingBackwardOpIr`, `EmbeddingOpIr`, `FlipOpIr`, `FullOpIr`, `GatherNdOpIr`, `GatherOpIr`, `GridSample2dOpIr`, `GridSampleModeIr`, `GridSampleOptionsIr`, `GridSamplePaddingModeIr`, `HardSigmoidOpIr`, `InterpolateBackwardOpIr`, `InterpolateModeIr`, `InterpolateOpIr`, `InterpolateOptionsIr`, `IrVisitorMut`, `LayerNormOpIr`, `LinearBiasBackwardOpIr`, `LinearOpIr`, `LinearWeightBackwardOpIr`, `LinearXBackwardOpIr`, `MaskFillOpIr`, `MaskWhereOpIr`, `MatmulOpIr`, `MaxPool1dOpIr`, `MaxPool1dWithIndicesBackwardOpIr`, `MaxPool1dWithIndicesOpIr`, `MaxPool2dOpIr`, `MaxPool2dWithIndicesBackwardOpIr`, `MaxPool2dWithIndicesOpIr`, `MaxPool3dOpIr`, `MaxPool3dWithIndicesBackwardOpIr`, `MaxPool3dWithIndicesOpIr`, `OperationOutput`, `PadModeIr`, `PadOpIr`, `PermuteOpIr`, `QuantizationParametersIr`, `QuantizeOpIr`, `RandomOpIr`, `ReduceDimOpIr`, `ReduceDimWithIndicesOpIr`, `ReduceDimsOpIr`, `ReduceOpIr`, `RepeatDimOpIr`, `ScalarOpIr`, `ScatterNdOpIr`, `ScatterOpIr`, `SelectAssignOpIr`, `SelectOpIr`, `ShapeOpIr`, `SliceAssignOpIr`, `SliceOpIr`, `SortOpIr`, `SortWithIndicesOpIr`, `SwapDimsOpIr`, `TopKWithIndicesOpIr`, `UnaryOpIr`, `Unfold4dOpIr`, `Unfold4dOptionsIr`, `UnfoldOpIr`, `ScalarIr`, `TensorId`, `TensorStatus` | un tipo por operación de Burn. forja-rs guarda el nombre y los atributos en `graph::Node` |  |

## burn-instrument

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| a medias | `CollectiveMemberTime`, `CollectiveOrigin`, `CollectivePath`, `CollectiveTime`, `MemberSchedule`, `MemberTime`, `PerMember`, `Unplaced`, `bounds_at_lead` | `Device::exchanged` cuenta los intercambios de cada operación y sus bytes; falta el tiempo de cada miembro | `t_c3bc3d7f` |
| equivalente | `Bounds`, `Breakdown`, `Component`, `Kernel`, `Variant`, `ComponentPath`, `BoundsScope`, `ComponentObservation`, `ComponentObserver`, `Declaration`, `Observing`, `Tag`, `bounds_scope`, `observing` | `profile::Profile` y `profile::Report`: tiempo de cada capa y kernel, hacia delante y hacia atrás, y qué parte del límite del dispositivo alcanza |  |
| equivalente | `MEASUREMENT_FILE_VERSION`, `Measurement`, `MeasurementFileError` | `profile::Report::save`, `profile::Report::load` y `profile::Report::compare` |  |
| equivalente | `ComputePeak`, `PeakFinding`, `Peaks` | `profile::Peaks` |  |
| equivalente | `tensor_bytes`, `tensor_dims`, `Instrument`, `compute`, `role_label` | `profile::layer`, `profile::scope` y `profile::work`; las capas de `nn` ya se anuncian solas |  |
| equivalente | `FusedElsewhere`, `FusedShare` | `profile::Report` reparte el tiempo de un kernel fusionado entre las capas de sus operaciones |  |

## burn-pack

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `EXTENSION`, `AtomicFile`, `Error`, `Scalar`, `ScalarConversionError`, `Reader`, `Tensor`, `Writer` | `io::BurnPack`, `io::burnpack::save`, `io::burnpack::to_bytes`, `io::burnpack::Scalar` y `Error::Format`; escribe siempre a través de un archivo temporal |  |
| no aplica | `FORMAT_VERSION`, `HEADER_SIZE`, `Header`, `MAGIC_NUMBER`, `MAX_CBOR_RECURSION_DEPTH`, `MAX_FILE_SIZE`, `MAX_METADATA_SIZE`, `MAX_TENSOR_COUNT`, `MAX_TENSOR_SIZE`, `TENSOR_ALIGNMENT`, `aligned_data_section_start`, `ReaderLimits` | detalles del formato; forja-rs aplica sus límites, que son fijos |  |
| no aplica | `Bytes`, `Shape` | tipos de CubeCL |  |

## pytorch-reader

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `Error`, `FileFormat`, `PickleValue`, `PytorchError`, `PytorchMetadata`, `PytorchReader`, `DType`, `Tensor` | `io::PtFile` (`format`, `names`, `shape`, `dtype`, `tensor`, `data`), `io::PtFormat` y `Error::Format`; no lee un pickle suelto |  |
| igual | `MAX_PICKLE_SIZE`, `MAX_TENSOR_SIZE` | mismo nombre |  |
| no aplica | `OpCode`, `PickleError`, `ByteOrder` | interior del lector; forja-rs solo lee archivos little-endian |  |
| no aplica | `BurnModuleAdapter`, `DefaultAdapter`, `NestedValue`, `DefaultMapAccess`, `DefaultSeqAccess`, `Deserializer` | cómo convierte Burn el contenido en sus módulos |  |

## burn-dispatch

Elige en ejecución el backend de cada tensor.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| no aplica | `Dispatch`, `DispatchGraph`, `Cube`, `Flex`, `flex`, `AutoCompiler`, `CubeDevice`, `CudaDevice`, `FlexDevice`, `WgpuDeviceKind`, `init_setup_async`, `AutoGraphicsApi`, `RuntimeOptions`, `WgpuDevice`, `try_init_device`, `try_init_setup`, `try_init_setup_async`, `External`, `AutodiffDevice`, `CAPABILITIES_QUERY`, `DispatchDevice`, `DispatchDeviceId`, `GradientCheckpointingStrategy`, `BackendTensor`, `DispatchAutodiffContext`, `DispatchKindConversion`, `DispatchTensor`, `DispatchTensorKind` | infraestructura interna; en forja-rs lo hace `Device`, que guarda un `Arc<dyn Backend>` |  |

## burn-autodiff

Derivación como capa sobre cualquier backend, y la forma de escribir gradientes propios.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `Backward`, `binary`, `unary`, `Ops`, `OpsKind`, `OpsPrep` | `custom::CustomOp`, una operación propia con su gradiente |  |
| equivalente | `BalancedCheckpointing`, `CheckpointStrategy`, `NoCheckpointing` | `Tensor::checkpoint` |  |
| no aplica | `Autodiff`, `Checkpointer`, `RetroForward`, `BackwardStates`, `CheckpointingError`, `DistributedRegistration`, `GradID`, `Gradients`, `NodeId`, `ComputePropertyDone`, `Init`, `MemoryBound`, `MemoryBoundRetroForward`, `NodeGuard`, `Tracked`, `UnTracked`, `broadcast_shape`, `DifferentiableTransfer`, `retro_binary`, `retro_unary`, `retro_unary_scalar` | piezas del grafo de Burn; el de forja-rs está dentro de `Tensor` |  |

## burn-backend-extension

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| no aplica | `backend_extension` | macro para añadir operaciones a los backends de Burn; en forja-rs, `custom::CustomOp` |  |

## burn-backend

El contrato que cumple cada backend de Burn. El de forja-rs es el trait `Backend`, con 13 métodos obligatorios; el resto se compone. El crate `crates/burn-forja` implementa este contrato sobre forja-rs, y con él los programas de Burn corren en sus dispositivos: ver `docs/MIGRAR-DE-BURN.md`.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `DistributedParamId`, `DistributedParams`, `close_distributed_sync_server`, `get_distributed_sync_client`, `start_distributed_sync_server`, `DistributedOps`, `GradientCallback`, `CollectiveOps`, `DimSplit`, `EmulatedCollectives` | el módulo `collective` elige entre NCCL o RCCL, la copia de tarjeta a tarjeta y pasar por el host; no hay servidor de gradientes: `DataParallel::reduce` y `Group::reduce` los suman tras `backward` |  |
| equivalente | `EnvironmentId`, `EnvironmentOrigin`, `SaveOptions`, `SavedContent`, `EnvironmentError` | `backend::cache` |  |
| equivalente | `ProfileOptions`, `ProfileToken`, `profile_system_time`, `profile_with_tokens` | `profile::Clock` y `profile::Span` |  |
| equivalente | `DeviceTelemetry` | `Telemetry` |  |
| equivalente | `LinkKey`, `LinkRoute`, `ThroughputError`, `ThroughputKey`, `ThroughputMode`, `ThroughputValue`, `measure_device_peaks`, `measure_link_throughput`, `measure_peak_throughput`, `transfer_route`, `HostTransfer`, `MatmulTile`, `measurement::MemoryAccess`, `Peak`, `PeakError`, `PeakKey` | `profile::Peaks` |  |
| equivalente | `MemoryPoolUsage`, `MemoryReport`, `SlicedPoolReport` | `MemoryUsage` |  |
| equivalente | `DTypeUsage`, `DTypeUsageSet`, `DeviceDescription`, `HardwareKind` | `DeviceInfo`, `DeviceKind` y `Device::computes` |  |
| no aplica | `BoolTensor`, `tensor::Device`, `FloatTensor`, `IntTensor`, `QuantizedTensor`, `DeviceHandle`, `SplitPolicy`, `HashMap`, `device/*`, `AutodiffBackend`, `Backend`, `BackendGraph`, `BackendTypes`, `GraphUnsupported`, `cubecl::Device`, `cubecl::MemoryAccess`, `RuntimeId`, `DeviceOps`, `get_device_settings`, `get_or_init_device_settings`, `set_default_dtypes`, `ActivationOps`, `BoolTensorOps`, `IntTensorOps`, `AttentionCache`, `AttentionShapes`, `attention_backward_default`, `attention_fallback`, `attention_fallback_over_cache`, `attention_with_logsumexp_default`, `AttentionBackward`, `BatchNormTrain`, `BatchNormTrainBackward`, `Conv2dBackward`, `Conv3dBackward`, `DeformConv2dBackward`, `InterpolateBackward`, `MaxPool1dBackward`, `MaxPool1dWithIndices`, `MaxPool2dBackward`, `MaxPool2dWithIndices`, `MaxPool3dBackward`, `MaxPool3dWithIndices`, `ModuleOps`, `calculate_conv_output_shape`, `calculate_conv_output_size`, `calculate_conv_output_size_asymmetric`, `calculate_conv_output_sizes`, `calculate_conv_padding`, `calculate_conv_transpose_output_shape`, `calculate_conv_transpose_output_size`, `calculate_padding_out`, `calculate_pool_output_shape`, `calculate_pool_output_size`, `pad_asymmetric_conv_input`, `ctc_grad_from_alpha_beta_default`, `ctc_loss_backward_default`, `ctc_loss_default`, `float_grid_sample_2d_ref`, `calculate_unfold_shape`, `calculate_unfold_windows`, `QTensorOps`, `ReadFuture`, `FloatTensorOps`, `TransactionOps`, `TransactionPrimitive`, `TransactionPrimitiveData`, `TensorMetadata`, `TensorPrimitive`, `reader/*`, `RouterDeviceType`, `CubeCapabilities`, `RACED_PRIORITY`, `ordered_group`, `raced_group`, `with_roofline_bounds`, `dtype_to_elem_type`, `dtype_to_storage_type`, `elem_type_to_dtype`, `reduce_operation_to_cubecl`, `dequant_op_flow`, `dequant_op_quant`, `doc_tensor`, `QuantConversion`, `QuantJoin`, `join`, `relevel`, `QuantizationParametersPrimitive`, `compute_q_params`, `compute_range` | contrato interno para autores de backends; `Backend` |  |
| no aplica | `AutotuneStatistics` | cuántas variantes se han medido, ver `autotune` |  |
| no aplica | `CompilationStatistics` | cuántos kernels se han compilado: los archivos que aparecen en `backend::cache::dir` |  |
| no aplica | `ExecutionMode`, `ExecutionModeToken`, `ExecutionStatistics`, `ProcessMode`, `StreamMode`, `UnknownExecutionMode` | compilar sin ejecutar, ver `Device::mode` |  |

## feature

Las features de `burn/Cargo.toml`. En forja-rs: `std`, `gpu`, `webgl`, `native` y `npu`, todas activas por defecto porque ninguna pide un SDK.

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| equivalente | `std` | feature `std`: sin ella compila en `no_std` ([EMBEBIDOS.md](EMBEBIDOS.md)), probado en QEMU. No en Cortex-M0, que Burn sí admite |  |
| equivalente | `instrument`, `persistence` | `profile::Profile` y `backend::cache`, siempre compilados: apagados no cuestan nada medible |  |
| equivalente | `audio`, `dataset`, `network`, `sqlite` | features `network`, `datasets`, `audio` y `sqlite` de forja-data |  |
| equivalente | `train`, `tui` | el crate forja-train y su feature `tui` |  |
| equivalente | `metrics` | `System` de forja-train, siempre compilado: uso de CPU, memoria y GPU |  |
| equivalente | `optim` | el módulo `optim`, siempre |  |
| equivalente | `store` | módulo `io`, con `io::Remap` |  |
| equivalente | `safetensors` | módulo `io`, siempre |  |
| equivalente | `pytorch` | `io::PtFile`, siempre incluido |  |
| equivalente | `linalg`, `signal` | siempre incluidas |  |
| equivalente | `vision` | el crate forja-vision |  |
| equivalente | `rl` | el crate forja-rl |  |
| equivalente | `autodiff` | siempre incluida |  |
| equivalente | `capture`, `fusion` | siempre activos: `Device::set_fusion` y `Graph::capture` |  |
| equivalente | `rayon`, `simd` | siempre activos: el crate `gemm`, núcleos propios y Rayon |  |
| equivalente | `x86-v4` | siempre activo y elegido en ejecución: el de `gemm` y núcleos propios con AVX-512 |  |
| equivalente | `remote`, `remote-server`, `remote-websocket` | el crate forja-remote, con las tres cosas siempre incluidas |  |
| equivalente | `cuda`, `rocm` | feature `native`: `cuda:N`, `hip:N` y además `opencl:N`, sin SDK al compilar |  |
| equivalente | `vulkan`, `webgpu`, `wgpu` | feature `gpu`: `gpu:N` con Vulkan, Metal, DX12 o WebGPU |  |
| equivalente | `metal`, `wgpu-msl` | feature `gpu`, por wgpu; sin probar en un Mac |  |
| equivalente | `cpu`, `flex` | `cpu`, siempre incluido |  |
| equivalente | `extension` | `custom::CustomOp` y `Tensor::launch` |  |
| equivalente | `shard` | `Device::sharded` se compila siempre |  |
| igual | `apple-amx` | la feature del mismo nombre; solo se ha comprobado que compila |  |
| igual | `external` | `Device::external`, sin feature |  |
| no aplica | `default`, `doc` | composición de otras features |  |
| no aplica | `sqlite-bundled` | en Burn es ya un alias de `sqlite`; forja-data carga la biblioteca del sistema |  |
| no aplica | `cubecl`, `template` | kernels en el lenguaje de Burn; en forja-rs, `custom::Kernel` |  |
| no aplica | `ir` | acceso a la representación interna de Burn |  |
| no aplica | `autotune`, `autotune-checks` | elegir kernels midiendo en cada máquina. Medido: las reglas fijas pierden un 1 % frente a la mejor opción en CUDA y HIP, y con la máquina ocupada la medida elige mal |  |

## onnx

| Estado | En Burn | En forja-rs | Tarjeta |
|---|---|---|---|
| igual | `Abs`, `Acos`, `Acosh`, `Add`, `AffineGrid`, `And`, `ArgMax`, `ArgMin`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Attention`, `AveragePool1d`, `AveragePool2d`, `AveragePool3d`, `BatchNormalization`, `Bernoulli`, `BitShift`, `BitwiseAnd`, `BitwiseNot`, `BitwiseOr`, `BitwiseXor`, `BlackmanWindow`, `Cast`, `CastLike`, `Ceil`, `Celu`, `CenterCropPad`, `Clip`, `Col2Im`, `Compress`, `Concat`, `Constant`, `ConstantOfShape`, `Conv1d`, `Conv2d`, `Conv3d`, `ConvInteger`, `ConvTranspose1d`, `ConvTranspose2d`, `ConvTranspose3d`, `Cos`, `Cosh`, `CumProd`, `CumSum`, `DeformConv`, `DepthToSpace`, `DequantizeLinear`, `Det`, `DFT`, `Div`, `Dropout`, `DynamicQuantizeLinear`, `Einsum`, `Elu`, `Equal`, `Erf`, `Exp`, `Expand`, `EyeLike`, `Flatten`, `Floor`, `Gather`, `GatherElements`, `GatherND`, `Gelu`, `Gemm`, `GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, `Greater`, `GreaterOrEqual`, `GridSample`, `GroupNormalization`, `GRU`, `HammingWindow`, `HannWindow`, `Hardmax`, `HardSigmoid`, `HardSwish`, `Identity`, `If`, `ImageScaler`, `Imputer`, `InstanceNormalization`, `IsInf`, `IsNaN`, `LayerNormalization`, `LeakyRelu`, `Less`, `LessOrEqual`, `Linear`, `Log`, `LogSoftmax`, `Loop`, `LpNormalization`, `LpPool1d`, `LpPool2d`, `LRN`, `LSTM`, `MatMul`, `MatMulInteger`, `Max`, `MaxPool1d`, `MaxPool2d`, `Mean`, `MeanVarianceNormalization`, `MelWeightMatrix`, `Min`, `Mish`, `Mod`, `Mul`, `Multinomial`, `Neg`, `NonMaxSuppression`, `NonZero`, `Not`, `OneHot`, `OneHotEncoder`, `Or`, `Pad`, `Pow`, `PRelu`, `QLinearConv`, `QLinearMatMul`, `QuantizeLinear`, `RMSNormalization`, `RNN`, `RandomNormal`, `RandomNormalLike`, `RandomUniform`, `RandomUniformLike`, `Range`, `Reciprocal`, `ReduceL`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMean`, `ReduceMin`, `ReduceProd`, `ReduceSum`, `ReduceSumSquare`, `Relu`, `Reshape`, `Resize`, `ReverseSequence`, `Round`, `Scaler`, `Scan`, `Scatter`, `ScatterElements`, `ScatterND`, `Selu`, `Shape`, `Shrink`, `Sigmoid`, `Sign`, `Sin`, `Sinh`, `Size`, `Slice`, `Softmax`, `Softplus`, `Softsign`, `SpaceToDepth`, `Split`, `Sqrt`, `Squeeze`, `STFT`, `Sub`, `Sum`, `SVMRegressor`, `SwiGLU`, `Swish`, `Tan`, `Tanh`, `ThresholdedRelu`, `Tile`, `TopK`, `Transpose`, `Trilu`, `Upsample`, `Where`, `Xor`, `Unsqueeze` | `graph::Graph` lo importa y ejecuta; lo que falla de cada uno está en [ONNX.md](ONNX.md) |  |
| no aplica | `Im`, `ImageDecoder`, `MaxRoiPool`, `RegexFullMatch`, `StringConcat`, `StringNormalizer`, `StringSplit` | burn-onnx no lo importa; forja-rs tampoco |  |
| no aplica | `ConcatFromSequence`, `MaxUnpool`, `NegativeLogLikelihoodLoss`, `Optional`, `OptionalGetElement`, `OptionalHasElement`, `RoiAlign`, `RotaryEmbedding`, `SequenceAt`, `SequenceConstruct`, `SequenceEmpty`, `SequenceErase`, `SequenceInsert`, `SequenceLength`, `SequenceMap`, `SoftmaxCrossEntropyLoss`, `SplitToSequence`, `TensorScatter`, `TfIdfVectorizer`, `Unique` | burn-onnx no lo importa; forja-rs sí |  |
