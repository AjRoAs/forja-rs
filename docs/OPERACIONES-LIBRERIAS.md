# Cada operación contra las demás librerías

<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->

Milisegundos, y en negrita la más rápida de cada fila. Cada librería, en su modo más rápido. La meta de forja se cuenta contra
PyTorch, en [OPERACIONES.md](OPERACIONES.md); las demás informan. Versiones, cómo se mide y qué se comprobó, en
[operaciones/LEEME.md](operaciones/LEEME.md).

- «no existe»: la librería no tiene esa operación en ese dispositivo. «distinto»: la tiene, pero da otro resultado que forja, y
  no se midió. «falla»: da error. «–»: sin medir.

| Dispositivo | Librería | Filas | forja más rápida | Igual (±5 %) | forja más lenta | forja / librería, media geométrica |
|---|---|---|---|---|---|---|
| CUDA | PyTorch | 441 | 188 | 187 | 66 | 0.79 |
| CUDA | JAX | 475 | 332 | 26 | 117 | 0.78 |
| CUDA | ONNX Runtime | 290 | 101 | 131 | 58 | 0.77 |
| CPU | PyTorch | 449 | 320 | 38 | 91 | 0.53 |
| CPU | JAX | 479 | 335 | 28 | 116 | 0.58 |

## CUDA

| Operación | forja | PyTorch | JAX | ONNX Runtime |
|---|---|---|---|---|
| elem add | 0.514 | 0.513 | 0.563 | **0.512** |
| elem mul | 0.513 | **0.512** | 0.547 | 0.517 |
| elem div | 0.514 | **0.512** | 0.55 | 0.516 |
| elem add broadcast row | 0.366 | 0.354 | 0.391 | **0.352** |
| elem add scalar | **0.346** | 0.354 | 0.394 | 0.358 |
| elem maximum | 0.512 | **0.509** | 0.546 | 0.517 |
| elem pow tensor | **0.509** | 0.514 | 0.552 | 0.517 |
| elem greater | 0.352 | **0.342** | 0.377 | 0.344 |
| elem where | **0.542** | 0.553 | 0.621 | 0.559 |
| elem masked_fill | 0.414 | 0.741 | 0.439 | **0.404** |
| elem clamp | **0.347** | 0.354 | 0.396 | 0.352 |
| elem exp | **0.346** | 0.355 | 0.398 | 0.354 |
| elem log | **0.353** | 0.354 | 0.396 | 0.354 |
| elem sqrt | 0.353 | 0.354 | 0.396 | **0.351** |
| elem reciprocal | 0.356 | **0.355** | 0.397 | 0.356 |
| elem sin | **0.342** | 0.354 | 0.398 | 0.351 |
| elem erf | **0.349** | 0.354 | 0.4 | 0.355 |
| elem powf 2.5 | **0.35** | 0.354 | 0.397 | 0.357 |
| act relu | **0.349** | 0.354 | 0.391 | 0.357 |
| act gelu | **0.35** | 0.352 | 0.405 | 0.35 |
| act gelu tanh | 0.348 | 0.354 | 0.389 | **0.345** |
| act silu | **0.349** | 0.353 | 0.393 | 0.353 |
| act sigmoid | **0.349** | 0.352 | 0.384 | 0.356 |
| act tanh | **0.348** | 0.353 | 0.385 | 0.35 |
| act softplus | **0.349** | 0.354 | 0.385 | 0.351 |
| act leaky_relu | **0.349** | 0.353 | 0.385 | 0.355 |
| act elu | 0.35 | 0.354 | 0.383 | **0.349** |
| act mish | **0.349** | 0.351 | 0.387 | 1.2 |
| act hard_swish | **0.348** | 0.352 | 0.385 | 0.354 |
| type f32 to f16 | 0.267 | **0.257** | 0.285 | 0.26 |
| type f16 to f32 | 0.282 | **0.275** | 0.31 | 0.277 |
| type f32 to i32 | **0.35** | 0.354 | 0.384 | 0.356 |
| reduce sum all | **0.173** | 0.176 | 0.204 | 0.174 |
| reduce sum last axis | **0.172** | **0.172** | 0.199 | 0.175 |
| reduce sum first axis | **0.176** | 0.177 | 0.207 | 0.202 |
| reduce mean middle axis | 0.174 | **0.173** | 0.201 | 0.302 |
| reduce max last axis | **0.172** | **0.172** | 0.2 | 1.08 |
| reduce argmax last axis | 0.174 | **0.172** | 0.2 | 0.176 |
| reduce var last axis | **0.172** | 0.175 | 0.198 | no existe |
| reduce prod last axis | **0.172** | 0.172 | 0.202 | 1.08 |
| reduce norm L2 last axis | 0.172 | **0.17** | 0.2 | 1.08 |
| reduce logsumexp last axis | **0.173** | 0.958 | 0.362 | 3.01 |
| scan cumsum last axis | **0.355** | 0.368 | 0.384 | 6.15 |
| scan cumsum 16.8M | **0.347** | – | 0.616 | > 60 s |
| norm softmax | 0.355 | **0.352** | 0.382 | 0.354 |
| norm log_softmax | **0.35** | 0.357 | 0.382 | 0.355 |
| norm layer_norm | **0.349** | 0.358 | 0.384 | 0.357 |
| norm rms_norm | **0.349** | 0.354 | 0.38 | 0.353 |
| move transpose | 0.552 | 0.707 | 0.39 | **0.354** |
| move concat | **0.693** | 0.704 | 0.738 | 0.699 |
| move pad | 0.519 | 0.525 | 0.39 | **0.368** |
| move roll | **0.357** | 0.366 | 0.386 | no existe |
| move flip | 0.354 | 0.355 | 0.387 | **0.35** |
| move triu | **0.27** | 0.274 | 0.384 | 0.271 |
| move repeat | 0.694 | 0.715 | 0.736 | **0.543** |
| index gather | 0.353 | 0.523 | 0.414 | **0.351** |
| index scatter_add | 1.43 | 0.933 | 0.926 | **0.872** |
| index scatter amax | 1.64 | 1.89 | **0.877** | 1.54 |
| index embedding | 0.401 | **0.359** | 0.432 | 0.404 |
| index nonzero | **0.661** | 1 | 5.98 | 0.766 |
| sort sort last axis | **1.07** | 2.11 | 4.54 | 4.92 |
| sort topk 50 | 1.01 | 2 | **0.998** | 3.18 |
| sort sort 4M | 0.804 | 1.18 | **0.748** | 1.58 |
| random normal | **0.161** | 0.171 | 0.307 | 0.171 |
| random seeded uniform | **0.162** | – | no existe | no existe |
| random seeded normal | **0.161** | – | no existe | no existe |
| random uniform | **0.163** | 0.17 | 0.209 | 0.17 |
| random bernoulli | **0.162** | 0.17 | 0.204 | 0.738 |
| matmul 1024 | 0.16 | 0.11 | 0.167 | **0.11** |
| act tanhshrink | **0.347** | 0.865 | 0.397 | no existe |
| norm softmax middle axis | 0.802 | 0.834 | **0.419** | 1.05 |
| index gather random | 0.661 | 0.74 | 0.688 | **0.634** |
| index scatter_add random | **1.43** | 1.68 | 1.45 | 1.44 |
| index scatter amax random | 1.76 | 2.64 | **1.7** | 2.05 |
| index gather_nd | 15.5 | 15.1 | **10.6** | 17.7 |
| move concat last axis | **0.685** | 0.71 | 0.743 | 0.696 |
| move flip last axis | **0.343** | 0.358 | 0.386 | 0.353 |
| move pad reflect | 0.375 | **0.369** | 0.395 | 0.369 |
| move pad edge | 0.376 | **0.364** | 0.402 | 0.369 |
| move pad circular | **0.376** | 0.381 | 0.396 | 7.26 |
| matmul f16 1024 | 0.0602 | 0.0612 | 0.0951 | **0.0591** |
| matmul 2048 | 1.08 | 0.792 | 0.83 | **0.727** |
| matmul f16 2048 | **0.364** | 0.367 | 0.428 | 0.365 |
| matmul 4096 | 8.08 | 5.62 | 5.83 | **5.52** |
| matmul linear 16x1024, 1024 to 4096 | 8.61 | 5.61 | 5.7 | **5.59** |
| matmul f16 linear 16x1024, 1024 to 4096 | 3.02 | 2.83 | **2.82** | 2.93 |
| matmul matrix by vector 4096 | **0.17** | 0.172 | 0.2 | **0.17** |
| matmul batch 4096 of 64 | **0.515** | 0.52 | 0.553 | 0.523 |
| matmul scores 8x16 heads, 1024 | 1.91 | 1.64 | 1.6 | **1.58** |
| attention 8x16 heads, 1024 | **3.86** | 5.1 | 6.08 | 5.01 |
| attention causal 8x16 heads, 1024 | **2.18** | 2.92 | 6.02 | 2.87 |
| matmul dot 16.8M | **0.327** | 0.329 | 0.36 | 0.352 |
| conv2d 3x3 2x320x64x64 | **0.427** | 0.717 | 0.809 | 0.723 |
| conv2d f16 3x3 2x320x64x64 | 0.497 | **0.364** | 0.383 | 0.389 |
| grad conv2d 3x3 2x320x64x64 | 1.73 | 2.12 | **1.65** | no existe |
| conv2d 3x3 1x512x128x128 | **1.72** | 3.48 | 3.93 | 3.48 |
| conv2d f16 3x3 1x512x128x128 | 2 | 1.82 | 1.86 | **1.82** |
| grad conv2d 3x3 1x512x128x128 | **6.87** | 9.86 | 7 | no existe |
| conv2d 3x3 stride 2 2x320x64x64 | 0.426 | **0.227** | 0.338 | 0.231 |
| conv2d f16 3x3 stride 2 2x320x64x64 | 0.159 | **0.132** | 0.141 | **0.132** |
| grad conv2d 3x3 stride 2 2x320x64x64 | 1.51 | 0.795 | **0.592** | no existe |
| conv2d 1x1 16x256x56x56 | 1.15 | 0.986 | 1.43 | **0.595** |
| conv2d f16 1x1 16x256x56x56 | 0.789 | 0.702 | 0.727 | **0.315** |
| grad conv2d 1x1 16x256x56x56 | 4.49 | 3.68 | **1.9** | no existe |
| conv2d 7x7 stride 2 32x3x224x224 | **0.975** | 1.05 | 1.3 | 1.03 |
| conv2d f16 7x7 stride 2 32x3x224x224 | 1.4 | 0.888 | **0.651** | 0.893 |
| grad conv2d 7x7 stride 2 32x3x224x224 | 6.52 | 4.28 | **3.62** | no existe |
| conv2d depthwise 7x7 16x384x56x56 | 1.08 | 2.29 | 1.92 | **0.641** |
| conv2d f16 depthwise 7x7 16x384x56x56 | 1.66 | 2.37 | 0.75 | **0.631** |
| grad conv2d depthwise 7x7 16x384x56x56 | **3.16** | 8.32 | 5.31 | no existe |
| conv2d dilated 3x3 8x256x64x64 | **0.935** | 1.85 | 2.27 | 1.97 |
| conv2d f16 dilated 3x3 8x256x64x64 | 1.54 | **0.963** | 0.98 | 0.973 |
| grad conv2d dilated 3x3 8x256x64x64 | **3.84** | 6.08 | 5.13 | no existe |
| conv1d 3 8x512x3000 | **1.54** | 1.87 | 3.76 | 1.88 |
| conv1d f16 3 8x512x3000 | 1.33 | 1.06 | 1.08 | **1.06** |
| grad conv1d 3 8x512x3000 | **5.6** | 6.6 | 7.24 | no existe |
| conv3d 3x3x3 1x64x32x64x64 | **1.14** | 1.66 | 1.77 | 1.66 |
| conv3d f16 3x3x3 1x64x32x64x64 | 1.37 | 0.794 | 0.837 | **0.794** |
| grad conv3d 3x3x3 1x64x32x64x64 | **4.01** | 7.74 | 6.67 | no existe |
| conv2d transposed 4x4 stride 2 | **0.844** | 1.03 | 1.15 | 1.03 |
| pool max 2x2 | 0.637 | 0.937 | 0.712 | **0.636** |
| pool max 3x3 stride 2 | **0.631** | 0.924 | 0.705 | 0.641 |
| pool avg 2x2 | 0.657 | 0.743 | 0.685 | **0.636** |
| pool global average | 0.517 | **0.495** | 0.539 | 0.548 |
| norm group_norm 32 | 1.57 | **1.57** | 2.18 | no existe |
| resize nearest x2 | **2.92** | 2.94 | 2.94 | 2.99 |
| resize bilinear x2 | **2.94** | 3.87 | 8.85 | 3.77 |
| resize bicubic x2 | **2.87** | 4.01 | no existe | 4.35 |
| move pixel_shuffle | 1.09 | 2.15 | 1.15 | **1.07** |
| move permute NCHW to NHWC | 1.26 | 2.17 | 1.14 | **1.1** |
| recurrent LSTM 2x512 bidirectional | 19.7 | 9.35 | **8.63** | 8.66 |
| fft STFT 8x30 s | **0.465** | 0.7 | 0.612 | no existe |
| fft complex 4096x1024 | **0.175** | 0.18 | 0.213 | no existe |
| linalg cholesky 1024 | 0.424 | **0.287** | 0.302 | no existe |
| linalg solve 1024 | 2.11 | 2.02 | **1.46** | no existe |
| linalg lu 1024 | 1.96 | 1.97 | **1.34** | no existe |
| linalg qr 1024 | **3.64** | 5.31 | 5.28 | no existe |
| linalg svd 512 | **9.52** | 15.5 | 15.5 | no existe |
| linalg cholesky 256x64 | 0.122 | – | **0.118** | no existe |
| linalg solve 256x64 | **0.118** | – | 0.272 | no existe |
| linalg inverse 256x64 | **0.154** | – | 0.47 | 0.425 |
| linalg det 256x64 | **0.118** | – | 0.192 | no existe |
| linalg lu 256x64 | 0.335 | – | **0.229** | no existe |
| linalg qr 256x64 | 4.46 | – | **2.93** | no existe |
| linalg svd 256x64 | **28.2** | – | 194 | no existe |
| linalg cholesky 512 | 0.211 | – | **0.168** | no existe |
| linalg solve 512 | 1.11 | – | **0.704** | no existe |
| linalg inverse 512 | 1.29 | – | **0.873** | 24.6 |
| linalg det 512 | 1.02 | – | **0.617** | no existe |
| linalg lu 512 | 1.03 | – | **0.62** | no existe |
| linalg qr 512 | **1.47** | – | 1.5 | no existe |
| linalg inverse 1024 | 2.84 | – | **2.14** | 196 |
| linalg det 1024 | 1.95 | – | **1.29** | no existe |
| linalg svd 1024 | **42.5** | – | 53.3 | no existe |
| linalg cholesky 2048 | 0.976 | – | **0.773** | no existe |
| linalg solve 2048 | 4.9 | – | **3.59** | no existe |
| linalg inverse 2048 | 8.51 | – | **7.21** | 1.56e+03 |
| linalg det 2048 | 4.6 | – | **3.25** | no existe |
| linalg lu 2048 | 4.81 | – | **3.51** | no existe |
| linalg qr 2048 | **10.4** | – | 13.7 | no existe |
| linalg svd 2048 | 212 | – | **149** | no existe |
| linalg cholesky 4096 | 5.01 | – | **4.53** | no existe |
| linalg solve 4096 | 14.6 | – | **11.8** | no existe |
| linalg inverse 4096 | 32.9 | – | **30** | 1.58e+04 |
| linalg det 4096 | 14.1 | – | **10.9** | no existe |
| linalg lu 4096 | 15.6 | – | **13.4** | no existe |
| linalg qr 4096 | 38.6 | – | **28.5** | no existe |
| linalg svd 4096 | 2.75e+03 | – | **810** | no existe |
| trig cos | **0.342** | 0.355 | 0.392 | 0.35 |
| trig tan | **0.347** | 0.355 | 0.387 | no existe |
| trig asin | **0.346** | 0.354 | 0.39 | no existe |
| trig acos | **0.347** | 0.354 | 0.378 | no existe |
| trig atan | **0.346** | 0.355 | 0.383 | no existe |
| trig atan2 | **0.506** | 0.514 | 0.556 | no existe |
| trig sinh | **0.348** | 0.355 | 0.382 | no existe |
| trig cosh | **0.348** | 0.356 | 0.381 | no existe |
| trig asinh | **0.349** | 0.355 | 1.06 | no existe |
| trig acosh | **0.349** | 0.354 | 1.11 | no existe |
| trig atanh | **0.35** | 0.352 | 1.05 | no existe |
| trig hypot | **0.507** | 0.517 | 0.556 | no existe |
| math sub | **0.507** | 0.515 | 0.558 | 0.512 |
| math neg | **0.349** | 0.353 | 0.387 | 0.353 |
| math abs | **0.345** | 0.354 | 0.389 | 0.349 |
| math sign | **0.346** | 0.353 | 0.385 | 0.353 |
| math square | **0.345** | 0.35 | 0.387 | no existe |
| math erfc | **0.349** | 0.352 | 0.389 | no existe |
| math log1p | **0.345** | 0.351 | 0.388 | no existe |
| math expm1 | **0.347** | 0.353 | 0.385 | no existe |
| math floor | **0.346** | 0.353 | 0.384 | 0.352 |
| math ceil | 0.348 | 0.353 | 0.382 | **0.346** |
| math round | **0.349** | 0.354 | 0.389 | 0.35 |
| math trunc | **0.349** | 0.354 | 0.388 | no existe |
| math minimum | **0.506** | 0.515 | 0.545 | 0.511 |
| math fmod | **0.509** | 0.511 | 0.561 | 0.514 |
| math remainder | **0.509** | 0.515 | 0.554 | no existe |
| math div_trunc | **0.508** | 0.514 | 0.549 | no existe |
| math logaddexp | **0.508** | 0.516 | 0.552 | no existe |
| logic equal | 0.347 | 0.35 | 0.387 | **0.342** |
| logic less or equal scalar | 0.194 | 0.195 | 0.211 | **0.19** |
| logic is_nan | 0.204 | 0.205 | 0.215 | **0.182** |
| logic is_finite | **0.204** | 0.849 | 0.213 | no existe |
| logic is_close | **0.354** | 3.64 | 0.401 | no existe |
| logic any | **0.0283** | 0.0327 | 0.0458 | no existe |
| logic all | **0.0283** | 0.0305 | 0.044 | no existe |
| logic all last axis | **0.0285** | 0.0315 | 0.0452 | no existe |
| logic and | 0.102 | **0.101** | 0.138 | 0.101 |
| logic not | 0.0373 | **0.0262** | 0.0523 | 0.0675 |
| act celu | **0.342** | 0.356 | 0.385 | no existe |
| act selu | **0.348** | 0.355 | 0.385 | 0.356 |
| act prelu | 0.361 | **0.354** | 0.394 | 0.355 |
| act hard_shrink | **0.338** | 0.358 | 0.383 | 0.359 |
| act soft_shrink | **0.348** | 0.356 | 0.385 | 0.357 |
| act softsign | **0.348** | 1.22 | 0.387 | 0.356 |
| act log_sigmoid | **0.347** | 0.356 | 0.385 | no existe |
| act hard_sigmoid | **0.349** | 0.352 | 0.385 | 0.352 |
| act threshold | **0.348** | 0.357 | 0.395 | no existe |
| act glu | **0.259** | 0.26 | 0.293 | no existe |
| act softmin | 0.695 | 0.707 | **0.386** | no existe |
| act swiglu | **0.514** | 0.866 | 0.551 | no existe |
| int add | **0.51** | 0.513 | 0.561 | 0.516 |
| int add scalar | **0.353** | 0.355 | 0.395 | 0.356 |
| int mul | **0.506** | 0.513 | 0.551 | 0.511 |
| int div_trunc | **0.514** | 0.514 | 0.549 | 0.515 |
| int remainder | **0.51** | 0.516 | 0.554 | 0.689 |
| int maximum | **0.51** | 0.513 | 0.558 | 0.513 |
| int greater | 0.346 | **0.341** | 0.388 | 0.344 |
| int and | **0.509** | 0.516 | 0.547 | 0.515 |
| int or | **0.51** | 0.513 | 0.549 | 0.517 |
| int xor | **0.51** | 0.515 | 0.561 | 0.512 |
| int not | 0.357 | **0.353** | 0.396 | 0.358 |
| int shift left | **0.51** | 0.516 | 0.558 | 0.513 |
| int shift right | **0.51** | 0.514 | 0.557 | 0.51 |
| int to f32 | **0.353** | 0.356 | 0.396 | 0.355 |
| int to u8 | 0.183 | 0.186 | 0.225 | **0.18** |
| int sum last axis | **0.172** | 0.172 | 0.202 | 2.83 |
| int max last axis | **0.172** | 0.173 | 0.202 | 2.09 |
| int cumsum last axis | **0.355** | 0.37 | 0.382 | 6.21 |
| int sort last axis | **1.06** | 2.08 | 3.55 | 5.38 |
| f16 add | **0.258** | 0.262 | 0.291 | 0.263 |
| f16 mul | **0.26** | 0.262 | 0.293 | 0.261 |
| f16 add scalar | **0.177** | 0.183 | 0.204 | 0.192 |
| f16 exp | 0.183 | **0.18** | 0.212 | 0.182 |
| f16 gelu | 0.183 | 0.179 | 0.208 | **0.171** |
| f16 silu | 0.181 | **0.181** | 0.211 | 0.184 |
| f16 sum last axis | **0.0344** | 0.0375 | 0.0542 | 0.0792 |
| f16 softmax | **0.178** | 0.185 | 0.207 | 0.185 |
| f16 layer_norm | **0.175** | 0.187 | 0.213 | 0.177 |
| f16 rms_norm | **0.176** | 0.182 | 0.212 | 0.184 |
| f16 transpose | 1.24 | 0.356 | 0.212 | **0.183** |
| f16 concat | 1.75 | 0.36 | 0.392 | **0.354** |
| f16 to f32 | 0.279 | **0.277** | 0.305 | **0.277** |
| f16 from f32 | 0.266 | 0.261 | 0.295 | **0.259** |
| bf16 add | **0.258** | 0.263 | 0.292 | 0.261 |
| bf16 mul | **0.258** | 0.262 | 0.293 | 0.261 |
| bf16 add scalar | **0.178** | 0.182 | 0.204 | 0.182 |
| bf16 exp | **0.18** | 0.181 | 0.207 | 0.182 |
| bf16 gelu | 0.181 | 0.181 | 0.211 | **0.175** |
| bf16 silu | **0.18** | 0.182 | 0.205 | 0.184 |
| bf16 sum last axis | **0.0395** | 0.0406 | 0.0453 | 0.0865 |
| bf16 softmax | **0.177** | 0.185 | 0.205 | 0.186 |
| bf16 layer_norm | **0.177** | 0.186 | 0.214 | 0.179 |
| bf16 rms_norm | **0.177** | 0.185 | 0.21 | 0.185 |
| bf16 transpose | 1.24 | 0.36 | 0.212 | **0.183** |
| bf16 concat | 1.76 | 0.358 | 0.383 | **0.357** |
| bf16 to f32 | 0.282 | 0.277 | 0.299 | **0.27** |
| bf16 from f32 | 0.258 | 0.263 | 0.296 | **0.258** |
| bf16 matmul 1024 | 0.061 | 0.0623 | 0.0887 | **0.0608** |
| bf16 matmul 2048 | **0.359** | 0.36 | 0.397 | 0.369 |
| bf16 conv2d 3x3 2x320x64x64 | 0.486 | **0.363** | 0.38 | 0.388 |
| reduce max all | **0.174** | 0.176 | 0.201 | 0.18 |
| reduce mean all | 0.174 | 0.178 | 0.198 | **0.172** |
| reduce min first axis | **0.174** | 0.176 | 0.202 | 0.324 |
| reduce argmin middle axis | **0.176** | 0.184 | 0.199 | 0.367 |
| reduce sum two axes | 0.176 | 0.178 | 0.193 | **0.174** |
| reduce max with indices | **0.174** | 0.176 | 0.196 | 3.54 |
| reduce nan_max | **0.175** | 0.746 | 0.194 | no existe |
| reduce norm L1 last axis | **0.172** | 0.175 | 0.196 | 1.07 |
| reduce norm L3 last axis | **0.172** | 0.176 | 0.195 | no existe |
| reduce median last axis | **1.18** | 2.34 | 4.97 | no existe |
| reduce logsumexp first axis | **0.186** | 1.02 | 0.379 | 1.53 |
| scan cumsum middle axis | **0.365** | 0.468 | 0.606 | 15.5 |
| scan cumprod last axis | **0.356** | 0.371 | 0.596 | no existe |
| scan cummax last axis | 0.88 | 0.864 | **0.584** | no existe |
| scan cummin first axis | **0.556** | 0.743 | 1.48 | no existe |
| scan logcumsumexp last axis | **0.36** | 0.44 | 1.77 | no existe |
| sort argsort last axis | **1.07** | 2.11 | 4.42 | 4.92 |
| sort sort descending middle axis | **2.15** | 3.9 | 4.13 | 13.7 |
| sort topk 5 | 1.02 | 1.91 | **0.595** | 3.68 |
| sort unique 4M | **1.08** | 3.26 | 4.84 | no existe |
| norm normalize L2 | 0.538 | 0.512 | 0.379 | **0.358** |
| reduce covariance | 4.1 | 2.63 | **2.38** | no existe |
| index select middle axis | **0.17** | 0.189 | 0.215 | 0.177 |
| index select last axis | **0.193** | 0.203 | 0.226 | 0.196 |
| index copy middle axis | **0.344** | 0.529 | 0.893 | 0.606 |
| index add middle axis | **0.435** | 0.595 | 0.969 | 0.688 |
| index scatter replace | 1.26 | 0.838 | 0.845 | **0.803** |
| index scatter replace random | 1.26 | 1.33 | 1.1 | **1.09** |
| index mask_select | **0.374** | 1.75 | 182 | 0.712 |
| index mask_scatter | **0.559** | 1.57 | 3.06 | no existe |
| index one_hot | 0.241 | 0.864 | 0.208 | **0.19** |
| index slice step 2 | **0.0952** | 0.102 | 0.137 | 0.0977 |
| index slice_assign | **0.369** | 0.429 | 0.474 | no existe |
| move narrow | **0.269** | 0.285 | 0.311 | 0.28 |
| move expand | 0.172 | **0.164** | 0.203 | 0.166 |
| move stack | **0.694** | 0.706 | 0.741 | 0.7 |
| move split | 0.1 | **0.1** | 0.136 | no existe |
| move tril | **0.273** | 0.279 | 0.389 | 0.276 |
| move diagonal | **0.0092** | 0.0138 | 0.0294 | no existe |
| make zeros | 0.506 | 0.511 | 0.194 | **0.165** |
| make full | 0.508 | 0.515 | 0.192 | **0.169** |
| make arange 16.8M | **0.161** | 0.248 | 0.193 | 0.167 |
| make eye 4096 | **0.161** | 0.168 | 0.196 | 0.171 |
| make tril_mask 4096 | **0.0417** | 0.157 | 0.0467 | no existe |
| make meshgrid 4096 | **0.163** | 0.167 | 0.194 | no existe |
| make from host memory | **12.1** | 12.5 | 16.7 | 12.6 |
| random dropout | **0.353** | 0.402 | 0.403 | 0.407 |
| random categorical 4096x1024 | **0.0769** | 0.0978 | 0.108 | no existe |
| norm batch_norm training | **1.56** | 1.63 | 2.11 | no existe |
| norm batch_norm inference | **1.06** | 1.08 | 1.13 | 1.08 |
| norm instance_norm | **1.57** | 1.57 | 2.11 | 2.61 |
| norm local_response 5 | 5.88 | 10.2 | 3.01 | **1.09** |
| pool max with indices 2x2 | 1.35 | 0.936 | no existe | **0.935** |
| pool max_unpool 2x2 | 3.75 | **2.02** | no existe | no existe |
| pool avg 3x3 stride 1 | 2.2 | 2.72 | **1.14** | 1.29 |
| pool max 5x5 stride 1 | 5.42 | 2.94 | **1.19** | 3.14 |
| pool adaptive avg 7x7 | 0.714 | 0.541 | 0.716 | **0.513** |
| pool L2 2x2 | 1.98 | 3.51 | **0.68** | no existe |
| pool max 1d 2 | 2.32 | 1.37 | 0.89 | **0.791** |
| move pixel_unshuffle | **1.08** | 2.15 | 1.12 | 1.09 |
| move unfold 3x3 | **1.43** | 1.71 | 22.9 | no existe |
| move fold 3x3 | **1.28** | 5.07 | no existe | no existe |
| resize bilinear half | 1.19 | 0.686 | 1.43 | **0.634** |
| resize bilinear antialias half | **1.19** | 1.22 | distinto | distinto |
| recurrent GRU 2x512 bidirectional | 17.9 | 7.54 | 9.7 | **6.86** |
| recurrent RNN 2x512 bidirectional | 8.43 | **6.55** | 7.36 | 6.84 |
| recurrent GRU 2x1024 bidirectional | 64.6 | – | **20** | 23.4 |
| recurrent LSTM 2x1024 bidirectional | 70.3 | – | 48.3 | **32.3** |
| recurrent LSTM 1x128 batch 1 | 0.248 | **0.204** | 0.545 | 0.623 |
| conv2d groups 32 3x3 16x256x56x56 | 2.04 | 0.959 | 2.02 | **0.958** |
| conv2d 5x5 8x64x128x128 | 2.43 | 1.49 | 1.8 | **1.47** |
| conv2d small 3x3 1x1x28x28 | **0.0121** | 0.0145 | 0.0262 | 0.0146 |
| conv1d depthwise 31 8x512x3000 | 0.976 | **0.871** | 1.09 | 1.73 |
| conv1d transposed 16 stride 8 | 2.46 | **0.916** | 1.63 | 1.02 |
| conv2d deformable 3x3 4x64x64x64 | 0.525 | 0.331 | no existe | **0.194** |
| sample grid bilinear | 0.824 | **0.816** | 3.51 | 0.877 |
| sample grid nearest | 2.7 | **0.604** | 0.838 | 0.663 |
| sample grid bicubic | 11.2 | 7.27 | no existe | **5.85** |
| sample affine_grid 8x256x256 | 0.782 | **0.231** | no existe | no existe |
| sample roi_align 1000 boxes | 0.205 | 0.202 | no existe | **0.19** |
| sample nms 1000 boxes | **0.0772** | 0.148 | no existe | 0.217 |
| fft inverse 4096x1024 | **0.175** | 0.34 | 0.373 | no existe |
| fft real 4096x1024 | 0.051 | 0.0355 | 0.0648 | **0.0339** |
| fft real inverse 4096x1024 | **0.0474** | – | 0.189 | no existe |
| fft complex 1024x1000 | 0.0324 | **0.023** | 0.0495 | no existe |
| fft complex prime 64x1021 | 0.0243 | **0.0145** | 0.043 | no existe |
| fft complex 1M points | 0.104 | **0.0508** | 0.0801 | no existe |
| fft inverse STFT 8x30 s | **0.349** | 1.13 | 1.16 | no existe |
| einsum bij,bjk->bik | 0.217 | 0.181 | **0.162** | 0.246 |
| einsum bij,bij->b | **0.0438** | 0.0849 | 0.0534 | 0.0926 |
| einsum bii->b | **0.0151** | 0.0164 | 0.0384 | 0.0196 |
| einsum bqhd,bkhd->bhqk | 0.355 | 0.338 | **0.283** | 0.69 |
| einsum i,j->ij | 0.17 | **0.168** | 0.191 | 0.522 |
| linalg cholesky 256 of 32 | **0.0363** | 0.0598 | 0.0673 | no existe |
| linalg solve 256 of 32 | **0.0425** | 0.0747 | 0.112 | no existe |
| linalg det 256 of 32 | **0.0411** | 0.0552 | 0.0723 | no existe |
| linalg qr 256 of 32 | 1.15 | 7.11 | **0.474** | no existe |
| linalg svd 256 of 32 | 6.41 | 0.938 | **0.915** | no existe |
| linalg trace | **0.0142** | 0.0169 | 0.199 | no existe |
| linalg cross 4M | **0.385** | 0.386 | 0.426 | no existe |
| distance cosine_similarity | 0.36 | 1.62 | **0.358** | no existe |
| distance pairwise L2 | **0.34** | 0.973 | 0.356 | no existe |
| attention masked 8x16 heads, 1024 | **4** | 5.65 | 5.85 | 5.35 |
| attention 1 token against 2048 | **0.0483** | 0.229 | 0.0561 | 0.226 |
| matmul vector by matrix 4096 | **0.174** | 0.179 | 0.214 | 0.177 |
| matmul thin 4096x32x4096 | 0.174 | **0.169** | 0.203 | 0.174 |
| matmul long inner 32x65536x32 | 0.0572 | 0.0385 | 0.059 | **0.0366** |
| matmul i32 1024 | **0.172** | – | 1.99 | no existe |
| loss mse | **0.0429** | 0.114 | 0.0575 | no existe |
| loss l1 | **0.0427** | 0.175 | 0.0543 | no existe |
| loss huber | **0.0443** | 0.111 | 0.0536 | no existe |
| loss smooth_l1 | **0.047** | 0.112 | **0.047** | no existe |
| loss gaussian_nll | **0.145** | 0.567 | 0.159 | no existe |
| loss poisson_nll | 0.0471 | 0.307 | **0.0458** | no existe |
| loss bce | 0.0592 | 0.116 | **0.0585** | no existe |
| loss bce_with_logits | **0.0527** | 0.277 | 0.0546 | no existe |
| loss kl_div | **0.05** | 0.306 | 0.053 | no existe |
| loss cross_entropy | **0.0363** | 0.0385 | 0.0541 | 0.152 |
| loss cross_entropy smoothed | **0.0487** | 0.0635 | 0.0609 | no existe |
| loss cross_entropy soft targets | **0.0756** | 0.183 | 0.122 | no existe |
| loss nll | **0.0111** | 0.015 | 0.0203 | 0.0246 |
| loss hinge_embedding | **0.0479** | 0.432 | 0.0505 | no existe |
| loss soft_margin | **0.053** | 0.156 | 0.0538 | no existe |
| loss margin_ranking | **0.0212** | 0.0289 | 0.022 | no existe |
| loss multi_margin | 0.0315 | **0.0273** | 0.0409 | no existe |
| loss triplet_margin | **0.137** | 0.346 | 0.161 | no existe |
| loss cosine_embedding | 0.0662 | 0.241 | **0.0504** | no existe |
| loss CTC 16x500, 50 labels | **0.174** | 0.214 | 3.14 | no existe |
| grad loss mse | 0.203 | 0.251 | **0.122** | no existe |
| grad loss l1 | 0.203 | 0.229 | **0.121** | no existe |
| grad loss huber | 0.206 | 0.25 | **0.129** | no existe |
| grad loss smooth_l1 | 0.209 | 0.25 | **0.129** | no existe |
| grad loss gaussian_nll | 0.285 | 0.905 | **0.171** | no existe |
| grad loss poisson_nll | 0.205 | 0.664 | **0.129** | no existe |
| grad loss bce | 0.21 | 0.259 | **0.126** | no existe |
| grad loss bce_with_logits | 0.212 | 0.749 | **0.127** | no existe |
| grad loss kl_div | 0.207 | 0.442 | **0.048** | no existe |
| grad loss cross_entropy | **0.103** | 0.241 | 0.155 | no existe |
| grad loss cross_entropy smoothed | **0.103** | 0.286 | 0.15 | no existe |
| grad loss cross_entropy soft targets | 0.249 | 0.336 | **0.131** | no existe |
| grad loss nll | 0.0735 | 0.0548 | **0.0459** | no existe |
| grad loss hinge_embedding | 0.205 | 0.84 | **0.141** | no existe |
| grad loss soft_margin | 0.208 | 0.599 | **0.135** | no existe |
| grad loss margin_ranking | 0.0246 | 0.119 | **0.0184** | no existe |
| grad loss multi_margin | 0.0852 | 0.0827 | **0.0548** | no existe |
| grad loss triplet_margin | **0.286** | 0.676 | 0.31 | no existe |
| grad loss cosine_embedding | 0.218 | 0.628 | **0.136** | no existe |
| grad loss CTC 16x500, 50 labels | **0.427** | 0.607 | 8.52 | no existe |
| grad loss CTC 16x500x32, 100 labels | **0.369** | – | 18.9 | no existe |
| grad loss CTC 1x1500x32, 200 labels | **1.01** | – | 38.1 | no existe |
| grad loss CTC 16x250x5000, 50 labels | **2.47** | – | 5.88 | no existe |
| grad loss RNN-T 8x200x512, 40 labels | **2.35** | – | no existe | no existe |
| grad loss RNN-T 4x100x4096, 20 labels | **2.27** | – | no existe | no existe |
| grad batch_norm | 0.125 | 0.566 | **0.0374** | no existe |
| grad avg_pool 2x2 | 0.0408 | 0.217 | **0.0319** | no existe |
| grad conv2d transposed 4x4 stride 2 | 0.606 | 0.294 | **0.203** | no existe |
| grad grid_sample | 0.338 | 0.3 | **0.114** | no existe |
| grad attention 4x8 heads, 512 | 1.56 | 1.59 | **1.13** | no existe |
| grad embedding | 0.311 | 0.583 | **0.212** | no existe |
| grad LSTM 1x128, 16x64 | 0.893 | **0.316** | 0.87 | no existe |
| grad GRU 1x128, 16x64 | 0.827 | **0.21** | 1.45 | no existe |
| optim SGD momentum 16.8M | **0.864** | 0.881 | 0.995 | no existe |
| optim Adam 16.8M | **1.21** | 1.26 | 1.35 | no existe |
| optim AdamW 16.8M | **1.21** | 1.25 | 1.28 | no existe |
| optim AdaGrad 16.8M | **0.864** | 1.89 | 0.935 | no existe |
| optim RMSprop 16.8M | **0.86** | 2.25 | 0.941 | no existe |
| optim Adafactor 16.8M | **1.17** | 2.85 | 1.29 | no existe |
| optim LAMB 16.8M | 2.92 | – | **2.03** | no existe |
| optim Adan 16.8M | 4.9 | – | **2.23** | no existe |
| optim Lion 16.8M | 1.18 | – | **0.935** | no existe |
| optim SGD momentum 100 of 256x256 | **0.371** | 0.406 | 0.555 | no existe |
| optim Adam 100 of 256x256 | **0.464** | 0.601 | 0.655 | no existe |
| optim AdamW 100 of 256x256 | **0.463** | 0.608 | 0.683 | no existe |
| optim AdaGrad 100 of 256x256 | **0.379** | 1.47 | 0.546 | no existe |
| optim RMSprop 100 of 256x256 | **0.378** | 0.903 | 0.57 | no existe |
| optim Adafactor 100 of 256x256 | 2.56 | 10.5 | **1.7** | no existe |
| optim Muon 100 of 256x256 | **7.03** | 13.4 | 12.2 | no existe |
| optim LAMB 100 of 256x256 | 4.55 | – | **1.46** | no existe |
| optim Adan 100 of 256x256 | 2.43 | – | **1.03** | no existe |
| optim Lion 100 of 256x256 | 0.868 | – | **0.533** | no existe |
| small 100 add 128x10 | **0.0695** | 0.333 | 1.19 | 0.249 |
| small 100 mul scalar 128x10 | **0.0472** | 0.362 | 1.34 | 0.295 |
| small 100 tanh 128x10 | **0.0465** | 0.318 | 1.44 | 0.349 |
| small 100 gelu 128x10 | **0.0523** | 0.326 | 1.38 | 0.355 |
| small 100 where 128x10 | **0.2** | 0.397 | 1.54 | 0.305 |
| small 100 softmax 128x10 | **0.184** | 0.325 | 1.46 | 0.357 |
| small 100 log_softmax 128x10 | 0.196 | 0.333 | 1.44 | **0.192** |
| small 100 layer_norm 128x10 | **0.235** | 0.736 | 1.53 | 0.272 |
| small 100 sum and add 128x10 | **0.334** | 0.725 | 1.51 | 0.468 |
| small 100 sum all and add 128x10 | **0.334** | 0.736 | 1.68 | 0.697 |
| small 100 max and add 128x10 | **0.334** | 0.727 | 1.56 | 1 |
| small 100 matmul 128x10 | **0.301** | 0.694 | 1.39 | 0.519 |
| small 100 index select 128x10 | **0.208** | 0.493 | 1.32 | 0.275 |
| small 100 concat and narrow 128x10 | **0.382** | 0.483 | 1.56 | 0.632 |
| small grad cross_entropy 128x10 | **0.0215** | 0.0617 | 0.0294 | no existe |
| small grad linear and gelu 128x10 | **0.0199** | 0.0757 | 0.0276 | no existe |
| small 100 Adam steps 128x10 | **0.201** | 1.96 | 2.06 | no existe |
| small 100 add 64x256 | **0.069** | 0.353 | 1.57 | 0.289 |
| small 100 mul scalar 64x256 | **0.0469** | 0.388 | 1.48 | 0.259 |
| small 100 tanh 64x256 | **0.0454** | 0.326 | 1.49 | 0.316 |
| small 100 gelu 64x256 | **0.048** | 0.336 | 1.48 | 0.323 |
| small 100 where 64x256 | **0.2** | 0.396 | 1.57 | 0.268 |
| small 100 softmax 64x256 | **0.184** | 0.332 | 1.61 | 0.334 |
| small 100 log_softmax 64x256 | **0.192** | 0.334 | 1.64 | 0.338 |
| small 100 layer_norm 64x256 | **0.206** | 0.564 | 1.62 | 0.389 |
| small 100 sum and add 64x256 | **0.332** | 0.744 | 1.88 | 0.553 |
| small 100 sum all and add 64x256 | **0.507** | 0.727 | 1.94 | 0.667 |
| small 100 max and add 64x256 | **0.346** | 0.741 | 1.76 | 1.46 |
| small 100 matmul 64x256 | 0.826 | 0.704 | 1.82 | **0.621** |
| small 100 index select 64x256 | **0.211** | 0.493 | 1.49 | 0.339 |
| small 100 concat and narrow 64x256 | **0.384** | 0.489 | 1.65 | 0.639 |
| small grad cross_entropy 64x256 | **0.0216** | 0.0586 | 0.0286 | no existe |
| small grad linear and gelu 64x256 | **0.0213** | 0.0641 | 0.0293 | no existe |
| small 100 Adam steps 64x256 | **0.202** | 1.99 | 2.08 | no existe |
| grad linear 1024 | 6.97 | 4.74 | **2.98** | no existe |
| grad gelu | **0.347** | 0.827 | 0.411 | no existe |
| grad softmax | 1.2 | 2.9 | **0.408** | no existe |
| grad layer_norm | 3.36 | 2.39 | **0.396** | no existe |
| grad cross_entropy 2048x32000 | **2.2** | 4.28 | 4.57 | no existe |
| grad max_pool 2x2 | **0.519** | 0.654 | 0.855 | no existe |

## CPU

| Operación | forja | PyTorch | JAX |
|---|---|---|---|
| elem add | **3.24** | 6.14 | 4.91 |
| elem mul | **3.19** | 6.11 | 4.83 |
| elem div | **3.22** | 6.16 | 5.14 |
| elem add broadcast row | **2.04** | 4.8 | 3.58 |
| elem add scalar | **2.05** | 4.77 | 3.92 |
| elem maximum | **3.18** | 6.23 | 5.22 |
| elem pow tensor | **3.3** | 7.46 | 11.2 |
| elem greater | **2.4** | 2.54 | 2.63 |
| elem where | **4.69** | 10.2 | 5.18 |
| elem masked_fill | **3.38** | 13.1 | 4.05 |
| elem clamp | **2.15** | 4.67 | 3.69 |
| elem exp | **2.05** | 5.06 | 3.73 |
| elem log | **2.02** | 5.07 | 4.39 |
| elem sqrt | **2.05** | 4.73 | 3.68 |
| elem reciprocal | **2.05** | 4.83 | 3.85 |
| elem sin | **2.02** | 5.31 | 5.4 |
| elem erf | **2.05** | 5.97 | 3.7 |
| elem powf 2.5 | **2.38** | 8.37 | 9.33 |
| act relu | **2.15** | 4.67 | 3.86 |
| act gelu | **2.07** | 4.73 | 4.84 |
| act gelu tanh | **2.03** | 5.41 | 4.71 |
| act silu | **2.03** | 4.79 | 4.63 |
| act sigmoid | **2.01** | 4.87 | 3.97 |
| act tanh | **2.03** | 6.03 | 4.44 |
| act softplus | **2.04** | 5.89 | 5.81 |
| act leaky_relu | **2.08** | 4.6 | 3.65 |
| act elu | **2.02** | 5.28 | 4.75 |
| act mish | **2.08** | 11.2 | 7.16 |
| act hard_swish | **2.09** | 4.72 | 3.65 |
| type f32 to f16 | **1.47** | 2.77 | 2.53 |
| type f16 to f32 | **1.51** | 4.06 | 3.23 |
| type f32 to i32 | **2.06** | 4.82 | 3.61 |
| reduce sum all | 0.761 | **0.637** | 0.878 |
| reduce sum last axis | 0.731 | **0.641** | 0.837 |
| reduce sum first axis | 1.1 | 1.5 | **1.05** |
| reduce mean middle axis | **0.845** | 1.55 | 1.1 |
| reduce max last axis | 0.813 | **0.752** | 0.936 |
| reduce argmax last axis | **0.863** | 1.35 | 5.74 |
| reduce var last axis | **0.741** | 10.2 | 0.954 |
| reduce prod last axis | 0.723 | **0.66** | 1.1 |
| reduce norm L2 last axis | 0.762 | **0.686** | 0.942 |
| reduce logsumexp last axis | **1.31** | 8.93 | 1.98 |
| scan cumsum last axis | **3** | 5.03 | 13.3 |
| scan cumsum 16.8M | **4.17** | – | 17.1 |
| norm softmax | **1.93** | 4.84 | 5.8 |
| norm log_softmax | **1.89** | 4.81 | 5.59 |
| norm layer_norm | **2.95** | 4.71 | 5.7 |
| norm rms_norm | **2.95** | 15.2 | 5.46 |
| move transpose | **4.68** | 17.8 | 7.66 |
| move concat | **6.56** | 10.1 | 7.14 |
| move pad | 4.64 | 7.13 | **4.15** |
| move roll | **3.22** | 5.11 | 5.29 |
| move flip | **3** | 4.82 | 4.15 |
| move triu | **2.46** | 4.16 | 3.56 |
| move repeat | **3.81** | 9.42 | 6.65 |
| index gather | **4.48** | 7.51 | 5.69 |
| index scatter_add | **9.35** | 16.4 | 67.9 |
| index scatter amax | **11.2** | 13.4 | 69.1 |
| index embedding | **2.93** | 4.75 | 4.63 |
| index nonzero | **5.48** | 16.8 | 113 |
| sort sort last axis | **8.17** | 100 | 142 |
| sort topk 50 | **2.93** | 19.7 | 138 |
| sort sort 4M | **15.1** | 318 | 500 |
| random normal | **1.69** | 43.3 | 61.2 |
| random seeded uniform | **1.68** | – | no existe |
| random seeded normal | **1.71** | – | no existe |
| random uniform | **1.67** | 38.5 | 59.9 |
| random bernoulli | **1.64** | 163 | 60.2 |
| matmul 1024 | 2.33 | 3.11 | **2.12** |
| act tanhshrink | **2.04** | 12.2 | 4.4 |
| norm softmax middle axis | **5.99** | 10 | 16.4 |
| index gather random | **14.6** | 22.3 | 17.6 |
| index scatter_add random | **9.7** | 29.9 | 85 |
| index scatter amax random | **14.5** | 42.2 | 84.8 |
| index gather_nd | 647 | **273** | 446 |
| move concat last axis | **6.31** | 10.4 | 13.4 |
| move flip last axis | **3.36** | 4.99 | 6.14 |
| move pad reflect | **3.09** | 4.96 | 19.8 |
| move pad edge | **3.03** | 4.87 | 19.7 |
| move pad circular | **3.12** | 5.14 | 20 |
| matmul f16 1024 | **2.82** | 3.26e+03 | – |
| matmul 2048 | 26.9 | 37 | **21.8** |
| matmul f16 2048 | **27.3** | 4.88e+04 | – |
| matmul 4096 | 209 | 281 | **188** |
| matmul linear 16x1024, 1024 to 4096 | **200** | 289 | 203 |
| matmul f16 linear 16x1024, 1024 to 4096 | **207** | – | – |
| matmul matrix by vector 4096 | **1.18** | 1.71 | 1.33 |
| matmul batch 4096 of 64 | 8.56 | 6.95 | **6.47** |
| matmul scores 8x16 heads, 1024 | **44.9** | 56.9 | 66 |
| attention 8x16 heads, 1024 | **56.2** | 72.9 | 227 |
| attention causal 8x16 heads, 1024 | **30.3** | 54.3 | 318 |
| matmul dot 16.8M | **1.79** | 1.8 | 2.01 |
| conv2d 3x3 2x320x64x64 | **8.92** | 21.2 | 23 |
| conv2d f16 3x3 2x320x64x64 | **11.5** | – | – |
| grad conv2d 3x3 2x320x64x64 | 62.4 | 76 | **53.2** |
| conv2d 3x3 1x512x128x128 | **42** | 114 | 129 |
| conv2d f16 3x3 1x512x128x128 | **44.2** | – | – |
| grad conv2d 3x3 1x512x128x128 | **351** | 364 | 434 |
| conv2d 3x3 stride 2 2x320x64x64 | 5.15 | **4.65** | 5.56 |
| conv2d f16 3x3 stride 2 2x320x64x64 | **7.12** | – | – |
| grad conv2d 3x3 stride 2 2x320x64x64 | 24.9 | **15.1** | 16.9 |
| conv2d 1x1 16x256x56x56 | **19.7** | 27.3 | 36.2 |
| conv2d f16 1x1 16x256x56x56 | **22.2** | – | – |
| grad conv2d 1x1 16x256x56x56 | **69.1** | 86.4 | 305 |
| conv2d 7x7 stride 2 32x3x224x224 | **11.3** | 17.7 | 20.9 |
| conv2d f16 7x7 stride 2 32x3x224x224 | **18** | – | – |
| grad conv2d 7x7 stride 2 32x3x224x224 | **51.1** | 99.7 | 252 |
| conv2d depthwise 7x7 16x384x56x56 | 19.5 | **17.7** | 1.38e+03 |
| conv2d f16 depthwise 7x7 16x384x56x56 | **24.7** | – | – |
| grad conv2d depthwise 7x7 16x384x56x56 | **64.3** | 166 | 5.07e+03 |
| conv2d dilated 3x3 8x256x64x64 | **41.7** | 54.7 | 62.2 |
| conv2d f16 dilated 3x3 8x256x64x64 | **42** | – | – |
| grad conv2d dilated 3x3 8x256x64x64 | 201 | 195 | **192** |
| conv1d 3 8x512x3000 | 76.3 | 62.4 | **62.3** |
| conv1d f16 3 8x512x3000 | **74.6** | – | – |
| grad conv1d 3 8x512x3000 | 213 | 201 | **123** |
| conv3d 3x3x3 1x64x32x64x64 | 67.1 | **48.8** | 91.4 |
| conv3d f16 3x3x3 1x64x32x64x64 | **68.4** | – | – |
| grad conv3d 3x3x3 1x64x32x64x64 | 245 | **158** | 256 |
| conv2d transposed 4x4 stride 2 | 47 | **28.6** | 44.9 |
| pool max 2x2 | **9.69** | 48.5 | 10.3 |
| pool max 3x3 stride 2 | **9.65** | 63.9 | 10.7 |
| pool avg 2x2 | **7.71** | 17.1 | 13.9 |
| pool global average | 6.31 | **3.55** | 6.01 |
| norm group_norm 32 | 15.1 | **14.8** | 36 |
| resize nearest x2 | 116 | 77.4 | **62.8** |
| resize bilinear x2 | 113 | **91.5** | 573 |
| resize bicubic x2 | **113** | 237 | no existe |
| move pixel_shuffle | **14.1** | 30.3 | 14.4 |
| move permute NCHW to NHWC | **18.1** | 36.7 | 21.7 |
| recurrent LSTM 2x512 bidirectional | **182** | 215 | 338 |
| fft STFT 8x30 s | **4.93** | 12.4 | 8 |
| fft complex 4096x1024 | 3.85 | **2.73** | 3.01 |
| linalg cholesky 1024 | **1.48** | 2.4 | 7.31 |
| linalg solve 1024 | **3** | 4.7 | 8.66 |
| linalg lu 1024 | **3.5** | 4.67 | 20.1 |
| linalg qr 1024 | **10.4** | 25.3 | 53 |
| linalg svd 512 | **10.3** | 19.8 | 30 |
| linalg cholesky 256x64 | **0.334** | – | 0.611 |
| linalg solve 256x64 | **0.639** | – | 0.875 |
| linalg inverse 256x64 | 1.95 | – | **0.998** |
| linalg det 256x64 | **0.615** | – | 0.8 |
| linalg lu 256x64 | 1.4 | – | **0.718** |
| linalg qr 256x64 | 2.65 | – | **1.58** |
| linalg svd 256x64 | 31.4 | – | **11.1** |
| linalg cholesky 512 | **0.579** | – | 1.23 |
| linalg solve 512 | **0.98** | – | 1.39 |
| linalg inverse 512 | **1.62** | – | 3.14 |
| linalg det 512 | **0.874** | – | 0.903 |
| linalg lu 512 | **1.14** | – | 1.92 |
| linalg qr 512 | **2.34** | – | 6.47 |
| linalg inverse 1024 | **7.52** | – | 29.8 |
| linalg det 1024 | **3.02** | – | 7.4 |
| linalg svd 1024 | **46.4** | – | 245 |
| linalg cholesky 2048 | **7.92** | – | 50.4 |
| linalg solve 2048 | **13.8** | – | 68.4 |
| linalg inverse 2048 | **45.6** | – | 249 |
| linalg det 2048 | **13.3** | – | 59.7 |
| linalg lu 2048 | **16.4** | – | 115 |
| linalg qr 2048 | **59** | – | 363 |
| linalg svd 2048 | **236** | – | 1.48e+03 |
| linalg cholesky 4096 | **51.7** | – | 508 |
| linalg solve 4096 | **124** | – | 486 |
| linalg inverse 4096 | **374** | – | 1.8e+03 |
| linalg det 4096 | **125** | – | 459 |
| linalg lu 4096 | **151** | – | 751 |
| linalg qr 4096 | **488** | – | 2.87e+03 |
| linalg svd 4096 | **4.79e+03** | – | 1.45e+04 |
| trig cos | **3.2** | 5.49 | 5.35 |
| trig tan | **3.22** | 5.39 | 23 |
| trig asin | **4.09** | 5.42 | 4.5 |
| trig acos | **4.13** | 5.48 | 4.62 |
| trig atan | **3.19** | 8.4 | 4.57 |
| trig atan2 | **4.77** | 6.58 | 42.4 |
| trig sinh | **3.22** | 53 | 4.39 |
| trig cosh | **3.16** | 25.2 | 4.29 |
| trig asinh | **3.3** | 53.4 | 6.05 |
| trig acosh | **4.12** | 40.1 | 5.48 |
| trig atanh | **4.2** | 5.16 | 5.7 |
| trig hypot | **4.78** | 6.28 | 5.49 |
| math sub | **4.69** | 6.11 | 4.73 |
| math neg | **3.17** | 4.71 | 3.44 |
| math abs | **3.18** | 4.7 | 3.52 |
| math sign | **3.31** | 4.65 | 3.79 |
| math square | **3.18** | 4.68 | 3.54 |
| math erfc | **3.17** | 5.31 | 4.45 |
| math log1p | **4.06** | 4.95 | 4.41 |
| math expm1 | **3.16** | 5.2 | 4.3 |
| math floor | **3.19** | 4.74 | 3.53 |
| math ceil | **3.26** | 4.77 | 3.65 |
| math round | **3.23** | 4.7 | 3.82 |
| math trunc | **3.22** | 8.52 | 3.49 |
| math minimum | **4.63** | 6.27 | 4.81 |
| math fmod | **5.36** | 6.3 | 6.81 |
| math remainder | **5.42** | 6.33 | 7.05 |
| math div_trunc | 5.55 | 6.16 | **5.31** |
| math logaddexp | **4.67** | 6.46 | 6.1 |
| logic equal | **2.44** | 2.47 | 2.5 |
| logic less or equal scalar | **1.08** | 1.37 | 1.57 |
| logic is_nan | 1.35 | 1.32 | **1.24** |
| logic is_finite | 1.3 | 9.42 | **1.24** |
| logic is_close | 2.76 | 42.1 | **2.49** |
| logic any | **0.0101** | 1.05 | 0.535 |
| logic all | **0.0716** | 0.702 | 0.509 |
| logic all last axis | **0.0481** | 0.825 | 0.91 |
| logic and | 0.915 | **0.567** | 0.807 |
| logic not | 0.316 | **0.224** | 0.549 |
| act celu | **3.21** | 5.13 | 4.66 |
| act selu | **3.15** | 5.17 | 5.16 |
| act prelu | **3.21** | 4.81 | 3.46 |
| act hard_shrink | **3.17** | 4.64 | 3.79 |
| act soft_shrink | **3.18** | 4.56 | 3.79 |
| act softsign | **3.17** | 15.7 | 3.7 |
| act log_sigmoid | **3.17** | 9.85 | 6.09 |
| act hard_sigmoid | **3.27** | 4.66 | 3.53 |
| act threshold | **3.2** | 4.57 | 3.75 |
| act glu | 2.05 | **1.94** | 3.15 |
| act softmin | 7.78 | 9.61 | **5.54** |
| act swiglu | 6.61 | 11 | **5.23** |
| int add | **3.7** | 6.33 | 4.86 |
| int add scalar | **2.38** | 4.88 | 3.63 |
| int mul | 6.6 | 6.25 | **4.88** |
| int div_trunc | 6.64 | 6.86 | **6.55** |
| int remainder | **6.54** | 6.86 | 6.57 |
| int maximum | 6.6 | 6.39 | **4.71** |
| int greater | 4.7 | **2.52** | 2.66 |
| int and | 6.62 | 6.41 | **4.81** |
| int or | 6.63 | 6.23 | **4.82** |
| int xor | 6.59 | 6.33 | **4.81** |
| int not | 4.17 | 4.89 | **3.63** |
| int shift left | 6.51 | 6.36 | **4.78** |
| int shift right | 6.46 | 6.38 | **4.9** |
| int to f32 | 4.08 | 5.06 | **3.86** |
| int to u8 | 2.24 | **1.19** | 1.39 |
| int sum last axis | 1.78 | **0.742** | 0.966 |
| int max last axis | 1.7 | **0.68** | 1.07 |
| int cumsum last axis | 6.42 | **5.1** | 14.3 |
| int sort last axis | 11.1 | 67.5 | **10.6** |
| f16 add | 2.87 | 3.23 | **2.78** |
| f16 mul | 2.98 | 3.07 | **2.77** |
| f16 add scalar | **1.56** | 2.39 | 2.2 |
| f16 exp | **1.7** | 2.5 | 2.69 |
| f16 gelu | **2.49** | 2.79 | 3.45 |
| f16 silu | **1.86** | 2.58 | 3.8 |
| f16 sum last axis | 0.493 | **0.229** | 4.36 |
| f16 softmax | **2.35** | 2.63 | 8.68 |
| f16 layer_norm | **2.29** | 2.51 | 10.9 |
| f16 rms_norm | **2.29** | 23.3 | 7.61 |
| f16 transpose | 17.2 | 9.3 | **3.67** |
| f16 concat | 26.3 | 5.19 | **3.74** |
| f16 to f32 | **2.89** | 4.07 | 3.06 |
| f16 from f32 | 2.94 | 3.02 | **2.47** |
| bf16 add | 2.96 | 3.14 | **2.66** |
| bf16 mul | 2.9 | 3.04 | **2.68** |
| bf16 add scalar | **1.65** | 2.53 | 2.08 |
| bf16 exp | **1.67** | 2.71 | 3.04 |
| bf16 gelu | **2.21** | 2.74 | 4.21 |
| bf16 silu | **1.94** | 2.82 | 4.65 |
| bf16 sum last axis | 0.563 | **0.208** | 0.366 |
| bf16 softmax | **2.51** | 2.75 | 3.58 |
| bf16 layer_norm | **2.4** | 2.45 | 2.9 |
| bf16 rms_norm | **2.46** | 23.6 | 3.3 |
| bf16 transpose | 17.2 | 9.52 | **3.59** |
| bf16 concat | 26.1 | 5.09 | **3.63** |
| bf16 to f32 | **2.88** | 4 | 2.98 |
| bf16 from f32 | 3.04 | 3.02 | **2.72** |
| bf16 matmul 1024 | 2.88 | 1.2 | **1.11** |
| bf16 matmul 2048 | 31.3 | 14.7 | **9.24** |
| bf16 conv2d 3x3 2x320x64x64 | 14.2 | **7.62** | 20.8 |
| reduce max all | 1.69 | **0.685** | 2.39 |
| reduce mean all | 1.67 | **0.68** | 0.885 |
| reduce min first axis | 2.16 | **1.48** | 2.15 |
| reduce argmin middle axis | **1.7** | 13.4 | 10.8 |
| reduce sum two axes | 2.07 | **0.657** | 0.864 |
| reduce max with indices | 1.68 | **1.19** | 5.77 |
| reduce nan_max | **1.69** | 7.94 | 9.65 |
| reduce norm L1 last axis | 1.71 | **0.711** | 0.97 |
| reduce norm L3 last axis | 1.63 | 9.02 | **0.901** |
| reduce median last axis | **6.28** | 29.6 | 122 |
| reduce logsumexp first axis | **2.95** | 11.6 | 4.23 |
| scan cumsum middle axis | **9.86** | 24 | 40.3 |
| scan cumprod last axis | 6.34 | **4.96** | 12.9 |
| scan cummax last axis | **11.1** | 20.8 | 19.8 |
| scan cummin first axis | **34.9** | 461 | 352 |
| scan logcumsumexp last axis | **31.3** | 52 | 461 |
| sort argsort last axis | **11.8** | 99.3 | 129 |
| sort sort descending middle axis | **32.3** | 303 | 167 |
| sort topk 5 | **2.3** | 2.8 | 28.3 |
| sort unique 4M | **7.99** | 25.7 | 110 |
| norm normalize L2 | 5.89 | 6.11 | **5.7** |
| reduce covariance | 128 | 87 | **64.2** |
| index select middle axis | **1.35** | 2.61 | 3.1 |
| index select last axis | **2.03** | 33.9 | 4.1 |
| index copy middle axis | **3.13** | 6.34 | 9.36 |
| index add middle axis | **3.85** | 7.44 | 12.1 |
| index scatter replace | **11** | 11.2 | 67.5 |
| index scatter replace random | **11.7** | 23.1 | 65.3 |
| index mask_select | **4.95** | 34 | 239 |
| index mask_scatter | 64.7 | **61.2** | 90.9 |
| index one_hot | **1.79** | 13 | 4.76 |
| index slice step 2 | **0.996** | 1.06 | 1.48 |
| index slice_assign | **3.34** | 5.5 | 7.95 |
| move narrow | **2.24** | 3.95 | 5 |
| move expand | 4.09 | **4.03** | 5.93 |
| move stack | **9.93** | 10.1 | 14.5 |
| move split | 0.873 | **0.845** | 1.15 |
| move tril | **2.66** | 4.08 | 6.36 |
| move diagonal | **0.0241** | 0.0252 | 0.0246 |
| make zeros | **1.26** | 8.64 | 4.76 |
| make full | **4.47** | 8.68 | 4.66 |
| make arange 16.8M | **1.69** | 3.65 | 4.67 |
| make eye 4096 | **1.67** | 3.42 | 4.86 |
| make tril_mask 4096 | **0.114** | 0.518 | 0.237 |
| make meshgrid 4096 | **1.18** | 3.26 | 4.38 |
| make from host memory | **2.81** | 3.39 | 17.7 |
| random dropout | **3.18** | 84.6 | 114 |
| random categorical 4096x1024 | **0.486** | 62.5 | 25.8 |
| norm batch_norm training | **22.2** | 24.4 | 36 |
| norm batch_norm inference | **10.1** | 14.4 | 13.4 |
| norm instance_norm | **10.2** | 23.9 | 36.9 |
| norm local_response 5 | 144 | 203 | **60.3** |
| pool max with indices 2x2 | **36** | 44.8 | no existe |
| pool max_unpool 2x2 | 61.4 | **35** | no existe |
| pool avg 3x3 stride 1 | **18.3** | 73.9 | 30.4 |
| pool max 5x5 stride 1 | **45.6** | 401 | 116 |
| pool adaptive avg 7x7 | 8.99 | **5.62** | 6.29 |
| pool L2 2x2 | 16.2 | 84.2 | **12** |
| pool max 1d 2 | 18.9 | **14.5** | 15.5 |
| move pixel_unshuffle | **11.1** | 32.1 | 17.2 |
| move unfold 3x3 | **20.6** | 29.7 | 150 |
| move fold 3x3 | **10.8** | 11.3 | no existe |
| resize bilinear half | 25.6 | **9.5** | 68.3 |
| resize bilinear antialias half | 41.9 | **26.3** | distinto |
| recurrent GRU 2x512 bidirectional | **125** | 315 | 282 |
| recurrent RNN 2x512 bidirectional | **55.3** | 106 | 71.1 |
| recurrent GRU 2x1024 bidirectional | **502** | – | 885 |
| recurrent LSTM 2x1024 bidirectional | **624** | – | 1.09e+03 |
| recurrent LSTM 1x128 batch 1 | 1.04 | **0.437** | 3.22 |
| conv2d groups 32 3x3 16x256x56x56 | **8.54** | 12.9 | 27.7 |
| conv2d 5x5 8x64x128x128 | **44.5** | 44.7 | 51.8 |
| conv2d small 3x3 1x1x28x28 | **0.0064** | 0.0215 | 0.0306 |
| conv1d depthwise 31 8x512x3000 | **6.56** | 19.4 | 196 |
| conv1d transposed 16 stride 8 | 31.1 | **26.4** | 60.4 |
| conv2d deformable 3x3 4x64x64x64 | **10.3** | 110 | no existe |
| sample grid bilinear | **11.2** | 30.5 | 23.7 |
| sample grid nearest | 37.7 | **16.5** | 26.8 |
| sample grid bicubic | 383 | **109** | no existe |
| sample affine_grid 8x256x256 | 1.21 | **0.284** | no existe |
| sample roi_align 1000 boxes | **5.7** | 19.2 | no existe |
| sample nms 1000 boxes | **0.0937** | 1.09 | no existe |
| fft inverse 4096x1024 | **2.12** | 2.75 | 2.6 |
| fft real 4096x1024 | 0.817 | **0.558** | 0.603 |
| fft real inverse 4096x1024 | 0.858 | – | **0.795** |
| fft complex 1024x1000 | 0.288 | 0.241 | **0.182** |
| fft complex prime 64x1021 | 0.21 | **0.0941** | 0.144 |
| fft complex 1M points | 1.26 | **0.837** | 11 |
| fft inverse STFT 8x30 s | **3.29** | 11.8 | 23.3 |
| einsum bij,bjk->bik | 3.41 | 3.37 | **2.54** |
| einsum bij,bij->b | **0.295** | 1.3 | 0.979 |
| einsum bii->b | **0.0188** | 0.0296 | 0.49 |
| einsum bqhd,bkhd->bhqk | **4.61** | 8.14 | 7.83 |
| einsum i,j->ij | 3.38 | 3.33 | **2.58** |
| linalg cholesky 256 of 32 | **0.115** | 0.422 | 0.314 |
| linalg solve 256 of 32 | **0.229** | 0.303 | 0.449 |
| linalg det 256 of 32 | **0.199** | 0.226 | 0.286 |
| linalg qr 256 of 32 | 0.607 | 2.75 | **0.418** |
| linalg svd 256 of 32 | 6.17 | 29.8 | **1.78** |
| linalg trace | **0.0167** | 0.0208 | 4.87 |
| linalg cross 4M | 13.6 | 5.22 | **4.46** |
| distance cosine_similarity | 3.95 | 19.6 | **2.18** |
| distance pairwise L2 | 3.76 | 12.3 | **2.1** |
| attention masked 8x16 heads, 1024 | **49.2** | 73.4 | 189 |
| attention 1 token against 2048 | 0.0713 | **0.066** | 1.33 |
| matmul vector by matrix 4096 | 1.57 | 1.76 | **1.45** |
| matmul thin 4096x32x4096 | **4.91** | 7.79 | 5.64 |
| matmul long inner 32x65536x32 | 1.03 | **0.63** | 1.54 |
| matmul i32 1024 | 2.76 | 51.1 | **2.75** |
| loss mse | **0.174** | 0.569 | 0.358 |
| loss l1 | **0.174** | 1.37 | 0.343 |
| loss huber | **0.165** | 0.613 | 0.413 |
| loss smooth_l1 | **0.151** | 0.594 | 0.364 |
| loss gaussian_nll | 0.668 | 9.88 | **0.661** |
| loss poisson_nll | **0.212** | 2.65 | 0.334 |
| loss bce | 0.571 | 7.11 | **0.562** |
| loss bce_with_logits | **0.571** | 5.54 | 5.26 |
| loss kl_div | **0.345** | 3.28 | 1.4 |
| loss cross_entropy | **0.248** | 0.474 | 0.602 |
| loss cross_entropy smoothed | **0.322** | 0.572 | 0.792 |
| loss cross_entropy soft targets | 1.1 | 1.31 | **0.369** |
| loss nll | 0.0323 | 0.0165 | **0.0079** |
| loss hinge_embedding | **0.198** | 8.55 | 1 |
| loss soft_margin | **0.693** | 4.84 | 1.34 |
| loss margin_ranking | **0.002** | 0.0142 | 0.0058 |
| loss multi_margin | **0.0722** | 10 | 1.1 |
| loss triplet_margin | **0.577** | 2.67 | 3.15 |
| loss cosine_embedding | 0.613 | 1.14 | **0.434** |
| loss CTC 16x500, 50 labels | 2.93 | **1.82** | 2.91 |
| grad loss mse | 1.6 | 1.44 | **0.724** |
| grad loss l1 | 1.51 | 4.26 | **0.809** |
| grad loss huber | 1.51 | 1.57 | **0.8** |
| grad loss smooth_l1 | 1.47 | 1.91 | **0.85** |
| grad loss gaussian_nll | 2.69 | 29.9 | **1.15** |
| grad loss poisson_nll | 1.78 | 14.7 | **0.841** |
| grad loss bce | 1.85 | 10.6 | **0.841** |
| grad loss bce_with_logits | 1.81 | 10.3 | **0.972** |
| grad loss kl_div | 1.34 | 5.08 | **0.523** |
| grad loss cross_entropy | **1.08** | 2.28 | 1.56 |
| grad loss cross_entropy smoothed | **0.999** | 10.4 | 1.55 |
| grad loss cross_entropy soft targets | 2.44 | 3.5 | **0.973** |
| grad loss nll | 0.121 | **0.0547** | 0.112 |
| grad loss hinge_embedding | 1.78 | 25.3 | **0.7** |
| grad loss soft_margin | 1.73 | 16.2 | **0.775** |
| grad loss margin_ranking | **0.0033** | 0.0382 | 0.0047 |
| grad loss multi_margin | **0.589** | 21.7 | 0.713 |
| grad loss triplet_margin | **2.39** | 23.4 | 3.69 |
| grad loss cosine_embedding | **1.83** | 6.39 | 6.91 |
| grad loss CTC 16x500, 50 labels | **4.04** | 5.07 | 6.73 |
| grad loss CTC 16x500x32, 100 labels | **6.45** | – | 14.2 |
| grad loss CTC 1x1500x32, 200 labels | 7.93 | – | **3.68** |
| grad loss CTC 16x250x5000, 50 labels | 64.3 | – | **46.7** |
| grad loss RNN-T 8x200x512, 40 labels | **77.5** | – | no existe |
| grad loss RNN-T 4x100x4096, 20 labels | **74.9** | – | no existe |
| grad batch_norm | 2.08 | **0.675** | 0.787 |
| grad avg_pool 2x2 | 0.274 | 0.644 | **0.253** |
| grad conv2d transposed 4x4 stride 2 | 21 | **4.49** | 70 |
| grad grid_sample | 7.27 | **3.06** | 26.8 |
| grad attention 4x8 heads, 512 | **19.3** | 23.3 | 20.5 |
| grad embedding | 4.55 | 4.65 | **3.31** |
| grad LSTM 1x128, 16x64 | 3.71 | **2.33** | 8.17 |
| grad GRU 1x128, 16x64 | **3.58** | 10 | 5.81 |
| optim SGD momentum 16.8M | **5.31** | 5.35 | 6.45 |
| optim Adam 16.8M | 9.62 | **7.71** | 10.7 |
| optim AdamW 16.8M | **7.73** | 7.76 | 10.7 |
| optim AdaGrad 16.8M | **5.33** | 7.59 | 7.61 |
| optim RMSprop 16.8M | **5.4** | 17.3 | 7.27 |
| optim Adafactor 16.8M | **8.83** | 21 | 19.1 |
| optim LAMB 16.8M | 54.2 | – | **27.8** |
| optim Adan 16.8M | 138 | – | **19.5** |
| optim Lion 16.8M | 33.3 | – | **7.25** |
| optim SGD momentum 100 of 256x256 | 2.16 | **2.12** | 2.55 |
| optim Adam 100 of 256x256 | **3.2** | 3.28 | 4.16 |
| optim AdamW 100 of 256x256 | **3.09** | 3.26 | 3.92 |
| optim AdaGrad 100 of 256x256 | 2.35 | **2.32** | 3.13 |
| optim RMSprop 100 of 256x256 | **2.35** | 5.43 | 3.12 |
| optim Adafactor 100 of 256x256 | 9.02 | 8.58 | **6.72** |
| optim Muon 100 of 256x256 | 99.6 | **86** | 187 |
| optim LAMB 100 of 256x256 | 33.9 | – | **14.9** |
| optim Adan 100 of 256x256 | 40.6 | – | **7.34** |
| optim Lion 100 of 256x256 | 17.3 | – | **2.9** |
| small 100 add 128x10 | **0.0445** | 0.0906 | 0.431 |
| small 100 mul scalar 128x10 | **0.0272** | 0.17 | 0.446 |
| small 100 tanh 128x10 | **0.106** | 0.337 | 0.369 |
| small 100 gelu 128x10 | **0.248** | 0.605 | 1.36 |
| small 100 where 128x10 | **0.0955** | 0.169 | 0.434 |
| small 100 softmax 128x10 | **0.209** | 0.502 | 0.65 |
| small 100 log_softmax 128x10 | **0.432** | 0.435 | 0.543 |
| small 100 layer_norm 128x10 | **0.323** | 0.461 | 0.468 |
| small 100 sum and add 128x10 | **0.243** | 0.246 | 0.498 |
| small 100 sum all and add 128x10 | **0.0901** | 0.18 | 0.483 |
| small 100 max and add 128x10 | **0.228** | 0.323 | 0.455 |
| small 100 matmul 128x10 | **0.157** | 0.661 | 0.417 |
| small 100 index select 128x10 | **0.111** | 0.162 | 0.501 |
| small 100 concat and narrow 128x10 | **0.0671** | 0.184 | 0.385 |
| small grad cross_entropy 128x10 | 0.0218 | 0.0377 | **0.0125** |
| small grad linear and gelu 128x10 | **0.0088** | 0.0586 | 0.0223 |
| small 100 Adam steps 128x10 | **0.0999** | 1.73 | 0.636 |
| small 100 add 64x256 | 0.243 | **0.224** | 0.399 |
| small 100 mul scalar 64x256 | **0.158** | 0.312 | 0.338 |
| small 100 tanh 64x256 | 1.12 | 0.914 | **0.706** |
| small 100 gelu 64x256 | 2.05 | **0.828** | 1.61 |
| small 100 where 64x256 | 0.6 | 1.24 | **0.395** |
| small 100 softmax 64x256 | 0.72 | **0.443** | 0.98 |
| small 100 log_softmax 64x256 | 0.919 | **0.402** | 0.899 |
| small 100 layer_norm 64x256 | 0.675 | **0.512** | 0.708 |
| small 100 sum and add 64x256 | 0.377 | **0.374** | 0.468 |
| small 100 sum all and add 64x256 | 0.368 | **0.339** | 0.458 |
| small 100 max and add 64x256 | 0.741 | **0.432** | 0.549 |
| small 100 matmul 64x256 | 2.98 | **2.98** | 7.49 |
| small 100 index select 64x256 | **0.249** | 0.337 | 0.408 |
| small 100 concat and narrow 64x256 | **0.42** | 0.531 | 0.443 |
| small grad cross_entropy 64x256 | 0.0323 | 0.051 | **0.0166** |
| small grad linear and gelu 64x256 | 0.176 | **0.152** | 0.175 |
| small 100 Adam steps 64x256 | **0.747** | 2.92 | 0.984 |
| grad linear 1024 | 214 | 259 | **120** |
| grad gelu | 10.6 | 16 | **8.33** |
| grad softmax | 26.5 | 32.1 | **9.35** |
| grad layer_norm | 89.2 | **32.9** | distinto |
| grad cross_entropy 2048x32000 | **23.5** | 91.8 | 125 |
| grad max_pool 2x2 | **7.22** | 15 | 56 |
| f64 add | **9.31** | 12.6 | 13.1 |
| f64 add scalar | **6.94** | 9.86 | 8.1 |
| f64 exp | **8.9** | 10.2 | 9.19 |
| f64 gelu | 41.2 | 13 | **12.4** |
| f64 layer_norm | 39.7 | **9.64** | 14 |
| f64 concat | **9.27** | 19.2 | 17.6 |
| f64 from f32 | **5.68** | 8.24 | 6.41 |
| f64 matmul 1024 | 8.38 | 7.02 | **4.77** |
| f64 conv2d 3x3 2x320x64x64 | 76.4 | 178 | **47.9** |
| f64 mul | **9.13** | 12.5 | 12 |
| f64 silu | 16.9 | **9.46** | 11.9 |
| f64 sum last axis | 2.06 | **1.73** | 2.81 |
| f64 softmax | 26.3 | **9.7** | 14.9 |
| f64 rms_norm | 22.2 | 31.1 | **14.2** |
| f64 transpose | 16.6 | 27.8 | **14.2** |
| f64 to f32 | **4.27** | 6.26 | 5.57 |
| f64 matmul 2048 | **55** | 67 | 56.2 |
