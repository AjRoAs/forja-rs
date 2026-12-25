# Cada operación contra las demás librerías

<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->

Milisegundos, y en negrita la más rápida de cada fila. Cada librería, en su modo más rápido. La meta de forja se cuenta contra
PyTorch, en [OPERACIONES.md](OPERACIONES.md); las demás informan. Versiones, cómo se mide y qué se comprobó, en
[operaciones/LEEME.md](operaciones/LEEME.md).

- «no existe»: la librería no tiene esa operación en ese dispositivo. «distinto»: la tiene, pero da otro resultado que forja, y
  no se midió. «falla»: da error. «–»: sin medir.

| Dispositivo | Librería | Filas | forja más rápida | Igual (±5 %) | forja más lenta | forja / librería, media geométrica |
|---|---|---|---|---|---|---|
| CUDA | PyTorch | 470 | 198 | 197 | 75 | 0.79 |
| CUDA | JAX | 475 | 330 | 26 | 119 | 0.79 |
| CUDA | ONNX Runtime | 290 | 101 | 131 | 58 | 0.77 |
| CUDA | Burn | 462 | 332 | 94 | 36 | 0.41 |
| CUDA | CuPy | 102 | 64 | 13 | 25 | 0.61 |
| CPU | PyTorch | 478 | 343 | 39 | 96 | 0.54 |
| CPU | JAX | 479 | 327 | 33 | 119 | 0.59 |
| CPU | ONNX Runtime | 317 | 237 | 18 | 62 | 0.42 |
| CPU | SciPy/NumPy | 68 | 58 | 1 | 9 | 0.38 |

## Productos con pesos cuantizados, contra ggml

Milisegundos, forja / ggml b13548.

| Dispositivo | Filas | forja más rápida | Igual (±5 %) | forja más lenta | forja / ggml, media geométrica |
|---|---|---|---|---|---|
| CUDA | 74 | 1 | 4 | 69 | 2.70 |
| Vulkan (RTX) | 75 | 1 | 4 | 70 | 1.74 |

| Producto | CUDA | Vulkan (RTX) |
|---|---|---|
| F32, 1 rows | **0.159** / 0.159 | 0.165 / **0.162** |
| F32, 16 rows | 0.282 / **0.164** | 0.346 / **0.295** |
| F32, 256 rows | **0.381** / 0.381 | 0.773 / **0.398** |
| F16, 1 rows | 0.084 / **0.08** | 0.086 / **0.082** |
| F16, 16 rows | 0.099 / **0.083** | 0.142 / **0.093** |
| F16, 256 rows | 0.622 / **0.126** | 1.64 / **0.157** |
| BF16, 1 rows | 0.082 / **0.08** | 0.085 / **0.082** |
| BF16, 16 rows | 0.093 / **0.083** | 0.14 / **0.093** |
| BF16, 256 rows | 0.62 / **0.2** | 1.63 / **0.228** |
| Q8_0, 1 rows | 0.059 / **0.044** | 0.05 / **0.046** |
| Q8_0, 16 rows | 0.082 / **0.049** | 0.116 / **0.076** |
| Q8_0, 256 rows | 0.568 / **0.143** | 0.395 / **0.175** |
| Q4_0, 1 rows | 0.034 / **0.025** | 0.032 / **0.026** |
| Q4_0, 16 rows | 0.08 / **0.031** | 0.094 / **0.059** |
| Q4_0, 256 rows | 0.549 / **0.132** | 0.345 / **0.181** |
| Q4_1, 1 rows | 0.04 / **0.027** | 0.034 / **0.029** |
| Q4_1, 16 rows | 0.087 / **0.034** | 0.091 / **0.058** |
| Q4_1, 256 rows | 0.552 / **0.148** | 0.327 / **0.175** |
| Q5_0, 1 rows | 0.042 / **0.029** | 0.037 / **0.033** |
| Q5_0, 16 rows | 0.086 / **0.038** | 0.124 / **0.066** |
| Q5_0, 256 rows | 0.556 / **0.136** | 0.43 / **0.201** |
| Q5_1, 1 rows | 0.048 / **0.032** | 0.038 / **0.034** |
| Q5_1, 16 rows | 0.095 / **0.04** | 0.096 / **0.067** |
| Q5_1, 256 rows | 0.557 / **0.152** | 0.338 / **0.199** |
| Q4K, 1 rows | 0.061 / **0.025** | 0.035 / **0.026** |
| Q4K, 16 rows | 0.135 / **0.028** | 0.098 / **0.05** |
| Q4K, 256 rows | 0.552 / **0.144** | 0.39 / **0.207** |
| Q5K, 1 rows | 0.068 / **0.029** | 0.039 / **0.031** |
| Q5K, 16 rows | 0.155 / **0.033** | 0.128 / **0.063** |
| Q5K, 256 rows | 0.557 / **0.151** | 0.425 / **0.182** |
| Q6K, 1 rows | 0.05 / **0.035** | 0.045 / **0.036** |
| Q6K, 16 rows | 0.101 / **0.04** | 0.154 / **0.06** |
| Q6K, 256 rows | 0.562 / **0.185** | 0.444 / **0.215** |
| Q2K, 1 rows | 0.045 / **0.016** | 0.024 / **0.02** |
| Q2K, 16 rows | 0.099 / **0.035** | 0.092 / **0.05** |
| Q2K, 256 rows | 0.542 / **0.13** | 0.344 / **0.182** |
| Q3K, 1 rows | 0.06 / **0.019** | **0.029** / 0.03 |
| Q3K, 16 rows | 0.114 / **0.024** | 0.122 / **0.075** |
| Q3K, 256 rows | 0.549 / **0.138** | 0.418 / **0.212** |
| IQ4_NL, 1 rows | 0.048 / **0.025** | 0.033 / **0.029** |
| IQ4_NL, 16 rows | 0.096 / **0.029** | 0.114 / **0.058** |
| IQ4_NL, 256 rows | 0.55 / **0.13** | 0.389 / **0.183** |
| IQ4_XS, 1 rows | 0.059 / **0.024** | 0.032 / **0.03** |
| IQ4_XS, 16 rows | 0.107 / **0.027** | 0.11 / **0.068** |
| IQ4_XS, 256 rows | 0.552 / **0.127** | 0.39 / **0.191** |
| MXFP4, 1 rows | 0.052 / **0.023** | 0.034 / **0.028** |
| MXFP4, 16 rows | 0.099 / **0.027** | 0.116 / **0.057** |
| MXFP4, 256 rows | 0.549 / – | 0.395 / **0.183** |
| TQ1_0, 1 rows | 0.043 / **0.01** | **0.024** / 0.035 |
| TQ1_0, 16 rows | 0.102 / **0.067** | 0.094 / **0.082** |
| TQ1_0, 256 rows | 0.535 / **0.233** | 0.4 / **0.253** |
| TQ2_0, 1 rows | 0.031 / **0.009** | 0.02 / **0.018** |
| TQ2_0, 16 rows | 0.079 / **0.031** | 0.085 / **0.041** |
| TQ2_0, 256 rows | 0.536 / **0.13** | 0.355 / **0.164** |
| IQ1_S, 1 rows | 0.04 / **0.01** | 0.029 / **0.013** |
| IQ1_S, 16 rows | 0.087 / **0.027** | 0.118 / **0.061** |
| IQ1_S, 256 rows | 0.534 / **0.148** | 0.452 / **0.188** |
| IQ1_M, 1 rows | 0.054 / **0.012** | 0.031 / **0.018** |
| IQ1_M, 16 rows | **0.101** / 0.13 | 0.125 / **0.078** |
| IQ1_M, 256 rows | 0.536 / **0.229** | 0.487 / **0.211** |
| IQ2_XXS, 1 rows | 0.053 / **0.013** | 0.037 / **0.02** |
| IQ2_XXS, 16 rows | 0.102 / **0.031** | 0.122 / **0.065** |
| IQ2_XXS, 256 rows | 0.538 / **0.131** | 0.425 / **0.185** |
| IQ2_XS, 1 rows | 0.055 / **0.015** | 0.037 / **0.02** |
| IQ2_XS, 16 rows | 0.105 / **0.038** | 0.112 / **0.061** |
| IQ2_XS, 256 rows | 0.539 / **0.139** | 0.415 / **0.182** |
| IQ2_S, 1 rows | 0.06 / **0.018** | 0.039 / **0.023** |
| IQ2_S, 16 rows | 0.108 / **0.038** | 0.164 / **0.079** |
| IQ2_S, 256 rows | 0.544 / **0.184** | 0.491 / **0.209** |
| IQ3_XXS, 1 rows | 0.059 / **0.019** | 0.043 / **0.022** |
| IQ3_XXS, 16 rows | 0.108 / **0.039** | 0.143 / **0.067** |
| IQ3_XXS, 256 rows | 0.545 / **0.14** | 0.482 / **0.197** |
| IQ3_S, 1 rows | 0.061 / **0.021** | 0.044 / **0.028** |
| IQ3_S, 16 rows | 0.106 / **0.029** | 0.158 / **0.073** |
| IQ3_S, 256 rows | 0.551 / **0.144** | 0.49 / **0.198** |

## CUDA

| Operación | forja | PyTorch | JAX | ONNX Runtime | Burn | CuPy |
|---|---|---|---|---|---|---|
| elem add | 0.514 | 0.513 | 0.563 | **0.512** | 0.523 | – |
| elem mul | 0.513 | **0.512** | 0.547 | 0.517 | 0.524 | – |
| elem div | 0.514 | **0.512** | 0.55 | 0.516 | 0.525 | – |
| elem add broadcast row | 0.366 | 0.354 | 0.386 | **0.352** | 0.367 | – |
| elem add scalar | **0.346** | 0.354 | 0.394 | 0.358 | 0.363 | – |
| elem maximum | 0.512 | **0.509** | 0.546 | 0.517 | 0.531 | – |
| elem pow tensor | **0.509** | 0.514 | 0.547 | 0.517 | 0.531 | – |
| elem greater | 0.352 | **0.342** | 0.377 | 0.344 | 0.359 | – |
| elem where | **0.542** | 0.553 | 0.601 | 0.559 | 0.563 | – |
| elem masked_fill | 0.414 | 0.741 | 0.436 | **0.404** | 0.404 | – |
| elem clamp | **0.347** | 0.354 | 0.396 | 0.352 | 0.36 | – |
| elem exp | **0.346** | 0.355 | 0.396 | 0.354 | 0.361 | – |
| elem log | **0.353** | 0.354 | 0.396 | 0.354 | 0.362 | – |
| elem sqrt | 0.353 | 0.354 | 0.394 | **0.351** | 0.362 | – |
| elem reciprocal | 0.356 | **0.355** | 0.396 | 0.356 | 0.36 | – |
| elem sin | **0.342** | 0.354 | 0.398 | 0.351 | 0.363 | – |
| elem erf | **0.349** | 0.354 | 0.397 | 0.355 | 0.361 | – |
| elem powf 2.5 | **0.35** | 0.354 | 0.397 | 0.357 | 0.362 | – |
| act relu | **0.349** | 0.354 | 0.391 | 0.357 | 0.365 | – |
| act gelu | **0.35** | 0.352 | 0.397 | 0.35 | 0.368 | – |
| act gelu tanh | 0.348 | 0.354 | 0.389 | **0.345** | 0.375 | – |
| act silu | **0.349** | 0.353 | 0.393 | 0.353 | 0.372 | – |
| act sigmoid | **0.349** | 0.352 | 0.384 | 0.356 | 0.373 | – |
| act tanh | **0.348** | 0.353 | 0.385 | 0.35 | 0.361 | – |
| act softplus | **0.349** | 0.354 | 0.385 | 0.351 | 0.374 | – |
| act leaky_relu | **0.349** | 0.353 | 0.385 | 0.355 | 0.366 | – |
| act elu | 0.35 | 0.354 | 0.383 | **0.349** | 0.371 | – |
| act mish | **0.349** | 0.351 | 0.387 | 1.2 | 0.377 | – |
| act hard_swish | **0.348** | 0.352 | 0.385 | 0.354 | 0.37 | – |
| type f32 to f16 | 0.267 | **0.257** | 0.285 | 0.26 | 0.268 | – |
| type f16 to f32 | 0.282 | **0.275** | 0.305 | 0.277 | 0.283 | – |
| type f32 to i32 | **0.35** | 0.354 | 0.384 | 0.356 | 0.361 | – |
| reduce sum all | **0.173** | 0.176 | 0.204 | 0.174 | 0.216 | – |
| reduce sum last axis | **0.172** | **0.172** | 0.199 | 0.175 | 0.186 | – |
| reduce sum first axis | **0.176** | 0.177 | 0.207 | 0.202 | 0.191 | – |
| reduce mean middle axis | 0.174 | **0.173** | 0.201 | 0.302 | 0.187 | – |
| reduce max last axis | **0.172** | **0.172** | 0.2 | 1.08 | 0.186 | – |
| reduce argmax last axis | 0.174 | **0.172** | 0.2 | 0.176 | 0.187 | – |
| reduce var last axis | **0.172** | 0.175 | 0.198 | no existe | 0.373 | – |
| reduce prod last axis | **0.172** | 0.172 | 0.202 | 1.08 | 0.186 | – |
| reduce norm L2 last axis | 0.172 | **0.17** | 0.2 | 1.08 | 0.197 | – |
| reduce logsumexp last axis | **0.173** | 0.958 | 0.362 | 3.01 | no existe | – |
| scan cumsum last axis | **0.355** | 0.368 | 0.384 | 6.15 | 0.812 | 1.26 |
| scan cumsum 16.8M | **0.347** | – | 0.599 | > 60 s | 448 | 0.697 |
| norm softmax | 0.355 | **0.352** | 0.382 | 0.354 | 1.01 | – |
| norm log_softmax | **0.35** | 0.357 | 0.382 | 0.355 | 0.896 | – |
| norm layer_norm | **0.349** | 0.358 | 0.384 | 0.357 | 0.918 | – |
| norm rms_norm | **0.349** | 0.354 | 0.38 | 0.353 | 0.55 | – |
| move transpose | 0.552 | 0.707 | 0.39 | **0.354** | 0.366 | – |
| move concat | **0.693** | 0.704 | 0.738 | 0.699 | 0.712 | – |
| move pad | 0.519 | 0.525 | 0.39 | **0.368** | 0.536 | – |
| move roll | **0.357** | 0.366 | 0.386 | no existe | 0.374 | – |
| move flip | 0.354 | 0.355 | 0.387 | **0.35** | 0.366 | – |
| move triu | **0.27** | 0.274 | 0.384 | 0.271 | 0.398 | – |
| move repeat | 0.694 | 0.715 | 0.736 | **0.543** | 0.709 | – |
| index gather | 0.353 | 0.523 | 0.398 | **0.351** | 0.382 | 3.08 |
| index scatter_add | 1.43 | 0.933 | 0.926 | **0.872** | 0.9 | 3.45 |
| index scatter amax | 1.64 | 1.89 | 0.877 | 1.54 | **0.84** | 4.22 |
| index embedding | 0.401 | **0.359** | 0.395 | 0.404 | 0.385 | 0.425 |
| index nonzero | **0.661** | 1 | 5.96 | 0.766 | 749 | 0.745 |
| sort sort last axis | **1.07** | 2.11 | 4.54 | 4.92 | 395 | 20.1 |
| sort topk 50 | 1.01 | 2 | 0.998 | 3.18 | **0.94** | no existe |
| sort sort 4M | 0.804 | 1.18 | 0.747 | 1.58 | 122 | **0.315** |
| random normal | **0.161** | 0.171 | 0.307 | 0.171 | 0.189 | 0.201 |
| random seeded uniform | **0.162** | – | no existe | no existe | no existe | – |
| random seeded normal | **0.161** | – | no existe | no existe | no existe | – |
| random uniform | **0.163** | 0.17 | 0.207 | 0.17 | 0.179 | 0.194 |
| random bernoulli | **0.162** | 0.17 | 0.198 | 0.738 | 0.178 | 0.642 |
| matmul 1024 | 0.16 | 0.11 | 0.149 | **0.108** | 0.266 | 0.167 |
| act tanhshrink | **0.347** | 0.865 | 0.397 | no existe | 0.367 | – |
| norm softmax middle axis | 0.802 | 0.834 | **0.411** | 1.05 | 1.02 | – |
| index gather random | 0.661 | 0.74 | 0.688 | **0.634** | 0.664 | 3.31 |
| index scatter_add random | 1.43 | 1.68 | 1.45 | 1.44 | **1.43** | 4 |
| index scatter amax random | 1.76 | 2.64 | **1.68** | 2.05 | 9.19 | 4.5 |
| index gather_nd | 15.5 | 15.1 | **10.6** | 17.7 | falla | 19 |
| move concat last axis | **0.685** | 0.71 | 0.743 | 0.696 | 0.717 | – |
| move flip last axis | **0.343** | 0.358 | 0.384 | 0.353 | 0.364 | – |
| move pad reflect | 0.375 | **0.369** | 0.395 | 0.369 | 1.1 | – |
| move pad edge | 0.376 | **0.364** | 0.402 | 0.369 | 1.09 | – |
| move pad circular | **0.376** | 0.381 | 0.396 | 7.26 | no existe | – |
| matmul f16 1024 | 0.0602 | 0.0612 | 0.0849 | **0.0591** | 0.113 | 0.0594 |
| matmul 2048 | 1.08 | 0.792 | 0.83 | **0.716** | 1.6 | 1.04 |
| matmul f16 2048 | 0.364 | 0.367 | 0.428 | 0.365 | 0.474 | **0.363** |
| matmul 4096 | 8.08 | 5.62 | 5.83 | **5.5** | 12.4 | 7.76 |
| matmul linear 16x1024, 1024 to 4096 | 8.61 | 5.61 | 5.7 | **5.57** | 11.6 | 13.1 |
| matmul f16 linear 16x1024, 1024 to 4096 | 3.02 | 2.83 | 2.82 | 2.93 | 3.04 | **2.8** |
| matmul matrix by vector 4096 | 0.17 | 0.172 | 0.2 | 0.17 | 0.199 | **0.168** |
| matmul batch 4096 of 64 | **0.515** | 0.52 | 0.553 | 0.519 | 0.561 | 0.534 |
| matmul scores 8x16 heads, 1024 | 1.91 | 1.64 | 1.6 | **1.56** | 1.72 | 2.15 |
| attention 8x16 heads, 1024 | **3.86** | 5.1 | 5.99 | 5.01 | 6.59 | – |
| attention causal 8x16 heads, 1024 | **2.18** | 2.92 | 5.99 | 2.87 | 4.44 | – |
| matmul dot 16.8M | **0.327** | 0.329 | 0.357 | 0.352 | 0.663 | 0.629 |
| conv2d 3x3 2x320x64x64 | **0.427** | 0.717 | 0.809 | 0.718 | 1.17 | – |
| conv2d f16 3x3 2x320x64x64 | 0.497 | **0.364** | 0.383 | 0.389 | 0.529 | – |
| grad conv2d 3x3 2x320x64x64 | 1.73 | 2.12 | **1.65** | no existe | 3.34 | – |
| conv2d 3x3 1x512x128x128 | **1.72** | 3.48 | 3.93 | 3.47 | 5.73 | – |
| conv2d f16 3x3 1x512x128x128 | 2 | 1.82 | 1.86 | **1.82** | 2.1 | – |
| grad conv2d 3x3 1x512x128x128 | **6.87** | 9.86 | 7 | no existe | 16.3 | – |
| conv2d 3x3 stride 2 2x320x64x64 | 0.426 | **0.227** | 0.338 | 0.23 | 0.427 | – |
| conv2d f16 3x3 stride 2 2x320x64x64 | 0.159 | **0.132** | 0.141 | **0.132** | 0.224 | – |
| grad conv2d 3x3 stride 2 2x320x64x64 | 1.51 | 0.795 | **0.592** | no existe | 1.23 | – |
| conv2d 1x1 16x256x56x56 | 1.15 | 0.986 | 1.43 | **0.588** | 1.33 | – |
| conv2d f16 1x1 16x256x56x56 | 0.789 | 0.702 | 0.727 | **0.315** | 0.61 | – |
| grad conv2d 1x1 16x256x56x56 | 4.49 | 3.68 | **1.9** | no existe | 6.93 | – |
| conv2d 7x7 stride 2 32x3x224x224 | **0.975** | 1.05 | 1.3 | 1.03 | 1.45 | – |
| conv2d f16 7x7 stride 2 32x3x224x224 | 1.4 | 0.888 | **0.651** | 0.885 | 1.31 | – |
| grad conv2d 7x7 stride 2 32x3x224x224 | 6.52 | 4.28 | **3.62** | no existe | 9.32 | – |
| conv2d depthwise 7x7 16x384x56x56 | 1.08 | 2.29 | 1.92 | **0.641** | 0.968 | – |
| conv2d f16 depthwise 7x7 16x384x56x56 | 1.66 | 2.37 | 0.75 | 0.631 | **0.573** | – |
| grad conv2d depthwise 7x7 16x384x56x56 | **3.16** | 8.32 | 5.31 | no existe | 19.3 | – |
| conv2d dilated 3x3 8x256x64x64 | **0.935** | 1.85 | 2.26 | 1.97 | 2.97 | – |
| conv2d f16 dilated 3x3 8x256x64x64 | 1.54 | **0.963** | 0.976 | 0.973 | 1.11 | – |
| grad conv2d dilated 3x3 8x256x64x64 | **3.84** | 6.08 | 5.04 | no existe | 8.87 | – |
| conv1d 3 8x512x3000 | **1.54** | 1.87 | 3.69 | 1.87 | 2.99 | – |
| conv1d f16 3 8x512x3000 | 1.33 | 1.06 | 1.08 | **1.06** | 1.21 | – |
| grad conv1d 3 8x512x3000 | **5.6** | 6.6 | 7.24 | no existe | 9.74 | – |
| conv3d 3x3x3 1x64x32x64x64 | **1.14** | 1.66 | 1.77 | 1.66 | 2.1 | – |
| conv3d f16 3x3x3 1x64x32x64x64 | 1.37 | 0.794 | 0.837 | **0.791** | 0.881 | – |
| grad conv3d 3x3x3 1x64x32x64x64 | **4.01** | 7.74 | 6.67 | no existe | 7.68 | – |
| conv2d transposed 4x4 stride 2 | **0.844** | 1.03 | 1.15 | 1.03 | 2.23 | – |
| pool max 2x2 | 0.637 | 0.937 | 0.712 | **0.636** | 1.78 | – |
| pool max 3x3 stride 2 | **0.631** | 0.924 | 0.677 | 0.641 | 1.77 | – |
| pool avg 2x2 | 0.657 | 0.743 | 0.685 | **0.636** | 1.77 | – |
| pool global average | 0.517 | **0.495** | 0.539 | 0.548 | 1.59 | – |
| norm group_norm 32 | 1.57 | **1.57** | 2.12 | no existe | 4.83 | – |
| resize nearest x2 | 2.92 | 2.94 | **2.91** | 2.99 | 3.98 | – |
| resize bilinear x2 | **2.94** | 3.87 | 8.82 | 3.77 | 3.96 | – |
| resize bicubic x2 | **2.87** | 4.01 | no existe | 4.35 | 3.92 | – |
| move pixel_shuffle | 1.09 | 2.15 | 1.15 | **1.07** | 2.19 | – |
| move permute NCHW to NHWC | 1.26 | 2.17 | 1.14 | **1.1** | 1.1 | – |
| recurrent LSTM 2x512 bidirectional | 19.7 | 9.35 | 8.63 | **8.63** | 402 | – |
| fft STFT 8x30 s | **0.465** | 0.7 | 0.582 | no existe | 24.2 | 1.11 |
| fft complex 4096x1024 | **0.175** | 0.18 | 0.203 | no existe | 1.5 | 0.178 |
| linalg cholesky 1024 | 0.424 | **0.287** | 0.298 | no existe | 0.855 | 0.631 |
| linalg solve 1024 | 2.11 | 2.02 | 1.46 | no existe | 3.58 | **1.44** |
| linalg lu 1024 | 1.96 | 1.97 | **1.34** | no existe | distinto | 1.57 |
| linalg qr 1024 | **3.64** | 5.31 | 5.28 | no existe | 566 | 5.16 |
| linalg svd 512 | **9.52** | 15.5 | 15.4 | no existe | 105 | 21.8 |
| linalg cholesky 256x64 | 0.122 | 0.159 | 0.118 | no existe | 0.139 | **0.114** |
| linalg solve 256x64 | **0.118** | 0.275 | 0.272 | no existe | 0.433 | 0.225 |
| linalg inverse 256x64 | **0.154** | 0.581 | 0.456 | 0.425 | no existe | 0.407 |
| linalg det 256x64 | **0.118** | 0.197 | 0.185 | no existe | 7.96 | 0.182 |
| linalg lu 256x64 | 0.335 | 0.334 | **0.229** | no existe | 11.8 | no existe |
| linalg qr 256x64 | 4.46 | 18.6 | **2.87** | no existe | 37.2 | 28.9 |
| linalg svd 256x64 | **28.2** | 193 | 194 | no existe | 87.2 | 360 |
| linalg cholesky 512 | 0.211 | **0.162** | 0.166 | no existe | 0.371 | 0.236 |
| linalg solve 512 | 1.11 | 1.08 | 0.699 | no existe | 1.55 | **0.675** |
| linalg inverse 512 | 1.29 | 1.27 | 0.866 | 24.6 | no existe | **0.842** |
| linalg det 512 | 1.02 | 0.984 | 0.616 | no existe | 84.9 | **0.615** |
| linalg lu 512 | 1.03 | 1.04 | **0.609** | no existe | distinto | 0.78 |
| linalg qr 512 | 1.47 | 1.56 | 1.47 | no existe | 265 | **1.43** |
| linalg inverse 1024 | 2.84 | 2.74 | 2.14 | 196 | no existe | **2.11** |
| linalg det 1024 | 1.95 | 1.87 | **1.27** | no existe | 197 | 1.29 |
| linalg svd 1024 | **42.5** | 54 | 52.8 | no existe | 790 | 71.4 |
| linalg cholesky 2048 | 0.976 | 0.78 | **0.773** | no existe | 3.75 | 1.92 |
| linalg solve 2048 | 4.9 | 4.61 | 3.59 | no existe | 12 | **3.55** |
| linalg inverse 2048 | 8.51 | 8.13 | 7.21 | 1.56e+03 | no existe | **6.78** |
| linalg det 2048 | 4.6 | 4.32 | 3.25 | no existe | 402 | **3.17** |
| linalg lu 2048 | 4.81 | 4.79 | **3.45** | no existe | distinto | 4.06 |
| linalg qr 2048 | **10.4** | 14 | 13.7 | no existe | 1.14e+03 | 13.9 |
| linalg svd 2048 | 212 | 457 | **149** | no existe | 7.92e+03 | 330 |
| linalg cholesky 4096 | 5.01 | **4.48** | 4.53 | no existe | 26 | 6.98 |
| linalg solve 4096 | 14.6 | 13.3 | 11.8 | no existe | 184 | **11.5** |
| linalg inverse 4096 | 32.9 | 31.8 | 30 | 1.58e+04 | no existe | **28.4** |
| linalg det 4096 | 14.1 | 12.8 | 10.9 | no existe | 824 | **10.7** |
| linalg lu 4096 | 15.6 | 14.9 | **13.4** | no existe | distinto | 16.7 |
| linalg qr 4096 | 38.6 | 31.7 | **28.5** | no existe | 6.09e+03 | 30.1 |
| linalg svd 4096 | 2.75e+03 | – | **810** | no existe | > 60 s | 2.65e+03 |
| trig cos | **0.342** | 0.355 | 0.392 | 0.35 | 0.369 | – |
| trig tan | **0.347** | 0.355 | 0.387 | no existe | 0.365 | – |
| trig asin | **0.346** | 0.354 | 0.385 | no existe | 0.363 | – |
| trig acos | **0.347** | 0.354 | 0.378 | no existe | 0.365 | – |
| trig atan | **0.346** | 0.355 | 0.376 | no existe | 0.363 | – |
| trig atan2 | **0.506** | 0.514 | 0.556 | no existe | 0.526 | – |
| trig sinh | **0.348** | 0.355 | 0.374 | no existe | 0.358 | – |
| trig cosh | **0.348** | 0.356 | 0.372 | no existe | 0.357 | – |
| trig asinh | **0.349** | 0.355 | 1.06 | no existe | 0.365 | – |
| trig acosh | **0.349** | 0.354 | 1.11 | no existe | 0.363 | – |
| trig atanh | **0.35** | 0.352 | 1.05 | no existe | 0.363 | – |
| trig hypot | **0.507** | 0.517 | 0.556 | no existe | 5.5 | – |
| math sub | **0.507** | 0.515 | 0.558 | 0.512 | 0.531 | – |
| math neg | **0.349** | 0.353 | 0.387 | 0.353 | 0.359 | – |
| math abs | **0.345** | 0.354 | 0.374 | 0.349 | 0.359 | – |
| math sign | **0.346** | 0.353 | 0.376 | 0.353 | 0.357 | – |
| math square | **0.345** | 0.35 | 0.375 | no existe | 0.365 | – |
| math erfc | **0.349** | 0.352 | 0.389 | no existe | no existe | – |
| math log1p | **0.345** | 0.351 | 0.377 | no existe | 0.364 | – |
| math expm1 | **0.347** | 0.353 | 0.378 | no existe | 0.361 | – |
| math floor | **0.346** | 0.353 | 0.38 | 0.352 | 0.361 | – |
| math ceil | 0.348 | 0.353 | 0.374 | **0.346** | 0.362 | – |
| math round | **0.349** | 0.354 | 0.371 | 0.35 | 0.363 | – |
| math trunc | **0.349** | 0.354 | 0.376 | no existe | 0.36 | – |
| math minimum | **0.506** | 0.515 | 0.545 | 0.511 | 0.534 | – |
| math fmod | **0.509** | 0.511 | 0.544 | 0.514 | 0.523 | – |
| math remainder | **0.509** | 0.515 | 0.54 | no existe | 0.525 | – |
| math div_trunc | **0.508** | 0.514 | 0.54 | no existe | 0.869 | – |
| math logaddexp | **0.508** | 0.516 | 0.552 | no existe | no existe | – |
| logic equal | 0.347 | 0.35 | 0.387 | **0.342** | 0.354 | – |
| logic less or equal scalar | 0.194 | 0.195 | 0.211 | **0.19** | 0.193 | – |
| logic is_nan | 0.204 | 0.205 | 0.215 | **0.182** | 0.192 | – |
| logic is_finite | **0.204** | 0.849 | 0.213 | no existe | 0.54 | – |
| logic is_close | **0.354** | 3.64 | 0.38 | no existe | 3.17 | – |
| logic any | **0.0283** | 0.0327 | 0.0423 | no existe | 0.0775 | – |
| logic all | **0.0283** | 0.0305 | 0.0405 | no existe | 0.0717 | – |
| logic all last axis | **0.0285** | 0.0315 | 0.0423 | no existe | 0.0616 | – |
| logic and | 0.102 | 0.101 | 0.135 | 0.101 | **0.0994** | – |
| logic not | 0.0373 | **0.0262** | 0.0473 | 0.0675 | 0.0323 | – |
| act celu | **0.342** | 0.356 | 0.379 | no existe | 0.37 | – |
| act selu | **0.348** | 0.355 | 0.385 | 0.356 | 0.367 | – |
| act prelu | 0.361 | **0.354** | 0.384 | 0.355 | 0.369 | – |
| act hard_shrink | **0.338** | 0.358 | 0.383 | 0.359 | 0.364 | – |
| act soft_shrink | **0.348** | 0.356 | 0.385 | 0.357 | 0.369 | – |
| act softsign | **0.348** | 1.22 | 0.387 | 0.356 | 0.368 | – |
| act log_sigmoid | **0.347** | 0.356 | 0.385 | no existe | 0.376 | – |
| act hard_sigmoid | **0.349** | 0.352 | 0.385 | 0.352 | 0.368 | – |
| act threshold | **0.348** | 0.357 | 0.395 | no existe | 0.366 | – |
| act glu | **0.259** | 0.26 | 0.293 | no existe | 0.287 | – |
| act softmin | 0.695 | 0.707 | **0.386** | no existe | 1.1 | – |
| act swiglu | **0.514** | 0.866 | 0.539 | no existe | 0.536 | – |
| int add | **0.51** | 0.513 | 0.561 | 0.516 | 0.526 | – |
| int add scalar | **0.353** | 0.355 | 0.389 | 0.356 | 0.362 | – |
| int mul | **0.506** | 0.513 | 0.551 | 0.511 | 0.523 | – |
| int div_trunc | **0.514** | 0.514 | 0.549 | 0.515 | 0.526 | – |
| int remainder | **0.51** | 0.516 | 0.554 | 0.689 | 0.526 | – |
| int maximum | **0.51** | 0.513 | 0.549 | 0.513 | 0.529 | – |
| int greater | 0.346 | **0.341** | 0.386 | 0.344 | 0.356 | – |
| int and | **0.509** | 0.516 | 0.547 | 0.515 | 0.524 | – |
| int or | **0.51** | 0.513 | 0.549 | 0.517 | 0.52 | – |
| int xor | **0.51** | 0.515 | 0.552 | 0.512 | 0.524 | – |
| int not | 0.357 | **0.353** | 0.39 | 0.358 | 0.361 | – |
| int shift left | **0.51** | 0.516 | 0.553 | 0.513 | 0.524 | – |
| int shift right | **0.51** | 0.514 | 0.551 | 0.51 | 0.519 | – |
| int to f32 | **0.353** | 0.356 | 0.388 | 0.355 | 0.362 | – |
| int to u8 | 0.183 | 0.186 | 0.222 | **0.18** | 0.19 | – |
| int sum last axis | **0.172** | 0.172 | 0.202 | 2.83 | 0.186 | – |
| int max last axis | **0.172** | 0.173 | 0.202 | 2.09 | 0.183 | – |
| int cumsum last axis | **0.355** | 0.37 | 0.382 | 6.21 | 0.782 | – |
| int sort last axis | **1.06** | 2.08 | 3.55 | 5.38 | 329 | – |
| f16 add | **0.258** | 0.262 | 0.291 | 0.263 | 0.27 | – |
| f16 mul | **0.26** | 0.262 | 0.289 | 0.261 | 0.271 | – |
| f16 add scalar | **0.177** | 0.183 | 0.204 | 0.192 | 0.187 | – |
| f16 exp | 0.183 | **0.18** | 0.205 | 0.182 | 0.187 | – |
| f16 gelu | 0.183 | 0.179 | 0.204 | **0.171** | 0.195 | – |
| f16 silu | 0.181 | **0.181** | 0.203 | 0.184 | 0.202 | – |
| f16 sum last axis | **0.0344** | 0.0375 | 0.0493 | 0.0792 | 0.0384 | – |
| f16 softmax | **0.178** | 0.185 | 0.201 | 0.185 | 0.459 | – |
| f16 layer_norm | **0.175** | 0.187 | 0.201 | 0.177 | 0.482 | – |
| f16 rms_norm | **0.176** | 0.182 | 0.206 | 0.184 | 0.604 | – |
| f16 transpose | 1.24 | 0.356 | 0.207 | **0.183** | 0.19 | – |
| f16 concat | 1.75 | 0.36 | 0.382 | **0.354** | 0.364 | – |
| f16 to f32 | 0.279 | **0.277** | 0.296 | **0.277** | 0.281 | – |
| f16 from f32 | 0.266 | 0.261 | 0.293 | **0.259** | 0.265 | – |
| bf16 add | **0.258** | 0.263 | 0.292 | 0.261 | 0.271 | – |
| bf16 mul | **0.258** | 0.262 | 0.293 | 0.261 | 0.268 | – |
| bf16 add scalar | **0.178** | 0.182 | 0.204 | 0.182 | 0.184 | – |
| bf16 exp | **0.18** | 0.181 | 0.207 | 0.182 | 0.184 | – |
| bf16 gelu | 0.181 | 0.181 | 0.211 | **0.175** | 0.194 | – |
| bf16 silu | **0.18** | 0.182 | 0.205 | 0.184 | 0.205 | – |
| bf16 sum last axis | **0.0395** | 0.0406 | 0.0453 | 0.0865 | 0.0412 | – |
| bf16 softmax | **0.177** | 0.185 | 0.205 | 0.186 | 0.467 | – |
| bf16 layer_norm | **0.177** | 0.186 | 0.214 | 0.179 | 0.481 | – |
| bf16 rms_norm | **0.177** | 0.185 | 0.21 | 0.185 | 0.598 | – |
| bf16 transpose | 1.24 | 0.36 | 0.212 | **0.183** | 0.191 | – |
| bf16 concat | 1.76 | 0.358 | 0.383 | **0.357** | 0.361 | – |
| bf16 to f32 | 0.282 | 0.277 | 0.299 | **0.27** | 0.282 | – |
| bf16 from f32 | 0.258 | 0.263 | 0.296 | **0.258** | 0.268 | – |
| bf16 matmul 1024 | 0.061 | 0.0623 | 0.0887 | **0.0598** | 0.118 | – |
| bf16 matmul 2048 | **0.359** | 0.36 | 0.392 | 0.369 | 0.474 | – |
| bf16 conv2d 3x3 2x320x64x64 | 0.486 | **0.363** | 0.38 | 0.388 | 0.524 | – |
| reduce max all | **0.174** | 0.176 | 0.201 | 0.18 | 0.216 | – |
| reduce mean all | 0.174 | 0.178 | 0.198 | **0.172** | 0.211 | – |
| reduce min first axis | **0.174** | 0.176 | 0.202 | 0.324 | 0.19 | – |
| reduce argmin middle axis | **0.176** | 0.184 | 0.199 | 0.367 | 0.188 | – |
| reduce sum two axes | 0.176 | 0.178 | 0.193 | **0.174** | 0.186 | – |
| reduce max with indices | **0.174** | 0.176 | 0.196 | 3.54 | 0.193 | – |
| reduce nan_max | **0.175** | 0.746 | 0.194 | no existe | 0.799 | – |
| reduce norm L1 last axis | **0.172** | 0.175 | 0.196 | 1.07 | 0.484 | – |
| reduce norm L3 last axis | **0.172** | 0.176 | 0.195 | no existe | 0.196 | – |
| reduce median last axis | **1.18** | 2.34 | 4.97 | no existe | 370 | 20.1 |
| reduce logsumexp first axis | **0.186** | 1.02 | 0.379 | 1.53 | no existe | – |
| scan cumsum middle axis | **0.365** | 0.468 | 0.606 | 15.5 | 0.381 | 1.8 |
| scan cumprod last axis | **0.356** | 0.371 | 0.596 | no existe | 0.796 | 1.26 |
| scan cummax last axis | 0.88 | 0.864 | **0.584** | no existe | 0.828 | no existe |
| scan cummin first axis | 0.556 | 0.743 | 1.48 | no existe | **0.362** | no existe |
| scan logcumsumexp last axis | **0.36** | 0.44 | 1.77 | no existe | no existe | no existe |
| sort argsort last axis | **1.07** | 2.11 | 4.42 | 4.92 | 380 | 33.8 |
| sort sort descending middle axis | **2.15** | 3.9 | 4.13 | 13.7 | 578 | 21.4 |
| sort topk 5 | 1.02 | 1.91 | 0.595 | 3.68 | **0.202** | no existe |
| sort unique 4M | **1.08** | 3.26 | 4.84 | no existe | no existe | 4.22 |
| norm normalize L2 | 0.538 | 0.512 | 0.379 | **0.358** | 0.544 | – |
| reduce covariance | 4.1 | 2.63 | **2.38** | no existe | 3.76 | – |
| index select middle axis | **0.17** | 0.189 | 0.202 | 0.177 | 0.192 | 0.194 |
| index select last axis | **0.193** | 0.203 | 0.222 | 0.196 | 0.206 | 0.201 |
| index copy middle axis | **0.344** | 0.529 | 0.893 | 0.606 | 0.521 | 0.523 |
| index add middle axis | **0.435** | 0.595 | 0.969 | 0.688 | 0.624 | 0.609 |
| index scatter replace | 1.26 | 0.838 | 0.83 | **0.803** | 0.803 | 3.39 |
| index scatter replace random | 1.26 | 1.33 | 1.1 | **1.09** | 8.74 | 3.77 |
| index mask_select | **0.374** | 1.75 | 182 | 0.712 | 502 | 0.95 |
| index mask_scatter | **0.559** | 1.57 | 3.06 | no existe | 484 | 1.46 |
| index one_hot | 0.241 | 0.864 | 0.198 | **0.19** | 0.914 | no existe |
| index slice step 2 | **0.0952** | 0.102 | 0.137 | 0.0977 | 0.14 | 0.1 |
| index slice_assign | **0.369** | 0.429 | 0.474 | no existe | 0.439 | 0.429 |
| move narrow | **0.269** | 0.285 | 0.311 | 0.28 | 0.573 | – |
| move expand | 0.172 | **0.164** | 0.203 | 0.166 | 0.179 | – |
| move stack | **0.694** | 0.706 | 0.741 | 0.7 | 0.719 | – |
| move split | 0.1 | **0.1** | 0.135 | no existe | 0.125 | – |
| move tril | **0.273** | 0.279 | 0.389 | 0.276 | 0.396 | – |
| move diagonal | **0.0092** | 0.0138 | 0.0294 | no existe | no existe | – |
| make zeros | 0.506 | 0.511 | 0.193 | **0.165** | 0.175 | – |
| make full | 0.508 | 0.515 | 0.192 | **0.169** | 0.175 | – |
| make arange 16.8M | **0.161** | 0.248 | 0.193 | 0.167 | 0.171 | – |
| make eye 4096 | **0.161** | 0.168 | 0.195 | 0.171 | 0.19 | – |
| make tril_mask 4096 | **0.0417** | 0.157 | 0.0467 | no existe | 0.0628 | – |
| make meshgrid 4096 | **0.163** | 0.167 | 0.194 | no existe | 0.184 | – |
| make from host memory | **12.1** | 12.5 | 16.7 | 12.6 | 14.5 | – |
| random dropout | **0.353** | 0.402 | 0.402 | 0.407 | 0.694 | no existe |
| random categorical 4096x1024 | **0.0769** | 0.0978 | 0.108 | no existe | 0.482 | no existe |
| norm batch_norm training | **1.56** | 1.63 | 2.11 | no existe | 5.37 | – |
| norm batch_norm inference | **1.06** | 1.08 | 1.13 | 1.08 | 1.18 | – |
| norm instance_norm | **1.57** | 1.57 | 2.11 | 2.61 | 4.83 | – |
| norm local_response 5 | 5.88 | 10.2 | 3.01 | **1.09** | 5.99 | – |
| pool max with indices 2x2 | 1.35 | 0.936 | no existe | **0.935** | 1.93 | – |
| pool max_unpool 2x2 | 3.75 | **2.02** | no existe | no existe | no existe | – |
| pool avg 3x3 stride 1 | 2.2 | 2.72 | **1.14** | 1.29 | 2.21 | – |
| pool max 5x5 stride 1 | 5.42 | 2.94 | **1.19** | 3.14 | 3.04 | – |
| pool adaptive avg 7x7 | 0.714 | 0.541 | 0.716 | **0.513** | 1.58 | – |
| pool L2 2x2 | 1.98 | 3.51 | **0.68** | no existe | 2.57 | – |
| pool max 1d 2 | 2.32 | 1.37 | 0.89 | **0.791** | 2.63 | – |
| move pixel_unshuffle | **1.08** | 2.15 | 1.12 | 1.09 | 2.17 | – |
| move unfold 3x3 | **1.43** | 1.71 | 22.9 | no existe | 18.4 | – |
| move fold 3x3 | **1.28** | 5.07 | no existe | no existe | 6.4 | – |
| resize bilinear half | 1.19 | 0.686 | 1.43 | **0.634** | 1.79 | – |
| resize bilinear antialias half | **1.19** | 1.22 | distinto | distinto | no existe | – |
| recurrent GRU 2x512 bidirectional | 17.9 | 7.54 | 9.19 | **6.46** | 313 | – |
| recurrent RNN 2x512 bidirectional | 8.43 | 6.55 | 7.36 | **5.46** | 104 | – |
| recurrent GRU 2x1024 bidirectional | 64.6 | – | **20** | 23.4 | 315 | – |
| recurrent LSTM 2x1024 bidirectional | 70.3 | – | 48.3 | **32.2** | 394 | – |
| recurrent LSTM 1x128 batch 1 | 0.248 | **0.204** | 0.524 | 0.623 | 23.3 | – |
| conv2d groups 32 3x3 16x256x56x56 | 2.04 | 0.959 | 2.02 | **0.958** | 2.63 | – |
| conv2d 5x5 8x64x128x128 | 2.43 | 1.49 | 1.78 | **1.47** | 2.02 | – |
| conv2d small 3x3 1x1x28x28 | **0.0121** | 0.0145 | 0.0211 | 0.0146 | 0.0446 | – |
| conv1d depthwise 31 8x512x3000 | 0.976 | **0.871** | 1.07 | 1.72 | 2.34 | – |
| conv1d transposed 16 stride 8 | 2.46 | **0.916** | 1.57 | 1.02 | 2.2 | – |
| conv2d deformable 3x3 4x64x64x64 | 0.525 | 0.331 | no existe | **0.194** | 0.406 | – |
| sample grid bilinear | 0.824 | **0.816** | 3.51 | 0.877 | 1.26 | – |
| sample grid nearest | 2.7 | **0.604** | 0.838 | 0.663 | no existe | – |
| sample grid bicubic | 11.2 | 7.27 | no existe | **5.85** | no existe | – |
| sample affine_grid 8x256x256 | 0.782 | **0.231** | no existe | no existe | no existe | – |
| sample roi_align 1000 boxes | 0.205 | 0.202 | no existe | **0.19** | no existe | – |
| sample nms 1000 boxes | **0.0772** | 0.148 | no existe | 0.217 | 0.103 | – |
| fft inverse 4096x1024 | **0.175** | 0.34 | 0.373 | no existe | 1.58 | 0.337 |
| fft real 4096x1024 | 0.051 | 0.0355 | 0.0648 | 0.0339 | 0.333 | **0.0318** |
| fft real inverse 4096x1024 | **0.0474** | – | 0.185 | no existe | 0.34 | 0.137 |
| fft complex 1024x1000 | 0.0324 | 0.023 | 0.0495 | no existe | 1.77 | **0.0194** |
| fft complex prime 64x1021 | 0.0243 | 0.0145 | 0.043 | no existe | 0.433 | **0.0133** |
| fft complex 1M points | 0.104 | 0.0508 | 0.0787 | no existe | 0.501 | **0.0481** |
| fft inverse STFT 8x30 s | **0.349** | 1.13 | 1.16 | no existe | 374 | 68 |
| einsum bij,bjk->bik | 0.217 | 0.181 | **0.147** | 0.237 | 0.301 | 0.348 |
| einsum bij,bij->b | **0.0438** | 0.0849 | 0.049 | 0.0926 | 1.14 | 0.109 |
| einsum bii->b | **0.0151** | 0.0164 | 0.0371 | 0.0196 | 0.0454 | 0.0195 |
| einsum bqhd,bkhd->bhqk | 0.355 | 0.338 | **0.282** | 0.686 | 0.39 | 0.406 |
| einsum i,j->ij | 0.17 | **0.168** | 0.191 | 0.522 | 0.234 | 0.235 |
| linalg cholesky 256 of 32 | **0.0363** | 0.0598 | 0.0673 | no existe | 0.0564 | 0.057 |
| linalg solve 256 of 32 | **0.0425** | 0.0747 | 0.112 | no existe | 0.205 | 0.0834 |
| linalg det 256 of 32 | **0.0411** | 0.0552 | 0.0723 | no existe | 4.13 | 0.124 |
| linalg qr 256 of 32 | 1.15 | 7.11 | **0.474** | no existe | 16.6 | 13.4 |
| linalg svd 256 of 32 | 6.41 | 0.938 | 0.915 | no existe | 18.1 | **0.901** |
| linalg trace | **0.0142** | 0.0169 | 0.199 | no existe | 0.0642 | 0.0152 |
| linalg cross 4M | **0.385** | 0.386 | 0.426 | no existe | 0.713 | 3.35 |
| distance cosine_similarity | 0.36 | 1.62 | **0.358** | no existe | 1.04 | – |
| distance pairwise L2 | **0.34** | 0.973 | 0.356 | no existe | 0.368 | – |
| attention masked 8x16 heads, 1024 | **4** | 5.65 | 5.85 | 5.35 | 18.6 | – |
| attention 1 token against 2048 | **0.0483** | 0.229 | 0.0551 | 0.224 | 0.0661 | – |
| matmul vector by matrix 4096 | **0.174** | 0.179 | 0.214 | 0.177 | 0.195 | 0.177 |
| matmul thin 4096x32x4096 | 0.174 | 0.169 | 0.201 | 0.174 | 0.215 | **0.166** |
| matmul long inner 32x65536x32 | 0.0572 | 0.0385 | 0.059 | **0.0366** | 0.692 | 0.053 |
| matmul i32 1024 | **0.172** | – | 1.99 | no existe | 0.304 | 0.353 |
| loss mse | **0.0429** | 0.114 | 0.0575 | no existe | 0.152 | – |
| loss l1 | **0.0427** | 0.175 | 0.0543 | no existe | 0.143 | – |
| loss huber | **0.0443** | 0.111 | 0.0536 | no existe | 0.152 | – |
| loss smooth_l1 | **0.047** | 0.112 | **0.047** | no existe | 0.146 | – |
| loss gaussian_nll | **0.145** | 0.567 | 0.159 | no existe | 0.197 | – |
| loss poisson_nll | 0.0471 | 0.307 | **0.0458** | no existe | 0.207 | – |
| loss bce | 0.0592 | 0.116 | **0.0585** | no existe | 0.158 | – |
| loss bce_with_logits | **0.0527** | 0.277 | 0.0546 | no existe | 0.15 | – |
| loss kl_div | **0.05** | 0.306 | 0.053 | no existe | 0.164 | – |
| loss cross_entropy | **0.0363** | 0.0385 | 0.0541 | 0.152 | 0.153 | – |
| loss cross_entropy smoothed | **0.0487** | 0.0635 | 0.059 | no existe | 0.354 | – |
| loss cross_entropy soft targets | **0.0756** | 0.183 | 0.122 | no existe | 0.222 | – |
| loss nll | **0.0111** | 0.015 | 0.0203 | 0.0246 | 0.0501 | – |
| loss hinge_embedding | **0.0479** | 0.432 | 0.0505 | no existe | 0.146 | – |
| loss soft_margin | **0.053** | 0.156 | 0.0538 | no existe | 0.155 | – |
| loss margin_ranking | **0.0212** | 0.0289 | 0.022 | no existe | 0.0415 | – |
| loss multi_margin | 0.0315 | **0.0273** | 0.0389 | no existe | 0.0798 | – |
| loss triplet_margin | **0.137** | 0.346 | 0.161 | no existe | 0.192 | – |
| loss cosine_embedding | 0.0662 | 0.241 | **0.0504** | no existe | 0.328 | – |
| loss CTC 16x500, 50 labels | **0.174** | 0.214 | 3.14 | no existe | 0.256 | – |
| grad loss mse | 0.203 | 0.251 | **0.122** | no existe | 0.309 | – |
| grad loss l1 | 0.203 | 0.229 | **0.121** | no existe | 0.313 | – |
| grad loss huber | 0.206 | 0.25 | **0.129** | no existe | 0.562 | – |
| grad loss smooth_l1 | 0.209 | 0.25 | **0.129** | no existe | 0.375 | – |
| grad loss gaussian_nll | 0.285 | 0.905 | **0.171** | no existe | 0.491 | – |
| grad loss poisson_nll | 0.205 | 0.664 | **0.129** | no existe | 0.382 | – |
| grad loss bce | 0.21 | 0.259 | **0.126** | no existe | 0.562 | – |
| grad loss bce_with_logits | 0.212 | 0.749 | **0.127** | no existe | 0.55 | – |
| grad loss kl_div | 0.207 | 0.442 | **0.048** | no existe | 0.311 | – |
| grad loss cross_entropy | **0.103** | 0.241 | 0.155 | no existe | 0.565 | – |
| grad loss cross_entropy smoothed | **0.103** | 0.286 | 0.15 | no existe | 0.889 | – |
| grad loss cross_entropy soft targets | 0.249 | 0.336 | **0.131** | no existe | 0.786 | – |
| grad loss nll | 0.0735 | 0.0548 | **0.0459** | no existe | 0.156 | – |
| grad loss hinge_embedding | 0.205 | 0.84 | **0.141** | no existe | 0.27 | – |
| grad loss soft_margin | 0.208 | 0.599 | **0.135** | no existe | 0.534 | – |
| grad loss margin_ranking | 0.0246 | 0.119 | **0.0184** | no existe | 0.0768 | – |
| grad loss multi_margin | 0.0852 | 0.0827 | **0.0548** | no existe | 0.455 | – |
| grad loss triplet_margin | **0.286** | 0.676 | 0.31 | no existe | 0.485 | – |
| grad loss cosine_embedding | 0.218 | 0.628 | **0.136** | no existe | 0.912 | – |
| grad loss CTC 16x500, 50 labels | **0.427** | 0.607 | 8.52 | no existe | 0.731 | – |
| grad loss CTC 16x500x32, 100 labels | **0.369** | – | 18.9 | no existe | 0.795 | – |
| grad loss CTC 1x1500x32, 200 labels | **1.01** | – | 38.1 | no existe | 2.63 | – |
| grad loss CTC 16x250x5000, 50 labels | **2.47** | – | 5.88 | no existe | 6.39 | – |
| grad loss RNN-T 8x200x512, 40 labels | **2.35** | – | no existe | no existe | 1.39e+04 | – |
| grad loss RNN-T 4x100x4096, 20 labels | **2.27** | – | no existe | no existe | 1.11e+03 | – |
| grad batch_norm | 0.125 | 0.566 | **0.0374** | no existe | 0.316 | – |
| grad avg_pool 2x2 | 0.0408 | 0.217 | **0.0298** | no existe | 0.158 | – |
| grad conv2d transposed 4x4 stride 2 | 0.606 | 0.294 | **0.191** | no existe | 0.973 | – |
| grad grid_sample | 0.338 | 0.3 | **0.114** | no existe | 0.645 | – |
| grad attention 4x8 heads, 512 | 1.56 | 1.59 | **1.11** | no existe | 11.5 | – |
| grad embedding | 0.311 | 0.583 | **0.212** | no existe | 0.357 | – |
| grad LSTM 1x128, 16x64 | 0.893 | **0.316** | 0.86 | no existe | 88.3 | – |
| grad GRU 1x128, 16x64 | 0.827 | **0.21** | 1.45 | no existe | 66.8 | – |
| optim SGD momentum 16.8M | **0.864** | 0.881 | 0.971 | no existe | 0.882 | – |
| optim Adam 16.8M | **1.21** | 1.26 | 1.31 | no existe | 1.25 | – |
| optim AdamW 16.8M | **1.21** | 1.25 | 1.28 | no existe | 1.3 | – |
| optim AdaGrad 16.8M | **0.864** | 1.89 | 0.926 | no existe | 0.897 | – |
| optim RMSprop 16.8M | **0.86** | 2.25 | 0.941 | no existe | 0.897 | – |
| optim Adafactor 16.8M | **1.17** | 2.85 | 1.29 | no existe | 3.49 | – |
| optim LAMB 16.8M | 2.92 | – | **2.03** | no existe | 2.54 | – |
| optim Adan 16.8M | 4.9 | – | 2.2 | no existe | **1.97** | – |
| optim Lion 16.8M | 1.18 | – | 0.935 | no existe | **0.889** | – |
| optim SGD momentum 100 of 256x256 | **0.371** | 0.406 | 0.555 | no existe | 1.78 | – |
| optim Adam 100 of 256x256 | **0.464** | 0.601 | 0.655 | no existe | 3.29 | – |
| optim AdamW 100 of 256x256 | **0.463** | 0.608 | 0.64 | no existe | 5.36 | – |
| optim AdaGrad 100 of 256x256 | **0.379** | 1.47 | 0.541 | no existe | 1.49 | – |
| optim RMSprop 100 of 256x256 | **0.378** | 0.903 | 0.569 | no existe | 1.83 | – |
| optim Adafactor 100 of 256x256 | 2.56 | 10.5 | **1.66** | no existe | 18.6 | – |
| optim Muon 100 of 256x256 | **7.03** | 13.4 | 11.9 | no existe | 70.1 | – |
| optim LAMB 100 of 256x256 | 4.55 | – | **1.46** | no existe | 10.8 | – |
| optim Adan 100 of 256x256 | 2.43 | – | **1.02** | no existe | 10 | – |
| optim Lion 100 of 256x256 | 0.868 | – | **0.533** | no existe | 1.87 | – |
| small 100 add 128x10 | **0.0695** | 0.333 | 1.19 | 0.249 | 0.0999 | – |
| small 100 mul scalar 128x10 | **0.0472** | 0.362 | 1.31 | 0.295 | 0.0925 | – |
| small 100 tanh 128x10 | **0.0465** | 0.318 | 1.38 | 0.349 | 0.115 | – |
| small 100 gelu 128x10 | **0.0523** | 0.326 | 1.37 | 0.355 | 0.402 | – |
| small 100 where 128x10 | 0.2 | 0.397 | 1.54 | 0.305 | **0.13** | – |
| small 100 softmax 128x10 | **0.184** | 0.325 | 1.42 | 0.357 | 2.99 | – |
| small 100 log_softmax 128x10 | 0.196 | 0.333 | 1.36 | **0.192** | 3.51 | – |
| small 100 layer_norm 128x10 | **0.235** | 0.736 | 1.53 | 0.272 | 4.28 | – |
| small 100 sum and add 128x10 | **0.334** | 0.725 | 1.51 | 0.468 | 1.4 | – |
| small 100 sum all and add 128x10 | **0.334** | 0.736 | 1.68 | 0.697 | 2.43 | – |
| small 100 max and add 128x10 | **0.334** | 0.727 | 1.56 | 1 | 1.43 | – |
| small 100 matmul 128x10 | **0.301** | 0.694 | 1.39 | 0.519 | 3.64 | – |
| small 100 index select 128x10 | **0.208** | 0.493 | 1.32 | 0.275 | 0.703 | – |
| small 100 concat and narrow 128x10 | **0.382** | 0.483 | 1.56 | 0.632 | 1.25 | – |
| small grad cross_entropy 128x10 | **0.0215** | 0.0617 | 0.0294 | no existe | 0.284 | – |
| small grad linear and gelu 128x10 | **0.0199** | 0.0757 | 0.0276 | no existe | 0.206 | – |
| small 100 Adam steps 128x10 | **0.201** | 1.96 | 2.01 | no existe | 1.11 | – |
| small 100 add 64x256 | **0.069** | 0.353 | 1.49 | 0.289 | 0.104 | – |
| small 100 mul scalar 64x256 | **0.0469** | 0.388 | 1.25 | 0.259 | 0.0941 | – |
| small 100 tanh 64x256 | **0.0454** | 0.326 | 1.38 | 0.316 | 0.128 | – |
| small 100 gelu 64x256 | **0.048** | 0.336 | 1.48 | 0.323 | 0.416 | – |
| small 100 where 64x256 | 0.2 | 0.396 | 1.57 | 0.268 | **0.129** | – |
| small 100 softmax 64x256 | **0.184** | 0.332 | 1.61 | 0.334 | 3.03 | – |
| small 100 log_softmax 64x256 | **0.192** | 0.334 | 1.53 | 0.338 | 3.63 | – |
| small 100 layer_norm 64x256 | **0.206** | 0.564 | 1.62 | 0.389 | 3.94 | – |
| small 100 sum and add 64x256 | **0.332** | 0.744 | 1.85 | 0.553 | 1.37 | – |
| small 100 sum all and add 64x256 | **0.507** | 0.727 | 1.65 | 0.667 | 1.7 | – |
| small 100 max and add 64x256 | **0.346** | 0.741 | 1.64 | 1.46 | 1.46 | – |
| small 100 matmul 64x256 | 0.826 | 0.704 | 1.67 | **0.621** | 3.54 | – |
| small 100 index select 64x256 | **0.211** | 0.493 | 1.41 | 0.339 | 0.709 | – |
| small 100 concat and narrow 64x256 | **0.384** | 0.489 | 1.41 | 0.639 | 0.92 | – |
| small grad cross_entropy 64x256 | **0.0216** | 0.0586 | 0.0286 | no existe | 0.285 | – |
| small grad linear and gelu 64x256 | **0.0213** | 0.0641 | 0.0293 | no existe | 0.201 | – |
| small 100 Adam steps 64x256 | **0.202** | 1.99 | 2.08 | no existe | 1.14 | – |
| grad linear 1024 | 6.97 | 4.74 | **2.93** | no existe | 9.71 | – |
| grad gelu | **0.347** | 0.827 | 0.411 | no existe | 1.22 | – |
| grad softmax | 1.2 | 2.9 | **0.382** | no existe | 3.78 | – |
| grad layer_norm | 3.36 | 2.39 | **0.388** | no existe | 4.82 | – |
| grad cross_entropy 2048x32000 | **2.2** | 4.28 | 4.57 | no existe | 11.4 | – |
| grad max_pool 2x2 | **0.519** | 0.654 | 0.855 | no existe | 1.23 | – |

## CPU

| Operación | forja | PyTorch | JAX | ONNX Runtime | SciPy/NumPy |
|---|---|---|---|---|---|
| elem add | **3.24** | 6.14 | 4.83 | 4.29 | – |
| elem mul | **3.19** | 6.11 | 4.73 | 4.24 | – |
| elem div | **3.22** | 6.16 | 4.79 | 4.25 | – |
| elem add broadcast row | **2.04** | 4.8 | 3.58 | 3.1 | – |
| elem add scalar | **2.05** | 4.77 | 3.64 | 3.07 | – |
| elem maximum | **3.18** | 6.23 | 4.83 | 4.21 | – |
| elem pow tensor | **3.3** | 7.46 | 11.2 | 9.97 | – |
| elem greater | **2.4** | 2.54 | 2.51 | 2.48 | – |
| elem where | **4.69** | 10.2 | 5.18 | 14.7 | – |
| elem masked_fill | **3.38** | 13.1 | 3.86 | 12.7 | – |
| elem clamp | **2.15** | 4.67 | 3.52 | 2.95 | – |
| elem exp | **2.05** | 5.06 | 3.66 | 3.03 | – |
| elem log | **2.02** | 5.07 | 4.39 | 3.14 | – |
| elem sqrt | **2.05** | 4.73 | 3.61 | 2.96 | – |
| elem reciprocal | **2.05** | 4.83 | 3.71 | 3.05 | – |
| elem sin | **2.02** | 5.31 | 5.24 | 23.9 | – |
| elem erf | **2.05** | 5.97 | 3.7 | 2.96 | – |
| elem powf 2.5 | **2.38** | 8.37 | 9.06 | 9.96 | – |
| act relu | **2.15** | 4.67 | 3.53 | 2.97 | – |
| act gelu | **2.07** | 4.73 | 4.84 | 2.97 | – |
| act gelu tanh | **2.03** | 5.41 | 4.38 | 2.96 | – |
| act silu | **2.03** | 4.79 | 4.46 | 2.96 | – |
| act sigmoid | **2.01** | 4.87 | 3.81 | 3.07 | – |
| act tanh | **2.03** | 6.03 | 4.28 | 3.05 | – |
| act softplus | **2.04** | 5.89 | 5.54 | 17.1 | – |
| act leaky_relu | **2.08** | 4.6 | 3.53 | 3.05 | – |
| act elu | **2.02** | 5.28 | 4.56 | 3.45 | – |
| act mish | **2.08** | 11.2 | 6.9 | 23.1 | – |
| act hard_swish | **2.09** | 4.72 | 3.64 | 7.46 | – |
| type f32 to f16 | **1.47** | 2.77 | 2.53 | 1.89 | – |
| type f16 to f32 | **1.51** | 4.06 | 3.12 | 2.34 | – |
| type f32 to i32 | **2.06** | 4.82 | 3.61 | 3.56 | – |
| reduce sum all | 0.761 | **0.637** | 0.878 | 1.73 | – |
| reduce sum last axis | 0.731 | **0.641** | 0.837 | 0.758 | – |
| reduce sum first axis | 1.1 | 1.5 | **1.05** | 1.86 | – |
| reduce mean middle axis | **0.845** | 1.55 | 1.1 | 6.7 | – |
| reduce max last axis | 0.813 | 0.752 | 0.936 | **0.743** | – |
| reduce argmax last axis | 0.863 | 1.35 | 5.74 | **0.828** | – |
| reduce var last axis | **0.741** | 10.2 | 0.954 | no existe | – |
| reduce prod last axis | 0.723 | **0.66** | 1.1 | 0.822 | – |
| reduce norm L2 last axis | 0.762 | **0.686** | 0.938 | 0.782 | – |
| reduce logsumexp last axis | **1.31** | 8.93 | 1.98 | 7.41 | – |
| scan cumsum last axis | **3** | 5.03 | 12.7 | 39.9 | – |
| scan cumsum 16.8M | **4.17** | – | 16.3 | 40.8 | – |
| norm softmax | **1.93** | 4.84 | 5.79 | 3.04 | – |
| norm log_softmax | **1.89** | 4.81 | 5.59 | 3.04 | – |
| norm layer_norm | **2.95** | 4.71 | 5.59 | 3 | – |
| norm rms_norm | **2.95** | 15.2 | 5.46 | 2.95 | – |
| move transpose | **4.68** | 17.8 | 7.05 | 5.98 | – |
| move concat | 6.56 | 10.1 | 7.14 | **6.46** | – |
| move pad | 4.64 | 7.13 | **3.8** | 3.9 | – |
| move roll | **3.22** | 5.11 | 5.2 | no existe | – |
| move flip | **3** | 4.82 | 3.92 | 4.89 | – |
| move triu | **2.46** | 4.16 | 3.52 | 3.99 | – |
| move repeat | **3.81** | 9.42 | 6.62 | 5.22 | – |
| index gather | 4.48 | 7.51 | 5.69 | **3.59** | – |
| index scatter_add | **9.35** | 16.4 | 67.9 | 27.7 | – |
| index scatter amax | **11.2** | 13.4 | 68.1 | 27.8 | – |
| index embedding | **2.93** | 4.75 | 4.2 | 3.14 | – |
| index nonzero | **5.48** | 16.8 | 113 | 133 | – |
| sort sort last axis | **8.17** | 100 | 142 | 77.7 | – |
| sort topk 50 | **2.93** | 19.7 | 138 | 12.5 | – |
| sort sort 4M | **15.1** | 318 | 496 | 467 | – |
| random normal | **1.69** | 43.3 | 61.2 | 107 | – |
| random seeded uniform | **1.68** | – | no existe | no existe | – |
| random seeded normal | **1.71** | – | no existe | no existe | – |
| random uniform | **1.67** | 38.5 | 59.9 | 47.8 | – |
| random bernoulli | **1.64** | 163 | 60.2 | 76.1 | – |
| matmul 1024 | 2.33 | 3.11 | **2.12** | 3.07 | 2.41 |
| act tanhshrink | **2.04** | 12.2 | 4.4 | no existe | – |
| norm softmax middle axis | **5.99** | 10 | 14.1 | 53.8 | – |
| index gather random | **14.6** | 22.3 | 17.6 | 18.7 | – |
| index scatter_add random | **9.7** | 29.9 | 85 | 33.7 | – |
| index scatter amax random | **14.5** | 42.2 | 84.8 | 31.5 | – |
| index gather_nd | 647 | 273 | 446 | **245** | – |
| move concat last axis | **6.31** | 10.4 | 13.4 | 6.71 | – |
| move flip last axis | **3.36** | 4.99 | 6.14 | 16.2 | – |
| move pad reflect | **3.09** | 4.96 | 19.8 | 3.61 | – |
| move pad edge | **3.03** | 4.87 | 19.7 | 3.5 | – |
| move pad circular | **3.12** | 5.14 | 20 | 3.59 | – |
| matmul f16 1024 | **2.82** | 3.26e+03 | – | no existe | – |
| matmul 2048 | 26.9 | 37 | **21.8** | 33.4 | 31.3 |
| matmul f16 2048 | **27.3** | 4.88e+04 | – | no existe | – |
| matmul 4096 | 209 | 281 | **188** | 312 | 272 |
| matmul linear 16x1024, 1024 to 4096 | **200** | 289 | 203 | 287 | 313 |
| matmul f16 linear 16x1024, 1024 to 4096 | **207** | – | – | no existe | – |
| matmul matrix by vector 4096 | 1.18 | 1.71 | 1.33 | 0.783 | **0.714** |
| matmul batch 4096 of 64 | 8.56 | 6.95 | 6.47 | **4.68** | 24.6 |
| matmul scores 8x16 heads, 1024 | 44.9 | 56.9 | 66 | **37.2** | 80.8 |
| attention 8x16 heads, 1024 | **56.2** | 72.9 | 227 | 296 | – |
| attention causal 8x16 heads, 1024 | **30.3** | 54.3 | 318 | 296 | – |
| matmul dot 16.8M | **1.79** | 1.8 | 2.01 | 19.7 | 2.45 |
| conv2d 3x3 2x320x64x64 | **8.92** | 21.2 | 23 | 66.9 | – |
| conv2d f16 3x3 2x320x64x64 | **11.5** | – | – | no existe | – |
| grad conv2d 3x3 2x320x64x64 | 62.4 | 76 | **53.2** | no existe | – |
| conv2d 3x3 1x512x128x128 | **42** | 114 | 129 | 191 | – |
| conv2d f16 3x3 1x512x128x128 | **44.2** | – | – | no existe | – |
| grad conv2d 3x3 1x512x128x128 | **351** | 364 | 434 | no existe | – |
| conv2d 3x3 stride 2 2x320x64x64 | 5.15 | **4.65** | 5.56 | 18 | – |
| conv2d f16 3x3 stride 2 2x320x64x64 | **7.12** | – | – | no existe | – |
| grad conv2d 3x3 stride 2 2x320x64x64 | 24.9 | **15.1** | 16.9 | no existe | – |
| conv2d 1x1 16x256x56x56 | **19.7** | 27.3 | 36.2 | 31.6 | – |
| conv2d f16 1x1 16x256x56x56 | **22.2** | – | – | no existe | – |
| grad conv2d 1x1 16x256x56x56 | **69.1** | 86.4 | 305 | no existe | – |
| conv2d 7x7 stride 2 32x3x224x224 | **11.3** | 17.7 | 20.9 | 14.7 | – |
| conv2d f16 7x7 stride 2 32x3x224x224 | **18** | – | – | no existe | – |
| grad conv2d 7x7 stride 2 32x3x224x224 | **51.1** | 99.7 | 252 | no existe | – |
| conv2d depthwise 7x7 16x384x56x56 | 19.5 | **17.7** | 1.38e+03 | 22 | – |
| conv2d f16 depthwise 7x7 16x384x56x56 | **24.7** | – | – | no existe | – |
| grad conv2d depthwise 7x7 16x384x56x56 | **64.3** | 166 | 5.07e+03 | no existe | – |
| conv2d dilated 3x3 8x256x64x64 | **41.7** | 54.7 | 62.2 | 164 | – |
| conv2d f16 dilated 3x3 8x256x64x64 | **42** | – | – | no existe | – |
| grad conv2d dilated 3x3 8x256x64x64 | 201 | 195 | **192** | no existe | – |
| conv1d 3 8x512x3000 | 76.3 | 62.4 | **62.3** | 150 | – |
| conv1d f16 3 8x512x3000 | **74.6** | – | – | no existe | – |
| grad conv1d 3 8x512x3000 | 213 | 201 | **123** | no existe | – |
| conv3d 3x3x3 1x64x32x64x64 | 67.1 | **48.8** | 91.4 | 75.3 | – |
| conv3d f16 3x3x3 1x64x32x64x64 | **68.4** | – | – | no existe | – |
| grad conv3d 3x3x3 1x64x32x64x64 | 245 | **158** | 256 | no existe | – |
| conv2d transposed 4x4 stride 2 | 47 | **28.6** | 44.9 | 61 | – |
| pool max 2x2 | **9.69** | 48.5 | 10.3 | 31.3 | – |
| pool max 3x3 stride 2 | **9.65** | 63.9 | 10.7 | 31.4 | – |
| pool avg 2x2 | **7.71** | 17.1 | 13.9 | 31.7 | – |
| pool global average | 6.31 | **3.55** | 6.01 | 24.2 | – |
| norm group_norm 32 | 15.1 | **14.8** | 36 | 140 | – |
| resize nearest x2 | 116 | 77.4 | 62.8 | **48.6** | – |
| resize bilinear x2 | 113 | 91.5 | 573 | **57.9** | – |
| resize bicubic x2 | **113** | 237 | no existe | 1.09e+04 | – |
| move pixel_shuffle | **14.1** | 30.3 | 14.4 | 140 | – |
| move permute NCHW to NHWC | **18.1** | 36.7 | 21.7 | 44 | – |
| recurrent LSTM 2x512 bidirectional | **182** | 215 | 338 | 267 | – |
| fft STFT 8x30 s | **4.93** | 12.4 | 8 | 672 | 22.5 |
| fft complex 4096x1024 | 3.85 | 2.73 | 3.01 | 58.3 | **2.7** |
| linalg cholesky 1024 | **1.48** | 2.4 | 7.31 | no existe | 2.94 |
| linalg solve 1024 | **3** | 4.7 | 8.23 | no existe | 10 |
| linalg lu 1024 | **3.5** | 4.67 | 20.1 | no existe | 19.3 |
| linalg qr 1024 | **10.4** | 25.3 | 53 | no existe | 49.9 |
| linalg svd 512 | **10.3** | 19.8 | 29.9 | no existe | 32.1 |
| linalg cholesky 256x64 | **0.334** | 1.64 | 0.611 | no existe | 2.91 |
| linalg solve 256x64 | **0.639** | 0.93 | 0.875 | no existe | 5.66 |
| linalg inverse 256x64 | 1.95 | 4.72 | 0.998 | **0.811** | 16.1 |
| linalg det 256x64 | 0.615 | **0.567** | 0.8 | 2.83 | 4.18 |
| linalg lu 256x64 | 1.4 | 1.31 | **0.718** | no existe | 5.19 |
| linalg qr 256x64 | 2.65 | 24.2 | **1.46** | no existe | 11.2 |
| linalg svd 256x64 | 31.4 | 104 | **11.1** | no existe | 89.7 |
| linalg cholesky 512 | **0.579** | 0.583 | 1.23 | no existe | 0.668 |
| linalg solve 512 | 0.98 | **0.711** | 1.39 | no existe | 2.37 |
| linalg inverse 512 | **1.62** | 1.71 | 3.14 | 8.5 | 3.33 |
| linalg det 512 | 0.874 | **0.668** | 0.895 | 3.2 | 2.18 |
| linalg lu 512 | 1.14 | **0.87** | 1.87 | no existe | 2.76 |
| linalg qr 512 | **2.34** | 3.92 | 6.47 | no existe | 7.31 |
| linalg inverse 1024 | **7.52** | 13.6 | 29.7 | 66.4 | 19 |
| linalg det 1024 | **3.02** | 3.6 | 7.24 | 24.2 | 9.92 |
| linalg svd 1024 | **46.4** | 115 | 241 | no existe | 230 |
| linalg cholesky 2048 | **7.92** | 14.8 | 50.4 | no existe | 9.12 |
| linalg solve 2048 | **13.8** | 28.2 | 68.4 | no existe | 50.2 |
| linalg inverse 2048 | **45.6** | 95.5 | 239 | 505 | 88.7 |
| linalg det 2048 | **13.3** | 22.4 | 59.7 | 168 | 43.6 |
| linalg lu 2048 | **16.4** | 31.2 | 114 | no existe | 78.6 |
| linalg qr 2048 | **59** | 128 | 343 | no existe | 242 |
| linalg svd 2048 | **236** | 534 | 1.48e+03 | no existe | 1.18e+03 |
| linalg cholesky 4096 | **51.7** | 141 | 508 | no existe | 74.7 |
| linalg solve 4096 | **124** | 173 | 486 | no existe | 251 |
| linalg inverse 4096 | **374** | 722 | 1.8e+03 | 4.15e+03 | 535 |
| linalg det 4096 | **125** | 150 | 459 | 1.31e+03 | 249 |
| linalg lu 4096 | **151** | 215 | 751 | no existe | 456 |
| linalg qr 4096 | **488** | 1.08e+03 | 2.82e+03 | no existe | 1.83e+03 |
| linalg svd 4096 | **4.79e+03** | – | 1.45e+04 | no existe | 8.9e+03 |
| trig cos | **3.2** | 5.49 | 5.3 | 22.3 | – |
| trig tan | **3.22** | 5.39 | 22.4 | 167 | – |
| trig asin | **4.09** | 5.42 | 4.43 | 13.3 | – |
| trig acos | **4.13** | 5.48 | 4.62 | 7.45 | – |
| trig atan | **3.19** | 8.4 | 4.35 | 10.9 | – |
| trig atan2 | **4.77** | 6.58 | 42.4 | no existe | – |
| trig sinh | **3.22** | 53 | 4.39 | 248 | – |
| trig cosh | **3.16** | 25.2 | 4.29 | 104 | – |
| trig asinh | **3.3** | 53.4 | 5.76 | 277 | – |
| trig acosh | **4.12** | 40.1 | 5.48 | 194 | – |
| trig atanh | **4.2** | 5.16 | 5.7 | 261 | – |
| trig hypot | **4.78** | 6.28 | 4.85 | no existe | – |
| math sub | **4.69** | 6.11 | 4.73 | 8.65 | – |
| math neg | **3.17** | 4.71 | 3.44 | 6.2 | – |
| math abs | **3.18** | 4.7 | 3.44 | 6.33 | – |
| math sign | **3.31** | 4.65 | 3.56 | 12 | – |
| math square | **3.18** | 4.68 | 3.53 | no existe | – |
| math erfc | **3.17** | 5.31 | 4.45 | no existe | – |
| math log1p | **4.06** | 4.95 | 4.41 | no existe | – |
| math expm1 | **3.16** | 5.2 | 4.3 | no existe | – |
| math floor | **3.19** | 4.74 | 3.53 | 6.07 | – |
| math ceil | **3.26** | 4.77 | 3.64 | 6.2 | – |
| math round | **3.23** | 4.7 | 3.77 | 5.58 | – |
| math trunc | **3.22** | 8.52 | 3.49 | no existe | – |
| math minimum | **4.63** | 6.27 | 4.81 | 7.6 | – |
| math fmod | **5.36** | 6.3 | 6.81 | 72.2 | – |
| math remainder | **5.42** | 6.33 | 6.74 | no existe | – |
| math div_trunc | 5.55 | 6.16 | **5.31** | no existe | – |
| math logaddexp | **4.67** | 6.46 | 6.1 | no existe | – |
| logic equal | **2.44** | 2.47 | 2.5 | 3.87 | – |
| logic less or equal scalar | **1.08** | 1.37 | 1.42 | 1.4 | – |
| logic is_nan | 1.35 | 1.32 | **1.24** | 2.36 | – |
| logic is_finite | 1.3 | 9.42 | **1.24** | no existe | – |
| logic is_close | 2.76 | 42.1 | **2.49** | no existe | – |
| logic any | **0.0101** | 1.05 | 0.535 | 3.75 | – |
| logic all | **0.0716** | 0.702 | 0.465 | 10.2 | – |
| logic all last axis | 0.0481 | 0.825 | 0.523 | **0.0465** | – |
| logic and | 0.915 | **0.567** | 0.807 | 0.826 | – |
| logic not | 0.316 | **0.224** | 0.332 | 0.743 | – |
| act celu | **3.21** | 5.13 | 4.66 | 5.75 | – |
| act selu | **3.15** | 5.17 | 4.45 | 5.44 | – |
| act prelu | **3.21** | 4.81 | 3.46 | 5.9 | – |
| act hard_shrink | **3.17** | 4.64 | 3.57 | 87.3 | – |
| act soft_shrink | **3.18** | 4.56 | 3.54 | 88.8 | – |
| act softsign | **3.17** | 15.7 | 3.7 | 4.46 | – |
| act log_sigmoid | **3.17** | 9.85 | 6.09 | no existe | – |
| act hard_sigmoid | **3.27** | 4.66 | 3.53 | 4.47 | – |
| act threshold | **3.2** | 4.57 | 3.56 | no existe | – |
| act glu | 2.05 | **1.94** | 3.15 | no existe | – |
| act softmin | 7.78 | 9.61 | **5.54** | no existe | – |
| act swiglu | 6.61 | 11 | **4.86** | no existe | – |
| int add | **3.7** | 6.33 | 4.86 | 6.91 | – |
| int add scalar | **2.38** | 4.88 | 3.61 | 4.8 | – |
| int mul | 6.6 | 6.25 | **4.86** | 6.96 | – |
| int div_trunc | 6.64 | 6.86 | **6.55** | 18.3 | – |
| int remainder | **6.54** | 6.86 | 6.56 | 28.8 | – |
| int maximum | 6.6 | 6.39 | **4.71** | 6.69 | – |
| int greater | 4.7 | 2.52 | **2.5** | 3.74 | – |
| int and | 6.62 | 6.41 | **4.81** | 7.82 | – |
| int or | 6.63 | 6.23 | **4.82** | 7.01 | – |
| int xor | 6.59 | 6.33 | **4.81** | 8.08 | – |
| int not | 4.17 | 4.89 | **3.63** | 4.84 | – |
| int shift left | 6.51 | 6.36 | **4.78** | 6.89 | – |
| int shift right | 6.46 | 6.38 | **4.82** | 6.67 | – |
| int to f32 | 4.08 | 5.06 | **3.71** | 4.96 | – |
| int to u8 | 2.24 | **1.19** | 1.39 | 2.19 | – |
| int sum last axis | 1.78 | **0.742** | 0.966 | 1.55 | – |
| int max last axis | 1.7 | **0.68** | 1.05 | 0.826 | – |
| int cumsum last axis | 6.42 | **5.1** | 14.1 | 8.88 | – |
| int sort last axis | 11.1 | 67.5 | **9.8** | 54.5 | – |
| f16 add | 2.87 | 3.23 | **2.53** | 24.6 | – |
| f16 mul | 2.98 | 3.07 | **2.77** | 24.9 | – |
| f16 add scalar | **1.56** | 2.39 | 2.2 | 16.5 | – |
| f16 exp | **1.7** | 2.5 | 2.55 | 16.6 | – |
| f16 gelu | **2.49** | 2.79 | 3.45 | 45 | – |
| f16 silu | **1.86** | 2.58 | 3.52 | 16.5 | – |
| f16 sum last axis | 0.493 | **0.229** | 4.36 | 7.12 | – |
| f16 softmax | **2.35** | 2.63 | 8.68 | 33.9 | – |
| f16 layer_norm | 2.29 | 2.51 | 10.9 | **1.6** | – |
| f16 rms_norm | 2.29 | 23.3 | 7.61 | **1.61** | – |
| f16 transpose | 17.2 | 9.3 | 3.67 | **3.19** | – |
| f16 concat | 26.3 | 5.19 | **3.71** | 4.6 | – |
| f16 to f32 | **2.89** | 4.07 | 3.06 | 3.48 | – |
| f16 from f32 | 2.94 | 3.02 | **2.47** | 3.07 | – |
| bf16 add | 2.96 | 3.14 | **2.66** | no existe | – |
| bf16 mul | 2.9 | 3.04 | **2.68** | no existe | – |
| bf16 add scalar | **1.65** | 2.53 | 1.91 | no existe | – |
| bf16 exp | **1.67** | 2.71 | 2.68 | no existe | – |
| bf16 gelu | **2.21** | 2.74 | 4.09 | no existe | – |
| bf16 silu | **1.94** | 2.82 | 4.29 | no existe | – |
| bf16 sum last axis | 0.563 | **0.208** | 0.322 | no existe | – |
| bf16 softmax | **2.51** | 2.75 | 3.4 | no existe | – |
| bf16 layer_norm | **2.4** | 2.45 | 2.9 | 7.22 | – |
| bf16 rms_norm | **2.46** | 23.6 | 3.3 | 3.55 | – |
| bf16 transpose | 17.2 | 9.52 | 3.51 | **3.46** | – |
| bf16 concat | 26.1 | 5.09 | **3.54** | 4.6 | – |
| bf16 to f32 | **2.88** | 4 | 2.98 | 3.3 | – |
| bf16 from f32 | 3.04 | 3.02 | **2.72** | 5.05 | – |
| bf16 matmul 1024 | 2.88 | 1.2 | **1.11** | no existe | – |
| bf16 matmul 2048 | 31.3 | 14.7 | **8.88** | no existe | – |
| bf16 conv2d 3x3 2x320x64x64 | 14.2 | **7.62** | 18.9 | no existe | – |
| reduce max all | 1.69 | **0.685** | 2.34 | 1.38 | – |
| reduce mean all | 1.67 | **0.68** | 0.885 | 1.72 | – |
| reduce min first axis | 2.16 | **1.48** | 2.11 | 1.6 | – |
| reduce argmin middle axis | **1.7** | 13.4 | 10.7 | 5.28 | – |
| reduce sum two axes | 2.07 | **0.657** | 0.864 | 0.709 | – |
| reduce max with indices | 1.68 | 1.19 | 5.7 | **1.12** | – |
| reduce nan_max | **1.69** | 7.94 | 9.32 | no existe | – |
| reduce norm L1 last axis | 1.71 | **0.711** | 0.948 | 0.797 | – |
| reduce norm L3 last axis | 1.63 | 9.02 | **0.901** | no existe | – |
| reduce median last axis | **6.28** | 29.6 | 114 | no existe | – |
| reduce logsumexp first axis | **2.95** | 11.6 | 4.23 | 11.3 | – |
| scan cumsum middle axis | 9.86 | 24 | 39.6 | **3.81** | – |
| scan cumprod last axis | 6.34 | **4.96** | 12.9 | no existe | – |
| scan cummax last axis | **11.1** | 20.8 | 19.8 | no existe | – |
| scan cummin first axis | **34.9** | 461 | 341 | no existe | – |
| scan logcumsumexp last axis | **31.3** | 52 | 437 | no existe | – |
| sort argsort last axis | **11.8** | 99.3 | 124 | 76.7 | – |
| sort sort descending middle axis | **32.3** | 303 | 161 | 329 | – |
| sort topk 5 | 2.3 | 2.8 | 28.3 | **1.87** | – |
| sort unique 4M | **7.99** | 25.7 | 99.6 | 251 | – |
| norm normalize L2 | 5.89 | 6.11 | **5.7** | 12.5 | – |
| reduce covariance | 128 | 87 | **55.1** | no existe | – |
| index select middle axis | 1.35 | 2.61 | 1.38 | **1.03** | – |
| index select last axis | **2.03** | 33.9 | 3.51 | 5.55 | – |
| index copy middle axis | **3.13** | 6.34 | 7.21 | 18.2 | – |
| index add middle axis | **3.85** | 7.44 | 12.1 | 20 | – |
| index scatter replace | **11** | 11.2 | 67.5 | 27.4 | – |
| index scatter replace random | **11.7** | 23.1 | 65.3 | 33.6 | – |
| index mask_select | **4.95** | 34 | 239 | 74.3 | – |
| index mask_scatter | 64.7 | **61.2** | 90.9 | no existe | – |
| index one_hot | **1.79** | 13 | 4.76 | 15.6 | – |
| index slice step 2 | **0.996** | 1.06 | 1.48 | 5.09 | – |
| index slice_assign | **3.34** | 5.5 | 7.95 | no existe | – |
| move narrow | **2.24** | 3.95 | 5 | 3.43 | – |
| move expand | 4.09 | 4.03 | 5.93 | **2.11** | – |
| move stack | 9.93 | 10.1 | 14.5 | **6.43** | – |
| move split | 0.873 | **0.845** | 1.15 | no existe | – |
| move tril | **2.66** | 4.08 | 6.36 | 4.27 | – |
| move diagonal | 0.0241 | 0.0252 | **0.0164** | no existe | – |
| make zeros | **1.26** | 8.64 | 4.76 | 2.08 | – |
| make full | 4.47 | 8.68 | 4.66 | **2.18** | – |
| make arange 16.8M | **1.69** | 3.65 | 4.67 | 2.18 | – |
| make eye 4096 | 1.67 | 3.42 | 4.86 | **0.919** | – |
| make tril_mask 4096 | **0.114** | 0.518 | 0.176 | no existe | – |
| make meshgrid 4096 | **1.18** | 3.26 | 4.38 | no existe | – |
| make from host memory | **2.81** | 3.39 | 17.7 | no existe | – |
| random dropout | **3.18** | 84.6 | 114 | 54.2 | – |
| random categorical 4096x1024 | **0.486** | 62.5 | 25.8 | 18.1 | – |
| norm batch_norm training | 22.2 | 24.4 | 36 | **20.3** | – |
| norm batch_norm inference | **10.1** | 14.4 | 13.4 | 18.3 | – |
| norm instance_norm | **10.2** | 23.9 | 36.9 | 22.5 | – |
| norm local_response 5 | 144 | 203 | **60.3** | 165 | – |
| pool max with indices 2x2 | 36 | 44.8 | no existe | **21.6** | – |
| pool max_unpool 2x2 | 61.4 | 35 | no existe | **24** | – |
| pool avg 3x3 stride 1 | **18.3** | 73.9 | 30.4 | 63.3 | – |
| pool max 5x5 stride 1 | **45.6** | 401 | 116 | 63.1 | – |
| pool adaptive avg 7x7 | 8.99 | **5.62** | 6.25 | 27.1 | – |
| pool L2 2x2 | 16.2 | 84.2 | **11.7** | 99.9 | – |
| pool max 1d 2 | 18.9 | 14.5 | 15.5 | **12.8** | – |
| move pixel_unshuffle | **11.1** | 32.1 | 17.2 | 30.2 | – |
| move unfold 3x3 | **20.6** | 29.7 | 150 | no existe | – |
| move fold 3x3 | **10.8** | 11.3 | no existe | 17.8 | – |
| resize bilinear half | 25.6 | **9.5** | 68.3 | 9.5 | – |
| resize bilinear antialias half | 41.9 | 26.3 | distinto | **12** | – |
| recurrent GRU 2x512 bidirectional | **125** | 315 | 282 | 224 | – |
| recurrent RNN 2x512 bidirectional | **55.3** | 106 | 71.1 | 251 | – |
| recurrent GRU 2x1024 bidirectional | **502** | – | 885 | 875 | – |
| recurrent LSTM 2x1024 bidirectional | **624** | – | 1.09e+03 | 1.54e+03 | – |
| recurrent LSTM 1x128 batch 1 | 1.04 | 0.437 | 3.22 | **0.365** | – |
| conv2d groups 32 3x3 16x256x56x56 | 8.54 | 12.9 | 27.7 | **4.63** | – |
| conv2d 5x5 8x64x128x128 | **44.5** | 44.7 | 50.6 | 151 | – |
| conv2d small 3x3 1x1x28x28 | **0.0064** | 0.0215 | 0.0306 | 0.0177 | – |
| conv1d depthwise 31 8x512x3000 | 6.56 | 19.4 | 146 | **5.13** | – |
| conv1d transposed 16 stride 8 | 31.1 | **26.4** | 35.5 | 49.4 | – |
| conv2d deformable 3x3 4x64x64x64 | 10.3 | 110 | no existe | **4.45** | – |
| sample grid bilinear | **11.2** | 30.5 | 15.3 | 20.9 | – |
| sample grid nearest | 37.7 | **16.5** | 19.2 | 22 | – |
| sample grid bicubic | 383 | **109** | no existe | 170 | – |
| sample affine_grid 8x256x256 | 1.21 | 0.284 | no existe | **0.131** | – |
| sample roi_align 1000 boxes | **5.7** | 19.2 | no existe | 8.02 | – |
| sample nms 1000 boxes | **0.0937** | 1.09 | no existe | 0.778 | – |
| fft inverse 4096x1024 | **2.12** | 2.75 | 2.6 | 65 | 2.61 |
| fft real 4096x1024 | 0.817 | **0.558** | 0.564 | 54.3 | 0.708 |
| fft real inverse 4096x1024 | 0.858 | – | 0.795 | no existe | **0.59** |
| fft complex 1024x1000 | 0.288 | 0.241 | **0.17** | 66.9 | 0.255 |
| fft complex prime 64x1021 | 0.21 | **0.0941** | 0.119 | 3.63 | 0.102 |
| fft complex 1M points | 1.26 | **0.837** | 9.27 | 123 | 7.69 |
| fft inverse STFT 8x30 s | **3.29** | 11.8 | 22.2 | no existe | 56.9 |
| einsum bij,bjk->bik | 3.41 | 3.37 | **2.42** | 7.07 | 4.2 |
| einsum bij,bij->b | **0.295** | 1.3 | 0.95 | 4.97 | 0.591 |
| einsum bii->b | **0.0188** | 0.0296 | 0.49 | 0.0281 | 0.0218 |
| einsum bqhd,bkhd->bhqk | **4.61** | 8.14 | 7.82 | 13.8 | 16.8 |
| einsum i,j->ij | 3.38 | 3.33 | **2.32** | 8.77 | 3.13 |
| linalg cholesky 256 of 32 | **0.115** | 0.422 | 0.302 | no existe | 0.372 |
| linalg solve 256 of 32 | **0.229** | 0.303 | 0.375 | no existe | 2.19 |
| linalg det 256 of 32 | **0.199** | 0.226 | 0.286 | 1.06 | 1.25 |
| linalg qr 256 of 32 | 0.607 | 2.75 | **0.381** | no existe | 3.13 |
| linalg svd 256 of 32 | 6.17 | 29.8 | **1.75** | no existe | 16 |
| linalg trace | 0.0167 | 0.0208 | 4.8 | no existe | **0.0138** |
| linalg cross 4M | 13.6 | 5.22 | **4.4** | no existe | 38.9 |
| distance cosine_similarity | 3.95 | 19.6 | **2.17** | no existe | – |
| distance pairwise L2 | 3.76 | 12.3 | **2.07** | no existe | – |
| attention masked 8x16 heads, 1024 | **49.2** | 73.4 | 188 | 298 | – |
| attention 1 token against 2048 | 0.0713 | **0.066** | 1.25 | 1.88 | – |
| matmul vector by matrix 4096 | 1.57 | 1.76 | 1.45 | 2.38 | **1.24** |
| matmul thin 4096x32x4096 | 4.91 | 7.79 | 5.64 | **4.7** | 7.02 |
| matmul long inner 32x65536x32 | 1.03 | 0.63 | 1.54 | **0.608** | 1.68 |
| matmul i32 1024 | 2.76 | 51.1 | **2.75** | 113 | 3.38e+03 |
| loss mse | **0.174** | 0.569 | 0.348 | no existe | – |
| loss l1 | **0.174** | 1.37 | 0.29 | no existe | – |
| loss huber | **0.165** | 0.613 | 0.409 | no existe | – |
| loss smooth_l1 | **0.151** | 0.594 | 0.364 | no existe | – |
| loss gaussian_nll | 0.668 | 9.88 | **0.661** | no existe | – |
| loss poisson_nll | **0.212** | 2.65 | 0.334 | no existe | – |
| loss bce | 0.571 | 7.11 | **0.562** | no existe | – |
| loss bce_with_logits | **0.571** | 5.54 | 5.18 | no existe | – |
| loss kl_div | **0.345** | 3.28 | 1.4 | no existe | – |
| loss cross_entropy | **0.248** | 0.474 | 0.602 | 2.93 | – |
| loss cross_entropy smoothed | **0.322** | 0.572 | 0.792 | no existe | – |
| loss cross_entropy soft targets | 1.1 | 1.31 | **0.369** | no existe | – |
| loss nll | 0.0323 | 0.0165 | **0.0079** | 0.0142 | – |
| loss hinge_embedding | **0.198** | 8.55 | 0.973 | no existe | – |
| loss soft_margin | **0.693** | 4.84 | 1.34 | no existe | – |
| loss margin_ranking | **0.002** | 0.0142 | 0.0058 | no existe | – |
| loss multi_margin | **0.0722** | 10 | 1.08 | no existe | – |
| loss triplet_margin | **0.577** | 2.67 | 3.15 | no existe | – |
| loss cosine_embedding | 0.613 | 1.14 | **0.434** | no existe | – |
| loss CTC 16x500, 50 labels | 2.93 | **1.82** | 2.91 | no existe | – |
| grad loss mse | 1.6 | 1.44 | **0.724** | no existe | – |
| grad loss l1 | 1.51 | 4.26 | **0.72** | no existe | – |
| grad loss huber | 1.51 | 1.57 | **0.705** | no existe | – |
| grad loss smooth_l1 | 1.47 | 1.91 | **0.698** | no existe | – |
| grad loss gaussian_nll | 2.69 | 29.9 | **1.15** | no existe | – |
| grad loss poisson_nll | 1.78 | 14.7 | **0.841** | no existe | – |
| grad loss bce | 1.85 | 10.6 | **0.841** | no existe | – |
| grad loss bce_with_logits | 1.81 | 10.3 | **0.842** | no existe | – |
| grad loss kl_div | 1.34 | 5.08 | **0.341** | no existe | – |
| grad loss cross_entropy | **1.08** | 2.28 | 1.56 | no existe | – |
| grad loss cross_entropy smoothed | **0.999** | 10.4 | 1.51 | no existe | – |
| grad loss cross_entropy soft targets | 2.44 | 3.5 | **0.97** | no existe | – |
| grad loss nll | 0.121 | **0.0547** | 0.112 | no existe | – |
| grad loss hinge_embedding | 1.78 | 25.3 | **0.7** | no existe | – |
| grad loss soft_margin | 1.73 | 16.2 | **0.775** | no existe | – |
| grad loss margin_ranking | **0.0033** | 0.0382 | 0.0047 | no existe | – |
| grad loss multi_margin | **0.589** | 21.7 | 0.713 | no existe | – |
| grad loss triplet_margin | **2.39** | 23.4 | 3.69 | no existe | – |
| grad loss cosine_embedding | **1.83** | 6.39 | 6.65 | no existe | – |
| grad loss CTC 16x500, 50 labels | **4.04** | 5.07 | 6.63 | no existe | – |
| grad loss CTC 16x500x32, 100 labels | **6.45** | – | 13.9 | no existe | – |
| grad loss CTC 1x1500x32, 200 labels | 7.93 | – | **3.68** | no existe | – |
| grad loss CTC 16x250x5000, 50 labels | 64.3 | – | **45.9** | no existe | – |
| grad loss RNN-T 8x200x512, 40 labels | **77.5** | – | no existe | no existe | – |
| grad loss RNN-T 4x100x4096, 20 labels | **74.9** | – | no existe | no existe | – |
| grad batch_norm | 2.08 | **0.675** | 0.743 | no existe | – |
| grad avg_pool 2x2 | 0.274 | 0.644 | **0.208** | no existe | – |
| grad conv2d transposed 4x4 stride 2 | 21 | **4.49** | 68.9 | no existe | – |
| grad grid_sample | 7.27 | **3.06** | 25.9 | no existe | – |
| grad attention 4x8 heads, 512 | **19.3** | 23.3 | 20.5 | no existe | – |
| grad embedding | 4.55 | 4.65 | **3.29** | no existe | – |
| grad LSTM 1x128, 16x64 | 3.71 | **2.33** | 8.02 | no existe | – |
| grad GRU 1x128, 16x64 | **3.58** | 10 | 5.81 | no existe | – |
| optim SGD momentum 16.8M | **5.31** | 5.35 | 6.35 | no existe | – |
| optim Adam 16.8M | 9.62 | **7.71** | 10.6 | no existe | – |
| optim AdamW 16.8M | **7.73** | 7.76 | 10.7 | no existe | – |
| optim AdaGrad 16.8M | **5.33** | 7.59 | 7.24 | no existe | – |
| optim RMSprop 16.8M | **5.4** | 17.3 | 7.27 | no existe | – |
| optim Adafactor 16.8M | **8.83** | 21 | 19.1 | no existe | – |
| optim LAMB 16.8M | 54.2 | – | **27.5** | no existe | – |
| optim Adan 16.8M | 138 | – | **19.5** | no existe | – |
| optim Lion 16.8M | 33.3 | – | **7.25** | no existe | – |
| optim SGD momentum 100 of 256x256 | 2.16 | **2.12** | 2.27 | no existe | – |
| optim Adam 100 of 256x256 | **3.2** | 3.28 | 3.92 | no existe | – |
| optim AdamW 100 of 256x256 | **3.09** | 3.26 | 3.87 | no existe | – |
| optim AdaGrad 100 of 256x256 | 2.35 | **2.32** | 3.01 | no existe | – |
| optim RMSprop 100 of 256x256 | **2.35** | 5.43 | 3.01 | no existe | – |
| optim Adafactor 100 of 256x256 | 9.02 | 8.58 | **6.66** | no existe | – |
| optim Muon 100 of 256x256 | 99.6 | **86** | 176 | no existe | – |
| optim LAMB 100 of 256x256 | 33.9 | – | **14.9** | no existe | – |
| optim Adan 100 of 256x256 | 40.6 | – | **7.27** | no existe | – |
| optim Lion 100 of 256x256 | 17.3 | – | **2.83** | no existe | – |
| small 100 add 128x10 | **0.0445** | 0.0906 | 0.431 | 0.0518 | – |
| small 100 mul scalar 128x10 | **0.0272** | 0.17 | 0.446 | 0.0393 | – |
| small 100 tanh 128x10 | 0.106 | 0.337 | 0.33 | **0.05** | – |
| small 100 gelu 128x10 | 0.248 | 0.605 | 0.943 | **0.194** | – |
| small 100 where 128x10 | **0.0955** | 0.169 | 0.434 | 0.198 | – |
| small 100 softmax 128x10 | **0.209** | 0.502 | 0.65 | 0.454 | – |
| small 100 log_softmax 128x10 | **0.432** | 0.435 | 0.543 | 0.468 | – |
| small 100 layer_norm 128x10 | **0.323** | 0.461 | 0.468 | 1.12 | – |
| small 100 sum and add 128x10 | **0.243** | 0.246 | 0.498 | 0.52 | – |
| small 100 sum all and add 128x10 | **0.0901** | 0.18 | 0.483 | 0.155 | – |
| small 100 max and add 128x10 | **0.228** | 0.323 | 0.455 | 0.281 | – |
| small 100 matmul 128x10 | 0.157 | 0.661 | 0.417 | **0.123** | – |
| small 100 index select 128x10 | **0.111** | 0.162 | 0.501 | 0.136 | – |
| small 100 concat and narrow 128x10 | **0.0671** | 0.184 | 0.385 | 0.195 | – |
| small grad cross_entropy 128x10 | 0.0218 | 0.0377 | **0.0125** | no existe | – |
| small grad linear and gelu 128x10 | **0.0088** | 0.0586 | 0.0223 | no existe | – |
| small 100 Adam steps 128x10 | **0.0999** | 1.73 | 0.636 | no existe | – |
| small 100 add 64x256 | 0.243 | **0.224** | 0.399 | 0.245 | – |
| small 100 mul scalar 64x256 | **0.158** | 0.312 | 0.338 | 0.28 | – |
| small 100 tanh 64x256 | 1.12 | 0.914 | 0.706 | **0.591** | – |
| small 100 gelu 64x256 | 2.05 | **0.828** | 1.61 | 1.1 | – |
| small 100 where 64x256 | 0.6 | 1.24 | **0.395** | 0.9 | – |
| small 100 softmax 64x256 | 0.72 | **0.443** | 0.98 | 0.596 | – |
| small 100 log_softmax 64x256 | 0.919 | **0.402** | 0.899 | 0.753 | – |
| small 100 layer_norm 64x256 | 0.675 | **0.512** | 0.708 | 1.17 | – |
| small 100 sum and add 64x256 | 0.377 | **0.374** | 0.468 | 1.08 | – |
| small 100 sum all and add 64x256 | 0.368 | **0.339** | 0.458 | 0.476 | – |
| small 100 max and add 64x256 | 0.741 | **0.432** | 0.549 | 0.953 | – |
| small 100 matmul 64x256 | 2.98 | 2.98 | 7.49 | **2.07** | – |
| small 100 index select 64x256 | 0.249 | 0.337 | 0.408 | **0.212** | – |
| small 100 concat and narrow 64x256 | **0.42** | 0.531 | 0.443 | 0.5 | – |
| small grad cross_entropy 64x256 | 0.0323 | 0.051 | **0.0166** | no existe | – |
| small grad linear and gelu 64x256 | 0.176 | **0.152** | 0.174 | no existe | – |
| small 100 Adam steps 64x256 | **0.747** | 2.92 | 0.984 | no existe | – |
| grad linear 1024 | 214 | 259 | **108** | no existe | – |
| grad gelu | 10.6 | 16 | **7.17** | no existe | – |
| grad softmax | 26.5 | 32.1 | **6.83** | no existe | – |
| grad layer_norm | 89.2 | **32.9** | distinto | no existe | – |
| grad cross_entropy 2048x32000 | **23.5** | 91.8 | 125 | no existe | – |
| grad max_pool 2x2 | **7.22** | 15 | 50.6 | no existe | – |
| f64 add | 9.31 | 12.6 | 9.44 | **8.98** | – |
| f64 add scalar | 6.94 | 9.86 | 7.07 | **6.45** | – |
| f64 exp | 8.9 | 10.2 | 8.84 | **6.79** | – |
| f64 gelu | 41.2 | 13 | **11.7** | no existe | – |
| f64 layer_norm | 39.7 | 9.64 | 12.2 | **7.39** | – |
| f64 concat | **9.27** | 19.2 | 12.8 | 13.4 | – |
| f64 from f32 | **5.68** | 8.24 | 5.93 | 5.94 | – |
| f64 matmul 1024 | 8.38 | 7.02 | **4.57** | 7.29 | – |
| f64 conv2d 3x3 2x320x64x64 | 76.4 | 178 | **43.6** | no existe | – |
| f64 mul | 9.13 | 12.5 | 9.71 | **8.99** | – |
| f64 silu | 16.9 | **9.46** | 10.5 | 31.3 | – |
| f64 sum last axis | 2.06 | **1.73** | 1.99 | 1.77 | – |
| f64 softmax | 26.3 | **9.7** | 13.6 | 89.6 | – |
| f64 rms_norm | 22.2 | 31.1 | 13.2 | **6.45** | – |
| f64 transpose | 16.6 | 27.8 | **14** | 116 | – |
| f64 to f32 | **4.27** | 6.26 | 5.19 | 5.01 | – |
| f64 matmul 2048 | 55 | 67 | **50.8** | 97.6 | – |
