# forja frente a PyTorch y Burn

Diciembre de 2026: PyTorch 2.16.0 y Burn 0.22.1. forja es mucho más pequeña que las dos; esta tabla dice qué falta.

- ✅ incluido
- 🟡 parcial o sin probar en ese hardware
- ❌ no está

## Hardware

| | forja | PyTorch | Burn |
|---|---|---|---|
| CPU | ✅ | ✅ | ✅ |
| CUDA | ✅ | ✅ | ✅ |
| ROCm / HIP | ✅ | ✅ | ✅ |
| Metal | 🟡 sin probar | ✅ MPS | ✅ |
| Vulkan | ✅ | 🟡 solo inferencia, con ExecuTorch | ✅ |
| OpenCL | ✅ | ❌ | ❌ |
| GPU Intel | 🟡 sin probar | ✅ XPU | ✅ Vulkan |
| Navegador (WebGPU) | ❌ | 🟡 experimental, con ExecuTorch | ✅ |
| NPU AMD | ✅ solo productos de matrices | ❌ | ❌ |
| NPU Intel | 🟡 sin probar | 🟡 solo inferencia, con ExecuTorch | ❌ |
| NPU Apple | 🟡 nunca ejecutado | 🟡 solo inferencia, con ExecuTorch | ❌ |
| NPU Qualcomm | 🟡 solo en emulador | 🟡 solo inferencia, con ExecuTorch | ❌ |
| Compila sin SDK ni C++ | ✅ | ❌ | 🟡 según el backend |

ExecuTorch es un proyecto aparte de PyTorch para ejecutar modelos ya entrenados. ❌ significa que no aparece en la documentación oficial; puede haber extensiones de terceros.

## Funciones

| | forja | PyTorch | Burn |
|---|---|---|---|
| Autograd | ✅ | ✅ | ✅ |
| Segundas derivadas | ❌ | ✅ | No comprobado |
| Tipos de datos | 🟡 solo `f32` | ✅ | ✅ |
| Cuantización | ❌ | ✅ | ✅ |
| Compilación o fusión de operaciones | ❌ | ✅ | ✅ |
| Varias GPU | ❌ | ✅ | ✅ |
| Importar ONNX | ❌ | ❌ solo exporta | ✅ |
| safetensors | ✅ | ✅ con su librería | ✅ |
| Cargar `.pt` | ❌ | ✅ | ✅ |
| Carga de datos y métricas | ❌ | ✅ | ✅ |

## Capas y optimizadores

| | forja | PyTorch | Burn |
|---|---|---|---|
| Lineal, embedding, dropout | ✅ | ✅ | ✅ |
| Convolución | 🟡 2D, sin grupos ni dilatación | ✅ | ✅ |
| Pooling | 🟡 máximo 2D | ✅ | ✅ |
| Normalización | 🟡 LayerNorm | ✅ | ✅ |
| Atención y transformer | 🟡 autoatención, sin caché KV | ✅ | ✅ |
| Recurrentes (LSTM, GRU) | ❌ | ✅ | ✅ |
| Funciones de pérdida | 2 | más de 20 | más de 10 |
| Optimizadores | 2: SGD, AdamW | 15 | 11 |

## Tiempos

Mejor de 7 medidas, en milisegundos. Menos es mejor. Ryzen Zen 5 de 10 núcleos y RTX 5060 Ti.

| Operación | forja CPU | PyTorch CPU | forja CUDA | PyTorch CUDA | forja Vulkan |
|---|---|---|---|---|---|
| Matrices 2048x2048 | **20** | 26 | 3,3 | **1,05** | 4,3 |
| conv2d, 64 filtros 3x3 | **2,1** | 2,5 | 1,7 | **0,16** | 1,8 |
| softmax 64x256x256 | 0,45 | **0,34** | 0,28 | **0,02** | 0,86 |
| Suma de 4 millones | 0,85 | **0,24** | 0,09 | **0,02** | 0,17 |

**PyTorch gana en casi todo.** En CUDA es entre 3 y 14 veces más rápido. forja solo gana en CPU, en productos de matrices y en conv2d. Eso es la pasada hacia delante: entrenando MNIST en CPU casi no se nota, porque los gradientes de conv2d siguen copiando todas las ventanas. Los tiempos de Burn no se han medido.

### Entre dispositivos, con forja

| | CPU | CUDA | OpenCL | Vulkan (RTX) | HIP (Radeon) | Vulkan (Radeon) | NPU AMD |
|---|---|---|---|---|---|---|---|
| Matrices 1024x1024 (ms) | 2,6 | 0,51 | 0,50 | 0,69 | 1,3 | 2,3 | 1,9 |
| Matrices 2048x2048 (ms) | 20 | 3,3 | 3,3 | 4,3 | 9,5 | 14 | 17-19 |
| MNIST, 1 época (s) | 5,5 | 0,7 | 0,7 | 0,8 | 2,9 | 2,5 | 5,6 |

Las 7 llegan al 98 % de acierto en MNIST.

## Fuentes

- PyTorch: paquete 2.16.0 instalado y [backends de ExecuTorch](https://docs.pytorch.org/executorch/main/backends-overview.html).
- Burn: README y código de los crates `burn`, `burn-nn` y `burn-optim` 0.22.1.
