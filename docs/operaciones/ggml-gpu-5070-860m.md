# Cuantizados de Forja frente a GGML en GPU

Medición del 29 de diciembre de 2026 en Windows, con llama.cpp b13548 y Forja en modo release. En cada prueba se comprobó el nombre físico de la tarjeta en ambas bibliotecas. La RTX 5070 es la versión para portátil.

Se compara el tiempo de Forja dividido por el de GGML. **Menos de 1 favorece a Forja**. La última columna resume la media geométrica de los cocientes por formato. Los empates se cuentan con los milisegundos publicados a tres decimales.

| GPU | API | Filas | Gana Forja | Empate | Gana GGML | Forja / GGML |
|---|---|---:|---:|---:|---:|---:|
| RTX 5070 Laptop | CUDA | 1 | 0 | 0 | 22 | 1.95× |
| RTX 5070 Laptop | CUDA | 16 | 2 | 0 | 20 | 1.59× |
| RTX 5070 Laptop | CUDA | 256 | 0 | 0 | 21 | 2.30× |
| RTX 5070 Laptop | Vulkan | 1 | 1 | 0 | 21 | 1.38× |
| RTX 5070 Laptop | Vulkan | 16 | 0 | 0 | 22 | 3.06× |
| RTX 5070 Laptop | Vulkan | 256 | 0 | 0 | 22 | 10.24× |
| Radeon 860M | Vulkan | 1 | 1 | 0 | 21 | 1.31× |
| Radeon 860M | Vulkan | 16 | 0 | 0 | 22 | 2.73× |
| Radeon 860M | Vulkan | 256 | 0 | 0 | 22 | 6.29× |

Se encadenaron ocho capas con los mismos pesos de 4096 × 4096 ya cuantizados. Se alternaron cuatro rondas por biblioteca y se sincronizó cada cadena. Se muestran las medianas de milisegundos por capa en orden Forja / GGML y su cociente. Se usaron ocho hilos de CPU y la configuración de precisión predeterminada de cada biblioteca. Los tiempos incluyen el coste de enviar trabajo a la GPU. No se aisló el equipo de otras tareas.

La diferencia se mide a la salida de la cadena como el máximo error absoluto dividido por el máximo valor absoluto de GGML. Se excluyen de la comparación los resultados que superan el 5 %, según el criterio de scripts/ops_ggml.py. No se mide la velocidad de generación de un modelo completo.

## RTX 5070 Laptop con CUDA

| Formato | 1 fila | 16 filas | 256 filas | Diferencia máxima |
|---|---:|---:|---:|---:|
| Q8_0 | 0.070 / 0.060 (1.17×) | 0.076 / 0.074 (1.03×) | 0.464 / 0.257 (1.81×) | 2e-02 |
| Q4_0 | 0.046 / 0.030 (1.53×) | 0.068 / 0.040 (1.70×) | 0.321 / 0.159 (2.02×) | 2e-02 |
| Q4_1 | 0.048 / 0.035 (1.37×) | 0.068 / 0.043 (1.58×) | 0.356 / 0.172 (2.07×) | 2e-02 |
| Q5_0 | 0.060 / 0.039 (1.54×) | 0.080 / 0.057 (1.40×) | 0.378 / 0.175 (2.16×) | 2e-02 |
| Q5_1 | 0.065 / 0.052 (1.25×) | 0.116 / 0.061 (1.90×) | 0.544 / 0.248 (2.19×) | 2e-02 |
| Q4K | 0.043 / 0.032 (1.34×) | 0.052 / 0.036 (1.44×) | 0.338 / 0.190 (1.78×) | 2e-02 |
| Q5K | 0.050 / 0.041 (1.22×) | 0.072 / 0.050 (1.44×) | 0.380 / 0.184 (2.07×) | 1e-02 |
| Q6K | 0.049 / 0.042 (1.17×) | 0.067 / 0.050 (1.34×) | 0.512 / 0.222 (2.31×) | 1e-02 |
| Q2K | 0.042 / 0.020 (2.10×) | 0.078 / 0.043 (1.81×) | 0.778 / 0.161 (4.83×) | 3e-02 |
| Q3K | 0.057 / 0.028 (2.04×) | 0.090 / 0.035 (2.57×) | 0.536 / 0.175 (3.06×) | 2e-02 |
| IQ4_NL | 0.053 / 0.034 (1.56×) | 0.070 / 0.043 (1.63×) | 0.377 / 0.159 (2.37×) | 2e-02 |
| IQ4_XS | 0.060 / 0.031 (1.94×) | 0.084 / 0.035 (2.40×) | 0.630 / 0.170 (3.71×) | 1e-02 |
| MXFP4 | 0.055 / 0.029 (1.90×) | 0.074 / 0.036 (2.06×) | Fuera de tolerancia | 3e-01 |
| TQ1_0 | 0.048 / 0.014 (3.43×) | 0.062 / 0.090 (0.69×) | 0.448 / 0.296 (1.51×) | 2e-02 |
| TQ2_0 | 0.029 / 0.014 (2.07×) | 0.055 / 0.038 (1.45×) | 0.329 / 0.176 (1.87×) | 2e-02 |
| IQ1_S | 0.042 / 0.012 (3.50×) | 0.069 / 0.033 (2.09×) | 0.364 / 0.188 (1.94×) | 2e-02 |
| IQ1_M | 0.056 / 0.014 (4.00×) | 0.100 / 0.274 (0.36×) | 0.670 / 0.437 (1.53×) | 1e-02 |
| IQ2_XXS | 0.068 / 0.029 (2.34×) | 0.083 / 0.037 (2.24×) | 0.390 / 0.166 (2.35×) | 2e-02 |
| IQ2_XS | 0.063 / 0.020 (3.15×) | 0.089 / 0.045 (1.98×) | 0.513 / 0.171 (3.00×) | 2e-02 |
| IQ2_S | 0.057 / 0.021 (2.71×) | 0.091 / 0.046 (1.98×) | 0.530 / 0.219 (2.42×) | 2e-02 |
| IQ3_XXS | 0.087 / 0.035 (2.49×) | 0.087 / 0.045 (1.93×) | 0.401 / 0.182 (2.20×) | 2e-02 |
| IQ3_S | 0.060 / 0.028 (2.14×) | 0.131 / 0.046 (2.85×) | 0.852 / 0.264 (3.23×) | 2e-02 |

## RTX 5070 Laptop con Vulkan

| Formato | 1 fila | 16 filas | 256 filas | Diferencia máxima |
|---|---:|---:|---:|---:|
| Q8_0 | 0.114 / 0.094 (1.21×) | 0.219 / 0.104 (2.11×) | 2.187 / 0.255 (8.58×) | 6e-03 |
| Q4_0 | 0.088 / 0.053 (1.66×) | 0.209 / 0.106 (1.97×) | 2.575 / 0.357 (7.21×) | 5e-03 |
| Q4_1 | 0.096 / 0.070 (1.37×) | 0.278 / 0.129 (2.16×) | 2.511 / 0.254 (9.89×) | 6e-03 |
| Q5_0 | 0.104 / 0.079 (1.32×) | 0.436 / 0.133 (3.28×) | 2.959 / 0.478 (6.19×) | 6e-03 |
| Q5_1 | 0.090 / 0.076 (1.18×) | 0.506 / 0.139 (3.64×) | 2.782 / 0.525 (5.30×) | 5e-03 |
| Q4K | 0.159 / 0.100 (1.59×) | 0.841 / 0.097 (8.67×) | 4.450 / 0.221 (20.14×) | 6e-03 |
| Q5K | 0.092 / 0.063 (1.46×) | 0.797 / 0.112 (7.12×) | 4.544 / 0.480 (9.47×) | 5e-03 |
| Q6K | 0.098 / 0.073 (1.34×) | 0.306 / 0.114 (2.68×) | 2.540 / 0.238 (10.67×) | 6e-03 |
| Q2K | 0.048 / 0.037 (1.30×) | 0.215 / 0.063 (3.41×) | 2.541 / 0.247 (10.29×) | 2e-02 |
| Q3K | 0.093 / 0.080 (1.16×) | 0.331 / 0.130 (2.55×) | 3.417 / 0.284 (12.03×) | 2e-02 |
| IQ4_NL | 0.073 / 0.055 (1.33×) | 0.215 / 0.125 (1.72×) | 2.554 / 0.249 (10.26×) | 6e-03 |
| IQ4_XS | 0.067 / 0.055 (1.22×) | 0.229 / 0.131 (1.75×) | 2.716 / 0.270 (10.06×) | 6e-03 |
| MXFP4 | 0.064 / 0.045 (1.42×) | 0.186 / 0.080 (2.32×) | 2.170 / 0.224 (9.69×) | 6e-03 |
| TQ1_0 | 0.044 / 0.054 (0.81×) | 0.219 / 0.106 (2.07×) | 3.279 / 0.335 (9.79×) | 6e-03 |
| TQ2_0 | 0.042 / 0.035 (1.20×) | 0.210 / 0.065 (3.23×) | 2.137 / 0.213 (10.03×) | 6e-03 |
| IQ1_S | 0.051 / 0.030 (1.70×) | 0.438 / 0.076 (5.76×) | 2.732 / 0.227 (12.04×) | 1e-02 |
| IQ1_M | 0.049 / 0.033 (1.48×) | 0.202 / 0.086 (2.35×) | 2.602 / 0.228 (11.41×) | 2e-02 |
| IQ2_XXS | 0.067 / 0.038 (1.76×) | 0.228 / 0.067 (3.40×) | 2.905 / 0.236 (12.31×) | 5e-03 |
| IQ2_XS | 0.064 / 0.040 (1.60×) | 0.223 / 0.066 (3.38×) | 2.437 / 0.218 (11.18×) | 6e-03 |
| IQ2_S | 0.067 / 0.042 (1.60×) | 0.254 / 0.071 (3.58×) | 3.220 / 0.228 (14.12×) | 6e-03 |
| IQ3_XXS | 0.069 / 0.044 (1.57×) | 0.251 / 0.067 (3.75×) | 2.428 / 0.227 (10.70×) | 5e-03 |
| IQ3_S | 0.064 / 0.047 (1.36×) | 0.239 / 0.072 (3.32×) | 2.659 / 0.222 (11.98×) | 7e-03 |

## Radeon 860M con Vulkan

| Formato | 1 fila | 16 filas | 256 filas | Diferencia máxima |
|---|---:|---:|---:|---:|
| Q8_0 | 0.376 / 0.327 (1.15×) | 0.915 / 0.459 (1.99×) | 14.671 / 4.338 (3.38×) | 2e-02 |
| Q4_0 | 0.216 / 0.190 (1.14×) | 0.829 / 0.296 (2.80×) | 13.803 / 2.858 (4.83×) | 2e-02 |
| Q4_1 | 0.233 / 0.207 (1.13×) | 1.125 / 0.326 (3.45×) | 14.652 / 3.929 (3.73×) | 2e-02 |
| Q5_0 | 0.268 / 0.221 (1.21×) | 1.443 / 0.361 (4.00×) | 14.565 / 3.162 (4.61×) | 2e-02 |
| Q5_1 | 0.299 / 0.243 (1.23×) | 1.396 / 0.439 (3.18×) | 16.819 / 7.803 (2.16×) | 2e-02 |
| Q4K | 0.251 / 0.200 (1.25×) | 1.322 / 0.516 (2.56×) | 24.225 / 4.299 (5.64×) | 2e-02 |
| Q5K | 0.284 / 0.232 (1.22×) | 2.410 / 0.646 (3.73×) | 24.191 / 5.656 (4.28×) | 1e-02 |
| Q6K | 0.365 / 0.358 (1.02×) | 1.481 / 0.701 (2.11×) | 18.081 / 2.690 (6.72×) | 2e-02 |
| Q2K | 0.182 / 0.125 (1.46×) | 0.821 / 0.504 (1.63×) | 13.908 / 1.720 (8.09×) | 2e-02 |
| Q3K | 0.231 / 0.186 (1.24×) | 1.308 / 0.500 (2.62×) | 19.002 / 2.556 (7.43×) | 2e-02 |
| IQ4_NL | 0.263 / 0.336 (0.78×) | 0.750 / 0.339 (2.21×) | 14.867 / 2.512 (5.92×) | 2e-02 |
| IQ4_XS | 0.235 / 0.203 (1.16×) | 0.829 / 0.470 (1.76×) | 14.108 / 2.606 (5.41×) | 2e-02 |
| MXFP4 | 0.297 / 0.190 (1.56×) | 0.787 / 0.349 (2.26×) | 14.173 / 2.443 (5.80×) | 2e-02 |
| TQ1_0 | 0.256 / 0.179 (1.43×) | 1.099 / 0.471 (2.33×) | 19.700 / 2.887 (6.82×) | 1e-02 |
| TQ2_0 | 0.129 / 0.121 (1.07×) | 0.716 / 0.358 (2.00×) | 13.775 / 2.552 (5.40×) | 1e-02 |
| IQ1_S | 0.154 / 0.089 (1.73×) | 1.011 / 0.333 (3.04×) | 15.297 / 1.603 (9.54×) | 2e-02 |
| IQ1_M | 0.191 / 0.105 (1.82×) | 0.819 / 0.337 (2.43×) | 16.538 / 1.654 (10.00×) | 3e-02 |
| IQ2_XXS | 0.224 / 0.149 (1.50×) | 1.261 / 0.339 (3.72×) | 16.570 / 1.676 (9.89×) | 2e-02 |
| IQ2_XS | 0.272 / 0.148 (1.84×) | 1.564 / 0.397 (3.94×) | 17.811 / 1.958 (9.10×) | 2e-02 |
| IQ2_S | 0.243 / 0.182 (1.34×) | 1.584 / 0.432 (3.67×) | 18.771 / 1.731 (10.84×) | 2e-02 |
| IQ3_XXS | 0.274 / 0.171 (1.60×) | 1.690 / 0.573 (2.95×) | 16.690 / 1.754 (9.52×) | 2e-02 |
| IQ3_S | 0.294 / 0.203 (1.45×) | 2.915 / 0.724 (4.03×) | 18.908 / 1.790 (10.56×) | 2e-02 |

## Comprobación de MXFP4 en CUDA

Con 256 filas, las dos bibliotecas difirieron un 30 % al final de las ocho capas. Se repitió la prueba con una sola capa y se calculó una referencia en CPU con acumulación FP64. Para cada fila se tomaron las columnas 0, 256, …, 3840. Se leyeron los códigos de cuatro bits de los mismos pesos, se aplicó su escala por bloque y se usaron las activaciones F32 originales. La muestra de 256 filas comprende 4096 resultados. El error se normalizó por el máximo absoluto de la referencia en cada muestra.

| Filas | Forja frente a FP64 | GGML frente a FP64 |
|---:|---:|---:|
| 1 | 8,87 × 10⁻⁸ | 0,353 % |
| 16 | 1,64 × 10⁻⁷ | 0,528 % |
| 256 | 3,76 × 10⁻⁷ | 11,1 % |

## Reproducción en Windows

Se midió con el código de GPU de `8e5a749` y la adaptación local de `examples/ggml.rs`. El directorio de las DLL de llama.cpp y sus dependencias debe estar en PATH. Para cada ejecución se usó la distribución correspondiente a la API elegida. Los índices pueden cambiar entre ejecuciones. Hay que comprobar que las líneas `forja on` y `ggml on` indiquen el mismo modelo y ajustar `--ggml-device` si hace falta.

~~~powershell
cargo build --release --example ggml --features native,gpu,npu
target/release/examples/ggml.exe --list
target/release/examples/ggml.exe $dir --device gpu:0 --ggml-device gpu:0 --threads 8 --rounds 4 --layers 8 --chain --k 4096 --n 4096 --rows 1,16,256 --types Q8_0,Q4_0,Q4_1,Q5_0,Q5_1,Q4K,Q5K,Q6K,Q2K,Q3K,IQ4_NL,IQ4_XS,MXFP4,TQ1_0,TQ2_0,IQ1_S,IQ1_M,IQ2_XXS,IQ2_XS,IQ2_S,IQ3_XXS,IQ3_S
~~~

Para CUDA se usó `cuda:0` y para Vulkan se midieron `gpu:0` y `gpu:1`. El binario medido se enlazó con la biblioteca compilada con las funciones `native,gpu`, 64 unidades de generación de código y LTO desactivado. La receta de Cargo incluye `npu` porque el manifiesto lo exige para este ejemplo. No se midió la NPU. GGML para HIP no pudo cargar `hipblas.dll`.

## Registro de las mediciones

Cada línea muestra primero los mínimos y después las medianas entre paréntesis.

### RTX 5070 Laptop con CUDA

~~~text
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8123 MiB):
  Device 0: NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0, VMM: yes, VRAM: 8123 MiB
ggml on NVIDIA GeForce RTX 5070 Laptop GPU
forja on NVIDIA GeForce RTX 5070 Laptop GPU (CUDA)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q8_0     | 1 rows: 0.053 / 0.052 = 1.03 (0.070 / 0.060 = 1.17), differ 1e-2 | 16 rows: 0.064 / 0.059 = 1.08 (0.076 / 0.074 = 1.03), differ 2e-2 | 256 rows: 0.285 / 0.155 = 1.83 (0.464 / 0.257 = 1.80), differ 1e-2
Q4_0     | 1 rows: 0.042 / 0.029 = 1.45 (0.046 / 0.030 = 1.50), differ 2e-2 | 16 rows: 0.058 / 0.037 = 1.58 (0.068 / 0.040 = 1.69), differ 1e-2 | 256 rows: 0.281 / 0.141 = 1.99 (0.321 / 0.159 = 2.02), differ 1e-2
Q4_1     | 1 rows: 0.045 / 0.034 = 1.34 (0.048 / 0.035 = 1.38), differ 2e-2 | 16 rows: 0.064 / 0.042 = 1.54 (0.068 / 0.043 = 1.58), differ 1e-2 | 256 rows: 0.307 / 0.159 = 1.93 (0.356 / 0.172 = 2.07), differ 1e-2
Q5_0     | 1 rows: 0.051 / 0.037 = 1.38 (0.060 / 0.039 = 1.56), differ 2e-2 | 16 rows: 0.066 / 0.052 = 1.28 (0.080 / 0.057 = 1.41), differ 1e-2 | 256 rows: 0.325 / 0.157 = 2.08 (0.378 / 0.175 = 2.16), differ 2e-2
Q5_1     | 1 rows: 0.052 / 0.038 = 1.36 (0.065 / 0.052 = 1.26), differ 2e-2 | 16 rows: 0.070 / 0.047 = 1.48 (0.116 / 0.061 = 1.92), differ 1e-2 | 256 rows: 0.367 / 0.184 = 1.99 (0.544 / 0.248 = 2.19), differ 1e-2
Q4K      | 1 rows: 0.039 / 0.029 = 1.32 (0.043 / 0.032 = 1.33), differ 2e-2 | 16 rows: 0.046 / 0.034 = 1.36 (0.052 / 0.036 = 1.45), differ 2e-2 | 256 rows: 0.285 / 0.159 = 1.79 (0.338 / 0.190 = 1.78), differ 2e-2
Q5K      | 1 rows: 0.043 / 0.037 = 1.16 (0.050 / 0.041 = 1.20), differ 1e-2 | 16 rows: 0.061 / 0.042 = 1.46 (0.072 / 0.050 = 1.46), differ 1e-2 | 256 rows: 0.315 / 0.166 = 1.90 (0.380 / 0.184 = 2.06), differ 1e-2
Q6K      | 1 rows: 0.045 / 0.041 = 1.10 (0.049 / 0.042 = 1.16), differ 1e-2 | 16 rows: 0.057 / 0.047 = 1.21 (0.067 / 0.050 = 1.33), differ 1e-2 | 256 rows: 0.445 / 0.200 = 2.22 (0.512 / 0.222 = 2.31), differ 1e-2
Q2K      | 1 rows: 0.036 / 0.019 = 1.96 (0.042 / 0.020 = 2.12), differ 2e-2 | 16 rows: 0.067 / 0.038 = 1.75 (0.078 / 0.043 = 1.83), differ 3e-2 | 256 rows: 0.699 / 0.142 = 4.92 (0.778 / 0.161 = 4.84), differ 3e-2
Q3K      | 1 rows: 0.049 / 0.025 = 1.98 (0.057 / 0.028 = 2.00), differ 2e-2 | 16 rows: 0.085 / 0.031 = 2.73 (0.090 / 0.035 = 2.60), differ 2e-2 | 256 rows: 0.492 / 0.153 = 3.21 (0.536 / 0.175 = 3.06), differ 2e-2
IQ4_NL   | 1 rows: 0.047 / 0.031 = 1.53 (0.053 / 0.034 = 1.59), differ 2e-2 | 16 rows: 0.056 / 0.035 = 1.61 (0.070 / 0.043 = 1.62), differ 2e-2 | 256 rows: 0.327 / 0.141 = 2.32 (0.377 / 0.159 = 2.37), differ 1e-2
IQ4_XS   | 1 rows: 0.049 / 0.028 = 1.74 (0.060 / 0.031 = 1.96), differ 1e-2 | 16 rows: 0.064 / 0.033 = 1.95 (0.084 / 0.035 = 2.38), differ 1e-2 | 256 rows: 0.353 / 0.143 = 2.46 (0.630 / 0.170 = 3.71), differ 1e-2
MXFP4    | 1 rows: 0.047 / 0.028 = 1.70 (0.055 / 0.029 = 1.87), differ 2e-2 | 16 rows: 0.062 / 0.033 = 1.90 (0.074 / 0.036 = 2.09), differ 1e-2 | 256 rows: 0.333 / 0.105 = 3.18 (0.374 / 0.117 = 3.19), differ 3e-1
TQ1_0    | 1 rows: 0.041 / 0.013 = 3.09 (0.048 / 0.014 = 3.39), differ 2e-2 | 16 rows: 0.050 / 0.074 = 0.67 (0.062 / 0.090 = 0.69), differ 2e-2 | 256 rows: 0.304 / 0.243 = 1.25 (0.448 / 0.296 = 1.51), differ 2e-2
TQ2_0    | 1 rows: 0.026 / 0.013 = 1.99 (0.029 / 0.014 = 2.12), differ 2e-2 | 16 rows: 0.036 / 0.034 = 1.04 (0.055 / 0.038 = 1.46), differ 1e-2 | 256 rows: 0.256 / 0.138 = 1.86 (0.329 / 0.176 = 1.87), differ 1e-2
IQ1_S    | 1 rows: 0.035 / 0.011 = 3.05 (0.042 / 0.012 = 3.52), differ 1e-2 | 16 rows: 0.054 / 0.029 = 1.88 (0.069 / 0.033 = 2.11), differ 2e-2 | 256 rows: 0.305 / 0.164 = 1.87 (0.364 / 0.188 = 1.93), differ 1e-2
IQ1_M    | 1 rows: 0.049 / 0.014 = 3.64 (0.056 / 0.014 = 3.92), differ 1e-2 | 16 rows: 0.069 / 0.192 = 0.36 (0.100 / 0.274 = 0.37), differ 7e-3 | 256 rows: 0.468 / 0.290 = 1.61 (0.670 / 0.437 = 1.53), differ 7e-3
IQ2_XXS  | 1 rows: 0.050 / 0.015 = 3.45 (0.068 / 0.029 = 2.34), differ 1e-2 | 16 rows: 0.064 / 0.034 = 1.92 (0.083 / 0.037 = 2.27), differ 2e-2 | 256 rows: 0.338 / 0.143 = 2.37 (0.390 / 0.166 = 2.35), differ 2e-2
IQ2_XS   | 1 rows: 0.049 / 0.018 = 2.69 (0.063 / 0.020 = 3.13), differ 2e-2 | 16 rows: 0.075 / 0.040 = 1.86 (0.089 / 0.045 = 1.98), differ 2e-2 | 256 rows: 0.465 / 0.154 = 3.02 (0.513 / 0.171 = 3.00), differ 2e-2
IQ2_S    | 1 rows: 0.053 / 0.019 = 2.72 (0.057 / 0.021 = 2.72), differ 2e-2 | 16 rows: 0.077 / 0.041 = 1.90 (0.091 / 0.046 = 1.97), differ 2e-2 | 256 rows: 0.486 / 0.201 = 2.42 (0.530 / 0.219 = 2.43), differ 2e-2
IQ3_XXS  | 1 rows: 0.054 / 0.021 = 2.52 (0.087 / 0.035 = 2.45), differ 2e-2 | 16 rows: 0.069 / 0.041 = 1.67 (0.087 / 0.045 = 1.92), differ 1e-2 | 256 rows: 0.340 / 0.154 = 2.20 (0.401 / 0.182 = 2.21), differ 1e-2
IQ3_S    | 1 rows: 0.051 / 0.025 = 2.07 (0.060 / 0.028 = 2.17), differ 1e-2 | 16 rows: 0.073 / 0.034 = 2.16 (0.131 / 0.046 = 2.88), differ 2e-2 | 256 rows: 0.389 / 0.160 = 2.44 (0.852 / 0.264 = 3.22), differ 1e-2
~~~

### RTX 5070 Laptop con Vulkan

~~~text
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = NVIDIA GeForce RTX 5070 Laptop GPU (NVIDIA) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp8: 1 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: NV_coopmat2v
ggml_vulkan: 1 = AMD Radeon (TM) 860M Graphics (AMD proprietary driver) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 1 | fp8: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: KHR_coopmat_m1
ggml_vulkan: codegen: on (shaderc)
ggml on NVIDIA GeForce RTX 5070 Laptop GPU
forja on NVIDIA GeForce RTX 5070 Laptop GPU (Vulkan)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q8_0     | 1 rows: 0.076 / 0.070 = 1.09 (0.114 / 0.094 = 1.22), differ 4e-7 | 16 rows: 0.166 / 0.082 = 2.03 (0.219 / 0.104 = 2.11), differ 4e-3 | 256 rows: 2.005 / 0.206 = 9.71 (2.187 / 0.255 = 8.58), differ 6e-3
Q4_0     | 1 rows: 0.057 / 0.041 = 1.41 (0.088 / 0.053 = 1.66), differ 8e-7 | 16 rows: 0.164 / 0.094 = 1.75 (0.209 / 0.106 = 1.98), differ 4e-3 | 256 rows: 2.209 / 0.201 = 11.01 (2.575 / 0.357 = 7.21), differ 5e-3
Q4_1     | 1 rows: 0.064 / 0.045 = 1.43 (0.096 / 0.070 = 1.37), differ 8e-7 | 16 rows: 0.176 / 0.082 = 2.16 (0.278 / 0.129 = 2.15), differ 4e-3 | 256 rows: 2.279 / 0.209 = 10.89 (2.511 / 0.254 = 9.88), differ 6e-3
Q5_0     | 1 rows: 0.062 / 0.052 = 1.19 (0.104 / 0.079 = 1.31), differ 7e-7 | 16 rows: 0.197 / 0.089 = 2.21 (0.436 / 0.133 = 3.27), differ 4e-3 | 256 rows: 2.419 / 0.213 = 11.37 (2.959 / 0.478 = 6.19), differ 6e-3
Q5_1     | 1 rows: 0.063 / 0.053 = 1.20 (0.090 / 0.076 = 1.18), differ 6e-7 | 16 rows: 0.180 / 0.088 = 2.05 (0.506 / 0.139 = 3.65), differ 4e-3 | 256 rows: 2.438 / 0.211 = 11.53 (2.782 / 0.525 = 5.30), differ 5e-3
Q4K      | 1 rows: 0.071 / 0.051 = 1.39 (0.159 / 0.100 = 1.59), differ 9e-7 | 16 rows: 0.367 / 0.073 = 5.06 (0.841 / 0.097 = 8.65), differ 4e-3 | 256 rows: 4.114 / 0.195 = 21.11 (4.450 / 0.221 = 20.10), differ 6e-3
Q5K      | 1 rows: 0.056 / 0.046 = 1.20 (0.092 / 0.063 = 1.47), differ 8e-7 | 16 rows: 0.384 / 0.084 = 4.59 (0.797 / 0.112 = 7.09), differ 4e-3 | 256 rows: 4.020 / 0.206 = 19.53 (4.544 / 0.480 = 9.47), differ 5e-3
Q6K      | 1 rows: 0.069 / 0.054 = 1.29 (0.098 / 0.073 = 1.34), differ 6e-7 | 16 rows: 0.201 / 0.077 = 2.60 (0.306 / 0.114 = 2.67), differ 4e-3 | 256 rows: 2.305 / 0.210 = 10.96 (2.540 / 0.238 = 10.68), differ 6e-3
Q2K      | 1 rows: 0.037 / 0.029 = 1.28 (0.048 / 0.037 = 1.32), differ 2e-2 | 16 rows: 0.179 / 0.050 = 3.56 (0.215 / 0.063 = 3.43), differ 4e-3 | 256 rows: 2.040 / 0.216 = 9.46 (2.541 / 0.247 = 10.30), differ 7e-3
Q3K      | 1 rows: 0.045 / 0.047 = 0.94 (0.093 / 0.080 = 1.16), differ 2e-2 | 16 rows: 0.250 / 0.067 = 3.73 (0.331 / 0.130 = 2.54), differ 5e-3 | 256 rows: 3.323 / 0.234 = 14.20 (3.417 / 0.284 = 12.04), differ 6e-3
IQ4_NL   | 1 rows: 0.050 / 0.042 = 1.19 (0.073 / 0.055 = 1.32), differ 4e-7 | 16 rows: 0.166 / 0.074 = 2.25 (0.215 / 0.125 = 1.72), differ 4e-3 | 256 rows: 2.492 / 0.205 = 12.13 (2.554 / 0.249 = 10.25), differ 6e-3
IQ4_XS   | 1 rows: 0.049 / 0.041 = 1.21 (0.067 / 0.055 = 1.22), differ 4e-7 | 16 rows: 0.165 / 0.078 = 2.12 (0.229 / 0.131 = 1.75), differ 3e-3 | 256 rows: 2.503 / 0.225 = 11.14 (2.716 / 0.270 = 10.07), differ 6e-3
MXFP4    | 1 rows: 0.047 / 0.040 = 1.18 (0.064 / 0.045 = 1.42), differ 5e-7 | 16 rows: 0.164 / 0.069 = 2.36 (0.186 / 0.080 = 2.32), differ 4e-3 | 256 rows: 2.126 / 0.200 = 10.64 (2.170 / 0.224 = 9.70), differ 6e-3
TQ1_0    | 1 rows: 0.032 / 0.042 = 0.77 (0.044 / 0.054 = 0.81), differ 4e-7 | 16 rows: 0.198 / 0.096 = 2.06 (0.219 / 0.106 = 2.07), differ 4e-3 | 256 rows: 3.171 / 0.317 = 10.00 (3.279 / 0.335 = 9.78), differ 6e-3
TQ2_0    | 1 rows: 0.032 / 0.027 = 1.17 (0.042 / 0.035 = 1.18), differ 7e-7 | 16 rows: 0.161 / 0.055 = 2.91 (0.210 / 0.065 = 3.25), differ 3e-3 | 256 rows: 2.028 / 0.195 = 10.41 (2.137 / 0.213 = 10.02), differ 6e-3
IQ1_S    | 1 rows: 0.039 / 0.021 = 1.82 (0.051 / 0.030 = 1.68), differ 1e-2 | 16 rows: 0.185 / 0.063 = 2.93 (0.438 / 0.076 = 5.79), differ 5e-3 | 256 rows: 2.413 / 0.196 = 12.29 (2.732 / 0.227 = 12.04), differ 6e-3
IQ1_M    | 1 rows: 0.040 / 0.025 = 1.62 (0.049 / 0.033 = 1.49), differ 2e-2 | 16 rows: 0.178 / 0.068 = 2.60 (0.202 / 0.086 = 2.34), differ 4e-3 | 256 rows: 2.371 / 0.204 = 11.61 (2.602 / 0.228 = 11.39), differ 6e-3
IQ2_XXS  | 1 rows: 0.045 / 0.028 = 1.59 (0.067 / 0.038 = 1.78), differ 7e-7 | 16 rows: 0.185 / 0.058 = 3.21 (0.228 / 0.067 = 3.37), differ 4e-3 | 256 rows: 2.464 / 0.188 = 13.10 (2.905 / 0.236 = 12.29), differ 5e-3
IQ2_XS   | 1 rows: 0.046 / 0.029 = 1.62 (0.064 / 0.040 = 1.61), differ 9e-7 | 16 rows: 0.196 / 0.056 = 3.48 (0.223 / 0.066 = 3.37), differ 4e-3 | 256 rows: 2.361 / 0.193 = 12.21 (2.437 / 0.218 = 11.20), differ 6e-3
IQ2_S    | 1 rows: 0.048 / 0.033 = 1.46 (0.067 / 0.042 = 1.59), differ 9e-7 | 16 rows: 0.214 / 0.061 = 3.53 (0.254 / 0.071 = 3.58), differ 5e-3 | 256 rows: 2.768 / 0.193 = 14.34 (3.220 / 0.228 = 14.15), differ 6e-3
IQ3_XXS  | 1 rows: 0.054 / 0.033 = 1.64 (0.069 / 0.044 = 1.56), differ 7e-7 | 16 rows: 0.194 / 0.056 = 3.44 (0.251 / 0.067 = 3.75), differ 4e-3 | 256 rows: 2.188 / 0.214 = 10.21 (2.428 / 0.227 = 10.70), differ 5e-3
IQ3_S    | 1 rows: 0.051 / 0.039 = 1.29 (0.064 / 0.047 = 1.37), differ 2e-6 | 16 rows: 0.212 / 0.062 = 3.44 (0.239 / 0.072 = 3.34), differ 4e-3 | 256 rows: 2.602 / 0.201 = 12.92 (2.659 / 0.222 = 11.98), differ 7e-3
~~~

### Radeon 860M con Vulkan

~~~text
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = NVIDIA GeForce RTX 5070 Laptop GPU (NVIDIA) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp8: 1 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: NV_coopmat2v
ggml_vulkan: 1 = AMD Radeon (TM) 860M Graphics (AMD proprietary driver) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 1 | fp8: 0 | fp4: 0 | warp size: 64 | shared memory: 65536 | int dot: 1 | matrix cores: KHR_coopmat_m1
ggml_vulkan: codegen: on (shaderc)
ggml on AMD Radeon (TM) 860M Graphics
forja on AMD Radeon (TM) 860M Graphics (Vulkan)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q8_0     | 1 rows: 0.334 / 0.290 = 1.15 (0.376 / 0.327 = 1.15), differ 4e-7 | 16 rows: 0.814 / 0.429 = 1.90 (0.915 / 0.459 = 1.99), differ 2e-2 | 256 rows: 13.935 / 4.107 = 3.39 (14.671 / 4.338 = 3.38), differ 1e-2
Q4_0     | 1 rows: 0.185 / 0.160 = 1.16 (0.216 / 0.190 = 1.13), differ 2e-2 | 16 rows: 0.677 / 0.272 = 2.49 (0.829 / 0.296 = 2.80), differ 1e-2 | 256 rows: 13.008 / 2.315 = 5.62 (13.803 / 2.858 = 4.83), differ 1e-2
Q4_1     | 1 rows: 0.201 / 0.177 = 1.13 (0.233 / 0.207 = 1.13), differ 1e-2 | 16 rows: 0.738 / 0.292 = 2.52 (1.125 / 0.326 = 3.45), differ 1e-2 | 256 rows: 13.900 / 3.634 = 3.83 (14.652 / 3.929 = 3.73), differ 2e-2
Q5_0     | 1 rows: 0.238 / 0.197 = 1.21 (0.268 / 0.221 = 1.21), differ 2e-2 | 16 rows: 0.773 / 0.326 = 2.37 (1.443 / 0.361 = 4.00), differ 1e-2 | 256 rows: 14.246 / 2.908 = 4.90 (14.565 / 3.162 = 4.61), differ 1e-2
Q5_1     | 1 rows: 0.260 / 0.218 = 1.19 (0.299 / 0.243 = 1.23), differ 2e-2 | 16 rows: 0.760 / 0.398 = 1.91 (1.396 / 0.439 = 3.18), differ 2e-2 | 256 rows: 14.812 / 7.322 = 2.02 (16.819 / 7.803 = 2.16), differ 1e-2
Q4K      | 1 rows: 0.206 / 0.168 = 1.23 (0.251 / 0.200 = 1.26), differ 2e-2 | 16 rows: 1.162 / 0.495 = 2.35 (1.322 / 0.516 = 2.56), differ 2e-2 | 256 rows: 23.011 / 3.883 = 5.93 (24.225 / 4.299 = 5.63), differ 1e-2
Q5K      | 1 rows: 0.229 / 0.205 = 1.12 (0.284 / 0.232 = 1.23), differ 1e-2 | 16 rows: 1.492 / 0.574 = 2.60 (2.410 / 0.646 = 3.73), differ 1e-2 | 256 rows: 23.470 / 5.332 = 4.40 (24.191 / 5.656 = 4.28), differ 1e-2
Q6K      | 1 rows: 0.307 / 0.280 = 1.10 (0.365 / 0.358 = 1.02), differ 7e-7 | 16 rows: 0.878 / 0.626 = 1.40 (1.481 / 0.701 = 2.11), differ 1e-2 | 256 rows: 15.978 / 2.564 = 6.23 (18.081 / 2.690 = 6.72), differ 2e-2
Q2K      | 1 rows: 0.152 / 0.099 = 1.54 (0.182 / 0.125 = 1.46), differ 2e-2 | 16 rows: 0.700 / 0.475 = 1.47 (0.821 / 0.504 = 1.63), differ 2e-2 | 256 rows: 13.643 / 1.571 = 8.68 (13.908 / 1.720 = 8.08), differ 2e-2
Q3K      | 1 rows: 0.181 / 0.166 = 1.09 (0.231 / 0.186 = 1.24), differ 2e-2 | 16 rows: 0.970 / 0.475 = 2.04 (1.308 / 0.500 = 2.62), differ 2e-2 | 256 rows: 17.614 / 2.499 = 7.05 (19.002 / 2.556 = 7.43), differ 2e-2
IQ4_NL   | 1 rows: 0.208 / 0.306 = 0.68 (0.263 / 0.336 = 0.78), differ 5e-7 | 16 rows: 0.725 / 0.314 = 2.31 (0.750 / 0.339 = 2.21), differ 1e-2 | 256 rows: 14.321 / 2.322 = 6.17 (14.867 / 2.512 = 5.92), differ 2e-2
IQ4_XS   | 1 rows: 0.199 / 0.171 = 1.16 (0.235 / 0.203 = 1.16), differ 1e-2 | 16 rows: 0.706 / 0.428 = 1.65 (0.829 / 0.470 = 1.77), differ 1e-2 | 256 rows: 13.792 / 2.359 = 5.85 (14.108 / 2.606 = 5.41), differ 2e-2
MXFP4    | 1 rows: 0.246 / 0.169 = 1.46 (0.297 / 0.190 = 1.57), differ 2e-2 | 16 rows: 0.709 / 0.335 = 2.12 (0.787 / 0.349 = 2.25), differ 2e-2 | 256 rows: 13.704 / 2.291 = 5.98 (14.173 / 2.443 = 5.80), differ 2e-2
TQ1_0    | 1 rows: 0.224 / 0.153 = 1.46 (0.256 / 0.179 = 1.43), differ 9e-7 | 16 rows: 1.059 / 0.450 = 2.35 (1.099 / 0.471 = 2.33), differ 9e-3 | 256 rows: 19.423 / 2.593 = 7.49 (19.700 / 2.887 = 6.82), differ 1e-2
TQ2_0    | 1 rows: 0.111 / 0.100 = 1.11 (0.129 / 0.121 = 1.07), differ 1e-6 | 16 rows: 0.666 / 0.321 = 2.07 (0.716 / 0.358 = 2.00), differ 1e-2 | 256 rows: 13.192 / 2.442 = 5.40 (13.775 / 2.552 = 5.40), differ 1e-2
IQ1_S    | 1 rows: 0.129 / 0.072 = 1.79 (0.154 / 0.089 = 1.73), differ 1e-2 | 16 rows: 0.769 / 0.302 = 2.55 (1.011 / 0.333 = 3.03), differ 2e-2 | 256 rows: 14.942 / 1.523 = 9.81 (15.297 / 1.603 = 9.54), differ 2e-2
IQ1_M    | 1 rows: 0.164 / 0.087 = 1.88 (0.191 / 0.105 = 1.83), differ 2e-2 | 16 rows: 0.735 / 0.320 = 2.30 (0.819 / 0.337 = 2.43), differ 3e-2 | 256 rows: 15.329 / 1.584 = 9.68 (16.538 / 1.654 = 10.00), differ 2e-2
IQ2_XXS  | 1 rows: 0.196 / 0.130 = 1.51 (0.224 / 0.149 = 1.51), differ 9e-7 | 16 rows: 0.840 / 0.308 = 2.72 (1.261 / 0.339 = 3.73), differ 2e-2 | 256 rows: 16.254 / 1.533 = 10.60 (16.570 / 1.676 = 9.89), differ 2e-2
IQ2_XS   | 1 rows: 0.233 / 0.126 = 1.84 (0.272 / 0.148 = 1.84), differ 1e-6 | 16 rows: 0.881 / 0.369 = 2.39 (1.564 / 0.397 = 3.94), differ 2e-2 | 256 rows: 15.555 / 1.784 = 8.72 (17.811 / 1.958 = 9.10), differ 2e-2
IQ2_S    | 1 rows: 0.215 / 0.153 = 1.40 (0.243 / 0.182 = 1.33), differ 1e-6 | 16 rows: 0.898 / 0.400 = 2.25 (1.584 / 0.432 = 3.67), differ 2e-2 | 256 rows: 16.630 / 1.588 = 10.47 (18.771 / 1.731 = 10.84), differ 2e-2
IQ3_XXS  | 1 rows: 0.247 / 0.149 = 1.65 (0.274 / 0.171 = 1.60), differ 1e-6 | 16 rows: 0.901 / 0.544 = 1.66 (1.690 / 0.573 = 2.95), differ 2e-2 | 256 rows: 16.266 / 1.625 = 10.01 (16.690 / 1.754 = 9.51), differ 2e-2
IQ3_S    | 1 rows: 0.271 / 0.178 = 1.52 (0.294 / 0.203 = 1.45), differ 3e-6 | 16 rows: 1.098 / 0.681 = 1.61 (2.915 / 0.724 = 4.02), differ 2e-2 | 256 rows: 16.828 / 1.677 = 10.04 (18.908 / 1.790 = 10.56), differ 2e-2
~~~
