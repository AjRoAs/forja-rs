# Tareas pendientes

Foto del 27-12-2026, al dejar el tablero kanban. Nada de esto está en marcha. El trabajo se decide en conversación, una cosa cada vez.

- **Texto de cada tarea y sus últimas notas**: [TAREAS-DETALLE.md](TAREAS-DETALLE.md), por su código `t_…`.
- **Documentado aparte:** [probar en hardware que no tenemos](PENDIENTE.md#probar-en-hardware-que-no-tenemos) y [funciones de otras librerías que faltan](PARIDAD-PENDIENTE.md).
- **Tareas propias de un producto:** `docs/TAREAS.md` en speak-rs, translate-rs, upscale-rs y view-rs. Algunas piden cambios en forja-rs.
- **Ramas `wt/…` y `backup/…`:** solo en local, sin subir.

| Tipo | Tareas |
|---|---|
| [Errores](#1-errores) | 9 |
| [Decisiones de Alberto](#2-decisiones-de-alberto) | 3 |
| [Velocidad de las operaciones](#3-velocidad-de-las-operaciones) | 11 |
| [Medidas y comprobaciones](#4-medidas-y-comprobaciones) | 3 |
| [Velocidad de modelos enteros y entrenamiento](#5-velocidad-de-modelos-enteros-y-entrenamiento) | 10 |
| [Funciones nuevas](#6-funciones-nuevas) | 6 |
| [Investigación](#7-investigación) | 1 |

## 1. Errores

En el orden recomendado.

| Tarea | Qué pasa | Estado |
|---|---|---|
| **Cierre en HIP al arrancar** `t_c427278a` | ROCm añade variables de entorno mientras otro hilo las lee, y el programa termina con SIGSEGV | Causa probada y arreglo escrito en la rama `wt/t_c427278a` (4516948). Falta la suite e integrarlo |
| **TF32 con cuDNN** `t_baad3fa8` | Una convolución da -8,9984 en vez de -9, y `half::windows_are_found_with_any_geometry` falla en `cuda:0` con cuDNN. Está en GitHub desde b6021ba | A medias. Se sospecha de los motores Winograd de cuDNN. Falta calcular qué error admite TF32 en esa forma. Instrumentos de medida en `backup/t_baad3fa8` |
| **Enteros grandes** `t_2a9aa866` | Muchas operaciones con enteros calculan en `f32`: por encima de 2^24 el resultado es falso, sin aviso | Sin empezar. Pide decidir el tipo del resultado: [detalle](PARIDAD-PENDIENTE.md) |
| **Arreglos sin integrar** `t_f54636f8` | Una revisión corrigió varios errores que no llegaron a `main`: guardar pesos de forma atómica, parámetros compartidos contados dos veces, ritmo por grupo, bordes de `dilate`, `pairwise_distance` con p = 0, tres operadores de ONNX | Rama `backup/t_f54636f8-27-12`, sin probar y muy por detrás de `main`: traer cada arreglo a mano, con su test |
| **Un test de `wgpu` se cuelga** `t_3a74025e` | `a_program_shares_its_wgpu_device` se cuelga, pierde la GPU o rompe el proceso de vez en cuando | Sin causa conocida |
| **Tiempos de kernels cortos en CUDA** `t_fbd80cfa` | `a_profile_does_not_stop_other_threads` falla entre un tercio y la mitad de las veces: el perfilador puede medir mal los kernels muy cortos | Medido con otro programa usando la GPU; repetir con ella libre |
| **WebGPU en Firefox** `t_4dcf42fd` | Fallos de lectura o de memoria intermitentes. Chrome pasa siempre | Descartadas la VRAM y la RAM |
| **División en WebGL** `t_68691128` | 32 cocientes no redondean como la CPU en la Radeon | Puede ser un límite de GLSL: entonces, demostrarlo y documentarlo |
| **División en llvmpipe** `t_a0178dff` | 22 cocientes no redondean como la CPU en Vulkan por software | Sin empezar |

## 2. Decisiones de Alberto

| Decisión | Opciones | Recomendación |
|---|---|---|
| **Activaciones de 16 u 8 bits al leer prompts en CUDA** `t_3f53b140` | Hoy es exacto y va a 0,95 (0,6B), 0,66 (4B) y 0,65 (8B) de llama.cpp. Con 16 bits, un prototipo daba 0,98 / 0,70 / 0,70 sin pérdida medible. Con 8, 1,04 / 0,81 / 0,74 y una perplejidad un 0,7-2,2 % peor | 16 bits como opción, apagada por defecto |
| **Límite de Vulkan en la RTX** `t_79a6142a` | La tarea proponía enviar los kernels sin pasar por `wgpu`. `gpu/direct.rs` (a3056bb) ya lo hace en parte: las operaciones de menos de 0,1 ms tardan un 23 % menos | Volver a medir y, si queda poco, aceptar el resto |
| **Qué cuenta como igualar a PyTorch con TF32** | En la RTX, algunas operaciones solo ganan con `set_tf32` y son menos precisas que PyTorch | Que no cuenten |

## 3. Velocidad de las operaciones

Meta de esta fase: 1,05 veces o menos el tiempo de PyTorch en su modo más rápido. Cifras en [OPERACIONES.md](OPERACIONES.md).

| Tarea | Qué queda |
|---|---|
| **Media precisión y TF32** `t_e078508a`, `t_d7d7940d` | CUDA cumple. Por detrás: 32 de 57 filas en Vulkan sobre la RTX, 12 en OpenCL, 9 en Vulkan y 4 en HIP sobre la Radeon, 2 en CPU |
| **Convoluciones `f32`, pooling y ampliar** `t_1629ba8f` | CUDA cumple. Quedan 4 filas en HIP (dos ya resueltas en 39095fa) y 6 en OpenCL |
| **Las mismas en Vulkan y WebGPU** `t_763fc4c0` | 48 de 51 filas cumplen en la RTX. Falta repasar la Radeon |
| **Reducciones, normas y lógica** `t_98751e5d` | De 298 medidas quedaban 42 por detrás, 31 de ellas en Vulkan sobre la RTX. Cambios sin terminar en `backup/t_98751e5d-27-12` |
| **Elemento a elemento y activaciones** `t_1e9f4efc` | Solo Vulkan en la RTX: 1,03-1,21, medido antes de `gpu/direct.rs` |
| **Pérdidas, optimizadores y tensores pequeños** `t_9736fa99` | Muon en HIP y Vulkan, `small` en CPU y Vulkan, y repetir las filas de la RTX |
| **Álgebra lineal** `t_699dcd24` | CUDA, HIP y CPU, a la par o cerca. Vulkan en la RTX, de 1,06 a 1,6 en matrices pequeñas y medianas |
| **Índices y movimiento** `t_c30c3faf` | Casi cerrada: solo `small 100 concat and narrow` en Vulkan sobre la Radeon |
| **Subir datos por Vulkan** `t_2363419c` | 15,5 ms contra 12,5 en la RTX y 8,2 contra 7,6 en la Radeon. Falta medir el pico de memoria |
| **Dos productos cuantizados que empeoraron** `t_7c292af0` | `F32` de 256 filas en Vulkan (RTX) y `Q2K` de 256 en CUDA. Causa sin buscar |

## 4. Medidas y comprobaciones

| Tarea | Qué queda |
|---|---|
| **Auditoría final de velocidad** `t_2aa4c1e9` | Medir todo otra vez en cada dispositivo y revisar que nadie cambió la forma de medir |
| **Filas de la RTX que no cabían** `t_49b1db3b` | 8 filas de recurrentes, RNN-T y entropía cruzada. Necesitan unos 3 GB de VRAM libres |
| **Radeon con el mismo reposo** `t_7acbab0c`, `t_3daab5af` | El calor cambia el tiempo hasta un 30 %: repetir con `--rest=10` las filas en rojo, y comprobar si `matmul 2048` empeoró un 6 % |

## 5. Velocidad de modelos enteros y entrenamiento

| Tarea | Qué queda |
|---|---|
| **Leer prompts en CUDA** `t_1b8355c6` | Lo exacto está hecho. Depende de la decisión de los 16 bits |
| **Productos con pocas filas en CPU** `t_06441e0f` | El código está en `main`. Falta la tabla contra ggml con la máquina libre |
| **Modelos en 8 bits en CPU** `t_b8994898` | De 1,8 a 2,8 veces por detrás de onnxruntime. Las convoluciones `f32` ya igualan |
| **Modelo repartido entre CPU y GPU** `t_993601e6` | Leer prompts largos en la GPU también para las capas de la CPU. Repetir antes la medida |
| **Repetir un tramo de una vez en CUDA** `t_b9bfa84e` | Medir primero: si la GPU espera menos del 5 %, no compensa |
| **Entrenar en Vulkan** `t_9edff579` | De 2 a 3 veces por detrás de Burn, sin perfilar |
| **Reserva de memoria en Vulkan al entrenar** `t_fff5980f` | Comprobar si todavía se vacía en cada paso |
| **Entrenar con dropout en CUDA** `t_21b54614` | Las dos causas están resueltas (12,3 s a 3,1). Falta comparar con PyTorch |
| **Operaciones diminutas en CPU** `t_bb74dfff` | Los hilos de Rayon gastan 5 veces más CPU sin ir más rápido |
| **Difusión** `t_1054f30e` | En imagine-rs: tiempo del U-Net, memoria y medidas en GPU |

## 6. Funciones nuevas

| Tarea | Qué es |
|---|---|
| **Modelos ONNX enteros en la NPU de AMD** `t_a50188b2` | Hoy la NPU solo hace productos de matrices |
| **Modelos ONNX repartidos entre dispositivos** `t_f475bb9d` | Parte integrada. Trabajo sin confirmar en `backup/t_f475bb9d-27-12` |
| **Importar ONNX en 64 bits** `t_8197f778` | Gana como mucho 6 de 2228 tests |
| **Más modelos de lenguaje desde Hugging Face** `t_59933e57` | En inferllm-rs: Mistral, Gemma, SentencePiece, tekken y YaRN. Trabajo sin probar en `backup/t_59933e57-27-12` de los dos repositorios |
| **Más modelos de difusión** `t_2f393d29` | En imagine-rs: SD 1.5, SDXL, un modelo de flow matching, planificadores y LoRA |
| **Lectores propios de los productos** `t_8b87095f` | speak-rs, view-rs, translate-rs y transcribe-rs deben usar `io::Weights` y `Setup` |

## 7. Investigación

- **TriAttention** `t_b97855d5`: dos propuestas con ese nombre para contextos largos, [compresión trigonométrica de la caché](https://arxiv.org/abs/2604.04921) y [atención dispersa de precisión mixta](https://arxiv.org/abs/2611.07256). Solo informe y diseño, sin implementar.
