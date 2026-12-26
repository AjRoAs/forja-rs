# Techo de `mma.sync` s8 en la RTX 5060 Ti con activaciones de 3, 2 y 1 byte

Tarjeta t_f835a662 (de t_1b8355c6, leer prompts de 512 tokens en CUDA). Medido el 26-12-2026 sobre `main` dbb52fd.

## En corto

- **Hardware:** un `mma.sync` s8 m16n8k32 (4096 multiplicaciones) ocupa **4,0 ciclos de un SM**: 1024 MAC por ciclo y SM, 103,5 TMAC/s con los 36 SM a 2,81 GHz. Un m16n8k16 cuesta **lo mismo**, así que los tipos con una escala cada 16 pesos (`Q6_K`) van a la mitad.
- **Un paso entero** (productos + sumar las partes + pasar a `float` + `fma` con la escala) cuesta **14,4 / 9,4 / 5,0 ciclos** con 3 / 2 / 1 byte; 6,0 con 1 byte como lo hace llama.cpp.
- **Proporción de techos 3 : 2 : 1 byte = 1 : 1,53 : 2,40** (2,87 con escala por fila), no 1 : 1,5 : 3: con 1 byte manda la conversión, no el tensor core.
- **¿1,0 siendo exactos (3 bytes)?**
  - **8B y 4B: no.** Con el paso medido el techo es **0,78 y 0,75**. Aun con los tensor cores al 100 %, conversiones gratis, la GPU a 2,8 GHz y el resto del prompt tan rápido como en llama.cpp, se queda en **1,01 (8B) y 0,97 (4B)**. Es un límite duro.
  - **0.6B: sí, en teoría.** El techo exacto es **1,14**. Ahí lo que falta es eficiencia (matrices pequeñas, SM ociosos), no precisión.

## Cómo se midió

`scripts/mma_s8_ceiling.py [--chip]` (NVRTC 12 por ctypes, sin compilar forja). Cada kernel repite el paso interno de `tiles` en `src/backend/native/stream.c`: J teselas de pesos (2 o 4) por E = 4 octavos de activaciones, k = 32. Lo que lee sale de registros o de la memoria del grupo, como en `tiles`. Cuenta `clock64` de un SM (no depende de la frecuencia) con 4, 8, 12 y 16 warps y se queda con el mejor. Con `--chip` llena los 36 SM y da TMAC/s y la frecuencia real (`globaltimer`).

Dos ejecuciones dieron lo mismo a un 1 %. Se midió sin `bench_quiet` (GPU al 4 % por otros). Los ciclos son fiables; los TMAC/s del chip, orientativos.

## (a) Ciclos y FLOPs por ciclo

Memoria del grupo, mejor configuración. FLOP = 2 por MAC. Chip = 36 SM.

| Paso por tesela 16x8x32 | Ciclos de SM | MAC/ciclo/SM | FLOP/ciclo (chip) | TMAC/s a 2,6 GHz | TMAC/s medidos, chip entero |
|---|---|---|---|---|---|
| solo 1 mma k32 (pico del hardware) | 4,01 | 1023 | 73 700 | 95,7 | 103,5 a 2,81 GHz |
| solo 2 mma k16 | 8,04 | 510 | 36 700 | 47,7 | 51,6 |
| solo 3 mma k32 | 12,07 | 339 | 24 400 | 31,8 | 34,3 |
| **3 bytes** (`tiles` hoy) | **14,42** | **284** | **20 400** | **26,6** | 27,6 |
| **2 bytes** | **9,44** | **434** | **31 200** | **40,6** | 43,7 |
| **1 byte**, escala por fila | **5,03** | **814** | **58 600** | **76,2** | 82,0 |
| **1 byte**, como llama.cpp (escala por cada 32) | **6,00** | **682** | **49 100** | **63,8** | 68,5 |
| conversión + `fma` sin mma | 4,40 | — | — | — | — |
| 3 / 2 / 1 bytes con escala cada 16 (`Q6_K`) | 27,4 / 18,2 / 9,6 | 150 / 225 / 426 | — | 14,0 / 21,0 / 39,9 | 15,0 / 22,6 / 42,2 |

- 2,6 GHz es la frecuencia a la que va `tiles` con el límite de potencia; un kernel solo de cálculo sostiene 2,8.
- `tiles` real va hoy a **18,25 ciclos** por tesela en `Q8_0` (19,25 en `Q4_K`, 31 en `Q6_K`). Los 3,8 ciclos de más son traer los datos (memoria global, esperas entre warps).

### Por qué 1 byte no es 3 veces más rápido

- Por cada tesela y warp hay que pasar a `float` 128 sumas y hacer 128 `fma`, porque cada bloque de 32 pesos tiene su escala. Eso solo ya son **4,4 ciclos**, más que el mma (4,0).
- Con 3 bytes casi se esconde detrás de los 12 ciclos del mma (14,4 en total). Con 1 byte es el cuello de botella (5,0). llama.cpp además multiplica por la escala de la activación (6,0).
- Es un coste fijo por bloque de 32, sea cual sea el número de bytes. Por eso 2 bytes gana 1,53 veces y 1 byte 2,4-2,9, no 3.

## (b) Lo que daría cada esquema en los tres modelos

**Entradas:**
- Multiplicaciones por token, contadas en los GGUF: 0.6B 0,440e9 (`Q8_0`); 4B 3,138e9 `Q4_K` + 0,496e9 `Q6_K`; 8B 6,946e9 (`Q8_0`). Se multiplican por 512 filas. La capa de salida queda fuera: en los perfiles, los dos la calculan para una sola fila (kernels de una fila).
- Tiempos de llama.cpp b13548 por prompt: 16,1 / 74,8 / 125,1 ms. De ellos, productos (`mul_mat_q` + fixup, nsys): 8,9 / 59,5 / 105,3 ms. Velocidad de sus productos: **25,3 / 31,2 / 33,8 TMAC/s**.
- forja hoy: 18,4 / 122,5 / 206,4 ms. Productos (nsys de t_1b8355c6, ×0,94 por 208eea7): 12,7 / 100,8 / 179,1 ms, a **17,7 / 18,5 / 19,9 TMAC/s**. Resto (atención, `swiglu`, normas, conversión a dígitos, huecos): 5,7 / 21,7 / 27,3 ms.

Proporción frente a llama.cpp (más de 1 = más rápido):

| Escenario | Modelo | 3 bytes | 2 bytes | 1 byte | 1 byte llama.cpp |
|---|---|---|---|---|---|
| **E. Hoy:** paso medido + coste actual de traer datos, 2,6 GHz, resto de forja | 0.6B | 0,98 *(real 0,87)* | 1,19 | 1,48 | 1,40 |
| | 4B | 0,61 *(real 0,61)* | 0,78 | 1,04 | 0,99 |
| | 8B | 0,64 *(real 0,61)* | 0,83 | 1,14 | 1,06 |
| **A. Techo realista:** paso medido sin coste de traer datos, 2,6 GHz, resto de forja | 0.6B | **1,14** | 1,43 | 1,86 | 1,75 |
| | 4B | **0,75** | 1,02 | 1,52 | 1,41 |
| | 8B | **0,78** | 1,09 | 1,69 | 1,51 |
| **B. Generoso:** paso medido, 2,8 GHz, resto tan rápido como en llama.cpp | 0.6B | 1,07 | 1,31 | 1,62 | 1,54 |
| | 4B | 0,85 | 1,18 | 1,84 | 1,68 |
| | 8B | 0,87 | 1,24 | 1,98 | 1,75 |
| **C. Imposible:** solo los mma (conversión gratis), 2,8 GHz, resto como llama.cpp | 0.6B | 1,17 | 1,39 | 1,72 | 1,72 |
| | 4B | **0,97** | 1,32 | 2,09 | 2,09 |
| | 8B | **1,01** | 1,40 | 2,30 | 2,30 |

**Cómo leerla:**
- El escenario E con 3 bytes reproduce la proporción medida en 4B y 8B, así que el modelo vale para los grandes. En el 0.6B es optimista (0,98 contra 0,87): las matrices de 1024 dejan SM sin trabajo.
- **Por qué 2 bytes se acerca más a 1,0:** quita un tercio de los mma (12 → 8 ciclos) sin añadir conversiones, y la conversión se sigue escondiendo detrás del mma. El techo pasa de 0,75-0,78 a 1,02-1,09. Con 3 bytes, ni el techo llega a 1,0.
- Para llegar a 1,0 con 2 bytes hay que bajar también el coste de traer datos. Con el de hoy (E) se queda en 0,78-0,83, cerca del prototipo (0,70, sin afinar).

## (c) ¿Hay margen para 1,0 con precisión exacta?

**Límite duro.** Ser exacto (error del orden de `f32`) pide unos 23-24 bits por activación. Las unidades de matrices de esta GPU solo multiplican operandos de 8 bits a 1024 MAC/ciclo/SM. Las otras opciones son peores:
- `f16` va a la mitad del ritmo y con 11 bits de mantisa. Dos mitades `f16` costarían como 4 mma s8: ya se probó y fue más lento.
- `fp8` y `fp4` tienen menos bits.

Así que un peso de 8 bits por una activación de 24 bits necesita **3 productos parciales: 12,07 ciclos por tesela como mínimo**. Eso son 31,8-34,2 TMAC/s (2,6-2,8 GHz), justo lo que ya consiguen los productos de llama.cpp en el 8B (33,8).

| Modelo | Productos exactos en el suelo (C) | Lo que deja para el resto hasta igualar a llama.cpp | Resto que necesita llama.cpp | Resto de forja hoy | ¿1,0 exacto? |
|---|---|---|---|---|---|
| 8B | 104,0 ms | 21,1 ms | 19,9 ms | 27,3 ms | **No.** Solo si la conversión fuera gratis (no lo es: 4,4 ciclos, solo se esconde en parte) y el resto igualara a llama.cpp. Con el paso medido quedan 1 ms para el resto: **imposible**. |
| 4B | 61,8 ms | 13,0 ms | 15,3 ms | 21,7 ms | **No.** Aun con conversión gratis, el resto tendría que ir un 15 % más rápido que en llama.cpp. El 14 % del trabajo en `Q6_K` va a la mitad de ritmo (m16n8k16). |
| 0.6B | 6,6 ms | 9,5 ms | 7,2 ms | 5,7 ms | **Sí, en teoría.** El techo realista (A) es 1,14. Lo que falta es eficiencia con matrices pequeñas. |

**Conclusión.** Con exactitud total, 1,0 **no se alcanza en 4B ni en 8B**: el suelo de 3 mma por tesela lo impide aun con supuestos que no se cumplen. Lo máximo creíble es **0,75-0,87** (A-B), y hoy van a 0,61. En el **0.6B sí es posible** en teoría (techo 1,14, hoy 0,87).

Para 4B y 8B hace falta bajar la precisión:
- **2 bytes:** techo 1,02-1,24. En el prototipo, la perplejidad no cambió de forma medible.
- **1 byte:** techo 1,4-2,0. Perplejidad un 0,7-2,2 % peor.

Esa decisión es de Alberto (t_1b8355c6, t_3f53b140).

## Después: techo propio de `Q4_K` y tabla al día

Tarjeta t_d1d79899, 26-12-2026. Prueba mínima de cada formato con 16 warps, leyendo de la memoria del grupo y guardando en ella como `tiles`. Ciclos por tesela, orientativos (sin la máquina en silencio):

| Formato | Solo cálculo | Con lecturas y escrituras en la memoria del grupo | `tiles` |
|---|---:|---:|---:|
| `Q8_0` | 14,5 | 15,4 | 18,35 |
| `Q4_K` | 15,8 | 15,9 | 19,5 |
| `Q4_K` sin sus mínimos | 14,3 | 14,3 | — |
| `Q6_K` | 26,9 | 27,3 | 33,2 |

Los mínimos de `Q4_K` cuestan alrededor de 1,5 ciclos.

Velocidad con `bench_quiet --final --all`, mediana de 3 rondas. El techo pone los productos a los ciclos de la segunda columna, a 2,6 GHz, y deja el resto del prompt como está hoy:

| Modelo | forja | llama.cpp | Proporción | Techo exacto | Parte del techo |
|---|---:|---:|---:|---:|---:|
| 0.6B `Q8_0` | 30273 | 32027 | **0,95** | 1,13 | 84 % |
| 4B `Q4_K_M` | 4556 | 6857 | **0,66** | 0,79 | 84 % |
| 8B `Q8_0` | 2691 | 4111 | **0,65** | 0,76 | 86 % |

Las tablas de arriba son anteriores a estas mejoras: el resto del prompt tarda ahora 5,1 / 12,6 / 18,4 ms, contra 5,7 / 21,7 / 27,3.

## Lo que no se ha medido

- Ningún esquema de 2 o 1 byte se ha medido dentro de `tiles` ya afinado: lo de E es una extrapolación con el coste de traer datos de hoy.
- Perfiles nsys tomados antes de 208eea7, escalados ×0,94 en `Q8_0` y `Q6_K` según lo medido en esa tarjeta.
