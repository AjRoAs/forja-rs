# Detalle de las tareas pendientes

Texto de las tarjetas del tablero kanban el 27-12-2026, agrupado como en [TAREAS.md](TAREAS.md), con las tres últimas
notas de trabajo de cada una. Es una copia sin revisar:

- **Las cifras del texto son las del día en que se escribió.** Las notas son más recientes, y TAREAS.md resume el estado.
- **Las carpetas `workspaces/…` y los guiones que se citan** eran del tablero y pueden no existir. El código sin
  integrar está en ramas `wt/…` y `backup/…` de este repositorio, solo en local.

## 1. Errores

### HIP: cierre inesperado (segfault en getenv) al arrancar, visto 2 veces en tests distintos

`t_c427278a`

Visto en la suite de t_24f50ae2 (27-12-2026, 11:17:11) en hip:0, en el hilo del test `small_batches_in_several_groups` (tests/linalg.rs:561). Repetido 60 veces a solas: 60 bien. t_24f50ae2 no tocó ese código.

**Registro del kernel:** `small_batches_i[2098628]: segfault at 7d3f6c0a2 ip 00007d3f71848836 error 4`. Bytes en el fallo: `49 8b 5c 24 08 49 83 c4 08 48 85 db 74 23 <44> 3a 2b 75 ed`.

**Pista, SIN PROBAR:** esos bytes recorren una lista de punteros acabada en nulo y comparan el primer carácter de cada texto. Es la forma de `getenv` en glibc: otro hilo puede estar cambiando el entorno (`setenv`/`putenv`) a la vez. En forja no hay ningún `set_var` en src ni en tests (solo en crates/forja-remote/tests/suite.rs), así que sería una biblioteca cargada: ROCm (hiprtc, comgr, MIOpen), CUDA u otra. Lo primero es confirmar que `ip` cae en `getenv` de la libc de este equipo (desensamblar y comparar bytes).

**Hacer**
1. Confirmar o descartar la pista: gdb o `ltrace`/interposición con LD_PRELOAD que anote quién llama a `setenv`/`putenv`/`unsetenv` y desde qué hilo, con los tests de linalg en paralelo en hip:0.
2. Reproducir con el binario entero, no solo con el test: caché de kernels vacía (compilar es donde ROCm lee el entorno), todos los hilos y otra carga a la vez. No se guardó volcado: activar `ulimit -c` en la tanda.
3. Arreglar en forja si se puede (por ejemplo, poner en serie la carga o la compilación que cambia el entorno con el resto de lecturas), y mirar si pasa igual en CUDA y OpenCL.

**Hecho cuando:** causa probada y 0 fallos en 300 pasadas del binario entero en hip:0 con la receta que lo reproduzca; o, si no se reproduce, queda escrito qué se probó y con cuántas pasadas. No esconderlo con reintentos ni con un solo hilo.

Reglas: todo en forja-rs, worktree propio, integrar en `main` local, sin push. La Radeon está libre hasta las 00:05 del 28-12.

**Nota de trabajo**

PISTA CONFIRMADA EN PARTE (27-12, 14:55), por el coordinador:
1. **Se ha repetido** en la suite de land.py sobre eda9028: programa `behavior`, hip:0, hilo `queued_work_sur…`, 14:38:09. No es de linalg ni de un test concreto.
2. **Mismo punto exacto:** ip en libc.so.6+0x48836, que es `getenv` (readelf y bytes comprobados). Los dos fallos tienen los mismos bytes de código, y la dirección leída está truncada (7672fc0a2, 7d3f6c0a2): el puntero de `environ` ya no es válido.
3. **Quién cambia el entorno:** de las bibliotecas de /opt/rocm/lib miradas (amdhip64, comgr, hiprtc, hsa-runtime64), solo `libhsa-runtime64.so` importa `setenv`. MIOpen no se encontró en esa ruta: sin mirar.
**Hipótesis fuerte, sin probar:** `hipInit` arranca HSA, que llama a `setenv` mientras otro hilo está en `getenv` (Rust, forja u otra biblioteca). Encaja con que pase al principio y pocas veces. Es distinto del fallo ya documentado de la página liberada dos veces (scripts/hip_init_race.c, docs/BACKENDS.md:368), pero comparte el momento y quizá el arreglo.
**Probar:** gdb o LD_PRELOAD con punto en `setenv` durante hipInit; un programa mínimo con hilos en getenv a la vez que hipInit. El candado de std::env solo protege a Rust, no a las bibliotecas. Mirar si basta con llamar a hipInit antes de que forja cree hilos, y qué queda expuesto si el programa del usuario ya los tiene.

### CUDA con cuDNN: half::windows_are_found_with_any_geometry en rojo desde b6021ba (ya subido)

`t_baad3fa8`

Encontrado en t_d7d7940d (comentario 958, 27-12-2026). `main` y GitHub (eda9028) lo llevan: la suite de integración corría sin cuDNN y no lo vio.

**Síntoma:** en cuda:0 con cuDNN cargado (`FORJA_CUDNN_LIB`), el test falla 3 de 3 veces; sin cuDNN, 0 de 3. Caso: `[2,40,16,16]` por `[64,5,5]`, F32 con TF32: da -8,9984 en vez de -9. Error absoluto 1,6e-3, margen del test 1e-3.

**Decidir con números, no por comodidad:**
1. Qué error promete TF32 para esa forma (mantisa de 10 bits en las entradas, suma de 40x25 productos) y cuánto se aparta PyTorch con TF32 y la misma cuDNN en el mismo caso y las mismas entradas.
2. Si cuDNN se aparta más de lo que TF32 permite (Winograd u otro algoritmo), esa forma no debe ir por ahí. Si está dentro, el margen del test está mal puesto: se deriva de la magnitud de los operandos y se explica en el test. **No subir el número sin esa cuenta.**
3. Barrer otras geometrías y las variantes f16/bf16 con cuDNN: puede no ser la única.

**Hecho cuando:** `half`, `torch_ops`, `autocast` y `gpu_agreement` en verde en cuda:0 con cuDNN y sin él, y ninguna fila de convolución empeora más de un 5 %. Integrar en `main` local, sin push. Avisar en el comentario final: `scripts/land.py` del perfil pasa ahora estos cuatro ficheros con cuDNN, y hasta que esté en verde no se sube nada.

### Integrar los arreglos de errores de la rama backup/t_f54636f8

`t_f54636f8`

Antes era la auditoría de paridad con Burn, retirada por Alberto el 27-12-2026 (documentada en docs/PARIDAD-PENDIENTE.md). Aquí queda SOLO la corrección de errores: la auditoría encontró y arregló varios, y nunca llegaron a `main`.

**Rama:** `backup/t_f54636f8` (f756c36, un solo commit SIN PROBAR, del 24-12, base 13bab2f). `main` ha cambiado mucho desde entonces: no la fusiones; trae cada arreglo a mano y comprueba antes, con un test que falle, que el error sigue ahí.

**Arreglos que dice llevar**
- `io::save` escribe de forma atómica: hoy un corte a mitad deja el archivo de pesos roto.
- `clip_grad_norm` y `Lbfgs` cuentan una sola vez un parámetro compartido.
- `Learner` respeta el ritmo de cada grupo (`Optimizer::rates`).
- Métricas: una sola columna de puntuaciones se toma como binaria.
- `dilate` en I16: el borde. Ventanas de señal de tamaño 1. `pairwise_distance` con p = 0 y p = -inf.
- ONNX: `Attention` con `qk_matmul_output_mode` 0 y `softcap`; `LpPool` y `GlobalLpPool` con `p` real (opset 1); `Upsample` de opset 1.
- Lo demás que haya en el diff de `src/` y `crates/`: revisarlo y decir qué se trae y qué no.

**No entra:** funciones nuevas para parecerse a Burn, ni velocidad.

**Hecho cuando** cada error está arreglado en `main` local con su test, o descartado con el motivo; tests de esas familias en verde en cpu, cuda:0, gpu:0, gpu:1, hip:0 y opencl:0; clippy limpio; quitada de docs/PARIDAD-PENDIENTE.md la mención a los que ya estén. Worktree propio, sin push.

**Nota de trabajo**

Para la auditoría: `python scripts/burn_parity.py --check` falla si algo queda sin estado, un hueco no tiene tarjeta, se cita un nombre que forja no define o el documento está viejo.

**Lo que el script no prueba**, y toca comprobar aquí:
- Que un «equivalente» lo sea de verdad: solo mira que el nombre exista. Los estados salen de leer código, no de ejecutar Burn contra forja.
- Los métodos y campos sin fila propia **heredan** el estado de su tipo (en `Tensor` y `Device` de `burn-tensor` no se permite). Revisar los heredados de tipos «igual» y «equivalente», sobre todo en `burn-nn` y `burn-std`.
- Los 514 «no aplica»: que el motivo siga siendo válido.

He añadido `t_88cfe822` como madre de esta tarjeta.

### tests/device.rs: a_program_shares_its_wgpu_device se cuelga, pierde la GPU o rompe el proceso, de vez en cuando

`t_3a74025e`

Visto el 25-12-2026 desde t_97b3c45a. El test abre todas las tarjetas con wgpu a la vez que otros tests del mismo fichero abren las suyas, aunque `FORJA_TEST_DEVICES` pida otra cosa.

**Lo ocurrido:**
| Árbol | Qué pasó |
|---|---|
| ba18729 | `device` con `gpu:0`: 14 minutos con un hilo al 100 % y la GPU a 0 %, dentro de este test |
| 46845e8 | pasada de CPU: la Radeon se perdió; en el registro, `ring gfx_0.0.0 timeout` y reinicio del anillo, hilo `a_program_share` |
| 46845e8 | pasada de `cuda:0`: `general protection fault` en el hilo `a_program_share` |
| 46845e8 | solo con el driver de NVIDIA: 1 cuelgue de más de 90 s en 60 pasadas del fichero (no guardé qué test era) |

**Control:** c952752, 0 fallos en 12 pasadas con todas las tarjetas y 0 en 60 solo con NVIDIA. Con tan pocos fallos **no prueba** que entrara después.

**Cuidado al repetirlo:** el fallo de la Radeon reinicia su anillo y puede tirar lo que otros tengan en ella. Para reproducirlo sin eso: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`.

**Hacer:** reproducirlo con volcado (`coredumpctl` o `ulimit -c`), ver si hace falta que otros tests abran o cierren dispositivos a la vez, y separar si es de forja, de wgpu o del driver con un programa mínimo.

**Hecho cuando:** 300 pasadas seguidas sin fallo, o la causa ajena demostrada y el test aislado para que no tumbe la suite de los demás. Todo va en `forja-rs`. Commit al terminar.

### tests/device.rs: a_profile_does_not_stop_other_threads falla la mitad de las veces en cuda:0

`t_fbd80cfa`

Visto el 27-12 en t_97b3c45a al pasar la suite completa.

**Síntoma:** `cuda:0: 0.00000007999 s, and 0.000000176 s alone` en `tests/device.rs:262`. El kernel más corto con otros hilos en marcha sale en menos de la mitad del tiempo que a solas.

**Frecuencia** (perfil quick, RTX 5060 Ti, `strata` ocupando 15 GB y usando la GPU al 66 %):
- 29fa01f: 30 de 60 ejecuciones a solas.
- 7c167d9: 22 de 60.
- Un binario del 25-12 a las 15:57 (carpeta de t_9736fa99): 0 de 20.

**Sin saber:** qué commit de entre medias lo trajo, ni si influye que otro programa use la GPU. Primer paso: bisecar entre el 25-12 a las 15:57 y 29fa01f, alternando con el binario bueno en cada paso.

**Mirar:** si el tiempo de 0,08 µs es un kernel real o una marca de reloj mal emparejada. En el segundo caso, los perfiles de kernels cortos en CUDA mienten.

**Hecho cuando:** 0 fallos de 100 en cuda:0 sin aflojar el margen del test, y la causa escrita. Commit propio, integrar en `main` local, sin push.

### WebGPU en Firefox: fallos intermitentes de lectura en scripts/web.py

`t_4dcf42fd`

`scripts/web.py test --run ops@gpu:0 --firefox ...` falla a ratos en Firefox 162 (RTX 5060 Ti, Linux): «GPU readback failed», «GPU error: Out of Memory» o «Validation Error» en `get_bind_group_layout`, cada vez en una prueba distinta, y a veces arrastra a todas las siguientes. Chrome pasó siempre (3 de 3).

**No es de `t_65f34b0c`:** visto con y sin ese cambio. En la última tanda alternada (24-12-2026), sin él (f93297d) fallaron 4 de 6 y con él (c7051aa) 5 de 6. Horas antes, sin él habían pasado 11 de 11.

**Lo que se sabe:**
- Va por rachas. En la mala había otro worker usando la RTX y otro `web.py` a la vez.
- No basta con que falte memoria: falló con 7,7 GB libres y pasó con 45 MiB.
- Cargar solo la Radeon con SD Turbo no lo provocó.

**Por mirar:** si pasa con la GPU sin nadie más; si dos `web.py` a la vez se estorban (puertos, perfil, `target/web`); si Firefox pierde el dispositivo, y qué dice `device.lost`; si se arregla abriendo otra vez el dispositivo.

**Hecho cuando** se conoce la causa y pasan 20 de 20 en Firefox, o `web.py` distingue la pérdida del dispositivo de un fallo de forja y lo dice.

Reglas: forja es el centro común de los productos; lo genérico se arregla aquí. Worktree propio, integrar en `main` local, sin push («pendiente de subir» en el resumen).

**Nota de trabajo**

**Más datos, desde t_747fc705 (24-12-2026, 23:00-23:25, RTX 5060 Ti, Firefox 162).** Racha mala con control: `web.py test --run ops@gpu:0` por turnos entre 260c302, cuyo código de forja pasó en Firefox a las 18:23 (343 de 343), y 6970dea.

- **260c302:** falla 3 de 3. Una vez con 342 bien y «GPU readback failed»; dos sin empezar, con «OperationError: Not enough memory left» al abrir el dispositivo.
- **6970dea:** 2 de 2 sin empezar, con el mismo error; otra ronda acabó sin dar resultado. Antes, a solas, otras 4 pasadas fallaron igual.
- **No es la VRAM:** había de 13,7 a 14,4 GB libres antes de lanzarlo. Tampoco la RAM (56 GB disponibles) ni `/dev/shm` (vacío). La carga era de unos 60.
- Chrome pasó con 6970dea a las 22:59.

**Pendiente cuando se arregle:** repetir en Firefox el commit final de t_747fc705, que cambió `gpu/conv.rs` y `gpu/winograd.rs` después de la última vez que pasó ahí.

### WebGL: los cocientes no redondean igual que en la CPU (test behavior en la Radeon 880M)

`t_68691128`

Encontrado al cerrar t_d212b4ab. Es previo a esa tarjeta: falla igual en main 0aff907.

`tests/behavior.rs:58`, `elementary_functions_are_as_exact_as_on_the_cpu`, en Chrome 159 con WebGL 2 sobre ANGLE/Vulkan (Radeon 880M, RADV): "quotients by 0.003921569", 32 cocientes distintos de los de la CPU donde se esperan 0.

La división de GLSL no redondea al más cercano. `gpu.rs` ya lo corrige con `dv`; mirar si `webgl.rs` tiene un equivalente y por qué no basta en este controlador. No se ha probado con `--use-angle=gl-egl` ni en la RTX: puede ser solo de ANGLE sobre Vulkan.

Repetir: `FORJA_TEST_DEVICES=webgl cargo test --release --target wasm32-unknown-unknown --no-default-features --features gpu,webgl --test behavior` (docs/BACKENDS.md, "WebGL 2, sin WebGPU"), con `--use-angle=vulkan --enable-features=Vulkan` en una copia de webdriver.json.

Hecho cuando: el test pasa en WebGL con ANGLE sobre Vulkan y sobre EGL, sin aflojar la tolerancia, o docs/BACKENDS.md justifica el límite.

Regla de la familia: forja es el centro común; los productos no llevan kernels, lectores ni cuantizadores propios.

**Nota de trabajo**

El mismo fallo sale en Vulkan nativo, sin navegador: Radeon 880M (RADV), `tests/behavior.rs:58`, «quotients by 0.003921569», 8 cocientes distintos de 4096, siempre, con --release y con --profile quick (main 9d7418a). En la RTX por Vulkan pasa. El `dv` de gpu.rs no basta en RADV. Los workers no lo vieron porque su gpu:0 era la RTX. Arreglar los dos casos juntos.

**Nota de trabajo**

Incluye t_fe4b76a9, archivada por duplicada: GLSL ES 3.00 no tiene fma y ANGLE/Mesa pueden reasociar la corrección; si no se puede garantizar, demostrarlo y documentarlo.

### Vulkan en llvmpipe: la división entre 1/255 no redondea como la CPU

`t_a0178dff`

Visto en t_01541d63 (main da4fd82; src/ y tests/ iguales que en b561b6c, así que es anterior): `env -u VK_ICD_FILENAMES cargo test --profile quick -p forja-rs --test behavior` falla en `elementary_functions_are_as_exact_as_on_the_cpu`: «quotients by 0.003921569 on llvmpipe (LLVM 20.1.2, 256 bits) (Vulkan): 22 wrong». Falla 4 de 4 veces. Las matrices habituales solo prueban gpu:0 y gpu:1 y no lo ven.

En src/backend/gpu.rs la división pasa por `dv`; ver el commit 3d7d090 (corrección que sobrevive a Mesa). Leer el código generado antes de cambiar el shader.

Hecho cuando: ese test pasa en todos los dispositivos de Device::list(), llvmpipe incluido, con millones de pares aleatorios bit a bit contra la CPU. forja es el centro compartido de los productos: el arreglo va en el núcleo. Worktree propio, integrar en main local; los workers no pueden hacer push: dejar «pendiente de subir».

## 2. Decisiones de Alberto

### CUDA: productos con pesos cuantizados y activaciones en 8 bits (dp4a), para pasar a llama.cpp

`t_3f53b140`

**DECISIÓN DEL USUARIO, antes de empezar:** ¿acepta que en CUDA los productos con pesos cuantizados redondeen las activaciones a 8 bits? forja-rs ya lo hace en la CPU, con un error de hasta el 1 % del valor mayor. Hoy en CUDA el producto es exacto en `f32` (error < 5e-6).
- **Sí, por defecto:** es lo más rápido, pero cambia los textos con pesos cuantizados.
- **Sí, como opción:** exacto por defecto y rápido si se pide.
- **No:** cerrar esta tarjeta y dejar la proporción actual.

**De dónde sale**
t_48d4d7e7 (RTX 5060 Ti, llama.cpp b13548). Con 16 textos la proporción pasó de 0,23-0,26 a unos 0,7. En el perfil de `nsys`, los productos empaquetados son el 71-79 % del tiempo de GPU.

Límites medidos con `Q8_0` y 16 filas (banco propio, matriz 896x151936):
- El kernel de `f32` da unos 3 TMAC/s y lee los pesos a unos 200 GB/s, de los 448 de la tarjeta. No lo frena la memoria.
- Se probaron unas 15 variantes (otros tamaños de bloque, activaciones en memoria de grupo, `cvt.f32.f16`): ninguna mejoró más de un 15 %.

**Hipótesis, sin comprobar:** llama.cpp gana porque multiplica enteros de 8 bits con `dp4a` (4 productos por instrucción). Confirmarlo leyendo su fuente en CUDA antes de escribir nada.

**Diseño propuesto (sin probar)**
1. Pasar A a tramos de 32 códigos `int8` con una escala por tramo, como ggml y como la CPU de forja-rs.
2. Cada hilo suma un tramo entero en enteros: 8 `dp4a`, una conversión y una suma en `f32`. Con 4 valores por hilo no se gana nada: cada `dp4a` necesitaría su propia conversión.
3. Los 8 hilos que leen un tramo de 8 filas de W se lo intercambian con `__shfl_xor_sync`, para seguir leyendo líneas de caché enteras.
4. `dp4a` no existe en `compute_50`: el PTX tiene que ser de una arquitectura posterior, con el kernel actual como respaldo.

**Primer paso:** un prototipo aislado de `Q8_0` con 1, 4 y 16 filas. Si no baja de la mitad del tiempo actual, parar y apuntarlo.

**Dónde**
`src/backend/native/packed.c` y `packed.rs` (un programa por formato y número de filas; PTX con el test `build_packed_ptx`), `Driver::packed_rows` en `native/mod.rs`, tolerancias en `tests/dtypes.rs`. Todo en forja-rs, nada en los productos.

**Hecho cuando**
- `scripts/bench_batch.py` de inferllm-rs (con `bench_quiet.py --final`) llega a 1,0 o más con 1, 4 y 16 textos en Qwen2.5-0.5B y Qwen3-0.6B `Q8_0`, o el perfil demuestra qué lo impide.
- `scripts/logprob_agreement.py`: el acuerdo con `reference_f64.py` no es peor que el de llama.cpp.
- Suite en cpu, cuda:0, hip:0, opencl:0, gpu:0 y gpu:1; clippy limpio; docs/RESULTADOS.md, BACKENDS.md y PENDIENTE.md al día.

**Reglas**
Lo genérico va en forja-rs; los productos no llevan kernels propios. Worktree propio, integrar en `main` local. Sin push desde el worker.

**Nota de trabajo**

**Datos nuevos para la decisión de Alberto (de t_1b8355c6, 25-12-2026).** Leer un prompt de 512 tokens con menos bytes por activación, medido con un prototipo que no está en `main`:

| Modelo | 3 bytes (hoy) | 2 bytes | 1 byte | llama.cpp |
|---|---|---|---|---|
| 0.6B Q8_0, tokens/s | 24235 | 28313 | 29986 | 31546 |
| 4B Q4_K_M, tokens/s | 4087 | 4601 | 5266 | 6839 |
| 8B Q8_0, tokens/s | 2312 | 2791 | 2929 | 4111 |
| 0.6B, perplejidad | 22,1691 | 22,1685 | 22,6523 | 22,1552 |
| 4B, perplejidad | 14,4917 | 14,4920 | 14,7474 | 14,5163 |
| 8B, perplejidad | 9,1278 | 9,1281 | 9,1903 | 9,1284 |

- **Recomiendo no pasar a 8 bits:** pierde precisión y sigue sin alcanzar a llama.cpp. El byte único del prototipo usa una escala por fila; con una por bloque, como llama.cpp, perdería menos.
- **Dos bytes** suben la lectura un 13-21 % y no cambian la perplejidad de forma medible. Sería razonable como opción.
- **Para generar ya no hace falta:** desde t_682a8632 forja iguala o supera a llama.cpp siendo exacto, así que la meta original de esta tarjeta está cumplida.

**Nota de trabajo**

**Corrección a la tabla de mi comentario anterior: velocidades nuevas** tras afinar la atención (forja-rs 4876670). La perplejidad no la he repetido; el cambio no toca la precisión de los productos.

Proporción con llama.cpp al leer 512 tokens:

| Modelo | 3 bytes (hoy) | 2 bytes | 1 byte |
|---|---|---|---|
| 0.6B Q8_0 | 0,83 | 0,98 | 1,04 |
| 4B Q4_K_M | 0,61 | 0,70 | 0,81 |
| 8B Q8_0 | 0,57 | 0,70 | 0,74 |

**Dos bytes** ganan ahora un 14-22 % sin cambio medible de perplejidad. La recomendación es la misma: exacto por defecto, y dos bytes como opción si interesa.

**Nota de trabajo**

Alcance ampliado (26-12): aquí se decide también si leer prompts en CUDA ofrece activaciones de 16 bits como opción, apagada por defecto. Prototipo de t_1b8355c6: 0,98 / 0,70 / 0,70 de llama.cpp, medido antes de las mejoras exactas de t_d1d79899; hay que repetirlo. No arrancar hasta que Alberto responda.

### Vulkan nativo: grabar y enviar las órdenes con ash sobre el dispositivo de wgpu

`t_79a6142a`

**Bloqueada a la espera de que el usuario decida si compensa.** No empezar sin su sí.

**De dónde sale:** t_df181b39 (informe y programa de prueba adjuntos allí). En la RTX 5060 Ti, `relu` de 16,8 M y leer un número:

| Forma | µs sobre CUDA (352) | Razón |
|---|---|---|
| Vulkan directo | +4 | 1,01 |
| Dispositivo de wgpu, grabando y enviando con `ash` | +8 | 1,02 |
| wgpu, órdenes grabadas con `as_hal_mut` | +13-14 | 1,04 |
| wgpu normal | +22-23 | 1,06 |

**Qué se ganaría en forja (calculado, no medido):** `relu` de 1,06-1,07 a 1,02-1,05; `layer_norm` de 1,10 a 1,05-1,08; `f16 silu` de 1,18-1,23 a 1,10-1,18. `f16` NO llegaría a 1,05. Es un coste por envío: con varias operaciones seguidas apenas se nota.

**Qué cuesta:** wgpu 31 no da acceso a sus tuberías ni a sus grupos de enlace. Hay que crear con `ash` las tuberías (SPIR-V de naga) y los descriptores, poner las barreras a mano y mantener vivos los búferes hasta que acabe la GPU. Es un segundo camino de envío, solo en Vulkan nativo; el navegador, Metal y DX12 siguen igual.

**Decisiones previas:** (1) si compensa; (2) `as_hal_mut` o envío propio. Con envío propio, nadie más puede usar la cola a la vez: mirar `Gpu::from_wgpu`, donde el programa comparte la suya.

**Primer paso si se aprueba:** un prototipo solo con los kernels elemento a elemento, y medir antes de seguir.

**Hecho cuando:** `act relu`, `elem add` y `elem exp` a razón <= 1,05 frente a CUDA en la misma RTX; ninguna fila de Vulkan empeora más de un 5 % en la RTX ni en la Radeon 880M; suite en verde en las dos, con las capas de validación de Vulkan sin errores.

**Nota de trabajo**

**DECISIÓN PARA ALBERTO (26-12): ¿se hace el envío con `ash`, o se acepta el límite de wgpu en la RTX?** De esto depende cerrar t_1e9f4efc, y detrás la auditoría t_2aa4c1e9. El juez rechazó hoy el cierre por estas filas.

**Cómo está Vulkan en la RTX** (`main` ea5f5a9; PyTorch con CUDA en la misma tarjeta; 16,8 M valores; 5-6 rondas por turnos, sin `--final`):

| Filas | Razón | De más |
|---|---|---|
| `f32` e `i32` sencillas, activaciones | 1,03-1,09 | ~0,02 ms |
| `f16` y `bf16` de dos tensores o de conversión | 1,08-1,09 | ~0,02 ms |
| `f16` y `bf16` de un tensor | 1,15-1,17 | ~0,025-0,03 ms |
| `int to u8` | 1,17-1,21 | ~0,035 ms |

El coste es por medida: en t_1e9f4efc, cuatro `relu` seguidas daban 1,03. En la Radeon no se nota (1,00-1,06).

**Descartado hoy:** dar 8 valores de 16 bits (o 16 de un byte) a cada invocación en vez de 4. Gana un 1-2 % en `f16`, nada en `int to u8`, y la Radeon pierde alrededor de un 1,5 %.

**Las dos salidas:**
1. **Aceptar el límite.** Completar esta tarjeta diciéndolo y anotar en t_1e9f4efc que se acepta. **Es lo que recomiendo:** en un modelo real, con muchas operaciones por envío, apenas se nota, y `ash` añade un segundo camino de envío que mantener.
2. **Hacerlo.** Desbloquear esta tarjeta. Calculado, no medido: `relu` 1,02-1,05, y `f16` de un tensor 1,10-1,18. Es decir, `f16` seguiría sin llegar a 1,05.

## 3. Velocidad de las operaciones

### Media precisión: filas que siguen por detrás sin prueba del límite (HIP, Vulkan, OpenCL)

`t_e078508a`

Continúa t_d7d7940d (forja-rs c34343b, 26-12-2026). Estas filas pasan de 1,05 veces la referencia y NO tienen prueba de que sea un límite. Medidas orientativas, perfil quick, FORJA_FUSION=off, ms: forja / mejor PyTorch.

**HIP, Radeon 880M** (referencia: la mejor de torch-hip-880m.txt y torch-hip-880m-tuned.txt)
- conv2d f16 dilatada 8x256: 8,3 / 5,5. MIOpen con memoria de sobra dio 7,15; sin ella elige un algoritmo de 1,1 s. Hipótesis: el modo ajustado de PyTorch usa otra versión de MIOpen o parámetros buscados.
- conv2d f16 3x3 salto 2: 0,90 / 0,73. bf16 conv2d 3x3 2x320: 2,8 / 2,3.
- conv2d f16 7x7 exacta: 3,9 / 2,4 (con set_tf32: 2,3). 3x3 1x512 con set_tf32: 8,2-9,7 / 8,1.
- small 100 matmul 64x256: 1,8 / 1,6.

**Vulkan, Radeon 880M**
- f16 lineal 16x1024: 39 / 26, aunque matmul f16 2048 va a 1,07. Mirar por qué no escala: la hipótesis es la caché, por el orden de los grupos.
- bf16 matmul 1024 y 2048: 0,82 / 0,45 y 5,1 / 2,35. El kernel solo ya tarda 0,34 y 3,4; faltan 0,45 y 1,7 en escalas y copias (units_scale_*, units_tiles_*), que se leen valor a valor: vector_tiles solo existe para f16.
- conv2d f16 7x7 5,6 / 2,4; 1x1 3,6 / 1,6; dilatada 9,9 / 5,5; 3x3 2x320 3,6 / 1,13 (exacta, por Winograd en f32).

**Vulkan, RTX 5060 Ti** (contra PyTorch en CUDA)
- conv f16: 3x3 2x320 0,52 / 0,36; salto 2 0,20 / 0,13; dilatada 1,13 / 0,96; conv3d 0,97 / 0,79; bf16 conv 0,64 / 0,36.
- matmul long inner 0,075 / 0,038; TF32 1024 0,15 / 0,11; grad linear con TF32 5,4 / 4,7.

**OpenCL, RTX**: conv f16 entre 1,07 y 1,7; long inner 0,08 / 0,038; TF32 4096 6,9 / 5,6.

**Con prueba, no repetir:** f16 y bf16 1024/2048 en Vulkan RTX (el kernel solo ya tarda más que PyTorch entero); f32 exacto en Vulkan RTX (solo las sumas, 9,0 ms en 4096, contra 8,08); conv f16 3x3 2x320 en CUDA (1,07 con cuDNN 9.29, 1,00 con la 9.28.1 de PyTorch); 3x3 f16 exactas en HIP (el Winograd de MIOpen se aparta 5e-4, por eso va tras set_tf32).

Reglas: las comunes de t_d7d7940d. No aflojar tolerancias ni cambiar la forma de medir. Worktree propio. Tests: half, torch_ops, gpu_agreement, autocast en el dispositivo tocado y cpu. Merge con --ff-only en main local, sin push.

Hecho cuando cada fila de arriba está a 1,05 o menos, o tiene la prueba del límite (perfil del kernel, lo intentado con números).

**Nota de trabajo**

**Cifras que sustituyen a las del cuerpo** (27-12, forja-rs 3cacf59, `--release`, `--final --all`, dos rondas; razón contra el modo más rápido de PyTorch). Listado al día: `python3 scripts/ops_table.py --check matmul "bf16" "conv2d f16" "conv1d f16" "conv3d f16" "small 100 matmul" "grad linear"`.

- **HIP:** con `set_tf32`, conv2d f16 dilatada 1,08; small 64x256 1,11. Exactas: 3x3 2x320 1,90, 1x512 1,62, 7x7 1,51.
- **Vulkan, Radeon 880M:** bf16 matmul 1,38-1,39; bf16 conv 1,66; conv f16 3x3 2x320 1,55, 1x512 1,30, 1x1 1,30, 7x7 1,29, paso 2 1,15; small 64x256 1,21.
- **Vulkan, RTX:** long inner 2,10; bf16 1024 2,12; thin 1,80 (con TF32 no se midió bien, repetir); bf16 conv 1,75; f16 1024 1,68; paso 2 1,44; 3x3 2x320 1,40; conv3d 1,23; matmul 1024 con TF32 1,12.
- **OpenCL, RTX:** entre 1,07 y 1,94; las peores, long inner, bf16 1024, f16 1024 y paso 2.

**Ya resuelto, no repetir:** lineal f16, dilatada, conv1d y conv3d en Vulkan sobre la Radeon; 1x1 y paso 2 en HIP.

**Pistas:**
- Kernels por franjas que caben en la caché: `gpu/pixels.rs` y `STRIP` en `gpu/units.rs`. Las convoluciones `bf16` en Vulkan aún van por Winograd en `f32`.
- La dilatada en HIP baja a 5,3-5,8 ms con el MIOpen de ROCm 7.13; con el 7.14 instalado tarda 6,0.
- `strata` ocupaba 15 de los 16 GB de la RTX: `matmul scores` no cabía.

**Nota de trabajo**

**Cifras que sustituyen a todas las anteriores** (27-12, forja-rs 84ca7cb, `--release --final --all`, RTX libre; razón contra el modo más rápido de PyTorch). La RTX está libre hasta las 00:05 del 28: **empieza por ella.** Listado: `python3 scripts/ops_table.py --check matmul f16 bf16 "conv2d f16" "conv1d f16" "conv3d f16" "small 100 matmul" "grad linear"`.

- **CUDA:** cumple entera (la lineal `f16`, en el límite: 1,05).
- **OpenCL, RTX:** paso 2 1,56; 3x3 2x320 1,40; bf16 conv 1,38; bf16 2048 1,18; f16 2048 1,15; 1x512 1,13; f16 sum 1,11; f16 1024, conv1d, bf16 1024, scores y lineal, 1,06-1,07.
- **Vulkan, RTX:** bf16 1024 2,14; long inner 1,75; f16 1024 1,74; f16/bf16 sum 1,66/1,56; bf16 conv 1,50; bf16 2048 1,42; paso 2 1,34; 3x3 1,32; f16 2048 1,29; conv3d 1,25; matmul 1024 1,23; lineal 1,12; thin 1,10; dilatada 1,07. Las de 16 bits elemento a elemento (1,07-1,16) son 0,02-0,03 ms de envío.
- **HIP:** dilatada 1,11 (por turnos 1,15); bf16 conv 1,11; 1x512 1,07; paso 2 1,06.
- **Vulkan, Radeon:** bf16 conv 1,92; 3x3 2x320 1,69; 1x512 1,58; bf16 2048/1024 1,50/1,47; 7x7 1,49; paso 2 y small 64x256 1,18; 1x1 1,16.

Las de la Radeon suben porque PyTorch, medido otra vez, va hasta un 23 % más rápido de lo que decía la tabla. **Mide por turnos:** la misma fila cambia un 10-28 % de una tanda a otra.

**Idea con más recorrido (sin probar), Vulkan en la Radeon:** Winograd F(4x4) con los productos en las unidades de matrices. Hoy la bf16 3x3 va en `f32`: 1,86 ms de productos y 1,94 de transformaciones, de 4,0. En `f16` sería menos exacto, como el de MIOpen: solo tras `set_tf32`; en `bf16` puede ir por defecto, como ya hace HIP.

**Probado hoy, no repetir** (Vulkan RTX, salvo que se diga):
- Productos: grupos de 1x1 a 4x2 subgrupos, y leer una matriz o las dos en su sitio. Solo gana la segunda, si pasa de 16 MB y con 1024 filas o menos (ya integrado).
- Convoluciones: subgrupos lado a lado, 17 formas de bloque por píxeles, cargar por adelantado, copia de la imagen con grupos más grandes y franjas de 256 KiB a sin límite. Lo mejor está integrado.
- Kernel solo, sin copias: 3x3 2x320 0,428 ms y conv3d 0,967, más que PyTorch entero (0,364 y 0,794).
- OpenCL: prototipos en CUDA (`t_d7d7940d/clmma/{tile,place}.cu`) dan 0,375-0,385 ms en f16 2048; el de OpenCL, 0,417. Ahí queda como mucho un 8 %.

### Matrices y convoluciones en f16, bf16 y TF32

`t_d7d7940d`

Filas `matmul *` y las que llevan `f16`, más un modo TF32. En CUDA (ms, forja / PyTorch): matrices f16 2048 1,57 / 0,37; lineal f16 12,2 / 2,8; conv3d f16 9,5 / 0,80; conv2d f16 con salto 0,56 / 0,13; dilatada 3,6 / 0,98; 1x1 2,5 / 0,70; conv1d 3,7 / 1,06. En f32: matrices 4096 9,9 / 8,1 exacto / 5,6 con TF32; matriz por vector 0,29 / 0,17; producto escalar 0,70 / 0,33. En Vulkan, matrices f32 4 veces y f16 11-13 veces por detrás de CUDA.

Lo que hay: `native/half.rs` y `native/cublas.rs` usan cuBLAS solo bajo `autocast`; el PTX propio no llega a los tensor cores.

Hacer: usar siempre el camino rápido cuando los tensores ya son f16 o bf16, sin pedir autocast; modo TF32 por dispositivo (`Device::set_tf32` o parecido, y en `Setup`), apagado por defecto en matrices como en PyTorch, documentando la precisión; comprobar por qué el f32 exacto queda un 12-27 % por detrás. Convoluciones en media precisión: decidir entre llevarlas a producto de matrices con cuBLAS o cargar cuDNN en tiempo de ejecución si está instalado (sin exigir el SDK). En Vulkan mirar `VK_KHR_cooperative_matrix` y f16 nativo; en HIP, rocBLAS cargado en tiempo de ejecución. En f16 de CPU ya ganamos.
Está en marcha `t_48d4d7e7` (productos empaquetados en CUDA): no tocar `matmul_packed`. La tarjeta `t_1054f30e`, pausada, puede tener trabajo útil en su worktree: revisar `git log main..HEAD` antes de empezar.

**Nota de trabajo**

**Integrado en `main` local (680b132, 27-12). Vulkan en la RTX: `f16` y `bf16` con matrices de un grupo entero, y buffers alineados.** Orientativo, perfil `quick`, `FORJA_FUSION=off`, ms: antes / ahora / PyTorch más rápido.

| Vulkan, RTX 5060 Ti | antes | ahora | PyTorch |
|---|---|---|---|
| matmul f16 1024 | 0,104 | 0,088 | 0,061 |
| matmul f16 2048 | 0,474 | 0,401 | 0,367 |
| lineal f16 | 3,18 | **2,88** | 2,83 |
| bf16 matmul 1024 | 0,135 | 0,086 | 0,062 |
| bf16 matmul 2048 | 0,513 | 0,402 | 0,360 |
| conv2d f16 3x3 2x320 | 0,489 | 0,394 | 0,364 |
| bf16 conv2d 3x3 2x320 | 0,546 | 0,402 | 0,363 |
| conv2d f16 1x512 | 1,92 | **1,85** | 1,82 |
| conv2d f16 dilatada | 1,05 | **1,00** | 0,963 |
| conv3d f16 | 0,969 | **0,827** | 0,794 |
| conv2d f16 paso 2 | 0,180 | 0,180 | 0,132 |

En negrita, a 1,05 o menos. Las tablas se regeneran al final, con `--release --final`.

- **Rectifico:** la documentación decía que `bf16` nativo no se podía desde wgpu 31. Sí se puede: el dispositivo se abre con `VK_NV_cooperative_matrix2` y `VK_KHR_shader_bfloat16` a través de `wgpu-hal`, y los shaders van en SPIR-V ya compilado (`assets/vulkan`).
- **Aviso para todas las tarjetas:** wgpu dejaba los buffers fuera de las líneas de la caché, y el mismo kernel tardaba entre un 3 y un 15 % más según el orden de las reservas. Las comparaciones en Vulkan sobre la RTX hechas antes de este commit llevan ese ruido.
- **Pruebas:** `half` (30, dos nuevos), `autocast`, `torch_ops`, `gpu_agreement` y `tensor_ops` en gpu:0, gpu:1 y cpu; `decoder` y `device` en gpu:0; `half` en cuda:0 y opencl:0; `half` y `fusion` con `FORJA_FUSION=wait`; `forja-remote` (half, autocast, conv) en gpu:0; clippy limpio; compila para wasm, Windows, macOS y Android. Sin pasar: suite completa y navegadores.

**Lo que queda en esas filas:** en 1024, el kernel tarda 0,058 ms y el resto, unos 30 µs, es de copiar, enviar y leer. **Sigo con ese coste fijo de wgpu**, que retrasa todas las filas cortas de Vulkan.

**Nota de trabajo**

**Integrado en `main` local (a3056bb, 27-12). Vulkan: forja graba y envía él mismo sus kernels, sin el codificador de wgpu** (`gpu/direct.rs`). Cada espera cuesta unos 20 µs menos, y eso alcanza a **todas las familias**, no solo a esta tarjeta.

**RTX 5060 Ti**, mismo binario por los dos caminos, 413 filas, dos rondas (`quick`, `FORJA_FUSION=off`, orientativo):

| Filas que tardan | tiempo nuevo / anterior |
|---|---|
| menos de 0,1 ms (42) | 0,77 |
| 0,1 a 0,3 ms (83) | 0,91 |
| 0,3 a 1 ms (186) | 0,94 |
| más de 1 ms (102) | 0,97 |

- **Por encima de 1,05 contra el PyTorch más rápido, en esa misma ronda:** en esta tarjeta, de 24 a **19** de 32 filas. En las demás, de 139 a **58** de 363.
- **Peor en más de un 5 %:** tres filas en esa ronda. Repetidas a solas, `qr 256 of 32` queda en 1,05 y las dos `svd` en 1,02 y 0,99.
- **Subidas de 64 KiB a 2 MiB:** casi la mitad de tiempo (1 MiB: 0,42 → 0,23 ms).
- **Radeon 880M:** sin cambio apreciable en las 7 filas medidas (0,98-1,04).

| ms | antes | ahora | PyTorch |
|---|---|---|---|
| matmul f16 1024 | 0,085 | 0,073 | 0,061 |
| matmul f16 2048 | 0,403 | 0,384 | 0,367 |
| bf16 matmul 2048 | 0,405 | 0,384 | 0,360 |
| long inner | 0,072 | 0,061 | 0,038 (TF32) |
| conv2d f16 paso 2 | 0,178 | 0,165 | 0,132 |

- **Para comparar:** `FORJA_DIRECT=0` vuelve a wgpu. Los navegadores, macOS, Android y `Gpu::from_wgpu` siguen con wgpu.
- **Pruebas:** suite completa del paquete raíz en gpu:0 y gpu:1, con y sin `FORJA_FUSION=wait`: 703 de 703 las cuatro veces. `forja-remote`, 365 de 365 en las dos. Eso fue antes del rebase; después, `half`, `device`, `autocast` y `gpu_agreement` en gpu:0, gpu:1, cuda:0 y opencl:0, y clippy limpio. Dos tests nuevos: subidas de cada tamaño y seis hilos en un dispositivo. Navegadores, sin pasar.
- **Límite de lo comprobado:** la capa de validación de Khronos no detecta una barrera que falte (quité una y calló). Los tests sí: fallaron 13 de 16 en `decoder`.

**ROJO EN `main`, no es de este commit:** `half::windows_are_found_with_any_geometry` (llegó con b6021ba) falla en cuda:0 **si cuDNN está cargado**: 3 de 3 veces en eda9028 limpio, y 0 de 3 sin él. Es `[2,40,16,16]` por `[64,5,5]` en `F32` con TF32: -8,9984 en vez de -9. Para quien lleve b6021ba: decidir si esa forma debe ir por cuDNN o si el margen del test (1e-3 absoluto) es menor que lo que promete TF32. No lo he tocado.

**Sigo con** las peores que quedan en la RTX: suma por el último eje en `f16`/`bf16` (1,55 y 1,43), long inner (1,61) y conv `f16` con paso 2 (1,26). Aparte, el `f32` exacto (1,8-2,0) se compara con PyTorch en TF32.

**Nota de trabajo**

**Integrado en `main` local (a4b4d3a y ec1539e, 27-12). Vulkan: eje interior largo y convoluciones de 16 bits.** Orientativo, `quick`, `FORJA_FUSION=off`, ms.

**RECTIFICO el comentario anterior:** el «de 24 a 19 de 32 filas» de esta tarjeta solo contaba parte de las filas `f16`/`bf16`. Medidas las 57 en la RTX con todo lo integrado, **quedan 32 por encima de 1,05**. Con el codificador de wgpu y los mismos kernels eran 46.

| RTX 5060 Ti | antes | ahora | PyTorch |
|---|---|---|---|
| matmul long inner (`f32` exacto) | 0,061 | 0,043 | 0,038 (TF32) |
| conv2d f16 3x3 2x320 | 0,384 | **0,370** | 0,364 |
| bf16 conv2d 3x3 2x320 | 0,387 | **0,366** | 0,363 |
| conv2d f16 1x512 | 1,811 | **1,697** | 1,824 |
| conv2d f16 dilatada | 0,980 | **0,927** | 0,963 |
| conv1d f16 | 1,020 | **0,987** | 1,056 |
| conv3d f16 | 0,793 | **0,778** | 0,794 |
| conv2d f16 paso 2 | 0,167 | 0,145 | 0,132 |

En negrita, a 1,05 o menos. Son sin `set_tf32`, por el camino exacto. En la Radeon, long inner baja de 0,544 a 0,433.

**Aviso para quien pruebe matrices cooperativas:** con lados que la tarjeta no admite no hay error. El kernel parece casi el doble de rápido y da números equivocados. Me pasó con 64x16 y 256 hilos. Hay que comparar valores. Está en `docs/BACKENDS.md`.

**Lo que queda en la RTX con Vulkan** (32 filas):
- `f32` exacto contra PyTorch en TF32: 5 filas, 1,85-2,02. Falta medirlas hoy con `set_tf32`; en la tabla de esta mañana ya ganaban todas menos 1024 (1,23).
- Suma por el último eje: 1,47 en `f16` y 1,35 en `bf16`. Trasposición: 1,29 y 1,28.
- Productos de 1024: 1,24 en `f16` y 1,21 en `bf16`. Long inner, 1,17. Paso 2, 1,12.
- El resto, entre 1,05 y 1,13: sobre todo operaciones elemento a elemento de unos 0,2 ms.

**Pruebas sobre ec1539e:** `half`, `device`, `autocast`, `torch_ops`, `gpu_agreement`, `aggregate` y `fusion` en gpu:0 y gpu:1, y clippy limpio. Antes del rebase, `forja-remote` (half, autocast, conv) en gpu:0. La suite completa se pasó en a3056bb, **no** se ha repetido sobre estos dos commits. Sigue el rojo de `windows_are_found_with_any_geometry` en cuda:0 con cuDNN, que viene de b6021ba.

**Siguiente:** suma y trasposición en 16 bits, las filas de 1024, y después OpenCL.

### Convoluciones f32, pooling y ampliar imágenes, con sus gradientes

`t_1629ba8f`

Filas `conv*` sin f16, `grad conv*`, `pool *`, `grad max_pool` y `resize *`. En CUDA (ms, forja / PyTorch exacto / con TF32): conv3d 9,1 / 5,2 / 1,7; transpuesta 2,7 / 1,7 / 1,0; 1x1 1,5 / 1,1 / 1,0; por canal 7x7 2,75 / 2,3; ampliar 17 / 2,9-4,0; avg_pool 4,2 / 0,74; media global 2,1 / 0,50; grad conv2d 7x7 con salto 17,4 / 4,3; grad por canal 16,2 / 8,3; grad conv3d 24,5 / 15,9 / 7,7. Ya ganamos en 3x3 con salto 1: no perderlo. En Vulkan ampliar tarda 91 ms.

**Fallo:** en Vulkan (RTX), conv2d 7x7 por canal de 16x384x56x56 termina en pánico al reservar un buffer (`gpu.rs:696`); también en f16 y con gradiente. Arreglarlo primero, con un test.

Hacer: kernels directos de ampliar (vecino, bilineal, bicúbico; los dos ejes de una vez), avg_pool y media global; conv3d y las de salto por el mismo producto que conv2d o con Winograd donde sirva. En CPU, también contra onnxruntime (lo de `t_b8994898`: resnet18 88 / 46 ms, mobilenetv2 18,5 / 8,7).
**Reparto:** `t_747fc705`, en marcha, lleva a WGSL conv2d, pooling, normalización y LSTM: en Vulkan, leer su rama `wt/t_747fc705` y no repetirlo. La media precisión y TF32 son de la tarjeta de f16.

**Nota de trabajo**

**Integrado en `main` local: b42f340** (con 5cde6e3), pendiente de subir. ms, antes / ahora / PyTorch. HIP 880M de la primera tabla: `--final`; el resto, orientativo.

| Fila | HIP (880M) |
|---|---|
| conv2d 5x5 | 19,5 / **6,5** / 6,75 |
| conv2d 7x7 con salto | 6,6 / **2,67** / 2,71 |
| conv2d 3x3 2x320 | 3,45 / **2,4** / 2,62 |
| 32 grupos | 4,3 / **1,65** / 2,06 |
| grad conv2d 3x3 2x320 | 13,2 / 11,2 / 9,45 |

| Fila | CUDA | HIP | OpenCL (RTX) |
|---|---|---|---|
| grad grid_sample | 0,357 / **0,226** / 0,300 | 2,17 / **0,87** / 1,21 | 0,445 / **0,234** / 0,300 |

- **Cómo:** 5x5, 7x7 y 3x3 en HIP van por MIOpen (Winograd determinista y sin memoria de trabajo) si está instalado. Sin él siguen los kernels propios.
- **Pruebas:** 238 bien y 0 mal en cada uno de hip:0, cuda:0, opencl:0, cpu, gpu:1, xdna y gpu:0; servidor remoto en CPU, 394 bien y 0 mal.

**CUDA, para la auditoría:** la referencia más rápida de PyTorch usa TF32 y cuDNN, que PyTorch trae incluido y esta máquina no tiene instalado. Con `--tf32` y `FORJA_CUDNN_LIB`, forja también llega (orientativo, forja / PyTorch): 3x3 con salto 0,217 / 0,232; su gradiente 0,764 / 0,795; 5x5 1,488 / 1,492; 32 grupos 0,966 / 0,959. **Sin cuDNN, `--tf32` es más lento que el modo exacto** en la 3x3 con salto: 0,83 contra 0,43.

**En marcha:** 1d transpuesta por cuDNN, gradiente del núcleo por MIOpen, media adaptativa, y `backward_to` (solo los gradientes pedidos, como `torch.autograd.grad`).

**Nota de trabajo**

**Integrado en `main` local: 9b7aecd**, pendiente de subir. ms, orientativo salvo donde se indica:

| Fila | Dispositivo | Antes | Ahora | PyTorch |
|---|---|---|---|---|
| conv1d transpuesta (TF32 con cuDNN) | CUDA | 1,32 | **0,905** | 0,916 |
| grad conv2d transpuesta | CUDA | 0,54 | **0,29** (exacto 0,41) | 0,29 (exacto 0,45) |
| grad conv2d transpuesta | HIP | 4,14 | **3,14** | 3,56 |
| grad conv2d transpuesta | CPU | 5,48 | **4,69** | 4,49 |
| media adaptativa 7x7 | CUDA / OpenCL | 0,59 / 0,60 | **0,55 / 0,56** | 0,54 |
| media global | HIP | 3,24 | **2,95** | 2,90 |
| grad conv2d 3x3 2x320 (`--final`) | HIP | 11,5 | 9,9-10,7 | 9,35 |

- **`Tensor::backward_to(&[..])`, nuevo:** calcula solo los gradientes pedidos, como `torch.autograd.grad`. PyTorch ya medía así las filas `grad`; forja calculaba además el gradiente de la imagen. `examples/ops` lo usa ahora en las filas que piden un solo gradiente: **parte de la mejora de la transpuesta viene de hacer menos trabajo, no de un kernel más rápido.**
- **Tabla:** `ops_table.py` acepta `forja-cuda-tf32`, para comparar TF32 con TF32. Hace falta `FORJA_CUDNN_LIB`.
- **Descartado, con números:** leer las ventanas de cuatro en cuatro (igual), un grupo por fila de ventanas (0,59 → 0,79) y reservar bloques de memoria mayores en HIP (igual).

**Pruebas en 9b7aecd:** seis ficheros en cada uno de hip:0, cuda:0, opencl:0, cpu, gpu:1, xdna y gpu:0, sin fallos; servidor remoto en CPU, sin fallos. `training` también en cuda:0, hip:0 y gpu:1; reanudar un entrenamiento (`forja-train`) da los mismos bits en CPU. clippy, wasm32 y sin `std`, bien.

**En marcha:** medida final (`--final --all`) de todas las filas en CPU, HIP, CUDA y OpenCL.

**Nota de trabajo**

**Integrado en `main` local: 1b78901 y 29fa01f.** PENDIENTE DE SUBIR (de esta tarjeta, 26 y 27-12): 2e559b7, b42f340, 9b7aecd, 2bd78e4, 1b78901, 29fa01f.

**Contra onnxruntime en CPU: cumple.** ms, mejor de 6 rondas alternadas, `--final --all`, con copia de control:

| Modelo | Hilos | forja | control | onnxruntime | Razón |
|---|---|---|---|---|---|
| resnet18-v1-7 | 1 | 24,91 | 24,85 | 24,71 | 1,01 |
| resnet18-v1-7 | 10 | 4,23 | 4,10 | 5,70 | 0,74 |
| mobilenetv2-12 | 1 | 4,79 | 4,80 | 5,15 | 0,93 |
| mobilenetv2-12 | 10 | 1,34 | 1,26 | 1,44 | 0,93 |

Corrige mi resumen rechazado, que decía que iban por detrás: era un dato viejo. Lo arregló t_75eacbee.

**Filas f32 a 1,05 o menos (50 por dispositivo), en 1b78901:** CUDA 50 (5 con TF32 y cuDNN), CPU 49, HIP 46, OpenCL 44. Las tablas de `docs/operaciones` y `OPERACIONES.md` ya tienen estos tiempos, y hay una nueva, `forja-cuda-tf32`.

**Pánico de Vulkan (7x7 por canal):** arreglado, con test (`a_large_depthwise_convolution_fits`) pasado en gpu:0 y gpu:1.

**De paso:** `main` no compilaba solo para CPU desde d0b0ce6 (otra tarjeta). Ya compila; quedan dos avisos de código sin usar en `activations.rs` que harían fallar a clippy en esa variante. No los he tocado.

**Pruebas:** 1b78901, seis ficheros en los siete dispositivos y servidor remoto en CPU, sin fallos. 29fa01f (docs y una condición de compilación), lo mismo en cpu, cuda:0 y hip:0. Sin suite completa.

**Lo que falta:**
1. **HIP, 4 filas:** grad 3x3 1,19; 7x7 con salto 1,16; 5x5 1,06; avg 3x3 1,05. Las tres primeras van por MIOpen y varían de un proceso a otro; causa sin encontrar. Ojo: la mayoría de las pruebas de esa variación (t_24f50ae2) son de después de las 00:05, con aiRouter ya en la Radeon. Hay que repetirlas.
2. **OpenCL, 6 filas:** 5 contra PyTorch en TF32 (1,19-1,89) y deformable 1,07. No está probado que sea un límite. Sigue en t_a485c17d.
3. **CPU, conv2d 3x3 con salto:** 1,19 en la tabla, pero por turnos con PyTorch forja gana las tres rondas (4,3-4,5 / 5,8-5,9).

### Vulkan y WebGPU: convoluciones, pooling, grid_sample y ampliar imágenes, con sus gradientes

`t_763fc4c0`

Sale de `t_1629ba8f`, que se queda con CUDA, HIP, OpenCL y CPU. Esta lleva las mismas filas (`conv*`, `pool *`, `resize *`, `grid *`, `affine_grid`, `unpool` y sus gradientes) **solo en Vulkan y WebGPU, RTX y Radeon**. Meta: <= 1,05 veces la referencia (en la RTX, PyTorch con CUDA; en la Radeon, PyTorch con ROCm).

**Punto de partida (RTX, b699c95, orientativo):** 9 de 40 filas cumplen y faltan 9 gradientes por medir. Lo peor: grid nearest 9,7x; bicubic 7,9x; affine_grid 6,0x; conv1d transpuesta 3,7x; 3x3 de 28x28 3,1x; transpuesta 3,0x; 3x3 con salto 2,9x; 1x1 2,6x. Lista completa: `python3 tools/rtxtable.py` en el espacio de `t_1629ba8f` (lee `rtx.log`); lee también su último comentario.

- Empezar midiendo lo que falta y la Radeon, y perfilar antes de tocar.
- `f16`, `bf16` y TF32 en Vulkan son de `t_d7d7940d` (`gpu/units.rs`): no tocarlos.
- En la 880M hubo cuelgues por Vulkan sin causa conocida: si ocurre, anotar qué kernel corría.

**Reglas (usuario: «apura, pruebas al final»):** todo en forja-rs, worktree y CARGO_TARGET_DIR propios. Primero lo que va más de 2x por detrás. Integrar en `main` local por partes, sin push: rebase, clippy, tests de tu familia en cpu y en el dispositivo cambiado, y `git merge --ff-only` en el mismo guion. Sin suite completa. Medir con `python3 ~/proyectos/forja-rs/scripts/bench_quiet.py` (orientativo); las medidas finales y las tablas son de la auditoría. No aflojar tolerancias. NO bloquees para preguntar si sigues: la respuesta es sí hasta llegar a 1,05 o tener la prueba del límite. Los comentarios solo se ven si relees la tarjeta: hazlo (kanban_show) antes de cada integración. La RTX está libre hasta el 26 a las 00:05.

**Nota de trabajo**

**Medida final en la RTX: 48 de 51 filas en 1,05 o menos** (código 562cc6a; al empezar, 9 de 40).

ms, forja / PyTorch f32 exacto, `--release`, mejor de 4 rondas, orientativo. «Antes» es 54310fb, el primer intento de cierre:

| Fila | Antes | Ahora | PyTorch | Razón |
|---|---|---|---|---|
| conv1d transpuesta | 1,49 | 1,17 | 1,29 | 0,90 |
| grad transpuesta 4x4 | 0,54 | 0,43 | 0,45 | 0,96 |
| grad grid_sample | 0,355 | 0,234 | 0,300 | 0,78 |
| roi_align | 0,287 | 0,195 | 0,202 | 0,96 |
| grad 7x7 con salto | 4,70 | 4,33 | 4,28 | 1,01 |
| grad 3x3 con salto | 1,77 | 1,55 | 1,31 | 1,19 |

**Por encima de 1,05:**
- **Pequeña 28x28 (1,68x), límite probado:** en Vulkan leer un número ya cuesta 0,0172 ms; PyTorch hace la convolución entera en 0,0164.
- **Media global (1,07x), límite probado:** el núcleo lee a 413 de 448 GB/s, el ritmo de PyTorch. El resto son los 0,028 ms fijos de una operación en wgpu.
- **Grad 3x3 con salto (1,19x), abierta:** no es límite del chip. Sigue en `t_17217e08`.

**WebGPU en la RTX:** Chrome y Firefox, 343 de 343 y MNIST. **Radeon:** colgada, en `t_218055d0`.

**Nota de trabajo**

**Estado a las 23:50, código c5fc7b1. PENDIENTE DE SUBIR: AjRoAs/forja-rs c5fc7b1.** Árbol limpio, todo integrado en `main` local.

**RTX: 48 de 51 filas en 1,05 o menos** contra PyTorch f32 exacto, 41 contra su modo más rápido (`--release`, mejor de 4 rondas, orientativo).

| Fila por encima | forja / PyTorch (ms) | Razón | Estado |
|---|---|---|---|
| pequeña 28x28 | 0,0264 / 0,0164 | 1,61 | límite probado: leer un número en wgpu ya cuesta 0,0172 |
| media global | 0,524 / 0,495 | 1,06 | límite por medida: 413 de 448 GB/s más 0,028 ms fijos |
| grad 3x3 con salto 2 | 1,515 / 1,308 | 1,16 | **abierta**, no es límite del chip |

**Probado:** tests de la familia en gpu:0, cpu, cuda:0 y opencl:0 sobre c5fc7b1; Chrome y Firefox en la RTX, 343 de 343 y MNIST, sobre 53b4b00.

**Falta:** esa fila (`t_17217e08`) y toda la Radeon (`t_218055d0`).

**Ojo con el orden:** `t_17217e08` y la auditoría `t_2aa4c1e9` son hijas de esta tarjeta y no arrancan hasta que se cierre.

**Nota de trabajo**

DECISIÓN (25-12, 23:52): abierta hasta el reinicio, para probar y medir en la Radeon. El gradiente 3x3 con salto 2 sigue en t_17217e08, ya suelta. La fila pequeña 28x28 NO es límite de Vulkan sino de wgpu (t_df181b39): queda ligada a t_79a6142a (ash).

### Reducciones, normas y lógica: en todos los dispositivos, también en f16 y bf16

`t_98751e5d`

Sale de `t_1e9f4efc`, que se queda con las activaciones, lo elemento a elemento, las trigonométricas y las conversiones. Esta lleva las filas `reduce *`, `norm *`, `logic *`, las `int *` que reducen y las de `f16` y `bf16` que reducen o normalizan, con sus gradientes. `python scripts/ops_table.py --check DISPOSITIVO reduce norm logic int f16 bf16` da la lista.

Veces más lento que PyTorch (CUDA / Vulkan en la Radeon): `logic any`, `all` 13-14 / 57-73; `f16` y `bf16` layer_norm 16 / 64-69; suma de un eje en `f16` 11-13 / 50-58; rms_norm en `f16` 12 / 35; máximo con índices 2,3 / 50; máximo y media totales 1,1 / 27; suma y máximo de enteros 1,1 / 26. En CUDA además: var 2,1; logsumexp 2,1; producto de un eje 1,5; argmax 1,3; grad layer_norm 1,5. En Vulkan (RTX): log_softmax 18. En CPU: norma L2 6,5; suma total 2,7; layer_norm 2,3.

**Empezar por Vulkan en la Radeon:** todo lo que reduce va de 25 a 70 veces por detrás; parece una sola causa y está sin perfilar. Después, `f16` y `bf16`, que se convierten a `f32` antes de reducir (hipótesis).

**Nota de trabajo**

**INTEGRADO en `main` local: `64795d7`** (normas en la Radeon y lecturas grandes en CPU). PENDIENTE DE SUBIR: AjRoAs/forja-rs 64795d7. Sin push.

**Causa en la Radeon:** `layer_norm`, `rms_norm` y `log_softmax` leían cada fila 2 o 3 veces, y `group_norm` e `instance_norm` leían los datos 3 veces. Ahora se lee una vez para la media y la varianza. `softmax` ya lo hacía; por eso iba a la par.

Razón frente a PyTorch en la 880M, antes → ahora. ORIENTATIVO: 3 rondas por turnos, máquina cargada.

| Fila | HIP | Vulkan |
|---|---|---|
| log_softmax | 1,13 → 0,98 | 1,49 → 1,01 |
| layer_norm | 1,24 → 1,04 | 1,49 → 1,01 |
| rms_norm | 1,07 → 0,99 | 1,39 → 1,02 |
| normalize L2 | 1,10 → 0,67 | 1,01 → 0,69 |
| group_norm 32 | 1,27 → 0,98 | 1,27 → 1,12 |
| instance_norm | 1,18 → 0,92 | 1,22 → 0,92 |

**CPU:** suma de dos ejes 1,23 → 0,93, enteros máximo 1,10 → 0,91, norma L2 1,16 → 1,02. Las líneas largas van en un solo bucle, con un hilo por núcleo si los datos no caben en las cachés.

**Siguen por detrás:** en CPU, suma total 1,28, media total 1,17, máximo total 1,12, suma del último eje 1,10 y suma `bf16` 1,46. En HIP, mínimo y suma del primer eje, argmin y media del eje central, 1,07-1,39, con mucho ruido.

**`forja-remote` pasa al protocolo 4** (compartido con el cambio de la pérdida de margen, que tampoco está subido).

**Probado sobre el árbol integrado:** tests internos, `aggregate`, `narrow_norms`, `decoder`, `fusion`, `nn_layers` y `tensor_ops`, 221 de 221 en `cpu`, `cuda:0`, `hip:0` y `gpu:1` (Radeon). Clippy nativo y wasm, y `forja-remote` (lib).
**Antes de integrar, en la RTX:** Vulkan falla solo en `a_large_depthwise_convolution_fits` y `lu_with_products_on_the_device`, por falta de memoria: `strata` ocupa 15 de 16 GB. OpenCL, todo bien.
**Sin probar:** suite remota, WebGL, sin `std`, `FORJA_FUSION=wait` en los tests.

**Siguiente:** columnas en HIP, suma `bf16` en CPU y medir la RTX.

**Nota de trabajo**

Integrado y verificado en main local: b8e5532 (columnas y sumas AVX-512), 8e81a1a (fusión HIP), 34fb0f6 (filtro de gradientes: las 507 filas salen por nombre), b5ad29f (tablas regeneradas y cobertura). Pendiente de subir: AjRoAs/forja-rs b5ad29f. Sin push.

Suma bf16 último eje, ms antes / ahora / PyTorch: CPU 0,5630 / 0,1387 / 0,2083; HIP 880M 0,5673 / 0,5051 / 0,6160; Vulkan 880M 0,5513 / 0,5753 / 0,6160; CUDA 0,0395 / 0,0374 / 0,0406; OpenCL 0,0377 / 0,0368 / 0,0406; Vulkan RTX 0,0858 / 0,0718 / 0,0406. CPU batch_norm entrenando 22,2307 / 13,3632 / 24,3807. comparacion130.tsv en workspace, celdas vacías sin medida. Sólo datos --final previos para la tabla; no usar allr.sh (sin turno).

256 de 298 medidas cumplen. Pendientes: 31 Vulkan RTX, 8 CPU, 1 OpenCL y logic and en los dos de la Radeon. Faltan 26 mediciones RTX; no se ha descartado una regresión >5% en otras familias. No declarar paridad. La suite remota dio 358/358 por dispositivo en CPU, HIP y Vulkan 880M antes de 8e81a1a; gate de 34fb0f6: 162 correctos por dispositivo en CPU, HIP y xdna, 29 ignorados. Clippy nativo y wasm y 28 de remoto lib. La auditoría aún necesita la suite completa.

Bloqueo reproducido con bench_quiet.py ./ops-main gpu:0 'norm group_norm': out of memory: no room for 134217728 bytes. Quedan 678 MiB libres; strata ocupa 15086 MiB. No se ha parado ningún servicio. Reanudar con VRAM libre, medir las ausentes por separado y perfilar diferencias contra CUDA.

**Nota de trabajo**

**INTEGRADO en `main` local: `97c237d`.** PENDIENTE DE SUBIR: AjRoAs/forja-rs 97c237d. Sin push.

**Qué entra**
- **Vulkan:** los resultados `Bool`, `F16` y `BF16` los escribe la propia reducción (un lanzamiento menos); los máximos ya no saltan en cada elemento; `BatchNorm` calcula sus estadísticas en un kernel y sus gradientes en tres (eran 19 lanzamientos).
- **Fusión, en todas las GPU:** un trozo de un búfer se lee donde está, sin copiarlo antes.
- **CPU:** lectura anticipada en lo que no cabe en las cachés, menos estados que juntar en líneas largas, y `not` y `and` solo esquivan las cachés cuando hace falta.

**Medido con turno `--final`, en ms, contra PyTorch**
- **Vulkan en la RTX (referencia: CUDA):** 71 de 95 filas cumplen, y 24 quedan por encima de 1,05. Las peores: `not` 1,62 (0,041 contra 0,025), suma `f16` 1,48, suma `bf16` 1,37, bf16 matmul 1024 1,14, `and` y `all` 1,10. Las demás, 1,05-1,10. Ayuda también a3056bb, que ya estaba en `main`.
- **CPU:** 37 de 46 cumplen. Por detrás: suma total 1,21, suma del último eje 1,20, `not` 1,15, media total y norma L2 1,11, bf16 layer_norm 1,08, L1 1,07, suma de dos ejes 1,06, máximo del último eje 1,05.

**La suma en CPU, sin resolver:** en régimen tarda 0,59 y PyTorch 0,64-0,65, pero forja necesita unas 100 llamadas (50 ms) para llegar ahí y la tabla mira las 15 primeras. No es el reparto de tareas, ni las páginas grandes, ni dos hilos en un mismo núcleo: las tres cosas están probadas. Causa desconocida. No cambio la forma de medir.

**Probado sobre el árbol integrado:** 8 ficheros de tests, 130 de 130 en cada uno de `cpu`, `cuda:0`, `gpu:0` (RTX), `gpu:1` (Radeon), `hip:0` y `opencl:0`; `aggregate`, `nn_layers` y `training` en `xdna`; `forja-remote` 28 + 368 en `gpu:0`; clippy nativo y wasm; `cargo check` sin `std`. De 12 mutantes caen 11; el otro es equivalente.
**Sin probar:** WebGL, navegadores y los tests con `FORJA_FUSION=wait`.
**Rojo que no es de esta tarjeta:** clippy solo CPU (`--no-default-features --features std`), por código sin usar en `activations.rs` (commits faf1d04 y 91514bf).

**En marcha:** todas las filas de `examples/ops` contra el `main` anterior en 5 dispositivos, para ver si alguna empeora más de un 5 %.

### Elemento a elemento, activaciones, reducciones, normas y conversiones

`t_1e9f4efc`

Filas `elem *` (menos where, masked_fill y greater), `act *`, `type *`, `reduce *`, `norm *` y sus `grad`. En CUDA (ms, forja / PyTorch): mish y softplus 11,4 / 0,35; var 0,37 / 0,18; logsumexp 1,99 / 0,96; f32 a f16 0,53 / 0,26; producto de un eje 0,26 / 0,17; argmax 0,23 / 0,17; grad gelu 2,3 / 0,83; grad layer_norm 3,7 / 2,4. En Vulkan: log_softmax 6,4 / 0,36; layer_norm 3,3 / 0,36; sencillas 1,2-1,5 veces. En CPU: softplus 491 / 8,8; mish 512 / 10,6; elu 55 / 8,6; norma L2 8,1 / 1,2; leaky_relu y hard_swish 35 / 8,5; gelu tanh 28 / 9; tanh 25 / 9; layer_norm 19 / 8,6; suma total 3,2 / 1,2.

Visto en el código: `softplus` son seis operaciones y una de ellas `log1p`; `mish` le añade dos. La fusión arregla gelu, silu, elu, leaky_relu, hard_swish y clamp en CUDA, pero solo desde la segunda vez y no en CPU ni donde la cadena se corta.

Hacer: que lo compuesto sea un solo paso desde la primera llamada (kernel propio o fusión inmediata) en todos los dispositivos, CPU incluida, con sus gradientes. Buscar por qué las sencillas en Vulkan quedan un 20-30 % por detrás de CUDA en la misma tarjeta. Mirar TODAS las activaciones de `math.rs` y `activation.rs`, no solo las de la tabla.

**Nota de trabajo**

**INTEGRADO en `main` local: a7b6d3d (`grad layer_norm`) y 9c9d9cb (`gelu` de `f16` en OpenCL).** Sin push. El cierre lo rechazó el juez, porque falta la Radeon.

| Fila (ms, orientativo) | Antes | Ahora | PyTorch |
|---|---|---|---|
| CPU, `grad layer_norm` | 79 | **25,6** | 32,9 |
| OpenCL RTX, `grad layer_norm` | 3,79 | **1,24** | 2,39 (CUDA) |
| OpenCL RTX, `f16 gelu` | 0,242 | **0,182** | 0,179 (CUDA) |

**Probado en 9c9d9cb:** `curves` y `losses` en cpu, cuda:0, Vulkan RTX y opencl:0; la biblioteca en cpu; clippy limpio.

**Vulkan en la RTX contra CUDA, medido hoy por turnos:** la diferencia es de 0,020 a 0,048 ms en las 11 filas, tarde lo que tarde la operación. Por ejemplo, `relu` 0,382 / 0,354, `add` 0,538 / 0,511 y `f16 silu` 0,218 / 0,181. Es el coste fijo de enviar y leer con wgpu; el kernel de `relu` tarda solo un 3 % más.

**Al reanudar, con la máquina reiniciada:**
1. En hip:0 y gpu:1: `cargo test --profile quick --lib --test curves --test losses --test nn_layers --test training`.
2. En hip:0, alternando con PyTorch: `elem powf` (1,25 en la tabla de 6530ca4), `int not` (1,23), `elem add` (1,08), `elem sin` (1,07), `elem greater` (1,06) y las de `f16`. Corregir las que se confirmen.
3. En CPU, repetir `int to u8` (1,37 contra 1,19, con carga).

**Nota de trabajo**

**INTEGRADO en `main` local: 436487d y ea5f5a9** (sin push). Con la Radeon de vuelta, la familia queda medida en los seis dispositivos, alternando con PyTorch y sin `--final`.

| Fila (16,8 M, ms) | Antes | Ahora | PyTorch |
|---|---|---|---|
| HIP 880M, `elem powf` | 2,48 | **2,00** | 1,98 |
| Vulkan RTX, `act glu` | 0,296 | **0,276** | 0,262 (CUDA) |

- **`powf` en HIP:** el de ROCm 7.2.4 tardaba más que la memoria; PyTorch trae ROCm 7.13, con otro más rápido. Ahora hay uno propio (`native/hip_pow.c`), también más exacto: error máximo de 1,08 ulp contra 1,33 en 16,8 M de casos.
- **`glu` en Vulkan:** leía las mitades número a número; ahora, de cuatro en cuatro.
- **Los 1,05-1,23 de HIP en la tabla** eran carga de la máquina: alternando, el resto de filas de HIP queda en 1,04 o menos (`f16 gelu` dio 1,10 en una tanda y 1,01 en la siguiente).

**Pruebas:** 10 binarios de tests en verde en cpu, cuda:0, gpu:0, gpu:1, hip:0 y opencl:0, con un test nuevo de potencias (ceros, infinitos, NaN, bases negativas).

**Para t_98751e5d:** en la Radeon, `layer_norm`, `log_softmax`, `rms_norm` y `group_norm` van a 1,06-1,49. Cifras apuntadas en su tarjeta.

**Nota de trabajo**

**Solo falta una decisión de Alberto, en t_79a6142a.** El trabajo está en `main` local; PENDIENTE DE SUBIR: AjRoAs/forja-rs 436487d y ea5f5a9. El juez rechazó el cierre porque Vulkan en la RTX sigue por detrás de PyTorch con CUDA.

**Estado frente a PyTorch** (medidas por turnos, sin `--final`):
- **Cumplen (<= 1,05):** CUDA, OpenCL en la RTX, HIP y CPU, en `elem`, `act`, `trig`, `math`, `type`, `int`, `f16` y `bf16` elemento a elemento, `grad gelu` y `grad layer_norm`.
- **Vulkan en la Radeon:** 1,00-1,06.
- **Vulkan en la RTX:** `f32` 1,03-1,09, `f16` 1,08-1,17, `int to u8` 1,17-1,21. La causa principal es el coste fijo de wgpu (t_df181b39).
- **Los gradientes ganan:** `grad gelu` 0,41-0,59 y `grad layer_norm` 0,44-0,87 en los seis dispositivos.

**Al reanudar:** si se acepta el límite, cerrar citando esa decisión; no hay más código que hacer aquí. Si se hace `ash`, repetir solo las filas de Vulkan en la RTX.

**Sin probar:** suite completa, navegadores y productos (auditoría t_2aa4c1e9). Las tablas de docs/operaciones siguen con las cifras del 25-12.

Medidas: `medidas-26-12.tgz` en la carpeta de la tarjeta.

### Pérdidas, optimizadores, tensores pequeños, einsum y distancias; productos f32 en la CPU y el anfitrión de la NPU

`t_9736fa99`

Familias que salieron al medir todas las operaciones públicas (t_45da51bd) y que ninguna tarjeta tiene. Medidas en c7f7763, contando ya lo que ahorra la fusión; antes de empezar, volver a medir en `main`, porque otras tarjetas habrán arreglado parte.

`python scripts/ops_table.py --check loss "grad loss" optim small einsum distance` da la lista. Veces más lento que PyTorch:

| Operación | CUDA | Vulkan (880M) |
|---|---|---|
| einsum bij,bij->b | 47× | 0,3 |
| loss multi_margin (y su gradiente) | 17× (12×) | 71× (24×) |
| loss bce (y su gradiente) | 15× (9×) | 17× (7×) |
| loss soft_margin | 9,7× | 9,5× |
| einsum bii->b | 8,8× | 4× |
| loss smooth_l1, huber | 8,3× | 8-12× |
| loss bce_with_logits | 5,6× | 7,4× |
| small 100 where | 3,5× | 4-6× |
| small 100 log_softmax | 0,6 | 30-33× |
| distance cosine_similarity, pairwise | 0,4-0,8 | 6-10× |
| optim Muon, 100 de 256x256 | 1,3× | 5,9× |
| optim Adafactor 16.8M | 0,7 | 5,7× |
| optim Adam, AdamW | 1,2-1,4× | 0,9-1,4× |

`loss cross_entropy`, `loss nll` y `loss CTC` son de t_4b5ff8c9. En CPU, HIP y OpenCL, mirar la tabla.

**Además, sin dueño:**
- **Productos `f32` en la CPU con muchas filas:** `matmul_t` tarda 1,2-1,8× lo que `gemm_cpu` de transcribe-rs (375x1024 por 1024: 2,0 ms contra 1,2; 375x2048 por 4096: 13,0 contra 9,0), con el mismo crate `gemm` debajo en otra versión (0.18 contra 0.19). El suyo parte los pesos en trozos de 16 a 256 filas y deja un producto en serie por tarea. En `f16`, 1,0-1,15×. Con menos de 16 filas y en todos los tipos cuantizados gana forja.
- **NPU XDNA:** el chip necesita 0,15 ms por bloque de 512 (medido con XRT y el mismo programa, byte a byte). Eso son 1,2 / 9,6 / 77 ms para 1024 / 2048 / 4096, y forja tarda 2,7 / 15,7 / 92,5: lo demás es convertir y copiar en la CPU. `matmul linear 16x1024, 1024 to 4096` tiene los mismos 512 bloques que `matmul 4096` y tarda 198 ms, el doble. `bf16 matmul 2048` tarda 23-24 ms, más que en `f32`, aunque es el tipo del chip.

**Nota de trabajo**

REANUDADA (25-12, 09:55): a las 09:38 el vigilante de memoria del sistema mató Hermes entero por demasiadas compilaciones a la vez; no fue tu código. Tu carpeta está intacta: git status, notas, e integra lo que tengas terminado antes de seguir. UNA compilación a la vez, y `--release` solo para medir. NO bloquees para preguntar si sigues.
MEDIDA NUEVA de todo (forja 6530ca4, máquina en silencio): ~/.hermes/profiles/coder/cache/scratch/bench3-out/*.txt; `cd ~/.hermes/profiles/coder/cache/scratch && python3 bench_report.py "CUDA"` (o Vulkan RTX, OpenCL RTX, HIP 880M, Vulkan 880M, CPU) da familias y peores. Ataca primero lo que pase de 2x en tu familia. Tuyo: Muon en HIP 2,8x, y las filas `small` en CPU y en la 880M por Vulkan (2-3,4x).

**Nota de trabajo**

**Cuarta y quinta parte integradas en `main` local: b348c3b y 9a84bdd** (pendiente de subir). ORIENTATIVO: sin `--final`, carga 42-50. En CUDA y CPU, PyTorch medido por turnos en la misma ventana; en Vulkan y OpenCL, contra los tiempos guardados de PyTorch con CUDA.

| Fila (ms) | Antes (6530ca4) | Ahora | PyTorch |
|---|---|---|---|
| small 100 matmul 64x256, CUDA | 0,83 | 0,46 | 0,87 |
| small 100 matmul 64x256, Vulkan RTX | 0,98 | 0,67 | 0,70 |
| small 100 matmul 64x256, OpenCL | 0,91 | 0,49 | 0,70 |
| Muon 100 de 256x256, CUDA | 8,8 (44530f1) | 7,1 | 14,3 |
| Adam 100 de 256x256, Vulkan RTX | 1,31 | 0,62 | 0,60 |
| small 100 gelu 64x256, CPU | 2,8 | 0,95 | 0,67 |
| small 100 max and add 64x256, CPU | 0,92 | 0,25 | 0,38 |

**Qué cambia**
- Producto pequeño en un lanzamiento (`small_product.rs`): cada grupo suma sus partes. Solo en tarjetas con memoria propia.
- Leer o unir un trozo de un resultado no lanza kernels. Las pérdidas se suman dentro de cada grupo.
- Vulkan: *bind groups* guardados desde la segunda vez. Guardarlos todos empeoraba el mejor tiempo de `Adam steps`: 0,84 a 1,39 ms. Con el arreglo da 1,29 (128x10) y 1,19 (64x256), aún peor que ese mejor tiempo; la mediana vieja era 1,45. Sin aclarar.
- CPU: funciones cortas en varios hilos.

**Por dispositivo**
- **CUDA:** todas las filas medidas en 1,05 o menos. `einsum bij,bjk->bik` parecía perder (1,2) porque se comparaba `f32` exacto con TF32: igual con igual, 0,88 en `f32` y 0,72 en TF32. Sin repetir en vivo: Adafactor, AdaGrad, RMSprop, `grad loss` l1, smooth_l1, bce, soft_margin, triplet y CTC.
- **OpenCL:** `concat and narrow` pierde 1,35 sin fusión; con fusión, 0,62 contra 0,62-0,66.
- **Vulkan RTX, por detrás:** multi_margin 3,1, bii->b 2,0, small grad cross_entropy 64x256 2,1, grad multi_margin 1,9, bqhd,bkhd->bhqk 1,46, bij,bjk->bik 1,19 (contra `f32`), sum all and add 64x256 1,26, log_softmax 64x256 1,34, softmax 64x256 1,31, y otras `small` y SGD hasta 1,2. Una suma con su lectura cuesta 51 µs en Vulkan y 9 en CUDA: eso explica las filas de menos de 0,1 ms, no las de productos. El coste fijo es de t_3c960c95.
- **CPU, por detrás:** `small` 64x256 de gelu 1,43, softmax 1,33, log_softmax 1,53, layer_norm 1,09 y grad linear and gelu 1,46. Los umbrales (`WORTH`, `SHARE` en cpu.rs) hay que barrerlos en silencio. Adam 16.8M: 1,25 en la medida silenciosa de la mañana; a la par con carga. Muon: 1,16 y a la par.
- **Primera llamada en Vulkan RTX:** `elem add` 8-20 ms (antes 4,7 s), `f32 to f16` 9-15 ms (antes 3,5 s), `max_unpool` 36-59 ms (antes 1,6 s). Probablemente por la caché de 84ab117; sin comprobar con el código viejo.

**Pruebas**
- 9a84bdd: clippy, unitarios y 7 ficheros en CPU, CUDA, Vulkan RTX y OpenCL; forja-remote entero en CUDA y Vulkan RTX, 332 de 332. `tests/short.rs` es nuevo.
- En OpenCL salté `a_batch_of_texts_reads_the_weights_as_they_are`: rojo ajeno en `main`, t_b2d1bb63.
- No: suite completa, navegadores (cambian los shaders de Vulkan), la regla del 5 % en las demás filas, ni nada en la Radeon.

**Al reanudar, tras el reinicio**
1. En hip:0 y gpu:1: `short paired losses in_place optim gpu_agreement movement fusion`. Nada de b348c3b ni 9a84bdd se ha ejecutado allí.
2. Muon en HIP (2,8x) y en Vulkan 880M (2,0x); las `small` de la 880M por Vulkan (hasta 3,3x en 6530ca4).
3. Probar `small_product` en la 880M: hoy está apagado en las integradas.
4. Los umbrales de la CPU, con la máquina en silencio.

Herramientas en `tools/` de la carpeta de la tarjeta: `turns.py` con `y1-ops,torch-ops` mide contra PyTorch por turnos, `land.sh` integra. Tabla entera en `final.txt`.

**Nota de trabajo**

**Integrado en main local: 2fdd27c** (sin push). Radeon 880M HIP, `small 100 matmul 64x256`: 1,825 → 1,593 ms frente a 1,6041 de PyTorch guardado. Mediana de 6 rondas alternadas; segundo control viejo 1,840. Orientativo, sin --final. Perfil rojo: matmul44 + agg_F32_Sum_columns; ahora product_tiles, sin otra suma. En 01b978e pasaron 254 pruebas por backend en hip:0 y gpu:1. Tras el cambio: short 9/9 y gpu_agreement 33/33 en cpu, hip:0, gpu:1 y xdna; clippy --all-targets -D warnings tras rebase. No suite completa.

Muon 100×256² sigue por detrás de los 21,16 ms de PyTorch. HIP: de 73,66 ms, 46,36 en 15 productos y 19,52 en paired_mix. BF16 98,91 ms (23,40 solo en conversiones). Vulkan 880M: 38,83 ms de productos F32; BF16 baja los productos a 14,71 pero añade 17,81 de conversiones más escalado y reordenación. Ensayos de lotes de 4/16/100 y otra fórmula de Newton-Schulz en profile-* del workspace, no integrados. No prueban un límite físico.

RTX 5060 Ti: strata ocupa 15086 MiB, libres 678 MiB. `--first 'pool max_unpool 2x2'` da OOM incluso aislado en Vulkan, OpenCL y el proceso CUDA tampoco termina. No he parado servicios. Con VRAM libre repetir primeras llamadas y filas RTX, revisar Muon y small CPU/Vulkan, actualizar tablas y comprobar regresiones. Binarios a1-ops (01b978e) y c1-ops (con el cambio, antes del rebase); tools/turns.py. No usar tiempos con OOM.

### Álgebra lineal en la GPU: Cholesky, LU, QR, SVD, resolver, determinante e inversa

`t_699dcd24`

Filas `linalg *`. En CUDA (ms, forja / PyTorch): Cholesky 1024 7,3 / 0,29; SVD 512 203 / 16; LU 1024 15,8 / 2,0; QR 1024 37,5 / 5,3; resolver 1024 8,9 / 2,0. De `t_1fe4259d`: LU 4096 605 / 15; SVD en CPU 1024 11827 / 275.

Visto en el código: se factoriza siempre en la CPU (`src/tensor/dense.rs`), aunque el tensor esté en la GPU, y la SVD es de Jacobi.

Hacer: factorización por bloques en la GPU, con el panel en un kernel y la actualización con el producto de matrices; muchas matrices pequeñas en un solo lanzamiento; SVD y QR pasando por bidiagonal o por reflexiones en bloque. Valorar cuSOLVER y rocSOLVER cargados en tiempo de ejecución si están instalados, con el camino propio como respaldo. En CPU, comparar con el LAPACK de PyTorch. Mantener la precisión que exige `tests/linalg.rs`, también en f64 en la CPU, y los gradientes. Añadir al benchmark tamaños 64 en lote, 512, 2048 y 4096, `det` e `inverse`.

**Nota de trabajo**

REANUDADA (25-12, 09:55): a las 09:38 el vigilante de memoria del sistema mató Hermes entero por demasiadas compilaciones a la vez; no fue tu código. Tu carpeta está intacta: git status, notas, e integra lo que tengas terminado antes de seguir. UNA compilación a la vez, y `--release` solo para medir. NO bloquees para preguntar si sigues.
MEDIDA NUEVA de todo (forja 6530ca4, máquina en silencio): ~/.hermes/profiles/coder/cache/scratch/bench3-out/*.txt; `cd ~/.hermes/profiles/coder/cache/scratch && python3 bench_report.py "CUDA"` (o Vulkan RTX, OpenCL RTX, HIP 880M, Vulkan 880M, CPU) da familias y peores. Ataca primero lo que pase de 2x en tu familia. Tuyo: SVD de 256 matrices de 32 en la RTX, 6,8-8,2x; cross 4M en CPU 2,6x.

**Nota de trabajo**

**Integrado en `main` local: dcf67c7 y be9b7cc** (sin push). Tiempos **orientativos**, en ms, con otras tarjetas en marcha.

**1. SVD de 256 matrices de 32 en la RTX: de 6,4-7,7 a cerca de 1** (PyTorch 0,94). Bastaba una matriz casi singular entre las 256 para mandar el lote entero a la CPU. Ahora solo van a la CPU las que tienen una columna vacía o casi. Medido: OpenCL 0,99 y Vulkan 1,08; en CUDA, 0,97 en una tanda y 3,28 en otra con la tarjeta ocupada, por repetir.

**2. `cross 4M` en la CPU: 7,1 -> 2,55** (PyTorch 5,22), medidos seguidos.

**3. CUDA usa los kernels propios en vez de cuSOLVER** para Cholesky, LU, `solve`, `det`, inversa y QR de una matriz grande. Mismo programa, por turnos, mejor tiempo:

| | cuSOLVER | ahora | PyTorch |
|---|---|---|---|
| cholesky 1024 | 0,449 | 0,346 | 0,287 |
| cholesky 2048 | 0,950 | 0,713 | 0,780 |
| cholesky 4096 | 5,05 | 3,23 | 4,48 |
| solve 1024 | 2,18 | 1,33 (a) | 2,02 |
| inverse 1024 | 2,95 | 1,63 | 2,74 |
| inverse 4096 | 33,2 | 29,3 | 31,8 |
| lu 1024 | 1,99 | 1,25 | 1,97 |
| lu 4096 | 15,8 | 14,4 | 14,9 |
| det 4096 | 14,5 | 13,3 | 12,8 |
| qr 1024 | 3,73 | 2,24 | 5,31 |
| qr 4096 | 39,2 | 33,1 | 31,7 |
| solve 4096 | 14,9 | 15,1 (a) | 13,3 |

(a) con la GPU ocupada; los valores de cuSOLVER son de otra tanda.

Con esto **ya no hace falta decidir si se actualiza CUDA en el equipo**. cuSOLVER queda para la SVD grande y como respaldo.

**Aviso sobre la medida nueva (bench3):** en `forja-vulkan-rtx.txt`, las primeras 150 filas, más o menos, llevan más de 2 ms de sobra. Hasta `0 read back only` da 2,23, contra 0,02 en la pasada de fusión. Cholesky 512 repetido da 0,19, no 4,6. Usad la columna de fusión o repetid esa pasada.

**Probado:** `tests/linalg` 24/24 en cuda:0, opencl:0, gpu:0 y cpu, y otra vez en cuda:0 sin NVRTC, por el respaldo. gpu:1 e hip:0, 24/24 en dcf67c7. Clippy. **Sin probar:** suite completa, navegador y WebGL.

**Siguiente:** la tabla completa en `--release` y lo que quede por encima de 1,05.

**Nota de trabajo**

**Estado al bloquear: todo integrado en `main` local, e718e13** (sin push). El cierre se rechazó por la Radeon caída y por Vulkan en la RTX.

Tiempos orientativos en ms, con la máquina cargada; (s) = en silencio, 6530ca4; (t) = por turnos con PyTorch.

| Fila | CUDA | PyTorch CUDA | CPU | PyTorch CPU |
|---|---|---|---|---|
| cholesky 1024 | 0,285 | 0,287 | 1,48 (s) | 2,40 |
| solve 1024 | 1,21 | 2,02 | 3,00 (s) | 4,70 |
| lu 1024 | 1,22 | 1,97 | 5,03 (t) | 5,70 |
| lu 4096 | 13,4 | 14,9 | 151 (s) | 215 |
| qr 1024 | 2,21 | 5,31 | 10,4 (s) | 25,3 |
| qr 4096 | 33,2 | 31,7 | 488 (s) | 1081 |
| inverse 1024 | 1,52 | 2,74 | 7,52 (s) | 13,6 |
| svd 256 de 32 | 0,97 | 0,94 | 5,73 (t) | 40,5 |
| lu 256x64 | 0,154 | 0,334 | 0,49 (t) | 1,38 |

**Nuevo desde el último comentario**
- `lu` por lotes en la CPU: 2,45 -> 0,49 ms. Era la única fila de CPU por detrás de PyTorch a igual carga.
- Otras filas de `examples/ops`: mediana entre 1,00 y 1,01 en CUDA, OpenCL, Vulkan y CPU. Una regresión real y ajena, `index nonzero` en CPU, anotada en la auditoría.
- Vulkan, orden 4096: dos variantes más probadas y descartadas (teselas de 128x128 en grupos de 512 y paneles sin lanzamientos intermedios).

**Por detrás en Vulkan (RTX), contra PyTorch con CUDA**
- **Por la ida y vuelta de wgpu, del todo o en parte:** cholesky de 32 (1,61), 512 (1,43) y 1024 (1,32), solve de 32 (1,46), svd de 32 (1,14), cross (1,08), det de 32 (1,06), trace (2,53).
- **La calcula la CPU:** svd 1024, 1,23 con carga y 1,01 en silencio.
- **Sin límite demostrado:** qr 4096 (1,33), det y solve 4096 (1,27), lu 4096 (1,15). Cinco variantes sin mejora.

**Al reanudar:** `cargo test --profile quick --test linalg` en `gpu:1` y `hip:0`. Si pasa, solo queda aplicar la decisión sobre Vulkan. La carpeta `gpu/` está limpia; las lecciones, en `references/linear-algebra.md` de la skill.

### Índices y movimiento: los kernels que aún pierden (scatter a una sola fila, embedding, pad edge y unfold en Vulkan)

`t_c30c3faf`

Continuación de t_97b3c45a (`main` ce9094d). Son las filas donde pierde el kernel, no la ida y vuelta (esa es t_3c960c95). Razón frente a PyTorch, `--final`:

| Fila | CUDA | OpenCL | Vulkan RTX | HIP 880M | Vulkan 880M |
|---|---|---|---|---|---|
| `index scatter_add` | 1,54 | 1,55 | 1,71 | 1,48 | 1,17 |
| `index scatter replace` | 1,49 | 1,51 | 1,43 | 1,25 | 1,13 |
| `index embedding` | 1,09 | 1,10 | 1,17 | cumple | cumple |
| `move pad edge` | cumple | cumple | 1,14 | cumple | cumple |
| `move unfold 3x3` | cumple | cumple | 1,09 | cumple | cumple |

**Scatter, lo ya probado:** esas dos filas mandan todos los valores de una columna a una sola fila. Con posiciones aleatorias (`... random`) forja gana en CUDA (1,49 / 1,68), HIP y CPU.
- Un item por columna (`move_scatter`): 0,83 ms en CUDA en estas filas, pero 8,5 con posiciones aleatorias.
- Por bloques en memoria compartida (`move_tile`, el actual): unos 1,45 en los dos casos.
- Barrido en la RTX (OpenCL, scatter_add): con 8192 palabras por grupo, 1, 2, 4 y 8 columnas dan 9,7, 5,1, 3,0 y 2,0. El actual, 4096 palabras y 4 columnas, 1,48.
- Sin probar: atómicos de enteros o de coma flotante (darían otro orden de sumas y dejarían de ser deterministas: es decisión del usuario), y elegir kernel mirando antes una muestra de los índices.

**Hecho cuando:** <= 1,05, o un límite probado, sin perder en las filas `random`, sin cambiar valores y sin empeorar otra fila más de un 5 %. Todo va en `forja-rs`. Commit al terminar.

**Nota de trabajo**

Cambio respecto al cuerpo: ya está integrado el scatter adaptativo en 78f95a1 + 7e6d9de. Cumple en los seis dispositivos, repetido y aleatorio. No uses atómicos ni rehagas esta parte. Comprueba la regresión de aleatorios. Faltan embedding (CUDA 0,381, OpenCL 0,384, Vulkan 0,420 / PyTorch 0,359; Nsight CUDA kernel solo 0,364), pad edge y unfold Vulkan RTX. Revisa también las filas cercanas al umbral `move expand` en CUDA y OpenCL: nsight CUDA midió 0,138 de kernel, `Profile` 0,155, total 0,174 frente a 0,164. small 100 concat and narrow 64x256 Vulkan Radeon 0,546 frente a 0,401; no confundir el envío con el tiempo del kernel. En Vulkan, t_79a6142a aborda el coste fijo.

**Nota de trabajo**

**Casi todo lo de esta tarjeta ya está hecho en `main` local 47778f7 (27-12).**
- `embedding`: CUDA 0,354 y OpenCL 0,355 ms, con PyTorch en 0,358 en la misma tanda (tamaño completo). Vulkan RTX 0,378 (1,057).
- `move expand`: CUDA y OpenCL 0,158 frente a 0,162; Vulkan RTX 0,174 (1,07).
- Bordes, `slice_assign`, `unfold` y `take_axis` en Vulkan copian de dos en dos palabras (`src/backend/gpu/pairs.rs`).

**Queda:**
1. Con la RTX libre (strata ocupaba 15 GB), pasar las filas completas de `examples/ops` en `gpu:0`: `index select`, `index slice_assign`, `move pad`, `move unfold`. Solo están medidas a un cuarto de tamaño, o con el kernel suelto.
2. `small 100 concat and narrow 64x256` en Vulkan Radeon: 0,546 / 0,401. Sin analizar.

Si el punto 1 sale a 1,05 o menos, solo queda el 2.

**Nota de trabajo**

**El punto 1 de mi comentario anterior ya está hecho** (`main` local 91e8b99). Filas completas en Vulkan RTX, razón frente a PyTorch por turnos: `slice_assign` 0,87, bordes 1,01-1,04, `unfold` 0,78 (a mitad de tamaño), `select` central 1,07 y último eje 1,16. Las dos últimas tienen el límite probado en docs/BACKENDS.md.

**Solo queda** `small 100 concat and narrow 64x256` en Vulkan Radeon: 0,53-0,58 / 0,401. Ya perfilada: 100 kernels de 3 µs (0,30 ms, lo mismo que en HIP) más unos 0,15 ms de grabar órdenes en wgpu. Escribir de cuatro en cuatro palabras solo ganó un 1 %. Las filas `small` son de t_9736fa99. Si esa tarjeta la cubre, esta se puede cerrar.

### Vulkan: subir datos del programa a la GPU, 2-3x más lento que PyTorch

`t_2363419c`

Fila `make from host memory` (64 MiB, `Tensor::from_vec`), separada de t_97b3c45a porque es la subida y no un kernel.

**Medido** (ms, `bench_quiet.py --final`, forja / PyTorch): Vulkan en la RTX 5060 Ti 33-54 / 12,5; Vulkan en la Radeon 880M 13,6-14,5 / 7,6. CUDA (12,1 / 12,5), HIP (5,9 / 7,6) y CPU (2,8 / 3,4) ya van por delante.

**Visto en el código:** `Gpu::upload` -> `host_buffer` (`src/backend/gpu.rs`) crea un buffer nuevo con `mapped_at_creation` en cada llamada, y wgpu reserva detrás otro intermedio del mismo tamaño. Cada `UPLOAD_BYTES` espera a que acaben las copias. Que el coste esté en esas reservas es una hipótesis: perfilar primero.

**Cuidado:** esa espera existe para que un modelo grande no acabe en la memoria lenta de la Radeon, y los buffers intermedios vivos multiplicaron la memoria en SD Turbo (ver la habilidad forja-dev). Medir también el pico de memoria al cargar un modelo grande, antes y después.

**Hecho cuando:** razón <= 1,05 en las dos GPU, o la prueba del límite de wgpu que lo impide; sin subir el pico de memoria ni empeorar otra fila más de un 5 %; navegador comprobado, porque allí no se puede esperar a la GPU. Todo va en `forja-rs`. Commit al terminar.

**Nota de trabajo**

Actualización de la madre: en main ya está la subida por partes en src/backend/gpu/upload.rs (4 MiB × 8 reutilizados, umbral 2 MiB). Tras reiniciar, turno orientativo en RTX Vulkan 15,53 / 12,52 ms y Radeon Vulkan 8,21 / 7,62. Partir de ahí, no de los 33-54 ms del cuerpo. El pico de memoria y navegadores siguen pendientes en esta hija.

### Dos productos más lentos que el 25-12: F32 de 256 filas en Vulkan RTX (+27 %) y Q2K de 256 filas en CUDA (+18 %)

`t_7c292af0`

Encontrado en t_36bd079e al repetir `scripts/ops_ggml.py` (pesos de 4096x4096, 8 capas encadenadas, mejor de `f32` exacto y TF32). Medido con `bench_quiet.py --final --all`, dos rondas y otras dos con el tipo a solas:

| Fila | 25-12 | 3a0c1aa (26-12) | ggml b13548 |
|---|---|---|---|
| `F32, 256 rows`, Vulkan RTX | 0,773 ms | 0,985 | 0,394 |
| `Q2K, 256 rows`, CUDA | 0,542 | 0,640 | 0,130 |

También `Q4_0, 1 rows` en CUDA: 0,034 -> 0,039 (diferencia pequeña).

**Sin averiguar:** qué cambio lo causó. Los tiempos del 25-12 se integraron en 63d8e7a. Sospecha sin comprobar para Vulkan: 037b396 («TF32 on Vulkan only where it is faster on an RTX»).

**Hacer:** compilar `examples/ggml` antes y después, alternarlos en la misma sesión (con una copia del viejo como control), encontrar el commit y corregirlo sin empeorar lo que aquel mejoró.

**Hecho cuando** las dos filas estén a 1,05 o menos de los tiempos del 25-12, o se pruebe con el binario viejo que aquellos tiempos no se repiten; con las pruebas en verde y `docs/operaciones/` y la tabla al día. forja es la base común de los productos: nada de código de producto. Sin push: anotar el commit pendiente de subir.

## 4. Medidas y comprobaciones

### Auditoría: todas las operaciones, en todo el hardware, igual o mejor que la referencia

`t_2aa4c1e9`

Cierre de la prioridad del usuario: «llevar todas las operaciones en todos los hardware a igual o mejor benchmark que la referencia».

1. En `main`, con la máquina en silencio, medir entero `examples/ops` y `scripts/bench_every_op.py` en cada dispositivo, tres rondas alternadas.
2. Regenerar `docs/OPERACIONES.md`. `scripts/ops_table.py --check` debe salir vacío; lo que quede, con la prueba del límite, o con una tarjeta nueva de prioridad 1000.
3. No fiarse de lo que digan las tarjetas: repetir. Revisar que nadie haya cambiado formas, tolerancias o la forma de medir para llegar.
4. Suite completa en todos los dispositivos, y las medidas de punta a punta: LLM, SD Turbo, DiT, Real-ESRGAN, MNIST. Una operación rápida que no mejora el modelo se investiga.
5. Decir qué tarjetas antiguas quedan cubiertas (`t_21b54614`, `t_1fe4259d`, `t_0408a9ab`, `t_b8994898`, `t_9edff579`) para cerrarlas.

**Todo lo pausado espera a esta tarjeta.**

**Nota de trabajo**

**De t_17217e08 (convoluciones en Vulkan), al cerrar. En `main` local: dee6156 (código) y 2313657 (docs y prueba de navegador).**

1. **RTX: `grad conv2d 3x3 stride 2` pasa de 1,16x a 1,02-1,03x** (1,34 ms contra 1,308 de PyTorch en f32 exacto; con TF32 sigue a 1,63x). Orientativo: `--release`, rondas alternadas, carga ~45, sin `--final`. Con esto, de la familia quedan sobre 1,05 la 28x28 y la media global, por el coste fijo de wgpu. Las filas de pooling y muestreo no las he vuelto a medir.
2. **Sin probar en la Radeon por Vulkan** (colgada). Sí le afectan dos cambios: los kernels `conv2d_*` van sin las comprobaciones de wgpu, y el gradiente de la imagen con paso 2 tiene el bucle cambiado. El reparto nuevo del gradiente del núcleo es solo para GPUs con memoria propia. Tras reiniciar: `gpu_agreement`, `torch_ops`, `tensor_ops` y las filas `conv` en gpu:1.
3. **Probado:** lib, `torch_ops`, `tensor_ops`, `shard` y `gpu_agreement` en gpu:0 (RTX), cpu y cuda:0; `gpu_agreement` con `FORJA_FUSION=wait` en gpu:0; Chrome y Firefox en WebGPU, 343 de 343.
4. **Sin pasar:** suite completa, suite remota, productos, `--final` y las filas de otras familias. `docs/operaciones/` y `docs/OPERACIONES.md`, sin tocar.

**Nota de trabajo**

De t_4b5ff8c9, para la medida final: con strata ocupando 15 GB de la RTX no cupieron estas filas, que en docs/operaciones siguen siendo las de 6530ca4 (anteriores a sus kernels actuales). Repetirlas cuando haya VRAM libre:
- CUDA, OpenCL y Vulkan: `matmul scores`, `recurrent LSTM 2x1024`, `grad loss RNN-T` (las dos).
- CUDA y Vulkan: `grad cross_entropy 2048x32000`.
- Solo Vulkan: `attention` 8x16, `causal`, `masked` y `1 token`, `grad softmax`, `fft STFT`, `recurrent LSTM 2x512`, `GRU 2x1024`, `LSTM 1x128 batch 1`, `grad loss CTC 16x250x5000`.
También por memoria, `a_large_depthwise_convolution_fits` (gpu_agreement) no pasa en gpu:0; en cuda:0 pasa a solas.
`forja-remote` está en la versión 4 del protocolo: cliente y servidor se actualizan a la vez.

**Nota de trabajo**

De t_4b5ff8c9, actualización (27-12). Esto sustituye la lista de mi comentario anterior.

**Filas de la RTX que siguen sin caber** con strata cargado y conservan el tiempo de 6530ca4:
- CUDA, OpenCL y Vulkan: `matmul scores`, `recurrent LSTM 2x1024`, `grad loss RNN-T` (las dos).
- CUDA y Vulkan: `grad cross_entropy 2048x32000`.
- Solo Vulkan: `grad softmax`, `recurrent GRU 2x1024`, `grad loss CTC 16x250x5000`.
`examples/ops` crea ahora solo los tensores del bloque pedido (5a07822): pedir las filas de una en una hace que quepan muchas más.

**Todas las filas contra el binario de 6530ca4**, por turnos y repitiendo las dudosas con una copia de control: HIP 490 filas, OpenCL 449 y Vulkan RTX 235, ninguna peor. Peores de más de un 5 %, ninguna de mi familia:
- Vulkan 880M (489): `conv2d 5x5`, 13,7 -> 20,5 ms (tarjeta t_d3173b22); `matmul 2048` y `distance pairwise L2`, un 5-10 %.
- CPU (507): `index nonzero`, 5,5 -> 17 ms (tarjeta t_b760f812).
- CUDA (436): `index select middle axis` y `linalg solve 256x64`, un 7 %.
Sin comparar por VRAM: 54 en CUDA, 41 en OpenCL y 254 en Vulkan RTX.

### Medir en RTX las filas que no cupieron con strata cargado

`t_49b1db3b`

Continuación de t_4b5ff8c9. El 27-12-2026 strata ocupaba 15/16 GB de la RTX y estas filas no cupieron. En docs/operaciones quedó el tiempo de 6530ca4 (25-12), previo a los kernels actuales.

Filas a medir:
- CUDA, OpenCL y Vulkan RTX: `matmul scores 8x16 heads, 1024`; `recurrent LSTM 2x1024 bidirectional`; `grad loss RNN-T 8x200x512, 40 labels`; `grad loss RNN-T 4x100x4096, 20 labels`.
- CUDA y Vulkan RTX: `grad cross_entropy 2048x32000`.
- Solo Vulkan RTX: `grad softmax`; `recurrent GRU 2x1024 bidirectional`; `grad loss CTC 16x250x5000, 50 labels`.

Antes de empezar: ejecutar `nvidia-smi` y confirmar que hay ~3 GB libres en la RTX. NO parar strata ni aiRouter sin permiso explícito de Alberto; si no hay espacio suficiente, bloquear la tarjeta y reportarlo claramente en vez de intentar liberar memoria por tu cuenta.

Procedimiento:
1. Crear un worktree propio del repo forja-rs (no tocar main de otros worktrees).
2. Compilar `examples/ops` en modo `--release`. Solo una compilación a la vez en la máquina.
3. Ejecutar `bench_quiet.py --final`, tres rondas, con `FORJA_FUSION=off` y `wait`.
4. Para las recurrentes (LSTM, GRU) y `matmul scores`, usar además `--tf32`.
5. Repetir también los tests que no cupieron antes: `gpu_agreement` en `cuda:0`, `opencl:0` y `gpu:0`; y `columns_match_the_passes` en `gpu:0`.
6. Registrar cada fila en docs/operaciones con su razón de rendimiento frente a PyTorch (ratio y explicación).
7. Quitar de docs/operaciones/LEEME.md la nota sobre qué filas no cabían (ya no aplica para estas).
8. Integrar los cambios en la rama `main` local del worktree. NO hacer push.

Hecho cuando:
- Todas las filas listadas están documentadas en docs/operaciones con su razón frente a PyTorch.
- La nota de docs/operaciones/LEEME.md sobre filas que no cabían está eliminada.
- `gpu_agreement` (cuda:0, opencl:0, gpu:0) y `columns_match_the_passes` (gpu:0) pasan.
- Cada fila cumple ratio 1,05 frente a PyTorch, o si no, lleva documentado el perfil que muestra cuál es su límite.
- Cambios integrados en main local, sin push, todo dentro de forja-rs en worktree propio.

### Radeon 880M: repetir con el mismo reposo las filas que salen por detrás en HIP y Vulkan

`t_7acbab0c`

Continuación de t_24f50ae2. La Radeon se limita por temperatura (91 °C) y la tabla se midió sin dar el mismo reposo a forja y a PyTorch: en `conv2d 5x5` el calor solo cambiaba el tiempo de 5,3 a 6,9 ms. Parte de las filas en rojo puede ser eso, y otras pueden estar tapadas.

**Hacer**
1. Repetir por turnos con `--rest=10` en los dos lados (`examples/ops` y `scripts/bench_every_op.py`, `bench_quiet.py --final --all`) las filas de `scripts/ops_table.py --check` en HIP (880M), 47, y Vulkan (880M), 59. Plantilla: `six.py` en la carpeta de t_24f50ae2. Una fila corta no necesita 10 s: comprobar antes con cuántos deja de cambiar.
2. Actualizar `docs/operaciones/*-880m*.txt` y la tabla. Quitar la nota de docs/PENDIENTE.md.
3. Listar las que siguen por encima de 1,05, con su causa medida. Los kernels van en tarjetas aparte.
4. De paso: `sequences_take_few_launches` (tests/gpu_agreement.rs) falla 1 de cada 30 veces en gpu:1, también en `main`, porque cuenta trabajo fusionado de otros tests. Mismo arreglo que `averages_with_padding_take_one_pass`: el mínimo de varias pasadas.

**Necesita la Radeon libre:** los servidores de Alberto están parados solo hasta las 00:05 del 28-12. Después hace falta su permiso.
**Hecho cuando:** cada una de esas filas tiene un tiempo con el mismo reposo en los dos lados y la tabla está al día. Regla de la familia: forja es el centro común; ningún producto escribe sus propios kernels. Integrar en `main` local, sin push.

### Vulkan 880M: matmul 2048 y distance pairwise L2, 6-8 % peores que el 25-12

`t_3daab5af`

Encontrado en t_4b5ff8c9 y repetido en t_d3173b22 (27-12-2026), que solo toca convoluciones y no lo causa.

**Medido** en gpu:1 (Radeon 880M, Vulkan), `--release --final`, FORJA_FUSION=off, cuatro rondas alternadas, mejor de cada lado, binario de 6530ca4 contra el de t_d3173b22:
- `matmul 2048`: 7,10 -> 7,54 ms (7,10-7,36 contra 7,54-8,05: los rangos no se cruzan).
- `distance pairwise L2`: 2,14 -> 2,31 ms (2,14-2,47 contra 2,31-2,45: los rangos se cruzan, puede ser ruido).

**Hacer:** más rondas con una segunda copia del binario viejo de control; si se confirma, comparar los kernels con `forja::profile` y buscar el commit (los de `src/backend/gpu/product.rs` del 25-12 en adelante, por ejemplo 6cf4ab2 y c34343b).

**Hecho cuando:** las dos filas vuelven a los tiempos de 6530ca4 sin que otra de `matmul` empeore más de un 5 % en gpu:0 ni gpu:1, o queda probado que es ruido.

Reglas: todo en forja-rs, worktree propio, integrar en `main` local, sin push. Se creó bloqueada para no quitar sitio a otras: nadie la espera, se puede soltar cuando se quiera.

## 5. Velocidad de modelos enteros y entrenamiento

### LLM en CUDA: leer prompts al ritmo de llama.cpp (ahora 0,38-0,49)

`t_1b8355c6`

Generar ya iguala o supera a llama.cpp (t_682a8632). Leer el prompt va al doble que antes, pero sigue por detrás. RTX 5060 Ti, 25-12-2026, `bench -p 512 -n 0 -r 3 --cache f16` contra `llama-bench -p 512 -n 0` b13548, con `bench_quiet --final --all`:

| Modelo | Antes (tokens/s) | Ahora | llama.cpp | Proporción |
|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 8952 | 15432 | 31733 | 0,49 |
| Qwen3-4B Q4_K_M | 1264 | 2657 | 6840 | 0,39 |
| Qwen3-8B Q8_0 | 784 | 1560 | 4091 | 0,38 |

**Lo que se sabe (perfil orientativo del 4B, con otros programas en marcha):** el 81 % del tiempo de GPU son productos de `src/backend/native/stream.c` (`split_*_32_2`). El resto: `Kernel2` (sin identificar, quizá cuBLAS) 3,5 %, softmax 2,5 %, swiglu 2,5 %, rms_norm 1,8 %.

**Por qué cuesta:** con cientos de filas manda el cálculo y no la memoria. Las activaciones van en 24 bits, tres productos de bytes; llama.cpp las redondea a 8 bits, un solo producto. Es una hipótesis que eso explique casi todo: calcular primero el techo de los tensor cores con tres bytes y con dos.

1. Medir el techo (`mma.sync` s8 por ciclo, por 3 y por 2) y decir hasta dónde se puede llegar sin perder precisión.
2. Afinar los kernels de más de 32 filas (tamaño de tesela, lecturas compartidas), y la atención de prompts, que aún se compone de operaciones sueltas.
3. Si no se llega a 1,0 siendo exactos: presentar las opciones con su pérdida medida (dos bytes = 16 bits; un byte = lo de llama.cpp). Cambiar la precisión por defecto lo decide Alberto (relacionada: t_3f53b140).

**Hecho cuando** los tres modelos llegan a 1,0 con 512 tokens, o hay prueba del límite con la precisión actual y las opciones medidas; los textos no cambian; generar no empeora.

Reglas: todo en forja-rs; worktree propio; tests de lo tocado en cpu, cuda:0, **opencl:0** y gpu:0 antes de integrar (la tarjeta anterior rompió OpenCL por no probarlo); sin push. La Radeon está colgada hasta reiniciar: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json FORJA_HIP_LIB=/nonexistent`.
Herramientas: `scripts/kb3.py`, `sweep3.py`, `quietprof.sh`, `micro2.py` en el workspace de t_682a8632.

**Nota de trabajo**

**Mejora integrada en `main` local, pero el criterio NO se cumple.** PENDIENTE DE SUBIR: AjRoAs/forja-rs dbb52fd (código en 208eea7) y AjRoAs/inferllm-rs d61815f.

512 tokens, mediana de 3 rondas `--final --all`, frente a llama.cpp: 0.6B 0,82 -> **0,87**; 4B 0,61 -> **0,61**; 8B 0,57 -> **0,61**.

**Distancia al techo exacto** (ciclos por tesela, productos grandes sueltos): Q8_0 va a 18-18,5 y la prueba mínima da 14,5, un 25 % de más. La orden pedía un 10 % o la prueba de por qué no, y no tengo ninguna de las dos. Q4_K va a 19-19,5 y Q6_K a 31, sin prueba mínima propia; Q6_K necesita el doble de productos.

**Probado hoy sin ganancia:**
- Teselas más pequeñas: 23-65 % más lentas.
- Otros momentos u orden de las cargas.
- Kernel sin el reparto de teselas sobrantes: Q4_K gana menos de un 1 %, Q6_K pierde un 5 %.
- Activaciones leídas de L1 sin pasar por la memoria del grupo: 40-55 % más lento.

**No hecho de lo que pedía la reanudación:** estudiar en el código de llama.cpp cómo reparte el lote y si calcula los logits de todas las filas. Tampoco he afinado lo que no son productos (en el 4B, un 14 % del tiempo de GPU: atención, swiglu, dígitos y normas).

**Comprobado:** 10 binarios de test en cuda:0, opencl:0, gpu:0 (RTX) y cpu; tras el rebase, 4 de ellos en los cuatro. Clippy limpio, textos 20 de 20 iguales, generar igual en los tres modelos. **Sin probar:** suite completa, suite de forja-remote, HIP, Radeon, navegadores. La tabla de 2 y 1 byte sigue tal cual, medida antes de esta mejora.

**Nota de trabajo**

La parte exacta que falta sigue en t_d1d79899. Esta espera la decisión de Alberto sobre los 16 bits como opción. No dividir en más tarjetas.

**Nota de trabajo**

Lo exacto está hecho en t_d1d79899 (f1caf6f): 0,95 / 0,66 / 0,65 con techo calculado de 1,13 / 0,79 / 0,76. Solo falta que Alberto decida si se añaden los 16 bits como opción (t_3f53b140). No dividir ni repetir lo ya hecho.

### CPU: productos con pocas filas, por detrás de ggml

`t_06441e0f`

Generar texto token a token es un producto con una fila, y ahí ggml suele ganar (`docs/COMPARATIVA.md`):
- `Q8_0` y `Q4_0` con pocas filas: ggml va hasta 2 veces más rápido.
- `IQ1_M` 1,5 veces; también `Q3_K`, `IQ4_NL`, `TQ1_0`, `TQ2_0`, `IQ1_S`, `IQ2_XXS` e `IQ2_XS`.
- `bf16` desde 16 filas: ggml usa AVX512-BF16 y va hasta 3 veces más rápido.

Leer antes lo que dejó hecho `t_c11d4f07`. Al terminar, **repetir en frío todas las tablas contra ggml**, que se midieron con la máquina cargada. Hecho cuando ningún formato va más de 1,1 veces más lento que ggml con 1, 16 y 256 filas, o queda explicado por qué no se puede.

**Nota de trabajo**

MEMORIA: `widen` usó 51 GB a las 23:07 y tiró a 6 workers. Todo programa que cargue o convierta modelos grandes va con `systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 <orden>`; mira `free -g` antes.

**Nota de trabajo**

Código integrado en `main` local (011961b, 317/317 en cpu, gpu:0, gpu:1, cuda:0, hip:0, opencl:0 y xdna; clippy limpio). **Falta solo la tabla en frío y sus docs.**
- La mide `python3 -I when_quiet.py $PWD/ggml-final $PWD/cold.txt 2 7` en el workspace: espera a que las demás tarjetas usen menos de 2 núcleos. Resultado en `cold.txt`; las filas `LATE` no valen.
- Después: sustituir las tres tablas de `docs/COMPARATIVA.md` («Pesos cuantizados, contra ggml») y sus conclusiones, y anotar en `docs/PENDIENTE.md` lo que quede por encima de 1,1.
- Medido en huecos limpios con versiones previas: `bf16` con 256 filas 1,10-1,15 (límite: forja no redondea las activaciones a bf16; ggml sí, con error 2e-3). Dudosos con una fila: `Q2_K` (~1,1), `IQ1_S`, `IQ1_M`, `IQ2_S`.

**Nota de trabajo**

Aparcada el 24-12-2026 para liberar el hueco: el código ya está en main (011961b) y solo falta la tabla en frío con todos los hilos. En el workspace, t4cold.txt ya tiene los 25 formatos con pocos hilos. La sesión interactiva la soltará cuando la cola esté vacía y la máquina libre: entonces, when_quiet.py, las tablas de docs/COMPARATIVA.md, docs/PENDIENTE.md y cerrar.

### CPU: modelos en 8 bits y convoluciones F32, a la par de onnxruntime

`t_b8994898`

Seguimiento de `t_d980e06e`, que ya calcula en enteros (`src/backend/integer.rs`, `src/graph/integer.rs`).

**Punto de partida** (ms de CPU, un hilo, 12 rondas alternadas con onnxruntime 1.32, carga 20-28; mínimo de cada uno y mediana de los cocientes):

| Modelo | forja | onnxruntime | Veces |
|---|---|---|---|
| mobilenetv2-12-qdq (model zoo) | 12,0 | 4,4 | 2,5 |
| resnet18 en 8 bits | 22,8 | 13,2 | 1,8 |
| mobilenetv2 F32 | 18,5 | 8,7 | 2,7 |
| resnet18 F32 | 88,1 | 46,3 | 2,2 |

**Ya mirado:** el bucle de `x86::packed` no pasa por la pila (24 `vpdpbusd` por grupo, 2 lecturas). Queda por medir con la máquina libre: el coste de `finish` y de `slide_rows` por bloque de 32 en las convoluciones por canales, bloques a medias (49 posiciones ocupan 64) y buffers sin alinear a 64 bytes.

**Fuera de x86:** en ARM hay solo un bucle portable; falta `sdot`/`i8mm`.

**Hecho cuando** el cociente baja de 1,3 en los cuatro modelos, o se explica con medidas por qué no; mismos resultados que ahora (`tests/quantization.rs`, `examples/onnx_ops`), y tiempos en `docs/COMPARATIVA.md#modelos-en-8-bits`.

Reglas de siempre: worktree propio, commit solo de lo propio, integrar en `main` local y anotar «pendiente de subir».

**Nota de trabajo**

Al día (26-12): las convoluciones F32 (resnet18, mobilenetv2) ya igualan a onnxruntime (t_75eacbee). Queda solo la parte de 8 bits.

### Modelo repartido: leer prompts largos en la GPU también para las capas de la CPU

`t_993601e6`

Con `--device N@cuda:0+cpu`, forja calcula en la CPU las capas que están en la CPU, también con prompts largos. llama.cpp, con 32 filas o más, sube esos pesos a la GPU y multiplica allí (`op-offload`, que se quita con `llama-bench -nopo 1`).

Medido en t_ab8c4c47 (RTX 5060 Ti, 6 hilos por programa, otros procesos ocupando 15-19 núcleos, prompt de 128 tokens, mediana de la proporción forja / llama.cpp de cada ronda): Llama-3.2-1B f32 con 8@cuda:0+cpu 0,38 y Qwen3-8B Q8_0 con 18@cuda:0+cpu 0,28. OJO: sin op-offload la proporción de Llama-1B sigue en 0,34, y con todo en la CPU en 0,38, así que buena parte viene de los productos de la CPU (t_06441e0f), no de esto. Lo primero es repetir la medida con t_06441e0f integrada y decidir si aún merece la pena.

Decisión previa: dónde va. Genérico, en forja (regla 5 de la hoja de ruta): por ejemplo, que un bloque colocado en la CPU pueda ejecutarse en la GPU con una copia temporal de sus pesos cuando el estado tiene muchas filas. El umbral se elige midiendo (coste de subir los pesos por PCIe contra calcular en la CPU), no a ojo. Puntos de contacto: `src/placement.rs`, `io::Weight::to_device`, `inferllm-rs/src/model.rs`.

Hecho cuando: un prompt de 512 tokens con el mismo reparto va al menos tan rápido como llama.cpp por defecto en Llama-3.2-1B f32 y Qwen3-8B Q8_0, en rondas alternadas (`inferllm-rs/scripts/bench.py --devices N@cuda:0+cpu`), con el mismo texto que ahora, sin que generar vaya más lento y sin pasar de la memoria que cuenta `Setup::place`. O bien se demuestra con medidas que no compensa y se documenta.

Reglas: worktree propio, integrar en main local, sin push (escribir «pendiente de subir: repo commit»). Programas con modelos grandes, siempre bajo `systemd-run --user --scope -p MemoryMax=...`. Actualizar docs/BACKENDS.md («Un modelo en varios dispositivos»), docs/COMPARATIVA.md y docs/PENDIENTE.md.

### Repetir un tramo sin volver a encolar cada operación (grafos de CUDA)

`t_b9bfa84e`

Lo que queda de `t_90eb5d8d`: el `Graph`/`capture` de `burn-tensor` y el `RouterGraph` de `burn-router`. Graban un tramo de operaciones y lo repiten con un solo lanzamiento (`cudaGraphLaunch` en CUDA).

**Qué hay:** `Graph::capture` convierte un modelo de forja en `graph::Graph` y `Session` lo repite, pero en GPU va nodo a nodo: cada operación se vuelve a encolar.

**Medir antes de escribir.** Lanzar un kernel en CUDA costó unos 10 us con la máquina cargada (nsys, 43864 lanzamientos). La fusión ya quita muchos. Comprobar con `examples/fusion` y con `inferllm-rs` cuánto tiempo pasa la GPU parada esperando lanzamientos. Si es menos del 5 %, decirlo y cerrar la tarjeta.

**Decisión previa:** los buffers de un grafo de CUDA son fijos, y los de forja salen de un pool. Hace falta un plan de memoria por sesión.

**Hecho cuando** una `Session` en `cuda:0` da los mismos bits con y sin repetición, con el tiempo medido en un transformer pequeño y en la generación de un LLM, o cuando la medida diga que no compensa.

**Archivos:** `src/graph/session.rs`, `src/backend/native/cuda_hip.rs`. Al cerrar, actualizar `scripts/burn_parity.txt` y ejecutar `python scripts/burn_parity.py`.

Reglas: worktree propio, commit solo de lo propio, integrar en `main` local y completar sin push («pendiente de subir: forja-rs <commit>» en el resumen).

### Velocidad: entrenar en Vulkan va de 2 a 3 veces por detrás de Burn

`t_9edff579`

Salió al medir `burn-forja` (t_ba7f99a1) con los ejemplos de Burn 0.23.0-pre.4 en la RTX 5060 Ti. En CUDA forja va parecida a Burn; en Vulkan no.

| Segundos por época | forja `gpu:0` | Burn Vulkan | forja `cuda:0` |
|---|---|---|---|
| custom-training-loop (lotes de 64) | 20-25 | 7,5-11 | 4,1-5,3 |
| mnist (lotes de 256) | 46-61 | 14-46 | 23-25 |
| text-classification (transformer) | 101-175 | 47-54 | 59-64 |

Medido con la máquina cargada (de 7 a 25). El backend Vulkan **no se ha perfilado**: la causa no se sabe.

**Por dónde empezar**
- Perfilar antes de tocar nada: tiempo por núcleo y tiempo de CPU por lanzamiento. custom-training-loop da unos 20 ms por paso con redes diminutas, así que puede ser coste por lanzamiento y no cálculo.
- Sospechas sin comprobar: conv2d y sus gradientes copian todas las ventanas en Vulkan (docs/PENDIENTE.md, punto 2), la reserva de 512 MiB de `gpu.rs` (en CUDA una reserva pequeña costaba la mitad del paso) y las lecturas de un número por paso.
- Cómo montar los ejemplos y qué se cambió en ellos: docs/MIGRAR-DE-BURN.md. Burn afina sus núcleos tras cada recompilación: ejecutarlo una vez antes de medir.

**Hecho cuando**
- Se sabe adónde va el tiempo de un paso en Vulkan, con cifras.
- custom-training-loop en `gpu:0` baja a menos de 1,5 veces el tiempo de Burn Vulkan, intercalando los dos, o queda escrito por qué no se puede.
- Sin pérdidas en CUDA, HIP ni CPU; suite completa en todos los dispositivos y tests en navegador, porque se toca `gpu.rs`.
- Actualizados docs/MIGRAR-DE-BURN.md, docs/COMPARATIVA.md y docs/PENDIENTE.md.

Reglas: worktree propio, integrar en `main` local y completar la tarjeta con «pendiente de subir: AjRoAs/forja-rs COMMIT»; los workers no hacen push.

### Vulkan: la reserva de buffers se vacía en cada paso al entrenar (mnist de Burn)

`t_fff5980f`

Sale de t_ba7f99a1 (burn-forja).

**Qué pasa**
`Pool::give_back` de `src/backend/gpu.rs` guarda libres como mucho `max(idle_bytes, most)`. Al pasarse, tira TODOS los libres. Un buffer solo sirve para su tamaño, así que un bucle estable puede necesitar libres más bytes de los que usa a la vez: entonces vacía y vuelve a crear en cada paso.

Medido en CUDA con el ejemplo `mnist` de Burn (lotes de 256), que pide los mismos tamaños: 537 MiB libres a la vez, pico en uso 435, tope 512. En CUDA/HIP/OpenCL se arregló subiendo el tope a 2 veces el pico (`src/backend/native/mod.rs`, `Pool::keep`): de 34-39 a 22-27 s por época.

En Vulkan (gpu:0, RTX 5060 Ti), cambiando solo `self.most` por `2 * self.most`: 138 -> 86 s por época. **Es UNA ronda con la GPU compartida y carga 20-28**: repetir antes de creérselo. No se ha contado cuántas veces se vacía.

**Por qué no se hizo allí**
El tope de Vulkan se acaba de ajustar (commit d84000f) para que SD Turbo no pase de unos 4,4 GB. Doblarlo puede gastar más VRAM, y en la Radeon 880M el montón rápido es de 2 GiB.

**Hecho cuando**
- Se cuenta cuántas veces se vacía la reserva por paso, antes y después, en `mnist` de Burn y en `examples/mnist`.
- Tope elegido con medidas: tiempo de `mnist` de Burn en gpu:0 y gpu:1, y memoria y tiempo de SD Turbo (imagine-rs) en gpu:0, antes y después, en rondas alternas. Valorar soltar solo los tamaños que no se han pedido desde el último vaciado, en vez de todos.
- Test de la reserva que falle con el tope actual. Suite verde en gpu:0 y gpu:1; el navegador sigue con su tope de 512 MiB.
- Actualizar `docs/BACKENDS.md` (párrafo de la memoria liberada) y la tabla de `docs/MIGRAR-DE-BURN.md`.

**Cómo repetirlo**
Ejemplos de Burn 0.23.0-pre.4 (aa816f6) con `burn-forja`: ver `docs/MIGRAR-DE-BURN.md`. Alternar binarios en el mismo bucle.

**Reglas**
forja es el centro común de la familia de productos: el arreglo va en forja, no en los productos. Worktree propio, commit solo de lo propio, integrar en `main` local con tests verdes; los workers no hacen push: escribir «pendiente de subir: forja-rs COMMIT» en el resumen.

**Nota de trabajo**

Dato nuevo de t_ba7f99a1 (24-12, 08:30): la fusión automática (b561b6c) entró en `main` DESPUÉS de las medidas de esta tarjeta, y cambia qué buffers se piden. Con ella, `mnist` de Burn en gpu:0 da 29-37 s por época en una ronda y 60-99 en otra con más carga (Burn Vulkan: 13-14 y 26-30). Empieza por contar cuántas veces se vacía la reserva con el `main` actual: si ya no pasa, cierra la tarjeta diciéndolo y busca la diferencia en otro sitio (la normalización por lotes que compone Burn).

### Entrenar con dropout y lotes de longitud variable en CUDA: la máscara sale de la CPU y la memoria no se reutiliza

`t_21b54614`

Medido en t_96302893 con el ejemplo `text_classification` de `crates/forja-train` (transformer de 3 M de parámetros, lotes de 64 frases de hasta 64 palabras, RTX 5060 Ti por CUDA, máquina a carga 11-30): una época de 469 lotes tarda 22-35 s, 48-74 ms por lote. La validación, sin gradientes ni dropout, unos 5 ms por lote.

`nsys` sobre 100 lotes y la validación (8,6 s en total): los 14 kernels que más tardan suman unos 0,98 s; el resto es espera en la CPU:
- `cuMemAlloc` 18 500 llamadas, 1,4 s; `cuMemFree` 17 900, 1,1 s.
- `cuMemcpyHtoD` 7 200 copias, 3,5 GB, 0,7 s.
- 142 000 lanzamientos de kernels, 0,77 s (`binary` 50 000, `unary` 39 000, `reduce` 18 000): mirar también de dónde salen tantos.

Causas vistas en el código:
1. `nn::dropout` (src/nn.rs) genera la máscara número a número en la CPU y la sube. En `main` ya existe `Tensor::uniform_seeded`, que la calcula en el dispositivo.
2. `Pool` (src/backend/native/mod.rs) solo reutiliza una memoria del tamaño exacto y, al llenarse, las suelta todas. Con lotes de longitud variable cada lote pide tamaños nuevos. Falta redondear a clases de tamaño, midiendo cuánta memoria se pierde. Mirar si Vulkan tiene el mismo problema.

Decidir antes: con `uniform_seeded` cambian los números de una semilla dada. La semilla de cada máscara debe salir del `Rng` de la capa, para que `ModuleExt::rng_states` y la reanudación bit a bit de `forja-train` sigan valiendo.

Hecho cuando:
- La época de texto y un lote suelto están medidos antes y después, intercalados y contra PyTorch con el mismo modelo, en cuda:0 y gpu:0.
- `examples/mnist` (tamaños fijos) y la memoria máxima no empeoran, medido.
- `cargo test` pasa en cpu, gpu:0, gpu:1, cuda:0, hip:0 y opencl:0, con `crates/forja-train` incluido (reanudación con dropout), y clippy limpio.
- docs/PENDIENTE.md y docs/COMPARATIVA.md actualizados.

Reglas: forja es el centro de la familia de productos; el arreglo va en el núcleo y no en `forja-train`. Worktree propio, commit solo de lo propio, integrar en `main` local y cerrar con «pendiente de subir: AjRoAs/forja-rs <commit>».

**Nota de trabajo**

Las dos causas están resueltas en `main`: la máscara del dropout sale del dispositivo (t_1c716291) y la memoria de CUDA se reutiliza con lotes variables (11b4f3b). Medido el 24-12 en cuda:0 con `text_classification` (1 época, 12 800 artículos): 12,3 s antes, 3,1 s ahora; 16 `cuMemAlloc` en toda la ejecución.

Falta de lo que pide esta tarjeta: comparar con PyTorch el mismo modelo, medir en gpu:0, y MNIST y la memoria máxima sobre la versión final. También mirar por qué hay 145 000 lanzamientos de kernels (2,0 s de `cuLaunchKernel` en una ejecución de 7,9 s bajo `nsys`, con 1,0 s de kernels).

### CPU: las operaciones diminutas gastan 5x más CPU con los hilos de Rayon

`t_bb74dfff`

Medido en la tarjeta t_01541d63 (main da4fd82): `target/release/examples/cartpole --seeds 1,2` (crate forja-rl, MLP 4-64-64-2, lotes de 8 a 128, CPU) gasta 43 s de CPU por cada 7 s de reloj con los hilos por defecto, y con RAYON_NUM_THREADS=1 gasta 9,4 s de CPU en el mismo reloj. Los hilos giran sin ganar nada.

Hecho cuando: con los hilos por defecto, ese ejemplo gasta como mucho 1,5x la CPU de RAYON_NUM_THREADS=1 sin ser más lento, y examples/bench y examples/mnist no empeoran (comparar binarios viejo y nuevo intercalados). Ver src/backend/threads.rs y la regla de ~2^17 multiplicaciones por tarea.

forja es el centro compartido de los productos: el arreglo va en el núcleo, no en forja-rl. Worktree propio, integrar en main local; los workers no pueden hacer push: dejar «pendiente de subir».

### Difusión: velocidad, memoria y medidas en GPU

`t_1054f30e`

En `~/proyectos/forja-diffusion`. Primera medida, SD Turbo 512x512, 1 paso, CPU con 10 hilos, forja `7652e5f` contra diffusers 0.43 + PyTorch 2.16, mejor de 8 pasadas en 2 rondas, con carga 7-18:

| | forja | diffusers |
|---|---|---|
| CLIP (s) | 0,14 | 0,14 |
| U-Net (s) | 3,09 | **2,25** |
| VAE (s) | **6,47** | 7,23 |
| Total (s) | 9,95 | 9,92 |
| Memoria máxima (GB) | 8,1 | **6,2** |

- Repetir en frío y añadir CUDA, HIP y Vulkan (hoy el crate solo activa la feature `native`), y DiT. En GPU, contra PyTorch con CUDA; el venv actual es solo de CPU.
- Bajar el tiempo del U-Net y la memoria: soltar antes los tensores, pesos en `f16`/`bf16`, VAE por trozos.
- Dejar el banco de pruebas en el repo.

Hecho cuando el U-Net va a la par de PyTorch en CPU, a menos de 1,5 veces en CUDA, la memoria no supera la de diffusers, y la imagen sigue a 2/255 o menos.

**Nota de trabajo**

REANUDADA (24-12-2026). No falló tu trabajo: a las 23:07 el programa `widen` de otro worker usó 51 GB, el sistema se quedó sin memoria y Hermes se reinició, cortando a 6 workers. Tu worktree sigue en el workspace de esta tarjeta, con sus commits y cambios sin confirmar: empieza por `git status` y `git log main..HEAD`, y continúa desde ahí, no desde cero. MEMORIA: todo programa que cargue o convierta modelos grandes va con límite, `systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 <orden>`, y mira `free -g` antes.

**Nota de trabajo**

La sesión interactiva cerró a las 16:30 el bucle pairs.py (7 rondas, 3 h en marcha), que seguía midiendo en CPU con la tarjeta pausada. Sus resultados parciales siguen en el scratch; se midieron con la máquina muy cargada. Relanzarlo al reanudar si hace falta.

**Nota de trabajo**

INTEGRADO en main y subido el 24-12-2026 por la sesión interactiva todo lo que había en commits de esta tarjeta (en t_f475bb9d, también su documentación sin confirmar). Al reanudar, partir de main.

## 6. Funciones nuevas

### Fase 6b: modelo ONNX entero en la NPU de AMD (XDNA 2)

`t_a50188b2`

Contexto: t_9ca55e34 dejó `forja::graph` (importar ONNX, especializar, optimizar, `Session`) y el trait `graph::Engine` (`Backend::graph_engine()`), con motores para QNN y OpenVINO. La NPU de AMD (`xdna`, la única NPU real de esta máquina) sigue haciendo solo productos 512x512 bf16 (`assets/npu`, `src/backend/xdna.rs`).

Qué hacer: un `graph::Engine` para XDNA que ejecute un tramo de nodos en una sola sumisión (o varias encadenadas sin volver a la memoria del host entre operaciones).
Por decidir primero: (1) generar los programas con mlir-aie/IRON por modelo (en tiempo de compilación, como `scripts/build_npu_kernels.py`) o una biblioteca fija de kernels (conv 3x3/1x1, depthwise, relu/clip, pooling, gemm) encadenados por DMA; (2) bf16 de entrada con acumulación f32; (3) límites de memoria por tile (64 KB) y de contextos (compartidos con FLM).
Hecho cuando: `tests/data/mnist-12` corre en `xdna` con `Session::programs()==1` y `host_nodes()==0`, y coincide con la CPU dentro del error de bf16 (2e-2 relativo); medir también squeezenet1.1 o mobilenetv2 si caben.
Docs: BACKENDS.md (Modelos enteros en la NPU), PENDIENTE.md punto 4, COMPARATIVA.md.
Archivos que tocan otras tarjetas: src/backend/xdna.rs, assets/npu.

### Modelos ONNX repartidos entre dispositivos (graph::Session)

`t_f475bb9d`

`Setup::place` (t_ab8c4c47) reparte un modelo escrito en Rust por bloques con nombre. Un grafo ONNX no tiene bloques: `graph::Session` lo ejecuta entero en un dispositivo, y en las NPU parte solo lo que el motor rechaza (el resto va a la CPU).

Falta poder dar varios dispositivos a `Session` y que corte el grafo donde menos datos cruzan, con las mismas reglas que `src/placement.rs`: a mano (`20@cuda:0+cpu`, aquí por nodos o por bytes de pesos), según `Device::free_memory`, o `auto` midiendo. Reutilizar `placement::{Devices, fill, choose}`; no escribir otro algoritmo.

Decisión previa: cómo cuenta el usuario los trozos en un grafo (bytes de pesos, nodos o nombres). Proponerla en un comentario antes de programar.

Límite conocido: cortar un modelo que cabe en la GPU rápida lo hace más lento. El caso útil es el que no cabe.

Hecho cuando: un modelo del zoo da la misma salida (error <= 3e-5) repartido entre CUDA y CPU que en un solo dispositivo, `auto` no va más de un 5 % peor que el mejor dispositivo solo, y hay un caso con `Device::limit_memory` en el que solo cabe repartido. Suite en cpu, gpu:0, cuda:0, hip:0 y opencl:0; clippy y `--no-default-features` limpios. Sin push: escribir «pendiente de subir: repo commit». Actualizar docs/BACKENDS.md, docs/COMPARATIVA.md y docs/PENDIENTE.md.

**Nota de trabajo**

**Decisión previa: cómo se cuentan los trozos de un grafo**

`N@dispositivo` sigue contando **bloques**, igual que en `Setup::place`. En un grafo los bloques los busca forja: tramos de nodos seguidos, cortados donde cruzan menos bytes, y ninguno con más de 1/32 de los pesos salvo que sea un solo nodo con pesos. `Graph::blocks()` los lista (nodos, bytes de pesos, bytes que cruzan) para saber qué número escribir.

Descartado:
- **Nodos:** el número no dice nada (BERT tiene cientos) y casi cualquier corte a ojo cae dentro de una capa, con varios tensores cruzando.
- **Bytes de pesos:** es lo que ya hace `cuda:0+cpu` solo, con la memoria libre. Para bajar el tope está `Device::limit_memory`.
- **Nombres:** muchos ONNX no los traen o son `Conv_123`.

Cómo se reparte:
- `cuda:0+cpu`: el primero se llena desde el final, misma regla que en `place` (`fill`).
- `auto`: mide cada bloque en cada dispositivo y el modelo entero donde quepa. Prueba a dejar en la GPU el final o el principio, porque en una CNN los pesos están al final y el cálculo al principio. Un reparto solo sustituye a un dispositivo que puede con todo si, montado y medido, gana de verdad.
- No se corta donde cruza una secuencia o un valor de tamaño desconocido.
- Los pesos compartidos por varios bloques se cuentan una vez por dispositivo.

**Nota de trabajo**

INTEGRADO en main y subido el 24-12-2026 por la sesión interactiva todo lo que había en commits de esta tarjeta (en t_f475bb9d, también su documentación sin confirmar). Al reanudar, partir de main.

### Importador de ONNX: calcular en 64 bits en CPU (double, int64, uint64)

`t_8197f778`

Backlog. Bloqueada a propósito: gana pocos tests; la libera el usuario si le interesa.

**Situación**
Desde t_c0e0fbd0 los tensores `F64`, `I64` y `U64` calculan en 64 bits en CPU y NPU (`Device::computes`). El importador (`forja::graph`) sigue pasando todo a 32 bits en todos los dispositivos:
- `src/graph/ops/mod.rs`: `working()` convierte los float de 16 bits o más en `F32` y los enteros de más de 16 en `I32`; `Val::from_ints` satura.
- `src/graph/onnx.rs`: `decode()` lee `double` como `f32` (`Data::F32`).
- `src/graph/ops/math.rs`: `bit_cast` trata un `double` como un `f32`.

**Qué ganaría**
De los 2228 tests de ONNX (hoy 2158), como mucho 6: `BitCast`, `BitShift` y `Pack` con valores que no caben en `i32`, y `test_log1p_near_negative_one_float64`. Este último ya pasa con `Tensor::log1p` en `F64`, comprobado con el ejecutor anterior de `examples/onnx_ops`.
NO cuentan los `LogSoftmax` `_expanded` en float64: `1 + 8,5e-18` es 1 también en `f64`.

**Preguntas abiertas**
- ¿`Data::F64` nuevo? `Data` es un enum público: revisar todos sus `match`, incluidos los motores QNN, OpenVINO y TFLite, que siguen en 32 bits.
- ¿`working(dtype, dev)` con `dev.computes(dtype)`? El plegado de constantes corre en CPU: no debe dar otros valores que la ejecución en GPU.
- Coste: los índices y formas `int64` ocuparían el doble en CPU. Medir los modelos del zoo antes y después.

**Hecho cuando**
- En CPU un grafo con `double` calcula en `f64` y con `int64` no satura; los 6 tests pasan y ninguno deja de pasar (`onnx_ops --check`).
- GPU, QNN, OpenVINO y TFLite sin cambios; los modelos del zoo dan lo mismo y no van más lentos.
- docs/ONNX.md, COMPARATIVA.md y PENDIENTE.md al día. Commit solo de lo propio, integrar en `main` y `git push origin main`.

### inferllm-rs: Mistral, Gemma, SentencePiece, tekken y YaRN desde directorios de Hugging Face

`t_59933e57`

En `~/proyectos/inferllm-rs`. t_d335e56f añadió desde GGUF: SentencePiece, tekken, YaRN/NTK, plantillas de chat, y las arquitecturas `mistral3`, `gemma`, `gemma2` y `gemma3`. `src/source.rs` (t_03945e8c) convierte directorios de Hugging Face en metadatos de GGUF, pero solo para llama, qwen2 y qwen3 con BPE de bytes. Falta en `src/source.rs`:

- `model_type` `mistral`, `ministral3`/`mistral3`, `gemma`, `gemma2`, `gemma3_text` (y el `text_config` de los multimodales): claves de `Config::from_metadata`, nombres de tensores (las normas posteriores de Gemma; ojo: `post_attention_layernorm` es otra norma en Gemma 2/3 que en LLaMA), y lo que hace el conversor de llama.cpp con los pesos (Gemma suma 1 a las normas).
- `layer_types`/`sliding_window`, `hidden_activation` GELU, topes de Gemma 2, `rope_local_base_freq`.
- `rope_type: yarn` y `dynamic`, con sus betas, mscale y `attention_factor`. Lo que no se reconozca sigue siendo un error.
- `tokenizer.json` de tipo SentencePiece (BPE con `byte_fallback` y normalizador `▁`) y la expresión regular de tekken.
- `gptq` y `awq` con Gemma: las normas posteriores van dentro de `Model::through`, pero `awq_layer` no las tiene en cuenta en la búsqueda; probarlo o rechazarlo.

Hecho cuando un Mistral, un Gemma 2 o 3 y un modelo con YaRN, abiertos como directorio, dan en `f32` el mismo texto greedy que transformers (12 prompts de `scripts/prompts.py`, salvo empates demostrados con `inferllm-rs margin`), y `inferllm-rs convert` da los mismos tensores y vocabulario que el conversor de llama.cpp. En cpu y cuda:0 al menos.

Reglas: forja es la pieza central (dispositivos, cuantización y formatos): nada atado a un dispositivo ni a f32, ni lectores o kernels propios; lo genérico que falte va en forja. Worktree propio, integrar en `main` local, sin push (anotar «pendiente de subir»). Modelos grandes, bajo `systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0`; a llama.cpp dale siempre `-c`, porque reserva la caché de todo el contexto del modelo. Actualizar README y docs/RESULTADOS.md.

### Difusión: más modelos y funciones

`t_2f393d29`

Hoy son dos perfiles fijos: SD Turbo a 512 con un paso y DiT a 256 con diez.

- Tokenizador de CLIP en Rust, para escribir el prompt sin Python.
- Planificadores: Euler, Euler a, DDIM, DPM++ 2M y flow matching; número de pasos, guía y prompt negativo; tamaños distintos y lotes.
- Encoder del VAE: imagen a imagen e inpainting.
- Modelos: SD 1.5 y SDXL, y uno moderno de flow matching (SD3 o Flux) con pesos cuantizados para que quepa en 16 GB. Leer también los GGUF de difusión.
- LoRA de difusión.

Revisar la licencia de cada modelo; no incluir pesos en el repo. Hecho cuando cada modelo y planificador coincide con diffusers con el mismo ruido inicial (2/255 o menos en `f32`).

**Nota de trabajo**

El repo se llama ahora ~/proyectos/imagine-rs (antes forja-diffusion), crate y ejecutable `imagine-rs`; remoto privado AjRoAs/imagine-rs.

### speak-rs, view-rs, translate-rs y transcribe-rs: pasar a io::Weights y forja::Setup

`t_8b87095f`

Regla 5 de docs/HOJA_DE_RUTA.md de forja: ningún producto tiene lectores, cuantizadores ni opciones propias. inferllm-rs e imagine-rs ya cumplen y sirven de ejemplo (`Model::load` de cada uno).

Uno a uno, en este orden, y cada uno en su worktree y con su commit:
1. **speak-rs:** `src/weights.rs` elige el lector por la extensión y tiene su propio `--dtype`; `src/kokoro.rs` abre `PtFile` para las voces. Conservar los codificadores en otro dispositivo.
2. **view-rs:** `src/rfdetr.rs` usa `PtFile` directamente.
3. **translate-rs:** `src/marian.rs` elige entre safetensors y `.bin`.
4. **transcribe-rs** (worktree ~/proyectos/transcribe-rs-forja, rama `forja`): lector de GGUF y cuantización propios. Si resulta grande, crear una tarjeta aparte y dejarla fuera de esta.

upscale-rs queda fuera: nace con esta regla en su propia tarjeta. Comprobar antes de empezar si hay otra tarjeta trabajando en cada producto.

Hecho cuando cada producto da la misma salida que antes, comparada byte a byte con el binario anterior en CPU y cuda:0, acepta `--device`, `--dtype` y `--quant`, y la matriz de forja (docs/COMPARATIVA.md) tiene sus filas medidas, no tomadas de su documentación.

Los workers no pueden hacer push: commit, integrar en `main` local y completar con «pendiente de subir: <repo> <commit>».

**Nota de trabajo**

Renombrado: los productos ya usan `forja = { package = "forja-rs", path = "../forja-rs" }` (en main, sin push; transcribe-rs en la rama `forja`, 9d34377). En el workspace, el worktree de forja debe llamarse `forja-rs`.

**Nota de trabajo**

De t_ab8c4c47, al pasar cada producto a `forja::Setup`: `--device` admite ahora varios dispositivos (`cuda:0+cpu`, `20@cuda:0+cpu`, `auto`) y partes (`cuda:0,vae=hip:0`). Un producto debe hacer una de estas cosas, y nunca ignorarlo en silencio:
- modelo de bloques iguales: `setup.place(weights, &Blocks::new("..."), estado, bloque)` y `x.to_device(..)` antes de cada bloque (ejemplo: `Source::place` en inferllm-rs, `load_dit` en imagine-rs);
- varias redes: `setup.check_parts(&["a", "b"])`, `setup.part("a").whole()?` por red y `parallel::stage` para que trabajen a la vez (ejemplo: `main` de imagine-rs);
- una sola red sin bloques: `setup.check_parts(&[])?` y `setup.whole()?`.

**Nota de trabajo**

ALCANCE REDUCIDO (24-12-2026): solo transcribe-rs (worktree ~/proyectos/transcribe-rs-forja, rama forja). speak-rs, view-rs y translate-rs se migran al empezar su próxima tarjeta, para no chocar con ellas.

## 7. Investigación

### Investigar TriAttention y proponer su integración en forja-rs e inferllm-rs

`t_b97855d5`

Solo investigación y diseño, sin implementar ni activar cambios. Contrastar las dos propuestas homónimas para contexto largo: compresión trigonométrica de caché KV (https://arxiv.org/abs/2604.04921) y atención dispersa de precisión mixta (https://arxiv.org/abs/2611.07256). Verificar artículos, código oficial, licencias y limitaciones. Distinguir resultados publicados, estimaciones y mediciones locales.

Trazar en el código real, con archivo y línea, dónde encajan RoPE, atención, KvCache y KvPool en forja-rs, y cómo consumirlo desde inferllm-rs sin duplicar kernels. Identificar otros productos aplicables o descartados y por qué. Evaluar pesos existentes, calibración, precisión, posiciones y máscaras, lotes, reutilización de prefijos, compatibilidad de dispositivos y retorno a atención exacta. No asumir que ambas técnicas son combinables.

Entregar informe en español con recomendación por método, API opcional, fases y riesgos. Definir prueba reproducible frente a atención completa de Forja y llama.cpp donde sea comparable: contextos cortos y largos, lectura y generación por separado, tokens/s, picos RAM/VRAM, tamaño KV y calidad a igualdad de modelo. Indicar criterios para adoptar o descartar. Adjuntar informe a la tarjeta; no cambiar código ni crear tareas de implementación.
