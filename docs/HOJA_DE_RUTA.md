# Hoja de ruta

**Objetivo:** ejecutar y entrenar cualquier tipo de red neuronal, en cualquier hardware. forja-rs es la base; los productos (transcribe-rs, difusión, LLM) se construyen encima, en sus propios repositorios.

## Reglas de diseño

1. **Nada de productos en forja-rs.** Ni Whisper ni Stable Diffusion: solo tensores, operaciones, capas, formatos y backends.
2. **Pocas operaciones obligatorias, muchas opcionales.** Un backend nuevo implementa el mínimo y ya ejecuta todo. Las versiones rápidas (atención, convolución, softmax) son opcionales y, si faltan, se componen con las básicas.
3. **Operaciones propias desde fuera.** Un producto debe poder añadir su kernel sin modificar forja-rs.
4. **Cada fase termina con un modelo real** que coincide con su implementación de referencia, no con una lista de capas.

5. **Todo producto funciona en cualquier dispositivo, cuantización y formato de forja-rs.** Un producto no fija un dispositivo ni `f32`, ni tiene lectores, cuantizadores o kernels propios: abre los pesos con `io::Weights`, multiplica con `io::Weight::product` y toma `--device`, `--dtype` y `--quant` de `forja::Setup`. Si algo falta, se añade en forja-rs y lo heredan todos. Lo probado de verdad está en la [matriz](COMPARATIVA.md#productos-por-dispositivo-cuantización-y-formato).

## Cómo se mide "cualquier red"

Con los tests oficiales de operadores de ONNX: el porcentaje que pasa es la cobertura de forja-rs. PyTorch y TensorFlow exportan a ese formato, así que cubre casi cualquier arquitectura. Lo que quede fuera se lista, no se esconde.

## Fases

| Fase | Contenido | Se da por hecha cuando |
|---|---|---|
| 1. Tipos de datos ✅ | `f16`, `bf16`, enteros, booleanos y bloques cuantizados (`int8`, `int4`, formatos GGUF) | Un producto cuantizado coincide con llama.cpp en CPU y GPU |
| 2. Operaciones 🟡 | Convolución 1D, 3D, traspuesta, con grupos y dilatación; normalizaciones; pooling; interpolación; índices, orden y máscaras; LSTM y GRU; FFT; operaciones propias | Pasan los tests de ONNX de las operaciones incluidas, con gradientes comprobados contra PyTorch. Hoy pasa el 96,8 % de todos, leídos por el importador ([COMPARATIVA.md](COMPARATIVA.md#operadores-de-onnx)); fallan sobre todo cadenas de texto, precisión del tipo y `ImageDecoder`. Queda la velocidad del LSTM en GPU y de GroupNorm ([tiempos](COMPARATIVA.md#operaciones-de-la-fase-2-en-modelos-de-voz)) |
| 3. LLM ✅ | GGUF, caché KV, RoPE, RMSNorm, GQA, atención fusionada | Un Qwen pequeño genera el mismo texto que llama.cpp. Hecho con pesos `f32`: Qwen3-0.6B, Qwen2.5-0.5B y Llama 3.2 1B dan el mismo texto greedy que llama.cpp en CPU en 36 de 36 prompts de 128 tokens. Con `Q8_0` el texto se separa en empates (los dos redondean las activaciones a 8 bits), y las log-probabilidades difieren de las de llama.cpp lo mismo que llama.cpp de sí mismo con otra caché ([resultados](https://github.com/AjRoAs/inferllm-rs/blob/main/docs/RESULTADOS.md)). También Gemma 1, 2 y 3, Mistral y Ministral 3, y prompts de más de 8000 tokens con YaRN. Modelo, tokenizador, plantillas de chat y muestreo en el crate [inferllm-rs](https://github.com/AjRoAs/inferllm-rs). La atención fusionada y la caché sin copias están hechas (fase 3b), y varias secuencias a la vez con `nn::KvPool`, que usa el servidor de inferllm-rs; lo que queda de velocidad, en [PENDIENTE.md](PENDIENTE.md) |
| 4. transcribe-rs ✅ | Sustituir Burn, familia a familia: Whisper, luego Parakeet y el resto | Las 25 familias dan el mismo texto que hoy y no van más lentas. Hecho en la rama `forja` de transcribe-rs, en CPU y Vulkan: mismo texto en todas; en CPU ninguna va más lenta y en GPU dos medidas de 102 pierden unos 5 ms |
| 5. Difusión | VAE, U-Net y DiT | Con el mismo ruido inicial, la imagen coincide con la de diffusers |
| 6. Grafos 🟡 | Capturar el modelo entero: importar ONNX, fusionar operaciones y enviarlo completo a NPU y Coral | Un modelo completo corre en una NPU sin volver a la CPU en cada paso. Hoy: `Graph::capture` graba también modelos escritos con las capas de forja-rs; el importador lee subgrafos y ejecuta detectores (SSD, FasterRCNN, MaskRCNN), BERT y GPT-2 en CPU y GPU; mnist, squeezenet, resnet18 y mobilenetv2 del model zoo corren como un solo programa en QNN (emulador de la NPU de Qualcomm) y en OpenVINO (plugin de CPU); para Coral se generan en 8 bits y corren en la CPU con TensorFlow Lite; falta hardware real y la NPU de AMD ([BACKENDS.md](BACKENDS.md#modelos-enteros-en-la-npu)) |
| 7. Entrenar a escala ✅ | Reanudar, recorte de gradientes, planificadores, checkpointing, LoRA, varias GPU (por datos, capas y tensores) y varios procesos | Un entrenamiento interrumpido y reanudado da los mismos pesos. Hoy: bit a bit en todos los dispositivos (`tests/training.rs`) y con MNIST en una GPU y en dos a la vez (`examples/mnist --checkpoint`) |

La fase 1 fue primero porque cambiaba el trait `Backend`: cuantos más backends y operaciones haya, más caro sale. Las fases 3, 4 y 5 son la prueba de que la base es genérica: si una obliga a meter algo suyo en forja-rs, el diseño está mal.

## Por qué no basta con lo que hay

transcribe-rs funcionaba sobre Burn 0.18, pero tenía unas 4.600 líneas de kernels propios para ir rápido: `fast_linear.rs`, `fast_ops.rs`, `gpu_mm.rs` y `quant_cpu.rs`. Al migrarlo, esos kernels se quedaron en el producto, sobre `forja::custom`; traerlos de serie sigue pendiente.
