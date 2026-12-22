# Pendiente

El seguimiento está en el tablero `forja`: `hermes kanban --board forja list`.

## Probar en hardware que no tenemos

| Qué | Hace falta | Qué puede fallar |
|---|---|---|
| Core ML | Mac con Apple Silicon | Nunca se ha ejecutado |
| Metal | Mac | Nunca se ha ejecutado |
| QNN | Portátil Snapdragon X o móvil Snapdragon | Precisión fp16, permisos y librerías stub/skel |
| NPU Intel | Core Ultra | Precisión y tamaño mínimo rentable |
| GPU Intel | Arc o integrada | Solo se ha ejecutado en una NVIDIA |
| DX12 y HIP en Windows | PC con Windows | Nunca se han ejecutado |
| ARM64 | Cualquier placa o Mac | Solo compila |

Los pasos están en [BACKENDS.md](BACKENDS.md#cómo-probar-cada-uno).

## Por implementar

1. **Velocidad en CUDA:** respecto a PyTorch, el producto de matrices va 1,3 veces más lento, conv2d 1,4 y softmax 2,7. Softmax usa un grupo de 256 por fila; falta probar varias filas por grupo. Los gradientes de conv2d todavía copian las ventanas en la GPU.
2. **Gradientes de conv2d y max_pool2d en CPU:** copian todas las ventanas, y son casi todo el tiempo de entrenar MNIST. Hacia delante conv2d ya gana a PyTorch; softmax queda 1,3 veces por detrás, limitado por la memoria y no por el cálculo.
3. **`f16`, `bf16` e `int8`/`int4`.** Sin esto no caben modelos grandes y las NPU no rinden: convertimos desde `f32` en cada producto.
4. **Más operaciones en las NPU.** Hoy cada producto va y vuelve de la CPU. Lo suyo es mandar grafos enteros.
5. **Integración continua** en Windows, macOS y Linux ARM64.
6. **Capas que faltan:** ver [COMPARATIVA.md](COMPARATIVA.md).
7. **Aceleradores externos como Google Coral (Edge TPU).** Solo inferencia y en `int8`, así que depende del punto 3. Por decidir: cómo generar sus programas, porque el compilador de Google es cerrado. Otros candidatos: Hailo y similares.

## Sin explicar

- **XDNA:** qué ensucia la primera línea de caché de los resultados. El fallo está corregido, la causa no se conoce.
