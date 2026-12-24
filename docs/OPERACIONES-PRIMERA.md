# La primera llamada de cada operación

<!-- Lo escribe scripts/ops_table.py: no editar a mano. -->

Milisegundos, forja / PyTorch, de la primera vez que un proceso hace cada operación (`--first`), con los kernels ya en la
caché de disco de cada uno. Las filas comparten kernels: la primera que usa uno paga por las siguientes. Es una sola
medida por fila, así que el ruido es mayor que en [OPERACIONES.md](OPERACIONES.md).

| Dispositivo | Por detrás | Medidas en los dos |
|---|---|---|
| CUDA | 0 | 0 |
| Vulkan (RTX) | 0 | 0 |
| HIP (880M) | 0 | 0 |
| Vulkan (880M) | 0 | 0 |
| CPU | 0 | 0 |

| Operación | CUDA | Vulkan (RTX) | HIP (880M) | Vulkan (880M) | CPU |
|---|---|---|---|---|---|
