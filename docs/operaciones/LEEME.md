# Tiempos de cada operación

Un fichero por programa y dispositivo, `nombre<TAB>milisegundos`. `scripts/ops_table.py` los junta en
[OPERACIONES.md](../OPERACIONES.md).

| Fichero | Qué es |
|---|---|
| `forja-*` | `examples/ops`, con `FORJA_FUSION=off`; `forja-*-fusion`, con `wait`. Cuenta el más rápido de los dos |
| `torch-cuda`, `-tf32`, `-tuned` | PyTorch 2.16.0+cu132 en la RTX 5060 Ti: `f32` de verdad, con TF32, y con TF32 y cuDNN probando algoritmos |
| `torch-hip-880m`, `-tuned` | PyTorch 2.11.0+rocm7.13.0 en la Radeon 880M; `-tuned` deja que MIOpen busque |
| `torch-cpu` | PyTorch 2.16.0 en la CPU, 10 hilos |
| `first-*` | La primera llamada de cada operación en un proceso (`--first`) |

## Medir

```
unset VK_ICD_FILENAMES
FORJA_FUSION=off python scripts/bench_quiet.py target/release/examples/ops cuda:0 elem act
python scripts/bench_quiet.py python scripts/bench_every_op.py cuda --tf32 matmul
python scripts/ops_table.py --check CUDA matmul       # lo que va por detrás
python scripts/ops_regress.py forja-cuda cuda:0 elem   # falla si algo empeora más de un 10 %
```

- Los nombres que siguen al dispositivo son prefijos. Una familia solo crea sus tensores si se pide.
- `--sizes` escribe cuántos elementos tiene cada resultado, sin medir: los dos programas deben coincidir. Una fila nueva
  va en los dos, con el mismo nombre: `examples/ops/more.rs` y `scripts/bench_every_op_more.py`.
- `ops_regress.py` repite dos veces las filas que parecen peores y cuenta la mejor. Con `--save` guarda los tiempos nuevos.
- `gpu:0` es la RTX y `gpu:1` la Radeon solo sin `VK_ICD_FILENAMES`; el programa escribe el nombre.

## PyTorch en la Radeon 880M

AMD publica ruedas para este chip (`gfx1150`), así que no hace falta `HSA_OVERRIDE_GFX_VERSION`:

```
uv venv --python 3.12 vrocm
uv pip install --python vrocm/bin/python --index-url https://repo.amd.com/rocm/whl/gfx1150/ \
    torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0 numpy
vrocm/bin/python scripts/check_torch_device.py cuda   # compara 48 operaciones con la CPU en f64
```

Todas dan bien. La menos precisa es `svd` (rocSOLVER): se aparta 6e-5 en una matriz de 512, y la CPU en `f32`, 2e-6. Su
tiempo cuenta como referencia, pero hace menos trabajo.

`grad conv2d dilated` tarda 4,7 s y `conv2d dilated` 1,3 s: MIOpen no tiene un algoritmo propio para ellas en este chip y
las hace como producto de matrices.

## Lo que no se mide

- Productos y convoluciones `f16` en la CPU: PyTorch tarda minutos (48,8 s en `matmul f16 2048`).
- `f64` en las GPU: forja lo calcula en `f32` ahí, y PyTorch en `f64`.
- `matmul i32` en CUDA y ROCm: PyTorch no lo tiene.
- LAMB, Adan y Lion no están en PyTorch; Muon con una matriz de 4096 son seis productos, que ya tienen fila.
