# forja-metrics

[English](README.md)

Métricas para forja-rs. Sirven solas (`Statistic::update` y `result`) y dentro de `forja-train`,
donde cada una es una `Metric`. Por lotes dan lo mismo que de una vez.

```rust
use forja_train::metrics::{Average, ClassScore, Curve};

Training::new(dir, train, valid)
    .metric(ClassScore::f1().average(Average::Macro))
    .metric(Curve::auroc())
    .metric(forja_train::System::device_memory("cuda:0"))
```

| Métrica | Tipo | Comprobada contra |
|---|---|---|
| Precisión, recall, F-beta, Hamming | `ClassScore` | scikit-learn |
| Acierto top-k | `TopKAccuracy` | scikit-learn |
| MCC | `Mcc` | scikit-learn |
| AUROC, AUC-PR | `Curve` | scikit-learn |
| MAE, MSE, R² | `MeanError`, `R2Score` | scikit-learn |
| Perplejidad | `Perplexity` | torchmetrics |
| WER, CER | `ErrorRate` | jiwer |
| BLEU | `Bleu` | sacrebleu (`tokenize="none"`) |
| ROUGE-L | `RougeL` | rouge-score |
| PSNR, SSIM, MS-SSIM | `psnr`, `ssim`, `ms_ssim`, `ImageMean` | torchmetrics 1.9, con gradientes |
| Dice | `Dice` | scikit-learn (F1 de los píxeles) |
| LPIPS | `perceptual::Lpips` | `lpips` 0.1.4, con gradientes |
| DISTS | `perceptual::Dists` | `DISTS-pytorch`, con gradientes |
| FID | `perceptual::Fid` | `pytorch-fid` |
| A-FINE | `perceptual::Afine` | el código de sus autores |

La velocidad del bucle, la CPU, la memoria y la GPU están en `forja-train` (`IterationSpeed`,
`System`).

## Convenciones

- Clasificación, tasas de error, BLEU y ROUGE van en porcentaje, como en Burn. SSIM, Dice, MCC y R²
  van sin unidad.
- Una clase sin predicciones o sin objetivos cuenta como 0 (`zero_division=0` de scikit-learn).
- El SSIM es el de torchmetrics: media de todas las posiciones, con la imagen reflejada en los
  bordes. Otras bibliotecas (y Burn) solo dan los mismos números lejos de los bordes.
- Las imágenes van en `[n, 3, h, w]` de 0 a 1.

## Pesos preentrenados

No están en el repositorio. Con la feature `download` (activa por defecto) se bajan con `curl` a la
caché de `forja-data` y se comprueba su SHA-256; sin ella, `from_files` abre los que ya estén.
`forja-train` la deja apagada.

| Pesos | Licencia |
|---|---|
| VGG16, AlexNet, SqueezeNet (torchvision) | BSD-3-Clause; entrenados con ImageNet |
| Capas lineales de LPIPS | BSD-2-Clause |
| DISTS | MIT |
| Inception v3 de FID (pytorch-fid) | Apache-2.0 |
| A-FINE (`afine.pth`) | **CC BY-NC-SA 4.0: no comercial** |

El código de A-FINE es Apache-2.0, pero sus pesos no permiten uso comercial: `Afine::download` pide
`NonCommercial` para que quede dicho en el programa.

## Límites

- Las métricas leen tensores al acumular: en WebGPU, dentro del navegador, `add` y `result` de las
  que acumulan no funcionan (no hay versión `_async`).
- `Curve` guarda todas las puntuaciones hasta `clear`, y su estado va entero al checkpoint. `Fid`
  guarda una matriz de 2048x2048 por conjunto.
- FID se cierra en la CPU: 0,3 s con 500 imágenes por conjunto y 8 s con 3000.
- BLEU y ROUGE no tokenizan el texto: separan por espacios.

## Pruebas

```sh
cargo test --release -p forja-metrics
# Las de LPIPS, DISTS, FID y A-FINE necesitan los pesos (2,1 GB):
cargo test --release -p forja-metrics --test perceptual -- --ignored
```

Los valores de referencia salen de `scripts/gen_metric_fixtures.py`.
