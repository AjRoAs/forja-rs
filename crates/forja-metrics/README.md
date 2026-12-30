# forja-metrics

[Español](README.es.md)

Metrics for forja-rs. They work on their own (`Statistic::update` and `result`) and inside `forja-train`,
where each one is a `Metric`. In batches they give the same as all at once.

```rust
use forja_train::metrics::{Average, ClassScore, Curve};

Training::new(dir, train, valid)
    .metric(ClassScore::f1().average(Average::Macro))
    .metric(Curve::auroc())
    .metric(forja_train::System::device_memory("cuda:0"))
```

| Metric | Type | Checked against |
|---|---|---|
| Precision, recall, F-beta, Hamming | `ClassScore` | scikit-learn |
| Top-k accuracy | `TopKAccuracy` | scikit-learn |
| MCC | `Mcc` | scikit-learn |
| AUROC, AUC-PR | `Curve` | scikit-learn |
| MAE, MSE, R² | `MeanError`, `R2Score` | scikit-learn |
| Perplexity | `Perplexity` | torchmetrics |
| WER, CER | `ErrorRate` | jiwer |
| BLEU | `Bleu` | sacrebleu (`tokenize="none"`) |
| ROUGE-L | `RougeL` | rouge-score |
| PSNR, SSIM, MS-SSIM | `psnr`, `ssim`, `ms_ssim`, `ImageMean` | torchmetrics 1.9, with gradients |
| Dice | `Dice` | scikit-learn (F1 of the pixels) |
| LPIPS | `perceptual::Lpips` | `lpips` 0.1.4, with gradients |
| DISTS | `perceptual::Dists` | `DISTS-pytorch`, with gradients |
| FID | `perceptual::Fid` | `pytorch-fid` |
| A-FINE | `perceptual::Afine` | its authors' code |

Loop speed, CPU, memory and GPU are in `forja-train` (`IterationSpeed`,
`System`).

## Conventions

- Classification, error rates, BLEU and ROUGE are in percent, as in Burn. SSIM, Dice, MCC and R²
  have no unit.
- A class without predictions or without targets counts as 0 (scikit-learn's `zero_division=0`).
- SSIM is that of torchmetrics: mean of all positions, with the image reflected at the
  borders. Other libraries (and Burn) only give the same numbers far from the borders.
- Images are `[n, 3, h, w]` from 0 to 1.

## Pretrained weights

They are not in the repository. With the `download` feature (enabled by default) they are fetched with `curl` into the
`forja-data` cache and their SHA-256 is checked; without it, `from_files` opens those already there.
`forja-train` leaves it off.

| Weights | License |
|---|---|
| VGG16, AlexNet, SqueezeNet (torchvision) | BSD-3-Clause; trained on ImageNet |
| Linear layers of LPIPS | BSD-2-Clause |
| DISTS | MIT |
| Inception v3 of FID (pytorch-fid) | Apache-2.0 |
| A-FINE (`afine.pth`) | **CC BY-NC-SA 4.0: non-commercial** |

The A-FINE code is Apache-2.0, but its weights do not allow commercial use: `Afine::download` asks for
`NonCommercial` so that the program states it.

## Limits

- The metrics read tensors when accumulating: on WebGPU, inside the browser, `add` and `result` of those
  that accumulate do not work (there is no `_async` version).
- `Curve` keeps all scores until `clear`, and its whole state goes into the checkpoint. `Fid`
  keeps a 2048x2048 matrix per set.
- FID is finished on the CPU: 0.3 s with 500 images per set and 8 s with 3000.
- BLEU and ROUGE do not tokenize the text: they split by spaces.

## Tests

```sh
cargo test --release -p forja-metrics
# Those for LPIPS, DISTS, FID and A-FINE need the weights (2.1 GB):
cargo test --release -p forja-metrics --test perceptual -- --ignored
```

The reference values come from `scripts/gen_metric_fixtures.py`.
