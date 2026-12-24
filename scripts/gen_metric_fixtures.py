#!/usr/bin/env python3
"""Reference values of the metrics of crates/forja-metrics.

    python gen_metric_fixtures.py
        torch torchvision torchmetrics scikit-learn jiwer sacrebleu rouge-score pytorch-fid scipy
        safetensors, on the CPU. Writes tests/data/metrics.safetensors and text.json.

    python gen_metric_fixtures.py --perceptual WEIGHTS_DIR AFINE_REPO
        also lpips and DISTS-pytorch. WEIGHTS_DIR holds the files of `perceptual::Weights`;
        AFINE_REPO is a clone of https://github.com/ChrisDud0257/AFINE. Writes
        tests/data/perceptual.safetensors.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

OUT = Path(__file__).resolve().parent.parent / "crates/forja-metrics/tests/data"

# The start of the SHA-256 of each file, as in `perceptual::Weights`.
PUBLISHED = {
    "vgg16-397923af.pth": "397923af8e79cdbb",
    "alexnet-owt-7be5be79.pth": "7be5be791159472b",
    "squeezenet1_1-b8a52dc0.pth": "b8a52dc049b60e4b",
    "lpips-vgg.pth": "a78928a0af1e5f0f",
    "lpips-alex.pth": "df73285e35b22355",
    "lpips-squeeze.pth": "4a5350f23600cb79",
    "dists.pt": "f5e65c96230b7f6c",
    "pt_inception-2015-12-05-6726825d.pth": "6726825d0af5f729",
    "afine.pth": "0fd31f0224dbec34",
}


def classification(out):
    from sklearn import metrics as sk

    rng = np.random.default_rng(1)
    n, c = 97, 4
    # One decimal, so that there are ties between samples (not within a row, which would leave the
    # choice of the best class to each library).
    scores = np.round(rng.random((n, c)), 1) + np.arange(c) * 1e-3
    targets = rng.integers(0, c, n)
    out["multi.scores"] = torch.tensor(scores, dtype=torch.float32)
    out["multi.targets"] = torch.tensor(targets, dtype=torch.int32)
    # The values that forja sees, computed with in float64.
    scores = scores.astype(np.float32).astype(np.float64)
    best = scores.argmax(1)
    onehot = np.eye(c)[targets]
    for average in ["macro", "micro"]:
        kw = dict(average=average, zero_division=0, labels=range(c))
        out[f"multi.precision.{average}"] = sk.precision_score(targets, best, **kw)
        out[f"multi.recall.{average}"] = sk.recall_score(targets, best, **kw)
        out[f"multi.f1.{average}"] = sk.f1_score(targets, best, **kw)
        out[f"multi.f2.{average}"] = sk.fbeta_score(targets, best, beta=2, **kw)
        out[f"multi.auroc.{average}"] = sk.roc_auc_score(onehot, scores, average=average)
        out[f"multi.ap.{average}"] = sk.average_precision_score(onehot, scores, average=average)
    out["multi.mcc"] = sk.matthews_corrcoef(targets, best)
    out["multi.top1"] = sk.top_k_accuracy_score(targets, scores, k=1, labels=range(c))
    out["multi.top2"] = sk.top_k_accuracy_score(targets, scores, k=2, labels=range(c))

    # Several labels per sample, decided at 0.3.
    labels = rng.integers(0, 2, (n, c))
    out["label.targets"] = torch.tensor(labels, dtype=torch.int32)
    # The threshold in float32, as forja compares it.
    predicted = (scores > np.float32(0.3)).astype(int)
    for average in ["macro", "micro"]:
        kw = dict(average=average, zero_division=0)
        out[f"label.precision.{average}"] = sk.precision_score(labels, predicted, **kw)
        out[f"label.recall.{average}"] = sk.recall_score(labels, predicted, **kw)
        out[f"label.f1.{average}"] = sk.f1_score(labels, predicted, **kw)
        out[f"label.auroc.{average}"] = sk.roc_auc_score(labels, scores, average=average)
        out[f"label.ap.{average}"] = sk.average_precision_score(labels, scores, average=average)
    out["label.hamming"] = 1 - sk.hamming_loss(labels, predicted)
    out["label.mcc"] = sk.matthews_corrcoef(labels.ravel(), predicted.ravel())

    # A single label, with a column of zeros predicted for the class never chosen.
    binary = rng.integers(0, 2, n)
    out["binary.targets"] = torch.tensor(binary, dtype=torch.int32)
    column = scores[:, 0]
    predicted = (column > 0.5).astype(int)
    out["binary.precision"] = sk.precision_score(binary, predicted)
    out["binary.recall"] = sk.recall_score(binary, predicted)
    out["binary.f1"] = sk.f1_score(binary, predicted)
    out["binary.auroc"] = sk.roc_auc_score(binary, column)
    out["binary.ap"] = sk.average_precision_score(binary, column)
    out["binary.mcc"] = sk.matthews_corrcoef(binary, predicted)

    # Index 2 as padding.
    keep = targets != 2
    for average in ["macro", "micro"]:
        # The ignored class keeps its column, with no targets and its predictions dropped.
        kw = dict(average=average, zero_division=0, labels=range(c))
        out[f"ignore.precision.{average}"] = sk.precision_score(targets[keep], best[keep], **kw)
    out["ignore.top1"] = (best[keep] == targets[keep]).mean()
    out["ignore.mcc"] = sk.matthews_corrcoef(targets[keep], best[keep])


def regression(out):
    from sklearn import metrics as sk
    from torchmetrics.text import Perplexity

    rng = np.random.default_rng(2)
    targets = (rng.standard_normal((83, 3)) * 2 + 100).astype(np.float32)
    predictions = (targets + rng.standard_normal((83, 3)) * 0.7).astype(np.float32)
    out["reg.predictions"] = torch.tensor(predictions)
    out["reg.targets"] = torch.tensor(targets)
    t, p = targets.astype(np.float64), predictions.astype(np.float64)
    out["reg.mae"] = sk.mean_absolute_error(t, p)
    out["reg.mse"] = sk.mean_squared_error(t, p)
    out["reg.r2"] = sk.r2_score(t, p)

    logits = torch.tensor(rng.standard_normal((5, 11, 13)) * 3, dtype=torch.float32)
    tokens = torch.tensor(rng.integers(0, 13, (5, 11)), dtype=torch.int64)
    tokens[0, 8:] = -100
    tokens[3, 5:] = -100
    out["lm.logits"] = logits
    out["lm.targets"] = tokens.to(torch.int32)
    out["lm.perplexity"] = Perplexity(ignore_index=-100)(logits, tokens).item()


def images(out):
    from torchmetrics.functional import image as tm
    from sklearn import metrics as sk

    torch.manual_seed(3)
    y = torch.rand(3, 3, 32, 40)
    x = (y + 0.2 * torch.randn_like(y)).clamp(0, 1)
    out["img.x"], out["img.y"] = x, y

    def grad(f, x, y):
        x = x.clone().requires_grad_()
        value = f(x, y)
        value.sum().backward()
        return value.detach(), x.grad

    out["img.psnr"], out["img.psnr.grad"] = grad(
        lambda x, y: tm.peak_signal_noise_ratio(
            x, y, data_range=1.0, dim=(1, 2, 3), reduction="none"
        ),
        x, y,
    )
    out["img.ssim"], out["img.ssim.grad"] = grad(
        lambda x, y: tm.structural_similarity_index_measure(
            x, y, data_range=1.0, reduction="none"
        ),
        x, y,
    )
    # Smooth images with a little noise, so that every scale stays positive.
    base = torch.nn.functional.interpolate(
        torch.rand(2, 1, 12, 12), size=(176, 184), mode="bilinear"
    )
    big = (base + 0.1 * torch.randn_like(base)).clamp(0, 1)
    out["msssim.x"], out["msssim.y"] = big, base
    out["msssim.value"], out["msssim.grad"] = grad(
        lambda x, y: tm.multiscale_structural_similarity_index_measure(
            x, y, data_range=1.0, reduction="none"
        ),
        big, base,
    )

    masks = torch.randint(0, 2, (2, 5, 3, 16, 18), dtype=torch.int32)
    out["dice.x"], out["dice.y"] = masks[0].contiguous(), masks[1].contiguous()
    for name, first in [("background", 0), ("foreground", 1)]:
        a, b = (masks[i][:, first:].numpy().ravel() for i in (0, 1))
        out[f"dice.{name}"] = sk.f1_score(b, a)


def frechet(out):
    from pytorch_fid.fid_score import calculate_frechet_distance

    rng = np.random.default_rng(4)
    # More images than features, and fewer: a singular covariance.
    for name, (n, m, d) in {"full": (60, 70, 8), "few": (9, 7, 24)}.items():
        a = rng.standard_normal((n, d)) @ rng.standard_normal((d, d)) * 0.3
        b = rng.standard_normal((m, d)) @ rng.standard_normal((d, d)) * 0.3 + 0.4
        out[f"fid.{name}.a"] = torch.tensor(a, dtype=torch.float64)
        out[f"fid.{name}.b"] = torch.tensor(b, dtype=torch.float64)
        stats = [(x.mean(0), np.cov(x, rowvar=False)) for x in (a, b)]
        value = calculate_frechet_distance(*stats[0], *stats[1])
        if name == "few":
            # sqrtm of a singular product loses digits: the same from the eigenvalues.
            (mu1, c1), (mu2, c2) = stats
            values = np.linalg.eigvals(c1 @ c2).real.clip(0)
            exact = ((mu1 - mu2) ** 2).sum() + np.trace(c1) + np.trace(c2)
            exact -= 2 * np.sqrt(values).sum()
            assert abs(exact - value) < 1e-3 * abs(value)
            value = exact
        out[f"fid.{name}.value"] = value


def text(out):
    import jiwer
    import sacrebleu
    from rouge_score import rouge_scorer

    rng = np.random.default_rng(5)
    words = ["the", "cat", "sat", "on", "a", "mat", "dog", "ran", "home", "ça", "über"]

    def sentence(low, high):
        return [words[i] for i in rng.integers(0, len(words), rng.integers(low, high))]

    references, predictions = [], []
    for _ in range(40):
        reference = sentence(3, 14)
        prediction = [w for w in reference if rng.random() > 0.15]
        for i in range(len(prediction)):
            if rng.random() < 0.15:
                prediction[i] = words[rng.integers(len(words))]
        prediction += sentence(0, 3)
        references.append(" ".join(reference))
        predictions.append(" ".join(prediction))
    # Empty sides.
    predictions[7] = ""
    references[11] = "cat"
    predictions[11] = "dog ran home"

    def bleu(p, r, **kw):
        return sacrebleu.corpus_bleu(p, [r], tokenize="none", force=True, **kw).score

    class Words:
        def tokenize(self, text):
            return text.split()

    scorer = rouge_scorer.RougeScorer(["rougeL"], tokenizer=Words())
    result = {
        "predictions": predictions,
        "references": references,
        "wer": 100 * jiwer.wer(references, predictions),
        "cer": 100 * jiwer.cer(references, predictions),
        "bleu": bleu(predictions, references, smooth_method="none"),
        "bleu_floor": bleu(predictions, references, smooth_method="floor", smooth_value=0.1),
        "bleu_exp": bleu(predictions, references, smooth_method="exp"),
        "rouge": 100
        * np.mean([scorer.score(r, p)["rougeL"].fmeasure for r, p in zip(references, predictions)]),
        # Short sentences: some orders of n-grams have no match.
        "short": {
            "predictions": ["the cat sat on", "a dog"],
            "references": ["the cat on a mat", "a dog ran home"],
        },
    }
    short = result["short"]
    for name, kw in {
        "bleu": dict(smooth_method="none"),
        "bleu_floor": dict(smooth_method="floor", smooth_value=0.1),
        "bleu_exp": dict(smooth_method="exp"),
    }.items():
        short[name] = bleu(short["predictions"], short["references"], **kw)
    (OUT / "text.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")


def perceptual(weights, afine_repo):
    import lpips
    import torchvision
    from DISTS_pytorch.DISTS_pt import DISTS, L2pooling  # noqa: F401
    from pytorch_fid import inception as fid_inception

    weights = Path(weights)
    out = {}
    torch.manual_seed(6)

    # Some of these files are in the format of before PyTorch 1.6, which needs the full
    # unpickler: only for files with exactly the published contents.
    def read(file):
        digest = hashlib.sha256((weights / file).read_bytes()).hexdigest()
        assert digest.startswith(PUBLISHED[file]), f"{file} is not the published file: {digest}"
        return torch.load(weights / file, map_location="cpu", weights_only=False)

    def pair(n, h, w):
        y = torch.nn.functional.interpolate(
            torch.rand(n, 3, h // 8, w // 8), size=(h, w), mode="bilinear"
        )
        # Noise everywhere and no saturation: in a flat patch several positions of a max
        # pooling tie, and which one gets the gradient then depends on the rounding.
        y = 0.8 * y + 0.2 * torch.rand_like(y)
        x = 0.75 * y + 0.25 * torch.rand_like(y)
        return x, y

    def grad(f, x, y):
        x = x.clone().requires_grad_()
        value = f(x, y).reshape(-1)
        value.sum().backward()
        return value.detach(), x.grad

    def load(model, file):
        model.load_state_dict(read(file))
        return model.eval()

    x, y = pair(2, 64, 72)
    out["x"], out["y"] = x, y

    files = {
        "alex": ("alexnet", "alexnet-owt-7be5be79.pth"),
        "vgg": ("vgg16", "vgg16-397923af.pth"),
        "squeeze": ("squeezenet1_1", "squeezenet1_1-b8a52dc0.pth"),
    }
    for name, (model, file) in files.items():
        metric = lpips.LPIPS(net=name, pnet_rand=True, pretrained=False, verbose=False)
        metric.load_state_dict(read(f"lpips-{name}.pth"), strict=False)
        trunk = load(getattr(torchvision.models, model)(), file).features
        for p in metric.net.named_parameters():
            # "slice2.3.squeeze.weight" is "3.squeeze.weight" of the torchvision network.
            p[1].data.copy_(trunk.state_dict()[p[0].split(".", 1)[1]])
        metric.eval()
        for p in metric.parameters():
            p.requires_grad_(False)
        out[f"lpips.{name}"], out[f"lpips.{name}.grad"] = grad(
            lambda x, y: metric(x, y, normalize=True), x, y
        )

    # The package downloads VGG16 and looks for its weights next to Python: give it both.
    vgg = load(torchvision.models.vgg16(), "vgg16-397923af.pth")
    original = torchvision.models.vgg16
    torchvision.models.vgg16 = lambda **_: vgg
    dists = DISTS(load_weights=False)
    torchvision.models.vgg16 = original
    saved = read("dists.pt")
    dists.alpha.data, dists.beta.data = saved["alpha"], saved["beta"]
    dists.eval()
    out["dists"], out["dists.grad"] = grad(lambda x, y: dists(x, y, require_grad=True), x, y)

    # FID: the features and the distance of two small sets.
    fid_inception.load_state_dict_from_url = lambda *a, **k: read(
        "pt_inception-2015-12-05-6726825d.pth"
    )
    network = fid_inception.InceptionV3([3]).eval()
    a, b = pair(3, 64, 80)
    out["fid.a"], out["fid.b"] = a, b
    with torch.no_grad():
        out["fid.features.a"] = network(a)[0].flatten(1)
        out["fid.features.b"] = network(b)[0].flatten(1)
    from pytorch_fid.fid_score import calculate_frechet_distance  # noqa: F401

    fa, fb = (out[f"fid.features.{s}"].double().numpy() for s in "ab")
    c1, c2 = np.cov(fa, rowvar=False), np.cov(fb, rowvar=False)
    # Three images in 2048 dimensions: sqrtm cannot; the eigenvalues of the small product can.
    u = (fa - fa.mean(0)) / np.sqrt(len(fa) - 1)
    v = (fb - fb.mean(0)) / np.sqrt(len(fb) - 1)
    root = np.linalg.svd(u @ v.T, compute_uv=False).sum()
    out["fid.value"] = ((fa.mean(0) - fb.mean(0)) ** 2).sum() + np.trace(c1) + np.trace(c2)
    out["fid.value"] -= 2 * root

    # A-FINE, with the code of its authors.
    repo = Path(afine_repo) / "QuickInference"
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "CLIP_ReturnFea/clip"))
    from utils.network_archs import (
        AFINEDhead, AFINELearnLambda, AFINENLM_FR_Fit_with_limit, AFINENLM_NR_Fit, AFINEQhead,
    )
    from model import build_model
    from afine import scale_finalscore
    from torchvision.transforms.functional import normalize

    checkpoint = read("afine.pth")
    clip = build_model(dict(checkpoint["finetuned_clip"])).float().eval()
    heads = {
        "natural": AFINEQhead(),
        "fidelity": AFINEDhead(),
        "natural_scale": AFINENLM_NR_Fit(yita1=2, yita2=-2, yita3=4.9592, yita4=21.5968),
        "fidelity_scale": AFINENLM_FR_Fit_with_limit(
            yita1=2, yita2=-2, yita3=0.5, yita4=0.15,
            yita3_upper=0.95, yita3_lower=0.05, yita4_upper=0.70, yita4_lower=0.01,
        ),
        "adapter": AFINELearnLambda(k=5),
    }
    for name, head in heads.items():
        head.load_state_dict(checkpoint[name])
        head.eval()
    mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

    def afine(x, y):
        x, y = (normalize(t, mean, std) for t in (x, y))
        h, w = x.shape[2:]
        size = ((h + 31) // 32 * 32, (w + 31) // 32 * 32)
        if size != (h, w):
            resize = lambda t: torch.nn.functional.interpolate(
                t, size=size, mode="bicubic", align_corners=False
            )
            x, y = resize(x), resize(y)
        (_, fx), (_, fy) = clip.encode_image(x), clip.encode_image(y)
        nx = heads["natural_scale"].yita3, heads["natural_scale"].yita4

        def natural(t, f):
            raw = heads["natural"](t, f)
            return torch.cat([heads["natural_scale"](v) for v in raw])

        natural_x, natural_y = natural(x, fx), natural(y, fy)
        raw = heads["fidelity"](x, y, fx, fy)
        fidelity = torch.cat([heads["fidelity_scale"](v) for v in raw])
        total = heads["adapter"](natural_x, natural_y, fidelity)
        scaled = torch.stack([scale_finalscore(v) for v in total])
        del nx
        return scaled, total, fidelity, natural_x, natural_y

    for name, (n, h, w) in {"square": (1, 224, 224), "odd": (2, 70, 100)}.items():
        a, b = pair(n, h, w)
        out[f"afine.{name}.x"], out[f"afine.{name}.y"] = a, b
        with torch.no_grad():
            for part, value in zip(
                ["scaled", "afine", "fidelity", "natural", "reference"], afine(a, b)
            ):
                out[f"afine.{name}.{part}"] = value

    save(out, "perceptual.safetensors")


def save(out, name):
    tensors = {
        key: value.contiguous()
        if isinstance(value, torch.Tensor)
        else torch.tensor(float(value), dtype=torch.float64)
        for key, value in out.items()
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save_file(tensors, OUT / name)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1:2] == ["--perceptual"]:
        perceptual(*sys.argv[2:4])
    else:
        out = {}
        for part in [classification, regression, images, frechet, text]:
            part(out)
        save(out, "metrics.safetensors")
