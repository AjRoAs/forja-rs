"""Writes crates/forja-train/tests/data/torch_loop.safetensors: a training loop written by hand in
PyTorch, with accumulated batches of different sizes, clipping, a schedule, validation and metrics,
for crates/forja-train/tests/training.rs.

Usage: python scripts/gen_loop_fixtures.py   (needs torch and safetensors)
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(3)
torch.set_default_dtype(torch.float64)
EPOCHS, BATCH, ACCUMULATE, WARMUP, TOTAL = 4, 8, 3, 3, 12

# 52 items are 6 batches of 8 and one of 4: steps over 24, 24 and 4 items.
x, valid_x = torch.randn(52, 6), torch.randn(21, 6)
rule = torch.randn(6, 3)
y, valid_y = (x @ rule).argmax(1), (valid_x @ rule).argmax(1)
model = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))
out = {"x": x, "y": y.int(), "valid.x": valid_x, "valid.y": valid_y.int()}
out |= {f"init.{n}": p.detach().clone() for n, p in model.named_parameters()}

opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / WARMUP if s < WARMUP else max(
    0.0, 0.5 * (1 + math.cos(math.pi * (s - WARMUP) / (TOTAL - WARMUP)))))
curves = {k: [] for k in ["batch.loss", "batch.accuracy", "loss", "accuracy", "valid.loss", "valid.accuracy", "lr"]}


def hits(logits, target):
    return (logits.argmax(1) == target).sum().item()


for epoch in range(EPOCHS):
    batches = list(zip(x.split(BATCH), y.split(BATCH)))
    total_loss = total_hits = 0
    for start in range(0, len(batches), ACCUMULATE):
        group = batches[start:start + ACCUMULATE]
        n = sum(len(t) for _, t in group)
        opt.zero_grad()
        for bx, by in group:
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
            (loss * len(by) / n).backward()
            curves["batch.loss"].append(loss.item())
            curves["batch.accuracy"].append(100 * hits(logits, by) / len(by))
            total_loss += loss.item() * len(by)
            total_hits += hits(logits, by)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
    curves["loss"].append(total_loss / len(x))
    curves["accuracy"].append(100 * total_hits / len(x))
    curves["lr"].append(lr)
    with torch.no_grad():
        logits = model(valid_x)
        curves["valid.loss"].append(F.cross_entropy(logits, valid_y).item())
        curves["valid.accuracy"].append(100 * hits(logits, valid_y) / len(valid_y))
    out |= {f"epoch-{epoch + 1}.{n}": p.detach().clone() for n, p in model.named_parameters()}

out |= {k: torch.tensor(v) for k, v in curves.items()}
path = Path(__file__).resolve().parent.parent / "crates/forja-train/tests/data/torch_loop.safetensors"
path.parent.mkdir(parents=True, exist_ok=True)
save_file({k: v.float().contiguous() if v.is_floating_point() else v.contiguous() for k, v in out.items()}, path)
print(path, {k: [round(v, 4) for v in c] for k, c in curves.items() if not k.startswith("batch")})
