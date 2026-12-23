"""Writes tests/data/torch_train.safetensors: learning rate schedules, clipped training and a
LoRA fine-tune computed by PyTorch, for tests/training.rs.

Usage: python scripts/gen_train_fixtures.py   (needs torch and safetensors)
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(0)
out = {}
STEPS = 30


def lrs(name, make):
    """Rate before each of STEPS optimizer steps, with the scheduler stepped after each."""
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    sched = make(opt)
    values = []
    for _ in range(STEPS):
        values.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    out[f"lr.{name}"] = torch.tensor(values, dtype=torch.float64).float()


S = torch.optim.lr_scheduler
lrs("step", lambda o: S.StepLR(o, step_size=4, gamma=0.5))
lrs("exponential", lambda o: S.ExponentialLR(o, gamma=0.9))
lrs("cosine", lambda o: S.CosineAnnealingLR(o, T_max=10, eta_min=0.001))
lrs("linear", lambda o: S.LinearLR(o, start_factor=0.25, end_factor=1.0, total_iters=5))
lrs("sequential", lambda o: S.SequentialLR(o, [S.LinearLR(o, 0.1, 1.0, 5), S.CosineAnnealingLR(o, 15, 1e-4)], [5]))
# Hugging Face's get_cosine_schedule_with_warmup(warmup=5, total=20): from 0, down to 0.
lrs("warmup_cosine", lambda o: S.LambdaLR(o, lambda s: s / 5 if s < 5 else
                                           max(0.0, 0.5 * (1 + math.cos(math.pi * (s - 5) / 15)))))


def mlp():
    return torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))


# AdamW with gradient clipping and a warmup + cosine schedule.
model = mlp()
x, y = torch.randn(10, 6), torch.randn(10, 3) * 2
out |= {"clip.x": x, "clip.y": y}
out |= {f"clip.init.{n}": p.detach().clone() for n, p in model.named_parameters()}
opt = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.1)
sched = S.SequentialLR(opt, [S.LinearLR(opt, 0.2, 1.0, 3), S.CosineAnnealingLR(opt, 9, 0.001)], [3])
losses, norms = [], []
for _ in range(12):
    opt.zero_grad()
    loss = F.mse_loss(model(x), y)
    loss.backward()
    norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()
    sched.step()
    losses.append(loss.item())
out["clip.losses"], out["clip.norms"] = torch.tensor(losses), torch.tensor(norms)
out |= {f"clip.final.{n}": p.detach().clone() for n, p in model.named_parameters()}

# SGD with momentum and value clipping.
model = mlp()
out |= {f"clipv.init.{n}": p.detach().clone() for n, p in model.named_parameters()}
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
for _ in range(6):
    opt.zero_grad()
    F.mse_loss(model(x), y).backward()
    torch.nn.utils.clip_grad_value_(model.parameters(), 0.05)
    opt.step()
out |= {f"clipv.final.{n}": p.detach().clone() for n, p in model.named_parameters()}

# LoRA as PEFT computes it: W x + b + (alpha / r) B A x, with W and b frozen.
rank, alpha = 4, 16.0
base = torch.nn.Linear(8, 6)
a = torch.nn.Linear(8, rank, bias=False).weight.detach().clone().requires_grad_()
b = (torch.randn(6, rank) * 0.1).requires_grad_()  # PEFT starts at 0; random so step 1 moves A
x, y = torch.randn(5, 8), torch.randn(5, 6)
out |= {"lora.x": x, "lora.y": y, "lora.weight": base.weight.detach().clone(),
        "lora.bias": base.bias.detach().clone(), "lora.a": a.detach().clone(), "lora.b": b.detach().clone()}
opt = torch.optim.AdamW([a, b], lr=0.01, weight_decay=0.0)
for _ in range(6):
    opt.zero_grad()
    with torch.no_grad():
        frozen = base(x)
    loss = F.mse_loss(frozen + (x @ a.T @ b.T) * (alpha / rank), y)
    loss.backward()
    opt.step()
out |= {"lora.final_a": a.detach().clone(), "lora.final_b": b.detach().clone()}
out["lora.merged"] = (base.weight + (alpha / rank) * b @ a).detach()

path = Path(__file__).parent.parent / "tests/data/torch_train.safetensors"
save_file({k: v.contiguous() for k, v in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
