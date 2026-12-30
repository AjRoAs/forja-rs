"""Writes tests/data/torch_optim.safetensors: trajectories of every optimizer, schedule, plateau
and loss-scaling case of tests/optim.rs, computed by their reference implementations.

Usage: python scripts/gen_optim_fixtures.py
Needs torch, safetensors, timm (LAMB, LARS, Adan, Lion) and transformers (Adafactor).

Every optimizer trains the same MLP on the same data for STEPS steps from the same weights; the
fixture keeps the loss before each step and the final weights. References:
  SGD, Adam, AdamW, Adagrad, RMSprop, RAdam, NAdam, Adamax, Adadelta, ASGD, Rprop, Muon, LBFGS, schedulers, GradScaler: torch
  Adafactor: transformers.optimization.Adafactor
  Lamb, Adan, Lion, Lars without weight decay: timm.optim
  Lars with weight decay: the update of SimCLR and MAE, whose norm of the gradient counts the decay, written below
  AdamW with cautious weight decay: the update of arXiv:2510.12402, Algorithm 1, written below
  AdamW with bf16 state: torch's AdamW update with the moments rounded to bf16 between steps
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from timm.optim import Adan, Lamb, Lars, Lion
from transformers.optimization import Adafactor

torch.manual_seed(0)
out = {}
STEPS = 8

x, y = torch.randn(10, 6), torch.randn(10, 3) * 2
out |= {"x": x, "y": y}


def mlp():
    return torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))


init = {n: p.detach().clone() for n, p in mlp().named_parameters()}
out |= {f"init.{n}": t for n, t in init.items()}


def fresh():
    model = mlp()
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(init[n])
    return model


def loss_of(model):
    return F.mse_loss(model(x), y)


def record(name, model, losses):
    out[f"{name}.losses"] = torch.tensor(losses)
    out.update({f"{name}.final.{n}": p.detach().clone() for n, p in model.named_parameters()})


def train(name, make, clip_each=None):
    model = fresh()
    opts = make(model)
    opts = opts if isinstance(opts, list) else [opts]
    losses = []
    for _ in range(STEPS):
        for o in opts:
            o.zero_grad()
        loss = loss_of(model)
        loss.backward()
        if clip_each is not None:
            for p in model.parameters():
                torch.nn.utils.clip_grad_norm_([p], clip_each)
        for o in opts:
            o.step()
        losses.append(loss.item())
    record(name, model, losses)


P = lambda m: m.parameters()
O = torch.optim
train("sgd_nesterov", lambda m: O.SGD(P(m), lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.01))
train("sgd_dampening", lambda m: O.SGD(P(m), lr=0.05, momentum=0.9, dampening=0.3, weight_decay=0.01))
train("adam", lambda m: O.Adam(P(m), lr=0.01, weight_decay=0.01))
train("adam_amsgrad", lambda m: O.Adam(P(m), lr=0.01, amsgrad=True))
train("adamw_amsgrad", lambda m: O.AdamW(P(m), lr=0.01, weight_decay=0.1, amsgrad=True))
train("adagrad", lambda m: O.Adagrad(P(m), lr=0.1, lr_decay=0.01, weight_decay=0.01,
                                     initial_accumulator_value=0.1))
train("rmsprop", lambda m: O.RMSprop(P(m), lr=0.01, alpha=0.9, weight_decay=0.01))
train("rmsprop_centered", lambda m: O.RMSprop(P(m), lr=0.01, momentum=0.9, centered=True))
# Hugging Face's relative step uses 0.01 as the rate; forja takes it as `lr`.
train("adafactor_relative", lambda m: Adafactor(P(m), lr=None, relative_step=True, scale_parameter=True,
                                                warmup_init=False))
train("adafactor_fixed", lambda m: Adafactor(P(m), lr=0.05, relative_step=False, scale_parameter=True,
                                             weight_decay=0.01))
train("lamb", lambda m: Lamb(P(m), lr=0.01, weight_decay=0.01, max_grad_norm=None, always_adapt=True))
train("adan", lambda m: Adan(P(m), lr=0.01, weight_decay=0.02))
train("adan_noprox", lambda m: Adan(P(m), lr=0.01, weight_decay=0.02, no_prox=True))
train("lion", lambda m: Lion(P(m), lr=0.003, weight_decay=0.1))
train("radam", lambda m: O.RAdam(P(m), lr=0.01, weight_decay=0.01))
train("nadam", lambda m: O.NAdam(P(m), lr=0.01, weight_decay=0.01))
train("adamax", lambda m: O.Adamax(P(m), lr=0.01, weight_decay=0.01))
train("adadelta", lambda m: O.Adadelta(P(m), lr=0.5, weight_decay=0.01))
# It begins to average after 3 steps.
train("asgd", lambda m: O.ASGD(P(m), lr=0.05, lambd=0.1, t0=3, weight_decay=0.01))
train("rprop", lambda m: O.Rprop(P(m), lr=0.01))
train("lars", lambda m: Lars(P(m), lr=5.0, momentum=0.9, dampening=0.1, always_adapt=True))
train("lars_nesterov", lambda m: Lars(P(m), lr=5.0, momentum=0.9, nesterov=True, always_adapt=True))
train("clip_each", lambda m: O.AdamW(P(m), lr=0.01, weight_decay=0.0), clip_each=0.5)


# Muon for the matrices, AdamW for the biases. torch runs Newton-Schulz in bfloat16, forja in
# float32: the same function with the cast removed.
def zeropower_f32(grad, ns_coefficients, ns_steps, eps):
    a, b, c = ns_coefficients
    ortho = grad.clone()
    if grad.size(0) > grad.size(1):
        ortho = ortho.T
    ortho = ortho / ortho.norm().clamp(min=eps)
    for _ in range(ns_steps):
        gram = ortho @ ortho.T
        ortho = torch.addmm(ortho, torch.addmm(gram, gram, gram, beta=b, alpha=c), ortho, beta=a)
    return ortho.T if grad.size(0) > grad.size(1) else ortho


import torch.optim._muon as muon_module  # noqa: E402

muon_module._zeropower_via_newtonschulz = zeropower_f32


def muon(m, adjust):
    mats = [p for p in m.parameters() if p.ndim == 2]
    vecs = [p for p in m.parameters() if p.ndim != 2]
    return [O.Muon(mats, lr=0.02, weight_decay=0.1, adjust_lr_fn=adjust), O.AdamW(vecs, lr=0.01, weight_decay=0.0)]


train("muon", lambda m: muon(m, None))
train("muon_adamw_rms", lambda m: muon(m, "match_rms_adamw"))


def manual_adamw(name, cautious=False, state_dtype=None, lr=0.01, wd=0.1, betas=(0.9, 0.999), eps=1e-8):
    """torch's single-tensor AdamW, with the two variants that torch does not have."""
    model = fresh()
    params = list(model.parameters())
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    losses = []
    for t in range(1, STEPS + 1):
        model.zero_grad()
        loss = loss_of(model)
        loss.backward()
        losses.append(loss.item())
        with torch.no_grad():
            for i, p in enumerate(params):
                g = p.grad
                mi = m[i] * betas[0] + g * (1 - betas[0])
                vi = v[i] * betas[1] + g * g * (1 - betas[1])
                bc1, bc2 = 1 - betas[0] ** t, 1 - betas[1] ** t
                denom = vi.sqrt() / math.sqrt(bc2) + eps
                u = mi / bc1 / denom
                if cautious:
                    # x <- x - lr * (u + wd * I(u * x >= 0) * x)
                    p.sub_(lr * (u + wd * (u * p >= 0).float() * p))
                else:
                    p.mul_(1 - lr * wd)
                    p.addcdiv_(mi, denom, value=-lr / bc1)
                if state_dtype is not None:
                    mi, vi = mi.to(state_dtype).float(), vi.to(state_dtype).float()
                m[i], v[i] = mi, vi
    record(name, model, losses)


manual_adamw("adamw_cautious", cautious=True)
manual_adamw("adamw_bf16_state", state_dtype=torch.bfloat16)


def lars_with_decay(name, lr=5.0, wd=0.1, momentum=0.9, trust=1e-3, eps=1e-8):
    model = fresh()
    speed = [torch.zeros_like(p) for p in model.parameters()]
    losses = []
    for _ in range(STEPS):
        model.zero_grad()
        loss = loss_of(model)
        loss.backward()
        losses.append(loss.item())
        with torch.no_grad():
            for v, p in zip(speed, model.parameters()):
                g = p.grad + wd * p
                v.mul_(momentum).add_(g * (trust * p.norm() / (g.norm() + eps)))
                p.sub_(lr * v)
    record(name, model, losses)


lars_with_decay("lars_decay")


# L-BFGS: one iteration per batch, and the full method with line search, called twice.
def lbfgs(name, calls, **kw):
    model = fresh()
    opt = O.LBFGS(model.parameters(), **kw)

    def closure():
        opt.zero_grad()
        loss = loss_of(model)
        loss.backward()
        return loss

    losses = [opt.step(closure).item() for _ in range(calls)]
    record(name, model, losses)


lbfgs("lbfgs_step", STEPS, lr=0.1, max_iter=1)
lbfgs("lbfgs_wolfe", 2, lr=1.0, max_iter=20, history_size=10, line_search_fn="strong_wolfe")


# Schedules: rate before each of 30 steps, base rate 0.1.
S = O.lr_scheduler


def lrs(name, make, momentum=None, steps=30):
    opt = O.SGD([torch.zeros(1, requires_grad=True)], lr=0.1, momentum=0.9) if momentum != "adam" else \
        O.Adam([torch.zeros(1, requires_grad=True)], lr=0.1)
    sched = make(opt)
    rates, moms = [], []
    for _ in range(steps):
        group = opt.param_groups[0]
        rates.append(group["lr"])
        moms.append(group["betas"][0] if momentum == "adam" else group["momentum"])
        opt.step()
        sched.step()
    out[f"lr.{name}"] = torch.tensor(rates, dtype=torch.float64).float()
    if momentum is not None:
        out[f"momentum.{name}"] = torch.tensor(moms, dtype=torch.float64).float()


def noam(s, warmup=5, size=64):
    s = s + 1
    return size ** -0.5 * min(s ** -0.5, s * warmup ** -1.5)


def linear(s, a=0.1, b=1.0, n=5):
    return a + (b - a) * min(s, n) / n


def cosine(s, n=20, lo=0.01):
    return lo + (1 - lo) * (1 + math.cos(math.pi * s / n)) / 2


lrs("noam", lambda o: S.LambdaLR(o, noam))
lrs("product", lambda o: S.LambdaLR(o, lambda s: linear(s) * cosine(s)))
lrs("sum", lambda o: S.LambdaLR(o, lambda s: linear(s) + 0.9 ** s))
lrs("mean", lambda o: S.LambdaLR(o, lambda s: (linear(s) + 0.9 ** s) / 2))
lrs("one_cycle", lambda o: S.OneCycleLR(o, max_lr=0.1, total_steps=30), momentum="sgd")
lrs("one_cycle_three", lambda o: S.OneCycleLR(o, max_lr=0.1, total_steps=30, pct_start=0.2,
                                              anneal_strategy="linear", three_phase=True, div_factor=10,
                                              final_div_factor=100, base_momentum=0.8, max_momentum=0.9),
    momentum="adam")


# ReduceLROnPlateau after each of a fixed sequence of metrics.
metrics = [1.0, 0.9, 0.95, 0.9, 0.91, 0.92, 0.85, 0.849, 0.86, 0.87, 0.88, 0.7, 0.71, 0.72, 0.73, 0.74,
           0.75, 0.76, 0.77, 0.78]
out["plateau.metrics"] = torch.tensor(metrics)


def plateau(name, metric_sign=1.0, **kw):
    opt = O.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    sched = S.ReduceLROnPlateau(opt, **kw)
    rates = []
    for m in metrics:
        sched.step(metric_sign * m)
        rates.append(opt.param_groups[0]["lr"])
    out[f"plateau.{name}"] = torch.tensor(rates, dtype=torch.float64).float()


plateau("min", factor=0.5, patience=2, threshold=0.01, cooldown=1, min_lr=0.02)
plateau("max_abs", metric_sign=-1.0, mode="max", factor=0.3, patience=1, threshold=0.02,
        threshold_mode="abs")


# Dynamic loss scaling with an overflow on steps 2 and 5.
model = fresh()
opt = O.SGD(model.parameters(), lr=0.05, momentum=0.9)
scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=2)
losses, scales, skipped = [], [], []
for step in range(STEPS):
    opt.zero_grad()
    loss = loss_of(model) * (1e38 if step in (2, 5) else 1.0)
    scaler.scale(loss).backward()
    before = [p.detach().clone() for p in model.parameters()]
    scaler.step(opt)
    scaler.update()
    skipped.append(float(all(torch.equal(a, b) for a, b in zip(before, model.parameters()))))
    scales.append(scaler.get_scale())
    losses.append(loss.item())
record("scaler", model, losses)
out["scaler.scales"], out["scaler.skipped"] = torch.tensor(scales), torch.tensor(skipped)

path = Path(__file__).parent.parent / "tests/data/torch_optim.safetensors"
save_file({k: v.contiguous() for k, v in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
