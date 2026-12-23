"""Writes tests/data/torch_wide.safetensors: the operations of the other fixtures computed by PyTorch
in float64, and integers of 64 bits, for tests/wide.rs.

Usage: python scripts/gen_f64_fixtures.py   (needs torch, torchvision and safetensors)

Runs gen_fixtures.py, gen_ops_fixtures.py and gen_tensor_fixtures.py with float64 as the default
type and keeps their cases (`{file}.{case}.x0`, `.y`, `.w`, `.g0`), so a case added there is also
checked in float64. Cases of more than 2000 numbers are left out: tests/wide.rs covers size apart.
"""
import runpy
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F

here = Path(__file__).parent
save = safetensors.torch.save_file
out = {}


def keep(name):
    def save_file(tensors, _path):
        for k in [k for k in tensors if k.endswith(".x0")]:
            case = k.removesuffix("x0")
            parts = {n: t for n, t in tensors.items() if n.startswith(case) and "." not in n[len(case):]}
            if sum(t.numel() for t in parts.values()) <= 2000:
                assert all(t.dtype == torch.float64 for t in parts.values()), case
                out.update({f"{name}.{n}": t.contiguous().clone() for n, t in parts.items()})
    return save_file


# In the scripts `.float()` makes the default type, here float64. LayerNorm's epsilon and the slopes
# are the same numbers as in float32: tests/wide.rs passes them as f64 or says why it cannot.
torch.set_default_dtype(torch.float64)
torch.Tensor.float = torch.Tensor.double
size = {p: p.stat() for p in (here.parent / "tests/data").glob("*.safetensors")}
for name, script in dict(parity="gen_fixtures", ops="gen_ops_fixtures", tensor="gen_tensor_fixtures").items():
    safetensors.torch.save_file = keep(name)
    runpy.run_path(str(here / f"{script}.py"), run_name=script)
assert all(p.stat() == s for p, s in size.items()), "a script wrote its own file"

# ---- digits over the whole range ----
torch.manual_seed(1)
u = lambda lo, hi, n: torch.rand(n) * (hi - lo) + lo
wide = torch.cat([10.0 ** u(-12, 2.8, 60), torch.tensor([700.0])])
wide = torch.cat([wide, -wide])
unit = torch.cat([10.0 ** u(-12, 0, 60), 1 - 10.0 ** u(-12, -1, 30)])
unit = torch.cat([unit, -unit])
above = torch.cat([1 + 10.0 ** u(-9, 1, 60), 10.0 ** u(1, 300, 30)])
huge = torch.cat([10.0 ** u(-12, 300, 90), torch.tensor([1e4, 1e300])])
huge = torch.cat([huge, -huge])
near = torch.cat([u(-6, 6, 60), 10.0 ** u(-12, 0, 20), u(6, 26, 20)])
for n, x in dict(exp=wide, tanh=near, log=above, log1p=torch.cat([unit, above]), expm1=near, sinh=wide, cosh=wide,
                 asinh=huge, atan=huge, asin=unit, acos=unit, atanh=unit, acosh=above, erf=near, erfc=near,
                 sin=near, cos=near).items():
    out[f"digits.{n}.x"], out[f"digits.{n}.y"] = x, getattr(torch, n)(x)

# ---- training ----
torch.manual_seed(2)
w, b = torch.randn(3, 4), torch.randn(3)
x, y = torch.randn(8, 4), torch.randn(8, 3)
out |= {"train.w": w.clone(), "train.b": b.clone(), "train.x": x, "train.y": y}
w.requires_grad_(), b.requires_grad_()
# Coefficients that are exact in float32, which is what forja's optimizers take.
opt = torch.optim.SGD([w, b], lr=0.0625, momentum=0.875)
losses = []
for _ in range(20):
    opt.zero_grad()
    loss = F.mse_loss(torch.tanh(F.linear(x, w, b)), y)
    loss.backward()
    opt.step()
    losses.append(loss.item())
out |= {"train.final_w": w.detach().clone(), "train.final_b": b.detach().clone(), "train.losses": torch.tensor(losses)}

# ---- integers ----
i64 = torch.int64
a = torch.randint(-(2**63), 2**63 - 1, (64,), dtype=i64)
a[:8] = torch.tensor([0, 1, -1, 2**63 - 1, -(2**63), 7, -7, 3037000500])
b = torch.randint(-(2**63), 2**63 - 1, (64,), dtype=i64)
b[:8] = torch.tensor([-1, -(2**63), 5, 3, 7, -3, 3, 2])
b[32:] = b[32:] >> 40
s = torch.arange(64)
v = {"a": a, "b": b, "s": s}
v |= dict(add=a + b, sub=a - b, mul=a * b, neg=-a, abs=a.abs(), fmod=torch.fmod(a, b), remainder=torch.remainder(a, b),
          pow=a**s, shl=a << s, shr=a >> s, xor=a ^ b, max=torch.maximum(a, b), min=torch.minimum(a, b),
          lt=(a < b).to(i64), le=(a <= b).to(i64), eq=(a == torch.where(s % 3 == 0, a, b)).to(i64), sign=a.sign())
m = a.reshape(4, 8, 2)
for d in range(3):
    v |= {f"sum{d}": m.sum(d, keepdim=True), f"prod{d}": m.prod(d, keepdim=True), f"max{d}": m.amax(d, keepdim=True),
          f"min{d}": m.amin(d, keepdim=True), f"cumsum{d}": m.cumsum(d)}
# Neighbours that float64 cannot tell apart.
c = 2**60 + torch.tensor([5, 3, 4, 3, 7, 6, 4, 0])
v["close"], v["close_sorted"], v["close_order"] = c, *torch.sort(c, stable=True)
v["close_unique"], v["close_argmax"] = torch.unique(c), c.argmax()
idx = torch.tensor([3, 0, 3, 1])
for red in ["sum", "prod", "amax", "amin"]:
    v[f"scatter_{red}"] = c.scatter_reduce(0, idx, a[8:12], red)
half = 2.0**40 + torch.tensor([0.0, 0.5, -0.75]) * torch.tensor([1.0, 1.0, -1.0])
v["trunc"] = torch.cat([half, -half]).to(i64)
out["int.floats"] = torch.cat([half, -half])
out["int.as_f64"] = b.double()
v["low8"], v["low8u"], v["low32"] = a.to(torch.int8), a.to(torch.uint8), (a & 0xFFFFFFFF).to(torch.uint32)
ua, ub = a.numpy().astype("uint64"), b.numpy().astype("uint64")
nz = ub | 1
sh = s.numpy().astype("uint64")
unsigned = dict(a=ua, b=nz, add=ua + nz, mul=ua * nz, rem=ua % nz, shr=ua >> sh, lt=(ua < nz).astype("uint64"),
                max=ua.reshape(8, 8).max(1), min=ua.reshape(8, 8).min(0), sum=ua.reshape(8, 8).sum(1))
v |= {f"u.{k}": torch.from_numpy(t.copy()) for k, t in unsigned.items()}
v["u.sorted"] = torch.from_numpy(np.sort(ua))
out |= {f"int.{k}": t for k, t in v.items()}

path = here.parent / "tests/data/torch_wide.safetensors"
save({k: t.contiguous().clone() for k, t in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
