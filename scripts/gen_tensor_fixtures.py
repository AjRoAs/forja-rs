"""Writes tests/data/torch_tensor.safetensors: slices, selections, statistics, bits, remainders and
trigonometric functions computed by PyTorch, with their gradients, for tests/tensor_ops.rs.

Usage: python scripts/gen_tensor_fixtures.py   (needs torch and safetensors)

As in gen_ops_fixtures.py, index tensors and masks are formulas that the Rust test repeats. The
entries `values.*` have no gradients: whole numbers, NaN, infinities, and results in double
precision to measure how many digits are right.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(0)
out = {}
inf, nan = float("inf"), float("nan")
r = torch.randn


def case(name, f, *inputs):
    """Stores inputs, f(inputs), and gradients of sum(f * weights)."""
    xs = [x.clone().requires_grad_() for x in inputs]
    y = f(*xs)
    w = torch.randn_like(y)
    (y * w).sum().backward()
    out[f"{name}.y"] = y.detach().contiguous()
    out[f"{name}.w"] = w
    for i, x in enumerate(xs):
        out[f"{name}.x{i}"] = x.detach().contiguous()
        g = x.grad if x.grad is not None else torch.zeros_like(x)
        out[f"{name}.g{i}"] = g.contiguous()


def ties(*s):
    return torch.randint(-2, 3, s).float()


def uniform(lo, hi, *s):
    return torch.rand(*s) * (hi - lo) + lo


# ---- functions ----
case("tan", torch.tan, uniform(-1.3, 1.3, 4, 5))
case("asin", torch.asin, uniform(-0.95, 0.95, 4, 5))
case("acos", torch.acos, uniform(-0.95, 0.95, 4, 5))
case("atan", torch.atan, r(4, 5) * 3)
case("sinh", torch.sinh, r(4, 5) * 2)
case("cosh", torch.cosh, r(4, 5) * 2)
case("asinh", torch.asinh, r(4, 5) * 3)
case("acosh", torch.acosh, uniform(1.1, 6, 4, 5))
case("atanh", torch.atanh, uniform(-0.95, 0.95, 4, 5))
case("atan2", torch.atan2, r(4, 5), r(1, 5))
case("hypot", torch.hypot, r(4, 5), r(4, 1))
case("fmod", torch.fmod, r(4, 5) * 9, r(1, 5) + 0.1)
case("remainder", torch.remainder, r(4, 5) * 9, r(4, 1) + 0.1)
case("remainder_number", lambda x: torch.remainder(x, -1.5), r(4, 5) * 9)
case("round_to", lambda x: torch.round(x, decimals=2), r(4, 5))
case("round_to_tens", lambda x: torch.round(x, decimals=-1), r(4, 5) * 90)
case("pow_number", lambda x: x**3, r(4, 5))
case("pow_zeros", torch.pow, torch.tensor([0.0, 0.0, -2.0, 2.0, -1.5, 0.0]), torch.tensor([0.0, 1.0, 0.0, 0.0, 3.0, 2.0]))

# ---- reductions ----
case("max_all", lambda x: x.max(), ties(3, 4))
case("min_all", lambda x: x.min(), ties(3, 4))
case("max_axes", lambda x: x.amax((0, 2), keepdim=True), ties(3, 4, 5))
case("min_axes", lambda x: x.amin((1, 2), keepdim=True), ties(3, 4, 5))
case("max_abs", lambda x: x.abs().amax((0, 1), keepdim=True), ties(3, 4, 5))
z = r(3, 4)
z[1, 2] = 0
case("prod_all", lambda x: x.prod(), z)
z = r(4, 5)
z[1, 2] = z[2, 0] = z[2, 4] = 0
case("prod_zeros", lambda x: x.prod(1, keepdim=True), z)
case("prod_axes", lambda x: x.prod(0, keepdim=True).prod(2, keepdim=True), r(2, 3, 2))
z = r(3, 6)
z[0, 1] = z[1, 0] = z[1, 5] = nan
case("nan_max_axis", lambda x: torch.where(x.isnan(), -inf, x).amax(1, keepdim=True), z)
case("nan_min_all", lambda x: torch.where(x.isnan(), inf, x).min(), z)
case("cummax", lambda x: x.cummax(1).values, ties(3, 9, 2))
case("cummin", lambda x: x.cummin(0).values, ties(7, 4))
case("median", lambda x: x.median(1, keepdim=True).values, r(3, 6, 2))
case("median_odd", lambda x: x.median(0, keepdim=True).values, r(5, 4))
case("var", lambda x: x.var(1, keepdim=True), r(3, 6, 2))
case("var_mean", lambda x: torch.cat(torch.var_mean(x, 0, correction=0, keepdim=True)), r(4, 3))
case("cov", lambda x: torch.cov(x.T), r(7, 3))
case("cov_rows", lambda x: torch.cov(x, correction=0), r(3, 7))

# ---- cutting and joining ----
case("slice", lambda x: x[1:4, ::2, -3:], r(5, 7, 4))
case("slice_back", lambda x: x[[4, 2]][:, :, [3, 2, 1, 0]], r(6, 2, 4))
case("slice_assign", lambda x, v: x.index_put((torch.tensor([[1], [3]]), torch.tensor([[2, 1, 0]])), v), r(5, 4), r(2, 3))
case("slice_assign_broadcast", lambda x, v: torch.cat([x[:1], v.expand(2, 4), x[3:]]), r(4, 4), r(4))
fill = torch.zeros(4, 6, dtype=torch.bool)
fill[-2:, 1::3] = True
case("slice_fill", lambda x: x.masked_fill(fill, 2.5), r(4, 6))
case("index_axis", lambda x: x[:, -2], r(3, 4, 2))
case("split", lambda x: torch.cat(x.split(3, 1)[::-1], 1), r(2, 8))
case("split_sizes", lambda x: torch.cat(x.split([2, 0, 5], 0)[::-1], 0), r(7, 2))
case("chunk", lambda x: torch.cat(x.chunk(4, 0)[1:], 0), r(6, 3))
case("stack", lambda a, b: torch.stack([a, b, a], 1), r(3, 2), r(3, 2))
case("roll", lambda x: x.roll((2, -1, 5), (0, 1, 1)), r(3, 4))
case("pad_reflect", lambda x: F.pad(x, (3, 1, 2, 0), mode="reflect"), r(2, 3, 5, 4))
case("pad_edge", lambda x: F.pad(x, (5, 1, 0, 4), mode="replicate"), r(2, 3, 2, 3))
case("pad_circular", lambda x: F.pad(x, (2, 3), mode="circular"), r(2, 3, 4))
case("meshgrid", lambda a, b, c: sum(v * k for v, k in zip(torch.meshgrid(a, b, c, indexing="xy"), (1, 2, 3))),
     r(3), r(2), r(4))
case("lanczos_down", lambda x: F.interpolate(x, size=(4, 3), mode="lanczos", antialias=True), r(1, 2, 13, 8))
case("lanczos_up", lambda x: F.interpolate(x, size=(11, 9), mode="lanczos", antialias=True), r(1, 2, 5, 7))

# ---- indices and masks ----
idx = (torch.arange(6) * 5 % 4).reshape(2, 3)
case("take_axis", lambda x: x[:, idx], r(3, 4, 2))
case("take_rows", lambda x: x[idx], r(4, 3))
rows = torch.tensor([2, 0, 3])
case("index_copy", lambda x, v: x.index_copy(1, rows, v), r(2, 4, 3), r(2, 3, 3))
again = torch.tensor([2, 0, 2])
case("index_add", lambda x, v: x.index_add(1, again, v), r(2, 4, 3), r(2, 3, 3))
case("index_max", lambda x, v: x.index_reduce(0, again, v, "amax"), r(4, 3), r(3, 3))
at = torch.tensor([[[0, 1], [2, 3]], [[1, 0], [0, 1]]])
case("gather_nd", lambda x: x[at[..., 0], at[..., 1]], r(3, 4, 2))
once = torch.tensor([[2, 3], [0, 1]])
case("scatter_nd", lambda x, v: x.index_put((once[:, 0], once[:, 1]), v), r(3, 4, 2), r(2, 2))
case("scatter_nd_add", lambda x, v: x.index_put((at[..., 0], at[..., 1]), v, accumulate=True), r(3, 4), r(2, 2))
mask = (torch.arange(20) * 3 % 7 < 3).reshape(4, 5)
case("mask_select", lambda x: x.masked_select(mask), r(4, 5))
case("mask_scatter", lambda x, v: x.masked_scatter(mask, v), r(4, 5), r(int(mask.sum())))

# ---- integers, over the whole range ----
v = {}
a = torch.randint(-(2**31), 2**31, (64,), dtype=torch.int64).int()
a[:8] = torch.tensor([0, 1, -1, 2**31 - 1, -(2**31), 7, -7, 46341])
b = torch.randint(-(2**31), 2**31, (64,), dtype=torch.int64).int()
b[:8] = torch.tensor([-1, -(2**31), 5, 3, 7, -3, 3, 2])
s = (torch.arange(64) % 36).int()
v["int.a"], v["int.b"], v["int.s"] = a, b, s
v["int.and"], v["int.or"], v["int.xor"], v["int.not"] = a & b, a | b, a ^ b, ~a
v["int.shl"], v["int.shr"] = a << s, a >> s
v["int.fmod"], v["int.remainder"] = torch.fmod(a, b), torch.remainder(a, b)
v["int.pow"] = a**s
p = torch.randint(-9, 10, (64,)).int()
v["int.p"], v["int.p3"] = p, p**3
v["int.big"] = torch.tensor([2**24 + 1, 2**24, 2**24 + 3, 2**24 + 2]).int()

# ---- NaN, infinities and signed zeros ----
special = torch.tensor([0.0, -0.0, 1.0, -1.0, inf, -inf, nan, 2.5, -7.25, 1e30, -1e-30])
x, y = [t.flatten() for t in torch.meshgrid(special, special, indexing="ij")]
v["pair.x"], v["pair.y"] = x, y
for n in ["atan2", "hypot", "fmod", "remainder", "maximum", "minimum"]:
    # In double precision: the vectorized float32 fmod gives NaN for 1e30 and 1e-30.
    v[f"pair.{n}"] = getattr(torch, n)(x.double(), y.double()).float()
n = r(4, 6)
n[0, 2] = n[1, 5] = n[1, 1] = n[3, 0] = nan
v["nan.x"] = n
v["nan.max"], v["nan.max_index"] = n.max(1, keepdim=True)
v["nan.min"], v["nan.min_index"] = n.min(1, keepdim=True)
v["nan.cummax"], v["nan.cummax_index"] = n.cummax(1)
v["nan.cummin"], v["nan.cummin_index"] = n.cummin(1)
v["nan.median"], v["nan.median_index"] = n.median(1, keepdim=True)
t = ties(3, 9)
v["ties.x"] = t
v["ties.cummax_index"], v["ties.cummin_index"] = t.cummax(1).indices, t.cummin(1).indices

# ---- digits, against double precision ----
wide = torch.cat([10.0 ** uniform(-6, 1.9, 60), torch.tensor([88.9])])
wide = torch.cat([wide, -wide])
unit = torch.cat([10.0 ** uniform(-6, 0, 60), 1 - 10.0 ** uniform(-6, -1, 30)])
unit = torch.cat([unit, -unit])
above = torch.cat([1 + 10.0 ** uniform(-6, 1, 60), 10.0 ** uniform(1, 30, 30)])
huge = torch.cat([10.0 ** uniform(-6, 30, 90), torch.tensor([1e4, 1e30])])
huge = torch.cat([huge, -huge])
for n, x in dict(log1p=torch.cat([unit, above]), sinh=wide, cosh=wide, asinh=huge, atan=huge, asin=unit, acos=unit, atanh=unit, acosh=above).items():
    v[f"digits.{n}.x"], v[f"digits.{n}.y"] = x, getattr(torch, n)(x.double()).float()
a, b = r(200) * 10.0 ** uniform(-10, 10, 200), r(200) * 10.0 ** uniform(-10, 10, 200)
v["digits2.a"], v["digits2.b"] = a, b
for n in ["atan2", "hypot", "fmod"]:
    v[f"digits2.{n}"] = getattr(torch, n)(a.double(), b.double()).float()

for name, t in v.items():
    out[f"values.{name}"] = t.int() if not t.is_floating_point() else t
path = Path(__file__).parent.parent / "tests/data/torch_tensor.safetensors"
save_file({k: t.contiguous().clone() for k, t in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
