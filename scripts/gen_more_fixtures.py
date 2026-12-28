"""Writes tests/data/torch_more.safetensors: combinations, searches, special functions, transforms over
several axes, matrix functions and distributions computed by PyTorch in double precision, with their
gradients, for tests/more_ops.rs.

Usage: python scripts/gen_more_fixtures.py   (needs torch, scipy and safetensors)

`NAME.x0`, `NAME.x1`... are the inputs, `NAME.y` the result, `NAME.w` the weights of the sum whose
gradients are `NAME.g0`... `values.*` have no gradients.
"""
from pathlib import Path

import numpy as np
import scipy.special as sp
import torch
import torch.distributions as D
from safetensors.torch import save_file

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = {}
inf, nan = float("inf"), float("nan")


def single(x):
    """Inputs are numbers that `f32` holds, so that both precisions compute the same."""
    return x.float().double() if x.is_floating_point() else x


def r(*s):
    return single(torch.randn(*s))


def uniform(lo, hi, *s):
    return single(torch.rand(*s) * (hi - lo) + lo)


def case(name, f, *inputs):
    xs = [single(x).clone().requires_grad_() for x in inputs]
    y = f(*xs)
    w = r(*y.shape)
    (y * w).sum().backward()
    out[f"{name}.y"] = y.detach().contiguous()
    out[f"{name}.w"] = w
    for i, x in enumerate(xs):
        out[f"{name}.x{i}"] = x.detach().contiguous()
        g = x.grad if x.grad is not None else torch.zeros_like(x)
        out[f"{name}.g{i}"] = g.contiguous()


class Trigamma(torch.autograd.Function):
    """That of PyTorch is up to 5e-10 away from the exact values; its zeta function, 1e-15."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.special.zeta(torch.tensor(2.0), x)

    @staticmethod
    def backward(ctx, g):
        return g * torch.polygamma(2, ctx.saved_tensors[0])


class Digamma(torch.autograd.Function):
    """With that derivative, also in the distributions."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.polygamma(0, x)

    @staticmethod
    def backward(ctx, g):
        return g * Trigamma.apply(ctx.saved_tensors[0])


torch.digamma = Digamma.apply
torch.Tensor.digamma = lambda x: Digamma.apply(x)


def values(name, x):
    out[f"values.{name}"] = x.contiguous().clone()


# ---- combinations ----
case("lerp", lambda a, b: torch.lerp(a, b, 0.3), r(4, 5), r(1, 5))
case("lerp_weight", torch.lerp, r(4, 5), r(4, 5), uniform(0, 1, 4, 5))
case("addcmul", lambda x, a, b: torch.addcmul(x, a, b, value=0.7), r(4, 5), r(4, 1), r(1, 5))
case("addcdiv", lambda x, a, b: torch.addcdiv(x, a, b, value=-1.3), r(4, 5), r(4, 1), uniform(0.5, 2, 1, 5))
case("copysign", torch.copysign, r(4, 5), r(1, 5))
case("mantissa", lambda x: torch.frexp(x)[0], r(4, 5) * 90)
case("ldexp", lambda x: torch.ldexp(x, torch.tensor([-3, 0, 2, 5, 1])), r(4, 5))
case("kron", torch.kron, r(2, 3), r(4, 1, 2))
case("tensordot", lambda a, b: torch.tensordot(a, b, dims=([2, 0], [1, 2])), r(3, 4, 5), r(2, 5, 3))
case("diff", lambda x: torch.diff(x, n=2, dim=0), r(6, 3))
case("trapezoid", lambda x: torch.trapezoid(x, dx=0.25, dim=1), r(3, 6))
case("trapezoid_at", lambda x, t: torch.trapezoid(x, t, dim=1), r(3, 6), r(6).sort().values)
case("rot90", lambda x: torch.rot90(x, 1, (0, 1)), r(3, 4, 2))
case("rot90_back", lambda x: torch.rot90(x, -1, (0, 2)), r(3, 4, 2))
case("repeat_interleave", lambda x: x.repeat_interleave(3, 1), r(3, 4))
case("repeat_each", lambda x: x.repeat_interleave(torch.tensor([2, 0, 3]), 0), r(3, 4))

# ---- searches ----
case("quantile", lambda x: torch.quantile(x, torch.tensor([0.1, 0.5, 0.99]), dim=1).T, r(4, 7))
for how in ["lower", "higher", "nearest", "midpoint"]:
    case(f"quantile_{how}", lambda x: torch.quantile(x, torch.tensor([0.25, 0.6]), dim=0, interpolation=how), r(8, 3))
holes = r(4, 7)
holes[0, 2] = holes[1, :5] = holes[2, 0] = nan
values("holes", holes)
values("nan_quantile", torch.nanquantile(holes, torch.tensor([0.2, 0.75]), dim=1).T)
values("nan_sum", holes.nansum(1, keepdim=True))
values("nan_mean", holes.nanmean(1, keepdim=True))
case("kthvalue", lambda x: x.kthvalue(3, 1, keepdim=True).values, r(4, 7))
case("cdist", torch.cdist, r(2, 5, 3), r(1, 4, 3))
case("cdist_one", lambda a, b: torch.cdist(a, b, p=1.0), r(5, 3), r(4, 3))
case("cdist_three", lambda a, b: torch.cdist(a, b, p=3.0), r(5, 3), r(4, 3))
case("cdist_most", lambda a, b: torch.cdist(a, b, p=inf), r(5, 3), r(4, 3))
case("pdist", torch.pdist, r(5, 3))

# ---- special functions: near the zeros, on both sides and far away ----
both = torch.cat([uniform(-9.9, 12, 40), uniform(0.9, 2.2, 20), uniform(1e-4, 0.1, 5), uniform(20, 3000, 5)])
off = both[(both - both.round()).abs() > 0.03]
case("lgamma", torch.lgamma, off)
case("digamma", torch.digamma, off)
case("trigamma", Trigamma.apply, off)
case("polygamma2", lambda x: torch.polygamma(2, x), uniform(0.3, 20, 30))
case("polygamma5", lambda x: torch.polygamma(5, x), uniform(0.5, 20, 30))
q = uniform(0.3, 20, 30)
s = uniform(1.1, 9, 30)
x = q.clone().requires_grad_()
y = torch.special.zeta(s, x)
y.sum().backward()
values("zeta_s", s), values("zeta_q", q), values("zeta", y.detach()), values("zeta_g", x.grad)
case("erfinv", torch.erfinv, torch.cat([uniform(-0.99, 0.99, 30), torch.tensor([0.0, 1e-6, 0.9999, -0.99999])]))
wide = torch.cat([uniform(-9, 9, 30), uniform(9.5, 10.5, 10), uniform(-80, 80, 10), torch.tensor([0.0, 1e-5])])
case("i0", torch.i0, wide)
case("i1", torch.special.i1, wide)
case("sinc", torch.sinc, torch.cat([uniform(-9, 9, 30), uniform(-0.2, 0.2, 10), torch.tensor([0.0, 1e-3])]))
case("xlogy", torch.xlogy, torch.cat([torch.zeros(1, 5), r(3, 5)]), uniform(0.1, 4, 1, 5))
a = torch.cat([uniform(0.1, 5, 20), uniform(5, 200, 20)])
x = single(torch.cat([a[:20] * torch.rand(20) * 3, a[20:] * uniform(0.7, 1.4, 20)])).requires_grad_()
y = torch.special.gammainc(a, x)
y.sum().backward()
values("igamma_a", a), values("igamma_x", x.detach()), values("igamma_g", x.grad)
# From SciPy: PyTorch is up to 2e-10 away from the exact values, SciPy 1e-15.
values("igamma", torch.from_numpy(sp.gammainc(a.numpy(), x.detach().numpy())))
values("igammac", torch.from_numpy(sp.gammaincc(a.numpy(), x.detach().numpy())))

# ---- transforms ----


def parts(x):
    return torch.view_as_real(x.resolve_conj()) if x.is_complex() else x.unsqueeze(-1)


case("fftn", lambda x: parts(torch.fft.fftn(torch.view_as_complex(x), dim=(0, 1))), r(5, 6, 2))
case("ifftn", lambda x: parts(torch.fft.ifftn(torch.view_as_complex(x), s=(4, 8), dim=(0, 1))), r(5, 6, 2))
case("rfftn", lambda x: parts(torch.fft.rfftn(x[..., 0], dim=(2, 0))), r(5, 3, 6, 1))
case("irfftn", lambda x: parts(torch.fft.irfftn(torch.view_as_complex(x), s=(5, 7), dim=(0, 1))), r(5, 4, 2))
case("hfft", lambda x: parts(torch.fft.hfft(torch.view_as_complex(x), n=9, dim=0)), r(5, 3, 2))
case("ihfft", lambda x: parts(torch.fft.ihfft(x[..., 0], dim=1)), r(3, 7, 1))
case("fftshift", lambda x: torch.fft.fftshift(x, dim=(0, 1)), r(5, 6))
case("ifftshift", lambda x: torch.fft.ifftshift(x, dim=(0, 1)), r(5, 6))
values("bartlett", torch.bartlett_window(9)), values("bartlett_symmetric", torch.bartlett_window(8, periodic=False))
values("kaiser", torch.kaiser_window(9)), values("kaiser_symmetric", torch.kaiser_window(8, periodic=False, beta=5.0))

# ---- matrices ----


def square(*batch, n=4):
    return r(*batch, n, n) + 3 * torch.eye(n)


def symmetric(x):
    return torch.tril(x) + torch.tril(x, -1).mT


case("solve_lower", lambda a, b: torch.linalg.solve_triangular(a, b, upper=False), square(3), r(4, 2))
case("solve_upper_unit", lambda a, b: torch.linalg.solve_triangular(a, b, upper=True, unitriangular=True), r(4, 4), r(2, 4, 3))
case("cholesky_solve", lambda b, a: torch.cholesky_solve(b, a), r(4, 2), square().tril())
case("cholesky_solve_upper", lambda b, a: torch.cholesky_solve(b, a, upper=True), r(4, 2), square().triu())
case("slogdet", lambda x: torch.linalg.slogdet(x).logabsdet, r(3, 4, 4) * 20)
values("slogdet_sign", torch.linalg.slogdet(out["slogdet.x0"]).sign)
case("matrix_power", lambda x: torch.linalg.matrix_power(x, 5), r(2, 3, 3))
case("matrix_power_back", lambda x: torch.linalg.matrix_power(x, -2), square())
case("matrix_exp", torch.linalg.matrix_exp, r(2, 4, 4) * 0.2)
case("matrix_exp_large", torch.linalg.matrix_exp, r(4, 4) * 2)
case("pinv_tall", torch.linalg.pinv, r(2, 5, 3))
case("pinv_wide", torch.linalg.pinv, r(3, 5))
case("lstsq", lambda a, b: torch.linalg.pinv(a) @ b, r(6, 3), r(6, 2))
case("eigvalsh", lambda x: torch.linalg.eigvalsh(symmetric(x)), r(3, 5, 5))


def exponential(x):
    """A function of the eigenvectors that does not change with their sign."""
    w, v = torch.linalg.eigh(symmetric(x))
    return (v * w.exp().unsqueeze(-2)) @ v.mT


case("eigh", exponential, r(3, 5, 5) * 0.5)

# ---- distributions: density, entropy, mean, variance and divergence ----


def law(name, make, x, *parameters):
    n = len(parameters) // 2

    def everything(x, *p):
        a, b = make(*p[:n]), make(*p[n:])
        each = [a.log_prob(x), a.entropy(), a.mean, a.variance, D.kl_divergence(a, b)]
        return torch.cat([v.reshape(-1) for v in each])

    if x.dtype == torch.int64:
        case(name, lambda *p: everything(x, *p), *parameters)
        values(f"{name}_at", x.int())
    else:
        case(name, everything, x, *parameters)


D.Distribution.set_default_validate_args(False)
law("normal", D.Normal, r(4, 3), r(3), uniform(0.5, 2, 3), r(3), uniform(0.5, 2, 3))
law("uniform", D.Uniform, uniform(-0.4, 0.4, 4, 3), uniform(-1, -0.5, 3), uniform(0.5, 1, 3), uniform(-2, -1, 3), uniform(1, 2, 3))
law("bernoulli", lambda l: D.Bernoulli(logits=l), torch.tensor([[0.0, 1, 1], [1, 0, 1]]), r(3), r(3))
law("gamma", D.Gamma, uniform(0.1, 4, 4, 3), uniform(0.5, 4, 3), uniform(0.5, 2, 3), uniform(0.5, 4, 3), uniform(0.5, 2, 3))
law("beta", D.Beta, uniform(0.1, 0.9, 4, 3), uniform(0.5, 4, 3), uniform(0.5, 4, 3), uniform(0.5, 4, 3), uniform(0.5, 4, 3))
points = torch.rand(5, 4) + 0.1
points = points / points.sum(-1, keepdim=True)


def dirichlet(x, p, q):
    a, b = D.Dirichlet(p), D.Dirichlet(q)
    each = [a.log_prob(x), a.entropy(), a.mean, a.variance, D.kl_divergence(a, b)]
    return torch.cat([v.reshape(-1) for v in each])


# PyTorch wants points that add up to 1 to the last digit of the type; the formula does not.
case("dirichlet", dirichlet, points, uniform(0.5, 4, 4), uniform(0.5, 4, 4))


def classes(p, q):
    a, b = D.Categorical(logits=p), D.Categorical(logits=q)
    return torch.cat([a.log_prob(picked).reshape(-1), a.entropy(), D.kl_divergence(a, b)])


picked = torch.tensor([[0, 3], [2, 1], [4, 4]])
case("categorical", classes, r(2, 5), r(2, 5))

# Another library agrees on what the tests lean on most.
for name, f in [("lgamma", sp.gammaln), ("digamma", sp.digamma), ("erfinv", sp.erfinv), ("i0", sp.i0), ("i1", sp.i1)]:
    x, y = out[f"{name}.x0"].numpy(), out[f"{name}.y"].numpy()
    assert np.allclose(f(x), y, rtol=1e-9, atol=1e-9), name

path = Path(__file__).parent.parent / "tests/data/torch_more.safetensors"
save_file(out, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
