"""Writes tests/data/torch_linalg.safetensors: factorizations, systems, determinants, products and norms
computed by PyTorch in float64, with their gradients, for tests/linalg.rs.

Usage: python scripts/gen_linalg_fixtures.py   (needs torch and safetensors)

Singular vectors have arbitrary signs, so the cases of the SVD are functions that do not depend on
them.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = {}
r = torch.randn
la = torch.linalg


def case(name, f, *inputs):
    """Stores inputs, f(inputs), and gradients of sum(f * weights)."""
    xs = [x.clone().requires_grad_() for x in inputs]
    y = f(*xs)
    y = torch.cat([t.flatten() for t in y]) if isinstance(y, tuple) else y
    w = torch.randn_like(y)
    (y * w).sum().backward()
    out[f"{name}.y"] = y.detach().contiguous()
    out[f"{name}.w"] = w
    for i, x in enumerate(xs):
        out[f"{name}.x{i}"] = x.detach().contiguous()
        out[f"{name}.g{i}"] = (x.grad if x.grad is not None else torch.zeros_like(x)).contiguous()


def spread(m, n, *batch):
    """Matrices with singular values from 1 to 4, far from each other and from 0."""
    k = min(m, n)
    q, p = la.qr(r(*batch, m, k)).Q, la.qr(r(*batch, n, k)).Q
    return q * torch.linspace(4, 1, k) @ p.mT


def definite(n, *batch):
    a = spread(n, n, *batch)
    return a @ a.mT


# ---- factorizations: below and above the sizes where they split in halves ----
for name, shape in dict(square=(5, 5), tall=(7, 4), wide=(4, 7), batch=(3, 5), big=(37, 37), big_tall=(41, 21),
                        big_wide=(19, 33)).items():
    a = spread(*shape, 2, 3) if name == "batch" else spread(*shape)
    case(f"lu_{name}", lambda x: la.lu(x)[1:], a)
    case(f"qr_{name}", lambda x: tuple(la.qr(x)), a)
for name, a in dict(small=definite(4), batch=definite(3, 2, 2), big=definite(37)).items():
    case(f"cholesky_{name}", la.cholesky, a)
case("cholesky_upper", lambda x: la.cholesky(x, upper=True), definite(5))
# With as many columns as rows or more, the complete factorization is the reduced one.
case("qr_full_wide", lambda x: tuple(la.qr(x, mode="complete")), spread(4, 6))
for name, shape in dict(square=(5, 5), tall=(7, 4), wide=(4, 7), big=(21, 17)).items():
    a = spread(*shape)

    def f(x):
        u, s, vt = la.svd(x, full_matrices=False)
        return s, (u * s**2) @ vt, (u * s) @ u.mT, (vt.mT * s) @ vt

    case(f"svd_{name}", f, a)
case("svd_batch", lambda x: la.svdvals(x), spread(4, 3, 2, 2))
# Only the values, two of them equal, in a function that treats those two alike.
q, p = la.qr(r(4, 4)).Q, la.qr(r(4, 4)).Q
case("svd_equal", lambda x: la.svdvals(x).exp().sum(), q * torch.tensor([3.0, 2.0, 2.0, 1.0]) @ p)

case("solve", la.solve, spread(5, 5), r(5, 3))
case("solve_vector", la.solve, spread(5, 5), r(5))
case("solve_vectors", la.solve, spread(4, 4, 3), r(3, 4))
case("solve_broadcast", la.solve, spread(4, 4, 3, 1), r(2, 4, 2))
case("solve_one_matrix", la.solve, spread(4, 4), r(3, 4, 2))
case("solve_big", la.solve, spread(37, 37), r(37, 19))

case("det", la.det, spread(5, 5, 2, 3))
case("det_one", la.det, r(3, 1, 1))
case("det_big", la.det, spread(21, 21) / 2)
# The gradient of a singular matrix are its cofactors, which PyTorch only approximates.
s3 = r(3, 3)
s3[2] = 2 * s3[0] - s3[1]
cofactors = lambda x: sum(x[0, i] * (x[1, (i + 1) % 3] * x[2, (i + 2) % 3] - x[1, (i + 2) % 3] * x[2, (i + 1) % 3])
                          for i in range(3))
case("det_singular", cofactors, s3)

# ---- diagonals and products ----
case("diagonal", lambda x: x.diagonal(dim1=-2, dim2=-1), r(2, 3, 5))
case("diagonal_tall", lambda x: x.diagonal(dim1=-2, dim2=-1), r(6, 4))
case("trace", lambda x: x.diagonal(dim1=-2, dim2=-1).sum(-1), r(3, 4, 4))
case("matvec", lambda a, x: (a @ x[..., None])[..., 0], r(3, 4, 5), r(3, 5))
case("matvec_broadcast", lambda a, x: (a @ x[..., None])[..., 0], r(2, 1, 4, 5), r(3, 5))
case("outer", torch.outer, r(4), r(3))
case("outer_axis", lambda a, b: a[:, :, None] * b[:, None], r(2, 4, 3), r(1, 5, 3))
case("dot", torch.dot, r(7), r(7))
case("cross", lambda a, b: la.cross(a, b, dim=1), r(4, 3, 2), r(4, 3, 1))

# ---- norms ----
v = r(3, 4, 5)
v[0, 1, 2] = v[2, 0, 0] = 0
norm = lambda p, d: lambda x: la.vector_norm(x, p, d, keepdim=True)
case("norm_0", norm(0, 1), v)
case("norm_1", norm(1, 1), v)
case("norm_2", norm(2, (0, 2)), v)
case("norm_3", norm(3, -1), r(3, 4, 5))
case("norm_half", norm(0.5, -1), r(3, 4))
case("norm_inf", norm(float("inf"), (1, 2)), v)
case("norm_minus_inf", norm(-float("inf"), 0), r(3, 4))
zero_row = r(3, 4)
zero_row[1] = 0
case("norm_2_zero", norm(2, 1), zero_row)
# An epsilon that `f32` holds exactly.
case("normalize", lambda x: F.normalize(x, 2, 1, 2.0**-10), zero_row)
case("normalize_3", lambda x: F.normalize(x, 3, 0, 2.0**-10), r(3, 4))
case("normalize_eps", lambda x: F.normalize(x, 1, 1, 3.0), r(4, 3))
case("cosine_similarity", lambda a, b: F.cosine_similarity(a, b, 1, 1e-8)[:, None], r(3, 4), r(3, 4))

path = Path(__file__).parent.parent / "tests/data/torch_linalg.safetensors"
save_file({k: t.contiguous().clone() for k, t in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
