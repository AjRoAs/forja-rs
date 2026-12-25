"""The operations of `examples/ops.rs` in CuPy (`cuda`) or in NumPy and SciPy (`cpu`): see `ops_common.py`.

Usage: python scripts/bench_ops_scipy.py <cpu|cuda> [--sizes] [--check FILE] [--list] [filter]...
Needs cupy-cuda13x[ctk] and scipy. Only what these libraries are used for: products, linear algebra and Fourier
transforms, and on CUDA also sorting, running sums, indices and random numbers. Rows of other families are not printed.

SciPy gets 10 threads, one per core, as PyTorch does; matrices and transforms of SciPy use them, NumPy's loops do not.
"""
import os
import sys

dev = sys.argv[1]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "10")

import numpy as np  # noqa: E402

import ops_common as ops  # noqa: E402
from ops_common import BIG  # noqa: E402

if dev == "cuda":
    import cupy as xp
    import cupyx.scipy.linalg as linalg
    from cupyx.scipy import fft, signal

    solver = xp.linalg
    checked = {}
    b = ops.Bench(xp.asarray, lambda y: xp.cuda.get_current_stream().synchronize(), xp.asnumpy)
    print("CuPy", xp.__version__, xp.cuda.runtime.getDeviceProperties(0)["name"].decode(), file=sys.stderr)
else:
    import scipy
    import scipy.linalg as linalg
    from scipy import fft, signal

    xp, solver = np, linalg
    checked = {"check_finite": False}
    fft.set_global_backend("scipy")
    b = ops.Bench(np.asarray, lambda y: None)
    print("SciPy", scipy.__version__, "NumPy", np.__version__, file=sys.stderr)


def run(name, f, *args, view=None):
    def prepare(f, args):
        return f if view is None or b.checks is None else lambda *a: view(f(*a))

    old, b.failed = b.failed, lambda name, e: print(f"{name}\tno existe", flush=True) if isinstance(e, NotImplementedError) else old(name, e)
    b.run(name, f, *args, prepare=prepare)
    b.failed = old


def products():
    if not b.family("matmul", "einsum"):
        return
    o = ops.products()
    for n, (p, q) in o.square.items():
        run(f"matmul {n}", xp.matmul, p, q)
        if n < 4096 and dev == "cuda":
            run(f"matmul f16 {n}", xp.matmul, *(v.map(lambda v: v.astype(np.float16)) for v in (p, q)))
    b.clear()
    run("matmul linear 16x1024, 1024 to 4096", xp.matmul, o.x, o.w)
    if dev == "cuda":
        run("matmul f16 linear 16x1024, 1024 to 4096", xp.matmul, *(v.map(lambda v: v.astype(np.float16)) for v in (o.x, o.w)))
    run("matmul matrix by vector 4096", xp.matmul, o.p, o.v)
    run("matmul batch 4096 of 64", xp.matmul, *o.batch)
    run("matmul scores 8x16 heads, 1024", xp.matmul, o.q, o.kt)
    b.clear()
    run("matmul dot 16.8M", xp.dot, o.a, o.c)
    b.clear()
    o = ops.tensors()
    for e, t in {"bij,bjk->bik": (o.x, o.y), "bij,bij->b": (o.x, o.y), "bii->b": (o.x,), "bqhd,bkhd->bhqk": (o.q, o.k), "i,j->ij": (o.u, o.v)}.items():
        run(f"einsum {e}", lambda *t, e=e: xp.einsum(e, *t, optimize=True), *t)
    run("matmul vector by matrix 4096", xp.matmul, o.row, o.square)
    run("matmul thin 4096x32x4096", xp.matmul, o.thin, o.flat)
    run("matmul long inner 32x65536x32", xp.matmul, o.long, o.tall)
    run("matmul i32 1024", xp.matmul, o.whole, o.whole)
    b.clear()


def cholesky(a):
    return xp.linalg.cholesky(a) if dev == "cuda" else linalg.cholesky(a, lower=True, **checked)


def qr(a):
    return xp.linalg.qr(a)[0] if dev == "cuda" else linalg.qr(a, mode="economic", **checked)[0]


def systems():
    if not b.family("linalg"):
        return
    lu = lambda a: linalg.lu(a, **checked)[2]
    svd = lambda a: solver.svd(a, full_matrices=False, **checked)[1]
    det = (lambda a: xp.linalg.det(a)) if dev == "cuda" else lambda a: linalg.det(a, **checked)
    o = ops.images()
    run("linalg cholesky 1024", cholesky, o.spd)
    run("linalg solve 1024", lambda a, v: solver.solve(a, v, **checked), o.spd, o.v)
    run("linalg lu 1024", lu, o.a)
    run("linalg qr 1024", qr, o.a)
    run("linalg svd 512", svd, o.small)
    b.clear()
    for n in (64, 512, 1024, 2048, 4096):
        size = "256x64" if n == 64 else str(n)
        a, v, spd, near = ops.systems(n)
        if n != 1024:
            run(f"linalg cholesky {size}", cholesky, spd)
            run(f"linalg solve {size}", lambda a, v: solver.solve(a, v, **checked), spd, v)
        run(f"linalg inverse {size}", lambda a: solver.inv(a, **checked), spd)
        run(f"linalg det {size}", det, near)
        if n == 64 and dev == "cuda":
            b.missing("linalg lu 256x64")  # one matrix at a time
        elif n != 1024:
            run(f"linalg lu {size}", lu, a)
        if n != 1024:
            run(f"linalg qr {size}", qr, a)
        if n != 512:
            run(f"linalg svd {size}", svd, a)
        b.clear()
    o = ops.tensors()
    run("linalg cholesky 256 of 32", cholesky, o.spd)
    run("linalg solve 256 of 32", lambda a, v: solver.solve(a, v, **checked), o.spd, o.b)
    run("linalg det 256 of 32", det, o.a)
    run("linalg qr 256 of 32", qr, o.a)
    run("linalg svd 256 of 32", svd, o.a)
    run("linalg trace", lambda x: xp.trace(x, axis1=-2, axis2=-1), o.big)
    run("linalg cross 4M", xp.cross, o.p, o.p2)
    b.clear()


def transforms():
    if not b.family("fft"):
        return
    o, threads = ops.images(), {} if dev == "cuda" else {"workers": 10}
    # Both divide by the sum of the window.
    stft = lambda x, w: signal.stft(x, window=w, nperseg=400, noverlap=240, boundary=None, padded=False)[2] * 200
    run("fft STFT 8x30 s", stft, o.audio, o.window, view=lambda y: y.swapaxes(1, 2))
    whole = lambda f: lambda x: f(x, **threads)
    run("fft complex 4096x1024", whole(fft.fft), o.z)
    b.clear()
    o = ops.transforms()
    run("fft inverse 4096x1024", whole(fft.ifft), o.z)
    run("fft real 4096x1024", whole(fft.rfft), o.x)
    run("fft real inverse 4096x1024", whole(fft.irfft), o.half)
    run("fft complex 1024x1000", whole(fft.fft), o.thousand)
    run("fft complex prime 64x1021", whole(fft.fft), o.prime)
    run("fft complex 1M points", whole(fft.fft), o.long)
    istft = lambda z, w: signal.istft(z / 200, window=w, nperseg=400, noverlap=240)[1]
    run("fft inverse STFT 8x30 s", istft, o.spectrum, o.window)
    b.clear()


def ordered():
    if not b.family("sort", "scan", "reduce median"):
        return
    o = ops.basic()
    run("scan cumsum last axis", lambda x: xp.cumsum(x, -1), o.x)
    run("scan cumsum 16.8M", xp.cumsum, o.line)
    run("sort sort last axis", xp.sort, o.x)
    run("sort sort 4M", xp.sort, o.flat)
    b.clear()
    o = ops.reductions()
    run("reduce median last axis", lambda x: xp.quantile(x, 0.5, -1, method="lower"), o.x)
    run("scan cumsum middle axis", lambda x: xp.cumsum(x, 1), o.x)
    run("scan cumprod last axis", lambda x: xp.cumprod(x, -1), o.near)
    run("sort argsort last axis", xp.argsort, o.x)
    run("sort sort descending middle axis", lambda x: xp.flip(xp.sort(x, 1), 1).copy(), o.x)
    run("sort unique 4M", lambda x: xp.unique(x, return_inverse=True, return_counts=True)[0], o.whole)
    # `partition` leaves the largest without order.
    b.missing("sort topk 50", "sort topk 5", "scan cummax last axis", "scan cummin first axis", "scan logcumsumexp last axis")
    b.clear()


def changed(f):
    """On a copy, since these write where they read."""
    def g(x, *more):
        x = x.copy()
        f(x, *more)
        return x
    return g


def indices():
    if not b.family("index"):
        return
    o = ops.basic()
    where = lambda x, at: (xp.arange(16)[:, None, None], at, xp.arange(1024))
    gather = lambda x, at: xp.take_along_axis(x, at, 1)
    add = changed(lambda x, at, y: xp.add.at(x, where(x, at), y))
    amax = changed(lambda x, at, y: xp.maximum.at(x, where(x, at), y))
    put = changed(lambda x, at, y: x.__setitem__(where(x, at), y))
    run("index gather", gather, o.x, o.at)
    run("index scatter_add", add, o.x, o.at, o.y)
    run("index scatter amax", amax, o.x, o.at, o.y)
    run("index embedding", lambda t, i: t[i], o.table, o.tokens)
    run("index nonzero", lambda m: xp.nonzero(m)[0], o.mask)
    b.clear()
    o = ops.indices()
    x, y, few = o.x, o.y, o.few
    run("index select middle axis", lambda x, i: xp.take(x, i, 1), x, few)
    run("index select last axis", lambda x, i: xp.take(x, i, 2), x, few)
    run("index copy middle axis", changed(lambda x, i, h: x.__setitem__((slice(None), i), h)), x, few, o.half)
    run("index add middle axis", changed(lambda x, i, h: xp.add.at(x, (slice(None), i), h)), x, few, o.half)
    run("index scatter replace", put, x, o.at, y)
    run("index gather random", gather, x, o.any)
    run("index scatter_add random", add, x, o.any, y)
    run("index scatter amax random", amax, x, o.any, y)
    run("index scatter replace random", put, x, o.any, y)
    run("index mask_select", lambda x, m: x[m], x, o.mask)
    run("index mask_scatter", changed(lambda x, m, v: xp.place(x, m, v)), x, o.mask, o.source)
    run("index gather_nd", lambda x, i, j: x[i, j], x, o.i, o.j)
    b.missing("index one_hot")
    run("index slice step 2", lambda x: x[:, ::2, ::2].copy(), x)
    run("index slice_assign", changed(lambda x, p: x.__setitem__((slice(None), slice(256, 768), slice(256, 768)), p)), x, o.part)
    b.clear()


def random():
    if not b.family("random"):
        return
    r = xp.random.default_rng(1)
    run("random normal", lambda: r.standard_normal(BIG, xp.float32))
    run("random uniform", lambda: r.random(BIG, xp.float32))
    run("random bernoulli", lambda: (r.random(BIG, xp.float32) < 0.5).astype(xp.float32))
    b.missing("random dropout", "random categorical 4096x1024")


for part in (products, systems, transforms) + ((ordered, indices, random) if dev == "cuda" else ()):
    part()
