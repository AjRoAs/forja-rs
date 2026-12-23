"""PyTorch's side of `examples/bench -- --linalg`: best of 7 after two warm-up runs, in milliseconds.

Usage: python scripts/bench_linalg.py [cpu|cuda]...
"""
import sys
import time

import torch

la = torch.linalg


def timed(f):
    def run():
        start = time.perf_counter()
        f().flatten()[0].item()
        return (time.perf_counter() - start) * 1e3

    run(), run()
    return min(run() for _ in range(7))


for device in sys.argv[1:] or ["cpu"]:
    torch.manual_seed(0)
    print(f"PyTorch {torch.__version__} on {device}, {torch.get_num_threads()} threads")
    for batch, n in [(10_000, 4), (256, 64), (1, 512), (1, 1024), (1, 2048), (1, 4096)]:
        a = torch.randn(batch, n, n, device=device)
        spd = a @ a.mT + n * torch.eye(n, device=device)
        b = torch.randn(batch, n, 1, device=device)
        line = f"  {batch} of {n}x{n}:"
        ops = dict(lu=lambda: la.lu(a)[2], cholesky=lambda: la.cholesky(spd), solve=lambda: la.solve(spd, b), det=lambda: la.det(spd))
        if batch * n**3 <= 2**33:
            ops["qr"] = lambda: la.qr(a)[0]
        if batch * n**3 <= 2**30:
            ops["svd"] = lambda: la.svd(a, full_matrices=False)[1]
        for name, f in ops.items():
            line += f" {name} {timed(f):.2f}"
        print(line, "ms", flush=True)
