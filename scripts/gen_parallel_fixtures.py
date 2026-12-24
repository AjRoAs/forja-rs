"""Collective operations and distributed training of PyTorch, for tests/parallel.rs.

    python scripts/gen_parallel_fixtures.py

Needs torch (the CPU wheel is enough), numpy and safetensors. Every value comes from
`torch.distributed` over gloo with 4 processes, except the gradients of the collectives, which are
those of the same operation written with plain tensors.
"""

import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel

SIZE = 4
OUT = Path(__file__).parent.parent / "tests/data/torch_parallel.safetensors"


def member(rank):
    return torch.randn(4, 8, 3, generator=torch.Generator().manual_seed(100 + rank))


def model():
    torch.manual_seed(7)
    return torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))


def data():
    g = torch.Generator().manual_seed(11)
    return torch.randn(5, 16, 6, generator=g), torch.randn(5, 16, 3, generator=g)


def train(net, x, y):
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    losses = []
    for a, b in zip(x, y):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(net(a), b)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses)


def work(rank, folder):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29517")
    dist.init_process_group("gloo", rank=rank, world_size=SIZE)
    x = member(rank)
    out = {"in": x}
    out["all_reduce"] = x.clone()
    dist.all_reduce(out["all_reduce"])
    parts = [torch.empty_like(x) for _ in range(SIZE)]
    dist.all_gather(parts, x)
    out["all_gather"] = torch.cat(parts, 1)
    out["broadcast"] = x.clone()
    dist.broadcast(out["broadcast"], 2)
    pieces = [p.contiguous() for p in x.chunk(SIZE, 1)]
    got = [torch.empty_like(p) for p in pieces]
    dist.all_to_all(got, pieces)
    out["all_to_all"] = torch.cat(got, 0)
    out["reduce_scatter"] = torch.empty_like(pieces[0])
    dist.reduce_scatter(out["reduce_scatter"], pieces)

    net = DistributedDataParallel(model())
    a, b = data()
    own = slice(rank * 4, rank * 4 + 4)
    train(net, a[:, own], b[:, own])
    out |= {f"ddp.{k}": v for k, v in net.module.state_dict().items()}
    save_file({k: v.contiguous().clone() for k, v in out.items()}, f"{folder}/{rank}")
    dist.destroy_process_group()


def gradients():
    """Of the sum of every result times fixed weights, for the inputs of the 4 members."""
    n = SIZE
    operations = {
        "all_reduce": lambda x: [sum(x)] * n,
        "all_gather": lambda x: [torch.cat(x, 1)] * n,
        "broadcast": lambda x: [x[2]] * n,
        "all_to_all": lambda x: [torch.cat([p.chunk(n, 1)[i] for p in x], 0) for i in range(n)],
        "reduce_scatter": lambda x: list(sum(x).chunk(n, 1)),
    }
    out = {}
    for name, f in operations.items():
        x = [member(r).requires_grad_() for r in range(n)]
        total = 0
        for i, y in enumerate(f(x)):
            w = torch.randn(y.shape, generator=torch.Generator().manual_seed(200 + i))
            out[f"{name}.weights.{i}"] = w
            total = total + (y * w).sum()
        for i, g in enumerate(torch.autograd.grad(total, x, allow_unused=True)):
            out[f"{name}.grad.{i}"] = torch.zeros_like(x[i]) if g is None else g
    return out


if __name__ == "__main__":
    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(work, args=(folder,), nprocs=SIZE)
        out = {f"{k}.{r}": v for r in range(SIZE) for k, v in load_file(f"{folder}/{r}").items()}
    out |= gradients()
    x, y = data()
    out |= {"x": x, "y": y} | {f"start.{k}": v for k, v in model().state_dict().items()}
    whole = model()
    out["whole.losses"] = train(whole, x, y)
    out |= {f"whole.{k}": v for k, v in whole.state_dict().items()}
    save_file({k: v.detach().contiguous().clone() for k, v in out.items()}, OUT)
    print(OUT, len(out))
