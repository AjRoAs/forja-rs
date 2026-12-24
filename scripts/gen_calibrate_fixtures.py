"""Writes tests/data/calibrate_gptq.safetensors or calibrate_awq.safetensors: small layers quantized with
calibration data by the reference libraries.

Usage: python scripts/gen_calibrate_fixtures.py gptq   (torch, gptqmodel and safetensors)
       python scripts/gen_calibrate_fixtures.py awq    (torch 2.6, transformers 4.51.3, autoawq 0.2.9 and safetensors)

AutoAWQ needs older packages than GPTQModel, hence two environments.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

kind = sys.argv[1]
rng = np.random.default_rng(0)
N, K, M = 24, 128, 600


def normal(*shape):
    return torch.from_numpy(rng.standard_normal(shape, dtype=np.float32))


# Inputs that depend on each other and have very different sizes, as those of real layers, and one
# that is always 0.
mix = normal(40, K) * torch.exp(normal(K))
x = normal(M, 40) @ mix + 0.3 * normal(M, K)
x[:, 77] = 0
w = normal(N, K) * torch.exp(0.5 * normal(N, K // 16, 1)).expand(-1, -1, 16).reshape(N, K)
if kind == "awq":
    # A few inputs much larger than the others, where the factors help the most.
    x[:, [5, 60, 99]] *= 30
out = {"x": x, "w": w}
path = Path(__file__).parent.parent / f"tests/data/calibrate_{kind}.safetensors"


def textbook(bits, group, sym, order, damp=0.05):
    """GPTQ as in its paper, with the inverse of the damped matrix and in double precision. Scales are
    rounded to half precision, as they are stored."""
    top = 2**bits - 1
    size = K if group == -1 else group
    X, W = x.double().numpy(), w.double().numpy().copy()
    H = (x.T @ x).double().numpy()
    energy = np.diag(H).copy()
    if order == "natural":
        perm = np.arange(K)
    elif order == "energy":
        perm = np.argsort(-energy, kind="stable")
    else:
        inner = np.argsort(-energy.reshape(-1, size), axis=1, kind="stable")
        best = np.argsort(-energy.reshape(-1, size).max(1), kind="stable")
        perm = (inner + np.arange(K // size)[:, None] * size)[best].reshape(-1)
    W, H = W[:, perm], H[np.ix_(perm, perm)]
    H = H + np.eye(K) * damp * energy.mean()
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    codes, values = np.zeros((N, K), np.int32), np.zeros((N, K))
    for j in range(K):
        if j % size == 0:
            part = W[:, j:j + size]
            lo, hi = np.minimum(part.min(1), 0), np.maximum(part.max(1), 0)
            span = 2 * np.maximum(-lo, hi) if sym else hi - lo
            scale = (span / top).astype(np.float32).astype(np.float16).astype(np.float64)
            zero = np.full(N, (top + 1) / 2) if sym else np.clip(np.rint(-lo / scale), 0, top)
        q = np.clip(np.rint(W[:, j] / scale) + zero, 0, top)
        codes[:, j], values[:, j] = q, (q - zero) * scale
        error = (W[:, j] - values[:, j]) / U[j, j]
        W[:, j:] -= np.outer(error, U[j, j:])
    back = np.argsort(perm)
    E = (values[:, back] - w.double().numpy()) @ X.T
    return codes[:, back], values[:, back], (E**2).mean()


def gptq():
    from gptqmodel import QuantizeConfig
    from gptqmodel.quantization import GPTQ

    cases = [(4, 32, True, "groups"), (4, 32, False, "natural"), (4, 64, True, "energy"), (4, -1, True, "groups"),
             (8, 16, False, "groups"), (2, 64, False, "groups"), (4, 128, True, "natural")]
    for bits, group, sym, order in cases:
        name = f"{bits}.{group}.{'sym' if sym else 'asym'}.{order}"
        # A whole row is one group: its order cannot be that of groups.
        codes, values, loss = textbook(bits, group, sym, order)
        layer = torch.nn.Linear(K, N, bias=False)
        layer.weight.data = w.clone()
        config = QuantizeConfig(bits=bits, group_size=group, sym=sym, desc_act=order == "energy",
                                act_group_aware=order == "groups" and group > 0, damp_percent=0.05, offload_to_disk=False)
        g = GPTQ(layer, qcfg=config)
        g.quantizer.configure(perchannel=True)
        g.fallback = None
        g.add_batch(x[None], layer(x)[None])
        theirs = g.quantize()[0].float().cpu()
        their_loss = ((theirs - w).double() @ x.double().T).square().mean().item()
        nearest = near(bits, group, sym)
        rounded = ((nearest - w).double() @ x.double().T).square().mean().item()
        print(f"{name:22} loss: textbook {loss:.5f}, GPTQModel {their_loss:.5f}, nearest {rounded:.5f}")
        out[f"{name}.codes"] = torch.from_numpy(codes)
        out[f"{name}.values"] = torch.from_numpy(values.astype(np.float32))
        out[f"{name}.losses"] = torch.tensor([loss, their_loss, rounded], dtype=torch.float32)


def near(bits, group, sym):
    top, size = 2**bits - 1, K if group == -1 else group
    g = w.reshape(-1, size)
    lo, hi = g.amin(1, True).clamp(max=0), g.amax(1, True).clamp(min=0)
    span = 2 * torch.maximum(-lo, hi) if sym else hi - lo
    scale = (span / top).half().float()
    zero = torch.full_like(scale, (top + 1) / 2) if sym else torch.round(-lo / scale).clamp(0, top)
    return ((torch.clamp(torch.round(g / scale) + zero, 0, top) - zero) * scale).reshape(N, K)


def awq():
    from awq.quantize.quantizer import AwqQuantizer

    # Its searches only need these, not a model.
    q = AwqQuantizer.__new__(AwqQuantizer)
    q.w_bit, q.zero_point, q.duo_scaling = 4, True, True
    q.max_chunk_memory, q.n_parallel_calib_samples = 1 << 30, None

    def rounded(w):
        """Its `pseudo_quantize_tensor` with the scales in half precision, as it stores them: with inputs this
        uneven, the difference moves some losses by 6 %."""
        g = w.reshape(-1, q.group_size)
        lo, hi = g.amin(1, True), g.amax(1, True)
        scale = ((hi - lo).clamp(min=1e-5) / 15).half().float()
        zero = (-torch.round(lo / scale)).clamp(0, 15)
        return (((torch.round(g / scale) + zero).clamp(0, 15) - zero) * scale).reshape(w.shape), scale, zero

    q.pseudo_quantize_tensor = rounded
    for group in (32, 128):
        q.group_size = group
        # Two layers with the same input, and what they are for: a product of both outputs.
        block = torch.nn.Module()
        block.a, block.b = torch.nn.Linear(K, N, bias=False), torch.nn.Linear(K, N, bias=False)
        block.a.weight.data, block.b.weight.data = w.clone(), w.flip(0) * 0.5
        block.forward = lambda x: block.a(x) * block.b(x).tanh()
        # It saves the weights with `.cpu()`, which on a CPU is no copy: it would scale those it saved.
        state = block.state_dict
        block.state_dict = lambda state=state: {k: v.clone() for k, v in state().items()}
        seen = []
        original = q._compute_loss
        q._compute_loss = lambda *a: seen.append(original(*a)) or seen[-1]
        _, _, scales = q._search_best_scale(torch.nn.ModuleDict({"block": block, "prev": torch.nn.Identity()}),
                                            torch.nn.Identity(), [block.a, block.b], x[None], block)
        q._compute_loss = original
        out[f"{group}.scales"] = scales.float()
        out[f"{group}.losses"] = torch.tensor(seen)
        # Outputs in batches of 64 or 256: that many rows.
        wide = torch.cat([w, w * 1.1, -w])[:64]
        largest = q._compute_best_clip(wide.clone(), x, n_sample_token=M)
        limit = largest.expand(-1, -1, group).reshape(64, K)
        out[f"{group}.clipped"] = torch.clamp(wide, -limit, limit)
        out[f"{group}.rounded"] = q.pseudo_quantize_tensor(w)[0]
        print(group, "best of", [round(v, 5) for v in seen], "clipped", (limit < wide.abs()).sum().item())
        out["wide"] = wide


# Names of the modules are of no use here.
if kind == "awq":
    import awq.quantize.quantizer as module

    module.get_best_device = lambda: "cpu"
    module.get_op_name = lambda *a: ""
{"gptq": gptq, "awq": awq}[kind]()
save_file({k: v.contiguous().clone() for k, v in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
