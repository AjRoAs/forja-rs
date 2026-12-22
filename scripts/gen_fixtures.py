"""Writes tests/data/torch.safetensors: inputs, outputs and gradients computed by PyTorch.

Usage: python scripts/gen_fixtures.py   (needs torch and safetensors)
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(0)
out = {}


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
        out[f"{name}.g{i}"] = x.grad.contiguous()


r = torch.randn
pos = lambda *s: torch.rand(*s) + 0.1

for n, f in dict(neg=torch.neg, exp=torch.exp, abs=torch.abs, tanh=torch.tanh, sigmoid=torch.sigmoid, relu=torch.relu,
                 gelu=lambda x: F.gelu(x, approximate="tanh")).items():
    case(n, f, r(5, 7) * 3)
case("tanh_large", torch.tanh, torch.tensor([-200.0, -30.0, 0.0, 30.0, 200.0]))
case("ln", torch.log, pos(5, 7))
case("sqrt", torch.sqrt, pos(5, 7))
case("powf", lambda x: x**1.7, pos(5, 7))
case("add_bc", torch.add, r(3, 1, 4), r(2, 1))
case("sub_bc", torch.sub, r(1), r(2, 3, 4))
case("mul_bc", torch.mul, r(2, 3, 4), r(3, 1))
case("div_bc", torch.div, r(4, 1, 3), pos(5, 3))
case("add_big", torch.add, r(190, 200), r(200))
case("permute", lambda x: x.permute(2, 0, 3, 1), r(2, 3, 4, 5))
case("narrow", lambda x: x.narrow(1, 2, 3), r(3, 7, 2))
case("pad", lambda x: F.pad(x, (1, 2, 0, 3)), r(2, 3, 4))
case("cat", lambda a, b: torch.cat([a, b], 1), r(2, 3, 4), r(2, 5, 4))
case("expand", lambda x: x.expand(4, 3, 5), r(3, 1))
case("sum_mid", lambda x: x.sum(1, keepdim=True), r(3, 150, 4))
case("sum_first", lambda x: x.sum(0, keepdim=True), r(150, 300))
case("mean", lambda x: x.mean(), r(200, 190))
case("max_last", lambda x: x.amax(-1, keepdim=True), r(6, 130))
case("max_ties", lambda x: x.amax(1, keepdim=True), torch.tensor([[1.0, 3.0, 3.0], [2.0, 2.0, 2.0]]))
case("softmax", lambda x: x.softmax(-1), r(4, 9) * 5)
case("log_softmax", lambda x: x.log_softmax(1), r(4, 9, 3) * 5)
case("matmul", torch.matmul, r(130, 90), r(90, 77))
case("matmul_shared", torch.matmul, r(3, 2, 5, 6), r(6, 7))
case("matmul_batch", torch.matmul, r(5, 33, 17), r(5, 17, 9))
case("matmul_bc", torch.matmul, r(4, 1, 5, 6), r(3, 6, 2))
case("matmul_one", torch.matmul, r(1, 6), r(6, 1))
case("conv", lambda x, w: F.conv2d(x, w), r(2, 3, 9, 8), r(4, 3, 3, 2))
case("conv_s2p1", lambda x, w: F.conv2d(x, w, stride=2, padding=1), r(2, 3, 10, 11), r(5, 3, 3, 3))
case("conv_s3", lambda x, w: F.conv2d(x, w, stride=3), r(1, 2, 12, 11), r(3, 2, 2, 2))
case("pool", lambda x: F.max_pool2d(x, 2, 2), r(2, 3, 9, 8))
case("pool_overlap", lambda x: F.max_pool2d(x, 3, 2), r(2, 3, 9, 11))
idx = torch.tensor([4, 0, 4, 2, 4, 1])
case("select", lambda x: x[idx], r(6, 5))
case("layer_norm", lambda x, w, b: F.layer_norm(x, (8,), w, b), r(3, 4, 8), r(8), r(8))
target = torch.tensor([2, 0, 6, 3])
case("cross_entropy", lambda x: F.cross_entropy(x, target), r(4, 7) * 3)
case("mse", lambda a: F.mse_loss(a, torch.ones(4, 5)), r(4, 5))


class Block(torch.nn.Module):
    """The model of nn::TransformerBlock, with PyTorch layers."""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.norm1, self.norm2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.attn = torch.nn.ModuleDict(dict(qkv=torch.nn.Linear(d, 3 * d), out=torch.nn.Linear(d, d)))
        self.fc1, self.fc2 = torch.nn.Linear(d, 4 * d), torch.nn.Linear(4 * d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (p.view(b, t, self.h, -1).transpose(1, 2) for p in self.attn["qkv"](self.norm1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        x = x + self.attn["out"](y)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


for name, make in dict(
    adamw=lambda p: torch.optim.AdamW(p, lr=0.01, weight_decay=0.1),
    sgd=lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9),
).items():
    block = Block(16, 4)
    x, y = r(2, 6, 16), r(2, 6, 16)
    out[f"{name}.x"], out[f"{name}.y"] = x, y
    out |= {f"{name}.init.{n}": p.detach().clone() for n, p in block.named_parameters()}
    out[f"{name}.forward"] = block(x).detach()
    opt = make(block.parameters())
    losses = []
    for _ in range(8):
        opt.zero_grad()
        loss = F.mse_loss(block(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    out[f"{name}.losses"] = torch.tensor(losses)
    out |= {f"{name}.final.{n}": p.detach().clone() for n, p in block.named_parameters()}

path = Path(__file__).parent.parent / "tests/data/torch.safetensors"
save_file({k: v.contiguous() for k, v in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
