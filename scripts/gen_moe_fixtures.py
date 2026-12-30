"""Writes tests/data/moe.safetensors: MoE routing, load-balancing loss, SwiGLU MoE (with optional
shared expert) and FeedForward MoE computed by PyTorch in double precision, with their gradients,
for tests/moe.rs.

Usage: python scripts/gen_moe_fixtures.py   (needs torch, transformers and safetensors)
"""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import DeepseekV3Config
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = {}


def single(x):
    """Inputs representable in f32 so f32 and f64 compute on the same numbers."""
    return x.float().double() if x.is_floating_point() else x


def r(*s):
    return single(torch.randn(*s))


def save_grad_case(prefix, inputs, outputs):
    """Stores inputs, outputs, random weights w_i, and gradients of sum_i (y_i * w_i)."""
    ws = [r(*y.shape) for y in outputs]
    loss = sum((y * w).sum() for y, w in zip(outputs, ws))
    loss.backward()
    for name, t in inputs.items():
        out[f"{prefix}.{name}"] = t.detach().contiguous()
        g = t.grad if t.grad is not None else torch.zeros_like(t)
        out[f"{prefix}.{name}.grad"] = g.contiguous()
    for i, (y, w) in enumerate(zip(outputs, ws)):
        suffix = "" if i == 0 else f"{i}"
        out[f"{prefix}.y{suffix}"] = y.detach().contiguous()
        out[f"{prefix}.w{suffix}"] = w.contiguous()


# 1. Routing with and without renormalization + auxiliary load-balancing loss.
for name, normalize in [("route_norm", True), ("route_raw", False)]:
    # Well-separated logits so top-k indices never tie between f32 and f64.
    logits = single(torch.randn(6, 4) * 2.0).clone().requires_grad_()
    probs = torch.softmax(logits, dim=-1)
    weights, indices = torch.topk(probs, 2, dim=-1)
    if normalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    one_hot = F.one_hot(indices, num_classes=4).to(logits.dtype)
    f = one_hot.mean(dim=(0, 1))
    p = probs.mean(dim=0)
    aux = (4.0 * (f * p).sum()).reshape(1)
    out[f"{name}.indices"] = indices.to(torch.int32).contiguous()
    save_grad_case(name, {"logits": logits}, [weights, aux])


# 2. SwiGLU MoE with 4 experts, top_k=2, normalize=True, plus a shared expert.
def swiglu(x, gate_w, up_w, down_w):
    return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)


B, T, H, I, E, K = 2, 3, 8, 12, 4, 2
x = r(B, T, H).clone().requires_grad_()
gate_w = (r(E, H) * 0.8).clone().requires_grad_()
params = {"x": x, "gate.weight": gate_w}
experts = []
for e in range(E):
    gw = (r(I, H) * 0.3).clone().requires_grad_()
    uw = (r(I, H) * 0.3).clone().requires_grad_()
    dw = (r(H, I) * 0.3).clone().requires_grad_()
    params[f"experts.{e}.gate_proj.weight"] = gw
    params[f"experts.{e}.up_proj.weight"] = uw
    params[f"experts.{e}.down_proj.weight"] = dw
    experts.append((gw, uw, dw))
sgw = (r(I, H) * 0.3).clone().requires_grad_()
suw = (r(I, H) * 0.3).clone().requires_grad_()
sdw = (r(H, I) * 0.3).clone().requires_grad_()
params["shared_expert.gate_proj.weight"] = sgw
params["shared_expert.up_proj.weight"] = suw
params["shared_expert.down_proj.weight"] = sdw

flat = x.reshape(B * T, H)
logits = F.linear(flat, gate_w)
probs = torch.softmax(logits, dim=-1)
weights, indices = torch.topk(probs, K, dim=-1)
weights = weights / weights.sum(dim=-1, keepdim=True)
y = torch.zeros_like(flat)
for e, (gw, uw, dw) in enumerate(experts):
    mask = indices == e
    tok, slot = torch.where(mask)
    if tok.numel() > 0:
        ye = swiglu(flat[tok], gw, uw, dw) * weights[tok, slot].unsqueeze(-1)
        y = y.index_add(0, tok, ye)
y = y + swiglu(flat, sgw, suw, sdw)
y = y.reshape(B, T, H)
out["moe_swiglu.indices"] = indices.to(torch.int32).contiguous()
save_grad_case("moe_swiglu", params, [y])


# 3. FeedForward MoE (top_k=1, normalize=False, GELU, with biases, 1 unvisited expert).
H2, I2, E2 = 6, 10, 3
x2 = r(5, H2).clone().requires_grad_()
gate_w2 = (r(E2, H2) * 0.8).clone().requires_grad_()
# Bias expert 2 very negatively so it receives 0 tokens: tests empty-expert handling.
gate_b2 = single(torch.tensor([0.5, 0.5, -50.0])).clone().requires_grad_()
params2 = {"x": x2, "gate.weight": gate_w2, "gate.bias": gate_b2}
experts2 = []
for e in range(E2):
    w1 = (r(I2, H2) * 0.3).clone().requires_grad_()
    b1 = (r(I2) * 0.1).clone().requires_grad_()
    w2 = (r(H2, I2) * 0.3).clone().requires_grad_()
    b2 = (r(H2) * 0.1).clone().requires_grad_()
    params2[f"experts.{e}.linear1.weight"] = w1
    params2[f"experts.{e}.linear1.bias"] = b1
    params2[f"experts.{e}.linear2.weight"] = w2
    params2[f"experts.{e}.linear2.bias"] = b2
    experts2.append((w1, b1, w2, b2))

logits2 = F.linear(x2, gate_w2, gate_b2)
probs2 = torch.softmax(logits2, dim=-1)
weights2, indices2 = torch.topk(probs2, 1, dim=-1)
y2 = torch.zeros_like(x2)
for e, (w1, b1, w2, b2) in enumerate(experts2):
    tok, slot = torch.where(indices2 == e)
    if tok.numel() > 0:
        ye = F.linear(F.gelu(F.linear(x2[tok], w1, b1)), w2, b2) * weights2[tok, slot].unsqueeze(-1)
        y2 = y2.index_add(0, tok, ye)
out["moe_ffn.indices"] = indices2.to(torch.int32).contiguous()
save_grad_case("moe_ffn", params2, [y2])

# 4. The router of DeepSeek V3 and GLM-4.5 in transformers, which computes in single precision.
torch.set_default_dtype(torch.float32)
x4 = (torch.randn(40, 12) * 2).contiguous()
bias = torch.randn(12) * 0.3
out["sigmoid.logits"], out["sigmoid.bias"] = x4, bias
for name, with_bias, groups, open_groups, normalize, scale in [
    ("plain", False, 1, 1, True, 1.0), ("biased", True, 1, 1, False, 2.5), ("grouped", True, 4, 2, True, 2.5)
]:
    config = DeepseekV3Config(hidden_size=12, num_local_experts=12, num_experts_per_tok=4, n_group=groups,
                              topk_group=open_groups, norm_topk_prob=normalize, routed_scaling_factor=scale)
    router = DeepseekV3TopkRouter(config)
    router.weight.data = torch.eye(12)
    if with_bias:
        router.e_score_correction_bias.data = bias
    x = x4.clone().requires_grad_()
    _, weights, indices = router(x)
    # It does not sort them.
    indices, order = indices.sort(-1)
    weights = weights.gather(1, order)
    w = torch.randn(40, 4)
    (weights * w).sum().backward()
    out |= {f"sigmoid.{name}.indices": indices.int().contiguous(), f"sigmoid.{name}.weights": weights.detach().contiguous(),
            f"sigmoid.{name}.w": w, f"sigmoid.{name}.grad": x.grad.contiguous()}

dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "tests/data/moe.safetensors"
save_file(out, str(dest))
print("written", len(out), "tensors to", dest)
