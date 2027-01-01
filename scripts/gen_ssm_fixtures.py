"""Writes tests/data/ssm.safetensors: Mamba selective scan, Mamba block, RWKV WKV, RWKV block, the Mamba-2 mixer of
transformers and two RWKV-v7 blocks computed by PyTorch in double precision, with their gradients, for tests/ssm.rs.

Usage: python scripts/gen_ssm_fixtures.py   (needs torch, transformers and safetensors)
"""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Mamba2Config
from transformers.models.mamba2.modeling_mamba2 import Mamba2Mixer

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = {}


def single(x):
    return x.float().double() if x.is_floating_point() else x


def r(*s):
    return single(torch.randn(*s))


def save_grad_case(prefix, inputs, outputs):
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
        out[f"{prefix}.dy{suffix}"] = w.contiguous()


# 1. Mamba selective scan (sequential reference) with shared B/C [B, L, N], D, Z and initial state.
def selective_scan_ref(u, delta, a, b, c, d=None, z=None, state=None):
    B, L, D = u.shape
    N = a.shape[-1]
    h = state.clone() if state is not None else torch.zeros(B, D, N, dtype=u.dtype)
    ys = []
    for t in range(L):
        da = torch.exp(delta[:, t, :, None] * a[None, :, :])
        bt = b[:, t, None, :] if b.ndim == 3 else b[:, t, :, :]
        ct = c[:, t, None, :] if c.ndim == 3 else c[:, t, :, :]
        h = da * h + delta[:, t, :, None] * bt * u[:, t, :, None]
        ys.append((h * ct).sum(dim=-1))
    y = torch.stack(ys, dim=1)
    if d is not None:
        y = y + u * d
    if z is not None:
        y = y * F.silu(z)
    return y, h


u = r(2, 9, 4).clone().requires_grad_()
delta = F.softplus(r(2, 9, 4) - 1.0).detach().float().double().requires_grad_()
a = (-torch.exp(r(4, 5) * 0.5)).detach().float().double().requires_grad_()
b = (r(2, 9, 5) * 0.5).clone().requires_grad_()
c = (r(2, 9, 5) * 0.5).clone().requires_grad_()
d = r(4).clone().requires_grad_()
z = r(2, 9, 4).clone().requires_grad_()
h0 = (r(2, 4, 5) * 0.5).clone().requires_grad_()
y, h_last = selective_scan_ref(u, delta, a, b, c, d=d, z=z, state=h0)
save_grad_case(
    "scan_full",
    {"u": u, "delta": delta, "a": a, "b": b, "c": c, "d": d, "z": z, "state": h0},
    [y, h_last],
)

# Selective scan with per-channel B/C [B, L, D, N], no d, no z, no initial state.
u2 = r(2, 5, 3).clone().requires_grad_()
delta2 = F.softplus(r(2, 5, 3) - 1.0).detach().float().double().requires_grad_()
a2 = (-torch.exp(r(3, 4) * 0.5)).detach().float().double().requires_grad_()
b2 = (r(2, 5, 3, 4) * 0.5).clone().requires_grad_()
c2 = (r(2, 5, 3, 4) * 0.5).clone().requires_grad_()
y2, h2 = selective_scan_ref(u2, delta2, a2, b2, c2)
save_grad_case(
    "scan_4d",
    {"u": u2, "delta": delta2, "a": a2, "b": b2, "c": c2},
    [y2, h2],
)


# 2. Full Mamba block (size=8, state=4, conv=3, expand=2, dt_rank=2).
size, state, conv_k, expand, dt_rank = 8, 4, 3, 2, 2
inner = size * expand
mx = r(2, 6, size).clone().requires_grad_()
in_w = (r(2 * inner, size) * 0.3).clone().requires_grad_()
conv_w = (r(inner, 1, conv_k) * 0.3).clone().requires_grad_()
conv_b = (r(inner) * 0.1).clone().requires_grad_()
x_proj_w = (r(dt_rank + 2 * state, inner) * 0.3).clone().requires_grad_()
dt_w = (r(inner, dt_rank) * 0.3).clone().requires_grad_()
dt_b = (r(inner) * 0.1 - 1.0).clone().requires_grad_()
a_log = (r(inner, state) * 0.3).clone().requires_grad_()
m_d = r(inner).clone().requires_grad_()
out_w = (r(size, inner) * 0.3).clone().requires_grad_()

xz = F.linear(mx, in_w)
x_part, z_part = xz.split(inner, dim=-1)
x_conv = F.conv1d(x_part.transpose(1, 2), conv_w, conv_b, padding=conv_k - 1, groups=inner)[..., :6].transpose(1, 2)
x_act = F.silu(x_conv)
dbl = F.linear(x_act, x_proj_w)
dt_raw, mb, mc = dbl.split([dt_rank, state, state], dim=-1)
mdt = F.softplus(F.linear(dt_raw, dt_w, dt_b))
my, _ = selective_scan_ref(x_act, mdt, -torch.exp(a_log), mb, mc, d=m_d, z=z_part)
my = F.linear(my, out_w)
save_grad_case(
    "mamba",
    {
        "x": mx,
        "in_proj.weight": in_w,
        "conv1d.weight": conv_w,
        "conv1d.bias": conv_b,
        "x_proj.weight": x_proj_w,
        "dt_proj.weight": dt_w,
        "dt_proj.bias": dt_b,
        "a_log": a_log,
        "d": m_d,
        "out_proj.weight": out_w,
    },
    [my],
)


# 3. RWKV multi-head WKV (v5/v6 linear matrix state recurrence).
def wkv_ref(r_, k_, v_, w_, u_=None, state=None):
    B, L, H, K = k_.shape
    V = v_.shape[-1]
    s = state.clone() if state is not None else torch.zeros(B, H, K, V, dtype=k_.dtype)
    ys = []
    for t in range(L):
        kv = k_[:, t, :, :, None] * v_[:, t, :, None, :]
        eff = s + u_[None, :, :, None] * kv if u_ is not None else s
        yt = (r_[:, t, :, :, None] * eff).sum(dim=-2)
        ys.append(yt)
        wt = w_[:, t, :, :, None] if w_.ndim == 4 else w_[None, :, :, None]
        s = wt * s + kv
    return torch.stack(ys, dim=1), s


wr = (r(2, 7, 3, 4) * 0.5).clone().requires_grad_()
wk = (r(2, 7, 3, 4) * 0.5).clone().requires_grad_()
wv = (r(2, 7, 3, 5) * 0.5).clone().requires_grad_()
ww = torch.exp(-torch.exp(r(2, 7, 3, 4) * 0.5 - 0.5)).detach().float().double().requires_grad_()
wu = (r(3, 4) * 0.3).clone().requires_grad_()
ws0 = (r(2, 3, 4, 5) * 0.3).clone().requires_grad_()
wy, ws_last = wkv_ref(wr, wk, wv, ww, u_=wu, state=ws0)
save_grad_case(
    "wkv_full",
    {"r": wr, "k": wk, "v": wv, "w": ww, "u": wu, "state": ws0},
    [wy, ws_last],
)

# Static decay w [H, K], no u, no state.
wr2 = (r(2, 5, 2, 4) * 0.5).clone().requires_grad_()
wk2 = (r(2, 5, 2, 4) * 0.5).clone().requires_grad_()
wv2 = (r(2, 5, 2, 4) * 0.5).clone().requires_grad_()
ww2 = torch.exp(-torch.exp(r(2, 4) * 0.5 - 0.5)).detach().float().double().requires_grad_()
wy2, ws2 = wkv_ref(wr2, wk2, wv2, ww2)
save_grad_case(
    "wkv_static",
    {"r": wr2, "k": wk2, "v": wv2, "w": ww2},
    [wy2, ws2],
)


# 4. RWKV block (TimeMix + ChannelMix with LayerNorm residuals, size=8, heads=2, head_dim=4, ffn=12).
def token_shift(x):
    zeros = torch.zeros_like(x[:, :1, :])
    return torch.cat([zeros, x[:, :-1, :]], dim=1)


def lerp(a, b, t):
    return a + (b - a) * t


rsz, rheads, rffn = 8, 2, 12
rhdim = rsz // rheads
rx = r(2, 6, rsz).clone().requires_grad_()
rp = {"x": rx}


def param(name, shape, scale=0.3, offset=0.0):
    t = (r(*shape) * scale + offset).clone().requires_grad_()
    rp[name] = t
    return t


# LayerNorms
ln1_w = param("ln1.weight", (rsz,), 0.2, 1.0)
ln1_b = param("ln1.bias", (rsz,), 0.1)
ln2_w = param("ln2.weight", (rsz,), 0.2, 1.0)
ln2_b = param("ln2.bias", (rsz,), 0.1)

# TimeMix
tm_r = param("time_mix.time_maa_r", (rsz,), 0.2, 0.5)
tm_k = param("time_mix.time_maa_k", (rsz,), 0.2, 0.5)
tm_v = param("time_mix.time_maa_v", (rsz,), 0.2, 0.5)
tm_w = param("time_mix.time_maa_w", (rsz,), 0.2, 0.5)
tm_g = param("time_mix.time_maa_g", (rsz,), 0.2, 0.5)
t_decay = param("time_mix.time_decay", (rheads, rhdim), 0.3, -1.0)
t_first = param("time_mix.time_first", (rheads, rhdim), 0.3)
r_w = param("time_mix.receptance.weight", (rsz, rsz))
k_w = param("time_mix.key.weight", (rsz, rsz))
v_w = param("time_mix.value.weight", (rsz, rsz))
w_w = param("time_mix.decay.weight", (rsz, rsz))
g_w = param("time_mix.gate.weight", (rsz, rsz))
gn_w = param("time_mix.ln_x.weight", (rsz,), 0.2, 1.0)
gn_b = param("time_mix.ln_x.bias", (rsz,), 0.1)
o_w = param("time_mix.output.weight", (rsz, rsz))

# ChannelMix
cm_k = param("channel_mix.time_maa_k", (rsz,), 0.2, 0.5)
cm_r = param("channel_mix.time_maa_r", (rsz,), 0.2, 0.5)
cm_kw = param("channel_mix.key.weight", (rffn, rsz))
cm_vw = param("channel_mix.value.weight", (rsz, rffn))
cm_rw = param("channel_mix.receptance.weight", (rsz, rsz))

# Forward TimeMix
eps = float(torch.tensor(1e-5, dtype=torch.float32).item())
x1 = F.layer_norm(rx, (rsz,), ln1_w, ln1_b, eps=eps)
xx1 = token_shift(x1)
xr = lerp(x1, xx1, tm_r)
xk = lerp(x1, xx1, tm_k)
xv = lerp(x1, xx1, tm_v)
xw = lerp(x1, xx1, tm_w)
xg = lerp(x1, xx1, tm_g)
rr = F.linear(xr, r_w).reshape(2, 6, rheads, rhdim)
rk = F.linear(xk, k_w).reshape(2, 6, rheads, rhdim)
rv = F.linear(xv, v_w).reshape(2, 6, rheads, rhdim)
rw = torch.exp(-torch.exp(t_decay[None, None, :, :] + F.linear(xw, w_w).reshape(2, 6, rheads, rhdim)))
rg = F.silu(F.linear(xg, g_w))
rwkv_y, _ = wkv_ref(rr, rk, rv, rw, u_=t_first)
rwkv_y = rwkv_y.reshape(2 * 6, rsz)
rwkv_y = F.group_norm(rwkv_y, rheads, gn_w, gn_b, eps=eps).reshape(2, 6, rsz)
rx_mid = rx + F.linear(rwkv_y * rg, o_w)

# Forward ChannelMix
x2 = F.layer_norm(rx_mid, (rsz,), ln2_w, ln2_b, eps=eps)
xx2 = token_shift(x2)
ck = F.relu(F.linear(lerp(x2, xx2, cm_k), cm_kw)).square()
cr = torch.sigmoid(F.linear(lerp(x2, xx2, cm_r), cm_rw))
rx_out = rx_mid + cr * F.linear(ck, cm_vw)

save_grad_case("rwkv", rp, [rx_out])

# 5. The Mamba-2 mixer of transformers, with one group of heads and with two. It converts to single precision inside,
# which here means double.
float32, to_float = torch.float32, torch.Tensor.float
torch.float32, torch.Tensor.float = torch.float64, torch.Tensor.double
for name, groups, bias in [("mamba2", 1, False), ("mamba2_groups", 2, True)]:
    config = Mamba2Config(hidden_size=8, state_size=3, num_heads=4, head_dim=4, n_groups=groups, conv_kernel=3, chunk_size=4,
                          use_bias=bias, use_conv_bias=not bias, layer_norm_epsilon=eps)
    mixer = Mamba2Mixer(config, layer_idx=0)
    for p in mixer.parameters():
        p.data = single(torch.randn_like(p) * 0.5)
    mx = r(2, 10, 8).requires_grad_()
    save_grad_case(name, {"x": mx, **dict(mixer.named_parameters())}, [mixer(mx)])
torch.float32, torch.Tensor.float = float32, to_float


# 6. Two RWKV-v7 blocks, the first of a model and another. Transformers has only v4, so this is the graph of llama.cpp
# (src/models/rwkv7-base.cpp, and ggml_compute_forward_rwkv_wkv7_f32 for the recurrence) with the names and layouts of
# the published .pth files. llama.cpp writes exp(-0.5) as 0.606531.
def rwkv7_block(p, x, first):
    B, T, C = x.shape
    H, N = p["att.r_k"].shape
    at = lambda name: x1 + (token_shift(x1) - x1) * p[f"att.x_{name}"]
    linear = lambda name, x: F.linear(x, p[f"att.{name}.weight"])
    x1 = F.layer_norm(x, (C,), p["ln1.weight"], p["ln1.bias"], eps=eps)
    receptance = linear("receptance", at("r")).view(B, T, H, N)
    w = torch.tanh(at("w") @ p["att.w1"]) @ p["att.w2"] + p["att.w0"]
    w = torch.exp(torch.sigmoid(w) * -torch.exp(torch.tensor(-0.5))).view(B, T, H, N)
    k, v = linear("key", at("k")), linear("value", at("v"))
    if first is None:
        first = v
    else:
        v = v + (first - v) * torch.sigmoid(at("v") @ p["att.v1"] @ p["att.v2"] + p["att.v0"])
    g = torch.sigmoid(at("g") @ p["att.g1"]) @ p["att.g2"]
    a = torch.sigmoid(at("a") @ p["att.a1"] @ p["att.a2"] + p["att.a0"])
    kk = F.normalize((k * p["att.k_k"]).view(B, T, H, N), dim=-1, eps=1e-12)
    ka = k * p["att.k_a"]
    k = (k + (a * ka - ka)).view(B, T, H, N)
    v, a = v.view(B, T, H, N), a.view(B, T, H, N)
    s, ys = torch.zeros(B, H, N, N), []  # [.., value, key]
    for t in range(T):
        sa = torch.einsum("bhj,bhij->bhi", -kk[:, t], s)
        s = s * w[:, t, :, None] + torch.einsum("bhi,bhj->bhij", v[:, t], k[:, t])
        s = s + torch.einsum("bhi,bhj->bhij", sa, kk[:, t] * a[:, t])
        ys.append(torch.einsum("bhij,bhj->bhi", s, receptance[:, t]))
    y = torch.stack(ys, 1).reshape(B * T, C)
    y = F.group_norm(y, H, p["att.ln_x.weight"], p["att.ln_x.bias"], eps=64 * eps).view(B, T, C)
    y = y + (v * (k * receptance * p["att.r_k"]).sum(-1, keepdim=True)).view(B, T, C)
    x = x + linear("output", y * g)
    x2 = F.layer_norm(x, (C,), p["ln2.weight"], p["ln2.bias"], eps=eps)
    xk = x2 + (token_shift(x2) - x2) * p["ffn.x_k"]
    return x + F.linear(F.relu(F.linear(xk, p["ffn.key.weight"])) ** 2, p["ffn.value.weight"]), first


C, H, FF = 8, 2, 12
blocks = []
for i in range(2):
    p = {f"ln{n}.weight": 1 + r(C) * 0.2 for n in (1, 2)} | {f"ln{n}.bias": r(C) * 0.1 for n in (1, 2)}
    p |= {f"att.x_{n}": 0.5 + r(1, 1, C) * 0.2 for n in "rwkvag"} | {"ffn.x_k": 0.5 + r(1, 1, C) * 0.2}
    for n, rank in zip("wavg" if i else "wag", (2, 3, 2, 4) if i else (2, 3, 4)):
        p |= {f"att.{n}1": r(C, rank) * 0.5, f"att.{n}2": r(rank, C) * 0.5}
        if n != "g":
            p[f"att.{n}0"] = r(1, 1, C) * 0.5
    p |= {"att.k_k": 0.8 + r(1, 1, C) * 0.1, "att.k_a": 1 + r(1, 1, C) * 0.1, "att.r_k": r(H, C // H) * 0.3}
    p |= {f"att.{n}.weight": r(C, C) * 0.3 for n in ("receptance", "key", "value", "output")}
    p |= {"att.ln_x.weight": 1 + r(C) * 0.2, "att.ln_x.bias": r(C) * 0.1}
    p |= {"ffn.key.weight": r(FF, C) * 0.3, "ffn.value.weight": r(C, FF) * 0.3}
    blocks.append({k: single(t).requires_grad_() for k, t in p.items()})
mx = r(2, 6, C).requires_grad_()
mid, first = rwkv7_block(blocks[0], mx, None)
end, _ = rwkv7_block(blocks[1], mid, first)
save_grad_case("rwkv7", {"x": mx, **{f"{i}.{k}": t for i, p in enumerate(blocks) for k, t in p.items()}}, [end])

dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "tests/data/ssm.safetensors"
save_file(out, str(dest))
print("written", len(out), "tensors to", dest)
