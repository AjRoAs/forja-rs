"""Writes tests/data/torch_nn.safetensors: activations, pooling, attention, transformer and
recurrent layers computed by PyTorch, with their gradients, for tests/nn_layers.rs.

Usage: python scripts/gen_nn_fixtures.py   (needs torch and safetensors)

A case stores `name.x0..` (inputs), `name.y`, the weights `name.w` of the scalar `sum(y * w)` and
the gradients `name.g0..`. A layer also stores its parameters `name.p.<forja name>` and their
gradients `name.d.<forja name>`. What PyTorch has no operation for (softcap, windows, quiet
softmax, LSTM clipping...) is written out here from its definition.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(0)
out = {}
r = torch.randn


def put(name, t):
    out[name] = t.detach().clone().contiguous()


def case(name, f, *inputs, params=()):
    """`params` are pairs of (forja name, function giving (value, gradient))."""
    xs = [x.clone().requires_grad_() for x in inputs]
    y = f(*xs)
    w = torch.randn_like(y)
    (y * w).sum().backward()
    put(f"{name}.y", y)
    put(f"{name}.w", w)
    for i, x in enumerate(xs):
        put(f"{name}.x{i}", x)
        put(f"{name}.g{i}", x.grad if x.grad is not None else torch.zeros_like(x))
    for pname, get in params:
        value, grad = get()
        put(f"{name}.p.{pname}", value)
        put(f"{name}.d.{pname}", grad if grad is not None else torch.zeros_like(value))


def plain(pname, p):
    return (pname, lambda: (p, p.grad))


def edges(*values):
    """Random numbers that also hit the boundaries of a piecewise function."""
    x = r(4, 6) * 2
    x[0, : len(values)] = torch.tensor(values, dtype=torch.float32)
    return x


# ---- activations ----
case("celu", lambda x: F.celu(x, 0.7), edges(0.0, -30.0, 30.0))
case("celu_large", lambda x: F.celu(x, 1.0), edges(0.0, 200.0, -200.0))
case("selu", F.selu, edges(0.0, -30.0, 200.0))
x = edges(0.0, -1.0)
a = torch.tensor([0.3], requires_grad=True)
case("prelu_one", lambda x: F.prelu(x, a), x, params=[plain("weight", a)])
a6 = (torch.rand(6) * 0.5).requires_grad_()
case("prelu_channels", lambda x: F.prelu(x, a6), edges(0.0, -1.0), params=[plain("weight", a6)])
case("hard_shrink", lambda x: F.hardshrink(x, 0.5), edges(0.5, -0.5, 0.0))
case("soft_shrink", lambda x: F.softshrink(x, 0.5), edges(0.5, -0.5, 0.0))
case("shrink", lambda x: torch.where(x.abs() > 0.5, x - 0.2 * x.sign(), torch.zeros_like(x)),
     edges(0.5, -0.5, 0.0))
case("softsign", F.softsign, edges(0.0, 1e4))
case("log_sigmoid", F.logsigmoid, edges(0.0, -100.0, 100.0))
case("tanhshrink", F.tanhshrink, edges(0.0))
case("threshold", lambda x: F.threshold(x, 0.25, -2.0), edges(0.25))
case("thresholded_relu", lambda x: F.threshold(x, 0.25, 0.0), edges(0.25))
case("softmin", lambda x: F.softmin(x, -1), r(4, 6))
case("softplus", F.softplus, edges(0.0, -20.0, 100.0))
case("softplus_beta", lambda x: F.softplus(x, 2.0, 3.0), edges(0.0, 1.5, 100.0))
case("quiet_softmax", lambda x: x.exp() / (1 + x.exp().sum(-1, keepdim=True)), r(4, 6))
case("gelu", F.gelu, edges(0.0))

# ---- pooling and other operations ----
case("adaptive1", lambda x: F.adaptive_avg_pool1d(x, 4), r(2, 3, 11))
case("adaptive2", lambda x: F.adaptive_avg_pool2d(x, (3, 5)), r(2, 3, 7, 4))
case("adaptive3", lambda x: F.adaptive_avg_pool3d(x, (1, 2, 3)), r(1, 2, 3, 5, 7))
case("lp_pool1", lambda x: F.lp_pool1d(x, 2, 3, 2), r(2, 3, 11))
case("lp_pool2", lambda x: F.lp_pool2d(x, 2, (2, 3)), r(2, 3, 6, 9))
case("lp_pool3", lambda x: F.lp_pool2d(x, 3, 2), torch.rand(2, 3, 6, 8) + 0.1)
case("pixel_shuffle", lambda x: F.pixel_shuffle(x, 3), r(2, 18, 4, 5))
case("pixel_unshuffle", lambda x: F.pixel_unshuffle(x, 2), r(2, 3, 6, 8))
case("lrn_odd", nn.LocalResponseNorm(3, alpha=0.5, beta=0.6, k=1.5), r(2, 5, 3, 4))
case("lrn_even", nn.LocalResponseNorm(4, alpha=0.5), r(2, 6, 7))
a, b = r(4, 5), r(4, 5)
a[0] = 0
case("cosine", lambda a, b: F.cosine_similarity(a, b, 1, 1e-8), a, b)
case("cosine0", lambda a, b: F.cosine_similarity(a, b, 0, 1e-8), r(4, 5), r(4, 5))
for p, name in [(2.0, "distance2"), (1.0, "distance1"), (float("inf"), "distance_inf"),
                (3.0, "distance3")]:
    case(name, lambda a, b, p=p: F.pairwise_distance(a, b, p, 1e-6), r(4, 5), r(4, 5))


# ---- attention ----
def attend(q, k, v, hidden=None, cap=None):
    s = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    if cap:
        s = cap * torch.tanh(s / cap)
    if hidden is not None:
        hidden = hidden.broadcast_to(s.shape)
        blind = hidden.all(-1, keepdim=True)
        s = s.masked_fill(hidden, float("-inf")).masked_fill(blind, 0)
    p = s.softmax(-1)
    if hidden is not None:
        p = p.masked_fill(hidden, 0)
    return p @ v


def hide(tq, tk, causal=False, window=None, top_left=False):
    i = torch.arange(tq)[:, None]
    j = torch.arange(tk)[None, :]
    own = i + tk - tq
    h = torch.zeros(tq, tk, dtype=torch.bool)
    if causal:
        h |= j > (i if top_left else own)
    if window:
        h |= (j > own) | (j <= own - window)
    return h


def qkv(tq, tk, heads=4, kv=2, d=6):
    return r(2, heads, tq, d), r(2, kv, tk, d), r(2, kv, tk, d)


def grouped(f):
    return lambda q, k, v: f(q, k.repeat_interleave(q.shape[1] // k.shape[1], 1),
                             v.repeat_interleave(q.shape[1] // v.shape[1], 1))


case("softcap", grouped(lambda q, k, v: attend(q, k, v, cap=0.5)), *qkv(3, 5))
case("window", grouped(lambda q, k, v: attend(q, k, v, hide(5, 7, window=3))), *qkv(5, 7))
case("window_causal", grouped(lambda q, k, v: attend(q, k, v, hide(4, 6, True, 2), cap=2.0)),
     *qkv(4, 6))
case("top_left", grouped(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)),
     *qkv(3, 6))
# The last queries of a top-left causal window see nothing: they give zeros.
case("top_left_window",
     grouped(lambda q, k, v: attend(q, k, v, hide(3, 7, True, 2, True))), *qkv(3, 7))
# Three sequences of lengths 6, 4 and 5 in a cache with room for 8.
lengths = [6, 4, 5]
hidden = torch.stack([
    torch.cat([hide(2, n, True), torch.ones(2, 8 - n, dtype=torch.bool)], 1) for n in lengths
])[:, None]
case("cached", lambda q, k, v: attend(q, k, v, hidden), r(3, 2, 2, 4), r(3, 2, 8, 4),
     r(3, 2, 8, 4))
windowed = torch.stack([
    torch.cat([hide(2, n, True, 3), torch.ones(2, 8 - n, dtype=torch.bool)], 1) for n in lengths
])[:, None]
case("cached_window", lambda q, k, v: attend(q, k, v, windowed), r(3, 2, 2, 4), r(3, 2, 8, 4),
     r(3, 2, 8, 4))


def linear_params(prefix, weight, bias, rows=None):
    def take(t):
        return t if rows is None else t[rows]

    return [
        (f"{prefix}.weight", lambda: (take(weight), None if weight.grad is None else take(weight.grad))),
        (f"{prefix}.bias", lambda: (take(bias), None if bias.grad is None else take(bias.grad))),
    ]


def mha_params(prefix, m):
    e = m.embed_dim
    ps = []
    if m.in_proj_weight is None:
        for name, w, i in [("query", m.q_proj_weight, 0), ("key", m.k_proj_weight, 1),
                           ("value", m.v_proj_weight, 2)]:
            rows = slice(i * e, (i + 1) * e)
            ps.append((f"{prefix}{name}.weight", lambda w=w: (w, w.grad)))
            ps.append((f"{prefix}{name}.bias",
                       lambda rows=rows: (m.in_proj_bias[rows], m.in_proj_bias.grad[rows])))
    else:
        for i, name in enumerate(["query", "key", "value"]):
            ps += linear_params(f"{prefix}{name}", m.in_proj_weight, m.in_proj_bias,
                                slice(i * e, (i + 1) * e))
    return ps + linear_params(f"{prefix}output", m.out_proj.weight, m.out_proj.bias)


def randomize(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.4)
    return m


padding = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])
upper = torch.triu(torch.ones(5, 5, dtype=torch.bool), 1)

m = randomize(nn.MultiheadAttention(8, 2, batch_first=True))
case("mha", lambda x: m(x, x, x, key_padding_mask=padding, attn_mask=upper, is_causal=False)[0],
     r(2, 5, 8), params=mha_params("", m))
put("mha.weights", m(out["mha.x0"], out["mha.x0"], out["mha.x0"], key_padding_mask=padding,
                     attn_mask=upper, average_attn_weights=False)[1])

m = randomize(nn.MultiheadAttention(8, 4, kdim=6, vdim=6, batch_first=True))
case("cross", lambda x, c: m(x, c, c, key_padding_mask=padding)[0], r(2, 3, 8), r(2, 5, 6),
     params=mha_params("", m))


def feed_params(layer):
    return (linear_params("linear1", layer.linear1.weight, layer.linear1.bias)
            + linear_params("linear2", layer.linear2.weight, layer.linear2.bias))


def norm_params(name, n):
    return [plain(f"{name}.weight", n.weight), plain(f"{name}.bias", n.bias)]


for first, activation, name in [(False, "gelu", "encoder_after"), (True, "relu", "encoder_first")]:
    m = randomize(nn.TransformerEncoderLayer(8, 2, 12, 0.0, activation, batch_first=True,
                                             norm_first=first))
    case(name, lambda x: m(x, src_key_padding_mask=padding), r(2, 5, 8),
         params=mha_params("self_attn.", m.self_attn) + feed_params(m)
         + norm_params("norm1", m.norm1) + norm_params("norm2", m.norm2))

for first, name in [(False, "decoder_after"), (True, "decoder_first")]:
    m = randomize(nn.TransformerDecoderLayer(8, 2, 12, 0.0, "gelu", batch_first=True,
                                             norm_first=first))
    tgt = torch.triu(torch.ones(4, 4, dtype=torch.bool), 1)
    case(name, lambda x, mem: m(x, mem, tgt_mask=tgt, memory_key_padding_mask=padding),
         r(2, 4, 8), r(2, 5, 8),
         params=mha_params("self_attn.", m.self_attn)
         + mha_params("multihead_attn.", m.multihead_attn) + feed_params(m)
         + norm_params("norm1", m.norm1) + norm_params("norm2", m.norm2)
         + norm_params("norm3", m.norm3))

n = randomize(nn.LayerNorm(6, bias=False))
case("layer_norm_no_bias", n, r(4, 6), params=[plain("weight", n.weight)])

s = torch.zeros(7, 6)
for i in range(7):
    for k in range(0, 6, 2):
        angle = i * torch.exp(torch.tensor(-torch.log(torch.tensor(10000.0)) * k / 6))
        s[i, k], s[i, k + 1] = torch.sin(angle), torch.cos(angle)
put("sinusoids.y", s)


# ---- recurrent ----
def recurrent(name, m, states):
    """`m` with batch_first, two layers, both directions and initial states."""
    params = [plain(n, p) for n, p in m.named_parameters()]
    if states == 1:
        case(f"{name}", lambda x, h: m(x, h)[0], r(2, 5, 3), r(4, 2, 4), params=params)
        put(f"{name}.last", m(out[f"{name}.x0"], out[f"{name}.x1"])[1])
    else:
        case(f"{name}", lambda x, h, c: m(x, (h, c))[0], r(2, 5, 3), r(4, 2, 4), r(4, 2, 4),
             params=params)
        h, c = m(out[f"{name}.x0"], (out[f"{name}.x1"], out[f"{name}.x2"]))[1]
        put(f"{name}.last", h)
        put(f"{name}.cell", c)


recurrent("gru", randomize(nn.GRU(3, 4, 2, batch_first=True, bidirectional=True)), 1)
recurrent("rnn", randomize(nn.RNN(3, 4, 2, batch_first=True, bidirectional=True)), 1)
recurrent("lstm", randomize(nn.LSTM(3, 4, 2, batch_first=True, bidirectional=True)), 2)


def weights(gates, inputs=3, hidden=4):
    ps = {
        "weight_ih_l0": (torch.randn(gates * hidden, inputs) * 0.6).requires_grad_(),
        "weight_hh_l0": (torch.randn(gates * hidden, hidden) * 0.6).requires_grad_(),
        "bias_ih_l0": (torch.randn(gates * hidden) * 0.3).requires_grad_(),
        "bias_hh_l0": (torch.randn(gates * hidden) * 0.3).requires_grad_(),
    }
    return ps, [plain(n, p) for n, p in ps.items()]


def step_gates(ps, x, h):
    return (x @ ps["weight_ih_l0"].T + ps["bias_ih_l0"]
            + h @ ps["weight_hh_l0"].T + ps["bias_hh_l0"])


# Clipped, with other activations, backwards.
ps, listed = weights(1)


def rnn_custom(x):
    h, ys = torch.zeros(2, 4), [None] * 5
    for t in reversed(range(5)):
        h = F.elu(step_gates(ps, x[:, t], h)).clamp(-0.4, 0.4)
        ys[t] = h
    return torch.stack(ys, 1)


case("rnn_custom", rnn_custom, r(2, 5, 3), params=listed)

ps3, listed3 = weights(3)


def gru_custom(x):
    h, ys = torch.zeros(2, 4), []
    for t in range(5):
        xt = x[:, t] @ ps3["weight_ih_l0"].T + ps3["bias_ih_l0"]
        ht = h @ ps3["weight_hh_l0"].T + ps3["bias_hh_l0"]
        reset = F.hardsigmoid(xt[:, :4] + ht[:, :4])
        update = F.hardsigmoid(xt[:, 4:8] + ht[:, 4:8])
        # The reset gate scales the state before the product.
        hn = (reset * h) @ ps3["weight_hh_l0"][8:].T + ps3["bias_hh_l0"][8:]
        new = F.softsign(xt[:, 8:] + hn)
        h = ((1 - update) * new + update * h).clamp(-0.3, 0.3)
        ys.append(h)
    return torch.stack(ys, 1)


case("gru_custom", gru_custom, r(2, 5, 3), params=listed3)

for forget, name in [(False, "lstm_custom"), (True, "lstm_input_forget")]:
    ps4, listed4 = weights(4)

    def lstm_custom(x, ps4=ps4, forget=forget):
        h, c, ys = torch.zeros(2, 4), torch.zeros(2, 4), []
        for t in range(5):
            i, f, g, o = step_gates(ps4, x[:, t], h).chunk(4, -1)
            i = F.hardsigmoid(i)
            f = 1 - i if forget else F.hardsigmoid(f)
            c = (f * c + i * F.softsign(g)).clamp(-0.5, 0.5)
            h = F.hardsigmoid(o) * F.elu(c)
            ys.append(h)
        return torch.stack(ys, 1)

    case(name, lstm_custom, r(2, 5, 3), params=listed4)

# ---- LoRA on convolutions and embeddings, weight normalization ----
W = r(4, 3, 3, 3)
bias = r(4)
A, B = r(2, 3, 3, 3).requires_grad_(), r(4, 2, 1, 1).requires_grad_()
delta = lambda: (B.flatten(1) @ A.flatten(1)).view_as(W) * (3.0 / 2)
case("lora_conv", lambda x: F.conv2d(x, W + delta(), bias), r(2, 3, 5, 5),
     params=[("weight", lambda: (W, None)), ("bias", lambda: (bias, None)),
             plain("lora_A.weight", A), plain("lora_B.weight", B)])

E = r(7, 5)
A, B = r(2, 7).requires_grad_(), r(5, 2).requires_grad_()
idx = torch.tensor([1, 3, 3, 6])
value = E[idx] + (B @ A[:, idx]).T * 0.5
w = torch.randn_like(value)
(value * w).sum().backward()
put("lora_embedding.y", value)
put("lora_embedding.w", w)
for n, v, g in [("weight", E, torch.zeros_like(E)), ("lora_embedding_A", A, A.grad),
                ("lora_embedding_B", B, B.grad)]:
    put(f"lora_embedding.p.{n}", v)
    put(f"lora_embedding.d.{n}", g)

lin = nn.utils.parametrizations.weight_norm(nn.Linear(5, 3))
g, v = lin.parametrizations.weight.original0, lin.parametrizations.weight.original1
case("weight_norm", lin, r(4, 5),
     params=[plain("weight.g", g), plain("weight.v", v), plain("bias", lin.bias)])

# ---- LoRA on recurrent layers, which PEFT does not have: the same sum on every matrix ----
for name, kind, states in [("lora_lstm", nn.LSTM, 2), ("lora_gru", nn.GRU, 1), ("lora_rnn", nn.RNN, 1)]:
    m = randomize(kind(3, 4, 2, batch_first=True, bidirectional=True))
    own = {n: p.detach() for n, p in m.named_parameters()}
    halves = {n: (r(2, p.shape[1]).requires_grad_(), r(p.shape[0], 2).requires_grad_())
              for n, p in own.items() if n.startswith("weight")}

    def adapted(x, m=m, own=own, halves=halves):
        sums = {n: own[n] + 1.5 * b @ a for n, (a, b) in halves.items()}
        return torch.func.functional_call(m, {**own, **sums}, x)[0]

    case(name, adapted, r(2, 5, 3),
         params=[(n, lambda p=p: (p, None)) for n, p in own.items()]
         + [plain(f"{n}.lora_{half}.weight", p) for n, both in halves.items() for half, p in zip("AB", both)])

save_file(out, Path(__file__).resolve().parent.parent / "tests/data/torch_nn.safetensors")
print(len(out), "tensors")
