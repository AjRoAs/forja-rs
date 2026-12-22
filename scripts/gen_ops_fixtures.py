"""Writes tests/data/torch_ops.safetensors: outputs and gradients of the operations of phase 2,
computed by PyTorch, for tests/torch_ops.rs.

Usage: python scripts/gen_ops_fixtures.py   (needs torch and safetensors)

Index tensors and masks are built from formulas that the Rust test repeats, so only floats are
stored.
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
        g = x.grad if x.grad is not None else torch.zeros_like(x)
        out[f"{name}.g{i}"] = g.contiguous()


r = torch.randn
pos = lambda *s: torch.rand(*s) + 0.1


def ties(*s):
    """Random values with repeats, so that ties for extremes are common."""
    return torch.randint(-2, 3, s).float()


# ---- elementwise ----
for n, f in dict(sin=torch.sin, cos=torch.cos, erf=torch.erf, erfc=torch.erfc, floor=torch.floor,
                 round=torch.round, silu=F.silu, gelu_erf=F.gelu, softplus=F.softplus,
                 leaky_relu=lambda x: F.leaky_relu(x, 0.1), elu=lambda x: F.elu(x, 0.7),
                 hardswish=F.hardswish, mish=F.mish, sign=torch.sign).items():
    case(n, f, r(5, 7) * 2.5)
case("log1p", torch.log1p, torch.cat([pos(10), r(10) * 1e-4]))
case("expm1", torch.expm1, torch.cat([r(10), r(10) * 1e-4]))
case("glu", lambda x: F.glu(x, -1), r(4, 6))
a = ties(4, 6)
case("maximum", torch.maximum, a, torch.where(torch.rand(4, 6) < 0.5, a, ties(4, 6)))
case("minimum", torch.minimum, a, torch.where(torch.rand(4, 6) < 0.5, a, ties(4, 6)))
case("pow", torch.pow, pos(4, 5) * 2, r(4, 5))
cond = (torch.arange(20) % 3 == 0).reshape(4, 5)
case("where", lambda a, b: torch.where(cond, a, b), r(4, 5), r(1, 5))
case("clamp", lambda x: torch.clamp(x, -0.5, 0.8), torch.cat([r(20), torch.tensor([-0.5, 0.8])]))

# ---- reductions and scans ----
case("min_axis", lambda x: x.amin(1, keepdim=True), ties(3, 6, 2))
case("prod_axis", lambda x: x.prod(1, keepdim=True), pos(3, 5, 2) + 0.5)
case("logsumexp", lambda x: torch.logsumexp(x, 1, keepdim=True), r(3, 7, 2) * 4)
tiny = torch.tensor([[0.0, -18.0, -20.0], [1.0, 1.0, -30.0]])
case("log_softmax_tiny", lambda x: x.log_softmax(-1), tiny)
# PyTorch's float32 kernel rounds 1 + e^-18 to 1 and returns 0; the exact value is -1.7e-8.
out["log_softmax_tiny.exact"] = tiny.double().log_softmax(-1).float()
case("cumsum", lambda x: torch.cumsum(x, 1), r(3, 9, 2))
case("cumsum_rev_excl", lambda x: torch.flip(torch.cumsum(torch.flip(x, [1]), 1), [1]) - x, r(3, 9, 2))
case("mean_axes", lambda x: x.mean((0, 2), keepdim=True), r(3, 4, 5))
case("var_axes", lambda x: x.var((1, 2), keepdim=True, unbiased=False), r(3, 4, 5))

# ---- convolutions and pooling ----
case("conv1d", lambda x, w: F.conv1d(x, w, stride=2, padding=3, dilation=2), r(2, 4, 30), r(6, 4, 5))
case("conv1d_groups", lambda x, w: F.conv1d(x, w, padding=1, groups=2), r(2, 4, 20), r(6, 2, 3))
case("conv1d_depthwise", lambda x, w: F.conv1d(x, w, padding=2, groups=4), r(2, 4, 20), r(4, 1, 5))
case("conv1d_plain", lambda x, w: F.conv1d(x, w, stride=2), r(2, 3, 17), r(5, 3, 4))
case("conv2d_dil_groups", lambda x, w: F.conv2d(x, w, stride=(2, 1), padding=(1, 2), dilation=(2, 1), groups=3),
     r(2, 6, 11, 9), r(9, 2, 3, 3))
case("conv3d", lambda x, w: F.conv3d(x, w, stride=2, padding=1), r(1, 2, 7, 8, 6), r(3, 2, 3, 3, 2))
case("conv_t1d", lambda x, w: F.conv_transpose1d(x, w, stride=3, padding=2, output_padding=1, dilation=2),
     r(2, 4, 9), r(4, 3, 4))
case("conv_t2d_groups", lambda x, w: F.conv_transpose2d(x, w, stride=2, padding=1, groups=2), r(2, 4, 5, 6),
     r(4, 3, 3, 3))
case("conv_t3d", lambda x, w: F.conv_transpose3d(x, w, stride=(1, 2, 2)), r(1, 2, 3, 4, 4), r(2, 2, 2, 3, 3))
case("max_pool1d", lambda x: F.max_pool1d(x, 3, 2, padding=1), r(2, 3, 15))
case("max_pool2d_dil", lambda x: F.max_pool2d(x, 3, stride=2, padding=1, dilation=2, ceil_mode=True),
     r(2, 3, 13, 12))
case("max_pool3d", lambda x: F.max_pool3d(x, 2), r(1, 2, 6, 5, 4))
case("avg_pool1d", lambda x: F.avg_pool1d(x, 4, 2, padding=2, count_include_pad=False, ceil_mode=True),
     r(2, 3, 17))
case("avg_pool2d", lambda x: F.avg_pool2d(x, 3, 2, padding=1, count_include_pad=True), r(2, 3, 10, 9))
case("avg_pool3d", lambda x: F.avg_pool3d(x, 2, ceil_mode=True), r(1, 2, 5, 6, 5))
case("unfold", lambda x: F.unfold(x, (2, 3), dilation=(1, 2), padding=1, stride=(2, 1)), r(2, 3, 7, 8))
case("fold", lambda x: F.fold(x, (5, 6), (2, 2)), r(2, 12, 20))
y, i = F.max_pool2d(torch.arange(2 * 3 * 7 * 6.0).reshape(2, 3, 7, 6).sin(), 3, 2, padding=1, return_indices=True)
out["max_pool_indices.i"] = i.float()

# ---- normalizations ----
case("batch_norm", lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True), r(4, 3, 5, 2), r(3), r(3))
case("group_norm", lambda x, w, b: F.group_norm(x, 3, w, b), r(2, 6, 5, 4), r(6), r(6))
case("instance_norm", lambda x, w, b: F.instance_norm(x, weight=w, bias=b), r(2, 3, 7), r(3), r(3))
case("rms_norm", lambda x, w: F.rms_norm(x, (8,), w, eps=1e-6), r(3, 4, 8), r(8))
case("lp_normalize", lambda x: F.normalize(x, p=2.0, dim=1), r(3, 5, 2))
bn = torch.nn.BatchNorm1d(3)
x = r(4, 3, 5)
bn(x)
out["batch_norm_module.x"], out["batch_norm_module.mean"], out["batch_norm_module.var"] = x, bn.running_mean, bn.running_var

# ---- interpolation ----
case("nearest", lambda x: F.interpolate(x, size=(7, 5), mode="nearest"), r(2, 3, 4, 3))
case("linear_ac", lambda x: F.interpolate(x, size=9, mode="linear", align_corners=True), r(2, 3, 5))
case("bilinear", lambda x: F.interpolate(x, size=(7, 9), mode="bilinear"), r(1, 2, 4, 5))
case("bilinear_down", lambda x: F.interpolate(x, size=(3, 3), mode="bilinear"), r(1, 2, 7, 8))
case("bicubic", lambda x: F.interpolate(x, size=(8, 6), mode="bicubic"), r(1, 2, 5, 4))
case("trilinear_ac", lambda x: F.interpolate(x, size=(4, 5, 3), mode="trilinear", align_corners=True),
     r(1, 2, 3, 3, 2))
case("bilinear_aa", lambda x: F.interpolate(x, size=(4, 3), mode="bilinear", antialias=True), r(1, 2, 9, 8))
case("bicubic_aa", lambda x: F.interpolate(x, size=(4, 3), mode="bicubic", antialias=True), r(1, 2, 9, 8))

# ---- indices, order and masks ----
case("index_select", lambda x: torch.index_select(x, 1, torch.tensor([3, 0, 3, 1])), r(2, 5, 3))
case("flip", lambda x: torch.flip(x, [0, 2]), r(2, 3, 4))
case("repeat", lambda x: x.repeat(2, 1, 3), r(2, 3, 2))
idx = (torch.arange(30) * 7 % 4).reshape(3, 5, 2)
case("gather", lambda x: torch.gather(x, 1, idx), r(3, 4, 2))
case("scatter_add", lambda x, s: x.scatter_add(1, idx, s), r(3, 4, 2), r(3, 5, 2))
perm = (torch.arange(4).reshape(1, 4, 1) + torch.arange(3).reshape(3, 1, 1) + torch.arange(2).reshape(1, 1, 2)) % 4
case("scatter", lambda x, s: x.scatter(1, perm, s), r(3, 4, 2), r(3, 4, 2))
case("topk", lambda x: torch.topk(x, 3, dim=1).values, r(4, 7))
case("topk_smallest", lambda x: torch.topk(x, 2, dim=0, largest=False).values, r(5, 3))
case("sort", lambda x: torch.sort(x, dim=0, descending=True).values, r(5, 3))
case("tril", lambda x: torch.tril(x, -1), r(2, 4, 5))
case("triu", lambda x: torch.triu(x, 1), r(2, 4, 5))
case("take", lambda x: torch.take(x, torch.tensor([5, 0, 11, 3])), r(3, 4))
case("put", lambda x, s: x.put(torch.tensor([1, 4, 1]), s, accumulate=True), r(2, 3), r(3))
case("masked_fill", lambda x: x.masked_fill(cond, -2.0), r(4, 5))
z = r(4, 7)
out["argmax.x"], out["argmax.i"] = z, z.argmax(1, keepdim=True).float()
out["argmin.i"] = z.argmin(0, keepdim=True).float()

# ---- recurrent layers ----
lstm = torch.nn.LSTM(4, 5, batch_first=True)
case("lstm", lambda x, a, b, c, d: torch.func.functional_call(
    lstm, dict(weight_ih_l0=a, weight_hh_l0=b, bias_ih_l0=c, bias_hh_l0=d), (x,))[0],
     r(2, 6, 4), *(p.detach() for p in lstm.parameters()))
bi = torch.nn.LSTM(4, 3, batch_first=True, bidirectional=True)
names = [n for n, _ in bi.named_parameters()]
case("lstm_bidirectional", lambda x, *w: torch.func.functional_call(bi, dict(zip(names, w)), (x,))[0],
     r(2, 5, 4), *(p.detach() for p in bi.parameters()))
gru = torch.nn.GRU(4, 5, batch_first=True)
names_gru = [n for n, _ in gru.named_parameters()]
case("gru", lambda x, *w: torch.func.functional_call(gru, dict(zip(names_gru, w)), (x,))[0],
     r(2, 6, 4), *(p.detach() for p in gru.parameters()))
rnn = torch.nn.RNN(4, 5, batch_first=True)
names_rnn = [n for n, _ in rnn.named_parameters()]
case("rnn", lambda x, *w: torch.func.functional_call(rnn, dict(zip(names_rnn, w)), (x,))[0],
     r(2, 6, 4), *(p.detach() for p in rnn.parameters()))
deep = torch.nn.LSTM(3, 4, num_layers=2, batch_first=True, bidirectional=True)
x = r(2, 5, 3)
out["lstm_module.x"] = x
out |= {f"lstm_module.{n}": p.detach().clone() for n, p in deep.named_parameters()}
yd, (hd, cd) = deep(x)
out["lstm_module.y"], out["lstm_module.h"], out["lstm_module.c"] = yd.detach(), hd.detach(), cd.detach()

# ---- attention ----
case("attention_gqa_causal",
     lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True),
     r(2, 4, 5, 8), r(2, 2, 5, 8), r(2, 2, 5, 8))
mask = (torch.arange(18).reshape(3, 6) % 4 != 1)
case("attention_mask", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.3),
     r(1, 2, 3, 4), r(1, 2, 6, 4), r(1, 2, 6, 4))
bias = r(3, 6)
case("attention_bias", lambda q, k, v, b: F.scaled_dot_product_attention(q, k, v, attn_mask=b),
     r(1, 2, 3, 4), r(1, 2, 6, 4), r(1, 2, 6, 4), bias)


def rotate(x, c, s):
    a, b = x.chunk(2, -1)
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def rotate_pairs(x, c, s):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2)


case("rotary", rotate, r(2, 3, 4, 8), r(4, 4), r(4, 4))
case("rotary_interleaved", rotate_pairs, r(2, 3, 4, 8), r(4, 4), r(4, 4))

# ---- Fourier transforms ----
c = torch.view_as_complex
case("fft", lambda x: torch.view_as_real(torch.fft.fft(c(x), dim=1)), r(2, 8, 3, 2))
case("ifft", lambda x: torch.view_as_real(torch.fft.ifft(c(x), dim=0)), r(6, 3, 2))
case("rfft", lambda x: torch.view_as_real(torch.fft.rfft(x, dim=-1)), r(3, 10))
case("rfft_odd", lambda x: torch.view_as_real(torch.fft.rfft(x, dim=-1)), r(3, 9))
case("irfft", lambda x: torch.fft.irfft(c(x), n=10, dim=-1), r(3, 6, 2))
case("stft", lambda x: torch.view_as_real(torch.stft(x, 16, 4, window=torch.hann_window(16), center=False,
                                                     return_complex=True)), r(2, 64))
out["windows.hann"] = torch.hann_window(10)
out["windows.hann_symmetric"] = torch.hann_window(10, periodic=False)
out["windows.hamming"] = torch.hamming_window(10)
out["windows.blackman"] = torch.blackman_window(10)

path = Path(__file__).parent.parent / "tests/data/torch_ops.safetensors"
save_file({k: v.contiguous() for k, v in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
