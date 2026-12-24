"""Checks that PyTorch computes well on a GPU before using it as the reference of a benchmark.

Usage: python scripts/check_torch_device.py [cuda]   Compares every kind of operation with the CPU in float64.
Prints the largest error relative to the largest value, and fails if an operation is over its limit or raises.
"""
import sys

import torch
import torch.nn.functional as F

dev = (sys.argv[1:] or ["cuda"])[0]
torch.manual_seed(0)
r = torch.randn
x, y = r(4, 256, 256), r(4, 256, 256)
img = r(2, 32, 65, 63)
at = torch.randint(0, 256, (4, 256, 256))
heads = r(2, 4, 300, 64)
spd = x[0] @ x[0].T + 256 * torch.eye(256)
lstm = torch.nn.LSTM(64, 48, 2, batch_first=True, bidirectional=True)


def recurrent(s):
    net = torch.nn.LSTM(64, 48, 2, batch_first=True, bidirectional=True).to(s)
    net.load_state_dict(lstm.state_dict())
    return net(s)[0]


def gradient(f):
    def g(*args):
        args = [a.detach().requires_grad_() for a in args]
        return torch.cat([v.reshape(-1) for v in torch.autograd.grad(f(*args).square().sum(), args)])
    return g


conv3, deep, wide = r(48, 32, 3, 3), r(32, 1, 7, 7), r(64, 32, 1, 1)
CASES = {
    "add": (lambda a, b: a + b, x, y),
    "exp": (torch.exp, x),
    "erf": (torch.erf, x),
    "sin": (torch.sin, x),
    "pow": (lambda a, b: (a.abs() + 0.1).pow(b), x, y),
    "gelu": (F.gelu, x),
    "mish": (F.mish, x),
    "sum": (lambda a: a.sum(-1), x),
    "var": (lambda a: a.var(-1), x),
    "argmax": (lambda a: a.argmax(-1).to(a), x),
    "logsumexp": (lambda a: a.logsumexp(-1), x),
    "cumsum": (lambda a: a.cumsum(-1), x),
    "softmax": (lambda a: a.softmax(-1), x),
    "layer_norm": (lambda a: F.layer_norm(a, (256,)), x),
    "group_norm": (lambda a: F.group_norm(a, 8), img),
    "sort": (lambda a: a.sort(-1)[0], x),
    "topk": (lambda a: a.topk(20, -1)[0], x),
    "gather": (lambda a: a.gather(1, at.to(a.device)), x),
    "scatter_add": (lambda a, b: a.scatter_add(1, at.to(a.device), b), x, y),
    "scatter amax": (lambda a, b: a.scatter_reduce(1, at.to(a.device), b, "amax"), x, y),
    "nonzero": (lambda a: (a > 0).nonzero().to(a), x),
    "matmul": (torch.matmul, x[0], y[0]),
    "matmul batch": (torch.matmul, x, y),
    "matmul long": (torch.matmul, r(3000, 700), r(700, 1100)),
    "attention": (lambda q: F.scaled_dot_product_attention(q, q, q), heads),
    "attention causal": (lambda q: F.scaled_dot_product_attention(q, q, q, is_causal=True), heads),
    "conv 3x3": (lambda a, w: F.conv2d(a, w, padding=1), img, conv3),
    "conv stride": (lambda a, w: F.conv2d(a, w, padding=1, stride=2), img, conv3),
    "conv dilated": (lambda a, w: F.conv2d(a, w, padding=2, dilation=2), img, conv3),
    "conv depthwise": (lambda a, w: F.conv2d(a, w, padding=3, groups=32), img, deep),
    "conv 1x1": (F.conv2d, img, wide),
    "conv1d": (F.conv1d, r(2, 32, 999), r(48, 32, 3)),
    "conv3d": (F.conv3d, r(1, 8, 17, 19, 21), r(8, 8, 3, 3, 3)),
    "conv transposed": (lambda a, w: F.conv_transpose2d(a, w, stride=2, padding=1), img, r(32, 16, 4, 4)),
    "max_pool": (lambda a: F.max_pool2d(a, 3, 2), img),
    "avg_pool": (lambda a: F.avg_pool2d(a, 2), img),
    "bicubic": (lambda a: F.interpolate(a, scale_factor=2, mode="bicubic"), img),
    "lstm": (recurrent, r(4, 50, 64)),
    "fft": (lambda a: torch.view_as_real(torch.fft.fft(a)), x),
    "cholesky": (torch.linalg.cholesky, spd),
    "solve": (torch.linalg.solve, spd, y[0]),
    "lu": (lambda a: torch.linalg.lu(a)[2], spd),
    "qr": (lambda a: torch.linalg.qr(a)[1].abs(), spd),
    "svd": (lambda a: torch.linalg.svdvals(a), x[0]),
    "grad matmul": (gradient(torch.matmul), x[0], y[0]),
    "grad conv": (gradient(lambda a, w: F.conv2d(a, w, padding=1)), img, conv3),
    "grad layer_norm": (gradient(lambda a: F.layer_norm(a, (256,)) * a), x),
    "grad max_pool": (gradient(lambda a: F.max_pool2d(a, 2)), img),
}
# rocSOLVER 7.13 is off by 6e-5 on a matrix of 512 where the CPU is by 2e-6: its time counts, with this said next to it.
LIMITS = {"svd": 1e-4}
HALF = {"matmul", "matmul batch", "matmul long", "attention", "conv 3x3", "conv stride", "conv depthwise", "conv 1x1", "conv1d", "conv3d"}

bad = 0
if dev != "cpu":
    print(torch.__version__, torch.cuda.get_device_name(0))
for name, (f, *args) in CASES.items():
    want = f(*[a.double() for a in args])
    for dtype, limit in [(torch.float32, 2e-5)] + [(torch.float16, 1e-2)] * (name in HALF):
        try:
            got = f(*[a.to(dev, dtype) for a in args]).cpu().double()
            error = ((got - want).abs().max() / want.abs().max()).item()
        except RuntimeError as e:
            error, got = float("nan"), str(e)[:150]
        ok = error <= LIMITS.get(name, limit)
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name} {str(dtype)[6:]}\t{error:.1e}", "" if error == error else got)
sys.exit(bool(bad))
