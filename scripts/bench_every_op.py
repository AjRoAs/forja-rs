"""The operations of forja's `examples/ops.rs` in PyTorch: same names, shapes and method.

Usage: python scripts/bench_every_op.py <cpu|cuda> [--tf32] [--tuned] [--first] [--sizes] [filter]...
Prints `name<TAB>milliseconds`, best of up to 15 runs. Products and convolutions run in real f32 unless `--tf32`; forja has
no such mode. `--tuned` lets cuDNN or MIOpen try its algorithms and keep the fastest. `cuda` is also the name of ROCm.
`--rest=SECONDS` waits before the runs that count: an integrated GPU slows down when it is hot, so two programs only
compare after the same rest.
`--first` prints the time of the first call instead, and `--sizes` how many elements each result has.
The families of `examples/ops/more.rs` are in `bench_every_op_more.py`.
"""
import sys
import time

import torch
import torch.nn.functional as F

args = [a for a in sys.argv[1:] if not a.startswith("--")]
dev, only = (args or ["cpu"])[0], args[1:]
tf32 = "--tf32" in sys.argv
torch.backends.cuda.matmul.allow_tf32 = tf32
torch.backends.cudnn.allow_tf32 = tf32
torch.backends.cudnn.benchmark = "--tuned" in sys.argv
rest = next((float(a[7:]) for a in sys.argv if a.startswith("--rest=")), 0.0)
torch.manual_seed(0)
r = lambda *s: torch.randn(*s, device=dev)


def run(name, f, grad=False):
    if only and not any(name.startswith(o) for o in only):
        return

    def once():
        start = time.perf_counter()
        f().reshape(-1)[0].item()
        return (time.perf_counter() - start) * 1e3

    try:
        with torch.set_grad_enabled(grad):
            if "--sizes" in sys.argv:
                return print(f"{name}\t{f().numel():.4f}", flush=True)
            first = once()
            if "--first" in sys.argv:
                return print(f"{name}\t{first:.4f}", flush=True)
            once()
            time.sleep(rest)
            begin, best = time.perf_counter(), 1e30
            for i in range(15):
                best = min(best, once())
                if i >= 2 and time.perf_counter() - begin > 1.5:
                    break
        print(f"{name}\t{best:.4f}", flush=True)
    except (RuntimeError, NotImplementedError, TypeError) as e:  # TypeError: float64 on some devices
        print(f"{name}\tnan", flush=True)
        print(name, str(e)[:200], file=sys.stderr)


def ids(n, m, *shape):
    return (torch.arange(n, device=dev) * 7919 % m).reshape(shape)


one = r(1)
run("0 read back only", lambda: one)
x, y = r(16, 1024, 1024), r(16, 1024, 1024)
pos, row = x.abs() + 0.1, r(1024)
mask = x > 0
half = x.half()
w, s = r(1024), r(1024)
at = ids(1 << 24, 1024, 16, 1024, 1024)
table, tokens = r(32000, 1024), ids(16384, 32000, 16, 1024)
flat = r(4_000_000)
for name, f in {
    "elem add": lambda: x + y,
    "elem mul": lambda: x * y,
    "elem div": lambda: x / pos,
    "elem add broadcast row": lambda: x + row,
    "elem add scalar": lambda: x + 1.5,
    "elem maximum": lambda: torch.maximum(x, y),
    "elem pow tensor": lambda: pos.pow(y),
    "elem greater": lambda: x > y,
    "elem where": lambda: torch.where(mask, x, y),
    "elem masked_fill": lambda: x.masked_fill(mask, 0.0),
    "elem clamp": lambda: x.clamp(-1, 1),
    "elem exp": lambda: x.exp(),
    "elem log": lambda: pos.log(),
    "elem sqrt": lambda: pos.sqrt(),
    "elem reciprocal": lambda: pos.reciprocal(),
    "elem sin": lambda: x.sin(),
    "elem erf": lambda: x.erf(),
    "elem powf 2.5": lambda: pos.pow(2.5),
    "act relu": lambda: F.relu(x),
    "act gelu": lambda: F.gelu(x),
    "act gelu tanh": lambda: F.gelu(x, approximate="tanh"),
    "act silu": lambda: F.silu(x),
    "act sigmoid": lambda: x.sigmoid(),
    "act tanh": lambda: x.tanh(),
    "act softplus": lambda: F.softplus(x),
    "act leaky_relu": lambda: F.leaky_relu(x, 0.1),
    "act elu": lambda: F.elu(x),
    "act mish": lambda: F.mish(x),
    "act hard_swish": lambda: F.hardswish(x),
    "type f32 to f16": lambda: x.half(),
    "type f16 to f32": lambda: half.float(),
    "type f32 to i32": lambda: x.int(),
    "reduce sum all": lambda: x.sum(),
    "reduce sum last axis": lambda: x.sum(-1),
    "reduce sum first axis": lambda: x.sum(0),
    "reduce mean middle axis": lambda: x.mean(1),
    "reduce max last axis": lambda: x.amax(-1),
    "reduce argmax last axis": lambda: x.argmax(-1),
    "reduce var last axis": lambda: x.var(-1),
    "reduce prod last axis": lambda: x.prod(-1),
    "reduce norm L2 last axis": lambda: torch.linalg.vector_norm(x, 2, -1),
    "reduce logsumexp last axis": lambda: x.logsumexp(-1),
    "scan cumsum last axis": lambda: x.cumsum(-1),
    "scan cumsum 16.8M": lambda: x.reshape(-1).cumsum(0),
    "norm softmax": lambda: x.softmax(-1),
    "norm log_softmax": lambda: x.log_softmax(-1),
    "norm layer_norm": lambda: F.layer_norm(x, (1024,), w, s),
    "norm rms_norm": lambda: F.rms_norm(x, (1024,), w, 1e-6),
    "move transpose": lambda: x.transpose(1, 2).contiguous() + 0.0,
    "move concat": lambda: torch.cat([x, y], 1),
    "move pad": lambda: F.pad(x, (8, 8, 8, 8)),
    "move roll": lambda: x.roll(3, 1),
    "move flip": lambda: x.flip(1),
    "move triu": lambda: x.triu(),
    "move repeat": lambda: x.repeat(2, 1, 1),
    "index gather": lambda: x.gather(1, at),
    "index scatter_add": lambda: x.scatter_add(1, at, y),
    "index scatter amax": lambda: x.scatter_reduce(1, at, y, "amax"),
    "index embedding": lambda: F.embedding(tokens, table),
    "index nonzero": lambda: mask.nonzero(as_tuple=True)[0],
    "sort sort last axis": lambda: x.sort(-1)[0],
    "sort topk 50": lambda: x.topk(50, -1)[0],
    "sort sort 4M": lambda: flat.sort()[0],
    "random normal": lambda: r(16, 1024, 1024),
    "random uniform": lambda: torch.rand(16, 1024, 1024, device=dev),
    "random bernoulli": lambda: torch.empty(16, 1024, 1024, device=dev).bernoulli_(0.5),
}.items():
    run(name, f)
del at, y, pos, mask, half, table, flat

for n in (1024, 2048, 4096):
    p, q = r(n, n), r(n, n)
    run(f"matmul {n}", lambda: p @ q)
    if n < 4096:
        ph, qh = p.half(), q.half()
        run(f"matmul f16 {n}", lambda: ph @ qh)
w = r(1024, 4096)
run("matmul linear 16x1024, 1024 to 4096", lambda: x @ w)
xh, wh = x.half(), w.half()
run("matmul f16 linear 16x1024, 1024 to 4096", lambda: xh @ wh)
p, q = r(4096, 4096), r(4096, 1)
run("matmul matrix by vector 4096", lambda: p @ q)
p, q = r(4096, 64, 64), r(4096, 64, 64)
run("matmul batch 4096 of 64", lambda: p @ q)
q, k, v = (r(8, 16, 1024, 64) for _ in range(3))
kt = k.transpose(-1, -2).contiguous()
run("matmul scores 8x16 heads, 1024", lambda: q @ kt)
run("attention 8x16 heads, 1024", lambda: F.scaled_dot_product_attention(q, k, v))
run("attention causal 8x16 heads, 1024", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
a, c = r(1 << 24), r(1 << 24)
run("matmul dot 16.8M", lambda: a.dot(c))
del a, c, q, k, v, kt, p, xh

CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
for name, xs, ws, o in [
    ("conv2d 3x3 2x320x64x64", (2, 320, 64, 64), (320, 320, 3, 3), dict(padding=1)),
    ("conv2d 3x3 1x512x128x128", (1, 512, 128, 128), (512, 512, 3, 3), dict(padding=1)),
    ("conv2d 3x3 stride 2 2x320x64x64", (2, 320, 64, 64), (320, 320, 3, 3), dict(padding=1, stride=2)),
    ("conv2d 1x1 16x256x56x56", (16, 256, 56, 56), (512, 256, 1, 1), {}),
    ("conv2d 7x7 stride 2 32x3x224x224", (32, 3, 224, 224), (64, 3, 7, 7), dict(padding=3, stride=2)),
    ("conv2d depthwise 7x7 16x384x56x56", (16, 384, 56, 56), (384, 1, 7, 7), dict(padding=3, groups=384)),
    ("conv2d dilated 3x3 8x256x64x64", (8, 256, 64, 64), (256, 256, 3, 3), dict(padding=2, dilation=2)),
    ("conv1d 3 8x512x3000", (8, 512, 3000), (512, 512, 3), dict(padding=1)),
    ("conv3d 3x3x3 1x64x32x64x64", (1, 64, 32, 64, 64), (64, 64, 3, 3, 3), dict(padding=1)),
]:
    conv = CONV[len(xs) - 2]
    cx, cw = r(*xs), r(*ws)
    run(name, lambda: conv(cx, cw, **o))
    hx, hw = cx.half(), cw.half()
    run(name.replace(" ", " f16 ", 1), lambda: conv(hx, hw, **o))
    cx.requires_grad_(), cw.requires_grad_()

    def both():
        gx, gw = torch.autograd.grad(conv(cx, cw, **o).sum(), (cx, cw))
        return gw.reshape(-1)[:1] + gx.reshape(-1)[:1]

    run("grad " + name, both, True)
cx, cw = r(4, 256, 64, 64), r(256, 128, 4, 4)
run("conv2d transposed 4x4 stride 2", lambda: F.conv_transpose2d(cx, cw, stride=2, padding=1))
i = r(16, 64, 224, 224)
run("pool max 2x2", lambda: F.max_pool2d(i, 2))
run("pool max 3x3 stride 2", lambda: F.max_pool2d(i, 3, 2))
run("pool avg 2x2", lambda: F.avg_pool2d(i, 2))
run("pool global average", lambda: F.adaptive_avg_pool2d(i, 1))
s1, s2 = r(64), r(64)
run("norm group_norm 32", lambda: F.group_norm(i, 32, s1, s2))
run("resize nearest x2", lambda: F.interpolate(i, scale_factor=2))
run("resize bilinear x2", lambda: F.interpolate(i, scale_factor=2, mode="bilinear"))
run("resize bicubic x2", lambda: F.interpolate(i, scale_factor=2, mode="bicubic"))
run("move pixel_shuffle", lambda: F.pixel_shuffle(i, 2) + 0.0)
run("move permute NCHW to NHWC", lambda: i.permute(0, 2, 3, 1).contiguous() + 0.0)
del i
lstm = torch.nn.LSTM(512, 512, 2, batch_first=True, bidirectional=True).to(dev)
seq = r(16, 256, 512)
run("recurrent LSTM 2x512 bidirectional", lambda: lstm(seq)[0])
audio, win = r(8, 480_000), torch.hann_window(400, device=dev)
run("fft STFT 8x30 s", lambda: torch.view_as_real(torch.stft(audio, 400, 160, window=win, center=False, return_complex=True)))
z = torch.view_as_complex(r(4096, 1024, 2))
run("fft complex 4096x1024", lambda: torch.view_as_real(torch.fft.fft(z)))
a = r(1024, 1024)
spd, v = a @ a.T + 1024 * torch.eye(1024, device=dev), r(1024, 1)
run("linalg cholesky 1024", lambda: torch.linalg.cholesky(spd))
run("linalg solve 1024", lambda: torch.linalg.solve(spd, v))
run("linalg lu 1024", lambda: torch.linalg.lu(a)[2])
run("linalg qr 1024", lambda: torch.linalg.qr(a)[0])
a = r(512, 512)
run("linalg svd 512", lambda: torch.linalg.svd(a, full_matrices=False)[1])

x.requires_grad_()
w = r(1024, 1024).requires_grad_()


def linear():
    gx, gw = torch.autograd.grad((x @ w).sum(), (x, w))
    return gw.reshape(-1)[:1] + gx.reshape(-1)[:1]


grad = lambda x, f: torch.autograd.grad(f().sum(), x)[0]
run("grad linear 1024", linear, True)
run("grad gelu", lambda: grad(x, lambda: F.gelu(x)), True)
run("grad softmax", lambda: grad(x, lambda: x.softmax(-1).square()), True)
s, t = r(1024), r(1024)
run("grad layer_norm", lambda: grad(x, lambda: F.layer_norm(x, (1024,), s, t).square()), True)
logits, target = r(2048, 32000).requires_grad_(), ids(2048, 32000, 2048)
run("grad cross_entropy 2048x32000", lambda: grad(logits, lambda: F.cross_entropy(logits, target)), True)
img = r(16, 64, 112, 112).requires_grad_()
run("grad max_pool 2x2", lambda: grad(img, lambda: F.max_pool2d(img, 2)), True)

for n in (64, 512, 1024, 2048, 4096):
    batch, size = ((256,), "256x64") if n == 64 else ((), str(n))
    def wants(op):
        return not only or any(f"linalg {op} {size}".startswith(o) for o in only)

    systems = n != 1024 and (wants("cholesky") or wants("solve"))
    if not (systems or wants("inverse") or wants("det") or
            (n != 1024 and (wants("lu") or wants("qr"))) or (n != 512 and wants("svd"))):
        continue
    a = r(*batch, n, n)
    if systems or wants("inverse") or wants("det"):
        spd = a @ a.mT + n * torch.eye(n, device=dev)
        if systems:
            v = r(*batch, n, 1)
            run(f"linalg cholesky {size}", lambda: torch.linalg.cholesky(spd))
            run(f"linalg solve {size}", lambda: torch.linalg.solve(spd, v))
        run(f"linalg inverse {size}", lambda: torch.linalg.inv(spd))
        if wants("det"):
            near = torch.eye(n, device=dev) + a * (0.5 / n)
            run(f"linalg det {size}", lambda: torch.linalg.det(near))
    if n != 1024:
        run(f"linalg lu {size}", lambda: torch.linalg.lu(a)[2])
        run(f"linalg qr {size}", lambda: torch.linalg.qr(a)[0])
    if n != 512:
        run(f"linalg svd {size}", lambda: torch.linalg.svd(a, full_matrices=False)[1])
del x, w, logits, img, lstm, seq, audio, z
import bench_every_op_more  # noqa: E402

bench_every_op_more.main(dev, only, run, ids)
