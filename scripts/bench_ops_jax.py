"""The operations of `examples/ops.rs` in JAX, with `jit` and `block_until_ready`: see `ops_common.py`.

Usage: python scripts/bench_ops_jax.py <cpu|cuda> [--tf32] [--sizes] [--check FILE] [--list] [filter]...
Needs jax[cuda13] and optax. JAX rounds products to TF32 by default on NVIDIA; here it does so only with `--tf32`.

What JAX has no function for, but takes a line or two of `jnp` that `jit` joins in one kernel (`hard_shrink`, the losses,
`layer_norm`), is written that way, as its users do. What takes an algorithm of its own is left out. Losses over
sequences and optimizers come from optax. `small 100 ...` calls a compiled function 100 times: compiling the
chain whole would join it in one kernel and there would be no launches to time.
"""
import math
import os
import sys

dev = sys.argv[1]
os.environ["JAX_PLATFORMS"] = dev
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from jax import lax, nn  # noqa: E402

import ops_common as ops  # noqa: E402
from ops_common import BIG  # noqa: E402


def host(y):
    """A tuple holds gradients, whose first elements are added; of a list only the first counts."""
    if isinstance(y, tuple):
        return sum(np.asarray(v[(0,) * v.ndim]).reshape(1) for v in y)
    y = y[0] if isinstance(y, list) else y
    return np.asarray(y.astype(jnp.float32) if y.dtype in (jnp.bfloat16, jnp.float16) else y)


b = ops.Bench(jnp.asarray, jax.block_until_ready, host)
if "--tf32" in b.flags:
    b.tolerance = 10
jax.config.update("jax_default_matmul_precision", "tensorfloat32" if "--tf32" in b.flags else "highest")
print(jax.devices()[0].device_kind, jax.__version__, file=sys.stderr)


def run(name, f, *args, view=None):
    """`view` only turns the result to forja's order of axes for the check."""
    b.run(name, f, *args, prepare=lambda f, args: compiled(f, view))


def compiled(f, view):
    f = jax.jit(f)
    return f if view is None or b.checks is None else lambda *a: view(f(*a))


def eager(name, f, *args):
    """Without `jit`: the shape of the result depends on the values."""
    b.run(name, f, *args)


def rows(table, *args):
    for name, f in table.items():
        run(name, f, *args)


def slopes(f, *which):
    """The gradients of the sum of `f`, for the first argument or for those of `which`."""
    return jax.grad(lambda *a: f(*a).sum(), which if which else 0)


# ---- Layers ----


def layer_norm(x, w, s, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    return (x - m) * lax.rsqrt(jnp.square(x - m).mean(-1, keepdims=True) + eps) * w + s


def rms_norm(x, w, eps=1e-6):
    return x * lax.rsqrt(jnp.square(x).mean(-1, keepdims=True) + eps) * w


def group_norm(x, groups, w, s):
    y = x.reshape(x.shape[0], groups, -1)
    m, v = y.mean(-1, keepdims=True), y.var(-1, keepdims=True)
    return ((y - m) * lax.rsqrt(v + 1e-5)).reshape(x.shape) * w[:, None, None] + s[:, None, None]


def batch_norm(x):
    m, v = x.mean((0, 2, 3), keepdims=True), x.var((0, 2, 3), keepdims=True)
    # The averages that a layer keeps, too.
    return [(x - m) * lax.rsqrt(v + 1e-5), 0.1 * m, 0.9 + 0.1 * v]


def conv(x, w, pad=0, stride=1, dilation=1, groups=1):
    k, names = w.ndim - 2, {1: ("NCH", "OIH", "NCH"), 2: ("NCHW", "OIHW", "NCHW"), 3: ("NCDHW", "OIDHW", "NCDHW")}
    return lax.conv_general_dilated(x, w, (stride,) * k, ((pad, pad),) * k, None, (dilation,) * k, names[k], groups)


def transposed(x, w, stride, pad):
    k, names = w.ndim - 2, {1: ("NCH", "OIH", "NCH"), 2: ("NCHW", "OIHW", "NCHW")}
    edge = w.shape[2] - 1 - pad
    return lax.conv_transpose(x, w, (stride,) * k, ((edge, edge),) * k, dimension_numbers=names[k], transpose_kernel=True)


def pool(x, size, stride, pad, start, f):
    k = x.ndim - 2
    return lax.reduce_window(x, start, f, (1, 1) + (size,) * k, (1, 1) + (stride,) * k, ((0, 0),) * 2 + ((pad, pad),) * k)


def max_pool(x, size, stride, pad=0):
    return pool(x, size, stride, pad, -jnp.inf, lax.max)


def avg_pool(x, size, stride, pad=0):
    return pool(x, size, stride, pad, 0.0, lax.add) / size ** (x.ndim - 2)


def attend(q, k, v, **o):
    """The heads go after the positions, JAX's order."""
    return nn.dot_product_attention(q, k, v, **o)


def heads_first(y):
    return y.swapaxes(1, 2)


def heads_last(x):
    return x.map(lambda x: np.ascontiguousarray(x.swapaxes(1, 2)))


def scanned(kind, x, weights, dirs):
    """Layers of cells with `lax.scan`, over `[batch, time, features]`."""

    def one(x, w, backwards):
        ih, hh, bi, bh = w
        z, n = x @ ih.T + bi, hh.shape[1]
        zero = jnp.zeros((x.shape[0], n), x.dtype)

        def lstm(state, z):
            h, c = state
            i, f, g, o = jnp.split(z + h @ hh.T + bh, 4, -1)
            c = nn.sigmoid(f) * c + nn.sigmoid(i) * jnp.tanh(g)
            h = nn.sigmoid(o) * jnp.tanh(c)
            return (h, c), h

        def gru(h, z):
            r, u, n = jnp.split(z, 3, -1)
            hr, hu, hn = jnp.split(h @ hh.T + bh, 3, -1)
            r, u = nn.sigmoid(r + hr), nn.sigmoid(u + hu)
            h = (1 - u) * jnp.tanh(n + r * hn) + u * h
            return h, h

        def rnn(h, z):
            h = jnp.tanh(z + h @ hh.T + bh)
            return h, h

        step, start = {"lstm": (lstm, (zero, zero)), "gru": (gru, zero), "rnn": (rnn, zero)}[kind]
        return lax.scan(step, start, z.swapaxes(0, 1), reverse=backwards)[1].swapaxes(0, 1)

    for l in range(0, len(weights), dirs):
        x = jnp.concatenate([one(x, weights[l + d], d == 1) for d in range(dirs)], -1)
    return x


def lstm(x, weights, dirs):
    """cuDNN's on NVIDIA."""
    if dev == "cpu":
        return scanned("lstm", x, weights, dirs)
    from jax.experimental import rnn

    layers, size, hidden = len(weights) // dirs, x.shape[2], weights[0][1].shape[1]
    flat = jnp.concatenate([w.reshape(-1) for part in ((0, 1), (2, 3)) for layer in weights for w in (layer[i] for i in part)])
    zero = jnp.zeros((layers * dirs, x.shape[0], hidden), x.dtype)
    lengths = jnp.full((x.shape[0],), x.shape[1], jnp.int32)
    return rnn.lstm(x, zero, zero, flat, lengths, size, hidden, layers, 0.0, dirs == 2)[0]


def cross_entropy(x, group):
    return -jnp.take_along_axis(nn.log_softmax(x), group[:, None], 1).mean()


# ---- The first part ----


def basic():
    if not b.family("0", "elem", "act", "type", "reduce", "scan", "norm", "move", "index", "sort", "random"):
        return
    o = ops.basic()
    run("0 read back only", lambda x: x, o.one)
    x, y, pos, mask = o.x, o.y, o.pos, o.mask
    rows({"elem add": jnp.add, "elem mul": jnp.multiply, "elem maximum": jnp.maximum, "elem greater": jnp.greater}, x, y)
    run("elem div", jnp.divide, x, pos)
    run("elem add broadcast row", jnp.add, x, o.row)
    run("elem pow tensor", jnp.power, pos, y)
    run("elem where", jnp.where, mask, x, y)
    run("elem masked_fill", lambda x, m: jnp.where(m, 0.0, x), x, mask)
    rows({"elem log": jnp.log, "elem sqrt": jnp.sqrt, "elem reciprocal": jnp.reciprocal, "elem powf 2.5": lambda x: x**2.5}, pos)
    rows({
        "elem add scalar": lambda x: x + 1.5,
        "elem clamp": lambda x: jnp.clip(x, -1, 1),
        "elem exp": jnp.exp,
        "elem sin": jnp.sin,
        "elem erf": lax.erf,
        "act relu": nn.relu,
        "act gelu": lambda x: nn.gelu(x, approximate=False),
        "act gelu tanh": nn.gelu,
        "act silu": nn.silu,
        "act sigmoid": nn.sigmoid,
        "act tanh": jnp.tanh,
        "act softplus": nn.softplus,
        "act leaky_relu": lambda x: nn.leaky_relu(x, 0.1),
        "act elu": nn.elu,
        "act mish": nn.mish,
        "act hard_swish": nn.hard_swish,
        "type f32 to f16": lambda x: x.astype(jnp.float16),
        "type f32 to i32": lambda x: x.astype(jnp.int32),
        "reduce sum all": jnp.sum,
        "reduce sum last axis": lambda x: x.sum(-1),
        "reduce sum first axis": lambda x: x.sum(0),
        "reduce mean middle axis": lambda x: x.mean(1),
        "reduce max last axis": lambda x: x.max(-1),
        "reduce argmax last axis": lambda x: x.argmax(-1),
        "reduce var last axis": lambda x: x.var(-1, ddof=1),
        "reduce prod last axis": lambda x: x.prod(-1),
        "reduce norm L2 last axis": lambda x: jnp.linalg.vector_norm(x, axis=-1),
        "reduce logsumexp last axis": lambda x: nn.logsumexp(x, -1),
        "scan cumsum last axis": lambda x: x.cumsum(-1),
        "norm softmax": nn.softmax,
        "norm log_softmax": nn.log_softmax,
        "move transpose": lambda x: x.swapaxes(1, 2),
        "move pad": lambda x: jnp.pad(x, ((0, 0), (8, 8), (8, 8))),
        "move roll": lambda x: jnp.roll(x, 3, 1),
        "move flip": lambda x: jnp.flip(x, 1),
        "move triu": jnp.triu,
        "move repeat": lambda x: jnp.tile(x, (2, 1, 1)),
        "sort sort last axis": jnp.sort,
        "sort topk 50": lambda x: lax.top_k(x, 50)[0],
    }, x)
    run("type f16 to f32", lambda x: x.astype(jnp.float32), o.half)
    run("scan cumsum 16.8M", jnp.cumsum, o.line)
    run("norm layer_norm", layer_norm, x, o.w, o.s)
    run("norm rms_norm", rms_norm, x, o.w)
    run("move concat", lambda x, y: jnp.concatenate([x, y], 1), x, y)
    run("index gather", lambda x, at: jnp.take_along_axis(x, at, 1), x, o.at)
    run("index scatter_add", lambda x, at, y: place(x, at).add(y), x, o.at, y)
    run("index scatter amax", lambda x, at, y: place(x, at).max(y), x, o.at, y)
    run("index embedding", lambda t, i: t[i], o.table, o.tokens)
    eager("index nonzero", lambda m: jnp.nonzero(m)[0], mask)
    run("sort sort 4M", jnp.sort, o.flat)
    key = ops.In(lambda: np.asarray(jax.random.key_data(jax.random.key(1))))
    rows({
        "random normal": lambda k: jax.random.normal(k, BIG),
        "random uniform": lambda k: jax.random.uniform(k, BIG),
        "random bernoulli": lambda k: jax.random.bernoulli(k, 0.5, BIG).astype(jnp.float32),
    }, key)
    b.missing("random seeded uniform", "random seeded normal")
    b.clear()


def place(x, at):
    """Where `scatter` along axis 1 writes."""
    return x.at[jnp.arange(x.shape[0])[:, None, None], at, jnp.arange(x.shape[2])]


def products():
    if not b.family("matmul", "attention"):
        return
    o, half = ops.products(), lambda x: x.map(lambda x: x.astype(np.float16))
    f16 = dev != "cpu"  # minutes on a CPU, in PyTorch too
    for n, (p, q) in o.square.items():
        run(f"matmul {n}", jnp.matmul, p, q)
        if n < 4096 and f16:
            run(f"matmul f16 {n}", jnp.matmul, half(p), half(q))
        b.clear()
    run("matmul linear 16x1024, 1024 to 4096", jnp.matmul, o.x, o.w)
    if f16:
        run("matmul f16 linear 16x1024, 1024 to 4096", jnp.matmul, half(o.x), half(o.w))
    b.clear()
    run("matmul matrix by vector 4096", jnp.matmul, o.p, o.v)
    run("matmul batch 4096 of 64", jnp.matmul, *o.batch)
    run("matmul scores 8x16 heads, 1024", jnp.matmul, o.q, o.kt)
    qkv = [heads_last(x) for x in (o.q, o.k, o.values)]
    run("attention 8x16 heads, 1024", attend, *qkv, view=heads_first)
    run("attention causal 8x16 heads, 1024", lambda *a: attend(*a, is_causal=True), *qkv, view=heads_first)
    b.clear()
    run("matmul dot 16.8M", jnp.dot, o.a, o.c)
    b.clear()


def convolutions():
    for i, (name, _, _, pad, stride, dilation, groups) in enumerate(ops.CONV):
        if not b.family("conv", f"grad {name}"):
            continue
        x, w = ops.conv(i)
        f = lambda x, w: conv(x, w, pad, stride, dilation, groups)
        run(name, f, x, w)
        if dev != "cpu":
            run(name.replace(" ", " f16 ", 1), f, *(v.map(lambda v: v.astype(np.float16)) for v in (x, w)))
        run(f"grad {name}", slopes(f, 0, 1), x, w)
        b.clear()


def images():
    o = ops.images()
    run("conv2d transposed 4x4 stride 2", lambda x, w: transposed(x, w, 2, 1), o.cx, o.cw)
    b.clear()
    twice = lambda x, how: jax.image.resize(x, (*x.shape[:2], 448, 448), how, antialias=False)

    def shuffle(x):
        n, c, h, w = x.shape
        return x.reshape(n, c // 4, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, c // 4, 2 * h, 2 * w)

    rows({
        "pool max 2x2": lambda x: max_pool(x, 2, 2),
        "pool max 3x3 stride 2": lambda x: max_pool(x, 3, 2),
        "pool avg 2x2": lambda x: avg_pool(x, 2, 2),
        "pool global average": lambda x: x.mean((2, 3), keepdims=True),
        "resize nearest x2": lambda x: twice(x, "nearest"),
        "resize bilinear x2": lambda x: twice(x, "bilinear"),
        "move pixel_shuffle": shuffle,
        "move permute NCHW to NHWC": lambda x: x.transpose(0, 2, 3, 1),
    }, o.x)
    b.missing("resize bicubic x2")  # its cubic has another constant, -0.5
    run("norm group_norm 32", lambda x, w, s: group_norm(x, 32, w, s), o.x, o.s, o.t)
    b.clear()
    run("recurrent LSTM 2x512 bidirectional", lambda x, w: lstm(x, w, 2), o.seq, o.lstm)

    def stft(x, w):
        # It divides by the sum of the window.
        return jax.scipy.signal.stft(x, window=w, nperseg=400, noverlap=240, boundary=None, padded=False)[2] * 200

    # forja puts the frames before the frequencies.
    run("fft STFT 8x30 s", stft, o.audio, o.window, view=lambda y: y.swapaxes(1, 2))
    run("fft complex 4096x1024", jnp.fft.fft, o.z)
    run("linalg cholesky 1024", jnp.linalg.cholesky, o.spd)
    run("linalg solve 1024", jnp.linalg.solve, o.spd, o.v)
    run("linalg lu 1024", lambda a: jax.scipy.linalg.lu(a)[2], o.a)
    run("linalg qr 1024", lambda a: jnp.linalg.qr(a)[0], o.a)
    run("linalg svd 512", lambda a: jnp.linalg.svd(a, full_matrices=False)[1], o.small)
    b.clear()
    for n in (64, 512, 1024, 2048, 4096):
        size = "256x64" if n == 64 else str(n)
        a, v, spd, near = ops.systems(n)
        if n != 1024:
            run(f"linalg cholesky {size}", jnp.linalg.cholesky, spd)
            run(f"linalg solve {size}", jnp.linalg.solve, spd, v)
        run(f"linalg inverse {size}", jnp.linalg.inv, spd)
        run(f"linalg det {size}", jnp.linalg.det, near)
        if n != 1024:
            run(f"linalg lu {size}", lambda a: jax.scipy.linalg.lu(a)[2], a)
            run(f"linalg qr {size}", lambda a: jnp.linalg.qr(a)[0], a)
        if n != 512:
            run(f"linalg svd {size}", lambda a: jnp.linalg.svd(a, full_matrices=False)[1], a)
        b.clear()


def gradients():
    if not b.family("grad"):
        return
    o = ops.gradients()
    run("grad linear 1024", slopes(jnp.matmul, 0, 1), o.x, o.w)
    run("grad gelu", slopes(lambda x: nn.gelu(x, approximate=False)), o.x)
    run("grad softmax", slopes(lambda x: jnp.square(nn.softmax(x))), o.x)
    run("grad layer_norm", slopes(lambda x, s, t: jnp.square(layer_norm(x, s, t))), o.x, o.s, o.t)
    b.clear()
    run("grad cross_entropy 2048x32000", slopes(cross_entropy), o.logits, o.target)
    run("grad max_pool 2x2", slopes(lambda x: max_pool(x, 2, 2)), o.img)
    b.clear()


# ---- examples/ops/more.rs ----


def elementwise():
    if not b.family("trig", "math", "logic", "act"):
        return
    o = ops.elementwise()
    x, y, pos, unit, mask = o.x, o.y, o.pos, o.unit, o.mask
    rows({
        "trig cos": jnp.cos,
        "trig tan": jnp.tan,
        "trig atan": jnp.arctan,
        "trig sinh": jnp.sinh,
        "trig cosh": jnp.cosh,
        "trig asinh": jnp.arcsinh,
        "math neg": jnp.negative,
        "math abs": jnp.abs,
        "math sign": jnp.sign,
        "math square": jnp.square,
        "math erfc": lax.erfc,
        "math expm1": jnp.expm1,
        "math floor": jnp.floor,
        "math ceil": jnp.ceil,
        "math round": jnp.round,
        "math trunc": jnp.trunc,
        "logic less or equal scalar": lambda x: x <= 0.5,
        "logic is_nan": jnp.isnan,
        "logic is_finite": jnp.isfinite,
        "act celu": lambda x: nn.celu(x, 1.5),
        "act selu": nn.selu,
        "act hard_shrink": lambda x: jnp.where(jnp.abs(x) > 0.5, x, 0),
        "act soft_shrink": lambda x: jnp.sign(x) * jnp.maximum(jnp.abs(x) - 0.5, 0),
        "act softsign": nn.soft_sign,
        "act log_sigmoid": nn.log_sigmoid,
        "act hard_sigmoid": nn.hard_sigmoid,
        "act tanhshrink": lambda x: x - jnp.tanh(x),
        "act threshold": lambda x: jnp.where(x > 0.1, x, 2.0),
        "act glu": nn.glu,
        "act softmin": lambda x: nn.softmax(-x),
    }, x)
    rows({"trig asin": jnp.arcsin, "trig acos": jnp.arccos, "trig atanh": jnp.arctanh}, unit)
    run("trig acosh", jnp.arccosh, o.over)
    rows({
        "trig atan2": jnp.arctan2,
        "trig hypot": jnp.hypot,
        "math sub": jnp.subtract,
        "math minimum": jnp.minimum,
        "math logaddexp": jnp.logaddexp,
        "logic equal": jnp.equal,
        "logic is_close": jnp.isclose,
        "act swiglu": lambda x, y: nn.silu(x) * y,
    }, x, y)
    rows({"math fmod": jnp.fmod, "math remainder": jnp.remainder, "math div_trunc": lambda x, y: jnp.trunc(x / y)}, x, pos)
    run("math log1p", jnp.log1p, pos)
    rows({"logic any": jnp.any, "logic all": jnp.all, "logic all last axis": lambda m: m.all(-1), "logic not": jnp.logical_not}, mask)
    run("logic and", jnp.logical_and, mask, o.part)
    run("act prelu", lambda x, s: jnp.where(x > 0, x, x * s[:, None]), x, o.slope)
    b.clear()


def integers():
    if not b.family("int"):
        return
    o = ops.integers()
    rows({
        "int add": jnp.add,
        "int mul": jnp.multiply,
        "int div_trunc": lax.div,
        "int remainder": jnp.remainder,
        "int maximum": jnp.maximum,
        "int greater": jnp.greater,
        "int and": jnp.bitwise_and,
        "int or": jnp.bitwise_or,
        "int xor": jnp.bitwise_xor,
    }, o.x, o.y)
    rows({"int shift left": jnp.left_shift, "int shift right": jnp.right_shift}, o.x, o.by)
    rows({
        "int add scalar": lambda x: x + 3,
        "int not": jnp.invert,
        "int to f32": lambda x: x.astype(jnp.float32),
        "int to u8": lambda x: x.astype(jnp.uint8),
        "int max last axis": lambda x: x.max(-1),
        "int sort last axis": jnp.sort,
    }, o.x)
    rows({"int sum last axis": lambda y: y.sum(-1), "int cumsum last axis": lambda y: y.cumsum(-1)}, o.y)
    b.clear()


def other_types():
    for name, ty in ("f16", jnp.float16), ("bf16", jnp.bfloat16), ("f64", jnp.float64):
        if not b.family(name) or (name == "f64" and dev != "cpu"):
            continue
        with jax.enable_x64(name == "f64"):
            o = ops.other_types(name)
            cast = lambda *v: [ops.In(lambda x=x: jnp.asarray(x()).astype(ty)) for x in v]
            x, y, w, s = cast(o.x, o.y, o.w, o.s)
            table = {
                "add scalar": lambda x: x + 1.5,
                "exp": jnp.exp,
                "gelu": lambda x: nn.gelu(x, approximate=False),
                "silu": nn.silu,
                "sum last axis": lambda x: x.sum(-1),
                "softmax": nn.softmax,
                "transpose": lambda x: x.swapaxes(1, 2),
                "to f32": lambda x: x.astype(jnp.float32),
            }
            rows({f"{name} {n}": f for n, f in {"add": jnp.add, "mul": jnp.multiply, "concat": lambda x, y: jnp.concatenate([x, y], 1)}.items()}, x, y)
            rows({f"{name} {n}": f for n, f in table.items()}, x)
            run(f"{name} layer_norm", layer_norm, x, w, s)
            run(f"{name} rms_norm", rms_norm, x, w)
            run(f"{name} from f32", lambda x: x.astype(ty), o.x)
            if name != "f16":
                for n, pair in o.square.items():
                    run(f"{name} matmul {n}", jnp.matmul, *cast(*pair))
                run(f"{name} conv2d 3x3 2x320x64x64", lambda x, w: conv(x, w, 1), *cast(o.cx, o.cw))
            b.clear()


def reductions():
    if not b.family("reduce", "scan", "sort", "norm"):
        return
    o = ops.reductions()
    rows({
        "reduce max all": jnp.max,
        "reduce mean all": jnp.mean,
        "reduce min first axis": lambda x: x.min(0),
        "reduce argmin middle axis": lambda x: x.argmin(1),
        "reduce sum two axes": lambda x: x.sum((1, 2)),
        "reduce max with indices": lambda x: [x.argmax(-1), x.max(-1)],
        "reduce nan_max": jnp.nanmax,
        "reduce norm L1 last axis": lambda x: jnp.linalg.vector_norm(x, axis=-1, ord=1),
        "reduce norm L3 last axis": lambda x: jnp.linalg.vector_norm(x, axis=-1, ord=3),
        "reduce median last axis": lambda x: jnp.quantile(x, 0.5, -1, method="lower"),
        "reduce logsumexp first axis": lambda x: nn.logsumexp(x, 0),
        "scan cumsum middle axis": lambda x: x.cumsum(1),
        "scan cummax last axis": lambda x: lax.cummax(x, 2),
        "scan cummin first axis": lambda x: lax.cummin(x, 0),
        "scan logcumsumexp last axis": lambda x: lax.cumlogsumexp(x, 2),
        "sort argsort last axis": jnp.argsort,
        "sort sort descending middle axis": lambda x: jnp.sort(x, 1, descending=True),
        "sort topk 5": lambda x: lax.top_k(x, 5)[0],
        "norm softmax middle axis": lambda x: nn.softmax(x, 1),
        "norm normalize L2": lambda x: x / jnp.maximum(jnp.linalg.vector_norm(x, axis=-1, keepdims=True), 1e-12),
    }, o.x)
    run("scan cumprod last axis", lambda x: x.cumprod(-1), o.near)
    eager("sort unique 4M", lambda x: list(jnp.unique(x, return_inverse=True, return_counts=True)), o.whole)
    run("reduce covariance", lambda x: jnp.cov(x, rowvar=False), o.flat)
    b.clear()


def indices():
    if not b.family("index", "move", "make", "random"):
        return
    o = ops.indices()
    x, y, few = o.x, o.y, o.few
    run("index select middle axis", lambda x, i: jnp.take(x, i, 1), x, few)
    run("index select last axis", lambda x, i: jnp.take(x, i, 2), x, few)
    run("index copy middle axis", lambda x, i, h: x.at[:, i].set(h), x, few, o.half)
    run("index add middle axis", lambda x, i, h: x.at[:, i].add(h), x, few, o.half)
    run("index scatter replace", lambda x, at, y: place(x, at).set(y), x, o.at, y)
    run("index gather random", lambda x, at: jnp.take_along_axis(x, at, 1), x, o.any)
    run("index scatter_add random", lambda x, at, y: place(x, at).add(y), x, o.any, y)
    run("index scatter amax random", lambda x, at, y: place(x, at).max(y), x, o.any, y)
    run("index scatter replace random", lambda x, at, y: place(x, at).set(y), x, o.any, y)
    eager("index mask_select", lambda x, m: x[m], x, o.mask)
    run("index mask_scatter", lambda x, m, v: jnp.place(x, m, v, inplace=False), x, o.mask, o.source)
    run("index gather_nd", lambda x, i, j: x[i, j], x, o.i, o.j)
    run("index one_hot", lambda c: nn.one_hot(c, 256), o.classes)
    run("index slice_assign", lambda x, p: x.at[:, 256:768, 256:768].set(p), x, o.part)
    rows({
        "index slice step 2": lambda x: x[:, ::2, ::2],
        "move narrow": lambda x: x[:, :, 100:900],
        "move expand": lambda x: jnp.broadcast_to(x[:1], BIG),
        "move split": lambda x: (lambda p: p[0] + p[3])(jnp.split(x, 4, 2)),
        "move tril": jnp.tril,
        "move diagonal": lambda x: jnp.diagonal(x, axis1=-2, axis2=-1),
        "move flip last axis": lambda x: jnp.flip(x, 2),
        "move pad reflect": lambda x: jnp.pad(x, ((0, 0), (8, 8), (8, 8)), "reflect"),
        "move pad edge": lambda x: jnp.pad(x, ((0, 0), (8, 8), (8, 8)), "edge"),
        "move pad circular": lambda x: jnp.pad(x, ((0, 0), (8, 8), (8, 8)), "wrap"),
    }, x)
    run("move stack", lambda x, y: jnp.stack([x, y], 1), x, y)
    run("move concat last axis", lambda x, y: jnp.concatenate([x, y], -1), x, y)
    rows({
        "make zeros": lambda: jnp.zeros(BIG),
        "make full": lambda: jnp.full(BIG, 1.5),
        "make arange 16.8M": lambda: jnp.arange(1 << 24),
        "make eye 4096": lambda: jnp.eye(4096),
        "make tril_mask 4096": lambda: jnp.tril(jnp.ones((4096, 4096), bool)),
    })
    run("make meshgrid 4096", lambda g: sum(jnp.meshgrid(g, g, indexing="ij")), o.grid)
    eager("make from host memory", lambda: jax.device_put(np.full(BIG, 1.0, np.float32)))
    key = ops.In(lambda: np.asarray(jax.random.key_data(jax.random.key(1))))
    run("random dropout", lambda x, k: jnp.where(jax.random.bernoulli(k, 0.9, x.shape), x / 0.9, 0), x, key)
    run("random categorical 4096x1024", lambda w, k: jax.random.categorical(k, jnp.log(w)), o.weights, key)
    b.clear()


def layers():
    if b.family("norm", "resize", "pool", "move"):
        o = ops.layers()
        half = lambda x, antialias: jax.image.resize(x, (16, 64, 112, 112), "bilinear", antialias=antialias)

        def unshuffle(x):
            n, c, h, w = x.shape
            return x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 3, 5, 2, 4).reshape(n, 4 * c, h // 2, w // 2)

        def response(x):
            near = lax.reduce_window(jnp.square(x), 0.0, lax.add, (1, 5, 1, 1), (1, 1, 1, 1), ((0, 0), (2, 2), (0, 0), (0, 0)))
            return x / (1 + 1e-4 / 5 * near) ** 0.75

        def still(x):
            zero, one = jnp.zeros((64, 1, 1)), jnp.ones((64, 1, 1))
            return (x - zero) * lax.rsqrt(one + 1e-5) * one + zero

        rows({
            "norm batch_norm training": batch_norm,
            "norm batch_norm inference": still,
            "norm local_response 5": response,
            "pool avg 3x3 stride 1": lambda x: avg_pool(x, 3, 1, 1),
            "pool max 5x5 stride 1": lambda x: max_pool(x, 5, 1, 2),
            "pool adaptive avg 7x7": lambda x: avg_pool(x, 32, 32),
            "pool L2 2x2": lambda x: jnp.sqrt(pool(jnp.square(x), 2, 2, 0, 0.0, lax.add)),
            "move pixel_unshuffle": unshuffle,
            "resize bilinear half": lambda x: half(x, False),
            "resize bilinear antialias half": lambda x: half(x, True),
        }, o.x)
        run("norm instance_norm", lambda x, w, s: group_norm(x, 64, w, s), o.x, o.w, o.s)
        run("pool max 1d 2", lambda x: max_pool(x, 2, 2), o.line)
        patches = lambda x: lax.conv_general_dilated_patches(x, (3, 3), (1, 1), ((1, 1), (1, 1))).reshape(4, 576, -1)
        run("move unfold 3x3", patches, o.part)
        b.missing("pool max with indices 2x2", "pool max_unpool 2x2", "move fold 3x3")
        b.clear()
    if b.family("recurrent"):
        o = ops.recurrent()
        run("recurrent GRU 2x512 bidirectional", lambda x, w: scanned("gru", x, w, 2), o.x, o.gru)
        run("recurrent RNN 2x512 bidirectional", lambda x, w: scanned("rnn", x, w, 2), o.x, o.rnn)
        run("recurrent GRU 2x1024 bidirectional", lambda x, w: scanned("gru", x, w, 2), o.wide, o.wide_gru)
        run("recurrent LSTM 2x1024 bidirectional", lambda x, w: lstm(x, w, 2), o.wide, o.wide_lstm)
        run("recurrent LSTM 1x128 batch 1", lambda x, w: lstm(x, w, 1), o.short, o.lstm)
        b.clear()
    if b.family("conv"):
        o = ops.more_conv()
        for (name, _, _, pad, stride, dilation, groups), pair in zip(ops.MORE_CONV, o.plain):
            run(name, lambda x, w: conv(x, w, pad, stride, dilation, groups), *pair)
        run("conv1d transposed 16 stride 8", lambda x, w: transposed(x, w, 8, 4), *o.transposed)
        b.missing("conv2d deformable 3x3 4x64x64x64")
        b.clear()


def grid_sample(x, grid, order, mode):
    """`map_coordinates` takes positions in pixels, one image at a time."""
    size = jnp.array([x.shape[3], x.shape[2]], jnp.float32)
    at = ((grid + 1) * size - 1) / 2
    one = lambda image, at: jax.scipy.ndimage.map_coordinates(image, [at[..., 1], at[..., 0]], order, mode)
    return jax.vmap(jax.vmap(one, (0, None)))(x, at)


def pictures():
    if b.family("sample"):
        o = ops.samples()
        run("sample grid bilinear", lambda x, g: grid_sample(x, g, 1, "constant"), o.x, o.grid)
        run("sample grid nearest", lambda x, g: grid_sample(x, g, 0, "nearest"), o.x, o.grid)
        b.missing("sample grid bicubic", "sample affine_grid 8x256x256", "sample roi_align 1000 boxes", "sample nms 1000 boxes")
        b.clear()
    if b.family("fft"):
        o = ops.transforms()
        run("fft inverse 4096x1024", jnp.fft.ifft, o.z)
        run("fft real 4096x1024", jnp.fft.rfft, o.x)
        run("fft real inverse 4096x1024", jnp.fft.irfft, o.half)
        run("fft complex 1024x1000", jnp.fft.fft, o.thousand)
        run("fft complex prime 64x1021", jnp.fft.fft, o.prime)
        run("fft complex 1M points", jnp.fft.fft, o.long)
        istft = lambda z, w: jax.scipy.signal.istft(z / 200, window=w, nperseg=400, noverlap=240)[1]
        run("fft inverse STFT 8x30 s", istft, o.spectrum, o.window)
        b.clear()


def more_products():
    o = ops.tensors()
    for e, t in {"bij,bjk->bik": (o.x, o.y), "bij,bij->b": (o.x, o.y), "bii->b": (o.x,), "bqhd,bkhd->bhqk": (o.q, o.k), "i,j->ij": (o.u, o.v)}.items():
        run(f"einsum {e}", lambda *t, e=e: jnp.einsum(e, *t), *t)
    b.clear()
    run("linalg cholesky 256 of 32", jnp.linalg.cholesky, o.spd)
    run("linalg solve 256 of 32", jnp.linalg.solve, o.spd, o.b)
    run("linalg det 256 of 32", jnp.linalg.det, o.a)
    run("linalg qr 256 of 32", lambda a: jnp.linalg.qr(a)[0], o.a)
    run("linalg svd 256 of 32", lambda a: jnp.linalg.svd(a, full_matrices=False)[1], o.a)
    run("linalg trace", lambda x: jnp.trace(x, axis1=-2, axis2=-1), o.big)
    run("linalg cross 4M", jnp.cross, o.p, o.p2)
    run("distance cosine_similarity", lambda x, y: optax.cosine_similarity(x, y, epsilon=1e-8), o.big, o.big2)
    run("distance pairwise L2", lambda x, y: jnp.linalg.vector_norm(x - y + 1e-6, axis=-1), o.big, o.big2)
    b.clear()
    heads, one, past = (heads_last(x) for x in (o.heads, o.one, o.past))
    run("attention masked 8x16 heads, 1024", lambda q, m: attend(q, q, q, mask=m), heads, o.keep, view=heads_first)
    run("attention 1 token against 2048", lambda q, k: attend(q, k, k), one, past, view=heads_first)
    run("matmul vector by matrix 4096", jnp.matmul, o.row, o.square)
    run("matmul thin 4096x32x4096", jnp.matmul, o.thin, o.flat)
    run("matmul long inner 32x65536x32", jnp.matmul, o.long, o.tall)
    run("matmul i32 1024", lambda x: x @ x, o.whole)
    b.clear()


def losses():
    if not b.family("loss", "grad"):
        return
    o = ops.losses()

    def smoothed(x, group):
        l = nn.log_softmax(x)
        return -(0.9 * jnp.take_along_axis(l, group[:, None], 1)[:, 0] + 0.1 * l.mean(-1)).mean()

    def multi_margin(x, group):
        right = jnp.take_along_axis(x, group[:, None], 1)
        return ((jnp.maximum(0, 1 - right + x).sum(-1) - 1) / x.shape[1]).mean()

    def triplet(x, y, z):
        far = lambda u, v: jnp.linalg.vector_norm(u - v + 1e-6, axis=-1)
        return jnp.maximum(far(x, y) - far(x, z) + 1, 0).mean()

    def cosine(x, y, side):
        c = optax.cosine_similarity(x, y, epsilon=1e-12)
        return jnp.where(side > 0, 1 - c, jnp.maximum(0, c - 0.1)).mean()

    def ctc(x, labels):
        """Time first; the mean of each loss by the length of its labels."""
        zero = lambda y, n: jnp.zeros((y.shape[0], n), jnp.float32)
        x = x.swapaxes(0, 1)
        return (optax.ctc_loss(x, zero(x, x.shape[1]), labels, zero(x, labels.shape[1])) / labels.shape[1]).mean()

    bce = lambda x, q: optax.sigmoid_binary_cross_entropy(x, q).mean()
    x, y = o.x, o.y
    table = {
        "mse": (lambda x, y: jnp.square(x - y).mean(), x, y),
        "l1": (lambda x, y: jnp.abs(x - y).mean(), x, y),
        "huber": (lambda x, y: optax.huber_loss(x, y).mean(), x, y),
        "smooth_l1": (lambda x, y: optax.huber_loss(x, y, delta=0.5).mean() / 0.5, x, y),
        "gaussian_nll": (lambda x, y, v: (0.5 * (jnp.log(jnp.maximum(v, 1e-6)) + jnp.square(x - y) / jnp.maximum(v, 1e-6))).mean(), x, y, o.var),
        "poisson_nll": (lambda x, v: (jnp.exp(x) - v * x).mean(), x, o.var),
        "bce": (lambda p, q: -(q * jnp.log(p) + (1 - q) * jnp.log1p(-p)).mean(), o.p, o.q),
        "bce_with_logits": (bce, x, o.q),
        "kl_div": (lambda l, t: jax.scipy.special.xlogy(t, t).sum() / 4096 - (t * l).sum() / 4096, o.log_p, o.target_p),
        "cross_entropy": (cross_entropy, x, o.group),
        "cross_entropy smoothed": (smoothed, x, o.group),
        "cross_entropy soft targets": (lambda x, t: optax.softmax_cross_entropy(x, t).mean(), x, o.target_p),
        "nll": (lambda l, g: -jnp.take_along_axis(l, g[:, None], 1).mean(), o.log_p, o.group),
        "hinge_embedding": (lambda x, s: jnp.where(s > 0, x, jnp.maximum(0, 1 - x)).mean(), x, o.sign),
        "soft_margin": (lambda x, s: nn.softplus(-s * x).mean(), x, o.sign),
        "margin_ranking": (lambda a, f, s: jnp.maximum(0, -s * (a - f) + 0.1).mean(), o.near, o.far, o.side),
        "multi_margin": (multi_margin, x, o.group),
        "triplet_margin": (triplet, x, y, o.z),
        "cosine_embedding": (cosine, x, y, o.side),
        "CTC 16x500, 50 labels": (ctc, o.steps, o.labels),
    }
    for name, (f, *args) in table.items():
        run(f"loss {name}", f, *args)
    for name, (f, *args) in table.items():
        run(f"grad loss {name}", slopes(f), *args)
    b.clear()
    for (op, batch, steps, classes, count), (u, labels) in zip(ops.LATTICES, o.lattices):
        name = f"grad loss {op} {batch}x{steps}x{classes}, {count} labels"
        if op == "CTC":
            run(name, slopes(ctc), u, labels)
        else:
            b.missing(name)
    run("grad batch_norm", slopes(lambda x: jnp.square(batch_norm(x)[0])), o.img)
    run("grad avg_pool 2x2", slopes(lambda x: avg_pool(x, 2, 2)), o.img)
    run("grad conv2d transposed 4x4 stride 2", slopes(lambda w, x: transposed(x, w, 2, 1)), o.w, o.img)
    run("grad grid_sample", slopes(lambda x, g: grid_sample(x, g, 1, "constant")), o.img, o.grid)
    run("grad attention 4x8 heads, 512", slopes(lambda q: attend(q, q, q)), heads_last(o.heads), view=heads_first)
    run("grad embedding", slopes(lambda t, i: t[i]), o.table, o.tokens)
    run("grad LSTM 1x128, 16x64", slopes(lambda x, w: lstm(x, w, 1)), o.seq, o.lstm)
    run("grad GRU 1x128, 16x64", slopes(lambda x, w: scanned("gru", x, w, 1)), o.seq, o.gru)
    b.clear()


def trainer(tx, params, grads, times=1):
    """`times` steps on parameters that are written in place."""
    params, state = [jnp.copy(p) for p in params], None
    state = tx.init(params)

    def step(params, state, grads):
        updates, state = tx.update(grads, state, params)
        return optax.apply_updates(params, updates), state

    step, held = jax.jit(step, donate_argnums=(0, 1)), [params, state]

    def go():
        for _ in range(times):
            held[:] = step(*held, grads)
        # The last one, without waiting for less: all are results of one program.
        return held[0][-1]

    return go


def optimizers():
    if not b.family("optim"):
        return
    kinds = {
        "SGD momentum": optax.sgd(1e-3, 0.9),
        "Adam": optax.adam(1e-3),
        "AdamW": optax.adamw(1e-3, weight_decay=0.01),
        "AdaGrad": optax.adagrad(1e-3, initial_accumulator_value=0.0, eps=1e-10),
        "RMSprop": optax.rmsprop(1e-3, 0.99, 1e-8, eps_in_sqrt=False),
        "Adafactor": optax.adafactor(1e-3),
        "Muon": optax.contrib.muon(1e-3, weight_decay=0.1),
        "LAMB": optax.lamb(1e-3),
        "Adan": optax.adan(1e-3),
        "Lion": optax.lion(1e-3, weight_decay=0.0),
    }
    for kind, name, params, grads in ops.optimizers():
        b.run(name, None, params, grads, prepare=lambda _, a: (lambda go: lambda *_: go())(trainer(kinds[kind], *a)))
        b.clear()


def small():
    if not b.family("small"):
        return
    for size, x, w, mask, at, group in ops.small():
        n = 10 if size == "128x10" else 256
        scale, shift = ops.const(np.ones(n, np.float32)), ops.const(np.zeros(n, np.float32))

        def chain(name, f, *more):
            def prepare(f, args):
                f = jax.jit(f)

                def go(x, *more):
                    y = x
                    for _ in range(100):
                        y = f(y, *more)
                    return y

                return go

            b.run(f"small 100 {name} {size}", f, x, *more, prepare=prepare)

        chain("add", lambda y, x: y + x, x)
        chain("mul scalar", lambda y: y * 0.99)
        chain("tanh", jnp.tanh)
        chain("gelu", lambda y: nn.gelu(y, approximate=False))
        chain("where", lambda y, m, x: jnp.where(m, y, x), mask, x)
        chain("softmax", nn.softmax)
        chain("log_softmax", nn.log_softmax)
        chain("layer_norm", layer_norm, scale, shift)
        chain("sum and add", lambda y, x: x + y.sum(-1, keepdims=True), x)
        chain("sum all and add", lambda y, x: x + y.sum(), x)
        chain("max and add", lambda y, x: x + y.max(-1, keepdims=True), x)
        chain("matmul", jnp.matmul, w)
        chain("index select", lambda y, at: jnp.take(y, at, 0), at)
        chain("concat and narrow", lambda y, x: jnp.concatenate([y, x], 0)[5 : 5 + x.shape[0]], x)
        run(f"small grad cross_entropy {size}", slopes(cross_entropy), x, group)
        run(f"small grad linear and gelu {size}", slopes(lambda w, x: nn.gelu(x @ w, approximate=False)), w, x)
        steps = lambda _, a: (lambda go: lambda *_: go())(trainer(optax.adam(1e-3), [a[0]], [a[1]], 100))
        b.run(f"small 100 Adam steps {size}", None, x, x.map(lambda x: x * np.float32(0.1)), prepare=steps)
        b.clear()


assert math.prod(BIG) == 1 << 24
for part in (
    basic, products, convolutions, images, elementwise, integers, other_types, reductions, indices, layers, pictures, more_products,
    losses, optimizers, small, gradients,
):
    part()
b.rest()
