"""What the `bench_ops_*.py` scripts share: the inputs of `examples/ops.rs`, and the timing and checking of a row.

The scripts take `<device> [--sizes] [--check FILE] [--list] [filter]...` and print `name<TAB>milliseconds`, the best of up
to 15 runs after two that do not count. A row of `examples/ops.rs` that the library does not have is printed as
`name<TAB>no existe`. A filter is the start of a name, or a whole one if it ends in `$`.

`--check FILE` times nothing: it compares every result with those of forja, which `examples/ops cpu --values > FILE`
writes, and prints `name<TAB>ok`, or what differs. For that the inputs are drawn here as forja's `Rng` and `Tensor::randn`
do, tensor by tensor in the order of `examples/ops`. For the times any numbers do, and NumPy's are much faster to make.
"""
import sys
import time
import types

import numpy as np

BIG = (16, 1024, 1024)
MASK = (1 << 64) - 1
GAMMA, MIX1, MIX2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
exact = False  # forja's own numbers, for --check


# ---- Random numbers ----


class Rng:
    """`forja::Rng`. Draws give an `In`, made only when some row asks for it."""

    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (self.state + GAMMA) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * MIX1) & MASK
        z = ((z ^ (z >> 27)) * MIX2) & MASK
        return z ^ (z >> 31)

    def randn(self, *shape):
        seed = self.next()
        return In(lambda: normal(seed, shape))

    def uniform(self, lo, hi, *shape):
        seed = self.next()
        return In(lambda: np.float32(lo) + bits(seed, shape, 24) * np.float32((hi - lo) / 2**24))

    def below_1024(self, *shape):
        n, state = int(np.prod(shape)), self.state
        self.state = (state + n * GAMMA) & MASK

        def make():
            if not exact:
                return np.random.default_rng(1).integers(0, 1024, shape, np.int32)
            z = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(GAMMA) + np.uint64(state)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(MIX1)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(MIX2)
            return ((z ^ (z >> np.uint64(31))) >> np.uint64(54)).astype(np.int32).reshape(shape)

        return In(make)

    def recurrent(self, gates, inputs, hidden, layers, dirs):
        """The weights of `nn::{Rnn, Gru, Lstm}::new`: per layer and direction `ih`, `hh`, and the two biases."""
        b = 1 / hidden**0.5
        rows = gates * hidden
        return [
            [self.uniform(-b, b, *s) for s in ((rows, inputs if i < dirs else hidden * dirs), (rows, hidden), (rows,), (rows,))]
            for i in range(layers * dirs)
        ]


def words(seed, first, n):
    """`Stream::bits` of `src/backend/random.rs`."""
    r = Rng(seed)
    start, step, twist = (np.uint32(r.next() >> 32) for _ in range(3))
    x = np.arange(first, first + n, dtype=np.uint32) * (step | np.uint32(1)) + start
    x = ((x ^ (x >> np.uint32(16))) * np.uint32(0x85EBCA6B)) ^ twist
    x = (x ^ (x >> np.uint32(13))) * np.uint32(0xC2B2AE35)
    return x ^ (x >> np.uint32(16))


def bits(seed, shape, count):
    n = int(np.prod(shape))
    if not exact:
        return np.random.default_rng(seed).integers(0, 1 << count, shape, np.int32).astype(np.float32)
    return (words(seed, 0, n) >> np.uint32(32 - count)).astype(np.float32).reshape(shape)


def normal(seed, shape):
    n = int(np.prod(shape))
    if not exact:
        return np.random.default_rng(seed).standard_normal(shape, np.float32)
    x = words(seed, 0, n + n % 2).reshape(-1, 2)
    r, (c, s) = radius(x[:, 0]), circle(x[:, 1])
    return np.stack([r * c, r * s], 1).reshape(-1)[:n].reshape(shape)


# The formulas of `src/backend/random.rs`, step by step, so that also the last bit agrees: a sign decides how many
# elements `mask_select` gives.
U, I, F = np.uint32, np.int32, np.float32
LOG = [-0.1744471, 0.28733686, -0.29904532, 0.33124787, -0.39913666, 0.5000415, -0.66668373, 0.99999976, -2.0]
SIN = [-75.39356, 81.592354, -41.341663, 6.2831855]
COS = [59.202797, -85.4423, 64.93931, -19.739208, 1.0]


def fma(a, b, c):
    return (np.float64(a) * b + c).astype(F)


def horner(c, x):
    y = np.full_like(x, c[0])
    for k in c[1:]:
        y = fma(y, x, F(k))
    return y


def radius(a):
    x = fma((a >> U(8)).astype(F), F(256), (a & U(255)).astype(F) + F(0.5)).view(U)
    e = (x - U(0x3F3504F3)).view(I) >> I(23)
    t = (x - (e.view(U) << U(23))).view(F) - F(1)
    s = fma((e - I(32)).astype(F), F(-2 * np.log(2)), t * horner(LOG, t))
    y = (U(0x5F1FFFF9) - (s.view(U) >> U(1))).view(F)
    y = F(0.70395225) * y * fma(-(s * y), y, F(2.3892446))
    y = y * fma(-(F(0.5) * s * y), y, F(1.5))
    g = s * y
    return fma(fma(-g, g, s), F(0.5) * y, g)


def circle(b):
    q = (b + U(1 << 29)) >> U(30)
    r = (b - (q << U(30))).view(I) >> I(6)
    x = (r.astype(F) + F(0.5)) * F(1 / (1 << 26))
    z = x * x
    s, c = x * horner(SIN, z), horner(COS, z)
    cos, sin = np.where(q & U(1), s, c), np.where(q & U(1), c, s)
    return tuple((v.view(U) ^ ((q & U(2)) << U(30))).view(F) for v, q in ((cos, q + U(1)), (sin, q)))


class In:
    """An input: a NumPy array made when it is needed."""

    def __init__(self, make):
        self.make = make

    def __call__(self):
        return self.make()

    def map(self, f, *others):
        """An input made out of this one and others."""
        return In(lambda: f(self(), *(o() for o in others)))


def ids(n, m, *shape):
    return In(lambda: (np.arange(n, dtype=np.int64) * 7919 % m).astype(np.int32).reshape(shape))


def const(value):
    return In(lambda: np.asarray(value))


def sigmoid(x):
    return (1 / (1 + np.exp(-x))).astype(np.float32)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


def spd(a, n):
    return a @ np.swapaxes(a, -1, -2) + n * np.eye(n, dtype=np.float32)


# ---- The inputs of each part of `examples/ops.rs` and `examples/ops/more.rs`, in the order in which it draws them ----


def basic():
    r, o = Rng(11), types.SimpleNamespace()
    o.one, o.x, o.y, o.row = r.randn(1), r.randn(*BIG), r.randn(*BIG), r.randn(1024)
    o.pos, o.mask, o.half = o.x.map(lambda x: np.abs(x) + np.float32(0.1)), o.x.map(lambda x: x > 0), o.x.map(lambda x: x.astype(np.float16))
    o.line = o.x.map(lambda x: x.reshape(-1))
    o.w, o.s = r.randn(1024), r.randn(1024)
    o.at, o.table, o.tokens = ids(1 << 24, 1024, *BIG), r.randn(32000, 1024), ids(16384, 32000, 16, 1024)
    o.flat = r.randn(4_000_000)
    return o


def products():
    r, o = Rng(12), types.SimpleNamespace()
    o.square = {n: (r.randn(n, n), r.randn(n, n)) for n in (1024, 2048, 4096)}
    o.x, o.w = r.randn(*BIG), r.randn(1024, 4096)
    o.p, o.v = r.randn(4096, 4096), r.randn(4096, 1)
    o.batch = r.randn(4096, 64, 64), r.randn(4096, 64, 64)
    o.q, o.k, o.values = (r.randn(8, 16, 1024, 64) for _ in range(3))
    o.kt = o.k.map(lambda k: np.ascontiguousarray(k.swapaxes(-1, -2)))
    o.a, o.c = r.randn(1 << 24), r.randn(1 << 24)
    return o


# Name, input, weights, padding, stride, dilation, groups.
CONV = [
    ("conv2d 3x3 2x320x64x64", (2, 320, 64, 64), (320, 320, 3, 3), 1, 1, 1, 1),
    ("conv2d 3x3 1x512x128x128", (1, 512, 128, 128), (512, 512, 3, 3), 1, 1, 1, 1),
    ("conv2d 3x3 stride 2 2x320x64x64", (2, 320, 64, 64), (320, 320, 3, 3), 1, 2, 1, 1),
    ("conv2d 1x1 16x256x56x56", (16, 256, 56, 56), (512, 256, 1, 1), 0, 1, 1, 1),
    ("conv2d 7x7 stride 2 32x3x224x224", (32, 3, 224, 224), (64, 3, 7, 7), 3, 2, 1, 1),
    ("conv2d depthwise 7x7 16x384x56x56", (16, 384, 56, 56), (384, 1, 7, 7), 3, 1, 1, 384),
    ("conv2d dilated 3x3 8x256x64x64", (8, 256, 64, 64), (256, 256, 3, 3), 2, 1, 2, 1),
    ("conv1d 3 8x512x3000", (8, 512, 3000), (512, 512, 3), 1, 1, 1, 1),
    ("conv3d 3x3x3 1x64x32x64x64", (1, 64, 32, 64, 64), (64, 64, 3, 3, 3), 1, 1, 1, 1),
]
MORE_CONV = [
    ("conv2d groups 32 3x3 16x256x56x56", (16, 256, 56, 56), (256, 8, 3, 3), 1, 1, 1, 32),
    ("conv2d 5x5 8x64x128x128", (8, 64, 128, 128), (64, 64, 5, 5), 2, 1, 1, 1),
    ("conv2d small 3x3 1x1x28x28", (1, 1, 28, 28), (16, 1, 3, 3), 0, 1, 1, 1),
    ("conv1d depthwise 31 8x512x3000", (8, 512, 3000), (512, 1, 31), 15, 1, 1, 512),
]


def conv(i):
    r = Rng(20 + i)
    return r.randn(*CONV[i][1]), r.randn(*CONV[i][2])


def more_conv():
    r, o = Rng(5), types.SimpleNamespace()
    # `layers` draws those of the other two families first, if the filter wants them; `--check` runs without a filter.
    r.randn(16, 64, 224, 224), r.randn(64), r.randn(64)
    recurrent_inputs(r)
    o.plain = [(r.randn(*x), r.randn(*w)) for _, x, w, *_ in MORE_CONV]
    o.transposed = r.randn(8, 256, 1500), r.randn(256, 128, 16)
    o.x, o.w, o.offset, o.keep = r.randn(4, 64, 64, 64), r.randn(64, 64, 3, 3), r.randn(4, 18, 64, 64), r.randn(4, 9, 64, 64).map(sigmoid)
    return o


def images():
    r, o = Rng(13), types.SimpleNamespace()
    o.cx, o.cw, o.x = r.randn(4, 256, 64, 64), r.randn(256, 128, 4, 4), r.randn(16, 64, 224, 224)
    o.s, o.t = r.randn(64), r.randn(64)
    o.lstm, o.seq = r.recurrent(4, 512, 512, 2, 2), r.randn(16, 256, 512)
    o.audio, o.window = r.randn(8, 480_000), const((0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32))
    o.z = r.randn(4096, 1024, 2).map(complexes)
    o.a, o.v = r.randn(1024, 1024), r.randn(1024, 1)
    o.spd = o.a.map(lambda a: spd(a, 1024))
    o.small = r.randn(512, 512)
    return o


def complexes(x):
    return x[..., 0] + 1j * x[..., 1]


def systems(n):
    """`linalg`: the matrix, a right side, a positive definite one and one near the identity."""
    r, batch = Rng(n), (256,) if n == 64 else ()
    a, v = r.randn(*batch, n, n), r.randn(*batch, n, 1)
    return a, v, a.map(lambda a: spd(a, n)), a.map(lambda a: np.eye(n, dtype=np.float32) + a * np.float32(0.5 / n))


def gradients():
    r, o = Rng(14), types.SimpleNamespace()
    o.x, o.w, o.s, o.t = r.randn(*BIG), r.randn(1024, 1024), r.randn(1024), r.randn(1024)
    o.logits, o.target, o.img = r.randn(2048, 32000), ids(2048, 32000, 2048), r.randn(16, 64, 112, 112)
    return o


def elementwise():
    r, o = Rng(1), types.SimpleNamespace()
    o.x, o.y, o.slope = r.randn(*BIG), r.randn(*BIG), r.randn(1024)
    o.pos, o.unit = o.x.map(lambda x: np.abs(x) + np.float32(0.1)), o.x.map(lambda x: np.tanh(x) * np.float32(0.99))
    o.over, o.mask, o.part = o.pos.map(lambda x: x + 1), o.x.map(lambda x: x > -9), o.y.map(lambda y: y > 0)
    return o


def integers():
    return types.SimpleNamespace(x=ids(1 << 24, 1_000_003, *BIG), y=ids(1 << 24, 1021, *BIG).map(lambda y: y + 1), by=ids(1 << 24, 13, *BIG))


def other_types(name):
    """In f32: the script rounds them to `f16` or `bf16`."""
    r = Rng(2)
    for kind in ("f16", "bf16", "f64"):
        o = types.SimpleNamespace()
        o.x, o.y, o.w, o.s = r.randn(*BIG), r.randn(*BIG), r.randn(1024), r.randn(1024)
        if kind != "f16":
            o.square = {n: (r.randn(n, n), r.randn(n, n)) for n in (1024, 2048)}
            o.cx, o.cw = r.randn(2, 320, 64, 64), r.randn(320, 320, 3, 3)
        if kind == name:
            return o


def reductions():
    x = Rng(3).randn(*BIG)
    return types.SimpleNamespace(
        x=x, near=x.map(lambda x: x * np.float32(1e-3) + 1), whole=ids(4_000_000, 100_003, 4_000_000), flat=x.map(lambda x: x.reshape(1 << 14, 1024))
    )


def indices():
    r, o = Rng(4), types.SimpleNamespace()
    o.x, o.y, o.few = r.randn(*BIG), r.randn(*BIG), ids(512, 1024, 512)
    o.half, o.mask, o.at, o.any = o.y.map(lambda y: y[:, :512].copy()), o.x.map(lambda x: x > 0), ids(1 << 24, 1024, *BIG), r.below_1024(*BIG)
    o.i, o.j, o.classes = ids(1 << 20, 16, 1 << 20), ids(1 << 20, 1024, 1 << 20), ids(1 << 16, 256, 1 << 16)
    # forja fills the places of a mask from a list with just enough values.
    o.source = o.y.map(lambda y, m: y[m], o.mask)
    o.part, o.grid = o.y.map(lambda y: y[:, :512, :512].copy()), In(lambda: np.arange(4096, dtype=np.int32))
    o.weights = o.x.map(lambda x: np.abs(x[:4]).reshape(4096, 1024))
    return o


def layers():
    r, o = Rng(5), types.SimpleNamespace()
    o.x, o.w, o.s = r.randn(16, 64, 224, 224), r.randn(64), r.randn(64)
    o.line, o.part = o.x.map(lambda x: x.reshape(16, 64, 224 * 224)), o.x.map(lambda x: x[:4].copy())
    return o


def recurrent_inputs(r):
    o = types.SimpleNamespace()
    o.x, o.gru, o.rnn = r.randn(16, 256, 512), r.recurrent(3, 512, 512, 2, 2), r.recurrent(1, 512, 512, 2, 2)
    o.wide, o.wide_gru, o.wide_lstm = r.randn(16, 256, 1024), r.recurrent(3, 1024, 1024, 2, 2), r.recurrent(4, 1024, 1024, 2, 2)
    o.lstm, o.short = r.recurrent(4, 80, 128, 1, 1), r.randn(1, 100, 80)
    return o


def recurrent():
    r = Rng(5)
    r.randn(16, 64, 224, 224), r.randn(64), r.randn(64)
    return recurrent_inputs(r)


def samples():
    r, o = Rng(6), types.SimpleNamespace()
    o.x, o.grid, o.theta = r.randn(8, 32, 256, 256), r.uniform(-1.1, 1.1, 8, 256, 256, 2), r.randn(8, 2, 3)
    corner, size = r.uniform(0, 150, 1000, 2), r.uniform(20, 100, 1000, 2)
    o.boxes = corner.map(lambda c, s: np.concatenate([c, c + s], 1), size)
    o.batch, o.scores = In(lambda: (np.arange(1000) * 8 // 1000).astype(np.int32)), r.uniform(0, 1, 1000)
    return o


def transforms():
    r, o = Rng(6), types.SimpleNamespace()
    r.randn(8, 32, 256, 256), r.uniform(0, 1, 1), r.randn(8, 2, 3), r.uniform(0, 1, 1), r.uniform(0, 1, 1), r.uniform(0, 1, 1)
    o.z, o.x = r.randn(4096, 1024, 2).map(complexes), r.randn(4096, 1024)
    o.half = o.x.map(lambda x: np.fft.rfft(x).astype(np.complex64))
    o.thousand, o.prime, o.long = (r.randn(*s, 2).map(complexes) for s in ((1024, 1000), (64, 1021), (1, 1 << 20)))
    o.audio, o.window = r.randn(8, 480_000), const((0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32))
    o.spectrum = o.audio.map(spectrum)
    return o


def spectrum(audio):
    """`torch.stft(audio, 400, 160, window=hann, return_complex=True)`: `[batch, frequencies, frames]`."""
    x = np.pad(audio, ((0, 0), (200, 200)), "reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, 400, 1)[:, ::160]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    return np.fft.rfft(frames * window).astype(np.complex64).swapaxes(1, 2)


def tensors():
    r, o = Rng(7), types.SimpleNamespace()
    o.x, o.y, o.q, o.k = r.randn(64, 256, 256), r.randn(64, 256, 256), r.randn(8, 512, 8, 64), r.randn(8, 512, 8, 64)
    o.u, o.v = r.randn(4096), r.randn(4096)
    o.a, o.b = r.randn(256, 32, 32), r.randn(256, 32, 1)
    o.spd = o.a.map(lambda a: spd(a, 32))
    o.big, o.big2, o.p, o.p2 = r.randn(*BIG), r.randn(*BIG), r.randn(1 << 22, 3), r.randn(1 << 22, 3)
    o.heads, o.one, o.past = r.randn(8, 16, 1024, 64), r.randn(1, 16, 1, 64), r.randn(1, 16, 2048, 64)
    o.keep = In(lambda: np.tril(np.ones((1024, 1024), bool)))
    o.row, o.square = r.randn(1, 4096), r.randn(4096, 4096)
    o.thin, o.flat, o.long, o.tall = r.randn(4096, 32), r.randn(32, 4096), r.randn(32, 65536), r.randn(65536, 32)
    o.whole = ids(1 << 20, 100, 1024, 1024)
    return o


LATTICES = [("CTC", 16, 500, 32, 100), ("CTC", 1, 1500, 32, 200), ("CTC", 16, 250, 5000, 50), ("RNN-T", 8, 200, 512, 40), ("RNN-T", 4, 100, 4096, 20)]


def losses():
    r, o = Rng(8), types.SimpleNamespace()
    o.x, o.y, o.z = (r.randn(4096, 1024) for _ in range(3))
    o.p, o.q, o.var = o.x.map(sigmoid), o.y.map(sigmoid), o.z.map(lambda z: np.abs(z) + np.float32(0.1))
    o.log_p, o.target_p = o.x.map(lambda x: np.log(softmax(x.astype(np.float64))).astype(np.float32)), o.y.map(softmax)
    o.sign, o.group = o.y.map(lambda y: (y > 0) * np.float32(2) - 1), ids(4096, 1024, 4096)
    o.side, o.near, o.far = o.sign.map(lambda s: s[:, 0].copy()), o.x.map(lambda x: x[:, 0].copy()), o.y.map(lambda y: y[:, 0].copy())
    o.steps = r.randn(500, 16, 64)
    o.labels = In(lambda: ((np.arange(800) * 7919) % 63 + 1).reshape(16, 50).astype(np.int32))
    o.lattices = []
    for op, batch, steps, classes, count in LATTICES:
        x = r.randn(steps, batch, classes) if op == "CTC" else r.randn(batch, steps, count + 1, classes)
        o.lattices.append((x, ids(batch * count, classes - 1, batch, count).map(lambda y: y + 1)))
    o.img, o.w, o.grid = r.randn(4, 64, 64, 64), r.randn(64, 32, 4, 4), r.uniform(-1, 1, 4, 64, 64, 2)
    o.heads, o.table, o.tokens = r.randn(4, 8, 512, 64), r.randn(32000, 512), ids(4096, 32000, 8, 512)
    o.lstm, o.seq, o.gru = r.recurrent(4, 128, 128, 1, 1), r.randn(16, 64, 128), r.recurrent(3, 128, 128, 1, 1)
    return o


OPTIMIZERS = ["SGD momentum", "Adam", "AdamW", "AdaGrad", "RMSprop", "Adafactor", "Muon", "LAMB", "Adan", "Lion"]


def optimizers():
    """`(row, parameters, gradients)`."""
    r = Rng(9)
    for size, count, side in ("16.8M", 1, 4096), ("100 of 256x256", 100, 256):
        grads = [r.randn(side, side) for _ in range(count)]
        for name in OPTIMIZERS:
            if f"{name} {size}" != "Muon 16.8M":
                yield name, f"optim {name} {size}", [r.randn(side, side) for _ in range(count)], grads


def small():
    """`(size, x, w, mask, rows, classes)`."""
    r = Rng(10)
    for size, m, n in ("128x10", 128, 10), ("64x256", 64, 256):
        x, w = r.randn(m, n), r.randn(n, n)
        yield size, x, w.map(lambda w, n=n: w * np.float32(1 / n**0.5)), x.map(lambda x: x > 0), ids(m, m, m), ids(m, n, m)


# ---- Rows ----

# How far a result may be from forja's, as a part of the largest value: the first prefix that fits.
LOOSE = [
    ("random categorical", 5e-2), ("random", 1e-2),
    ("f16", 1e-2), ("conv1d f16", 1e-2), ("conv2d f16", 1e-2), ("conv3d f16", 1e-2), ("matmul f16", 1e-2), ("bf16", 1e-1), ("type f32 to f16", 1e-3),
    # Halfway cases and small divisors: other roundings give other digits.
    ("math remainder", 2e-3), ("math fmod", 2e-3), ("trig tan", 1e-2), ("scan cumsum", 1e-3), ("scan cumprod", 1e-3), ("fft", 1e-3),
    # A hundred products one after the other add up their rounding.
    ("small 100 matmul", 5e-3),
    # forja's layer has seen the batch once, so its averages are not exactly 0 and 1.
    ("norm batch_norm inference", 1e-3),
    # Its exact value is almost 0: the squares of a normalized batch add up to a constant.
    ("grad batch_norm", 1e-1),
    # The mean of 16 million normal numbers is almost 0 as well.
    ("reduce mean all", 1e-2),
    ("linalg", 2e-3), ("grad loss", 1e-3), ("grad", 1e-3), ("optim", 2e-3), ("small", 1e-3), ("recurrent", 1e-3), ("reduce", 1e-3),
    ("resize", 1e-3), ("sample", 1e-3), ("elem pow", 1e-3), ("conv", 1e-3), ("matmul", 1e-3), ("einsum", 1e-3), ("distance", 1e-3),
]
# Any sign is right: compared without it.
SIGNS = ("linalg qr",)
# Several values go to the same place, and only forja says which one stays.
WRITERS = ("index scatter replace",)


class Bench:
    """`run` times or checks a row; `put` and `wait` are the library's: an array to the device, and the end of the work."""

    def __init__(self, put, wait, host=np.asarray, tolerance=1.0):
        global exact
        args, self.checks, self.only = sys.argv[2:], None, []
        self.flags = {a for a in args if a.startswith("--")}
        if "--check" in args:
            at = args.index("--check")
            self.checks = dict(line.rstrip("\n").split("\t") for line in open(args[at + 1]))
            del args[at : at + 2]
            exact = True
        self.only = [a for a in args if not a.startswith("--")]
        self.put_, self.wait, self.host, self.tolerance = put, wait, host, tolerance
        self.held, self.asked = {}, set()

    def wants(self, *names):
        self.asked.update(names)
        return not self.only or any(n == o[:-1] if o.endswith("$") else n.startswith(o) for o in self.only for n in names)

    def family(self, *names):
        return not self.only or any(o.startswith(n) or n.startswith(o.rstrip("$")) for o in self.only for n in names)

    def put(self, x):
        """`x` on the device, made once per family. Lists and tuples go through."""
        if isinstance(x, (list, tuple)):
            return type(x)(self.put(v) for v in x)
        if not isinstance(x, In):
            return x
        if id(x) not in self.held:
            # The input is kept too, so that its `id` stays its own.
            self.held[id(x)] = (x, self.put_(x()))
        return self.held[id(x)][1]

    def clear(self):
        self.held.clear()

    def missing(self, *names):
        for n in names:
            if self.wants(n):
                print(f"{n}\tno existe", flush=True)

    def rest(self):
        """With `--check`: the rows of forja that the script never asked for do not exist in this library."""
        # On GPUs forja computes f64 in f32, so nobody times it there.
        self.missing(*(n for n in self.checks or () if n not in self.asked and not (n.startswith("f64") and sys.argv[1] != "cpu")))

    def failed(self, name, e):
        print(f"{name}\tnan", flush=True)
        print(name, type(e).__name__, str(e)[:300].replace("\n", " "), file=sys.stderr, flush=True)

    def run(self, name, f, *args, prepare=lambda f, args: f):
        """Times `f(*args)`. `prepare` compiles it, outside the time."""
        if not self.wants(name):
            return
        if "--list" in self.flags:
            return print(name)
        try:
            args = self.put(list(args))
            g = prepare(f, args)
            if self.checks is not None:
                return print(f"{name}\t{self.compare(name, self.host(g(*args)))}", flush=True)
            if "--sizes" in self.flags:
                return print(f"{name}\t{self.host(g(*args)).size:.4f}", flush=True)

            def once():
                start = time.perf_counter()
                y = g(*args)
                self.wait(y)
                took = (time.perf_counter() - start) * 1e3
                del y  # or two results take turns, and each run writes on memory that has left the caches
                return took

            once()
            if once() > 5000:  # five more would not fit in a turn of `bench_quiet.py`
                return print(f"{name}\t{once():.4f}", flush=True)
            begin, best = time.perf_counter(), 1e30
            for i in range(15):
                best = min(best, once())
                if i >= 2 and time.perf_counter() - begin > 1.5:
                    break
            print(f"{name}\t{best:.4f}", flush=True)
        except Exception as e:  # noqa: BLE001: whatever a library throws is a row that failed
            self.failed(name, e)

    def compare(self, name, y):
        if np.iscomplexobj(y):
            y = np.stack([y.real, y.imag], -1)
        y = y.astype(np.float64).reshape(-1)
        ours = [y.mean(), np.abs(y).mean(), *(y[k * 2_654_435_761 % y.size] for k in range(min(64, y.size)))]
        return compare(name, y.size, np.array(ours), self.checks.get(name), self.tolerance)


def compare(name, size, ours, theirs, tolerance=1.0):
    """`ok` or the difference between two lines of `examples/ops --values`: the size and the numbers after it."""
    if theirs is None:
        return "forja has no such row"
    if theirs == "nan":
        return "forja failed"
    n, *theirs = theirs.split()
    if size != int(n):
        return f"SIZE {size}, forja {n}"
    theirs = np.array(theirs, np.float64)
    if name.startswith("random"):
        # Other numbers with the same distribution.
        ours, theirs = ours[:2], theirs[:2]
    if name.startswith(WRITERS):
        ours, theirs = ours[1:2], theirs[1:2]
    if name.startswith(SIGNS):
        ours, theirs = np.abs(ours[1:]), np.abs(theirs[1:])
    same = (ours == theirs) | (np.isnan(ours) & np.isnan(theirs))
    scale = max(np.abs(theirs[np.isfinite(theirs)]).max(initial=0), 1e-30)
    gap = np.where(same, 0, np.abs(ours - theirs) / scale)
    limit = next((t for p, t in LOOSE if name.startswith(p)), 1e-4) * tolerance
    worst = float(np.max(gap))
    return "ok" if worst <= limit else f"VALUES {worst:.2g} at {int(np.argmax(gap))}: {ours[np.argmax(gap)]:.7g}, forja {theirs[np.argmax(gap)]:.7g}"


if __name__ == "__main__":
    # python scripts/ops_common.py compare FORJA OTHER [10]: two files of `--values`, with TF32 ten times the tolerance.
    reference, other = (dict(line.rstrip("\n").split("\t") for line in open(f)) for f in sys.argv[2:4])
    for name, row in other.items():
        if row in ("no existe", "nan"):
            print(f"{name}\t{row}")
            continue
        size, *numbers = row.split()
        print(f"{name}\t{compare(name, int(size), np.array(numbers, np.float64), reference.get(name), float((sys.argv[4:] or [1])[0]))}")
