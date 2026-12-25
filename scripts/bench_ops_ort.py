"""The operations of `examples/ops.rs` in ONNX Runtime, one node per row: see `ops_common.py`.

Usage: python scripts/bench_ops_ort.py <cpu|cuda> [--tf32] [--sizes] [--check FILE] [--list] [filter]...
Needs onnxruntime-gpu[cuda,cudnn] and onnx. Inputs, weights too, and results stay on the device (`IOBinding`).
On NVIDIA it rounds products to TF32 unless told otherwise; here it does so only with `--tf32`.

A row exists if one node of ONNX, or of ONNX Runtime's own `com.microsoft`, computes it. The exceptions are recurrent layers, one
node per layer, and `small 100 ...`, 100 times the same. On CUDA nothing may fall back to the CPU: an operation without a
kernel for CUDA is printed as `no existe`. Each row takes the newest version of ONNX for which there is a kernel.
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper

import ops_common as ops
from ops_common import BIG, In

dev = sys.argv[1]
if dev == "cuda":
    ort.preload_dlls()
EP = "CUDAExecutionProvider" if dev == "cuda" else "CPUExecutionProvider"
TYPES = {np.dtype(k): v for k, v in {
    "float32": T.FLOAT, "float16": T.FLOAT16, "float64": T.DOUBLE, "int32": T.INT32, "int64": T.INT64, "bool": T.BOOL,
    "uint8": T.UINT8, "uint32": T.UINT32, "uint16": T.BFLOAT16,  # NumPy has no bf16: its bits
}.items()}
OPSETS = (25, 24, 23, 22, 21, 20, 19, 18, 17, 13)
MISSING = ("fallback to CPU EP", "Could not find an implementation", "NOT_IMPLEMENTED", "No Op registered", "is not a registered function",
           "No opset import", "Fatal error", "is_training_mode_ && opset", "node_provider_type.empty()")
b = ops.Bench(lambda x: x, lambda y: None, lambda y: y)
if "--tf32" in b.flags:
    b.tolerance = 10
ort.set_default_logger_severity(4)
print(dev, ort.__version__, ort.get_available_providers(), file=sys.stderr)


def i64(*v):
    return np.array(v, np.int64)


def f32(v):
    return np.float32(v)


def narrow(x):
    """f32 to the bits of bf16, to the nearest, ties to even."""
    v = x.astype(np.float32).view(np.uint32)
    return ((v + 0x7FFF + ((v >> 16) & 1)) >> 16).astype(np.uint16)


class Net:
    """A graph as a session with everything bound."""

    def __init__(self, nodes, inputs, consts, out, view, opset):
        given = [helper.make_tensor_value_info(n, TYPES[x.dtype], x.shape) for n, x in inputs.items()]
        kept = [helper.make_tensor(n, TYPES[x.dtype], x.shape, x.tobytes(), raw=True) for n, x in consts.items()]
        result = [helper.make_empty_tensor_value_info(out)]
        domains = [helper.make_opsetid("", opset), helper.make_opsetid("com.microsoft", 1)]
        model = helper.make_model(helper.make_graph(nodes, "row", given, result, kept), opset_imports=domains, ir_version=10)
        o = ort.SessionOptions()
        if dev == "cuda":
            o.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        how = {"use_tf32": "1" if "--tf32" in b.flags else "0"} if dev == "cuda" else {}
        self.session = ort.InferenceSession(model.SerializeToString(), o, providers=[(EP, how)])
        self.io, self.view = self.session.io_binding(), view
        self.held = []
        for i in self.session.get_inputs():
            x = inputs[i.name]
            v = ort.OrtValue.ortvalue_from_numpy_with_onnx_type(x, TYPES[x.dtype]) if x.dtype == np.uint16 else None
            if v is None:
                v = ort.OrtValue.ortvalue_from_numpy(x, dev, 0)
            self.held.append(v)
            self.io.bind_ortvalue_input(i.name, v)
        self.io.bind_output(out, dev, 0)

    def __call__(self):
        # A new buffer from the arena for each result, as in the other libraries.
        self.io.clear_binding_outputs()
        self.io.bind_output(self.session.get_outputs()[0].name, dev, 0)
        self.session.run_with_iobinding(self.io)

    def value(self):
        self()
        y = self.io.copy_outputs_to_cpu()[0]
        return self.view(y) if self.view else y


def graph(name, make, inputs, view=None):
    """`make(names of the inputs)` gives `(nodes, constants, name of the result)`."""
    if not b.wants(name):
        return

    def prepare(_, args):
        args = {f"i{k}": np.asarray(x) for k, x in enumerate(args)}
        nodes, consts, out = make(list(args))
        reads = b.checks is not None or "--sizes" in b.flags
        if reads and name.startswith("bf16") and name != "bf16 to f32":  # NumPy cannot take it
            nodes, out = [*nodes, helper.make_node("Cast", [out], ["wide"], to=T.FLOAT)], "wide"
        why = None
        for opset in OPSETS:
            try:
                net = Net(nodes, args, consts, out, view, opset)
                break
            except Exception as e:  # noqa: BLE001: the binding throws classes of its own
                why = why or e  # that of the newest version, which has every operation
        else:
            raise why
        if reads:
            return lambda *_: net.value()
        return lambda *_: net()

    old, b.failed = b.failed, lambda name, e: absent(name, e, old)
    b.run(name, None, *inputs, prepare=prepare)
    b.failed = old
    b.clear()


def absent(name, e, failed):
    if any(m in str(e) for m in MISSING):
        print(f"{name}\tno existe", flush=True)
        print(name, str(e)[:300].replace("\n", " "), file=sys.stderr)
    else:
        failed(name, e)


def node(name, op, inputs, view=None, out=0, outs=1, domain="", **attrs):
    """One node. Arrays among the inputs are constants of the graph, and `None` is an input that is not given."""

    def make(names):
        left, consts, used = iter(names), {}, []
        for x in inputs:
            if x is None:
                used.append("")
            elif isinstance(x, In):
                used.append(next(left))
            else:
                consts[f"c{len(consts)}"] = np.asarray(x)
                used.append(f"c{len(consts) - 1}")
        results = [f"y{k}" for k in range(outs)]
        return [helper.make_node(op, used, results, domain=domain, **attrs)], consts, results[out]

    graph(name, make, [x for x in inputs if isinstance(x, In)], view)


def ones(prefix, table, *inputs):
    """Rows whose node takes nothing but the inputs."""
    for name, op in table.items():
        node(f"{prefix}{name}", op, inputs)


def cast(x, ty):
    return x.map(narrow if ty == "bf16" else lambda x: x.astype({"f16": np.float16, "f64": np.float64}[ty]))


LAST, HALF = i64(-1), dict(coordinate_transformation_mode="half_pixel")


def pad2(rank=3):
    return i64(*([0] * (rank - 2) + [8, 8]) * 2)


def basic():
    o = ops.basic()
    x, y, pos, mask = o.x, o.y, o.pos, o.mask
    node("0 read back only", "Identity", [o.one])
    ones("elem ", {"add": "Add", "mul": "Mul", "maximum": "Max", "greater": "Greater"}, x, y)
    node("elem div", "Div", [x, pos])
    node("elem add broadcast row", "Add", [x, o.row])
    node("elem pow tensor", "Pow", [pos, y])
    node("elem where", "Where", [mask, x, y])
    node("elem masked_fill", "Where", [mask, f32(0), x])
    node("elem add scalar", "Add", [x, f32(1.5)])
    node("elem clamp", "Clip", [x, f32(-1), f32(1)])
    ones("elem ", {"exp": "Exp", "sin": "Sin", "erf": "Erf"}, x)
    ones("elem ", {"log": "Log", "sqrt": "Sqrt", "reciprocal": "Reciprocal"}, pos)
    node("elem powf 2.5", "Pow", [pos, f32(2.5)])
    ones("act ", {"relu": "Relu", "gelu": "Gelu", "sigmoid": "Sigmoid", "tanh": "Tanh", "softplus": "Softplus", "elu": "Elu",
                  "mish": "Mish", "hard_swish": "HardSwish"}, x)
    node("act gelu tanh", "Gelu", [x], approximate="tanh")
    node("act silu", "QuickGelu", [x], domain="com.microsoft", alpha=1.0)
    node("act leaky_relu", "LeakyRelu", [x], alpha=0.1)
    node("type f32 to f16", "Cast", [x], to=T.FLOAT16)
    node("type f16 to f32", "Cast", [o.half], to=T.FLOAT)
    node("type f32 to i32", "Cast", [x], to=T.INT32)
    node("reduce sum all", "ReduceSum", [x])
    for name, op, axis in [("sum last axis", "ReduceSum", -1), ("sum first axis", "ReduceSum", 0), ("mean middle axis", "ReduceMean", 1),
                           ("max last axis", "ReduceMax", -1), ("prod last axis", "ReduceProd", -1), ("norm L2 last axis", "ReduceL2", -1),
                           ("logsumexp last axis", "ReduceLogSumExp", -1)]:
        node(f"reduce {name}", op, [x, i64(axis)])
    node("reduce argmax last axis", "ArgMax", [x], axis=-1)
    node("scan cumsum last axis", "CumSum", [x, np.int64(-1)])
    node("scan cumsum 16.8M", "CumSum", [o.line, np.int64(0)])
    node("norm softmax", "Softmax", [x], axis=-1)
    node("norm log_softmax", "LogSoftmax", [x], axis=-1)
    node("norm layer_norm", "LayerNormalization", [x, o.w, o.s], epsilon=1e-5)
    node("norm rms_norm", "SimplifiedLayerNormalization", [x, o.w], epsilon=1e-6, axis=-1)
    node("move transpose", "Transpose", [x], perm=[0, 2, 1])
    node("move concat", "Concat", [x, y], axis=1)
    node("move pad", "Pad", [x, pad2()])
    node("move flip", "Slice", [x, i64(-1), i64(-1 << 60), i64(1), i64(-1)])
    node("move triu", "Trilu", [x], upper=1)
    node("move repeat", "Tile", [x, i64(2, 1, 1)])
    node("index gather", "GatherElements", [x, o.at], axis=1)
    node("index scatter_add", "ScatterElements", [x, o.at, y], axis=1, reduction="add")
    node("index scatter amax", "ScatterElements", [x, o.at, y], axis=1, reduction="max")
    node("index embedding", "Gather", [o.table, o.tokens])
    node("index nonzero", "NonZero", [mask], view=lambda y: y[0])
    node("sort sort last axis", "TopK", [x, i64(1024)], outs=2, largest=0)
    node("sort topk 50", "TopK", [x, i64(50)], outs=2)
    node("sort sort 4M", "TopK", [o.flat, i64(4_000_000)], outs=2, largest=0)
    node("random normal", "RandomNormal", [], shape=BIG)
    node("random uniform", "RandomUniform", [], shape=BIG)
    node("random bernoulli", "Bernoulli", [x.map(lambda x: np.full_like(x, 0.5))])


def products():
    o = ops.products()
    for n, (p, q) in o.square.items():
        node(f"matmul {n}", "MatMul", [p, q])
        if n < 4096 and dev != "cpu":
            node(f"matmul f16 {n}", "MatMul", [cast(p, "f16"), cast(q, "f16")])
    node("matmul linear 16x1024, 1024 to 4096", "MatMul", [o.x, o.w])
    if dev != "cpu":
        node("matmul f16 linear 16x1024, 1024 to 4096", "MatMul", [cast(o.x, "f16"), cast(o.w, "f16")])
    node("matmul matrix by vector 4096", "MatMul", [o.p, o.v])
    node("matmul batch 4096 of 64", "MatMul", list(o.batch))
    node("matmul scores 8x16 heads, 1024", "MatMul", [o.q, o.kt])
    node("attention 8x16 heads, 1024", "Attention", [o.q, o.k, o.values])
    node("attention causal 8x16 heads, 1024", "Attention", [o.q, o.k, o.values], is_causal=1)
    node("matmul dot 16.8M", "MatMul", [o.a, o.c])


def conv(name, x, w, pad, stride, dilation, groups, op="Conv"):
    k = len(w().shape) - 2 if b.wants(name) else 2
    node(name, op, [x, w], pads=[pad] * 2 * k, strides=[stride] * k, dilations=[dilation] * k, group=groups)


def convolutions():
    for i, (name, _, _, *how) in enumerate(ops.CONV):
        x, w = ops.conv(i)
        conv(name, x, w, *how)
        if dev != "cpu":
            conv(name.replace(" ", " f16 ", 1), cast(x, "f16"), cast(w, "f16"), *how)


def cells(op, x, weights, dirs):
    """Layers over `[time, batch, features]`, with the gates in the order of ONNX."""
    gates, order = {"LSTM": (4, [0, 3, 1, 2]), "GRU": (3, [1, 0, 2]), "RNN": (1, [0])}[op]

    def turned(k):
        def f(*w):
            h = w[0].shape[0] // gates
            return np.stack([np.concatenate([v[g * h : (g + 1) * h] for g in order]) for v in w])
        return f

    inputs = [x.map(lambda x: np.ascontiguousarray(x.swapaxes(0, 1)))]
    for l in range(0, len(weights), dirs):
        for k in (0, 1):
            inputs.append(weights[l][k].map(turned(k), *(w[k] for w in weights[l + 1 : l + dirs])))
        both = lambda *w: np.concatenate([turned(2)(*w[:dirs]), turned(3)(*w[dirs:])], 1)
        biases = [w[k] for k in (2, 3) for w in weights[l : l + dirs]]
        inputs.append(biases[0].map(both, *biases[1:]))

    def make(names):
        hidden = weights[0][1]().shape[1]
        nodes, consts, x = [], {"flat": i64(0, 0, -1)}, names[0]
        more = {"GRU": dict(linear_before_reset=1)}.get(op, {})
        for l in range(len(weights) // dirs):
            way = "bidirectional" if dirs == 2 else "forward"
            nodes.append(helper.make_node(op, [x, *names[1 + 3 * l : 4 + 3 * l]], [f"h{l}"], hidden_size=hidden, direction=way, **more))
            nodes.append(helper.make_node("Transpose", [f"h{l}"], [f"t{l}"], perm=[0, 2, 1, 3]))
            nodes.append(helper.make_node("Reshape", [f"t{l}", "flat"], [f"x{l}"]))
            x = f"x{l}"
        return nodes, consts, x

    return make, inputs, lambda y: y.swapaxes(0, 1)


def recurrent(name, op, x, weights, dirs):
    if b.wants(name):
        graph(name, *cells(op, x, weights, dirs))


def pairs(z):
    return z.map(lambda z: np.stack([z.real, z.imag], -1).astype(np.float32))


def dft(name, x, axis, **o):
    """The complex numbers as pairs. The axis is an attribute up to version 19 and an input after."""
    node(name, "DFT", [x, None, np.int64(axis)], **o)


def images():
    o = ops.images()
    conv("conv2d transposed 4x4 stride 2", o.cx, o.cw, 1, 2, 1, 1, "ConvTranspose")
    x = o.x
    two = dict(kernel_shape=[2, 2], strides=[2, 2])
    node("pool max 2x2", "MaxPool", [x], **two)
    node("pool max 3x3 stride 2", "MaxPool", [x], kernel_shape=[3, 3], strides=[2, 2])
    node("pool avg 2x2", "AveragePool", [x], **two)
    node("pool global average", "GlobalAveragePool", [x])
    node("norm group_norm 32", "GroupNormalization", [x, o.s, o.t], num_groups=32, epsilon=1e-5)
    twice = [x, None, np.array([1, 1, 2, 2], np.float32)]
    node("resize nearest x2", "Resize", twice, mode="nearest", nearest_mode="floor", coordinate_transformation_mode="asymmetric")
    node("resize bilinear x2", "Resize", twice, mode="linear", **HALF)
    node("resize bicubic x2", "Resize", twice, mode="cubic", cubic_coeff_a=-0.75, **HALF)
    node("move pixel_shuffle", "DepthToSpace", [x], blocksize=2, mode="CRD")
    node("move permute NCHW to NHWC", "Transpose", [x], perm=[0, 2, 3, 1])
    recurrent("recurrent LSTM 2x512 bidirectional", "LSTM", o.seq, o.lstm, 2)
    sound = o.audio.map(lambda x: x[..., None])
    node("fft STFT 8x30 s", "STFT", [sound, np.int64(160), o.window, np.int64(400)], onesided=1)
    dft("fft complex 4096x1024", pairs(o.z), 1)
    for n in (64, 512, 1024, 2048, 4096):
        size = "256x64" if n == 64 else str(n)
        _, _, spd, near = ops.systems(n)
        node(f"linalg inverse {size}", "Inverse", [spd], domain="com.microsoft")
        node(f"linalg det {size}", "Det", [near])


def elementwise():
    o = ops.elementwise()
    x, y, pos, mask = o.x, o.y, o.pos, o.mask
    ones("trig ", {"cos": "Cos", "tan": "Tan", "atan": "Atan", "sinh": "Sinh", "cosh": "Cosh", "asinh": "Asinh"}, x)
    ones("trig ", {"asin": "Asin", "acos": "Acos", "atanh": "Atanh"}, o.unit)
    node("trig acosh", "Acosh", [o.over])
    ones("math ", {"neg": "Neg", "abs": "Abs", "sign": "Sign", "floor": "Floor", "ceil": "Ceil", "round": "Round"}, x)
    ones("math ", {"sub": "Sub", "minimum": "Min"}, x, y)
    node("math fmod", "Mod", [x, pos], fmod=1)
    node("logic equal", "Equal", [x, y])
    node("logic less or equal scalar", "LessOrEqual", [x, f32(0.5)])
    node("logic is_nan", "IsNaN", [x])
    node("logic any", "ReduceMax", [mask])
    node("logic all", "ReduceMin", [mask])
    node("logic all last axis", "ReduceMin", [mask, LAST])
    node("logic and", "And", [mask, o.part])
    node("logic not", "Not", [mask])
    node("act celu", "Celu", [x], alpha=1.5)
    node("act selu", "Selu", [x])
    node("act prelu", "PRelu", [x, o.slope.map(lambda s: s[:, None])])
    node("act hard_shrink", "Shrink", [x], lambd=0.5)
    node("act soft_shrink", "Shrink", [x], lambd=0.5, bias=0.5)
    node("act softsign", "Softsign", [x])
    node("act hard_sigmoid", "HardSigmoid", [x], alpha=1 / 6, beta=0.5)


def integers():
    o = ops.integers()
    x, y = o.x, o.y
    ones("int ", {"add": "Add", "mul": "Mul", "div_trunc": "Div", "remainder": "Mod", "maximum": "Max", "greater": "Greater",
                  "and": "BitwiseAnd", "or": "BitwiseOr", "xor": "BitwiseXor"}, x, y)
    node("int add scalar", "Add", [x, np.int32(3)])
    node("int not", "BitwiseNot", [x])
    # Shifts take unsigned numbers only: the same bits.
    bits = [v.map(lambda v: v.astype(np.uint32)) for v in (x, o.by)]
    for name, way in ("left", "LEFT"), ("right", "RIGHT"):
        node(f"int shift {name}", "BitShift", bits, view=lambda y: y.view(np.int32), direction=way)
    node("int to f32", "Cast", [x], to=T.FLOAT)
    node("int to u8", "Cast", [x], to=T.UINT8)
    node("int sum last axis", "ReduceSum", [y, LAST])
    node("int max last axis", "ReduceMax", [x, LAST])
    node("int cumsum last axis", "CumSum", [y, np.int64(-1)])
    node("int sort last axis", "TopK", [x, i64(1024)], outs=2, largest=0)


def other_types():
    for name, ty in ("f16", T.FLOAT16), ("bf16", T.BFLOAT16), ("f64", T.DOUBLE):
        if not b.family(name) or (name == "f64" and dev != "cpu"):
            continue
        o = ops.other_types(name)
        x, y, w, s = (cast(v, name) for v in (o.x, o.y, o.w, o.s))
        scalar = cast(ops.const(np.float32([1.5])), name)()[0]
        node(f"{name} add", "Add", [x, y])
        node(f"{name} mul", "Mul", [x, y])
        node(f"{name} add scalar", "Add", [x, scalar])
        node(f"{name} exp", "Exp", [x])
        node(f"{name} gelu", "Gelu", [x])
        node(f"{name} silu", "QuickGelu", [x], domain="com.microsoft", alpha=1.0)
        node(f"{name} sum last axis", "ReduceSum", [x, LAST])
        node(f"{name} softmax", "Softmax", [x], axis=-1)
        node(f"{name} layer_norm", "LayerNormalization", [x, w, s], epsilon=1e-5)
        node(f"{name} rms_norm", "SimplifiedLayerNormalization", [x, w], epsilon=1e-6, axis=-1)
        node(f"{name} transpose", "Transpose", [x], perm=[0, 2, 1])
        node(f"{name} concat", "Concat", [x, y], axis=1)
        node(f"{name} to f32", "Cast", [x], to=T.FLOAT)
        node(f"{name} from f32", "Cast", [o.x], to=ty)
        if name != "f16":
            for n, (p, q) in o.square.items():
                node(f"{name} matmul {n}", "MatMul", [cast(p, name), cast(q, name)])
            conv(f"{name} conv2d 3x3 2x320x64x64", cast(o.cx, name), cast(o.cw, name), 1, 1, 1, 1)


def reductions():
    o = ops.reductions()
    x = o.x
    ones("reduce ", {"max all": "ReduceMax", "mean all": "ReduceMean"}, x)
    node("reduce min first axis", "ReduceMin", [x, i64(0)])
    node("reduce argmin middle axis", "ArgMin", [x], axis=1)
    node("reduce sum two axes", "ReduceSum", [x, i64(1, 2)])
    node("reduce max with indices", "TopK", [x, i64(1)], outs=2, out=1)
    node("reduce norm L1 last axis", "ReduceL1", [x, LAST])
    node("reduce logsumexp first axis", "ReduceLogSumExp", [x, i64(0)])
    node("scan cumsum middle axis", "CumSum", [x, np.int64(1)])
    node("scan cumprod last axis", "CumProd", [o.near, np.int64(-1)])
    node("sort argsort last axis", "TopK", [x, i64(1024)], outs=2, out=1, largest=0)
    node("sort sort descending middle axis", "TopK", [x, i64(1024)], outs=2, axis=1)
    node("sort topk 5", "TopK", [x, i64(5)], outs=2)
    node("sort unique 4M", "Unique", [o.whole.map(lambda x: x.astype(np.int64))], outs=4)
    node("norm softmax middle axis", "Softmax", [x], axis=1)
    node("norm normalize L2", "LpNormalization", [x], axis=-1, p=2)


def indices():
    o = ops.indices()
    x, y, few = o.x, o.y, o.few
    node("index select middle axis", "Gather", [x, few], axis=1)
    node("index select last axis", "Gather", [x, few], axis=2)
    wide = few.map(lambda i: np.broadcast_to(i[:, None], (16, 512, 1024)).copy())
    node("index copy middle axis", "ScatterElements", [x, wide, o.half], axis=1)
    node("index add middle axis", "ScatterElements", [x, wide, o.half], axis=1, reduction="add")
    node("index scatter replace", "ScatterElements", [x, o.at, y], axis=1)
    node("index gather random", "GatherElements", [x, o.any], axis=1)
    node("index scatter_add random", "ScatterElements", [x, o.any, y], axis=1, reduction="add")
    node("index scatter amax random", "ScatterElements", [x, o.any, y], axis=1, reduction="max")
    node("index scatter replace random", "ScatterElements", [x, o.any, y], axis=1)
    node("index mask_select", "Compress", [x, o.mask.map(lambda m: m.reshape(-1))])
    node("index gather_nd", "GatherND", [x, o.i.map(lambda i, j: np.stack([i, j], 1).astype(np.int64), o.j)])
    node("index one_hot", "OneHot", [o.classes.map(lambda c: c.astype(np.int64)), np.int64(256), np.array([0, 1], np.float32)])
    cut = lambda name, start, end, axes, steps: node(name, "Slice", [x, i64(*start), i64(*end), i64(*axes), i64(*steps)])
    cut("index slice step 2", (0, 0), (1024, 1024), (1, 2), (2, 2))
    cut("move narrow", (100,), (900,), (2,), (1,))
    cut("move flip last axis", (-1,), (-1 << 60,), (2,), (-1,))
    node("move expand", "Expand", [x.map(lambda x: x[:1].copy()), i64(*BIG)])
    node("move stack", "Concat", [v.map(lambda v: v[:, None]) for v in (x, y)], axis=1)
    node("move concat last axis", "Concat", [x, y], axis=-1)
    node("move tril", "Trilu", [x], upper=0)
    for name in ("reflect", "edge"):
        node(f"move pad {name}", "Pad", [x, pad2()], mode=name)
    node("move pad circular", "Pad", [x, pad2()], mode="wrap")
    # Their sizes are inputs, or they would be computed once and for all when the graph is read.
    shape = ops.const(i64(*BIG))
    fill = lambda v: helper.make_tensor("v", T.FLOAT, [1], [v])
    node("make zeros", "ConstantOfShape", [shape], value=fill(0.0))
    node("make full", "ConstantOfShape", [shape], value=fill(1.5))
    node("make arange 16.8M", "Range", [ops.const(np.int32(v)) for v in (0, 1 << 24, 1)])
    node("make eye 4096", "EyeLike", [ops.const(np.zeros((4096, 4096), np.float32))])
    if dev == "cpu":  # it copies nothing: only NumPy would be timed
        b.missing("make from host memory")
    else:
        b.run("make from host memory", lambda: ort.OrtValue.ortvalue_from_numpy(np.full(BIG, 1.0, np.float32), dev, 0),
              prepare=lambda f, _: (lambda: f().numpy()) if b.checks is not None or "--sizes" in b.flags else f)
    node("random dropout", "Dropout", [x, f32(0.1), ops.const(np.bool_(True))])
    node("random categorical 4096x1024", "Multinomial", [o.weights.map(np.log)], sample_size=1)


def layers():
    o = ops.layers()
    x = o.x
    fixed = [ops.const(np.full(64, v, np.float32)) for v in (1, 0, 0, 1)]
    node("norm batch_norm training", "BatchNormalization", [x, *fixed], outs=3, training_mode=1)
    node("norm batch_norm inference", "BatchNormalization", [x, *fixed])
    node("norm instance_norm", "InstanceNormalization", [x, o.w, o.s])
    node("norm local_response 5", "LRN", [x], size=5)
    two = dict(kernel_shape=[2, 2], strides=[2, 2])
    # ONNX counts the positions of a maximum over the whole tensor, not inside its image.
    base = np.arange(16 * 64, dtype=np.int64).reshape(16, 64, 1, 1) * 224 * 224
    node("pool max with indices 2x2", "MaxPool", [x], view=lambda y: y - base, outs=2, out=1, **two)

    def best(x):
        at = np.arange(x.size, dtype=np.int64).reshape(x.shape)
        blocks = lambda v: v.reshape(16, 64, 112, 2, 112, 2).swapaxes(3, 4).reshape(16, 64, 112, 112, 4)
        x, at = blocks(x), blocks(at)
        k = x.argmax(-1)[..., None]
        return np.take_along_axis(x, k, -1)[..., 0], np.take_along_axis(at, k, -1)[..., 0]

    node("pool max_unpool 2x2", "MaxUnpool", [x.map(lambda x: best(x)[0]), x.map(lambda x: best(x)[1])], **two)
    node("pool avg 3x3 stride 1", "AveragePool", [x], kernel_shape=[3, 3], pads=[1] * 4, count_include_pad=1)
    node("pool max 5x5 stride 1", "MaxPool", [x], kernel_shape=[5, 5], pads=[2] * 4)
    node("pool adaptive avg 7x7", "AveragePool", [x], kernel_shape=[32, 32], strides=[32, 32])
    node("pool L2 2x2", "LpPool", [x], p=2, **two)
    node("pool max 1d 2", "MaxPool", [o.line], kernel_shape=[2], strides=[2])
    node("move pixel_unshuffle", "SpaceToDepth", [x], view=lambda y: y.reshape(16, 4, 64, 112, 112).swapaxes(1, 2), blocksize=2)

    def unfold(x):
        x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        return np.stack([x[:, :, i : i + 224, j : j + 224] for i in range(3) for j in range(3)], 2).reshape(4, 576, -1)

    node("move fold 3x3", "Col2Im", [o.part.map(unfold), i64(224, 224), i64(3, 3)], pads=[1] * 4)
    half = [x, None, np.array([1, 1, 0.5, 0.5], np.float32)]
    node("resize bilinear half", "Resize", half, mode="linear", **HALF)
    node("resize bilinear antialias half", "Resize", half, mode="linear", antialias=1, exclude_outside=1, **HALF)
    o = ops.recurrent()
    recurrent("recurrent GRU 2x512 bidirectional", "GRU", o.x, o.gru, 2)
    recurrent("recurrent RNN 2x512 bidirectional", "RNN", o.x, o.rnn, 2)
    recurrent("recurrent GRU 2x1024 bidirectional", "GRU", o.wide, o.wide_gru, 2)
    recurrent("recurrent LSTM 2x1024 bidirectional", "LSTM", o.wide, o.wide_lstm, 2)
    recurrent("recurrent LSTM 1x128 batch 1", "LSTM", o.short, o.lstm, 1)
    o = ops.more_conv()
    for (name, _, _, *how), (x, w) in zip(ops.MORE_CONV, o.plain):
        conv(name, x, w, *how)
    conv("conv1d transposed 16 stride 8", *o.transposed, 4, 8, 1, 1, "ConvTranspose")
    node("conv2d deformable 3x3 4x64x64x64", "DeformConv", [o.x, o.w, o.offset, None, o.keep], kernel_shape=[3, 3], pads=[1] * 4)


def pictures():
    o = ops.samples()
    for name, mode, edge in ("bilinear", "linear", "zeros"), ("nearest", "nearest", "border"), ("bicubic", "cubic", "reflection"):
        node(f"sample grid {name}", "GridSample", [o.x, o.grid], mode=mode, padding_mode=edge)
    node("sample affine_grid 8x256x256", "AffineGrid", [o.theta, i64(8, 32, 256, 256)])
    where = o.batch.map(lambda i: i.astype(np.int64))
    node("sample roi_align 1000 boxes", "RoiAlign", [o.x, o.boxes, where], output_height=7, output_width=7, sampling_ratio=2, **HALF)
    boxes, scores = o.boxes.map(lambda x: x[None]), o.scores.map(lambda x: x[None, None])
    node("sample nms 1000 boxes", "NonMaxSuppression", [boxes, scores, i64(1000), f32(0.5)], view=lambda y: y[:, 2])
    o = ops.transforms()
    real = o.x.map(lambda x: x[..., None])
    dft("fft inverse 4096x1024", pairs(o.z), 1, inverse=1)
    if dev == "cuda":
        node("fft real 4096x1024", "Rfft", [o.x], domain="com.microsoft", signal_ndim=1, normalized=0, onesided=1)
    else:
        dft("fft real 4096x1024", real, 1, onesided=1)
    dft("fft complex 1024x1000", pairs(o.thousand), 1)
    dft("fft complex prime 64x1021", pairs(o.prime), 1)
    dft("fft complex 1M points", pairs(o.long), 1)


def more_products():
    o = ops.tensors()
    for e, t in {"bij,bjk->bik": (o.x, o.y), "bij,bij->b": (o.x, o.y), "bii->b": (o.x,), "bqhd,bkhd->bhqk": (o.q, o.k), "i,j->ij": (o.u, o.v)}.items():
        node(f"einsum {e}", "Einsum", list(t), equation=e)
    node("linalg det 256 of 32", "Det", [o.a])
    node("attention masked 8x16 heads, 1024", "Attention", [o.heads, o.heads, o.heads, o.keep])
    node("attention 1 token against 2048", "Attention", [o.one, o.past, o.past])
    node("matmul vector by matrix 4096", "MatMul", [o.row, o.square])
    node("matmul thin 4096x32x4096", "MatMul", [o.thin, o.flat])
    node("matmul long inner 32x65536x32", "MatMul", [o.long, o.tall])
    node("matmul i32 1024", "MatMul", [o.whole, o.whole])


def losses():
    o = ops.losses()
    node("loss cross_entropy", "SoftmaxCrossEntropyLoss", [o.x, o.group])
    node("loss nll", "NegativeLogLikelihoodLoss", [o.log_p, o.group])


def small():
    for size, x, w, mask, at, _ in ops.small():
        n = 10 if size == "128x10" else 256
        m = 128 if size == "128x10" else 64
        consts = {"scale": np.ones(n, np.float32), "shift": np.zeros(n, np.float32), "last": LAST, "rate": f32(0.99),
                  "five": i64(5), "end": i64(5 + m), "zero": i64(0)}
        # Each step as `(node, inputs, attributes)`: `y` is the result of the one before, `t` that of the first node of two.
        two = lambda op, i: [(op, i, {}), ("Add", ["x", "t"], {})]
        table = {
            "add": [("Add", ["y", "x"], {})],
            "mul scalar": [("Mul", ["y", "rate"], {})],
            "tanh": [("Tanh", ["y"], {})],
            "gelu": [("Gelu", ["y"], {})],
            "where": [("Where", ["mask", "y", "x"], {})],
            "softmax": [("Softmax", ["y"], {})],
            "log_softmax": [("LogSoftmax", ["y"], {})],
            "layer_norm": [("LayerNormalization", ["y", "scale", "shift"], {})],
            "sum and add": two("ReduceSum", ["y", "last"]),
            "sum all and add": two("ReduceSum", ["y"]),
            "max and add": two("ReduceMax", ["y", "last"]),
            "matmul": [("MatMul", ["y", "w"], {})],
            "index select": [("Gather", ["y", "at"], {})],
            "concat and narrow": [("Concat", ["y", "x"], dict(axis=0)), ("Slice", ["t", "five", "end", "zero"], {})],
        }
        for what, steps in table.items():
            extra = {"mask": mask, "w": w, "at": at}
            used = [k for k in extra if any(k in i for _, i, _ in steps)]

            def make(names, steps=steps, used=used):
                known = {"x": names[0], "y": names[0], **dict(zip(used, names[1:]))}
                nodes = []
                for k in range(100):
                    for j, (op, inputs, attrs) in enumerate(steps):
                        last = j == len(steps) - 1
                        out = f"y{k}" if last else f"t{k}"
                        nodes.append(helper.make_node(op, [known.get(i, i) for i in inputs], [out], **attrs))
                        known["y" if last else "t"] = out
                needed = {i for n in nodes for i in n.input}
                return nodes, {k: v for k, v in consts.items() if k in needed}, "y99"

            graph(f"small 100 {what} {size}", make, [x, *(extra[k] for k in used)])


for part in (basic, products, convolutions, images, elementwise, integers, other_types, reductions, indices, layers, pictures, more_products, losses, small):
    part()
b.rest()
