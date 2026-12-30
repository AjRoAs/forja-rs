"""Gradients of ONNX models in PyTorch, for `TrainingSession`: one node each, and whole models.

Needs numpy, onnx, onnxscript, safetensors, torch and torchvision. Writes tests/data/onnx_train.safetensors, which holds each
model as the bytes of its file, and reads mnist-12 of the ONNX model zoo from tests/data.

    python scripts/gen_onnx_train_fixtures.py
"""

import io
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
import torchvision
from onnx import TensorProto, helper, numpy_helper
from safetensors.torch import save_file

DATA = Path(__file__).resolve().parent.parent / "tests/data"
out = {}
rng = np.random.default_rng(3)


def bytes_of(model):
    onnx.checker.check_model(model)
    return torch.frombuffer(bytearray(model.SerializeToString()), dtype=torch.uint8).clone()


def f(*shape, lo=None, hi=None):
    """Values for a trained input: normal, or uniform in a range."""
    v = rng.standard_normal(shape) if lo is None else rng.uniform(lo, hi, shape)
    return v.astype(np.float32)


def ints(*v):
    return np.array(v, dtype=np.int64)


def scalar(v):
    return np.array(v, dtype=np.float32)


class Fixed:
    """An input that is not trained."""

    def __init__(self, value):
        self.value = np.asarray(value)


def case(name, op, inputs, torch_fn, opset=20, outputs=1, unused=0, **attrs):
    """`op` with the arrays of `inputs` as trained initializers, but for those `Fixed` and the `None`, which are left
    out. The last `unused` outputs of the node are not compared."""
    inits, params = [], []
    for i, value in enumerate(inputs):
        if value is None:
            continue
        fixed = isinstance(value, Fixed)
        value = value.value if fixed else value
        inits.append(numpy_helper.from_array(np.asarray(value), f"{'c' if fixed else 'p'}{i}"))
        if not fixed:
            params.append((f"p{i}", torch.tensor(value, requires_grad=True)))
    names = [f"y{i}" for i in range(outputs)]
    given = ["" if v is None else f"{'c' if isinstance(v, Fixed) else 'p'}{i}" for i, v in enumerate(inputs)]
    node = helper.make_node(op, given, names + [f"u{i}" for i in range(unused)], name=name, **attrs)
    results = torch_fn(*(p for _, p in params))
    results = results if isinstance(results, (tuple, list)) else [results]
    assert len(results) == outputs
    infos = [helper.make_tensor_value_info(n, TensorProto.FLOAT, r.shape) for n, r in zip(names, results)]
    graph = helper.make_graph([node], name, [], infos, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)
    keep(f"op.{name}", model, [], results, params)


def keep(key, model, inputs, results, params):
    """The loss is the sum of the results times fixed numbers."""
    out[f"{key}.model"] = bytes_of(model)
    for i, x in enumerate(inputs):
        out[f"{key}.input.{i}"] = x.detach().int() if x.dtype == torch.int64 else x.detach().contiguous().clone()
    loss = 0
    for i, y in enumerate(results):
        g = torch.tensor(f(*y.shape))
        out[f"{key}.seed.{i}"] = g
        out[f"{key}.output.{i}"] = y.detach().contiguous().clone()
        loss = loss + (y * g).sum()
    grads = torch.autograd.grad(loss, [p for _, p in params])
    for (name, _), grad in zip(params, grads):
        out[f"{key}.grad.{name}"] = grad.contiguous().clone()


def operators():
    x = lambda: f(3, 4)
    pos = lambda: f(3, 4, lo=0.2, hi=3)
    unary = {
        "Identity": lambda x: x * 1, "Neg": torch.neg, "Abs": torch.abs, "Exp": torch.exp, "Sin": torch.sin,
        "Cos": torch.cos, "Erf": torch.erf, "Relu": F.relu, "Sigmoid": torch.sigmoid, "Tanh": torch.tanh,
        "Softplus": F.softplus, "Softsign": F.softsign, "HardSwish": F.hardswish, "Mish": F.mish,
        "Selu": F.selu,
    }
    for op, fn in unary.items():
        case(op, op, [x()], fn)
    for op, fn in {"Log": torch.log, "Sqrt": torch.sqrt, "Reciprocal": torch.reciprocal}.items():
        case(op, op, [pos()], fn)
    case("LeakyRelu", "LeakyRelu", [x()], lambda x: F.leaky_relu(x, 0.1), alpha=0.1)
    case("Elu", "Elu", [x()], lambda x: F.elu(x, 1.5), alpha=1.5)
    case("Celu", "Celu", [x()], lambda x: F.celu(x, 1.5), alpha=1.5)
    case("HardSigmoid", "HardSigmoid", [x() * 3], lambda x: (x / 6 + 0.5).clamp(0, 1), alpha=1 / 6, beta=0.5)
    case("Swish", "Swish", [x()], lambda x: x * torch.sigmoid(1.5 * x), opset=24, alpha=1.5)
    case("Gelu", "Gelu", [x()], F.gelu)
    case("Gelu.tanh", "Gelu", [x()], lambda x: F.gelu(x, approximate="tanh"), approximate="tanh")
    case("PRelu", "PRelu", [f(2, 3, 4), f(3, 1)], lambda x, a: torch.where(x > 0, x, a * x))

    # Shapes that broadcast to both sides.
    for op, fn in {"Add": torch.add, "Sub": torch.sub, "Mul": torch.mul, "Div": torch.div}.items():
        case(op, op, [f(3, 1, 4), f(2, 1, lo=0.5, hi=2)], fn)
    for op, fn in {"Max": torch.maximum, "Min": torch.minimum}.items():
        case(op, op, [f(3, 4), f(4), f(3, 1)], lambda a, b, c, fn=fn: fn(fn(a, b), c))
    case("Sum", "Sum", [f(3, 4), f(4), f(3, 1)], lambda a, b, c: a + b + c)
    case("Mean", "Mean", [f(3, 4), f(4), f(3, 1)], lambda a, b, c: (a + b + c) / 3)
    for name, e in {"2": 2.0, "half": 0.5, "minus": -1.5}.items():
        case(f"Pow.{name}", "Pow", [pos(), Fixed(scalar(e))], lambda x, e=e: x**e)
    e = f(4)
    case("Pow.many", "Pow", [pos(), Fixed(e)], lambda x: x ** torch.tensor(e))
    case("Clip", "Clip", [x(), Fixed(scalar(-0.5)), Fixed(scalar(0.7))], lambda x: x.clamp(-0.5, 0.7))
    case("Cast", "Cast", [x()], lambda x: x.half().float(), to=TensorProto.FLOAT16)
    cond = rng.random((3, 4)) < 0.5
    case("Where", "Where", [Fixed(cond), f(3, 4), f(4)], lambda a, b: torch.where(torch.tensor(cond), a, b))

    case("MatMul", "MatMul", [f(2, 3, 4), f(4, 5)], torch.matmul)
    case("MatMul.vector", "MatMul", [f(4), f(2, 4, 3)], torch.matmul)
    case("Gemm", "Gemm", [f(4, 3), f(5, 4), f(5)], lambda a, b, c: 0.5 * a.T @ b.T + 2 * c,
         alpha=0.5, beta=2.0, transA=1, transB=1)
    case("Einsum", "Einsum", [f(2, 3, 4), f(2, 4, 5)], lambda a, b: torch.einsum("bij,bjk->bik", a, b),
         equation="bij,bjk->bik")
    case("Softmax", "Softmax", [f(2, 3, 4)], lambda x: x.softmax(1), axis=1)
    case("Softmax.11", "Softmax", [f(2, 3, 4)], lambda x: x.reshape(2, 12).softmax(1).reshape(2, 3, 4),
         opset=11, axis=1)
    case("LogSoftmax", "LogSoftmax", [f(2, 3, 4)], lambda x: x.log_softmax(-1))

    case("Conv", "Conv", [f(2, 4, 7, 6), f(6, 2, 3, 2), f(6)],
         lambda x, w, b: F.conv2d(x, w, b, (2, 1), (1, 0), (1, 2), 2),
         group=2, strides=[2, 1], pads=[1, 0, 1, 0], dilations=[1, 2])
    case("Conv.same", "Conv", [f(1, 2, 5, 5), f(3, 2, 2, 2)], lambda x, w: F.conv2d(F.pad(x, (0, 1, 0, 1)), w),
         auto_pad="SAME_UPPER")
    case("Conv.1d", "Conv", [f(2, 3, 9), f(3, 1, 3), f(3)], lambda x, w, b: F.conv1d(x, w, b, groups=3), group=3)
    case("ConvTranspose", "ConvTranspose", [f(2, 4, 4, 3), f(4, 3, 3, 3), f(3)],
         lambda x, w, b: F.conv_transpose2d(x, w, b, 2, 1, 1),
         strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1])
    case("MaxPool", "MaxPool", [f(2, 3, 7, 7)], lambda x: F.max_pool2d(x, 3, 2, 1),
         kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
    case("MaxPool.ceil", "MaxPool", [f(1, 2, 6, 6)], lambda x: F.max_pool2d(x, 3, 2, ceil_mode=True),
         kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1)
    for name, count in {"AveragePool": 0, "AveragePool.pads": 1}.items():
        case(name, "AveragePool", [f(2, 3, 6, 6)],
             lambda x, count=count: F.avg_pool2d(x, 3, 2, 1, count_include_pad=bool(count)),
             kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], count_include_pad=count)
    case("GlobalAveragePool", "GlobalAveragePool", [f(2, 3, 4, 5)], lambda x: x.mean((2, 3), True))
    case("GlobalMaxPool", "GlobalMaxPool", [f(2, 3, 4, 5)], lambda x: x.amax((2, 3), True))

    mean, var = f(3), f(3, lo=0.5, hi=2)
    case("BatchNormalization", "BatchNormalization", [f(2, 3, 4, 4), f(3), f(3), Fixed(mean), Fixed(var)],
         lambda x, w, b: F.batch_norm(x, torch.tensor(mean), torch.tensor(var), w, b, False, 0.1, 1e-3), epsilon=1e-3)
    # With its scale and shift fixed it goes another way.
    w, b = f(3), f(3)
    case("BatchNormalization.fixed", "BatchNormalization", [f(2, 3, 4, 4), *map(Fixed, (w, b, mean, var))],
         lambda x: F.batch_norm(x, *map(torch.tensor, (mean, var, w, b))))
    case("LayerNormalization", "LayerNormalization", [f(2, 3, 4), f(3, 4), f(3, 4)],
         lambda x, w, b: F.layer_norm(x, (3, 4), w, b), axis=1)
    case("LayerNormalization.scale", "LayerNormalization", [f(2, 3, 4), f(4)], lambda x, w: F.layer_norm(x, (4,), w))
    case("RMSNormalization", "RMSNormalization", [f(2, 3, 4), f(4)], lambda x, w: F.rms_norm(x, (4,), w, 1e-5), opset=23)
    case("InstanceNormalization", "InstanceNormalization", [f(2, 3, 4, 4), f(3), f(3)],
         lambda x, w, b: F.instance_norm(x, weight=w, bias=b))
    case("GroupNormalization", "GroupNormalization", [f(2, 4, 3, 3), f(4), f(4)],
         lambda x, w, b: F.group_norm(x, 2, w, b), opset=21, num_groups=2)
    case("LRN", "LRN", [f(2, 6, 3, 3)], lambda x: F.local_response_norm(x, 3, 0.1, 0.75, 1.5),
         size=3, alpha=0.1, beta=0.75, bias=1.5)
    case("LpNormalization", "LpNormalization", [f(3, 4)], lambda x: x / x.norm(dim=1, keepdim=True), axis=1, p=2)
    case("Dropout", "Dropout", [x()], lambda x: x * 1)

    case("Reshape", "Reshape", [f(2, 3, 4), Fixed(ints(0, -1))], lambda x: x.reshape(2, 12))
    case("Flatten", "Flatten", [f(2, 3, 4)], lambda x: x.reshape(6, 4), axis=2)
    case("Squeeze", "Squeeze", [f(2, 1, 4, 1), Fixed(ints(1))], lambda x: x.squeeze(1))
    case("Unsqueeze", "Unsqueeze", [f(2, 4), Fixed(ints(0, 2))], lambda x: x[None, :, None])
    case("Transpose", "Transpose", [f(2, 3, 4)], lambda x: x.permute(2, 0, 1), perm=[2, 0, 1])
    case("Expand", "Expand", [f(3, 1), Fixed(ints(2, 1, 4))], lambda x: x.expand(2, 3, 4))
    case("Tile", "Tile", [f(2, 3), Fixed(ints(2, 3))], lambda x: x.repeat(2, 3))
    case("Concat", "Concat", [f(2, 3), f(2, 1), f(2, 2)], lambda *x: torch.cat(x, 1), axis=1)
    case("Split", "Split", [f(5, 3), Fixed(ints(1, 4))], lambda x: x.split([1, 4]), outputs=2, axis=0)
    case("Slice", "Slice", [f(6, 5), *map(Fixed, (ints(5, 1), ints(0, 4), ints(0, 1), ints(-2, 1)))],
         lambda x: x[[5, 3, 1]][:, 1:4])
    case("Pad", "Pad", [f(2, 3), Fixed(ints(0, 1, 1, 2)), Fixed(scalar(0.5))], lambda x: F.pad(x, (1, 2, 0, 1), value=0.5))
    case("Pad.reflect", "Pad", [f(1, 2, 4), Fixed(ints(0, 0, 2, 0, 0, 1))], lambda x: F.pad(x, (2, 1), "reflect"),
         mode="reflect")
    case("Trilu", "Trilu", [f(4, 4), Fixed(np.array(1, dtype=np.int64))], lambda x: x.tril(1), upper=0)
    case("DepthToSpace", "DepthToSpace", [f(1, 8, 2, 3)], lambda x: F.pixel_shuffle(x, 2), blocksize=2, mode="CRD")
    case("SpaceToDepth", "SpaceToDepth", [f(1, 1, 4, 6)], lambda x: F.pixel_unshuffle(x, 2), blocksize=2)
    at = np.array([[0, 2], [2, -1]], dtype=np.int64)
    case("Gather", "Gather", [f(5, 3), Fixed(at)], lambda x: x[torch.tensor(at)])
    at2 = np.array([[0, 2, 2], [1, 0, 1]], dtype=np.int64)
    case("GatherElements", "GatherElements", [f(2, 3), Fixed(at2)], lambda x: x.gather(1, torch.tensor(at2)), axis=1)
    case("CumSum", "CumSum", [f(3, 4), Fixed(np.array(1, dtype=np.int64))], lambda x: x.cumsum(1))

    reductions = {
        "ReduceSum": lambda x: x.sum((0, 2)), "ReduceMean": lambda x: x.mean((0, 2)),
        "ReduceMax": lambda x: x.amax((0, 2)), "ReduceMin": lambda x: x.amin((0, 2)),
        "ReduceProd": lambda x: x.prod(2).prod(0), "ReduceL1": lambda x: x.abs().sum((0, 2)),
        "ReduceL2": lambda x: x.square().sum((0, 2)).sqrt(), "ReduceSumSquare": lambda x: x.square().sum((0, 2)),
        "ReduceLogSumExp": lambda x: x.logsumexp((0, 2)),
    }
    for op, fn in reductions.items():
        case(op, op, [f(2, 3, 4), Fixed(ints(0, 2))], fn, keepdims=0)
    labels, weights = np.array([[1, 0], [2, 1], [0, 2]], dtype=np.int64), f(3, lo=0.5, hi=2)
    case("SoftmaxCrossEntropyLoss", "SoftmaxCrossEntropyLoss", [f(3, 3, 2), Fixed(labels), Fixed(weights)],
         lambda x: F.cross_entropy(x, torch.tensor(labels), torch.tensor(weights), ignore_index=1), ignore_index=1)
    case("NegativeLogLikelihoodLoss", "NegativeLogLikelihoodLoss", [f(3, 3, 2), Fixed(labels)],
         lambda x: F.nll_loss(x, torch.tensor(labels)))


def blocks(t, order):
    """The parts of the first axis, one per gate, in another order."""
    return torch.cat([t.chunk(len(order))[i] for i in order])


def recurrent():
    """`[time, batch, input]`, with the weights of each direction first and the gates in the order of ONNX."""
    orders = {"LSTM": [0, 2, 3, 1], "GRU": [1, 0, 2], "RNN": [0]}

    def reference(op, x, w, r, b, *states):
        flat = []
        for d in range(w.shape[0]):
            flat += [blocks(w[d], orders[op]), blocks(r[d], orders[op])]
            flat += [blocks(half, orders[op]) for half in b[d].chunk(2)]
        fn = {"LSTM": torch.lstm, "GRU": torch.gru, "RNN": torch.rnn_tanh}[op]
        state = tuple(states) if op == "LSTM" else states[0]
        y, *last = fn(x, state, flat, True, 1, 0.0, False, w.shape[0] == 2, False)
        return [y.unflatten(2, (w.shape[0], -1)).transpose(1, 2), *last]

    for op, order in orders.items():
        g, attrs = len(order), {"linear_before_reset": 1} if op == "GRU" else {}
        for name, dirs in {op: 1, f"{op}.both": 2}.items():
            states = [f(dirs, 2, 4) for _ in range(2 if op == "LSTM" else 1)]
            case(name, op, [f(5, 2, 3), f(dirs, 4 * g, 3), f(dirs, 4 * g, 4), f(dirs, 8 * g), None, *states],
                 lambda *p, op=op: reference(op, *p), outputs=2 + (op == "LSTM"), hidden_size=4,
                 direction="bidirectional" if dirs == 2 else "forward", **attrs)

    def peepholes(x, w, r, b, h, c, p, lengths):
        """By hand: PyTorch has neither the peepholes nor the lengths."""
        b, (pi, po, pf), ys = b[0, :16] + b[0, 16:], p[0].chunk(3), []
        h, c = h[0], c[0]
        for t, step in enumerate(x):
            i, o, f, n = (step @ w[0].T + h @ r[0].T + b).chunk(4, 1)
            i, f = torch.sigmoid(i + pi * c), torch.sigmoid(f + pf * c)
            new = f * c + i * n.tanh()
            y = torch.sigmoid(o + po * new) * new.tanh()
            live = (t < lengths)[:, None]
            h, c = torch.where(live, y, h), torch.where(live, new, c)
            ys.append(torch.where(live, y, 0.0))
        return torch.stack(ys)[:, None], h[None], c[None]

    for name, lengths in {"LSTM.peepholes": [5, 5], "LSTM.lengths": [5, 3]}.items():
        case(name, "LSTM", [f(5, 2, 3), f(1, 16, 3), f(1, 16, 4), f(1, 32), Fixed(np.array(lengths, dtype=np.int32)),
                            f(1, 2, 4), f(1, 2, 4), f(1, 12)],
             lambda *p, n=lengths: peepholes(*p, torch.tensor(n)), outputs=3, hidden_size=4)


def later_operators():
    """Added after the models, not to change the numbers of the cases before."""
    unit, x = lambda: f(3, 4, lo=-0.9, hi=0.9), lambda: f(3, 4)
    for op, (values, fn) in {
        "Tan": (unit, torch.tan), "Asin": (unit, torch.asin), "Acos": (unit, torch.acos), "Atan": (x, torch.atan),
        "Sinh": (x, torch.sinh), "Cosh": (x, torch.cosh), "Asinh": (x, torch.asinh), "Atanh": (unit, torch.atanh),
        "Acosh": (lambda: f(3, 4, lo=1.2, hi=4), torch.acosh),
    }.items():
        case(op, op, [values()], fn, opset=22)
    case("ThresholdedRelu", "ThresholdedRelu", [x()], lambda x: F.threshold(x, 0.4, 0), alpha=0.4)
    case("Shrink", "Shrink", [x()], lambda x: F.softshrink(x, 0.3), lambd=0.3, bias=0.3)
    case("ReduceLogSum", "ReduceLogSum", [f(2, 3, 4, lo=0.2, hi=3), Fixed(ints(0, 2))], lambda x: x.sum((0, 2)).log(),
         keepdims=0)
    case("LpPool", "LpPool", [f(2, 3, 6, 6)], lambda x: F.lp_pool2d(x, 2, 3, 2), kernel_shape=[3, 3], strides=[2, 2])
    case("GlobalLpPool", "GlobalLpPool", [f(2, 3, 4, 5)], lambda x: x.norm(dim=(2, 3), keepdim=True))

    none = [None]
    for name, (mode, corners, sizes, scales) in {
        "nearest": ("nearest", None, (2, 3, 8, 15), None), "linear": ("linear", False, (2, 3, 7, 3), None),
        "corners": ("linear", True, (2, 3, 7, 9), None), "cubic": ("cubic", False, (2, 3, 7, 9), None),
        "scales": ("linear", False, None, (1, 1, 2, 1.6)),
    }.items():
        given = none + ([None, Fixed(ints(*sizes))] if sizes else [Fixed(np.array(scales, dtype=np.float32))])
        torch_mode = {"nearest": "nearest", "linear": "bilinear", "cubic": "bicubic"}[mode]
        kind = {None: "asymmetric", True: "align_corners", False: "half_pixel"}[corners]
        size = {"size": sizes[2:]} if sizes else {"scale_factor": scales[2:]}
        case(f"Resize.{name}", "Resize", [f(2, 3, 4, 5), *given],
             lambda x, m=torch_mode, c=corners, s=size: F.interpolate(x, mode=m, align_corners=c, **s),
             mode=mode, coordinate_transformation_mode=kind, nearest_mode="floor")
    case("Resize.antialias", "Resize", [f(1, 2, 9, 8), None, None, Fixed(ints(1, 2, 4, 3))],
         lambda x: F.interpolate(x, (4, 3), mode="bilinear", antialias=True), mode="linear", antialias=1,
         exclude_outside=1)  # PyTorch leaves out what is past the edges.
    case("Upsample", "Upsample", [f(1, 2, 3, 3), Fixed(np.array([1, 1, 2, 3], dtype=np.float32))],
         lambda x: F.interpolate(x, scale_factor=(2, 3)), opset=9, mode="nearest")
    for corners in (0, 1):
        case(f"GridSample.{corners}", "GridSample", [f(2, 3, 5, 4), f(2, 3, 2, 2, lo=-1.3, hi=1.3)],
             lambda x, g, c=bool(corners): F.grid_sample(x, g, align_corners=c), mode="linear", align_corners=corners)
    case("AffineGrid", "AffineGrid", [f(2, 2, 3), Fixed(ints(2, 1, 4, 3))],
         lambda t: F.affine_grid(t, (2, 1, 4, 3), align_corners=False))

    case("TopK", "TopK", [f(3, 6), Fixed(ints(2))], lambda x: x.topk(2)[0], unused=1)
    case("TopK.least", "TopK", [f(4, 3), Fixed(ints(3))], lambda x: x.topk(3, 0, largest=False)[0], unused=1, axis=0,
         largest=0)
    nd = np.array([[0, 2], [1, -1]], dtype=np.int64)
    case("GatherND", "GatherND", [f(2, 3, 4), Fixed(nd)], lambda x: x[[0, 1], [2, 2]])
    keep = np.array([True, False, True])
    case("Compress", "Compress", [f(2, 3), Fixed(keep)], lambda x: x[:, torch.tensor(keep)], axis=1)
    case("ReverseSequence", "ReverseSequence", [f(4, 2), Fixed(ints(3, 2))],
         lambda x: torch.stack([x[[2, 1, 0, 3], 0], x[[1, 0, 2, 3], 1]], 1))
    case("OneHot", "OneHot", [Fixed(ints(0, 2, 2)), Fixed(ints(4)), f(2)],
         lambda v: torch.where(F.one_hot(torch.tensor([0, 2, 2]), 4) == 1, v[1], v[0]))

    # Every place is written once where the last one would win: which one does is not defined.
    once, many = np.array([[2, 0], [1, 2]], dtype=np.int64), np.array([[1, 1, 0], [2, 1, 1]], dtype=np.int64)
    case("ScatterElements", "ScatterElements", [f(2, 3), Fixed(once), f(2, 2)],
         lambda x, u: x.scatter(1, torch.tensor(once), u), axis=1)
    case("ScatterND", "ScatterND", [f(3, 4), Fixed(np.array([[2], [0]], dtype=np.int64)), f(2, 4)],
         lambda x, u: torch.stack([u[1], x[1], u[0]]))
    pairs = np.array([[0, 1], [2, 2], [0, 1]], dtype=np.int64)
    for how, torch_how in {"add": "sum", "mul": "prod", "max": "amax", "min": "amin"}.items():
        case(f"ScatterElements.{how}", "ScatterElements", [f(2, 3), Fixed(many), f(2, 3)],
             lambda x, u, h=torch_how: x.scatter_reduce(1, torch.tensor(many), u, h), axis=1, reduction=how)
        flat = torch.tensor(pairs @ [3, 1])
        case(f"ScatterND.{how}", "ScatterND", [f(3, 3), Fixed(pairs), f(3)],
             lambda x, u, h=torch_how, at=flat: x.flatten().scatter_reduce(0, at, u, h).view(3, 3), reduction=how)

    case("TensorScatter", "TensorScatter", [f(2, 4, 3), f(2, 2, 3), Fixed(ints(1, 2))],
         lambda x, u: torch.stack([torch.cat([x[0, :1], u[0], x[0, 3:]]), torch.cat([x[1, :2], u[1]])]), opset=24, axis=1)
    boxes, of = np.array([[0.5, 1, 4, 5.5], [1, 0, 6, 3]], dtype=np.float32), ints(1, 0)
    case("RoiAlign", "RoiAlign", [f(2, 3, 7, 7), Fixed(boxes), Fixed(of)],
         lambda x: torchvision.ops.roi_align(x, torch.tensor(np.c_[of, boxes], dtype=torch.float32), (3, 2), 0.8, 2, True),
         output_height=3, output_width=2, sampling_ratio=2, spatial_scale=0.8)

    recurrent()

    heads = lambda t, n: t.unflatten(2, (n, -1)).transpose(1, 2)
    case("Attention", "Attention", [f(2, 3, 8), f(2, 5, 8), f(2, 5, 12), f(3, 5)],
         lambda q, k, v, m: F.scaled_dot_product_attention(heads(q, 2), heads(k, 2), heads(v, 2), m)
         .transpose(1, 2).flatten(2), opset=23, q_num_heads=2, kv_num_heads=2)

    def cached(q, k, v, pk, pv):
        k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
        seen = torch.ones(3, 5, dtype=torch.bool).tril(2)
        shared = [t.repeat_interleave(2, 1) for t in (k, v)]
        return F.scaled_dot_product_attention(q, *shared, seen), k, v

    case("Attention.cache", "Attention", [f(1, 4, 3, 6), f(1, 2, 3, 6), f(1, 2, 3, 6), None, f(1, 2, 2, 6), f(1, 2, 2, 6)],
         cached, opset=23, outputs=3, is_causal=1)

    def capped(q, k, v):
        seen = torch.ones(4, 4, dtype=torch.bool).tril()
        scores = 1.5 * torch.tanh(q @ k.mT / 6**0.5 / 1.5)
        return scores.masked_fill(~seen, float("-inf")).softmax(-1) @ v

    case("Attention.softcap", "Attention", [f(1, 2, 4, 6), f(1, 2, 4, 6), f(1, 2, 4, 6)], capped, opset=23, is_causal=1,
         softcap=1.5)

    def rotary(x, cos, sin):
        a, b = x.chunk(2, 3)
        cos, sin = cos[:, None], sin[:, None]
        return torch.cat([cos * a - sin * b, sin * a + cos * b], 3)

    case("RotaryEmbedding", "RotaryEmbedding", [f(2, 2, 3, 4), f(2, 3, 2), f(2, 3, 2)], rotary, opset=23)


def whole(name, model, inputs):
    """A model exported by PyTorch, in the mode of inference."""
    model.eval()
    # The exporter joins the parameters that are equal, such as biases that are still zero.
    with torch.no_grad():
        for p in model.parameters():
            p += torch.randn_like(p) * 0.05
    file = io.BytesIO()
    torch.onnx.export(model, tuple(inputs), file, opset_version=17, dynamo=False, do_constant_folding=False)
    graph = onnx.load_from_string(file.getvalue())
    keep(f"net.{name}", graph, inputs, [model(*inputs)], list(model.named_parameters()))
    print(name, sorted({n.op_type for n in graph.graph.node}))


class Block(torch.nn.Module):
    """That of ResNet-18."""

    def __init__(self, i, o, stride):
        super().__init__()
        conv = lambda i, o, k, s: torch.nn.Conv2d(i, o, k, s, k // 2, bias=False)
        self.conv1, self.bn1 = conv(i, o, 3, stride), torch.nn.BatchNorm2d(o)
        self.conv2, self.bn2 = conv(o, o, 3, 1), torch.nn.BatchNorm2d(o)
        self.downsample = None
        if stride > 1 or i != o:
            self.downsample = torch.nn.Sequential(conv(i, o, 1, stride), torch.nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


def resnet18(width):
    """ResNet-18, whose first layers have `width` channels instead of 64."""
    layers = [torch.nn.Conv2d(3, width, 7, 2, 3, bias=False), torch.nn.BatchNorm2d(width), torch.nn.ReLU(),
              torch.nn.MaxPool2d(3, 2, 1)]
    i = width
    for stage in range(4):
        o = width << stage
        layers += [Block(i, o, 2 if stage else 1), Block(o, o, 1)]
        i = o
    net = torch.nn.Sequential(*layers, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(i, 5))
    # Statistics that are not those of the start.
    net.train()
    for _ in range(3):
        net(torch.randn(8, 3, 64, 64) * 2 + 0.5)
    return net


class Attention(torch.nn.Module):
    """A decoder of text with one layer: embeddings, causal attention and a feed-forward."""

    def __init__(self, vocabulary=11, width=8, heads=2, length=6):
        super().__init__()
        self.heads = heads
        self.tokens = torch.nn.Embedding(vocabulary, width)
        self.places = torch.nn.Parameter(torch.randn(1, length, width) * 0.1)
        self.norm1, self.norm2 = torch.nn.LayerNorm(width), torch.nn.LayerNorm(width)
        self.qkv, self.join = torch.nn.Linear(width, 3 * width), torch.nn.Linear(width, width)
        self.up, self.down = torch.nn.Linear(width, 16), torch.nn.Linear(16, width)

    def forward(self, tokens):
        b, n = tokens.shape
        x = self.tokens(tokens) + self.places[:, :n]
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / k.shape[-1] ** 0.5
        hidden = torch.ones(n, n, dtype=torch.bool).tril() == 0
        y = scores.masked_fill(hidden, float("-inf")).softmax(-1) @ v
        x = x + self.join(y.transpose(1, 2).reshape(b, n, -1))
        x = x + self.down(F.gelu(self.up(self.norm2(x))))
        return x @ self.tokens.weight.T


def mnist12():
    """The real file. Its graph, written in PyTorch by hand."""
    model = onnx.load(DATA / "mnist-12/model.onnx")
    p = {t.name: torch.tensor(numpy_helper.to_array(t)) for t in model.graph.initializer}
    p = {k: v.requires_grad_() for k, v in p.items() if v.is_floating_point()}
    digit = onnx.load_tensor(DATA / "mnist-12/input_0.pb")
    x = torch.tensor(numpy_helper.to_array(digit))
    y = F.conv2d(x / 1, p["Parameter5"], padding=2) + p["Parameter6"]
    y = F.max_pool2d(F.relu(y), 2, 2)
    y = F.conv2d(y, p["Parameter87"], padding=2) + p["Parameter88"]
    y = F.max_pool2d(F.relu(y), 3, 3)
    y = y.reshape(1, 256) @ p["Parameter193"].reshape(256, 10) + p["Parameter194"]
    want = numpy_helper.to_array(onnx.load_tensor(DATA / "mnist-12/output_0.pb"))
    assert np.abs(y.detach().numpy() - want).max() < 1e-2, "not the graph of the file"
    used = [(k, v) for k, v in p.items() if k.startswith("Parameter")]
    keep("net.mnist12", model, [x], [y], used)
    # It is in tests/data already.
    del out["net.mnist12.model"]


if __name__ == "__main__":
    operators()
    torch.manual_seed(5)
    whole("resnet18", resnet18(2), [torch.randn(2, 3, 64, 64)])
    whole("text", Attention(), [torch.randint(0, 11, (2, 6))])
    mnist12()
    later_operators()
    path = DATA / "onnx_train.safetensors"
    save_file(out, path)
    print(path, len(out), "tensors", path.stat().st_size, "bytes")
