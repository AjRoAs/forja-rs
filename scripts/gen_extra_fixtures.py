"""Builds two models with operators that ONNX's own node tests leave out or test in few variants.

Usage: python scripts/gen_extra_fixtures.py   (needs numpy, onnx and onnxruntime)

tests/data/graph_extra.onnx has classic machine learning, recurrent layers with other activations,
clipping and lengths, and integer products; graph_extra/ its input and onnxruntime's outputs.
tests/data/graph_random.onnx has every random operator, for tests/graph.rs to check the statistics.
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

OUT = Path(__file__).resolve().parent.parent / "tests" / "data"
F, I = TensorProto.FLOAT, TensorProto.INT64
rng = np.random.default_rng(1940)
nodes, inits, outs = [], [], []


def const(a):
    name = f"k{len(inits)}"
    inits.append(numpy_helper.from_array(np.asarray(a), name))
    return name


def w(*shape):
    return const((rng.standard_normal(shape) * 0.5).astype(np.float32))


def node(op, ins, n=1, type=F, domain="", rank=2, **attrs):
    names = [f"{op}{len(nodes)}_{i}" for i in range(n)]
    nodes.append(helper.make_node(op, ins, names, name=names[0], domain=domain, **attrs))
    # The first output of a recurrent layer has an axis more than its states.
    ranks = [4 if op in ("LSTM", "GRU", "RNN") else rank] + [3] * (n - 1)
    outs.extend(helper.make_tensor_value_info(o, type, [None] * r) for o, r in zip(names, ranks))
    return names


ML = {"domain": "ai.onnx.ml"}
floats = lambda *s: [float(v) for v in (rng.standard_normal(s) * 0.5).ravel()]  # noqa: E731

# x is [5, 4]; `gaps` has a NaN and `ids` some categories.
node("Scaler", ["x"], offset=[0.1, -0.2, 0.3, 0.0], scale=[2.0, 0.5, 1.0, -1.0], **ML)
node("Scaler", ["x"], offset=[0.5], scale=[3.0], **ML)
gaps = rng.standard_normal((3, 4)).astype(np.float32)
gaps[1, 2] = gaps[0, 0] = np.nan
node("Imputer", [const(gaps)], imputed_value_floats=[1.0, 2.0, 3.0, 4.0], replaced_value_float=float("nan"), **ML)
ids = const(np.array([[3, 7], [5, 9]], np.int64))
node("Imputer", [ids], type=I, imputed_value_int64s=[42], replaced_value_int64=7, **ML)
node("OneHotEncoder", [ids], rank=3, cats_int64s=[3, 5, 7], zeros=1, **ML)
for norm in ("MAX", "L1", "L2"):
    node("Normalizer", ["positive"], norm=norm, **ML)
nodes.insert(0, helper.make_node("Abs", ["x"], ["positive"], name="positive"))
node("LinearRegressor", ["x"], coefficients=floats(8), intercepts=floats(2), targets=2, **ML)
for kernel, params in (("LINEAR", [0, 0, 0]), ("POLY", [0.3, 1.5, 2]), ("RBF", [0.4, 0, 0]), ("SIGMOID", [0.2, 0.1, 0])):
    node("SVMRegressor", ["x"], kernel_type=kernel, kernel_params=[float(p) for p in params], n_supports=3,
         support_vectors=floats(12), coefficients=floats(3), rho=[0.25], **ML)
node("SVMRegressor", ["x"], kernel_type="LINEAR", coefficients=floats(4), kernel_params=[0.0, 0.0, 0.0], rho=[0.1], n_supports=0, **ML)

# Sequences of [time 5, batch 2, 2 features].
(seq,) = node("Reshape", [node("Concat", ["x"], axis=0)[0], const(np.array([5, 2, 2]))], rank=3)
lengths = const(np.array([5, 3], np.int32))
H = 3
for lens in ("", lengths):
    both = {"hidden_size": H, "direction": "bidirectional"}
    node("LSTM", [seq, w(2, 4 * H, 2), w(2, 4 * H, H), w(2, 8 * H), lens, w(2, 2, H), w(2, 2, H), w(2, 3 * H)], 3, **both)
    node("GRU", [seq, w(2, 3 * H, 2), w(2, 3 * H, H), w(2, 6 * H), lens, w(2, 2, H)], 2, linear_before_reset=1, **both)
    node("GRU", [seq, w(2, 3 * H, 2), w(2, 3 * H, H), w(2, 6 * H), lens], 2, **both)
    node("RNN", [seq, w(2, H, 2), w(2, H, H), w(2, 2 * H), lens], 2, **both)
one = {"hidden_size": H}
lstm = lambda: [seq, w(1, 4 * H, 2), w(1, 4 * H, H), w(1, 8 * H)]  # noqa: E731
gru = lambda: [seq, w(1, 3 * H, 2), w(1, 3 * H, H), w(1, 6 * H)]  # noqa: E731
node("LSTM", lstm(), 3, clip=0.4, direction="reverse", **one)
node("LSTM", lstm(), 3, activations=["HardSigmoid", "Softsign", "Relu"], activation_alpha=[0.3], activation_beta=[0.4], **one)
node("LSTM", lstm(), 3, input_forget=1, **one)
node("GRU", gru(), 2, activations=["Sigmoid", "LeakyRelu"], activation_alpha=[0.1], **one)
node("GRU", gru(), 2, activations=["HardSigmoid", "Tanh"], linear_before_reset=1, activation_alpha=[0.25], activation_beta=[0.5], **one)
node("RNN", [seq, w(1, H, 2), w(1, H, H), w(1, 2 * H)], 2, activations=["Relu"], direction="reverse", **one)

# Integer products long enough that their sums do not fit in the 24 bits of an f32.
u8 = lambda *s: rng.integers(200, 256, s).astype(np.uint8)  # noqa: E731
a, b = const(u8(3, 900)), const(u8(900, 4))
node("MatMulInteger", [a, b], type=TensorProto.INT32)
node("MatMulInteger", [a, b, const(np.uint8(3)), const(np.uint8(250))], type=TensorProto.INT32)
node("ConvInteger", [const(u8(1, 40, 7, 7)), const(u8(2, 40, 5, 5)), const(np.uint8(2))], type=TensorProto.INT32, rank=4, pads=[1, 1, 1, 1])
x8, w8 = const(rng.integers(0, 256, (1, 4, 6, 6)).astype(np.uint8)), const(rng.integers(-127, 128, (4, 2, 3, 3)).astype(np.int8))
f = lambda v: const(np.array(v, np.float32))  # noqa: E731
node("QLinearConv", [x8, f(0.02), const(np.uint8(120)), w8, f([0.01, 0.02, 0.015, 0.03]), const(np.zeros(4, np.int8)), f(0.1),
     const(np.uint8(128)), const(rng.integers(-500, 500, 4).astype(np.int32))], type=TensorProto.UINT8, rank=4, group=2, strides=[2, 2])

graph = helper.make_graph(nodes, "extra", [helper.make_tensor_value_info("x", F, [5, 4])], outs, inits)
opsets = [helper.make_opsetid("", 20), helper.make_opsetid("ai.onnx.ml", 3)]
model = helper.make_model(graph, opset_imports=opsets)
model.ir_version = 10
onnx.checker.check_model(model)
onnx.save(model, OUT / "graph_extra.onnx")
data = OUT / "graph_extra"
data.mkdir(exist_ok=True)
x = rng.standard_normal((5, 4)).astype(np.float32)
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
got = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"]).run(None, {"x": x})
(data / "input_0.pb").write_bytes(numpy_helper.from_array(x, "x").SerializeToString())
for i, o in enumerate(got):
    (data / f"output_{i}.pb").write_bytes(numpy_helper.from_array(np.array(o, order="C"), outs[i].name).SerializeToString())
print(f"{len(nodes)} nodes, {len(got)} outputs")

N = 20000
random = [
    helper.make_node("RandomNormal", [], ["normal"], shape=[N], mean=3.0, scale=2.0),
    helper.make_node("RandomNormalLike", ["x"], ["normal_like"], mean=-1.0, scale=0.5),
    helper.make_node("RandomUniform", [], ["uniform"], shape=[N], low=2.0, high=6.0),
    helper.make_node("RandomUniformLike", ["x"], ["uniform_like"], low=-1.0, high=0.0),
    helper.make_node("Bernoulli", ["x"], ["bernoulli"]),
    # Classes with probabilities 0.1, 0.2 and 0.7.
    helper.make_node("Multinomial", ["logp"], ["multinomial"], sample_size=N, dtype=I),
    helper.make_node("RandomUniform", [], ["seeded"], shape=[8], seed=7.0),
]
names = [("normal", F), ("normal_like", F), ("uniform", F), ("uniform_like", F), ("bernoulli", F), ("multinomial", I), ("seeded", F)]
logp = numpy_helper.from_array(np.log(np.array([[0.1, 0.2, 0.7]], np.float32)), "logp")
graph = helper.make_graph(random, "random", [helper.make_tensor_value_info("x", F, [N])],
                          [helper.make_tensor_value_info(n, t, [None] * (1 + (n == "multinomial"))) for n, t in names], [logp])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
model.ir_version = 10
onnx.checker.check_model(model)
onnx.save(model, OUT / "graph_random.onnx")
