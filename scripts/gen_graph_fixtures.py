"""Builds tests/data/graph_ops.onnx, a small model with every operator the graph engines lower, and
its expected outputs from onnxruntime.

Usage: python scripts/gen_graph_fixtures.py   (needs numpy, onnx and onnxruntime)

Writes graph_ops.onnx and graph_ops/{input,output}_K.pb in tests/data, in the layout of the ONNX
model zoo test sets that tests/graph.rs and examples/onnx_model read.
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

OUT = Path(__file__).resolve().parent.parent / "tests" / "data"
rng = np.random.default_rng(6)
nodes, inits = [], []


def const(name, a):
    inits.append(numpy_helper.from_array(np.asarray(a), name))
    return name


def w(name, *shape, scale=0.3):
    return const(name, (rng.standard_normal(shape) * scale).astype(np.float32))


def node(op, ins, out, **attrs):
    nodes.append(helper.make_node(op, ins, [out], name=out, **attrs))
    return out


# [1, 3, 16, 16]
x = "x"
c1 = node("Conv", [x, w("c1w", 8, 3, 3, 3), w("c1b", 8)], "c1", pads=[1, 1, 1, 1])
# A batch normalization folded into the convolution before it.
bn = node("BatchNormalization", [c1, w("g", 8), w("b", 8), w("m", 8), const("v", rng.uniform(0.5, 2, 8).astype(np.float32))], "bn")
r1 = node("Relu", [bn], "r1")
# Depthwise, grouped and strided convolutions with asymmetric padding through auto_pad.
dw = node("Conv", [r1, w("dww", 8, 1, 3, 3)], "dw", group=8, pads=[1, 1, 1, 1])
gc = node("Conv", [dw, w("gcw", 8, 4, 3, 3), w("gcb", 8)], "gc", group=2, strides=[2, 2], auto_pad="SAME_UPPER")
cl = node("Clip", [gc, const("lo", np.float32(0)), const("hi", np.float32(6))], "cl")
# Per-channel affine after a convolution, folded into its weights.
c2 = node("Conv", [cl, w("c2w", 8, 8, 1, 1)], "c2")
sc = node("Mul", [c2, const("sc_k", rng.uniform(0.5, 1.5, (8, 1, 1)).astype(np.float32))], "sc")
sh = node("Add", [sc, const("sh_k", rng.standard_normal((1, 8, 1, 1)).astype(np.float32))], "sh")
# A residual connection: two activations added, then a batch normalization that cannot fold.
res = node("Add", [sh, cl], "res")
bn2 = node("BatchNormalization", [res, w("g2", 8), w("b2", 8), w("m2", 8), const("v2", rng.uniform(0.5, 2, 8).astype(np.float32))], "bn2")
hs = node("HardSwish", [bn2], "hs")
mp = node("MaxPool", [hs], "mp", kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1)
ap = node("AveragePool", [hs], "ap", kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 1, 1])
sg = node("Sigmoid", [ap], "sg")
cat = node("Concat", [mp, sg], "cat", axis=1)
gap = node("GlobalAveragePool", [cat], "gap")
# Shape arithmetic exporters leave behind, folded once shapes are fixed.
shp = node("Shape", [gap], "shp")
n0 = node("Gather", [shp, const("i0", np.array(0, np.int64))], "n0", axis=0)
n0u = node("Unsqueeze", [n0, const("ax0", np.array([0], np.int64))], "n0u")
tgt = node("Concat", [n0u, const("m1", np.array([-1], np.int64))], "tgt", axis=0)
flat = node("Reshape", [gap, tgt], "flat")
# MatMul and Add become one Gemm.
mm = node("MatMul", [flat, w("mmw", 16, 12)], "mm")
lin = node("Add", [mm, w("mmb", 12)], "lin")
th = node("Tanh", [lin], "th")
gm = node("Gemm", [th, w("gw", 64, 12), w("gb", 64)], "gm", transB=1)
ln = node("LayerNormalization", [gm, w("lg", 64), w("lb", 64)], "ln", axis=-1, epsilon=1e-5)
ge = node("Gelu", [ln], "ge")
ex = node("Exp", [node("Neg", [node("Abs", [ge], "ab")], "ng")], "ex")
sq = node("Sqrt", [ex], "sq")
# A product of two activations, as in attention, and a mean. The x86 QNN emulator refuses to
# finalize a product of two activations that come from Exp or Sqrt ("could not create op
# flat_from_vtcm"), and some runs around it, so forja cuts this graph in several programs there.
u = node("Reshape", [sq, const("s188", np.array([1, 8, 8], np.int64))], "u")
outer = node("MatMul", [u, node("Transpose", [u], "ut", perm=[0, 2, 1])], "outer")
rm = node("ReduceMean", [outer, const("ax1", np.array([1], np.int64))], "rm", keepdims=0)
half = node("Div", [rm, const("two", np.float32(2.0))], "half")
d = node("Sub", [node("Max", [rm, const("z", np.float32(0.01))], "mx"), half], "d")
y = node("Mul", [d, const("k100", np.float32(100.0))], "y")
sm = node("Softmax", [sq], "sm", axis=-1)

graph = helper.make_graph(
    nodes,
    "graph_ops",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8]), helper.make_tensor_value_info("sm", TensorProto.FLOAT, [1, 64])],
    inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
model.ir_version = 10
onnx.checker.check_model(model, full_check=True)
OUT.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT / "graph_ops.onnx")

data = OUT / "graph_ops"
data.mkdir(exist_ok=True)
xv = rng.standard_normal((1, 3, 16, 16)).astype(np.float32)
outs = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": xv})
(data / "input_0.pb").write_bytes(numpy_helper.from_array(xv, "x").SerializeToString())
for i, o in enumerate(outs):
    (data / f"output_{i}.pb").write_bytes(numpy_helper.from_array(o).SerializeToString())
    print(f"output {i}: {o.shape}, values up to {np.abs(o).max():.3f}")
print(f"{len(nodes)} nodes")
