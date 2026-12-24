"""Fixtures of tests/quantization.rs: codes and scales from torchao, and 8-bit graphs with the results
of onnxruntime.

Usage: python scripts/gen_quant_fixtures.py torchao       (needs torch, torchao and safetensors)
       python scripts/gen_quant_fixtures.py onnxruntime   (needs onnx and onnxruntime)

The first writes tests/data/quant.safetensors. The second writes quant_ops.onnx, with one node of
each quantized operator, and quant_net_{u8,s8}.onnx, a small network quantized by onnxruntime, each
with a directory of inputs and outputs. The two libraries need not be in the same environment.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "tests" / "data"
rng = np.random.default_rng(11)


def torchao():
    import torch
    from safetensors.torch import save_file
    from torchao.quantization.quant_primitives import (
        MappingType,
        choose_qparams_affine,
        dequantize_affine,
        quantize_affine,
    )

    # Rows of very different size, one of zeros, one that is all positive and one all negative.
    w = torch.from_numpy(rng.standard_normal((8, 12, 16), dtype=np.float32))
    w *= torch.exp(torch.from_numpy(rng.standard_normal((8, 12, 1), dtype=np.float32)))
    w[2] = 0
    w[3] = w[3].abs() + 0.5
    w[4] = -w[4].abs() - 0.5
    out = {"x": w.contiguous()}
    blocks = {
        "tensor": (8, 12, 16),
        "axis0": (1, 12, 16),
        "axis2": (8, 12, 1),
        "row": (1, 1, 16),
        "block8": (1, 1, 8),
        "tiles": (4, 3, 8),
    }
    # Name: mapping, type that holds the codes, smallest and largest code.
    kinds = {
        "sym_i8": (MappingType.SYMMETRIC, torch.int8, -127, 127),
        "full_i8": (MappingType.SYMMETRIC, torch.int8, -128, 127),
        "sym_i4": (MappingType.SYMMETRIC, torch.int8, -7, 7),
        "sym_i2": (MappingType.SYMMETRIC, torch.int8, -1, 1),
        "sym_i16": (MappingType.SYMMETRIC, torch.int16, -32767, 32767),
        "aff_u8": (MappingType.ASYMMETRIC, torch.uint8, 0, 255),
        "aff_i8": (MappingType.ASYMMETRIC, torch.int8, -128, 127),
        "aff_u4": (MappingType.ASYMMETRIC, torch.uint8, 0, 15),
    }
    for b, block in blocks.items():
        for k, (mapping, dtype, lo, hi) in kinds.items():
            # The default `eps` would replace the scale of small blocks.
            scale, zero = choose_qparams_affine(w, mapping, block, dtype, lo, hi, eps=2.0**-126, keepdim=True)
            codes = quantize_affine(w, block, scale, zero, dtype, lo, hi)
            values = dequantize_affine(codes, block, scale, zero, dtype, lo, hi)
            out |= {
                f"{b}.{k}.scale": scale.contiguous(),
                f"{b}.{k}.zero": zero.to(torch.int32).contiguous(),
                f"{b}.{k}.codes": codes.to(torch.int32).contiguous(),
                f"{b}.{k}.values": values.contiguous(),
            }
    save_file(out, OUT / "quant.safetensors")
    print(len(out), "tensors")


def onnxruntime():
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto as T
    from onnx import helper, numpy_helper
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    def store(directory, prefix, values):
        directory.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(values):
            (directory / f"{prefix}_{i}.pb").write_bytes(numpy_helper.from_array(v).SerializeToString())

    def run(model, inputs, level):
        o = ort.SessionOptions()
        o.graph_optimization_level = level
        s = ort.InferenceSession(model.SerializeToString(), o, providers=["CPUExecutionProvider"])
        return s.run(None, inputs)

    NONE, ALL = ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # ---- one node of each operator, whose output is one of the graph ----
    nodes, inits, outputs = [], [], []

    def const(name, a):
        inits.append(numpy_helper.from_array(np.asarray(a), name))
        return name

    def steps(name, scale, zero):
        return [const(f"{name}_s", np.asarray(scale, np.float32)), const(f"{name}_z", zero)]

    def node(op, ins, dtype, domain="", **attrs):
        name = f"o{len(outputs)}_{op}"
        nodes.append(helper.make_node(op, ins, [name], name=name, domain=domain, **attrs))
        outputs.append(helper.make_tensor_value_info(name, dtype, None))

    ms = "com.microsoft"
    a = ["a", *steps("a", 0.05, np.uint8(120))]
    b = ["b", *steps("b", 0.03, np.int8(-9))]
    a2 = ["a", *steps("a2", 0.02, np.uint8(3))]
    ya, yb = steps("ya", 0.09, np.uint8(101)), steps("yb", 0.07, np.int8(11))
    weight = lambda *shape: rng.integers(-127, 128, shape).astype(np.int8)
    scales = lambda n: rng.uniform(0.002, 0.01, n).astype(np.float32)
    none = np.zeros
    for i, (shape, attrs) in enumerate(
        [
            ((10, 6, 3, 3), dict(pads=[1, 1, 1, 1])),
            ((6, 1, 3, 3), dict(group=6, pads=[1, 1, 1, 1], strides=[2, 2])),
            ((6, 1, 5, 5), dict(group=6, pads=[2, 2, 2, 2])),
            ((9, 2, 3, 2), dict(group=3, pads=[0, 1, 2, 1], dilations=[2, 1])),
            ((40, 6, 1, 1), {}),
        ]
    ):
        n = shape[0]
        w = [const(f"w{i}", weight(*shape)), const(f"w{i}_s", scales(n)), const(f"w{i}_z", none(n, np.int8))]
        bias = const(f"w{i}_b", rng.integers(-3000, 3000, n).astype(np.int32))
        node("QLinearConv", [*a, *w, *ya, bias], T.UINT8, **attrs)
        node("QLinearConv", [*b, *w, *yb, bias], T.INT8, **attrs)
    # Unsigned weights with a zero point.
    w = [const("wu", rng.integers(0, 256, (7, 6, 3, 3)).astype(np.uint8)), *steps("wu", 0.004, np.uint8(131))]
    node("QLinearConv", [*a, *w, *ya], T.UINT8)
    node("ConvInteger", ["a", "wu", "a_z", "wu_z"], T.INT32)
    m = [const("m", weight(12, 33)), const("m_s", scales(33)), const("m_z", none(33, np.int8))]
    node("QLinearMatMul", [*a, *m, *ya], T.UINT8)
    node("QLinearMatMul", [*b, *m, *yb], T.INT8)
    node("MatMulInteger", ["a", "m", "a_z", "m_z"], T.INT32)
    gemm = [const("g", weight(33, 12)), const("g_s", scales(1)[0]), const("g_z", np.int8(0))]
    bias = const("g_b", rng.integers(-3000, 3000, 33).astype(np.int32))
    row = [const("r", rng.integers(0, 256, (4, 12)).astype(np.uint8)), "a_s", "a_z"]
    node("QGemm", [*row, *gemm, bias, *ya], T.UINT8, ms, transB=1)
    node("QGemm", [*row, *gemm, bias], T.FLOAT, ms, transB=1)
    node("QLinearAdd", [*a, *a2, *ya], T.UINT8, ms)
    node("QLinearAdd", [*b, *b, *yb], T.INT8, ms)
    node("QLinearMul", [*a, *a2, *ya], T.UINT8, ms)
    node("QLinearSigmoid", [*a, *steps("sg", 1 / 256, np.uint8(0))], T.UINT8, ms)
    node("QLinearLeakyRelu", [*b, *yb], T.INT8, ms, alpha=0.1)
    node("QLinearConcat", [*ya, *a, *a2], T.UINT8, ms, axis=1)
    node("QLinearGlobalAveragePool", [*a, *ya], T.UINT8, ms)
    node("QLinearGlobalAveragePool", [*b, *yb], T.INT8, ms)
    for name, dtype in [("a", T.UINT8), ("b", T.INT8)]:
        node("MaxPool", [name], dtype, kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
        node("MaxPool", [name], dtype, kernel_shape=[2, 3], strides=[3, 2], pads=[1, 0, 0, 2], ceil_mode=1)
        node("MaxPool", [name], dtype, kernel_shape=[3, 2], dilations=[2, 3])
    shape = [2, 6, 14, 12]
    graph = helper.make_graph(
        nodes,
        "quant_ops",
        [helper.make_tensor_value_info("a", T.UINT8, shape), helper.make_tensor_value_info("b", T.INT8, shape)],
        outputs,
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(ms, 1)])
    model.ir_version = 9
    x = {"a": rng.integers(0, 256, shape).astype(np.uint8), "b": rng.integers(-128, 128, shape).astype(np.int8)}
    onnx.save(model, OUT / "quant_ops.onnx")
    store(OUT / "quant_ops", "input", x.values())
    store(OUT / "quant_ops", "output", run(model, x, NONE))

    # ---- a network quantized by onnxruntime ----
    nodes, inits = [], []

    def layer(op, ins, out, **attrs):
        nodes.append(helper.make_node(op, ins, [out], name=out, **attrs))
        return out

    def normal(name, *shape, size=0.3):
        return const(name, (rng.standard_normal(shape) * size).astype(np.float32))

    h = layer("Conv", ["x", normal("k1", 16, 3, 3, 3), normal("b1", 16)], "c1", pads=[1] * 4, strides=[2, 2])
    h = r1 = layer("Relu", [h], "r1")
    h = layer("Conv", [h, normal("k2", 16, 1, 3, 3), normal("b2", 16)], "c2", pads=[1] * 4, group=16)
    h = layer("Clip", [h, const("lo", np.float32(0)), const("hi", np.float32(6))], "r2")
    h = layer("Conv", [h, normal("k3", 16, 16, 1, 1, size=0.2), normal("b3", 16)], "c3")
    h = layer("Add", [h, r1], "sum")
    h = layer("MaxPool", [h], "pool", kernel_shape=[2, 2], strides=[2, 2])
    h = layer("HardSwish", [h], "hs")
    h = layer("GlobalAveragePool", [h], "gap")
    h = layer("Flatten", [h], "flat")
    h = layer("Gemm", [h, normal("k4", 24, 16), normal("b4", 24)], "fc", transB=1)
    h = layer("Tanh", [h], "th")
    layer("MatMul", [h, normal("k5", 24, 10)], "y")
    graph = helper.make_graph(
        nodes,
        "net",
        [helper.make_tensor_value_info("x", T.FLOAT, [2, 3, 32, 32])],
        [helper.make_tensor_value_info("y", T.FLOAT, [2, 10])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    samples = [rng.standard_normal((2, 3, 32, 32)).astype(np.float32) for _ in range(8)]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.left = iter(samples)

        def get_next(self):
            return next(({"x": x} for x in self.left), None)

    x = {"x": rng.standard_normal((2, 3, 32, 32)).astype(np.float32)}
    print("float ", run(model, x, NONE)[0][0, :5])
    onnx.save(model, OUT / "quant_net.onnx")
    store(OUT / "quant_net", "input", [x["x"], *samples])
    store(OUT / "quant_net", "output", run(model, x, NONE))
    for name, kind in [("u8", QuantType.QUInt8), ("s8", QuantType.QInt8)]:
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "q.onnx"
            quantize_static(
                OUT / "quant_net.onnx", f, Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=kind, weight_type=QuantType.QInt8
            )
            q = onnx.load(f)
        onnx.save(q, OUT / f"quant_net_{name}.onnx")
        plain, fused = run(q, x, NONE), run(q, x, ALL)
        print(name, "   ", plain[0][0, :5], "fusing changes it by", np.abs(plain[0] - fused[0]).max())
        store(OUT / f"quant_net_{name}", "output", plain + fused)


{"torchao": torchao, "onnxruntime": onnxruntime}[sys.argv[1]]()
