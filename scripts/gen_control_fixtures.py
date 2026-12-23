"""Builds tests/data/graph_control.onnx, a model with subgraphs, and its outputs from onnxruntime.

Usage: python scripts/gen_control_fixtures.py   (needs numpy, onnx and onnxruntime)

It has an `If` that depends on data, inside a `Loop` that stops on a condition and reads values from
outside; a `Scan`; a `Loop` that never runs, whose empty output goes on through other operators; a
sequence built in a loop; and a function defined in the file. The three inputs `x` in
graph_control/{0,1,2} take different branches and numbers of iterations.
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

OUT = Path(__file__).resolve().parent.parent / "tests" / "data"
F, I, B = TensorProto.FLOAT, TensorProto.INT64, TensorProto.BOOL
rng = np.random.default_rng(194)
node, info = helper.make_node, helper.make_tensor_value_info


def const(name, a):
    return numpy_helper.from_array(np.asarray(a), name)


# h -> tanh(h w) if its sum is positive, else -h / 2 + x. `w` and `x` belong to the main graph.
then_branch = helper.make_graph(
    [node("MatMul", ["h", "w"], ["hw"]), node("Tanh", ["hw"], ["t"])], "then", [], [info("t", F, [2, 4])]
)
else_branch = helper.make_graph(
    [node("Mul", ["h", "minus_half"], ["m"]), node("Add", ["m", "x"], ["e"])], "else", [], [info("e", F, [2, 4])]
)
loop = helper.make_graph(
    [
        node("ReduceSum", ["h"], ["total"], keepdims=0),
        node("Greater", ["total", "zero"], ["positive"]),
        node("If", ["positive"], ["h_next"], then_branch=then_branch, else_branch=else_branch),
        node("ReduceMax", ["h_next"], ["largest"], keepdims=0),
        node("Greater", ["largest", "limit"], ["go_on"]),
        node("Cast", ["i"], ["i_float"], to=F),
        node("Add", ["largest", "i_float"], ["mark"]),
    ],
    "loop",
    [info("i", I, []), info("go", B, []), info("h", F, [2, 4])],
    [info("go_on", B, []), info("h_next", F, [2, 4]), info("mark", F, [])],
)
# A running sum over the columns of x, scaled by a value from outside.
scan = helper.make_graph(
    [
        node("Mul", ["col", "limit"], ["scaled"]),
        node("Add", ["acc", "scaled"], ["acc_next"]),
        node("Identity", ["acc_next"], ["acc_out"]),
    ],
    "scan",
    [info("acc", F, [2]), info("col", F, [2])],
    [info("acc_next", F, [2]), info("acc_out", F, [2])],
)
never = helper.make_graph(
    [node("Identity", ["c"], ["c_out"]), node("Gather", ["x", "j"], ["row"], axis=0)],
    "never",
    [info("j", I, []), info("c", B, [])],
    [info("c_out", B, []), info("row", F, [4])],
)
collect = helper.make_graph(
    [
        node("Identity", ["c2"], ["c2_out"]),
        node("Slice", ["x", "at0", "end", "axis1"], ["piece"]),
        node("Add", ["k", "one"], ["k1"]),
        node("Reshape", ["k1", "minus_one"], ["end"]),
        node("SequenceInsert", ["seq", "piece"], ["seq_out"]),
    ],
    "collect",
    [info("k", I, []), info("c2", B, []), helper.make_tensor_sequence_value_info("seq", F, None)],
    [info("c2_out", B, []), helper.make_tensor_sequence_value_info("seq_out", F, None)],
)
# Subgraphs too must be in topological order.
nodes = list(collect.node)
del collect.node[:]
collect.node.extend([nodes[0], nodes[2], nodes[3], nodes[1], nodes[4]])

graph = helper.make_graph(
    [
        node("Loop", ["trips", "", "x"], ["h_last", "marks"], body=loop),
        node("Scan", ["acc0", "x"], ["acc_last", "sums"], body=scan, num_scan_inputs=1, scan_input_axes=[1], scan_output_axes=[1]),
        node("Loop", ["no_trips", ""], ["rows"], body=never),
        node("Concat", ["rows", "h_last"], ["padded"], axis=0),
        node("Relu", ["rows"], ["empty"]),
        node("SequenceEmpty", [], ["seq0"], dtype=F),
        node("Loop", ["three", "", "seq0"], ["pieces"], body=collect),
        node("ConcatFromSequence", ["pieces"], ["joined"], axis=1),
        node("Halve", ["joined"], ["halved"], domain="local", by=4.0),
    ],
    "control",
    [info("x", F, [2, 4])],
    [
        info("padded", F, [None, 4]),
        info("marks", F, [None]),
        info("sums", F, [2, 4]),
        info("acc_last", F, [2]),
        info("empty", F, [None, 4]),
        info("halved", F, [2, None]),
    ],
    [
        const("w", (rng.standard_normal((4, 4)) * 0.8).astype(np.float32)),
        const("minus_half", np.float32(-0.5)),
        const("zero", np.float32(0)),
        const("limit", np.float32(0.95)),
        const("trips", np.int64(6)),
        const("no_trips", np.int64(0)),
        const("three", np.int64(3)),
        const("one", np.int64(1)),
        const("minus_one", np.array([-1])),
        const("at0", np.array([0])),
        const("axis1", np.array([1])),
        const("acc0", np.zeros(2, np.float32)),
    ],
)
halve = helper.make_function(
    "local",
    "Halve",
    ["a"],
    ["b"],
    [
        helper.make_node("Constant", [], ["two"], value=const("", np.float32(2))),
        helper.make_node("Div", ["a", "two"], ["half"]),
        onnx.parser.parse_node("by = Constant <value_float: float = @by> ()"),
        helper.make_node("Add", ["half", "by"], ["b"]),
    ],
    [helper.make_opsetid("", 20)],
    ["by"],
)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("local", 1)], functions=[halve]
)
model.ir_version = 10
onnx.checker.check_model(model)
onnx.save(model, OUT / "graph_control.onnx")
session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
for case, shift in enumerate([0.0, 1.0, -1.0]):
    data = OUT / "graph_control" / str(case)
    data.mkdir(parents=True, exist_ok=True)
    x = (rng.standard_normal((2, 4)) + shift).astype(np.float32)
    (data / "input_0.pb").write_bytes(numpy_helper.from_array(x, "x").SerializeToString())
    outs = session.run(None, {"x": x})
    for i, o in enumerate(outs):
        (data / f"output_{i}.pb").write_bytes(numpy_helper.from_array(o).SerializeToString())
    print(case, [o.shape for o in outs])
