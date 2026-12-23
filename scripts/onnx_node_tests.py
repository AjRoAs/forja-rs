"""Exports the ONNX operator tests (backend node tests) for examples/onnx_ops.rs.

Usage: python scripts/onnx_node_tests.py OUT_DIR   (needs onnx, numpy and safetensors)

Writes one OUT_DIR/<test>.safetensors per test, `_expanded` variants included: inputs as
`input.<name>`, expected outputs as `output.<name>`, initializers as `init.<name>` and tensor
attributes as `attr.<node>.<name>`. The `graph` metadata entry is JSON with the nodes, the
names of inputs and outputs, the tolerances and, for tests that cannot be stored (strings,
sequences, maps, 8-bit floats, subgraphs), `unsupported` with the reason. bfloat16 is stored as
uint16 and listed under `bf16`.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper
from onnx.backend.test.case.node import collect_testcases
from safetensors.numpy import save_file

PLAIN = {np.dtype(t) for t in (
    "float64", "float32", "float16", "int64", "int32", "int16", "int8",
    "uint8", "uint16", "uint32", "uint64", "bool")}


class Unsupported(Exception):
    pass


def array(value):
    """A numpy array and whether it holds bfloat16."""
    if isinstance(value, TensorProto):
        if value.data_type == TensorProto.BFLOAT16:
            raw = numpy_helper.to_array(value)
            return np.array(raw, order="C").view(np.uint16), True
        value = numpy_helper.to_array(value)
    if not isinstance(value, np.ndarray):
        if isinstance(value, (list, dict)) or value is None:
            raise Unsupported(f"{type(value).__name__} value")
        value = np.asarray(value)
    if value.dtype.name == "bfloat16":
        return np.array(value, order="C").view(np.uint16), True
    if value.dtype not in PLAIN:
        raise Unsupported(f"{value.dtype} tensor")
    # Not np.ascontiguousarray: it turns scalars into arrays of one element.
    return np.array(value, order="C"), False


def attribute(a, key, tensors, bf16):
    kinds = {
        AttributeProto.FLOAT: ("float", lambda: a.f),
        AttributeProto.INT: ("int", lambda: a.i),
        AttributeProto.STRING: ("string", lambda: a.s.decode()),
        AttributeProto.FLOATS: ("floats", lambda: list(a.floats)),
        AttributeProto.INTS: ("ints", lambda: list(a.ints)),
        AttributeProto.STRINGS: ("strings", lambda: [s.decode() for s in a.strings]),
    }
    if a.type in kinds:
        kind, value = kinds[a.type]
        return {"type": kind, "value": value()}
    if a.type == AttributeProto.TENSOR:
        tensors[key], is_bf16 = array(a.t)
        if is_bf16:
            bf16.append(key)
        return {"type": "tensor", "value": key}
    raise Unsupported(f"attribute {a.name} of type {AttributeProto.AttributeType.Name(a.type)}")


def export(case, op, out_dir):
    graph = case.model.graph
    meta = {"op": op, "rtol": case.rtol, "atol": case.atol,
            "opset": {o.domain or "ai.onnx": o.version for o in case.model.opset_import}}
    tensors, bf16 = {}, []
    try:
        nodes = []
        for n, node in enumerate(graph.node):
            attrs = {a.name: attribute(a, f"attr.{n}.{a.name}", tensors, bf16) for a in node.attribute}
            nodes.append({"op": node.op_type, "domain": node.domain, "inputs": list(node.input),
                          "outputs": list(node.output), "attrs": attrs})
        for init in graph.initializer:
            tensors[f"init.{init.name}"], is_bf16 = array(init)
            if is_bf16:
                bf16.append(f"init.{init.name}")
        inputs, outputs = case.data_sets[0]
        names_in = [v.name for v in graph.input]
        names_out = [v.name for v in graph.output]
        for kind, names, values in (("input", names_in, inputs), ("output", names_out, outputs)):
            for name, value in zip(names, values):
                tensors[f"{kind}.{name}"], is_bf16 = array(value)
                if is_bf16:
                    bf16.append(f"{kind}.{name}")
        meta |= {"nodes": nodes, "inputs": names_in, "outputs": names_out, "bf16": bf16}
    except Unsupported as e:
        meta["unsupported"] = str(e)
        tensors = {}
    save_file(tensors, str(out_dir / f"{case.name}.safetensors"), metadata={"graph": json.dumps(meta)})
    return "unsupported" not in meta


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = collect_testcases()
    ops = {c.name: c.model.graph.node[0].op_type for c in cases if len(c.model.graph.node) == 1}
    stored = 0
    for case in cases:
        base = case.name.split("_expanded")[0]
        op = ops.get(base) or ops.get(case.name) or case.model.graph.node[0].op_type
        stored += export(case, op, out_dir)
    print(f"{len(cases)} tests, {stored} stored with data, onnx {onnx.__version__}")


if __name__ == "__main__":
    main()
