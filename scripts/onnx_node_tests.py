"""Exports the ONNX operator tests (backend node tests) for examples/onnx_ops.rs.

Usage: python scripts/onnx_node_tests.py OUT_DIR   (needs onnx, numpy, ml_dtypes and safetensors)

Writes one OUT_DIR/<test>.safetensors per test, `_expanded` variants included: inputs as
`input.<name>`, expected outputs as `output.<name>`, initializers as `init.<name>` and tensor
attributes as `attr.<node>.<name>`. The `graph` metadata entry is JSON with the nodes, the
names of inputs and outputs, the tolerances and, for tests that cannot be stored (strings,
sequences, maps, subgraphs, float8e8m0), `unsupported` with the reason.

Types safetensors lacks are stored as their raw bytes, uint8 (uint16 for bfloat16), and listed
under `types` with their ml_dtypes name and shape: bfloat16, the 8-bit floats, float4e2m1 and
the 4- and 2-bit integers, packed two or four per byte with the first element in the lowest
bits, as ONNX packs them.
"""
import json
import sys
from pathlib import Path

import ml_dtypes as md
import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper
from onnx.backend.test.case.node import collect_testcases
from safetensors.numpy import save_file

PLAIN = {np.dtype(t) for t in (
    "float64", "float32", "float16", "int64", "int32", "int16", "int8",
    "uint8", "uint16", "uint32", "uint64", "bool")}
# Stored as raw bytes: bits per element.
RAW = {
    "bfloat16": 16, "float8_e4m3fn": 8, "float8_e4m3fnuz": 8, "float8_e5m2": 8,
    "float8_e5m2fnuz": 8, "float4_e2m1fn": 4, "int4": 4, "uint4": 4, "int2": 2, "uint2": 2,
}


class Unsupported(Exception):
    pass


def packed(value, bits):
    """The bytes of an ml_dtypes array, sub-byte elements packed as ONNX packs them."""
    flat = np.ascontiguousarray(value).reshape(-1)
    if bits >= 8:
        return flat.view(np.uint16 if bits == 16 else np.uint8)
    codes = flat.view(np.uint8).astype(np.uint64) & ((1 << bits) - 1)
    per = 8 // bits
    padded = np.zeros(-(-len(codes) // per) * per, np.uint64)
    padded[: len(codes)] = codes
    shifts = np.arange(per, dtype=np.uint64) * bits
    return (padded.reshape(-1, per) << shifts).sum(axis=1).astype(np.uint8)


def array(value):
    """A numpy array to store, and `[type, shape]` when it holds the raw bytes of another type."""
    if isinstance(value, TensorProto):
        value = numpy_helper.to_array(value)
    if not isinstance(value, np.ndarray):
        if isinstance(value, (list, dict)) or value is None:
            raise Unsupported(f"{type(value).__name__} value")
        value = np.asarray(value)
    name = value.dtype.name
    if name in RAW:
        raw = packed(value, RAW[name])
        if RAW[name] < 8:
            # ONNX packs them the same way.
            assert raw.tobytes() == numpy_helper.from_array(value).raw_data, name
        return raw, [name, list(value.shape)]
    if value.dtype not in PLAIN:
        raise Unsupported(f"{value.dtype} tensor")
    # ascontiguousarray would turn a scalar into a vector of length one.
    return np.array(value, order="C"), None


def store(tensors, types, key, value):
    tensors[key], raw = array(value)
    if raw:
        types[key] = raw


def attribute(a, key, tensors, types):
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
        store(tensors, types, key, a.t)
        return {"type": "tensor", "value": key}
    raise Unsupported(f"attribute {a.name} of type {AttributeProto.AttributeType.Name(a.type)}")


def export(case, op, out_dir):
    graph = case.model.graph
    meta = {"op": op, "rtol": case.rtol, "atol": case.atol,
            "opset": {o.domain or "ai.onnx": o.version for o in case.model.opset_import}}
    tensors, types = {}, {}
    try:
        nodes = []
        for n, node in enumerate(graph.node):
            attrs = {a.name: attribute(a, f"attr.{n}.{a.name}", tensors, types) for a in node.attribute}
            nodes.append({"op": node.op_type, "domain": node.domain, "inputs": list(node.input),
                          "outputs": list(node.output), "attrs": attrs})
        for init in graph.initializer:
            store(tensors, types, f"init.{init.name}", init)
        inputs, outputs = case.data_sets[0]
        names_in = [v.name for v in graph.input]
        names_out = [v.name for v in graph.output]
        for kind, names, values in (("input", names_in, inputs), ("output", names_out, outputs)):
            for name, value in zip(names, values):
                store(tensors, types, f"{kind}.{name}", value)
        # `bf16` repeats the bfloat16 keys for runners older than `types`.
        bf16 = [k for k, (name, _) in types.items() if name == "bfloat16"]
        meta |= {"nodes": nodes, "inputs": names_in, "outputs": names_out, "types": types, "bf16": bf16}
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
    print(f"{len(cases)} tests, {stored} stored with data, onnx {onnx.__version__}, "
          f"ml_dtypes {md.__version__}")


if __name__ == "__main__":
    main()
