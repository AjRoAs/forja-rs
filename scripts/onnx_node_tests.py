"""Exports the ONNX operator tests (backend node tests) for examples/onnx_ops.

Usage: python scripts/onnx_node_tests.py OUT_DIR   (needs onnx, numpy and ml_dtypes; pillow for
ImageDecoder)

Writes one directory per test, `_expanded` variants included, in the layout of the ONNX model zoo:
`model.onnx`, `test_data_set_0/input_K.pb` and `output_K.pb`, each a TensorProto. A sequence is a
directory `input_K` with a file per element, and an optional value that is not there an empty file
`input_K.none`. `tests.json` has, for each test, the operator it checks and its tolerances.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnx.backend.test.case.node import collect_testcases


def store(path, value):
    if value is None:
        path.with_name(path.name + ".none").touch()
    elif isinstance(value, list):
        path.mkdir(exist_ok=True)
        for i, v in enumerate(value):
            store(path / str(i), v)
    else:
        if not isinstance(value, TensorProto):
            value = numpy_helper.from_array(np.asarray(value))
        path.with_name(path.name + ".pb").write_bytes(value.SerializeToString())


def main():
    out = Path(sys.argv[1])
    cases = collect_testcases()
    ops = {c.name: c.model.graph.node[0].op_type for c in cases if len(c.model.graph.node) == 1}
    index = {}
    for case in cases:
        data = out / case.name / "test_data_set_0"
        data.mkdir(parents=True, exist_ok=True)
        (out / case.name / "model.onnx").write_bytes(case.model.SerializeToString())
        for kind, values in zip(("input", "output"), case.data_sets[0]):
            for i, value in enumerate(values):
                store(data / f"{kind}_{i}", value)
        base = case.name.split("_expanded")[0]
        op = ops.get(base) or ops.get(case.name) or case.model.graph.node[0].op_type
        index[case.name] = {"op": op, "rtol": case.rtol, "atol": case.atol}
    (out / "tests.json").write_text(json.dumps(index))
    print(f"{len(cases)} tests of onnx {onnx.__version__}")


if __name__ == "__main__":
    main()
