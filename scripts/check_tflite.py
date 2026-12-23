"""Runs a model exported by forja in Google's own TensorFlow Lite runtime, away from forja's code.

Usage: python scripts/check_tflite.py MODEL.tflite TEST_SET_DIR   (needs numpy, onnx, ai-edge-litert)

TEST_SET_DIR holds input_K.pb and output_K.pb, as in the ONNX model zoo. Prints the operators and
the error of every output, relative to its largest value.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from ai_edge_litert.interpreter import Interpreter
from onnx import numpy_helper


def load(path):
    t = onnx.TensorProto()
    t.ParseFromString(path.read_bytes())
    return numpy_helper.to_array(t)


model, data = Path(sys.argv[1]), Path(sys.argv[2])
it = Interpreter(model_path=str(model))
it.allocate_tensors()
print(dict(Counter(o["op_name"] for o in it._get_ops_details())))
types = {str(t["dtype"].__name__) for t in it.get_tensor_details()}
print("tensor types:", sorted(types))
assert types <= {"int8", "int32"}, "a tensor is not quantized"

for i, d in enumerate(it.get_input_details()):
    x = load(data / f"input_{i}.pb").astype(np.float32)
    if x.ndim == 4:
        x = x.transpose(0, 2, 3, 1)
    scale, zero = d["quantization"]
    it.set_tensor(d["index"], np.clip(np.round(x / scale) + zero, -128, 127).astype(np.int8))
it.invoke()
for i, d in enumerate(it.get_output_details()):
    scale, zero = d["quantization"]
    y = (it.get_tensor(d["index"]).astype(np.float32) - zero) * scale
    want = load(data / f"output_{i}.pb")
    if y.ndim == 4:
        y = y.transpose(0, 3, 1, 2)
    err = np.abs(y - want).max()
    print(f"output {i} {y.shape}: error {100 * err / np.abs(want).max():.2f} %, step {scale:.4g}, "
          f"argmax {y.argmax()} vs {want.argmax()}")
