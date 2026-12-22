"""Checks the Core ML model that forja generates. Needs coremltools; works on Linux.

Usage: cargo test write_model -- --ignored && python scripts/check_coreml_model.py
"""
from pathlib import Path

import coremltools as ct
from google.protobuf.unknown_fields import UnknownFieldSet

spec = ct.utils.load_spec(str(Path(__file__).parent.parent / "target/matmul.mlmodel"))
shape = lambda f: (f.name, list(f.type.multiArrayType.shape), f.type.multiArrayType.dataType)
f32 = ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
assert spec.specificationVersion == 4
assert [shape(f) for f in spec.description.input] == [("a", [200, 300], f32), ("b", [200, 100], f32)]
assert [shape(f) for f in spec.description.output] == [("c", [300, 100], f32)]
net = spec.neuralNetwork
assert net.arrayInputShapeMapping == ct.proto.NeuralNetwork_pb2.EXACT_ARRAY_MAPPING
(layer,) = net.layers
assert layer.WhichOneof("layer") == "batchedMatmul"
assert list(layer.input) == ["a", "b"] and list(layer.output) == ["c"]
assert layer.batchedMatmul.transposeA and not layer.batchedMatmul.transposeB
assert not any(len(UnknownFieldSet(message)) for message in (spec, spec.description, net, layer, layer.batchedMatmul))
print("ok")
