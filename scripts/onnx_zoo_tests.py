"""Inputs for models of the ONNX model zoo, with the outputs that onnxruntime gives for them.

Usage: python scripts/onnx_zoo_tests.py ZOO_DIR PHOTO   (needs onnx, onnxruntime, numpy, pillow)

ZOO_DIR has one directory per model with its `model.onnx`, from https://huggingface.co/onnxmodelzoo.
Next to each, writes `test_data_set_0/input_K.pb` and `output_K.pb` for examples/onnx_model. The
photo should show things that the detectors know, or their loops have nothing to do.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image

IMAGENET = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def pixels(photo, w, h, mode="RGB"):
    return np.asarray(photo.convert(mode).resize((w, h), Image.BILINEAR), np.float32)


def chw(x):
    return x.transpose(2, 0, 1).astype(np.float32)


def classifier(photo):
    mean, std = IMAGENET
    return [chw((pixels(photo, 224, 224) / 255 - mean) / std)[None]]


def rcnn(photo):
    # BGR minus the mean, with sides that are multiples of 32.
    return [chw(pixels(photo, 640, 480)[:, :, ::-1] - [102.7717, 115.9465, 122.7717])]


def yolo(photo):
    # The whole photo in the middle of a gray square.
    scale = 416 / max(photo.size)
    w, h = (int(s * scale) for s in photo.size)
    x = np.full((416, 416, 3), 128, np.float32)
    left, top = (416 - w) // 2, (416 - h) // 2
    x[top : top + h, left : left + w] = pixels(photo, w, h)
    return [chw(x / 255)[None], np.array([[photo.height, photo.width]], np.float32)]


def bert(_):
    # Any token ids do: a question of 12, a text of 88 and padding.
    rng = np.random.default_rng(0)
    ids, mask, segment = (np.zeros((1, 256), np.int64) for _ in range(3))
    ids[0, :100] = rng.integers(1000, 30000, 100)
    ids[0, [0, 12, 99]] = 101, 102, 102
    mask[0, :100] = 1
    segment[0, 13:100] = 1
    return [np.array([7], np.int64), segment, mask, ids]


INPUTS = {
    "bertsquad-12": bert,
    "gpt2-10": lambda _: [np.array([[[464, 3290, 318, 1049, 290, 262, 3797, 318]]], np.int64)],
    "emotion-ferplus-8": lambda p: [pixels(p, 64, 64, "L")[None, None]],
    "super-resolution-10": lambda p: [pixels(p, 224, 224, "L")[None, None] / 255],
    "ssd_mobilenet_v1_12": lambda p: [np.asarray(p.convert("RGB"))[None]],
    "tiny-yolov3-11": yolo,
    "FasterRCNN-12": rcnn,
    "MaskRCNN-12": rcnn,
}


def main():
    photo = Image.open(sys.argv[2])
    options = ort.SessionOptions()
    # As the file says, without fused operators that round differently.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    for model in sorted(Path(sys.argv[1]).glob("*/model.onnx")):
        name = model.parent.name
        xs = INPUTS.get(name, classifier)(photo)
        session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        ys = session.run(None, {i.name: x for i, x in zip(session.get_inputs(), xs)})
        out = model.parent / "test_data_set_0"
        out.mkdir(exist_ok=True)
        for kind, values in (("input", xs), ("output", ys)):
            for i, v in enumerate(values):
                v = numpy_helper.from_array(np.array(v, order="C"))
                (out / f"{kind}_{i}.pb").write_bytes(v.SerializeToString())
        print(name, [y.shape for y in ys])


if __name__ == "__main__":
    main()
