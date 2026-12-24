"""Accuracy and speed of an image classifier in 8 bits by onnxruntime, to compare with
examples/onnx_quantized.rs, which reads the same photos.

Usage: python scripts/bench_quantized.py photos IMAGENETTE OUT.safetensors [PER_CLASS] [CALIBRATION]
       python scripts/bench_quantized.py run MODEL.onnx PHOTOS.safetensors [QUANTIZED.onnx]

Needs numpy, safetensors, pillow, onnx and onnxruntime. IMAGENETTE is the extracted imagenette2-160
(https://github.com/fastai/imagenette). `photos` takes PER_CLASS images of the validation set and
CALIBRATION of the training set. `run` prints the accuracy and the time of one image with one
thread, of the float model and of what `quantize_static` makes of it, which is also saved if a file
is given.
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

# The ImageNet class of each directory.
CLASSES = {
    "n01440764": 0,
    "n02102040": 217,
    "n02979186": 482,
    "n03000684": 491,
    "n03028079": 497,
    "n03394916": 566,
    "n03417042": 569,
    "n03425413": 571,
    "n03445777": 574,
    "n03888257": 701,
}


def photos(root, out, per_class=50, calibration=100):
    from PIL import Image

    def read(path):
        im = Image.open(path).convert("RGB")
        scale = 256 / min(im.size)
        im = im.resize([round(s * scale) for s in im.size], Image.BILINEAR)
        left, top = (im.width - 224) // 2, (im.height - 224) // 2
        a = np.asarray(im.crop((left, top, left + 224, top + 224)), np.float32) / 255
        a = (a - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        return a.transpose(2, 0, 1)

    def some(split, count):
        found = [(p, k) for d, k in CLASSES.items() for p in sorted((Path(root) / split / d).glob("*.JPEG"))[:count]]
        return np.stack([read(p) for p, _ in found]), np.int32([k for _, k in found])

    x, labels = some("val", int(per_class))
    samples, _ = some("train", int(calibration) // len(CLASSES))
    save_file({"x": np.ascontiguousarray(x), "labels": labels, "samples": np.ascontiguousarray(samples)}, out)
    print(x.shape, samples.shape)


def run(model, data, keep=None):
    import onnx
    import onnxruntime as ort
    from onnx import version_converter
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    ort.set_default_logger_severity(3)
    data = load_file(data)

    def session(path, threads):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])

    name = session(model, 1).get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.left = iter(data["samples"])

        def get_next(self):
            return next(({name: x[None]} for x in self.left), None)

    def measure(what, path):
        s = session(path, 0)
        picks = np.array([s.run(None, {name: x[None]})[0].argmax() for x in data["x"]])
        s, x, times = session(path, 1), data["x"][:1], []
        for _ in range(60):
            t = time.perf_counter()
            s.run(None, {name: x})
            times.append(time.perf_counter() - t)
        right = (picks == data["labels"]).mean() * 100
        print(f"onnxruntime {what}: {right:.1f} % right, {min(times) * 1e3:.2f} ms least, {np.median(times) * 1e3:.2f} median, {Path(path).stat().st_size / 1e6:.1f} MB", flush=True)
        return picks

    with tempfile.TemporaryDirectory() as t:
        ready, q = Path(t) / "ready.onnx", Path(keep or Path(t) / "q.onnx")
        # Scales per channel need operator set 13.
        m = onnx.load(model)
        if m.opset_import[0].version < 13:
            m = version_converter.convert_version(m, 13)
        onnx.save(m, Path(t) / "m.onnx")
        quant_pre_process(Path(t) / "m.onnx", ready)
        quantize_static(
            ready,
            q,
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        a = measure("F32", model)
        b = measure("8 bits", q)
        print(f"same class: {(a == b).mean() * 100:.1f} %")


{"photos": photos, "run": run}[sys.argv[1]](*sys.argv[2:])
