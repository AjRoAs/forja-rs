"""Checks the ONNX files that forja writes with the reference checker and onnxruntime.

Usage: python scripts/check_onnx_export.py DIR            models of examples/onnx_export
       python scripts/check_onnx_export.py DIR MODELS     what --again saved, against the originals

Needs onnx, onnxruntime, numpy and safetensors. Ends with an error if something differs.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ort.set_default_logger_severity(4)


def session(path):
    options = ort.SessionOptions()
    # The operators as they are written, not what onnxruntime makes of them.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def networks(root):
    from safetensors.numpy import load_file

    bad = 0
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for file in ("model.onnx", "fixed.onnx", "apart.onnx"):
            path = folder / file
            onnx.checker.check_model(str(path), full_check=True)
            model = onnx.load(path)
            weights = [i.name for i in model.graph.initializer]
            s = session(path)
            for rows in (4,) if file == "fixed.onnx" else (1, 3, 4):
                data = load_file(folder / f"{rows}.safetensors")
                got = s.run(["y"], {"x": data["x"]})[0]
                assert got.shape == data["y"].shape, (path, got.shape, data["y"].shape)
                error = np.abs(got - data["y"]).max() / np.abs(data["y"]).max()
                ok = error < 1e-5
                bad += not ok
                print(f"{folder.name}/{file} batch {rows}: error {error:.1e}{'' if ok else ' WRONG'}")
        print("  weights:", ", ".join(w for w in weights if "." in w)[:200])
        print("  apart:", (folder / "apart.onnx").stat().st_size, "bytes and", (folder / "apart.onnx.data").stat().st_size)
    return bad


def value(path):
    if path.with_suffix(".pb").exists():
        return numpy_helper.to_array(onnx.load_tensor(str(path.with_suffix(".pb"))))
    if path.is_dir():
        return [value(p.with_suffix("")) for p in sorted(path.iterdir(), key=lambda p: int(p.stem))]
    return None


def same(a, b):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    if a is None or b is None:
        return a is b
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def again(root, models):
    """Both files must give the same bits, or fail both."""
    equal, both_fail, bad, invalid = 0, 0, [], []
    for folder in sorted(p for p in root.iterdir() if (p / "model.onnx").exists()):
        name = folder.name
        data = models / name / "test_data_set_0"
        try:
            onnx.checker.check_model(str(models / name / "model.onnx"))
            try:
                onnx.checker.check_model(str(folder / "model.onnx"))
            except Exception as e:
                invalid.append((name, str(e).splitlines()[0][:150]))
        except Exception:
            pass
        results = []
        for path in (models / name / "model.onnx", folder / "model.onnx"):
            try:
                s = session(path)
                feed = {}
                for i, x in enumerate(s.get_inputs()):
                    v = value(data / f"input_{i}")
                    if v is not None:
                        feed[x.name] = v
                results.append(("ok", s.run(None, feed)))
            except Exception as e:
                results.append(("error", str(e).splitlines()[0][:200]))
        (ka, a), (kb, b) = results
        if ka == kb == "ok" and same(a, b):
            equal += 1
        elif ka == kb == "error":
            both_fail += 1
        else:
            bad.append((name, a if ka == "error" else "", b if kb == "error" else "other values"))
    print(f"equal {equal}, not in onnxruntime either way {both_fail}, different {len(bad)}, invalid {len(invalid)}")
    for row in bad + invalid:
        print("  ", *row)
    return len(bad) + len(invalid)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    sys.exit(bool(again(root, Path(sys.argv[2])) if len(sys.argv) > 2 else networks(root)))
