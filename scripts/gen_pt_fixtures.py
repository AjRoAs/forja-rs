#!/usr/bin/env python3
"""Writes tests/data/pt: PyTorch checkpoints for tests/store.rs and the values that PyTorch reads
from them (expected.safetensors).

    python scripts/gen_pt_fixtures.py          # needs torch and safetensors

PyTorch no longer writes the TAR format of 0.1, so `tar()` writes it here and PyTorch reads it
back: the expected values are what `torch.load` returns, not what was meant to be written.
"""

import argparse
import collections
import io
import os
import pickle
import struct
import tarfile
from pathlib import Path

import torch
from safetensors.torch import save_file

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "pt"


def tensors():
    torch.manual_seed(0)
    base = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
    shared = torch.randn(24)
    out = collections.OrderedDict()
    out["f32"] = torch.randn(3, 4)
    out["f64"] = torch.randn(5, dtype=torch.float64)
    out["f16"] = torch.randn(7).half()
    out["bf16"] = torch.randn(7).bfloat16()
    for name in ["int64", "int32", "int16", "int8"]:
        out[name] = torch.tensor([-3, -1, 0, 1, 100], dtype=getattr(torch, name))
    for name in ["uint8", "uint16", "uint32", "uint64"]:
        out[name] = torch.tensor([0, 1, 7, 200], dtype=getattr(torch, name))
    out["bool"] = torch.tensor([[True, False], [False, True]])
    for name in ["float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz"]:
        out[name] = torch.tensor([0.0, 1.0, -2.5, 0.125]).to(getattr(torch, name))
    out["scalar"] = torch.tensor(2.5)
    out["empty"] = torch.zeros(0, 3)
    out["transposed"] = base[0].t()
    out["permuted"] = base.permute(2, 0, 1)
    out["sliced"] = base[1:, ::2, 1::3]
    out["offset"] = base[2, 3]
    out["expanded"] = torch.tensor([[1.0], [2.0]]).expand(2, 3)
    out["shared.a"] = shared[:12].reshape(3, 4)
    out["shared.b"] = shared[12:].reshape(2, 6)
    out["tied"] = out["shared.a"]
    out["parameter"] = torch.nn.Parameter(torch.randn(2, 2))
    return out


# The types that the pickles up to 1.5 can say.
OLD = ["f32", "f64", "f16", "bf16", "int64", "int32", "int16", "int8", "uint8", "bool", "scalar",
       "empty", "transposed", "permuted", "sliced", "offset", "expanded", "shared.a", "shared.b",
       "tied", "parameter"]


class Args:
    """Stands for the global of a type in the TAR pickles."""

    def __init__(self, name):
        self.name = name


def global_(name):
    module, attr = name.rsplit(".", 1)
    return b"c%s\n%s\n" % (module.encode(), attr.encode())


def tar(path):
    """The layout of torch.save in 0.1: see `_legacy_load` in torch/serialization.py."""
    p = lambda v: pickle.dumps(v, protocol=2)
    base = torch.arange(12, dtype=torch.float32)
    longs = torch.tensor([5, -6, 7], dtype=torch.int64)
    # Storage 30 is a view of storage 10.
    storages = io.BytesIO()
    storages.write(p(2))
    for key, kind, t in [(10, "torch.FloatStorage", base), (20, "torch.LongStorage", longs)]:
        storages.write(b"\x80\x02(K%cX\x03\x00\x00\x00cpu%stq\x00." % (key, global_(kind)))
        storages.write(struct.pack("<q", t.numel()))
        storages.write(t.numpy().tobytes())
    storages.write(p([(30, 10, 4, 8)]))

    described = [
        (1, 10, "torch.FloatTensor", [3, 4], [1, 3], 0),
        (2, 20, "torch.LongTensor", [3], [1], 0),
        (3, 30, "torch.FloatTensor", [2, 3], [3, 1], 1),
    ]
    body = io.BytesIO()
    body.write(p(len(described)))
    for key, storage, kind, shape, stride, offset in described:
        body.write(b"\x80\x02(K%cK%c%stq\x00." % (key, storage, global_(kind)))
        body.write(struct.pack("<ii", len(shape), 0))
        body.write(struct.pack(f"<{2 * len(shape) + 1}q", *shape, *stride, offset))

    # {"weight": Parameter(tensor 1), "count": tensor 2, "view": tensor 3, "epoch": 4}, with
    # the parameter and the ids as torchvision's resnet18-5c106cde.pth has them.
    text = lambda s: b"X" + struct.pack("<I", len(s)) + s.encode()
    root = (b"\x80\x02}(" + text("weight") + global_("torch.nn.parameter.Parameter") + b")\x81("
            + text("1") + b"QNN\x88\x89tb" + text("count") + text("2") + b"Q"
            + text("view") + b"K\x03Q" + text("epoch") + b"K\x04u.")
    entries = [
        ("sys_info", p({"little_endian": True, "protocol_version": 1000})),
        ("pickle", root),
        ("tensors", body.getvalue()),
        ("storages", storages.getvalue()),
    ]
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as archive:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 1.5  # A PAX header, as the files of torchvision have.
            archive.addfile(info, io.BytesIO(data))


class Evil:
    def __reduce__(self):
        return (os.system, ("touch PWNED",))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = tensors()
    state = collections.OrderedDict(values)
    state._metadata = {"": {"version": 1}}
    torch.save(state, OUT / "zip.pt")
    old = collections.OrderedDict((k, values[k]) for k in OLD)
    torch.save(old, OUT / "legacy.pt", _use_new_zipfile_serialization=False)
    nested = {"model": {"w": torch.ones(2, 3), "list": [torch.zeros(2), torch.arange(3)]},
              "epoch": 7, "lr": 0.5, "name": "run", "size": torch.Size([1, 2]), "done": False,
              "none": None}
    torch.save(nested, OUT / "nested.pt")
    args = argparse.Namespace(lr=0.5, sizes=[3, 4], nested=argparse.Namespace(deep=True),
                              mean=torch.tensor([0.5, 0.25]))
    torch.save({"model": {"w": torch.ones(2, 3)}, "args": args}, OUT / "args.pt")
    torch.save({"w": torch.ones(2), "x": Evil()}, OUT / "evil.pt")
    torch.save({"w": torch.ones(2), "x": Evil()}, OUT / "evil-legacy.pt",
               _use_new_zipfile_serialization=False)
    tar(OUT / "tar.pt")

    expected = {}
    for file in ["zip", "legacy", "tar"]:
        loaded = torch.load(OUT / f"{file}.pt", weights_only=file == "zip")
        for name, t in loaded.items():
            if isinstance(t, torch.Tensor):
                # A copy: safetensors refuses tensors that share memory.
                expected[f"{file}/{name}"] = t.detach().contiguous().clone()
    save_file(expected, OUT / "expected.safetensors")
    for f in sorted(OUT.iterdir()):
        print(f.stat().st_size, f.name)


if __name__ == "__main__":
    main()
