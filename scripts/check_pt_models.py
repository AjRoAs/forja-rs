#!/usr/bin/env python3
"""Runs examples/pt on each device and compares its outputs with PyTorch's on the same
checkpoint.

    cargo build --release --example pt
    python check_pt_models.py BINARY WORK resnet18 resnet18-f37072fd.pth DEVICE...   # torchvision
    python check_pt_models.py BINARY WORK bert pytorch_model.bin config.json DEVICE...  # transformers

The checkpoints are those of download.pytorch.org/models and of the Hugging Face hub. WORK is a
directory for the inputs and outputs.
"""

import array
import json
import subprocess
import sys
from pathlib import Path

import torch

LIMIT = 1e-4  # Largest difference allowed, relative to the largest output.


def compare(command, work, devices, expected):
    failed = False
    for device in devices:
        out = work / "out.f32"
        out.unlink(missing_ok=True)
        args = [a if a != "DEVICE" else device for a in command] + [str(out)]
        subprocess.run(args, check=True)
        got = torch.tensor(array.array("f", out.read_bytes()).tolist())
        assert got.shape == expected.shape, (got.shape, expected.shape)
        error = ((got - expected).abs().max() / expected.abs().max()).item()
        top = ""
        if expected.numel() == 1000:
            top = f", class {got.argmax().item()} (PyTorch {expected.argmax().item()})"
        print(f"{device}: {expected.numel()} values, error {error:.2e}{top}")
        failed |= not error <= LIMIT
    if failed:
        sys.exit("differs from PyTorch")


def main():
    binary, work, kind, weights, *rest = sys.argv[1:]
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    # weights_only=False only for the TAR files of old torchvision, which torch refuses
    # otherwise. Run this on checkpoints from their publishers only.
    with open(weights, "rb") as f:
        old = f.read(262)[257:] == b"ustar"
    state = torch.load(weights, map_location="cpu", weights_only=not old)
    if kind == "resnet18":
        import torchvision

        model = torchvision.models.resnet18().eval()
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all(k.endswith("num_batches_tracked") for k in missing)
        pixels = torch.randint(0, 256, (224, 224, 3), dtype=torch.uint8)
        (work / "image.rgb").write_bytes(bytes(pixels.flatten().tolist()))
        x = pixels.permute(2, 0, 1)[None] / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        with torch.no_grad():
            expected = model((x - mean) / std).flatten()
        command = [binary, "resnet18", weights, str(work / "image.rgb"), "DEVICE"]
        devices = rest
    else:
        import transformers

        config_path, *devices = rest
        config = json.loads(Path(config_path).read_text())
        model = transformers.BertModel(transformers.BertConfig(**config), add_pooling_layer=False)
        renamed = {
            k.removeprefix("bert.").replace("LayerNorm.gamma", "LayerNorm.weight")
            .replace("LayerNorm.beta", "LayerNorm.bias"): v
            for k, v in state.items()
        }
        missing, _ = model.eval().load_state_dict(renamed, strict=False)
        assert not missing, missing
        ids = torch.randint(1000, config["vocab_size"], (1, 24))
        (work / "ids.txt").write_text(" ".join(map(str, ids[0].tolist())))
        with torch.no_grad():
            expected = model(ids).last_hidden_state.flatten()
        heads = str(config["num_attention_heads"])
        command = [binary, "bert", weights, str(work / "ids.txt"), heads, "DEVICE"]
    compare(command, work, devices, expected)


if __name__ == "__main__":
    main()
