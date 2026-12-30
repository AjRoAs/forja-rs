"""Images of 8 bits resized by Pillow 13 and by torchvision, for `forja_vision::resize_bytes`.

Needs numpy, Pillow 13, torch, torchvision and safetensors. Writes crates/forja-vision/tests/data/resize.safetensors.

    python scripts/gen_resize_fixtures.py
"""

from pathlib import Path

import numpy as np
import PIL
import torch
from PIL import Image
from safetensors.torch import save_file
from torchvision.transforms.v2 import InterpolationMode, functional as F

OUT = Path(__file__).resolve().parent.parent / "crates/forja-vision/tests/data/resize.safetensors"
# `[height, width]`. In some Pillow 13 begins with the height, and in the others with the width.
SIZES = [(43, 61), (28, 28), (84, 112), (20, 61), (43, 90), (5, 7), (30, 50), (30, 90), (42, 62), (2, 1)]


def main():
    assert int(PIL.__version__.split(".")[0]) >= 13, PIL.__version__
    g = np.random.default_rng(3)
    h, w = 43, 61
    x = g.integers(0, 256, (h, w, 3), dtype=np.uint8)
    # Half of it with hard edges, where a cubic goes past 0 and 255.
    x[:, 30:] = np.where(g.random((h, w - 30, 1)) < 0.3, 0, 255)
    chw = torch.from_numpy(x).permute(2, 0, 1).contiguous()
    out = {"image": chw}
    for h, w in SIZES:
        for name in ["Box", "Bilinear", "Hamming", "Bicubic", "Lanczos"]:
            y = np.asarray(Image.fromarray(x).resize((w, h), Image.Resampling[name.upper()]))
            out[f"pillow.{name}.{h}.{w}"] = torch.tensor(y).permute(2, 0, 1).contiguous()
        for name in ["Bilinear", "Bicubic"]:
            for kind, antialias in [("torch", False), ("antialias", True)]:
                y = F.resize(chw, [h, w], InterpolationMode[name.upper()], antialias=antialias)
                out[f"{kind}.{name}.{h}.{w}"] = y.contiguous().clone()
    save_file(out, OUT)
    print(OUT, len(out), OUT.stat().st_size)


if __name__ == "__main__":
    main()
