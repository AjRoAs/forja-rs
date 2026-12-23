"""Writes crates/forja-vision/tests/data/vision.safetensors (morphology, filters, colour, components and
affine transforms computed by OpenCV, SciPy and PyTorch) and tests/data/torch_nms.safetensors
(torchvision's nms).

Usage: python scripts/gen_vision_fixtures.py   (needs opencv-python-headless, scipy, torch, torchvision,
safetensors)
"""
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
import torchvision
from safetensors.numpy import save_file

rng = np.random.default_rng(0)
out = {}
root = Path(__file__).parent.parent


def put(name, a):
    out[name] = np.array(a, order="C")


def planes(f, x):
    """An OpenCV function of one [h, w] plane over [n, c, h, w]."""
    return np.stack([np.stack([f(np.ascontiguousarray(p)) for p in image]) for image in x])


x = rng.standard_normal((2, 3, 17, 23)).astype(np.float32)
bytes_ = rng.integers(0, 256, (2, 1, 17, 23), dtype=np.uint8)
put("x", x)
put("bytes", bytes_)

# ---- elements ----
for kind, shape in dict(cross=cv2.MORPH_CROSS, ellipse=cv2.MORPH_ELLIPSE).items():
    for h, w in [(1, 1), (3, 3), (5, 5), (7, 7), (9, 5), (4, 6), (2, 7), (1, 5), (15, 21)]:
        put(f"element.{kind}.{h}.{w}", cv2.getStructuringElement(shape, (w, h)).astype(np.int32))

# ---- morphology ----
elements = {
    "rect": (np.ones((3, 5), np.uint8), (-1, -1)),
    "even": (np.ones((4, 2), np.uint8), (-1, -1)),
    "cross": (cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5)), (-1, -1)),
    "ellipse": (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), (-1, -1)),
    # Two runs in a row, rows that repeat and an anchor in a corner.
    "odd": (np.array([[1, 0, 1, 1], [1, 0, 1, 1], [0, 1, 0, 0]], np.uint8), (0, 0)),
}
borders = dict(replicate=cv2.BORDER_REPLICATE, reflect=cv2.BORDER_REFLECT, reflect101=cv2.BORDER_REFLECT_101)
for name, (k, anchor) in elements.items():
    put(f"morph.{name}.element", k.astype(np.int32))
    for op, f in dict(erode=cv2.erode, dilate=cv2.dilate).items():
        put(f"morph.{name}.{op}", planes(lambda p: f(p, k, anchor=anchor), x))
        put(f"morph.{name}.{op}.bytes", planes(lambda p: f(p, k, anchor=anchor), bytes_))
for name, b in borders.items():
    k = elements["odd"][0]
    put(f"morph.border.{name}", planes(lambda p: cv2.erode(p, k, anchor=(0, 0), borderType=b), x))
put("morph.border.constant", planes(
    lambda p: cv2.dilate(p, elements["odd"][0], anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=1.5), x))
put("morph.twice", planes(lambda p: cv2.dilate(p, elements["cross"][0], iterations=2), x))

# ---- filters ----
kernel = rng.standard_normal((3, 5)).astype(np.float32)
put("filter.kernel", kernel)
for name, b in (borders | dict(constant=cv2.BORDER_CONSTANT)).items():
    put(f"filter.{name}", planes(lambda p: cv2.filter2D(p, cv2.CV_32F, kernel, borderType=b), x))
for size in [3, 5]:
    put(f"box.{size}", planes(lambda p: cv2.blur(p, (size, size)), x))
    put(f"median.{size}", planes(lambda p: cv2.medianBlur(p, size), x))
for size in [3, 5, 7, 11]:
    put(f"median.bytes.{size}", planes(lambda p: cv2.medianBlur(p, size), bytes_))

# ---- colour: [n, c, h, w] of OpenCV's [h, w, c] ----
rgb = rng.random((2, 3, 9, 11)).astype(np.float32)
# Ties between channels, greys, black and white.
corners = [(i, j, k) for i in (0, 0.5, 1) for j in (0, 0.5, 1) for k in (0, 0.5, 1)]
rgb[0, :, :3, :9] = np.array(corners, np.float32).T.reshape(3, 3, 9)
put("rgb", rgb)
convert = lambda a, code: np.stack([np.moveaxis(cv2.cvtColor(np.ascontiguousarray(np.moveaxis(i, 0, -1)), code), -1, 0) for i in a])
put("gray", np.stack([cv2.cvtColor(np.ascontiguousarray(np.moveaxis(i, 0, -1)), cv2.COLOR_RGB2GRAY)[None] for i in rgb]))
put("hsv", convert(rgb, cv2.COLOR_RGB2HSV))
put("rgb.back", convert(out["hsv"], cv2.COLOR_HSV2RGB))

# ---- components, numbered by their first pixel as SciPy does ----
masks = np.stack([rng.random((40, 53)) < p for p in (0.3, 0.45, 0.6, 0.0, 1.0)])
spiral = np.zeros((40, 53), bool)
y0, x0, y1, x1 = 0, 0, 39, 52
while y0 < y1 and x0 < x1:
    spiral[y0, x0:x1 + 1] = spiral[y0:y1 + 1, x1] = spiral[y1, x0 + 2:x1 + 1] = spiral[y0 + 2:y1 + 1, x0 + 2] = True
    y0, x0, y1, x1 = y0 + 2, x0 + 2, y1 - 2, x1 - 2
masks = np.concatenate([masks, spiral[None]])
put("masks", masks.astype(np.uint8))
for name, structure, ways in [("four", None, 4), ("eight", np.ones((3, 3)), 8)]:
    labels, stats = [], []
    for m in masks:
        l, count = scipy.ndimage.label(m, structure)
        labels.append(l)
        # OpenCV numbers them in another order: match them by any pixel.
        n, other, table, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=ways)
        assert n == count + 1
        for i in range(n):
            here = np.argwhere(l == i)
            if len(here) == 0:
                stats.append([0, 0, 0, 0, 0])
                continue
            left, top, w, h, area = table[other[tuple(here[0])]]
            stats.append([area, left, top, left + w - 1, top + h - 1])
    put(f"labels.{name}", np.stack(labels).astype(np.int32))
    put(f"stats.{name}", np.array(stats, np.int32))

# ---- affine transforms ----
image = rng.random((2, 2, 12, 17)).astype(np.float32)
put("image", image)
c, s = np.cos(0.4), np.sin(0.4)
theta = np.array([[c, -s, 0.1], [s, c, -0.2]])
put("theta", theta.astype(np.float32))
t = torch.from_numpy(image)
grid = F.affine_grid(torch.from_numpy(theta).float()[None].expand(2, 2, 3), t.shape, align_corners=True)
for mode, padding in [("bilinear", "border"), ("nearest", "zeros")]:
    put(f"warp.{mode}", F.grid_sample(t, grid, mode, padding, align_corners=True).numpy())
pixels = np.array([[0.9, -0.3, 2.0], [0.25, 1.1, -1.5]])
put("pixels", pixels.astype(np.float32))
put("warp.pixels", planes(lambda p: cv2.warpAffine(p, pixels, (17, 12), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                   borderMode=cv2.BORDER_REPLICATE), image))

path = root / "crates/forja-vision/tests/data/vision.safetensors"
path.parent.mkdir(parents=True, exist_ok=True)
save_file(out, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")

# ---- boxes ----
out = {}
for n in [1, 40, 700]:
    corner = rng.random((n, 2)) * 60
    boxes = np.concatenate([corner, corner + rng.random((n, 2)) * 30], 1).astype(np.float32)
    # Few different scores, so that many tie.
    scores = (rng.integers(0, 50, n) / 50).astype(np.float32) if n == 40 else rng.random(n).astype(np.float32)
    # Ties are not resolved in order by torchvision unless the sort is stable, which its CPU version is.
    put(f"{n}.boxes", boxes)
    put(f"{n}.scores", scores)
    for overlap in [0.1, 0.5]:
        kept = torchvision.ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), overlap)
        put(f"{n}.kept.{overlap}", kept.numpy().astype(np.int32))
path = root / "tests/data/torch_nms.safetensors"
save_file(out, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
