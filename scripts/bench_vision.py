"""OpenCV's side of the `vision_bench` example of forja-vision, on `float32` images of 1080 x 1920 with 3
channels: best of 7 after two warm-up runs. NMS is torchvision's.

Usage: python scripts/bench_vision.py   (needs opencv-python-headless, torch and torchvision)
"""
import time

import cv2
import numpy as np
import torch
import torchvision


def show(what, f):
    def run():
        start = time.perf_counter()
        f()
        return (time.perf_counter() - start) * 1e3

    run(), run()
    print(f"  {what}: {min(run() for _ in range(7)):.2f} ms", flush=True)


print(f"OpenCV {cv2.__version__}, {cv2.getNumThreads()} threads")
rng = np.random.default_rng(0)
x = rng.random((1080, 1920, 3), np.float32)
for k in [3, 15]:
    show(f"dilate rectangle {k}", lambda: cv2.dilate(x, np.ones((k, k), np.uint8)))
    show(f"dilate ellipse {k}", lambda: cv2.dilate(x, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    show(f"box blur {k}", lambda: cv2.blur(x, (k, k)))
for k in [3, 5]:
    show(f"median {k}", lambda: cv2.medianBlur(x, k))
hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
show("RGB to HSV", lambda: cv2.cvtColor(x, cv2.COLOR_RGB2HSV))
show("HSV to RGB", lambda: cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
turn = cv2.getRotationMatrix2D((960, 540), 17.2, 1)
show("rotation", lambda: cv2.warpAffine(x, turn, (1920, 1080), borderMode=cv2.BORDER_REPLICATE))
mask = (cv2.blur(rng.standard_normal((1080, 1920)).astype(np.float32), (9, 9)) > 0).astype(np.uint8)
count = cv2.connectedComponents(mask)[0] - 1
show(f"{count} connected components", lambda: cv2.connectedComponentsWithStats(mask, connectivity=8))
corner = torch.rand(10_000, 2) * 1000
boxes, scores = torch.cat([corner, corner + 5 + torch.rand(10_000, 2) * 55], 1), torch.rand(10_000)
show("nms of 10000 boxes", lambda: torchvision.ops.nms(boxes, scores, 0.5))
