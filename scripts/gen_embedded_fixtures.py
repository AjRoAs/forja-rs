"""PyTorch's outputs for the network of examples/embedded.

    python scripts/gen_embedded_fixtures.py MNIST_DIR [IMAGES] [OUT]

Reads tests/data/mnist_small.safetensors, which examples/mnist_small.rs trains, and writes the first
IMAGES (100) of the test set to tests/data/mnist_small.bin: the images, one byte per pixel, the labels,
one byte each, and the outputs, 10 little-endian f32 per image. Needs torch, numpy and safetensors.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

data = Path(__file__).resolve().parent.parent / "tests/data"
mnist = Path(sys.argv[1])
count = int(sys.argv[2]) if len(sys.argv) > 2 else 100
out = Path(sys.argv[3]) if len(sys.argv) > 3 else data / "mnist_small.bin"

w = load_file(data / "mnist_small.safetensors")
images = np.fromfile(mnist / "t10k-images-idx3-ubyte", np.uint8)[16:].reshape(-1, 1, 28, 28)[:count]
labels = np.fromfile(mnist / "t10k-labels-idx1-ubyte", np.uint8)[8:][:count]

# In f64, so that the difference is the rounding of forja alone.
w = {k: v.double() for k, v in w.items()}
x = (torch.from_numpy(images.copy()).double() / 255 - 0.1307) / 0.3081
x = F.max_pool2d(F.relu(F.conv2d(x, w["conv1.weight"], w["conv1.bias"])), 2)
x = F.max_pool2d(F.relu(F.conv2d(x, w["conv2.weight"], w["conv2.bias"])), 2)
logits = F.linear(x.flatten(1), w["fc.weight"], w["fc.bias"])

print(f"{(logits.argmax(1).numpy() == labels).sum()} of {len(labels)} right, torch {torch.__version__}")
out.write_bytes(images.tobytes() + labels.tobytes() + logits.numpy().astype("<f4").tobytes())
