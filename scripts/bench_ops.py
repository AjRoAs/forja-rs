"""PyTorch times of the operations that `examples/bench -- --speech` times in forja, same shapes, or
with `--losses` or `--layers` those of `examples/bench` with the same option.

Usage: python scripts/bench_ops.py [cpu|cuda] [--losses|--layers] [--tf32]   (needs torch, and torchaudio for RNN-T)

Best of 7 in milliseconds after two warm-up runs; every run ends reading one element of the
result, as forja's bench does, so GPU times include waiting for the device. Convolutions run in
real f32 unless `--tf32` asks for the tensor cores, with 10 bits of mantissa: PyTorch's default.
"""
import sys
import time

import torch
import torch.nn.functional as F

dev = next((a for a in sys.argv[1:] if not a.startswith("--")), "cpu")
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = "--tf32" in sys.argv


def best(f, reps=7):
    def run():
        start = time.perf_counter()
        y = f()
        y.reshape(-1)[0].item()
        return (time.perf_counter() - start) * 1e3

    for _ in range(2):
        run()
    return min(run() for _ in range(reps))


r = lambda *s: torch.randn(*s, device=dev)
print(f"{dev}, {torch.get_num_threads()} threads, torch {torch.__version__}")
if "--argmax" in sys.argv:
    def short(f):
        """10th percentile of 200 runs in microseconds, reading one element back."""
        times = []
        for _ in range(220):
            start = time.perf_counter()
            f().flatten()[0].item()
            times.append((time.perf_counter() - start) * 1e6)
        times = sorted(times[20:])
        return times[len(times) // 10]

    for shape, axis in [((128, 10), 1), ((64, 1000), 1), ((8, 32000), 1), ((1, 4_000_000), 1), ((1000, 256), 0)]:
        x = r(*shape)
        best_us = short(lambda: x.amax(axis, keepdim=True))
        position = short(lambda: x.argmax(axis, keepdim=True))
        print(f"  argmax {list(shape)} axis {axis}: {position:.1f} us (max_axis {best_us:.1f} us)")
    x = (r(128, 10) * 100).to(torch.int32)
    best_us = short(lambda: x.amax(1, keepdim=True))
    print(f"  argmax I32 [128, 10]: {short(lambda: x.argmax(1, keepdim=True)):.1f} us (max_axis {best_us:.1f} us)")
    sys.exit()

if "--losses" in sys.argv:
    def labels(batch, count, classes):
        return (1 + torch.arange(batch * count) * 7919 % (classes - 1)).reshape(batch, count)

    def gradient(x, loss):
        x.grad = None
        loss(x).backward()
        return x.grad

    for steps, batch, classes, count in [(500, 16, 32, 100), (1500, 1, 32, 200), (250, 16, 5000, 50)]:
        x = r(steps, batch, classes).requires_grad_()
        # Lengths on the CPU, which is the faster way for the native kernel.
        y, n, m = labels(batch, count, classes).to(dev), [steps] * batch, [count] * batch
        ms = best(lambda: gradient(x, lambda x: F.ctc_loss(x.log_softmax(2), y, n, m)))
        print(f"  CTC, {steps} steps, batch {batch}, {classes} classes, {count} labels: {ms:.2f} ms")
    from torchaudio.functional import rnnt_loss
    for batch, steps, count, classes in [(8, 200, 40, 512), (4, 100, 20, 4096)]:
        x = r(batch, steps, count + 1, classes).requires_grad_()
        y, n, m = (torch.as_tensor(v, dtype=torch.int32, device=dev) for v in (labels(batch, count, classes), [steps] * batch, [count] * batch))
        ms = best(lambda: gradient(x, lambda x: rnnt_loss(x, y, n, m)))
        print(f"  RNN-T, {steps} steps, batch {batch}, {classes} classes, {count} labels: {ms:.2f} ms")
    sys.exit()
if "--layers" in sys.argv:
    def gradient(x, f):
        x.grad = None
        f().sum().backward()
        return x.grad

    def forward(f):
        with torch.no_grad():
            return best(f)

    for n in (1024, 2048):
        a, b = r(n, n), r(n, n)
        print(f"  matmul {n}x{n}: {forward(lambda: a @ b):.3f} ms")
    for shape, out, k, stride, padding in [((16, 32, 56, 56), 64, 3, 1, 1), ((2, 320, 64, 64), 320, 3, 1, 1),
                                           ((2, 320, 64, 64), 320, 3, 2, 1), ((2, 640, 32, 32), 1280, 1, 1, 0),
                                           ((1, 128, 512, 512), 128, 3, 1, 1), ((1, 512, 256, 256), 512, 3, 1, 1),
                                           ((2, 1280, 16, 16), 1280, 3, 1, 1)]:
        x, w = r(*shape).requires_grad_(), r(out, shape[1], k, k).requires_grad_()
        conv = lambda: F.conv2d(x, w, stride=stride, padding=padding)
        print(f"  conv2d {list(shape)}, {out} {k}x{k}, stride {stride}: {forward(conv):.3f} ms, "
              f"with gradients {best(lambda: gradient(x, conv)):.3f} ms")
    x = r(16, 32, 56, 56).requires_grad_()
    for k, s in [(2, 2), (3, 2)]:
        pool = lambda: F.max_pool2d(x, k, s)
        print(f"  max_pool2d {k}x{k}, stride {s}: {forward(pool):.3f} ms, with gradient {best(lambda: gradient(x, pool)):.3f} ms")
    for shape, groups in [((1, 512, 3200), 512), ((8, 256, 1000), 32), ((2, 320, 64, 64), 32), ((1, 128, 512, 512), 32)]:
        x, w, b = r(*shape), r(shape[1]), r(shape[1])
        print(f"  group_norm {list(shape)}, {groups} groups: {forward(lambda: F.group_norm(x, groups, w, b)):.3f} ms")
    x, w, b = r(2, 4096, 320), r(320), r(320)
    print(f"  layer_norm 2x4096x320: {forward(lambda: F.layer_norm(x, (320,), w, b)):.3f} ms")
    for shape in [(64, 256, 256), (16, 1024, 1024), (100_000, 10)]:
        x = r(*shape)
        print(f"  softmax {list(shape)}: {forward(lambda: x.softmax(-1)):.3f} ms")
    x = r(4_000_000)
    print(f"  sum of 4M: {forward(lambda: x + x):.3f} ms")
    sys.exit()
for name, xs, ws, kw in [("depthwise 1024x1000, k 9 (Conformer)", (1, 1024, 1000), (1024, 1, 9), dict(padding=4, groups=1024)),
                         ("512x1000, k 3, dilation 3 (ECAPA)", (1, 512, 1000), (512, 512, 3), dict(padding=3, dilation=3)),
                         ("768x500, k 128, 16 groups (wav2vec2)", (1, 768, 500), (768, 48, 128), dict(padding=64, groups=16))]:
    x, w = r(*xs), r(*ws)
    with torch.no_grad():
        fwd = best(lambda: F.conv1d(x, w, **kw))
    x.requires_grad_()
    w.requires_grad_()

    def both():
        x.grad = w.grad = None
        F.conv1d(x, w, **kw).sum().backward()
        return x.grad

    print(f"  conv1d {name}: {fwd:.2f} ms, with gradients {best(both):.2f} ms")
with torch.no_grad():
    for shape, groups in [((1, 512, 3200), 512), ((8, 256, 1000), 32)]:
        x, w, b = r(*shape), r(shape[1]), r(shape[1])
        print(f"  group_norm {list(shape)}, {groups} groups: {best(lambda: F.group_norm(x, groups, w, b)):.2f} ms")
    lstm = torch.nn.LSTM(60, 128, 4, batch_first=True, bidirectional=True).to(dev)
    x = r(1, 589, 60)
    print(f"  LSTM 4 bidirectional layers of 128, 589 steps (pyannote): {best(lambda: lstm(x)[0]):.2f} ms")
    audio, window = r(1, 480_000), torch.hann_window(400, device=dev)
    stft = lambda: torch.view_as_real(torch.stft(audio, 400, 160, window=window, center=False, return_complex=True))
    print(f"  STFT of 30 s at 16 kHz, 400/160 (Whisper): {best(stft):.2f} ms")
