"""PyTorch times of the operations that `examples/bench -- --speech` times in forja, same shapes, or
with `--losses` those of `examples/bench -- --losses`.

Usage: python scripts/bench_ops.py [cpu|cuda] [--losses]   (needs torch, and torchaudio for RNN-T)

Best of 7 in milliseconds after two warm-up runs; every run ends reading one element of the
result, as forja's bench does, so GPU times include waiting for the device.
"""
import sys
import time

import torch
import torch.nn.functional as F

dev = next((a for a in sys.argv[1:] if not a.startswith("--")), "cpu")
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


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
