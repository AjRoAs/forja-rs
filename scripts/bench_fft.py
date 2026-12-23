"""PyTorch's side of `examples/bench -- --fft`: best of 7 after two warm-up runs, in milliseconds.

Usage: python scripts/bench_fft.py [cpu|cuda]...
"""
import sys
import time

import torch

fft = torch.fft


def timed(f):
    def run():
        start = time.perf_counter()
        y = f()
        (torch.view_as_real(y) if y.is_complex() else y).reshape(-1)[0].item()
        return (time.perf_counter() - start) * 1e3

    run(), run()
    return min(run() for _ in range(7))


for device in sys.argv[1:] or ["cpu"]:
    print(f"PyTorch {torch.__version__} on {device}, {torch.get_num_threads()} threads")
    for count, n in [(3000, 400), (3000, 512), (1, 1024), (1, 2**16), (1, 2**20), (1, 1_000_000), (1, 100_003)]:
        z, x = torch.randn(count, n, dtype=torch.complex64, device=device), torch.randn(count, n, device=device)
        half = fft.rfft(x)
        c, r, i = timed(lambda: fft.fft(z)), timed(lambda: fft.rfft(x)), timed(lambda: fft.irfft(half, n))
        print(f"  {count} of {n}: fft {c:.3f} rfft {r:.3f} irfft {i:.3f} ms")
    audio, w = torch.randn(1, 480_000, device=device), torch.hann_window(400, device=device)
    y = torch.stft(audio, 400, 160, window=w, return_complex=True)
    there = timed(lambda: torch.stft(audio, 400, 160, window=w, return_complex=True))
    back = timed(lambda: torch.istft(y, 400, 160, window=w))
    print(f"  30 s at 16 kHz, 400/160 (Whisper): stft {there:.3f} istft {back:.3f} ms")
