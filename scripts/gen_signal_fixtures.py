"""Writes tests/data/torch_signal.safetensors: Fourier transforms computed by PyTorch in float64, with
their gradients, for tests/signal.rs.

Usage: python scripts/gen_signal_fixtures.py   (needs torch and safetensors)
"""
from pathlib import Path

import torch
from safetensors.torch import save_file

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = {}
r = torch.randn
real, cplx = torch.view_as_real, torch.view_as_complex
fft = torch.fft


def case(name, f, *inputs):
    """Stores inputs, f(inputs), and gradients of sum(f * weights)."""
    xs = [x.clone().requires_grad_() for x in inputs]
    y = f(*xs)
    w = torch.randn_like(y)
    (y * w).sum().backward()
    out[f"{name}.y"] = y.detach().contiguous()
    out[f"{name}.w"] = w
    for i, x in enumerate(xs):
        out[f"{name}.x{i}"] = x.detach().contiguous()
        out[f"{name}.g{i}"] = x.grad.contiguous()


# 77 has no factor 2, 67 is prime, and 34 is twice a prime that has no pass.
for n in [1, 2, 12, 77, 67, 34]:
    case(f"fft_{n}", lambda x: real(fft.fft(cplx(x))), r(3, n, 2))
    case(f"ifft_{n}", lambda x: real(fft.ifft(cplx(x))), r(3, n, 2))
    case(f"rfft_{n}", lambda x: real(fft.rfft(x)), r(3, n))
    case(f"irfft_{n}", lambda x: fft.irfft(cplx(x), n), r(3, n // 2 + 1, 2))
case("fft_axis", lambda x: real(fft.fft(cplx(x), dim=1)), r(2, 10, 3, 2))
case("fft_cut", lambda x: real(fft.fft(cplx(x), n=6)), r(2, 10, 2))
case("fft_long", lambda x: real(fft.fft(cplx(x), n=16)), r(2, 10, 2))
case("fft_of_real", lambda x: real(fft.fft(x)), r(2, 10))
case("rfft_long", lambda x: real(fft.rfft(x, n=20)), r(2, 9))
case("irfft_default", lambda x: fft.irfft(cplx(x)), r(2, 9, 2))
case("irfft_cut", lambda x: fft.irfft(cplx(x), n=8), r(2, 9, 2))
case("irfft_long", lambda x: fft.irfft(cplx(x), n=24), r(2, 9, 2))

hann = lambda n: torch.hann_window(n)


def stft(x, n, step, window, win=None, center=True, onesided=True):
    y = torch.stft(x, n, step, win, window, center=center, pad_mode="reflect", onesided=onesided, return_complex=True)
    return real(y.transpose(1, 2))


def istft(x, n, step, window, win=None, center=True, onesided=True, length=None):
    y = cplx(x).transpose(1, 2)
    return torch.istft(y, n, step, win, window, center=center, onesided=onesided, length=length)


case("stft", lambda x: stft(x, 16, 4, hann(16)), r(2, 50))
case("stft_plain", lambda x: stft(x, 16, 5, None, center=False), r(2, 50))
case("stft_window", lambda x, w: stft(x, 16, 4, w, 11), r(2, 50), torch.rand(11) + 0.1)
case("stft_short_ones", lambda x: stft(x, 16, 4, None, 11), r(2, 50))
case("stft_twosided", lambda x: stft(x, 15, 4, hann(15), onesided=False), r(2, 50))
case("istft", lambda x: istft(x, 16, 4, hann(16)), r(2, 13, 9, 2))
case("istft_plain", lambda x: istft(x, 16, 5, torch.hamming_window(16), center=False), r(2, 8, 9, 2))
case("istft_window", lambda x: istft(x, 16, 4, torch.hamming_window(11), 11), r(2, 13, 9, 2))
case("istft_cut", lambda x: istft(x, 16, 4, hann(16), length=40), r(2, 13, 9, 2))
case("istft_twosided", lambda x: istft(x, 16, 4, hann(16), onesided=False), r(2, 13, 16, 2))

path = Path(__file__).parent.parent / "tests/data/torch_signal.safetensors"
save_file({k: t.contiguous().clone() for k, t in out.items()}, path)
print(f"{len(out)} tensors, {path.stat().st_size} bytes")
