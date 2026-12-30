"""Mel filters, log-mel spectrograms and Kaldi's fbank, for the crate forja-audio.

Needs numpy, torch, torchaudio, librosa, transformers and safetensors.
Writes crates/forja-audio/tests/data/audio.safetensors.

    python scripts/gen_audio_fixtures.py
"""

import math
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio
from safetensors.torch import save_file
from torchaudio.compliance import kaldi
from transformers import ParakeetFeatureExtractor, WhisperFeatureExtractor

OUT = Path(__file__).resolve().parent.parent / "crates/forja-audio/tests/data/audio.safetensors"
RATE = 16000


def signals(n):
    """Tones that change, a click and noise, so that no filter is left without power."""
    g = np.random.default_rng(n)
    t = np.arange(n) / RATE
    a = 0.3 * np.sin(2 * np.pi * (200 + 900 * t) * t) + 0.02 * g.standard_normal(n)
    b = 0.1 * np.sin(2 * np.pi * 3000 * t) * np.exp(-9 * t) + 0.05 * g.standard_normal(n) + 0.1
    b[n // 3] += 0.8
    return np.stack([a, b]).astype(np.float32)


def main():
    torch.set_grad_enabled(False)
    out = {}
    out["bank.slaney"] = librosa.filters.mel(sr=RATE, n_fft=400, n_mels=80, dtype=np.float64)
    out["bank.slaney128"] = librosa.filters.mel(sr=RATE, n_fft=512, n_mels=128, dtype=np.float64)
    out["bank.limits"] = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=40, fmin=80, fmax=7600, htk=True, norm=None, dtype=np.float64)
    # A whole second is a multiple of the step, and the other is not.
    for n in [4800, 5003]:
        x = signals(n)
        out[f"{n}.x"] = x
        for mels in [80, 128]:
            f = WhisperFeatureExtractor(feature_size=mels)
            out[f"{n}.whisper{mels}"] = f._torch_extract_fbank_features(x)
        f = ParakeetFeatureExtractor(feature_size=80)
        y = [f(s, sampling_rate=RATE, return_tensors="pt").input_features[0] for s in x]
        out[f"{n}.nemo"] = torch.stack(y).transpose(1, 2)
        torch.set_default_dtype(torch.float64)
        wide = torch.from_numpy(x).double()
        for name, more in dict(povey={}, hamming=dict(window_type="hamming"), low=dict(num_mel_bins=23, low_freq=0.0, high_freq=-400.0, preemphasis_coefficient=0.0)).items():
            more = dict(num_mel_bins=80) | more
            y = [kaldi.fbank(s[None] * 32768, sample_frequency=RATE, **more) for s in wide]
            out[f"{n}.kaldi.{name}"] = torch.stack(y)
        # The rest of the options, with the pieces of torch and torchaudio.
        spec = torch.stft(wide, 400, 160, 400, torch.hamming_window(400), return_complex=True, pad_mode="constant").abs() ** 2
        power = torch.from_numpy(out["bank.slaney"]) @ spec
        # One by one: it takes the largest of all the channels.
        db = torch.stack([torchaudio.functional.amplitude_to_DB(p, 10.0, 1e-10, 0.0, 30.0) for p in power])
        out[f"{n}.decibels"] = db - db.mean(-1, keepdim=True)
        frames = wide.unfold(1, 400, 160) * torch.hann_window(400, periodic=False)
        power = torch.fft.rfft(frames, 512).abs() ** 2 @ torch.from_numpy(out["bank.slaney128"]).T
        out[f"{n}.inside"] = power.clamp(min=1e-5).log().transpose(1, 2)
        spec = torch.stft(wide, 400, 160, 400, torch.hann_window(400), return_complex=True).abs() ** 2
        level = (torch.from_numpy(out["bank.slaney"]) @ spec).clamp(min=1e-10).log10()
        out[f"{n}.fixed"] = (level.clamp(min=1.5 - 8) + 4) / 4
        # FunASR's `apply_lfr`, 7 frames every 6.
        torch.set_default_dtype(torch.float32)
        y = torch.arange(2 * (n // 500) * 3).reshape(2, -1, 3).float()
        long = torch.cat([y[:, :1].repeat(1, 3, 1), y, y[:, -1:].repeat(1, 9, 1)], 1)
        count = math.ceil(y.shape[1] / 6)
        out[f"{n}.stack.x"] = y
        out[f"{n}.stack.y"] = torch.stack([long[:, 6 * i : 6 * i + 7].reshape(2, -1) for i in range(count)], 1)
    out = {k: torch.as_tensor(np.asarray(v)).contiguous().clone() for k, v in out.items()}
    # What was computed in 64 bits is compared in 32.
    out = {k: v if k.startswith("bank") else v.float() for k, v in out.items()}
    save_file(out, OUT)
    print(OUT, len(out), OUT.stat().st_size)


if __name__ == "__main__":
    main()
