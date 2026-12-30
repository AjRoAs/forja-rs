# forja-audio

[Español](README.es.md)

What speech models take instead of a waveform, for forja-rs.

```rust
use forja::Tensor;
use forja_audio::{Fbank, LogMel, stack_frames};

/// `x`: signals `[batch, samples]` of 16 kHz, from -1 to 1, on any device.
fn example(x: &Tensor) {
    let whisper = LogMel::whisper(80).run(x); // [batch, 80, frames]
    let parakeet = LogMel::nemo(128).run(x);
    let kaldi = Fbank { gain: 32768.0, ..Fbank::new(16000.0, 80) }.run(x); // [batch, frames, 80]
    let sense_voice = stack_frames(&kaldi, 7, 6); // [batch, frames / 6, 560]
}
```

## What there is

| | What it is | Checked against |
|---|---|---|
| `MelBank` | Triangular filters: Slaney or HTK scale, with area or height of 1, straight in Hz or in mels | librosa; Kaldi's, through its fbank |
| `LogMel` | The logarithm of the power in each filter. `::whisper` and `::nemo`, or any combination of window, ends, floor, logarithm and normalization (Voxtral, SpeechBrain, MedASR) | The Whisper and Parakeet extractors of transformers, and torch |
| `Fbank` | Kaldi's, with a mean and an emphasis for each frame | `torchaudio.compliance.kaldi` |
| `stack_frames` | The low frame rate (LFR) of FunASR | Its definition |

- **Gradients:** all of them.
- **Devices:** made of forja-rs operations, so they run wherever the signal is. **Run only on the CPU so far.**

## Limits

- The signals of a batch are as long as the tensor. Those of different lengths go one by one: padding would change the mean and the maximum.
- `Fbank` has no `dither`, energy column or `snip_edges=False`.
- Reading files and changing their rate is in [forja-data](../forja-data/README.md).

## Tests

```sh
cargo test --release -p forja-audio        # on every visible device
python scripts/gen_audio_fixtures.py       # regenerates the data (librosa, torchaudio, transformers)
```
