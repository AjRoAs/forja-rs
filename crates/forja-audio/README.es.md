# forja-audio

[English](README.md)

Lo que reciben los modelos de voz en vez de la onda, para forja-rs.

```rust
use forja::Tensor;
use forja_audio::{Fbank, LogMel, stack_frames};

/// `x`: señales `[lote, muestras]` de 16 kHz, de -1 a 1, en cualquier dispositivo.
fn ejemplo(x: &Tensor) {
    let whisper = LogMel::whisper(80).run(x); // [lote, 80, tramas]
    let parakeet = LogMel::nemo(128).run(x);
    let kaldi = Fbank { gain: 32768.0, ..Fbank::new(16000.0, 80) }.run(x); // [lote, tramas, 80]
    let sense_voice = stack_frames(&kaldi, 7, 6); // [lote, tramas / 6, 560]
}
```

## Qué hay

| | Qué es | Comprobado contra |
|---|---|---|
| `MelBank` | Filtros triangulares: escala de Slaney o HTK, con área o altura 1, rectos en Hz o en mels | librosa; los de Kaldi, a través de su fbank |
| `LogMel` | El logaritmo de la potencia en cada filtro. `::whisper` y `::nemo`, o cualquier combinación de ventana, extremos, suelo, logaritmo y normalización (Voxtral, SpeechBrain, MedASR) | Los extractores de Whisper y Parakeet de transformers, y torch |
| `Fbank` | El de Kaldi, con media y preénfasis en cada trama | `torchaudio.compliance.kaldi` |
| `stack_frames` | El apilado de tramas (LFR) de FunASR | Su definición |

- **Gradientes:** todos.
- **Dispositivos:** se componen de operaciones de forja-rs, así que van donde esté la señal. **De momento, ejecutados solo en la CPU.**

## Límites

- Las señales de un lote miden lo que el tensor. Las de distinta longitud van de una en una: el relleno cambiaría la media y el máximo.
- `Fbank` no tiene `dither`, columna de energía ni `snip_edges=False`.
- Leer ficheros y cambiar su frecuencia está en [forja-data](../forja-data/README.es.md).

## Pruebas

```sh
cargo test --release -p forja-audio        # en cada dispositivo visible
python scripts/gen_audio_fixtures.py       # regenera los datos (librosa, torchaudio, transformers)
```
