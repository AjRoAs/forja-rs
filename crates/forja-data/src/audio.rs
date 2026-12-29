//! WAV files and folders of them.

use std::io::Read;
use std::path::{Path, PathBuf};

use crate::{Dataset, Error, Result};

/// Decoded audio: samples in [-1, 1], interleaved if there are several channels.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    /// The samples, one of each channel in turn.
    pub samples: Vec<f32>,
    /// Samples of each channel in a second.
    pub sample_rate: u32,
    /// How many channels it has.
    pub channels: u16,
}

impl Audio {
    /// The mean of the channels.
    pub fn mono(&self) -> Audio {
        let channels = usize::from(self.channels.max(1));
        let mean = |frame: &[f32]| frame.iter().sum::<f32>() / channels as f32;
        Audio {
            samples: self.samples.chunks_exact(channels).map(mean).collect(),
            sample_rate: self.sample_rate,
            channels: 1,
        }
    }

    /// The same sound at another rate, each channel on its own: see [`resample`].
    pub fn resample(&self, rate: u32) -> Audio {
        let channels = usize::from(self.channels.max(1));
        let one = |c| {
            let samples: Vec<f32> = self
                .samples
                .iter()
                .skip(c)
                .step_by(channels)
                .copied()
                .collect();
            resample(&samples, self.sample_rate, rate)
        };
        let all: Vec<Vec<f32>> = (0..channels).map(one).collect();
        let samples = (0..all[0].len()).flat_map(|i| all.iter().map(move |c| c[i]));
        Audio {
            samples: samples.collect(),
            sample_rate: rate,
            channels: self.channels,
        }
    }
}

/// Samples of one channel taken `from` times a second, as if they had been taken `to` times: a
/// band-limited interpolation with a sinc in a Kaiser window. Tones under 92 % of the highest
/// frequency that both rates can hold come out with an error under 0.0002 of their amplitude, and
/// from 2 % over it they disappear to the same degree.
///
/// The result has `len * to / from` samples, rounded up, and no delay.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    /// Zeros of the sinc on each side.
    const ZEROS: f64 = 96.0;
    const BETA: f64 = 11.5;
    /// Where the filter has fallen to a half.
    const CUTOFF: f64 = 0.96;
    assert!(
        from > 0 && to > 0,
        "rates of {from} and {to} samples per second"
    );
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let gcd = {
        let (mut a, mut b) = (from, to);
        while b > 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    // Every `up` results the filter falls on the samples in the same way.
    let (up, down) = (u64::from(to / gcd), u64::from(from / gcd));
    let scale = CUTOFF * (up as f64 / down as f64).min(1.0);
    let half = ZEROS / scale;
    let bessel = |x: f64| {
        let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
        while term > 1e-12 * sum {
            term *= (x / (2.0 * k)).powi(2);
            sum += term;
            k += 1.0;
        }
        sum
    };
    let filter = |t: f64| {
        let edge = 1.0 - (t / half).powi(2);
        if edge <= 0.0 {
            return 0.0;
        }
        let x = std::f64::consts::PI * scale * t;
        let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
        scale * sinc * bessel(BETA * edge.sqrt()) / bessel(BETA)
    };
    let taps = 2 * half.ceil() as usize + 1;
    let first = -(half.ceil() as i64);
    let count = (samples.len() as u64 * up).div_ceil(down);
    let table: Vec<f64> = (0..up.min(count))
        .flat_map(|phase| {
            let offset = (phase * down % up) as f64 / up as f64;
            let row: Vec<f64> = (0..taps)
                .map(|i| filter((first + i as i64) as f64 - offset))
                .collect();
            // A constant stays what it was.
            let sum: f64 = row.iter().sum();
            row.into_iter().map(move |v| v / sum)
        })
        .collect();
    (0..count)
        .map(|n| {
            let start = (n * down / up) as i64 + first;
            let row = &table[(n % up) as usize * taps..][..taps];
            let skip = (-start).max(0) as usize;
            let inside = samples.iter().skip((start + skip as i64) as usize);
            let pairs = row.iter().skip(skip).zip(inside);
            pairs.map(|(w, &x)| w * f64::from(x)).sum::<f64>() as f32
        })
        .collect()
}

/// Reads WAV with 8 to 32 bit integers or 32 bit floats.
pub fn read_wav(reader: impl Read) -> Result<Audio> {
    let bad = |e: hound::Error| Error::Format(format!("wav: {e}"));
    let mut wav = hound::WavReader::new(reader).map_err(bad)?;
    let spec = wav.spec();
    let samples = match spec.sample_format {
        hound::SampleFormat::Float => wav.samples::<f32>().collect::<std::result::Result<_, _>>(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            wav.samples::<i32>()
                .map(|s| s.map(|s| s as f32 * scale))
                .collect()
        }
    }
    .map_err(bad)?;
    Ok(Audio {
        samples,
        sample_rate: spec.sample_rate,
        channels: spec.channels,
    })
}

/// Reads a WAV file: see [`read_wav`].
pub fn load_wav(path: impl AsRef<Path>) -> Result<Audio> {
    let path = path.as_ref();
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    read_wav(file).map_err(|e| Error::Format(format!("{}: {e}", path.display())))
}

/// A recording of an [`AudioFolder`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioItem {
    /// The sound.
    pub audio: Audio,
    /// Position of the class folder's name in [`AudioFolder::classes`].
    pub label: usize,
    /// The file it comes from.
    pub path: PathBuf,
}

/// `root/.../class/*.wav`, decoded when asked for. Classes are sorted by name.
pub struct AudioFolder {
    files: Vec<(PathBuf, usize)>,
    classes: Vec<String>,
}

impl AudioFolder {
    /// Looks for the files. A folder that cannot be read is an error.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let (files, classes) = crate::walk::class_folders(root.as_ref(), &["wav"])?;
        Ok(AudioFolder { files, classes })
    }

    /// The names of the classes, which the labels number.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }
}

impl Dataset for AudioFolder {
    type Item = AudioItem;

    fn len(&self) -> usize {
        self.files.len()
    }

    fn get(&self, index: usize) -> Result<AudioItem> {
        self.check(index)?;
        let (path, label) = &self.files[index];
        Ok(AudioItem {
            audio: load_wav(path)?,
            label: *label,
            path: path.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, rate: u32, len: usize) -> Vec<f32> {
        let step = std::f64::consts::TAU * hz / f64::from(rate);
        (0..len).map(|i| (step * i as f64).sin() as f32).collect()
    }

    /// The largest value, away from the ends, where the filter runs out of samples.
    fn middle(v: impl ExactSizeIterator<Item = f32>) -> f32 {
        let len = v.len();
        v.skip(len / 4)
            .take(len / 2)
            .fold(0.0, |m, x| m.max(x.abs()))
    }

    #[test]
    fn a_tone_is_the_same_tone_at_another_rate() {
        for (from, to) in [
            (44100, 24000),
            (16000, 24000),
            (48000, 24000),
            (22050, 24000),
            (24000, 16000),
            (8000, 44100),
        ] {
            let top = f64::from(from.min(to)) / 2.0;
            for hz in [0.01 * top, 0.4 * top, 0.92 * top] {
                let got = resample(&tone(hz, from, from as usize / 4), from, to);
                assert_eq!(
                    got.len(),
                    (from as usize / 4 * to as usize).div_ceil(from as usize)
                );
                let want = tone(hz, to, got.len());
                let error = middle(got.iter().zip(&want).map(|(a, b)| a - b));
                assert!(error < 2e-4, "{from} to {to}, {hz} Hz: {error}");
            }
            // A tone that the lower rate cannot hold leaves nothing.
            if to < from {
                let got = resample(&tone(1.02 * top, from, from as usize / 4), from, to);
                assert!(middle(got.into_iter()) < 2e-4, "{from} to {to}");
            }
        }
    }

    #[test]
    fn channels_stay_apart_and_average() {
        let samples = (0..400).flat_map(|_| [0.5, -0.25]).collect();
        let a = Audio {
            samples,
            sample_rate: 8000,
            channels: 2,
        };
        let b = a.resample(16000);
        assert_eq!(
            (b.samples.len(), b.sample_rate, b.channels),
            (1600, 16000, 2)
        );
        assert!((b.samples[800] - 0.5).abs() < 1e-6 && (b.samples[801] + 0.25).abs() < 1e-6);
        assert!(middle(b.mono().samples.iter().map(|x| x - 0.125)) < 1e-6);
        assert!(resample(&[], 8000, 16000).is_empty());
        assert_eq!(resample(&[1.0, 2.0], 8000, 8000), [1.0, 2.0]);
        // Shorter than the filter.
        assert_eq!(resample(&[1.0, 1.0, 1.0], 48000, 24000).len(), 2);
    }
}
