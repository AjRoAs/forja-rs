//! WAV files and folders of them.

use std::io::Read;
use std::path::{Path, PathBuf};

use crate::{Dataset, Error, Result};

/// Decoded audio: samples in [-1, 1], interleaved if there are several channels.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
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

pub fn load_wav(path: impl AsRef<Path>) -> Result<Audio> {
    let path = path.as_ref();
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    read_wav(file).map_err(|e| Error::Format(format!("{}: {e}", path.display())))
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioItem {
    pub audio: Audio,
    /// Position of the class folder's name in [`AudioFolder::classes`].
    pub label: usize,
    pub path: PathBuf,
}

/// `root/.../class/*.wav`, decoded when asked for. Classes are sorted by name.
pub struct AudioFolder {
    files: Vec<(PathBuf, usize)>,
    classes: Vec<String>,
}

impl AudioFolder {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let (files, classes) = crate::walk::class_folders(root.as_ref(), &["wav"])?;
        Ok(AudioFolder { files, classes })
    }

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
