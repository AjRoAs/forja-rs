//! MNIST, CIFAR, AG News and Speech Commands, downloaded once and checked against the SHA-256
//! of the files their publishers serve. Each has a constructor with the cache folder of
//! [`cache_dir`] and an `in_dir` one with another.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::archive::{gunzip, untar_gz};
use crate::audio::{Audio, load_wav};
use crate::download::{cache_dir, download, temporary};
use crate::{Dataset, Error, InMemory, Result};

/// Makes the folder `root/name` with `fill`, or leaves it as it is if it exists: it only takes
/// that name once `fill` has succeeded.
fn prepared(root: &Path, name: &str, fill: impl FnOnce(&Path) -> Result<()>) -> Result<PathBuf> {
    let dir = root.join(name);
    if dir.is_dir() {
        return Ok(dir);
    }
    fs::create_dir_all(root)?;
    let part = temporary(&dir);
    fs::create_dir_all(&part)?;
    let result = fill(&part).and_then(|()| match fs::rename(&part, &dir) {
        // Another process got there first.
        Err(e) if !dir.is_dir() => Err(e.into()),
        _ => Ok(()),
    });
    let _ = fs::remove_dir_all(&part);
    result.map(|()| dir)
}

/// Downloads a `.tar.gz`, checks it, unpacks it and deletes it.
fn unpacked(root: &Path, name: &str, url: &str, sha256: &str, limit: u64) -> Result<PathBuf> {
    prepared(root, name, |part| {
        let archive = root.join(format!("{name}.tar.gz"));
        download(url, &archive, sha256)?;
        untar_gz(&archive, part, limit)?;
        fs::remove_file(archive)?;
        Ok(())
    })
}

/// A part of a dataset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// To train with.
    Train,
    /// To choose settings with. Of these datasets, only [`SpeechCommands`] has one; the others give an
    /// error.
    Validation,
    /// To measure the final model with.
    Test,
}

/// A digit, 28 by 28 grey pixels row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct MnistItem {
    /// The 784 pixels, from 0 for the background to 255.
    pub image: Vec<u8>,
    /// The digit, from 0 to 9.
    pub label: u8,
}

const MNIST_URL: &str = "https://storage.googleapis.com/cvdf-datasets/mnist/";
const MNIST_FILES: [(&str, &str); 4] = [
    (
        "train-images-idx3-ubyte",
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    ),
    (
        "train-labels-idx1-ubyte",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    ),
    (
        "t10k-images-idx3-ubyte",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    ),
    (
        "t10k-labels-idx1-ubyte",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
];

/// The data of an IDX file of unsigned bytes whose items have the shape `item`.
fn idx<'a>(bytes: &'a [u8], item: &[usize]) -> Result<&'a [u8]> {
    let bad = || Error::Format("not the expected IDX file".into());
    let dims = item.len() + 1;
    let header = 4 + 4 * dims;
    if bytes.len() < header || bytes[..4] != [0, 0, 8, dims as u8] {
        return Err(bad());
    }
    let dim = |i: usize| u32::from_be_bytes(bytes[4 + 4 * i..8 + 4 * i].try_into().unwrap());
    if (1..dims).any(|i| dim(i) as usize != item[i - 1]) {
        return Err(bad());
    }
    let size = (dim(0) as usize).checked_mul(item.iter().product());
    let data = &bytes[header..];
    (size == Some(data.len())).then_some(data).ok_or_else(bad)
}

/// Reads an MNIST-format pair of IDX files.
pub fn read_mnist(images: &Path, labels: &Path) -> Result<InMemory<MnistItem>> {
    let (images, labels) = (fs::read(images)?, fs::read(labels)?);
    let (images, labels) = (idx(&images, &[28, 28])?, idx(&labels, &[])?);
    if images.len() != labels.len() * 784 {
        return Err(Error::Format("as many labels as images are needed".into()));
    }
    let items = images.as_chunks::<784>().0.iter().zip(labels);
    Ok(InMemory::new(
        items
            .map(|(image, &label)| MnistItem {
                image: image.to_vec(),
                label,
            })
            .collect(),
    ))
}

/// The MNIST digits: 60 000 to train, 10 000 to test.
pub fn mnist(split: Split) -> Result<InMemory<MnistItem>> {
    mnist_in(&cache_dir()?, split)
}

/// The same as [`mnist`], kept in the folder `root`.
pub fn mnist_in(root: &Path, split: Split) -> Result<InMemory<MnistItem>> {
    let files = match split {
        Split::Train => &MNIST_FILES[..2],
        Split::Test => &MNIST_FILES[2..],
        Split::Validation => return Err(Error::Format("MNIST has no validation split".into())),
    };
    let mut paths = Vec::new();
    for &(name, sha256) in files {
        let dir = prepared(&root.join("mnist"), name, |part| {
            let archive = root.join("mnist").join(format!("{name}.gz"));
            download(&format!("{MNIST_URL}{name}.gz"), &archive, sha256)?;
            gunzip(&archive, &part.join(name), 1 << 26)?;
            fs::remove_file(archive)?;
            Ok(())
        })?;
        paths.push(dir.join(name));
    }
    read_mnist(&paths[0], &paths[1])
}

/// A 32 by 32 colour image: all of red, then green, then blue.
#[derive(Clone, Debug, PartialEq)]
pub struct CifarItem {
    /// The 3072 values.
    pub image: Vec<u8>,
    /// One of 10 classes in CIFAR-10, of 100 in CIFAR-100.
    pub label: u8,
    /// CIFAR-100's 20 superclasses.
    pub coarse: Option<u8>,
}

/// CIFAR and its class names.
pub struct Cifar {
    items: InMemory<CifarItem>,
    classes: Vec<String>,
}

impl Cifar {
    /// The names of the classes, which `label` numbers.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }
}

impl Dataset for Cifar {
    type Item = CifarItem;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<CifarItem> {
        self.items.get(index)
    }
}

/// Records of `labels` label bytes (coarse first) and 3072 pixels.
fn cifar_records(files: &[PathBuf], labels: usize, names: &Path) -> Result<Cifar> {
    let mut items = Vec::new();
    for file in files {
        let bytes = fs::read(file)?;
        if bytes.is_empty() || !bytes.len().is_multiple_of(labels + 3072) {
            return Err(Error::Format(format!(
                "{} is not made of CIFAR records",
                file.display()
            )));
        }
        items.extend(bytes.chunks_exact(labels + 3072).map(|r| CifarItem {
            image: r[labels..].to_vec(),
            label: r[labels - 1],
            coarse: (labels == 2).then(|| r[0]),
        }));
    }
    let classes = fs::read_to_string(names)?;
    Ok(Cifar {
        items: InMemory::new(items),
        classes: classes.split_whitespace().map(String::from).collect(),
    })
}

/// CIFAR-10 in the folder of [`cache_dir`]: see [`cifar10_in`].
pub fn cifar10(split: Split) -> Result<Cifar> {
    cifar10_in(&cache_dir()?, split)
}

/// 50 000 images to train and 10 000 to test, in 10 classes.
pub fn cifar10_in(root: &Path, split: Split) -> Result<Cifar> {
    let dir = unpacked(
        root,
        "cifar10",
        "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
        "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
        1 << 28,
    )?
    .join("cifar-10-batches-bin");
    let files: Vec<PathBuf> = match split {
        Split::Train => (1..=5)
            .map(|i| dir.join(format!("data_batch_{i}.bin")))
            .collect(),
        Split::Test => vec![dir.join("test_batch.bin")],
        Split::Validation => return Err(Error::Format("CIFAR has no validation split".into())),
    };
    cifar_records(&files, 1, &dir.join("batches.meta.txt"))
}

/// CIFAR-100 in the folder of [`cache_dir`]: see [`cifar100_in`].
pub fn cifar100(split: Split) -> Result<Cifar> {
    cifar100_in(&cache_dir()?, split)
}

/// 50 000 images to train and 10 000 to test, in 100 classes.
pub fn cifar100_in(root: &Path, split: Split) -> Result<Cifar> {
    let dir = unpacked(
        root,
        "cifar100",
        "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
        "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec",
        1 << 28,
    )?
    .join("cifar-100-binary");
    let file = match split {
        Split::Train => "train.bin",
        Split::Test => "test.bin",
        Split::Validation => return Err(Error::Format("CIFAR has no validation split".into())),
    };
    cifar_records(&[dir.join(file)], 2, &dir.join("fine_label_names.txt"))
}

/// A news article and its class.
#[derive(Clone, Debug, PartialEq)]
pub struct AgNewsItem {
    /// Index into [`AG_NEWS_CLASSES`].
    pub label: usize,
    /// The headline.
    pub title: String,
    /// The text of the article, without the headline.
    pub content: String,
}

/// The classes of AG News, in the order of its labels.
pub const AG_NEWS_CLASSES: [&str; 4] = ["World", "Sports", "Business", "Sci/Tech"];

/// Reads a CSV file of `class from 1, title, text`, without a header.
pub fn read_ag_news(path: &Path) -> Result<InMemory<AgNewsItem>> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(path)?;
    let records = reader.deserialize::<(usize, String, String)>().map(|r| {
        let (class, title, content) = r?;
        let label = class
            .checked_sub(1)
            .filter(|&l| l < AG_NEWS_CLASSES.len())
            .ok_or_else(|| Error::Format(format!("AG News has no class {class}")))?;
        Ok(AgNewsItem {
            label,
            title,
            content,
        })
    });
    Ok(InMemory::new(records.collect::<Result<_>>()?))
}

/// AG News in the folder of [`cache_dir`]: see [`ag_news_in`].
pub fn ag_news(split: Split) -> Result<InMemory<AgNewsItem>> {
    ag_news_in(&cache_dir()?, split)
}

/// 120 000 articles to train and 7 600 to test.
pub fn ag_news_in(root: &Path, split: Split) -> Result<InMemory<AgNewsItem>> {
    let file = match split {
        Split::Train => "train.csv",
        Split::Test => "test.csv",
        Split::Validation => return Err(Error::Format("AG News has no validation split".into())),
    };
    let dir = unpacked(
        root,
        "ag_news",
        "https://s3.amazonaws.com/fast-ai-nlp/ag_news_csv.tgz",
        "9a8c300eabb45750237fcc669f61cb8a3448f3ef6f6098e1ce340e444f6872be",
        1 << 27,
    )?;
    read_ag_news(&dir.join("ag_news_csv").join(file))
}

/// The words of Speech Commands v0.02, numbered as Burn's `SpeechCommandClass`.
pub const SPEECH_WORDS: [&str; 35] = [
    "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "zero", "one", "two",
    "three", "four", "five", "six", "seven", "eight", "nine", "bed", "bird", "cat", "dog", "happy",
    "house", "marvin", "sheila", "tree", "wow", "backward", "forward", "follow", "learn", "visual",
];

/// A recording of [`SpeechCommands`].
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechItem {
    /// The sound.
    pub audio: Audio,
    /// Index into [`SPEECH_WORDS`].
    pub label: usize,
    /// The file it comes from.
    pub path: PathBuf,
}

/// Recordings of 35 words, about one second each at 16 kHz, read when asked for.
pub struct SpeechCommands {
    files: Vec<(PathBuf, usize)>,
}

impl SpeechCommands {
    /// The split of an unpacked v0.02 folder: validation and test are the files its two lists
    /// name, training is the rest (as in torchaudio). `_background_noise_` is in none.
    pub fn from_dir(dir: &Path, split: Split) -> Result<SpeechCommands> {
        let list = |name: &str| -> Result<HashSet<String>> {
            let text = fs::read_to_string(dir.join(name))?;
            Ok(text.lines().map(str::trim).map(String::from).collect())
        };
        let validation = list("validation_list.txt")?;
        let test = list("testing_list.txt")?;
        let mut files = Vec::new();
        for (label, word) in SPEECH_WORDS.iter().enumerate() {
            for entry in fs::read_dir(dir.join(word))? {
                let name = entry?.file_name();
                let Some(name) = name.to_str().filter(|n| n.ends_with(".wav")) else {
                    continue;
                };
                let key = format!("{word}/{name}");
                let wanted = match split {
                    Split::Validation => validation.contains(&key),
                    Split::Test => test.contains(&key),
                    Split::Train => !validation.contains(&key) && !test.contains(&key),
                };
                if wanted {
                    files.push((key, label));
                }
            }
        }
        files.sort();
        Ok(SpeechCommands {
            files: files.into_iter().map(|(f, l)| (dir.join(f), l)).collect(),
        })
    }

    /// The recordings in the folder of [`cache_dir`]: see [`SpeechCommands::in_dir`].
    pub fn new(split: Split) -> Result<SpeechCommands> {
        Self::in_dir(&cache_dir()?, split)
    }

    /// Downloads 2.3 GB the first time.
    pub fn in_dir(root: &Path, split: Split) -> Result<SpeechCommands> {
        let dir = unpacked(
            root,
            "speech_commands_v0.02",
            "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
            SPEECH_SHA256,
            1 << 33,
        )?;
        Self::from_dir(&dir, split)
    }
}

const SPEECH_SHA256: &str = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58";

impl Dataset for SpeechCommands {
    type Item = SpeechItem;

    fn len(&self) -> usize {
        self.files.len()
    }

    fn get(&self, index: usize) -> Result<SpeechItem> {
        self.check(index)?;
        let (path, label) = &self.files[index];
        Ok(SpeechItem {
            audio: load_wav(path)?,
            label: *label,
            path: path.clone(),
        })
    }
}
