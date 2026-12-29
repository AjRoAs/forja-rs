//! Folders of images: classification, segmentation and COCO detection.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use image::{DynamicImage, ImageReader};
use serde::Deserialize;

use crate::{Dataset, Error, Result};

const EXTENSIONS: [&str; 4] = ["bmp", "jpg", "jpeg", "png"];

/// Pixels as stored in the file, row by row, channels interleaved.
#[derive(Clone, Debug, PartialEq)]
pub enum Pixels {
    /// 8 bits per channel, from 0 to 255.
    U8(Vec<u8>),
    /// 16 bits per channel, from 0 to 65535.
    U16(Vec<u16>),
    /// Floats, usually from 0 to 1.
    F32(Vec<f32>),
}

impl Pixels {
    /// How many values there are: width by height by channels.
    pub fn len(&self) -> usize {
        match self {
            Pixels::U8(v) => v.len(),
            Pixels::U16(v) => v.len(),
            Pixels::F32(v) => v.len(),
        }
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values as `f32`, not rescaled.
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Pixels::U8(v) => v.iter().map(|&x| x.into()).collect(),
            Pixels::U16(v) => v.iter().map(|&x| x.into()).collect(),
            Pixels::F32(v) => v.clone(),
        }
    }
}

/// An object in an image.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundingBox {
    /// As in the annotation file; COCO gives x, y, width, height.
    pub coords: [f32; 4],
    /// The class of the object.
    pub label: usize,
}

/// What is known about an image.
#[derive(Clone, Debug, PartialEq)]
pub enum Annotation {
    /// Its class.
    Label(usize),
    /// Its classes, any number of them.
    MultiLabel(Vec<usize>),
    /// The objects in it.
    BoundingBoxes(Vec<BoundingBox>),
    /// The class of each pixel, row by row: the mask's first channel.
    SegmentationMask(Vec<usize>),
}

/// An image of an [`ImageFolder`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImageItem {
    /// Its pixels.
    pub image: Pixels,
    /// Columns.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// Values per pixel, such as 3 in RGB.
    pub channels: usize,
    /// What is known about it.
    pub annotation: Annotation,
    /// The file it comes from.
    pub path: PathBuf,
}

enum Source {
    Ready(Annotation),
    Mask(PathBuf),
}

fn open(path: &Path) -> Result<DynamicImage> {
    let fail = |e: &dyn std::fmt::Display| Error::Format(format!("{}: {e}", path.display()));
    // The format comes from the content, and the decoder's default limits bound the memory.
    let reader = ImageReader::open(path)?
        .with_guessed_format()
        .map_err(|e| fail(&e))?;
    reader.decode().map_err(|e| fail(&e))
}

fn pixels(image: DynamicImage) -> Result<(Pixels, usize)> {
    use DynamicImage::*;
    let channels = image.color().channel_count().into();
    let pixels = match image {
        ImageLuma8(i) => Pixels::U8(i.into_raw()),
        ImageLumaA8(i) => Pixels::U8(i.into_raw()),
        ImageRgb8(i) => Pixels::U8(i.into_raw()),
        ImageRgba8(i) => Pixels::U8(i.into_raw()),
        ImageLuma16(i) => Pixels::U16(i.into_raw()),
        ImageLumaA16(i) => Pixels::U16(i.into_raw()),
        ImageRgb16(i) => Pixels::U16(i.into_raw()),
        ImageRgba16(i) => Pixels::U16(i.into_raw()),
        ImageRgb32F(i) => Pixels::F32(i.into_raw()),
        ImageRgba32F(i) => Pixels::F32(i.into_raw()),
        other => {
            return Err(Error::Format(format!(
                "unsupported colour {:?}",
                other.color()
            )));
        }
    };
    Ok((pixels, channels))
}

fn mask(path: &Path) -> Result<Vec<usize>> {
    let (pixels, channels) = pixels(open(path)?)?;
    match pixels {
        Pixels::U8(v) => Ok(v.iter().step_by(channels).map(|&x| x.into()).collect()),
        Pixels::U16(v) => Ok(v.iter().step_by(channels).map(|&x| x.into()).collect()),
        Pixels::F32(_) => Err(Error::Format("a mask cannot hold floats".into())),
    }
}

/// Images decoded when asked for, with their annotations.
pub struct ImageFolder {
    items: Vec<(PathBuf, Source)>,
    classes: BTreeMap<usize, String>,
}

fn numbered(classes: &[&str]) -> BTreeMap<usize, String> {
    classes.iter().map(|c| c.to_string()).enumerate().collect()
}

fn number(classes: &[&str], class: &str) -> Result<usize> {
    classes
        .iter()
        .position(|c| *c == class)
        .ok_or_else(|| Error::Format(format!("unknown class {class:?}")))
}

fn image_path(path: PathBuf) -> Result<PathBuf> {
    match crate::walk::has_extension(&path, &EXTENSIONS) {
        true => Ok(path),
        false => Err(Error::Format(format!(
            "not a supported image: {}",
            path.display()
        ))),
    }
}

impl ImageFolder {
    /// `root/.../class/image`: the classes are the folder names, sorted.
    pub fn classification(root: impl AsRef<Path>) -> Result<Self> {
        Self::classification_with(root, &EXTENSIONS)
    }

    /// Like [`Self::classification`], taking only files with these extensions.
    pub fn classification_with(root: impl AsRef<Path>, extensions: &[&str]) -> Result<Self> {
        if let Some(e) = extensions
            .iter()
            .find(|e| !EXTENSIONS.iter().any(|x| x.eq_ignore_ascii_case(e)))
        {
            return Err(Error::Format(format!("unsupported extension {e:?}")));
        }
        let (files, classes) = crate::walk::class_folders(root.as_ref(), extensions)?;
        Ok(ImageFolder {
            items: files
                .into_iter()
                .map(|(p, l)| (p, Source::Ready(Annotation::Label(l))))
                .collect(),
            classes: classes.into_iter().enumerate().collect(),
        })
    }

    /// Chosen images and their classes, numbered as `classes` lists them.
    pub fn classification_items(items: Vec<(PathBuf, String)>, classes: &[&str]) -> Result<Self> {
        let items = items
            .into_iter()
            .map(|(path, class)| {
                let label = Annotation::Label(number(classes, &class)?);
                Ok((image_path(path)?, Source::Ready(label)))
            })
            .collect::<Result<_>>()?;
        Ok(ImageFolder {
            items,
            classes: numbered(classes),
        })
    }

    /// Images with any number of classes each.
    pub fn multilabel_items(items: Vec<(PathBuf, Vec<String>)>, classes: &[&str]) -> Result<Self> {
        let items = items
            .into_iter()
            .map(|(path, names)| {
                let labels = names
                    .iter()
                    .map(|c| number(classes, c))
                    .collect::<Result<_>>()?;
                let labels = Annotation::MultiLabel(labels);
                Ok((image_path(path)?, Source::Ready(labels)))
            })
            .collect::<Result<_>>()?;
        Ok(ImageFolder {
            items,
            classes: numbered(classes),
        })
    }

    /// Images paired with mask images.
    pub fn segmentation_items(items: Vec<(PathBuf, PathBuf)>, classes: &[&str]) -> Result<Self> {
        let items = items
            .into_iter()
            .map(|(image, mask)| Ok((image_path(image)?, Source::Mask(mask))))
            .collect::<Result<_>>()?;
        Ok(ImageFolder {
            items,
            classes: numbered(classes),
        })
    }

    /// COCO's `annotations` JSON and the folder with its images. The file names in the JSON are
    /// untrusted: one that would leave the folder is an error.
    pub fn coco_detection(annotations: impl AsRef<Path>, images: impl AsRef<Path>) -> Result<Self> {
        #[derive(Deserialize)]
        struct Coco {
            images: Vec<Image>,
            annotations: Vec<Object>,
            categories: Vec<Category>,
        }
        #[derive(Deserialize)]
        struct Image {
            id: u64,
            file_name: String,
        }
        #[derive(Deserialize)]
        struct Object {
            image_id: u64,
            category_id: usize,
            bbox: [f32; 4],
        }
        #[derive(Deserialize)]
        struct Category {
            id: usize,
            name: String,
        }
        let json = std::io::BufReader::new(std::fs::File::open(annotations)?);
        let coco: Coco = serde_json::from_reader(json)?;
        let mut boxes: HashMap<u64, Vec<BoundingBox>> = HashMap::new();
        for o in coco.annotations {
            boxes.entry(o.image_id).or_default().push(BoundingBox {
                coords: o.bbox,
                label: o.category_id,
            });
        }
        let items = coco
            .images
            .into_iter()
            .map(|i| {
                let path = crate::safe_join(images.as_ref(), &i.file_name)?;
                if !path.is_file() {
                    return Err(Error::Format(format!("no image {}", path.display())));
                }
                let boxes = boxes.remove(&i.id).unwrap_or_default();
                Ok((path, Source::Ready(Annotation::BoundingBoxes(boxes))))
            })
            .collect::<Result<_>>()?;
        Ok(ImageFolder {
            items,
            classes: coco
                .categories
                .into_iter()
                .map(|c| (c.id, c.name))
                .collect(),
        })
    }

    /// The name of a label.
    pub fn class_name(&self, label: usize) -> Option<&str> {
        self.classes.get(&label).map(String::as_str)
    }

    /// Labels and names, by label.
    pub fn classes(&self) -> &BTreeMap<usize, String> {
        &self.classes
    }
}

impl Dataset for ImageFolder {
    type Item = ImageItem;

    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<ImageItem> {
        self.check(index)?;
        let (path, source) = &self.items[index];
        let image = open(path)?;
        let (width, height) = (image.width() as usize, image.height() as usize);
        let annotation = match source {
            Source::Ready(a) => a.clone(),
            Source::Mask(p) => Annotation::SegmentationMask(mask(p)?),
        };
        let (image, channels) = pixels(image)?;
        Ok(ImageItem {
            image,
            width,
            height,
            channels,
            annotation,
            path: path.clone(),
        })
    }
}
