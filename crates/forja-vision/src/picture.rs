//! Tensors as pictures in files.

use forja::{Error, Result, Tensor};
use image::RgbImage;
use std::path::Path;

/// What the axes of a tensor are: `n` images, `c` channels, rows and columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One image without channels, `[h, w]`.
    Hw,
    /// One image, `[c, h, w]`.
    Chw,
    /// One image with the channels last, `[h, w, c]`.
    Hwc,
    /// Images without channels, `[n, h, w]`.
    Nhw,
    /// Images, `[n, c, h, w]`.
    Nchw,
    /// Images with the channels last, `[n, h, w, c]`.
    Nhwc,
}

/// How values become colours, once they go from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Colors {
    /// 3 channels are red, green and blue, and a single one is grey.
    Rgb,
    /// The sum of the channels, from one colour to another, both from 0 to 1.
    Between([f32; 3], [f32; 3]),
}

/// What happens to several images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Batch {
    /// One below the other.
    Tiled,
    /// The mean of all of them, as one image.
    Mean,
}

/// How to draw a tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Picture {
    /// What each axis is.
    pub layout: Layout,
    /// How values become colours.
    pub colors: Colors,
    /// What to do with several images.
    pub batch: Batch,
    /// The values that become 0 and 1, and what lies outside is cut. `None` takes the smallest and
    /// the largest of the tensor.
    pub range: Option<(f32, f32)>,
    /// Height and width of each image, scaled to the nearest pixel. `None` keeps them.
    pub size: Option<(usize, usize)>,
}

impl Picture {
    /// Values from 0 to 1 as they are.
    pub fn new(layout: Layout) -> Picture {
        Picture {
            layout,
            colors: Colors::Rgb,
            batch: Batch::Tiled,
            range: Some((0.0, 1.0)),
            size: None,
        }
    }

    /// The pixels.
    pub fn draw(&self, x: &Tensor) -> Result<RgbImage> {
        let fail =
            |what: &str| Error::Format(format!("a picture of {:?} as {self:?}: {what}", x.shape()));
        let (n, c, h, w, steps) = match (self.layout, x.shape()) {
            (Layout::Hw, &[h, w]) => (1, 1, h, w, [0, 0, w, 1]),
            (Layout::Chw, &[c, h, w]) => (1, c, h, w, [0, h * w, w, 1]),
            (Layout::Hwc, &[h, w, c]) => (1, c, h, w, [0, 1, w * c, c]),
            (Layout::Nhw, &[n, h, w]) => (n, 1, h, w, [h * w, 0, w, 1]),
            (Layout::Nchw, &[n, c, h, w]) => (n, c, h, w, [c * h * w, h * w, w, 1]),
            (Layout::Nhwc, &[n, h, w, c]) => (n, c, h, w, [h * w * c, 1, w * c, c]),
            _ => return Err(fail("the axes do not match")),
        };
        if x.is_empty() {
            return Err(fail("it is empty"));
        }
        if self.colors == Colors::Rgb && c != 1 && c != 3 {
            return Err(fail("colours take 1 or 3 channels"));
        }
        let v = x.to_vec();
        let (low, high) = self.range.unwrap_or_else(|| {
            v.iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
                    (a.min(v), b.max(v))
                })
        });
        let span = if high > low { high - low } else { 1.0 };
        let (height, width) = self.size.unwrap_or((h, w));
        let (images, tiles) = match self.batch {
            Batch::Tiled => (1, n),
            Batch::Mean => (n, 1),
        };
        let side = |v: usize| {
            u32::try_from(v)
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| fail("its size"))
        };
        let color = |px: u32, py: u32| {
            let (px, py) = (px as usize, py as usize);
            let (tile, y) = (py / height, py % height * h / height);
            let x = px * w / width;
            let channel = |k: usize| {
                let one = |i: usize| {
                    (v[(tile + i) * steps[0] + k * steps[1] + y * steps[2] + x * steps[3]] - low)
                        / span
                };
                (0..images).map(one).sum::<f32>() / images as f32
            };
            let rgb = match self.colors {
                Colors::Rgb => [0, 1, 2].map(|k| channel(k.min(c - 1))),
                Colors::Between(from, to) => {
                    let t = (0..c).map(channel).sum::<f32>().clamp(0.0, 1.0);
                    [0, 1, 2].map(|k| from[k] * (1.0 - t) + to[k] * t)
                }
            };
            // NaN becomes 0.
            image::Rgb(rgb.map(|v| (v * 255.0).round() as u8))
        };
        Ok(RgbImage::from_fn(
            side(width)?,
            side(height * tiles)?,
            color,
        ))
    }

    /// Writes the picture in the format that the name of the file says: PNG, JPEG or BMP. Makes
    /// the folders that are missing.
    pub fn save(&self, x: &Tensor, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let picture = self.draw(x)?;
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        picture
            .save(path)
            .map_err(|e| Error::Format(format!("{}: {e}", path.display())))
    }
}
