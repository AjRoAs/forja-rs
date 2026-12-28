//! Erosion and dilation by elements of any form.

use crate::host::{doubling, extremes};
use crate::{Border, pad};
use forja::{DType, Tensor};

/// The pixels around each one that count, and which of them is that one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Element {
    height: usize,
    width: usize,
    on: Vec<bool>,
    /// Row and column.
    anchor: (usize, usize),
}

impl Element {
    /// From its rows one after the other, anchored in the middle.
    pub fn new(height: usize, width: usize, on: Vec<bool>) -> Element {
        assert_eq!(on.len(), height * width, "an element of {height} x {width}");
        assert!(on.contains(&true), "an element without pixels");
        Element {
            height,
            width,
            on,
            anchor: (height / 2, width / 2),
        }
    }
    /// All pixels.
    pub fn rectangle(height: usize, width: usize) -> Element {
        Element::new(height, width, vec![true; height * width])
    }
    /// The row and the column of the middle.
    pub fn cross(height: usize, width: usize) -> Element {
        let at = |i: usize| i / width == height / 2 || i % width == width / 2;
        Element::new(height, width, (0..height * width).map(at).collect())
    }
    /// An ellipse that fills the rectangle, with the pixels OpenCV gives it: a single row only has
    /// the one in the middle.
    pub fn ellipse(height: usize, width: usize) -> Element {
        let (r, c) = ((height / 2) as f64, (width / 2) as f64);
        let mut on = vec![false; height * width];
        for (y, row) in on.chunks_mut(width.max(1)).enumerate() {
            let dy = y as f64 - r;
            let share = if r > 0.0 {
                1.0 - dy * dy / (r * r)
            } else {
                0.0
            };
            let dx = (c * share.max(0.0).sqrt()).round_ties_even();
            let (from, to) = ((c - dx) as usize, (c + dx) as usize + 1);
            row[from..to.min(width)].fill(true);
        }
        Element::new(height, width, on)
    }
    /// Moves the pixel that the others are around.
    pub fn anchored(mut self, row: usize, column: usize) -> Element {
        assert!(
            row < self.height && column < self.width,
            "anchor outside of the element"
        );
        self.anchor = (row, column);
        self
    }
    /// `[height, width]`, row by row.
    pub fn pixels(&self) -> &[bool] {
        &self.on
    }

    /// Rectangles that make it up, `(row, rows, column, columns)`: runs of pixels, which last as
    /// many rows as they are in without a change.
    fn rectangles(&self) -> Vec<[usize; 4]> {
        let rows: Vec<&[bool]> = self.on.chunks(self.width).collect();
        let mut out = Vec::new();
        let mut y = 0;
        for same in rows.chunk_by(|a, b| a == b) {
            let mut x = 0;
            for run in same[0].chunk_by(|a, b| a == b) {
                if run[0] {
                    out.push([y, same.len(), x, run.len()]);
                }
                x += run.len();
            }
            y += same.len();
        }
        out
    }
}

/// The options of [`erode`] and [`dilate`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Morphology {
    /// Times it is repeated, less one.
    pub more: usize,
    /// `None` leaves pixels outside of the image out, OpenCV's default.
    pub border: Option<Border>,
}

/// The largest pixel under the element, for every place of its anchor, of images of any type.
/// Several pixels that tie share the gradient.
pub fn dilate(x: &Tensor, element: &Element, options: &Morphology) -> Tensor {
    morph(x, element, options, true)
}

/// The smallest pixel under the element, as [`dilate`].
pub fn erode(x: &Tensor, element: &Element, options: &Morphology) -> Tensor {
    morph(x, element, options, false)
}

fn morph(x: &Tensor, e: &Element, options: &Morphology, largest: bool) -> Tensor {
    crate::sizes(x);
    if x.is_empty() {
        return x.clone();
    }
    let ty = x.dtype();
    let mut y = x.to_dtype(crate::lane(ty));
    let border = options.border.clone().unwrap_or_else(|| {
        let least = match (ty.is_float(), ty) {
            (true, _) => f32::NEG_INFINITY,
            (_, DType::I64) => i64::MIN as f32,
            (_, DType::I32) => i32::MIN as f32,
            (_, DType::I16) => -32768.0,
            (_, DType::I8) => -128.0,
            (_, DType::I4) => -8.0,
            (_, DType::I2) => -2.0,
            _ => 0.0,
        };
        let most = match (ty.is_float(), ty) {
            (true, _) => f32::INFINITY,
            (_, DType::Bool) => 1.0,
            (_, DType::U8) => 255.0,
            (_, DType::I8) => 127.0,
            _ => return Border::Constant(vec![if largest { least } else { f32::NAN }]),
        };
        Border::Constant(vec![if largest { least } else { most }])
    });
    for _ in 0..=options.more {
        y = direct(&y, e, &border, largest).unwrap_or_else(|| once(&y, e, &border, largest));
    }
    y.to_dtype(ty)
}

/// By loops over host memory, where the image is there and nobody wants gradients.
fn direct(x: &Tensor, e: &Element, border: &Border, largest: bool) -> Option<Tensor> {
    if !crate::is_host(x) {
        return None;
    }
    let [n, c, h, w] = crate::sizes(x);
    if let Border::Constant(v) = border {
        assert!(
            v.len() == 1 || v.len() == c,
            "{} border values for {c} channels",
            v.len()
        );
    }
    let (sizes, parts, size) = ([n * c, h, w, c], e.rectangles(), (e.height, e.width));
    let (shape, dev) = (x.shape(), x.device());
    Some(match x.dtype() {
        DType::F32 => {
            let y = extremes(&x.to_vec(), sizes, &parts, size, e.anchor, border, largest);
            Tensor::from_vec(y, shape, dev)
        }
        DType::F64 => {
            let y = extremes(
                &x.to_vec_f64(),
                sizes,
                &parts,
                size,
                e.anchor,
                border,
                largest,
            );
            Tensor::from_f64(y, shape, dev)
        }
        DType::I32 => {
            let y = extremes(
                &x.to_vec_i32(),
                sizes,
                &parts,
                size,
                e.anchor,
                border,
                largest,
            );
            Tensor::from_i32(y, shape, dev)
        }
        _ => return None,
    })
}

fn once(x: &Tensor, e: &Element, border: &Border, largest: bool) -> Tensor {
    let [_, _, h, w] = crate::sizes(x);
    let (up, left) = e.anchor;
    let around = |x: &Tensor, border: &Border| {
        pad(
            x,
            (up, e.height - 1 - up),
            (left, e.width - 1 - left),
            border,
        )
    };
    // The largest whole numbers are no `f32`: NaN stands for the limit of the type.
    let limit = matches!(border, Border::Constant(v) if v[0].is_nan());
    if limit {
        // `-1 - x` turns the order round exactly, and the smallest number is a power of 2.
        let ones = Tensor::from_i32(vec![-1], &[1; 4], x.device()).to_dtype(x.dtype());
        let turn = |x: &Tensor| &ones - x;
        let least = if x.dtype() == DType::I32 {
            i32::MIN as f32
        } else {
            i64::MIN as f32
        };
        return turn(&once(&turn(x), e, &Border::Constant(vec![least]), true));
    }
    let best = |a: &Tensor, b: &Tensor| if largest { a.maximum(b) } else { a.minimum(b) };
    let x = around(x, border);
    let mut out: Option<Tensor> = None;
    // Runs of the same length share the work along the rows.
    let mut lines: Vec<(usize, Tensor)> = Vec::new();
    for [y, rows, at, columns] in e.rectangles() {
        let line = match lines.iter().find(|l| l.0 == columns) {
            Some(l) => l.1.clone(),
            None => {
                let l = sliding(&x, 3, columns, &best);
                lines.push((columns, l.clone()));
                l
            }
        };
        let line = line.narrow(3, at, w).narrow(2, y, h + rows - 1);
        let part = sliding(&line, 2, rows, &best);
        out = Some(match out {
            Some(o) => best(&o, &part),
            None => part,
        });
    }
    out.unwrap()
}

/// The best of every `len` neighbours along `axis`, which becomes `len - 1` shorter: the best of
/// two overlapping halves, so `log2(len)` operations.
fn sliding(
    x: &Tensor,
    axis: isize,
    len: usize,
    best: &impl Fn(&Tensor, &Tensor) -> Tensor,
) -> Tensor {
    let mut y = x.clone();
    doubling(len, |step, _| {
        let left = y.shape()[axis as usize] - step;
        y = best(&y.narrow(axis, 0, left), &y.narrow(axis, step, left));
    });
    y
}
