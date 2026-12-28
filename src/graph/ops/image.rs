//! Resampling: resizing, sampling at a grid and pooling regions.

use super::*;
use crate::{Coordinates, GridMode, GridPadding, Interpolation, Nearest, Resize, RoiAlign};

pub fn run(c: &Call) -> Out {
    match c.op.as_str() {
        "Resize" | "Upsample" => resize(c),
        "GridSample" => {
            let mode = match c.str("mode", "linear").as_str() {
                "nearest" => GridMode::Nearest,
                "cubic" | "bicubic" => GridMode::Cubic,
                _ => GridMode::Linear,
            };
            let padding = match c.str("padding_mode", "zeros").as_str() {
                "border" => GridPadding::Border,
                "reflection" => GridPadding::Reflection,
                _ => GridPadding::Zeros,
            };
            let corners = c.int("align_corners", 0) == 1;
            one(c.t(0)?.grid_sample(c.t(1)?, mode, padding, corners))
        }
        "AffineGrid" => {
            let size = usizes(&c.arg(1)?.ints());
            let corners = c.int("align_corners", 0) == 1;
            one(Tensor::affine_grid(c.t(0)?, &size, corners))
        }
        "RoiAlign" => {
            let batch = usizes(&c.arg(2)?.ints());
            // Before opset 16 there was no half-pixel shift.
            let default = if c.opset >= 16 {
                "half_pixel"
            } else {
                "output_half_pixel"
            };
            let o = RoiAlign {
                output: (
                    c.int("output_height", 1) as usize,
                    c.int("output_width", 1) as usize,
                ),
                spatial_scale: c.float("spatial_scale", 1.0),
                sampling_ratio: c.int("sampling_ratio", 0) as usize,
                aligned: c.str("coordinate_transformation_mode", default) == "half_pixel",
                max: c.str("mode", "avg") == "max",
            };
            one(c.t(0)?.roi_align(c.t(1)?, &batch, &o))
        }
        _ => Ok(None),
    }
}

fn resize(c: &Call) -> Out {
    let t = c.t(0)?;
    let r = t.rank();
    let upsample = c.op == "Upsample";
    let given = |i: usize| c.opt(i).filter(|v| !v.t.is_empty());
    // Inputs: X, roi, scales, sizes; X and scales for Upsample and for Resize in opset 10.
    let (roi, scales, sizes) = if upsample || c.opset < 11 {
        let scales = given(1).map(|v| v.t.to_vec());
        // The first version names the two scales.
        let named = || {
            let [h, w] = ["height_scale", "width_scale"].map(|k| c.float(k, 0.0));
            (h > 0.0 && w > 0.0).then(|| vec![1.0, 1.0, h, w])
        };
        let scales = scales.or_else(|| c.floats("scales")).or_else(named);
        (None, scales, None)
    } else {
        (
            given(1).map(|v| v.t.to_vec()),
            given(2).map(|v| v.t.to_vec()),
            given(3).map(Val::ints),
        )
    };
    let axes: Vec<usize> = match c.ints("axes") {
        Some(a) => a.iter().map(|&a| axis(a, r)).collect(),
        None => (0..r).collect(),
    };
    let old = upsample || c.opset < 11;
    let mode = c.str("mode", "nearest");
    let interpolation = match mode.as_str() {
        // The first versions repeat each element: floor of the asymmetric position.
        "nearest" if old => Interpolation::Nearest(Nearest::Floor),
        "nearest" => {
            Interpolation::Nearest(match c.str("nearest_mode", "round_prefer_floor").as_str() {
                "round_prefer_ceil" => Nearest::RoundPreferCeil,
                "floor" => Nearest::Floor,
                "ceil" => Nearest::Ceil,
                _ => Nearest::RoundPreferFloor,
            })
        }
        "cubic" => Interpolation::Cubic(c.float("cubic_coeff_a", -0.75)),
        _ => Interpolation::Linear,
    };
    let coordinates = c.str(
        "coordinate_transformation_mode",
        if old { "asymmetric" } else { "half_pixel" },
    );
    // New size and scale of every axis.
    let old_size = |i: usize| t.shape()[axes[i]] as f32;
    let new: Vec<(usize, f32)> = match (sizes, scales) {
        (Some(s), _) => {
            let ratio = |i: usize| s[i] as f64 / f64::from(old_size(i));
            let ratios = (0..axes.len()).map(ratio);
            let policy = c.str("keep_aspect_ratio_policy", "stretch");
            let same = match policy.as_str() {
                "not_larger" => Some(ratios.fold(f64::INFINITY, f64::min)),
                "not_smaller" => Some(ratios.fold(0.0, f64::max)),
                _ => None,
            };
            let size = |i: usize| match same {
                Some(k) => ((k * f64::from(old_size(i)) + 0.5) as usize, k as f32),
                None => (s[i] as usize, ratio(i) as f32),
            };
            (0..axes.len()).map(size).collect()
        }
        (None, Some(s)) => {
            let scale = |i: usize| {
                if s.len() == axes.len() {
                    s[i]
                } else {
                    s[axes[i]]
                }
            };
            (0..axes.len())
                .map(|i| ((old_size(i) * scale(i)).floor() as usize, scale(i)))
                .collect()
        }
        _ => return Err(c.fail("no scales and no sizes")),
    };
    let mut y = t.clone();
    for (i, &(size, scale)) in new.iter().enumerate().rev() {
        let a = axes[i];
        if size == t.shape()[a] && scale == 1.0 && coordinates != "tf_crop_and_resize" {
            continue;
        }
        let coordinates = match coordinates.as_str() {
            "align_corners" => Coordinates::AlignCorners,
            "asymmetric" => Coordinates::Asymmetric,
            "pytorch_half_pixel" => Coordinates::PytorchHalfPixel,
            "half_pixel_symmetric" => Coordinates::HalfPixelSymmetric,
            "tf_crop_and_resize" => {
                let roi = roi.as_ref().ok_or_else(|| c.fail("missing the region"))?;
                let k = roi.len() / 2;
                let j = if k == axes.len() { i } else { a };
                Coordinates::TfCropAndResize(roi[j], roi[j + k])
            }
            _ => Coordinates::HalfPixel,
        };
        let mut how = Resize::new(interpolation, coordinates);
        how.antialias = c.int("antialias", 0) == 1;
        how.exclude_outside = c.int("exclude_outside", 0) == 1;
        how.extrapolation = c.float("extrapolation_value", 0.0);
        y = y.resize(a as isize, size, Some(scale), &how);
    }
    one(y)
}
