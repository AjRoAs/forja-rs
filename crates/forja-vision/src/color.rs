//! Colour spaces, with the formulas of OpenCV for floats. Channels are axis 1.

use crate::host;
use forja::{DType, Tensor};

fn channels(x: &Tensor) -> [Tensor; 3] {
    let [_, c, _, _] = crate::sizes(x);
    assert_eq!(c, 3, "colour images have 3 channels, got {:?}", x.shape());
    [0, 1, 2].map(|i| x.narrow(1, i, 1))
}

/// `f` over the pixels of images that are `F32` in host memory and need no gradients.
fn direct(x: &Tensor, f: fn(&mut [[f32; 256]; 3])) -> Option<Tensor> {
    let [_, _, h, w] = crate::sizes(x);
    let fits = x.dtype() == DType::F32 && crate::is_host(x);
    fits.then(|| Tensor::from_vec(host::colors(&x.to_vec(), h * w, f), x.shape(), x.device()))
}

/// Luminance `[n, 1, h, w]` of RGB images.
pub fn rgb_to_gray(x: &Tensor) -> Tensor {
    let [r, g, b] = channels(x);
    &(&(&r * 0.299) + &(&g * 0.587)) + &(&b * 0.114)
}

/// Three equal channels.
pub fn gray_to_rgb(x: &Tensor) -> Tensor {
    let [n, c, h, w] = crate::sizes(x);
    assert_eq!(c, 1, "grey images have 1 channel, got {:?}", x.shape());
    x.expand(&[n, 3, h, w])
}

/// Hue in `[0, 360)`, saturation in `[0, 1]` and value, of RGB images from 0 to 1. Greys have hue
/// 0, and black also saturation 0.
pub fn rgb_to_hsv(x: &Tensor) -> Tensor {
    let [r, g, b] = channels(x);
    if let Some(y) = direct(x, host::to_hsv) {
        return y;
    }
    let value = r.maximum(&g).maximum(&b);
    let chroma = &value - &r.minimum(&g).minimum(&b);
    // Where these are 0 so is what they divide, and its gradient stays finite.
    let safe = |x: &Tensor| Tensor::where_(&x.eq(0.0), &(&(x * 0.0) + 1.0), x);
    let (by_chroma, by_value) = (safe(&chroma), safe(&value));
    let sixth = |a: &Tensor, b: &Tensor, from: f32| &(&(a - b) / &by_chroma) + from;
    // The first channel with the largest value decides.
    let hue = Tensor::where_(&value.eq(&g), &sixth(&b, &r, 2.0), &sixth(&r, &g, 4.0));
    let hue = Tensor::where_(&value.eq(&r), &sixth(&g, &b, 0.0), &hue);
    // Between -1 and 5 sixths. A tiny negative one would round to a whole turn.
    let hue = &hue * 60.0;
    let turned = &hue + 360.0;
    let turned = Tensor::where_(&turned.eq(360.0), &(&hue * 0.0), &turned);
    let hue = Tensor::where_(&hue.lt(0.0), &turned, &hue);
    Tensor::cat(&[&hue, &(&chroma / &by_value), &value], 1)
}

/// The inverse of [`rgb_to_hsv`], for any hue in degrees.
pub fn hsv_to_rgb(x: &Tensor) -> Tensor {
    let [hue, saturation, value] = channels(x);
    if let Some(y) = direct(x, host::to_rgb) {
        return y;
    }
    let chroma = &value * &saturation;
    let sixths = &hue / 60.0;
    // Every channel is a trapezium over the circle of hues, with its low side around `5 - from`.
    let one = |from: f32| {
        let k = (&sixths + from).remainder(6.0);
        let low = k.minimum(&(&(&k * -1.0) + 4.0)).clamp(0.0, 1.0);
        &value - &(&chroma * &low)
    };
    Tensor::cat(&[&one(5.0), &one(3.0), &one(1.0)], 1)
}
