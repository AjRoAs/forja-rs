# forja-vision

[Español](README.es.md)

Image operations for forja-rs. Parity with `burn-vision` is in [PARIDAD-BURN.md](../../docs/en/PARIDAD-BURN.md), and timings against OpenCV in [COMPARATIVA.md](../../docs/en/COMPARATIVA.md#vision-against-opencv).

```rust
use forja::{GridMode, GridPadding, Tensor};
use forja_vision::*;

/// `x`: images `[n, 3, h, w]` with values from 0 to 1, on any device.
fn ejemplo(x: &Tensor) -> forja::Result<()> {
    let gris = rgb_to_gray(&median_blur(x, 3));
    let abierta = dilate(
        &erode(&gris, &Element::ellipse(5, 5), &Morphology::default()),
        &Element::ellipse(5, 5),
        &Morphology::default(),
    );
    let (h, w) = (x.shape()[2], x.shape()[3]);
    let mascara = abierta.narrow(0, 0, 1).gt(0.5).reshape(&[h, w]);
    let piezas = connected_components(&mascara, Connectivity::Eight);
    println!("{} piezas; la primera: {:?}", piezas.stats[0].len() - 1, piezas.stats[0].get(1));

    let giro = Affine::rotation(0.2, (w as f64 / 2.0, h as f64 / 2.0));
    let girada = giro.warp_pixels(x, GridMode::Linear, GridPadding::Border);
    // With the `image` feature: PNG, JPEG or BMP.
    Picture::new(Layout::Nchw).save(&girada, "girada.png")
}
```

## What there is

| | Functions | Checked against |
|---|---|---|
| Morphology | `erode`, `dilate` with `Element` (rectangle, cross, ellipse or any) and `Morphology` (borders, iterations) | OpenCV, exact |
| Filters | `filter2d`, `box_blur`, `median_blur` of any size, random `Blur` | OpenCV; the median, exact |
| Color | RGB to gray and to HSV, and back | OpenCV |
| Connected components | `connected_components`, with 4 or 8 neighbors, with area and bounding box | SciPy and OpenCV, exact |
| Transforms | `Affine`: rotation, scale, shear, translation, composition, inverse; in coordinates from -1 to 1 or in pixels | PyTorch and OpenCV |
| Resizing bytes | `resize_bytes` with the five filters of Pillow (`Kernel`), or the bilinear and bicubic of torchvision with and without `antialias` (`Like`) | Pillow 13 and torchvision, bit for bit |
| Borders | `pad` with the five of OpenCV | |
| Saving | `Picture` (feature `image`) | |

Non-maximum suppression is `Tensor::nms`, in forja-rs.

- **Gradients:** all except connected components and `resize_bytes`.
- **Devices:** they are composed from forja-rs operations, so they run wherever the image is. On CPU, morphology, median and HSV also have their own loops, which are used when gradients are not requested.
- **Types:** morphology and median accept any, also `U8` and `Bool`, and return the same one.

## Limits

- `resize_bytes` only takes `U8` and always computes on the CPU. It resizes each channel on its own: Pillow multiplies the colors of `RGBA` by their opacity first.
- `connected_components` reads the mask and computes on the CPU. On WebGPU, where it cannot read midway, it does `panic!`.
- `median_blur` on GPU compares whole images and keeps `size²` copies: it does well with 3 and 5, and uses a lot of memory with large windows.
- Images are `[n, c, h, w]`. Burn uses `[h, w, c]` in morphology.

## Tests

```sh
cargo test --release -p forja-vision --features image   # on each visible device
python scripts/gen_vision_fixtures.py                   # regenerates the data (OpenCV, SciPy, torchvision)
cargo run --release -p forja-vision --example vision_bench -- cpu cuda:0
python scripts/bench_vision.py                          # the same with OpenCV
```
