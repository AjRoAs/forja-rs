//! Times of the image operations on a picture of 1080 x 1920 with 3 channels, at the sizes of
//! `scripts/bench_vision.py` for OpenCV. Usage: `vision_bench [DEVICE]...`

use forja::{Device, GridMode, GridPadding, Nms, Rng, Tensor};
use forja_vision::*;
use std::time::Instant;

/// Best of 7 in milliseconds after two runs that do not count. Every one ends reading an element.
fn time(f: impl Fn() -> Tensor) -> f64 {
    let run = || {
        let start = Instant::now();
        let y = f();
        y.reshape(&[y.len()]).narrow(0, 0, 1).to_vec();
        start.elapsed().as_secs_f64() * 1e3
    };
    run();
    run();
    (0..7).map(|_| run()).fold(f64::INFINITY, f64::min)
}

fn main() -> forja::Result<()> {
    let mut names: Vec<String> = std::env::args().skip(1).collect();
    if names.is_empty() {
        names.push("cpu".into());
    }
    for name in names {
        let d = Device::open(&name)?;
        println!("{d:?}");
        let mut rng = Rng::new(0);
        let x = Tensor::uniform(&[1, 3, 1080, 1920], 0.0, 1.0, &mut rng, &d);
        let show = |what: &str, f: &dyn Fn() -> Tensor| println!("  {what}: {:.2} ms", time(f));
        let plain = Morphology::default();
        for k in [3, 15] {
            show(&format!("dilate rectangle {k}"), &|| {
                dilate(&x, &Element::rectangle(k, k), &plain)
            });
            show(&format!("dilate ellipse {k}"), &|| {
                dilate(&x, &Element::ellipse(k, k), &plain)
            });
            show(&format!("box blur {k}"), &|| box_blur(&x, k));
        }
        for k in [3, 5] {
            show(&format!("median {k}"), &|| median_blur(&x, k));
        }
        let hsv = rgb_to_hsv(&x);
        show("RGB to HSV", &|| rgb_to_hsv(&x));
        show("HSV to RGB", &|| hsv_to_rgb(&hsv));
        let turn = Affine::rotation(0.3, (960.0, 540.0));
        show("rotation", &|| {
            turn.warp_pixels(&x, GridMode::Linear, GridPadding::Border)
        });
        // Blobs: noise, blurred and cut.
        let noise = Tensor::randn(&[1, 1, 1080, 1920], &mut rng, &d);
        let mask = box_blur(&noise, 9).gt(0.0).reshape(&[1080, 1920]);
        let count = connected_components(&mask, Connectivity::Eight).stats[0].len() - 1;
        show(&format!("{count} connected components"), &|| {
            connected_components(&mask, Connectivity::Eight).labels
        });
        let corner = Tensor::uniform(&[10_000, 2], 0.0, 1000.0, &mut rng, &d);
        let size = Tensor::uniform(&[10_000, 2], 5.0, 60.0, &mut rng, &d);
        let boxes = Tensor::cat(&[&corner, &(&corner + &size)], 1);
        let scores = Tensor::uniform(&[10_000], 0.0, 1.0, &mut rng, &d);
        show("nms of 10000 boxes", &|| {
            boxes.nms(&scores, &Nms::default())
        });
    }
    Ok(())
}
