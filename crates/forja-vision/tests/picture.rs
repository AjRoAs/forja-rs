//! Pictures, read back from their files.

use forja::{Device, Tensor};
use forja_vision::{Batch, Colors, Layout, Picture};

fn pixels(p: &Picture, x: &Tensor) -> Vec<[u8; 3]> {
    p.draw(x).unwrap().pixels().map(|p| p.0).collect()
}

#[test]
fn layouts_and_colours() {
    let dev = Device::cpu();
    // 2 images of 3 channels, 2 rows and 4 columns.
    let v: Vec<f32> = (0..48).map(|i| i as f32 / 47.0).collect();
    let x = Tensor::from_vec(v.clone(), &[2, 3, 2, 4], &dev);
    let nchw = Picture::new(Layout::Nchw);
    let got = nchw.draw(&x).unwrap();
    assert_eq!(got.dimensions(), (4, 4));
    let byte = |i: usize| (v[i] * 255.0).round() as u8;
    // Column 3 of row 1 of the second image.
    assert_eq!(got.get_pixel(3, 3).0, [24 + 7, 32 + 7, 40 + 7].map(byte));
    let last = x.permute(&[0, 2, 3, 1]);
    assert_eq!(
        pixels(&Picture::new(Layout::Nhwc), &last),
        pixels(&nchw, &x)
    );
    let one = x.narrow(0, 1, 1).squeeze(&[0]);
    assert_eq!(
        pixels(&Picture::new(Layout::Chw), &one),
        pixels(&nchw, &x)[8..]
    );
    let last = one.permute(&[1, 2, 0]);
    assert_eq!(
        pixels(&Picture::new(Layout::Hwc), &last),
        pixels(&nchw, &x)[8..]
    );

    let mean = Picture {
        batch: Batch::Mean,
        ..nchw
    };
    assert_eq!(
        pixels(&mean, &x)[0],
        [0, 8, 16].map(|i| ((v[i] + v[i + 24]) / 2.0 * 255.0).round() as u8)
    );

    // Grey, cut at the range, between two colours, and twice as large.
    let g = Tensor::from_vec(vec![-1.0, 0.0, 1.0, 3.0], &[1, 1, 4], &dev);
    let grey = Picture::new(Layout::Nhw);
    assert_eq!(pixels(&grey, &g), [[0; 3], [0; 3], [255; 3], [255; 3]]);
    let all = Picture {
        range: None,
        ..grey
    };
    assert_eq!(pixels(&all, &g), [[0; 3], [64; 3], [128; 3], [255; 3]]);
    let colors = Colors::Between([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    assert_eq!(
        pixels(&Picture { colors, ..grey }, &g)[1..3],
        [[255, 0, 0], [0, 0, 255]]
    );
    let large = Picture {
        size: Some((2, 8)),
        ..grey
    };
    let got = large.draw(&g).unwrap();
    assert_eq!(got.dimensions(), (8, 2));
    assert_eq!([3, 4].map(|x| got.get_pixel(x, 1).0[0]), [0, 255]);

    let flat = Picture {
        range: None,
        ..Picture::new(Layout::Hw)
    };
    assert_eq!(pixels(&flat, &Tensor::full(7.0, &[1, 1], &dev)), [[0; 3]]);
    assert!(flat.draw(&x).is_err());
    assert!(nchw.draw(&x.narrow(1, 0, 2)).is_err());
    assert!(flat.draw(&Tensor::zeros(&[0, 3], &dev)).is_err());
}

#[test]
fn files() {
    let dir = std::env::temp_dir().join(format!("forja-vision-{}", std::process::id()));
    let x = Tensor::from_vec(
        (0..60).map(|i| i as f32 / 59.0).collect(),
        &[3, 4, 5],
        &Device::cpu(),
    );
    let p = Picture::new(Layout::Chw);
    for name in ["new/folder/a.png", "b.bmp"] {
        let path = dir.join(name);
        p.save(&x, &path).unwrap();
        assert_eq!(image::open(&path).unwrap().to_rgb8(), p.draw(&x).unwrap());
    }
    assert!(p.save(&x, dir.join("c.unknown")).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
