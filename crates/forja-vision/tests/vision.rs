//! Against OpenCV, SciPy and PyTorch, on the CPU and on every GPU. Fixtures come from
//! scripts/gen_vision_fixtures.py.

use forja::{DType, Device, GridMode, GridPadding, Rng, Status, Tensor, Tolerance, io};
use forja_vision::*;
use std::collections::HashMap;

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let all = Device::list().into_iter();
            let usable = all.filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

fn fixtures(dev: &Device) -> HashMap<String, Tensor> {
    let all = io::from_bytes(include_bytes!("data/vision.safetensors"), dev).unwrap();
    all.into_iter().collect()
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    if let Err(e) = got
        .to_dtype(DType::F64)
        .check_close(&want.to_dtype(DType::F64), Tolerance::absolute(tol))
    {
        panic!("{what} on {:?}: {e}", got.device());
    }
}

fn element(x: &Tensor) -> Element {
    let on = x.to_vec_i32().iter().map(|&v| v != 0).collect();
    Element::new(x.shape()[0], x.shape()[1], on)
}

#[test]
fn elements() {
    let fx = fixtures(&Device::cpu());
    let mut seen = 0;
    for (name, want) in &fx {
        let parts: Vec<&str> = name.split('.').collect();
        if let ["element", kind, h, w] = parts[..] {
            let (h, w) = (h.parse().unwrap(), w.parse().unwrap());
            let got = if kind == "cross" {
                Element::cross(h, w)
            } else {
                Element::ellipse(h, w)
            };
            assert_eq!(got, element(want), "{name}");
            seen += 1;
        }
    }
    assert_eq!(seen, 18);
}

#[test]
fn morphology() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let plain = Morphology::default();
        for name in ["rect", "even", "cross", "ellipse", "odd"] {
            let mut e = element(&fx[&format!("morph.{name}.element")]);
            if name == "odd" {
                e = e.anchored(0, 0);
            }
            for (op, f) in [("erode", erode as fn(&_, &_, &_) -> _), ("dilate", dilate)] {
                let want = &fx[&format!("morph.{name}.{op}")];
                close(op, &f(&fx["x"], &e, &plain), want, 0.0);
                let want = &fx[&format!("morph.{name}.{op}.bytes")];
                let got = f(&fx["bytes"], &e, &plain);
                assert_eq!(
                    (got.dtype(), got.to_bytes()),
                    (DType::U8, want.to_bytes()),
                    "{name} {op}"
                );
                // Every other type gives the same, limits of the type included.
                for ty in [DType::F16, DType::I32, DType::I64] {
                    let got = f(&fx["bytes"].to_dtype(ty), &e, &plain);
                    assert_eq!(got.dtype(), ty);
                    close(op, &got, want, 0.0);
                }
                let mask = fx["bytes"].gt(127);
                let want = f(&mask.to_dtype(DType::F32), &e, &plain);
                close(op, &f(&mask, &e, &plain), &want, 0.0);
            }
        }
        let e = element(&fx["morph.odd.element"]).anchored(0, 0);
        for (name, border) in [
            ("replicate", Border::Replicate),
            ("reflect", Border::Reflect),
            ("reflect101", Border::Reflect101),
        ] {
            let options = Morphology {
                border: Some(border),
                ..plain.clone()
            };
            close(
                name,
                &erode(&fx["x"], &e, &options),
                &fx[&format!("morph.border.{name}")],
                0.0,
            );
        }
        let options = Morphology {
            border: Some(Border::Constant(vec![1.5])),
            more: 0,
        };
        close(
            "constant",
            &dilate(&fx["x"], &e, &options),
            &fx["morph.border.constant"],
            0.0,
        );
        let twice = Morphology { more: 1, ..plain };
        let cross = Element::cross(5, 5);
        close(
            "twice",
            &dilate(&fx["x"], &cross, &twice),
            &fx["morph.twice"],
            0.0,
        );
    }
}

#[test]
fn filters() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let x = &fx["x"];
        for (name, border) in [
            ("replicate", Border::Replicate),
            ("reflect", Border::Reflect),
            ("reflect101", Border::Reflect101),
            ("constant", Border::Constant(vec![0.0])),
        ] {
            let got = filter2d(x, &fx["filter.kernel"], &border);
            close(name, &got, &fx[&format!("filter.{name}")], 3e-6);
        }
        for size in [3, 5] {
            close("box", &box_blur(x, size), &fx[&format!("box.{size}")], 1e-6);
            let want = &fx[&format!("median.{size}")];
            close("median", &median_blur(x, size), want, 0.0);
            // The way that has gradients.
            close("median", &median_blur(&x.requires_grad(), size), want, 0.0);
        }
        for size in [3, 5, 7, 11] {
            let got = median_blur(&fx["bytes"], size);
            assert_eq!(got.dtype(), DType::U8);
            close(
                "median of bytes",
                &got,
                &fx[&format!("median.bytes.{size}")],
                0.0,
            );
        }
    }
}

/// Sizes OpenCV does not take, and images that do not fill the vectors.
#[test]
fn medians_of_any_size() {
    let mut rng = Rng::new(1);
    for (h, w, size) in [(1, 1, 3), (3, 130, 4), (9, 64, 2), (2, 5, 9), (70, 65, 6)] {
        let x = Tensor::randn(&[1, 2, h, w], &mut rng, &Device::cpu());
        let v = x.to_vec();
        let mut want = Vec::new();
        for i in 0..v.len() {
            let (plane, y, c) = (i / (h * w), i / w % h, i % w);
            let at = |p: usize, k: usize, n: usize| (p + k).saturating_sub(size / 2).min(n - 1);
            let near = (0..size * size)
                .map(|k| v[(plane * h + at(y, k / size, h)) * w + at(c, k % size, w)]);
            let mut near: Vec<f32> = near.collect();
            near.sort_by(f32::total_cmp);
            want.push(near[size * size / 2]);
        }
        for x in [x.clone(), x.requires_grad(), x.to_dtype(DType::F64)] {
            assert_eq!(median_blur(&x, size).to_vec(), want, "{h} x {w}, {size}");
        }
    }
}

#[test]
fn colours() {
    for dev in devices() {
        let fx = fixtures(&dev);
        close("grey", &rgb_to_gray(&fx["rgb"]), &fx["gray"], 1e-6);
        let hsv = rgb_to_hsv(&fx["rgb"]);
        // Degrees.
        close(
            "hue",
            &hsv.narrow(1, 0, 1),
            &fx["hsv"].narrow(1, 0, 1),
            2e-4,
        );
        close(
            "saturation, value",
            &hsv.narrow(1, 1, 2),
            &fx["hsv"].narrow(1, 1, 2),
            1e-6,
        );
        close("back", &hsv_to_rgb(&fx["hsv"]), &fx["rgb.back"], 2e-6);
        close("there and back", &hsv_to_rgb(&hsv), &fx["rgb"], 2e-6);
        let turned = Tensor::cat(&[&(&hsv.narrow(1, 0, 1) - 720.0), &hsv.narrow(1, 1, 2)], 1);
        close("two turns less", &hsv_to_rgb(&turned), &fx["rgb"], 5e-6);
        let gray = rgb_to_gray(&fx["rgb"]);
        let three = gray_to_rgb(&gray);
        assert_eq!(three.shape(), fx["rgb"].shape());
        assert_eq!(three.narrow(1, 2, 1).to_vec(), gray.to_vec());
    }
}

#[test]
fn components() {
    for dev in devices() {
        let fx = fixtures(&dev);
        for (name, ways) in [("four", Connectivity::Four), ("eight", Connectivity::Eight)] {
            let got = connected_components(&fx["masks"], ways);
            assert_eq!(got.labels.dtype(), DType::I32);
            assert_eq!(
                got.labels.to_vec_i32(),
                fx[&format!("labels.{name}")].to_vec_i32()
            );
            let stats: Vec<i32> = got
                .stats
                .iter()
                .flatten()
                .flat_map(|c| [c.area, c.left, c.top, c.right, c.bottom].map(|v| v as i32))
                .collect();
            assert_eq!(stats, fx[&format!("stats.{name}")].to_vec_i32(), "{name}");
            // One image alone, and other types.
            let first = fx["masks"].narrow(0, 1, 1).squeeze(&[0]);
            for ty in [DType::F32, DType::Bool, DType::I64] {
                let one = connected_components(&first.to_dtype(ty), ways);
                assert_eq!(
                    one.labels.to_vec_i32(),
                    got.labels.narrow(0, 1, 1).to_vec_i32()
                );
                assert_eq!(one.stats, got.stats[1..2]);
            }
        }
    }
    let none = connected_components(
        &Tensor::zeros(&[2, 0, 4], &Device::cpu()),
        Connectivity::Four,
    );
    assert_eq!((none.labels.shape(), none.stats.len()), (&[2, 0, 4][..], 2));
}

#[test]
fn affine() {
    let near = |a: &Affine, b: &Affine| {
        let v = a.0.iter().flatten().zip(b.0.iter().flatten());
        assert!(v.clone().all(|(a, b)| (a - b).abs() < 1e-12), "{a:?} {b:?}");
    };
    let (turn, grow) = (
        Affine::rotation(0.7, (3.0, 4.0)),
        Affine::scale(2.0, 3.0, (1.0, -1.0)),
    );
    near(
        &turn.compose(&Affine::rotation(-0.7, (3.0, 4.0))),
        &Affine::IDENTITY,
    );
    let all = turn
        .compose(&grow)
        .compose(&Affine::shear(0.3, -0.2, (5.0, 2.0)));
    near(&all.compose(&all.inverse().unwrap()), &Affine::IDENTITY);
    assert_eq!(Affine::scale(0.0, 1.0, (0.0, 0.0)).inverse(), None);
    // Centres stay where they are, and the order is that of the product.
    let at = |a: &Affine, x: f64, y: f64| a.0.map(|r| r[0] * x + r[1] * y + r[2]);
    assert_eq!(at(&grow, 1.0, -1.0), [1.0, -1.0]);
    assert_eq!(
        at(&Affine::shear(0.3, -0.2, (5.0, 2.0)), 5.0, 2.0),
        [5.0, 2.0]
    );
    let first = Affine::translation(1.0, 0.0);
    assert_eq!(
        at(
            &Affine::scale(2.0, 2.0, (0.0, 0.0)).compose(&first),
            1.0,
            1.0
        ),
        [4.0, 2.0]
    );

    for dev in devices() {
        let fx = fixtures(&dev);
        let matrix = |x: &Tensor| {
            let v: Vec<f64> = x.to_vec().into_iter().map(f64::from).collect();
            Affine([[v[0], v[1], v[2]], [v[3], v[4], v[5]]])
        };
        let (a, x) = (matrix(&fx["theta"]), &fx["image"]);
        close(
            "bilinear",
            &a.warp(x, GridMode::Linear, GridPadding::Border),
            &fx["warp.bilinear"],
            2e-6,
        );
        close(
            "nearest",
            &a.warp(x, GridMode::Nearest, GridPadding::Zeros),
            &fx["warp.nearest"],
            0.0,
        );
        let got = matrix(&fx["pixels"]).warp_pixels(x, GridMode::Linear, GridPadding::Border);
        close("pixels", &got, &fx["warp.pixels"], 1e-5);
        // An axis of one pixel.
        let line = x.narrow(2, 0, 1);
        let same = Affine::IDENTITY.warp_pixels(&line, GridMode::Linear, GridPadding::Border);
        close("one row", &same, &line, 1e-6);
    }
}

/// Derivatives along a random direction against finite differences, in `F64`. Ties have measure 0.
#[test]
fn gradients() {
    let mut rng = Rng::new(3);
    let dev = Device::cpu();
    let wide = |shape: &[usize], rng: &mut Rng| {
        let v =
            (0..shape.iter().product()).map(|_| rng.uniform() as f64 + 1e-9 * rng.uniform() as f64);
        Tensor::from_f64(v.collect(), shape, &dev)
    };
    let x = wide(&[2, 3, 6, 7], &mut rng);
    let turn = Affine::rotation(0.3, (3.0, 2.0));
    type F<'a> = Box<dyn Fn(&Tensor) -> Tensor + 'a>;
    let cases: Vec<(&str, F)> = vec![
        (
            "dilate",
            Box::new(|x| dilate(x, &Element::ellipse(3, 5), &Morphology::default())),
        ),
        (
            "erode",
            Box::new(|x| erode(x, &Element::cross(3, 3), &Morphology::default())),
        ),
        ("median", Box::new(|x| median_blur(x, 3))),
        ("box", Box::new(|x| box_blur(x, 3))),
        ("grey", Box::new(rgb_to_gray)),
        ("hsv", Box::new(rgb_to_hsv)),
        ("rgb", Box::new(hsv_to_rgb)),
        (
            "warp",
            Box::new(|x| turn.warp_pixels(x, GridMode::Linear, GridPadding::Border)),
        ),
    ];
    for (name, f) in cases {
        let y = f(&x);
        let (weights, along) = (wide(y.shape(), &mut rng), wide(x.shape(), &mut rng));
        let sum = |x: &Tensor| (&f(x) * &weights).sum().to_vec_f64()[0];
        // A power of 2, exact in both types.
        let step = f32::powi(2.0, -20);
        let slope =
            (sum(&(&x + &(&along * step))) - sum(&(&x - &(&along * step)))) / (2.0 * step as f64);
        let tracked = x.requires_grad();
        let grads = (&f(&tracked) * &weights).sum().backward();
        let got = (grads.get(&tracked).unwrap() * &along).sum().to_vec_f64()[0];
        assert!(
            (got - slope).abs() < 1e-6 * slope.abs().max(1.0),
            "{name}: {got} {slope}"
        );
    }
    // Greys and black divide by 0 on the way.
    let flat =
        Tensor::from_vec(vec![0.0, 0.5, 0.0, 0.5, 0.0, 0.5], &[1, 3, 1, 2], &dev).requires_grad();
    let g = rgb_to_hsv(&flat).sum().backward();
    assert!(g.get(&flat).unwrap().to_vec().iter().all(|v| v.is_finite()));
}

#[test]
fn blurs_at_random() {
    let mut rng = Rng::new(0);
    let x = Tensor::randn(&[1, 1, 8, 8], &mut rng, &Device::cpu());
    let blur = Blur::Median {
        size: 3,
        probability: 0.25,
    };
    let changed = (0..1000)
        .filter(|_| blur.forward(&x, &mut rng).to_vec() != x.to_vec())
        .count();
    assert!((200..300).contains(&changed), "{changed}");
    let blur = Blur::Box {
        size: 3,
        probability: 1.0,
    };
    assert_eq!(
        blur.forward(&x, &mut rng).to_vec(),
        box_blur(&x, 3).to_vec()
    );
}

/// Outside the image nothing wins, also in the narrow types.
#[test]
fn borders_of_narrow_integers() {
    for dev in devices() {
        for ty in [DType::I32, DType::I16, DType::I8] {
            let x = Tensor::from_i32(vec![-5; 9], &[1, 1, 3, 3], &dev).to_dtype(ty);
            let y = dilate(&x, &Element::rectangle(3, 3), &Morphology::default());
            assert_eq!(y.to_vec_i32(), [-5; 9], "{ty:?} on {}", dev.id());
        }
    }
}

/// Not a single bit off, on images in batches too.
#[test]
fn bytes_are_resized_as_in_pillow_and_torchvision() {
    let cpu = Device::cpu();
    let all = io::from_bytes(include_bytes!("data/resize.safetensors"), &cpu).unwrap();
    let image = all["image"].unsqueeze(0);
    let turned = image.flip(&[2]);
    for dev in devices() {
        // The second image must not touch the first.
        let both = Tensor::cat(&[&image, &turned], 0).to_dtype(DType::U8).to_device(&dev);
        let mut seen = 0;
        for (name, want) in &all {
            let parts: Vec<&str> = name.split('.').collect();
            let [like, kernel, h, w] = parts[..] else { continue };
            let like = match like {
                "pillow" => Like::Pillow,
                kind => Like::Torch { antialias: kind == "antialias" },
            };
            let kernels = [Kernel::Box, Kernel::Bilinear, Kernel::Hamming, Kernel::Bicubic, Kernel::Lanczos];
            let kernel = kernels.into_iter().find(|k| format!("{k:?}") == kernel).unwrap();
            let size = [h.parse().unwrap(), w.parse().unwrap()];
            let got = resize_bytes(&both, size, kernel, like);
            assert_eq!((got.shape(), got.dtype()), (&[2, 3, size[0], size[1]][..], DType::U8));
            assert!(got.narrow(0, 0, 1).to_bytes() == want.to_bytes(), "{name} on {dev:?}");
            seen += 1;
        }
        assert_eq!(seen, 90);
    }
}
