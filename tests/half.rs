//! Products and convolutions of tensors stored in `F16` and `BF16`, those of `F32` in TF32, and
//! products with vectors, against the same ones in `F64` on the CPU.

use forja::{ConvOptions, DType, Device, Rng, Tensor, no_grad};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0 limits a run to some devices, which must then exist. A browser has no
    // environment, so there the variable is read when the test is compiled.
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    let only = std::env::var("FORJA_TEST_DEVICES").ok();
    let ids: Vec<String> = match only.or(fixed.map(String::from)) {
        Some(only) => only.split(',').map(String::from).collect(),
        None => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != forja::Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    ids.iter().map(|id| Device::open(id).unwrap()).collect()
}

const HALVES: [DType; 2] = [DType::F16, DType::BF16];

/// Relative rounding to a type.
fn unit(ty: DType) -> f64 {
    match ty {
        DType::F16 => 2f64.powi(-11),
        DType::BF16 => 2f64.powi(-8),
        _ => 2f64.powi(-24),
    }
}

/// `t` in `F64` on the CPU.
fn exact(t: &Tensor) -> Tensor {
    t.detach().to_device(&Device::cpu()).to_dtype(DType::F64)
}

/// Every value of `got` within `sums` times the sum of the magnitudes of its terms and `own` times
/// itself. Infinities and NaN have to be the same.
fn check(what: &str, got: &Tensor, want: &Tensor, size: &Tensor, sums: f64, own: f64) {
    assert_eq!(got.shape(), want.shape(), "{what}");
    let (got, want, size) = (
        exact(got).to_vec_f64(),
        want.to_vec_f64(),
        size.to_vec_f64(),
    );
    for (i, (&g, (&w, &s))) in got.iter().zip(want.iter().zip(&size)).enumerate() {
        if !w.is_finite() {
            assert!(
                g == w || g.is_nan() && w.is_nan(),
                "{what} at {i}: {g} for {w}"
            );
            continue;
        }
        let limit = sums * s + own * w.abs() + 1e-30;
        assert!(
            (g - w).abs() <= limit,
            "{what} at {i}: {g} for {w}, {:.1e} of {s}",
            (g - w).abs() / s
        );
    }
}

/// For tests that turn TF32 on, or that need it off: it holds for all the users of a device.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a product in `ty` may lose of the magnitudes it adds up. cuBLAS and rocBLAS cut the inner
/// axis and keep what they have so far in the type of the result; the rest adds up in `F32`.
fn sums(dev: &Device, ty: DType) -> f64 {
    // The name also tells it of a device behind a server.
    let library = ["(CUDA)", "(HIP)"]
        .iter()
        .any(|api| dev.name().contains(api));
    if library { unit(ty).max(2e-6) } else { 4e-6 }
}

/// `f`, with TF32 where a device has it and it is asked for.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn with_tf32_or_not<T>(dev: &Device, on: bool, f: impl FnOnce() -> T) -> T {
    dev.set_tf32(on);
    let y = f();
    dev.set_tf32(false);
    y
}

/// Runs `f` with TF32 on, where the device has it, and off again.
fn with_tf32<T>(dev: &Device, f: impl FnOnce() -> T) -> T {
    let on = dev.set_tf32(true);
    assert_eq!(dev.tf32(), on);
    let y = f();
    dev.set_tf32(false);
    y
}

fn product_case(what: &str, a: &Tensor, b: &Tensor, [ta, tb]: [bool; 2], sums: f64) {
    let turn = |t: &Tensor, flip: bool| if flip { t.transpose(-1, -2) } else { t.clone() };
    // `matmul_t` keeps the second operand as it is stored.
    let y = match (ta, tb) {
        (false, true) if b.rank() == 2 || b.shape()[0] == 1 => {
            let stored = b.reshape(&b.shape()[b.rank() - 2..]);
            let y = a.matmul_t(&stored);
            y.reshape(&[&a.shape()[..a.rank() - 1], &stored.shape()[..1]].concat())
        }
        _ => turn(a, ta).matmul(&turn(b, tb)),
    };
    let (ea, eb) = (turn(&exact(a), ta), turn(&exact(b), tb));
    assert_eq!(y.dtype(), a.dtype(), "{what}");
    check(
        what,
        &y,
        &ea.matmul(&eb),
        &ea.abs().matmul(&eb.abs()),
        sums,
        unit(a.dtype()),
    );
}

const SHAPES: [[usize; 4]; 9] = [
    [1, 1, 7, 5],
    [1, 33, 64, 17],
    [3, 16, 16, 16],
    [2, 65, 31, 130],
    [1, 257, 100, 63],
    [1, 40, 1500, 24],
    [1, 5, 3000, 3],
    [70, 9, 20, 11],
    [1, 300, 260, 290],
];

#[test]
fn products_keep_their_type_and_digits() {
    let mut rng = Rng::new(1);
    for dev in devices() {
        for ty in HALVES {
            for [batch, m, k, n] in SHAPES {
                for flips in [[false, false], [false, true], [true, false], [true, true]] {
                    let sides = |r, c, flip| if flip { [batch, c, r] } else { [batch, r, c] };
                    let a = Tensor::randn(&sides(m, k, flips[0]), &mut rng, &dev).to_dtype(ty);
                    let b = Tensor::randn(&sides(k, n, flips[1]), &mut rng, &dev).to_dtype(ty);
                    let what = format!("{batch}x{m}x{k}x{n} {flips:?} {ty:?} on {}", dev.name());
                    product_case(&what, &a, &b, flips, sums(&dev, a.dtype()));
                }
            }
        }
    }
}

#[test]
fn tf32_keeps_three_digits_and_is_off_at_first() {
    let _alone = alone();
    let mut rng = Rng::new(2);
    for dev in devices() {
        assert!(!dev.tf32(), "{}", dev.name());
        for ([batch, m, k, n], flips) in [
            ([1, 300, 260, 290], [false, false]),
            ([2, 257, 400, 130], [false, true]),
            ([1, 300, 260, 290], [true, false]),
            ([1, 263, 511, 301], [true, true]),
            // Vulkan on NVIDIA only takes its matrix units from about this size.
            ([1, 701, 523, 643], [false, true]),
        ] {
            let sides = |r, c, flip| if flip { [batch, c, r] } else { [batch, r, c] };
            let a = Tensor::randn(&sides(m, k, flips[0]), &mut rng, &dev);
            let b = Tensor::randn(&sides(k, n, flips[1]), &mut rng, &dev);
            let what = format!("{batch}x{m}x{k}x{n} {flips:?} on {}", dev.name());
            product_case(&what, &a, &b, flips, sums(&dev, a.dtype()));
            with_tf32(&dev, || {
                product_case(
                    &format!("TF32 {what}"),
                    &a,
                    &b,
                    flips,
                    2.5 * unit(DType::F16),
                )
            });
        }
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn a_command_line_turns_tf32_on() {
    let _alone = alone();
    for dev in devices() {
        let setup = |dtype: &str| {
            let mut args = vec![format!("--device={}", dev.id()), format!("--dtype={dtype}")];
            forja::Setup::from_args(&mut args).unwrap().describe()
        };
        let can = dev.set_tf32(true);
        if dev.id().starts_with("hip:") {
            assert!(!can, "HIP has no TF32 kernel: {}", dev.name());
        }
        dev.set_tf32(false);
        assert!(setup("f32").contains("products in F32"));
        assert!(!dev.tf32());
        let what = setup("tf32");
        assert_eq!(dev.tf32(), can, "{what}");
        assert!(
            what.contains(if can {
                "products in TF32"
            } else {
                "products in F32"
            }),
            "{what}"
        );
        dev.set_tf32(false);
    }
}

/// Rows and columns from 1e-15 to 1e15, which no single scale brings to the range of `F16`, and
/// rows of zeros.
#[test]
fn every_row_keeps_its_scale() {
    let _alone = alone();
    let mut rng = Rng::new(3);
    let (m, k, n) = (300, 257, 301);
    for dev in devices() {
        let grown = |len: usize, axis: usize, rng: &mut Rng| {
            let shape = if axis == 0 { [len, k] } else { [k, len] };
            let powers = (0..len)
                .map(|i| {
                    if i % 7 == 6 {
                        0.0
                    } else {
                        10f32.powi(i as i32 % 31 - 15)
                    }
                })
                .collect();
            let powers =
                Tensor::from_vec(powers, &if axis == 0 { [len, 1] } else { [1, len] }, &dev);
            &Tensor::randn(&shape, rng, &dev) * &powers
        };
        let (a, b) = (grown(m, 0, &mut rng), grown(n, 1, &mut rng));
        let what = format!("rows of all sizes on {}", dev.name());
        product_case(
            &format!("BF16 {what}"),
            &a.to_dtype(DType::BF16),
            &b.to_dtype(DType::BF16),
            [false; 2],
            sums(&dev, DType::BF16),
        );
        with_tf32(&dev, || {
            product_case(
                &format!("TF32 {what}"),
                &a,
                &b,
                [false; 2],
                2.5 * unit(DType::F16),
            )
        });
    }
}

/// The largest value of a row or column decides its scale wherever it is, also when several parts
/// of the GPU look for it.
#[test]
fn a_late_value_sets_the_scale() {
    let _alone = alone();
    let mut rng = Rng::new(13);
    let (m, k, n) = (140, 1000, 150);
    for dev in devices() {
        for at in [0, 255, 256, 700, k - 1] {
            let spike = |shape: &[usize]| {
                let v = (0..k).map(|l| if l == at { 1e9 } else { 1.0 }).collect();
                Tensor::from_vec(v, shape, &dev)
            };
            let a = &Tensor::randn(&[m, k], &mut rng, &dev) * &spike(&[1, k]);
            let b = &Tensor::randn(&[k, n], &mut rng, &dev) * &spike(&[k, 1]);
            // By rows and by columns, both operands.
            for flips in [[false, false], [true, true]] {
                let turn = |t: &Tensor, flip: bool| {
                    if flip {
                        t.transpose(0, 1) + 0.0
                    } else {
                        t.clone()
                    }
                };
                let (a, b) = (turn(&a, flips[0]), turn(&b, flips[1]));
                let what = format!("{at} {flips:?} on {}", dev.name());
                let half = [&a, &b].map(|t| t.to_dtype(DType::BF16));
                product_case(
                    &format!("BF16 {what}"),
                    &half[0],
                    &half[1],
                    flips,
                    sums(&dev, DType::BF16),
                );
                let limit = 2.5 * unit(DType::F16);
                with_tf32(&dev, || {
                    product_case(&format!("TF32 {what}"), &a, &b, flips, limit)
                });
            }
        }
    }
}

#[test]
fn infinities_and_nan_stay_in_their_row() {
    let _alone = alone();
    let mut rng = Rng::new(4);
    for dev in devices() {
        for ty in [DType::F16, DType::BF16, DType::F32] {
            let mut a = Tensor::randn(&[300, 260], &mut rng, &dev).to_vec();
            a[3 * 260 + 5] = f32::INFINITY;
            a[70 * 260 + 9] = f32::NAN;
            a[299 * 260 + 259] = f32::NEG_INFINITY;
            let a = Tensor::from_vec(a, &[300, 260], &dev).to_dtype(ty);
            let b = Tensor::randn(&[260, 290], &mut rng, &dev).to_dtype(ty);
            let limit = if ty == DType::F32 {
                2.5 * unit(DType::F16)
            } else {
                sums(&dev, ty)
            };
            with_tf32(&dev, || {
                product_case(
                    &format!("{ty:?} on {}", dev.name()),
                    &a,
                    &b,
                    [false; 2],
                    limit,
                )
            });
        }
    }
}

#[test]
fn empty_products_and_convolutions() {
    for dev in devices() {
        for ty in [DType::F16, DType::BF16, DType::F32] {
            let zeros = |shape: &[usize]| Tensor::zeros(shape, &dev).to_dtype(ty);
            let y = zeros(&[0, 4]).matmul(&zeros(&[4, 3]));
            assert_eq!((y.shape(), y.dtype()), (&[0, 3][..], ty));
            let y = zeros(&[2, 0]).matmul(&zeros(&[0, 3]));
            assert_eq!((y.shape(), y.to_vec()), (&[2, 3][..], vec![0.0; 6]));
            let y = zeros(&[0, 2, 8, 8]).conv2d(&zeros(&[4, 2, 3, 3]), 1, 1);
            assert_eq!((y.shape(), y.dtype()), (&[0, 4, 8, 8][..], ty));
        }
        assert_eq!(
            Tensor::zeros(&[0], &dev)
                .dot(&Tensor::zeros(&[0], &dev))
                .item(),
            0.0
        );
    }
}

/// Image, kernel and options: every one goes over the least work that a library is asked for in
/// `F32` unless it says so.
fn convolutions() -> Vec<(&'static str, Vec<usize>, Vec<usize>, ConvOptions)> {
    let o = ConvOptions::default;
    vec![
        (
            "3x3",
            vec![2, 33, 40, 37],
            vec![70, 33, 3, 3],
            o().padding(&[1, 1]),
        ),
        ("3x3 small", vec![1, 3, 9, 7], vec![5, 3, 3, 3], o()),
        ("1x1", vec![3, 65, 50, 41], vec![67, 65, 1, 1], o()),
        (
            "1x1 stride 2",
            vec![3, 65, 90, 81],
            vec![67, 65, 1, 1],
            o().stride(&[2, 2]),
        ),
        (
            "7x5 stride 2x3",
            vec![2, 9, 200, 151],
            vec![31, 9, 7, 5],
            o().padding(&[3, 2]).stride(&[2, 3]),
        ),
        (
            "dilated 2x3",
            vec![2, 33, 60, 47],
            vec![40, 33, 3, 3],
            o().padding(&[2, 3]).dilation(&[2, 3]),
        ),
        (
            "groups",
            vec![2, 48, 60, 61],
            vec![96, 16, 3, 3],
            o().padding(&[1, 1]).groups(3),
        ),
        (
            "depthwise",
            vec![2, 60, 81, 80],
            vec![60, 1, 7, 7],
            o().padding(&[3, 3]).groups(60),
        ),
        (
            "1 axis",
            vec![3, 65, 801],
            vec![90, 65, 5],
            o().padding(&[2]).stride(&[2]),
        ),
        (
            "3 axes",
            vec![2, 7, 11, 40, 39],
            vec![37, 7, 3, 3, 2],
            o().padding(&[1, 1, 0]).stride(&[1, 2, 1]),
        ),
    ]
}

/// The three passes in `ty` and their limits as [`check`] takes them.
fn passes(what: &str, x: &Tensor, w: &Tensor, o: &ConvOptions, sums: f64) {
    let (size, kernel) = (&x.shape()[2..], &w.shape()[2..]);
    let (ex, ew) = (exact(x), exact(w));
    let own = unit(x.dtype());
    let y = no_grad(|| x.conv(w, o));
    assert_eq!(y.dtype(), x.dtype(), "{what}");
    check(
        what,
        &y,
        &ex.conv(&ew, o),
        &ex.abs().conv(&ew.abs(), o),
        sums,
        own,
    );
    let ey = exact(&y);
    let g = y.conv_input_grad(w, size, o);
    assert_eq!(g.dtype(), x.dtype(), "{what}");
    let want = [
        ey.conv_input_grad(&ew, size, o),
        ey.abs().conv_input_grad(&ew.abs(), size, o),
    ];
    check(
        &format!("image of {what}"),
        &g,
        &want[0],
        &want[1],
        sums,
        own,
    );
    let g = x.conv_weight_grad(&y, kernel, o);
    let want = [
        ex.conv_weight_grad(&ey, kernel, o),
        ex.abs().conv_weight_grad(&ey.abs(), kernel, o),
    ];
    check(
        &format!("kernel of {what}"),
        &g,
        &want[0],
        &want[1],
        sums,
        own,
    );
}

#[test]
fn convolutions_keep_their_type_and_digits() {
    let _alone = alone();
    let mut rng = Rng::new(5);
    for dev in devices() {
        for (name, x, w, o) in convolutions() {
            // Results of `F16` stay far from its largest number.
            let x = &Tensor::randn(&x, &mut rng, &dev) * 0.1;
            let w = &Tensor::randn(&w, &mut rng, &dev) * 0.1;
            for ty in HALVES {
                let what = format!("{name} {ty:?} on {}", dev.name());
                passes(&what, &x.to_dtype(ty), &w.to_dtype(ty), &o, 4e-6);
            }
            // The transforms of Winograd lose a digit.
            passes(&format!("{name} on {}", dev.name()), &x, &w, &o, 2e-5);
            with_tf32(&dev, || {
                passes(
                    &format!("{name} TF32 on {}", dev.name()),
                    &x,
                    &w,
                    &o,
                    3.0 * unit(DType::F16),
                )
            });
        }
    }
}

/// Vendor libraries have kernels that give other bits each time, which would make a training that
/// resumes differ from one that did not stop. cuDNN proposes one first for this gradient.
#[test]
fn convolutions_repeat_bit_for_bit() {
    let _alone = alone();
    let mut rng = Rng::new(12);
    for dev in devices() {
        for ty in [DType::F16, DType::BF16, DType::F32] {
            let o = ConvOptions::default().padding(&[1, 1]);
            let x = Tensor::randn(&[3, 49, 34, 35], &mut rng, &dev).to_dtype(ty);
            let w = Tensor::randn(&[48, 49, 3, 3], &mut rng, &dev).to_dtype(ty);
            let run = || {
                let y = no_grad(|| x.conv(&w, &o));
                let grads = [
                    y.conv_input_grad(&w, &[34, 35], &o),
                    x.conv_weight_grad(&y, &[3, 3], &o),
                ];
                let bits =
                    |t: &Tensor| t.to_vec().into_iter().map(f32::to_bits).collect::<Vec<_>>();
                [bits(&y), bits(&grads[0]), bits(&grads[1])]
            };
            let first = run();
            for _ in 0..20 {
                assert!(run() == first, "{ty:?} on {}", dev.name());
            }
        }
    }
}

/// A gradient through the convolution is that of the operation by itself.
#[test]
fn convolutions_in_half_precision_have_gradients() {
    let mut rng = Rng::new(6);
    for dev in devices() {
        for ty in HALVES {
            let o = ConvOptions::default().padding(&[1, 1]);
            let x = Tensor::randn(&[2, 6, 20, 19], &mut rng, &dev)
                .to_dtype(ty)
                .requires_grad();
            let w = Tensor::randn(&[8, 6, 3, 3], &mut rng, &dev)
                .to_dtype(ty)
                .requires_grad();
            let y = x.conv(&w, &o);
            let ones = Tensor::ones(y.shape(), &dev).to_dtype(ty);
            let grads = y.sum().backward();
            for (t, want) in [
                (&x, ones.conv_input_grad(&w, &[20, 19], &o)),
                (&w, x.conv_weight_grad(&ones, &[3, 3], &o)),
            ] {
                let got = grads.get(t).unwrap();
                assert_eq!(got.dtype(), ty);
                let want = exact(&want);
                check(
                    &format!("{ty:?} on {}", dev.name()),
                    got,
                    &want,
                    &want.abs(),
                    0.0,
                    4.0 * unit(ty),
                );
            }
        }
    }
}

/// An image with regions 1e9 times apart: each keeps the digits of its own on matrix units, which
/// scale every window apart. Other devices may use the method of Winograd, which mixes them.
#[test]
fn dark_regions_keep_their_digits() {
    let _alone = alone();
    let mut rng = Rng::new(7);
    for dev in devices()
        .into_iter()
        .filter(|d| d.half_products(DType::F16))
    {
        let (h, w) = (61, 64);
        let light = (0..h * w)
            .map(|i| if i % w < 30 { 1e-9 } else { 1.0 })
            .collect();
        let light = Tensor::from_vec(light, &[1, 1, h, w], &dev);
        let mut x = (&Tensor::randn(&[2, 40, h, w], &mut rng, &dev) * &light).to_vec();
        x[5 * h * w + 33] = f32::NAN;
        x[7 * h * w + 45 * w + 50] = f32::INFINITY;
        let x = Tensor::from_vec(x, &[2, 40, h, w], &dev);
        let k = Tensor::randn(&[50, 40, 3, 3], &mut rng, &dev);
        let o = ConvOptions::default().padding(&[1, 1]).stride(&[2, 2]);
        for (ty, sums) in [(DType::BF16, 4e-6), (DType::F32, 3.0 * unit(DType::F16))] {
            let (x, k) = (x.to_dtype(ty), k.to_dtype(ty));
            let (ex, ek) = (exact(&x), exact(&k));
            // With a stride, or else Winograd would mix the values of a tile.
            let y = with_tf32(&dev, || no_grad(|| x.conv(&k, &o)));
            let what = format!("{ty:?} on {}", dev.name());
            check(
                &what,
                &y,
                &ex.conv(&ek, &o),
                &ex.abs().conv(&ek.abs(), &o),
                sums,
                unit(ty),
            );
        }
    }
}

#[test]
fn vectors_and_matrices() {
    let mut rng = Rng::new(8);
    for dev in devices() {
        for (batch, count, k) in [
            (1, 1, 1),
            (1, 1, 65_537),
            (1, 1, 1_000_003),
            (1, 300, 1021),
            (1, 1024, 512),
            (1, 1023, 4097),
            (1, 3, 70_000),
            (2, 5, 9001),
            (3, 1030, 700),
            (1, 40_000, 7),
        ] {
            let matrix = Tensor::randn(&[batch, count, k], &mut rng, &dev);
            let vector = Tensor::randn(&[batch, k, 1], &mut rng, &dev);
            let what = format!("{batch}x{count}x{k} on {}", dev.name());
            let turned = matrix.transpose(1, 2) + 0.0;
            let row = vector.transpose(1, 2) + 0.0;
            product_case(
                &format!("rows {what}"),
                &matrix,
                &vector,
                [false, false],
                1e-6,
            );
            product_case(
                &format!("columns {what}"),
                &turned,
                &vector,
                [true, false],
                1e-6,
            );
            product_case(
                &format!("by columns {what}"),
                &row,
                &turned,
                [false, false],
                1e-6,
            );
            product_case(
                &format!("by rows {what}"),
                &row,
                &matrix,
                [false, true],
                1e-6,
            );
        }
        // A NaN only reaches its own sum.
        let mut m = Tensor::randn(&[300, 1021], &mut rng, &dev).to_vec();
        m[17 * 1021 + 1020] = f32::NAN;
        let m = Tensor::from_vec(m, &[300, 1021], &dev);
        product_case(
            "NaN",
            &m,
            &Tensor::randn(&[1021, 1], &mut rng, &dev),
            [false; 2],
            1e-6,
        );
    }
}

#[test]
fn dot_products_and_their_gradients() {
    let mut rng = Rng::new(9);
    for dev in devices() {
        for n in [1, 5, 4096, 70_001, 1_000_003] {
            let a = Tensor::randn(&[n], &mut rng, &dev).requires_grad();
            let b = Tensor::randn(&[n], &mut rng, &dev).requires_grad();
            let y = a.dot(&b);
            let (ea, eb) = (exact(&a), exact(&b));
            let size = (&ea * &eb).abs().sum();
            check(
                &format!("{n} on {}", dev.name()),
                &y,
                &(&ea * &eb).sum(),
                &size,
                1e-6,
                0.0,
            );
            let grads = (&y * 2.0).backward();
            assert_eq!(
                grads.get(&a).unwrap().to_vec(),
                (&b.detach() * 2.0).to_vec()
            );
            assert_eq!(
                grads.get(&b).unwrap().to_vec(),
                (&a.detach() * 2.0).to_vec()
            );
        }
    }
}

/// Runs of a tensor with 16 bits to an element, from odd and even places.
#[test]
fn slices_of_half_precision() {
    let mut rng = Rng::new(10);
    for dev in devices() {
        for ty in [DType::F16, DType::BF16, DType::I16] {
            let x = &Tensor::randn(&[7, 9], &mut rng, &dev) * 50.0;
            let x = x.to_dtype(ty);
            let all = x.to_vec();
            for (start, len) in [(0, 1), (0, 7), (1, 1), (2, 3), (1, 5), (6, 1)] {
                let y = x.narrow(0, start, len);
                assert_eq!((y.dtype(), y.shape()), (ty, &[len, 9][..]));
                assert_eq!(
                    y.to_vec(),
                    all[start * 9..][..len * 9],
                    "{start}+{len} {ty:?} on {}",
                    dev.name()
                );
                let flat = x.reshape(&[63]).narrow(0, start, len);
                assert_eq!(flat.to_vec(), all[start..][..len]);
            }
        }
        let x = Tensor::randn(&[8, 3], &mut rng, &dev)
            .to_dtype(DType::F16)
            .requires_grad();
        let g = x.narrow(0, 2, 3).sum().backward().get(&x).unwrap().clone();
        let want: Vec<f32> = (0..24)
            .map(|i| if (6..15).contains(&i) { 1.0 } else { 0.0 })
            .collect();
        assert_eq!((g.dtype(), g.to_vec()), (DType::F16, want));
    }
}

/// Where a device says that it multiplies in half precision, tensors of that type take that way by
/// themselves, and `F32` does with TF32 on. Results rounded to 11 bits give it away.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[test]
fn the_fast_way_is_taken_without_asking() {
    use forja::profile::Profile;
    let _alone = alone();
    let mut rng = Rng::new(11);
    for dev in devices() {
        if !dev.half_products(DType::F16) {
            continue;
        }
        let o = ConvOptions::default().padding(&[1, 1]);
        for ty in HALVES {
            let a = Tensor::randn(&[300, 260], &mut rng, &dev).to_dtype(ty);
            let x = Tensor::randn(&[2, 40, 61, 64], &mut rng, &dev).to_dtype(ty);
            let k = Tensor::randn(&[50, 40, 3, 3], &mut rng, &dev).to_dtype(ty);
            let o = o.clone().stride(&[2, 2]);
            let run = || no_grad(|| (a.matmul_t(&a), x.conv(&k, &o)));
            let (_, report) = Profile::new(&dev).run(run).unwrap();
            let report = report.to_string();
            let own = [
                "matmul 8", "matmul 4", "conv_", "wino", "product_", "unpack",
            ];
            let slow: Vec<&str> = report
                .lines()
                .filter(|l| own.iter().any(|o| l.contains(o)))
                .collect();
            assert!(
                slow.is_empty(),
                "{ty:?} on {}: {slow:?} in\n{report}",
                dev.name()
            );
        }
        if dev.id().starts_with("gpu:") {
            let a = Tensor::randn(&[2, 128, 208], &mut rng, &dev).to_dtype(DType::F16);
            let b = Tensor::randn(&[2, 208, 144], &mut rng, &dev).to_dtype(DType::F16);
            let (_, report) = Profile::new(&dev).run(|| a.matmul(&b)).unwrap();
            let copies = report
                .kernels
                .iter()
                .filter(|k| k.kernel.starts_with("units_vectors"))
                .count();
            // The driver of NVIDIA may read them where they are.
            let whole = |k: &forja::profile::KernelTime| k.kernel.starts_with("flexible_F16");
            let in_place = report.kernels.iter().any(whole);
            assert_eq!(copies, if in_place { 0 } else { 2 }, "{report}");
        }
        // Large enough for TF32 to be the fastest everywhere.
        let a = Tensor::randn(&[1100, 400], &mut rng, &dev);
        let wide = a.matmul_t(&a).to_vec();
        if dev.set_tf32(true) {
            assert_ne!(a.matmul_t(&a).to_vec(), wide, "{}", dev.name());
        }
        dev.set_tf32(false);
        assert_eq!(a.matmul_t(&a).to_vec(), wide);
    }
}

/// Large results, long inner axes and sizes that fill no tile, with whole numbers: a value from a wrong
/// place is off by one or more, and no route rounds these sums.
#[test]
fn products_of_whole_numbers_are_exact() {
    let _alone = alone();
    let mut rng = Rng::new(77);
    let cpu = Device::cpu();
    let mut whole = |shape: &[usize]| {
        Tensor::randn(shape, &mut rng, &cpu)
            .round()
            .clamp(-1.0, 1.0)
    };
    let sizes = [
        [1, 1500, 130, 1411],
        [1, 37, 3001, 50],
        [3, 129, 70, 257],
        [1, 512, 256, 512],
        [2, 133, 1040, 257],
        [2, 128, 208, 144],
        [2, 16, 1024, 8],
        [1, 1, 40, 900],
    ];
    for [batch, m, k, n] in sizes {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let side = |rows: usize, cols: usize, t: bool| {
                if t {
                    [batch, cols, rows]
                } else {
                    [batch, rows, cols]
                }
            };
            let (a, b) = (whole(&side(m, k, ta)), whole(&side(k, n, tb)));
            let want = a.matmul_transposed(&b, ta, tb).to_vec();
            for dev in devices() {
                for ty in [DType::F16, DType::BF16, DType::F32] {
                    if ty == DType::F32 && !dev.set_tf32(true) {
                        continue;
                    }
                    let [a, b] = [&a, &b].map(|t| t.to_device(&dev).to_dtype(ty));
                    let got = a.matmul_transposed(&b, ta, tb);
                    dev.set_tf32(false);
                    let got = got.to_dtype(DType::F32).to_vec();
                    let off = got
                        .iter()
                        .zip(&want)
                        .position(|(x, y)| x.is_nan() || (x - y).abs() > 1e-3);
                    let at = off.map(|i| (i, got[i], want[i]));
                    assert_eq!(
                        at,
                        None,
                        "{batch}x{m}x{k}x{n} {ta} {tb} {ty:?} on {}",
                        dev.name()
                    );
                }
            }
        }
    }
}

/// Transposed convolutions and their gradients, exact and in TF32, which a library may take over. With
/// whole numbers a value from a wrong place is off by one or more.
#[test]
fn transposed_convolutions_of_whole_numbers() {
    let _alone = alone();
    let mut rng = Rng::new(78);
    let cpu = Device::cpu();
    let mut whole = |shape: &[usize]| {
        Tensor::randn(shape, &mut rng, &cpu)
            .round()
            .clamp(-1.0, 1.0)
    };
    let cases: [(&[usize], &[usize], ConvOptions); 3] = [
        (
            &[2, 64, 1501],
            &[64, 32, 16],
            ConvOptions::default().stride(&[8]).padding(&[4]),
        ),
        (
            &[2, 64, 35, 37],
            &[64, 48, 4, 4],
            ConvOptions::default().stride(&[2, 2]).padding(&[1, 1]),
        ),
        (
            &[2, 64, 35, 37],
            &[64, 24, 5, 7],
            ConvOptions::default().stride(&[2, 3]),
        ),
    ];
    for (x, w, o) in cases {
        let (x, w) = (whole(x), whole(w));
        let slope = whole(x.conv_transpose(&w, &o).shape());
        let run = |d: &Device| {
            let (x, w) = (
                x.to_device(d).requires_grad(),
                w.to_device(d).requires_grad(),
            );
            let y = x.conv_transpose(&w, &o);
            let g = y.backward_with(&slope.to_device(d));
            [&y, g.get(&x).unwrap(), g.get(&w).unwrap()].map(|t| t.to_vec())
        };
        let want = run(&cpu);
        for d in devices() {
            for (mode, got) in [("exact", run(&d)), ("TF32", with_tf32(&d, || run(&d)))] {
                for (what, (got, want)) in ["result", "image", "kernel"]
                    .iter()
                    .zip(got.iter().zip(&want))
                {
                    let off = got
                        .iter()
                        .zip(want)
                        .position(|(a, b)| a.is_nan() || (a - b).abs() > 0.05);
                    let at = off.map(|i| (i, got[i], want[i]));
                    assert_eq!(at, None, "{what} of {:?} {mode} on {}", w.shape(), d.name());
                }
            }
        }
    }
}

/// Weights as they are stored go to the matrix units of Vulkan without a copy of them: any number of
/// rows, blocks that share scales, and values far from 1 on both sides.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn quantized_weights_in_tf32() {
    use DType::*;
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(31);
    let types = [
        Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4K, Q5K, Q6K, Q2K, Q3K, IQ4_NL, IQ4_XS, MXFP4, TQ1_0, TQ2_0,
        IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
    ];
    for ty in types {
        let ks: &[usize] = if ty.block().0 == 32 {
            &[32, 1056]
        } else {
            &[256, 1280]
        };
        for (&k, size) in ks.iter().zip([1.0f32, 3e4]) {
            // Rows of weights of very different sizes.
            let sizes = Tensor::from_vec(
                (0..37).map(|i| size * 0.5f32.powi(i % 9)).collect(),
                &[37, 1],
                &cpu,
            );
            let w = &Tensor::randn(&[37, k], &mut rng, &cpu) * &sizes;
            let w = if ty.needs_importance() {
                w.quantize(ty, Some(&vec![1.0; k]))
            } else {
                w.to_dtype(ty)
            };
            // The number of rows chooses the kernel, and a driver takes seconds to compile each one.
            let all = matches!(ty, Q8_0 | Q2K | MXFP4 | IQ2_S);
            for &m in if all {
                &[9, 16, 33, 70, 200][..]
            } else {
                &[20]
            } {
                let sizes = Tensor::from_vec(
                    (0..m).map(|i| 10f32.powi(i as i32 % 40 - 20)).collect(),
                    &[m, 1],
                    &cpu,
                );
                let x = &Tensor::randn(&[m, k], &mut rng, &cpu) * &sizes;
                let wide = exact(&w.to_dtype(F32)).transpose(-1, -2);
                let (want, sum) = (exact(&x).matmul(&wide), exact(&x).abs().matmul(&wide.abs()));
                for dev in devices().into_iter().filter(|d| d.id().starts_with("gpu")) {
                    let (x, w) = (x.to_device(&dev), w.to_device(&dev));
                    let run = || {
                        forja::profile::Profile::new(&dev)
                            .run(|| x.matmul_t(&w))
                            .unwrap()
                    };
                    let (y, report) = with_tf32(&dev, run);
                    let units = report
                        .kernels
                        .iter()
                        .any(|k| k.kernel.starts_with("packed_units"));
                    assert_eq!(
                        units,
                        dev.half_products(F16),
                        "{ty:?} x{m} on {}",
                        dev.name()
                    );
                    check(
                        &format!("{ty:?} {m}x{k} on {}", dev.name()),
                        &y,
                        &want,
                        &sum,
                        2.5 * unit(F16),
                        0.0,
                    );
                }
            }
        }
    }
}

/// On CUDA the tiles of a prompt leave out one byte of each activation: what is lost of each is half a step of 2/32638 of the
/// largest one of its row. Off, nothing changes, and the digits kept from a product are good for both ways.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn quantized_weights_with_two_bytes() {
    use DType::*;
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(32);
    for ty in [Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4K, Q5K, Q6K, Q3K, IQ4_NL] {
        // A tile and a part of one, a whole one, and one with rows for the other kernels.
        for (m, k, n) in [(200, 1024, 300), (128, 2560, 419), (150, 512, 256)] {
            let w = (&Tensor::randn(&[n, k], &mut rng, &cpu) * 3.0).to_dtype(ty);
            let mut x = Tensor::randn(&[m, k], &mut rng, &cpu).to_vec();
            x[k / 3] *= 300.0;
            for (i, row) in x.chunks_mut(k).enumerate() {
                row.iter_mut().for_each(|v| *v *= [1.0, 1e-20, 1e20][i % 3]);
            }
            let tops: Vec<f64> = x.chunks(k).map(|r| r.iter().fold(0.0, |a: f64, v| a.max(v.abs() as f64))).collect();
            let x = Tensor::from_vec(x, &[m, k], &cpu);
            let wide = exact(&w.to_dtype(F32));
            let (want, all) = (exact(&x).matmul(&wide.transpose(-1, -2)), exact(&x).abs().matmul(&wide.abs().transpose(-1, -2)));
            let (want, all) = (want.to_vec_f64(), all.to_vec_f64());
            let sums: Vec<f64> = wide.to_vec_f64().chunks(k).map(|r| r.iter().map(|v| v.abs()).sum()).collect();
            for dev in devices().into_iter().filter(|d| d.id().starts_with("cuda")) {
                let (x, w) = (x.to_device(&dev), w.to_device(&dev));
                let before = x.matmul_t(&w).to_vec();
                let y = with_tf32(&dev, || x.matmul_t(&w)).to_vec();
                assert_eq!(x.matmul_t(&w).to_vec(), before, "{ty:?} {m}x{k}: it stays on");
                if dev.half_products(F16) {
                    assert_ne!(y, before, "{ty:?} {m}x{k}: not rounded");
                }
                for (at, &got) in y.iter().enumerate() {
                    let limit = tops[at / n] / 32638.0 * sums[at % n] + 1e-6 * all[at];
                    assert!((got as f64 - want[at]).abs() <= limit, "{ty:?} {m}x{k} at {at}: {got} for {}, limit {limit:e}", want[at]);
                }
            }
        }
    }
}

/// Run also with FORJA_VULKAN_PACKED_MIB=1 to exercise the optional copy, its
/// reuse and its release. A matrix with a partial row tile uses the fused path. The long case
/// has no negative values: its partial sums grow the most, which the ones in F16 have to stand.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn quantized_tf32_repeated_weights() {
    use DType::*;
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(72);
    for dev in devices().into_iter().filter(|d| d.id().starts_with("gpu")) {
        if !dev.half_products(F16) {
            continue;
        }
        for (ty, k, n) in [(Q4K, 512, 64), (IQ2_S, 256, 32), (MXFP4, 96, 48), (Q6K, 256, 33), (Q8_0, 4096, 64)] {
            let some = |m: usize, rng: &mut Rng| {
                let x = Tensor::randn(&[m, k], rng, &cpu);
                if k == 4096 { x.abs() } else { x }
            };
            let base = some(n, &mut rng);
            let w = if ty.needs_importance() {
                base.quantize(ty, Some(&vec![1.0; k]))
            } else {
                base.to_dtype(ty)
            };
            let wide = exact(&w.to_dtype(F32)).transpose(-1, -2);
            let weights = w.to_device(&dev);
            for m in [128, 35, 16, 129, 256] {
                let x = some(m, &mut rng);
                let want = exact(&x).matmul(&wide);
                let size = exact(&x).abs().matmul(&wide.abs());
                let x = x.to_device(&dev);
                let (y, report) = with_tf32(&dev, || {
                    forja::profile::Profile::new(&dev).run(|| x.matmul_t(&weights)).unwrap()
                });
                let copies = report.kernels.iter().filter(|e| e.kernel.starts_with("packed_weights_")).count();
                if std::env::var("FORJA_VULKAN_PACKED_MIB").as_deref() == Ok("1") {
                    assert_eq!(copies, usize::from(m == 128 && n % 16 == 0), "{ty:?} on {}", dev.name());
                }
                check("repeated quantized product", &y, &want, &size, 2.5 * unit(F16), 0.0);
            }
        }
    }
}

/// A NaN spoils its row of the result and no other.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn quantized_weights_in_tf32_keep_nan() {
    let _alone = alone();
    let mut rng = Rng::new(32);
    for dev in devices().into_iter().filter(|d| d.id().starts_with("gpu")) {
        let w = Tensor::randn(&[20, 512], &mut rng, &dev).to_dtype(DType::Q2K);
        let mut x = Tensor::randn(&[24, 512], &mut rng, &dev).to_vec();
        x[3 * 512 + 100] = f32::NAN;
        let y = with_tf32(&dev, || {
            Tensor::from_vec(x, &[24, 512], &dev).matmul_t(&w).to_vec()
        });
        for (i, row) in y.chunks(20).enumerate() {
            assert!(
                row.iter().all(|v| v.is_nan() == (i == 3)),
                "row {i} on {}: {row:?}",
                dev.name()
            );
        }
    }
}

/// Infinities and NaN of the image reach the windows that hold them, as what they are, and no other: also
/// with an odd number of weights, where kernels that take them in pairs have one too many.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn infinities_stay_in_their_windows() {
    let _alone = alone();
    let (h, w, k) = (41, 38, 7);
    let mut image: Vec<f32> = (0..3 * h * w).map(|i| (i % 5) as f32 - 2.0).collect();
    image[3 * w + 4] = f32::INFINITY;
    image[2 * h * w + 30 * w + 20] = f32::NAN;
    for dev in devices()
        .into_iter()
        .filter(|d| d.half_products(DType::F16))
    {
        // Weights of 1 leave infinity as it is; a product of it with 0 would be NaN.
        let x = Tensor::from_vec(image.clone(), &[1, 3, h, w], &dev).to_dtype(DType::F16);
        let filters =
            Tensor::from_vec(vec![1.0; 24 * 3 * k * k], &[24, 3, k, k], &dev).to_dtype(DType::F16);
        let y = no_grad(|| x.conv(&filters, &ConvOptions::default()))
            .to_dtype(DType::F32)
            .to_vec();
        let (rows, columns) = (h - k + 1, w - k + 1);
        for (i, v) in y.iter().enumerate() {
            let (r, c) = (i / columns % rows, i % columns);
            let holds = |y: usize, x: usize| (r..r + k).contains(&y) && (c..c + k).contains(&x);
            let right = if holds(30, 20) {
                v.is_nan()
            } else if holds(3, 4) {
                *v == f32::INFINITY
            } else {
                v.is_finite()
            };
            assert!(right, "{v} at row {r}, column {c} on {dev:?}");
        }
    }
}

/// Convolutions of whole numbers, which come out whole: numbers of filters that change how a group
/// shares the work, channels that fill a tile or do not, one to three axes, and windows that hang over
/// the borders. With the kernels that ran, which must not have copied the windows where that is slower.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn windows_of_whole_numbers_are_exact() {
    let _alone = alone();
    let o = ConvOptions::default;
    // Channels and sizes of the image, filters, kernel, options, and whether TF32 takes the same way.
    let cases: [(&[usize], &[usize], ConvOptions, bool); 11] = [
        (
            &[2, 48, 41, 37],
            &[128, 3, 3],
            o().padding(&[1, 1]).stride(&[2, 1]),
            true,
        ),
        (
            &[1, 32, 64, 64],
            &[160, 3, 3],
            o().padding(&[2, 2]).dilation(&[2, 2]),
            true,
        ),
        (&[2, 16, 33, 50], &[257, 5, 3], o().padding(&[3, 0]), true),
        (
            &[3, 3, 40, 43],
            &[64, 7, 7],
            o().padding(&[3, 3]).stride(&[2, 2]),
            false,
        ),
        (&[1, 20, 30, 31], &[70, 3, 3], o().dilation(&[1, 3]), false),
        (&[1, 64, 17, 9], &[17, 1, 1], o(), false),
        (
            &[2, 48, 301],
            &[320, 3],
            o().padding(&[1]).stride(&[3]).dilation(&[2]),
            false,
        ),
        (
            &[1, 16, 9, 20, 21],
            &[96, 3, 3, 3],
            o().padding(&[1, 1, 1]),
            true,
        ),
        (&[1, 5, 1, 1], &[33, 1, 1], o().padding(&[4, 2]), false),
        (&[1, 16, 200, 3], &[40, 11, 2], o().padding(&[5, 1]), false),
        (&[1, 400, 40, 40], &[130, 3, 3], o().padding(&[1, 1]), true),
    ];
    let cpu = Device::cpu();
    for dev in devices()
        .into_iter()
        .filter(|d| d.half_products(DType::F16))
    {
        for (image, filters, o, wide) in &cases {
            let c = image[1];
            let whole = |shape: &[usize], step: usize, keep: usize| {
                let len = shape.iter().product::<usize>();
                // Sums stay under 2048, up to which `F16` holds every whole number.
                let v = (0..len).map(|i| {
                    if (i * step + i / 11).is_multiple_of(keep) {
                        (i * 7 % 5) as f32 - 2.0
                    } else {
                        0.0
                    }
                });
                Tensor::from_vec(v.collect(), shape, &cpu)
            };
            let taps = c * filters[1..].iter().product::<usize>();
            let x = whole(image, 5, 1);
            let kernel: Vec<usize> = [filters[0], c]
                .into_iter()
                .chain(filters[1..].iter().copied())
                .collect();
            let w = whole(&kernel, 3, taps.div_ceil(400));
            // The CPU may go through the transforms of Winograd, which round.
            let want: Vec<f32> = no_grad(|| x.conv(&w, o))
                .to_vec()
                .iter()
                .map(|v| v.round())
                .collect();
            let (x, w) = (x.to_device(&dev), w.to_device(&dev));
            for tf32 in [false, true] {
                let ty = if tf32 { DType::F32 } else { DType::F16 };
                let (x, w) = (x.to_dtype(ty), w.to_dtype(ty));
                if tf32 {
                    dev.set_tf32(true);
                }
                let run = || no_grad(|| x.conv(&w, o)).to_dtype(DType::F32).to_vec();
                let got = run();
                let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
                let takes = dev.tf32();
                dev.set_tf32(false);
                // The matrix units of AMD round what they add up, a driver may round TF32 as it scales, and the
                // transforms of Winograd round on every device, more so in plain `F32`, where a device does not take
                // TF32 or, without cuDNN or NVRTC, goes on as if nobody had asked. One behind a server does not tell its
                // kernels. An index that is wrong changes a sum by 1 or more.
                let discrete = dev.name().contains("NVIDIA");
                let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
                let winograd = names.iter().any(|n| n.starts_with("wino_"));
                let transforms = names.is_empty() || winograd;
                let plain = tf32 && (!takes || winograd);
                let most = if plain {
                    1e-3
                } else if tf32 || !discrete || transforms {
                    1e-4
                } else {
                    0.0
                };
                let wrong = got
                    .iter()
                    .zip(&want)
                    .find(|(g, w)| (*g - *w).abs() > most || g.is_nan());
                assert_eq!(
                    wrong, None,
                    "{image:?} by {filters:?} in {ty:?} on {dev:?} with {names:?}"
                );
                let far =
                    filters[1..].iter().product::<usize>() > 9 || o.dilation.iter().any(|&d| d > 1);
                // HIP copies them for rocBLAS where there are many filters, or leaves large ones to MIOpen.
                if dev.id().starts_with("hip") && !tf32 && filters[1..].iter().any(|&k| k > 1) {
                    let ways = ["implicit_windows", "windows_half", "MIOpen"];
                    assert!(
                        names.iter().any(|n| ways.iter().any(|w| n.starts_with(w))),
                        "{image:?} {ty:?} on {dev:?} ran {names:?}"
                    );
                }
                // OpenCL has no library of the vendor: windows go to the tensor cores from the image.
                let fits =
                    (32..=256).contains(&filters[0]) && c <= 256 && got.len() * taps >= 1 << 20;
                if dev.id().starts_with("opencl") && discrete && !tf32 && fits {
                    let way = |n: &&str| n.starts_with("units_windows");
                    assert!(
                        names.iter().any(way),
                        "{image:?} {ty:?} on {dev:?} ran {names:?}"
                    );
                }
                if dev.id().starts_with("gpu") && (!tf32 || *wide) && (far || discrete) {
                    assert!(
                        names
                            .iter()
                            .any(|n| ["implicit_", "flexible_"].iter().any(|w| n.starts_with(w))),
                        "{image:?} {ty:?} on {dev:?} ran {names:?}"
                    );
                }
            }
        }
    }
}

/// Where a product finds the values of a window: strides and dilations with a common divisor, which leave positions of the
/// image that nobody reads, numbers of channels that fill a tile and others that do not, results so small that the inner
/// axis is cut in parts, and an image that does not fit in the cache.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn windows_are_found_with_any_geometry() {
    let _alone = alone();
    let o = ConvOptions::default;
    let cases: [(&[usize], &[usize], ConvOptions); 11] = [
        (
            &[2, 48, 40, 38],
            &[128, 3, 3],
            o().padding(&[2, 2]).stride(&[2, 2]).dilation(&[2, 2]),
        ),
        (
            &[1, 64, 61, 60],
            &[96, 3, 5],
            o().padding(&[1, 3]).stride(&[4, 3]).dilation(&[2, 1]),
        ),
        (
            &[1, 96, 90, 31],
            &[64, 2, 3],
            o().stride(&[6, 1]).dilation(&[4, 3]),
        ),
        (
            &[1, 96, 92, 90],
            &[64, 3, 2],
            o().padding(&[3, 0]).stride(&[3, 6]).dilation(&[6, 9]),
        ),
        (&[3, 64, 65, 63], &[160, 1, 1], o().stride(&[2, 3])),
        (
            &[2, 32, 70, 66],
            &[64, 1, 1],
            o().padding(&[1, 2]).stride(&[2, 2]),
        ),
        (
            &[1, 256, 16, 16],
            &[200, 7, 7],
            o().padding(&[3, 3]).stride(&[2, 2]),
        ),
        (&[2, 40, 16, 16], &[64, 5, 5], o().padding(&[2, 2])),
        (
            &[2, 64, 12, 20, 21],
            &[96, 3, 1, 3],
            o().padding(&[1, 0, 1])
                .stride(&[2, 2, 2])
                .dilation(&[1, 1, 2]),
        ),
        (&[3, 48, 50, 64], &[70, 1, 1], o()),
        (&[1, 512, 128, 128], &[200, 1, 1], o()),
    ];
    let cpu = Device::cpu();
    for (image, filters, o) in &cases {
        let c = image[1];
        let taps = c * filters[1..].iter().product::<usize>();
        // Sums stay under 2048, up to which `F16` holds every whole number.
        let whole = |shape: &[usize], step: usize, keep: usize| {
            let v = (0..shape.iter().product()).map(|i: usize| {
                if (i * step + i / 11).is_multiple_of(keep) {
                    (i * 7 % 5) as f32 - 2.0
                } else {
                    0.0
                }
            });
            Tensor::from_vec(v.collect(), shape, &cpu)
        };
        let kernel: Vec<usize> = [filters[0], c]
            .into_iter()
            .chain(filters[1..].iter().copied())
            .collect();
        let (x, w) = (whole(image, 5, 1), whole(&kernel, 3, taps.div_ceil(400)));
        let want = no_grad(|| x.conv(&w, o)).round().to_vec();
        for dev in devices() {
            let (x, w) = (x.to_device(&dev), w.to_device(&dev));
            for ty in [DType::F16, DType::BF16, DType::F32] {
                // `BF16` holds the whole numbers up to 256 alone, but the operands are small and the sums in `F32`.
                let rough = |y: f32| {
                    if ty == DType::BF16 {
                        (y.abs() / 256.0).max(1e-3)
                    } else {
                        1e-3
                    }
                };
                let (x, w) = (x.to_dtype(ty), w.to_dtype(ty));
                let got = with_tf32_or_not(&dev, ty == DType::F32, || {
                    no_grad(|| x.conv(&w, o)).to_dtype(DType::F32).to_vec()
                });
                let wrong = got
                    .iter()
                    .zip(&want)
                    .position(|(g, w)| g.is_nan() || (g - w).abs() > rough(*w));
                let at = wrong.map(|i| (i, got[i], want[i]));
                assert_eq!(
                    at,
                    None,
                    "{image:?} by {filters:?} in {ty:?} on {}",
                    dev.name()
                );
            }
        }
    }
}

/// The last wave spans the end of an odd volume. Keep the sums small enough for BF16.
#[test]
fn half_volume_windows() {
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(27);
    let mut whole = |s: &[usize]| Tensor::randn(s, &mut rng, &cpu).round().clamp(-1., 1.);
    let x = whole(&[2, 64, 5, 13, 29]);
    let w = whole(&[64, 64, 3, 3, 3]);
    let opts = ConvOptions::default().padding(&[1, 1, 1]);
    let want = no_grad(|| x.conv(&w, &opts)).round();
    for dev in devices()
        .into_iter()
        .filter(|d| d.id().starts_with("hip:") || d.id().starts_with("gpu:"))
    {
        for ty in HALVES {
            // On Vulkan only `F16` reads the image by pixels.
            let vulkan = dev.id().starts_with("gpu:");
            if vulkan && ty == DType::BF16 {
                continue;
            }
            let way = if vulkan {
                "implicit_pixels"
            } else {
                "wave_windows"
            };
            let (a, b) = (
                x.to_device(&dev).to_dtype(ty),
                w.to_device(&dev).to_dtype(ty),
            );
            let (y, report) = forja::profile::Profile::new(&dev)
                .run(|| no_grad(|| a.conv(&b, &opts)))
                .unwrap();
            let wave = report.kernels.iter().any(|k| k.kernel.starts_with(way));
            if dev.name().contains("880M") && dev.half_products(ty) {
                assert!(wave, "{report}");
            }
            if wave {
                let expected = want.to_dtype(ty).to_vec();
                assert_eq!(y.shape(), want.shape());
                let got = y.to_vec();
                // WMMA rounds during accumulation: cancellation leaves up to 6.56e-6
                // on the 880M. Every nonzero integer must still match exactly.
                let wrong = got.iter().zip(&expected).find(|&(&g, &w)| {
                    if w == 0.0 {
                        g.is_nan() || g.abs() > 1e-5
                    } else {
                        g != w
                    }
                });
                assert_eq!(wrong, None, "{ty:?} on {dev:?}");
            }
        }
    }
}

/// The steps of large recurrent layers in TF32 keep three digits of each sequence, whatever the size of its first state.
#[test]
fn recurrent_steps_in_tf32() {
    use forja::nn::{Gru, Lstm, Param, Rnn};
    let _turn = alone();
    let (cpu, n) = (Device::cpu(), 256);
    for dev in devices() {
        let mut most = 0.0f32;
        // Beyond what `F16` holds, with weights that bring the sums back to what the gates tell apart.
        for (gates, large) in [(1, 1.0), (3, 1.0), (4, 1.0), (1, 1e6), (3, 1e6), (4, 1e6)] {
            for (batch, both) in [(1, false), (5, true), (18, false)] {
                let dirs = 1 + both as usize;
                let run = |d: &Device| {
                    let rng = &mut Rng::new(5);
                    let mut normal = |shape: &[usize], size: f32| {
                        (Tensor::randn(shape, rng, &cpu) * size).to_device(d)
                    };
                    let x = normal(&[batch, 6, 32], 1.0);
                    let sizes: Vec<f32> = (0..batch)
                        .map(|b| [1.0, 1e-2, 1e-4][b % 3] * large)
                        .collect();
                    let h = &normal(&[dirs, batch, n], 1.0)
                        * &Tensor::from_vec(sizes, &[1, batch, 1], d);
                    let c = normal(&[dirs, batch, n], 1.0);
                    let mut set = |own: &mut Vec<[Param; 4]>| {
                        for layer in own {
                            for (i, w) in layer.iter_mut().enumerate() {
                                let shape = w.get().shape().to_vec();
                                *w = Param::new(&normal(
                                    &shape,
                                    if i == 1 { 0.0625 / large } else { 0.0625 },
                                ));
                            }
                        }
                    };
                    let rng = &mut Rng::new(1);
                    no_grad(|| match gates {
                        1 => {
                            let mut m = Rnn::new(32, n, 1, both, rng, d);
                            set(&mut m.weights);
                            m.run(&x, Some(&h)).0
                        }
                        3 => {
                            let mut m = Gru::new(32, n, 1, both, rng, d);
                            set(&mut m.weights);
                            m.run(&x, Some(&h)).0
                        }
                        _ => {
                            let mut m = Lstm::new(32, n, 1, both, rng, d);
                            set(&mut m.weights);
                            m.run_from(&x, Some((&h, &c))).0
                        }
                    })
                };
                let want = run(&cpu).to_vec();
                let y = with_tf32(&dev, || run(&dev)).to_vec();
                let row = want.len() / batch;
                for (b, (y, want)) in y.chunks(row).zip(want.chunks(row)).enumerate() {
                    let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    assert!(y.iter().all(|v| v.is_finite()));
                    let off = y
                        .iter()
                        .zip(want)
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
                        / size;
                    let name = dev.name();
                    assert!(
                        off <= 2e-3,
                        "{gates} gates, {batch} x {dirs}, size {large}, sequence {b} on {name}: {off}"
                    );
                    most = most.max(off);
                }
            }
        }
        // Results rounded to 11 bits give the matrix units away. A device behind a server has no TF32.
        let (name, can) = (dev.name(), dev.set_tf32(true));
        dev.set_tf32(false);
        let units = can && name.contains("NVIDIA");
        assert!(!units || most > 2e-5, "{name} took another way: {most}");
    }
}

/// Large convolutions, which the library of the vendor computes where there is one, by transforms in some
/// shapes: every value near the exact one, measured by the magnitudes it adds up.
#[test]
fn large_half_convolutions_keep_their_digits() {
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(31);
    let o = ConvOptions::default;
    let cases: [(&[usize], &[usize], ConvOptions); 8] = [
        (&[1, 256, 64, 64], &[256, 256, 3, 3], o().padding(&[1, 1])),
        (&[3, 128, 30, 48], &[304, 128, 3, 3], o().padding(&[1, 1])),
        (
            &[2, 128, 64, 61],
            &[256, 128, 3, 3],
            o().padding(&[2, 2]).dilation(&[2, 2]),
        ),
        (&[2, 128, 65, 63], &[256, 128, 3, 3], o().padding(&[1, 1])),
        (&[1, 256, 64, 64], &[256, 256, 3, 3], o()),
        (
            &[8, 3, 224, 223],
            &[64, 3, 7, 7],
            o().padding(&[3, 3]).stride(&[2, 2]),
        ),
        (&[4, 192, 56, 57], &[320, 192, 1, 1], o()),
        (
            &[2, 192, 63, 64],
            &[256, 192, 3, 3],
            o().padding(&[1, 1]).stride(&[2, 2]),
        ),
    ];
    for (image, kernel, o) in &cases {
        let x = &Tensor::randn(image, &mut rng, &cpu) * 0.1;
        let w = &Tensor::randn(kernel, &mut rng, &cpu) * 0.1;
        for ty in HALVES {
            let (x, w) = (x.to_dtype(ty), w.to_dtype(ty));
            let (ex, ew) = (exact(&x), exact(&w));
            let (want, size) = no_grad(|| (ex.conv(&ew, o), ex.abs().conv(&ew.abs(), o)));
            for dev in devices().into_iter().filter(|d| d.half_products(ty)) {
                let (x, w) = (x.to_device(&dev), w.to_device(&dev));
                // Asking for TF32 lets MIOpen round `F16` inside its transforms, and Vulkan do so itself. The products of
                // rocBLAS and cuBLAS that [`sums`] allows more to are not used here.
                for rough in [false, true] {
                    let hip = dev.name().contains("(HIP)");
                    let vulkan = dev.id().starts_with("gpu");
                    if rough && !hip && !vulkan {
                        continue;
                    }
                    dev.set_tf32(rough);
                    let (y, report) = forja::profile::Profile::new(&dev)
                        .run(|| no_grad(|| x.conv(&w, o)))
                        .unwrap();
                    dev.set_tf32(false);
                    let names: Vec<&str> =
                        report.kernels.iter().map(|k| k.kernel.as_str()).collect();
                    let what = format!(
                        "{image:?} by {kernel:?} in {ty:?} on {} with {names:?}",
                        dev.name()
                    );
                    // The only way to compute less than the convolution as it is written; it is a rough one.
                    let few = names.iter().any(|n| n.starts_with("rough_image"));
                    assert!(rough || !few, "{what}");
                    let units = ["NVIDIA", "Radeon"].iter().any(|n| dev.name().contains(n));
                    if rough
                        && vulkan
                        && units
                        && image[2..] == [64, 64]
                        && o.padding == [(1, 1), (1, 1)]
                    {
                        assert!(
                            few || ty == DType::F16 && dev.name().contains("Radeon"),
                            "{what}"
                        );
                    }
                    let sums = if rough && (ty == DType::F16 || few) {
                        3.0 * unit(DType::F16)
                    } else {
                        4e-6
                    };
                    check(&what, &y, &want, &size, sums, unit(ty));
                    // A training that resumes needs the same bits, whatever engine the library chose.
                    let bits = y.to_dtype(DType::F32).to_vec();
                    for _ in 0..if hip { 20 } else { 1 } {
                        let again = no_grad(|| x.conv(&w, o)).to_dtype(DType::F32).to_vec();
                        assert!(rough || bits == again, "other bits: {what}");
                    }
                }
            }
        }
    }
}

/// The CPU has instructions for `BF16`, and a small result from a long inner axis is shared out along that axis.
/// Whole numbers come out exact, and an infinity stays in its row or its windows.
#[test]
#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn cpu_products_in_brain_floats_and_along_the_inner_axis() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(41);
    let mut whole = |s: &[usize]| Tensor::randn(s, &mut rng, &cpu).round().clamp(-1.0, 1.0);
    let native = is_x86_feature_detected!("avx512bf16");
    let run = |f: &dyn Fn() -> Tensor| {
        let (y, report) = forja::profile::Profile::new(&cpu)
            .run(|| no_grad(f))
            .unwrap();
        (
            y,
            report
                .kernels
                .iter()
                .map(|k| k.kernel.clone())
                .collect::<Vec<_>>(),
        )
    };
    for [m, k, n] in [[57, 1031, 65], [28, 700, 33], [113, 16, 300]] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let a = whole(&if ta { [k, m] } else { [m, k] });
            let b = whole(&if tb { [n, k] } else { [k, n] });
            let want = a
                .to_dtype(DType::F64)
                .matmul_transposed(&b.to_dtype(DType::F64), ta, tb);
            let (a, b) = (a.to_dtype(DType::BF16), b.to_dtype(DType::BF16));
            let (y, names) = run(&|| a.matmul_transposed(&b, ta, tb));
            let what = format!("{m}x{k}x{n} {ta} {tb} with {names:?}");
            assert_eq!(names.iter().any(|n| n == "matmul_half"), native, "{what}");
            assert_eq!(y.to_vec(), want.to_dtype(DType::BF16).to_vec(), "{what}");
        }
    }
    // One infinity and one NaN: only their rows change.
    let (a, b) = (whole(&[60, 301]), whole(&[301, 64]));
    let mut v = a.to_vec();
    (v[7 * 301 + 300], v[59 * 301]) = (f32::INFINITY, f32::NAN);
    let b = b.abs() + 1.0;
    let half = |t: &Tensor| t.to_dtype(DType::BF16);
    let y = half(&Tensor::from_vec(v, &[60, 301], &cpu))
        .matmul(&half(&b))
        .to_vec();
    let want = half(&a).matmul(&half(&b)).to_vec();
    for (i, (y, w)) in y.iter().zip(&want).enumerate() {
        match i / 64 {
            7 => assert_eq!(*y, f32::INFINITY, "at {i}"),
            59 => assert!(y.is_nan(), "at {i}"),
            _ => assert_eq!(y, w, "at {i}"),
        }
    }
    let o = ConvOptions::default;
    for (image, filters, o) in [
        (
            &[2, 33, 40, 37][..],
            &[70, 33, 3, 3][..],
            o().padding(&[1, 1]),
        ),
        (&[1, 64, 31, 95], &[29, 64, 1, 1], o()),
        (
            &[1, 20, 50, 70],
            &[31, 20, 5, 4],
            o().padding(&[4, 2]).dilation(&[2, 3]),
        ),
        (&[3, 65, 801], &[90, 65, 5], o().padding(&[2])),
    ] {
        let (x, w) = (whole(image), whole(filters));
        let want = no_grad(|| x.to_dtype(DType::F64).conv(&w.to_dtype(DType::F64), &o));
        let (x, w) = (half(&x), half(&w));
        let (y, names) = run(&|| x.conv(&w, &o));
        assert_eq!(
            names.iter().any(|n| n == "conv"),
            native,
            "{image:?} by {filters:?} with {names:?}"
        );
        assert_eq!(y.shape(), want.shape());
        assert_eq!(
            y.to_vec(),
            want.to_dtype(DType::BF16).to_vec(),
            "{image:?} by {filters:?}"
        );
    }
    for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
        let k = 20011;
        let a = whole(&if ta { [k, 19] } else { [19, k] });
        let b = whole(&if tb { [35, k] } else { [k, 35] });
        let y = a.matmul_transposed(&b, ta, tb).to_vec();
        let (a, b) = (a.to_dtype(DType::F64), b.to_dtype(DType::F64));
        assert_eq!(
            y,
            a.matmul_transposed(&b, ta, tb)
                .to_dtype(DType::F32)
                .to_vec(),
            "{ta} {tb}"
        );
    }
}

/// Products and convolutions on the matrix units of Vulkan that go by strips, several to a batch, with their operands
/// read four values at a time. Whole numbers show any value taken from another place.
#[test]
fn strips_on_matrix_units_keep_their_places() {
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(43);
    let mut whole = |s: &[usize]| Tensor::randn(s, &mut rng, &cpu).round().clamp(-1.0, 1.0);
    let (a, b) = (whole(&[2, 144, 1040]), whole(&[2, 1040, 1200]));
    let product = a.matmul(&b);
    let (x, w) = (whole(&[3, 256, 60, 64]), whole(&[80, 256, 1, 1]));
    let points = no_grad(|| x.conv(&w, &ConvOptions::default()));
    for dev in devices().into_iter().filter(|d| d.id().starts_with("gpu:")) {
        let near = |got: &Tensor, want: &Tensor, what: &str| {
            let (got, want) = (got.to_dtype(DType::F32).to_vec(), want.to_vec());
            assert_eq!(got.len(), want.len());
            // The units of a Radeon round where a sum comes to 0.
            let off = got
                .iter()
                .zip(&want)
                .position(|(g, w)| g.is_nan() || (g - w).abs() > 1e-4);
            assert!(off.is_none(), "{what} on {}: element {off:?}", dev.name());
        };
        for ty in HALVES.into_iter().filter(|&ty| dev.half_products(ty)) {
            for (ta, tb) in [(false, false), (true, true)] {
                let turn =
                    |t: &Tensor, turn: bool| if turn { t.transpose(1, 2) } else { t.clone() };
                let (a, b) = (
                    turn(&a, ta).to_dtype(ty).to_device(&dev),
                    turn(&b, tb).to_dtype(ty).to_device(&dev),
                );
                let run = || no_grad(|| a.matmul_transposed(&b, ta, tb));
                let (y, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
                let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
                near(
                    &y,
                    &product.to_dtype(ty).to_dtype(DType::F32),
                    &format!("{ty:?} {ta} {tb} {names:?}"),
                );
                if ty == DType::BF16 && !names.iter().any(|n| n.starts_with("flexible_BF16")) {
                    for way in ["units_scale_fours", "units_tiles_fours"] {
                        assert!(
                            names.iter().any(|n| n.starts_with(way)),
                            "{names:?} on {}",
                            dev.name()
                        );
                    }
                }
            }
        }
        if dev.half_products(DType::F16) {
            let half = |t: &Tensor| t.to_dtype(DType::F16).to_device(&dev);
            let (x, w) = (half(&x), half(&w));
            let run = || no_grad(|| x.conv(&w, &ConvOptions::default()));
            let (y, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
            let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
            near(&y, &points, &format!("{names:?}"));
            assert!(
                names
                    .iter()
                    .any(|n| n.starts_with("implicit_") || n.starts_with("flexible_")),
                "{names:?} on {}",
                dev.name()
            );
        }
    }
}

/// Few channels by large kernels, as the first layer of a network of images has them. An infinity and a NaN stay in
/// the windows that hold them, also where the values of a window are padded with zeros.
#[test]
fn few_channels_by_large_kernels() {
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(47);
    let o = ConvOptions::default;
    let cases: [(&[usize], &[usize], ConvOptions); 6] = [
        (
            &[3, 3, 130, 128],
            &[64, 3, 7, 7],
            o().padding(&[3, 3]).stride(&[2, 2]),
        ),
        (&[2, 3, 100, 96], &[70, 3, 5, 5], o().padding(&[2, 2])),
        (
            &[2, 1, 120, 95],
            &[48, 1, 9, 13],
            o().padding(&[4, 6]).stride(&[1, 1]),
        ),
        (
            &[1, 4, 90, 100],
            &[80, 4, 4, 4],
            o().padding(&[3, 0]).dilation(&[2, 1]),
        ),
        (
            &[1, 2, 140, 131],
            &[96, 2, 3, 7],
            o().padding(&[1, 6]).dilation(&[1, 2]),
        ),
        (
            &[2, 3, 9, 50, 64],
            &[33, 3, 3, 5, 5],
            o().padding(&[1, 2, 2]),
        ),
    ];
    for (image, kernel, o) in &cases {
        let x = Tensor::randn(image, &mut rng, &cpu)
            .round()
            .clamp(-1.0, 1.0);
        // No zeros in the filters: an infinity by zero would be NaN.
        let w = Tensor::randn(kernel, &mut rng, &cpu).to_vec();
        let w: Vec<f32> = w
            .iter()
            .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let w = Tensor::from_vec(w, kernel, &cpu);
        let mut v = x.to_vec();
        let count = v.len();
        (v[count / 3], v[count - 1]) = (f32::INFINITY, f32::NAN);
        let marked = Tensor::from_vec(v, image, &cpu);
        for x in [&x, &marked] {
            let want = no_grad(|| x.to_dtype(DType::F64).conv(&w.to_dtype(DType::F64), o))
                .to_dtype(DType::F32)
                .to_vec();
            for dev in devices()
                .into_iter()
                .filter(|d| d.half_products(DType::F16))
            {
                let half = |t: &Tensor| t.to_dtype(DType::F16).to_device(&dev);
                let (x, w) = (half(x), half(&w));
                let (y, report) = forja::profile::Profile::new(&dev)
                    .run(|| no_grad(|| x.conv(&w, o)))
                    .unwrap();
                let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
                let y = y.to_dtype(DType::F32).to_vec();
                assert_eq!(y.len(), want.len());
                let same =
                    |g: f32, w: f32| g == w || g.is_nan() && w.is_nan() || (g - w).abs() <= 1e-4;
                let off = y.iter().zip(&want).position(|(g, w)| !same(*g, *w));
                let at = off.map(|i| (i, y[i], want[i]));
                assert!(
                    off.is_none(),
                    "{image:?} by {kernel:?} on {} with {names:?}: {at:?}",
                    dev.name()
                );
                // With the channels of a position apart, most of what the tensor cores multiply would be zeros.
                if dev.id().starts_with("opencl") && dev.name().contains("NVIDIA") && kernel[1] == 3
                {
                    assert!(
                        names.iter().any(|n| n.ends_with("_lines")),
                        "{image:?} by {kernel:?} ran {names:?}"
                    );
                }
            }
        }
    }
}

/// A small result from a long inner axis has a kernel of its own, and a large second matrix is read where it is. Whole
/// numbers show any value taken from another place, and an infinity and a NaN stay in their rows.
#[test]
fn long_axes_and_large_second_matrices() {
    let _alone = alone();
    let cpu = Device::cpu();
    let mut rng = Rng::new(53);
    let mut whole = |s: &[usize]| Tensor::randn(s, &mut rng, &cpu).round().clamp(-1.0, 1.0);
    let ways = [(false, false), (false, true), (true, false), (true, true)];
    for [m, k, n] in [
        [32, 65536, 32],
        [4, 4096, 28],
        [20, 6008, 12],
        [32, 4104, 8],
    ] {
        let mut v = whole(&[m, k]).to_vec();
        (v[k - 1], v[(m - 1) * k + k / 3]) = (f32::INFINITY, f32::NAN);
        // No zeros in the other matrix: an infinity by zero would be NaN.
        let b: Vec<f32> = whole(&[k, n])
            .to_vec()
            .iter()
            .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let (a, b) = (
            Tensor::from_vec(v, &[m, k], &cpu),
            Tensor::from_vec(b, &[k, n], &cpu),
        );
        let want = a
            .to_dtype(DType::F64)
            .matmul(&b.to_dtype(DType::F64))
            .to_dtype(DType::F32)
            .to_vec();
        for (ta, tb) in ways {
            let turn = |t: &Tensor, turn: bool| if turn { t.transpose(0, 1) } else { t.clone() };
            for dev in devices() {
                let (a, b) = (turn(&a, ta).to_device(&dev), turn(&b, tb).to_device(&dev));
                let run = || no_grad(|| a.matmul_transposed(&b, ta, tb));
                let (y, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
                let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
                let y = y.to_vec();
                let off = y
                    .iter()
                    .zip(&want)
                    .position(|(g, w)| !(g == w || g.is_nan() && w.is_nan()));
                let at = off.map(|i| (i, y[i], want[i]));
                assert!(
                    off.is_none(),
                    "{m}x{k}x{n} {ta} {tb} on {} with {names:?}: {at:?}",
                    dev.name()
                );
                let card = ["NVIDIA", "AMD"].iter().any(|v| dev.name().contains(v));
                // An integrated GPU, which are those that OpenCL calls `gfx` here, is slower with it from 2^21 values on.
                let slower = dev.name().starts_with("gfx") && (m + n) * k > 1 << 21;
                if dev.id().starts_with("opencl") && !slower || dev.id().starts_with("gpu") && card {
                    assert!(
                        names.iter().any(|n| n.starts_with("long_product")),
                        "{m}x{k}x{n} {ta} {tb} ran {names:?}"
                    );
                }
            }
        }
    }
    let (a, b) = (whole(&[2, 40, 1040]), whole(&[2, 1040, 8208]));
    let want = a.matmul(&b).to_vec();
    let (x, w) = (whole(&[2, 256, 21, 50]), whole(&[160, 256, 3, 3]));
    let image = no_grad(|| x.conv(&w, &ConvOptions::default()))
        .round()
        .to_vec();
    for dev in devices()
        .into_iter()
        .filter(|d| d.half_products(DType::F16))
    {
        let half = |t: &Tensor| t.to_dtype(DType::F16).to_device(&dev);
        let (a, b, x, w) = (half(&a), half(&b), half(&x), half(&w));
        let ran = |f: &dyn Fn() -> Tensor| {
            let (y, report) = forja::profile::Profile::new(&dev)
                .run(|| no_grad(f))
                .unwrap();
            (
                y.to_dtype(DType::F32).to_vec(),
                report
                    .kernels
                    .iter()
                    .map(|k| k.kernel.clone())
                    .collect::<Vec<_>>(),
            )
        };
        // The units of a Radeon round where a sum comes to 0, and so do the transforms of Winograd.
        let near = |got: &[f32], want: &[f32]| {
            got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1e-3)
        };
        let (y, names) = ran(&|| a.matmul(&b));
        assert!(
            near(&y, &want),
            "large second matrix on {} with {names:?}",
            dev.name()
        );
        let (y, names) = ran(&|| x.conv(&w, &ConvOptions::default()));
        assert!(
            near(&y, &image),
            "convolution on {} with {names:?}",
            dev.name()
        );
        if dev.id().starts_with("gpu") && dev.name().contains("NVIDIA") {
            assert!(
                names.iter().any(|n| n.starts_with("implicit_pixels_5_2")),
                "{names:?}"
            );
        }
    }
}

/// A single term in every sum, so that the result is that number rounded once to the type of the operands: to the nearest
/// one and to the even one of two, also where it becomes infinite or subnormal.
#[test]
fn products_round_once() {
    let _alone = alone();
    let (cpu, rng) = (Device::cpu(), &mut Rng::new(77));
    for (m, n) in [(192, 256), (150, 203)] {
        for ty in HALVES {
            // Numbers of every size: 2^-12 to 2^12 of the first matrix by 2^-10 to 2^4 of the second.
            let spread = |shape: &[usize], low: f32, high: f32, rng: &mut Rng| {
                let size = Tensor::uniform(shape, low, high, rng, &cpu).to_vec();
                let v = Tensor::uniform(shape, -2.0, 2.0, rng, &cpu).to_vec();
                let v = v.iter().zip(size).map(|(v, s)| v * s.round().exp2());
                Tensor::from_vec(v.collect(), shape, &cpu).to_dtype(ty)
            };
            let a = spread(&[m, n], -12.0, 12.0, rng);
            let d = spread(&[n], -10.0, 4.0, rng).to_dtype(DType::F32).to_vec();
            let mut diagonal = vec![0.0; n * n];
            (0..n).for_each(|j| diagonal[j * n + j] = d[j]);
            let b = Tensor::from_vec(diagonal, &[n, n], &cpu).to_dtype(ty);
            let one_by_one: Vec<f32> = (a.to_dtype(DType::F32).to_vec().iter().enumerate())
                .map(|(i, x)| x * d[i % n])
                .collect();
            let want = Tensor::from_vec(one_by_one, &[m, n], &cpu).to_dtype(ty);
            let want = want.to_dtype(DType::F32).to_vec();
            assert_eq!(want.iter().any(|v| v.is_infinite()), ty == DType::F16);
            for dev in devices()
                .into_iter()
                .filter(|d| d.name().contains("NVIDIA") && d.half_products(ty))
            {
                let got = a.to_device(&dev).matmul(&b.to_device(&dev));
                assert_eq!(got.dtype(), ty);
                let got = got.to_dtype(DType::F32).to_vec();
                let wrong = got.iter().zip(&want).position(|(g, w)| g != w);
                assert!(
                    wrong.is_none(),
                    "{ty:?} {m}x{n} on {}: {:?} for {:?}",
                    dev.name(),
                    wrong.map(|i| got[i]),
                    wrong.map(|i| want[i])
                );
            }
        }
    }
}

/// Convolutions in both types whose lines, filters and channels do not fill the tiles of a group.
#[test]
fn windows_that_do_not_fill_a_tile() {
    let _alone = alone();
    let cpu = Device::cpu();
    let o = ConvOptions::default;
    let cases: [(&[usize], &[usize], ConvOptions); 7] = [
        (&[2, 48, 60, 61], &[121, 3, 3], o().padding(&[1, 1])),
        (&[1, 80, 40, 123], &[250, 3, 3], o()),
        (
            &[2, 64, 63, 57],
            &[64, 3, 3],
            o().padding(&[1, 2]).stride(&[2, 2]),
        ),
        (
            &[1, 32, 50, 66],
            &[190, 5, 3],
            o().padding(&[2, 2]).dilation(&[1, 2]),
        ),
        (
            &[2, 16, 11, 21, 58],
            &[64, 3, 1, 3],
            o().padding(&[1, 0, 1]),
        ),
        (&[3, 96, 801], &[128, 5], o().padding(&[2])),
        (&[2, 37, 61, 47], &[129, 1, 1], o()),
    ];
    for (image, filters, o) in &cases {
        let whole = |shape: &[usize], step: usize, keep: usize| {
            let v = (0..shape.iter().product::<usize>()).map(|i| {
                let here = (i * step + i / 11).is_multiple_of(keep);
                if here { (i * 7 % 5) as f32 - 2.0 } else { 0.0 }
            });
            Tensor::from_vec(v.collect(), shape, &cpu)
        };
        let kernel = [&[filters[0], image[1]], &filters[1..]].concat();
        let taps: usize = kernel[1..].iter().product();
        let x = whole(image, 5, 1);
        for ty in HALVES {
            // `BF16` holds the whole numbers up to 256.
            let w = whole(
                &kernel,
                3,
                taps.div_ceil(if ty == DType::F16 { 400 } else { 60 }),
            );
            let want = no_grad(|| x.conv(&w, o)).to_vec();
            for dev in devices().into_iter().filter(|d| d.half_products(ty)) {
                let to = |t: &Tensor| t.to_dtype(ty).to_device(&dev);
                let got = no_grad(|| to(&x).conv(&to(&w), o));
                assert_eq!(got.dtype(), ty);
                let got = got.to_dtype(DType::F32).to_vec();
                assert_eq!(got.len(), want.len());
                // Some ways round, but an index that is wrong changes a sum by 1 or more.
                let wrong = got
                    .iter()
                    .zip(&want)
                    .position(|(g, w)| (g - w).abs() > 0.02 || g.is_nan());
                assert_eq!(
                    wrong,
                    None,
                    "{image:?} by {filters:?} in {ty:?} on {}",
                    dev.name()
                );
            }
        }
    }
}
