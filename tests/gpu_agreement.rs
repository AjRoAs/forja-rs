//! Fused GPU operations against the CPU, at sizes that span several tiles and groups.

use forja::nn::{self, Module};
use forja::{
    ConvOptions, Coordinates, DType, Device, GridMode, GridPadding, Interpolation, Nearest, PoolOptions, Resize, Rng, RoiAlign, Status,
    Tensor, no_grad,
};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
}

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0 limits a run to some devices, which must then exist.
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => Device::list()
            .into_iter()
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    ids.iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap())
        .collect()
}

/// Largest difference relative to the largest value of `want`.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max);
    worst / scale
}

/// Inner axes longer than one table of offsets (256) and not a multiple of the tile depth, rows
/// that end inside a tile, strides and padding; with gradients.
#[test]
fn convolutions_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(11);
    let cases = [
        ([3, 30, 37, 29], [7, 30, 3, 3], 1, 1),
        ([2, 5, 41, 33], [70, 5, 4, 2], 2, 0),
        ([1, 3, 20, 20], [130, 3, 5, 5], 3, 2),
        // Even and odd sizes at stride 2, where the input gradient takes a product per parity.
        ([2, 6, 22, 21], [9, 6, 3, 3], 2, 1),
        ([2, 6, 9, 17], [5, 6, 1, 4], 2, 2),
        // Pixels in no window: the kernel is shorter than the stride, or windows end early.
        ([2, 4, 11, 12], [5, 4, 1, 1], 2, 0),
        ([1, 4, 12, 12], [5, 4, 3, 3], 2, 0),
        // More padding than the kernel reaches.
        ([2, 3, 7, 6], [4, 3, 2, 2], 1, 3),
        ([2, 3, 7, 6], [4, 3, 2, 3], 2, 4),
    ];
    for (xs, ws, stride, padding) in cases {
        let x = Tensor::randn(&xs, &mut rng, &cpu);
        let w = Tensor::randn(&ws, &mut rng, &cpu);
        let run = |d: &Device| {
            let (x, w) = (
                x.to_device(d).requires_grad(),
                w.to_device(d).requires_grad(),
            );
            let y = x.conv2d(&w, stride, padding);
            let r = Tensor::randn(y.shape(), &mut Rng::new(12), d);
            let grads = (&y * &r).sum().backward();
            [
                y.to_vec(),
                grads.get(&x).unwrap().to_vec(),
                grads.get(&w).unwrap().to_vec(),
            ]
        };
        let want = run(&cpu);
        for dev in devices() {
            for (i, (g, w)) in run(&dev).iter().zip(&want).enumerate() {
                let e = error(g, w);
                assert!(
                    e < 1e-5,
                    "{xs:?} * {ws:?}, result {i} on {dev:?}: error {e}"
                );
            }
        }
    }
}

/// 3x3 convolutions with enough channels for the Winograd path of CUDA, HIP and OpenCL: sides that
/// are no multiple of its tiles of 4, padding above 2, which the gradient of the image undoes with a
/// negative one, several images, and an image that goes in parts.
#[test]
fn winograd_convolutions_agree_with_the_cpu() {
    let mut rng = Rng::new(23);
    let cases = [
        ([1, 64, 9, 10], 50, 1),
        ([2, 50, 37, 30], 70, 0),
        ([3, 49, 34, 35], 48, 1),
        ([2, 48, 33, 40], 53, 2),
        ([2, 52, 31, 33], 60, 4),
        ([1, 64, 130, 127], 64, 1),
        // So few tiles that WGSL halves the workgroups of the product.
        ([2, 67, 14, 13], 75, 1),
    ];
    for (xs, out, padding) in cases {
        let x = Tensor::randn(&xs, &mut rng, &Device::cpu());
        let w = Tensor::randn(&[out, xs[1], 3, 3], &mut rng, &Device::cpu());
        compare(&format!("{xs:?} to {out}, padding {padding}"), 1e-5, |d| {
            let [x, w] = [&x, &w].map(|t| t.to_device(d).requires_grad());
            with_gradients(x.conv2d(&w, 1, padding), &[&x, &w])
        });
    }
}

/// The method of Winograd inside of groups, on Vulkan: kernels of 3 to 7 taps a side, channels and filters that fill
/// neither a vector nor a round, results that end inside a tile, and padding that the gradient of the image undoes with
/// more or with less than it had. In some, only the way forward goes there.
#[test]
fn convolutions_inside_a_group_agree_with_the_cpu() {
    let mut rng = Rng::new(29);
    let cases = [
        ([2, 64, 41, 39], [64, 5, 5], [2, 2]),
        ([1, 50, 70, 67], [35, 5, 5], [0, 4]),
        ([3, 9, 37, 40], [21, 5, 5], [6, 1]),
        ([2, 18, 45, 51], [22, 3, 3], [1, 1]),
        ([2, 61, 33, 47], [49, 3, 3], [0, 3]),
        // Windows of another size than the pixels, about as many as the fewest that go there.
        ([2, 16, 34, 34], [16, 3, 5], [0, 0]),
        ([2, 16, 66, 66], [16, 3, 5], [0, 0]),
        ([2, 16, 64, 64], [16, 3, 5], [1, 2]),
        ([1, 30, 64, 66], [90, 4, 6], [3, 0]),
        ([2, 20, 64, 53], [33, 7, 7], [3, 3]),
        ([4, 32, 40, 45], [32, 7, 3], [2, 1]),
        ([1, 66, 129, 130], [70, 6, 5], [2, 2]),
    ];
    for (xs, [out, kh, kw], padding) in cases {
        let x = Tensor::randn(&xs, &mut rng, &Device::cpu());
        let w = Tensor::randn(&[out, xs[1], kh, kw], &mut rng, &Device::cpu());
        compare(&format!("{xs:?} to {out}, {kh}x{kw}, padding {padding:?}"), 1e-5, |d| {
            let [x, w] = [&x, &w].map(|t| t.to_device(d).requires_grad());
            with_gradients(x.conv(&w, &ConvOptions::default().padding(&padding)), &[&x, &w])
        });
    }
}

/// Which kernels run, since the slow ways give the same values: large 3x3 convolutions and both of
/// their gradients by Winograd, and nothing that copies the windows. With many channels and few
/// pixels, the direct product of a discrete GPU is cut, which takes a sum.
/// Sequences, transforms and attention in as few launches as there can be: with a launch for each step or pass, or with the
/// scores in memory, they took from 1.6 to 6 times as long.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn sequences_take_few_launches() {
    // On the cards of NVIDIA, and on Radeons through Vulkan and HIP.
    let nvidia = |d: &Device| ["cuda:", "opencl:", "gpu:"].iter().any(|k| d.id().starts_with(k)) && d.name().contains("NVIDIA");
    let radeon = |d: &Device| ["hip:", "gpu:"].iter().any(|k| d.id().starts_with(k)) && d.name().contains("Radeon");
    // Not measured through DX12, which computes step by step.
    for dev in devices().into_iter().filter(|d| (nvidia(d) || radeon(d)) && !d.name().contains("(Dx12)")) {
        let rng = &mut Rng::new(27);
        // How many times each kernel whose name has `part` ran.
        let launches = |part: &str, run: &dyn Fn() -> Tensor| -> usize {
            let (_, report) = forja::profile::Profile::new(&dev).run(|| run().to_vec()).unwrap();
            report.kernels.iter().filter(|k| k.kernel.contains(part)).map(|k| k.launches as usize).sum()
        };
        let x = Tensor::randn(&[4, 32, 24], rng, &dev).requires_grad();
        let small = forja::nn::Gru::new(24, 64, 1, false, rng, &dev);
        let grad = || small.run(&x, None).0.sum().backward().get(&x).unwrap().clone();
        assert_eq!(launches("whole_", &grad), 2, "{dev:?}: a sequence and its gradient");
        // The kernels leave what the gradients of the weights multiply in order: only the two biases are joined.
        assert!(launches("join", &grad) <= 1, "{dev:?}: copies that join the states");
        let large = forja::nn::Lstm::new(24, 256, 1, false, rng, &dev);
        let run = || forja::no_grad(|| large.run(&x).0);
        assert_eq!(launches("tiles_", &run), 32, "{dev:?}: a launch for each step");

        let long = Tensor::randn(&[1, 1 << 18, 2], rng, &dev);
        assert_eq!(launches("fft_", &|| long.dft(1, None, false, false)), 2, "{dev:?}: columns and rows");
        let prime = Tensor::randn(&[4, 1021, 2], rng, &dev);
        let run = || prime.dft(1, None, false, false);
        run();
        assert_eq!(launches("fft_", &run), 1, "{dev:?}: a prime length");

        if radeon(&dev) {
            continue;
        }
        let q = Tensor::randn(&[1, 2, 96, 32], rng, &dev);
        let run = || forja::nn::attention(&q, &q, &q, None, true, None);
        assert_eq!(launches("attend_tiles", &run), 1, "{dev:?}: attention");
    }
}

#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn vulkan_convolutions_take_the_fast_way() {
    for dev in devices().into_iter().filter(|d| d.id().starts_with("gpu")) {
        let mut rng = Rng::new(26);
        let ran = |run: &dyn Fn() -> usize| -> Vec<String> {
            let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
            report.kernels.iter().map(|k| k.kernel.clone()).collect()
        };
        // 5x5: through memory the transforms took longer on a Radeon 880M than all the products, 21 ms instead of 6.
        let radeon = dev.name().contains("Radeon");
        let x = Tensor::randn(&[8, 64, 64, 64], &mut rng, &dev);
        let w = Tensor::randn(&[64, 64, 5, 5], &mut rng, &dev);
        let names = ran(&|| x.conv2d(&w, 1, 2).to_vec().len());
        assert!(names.iter().any(|n| n.starts_with("inside_5x5")), "{dev:?} ran {names:?}");
        assert!(!names.iter().any(|n| n.contains("wino") || n.starts_with("conv2d")), "{dev:?} ran {names:?}");
        let (x, w) = (x.requires_grad(), w.requires_grad());
        let names = ran(&|| {
            let grads = x.conv2d(&w, 1, 2).sum().backward();
            [&x, &w].map(|t| grads.get(t).unwrap().to_vec().len()).iter().sum()
        });
        assert!(!radeon || !names.iter().any(|n| n.contains("wino")), "{dev:?} ran {names:?}");
        // With dilation, which does not go inside of a group.
        let o = ConvOptions::default().padding(&[4, 4]).dilation(&[2, 2]);
        let names = ran(&|| forja::no_grad(|| x.conv(&w, &o)).to_vec().len());
        assert!(!radeon || !names.iter().any(|n| n.contains("wino")), "{dev:?} ran {names:?}");

        // A Radeon transforms fewer channels inside of the groups.
        let c = if radeon { 160 } else { 64 };
        let x = Tensor::randn(&[1, c, 40, 40], &mut rng, &dev).requires_grad();
        let w = Tensor::randn(&[c, c, 3, 3], &mut rng, &dev).requires_grad();
        let run = || {
            let grads = x.conv2d(&w, 1, 1).sum().backward();
            [&x, &w].map(|t| grads.get(t).unwrap().to_vec().len())
        };
        let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
        let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
        for want in ["_wino", "_wino_weight"] {
            assert!(names.iter().any(|n| n.ends_with(want)), "{dev:?} ran {names:?} without {want}");
        }
        assert!(!names.iter().any(|n| n.starts_with("conv2d")), "{dev:?} ran {names:?}");

        // Any stride, whose phases are channels of the products.
        let x = Tensor::randn(&[2, 32, 2000], &mut rng, &dev);
        let w = Tensor::randn(&[32, 32, 16], &mut rng, &dev);
        let run = || x.conv(&w, &ConvOptions::default().stride(&[8]).padding(&[4])).to_vec().len();
        let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
        let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
        assert!(names.iter().any(|n| n.ends_with("_wino")), "{dev:?} ran {names:?}");

        if dev.name().contains("NVIDIA") {
            // Few filters, with their phases: the gradient of the image shares what it reads.
            let x = Tensor::randn(&[2, 3, 96, 96], &mut rng, &dev).requires_grad();
            let w = Tensor::randn(&[64, 3, 7, 7], &mut rng, &dev);
            let run = || x.conv2d(&w, 2, 3).sum().backward().get(&x).unwrap().to_vec().len();
            let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
            let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
            assert!(names.iter().any(|n| n.starts_with("conv_patches")), "{dev:?} ran {names:?}");

            let x = Tensor::randn(&[1, 640, 16, 16], &mut rng, &dev);
            let w = Tensor::randn(&[640, 640, 3, 3], &mut rng, &dev);
            let run = || x.conv2d(&w, 1, 1).to_vec().len();
            let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
            let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
            // The parts of the cut product are added up by a reduction.
            for want in ["conv2d_2_plain", "agg_F32_Sum"] {
                assert!(names.iter().any(|n| n.starts_with(want)), "{dev:?} ran {names:?} without {want}");
            }

            // The work items of a kernel gradient share the rows of windows, also in groups.
            for (from, to, groups) in [(94, 254, 1), (140, 380, 2)] {
                let x = Tensor::randn(&[2, from, 64, 64], &mut rng, &dev);
                let w = Tensor::randn(&[to, from / groups, 3, 3], &mut rng, &dev).requires_grad();
                let o = ConvOptions::default().stride(&[2, 2]).padding(&[1, 1]).groups(groups);
                let run = || x.conv(&w, &o).sum().backward().get(&w).unwrap().to_vec().len();
                let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
                let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
                assert!(names.iter().any(|n| n.ends_with("_lanes")), "{dev:?} ran {names:?}");
            }
        }
    }
}

/// Also which kernels run: with weights as they are stored, products never widen them first.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn vulkan_products_read_stored_weights() {
    use forja::DType;
    for dev in devices().into_iter().filter(|d| d.id().starts_with("gpu")) {
        let mut rng = Rng::new(27);
        let w = Tensor::randn(&[96, 512], &mut rng, &dev);
        for ty in [DType::Q8_0, DType::Q2K, DType::Q3K, DType::IQ4_NL, DType::IQ4_XS, DType::MXFP4, DType::TQ2_0] {
            let w = w.to_dtype(ty);
            for (m, want) in [(1, "few"), (16, "tiles"), (300, "tiles")] {
                let x = Tensor::randn(&[m, 512], &mut rng, &dev);
                let (_, report) = forja::profile::Profile::new(&dev).run(|| x.matmul_t(&w).to_vec()).unwrap();
                let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
                // Other tests may run on the device meanwhile, but not with these types.
                let (want, wider) = (format!("{want}_{ty:?}"), format!("{ty:?}_F32"));
                let right = names.iter().any(|n| n.starts_with(&want)) && !names.contains(&&*wider);
                assert!(right, "{ty:?} x{m} on {dev:?} ran {names:?}");
            }
        }
    }
}

/// The Winograd path of the CPU against the direct products in `f64`: sides that end inside a tile,
/// any padding, several images, few tiles for the threads to share and rows of tiles for each one.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn winograd_on_the_cpu_agrees_with_direct_products() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(25);
    let cases = [
        ([1, 96, 31, 33], 97, 1),
        ([2, 100, 34, 35], 96, 0),
        ([3, 97, 29, 38], 101, 2),
        ([1, 96, 130, 127], 96, 1),
        ([1, 96, 5, 300], 96, 4),
        ([1, 96, 300, 5], 96, 4),
        ([4, 96, 64, 64], 130, 1),
    ];
    for (xs, out, padding) in cases {
        let x = Tensor::randn(&xs, &mut rng, &cpu);
        let w = Tensor::randn(&[out, xs[1], 3, 3], &mut rng, &cpu);
        let wide = x.to_dtype(DType::F64).conv2d(&w.to_dtype(DType::F64), 1, padding);
        // Tasks depend on how many threads there are; the result may not.
        for threads in [1, 3, 16] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let y = pool.install(|| x.conv2d(&w, 1, padding));
            assert_eq!(y.shape(), wide.shape());
            let e = error(&y.to_vec(), &wide.to_vec());
            assert!(e < 4e-6, "{xs:?} to {out}, padding {padding}, {threads} threads: error {e}");
        }
    }
}

/// Winograd loses digits: on centred images the error is 2e-6 of the largest result, and it would be
/// 1e-5 with the usual points 0, 1, -1, 2 and -2. The mean of the image must not add to it.
#[test]
fn winograd_convolutions_keep_their_digits() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(24);
    for mean in [0.0, 3.0, 30.0] {
        let x = &Tensor::randn(&[1, 128, 64, 64], &mut rng, &cpu) + mean;
        let w = Tensor::randn(&[64, 128, 3, 3], &mut rng, &cpu);
        let [wide_x, wide_w] = [&x, &w].map(|t| t.to_dtype(DType::F64));
        let want = wide_x.conv2d(&wide_w, 1, 1).to_vec();
        for dev in devices() {
            let e = error(&x.to_device(&dev).conv2d(&w.to_device(&dev), 1, 1).to_vec(), &want);
            assert!(e < 4e-6, "mean {mean} on {dev:?}: error {e}");
        }
    }
}

/// Convolutions large enough to read the windows in place: channels and filters that are no
/// multiple of 4 or 8, rows of pixels that end inside a tile, few pixels with many channels (cut
/// into parts), and more pixels than one axis of a dispatch covers.
#[test]
fn large_convolutions_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(17);
    let cases = [
        ([2, 30, 37, 29], [13, 30, 3, 3], 1, 1),
        ([2, 33, 38, 31], [3, 33, 3, 2], 1, 2),
        ([3, 7, 90, 75], [21, 7, 5, 4], 2, 3),
        ([2, 64, 41, 27], [16, 64, 1, 1], 1, 0),
        ([2, 517, 9, 7], [5, 517, 3, 3], 1, 1),
        ([1, 2, 1, 9000], [9, 2, 1, 25], 3, 0),
        ([2, 1, 1460, 1451], [2, 1, 1, 1], 1, 0),
    ];
    for (xs, ws, stride, padding) in cases {
        let x = Tensor::randn(&xs, &mut rng, &cpu);
        let w = Tensor::randn(&ws, &mut rng, &cpu);
        let want = x.conv2d(&w, stride, padding).to_vec();
        for dev in devices() {
            let got = x.to_device(&dev).conv2d(&w.to_device(&dev), stride, padding).to_vec();
            let e = error(&got, &want);
            assert!(e < 1e-5, "{xs:?} * {ws:?} on {dev:?}: error {e}");
        }
    }
}

/// Rows longer than a group, and softmax over a middle axis.
#[test]
fn softmax_agrees_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(13);
    let x = &Tensor::randn(&[5, 1001], &mut rng, &cpu) * 4.0;
    let z = &Tensor::randn(&[4, 300, 3], &mut rng, &cpu) * 4.0;
    let run = |d: &Device| {
        let (x, z) = (x.to_device(d), z.to_device(d));
        [
            x.softmax(-1).to_vec(),
            x.log_softmax(1).to_vec(),
            z.softmax(1).to_vec(),
            z.log_softmax(1).to_vec(),
        ]
    };
    let want = run(&cpu);
    for dev in devices() {
        for (i, (g, w)) in run(&dev).iter().zip(&want).enumerate() {
            let e = error(g, w);
            assert!(e < 1e-5, "result {i} on {dev:?}: error {e}");
        }
    }
}

/// A matrix times itself turned computes half of the result: the product in `f64` but for the rounding of
/// `k` sums, the other half exactly equal, and a NaN in its row and its column only.
#[test]
fn a_matrix_by_itself_turned() {
    for dev in devices() {
        for (n, k, batch) in [(1024usize, 512usize, 1usize), (1029, 2500, 1), (1100, 501, 2), (1023, 700, 1), (1024, 511, 1)] {
            for ta in [false, true] {
                let shape = if ta { [batch, k, n] } else { [batch, n, k] };
                let x = Tensor::randn(&shape, &mut Rng::new(n as u64), &dev);
                let got = x.matmul_transposed(&x, ta, !ta);
                let input = Tensor::from_vec(x.to_vec(), &shape, &Device::cpu());
                // Only these two shapes fill enough 512-wide tiles for XDNA. Round its inputs,
                // not the sums: keep the same f32 accumulation bound as on every other device.
                let exact = if dev.name().contains("XDNA") && n == 1024 && matches!(k, 511 | 512) {
                    input.to_dtype(DType::BF16).to_dtype(DType::F64)
                } else {
                    input.to_dtype(DType::F64)
                };
                let want = exact.matmul_transposed(&exact, ta, !ta).to_vec_f64();
                assert_eq!(got.shape(), [batch, n, n]);
                let got = got.to_vec();
                let worst = |v: &[f32]| v.iter().zip(&want).fold(0.0, |m: f64, (&v, w)| m.max((f64::from(v) - w).abs()));
                // The errors of `k` sums, half a unit in the last place each, add up as steps to either side do.
                let most = want.iter().fold(0.0, |m: f64, v| m.max(*v)) * f64::from(f32::EPSILON) / 2.0;
                let (error, limit) = (worst(&got), 2.0 * (k as f64).sqrt() * most);
                assert!(error <= limit, "{n} {k} {ta} on {dev:?}: {error} over {limit}");
                assert!(got.iter().all(|v| v.is_finite()));
                for (i, g) in got.iter().enumerate() {
                    let (z, r, c) = (i / (n * n), i / n % n, i % n);
                    if n >= 1024 && n * k >= 1024 * 512 && ["cuda", "hip", "opencl", "gpu"].iter().any(|d| dev.id().starts_with(d)) {
                        assert_eq!(g.to_bits(), got[(z * n + c) * n + r].to_bits(), "{n} {k} {ta}, {r} {c} on {dev:?}");
                    }
                }
            }
        }
        let (n, k) = (1030, 520);
        let mut x = vec![1.0f32; n * k];
        x[70 * k + 3] = f32::NAN;
        let x = Tensor::from_vec(x, &[n, k], &dev);
        for (i, y) in x.matmul_transposed(&x, false, true).to_vec().into_iter().enumerate() {
            let bad = i / n == 70 || i % n == 70;
            assert!(y.is_nan() == bad && (bad || y == k as f32), "element {i} on {dev:?}: {y}");
        }
    }
}

/// A kernel that finds the maximum and the sum in one reading has to scale the sum at each new maximum:
/// columns that rise all the way, that fall, whose maximum repeats or comes last and far above, and with
/// infinities, against sums in `f64`. A NaN fills its column and no other.
#[test]
fn softmax_of_columns_whose_maximum_moves() {
    let columns: [fn(usize, usize) -> f32; 8] = [
        |j, _| j as f32 * 0.01,
        |j, _| j as f32 * 7.0,
        |j, _| j as f32 * -0.03,
        |j, _| [2.0, 5.0, 5.0, -1.0, 5.0][j % 5],
        |j, n| if j + 1 == n { 200.0 } else { (j % 7) as f32 },
        |j, _| if j % 3 == 1 { f32::NEG_INFINITY } else { (j % 11) as f32 },
        |j, n| if j == n / 2 { f32::NAN } else { j as f32 },
        |j, _| 1e6 + (j % 4) as f32,
    ];
    let c = columns.len();
    for n in [1, 2, 3, 4, 5, 6, 7, 9, 130] {
        let x: Vec<f32> = (0..2 * n * c).map(|i| columns[i % c](i / c % n, n)).collect();
        let mut want = [vec![0.0f64; x.len()], vec![0.0f64; x.len()]];
        for first in (0..2).flat_map(|o| (0..c).map(move |k| o * n * c + k)) {
            let line = || (0..n).map(|j| x[first + j * c] as f64);
            let top = line().fold(f64::NEG_INFINITY, |m, v| if v.is_nan() || m.is_nan() { f64::NAN } else { m.max(v) });
            let ties = line().filter(|v| *v == top).count() as f64;
            let rest: f64 = line().filter(|v| *v != top).map(|v| (v - top).exp()).sum();
            for (j, v) in line().enumerate() {
                let log = if v == top { 0.0 } else { v - top } - (ties - 1.0 + rest).ln_1p();
                want[0][first + j * c] = log.exp();
                want[1][first + j * c] = log;
            }
        }
        for dev in devices().into_iter().chain([Device::cpu()]) {
            let t = Tensor::from_vec(x.clone(), &[2, n, c], &dev);
            let rows = t.transpose(1, 2);
            let turned = [rows.softmax(-1), rows.log_softmax(-1)].map(|y| y.transpose(1, 2).to_vec());
            let columns = [t.softmax(1).to_vec(), t.log_softmax(1).to_vec()];
            for (k, got) in columns.iter().chain(&turned).enumerate() {
                let log = k % 2;
                for (i, (&g, &w)) in got.iter().zip(&want[log]).enumerate() {
                    let near = (g as f64 - w).abs() <= 2e-6 * w.abs().max(1.0);
                    let ok = near || g as f64 == w || (g.is_nan() && w.is_nan());
                    assert!(ok, "column {} of {n}, element {i}, way {k} on {dev:?}: {g} for {w}", i % c);
                }
            }
        }
    }
}

/// `f` on every device against the CPU, result by result.
fn compare(what: &str, tolerance: f32, f: impl Fn(&Device) -> Vec<Vec<f32>>) {
    let want = f(&Device::cpu());
    for dev in devices() {
        for (i, (g, w)) in f(&dev).iter().zip(&want).enumerate() {
            let e = error(g, w);
            assert!(e < tolerance, "{what}, result {i} on {dev:?}: error {e}");
        }
    }
}

/// `y`, and the gradients of its product with random weights with respect to `inputs`.
fn with_gradients(y: Tensor, inputs: &[&Tensor]) -> Vec<Vec<f32>> {
    let r = Tensor::randn(y.shape(), &mut Rng::new(12), y.device());
    let grads = (&y * &r).sum().backward();
    let mut out = vec![y.to_vec()];
    out.extend(inputs.iter().map(|x| grads.get(x).unwrap().to_vec()));
    out
}

/// Short rows are normalized by an item, longer ones by a group, and the longest by several.
#[test]
fn normalizations_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(14);
    // A mean far from 0, which a careless variance would lose digits to.
    let sizes = [[3, 6, 4, 1], [40, 6, 5, 7], [2, 6, 100, 27], [1, 6, 190, 191], [70, 6, 33, 1]];
    for shape in sizes {
        let x = &Tensor::randn(&shape, &mut rng, &cpu) + 50.0;
        let [w, b] = [(); 2].map(|_| Tensor::randn(&[6], &mut rng, &cpu));
        for groups in [1, 3, 6] {
            compare(&format!("group_norm of {shape:?} in {groups}"), 2e-5, |d| {
                let [x, w, b] = [&x, &w, &b].map(|t| t.to_device(d));
                vec![
                    nn::group_norm_scaled(&x, groups, 1e-5, &w, &b).to_vec(),
                    nn::group_norm(&x, groups, 1e-5).to_vec(),
                ]
            });
        }
        compare(&format!("group_norm gradients of {shape:?}"), 1e-4, |d| {
            let [x, w, b] = [&x, &w, &b].map(|t| t.to_device(d).requires_grad());
            with_gradients(nn::group_norm_scaled(&x, 2, 1e-5, &w, &b), &[&x, &w, &b])
        });
    }
    for size in [20, 300, 9000] {
        let x = Tensor::randn(&[5, size], &mut rng, &cpu);
        let w = Tensor::randn(&[size], &mut rng, &cpu);
        for bias in [false, true] {
            compare(&format!("layer norm of {size}"), 2e-5, |d| {
                let layer = if bias { nn::LayerNorm::new(size, d) } else { nn::LayerNorm::without_bias(size, d) };
                for (_, p) in layer.params() {
                    p.set(&w.to_device(d));
                }
                vec![no_grad(|| layer.forward(&x.to_device(d))).to_vec()]
            });
        }
    }
}

/// Several rows per group, one, and rows longer than the registers of a group hold; the last group
/// is not full.
#[test]
fn softmax_of_any_length_agrees_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(18);
    for n in [1, 7, 33, 64, 65, 200, 256, 257, 512, 700, 1024, 1025] {
        let x = &Tensor::randn(&[21, n], &mut rng, &cpu) * 3.0;
        compare(&format!("softmax of {n}"), 1e-5, |d| {
            let x = x.to_device(d);
            vec![x.softmax(-1).to_vec(), x.log_softmax(-1).to_vec()]
        });
    }
}

/// Lines within a block, of several, and with an odd number of runs; many equal keys, whose order
/// must not change.
#[test]
fn sorting_agrees_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(19);
    for (lines, n) in [(9, 40), (3, 257), (3, 1000), (2, 1024), (3, 1025), (2, 5000), (1, 40_000)] {
        let x = (&Tensor::randn(&[lines, n], &mut rng, &cpu) * 40.0).floor();
        for descending in [false, true] {
            compare(&format!("sort of {lines} x {n}"), 0.0f32.next_up(), |d| {
                let (values, order) = x.to_device(d).sort(-1, descending);
                vec![values.to_vec(), order.to_vec()]
            });
        }
    }
}

/// Groups, dilation and strides that differ, which copy no windows on some devices; three axes and
/// strides above 2, whose gradients do.
#[test]
fn grouped_and_dilated_convolutions_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(20);
    let cases: [(&[usize], &[usize], usize, ConvOptions); 10] = [
        (&[2, 12, 70], &[20, 3, 9], 4, ConvOptions::default().padding(&[4])),
        (&[3, 6, 90], &[8, 6, 3], 1, ConvOptions::default().padding(&[3]).dilation(&[3])),
        (&[2, 6, 31, 28], &[9, 2, 3, 4], 3, ConvOptions::default().stride(&[2, 1]).padding(&[1, 2])),
        (&[2, 6, 31, 28], &[9, 2, 3, 2], 3, ConvOptions::default().dilation(&[2, 5])),
        (&[1, 4, 40, 33], &[6, 2, 3, 3], 2, ConvOptions::default().stride(&[2, 2])),
        // The gradient of the image falls back to copies.
        (&[2, 4, 40], &[6, 2, 5], 2, ConvOptions::default().stride(&[3])),
        (&[2, 4, 40], &[6, 4, 3], 1, ConvOptions::default().stride(&[2]).dilation(&[3])),
        (&[1, 4, 7, 8, 9], &[6, 2, 2, 3, 2], 2, ConvOptions::default().stride(&[1, 2, 1])),
        // Slices apart, and more of them than a kernel reaches at the end.
        (&[2, 6, 12, 9, 8], &[6, 3, 2, 3, 3], 2, ConvOptions::default().stride(&[2, 1, 1]).dilation(&[3, 1, 1])),
        (&[2, 5, 6, 9, 8], &[4, 5, 3, 1, 2], 1, ConvOptions::default().stride(&[2, 1, 2]).padding(&[2, 0, 1])),
    ];
    for (xs, ws, groups, o) in cases {
        let (x, w) = (Tensor::randn(xs, &mut rng, &cpu), Tensor::randn(ws, &mut rng, &cpu));
        let o = o.groups(groups);
        compare(&format!("{xs:?} * {ws:?} in {groups} groups"), 1e-5, |d| {
            let [x, w] = [&x, &w].map(|t| t.to_device(d).requires_grad());
            with_gradients(x.conv(&w, &o), &[&x, &w])
        });
    }
}

/// The same above the size from which WGSL stops copying the windows: groups whose channels and
/// filters are no multiple of 4 or 8, strides of 2 with even and odd sizes, pixels in no window,
/// more padding than the kernel reaches, a kernel gradient small enough to be summed in parts, and
/// a single filter or channel.
#[test]
fn large_grouped_and_strided_convolutions_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(25);
    let cases: [(&[usize], &[usize], usize, ConvOptions); 22] = [
        (&[2, 30, 700], &[35, 6, 9], 5, ConvOptions::default().padding(&[4])),
        (&[3, 21, 900], &[13, 21, 3], 1, ConvOptions::default().padding(&[3]).dilation(&[3])),
        (&[2, 18, 61, 58], &[27, 6, 3, 4], 3, ConvOptions::default().stride(&[2, 1]).padding(&[1, 2])),
        (&[2, 18, 61, 58], &[15, 6, 3, 2], 3, ConvOptions::default().dilation(&[2, 5])),
        (&[1, 10, 90, 83], &[14, 5, 3, 3], 2, ConvOptions::default().stride(&[2, 2])),
        (&[2, 33, 58, 47], &[17, 33, 4, 3], 1, ConvOptions::default().stride(&[2, 2]).padding(&[1, 1])),
        // Pixels in no window: the kernel is shorter than the stride, or windows end early.
        (&[2, 40, 81, 82], &[9, 40, 1, 1], 1, ConvOptions::default().stride(&[2, 2])),
        (&[1, 24, 120, 120], &[5, 24, 3, 3], 1, ConvOptions::default().stride(&[2, 2])),
        (&[2, 9, 70, 66], &[6, 9, 2, 2], 1, ConvOptions::default().padding(&[3, 3])),
        (&[2, 1, 250, 251], &[3, 1, 2, 2], 1, ConvOptions::default()),
        // A single filter, or a single channel in the gradient of the image, also in every group.
        (&[2, 11, 90, 91], &[1, 11, 3, 2], 1, ConvOptions::default().padding(&[1, 1])),
        (&[2, 1, 122, 121], &[14, 1, 3, 3], 1, ConvOptions::default().stride(&[2, 2])),
        (&[2, 6, 122, 121], &[3, 2, 3, 3], 3, ConvOptions::default()),
        // Work items with four tiles of filters, going forward and in the gradient of the image.
        (&[2, 150, 21, 23], &[133, 150, 1, 1], 1, ConvOptions::default()),
        (&[1, 131, 33, 35], &[262, 131, 3, 3], 1, ConvOptions::default().stride(&[2, 2]).padding(&[1, 1])),
        // Few workgroups, whose channels a discrete GPU cuts: also groups, and unequal parts.
        (&[1, 518, 13, 14], &[39, 518, 3, 3], 1, ConvOptions::default().padding(&[1, 1])),
        (&[1, 96, 200], &[70, 48, 50], 2, ConvOptions::default().padding(&[7])),
        // Kernel gradients whose work items take turns with the windows of a row, of 31 and 24, also in
        // groups, and one in as many parts as fill a discrete GPU.
        (&[3, 94, 49, 61], &[254, 94, 3, 3], 1, ConvOptions::default().stride(&[2, 2]).padding(&[1, 1])),
        (&[2, 140, 45, 48], &[380, 70, 3, 3], 2, ConvOptions::default().stride(&[2, 2]).padding(&[1, 1])),
        (&[3, 128, 64, 64], &[256, 128, 3, 3], 1, ConvOptions::default().stride(&[2, 2]).padding(&[1, 1])),
        // The gradient of the image falls back to copies.
        (&[2, 24, 4000], &[6, 12, 5], 2, ConvOptions::default().stride(&[3])),
        (&[2, 24, 4000], &[6, 24, 3], 1, ConvOptions::default().stride(&[2]).dilation(&[3])),
    ];
    for (xs, ws, groups, o) in cases {
        let (x, w) = (Tensor::randn(xs, &mut rng, &cpu), Tensor::randn(ws, &mut rng, &cpu));
        let o = o.groups(groups);
        compare(&format!("{xs:?} * {ws:?} in {groups} groups"), 1e-5, |d| {
            let [x, w] = [&x, &w].map(|t| t.to_device(d).requires_grad());
            with_gradients(x.conv(&w, &o), &[&x, &w])
        });
    }
}

/// Strides, dilation and padding on 1 to 3 axes, and few channels, whose kernel gradient is summed
/// in parts.
#[test]
fn depthwise_convolutions_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(15);
    let cases: [(&[usize], &[usize], ConvOptions); 5] = [
        (&[2, 40, 301], &[40, 1, 9], ConvOptions::default().padding(&[4])),
        (&[3, 2, 4001], &[2, 1, 4], ConvOptions::default().stride(&[3]).dilation(&[5])),
        (&[2, 7, 23, 31], &[7, 1, 3, 5], ConvOptions::default().stride(&[2, 1]).dilation(&[1, 2]).padding(&[1, 0])),
        (&[1, 3, 9, 11, 10], &[3, 1, 2, 3, 4], ConvOptions::default().stride(&[1, 2, 3]).dilation(&[2, 1, 1])),
        // Pixels in no window.
        (&[2, 5, 50], &[5, 1, 2], ConvOptions::default().stride(&[4])),
    ];
    for (xs, ws, o) in cases {
        let (x, w) = (Tensor::randn(xs, &mut rng, &cpu), Tensor::randn(ws, &mut rng, &cpu));
        let o = o.groups(xs[1]);
        compare(&format!("depthwise {xs:?} * {ws:?}"), 1e-5, |d| {
            let [x, w] = [&x, &w].map(|t| t.to_device(d).requires_grad());
            with_gradients(x.conv(&w, &o), &[&x, &w])
        });
    }
}

/// Windows apart, touching, overlapping and with elements left over; with ties.
#[test]
fn max_pooling_agrees_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(16);
    for (size, stride) in [(2, 2), (3, 2), (3, 1), (2, 3), (4, 3), (4, 1), (5, 1), (19, 1)] {
        let x = (&Tensor::randn(&[3, 5, 19, 22], &mut rng, &cpu) * 2.0).floor();
        compare(&format!("max_pool2d {size}, stride {stride}"), 1e-6, |d| {
            let x = x.to_device(d).requires_grad();
            with_gradients(x.max_pool(&PoolOptions::new(&[size, size]).stride(&[stride, stride])), &[&x])
        });
    }
}

/// Hidden sizes that one group runs whole, up to the largest, and those with a launch per step; both ways, from
/// states that are not 0. The composed form, which gradients use, must give the same.
#[test]
fn lstm_agrees_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(17);
    for (batch, time, hidden) in [(1, 7, 5), (3, 20, 64), (2, 9, 80), (2, 9, 81), (2, 9, 128), (2, 9, 129), (3, 20, 256), (1, 3, 601), (7, 4, 130), (17, 4, 132)] {
        let mut r = |shape: &[usize]| &Tensor::randn(shape, &mut rng, &cpu) * 0.3;
        let x = r(&[batch, time, 11]);
        let state = [r(&[batch, hidden]), r(&[batch, hidden])];
        // Larger recurrent weights would amplify the rounding of every step.
        let weights = [r(&[4 * hidden, 11]), &r(&[4 * hidden, hidden]) * 0.2, r(&[4 * hidden])];
        let peephole = r(&[3 * hidden]);
        for reverse in [false, true] {
            compare(&format!("lstm of {batch} x {time} x {hidden}"), 2e-5, |d| {
                let on = |t: &Tensor| t.to_device(d);
                let ([h, c], [wi, wh, b]) = (state.each_ref().map(on), weights.each_ref().map(on));
                let (y, h1, c1) = nn::lstm(&on(&x), (&h, &c), &wi, &wh, Some(&b), reverse);
                let (z, h2, c2) = nn::lstm(&on(&x).requires_grad(), (&h, &c), &wi, &wh, Some(&b), reverse);
                let (p, h3, c3) = nn::lstm_peephole(&on(&x), (&h, &c), &wi, &wh, Some(&b), &on(&peephole), reverse);
                [y, h1, c1, z, h2, c2, p, h3, c3].iter().map(Tensor::to_vec).collect()
            });
        }
        let layers = nn::Lstm::new(11, hidden, 2, true, &mut Rng::new(21), &cpu);
        let mut r = |shape: &[usize]| &Tensor::randn(shape, &mut rng, &cpu) * 0.3;
        let state = [r(&[4, batch, hidden]), r(&[4, batch, hidden])];
        compare(&format!("both ways, {batch} x {time} x {hidden}"), 2e-5, |d| {
            let mut on_device = nn::Lstm::new(11, hidden, 2, true, &mut Rng::new(21), d);
            on_device.weights.iter_mut().flatten().zip(layers.weights.iter().flatten()).for_each(|(p, w)| p.set(&w.get().to_device(d)));
            let (x, [h, c]) = (x.to_device(d), state.each_ref().map(|s| s.to_device(d)));
            let run = || on_device.run_from(&x, Some((&h, &c)));
            let ((y, h1, c1), (z, h2, c2)) = (no_grad(run), run());
            [y, h1, c1, z, h2, c2].iter().map(Tensor::to_vec).collect()
        });
    }
}

/// Every way that a convolution runs, with its padding: tiles that end outside of the image, strides
/// of 2 with even and odd kernels, dilation, one and three axes, sides of different padding.
#[test]
fn convolutions_of_every_shape_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(31);
    let o = ConvOptions::default;
    let cases: [(&[usize], &[usize], ConvOptions); 38] = [
        // Large enough for the optional HIP Winograd solver; compare both gradients too.
        (&[2, 128, 35, 37], &[128, 128, 3, 3], o().padding(&[1, 1])),
        (&[2, 64, 39, 41], &[64, 64, 5, 5], o().padding(&[2, 2])),
        // Strip kernels: an incomplete last strip, distinct padding on either axis, multiple images.
        (&[2, 3, 39, 43], &[24, 3, 7, 7], o().padding(&[2, 1]).stride(&[2, 2])),
        (&[2, 24, 15, 29], &[24, 8, 3, 3], o().padding(&[0, 2]).groups(3)),
        (&[2, 24, 45, 29], &[24, 4, 3, 3], o().padding(&[0, 2]).groups(6)),
        (&[3, 24, 46, 31], &[24, 8, 3, 3], o().padding(&[3, 1]).groups(3)),
        (&[2, 48, 47, 30], &[48, 16, 3, 3], o().padding(&[1, 0]).groups(3)),
        (&[2, 50, 33, 47], &[52, 50, 3, 3], o().padding(&[1, 1])),
        (&[2, 50, 33, 47], &[49, 50, 2, 3], o().padding(&[0, 2])),
        (&[2, 50, 41, 46], &[52, 50, 3, 3], o().padding(&[2, 2]).dilation(&[2, 2])),
        (&[1, 50, 61, 58], &[51, 50, 4, 4], o().padding(&[1, 1]).stride(&[2, 2])),
        (&[3, 50, 45, 45], &[51, 50, 3, 3], o().padding(&[1, 1]).stride(&[2, 2])),
        (&[2, 50, 601], &[53, 50, 3], o().padding(&[1])),
        (&[2, 50, 601], &[53, 50, 3], o().padding(&[4]).dilation(&[4])),
        (&[1, 17, 9, 21, 22], &[18, 17, 3, 3, 3], o().padding(&[1, 1, 1])),
        (&[2, 60, 30, 31], &[70, 60, 1, 1], o()),
        (&[2, 3, 90, 91], &[17, 3, 7, 7], o().padding(&[3, 3]).stride(&[2, 2])),
        // More padding than the kernel reaches.
        (&[2, 50, 30, 31], &[50, 50, 3, 3], o().padding(&[4, 5])),
        // Four and five taps, also of one phase of a stride.
        (&[2, 50, 45, 47], &[52, 50, 5, 5], o().padding(&[2, 2])),
        (&[2, 50, 38, 41], &[49, 50, 4, 5], o().padding(&[1, 3])),
        (&[2, 50, 61, 58], &[51, 50, 7, 7], o().padding(&[3, 3]).stride(&[2, 2])),
        (&[2, 50, 601], &[53, 50, 5], o().padding(&[2])),
        // Images that are matrices as they are.
        (&[4, 20, 64, 66], &[24, 20, 1, 1], o()),
        // 2 MiB each, with no memory after the last row, where a tile does not end.
        (&[32, 256, 8, 8], &[256, 256, 1, 1], o()),
        // Strides whose windows are added after one product, with rows that are no multiple of 4.
        (&[8, 3, 61, 63], &[64, 3, 7, 7], o().padding(&[3, 3]).stride(&[2, 2])),
        (&[8, 24, 1003], &[64, 24, 10], o().padding(&[3]).stride(&[4])),
        // Strides over 2, whose phases go together: all with the same taps, or not, and with gaps.
        (&[2, 40, 900], &[24, 40, 16], o().padding(&[4]).stride(&[8])),
        (&[2, 12, 60, 61], &[20, 12, 4, 5], o().padding(&[1, 1]).stride(&[4, 3])),
        (&[2, 12, 60, 61], &[20, 12, 3, 3], o().stride(&[5, 4])),
        // The same with enough channels for the method of Winograd, and taps that not all phases have.
        (&[2, 30, 70, 73], &[26, 30, 7, 9], o().padding(&[2, 4]).stride(&[3, 3])),
        (&[2, 32, 803], &[40, 32, 15], o().padding(&[5]).stride(&[8])),
        // A gradient of the kernel with enough items for one part, and enough windows for three.
        (&[2, 256, 63, 61], &[256, 256, 3, 3], o().padding(&[1, 1]).stride(&[2, 2])),
        // 147 columns in the product of the gradient of the kernel.
        (&[8, 3, 120, 122], &[64, 3, 7, 7], o().padding(&[3, 3]).stride(&[2, 2])),
        // Few channels in each group, with more outputs than a work group takes, and pieces of the image.
        (&[3, 64, 37, 50], &[64, 8, 3, 3], o().padding(&[1, 1]).groups(8)),
        (&[2, 12, 37, 50], &[90, 4, 5, 3], o().padding(&[3, 1]).groups(3)),
        (&[2, 12, 37, 50], &[18, 2, 3, 3], o().padding(&[1, 2]).stride(&[2, 1]).dilation(&[1, 3]).groups(6)),
        // One kernel per channel, longer than the gradient of the kernel takes at once.
        (&[2, 40, 301], &[40, 1, 31], o().padding(&[15]).groups(40)),
        (&[2, 40, 31, 33], &[40, 1, 9, 11], o().padding(&[4, 5]).groups(40)),
    ];
    for (xs, ws, o) in cases {
        let (x, w) = (Tensor::randn(xs, &mut rng, &cpu), Tensor::randn(ws, &mut rng, &cpu));
        compare(&format!("{xs:?} * {ws:?}"), 1e-5, |d| {
            let [x, w] = [&x, &w].map(|t| t.to_device(d).requires_grad());
            with_gradients(x.conv(&w, &o), &[&x, &w])
        });
    }
}

/// The case that ran out of buffer on Vulkan: large windows of many channels, which must not be
/// copied, in both precisions.
#[test]
fn a_large_depthwise_convolution_fits() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(32);
    let x = Tensor::randn(&[16, 384, 56, 56], &mut rng, &cpu);
    let w = Tensor::randn(&[384, 1, 7, 7], &mut rng, &cpu);
    let o = ConvOptions::default().padding(&[3, 3]).groups(384);
    compare("depthwise 7x7", 1e-5, |d| {
        let [x, w] = [&x, &w].map(|t| t.to_device(d).requires_grad());
        with_gradients(x.conv(&w, &o), &[&x, &w])
    });
    compare("depthwise 7x7 in half precision", 5e-3, |d| {
        let [x, w] = [&x, &w].map(|t| t.to_device(d).to_dtype(DType::F16));
        vec![no_grad(|| x.conv(&w, &o)).to_dtype(DType::F32).to_vec()]
    });
}

/// Average pooling and resizing in one pass, up and down, of odd sizes; with their gradients.
#[test]
fn resampling_agrees_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(33);
    let x = Tensor::randn(&[2, 3, 37, 29], &mut rng, &cpu);
    for (kernel, stride, padding) in [([2, 2], [2, 2], [0, 0]), ([3, 5], [1, 2], [1, 2]), ([7, 1], [3, 1], [0, 0])] {
        compare(&format!("avg_pool {kernel:?}"), 1e-5, |d| {
            let x = x.to_device(d).requires_grad();
            with_gradients(x.avg_pool(&PoolOptions::new(&kernel).stride(&stride).padding(&padding)), &[&x])
        });
    }
    // With [2, 3] each output adds up so many values that some devices take a pass for each axis.
    for output in [[1, 1], [2, 3], [5, 7], [37, 3], [50, 40]] {
        compare(&format!("adaptive_avg_pool {output:?}"), 1e-5, |d| {
            let x = x.to_device(d).requires_grad();
            with_gradients(x.adaptive_avg_pool(&output), &[&x])
        });
    }
    for mode in [Interpolation::Nearest(Nearest::Floor), Interpolation::Linear, Interpolation::Cubic(-0.75)] {
        // The last two are whole vectors, with an integer scale and without.
        for size in [[74, 58], [51, 90], [11, 13], [74, 116], [58, 40]] {
            for antialias in [false, true] {
                let r = Resize { antialias, ..Resize::new(mode, Coordinates::HalfPixel) };
                compare(&format!("{mode:?} to {size:?}, antialias {antialias}"), 1e-5, |d| {
                    let x = x.to_device(d).requires_grad();
                    let y = x.resize_axes(&[(2, size[0], None), (3, size[1], None)], &r);
                    with_gradients(y, &[&x])
                });
            }
        }
    }
}

/// Averages against a plain loop, with what counts in the divisor and what does not.
#[test]
fn averages_divide_by_what_counts() {
    let cpu = Device::cpu();
    let (h, w) = (37usize, 32usize);
    let x = Tensor::randn(&[2, 3, h, w], &mut Rng::new(35), &cpu);
    let v = x.to_vec();
    // Kernel, stride, padding and dilation of both axes; ceil mode.
    for (k, s, p, dil, ceil) in [
        ([3, 3], [1, 1], [1, 1], [1, 1], false),
        ([3, 2], [2, 2], [1, 1], [1, 1], true),
        ([2, 4], [3, 1], [0, 2], [2, 1], false),
        ([5, 7], [2, 3], [2, 3], [1, 1], true),
        ([9, 9], [1, 2], [4, 4], [1, 1], false),
    ] {
        for padded in [true, false] {
            let o = PoolOptions::new(&k).stride(&s).padding(&p).ceil_mode(ceil).count_include_pad(padded);
            let o = PoolOptions { dilation: dil.to_vec(), ..o };
            for d in devices().iter().chain([&cpu]) {
                let y = x.to_device(d).avg_pool(&o);
                let (lh, lw) = (y.shape()[2], y.shape()[3]);
                for (i, got) in y.to_vec().into_iter().enumerate() {
                    let (plane, at) = (i / (lh * lw), [i / lw % lh, i % lw]);
                    let (mut sum, mut count) = (0.0f64, 0);
                    for t in 0..k[0] * k[1] {
                        let tap = [t / k[1], t % k[1]];
                        let [a, b] = [0, 1].map(|e| (at[e] * s[e] + tap[e] * dil[e]) as isize - p[e] as isize);
                        let inside = |a: isize, n: usize, pad: usize| a >= -(pad as isize) && a < (n + pad) as isize;
                        if inside(a, h, 0) && inside(b, w, 0) {
                            sum += v[(plane * h + a as usize) * w + b as usize] as f64;
                            count += 1;
                        } else if padded && inside(a, h, p[0]) && inside(b, w, p[1]) {
                            count += 1;
                        }
                    }
                    let want = (sum / count as f64) as f32;
                    assert!((got - want).abs() < 1e-5, "{d:?} {k:?} {s:?} {p:?} ceil {ceil} padded {padded}: {i}: {got} {want}");
                }
            }
        }
    }
}

/// The divisor goes in the pass that adds up: a second one over the image took as long again.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn averages_with_padding_take_one_pass() {
    for d in devices().iter().filter(|d| ["cuda", "hip", "opencl", "gpu"].iter().any(|k| d.id().starts_with(k))) {
        let x = Tensor::randn(&[2, 8, 64, 64], &mut Rng::new(36), d);
        for padded in [true, false] {
            let o = PoolOptions::new(&[3, 3]).stride(&[1, 1]).padding(&[1, 1]).count_include_pad(padded);
            let launches = || {
                let (_, report) = forja::profile::Profile::new(d).run(|| x.avg_pool(&o)).unwrap();
                report.kernels.iter().filter(|k| !k.kernel.contains("load")).map(|k| k.launches).sum::<u64>()
            };
            // What other tests left to be fused may run inside this one, which only adds launches.
            let fewest = (0..100).map(|_| launches()).find(|&n| n <= 1);
            assert!(fewest.is_some(), "{d:?}, padded {padded}: {}", launches());
        }
    }
}

/// A value that is not finite reaches the outputs that read it and no other.
#[test]
fn resampling_keeps_what_is_not_finite_in_place() {
    for d in devices().iter().chain([&Device::cpu()]) {
        let mut v = vec![1.0f32; 8 * 8];
        v[2 * 8 + 3] = f32::NAN;
        v[6 * 8 + 6] = f32::INFINITY;
        let x = Tensor::from_vec(v, &[1, 1, 8, 8], d);
        let pooled = x.avg_pool(&PoolOptions::new(&[2, 2]).stride(&[2, 2])).to_vec();
        for (i, p) in pooled.iter().enumerate() {
            match i {
                5 => assert!(p.is_nan(), "{d:?}: {pooled:?}"),
                15 => assert_eq!(*p, f32::INFINITY, "{d:?}"),
                _ => assert_eq!(*p, 1.0, "{d:?}: {pooled:?}"),
            }
        }
    }
}

/// Groups on the CPU against each one by itself, in every pass and with few and many threads: strides,
/// one axis, more groups than threads and fewer, and a kernel gradient that is added up in parts.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn groups_on_the_cpu_agree_with_each_one_alone() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(34);
    let o = ConvOptions::default;
    let cases: [(&[usize], &[usize], usize, ConvOptions); 6] = [
        (&[3, 32, 29, 31], &[64, 1, 3, 3], 32, o().padding(&[1, 1])),
        (&[2, 24, 29, 31], &[16, 3, 3, 3], 8, o().padding(&[1, 1]).stride(&[2, 2])),
        (&[5, 6, 40, 23], &[10, 3, 5, 2], 2, o().padding(&[2, 0])),
        (&[1, 6, 9, 9], &[3, 2, 1, 1], 3, o()),
        (&[2, 12, 500], &[8, 3, 9], 4, o().padding(&[4])),
        (&[4, 6, 64, 64], &[4, 3, 3, 3], 2, o().stride(&[3, 3])),
    ];
    for (xs, ws, groups, o) in cases {
        let (x, w) = (Tensor::randn(xs, &mut rng, &cpu), Tensor::randn(ws, &mut rng, &cpu));
        let (cg, og) = (xs[1] / groups, ws[0] / groups);
        for threads in [1, 3, 16] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| {
                let [x, w] = [&x, &w].map(|t| t.requires_grad());
                let y = x.conv(&w, &o.clone().groups(groups));
                let r = Tensor::randn(y.shape(), &mut Rng::new(12), &cpu);
                let grads = (&y * &r).sum().backward();
                let got = [y.clone(), grads.get(&x).unwrap().clone(), grads.get(&w).unwrap().clone()];
                for g in 0..groups {
                    let one = [x.detach().narrow(1, g * cg, cg), w.detach().narrow(0, g * og, og)];
                    let [x, w] = one.map(|t| t.requires_grad());
                    let y = x.conv(&w, &o);
                    let grads = (&y * &r.narrow(1, g * og, og)).sum().backward();
                    let want = [y.clone(), grads.get(&x).unwrap().clone(), grads.get(&w).unwrap().clone()];
                    let part = [got[0].narrow(1, g * og, og), got[1].narrow(1, g * cg, cg), got[2].narrow(0, g * og, og)];
                    for (i, (a, b)) in part.iter().zip(&want).enumerate() {
                        let e = error(&a.to_vec(), &b.to_vec());
                        assert!(e < 1e-5, "{xs:?} * {ws:?}, group {g}, result {i}, {threads} threads: error {e}");
                    }
                }
            });
        }
    }
}

/// Every way to take the largest value of a window against a loop, with its gradient: one axis, kernels
/// that are not square, windows apart and overlapping, padding, ties, NaN and infinities.
#[test]
fn max_pooling_agrees_with_a_loop() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(35);
    let cases: [(&[usize], &[usize], usize, usize); 16] = [
        (&[2, 3, 1, 50], &[1, 2], 2, 0),
        (&[2, 3, 1, 51], &[1, 5], 1, 2),
        (&[1, 2, 1, 40], &[1, 3], 4, 1),
        (&[1, 1, 1, 7], &[1, 7], 1, 0),
        (&[2, 2, 13, 17], &[5, 5], 1, 2),
        (&[2, 2, 13, 17], &[2, 9], 1, 0),
        (&[2, 2, 13, 17], &[7, 3], 1, 1),
        (&[2, 2, 13, 17], &[3, 2], 2, 1),
        (&[1, 2, 6, 5], &[6, 5], 1, 0),
        (&[1, 2, 9, 9], &[1, 1], 1, 0),
        // Down and then across, and more lines than an item gives.
        (&[2, 2, 13, 17], &[7, 7], 1, 3),
        (&[2, 3, 14, 11], &[3, 3], 1, 1),
        (&[1, 2, 40, 33], &[9, 5], 1, 2),
        // Side by side to the end of the image, and with a rest that is in none.
        (&[2, 3, 12, 18], &[2, 2], 2, 0),
        (&[2, 3, 12, 18], &[3, 3], 3, 0),
        (&[2, 3, 13, 18], &[2, 2], 2, 0),
    ];
    for (shape, kernel, stride, pad) in cases {
        let line = kernel[0] == 1 && shape[2] == 1;
        for special in [false, true] {
            let mut v = (&Tensor::randn(shape, &mut rng, &cpu) * 2.0).floor().to_vec();
            if special {
                let last = v.len() - 1;
                (v[1], v[last / 2]) = (f32::NAN, f32::INFINITY);
                // Beside padding it would tie with it.
                if pad == 0 {
                    v[last] = f32::NEG_INFINITY;
                }
            }
            let (h, w) = (shape[2], shape[3]);
            let ph = if line { 0 } else { pad };
            let (lh, lw) = ((h + 2 * ph - kernel[0]) / stride + 1, (w + 2 * pad - kernel[1]) / stride + 1);
            let (mut want, mut grad) = (vec![], vec![0.0f32; v.len()]);
            for plane in 0..shape[0] * shape[1] {
                for l in 0..lh * lw {
                    let (y0, x0) = (l / lw * stride, l % lw * stride);
                    let inside: Vec<usize> = (0..kernel[0] * kernel[1])
                        .map(|k| (y0 + k / kernel[1], x0 + k % kernel[1]))
                        .filter(|&(y, x)| y >= ph && y < h + ph && x >= pad && x < w + pad)
                        .map(|(y, x)| (plane * h + y - ph) * w + x - pad)
                        .collect();
                    let nan = inside.iter().any(|&i| v[i].is_nan());
                    let m = inside.iter().map(|&i| v[i]).fold(f32::NEG_INFINITY, f32::max);
                    let m = if nan { f32::NAN } else { m };
                    let ties: Vec<usize> = inside.into_iter().filter(|&i| v[i] == m).collect();
                    ties.iter().for_each(|&i| grad[i] += (want.len() % 7) as f32 / ties.len() as f32);
                    want.push(m);
                }
            }
            for d in devices() {
                let o = PoolOptions::new(if line { &kernel[1..] } else { kernel });
                let o = if line { o.stride(&[stride]).padding(&[pad]) } else { o.stride(&[stride; 2]).padding(&[pad; 2]) };
                let x = Tensor::from_vec(v.clone(), shape, &d).requires_grad();
                let y = if line { x.reshape(&[shape[0], shape[1], w]).max_pool(&o) } else { x.max_pool(&o) };
                let what = format!("{shape:?}, kernel {kernel:?}, stride {stride}, padding {pad} on {d:?}");
                let same = |a: &[f32], b: &[f32], tolerance: f32| {
                    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() < tolerance)
                };
                assert!(same(&y.to_vec(), &want, 0.0), "values of {what}: {:?} instead of {want:?}", y.to_vec());
                let plain = x.detach();
                let z = if line { plain.reshape(&[shape[0], shape[1], w]).max_pool(&o) } else { plain.max_pool(&o) };
                assert!(same(&z.to_vec(), &want, 0.0), "without gradients, {what}: {:?} instead of {want:?}", z.to_vec());
                let g = Tensor::from_vec((0..want.len()).map(|i| (i % 7) as f32).collect(), y.shape(), &d);
                // Without the product of a NaN by its weight: only the gradient counts.
                let got = y.backward_with(&g).get(&x).unwrap().to_vec();
                assert!(same(&got, &grad, 1e-4), "gradient of {what}: {got:?} instead of {grad:?}");
            }
        }
    }
}

/// The position of the largest value of every window against a loop, and its value with the gradient:
/// strides and kernels that differ by axis, dilation, padding, ties, NaN; and the way back, where of
/// the values that land on the same place the last stays.
#[test]
fn positions_of_the_largest_agree_with_a_loop() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(36);
    // Kernel, stride, dilation and padding.
    let cases: [([usize; 4], [[usize; 2]; 4]); 6] = [
        ([2, 3, 12, 14], [[2, 2], [2, 2], [1, 1], [0, 0]]),
        ([2, 3, 13, 11], [[3, 3], [2, 1], [1, 1], [1, 1]]),
        ([1, 2, 13, 11], [[3, 2], [1, 3], [2, 3], [1, 0]]),
        ([1, 2, 7, 9], [[7, 9], [1, 1], [1, 1], [0, 0]]),
        ([1, 40, 5, 6], [[5, 1], [1, 1], [1, 1], [2, 0]]),
        ([2, 2, 1, 300], [[1, 5], [1, 3], [1, 2], [0, 2]]),
    ];
    for (shape, [k, s, dl, pad]) in cases {
        let [n, c, h, w] = shape;
        let mut v = (&Tensor::randn(&shape, &mut rng, &cpu) * 2.0).floor().to_vec();
        let middle = v.len() / 2;
        (v[3], v[4], v[middle]) = (f32::NAN, f32::NAN, f32::INFINITY);
        let count = |d: usize, size: usize| (size + 2 * pad[d] - dl[d] * (k[d] - 1) - 1) / s[d] + 1;
        let (lh, lw) = (count(0, h), count(1, w));
        let (mut at, mut grad) = (vec![], vec![0.0f32; v.len()]);
        let mut back = vec![0.0f32; v.len()];
        for i in 0..n * c * lh * lw {
            let plane = i / (lh * lw) * h * w;
            let mut best: Option<usize> = None;
            for t in 0..k[0] * k[1] {
                let y = (i / lw % lh * s[0] + t / k[1] * dl[0]).wrapping_sub(pad[0]);
                let x = (i % lw * s[1] + t % k[1] * dl[1]).wrapping_sub(pad[1]);
                if y < h && x < w {
                    let (e, j) = (v[plane + y * w + x], y * w + x);
                    if best.is_none_or(|b| e > v[plane + b] || e.is_nan() && !v[plane + b].is_nan()) {
                        best = Some(j);
                    }
                }
            }
            let j = best.unwrap();
            grad[plane + j] += (i % 5) as f32;
            back[plane + j] = i as f32;
            at.push(j as f32);
        }
        for d in devices() {
            let x = Tensor::from_vec(v.clone(), &shape, &d).requires_grad();
            let (y, i) = x.max_pool_with_indices(&PoolOptions::new(&k).stride(&s).dilation(&dl).padding(&pad));
            assert_eq!(i.shape(), [n, c, lh, lw]);
            assert_eq!(i.to_vec(), at, "positions of {k:?} by {s:?} on {shape:?}, {d:?}");
            let values = y.to_vec();
            let (z, j) = x.detach().max_pool_with_indices(&PoolOptions::new(&k).stride(&s).dilation(&dl).padding(&pad));
            assert_eq!(j.to_vec(), at, "positions without gradients of {k:?} by {s:?} on {shape:?}, {d:?}");
            let bits = |v: &[f32]| v.iter().map(|v| if v.is_nan() { 1 } else { v.to_bits() }).collect::<Vec<_>>();
            assert_eq!(bits(&z.to_vec()), bits(&values), "values without gradients of {k:?} by {s:?} on {shape:?}, {d:?}");
            let same = |i: usize| {
                let want = v[i / (lh * lw) * h * w + at[i] as usize];
                values[i] == want || values[i].is_nan() && want.is_nan()
            };
            assert!((0..at.len()).all(same), "values of {k:?} by {s:?} on {shape:?}, {d:?}");
            let g = Tensor::from_vec((0..at.len()).map(|i| (i % 5) as f32).collect(), y.shape(), &d);
            assert_eq!(y.backward_with(&g).get(&x).unwrap().to_vec(), grad, "gradient of {k:?} by {s:?} on {shape:?}, {d:?}");
            let numbers = Tensor::from_vec((0..at.len()).map(|i| i as f32).collect(), y.shape(), &d);
            assert_eq!(numbers.max_unpool(&i, &[h, w]).to_vec(), back, "back from {k:?} by {s:?} on {shape:?}, {d:?}");
        }
    }
}

/// Products of matrices of whole numbers, which are exact: every size around the edges of a tile, of a
/// group and of a part of the inner axis, stored in any order, with several matrices.
#[test]
fn products_of_whole_numbers_are_exact() {
    let sizes = [
        [1, 5, 7, 6],
        [3, 64, 16, 128],
        [2, 65, 17, 129],
        [1, 127, 34, 131],
        [2, 66, 4, 37],
        [1, 33, 1, 260],
        [1, 130, 130, 5],
        [5, 40, 300, 33],
        [1, 40, 1029, 36],
        [1, 33, 4096, 47],
        [1, 260, 100, 257],
        [40, 7, 12, 9],
        // Whole groups of the kernel for a small result of the first one turned.
        [1, 144, 256, 128],
        [1, 96, 352, 192],
    ];
    for dev in devices() {
        for [batch, m, k, n] in sizes {
            for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
                let numbers = |step: usize| (0..batch * m.max(n) * k).map(move |i| ((i * step + i / 7) % 9) as f32 - 4.0);
                let (a, b): (Vec<f32>, Vec<f32>) =
                    (numbers(5).take(batch * m * k).collect(), numbers(7).take(batch * k * n).collect());
                let mut want = vec![0.0f32; batch * m * n];
                for (at, y) in want.iter_mut().enumerate() {
                    let (z, i, j) = (at / (m * n), at / n % m, at % n);
                    *y = (0..k)
                        .map(|l| {
                            let x = a[z * m * k + if ta { l * m + i } else { i * k + l }];
                            x * b[z * k * n + if tb { j * k + l } else { l * n + j }]
                        })
                        .sum();
                }
                let shape = |rows: usize, columns: usize, turned| if turned { [batch, columns, rows] } else { [batch, rows, columns] };
                let a = Tensor::from_vec(a, &shape(m, k, ta), &dev);
                let b = Tensor::from_vec(b, &shape(k, n, tb), &dev);
                let got = a.matmul_transposed(&b, ta, tb).to_vec();
                let wrong = got.iter().zip(&want).position(|(g, w)| g != w);
                assert_eq!(wrong, None, "{dev:?} {batch}x{m}x{k}x{n} {ta} {tb}");
            }
        }
    }
}

/// An infinity or a NaN reaches its own row or column and no other, also next to the end of the axes.
#[test]
fn products_keep_infinities_in_their_row() {
    for dev in devices() {
        for (m, k, n) in [(70, 50, 130), (64, 48, 128)] {
            let mut a = vec![1.0f32; m * k];
            let mut b = vec![1.0f32; k * n];
            a[(m - 1) * k + k - 1] = f32::INFINITY;
            b[(k - 1) * n + n - 1] = f32::NAN;
            let y = Tensor::from_vec(a, &[m, k], &dev).matmul(&Tensor::from_vec(b, &[k, n], &dev)).to_vec();
            for (at, v) in y.iter().enumerate() {
                let right = match (at / n == m - 1, at % n == n - 1) {
                    (_, true) => v.is_nan(),
                    (true, _) => *v == f32::INFINITY,
                    _ => *v == k as f32,
                };
                assert!(right, "{dev:?} {m}x{k}x{n}: {v} at {}, {}", at / n, at % n);
            }
        }
    }
}

/// The kernel with tiles in shared memory, 3 times faster than one that reads its operands in place.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn vulkan_products_go_through_shared_memory() {
    for dev in devices().into_iter().filter(|d| d.id().starts_with("gpu")) {
        let mut rng = Rng::new(28);
        let x = Tensor::randn(&[301, 303], &mut rng, &dev);
        let (_, report) = forja::profile::Profile::new(&dev).run(|| x.matmul_transposed(&x, true, false).to_vec()).unwrap();
        let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
        assert!(names.iter().any(|n| n.starts_with("product_")), "{dev:?} ran {names:?}");
        if dev.name().contains("NVIDIA") && dev.name().contains("(Vulkan)") {
            // The gradient of the weights of a small layer took up to half as long again there.
            let (z, x) = (Tensor::randn(&[1024, 384], &mut rng, &dev), Tensor::randn(&[1024, 128], &mut rng, &dev));
            let (_, report) = forja::profile::Profile::new(&dev).run(|| z.matmul_transposed(&x, true, false).to_vec()).unwrap();
            let names: Vec<&str> = report.kernels.iter().map(|k| k.kernel.as_str()).collect();
            assert!(names.contains(&"product_turned"), "{dev:?} ran {names:?}");
        }
    }
}

/// What reads images at fractional positions in one pass against the composition that gradients use:
/// points on elements, on the edges, outside, far away and not finite; boxes with samples outside, with
/// none, and with as many as their size asks for.
#[test]
fn samples_in_one_pass_agree_with_the_composition() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(37);
    let mut r = |shape: &[usize]| Tensor::randn(shape, &mut rng, &cpu);
    let x = r(&[2, 6, 9, 13]);
    let mut grid = (&r(&[2, 11, 7, 2]) * 0.8).to_vec();
    let odd = [-1.0, 1.0, 0.0, 1e30, -1e30, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.2, -1.2, 1.0769231, -1.1111112];
    grid[..odd.len()].copy_from_slice(&odd);
    let grid = Tensor::from_vec(grid, &[2, 11, 7, 2], &cpu);
    let (w, offset, mask) = (r(&[4, 3, 3, 2]), &r(&[2, 24, 9, 14]) * 3.0, r(&[2, 12, 9, 14]));
    #[rustfmt::skip]
    let boxes = [0.0, 0.0, 12.0, 8.0, 3.3, 2.1, 9.7, 4.4, -5.0, -3.0, 4.0, 20.0, 6.0, 5.0, 6.0, 5.0, 30.0, 30.0, 40.0, 41.0, 8.0, 7.0, 2.0, 1.0];
    let boxes = Tensor::from_vec(boxes.to_vec(), &[6, 4], &cpu);
    for d in devices() {
        let near = |what: &str, y: Tensor, z: Tensor| {
            assert_eq!(y.shape(), z.shape());
            let (y, z) = (y.to_vec(), z.to_vec());
            // `error` does not see them.
            let odd = [&y, &z].map(|v| (0..v.len()).filter(|&i| !v[i].is_finite()).take(9).collect::<Vec<_>>());
            assert!(odd.iter().all(Vec::is_empty), "{what} on {d:?} is not finite: {odd:?}");
            let e = error(&y, &z);
            assert!(e < 2e-5, "{what} on {d:?}: error {e}");
        };
        let on = |t: &Tensor| t.to_device(&d);
        let (x, grid) = (on(&x), on(&grid));
        for padding in [GridPadding::Zeros, GridPadding::Border, GridPadding::Reflection] {
            for corners in [false, true] {
                for mode in [GridMode::Nearest, GridMode::Linear, GridMode::Cubic] {
                    // A grid with gradients takes the composition.
                    let run = |x: &Tensor, grid: &Tensor| x.grid_sample(grid, mode, padding, corners);
                    // All of it, and an axis of one element.
                    for x in [x.clone(), &x.narrow(2, 4, 1) + 0.0] {
                        let what = format!("grid_sample {mode:?} {padding:?} {corners} of {:?}", x.shape());
                        let (one, many) = (grid.detach(), grid.detach().requires_grad());
                        near(&what, run(&x, &one), run(&x, &many));
                        let x = x.detach().requires_grad();
                        let slopes = |grid: &Tensor| {
                            let y = run(&x, grid);
                            let g = Tensor::arange(0, y.len() as i32, 1, &d).to_dtype(DType::F32).reshape(y.shape());
                            y.backward_with(&(&g.sin() + 0.1)).get(&x).unwrap().clone()
                        };
                        near(&format!("gradient of {what}"), slopes(&one), slopes(&many));
                    }
                }
            }
        }
        let o = ConvOptions::default().padding(&[1, 1]).groups(2);
        let run = |x: &Tensor| x.deform_conv(&on(&w), &on(&offset), Some(&on(&mask)), &o);
        near("deform_conv", run(&x), run(&x.requires_grad()));
        for (sampling_ratio, aligned) in [(2, true), (0, true), (0, false), (3, false)] {
            let o = RoiAlign { sampling_ratio, aligned, spatial_scale: 0.9, ..RoiAlign::new((3, 2)) };
            let run = |x: &Tensor| x.roi_align(&on(&boxes), &[0, 1, 1, 0, 1, 0], &o);
            near(&format!("roi_align {sampling_ratio} {aligned}"), run(&x), run(&x.requires_grad()));
        }
        for (corners, size) in [(false, [2, 1, 5, 8]), (true, [2, 1, 5, 8]), (false, [2, 1, 1, 3]), (true, [2, 1, 7, 1])] {
            let run = |t: &Tensor| Tensor::affine_grid(t, &size, corners);
            let theta = x.narrow(2, 0, 1).reshape(&[2, 6 * 13]).narrow(1, 0, 6).reshape(&[2, 2, 3]);
            near(&format!("affine_grid {size:?} {corners}"), run(&theta), run(&theta.detach().requires_grad()));
        }
        // Several values on the same place, and places without any.
        let (n, at) = (48, (0..48).map(|i| (i * 7 + i / 9) % 40).collect::<Vec<i32>>());
        let v = on(&Tensor::from_vec((1..=n).map(|i| i as f32).collect(), &[2, 2, 3, 4], &cpu));
        let at = Tensor::from_i32(at, &[2, 2, 3, 4], &d);
        near("max_unpool", v.max_unpool(&at, &[5, 8]), v.requires_grad().max_unpool(&at, &[5, 8]));
    }
}

/// Places that repeat take the last of their values, also next to planes where none does, and places out of
/// the plane count as its ends.
#[test]
fn unpooling_keeps_the_last_of_repeated_places() {
    let mut rng = Rng::new(41);
    let (planes, n, plane) = (6, 500, 1200);
    for repeats in [false, true] {
        let draw = Tensor::uniform(&[planes, plane], 0.0, 1.0, &mut rng, &Device::cpu()).to_vec();
        let mut at = vec![];
        for line in draw.chunks(plane) {
            // The order of random numbers: places that are all different.
            let mut order: Vec<i32> = (0..plane as i32).collect();
            order.sort_by(|&a, &b| line[a as usize].total_cmp(&line[b as usize]));
            at.extend_from_slice(&order[..n]);
        }
        if repeats {
            (0..n).for_each(|k| at[3 * n + k] /= 7);
        }
        let v: Vec<f32> = (0..planes * n).map(|k| k as f32 + 1.0).collect();
        let mut want = vec![0.0; planes * plane];
        for (k, (&p, &v)) in at.iter().zip(&v).enumerate() {
            want[k / n * plane + p as usize] = v;
        }
        for d in devices() {
            let shape = [2, planes / 2, 20, n / 20];
            let (at, v) = (Tensor::from_i32(at.clone(), &shape, &d), Tensor::from_vec(v.clone(), &shape, &d));
            assert_eq!(v.max_unpool(&at, &[30, plane / 30]).to_vec(), want, "repeats {repeats} on {d:?}");
        }
    }
}

/// Averages of whole blocks, with sizes on both sides of what takes a launch of its own.
#[test]
fn averages_of_blocks_agree_with_a_loop() {
    let mut rng = Rng::new(43);
    let cases = [([4, 60, 32, 48], [1, 1]), ([2, 30, 56, 80], [7, 5]), ([2, 30, 56, 82], [7, 1]), ([1, 3, 64, 64], [2, 2]), ([3, 70, 1, 512], [1, 2]), ([2, 5, 45, 64], [3, 1])];
    for (shape, [oh, ow]) in cases {
        let v = (&Tensor::randn(&shape, &mut rng, &Device::cpu()) + 0.3).to_vec();
        let [n, c, h, w] = shape;
        let (kh, kw) = (h / oh, w / ow);
        let mean = |i: usize| {
            let corner = (i / ow / oh * h + i / ow % oh * kh) * w + i % ow * kw;
            let sum: f64 = (0..kh * kw).map(|k| v[corner + k / kw * w + k % kw] as f64).sum();
            (sum / (kh * kw) as f64) as f32
        };
        let want: Vec<f32> = (0..n * c * oh * ow).map(mean).collect();
        for d in devices() {
            let x = Tensor::from_vec(v.clone(), &shape, &d).requires_grad();
            let y = x.adaptive_avg_pool(&[oh, ow]);
            let e = error(&y.to_vec(), &want);
            assert!(e < 1e-5, "averages {shape:?} to {oh}x{ow} on {d:?}: error {e}");
            let g = y.sum().backward().get(&x).unwrap().to_vec();
            let part = 1.0 / (kh * kw) as f32;
            assert!(g.iter().all(|g| (g - part).abs() < 1e-6 * part.max(1e-3)), "gradient of {shape:?} on {d:?}");
        }
    }
}

/// The gradient of the image of `grid_sample` against the bilinear weights in a loop: several images, more
/// rows than two bytes count, a number of channels that is no multiple of what an item takes, and points
/// that are out of the image, some or all of them.
#[test]
fn gradients_of_samples_agree_with_a_loop() {
    let mut rng = Rng::new(47);
    for ([n, c, h, w], points, reach) in [([2, 5, 9, 7], 60, 1.5), ([3, 9, 160, 150], 4000, 1.1), ([2, 3, 6, 6], 40, 0.9), ([2, 3, 6, 6], 40, -3.0)] {
        // A negative reach leaves all of them outside.
        let (low, high) = if reach < 0.0 { (2.0, 3.0) } else { (-reach, reach) };
        let grid = Tensor::uniform(&[n, 1, points, 2], low, high, &mut rng, &Device::cpu()).to_vec();
        let g = Tensor::randn(&[n, c, 1, points], &mut rng, &Device::cpu()).to_vec();
        let mut want = vec![0f64; n * c * h * w];
        for (k, at) in grid.chunks(2).enumerate() {
            let [x, y] = [(at[0], w), (at[1], h)].map(|(v, size)| ((v as f64 + 1.0) * size as f64 - 1.0) / 2.0);
            for tap in 0..4 {
                let (yy, xx) = (y.floor() + (tap / 2) as f64, x.floor() + (tap % 2) as f64);
                if yy < 0.0 || xx < 0.0 || yy >= h as f64 || xx >= w as f64 {
                    continue;
                }
                let share = (1.0 - (y - yy).abs()) * (1.0 - (x - xx).abs());
                for ch in 0..c {
                    let value = g[(k / points * c + ch) * points + k % points] as f64;
                    want[((k / points * c + ch) * h + yy as usize) * w + xx as usize] += share * value;
                }
            }
        }
        let want: Vec<f32> = want.into_iter().map(|v| v as f32).collect();
        for d in devices() {
            let x = Tensor::zeros(&[n, c, h, w], &d).requires_grad();
            let grid = Tensor::from_vec(grid.clone(), &[n, 1, points, 2], &d);
            let y = x.grid_sample(&grid, GridMode::Linear, GridPadding::Zeros, false);
            let got = y.backward_with(&Tensor::from_vec(g.clone(), &[n, c, 1, points], &d)).get(&x).unwrap().to_vec();
            let e = if reach < 0.0 { got.iter().fold(0.0, |m: f32, v| m.max(v.abs())) } else { error(&got, &want) };
            assert!(e < 2e-5, "{n}x{c}x{h}x{w}, {points} points to {reach} on {d:?}: error {e}");
        }
    }
}

/// As many channels in as out, without groups: the kernels of strips wrote a second image after the result with 16 of
/// them, and nothing with 4 where the GPU shares the memory of the host.
#[test]
fn convolutions_of_few_channels_stay_in_their_place() {
    let (mut rng, cpu) = (Rng::new(11), Device::cpu());
    for dev in devices() {
        for (c, n, h, w) in [(4, 1, 100, 100), (4, 2, 7, 9), (8, 1, 100, 100), (16, 1, 626, 16), (16, 1, 100, 100), (16, 2, 64, 96)] {
            let x = Tensor::randn(&[n, c, h, w], &mut rng, &cpu);
            let k = Tensor::randn(&[c, c, 3, 3], &mut rng, &cpu);
            let run = |dev: &Device| {
                let (x, k) = (x.to_device(dev).requires_grad(), k.to_device(dev));
                let y = x.conv2d(&k, 1, 1);
                let g = (&y * &y).sum().backward().get(&x).unwrap().to_vec();
                [y.to_vec(), g]
            };
            // What is next to the result in memory.
            let near: Vec<Tensor> = (0..24).map(|i| Tensor::full(i as f32, &[n * c * h * w], &dev)).collect();
            near.iter().for_each(|t| drop(t.to_vec()));
            let near: Vec<Tensor> = near.into_iter().enumerate().filter(|(i, _)| i % 2 == 0).map(|(_, t)| t).collect();
            for (got, want) in run(&dev).iter().zip(run(&cpu)) {
                let most = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                let far = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, |m, v| if v > m || v.is_nan() { v } else { m });
                assert!(far <= 1e-5 * most, "{} {c} channels, {n}x{h}x{w}: {far} of {most}", dev.name());
            }
            for (i, t) in near.iter().enumerate() {
                assert!(t.to_vec().iter().all(|v| *v == 2. * i as f32), "{} {c} channels, {n}x{h}x{w}: wrote outside", dev.name());
            }
        }
    }
}
