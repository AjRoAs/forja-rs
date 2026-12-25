//! Storage types on the CPU and on every GPU. Quantized formats are compared with ggml, through
//! fixtures from scripts/gen_ggml_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, clippy::eq_op))]

use forja::nn::{Linear, Module, Param};
use forja::optim::AdamW;
use forja::{DType, Device, Rng, Status, Tensor, io, no_grad};
use half::{bf16, f16};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const FIXTURES: &[u8] = include_bytes!("data/ggml.safetensors");
const PACKED: [(&str, DType); 24] = [
    ("q8_0", DType::Q8_0),
    ("q4_0", DType::Q4_0),
    ("q4_1", DType::Q4_1),
    ("q5_0", DType::Q5_0),
    ("q5_1", DType::Q5_1),
    ("q4_k", DType::Q4K),
    ("q5_k", DType::Q5K),
    ("q6_k", DType::Q6K),
    ("q2_k", DType::Q2K),
    ("q3_k", DType::Q3K),
    ("iq4_nl", DType::IQ4_NL),
    ("iq4_xs", DType::IQ4_XS),
    ("mxfp4", DType::MXFP4),
    ("tq1_0", DType::TQ1_0),
    ("tq2_0", DType::TQ2_0),
    ("iq1_s", DType::IQ1_S),
    ("iq1_m", DType::IQ1_M),
    ("iq2_xxs", DType::IQ2_XXS),
    ("iq2_xs", DType::IQ2_XS),
    ("iq2_s", DType::IQ2_S),
    ("iq3_xxs", DType::IQ3_XXS),
    ("iq3_s", DType::IQ3_S),
    ("f16", DType::F16),
    ("bf16", DType::BF16),
];

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or(fixed.map(String::from))
}

/// `t` in this type, with an importance matrix of ones where the format needs one.
fn pack(t: &Tensor, dtype: DType) -> Tensor {
    if dtype.needs_importance() {
        t.quantize(dtype, Some(&vec![1.0; *t.shape().last().unwrap()]))
    } else {
        t.to_dtype(dtype)
    }
}

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => {
            let usable = Device::list()
                .into_iter()
                .filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

/// Whether products with quantized weights run on the CPU, which rounds activations to 8 bits.
fn on_host(dev: &Device) -> bool {
    // Also the CPU of a server, whose name begins as that of this one.
    dev.name().starts_with("CPU (") || dev.name().contains("operations on the CPU")
}

/// How much more the products of a format may lose than those of 4 bits or more: with 2-bit,
/// ternary and grid weights, rounding the activations to 8 bits moves ggml's own product up to 1.1 % away
/// from the exact one.
fn loose(dtype: DType) -> f32 {
    match dtype {
        DType::Q2K | DType::TQ1_0 | DType::TQ2_0 => 1.5,
        _ if dtype.is_grid() => 1.5,
        _ => 1.0,
    }
}

/// Largest difference relative to the largest value of `want`.
fn error(got: &Tensor, want: &[f32]) -> f32 {
    let got = got.to_vec();
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).map(|(g, w)| (g - w).abs() / scale);
    // Unlike `f32::max`, keeps NaN.
    diff.fold(0.0, |m, d| if d <= m { m } else { d })
}

#[test]
fn quantized_formats_match_ggml() {
    let cpu = Device::cpu();
    let fx = io::from_bytes(FIXTURES, &cpu).unwrap();
    let (w, x) = (&fx["w"], &fx["x"]);
    let importance = [&fx["importance"], &fx["edge_importance"]].map(Tensor::to_vec);
    let (mut misplaced, mut weighted) = (0, 0);
    for (name, dtype) in PACKED {
        let encode = |t: &Tensor, importance: &[f32]| {
            if dtype.is_grid() {
                t.quantize(dtype, Some(importance)).to_bytes()
            } else {
                t.to_dtype(dtype).to_bytes()
            }
        };
        let bytes = fx[&format!("{name}.bytes")].to_bytes();
        let values = fx[&format!("{name}.values")].to_vec();
        let product = fx[&format!("{name}.product")].to_vec();
        assert_eq!(encode(w, &importance[0]), bytes, "{name} encoding");
        let (elements, size) = dtype.block();
        let mut same = |values: &Tensor, ours: Vec<u8>, ggml: Vec<u8>, case: &str| {
            assert_eq!(ours.len(), ggml.len());
            let x = values.to_vec();
            let blocks = ours.chunks(size).zip(ggml.chunks(size));
            for (i, ((a, b), x)) in blocks.zip(x.chunks(elements)).enumerate() {
                if dtype == DType::IQ3_S && zeros_before_the_end(x) {
                    misplaced += 1;
                    let lost = |bytes: &[u8]| {
                        let t = Tensor::from_bytes(bytes, &[elements], dtype, &cpu).to_vec();
                        t.iter().zip(x).map(|(t, x)| (t - x).powi(2)).sum::<f32>()
                    };
                    assert!(lost(a) < lost(b), "{} and {}", lost(a), lost(b));
                    continue;
                }
                assert_eq!(a, b, "{name} encoding of block {i}, {case}");
            }
        };
        let edge = &fx["edge"];
        let ggml = |case: &str| fx[&format!("{name}.{case}")].to_bytes();
        same(
            edge,
            encode(edge, &importance[1]),
            ggml("edge"),
            "edge cases",
        );
        if dtype.is_grid() && !dtype.needs_importance() {
            let all = Tensor::cat(&[w, edge], 0);
            let ours = all.to_dtype(dtype).to_bytes();
            same(&all, ours, ggml("plain"), "without importances");
        }
        if fx.contains_key(&format!("{name}.weighted")) {
            weighted += 1;
            for (t, q, case) in [
                (w, &importance[0], "weighted"),
                (edge, &importance[1], "weighted_edge"),
            ] {
                let ours = t.quantize(dtype, Some(q)).to_bytes();
                same(t, ours, ggml(case), case);
            }
        } else if dtype.is_quantized() && !dtype.is_grid() {
            // Nothing to choose: the matrix changes nothing.
            let ours = w.quantize(dtype, Some(&importance[0])).to_bytes();
            assert_eq!(ours, bytes, "{name} with importances");
        }
        // Up to 8 activation rows take another path on the CPU than more.
        let exact = |x: &Tensor| {
            x.matmul_t(&Tensor::from_vec(values.clone(), w.shape(), &cpu))
                .to_vec()
        };
        for dev in devices() {
            let q = Tensor::from_bytes(&bytes, w.shape(), dtype, &dev);
            assert_eq!(q.to_bytes(), bytes);
            assert_eq!(q.to_vec(), values, "{name} values on {dev:?}");
            for rows in [1, 3, 8, 17] {
                let x = x.narrow(0, 0, rows);
                let y = x.to_device(&dev).matmul_t(&q);
                assert_eq!(y.dtype(), DType::F32);
                // ggml rounds activations to 8 bits, with the scale of blocks of 32 in half
                // precision and that of blocks of 256 in f32. The CPU does the same; GPUs do not
                // round them at all, and ggml rounds them to bf16 for a bf16 product.
                let ggml = error(&y, &product[..y.len()]);
                let loose = loose(dtype);
                let limit = match (on_host(&dev), dtype) {
                    // WebAssembly has no fused multiply-add, and without `std` none is used.
                    (_, DType::F16) => {
                        if cfg!(any(target_arch = "wasm32", not(feature = "std"))) {
                            2e-6
                        } else {
                            1e-6
                        }
                    }
                    (_, DType::BF16) => 5e-3,
                    (true, _) => 1e-6,
                    _ => 1e-2 * loose,
                };
                assert!(
                    ggml < limit,
                    "{name} x{rows} on {dev:?}: {ggml:e} from ggml"
                );
                let e = error(&y, &exact(&x));
                let limit = if on_host(&dev) && dtype.is_quantized() {
                    1e-2 * loose
                } else {
                    2e-6
                };
                assert!(e < limit, "{name} x{rows} on {dev:?}: {e:e} from exact");
            }
        }
    }
    assert_eq!(misplaced, 2, "one block, with and without importances");
    assert_eq!(weighted, 11, "formats that take importances without a grid");
}

/// Whether 32 zeros come before other values in a block. ggml then writes what follows in the wrong
/// place in `IQ3_S`, which loses the values, and forja does not do the same.
fn zeros_before_the_end(block: &[f32]) -> bool {
    let zero = |run: &[f32]| run.iter().all(|&v| v == 0.0);
    let runs = block.chunks(32).map(zero);
    runs.skip_while(|zero| !zero).any(|zero| !zero)
}

/// Every point of every grid, every pattern of signs and every scale, which random weights would
/// not reach: blocks of random bytes, read by the CPU and by the other devices.
#[test]
fn grid_blocks_of_any_bytes_read_the_same_everywhere() {
    let mut rng = Rng::new(27);
    for (_, dtype) in PACKED.into_iter().filter(|(_, t)| t.is_grid()) {
        let (elements, size) = dtype.block();
        let blocks = 600;
        let mut bytes: Vec<u8> = (0..blocks * size).map(|_| rng.next_u64() as u8).collect();
        for b in bytes.chunks_mut(size) {
            // A scale of moderate size, not NaN: 2^-3 to 2^4.
            if dtype == DType::IQ1_M {
                b[55] = b[55] & 0x0f | 0x30;
            } else {
                b[1] = b[1] & 0x8f | 0x30;
            }
        }
        let shape = [blocks / 4, 4 * elements];
        let on_cpu = Tensor::from_bytes(&bytes, &shape, dtype, &Device::cpu());
        let want = on_cpu.to_vec();
        let x = Tensor::randn(&[3, shape[1]], &mut rng, &Device::cpu());
        let wide = Tensor::from_vec(want.clone(), &shape, &Device::cpu());
        let product = x.matmul_t(&wide).to_vec();
        for dev in devices() {
            let t = on_cpu.to_device(&dev);
            assert_eq!(t.to_vec(), want, "{dtype:?} on {dev:?}");
            let e = error(&x.to_device(&dev).matmul_t(&t), &product);
            let limit = if on_host(&dev) { 2e-2 } else { 2e-6 };
            assert!(e < limit, "{dtype:?} on {dev:?}: error {e:e}");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))] // A panic ends the program there.
#[test]
fn importance_matrices_are_checked() {
    let w = Tensor::randn(&[2, 256], &mut Rng::new(28), &Device::cpu());
    let message = |f: &dyn Fn() -> Tensor| -> String {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_err();
        match panic.downcast::<String>() {
            Ok(text) => *text,
            Err(panic) => panic.downcast_ref::<&str>().unwrap().to_string(),
        }
    };
    let ones = [1.0f32; 256];
    for dtype in DType::ALL.into_iter().filter(|t| t.needs_importance()) {
        let text = message(&|| w.to_dtype(dtype));
        assert!(text.contains("needs an importance matrix"), "{text}");
    }
    let text = message(&|| w.quantize(DType::IQ2_S, Some(&ones[..255])));
    assert!(text.contains("a value per element"), "{text}");
    let text = message(&|| w.quantize(DType::IQ2_S, Some(&[f32::NAN; 256])));
    assert!(text.contains("finite"), "{text}");
    let text = message(&|| (&w / 0.0).quantize(DType::IQ3_S, None));
    assert!(text.contains("NaN or infinity"), "{text}");

    // Elements that matter more lose less.
    let param = Param::new(&w);
    let uneven: Vec<f32> = (0..256)
        .map(|i| if i % 2 == 0 { 100.0 } else { 1.0 })
        .collect();
    param.quantize(DType::IQ2_XXS, Some(&uneven));
    assert_eq!(param.get().dtype(), DType::IQ2_XXS);
    let lost = (&param.get().to_dtype(DType::F32) - &w).square().to_vec();
    let half = |odd: usize| lost.iter().skip(odd).step_by(2).sum::<f32>();
    assert!(half(0) < 0.8 * half(1), "{} and {}", half(0), half(1));
}

/// Sizes that need several groups, tasks and tiles, and half-precision rows of odd length.
#[test]
fn products_with_packed_weights_agree_with_wide_ones() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(21);
    for (_, dtype) in PACKED {
        // An odd number of blocks of 32 per row: GPUs read MXFP4 blocks in pairs.
        let k = match dtype.block().0 {
            256 => 1280,
            32 => 1312,
            _ => 777,
        };
        let w = pack(&Tensor::randn(&[131, k], &mut rng, &cpu), dtype);
        let wide = w.to_dtype(DType::F32);
        // GPUs take 1, 4, 8 or 16 rows at a time, and open the weights for many.
        for m in [1, 2, 6, 13, 19, 40, 150] {
            let x = Tensor::randn(&[m, k], &mut rng, &cpu);
            let want = x.matmul_t(&wide).to_vec();
            for dev in devices() {
                let y = x.to_device(&dev).matmul_t(&w.to_device(&dev));
                let e = error(&y, &want);
                let limit = if on_host(&dev) && dtype.is_quantized() {
                    1e-2 * loose(dtype)
                } else {
                    5e-6
                };
                assert!(e < limit, "{dtype:?} x{m} on {dev:?}: error {e:e}");
            }
        }
    }
}

/// GPUs have a kernel for each number of rows up to 4, and others for 8 and 16 at a time; the rows of
/// `MXFP4` have a whole number of pairs of blocks here, and one block of 256 is a row.
#[test]
fn products_with_packed_weights_are_exact_on_gpus() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(24);
    for (_, dtype) in PACKED {
        let sizes: &[usize] = match dtype.block().0 {
            256 => &[256, 2304],
            32 => &[64, 1344],
            _ => &[32, 800],
        };
        for &k in sizes {
            let w = pack(&Tensor::randn(&[37, k], &mut rng, &cpu), dtype);
            let wide = w.to_dtype(DType::F32);
            for m in [1, 2, 3, 4, 5, 9, 20, 33] {
                let x = Tensor::randn(&[m, k], &mut rng, &cpu);
                let want = x.matmul_t(&wide).to_vec();
                for dev in devices().into_iter().filter(|dev| !on_host(dev)) {
                    let e = error(&x.to_device(&dev).matmul_t(&w.to_device(&dev)), &want);
                    assert!(e < 5e-6, "{dtype:?} {m}x{k} on {dev:?}: error {e:e}");
                }
            }
        }
    }
}

/// Matrices from a million weights on, which CUDA multiplies with the tensor cores after cutting every
/// activation in two halves: no worse than `F32`, also when an activation is much larger than the others
/// of its row, or all are tiny. The bound is relative to the sizes of both rows, as rounding is.
#[test]
fn large_products_keep_the_precision_of_f32() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(25);
    let gpus: Vec<Device> = devices().into_iter().filter(|dev| !on_host(dev)).collect();
    if gpus.is_empty() {
        return;
    }
    let n = 419;
    // Long rows of `Q8_0` have their own kernels. 4160 gives some items one block more than others.
    let long = std::iter::once((DType::Q8_0, 4160));
    for (dtype, k) in PACKED.iter().map(|&(_, dtype)| (dtype, 2560)).chain(long) {
        let some = pack(&Tensor::randn(&[32, k], &mut rng, &cpu), dtype);
        // Neighbours differ, so that a row of another place shows.
        let order: Vec<u32> = (0..n as u32).map(|j| (j * 7 + j / 32) % 32).collect();
        let w = some.select(&order);
        let wide = some.to_dtype(DType::F32).to_vec();
        for m in [1, 3, 8, 9, 17, 40] {
            let mut x = Tensor::randn(&[m, k], &mut rng, &cpu).to_vec();
            x[k / 3] *= 3e4;
            for (i, row) in x.chunks_mut(k).enumerate() {
                let by = [1.0, 1e-30, 1e25, 3.0][i % 4];
                row.iter_mut().for_each(|v| *v *= by);
            }
            if m > 8 {
                x[8 * k..9 * k].fill(0.0);
            }
            let x = Tensor::from_vec(x, &[m, k], &cpu);
            let rows = x.to_vec();
            let size = |v: &[f32]| v.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
            for dev in &gpus {
                let (a, b) = (x.to_device(dev), w.to_device(dev));
                let y = a.matmul_t(&b).to_vec();
                // `y` is the product with `count` rows of `w` from `first` on.
                let check = |y: &[f32], first: usize, count: usize| {
                    for (i, row) in rows.chunks(k).enumerate() {
                        for (r, base) in wide.chunks(k).enumerate() {
                            let exact: f64 = row
                                .iter()
                                .zip(base)
                                .map(|(&a, &b)| a as f64 * b as f64)
                                .sum();
                            let bound = 2e-7 * size(row) * size(base);
                            for j in (0..count).filter(|&j| order[first + j] as usize == r) {
                                let got = y[i * count + j] as f64;
                                let place =
                                    format!("{dtype:?} {m} rows on {dev:?}, [{i}, {first} + {j}]");
                                assert!((got - exact).abs() <= bound, "{place}: {got} for {exact}");
                            }
                        }
                    }
                };
                check(&y, 0, n);
                // Several matrices at once. The large one gives the same bits as alone; small ones alone may
                // go through another kernel, which adds in another order.
                if m == 1 || m == 9 {
                    let parts = [
                        b.narrow(0, 0, 200),
                        b.narrow(0, 200, 19),
                        b.narrow(0, 219, 200),
                    ];
                    let each = a.matmul_t_each(&[&b, &parts[0], &parts[1]]);
                    assert_eq!(each[0].to_vec(), y, "{dtype:?} {m} rows on {dev:?}");
                    let again = a.matmul_t_each(&[&b, &parts[2]]);
                    assert_eq!(again[0].to_vec(), y, "{dtype:?} {m} rows on {dev:?}");
                    for (part, first, count) in [
                        (&each[1], 0, 200),
                        (&each[2], 200, 19),
                        (&again[1], 219, 200),
                    ] {
                        check(&part.to_vec(), first, count);
                    }
                }
            }
        }
    }
}

/// An infinity or a NaN spoils its row of the product, as in floats, and no other one. Not on the CPU, which
/// rounds the activations to 8 bits and may lose it.
#[test]
fn what_is_not_finite_stays_in_its_row() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(26);
    let n = 512;
    for (dtype, k, m) in [
        (DType::Q4K, 2560, 4),
        (DType::Q4K, 2560, 16),
        (DType::Q4K, 2560, 40),
        (DType::Q8_0, 4160, 4),
    ] {
        let w = pack(&Tensor::randn(&[n, k], &mut rng, &cpu), dtype);
        let x = Tensor::randn(&[m, k], &mut rng, &cpu).to_vec();
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut y = x.clone();
            y[2 * k + 77] = bad;
            // By name, which also tells the CPU of a server.
            for dev in devices().into_iter().filter(|d| !d.name().starts_with("CPU")) {
                let w = w.to_device(&dev);
                let product = |v: &[f32]| {
                    Tensor::from_vec(v.to_vec(), &[m, k], &dev)
                        .matmul_t(&w)
                        .to_vec()
                };
                let (good, got) = (product(&x), product(&y));
                for (i, (good, got)) in good.chunks(n).zip(got.chunks(n)).enumerate() {
                    if i == 2 {
                        assert!(
                            got.iter().all(|v| !v.is_finite()),
                            "{bad} in {m} rows on {dev:?}"
                        );
                    } else {
                        assert_eq!(good, got, "row {i} of {m} with {bad} on {dev:?}");
                    }
                }
            }
        }
    }
}

/// The NPU gets bf16 weights as they are, and must not lose more than with `F32` ones.
#[test]
fn large_bf16_products_equal_the_wide_ones() {
    let mut rng = Rng::new(22);
    for dev in devices() {
        let x = Tensor::randn(&[1000, 1010], &mut rng, &dev);
        let w = Tensor::randn(&[1100, 1010], &mut rng, &dev).to_dtype(DType::BF16);
        let want = x.matmul_t(&w.to_dtype(DType::F32)).to_vec();
        let e = error(&x.matmul_t(&w), &want);
        assert!(e < 2e-6, "{dev:?}: error {e:e}");
    }
}

#[test]
fn half_precision_conversions_match_the_half_crate() {
    let mut rng = Rng::new(23);
    // Every exponent, ties, and overflow; random signs and low bits.
    let mut wide = vec![
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        65504.0,
        65519.99,
        65520.0,
    ];
    for exponent in 1..255u32 {
        for low in [
            0, 0x0fff, 0x1000, 0x1001, 0x3000, 0x7fff, 0x8000, 0x8001, 0x18000,
        ] {
            let bits = exponent << 23 | low;
            wide.extend([f32::from_bits(bits), f32::from_bits(bits | 1 << 31)]);
        }
        wide.extend((0..100).map(|_| {
            let r = rng.next_u64() as u32;
            f32::from_bits(r & 0x807f_ffff | exponent << 23)
        }));
    }
    let to_f16: Vec<u16> = wide.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
    let to_bf16: Vec<u16> = wide.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
    let every: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let bits = |t: &Tensor| -> Vec<u16> {
        let bytes = t.to_bytes();
        let pairs = bytes.as_chunks().0.iter();
        pairs.map(|&b| u16::from_le_bytes(b)).collect()
    };
    for dev in devices() {
        let x = Tensor::from_vec(wide.clone(), &[wide.len()], &dev);
        for (dtype, want) in [(DType::F16, &to_f16), (DType::BF16, &to_bf16)] {
            for (i, (g, w)) in bits(&x.to_dtype(dtype)).iter().zip(want).enumerate() {
                let x = wide[i];
                assert_eq!(g, w, "{x:e} to {dtype:?} on {dev:?}");
            }
            let all = Tensor::from_bytes(&every, &[1 << 16], dtype, &dev);
            for (i, got) in all.to_vec().into_iter().enumerate() {
                let want = match dtype {
                    DType::F16 => f16::from_bits(i as u16).to_f32(),
                    _ => bf16::from_bits(i as u16).to_f32(),
                };
                // Vulkan and some OpenCL drivers may flush subnormal f32 values.
                let flushed = want.is_subnormal() && got == 0.0;
                assert!(
                    got == want || got.is_nan() && want.is_nan() || flushed,
                    "{dtype:?} {i:#x} on {dev:?}: {got:e}, not {want:e}"
                );
            }
        }
    }
}

#[test]
fn integers_and_comparisons() {
    let a = vec![7, -3, i32::MAX, i32::MIN, 16_777_217, 0];
    let b = vec![2, -3, 1, 1, 16_777_216, 5];
    let zip =
        |f: fn(i32, i32) -> i32| -> Vec<i32> { a.iter().zip(&b).map(|(&a, &b)| f(a, b)).collect() };
    for dev in devices() {
        let x = Tensor::from_i32(a.clone(), &[6], &dev);
        let y = Tensor::from_i32(b.clone(), &[6], &dev);
        let is = |t: Tensor, dtype: DType, want: Vec<i32>| {
            assert_eq!((t.dtype(), t.to_vec_i32()), (dtype, want), "on {dev:?}");
        };
        is(&x + &y, DType::I32, zip(i32::wrapping_add));
        is(&x - &y, DType::I32, zip(i32::wrapping_sub));
        is(&x * &y, DType::I32, zip(i32::wrapping_mul));
        is(x.neg(), DType::I32, zip(|a, _| a.wrapping_neg()));
        is(x.abs(), DType::I32, zip(|a, _| a.wrapping_abs()));
        is(&x + 1.0, DType::I32, zip(|a, _| a.wrapping_add(1)));
        is(x.eq(&y), DType::Bool, zip(|a, b| (a == b) as i32));
        is(x.ne(&y), DType::Bool, zip(|a, b| (a != b) as i32));
        is(x.lt(&y), DType::Bool, zip(|a, b| (a < b) as i32));
        is(x.le(&y), DType::Bool, zip(|a, b| (a <= b) as i32));
        is(x.gt(&y), DType::Bool, zip(|a, b| (a > b) as i32));
        is(x.ge(&y), DType::Bool, zip(|a, b| (a >= b) as i32));
        let half = &x * 0.5;
        assert_eq!((half.dtype(), half.to_vec()[0]), (DType::F32, 3.5));
        assert!(error(&(&y / &y), &[1.0; 6]) < 1e-6);

        // 300 values, more than one pass of a GPU reduction covers.
        let long: Vec<i32> = (0..900)
            .map(|i| (i * 7919) % 2003 - 2_000_000_000)
            .collect();
        let column = |j: usize| long.iter().skip(j).step_by(3).copied();
        let t = Tensor::from_i32(long.clone(), &[300, 3], &dev);
        let sums = (0..3)
            .map(|j| column(j).fold(0, i32::wrapping_add))
            .collect();
        is(t.sum_axis(0), DType::I32, sums);
        let max = (0..3).map(|j| column(j).max().unwrap()).collect();
        is(t.max_axis(0), DType::I32, max);

        let bytes = Tensor::from_bytes(&[200, 100, 0, 255, 1], &[5], DType::U8, &dev);
        is(&bytes + &bytes, DType::I32, vec![400, 200, 0, 510, 2]);
        is(bytes.max_axis(0), DType::U8, vec![255]);
        is(bytes.sum(), DType::I32, vec![556]);
        is(
            bytes.to_dtype(DType::Bool),
            DType::Bool,
            vec![1, 1, 0, 1, 1],
        );
        let big = Tensor::from_i32(vec![256, 257, -1], &[3], &dev);
        is(big.to_dtype(DType::U8), DType::U8, vec![0, 1, 255]);

        let nan = f32::NAN;
        let f = Tensor::from_vec(vec![0.0, 0.25, -7.9, nan, 3e9, -3e9], &[6], &dev);
        is(f.to_dtype(DType::Bool), DType::Bool, vec![0, 1, 1, 1, 1, 1]);
        is(f.ne(&f), DType::Bool, vec![0, 0, 0, 1, 0, 0]);
        is(f.le(&f), DType::Bool, vec![1, 1, 1, 0, 1, 1]);
        let f = Tensor::from_vec(vec![0.0, 0.25, -7.9, 7.9, 3e9, -3e9], &[6], &dev);
        let truncated = vec![0, 0, -7, 7, i32::MAX, i32::MIN];
        is(f.to_dtype(DType::I32), DType::I32, truncated);
    }
}

/// Moving values keeps their type and, bit by bit, their contents.
#[test]
fn shape_operations_keep_the_type() {
    let cpu = Device::cpu();
    let ints: Vec<i32> = (0..210).map(|i| i * 7 % 251 - 3).collect();
    let base = Tensor::from_i32(ints, &[5, 6, 7], &cpu);
    let run = |t: &Tensor| {
        [
            t.permute(&[2, 0, 1]),
            t.narrow(1, 1, 3),
            t.pad(&[(1, 0), (0, 2), (3, 1)]),
            Tensor::cat(&[t, &t.narrow(1, 0, 2)], 1),
            t.reshape(&[30, 7]).select(&[29, 0, 3, 3]),
            t.reshape(&[35, 6]).select(&[1, 34]),
            t.narrow(0, 2, 1).expand(&[2, 6, 7]),
        ]
    };
    // Every type stored element by element, including those of 2 and 4 bits on odd lengths.
    for dtype in DType::ALL.into_iter().filter(|t| !t.is_quantized()) {
        let t = base.to_dtype(dtype);
        let want = run(&t.to_dtype(DType::I32));
        for dev in devices() {
            let got = run(&t.to_device(&dev));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!((g.dtype(), g.shape()), (dtype, w.shape()), "{i}");
                assert_eq!(g.to_vec_i32(), w.to_vec_i32(), "{i} {dtype:?} on {dev:?}");
            }
        }
    }
    // Rows of 18 and 34 bytes are not whole words, those of 64 values are.
    let table = Tensor::randn(&[9, 192], &mut Rng::new(3), &cpu);
    for (_, dtype) in PACKED {
        let widths: &[usize] = if dtype.block().0 == 256 {
            &[]
        } else {
            &[32, 64]
        };
        for &width in widths {
            let t = table.narrow(1, 0, width).to_dtype(dtype);
            let want = t.to_dtype(DType::F32).select(&[8, 0, 8]).to_vec();
            for dev in devices() {
                let got = t.to_device(&dev).select(&[8, 0, 8]);
                assert_eq!(
                    got.dtype(),
                    if dtype.is_float() { dtype } else { DType::F32 }
                );
                assert_eq!(got.to_vec(), want, "{dtype:?} {width} on {dev:?}");
            }
        }
    }
}

#[test]
fn gradients_reach_and_cross_packed_tensors() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(24);
    let x = Tensor::randn(&[3, 5, 256], &mut rng, &cpu);
    let w = Tensor::randn(&[20, 256], &mut rng, &cpu);
    for dtype in [DType::F16, DType::BF16, DType::Q8_0, DType::Q6K] {
        let packed = w.to_dtype(dtype);
        for dev in devices() {
            let run = |w: &Tensor| {
                let x = x.to_device(&dev).requires_grad();
                let w = w.to_device(&dev);
                let w = if w.dtype().is_float() {
                    w.requires_grad()
                } else {
                    w
                };
                let grads = x.matmul_t(&w).square().sum().backward();
                (grads.get(&x).unwrap().clone(), grads.get(&w).cloned())
            };
            let (gx, gw) = run(&packed);
            let (want_x, want_w) = run(&packed.to_dtype(DType::F32));
            assert!(error(&gx, &want_x.to_vec()) < 1e-2, "{dtype:?} on {dev:?}");
            match gw {
                Some(gw) => {
                    assert_eq!(gw.dtype(), dtype);
                    assert!(error(&gw, &want_w.unwrap().to_vec()) < 5e-3);
                }
                None => assert!(dtype.is_quantized()),
            }
        }
    }
    // Operations on half-precision values: the same as in `F32`, up to rounding.
    for dev in devices() {
        let run = |dtype: DType| {
            let x = x.to_device(&dev).to_dtype(dtype).requires_grad();
            let y = (&x.gelu() * &x + 0.5).softmax(-1).max_axis(0);
            assert_eq!(y.dtype(), dtype);
            let g = y.sum().backward().get(&x).unwrap().clone();
            assert_eq!(g.dtype(), dtype);
            (y, g)
        };
        let ((y, g), (want_y, want_g)) = (run(DType::F16), run(DType::F32));
        assert!(error(&y, &want_y.to_vec()) < 5e-3);
        assert!(error(&g, &want_g.to_vec()) < 5e-2);
    }
}

/// Backends compute these in one pass, on `F32` buffers only.
#[test]
fn convolution_and_pooling_accept_every_type() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(26);
    // Small integers, exact in every type.
    let mut ints = |shape: &[usize]| {
        let len = shape.iter().product();
        let data = (0..len).map(|_| (rng.next_u64() % 8) as i32).collect();
        Tensor::from_i32(data, shape, &cpu)
    };
    let (x, w) = (ints(&[2, 3, 9, 8]), ints(&[4, 3, 3, 3]));
    for dev in devices() {
        let run = |dtype: DType| {
            let leaf = |t: &Tensor| {
                let t = t.to_device(&dev).to_dtype(dtype);
                if dtype.is_float() {
                    t.requires_grad()
                } else {
                    t
                }
            };
            let (x, w) = (leaf(&x), leaf(&w));
            let conv = x.conv2d(&w, 1, 1);
            let pool = x.max_pool2d(2, 2);
            let grads = dtype.is_float().then(|| {
                let grads = (&conv.sum() + &pool.sum()).backward();
                [&x, &w].map(|t| {
                    let g = grads.get(t).unwrap();
                    assert_eq!(g.dtype(), dtype);
                    g.to_vec()
                })
            });
            (conv, pool, grads)
        };
        let (conv, pool, grads) = run(DType::F32);
        let types = [
            DType::F16,
            DType::BF16,
            DType::F64,
            DType::I32,
            DType::U8,
            DType::I8,
            DType::I64,
            DType::U4,
            DType::F8E4M3FN,
            DType::F8E5M2,
        ];
        for dtype in types {
            let (c, p, g) = run(dtype);
            let result = if dtype.is_float() { dtype } else { DType::F32 };
            assert_eq!((c.dtype(), p.dtype()), (result, result));
            // 8 bits of mantissa in `BF16`.
            assert!(error(&c, &conv.to_vec()) < 4e-3, "{dtype:?} on {dev:?}");
            assert_eq!(p.to_vec(), pool.to_vec(), "{dtype:?} on {dev:?}");
            for (g, want) in g.iter().flatten().zip(grads.iter().flatten()) {
                let g = Tensor::from_vec(g.clone(), &[g.len()], &cpu);
                assert!(error(&g, want) < 8e-3, "{dtype:?} gradient on {dev:?}");
            }
        }
    }
}

/// `F16` ends at 65504, which these sums and squares pass.
#[test]
fn means_and_norms_do_not_overflow_in_half_precision() {
    for dev in devices() {
        let t = Tensor::full(300.0, &[4, 512], &dev).to_dtype(DType::F16);
        let m = t.mean();
        assert_eq!((m.dtype(), m.item()), (DType::F16, 300.0));
        assert_eq!(t.mean_axis(1).to_vec(), [300.0; 4]);
        let norm = forja::nn::LayerNorm::new(512, &dev);
        let x = &Tensor::randn(&[4, 512], &mut Rng::new(5), &dev) * 300.0;
        let y = norm.forward(&x.to_dtype(DType::F16));
        assert_eq!(y.dtype(), DType::F16);
        assert!(error(&y, &norm.forward(&x).to_vec()) < 2e-3);
    }
}

#[test]
fn layers_convert_and_half_precision_ones_train() {
    for dev in devices() {
        let mut rng = Rng::new(25);
        let layer = Linear::new(256, 8, true, &mut rng, &dev);
        let x = Tensor::randn(&[32, 256], &mut rng, &dev);
        let want = layer.forward(&x).to_vec();
        layer.weight.convert(DType::Q8_0);
        assert!(error(&layer.forward(&x), &want) < 2e-2);

        let layer = Linear::new(256, 8, true, &mut rng, &dev);
        layer
            .params()
            .iter()
            .for_each(|(_, p)| p.convert(DType::BF16));
        let target = Tensor::randn(&[32, 8], &mut rng, &dev);
        let mut opt = AdamW::new(layer.params(), 1e-2, 0.0);
        let first = layer.forward(&x).mse(&target).item();
        for _ in 0..60 {
            opt.step(&layer.forward(&x).mse(&target).backward());
        }
        let last = no_grad(|| layer.forward(&x).mse(&target)).item();
        assert!(last < first * 0.05, "{first} to {last} on {dev:?}");
        assert_eq!(layer.weight.get().dtype(), DType::BF16);
    }
}

#[cfg(not(target_arch = "wasm32"))] // Browsers have no files.
#[cfg(feature = "std")]
#[test]
fn files_keep_types() {
    let cpu = Device::cpu();
    let path = std::env::temp_dir().join(format!("forja-types-{}.st", std::process::id()));
    let base = Tensor::from_i32((0..24).collect(), &[3, 8], &cpu);
    // Every type but the quantized ones and the 4- and 2-bit integers, which the format lacks.
    let types = DType::ALL.into_iter().filter(|t| {
        !t.is_quantized() && !matches!(t, DType::I4 | DType::U4 | DType::I2 | DType::U2)
    });
    let all: std::collections::BTreeMap<String, Tensor> = types
        .map(|t| (format!("{t:?}"), base.to_dtype(t)))
        .collect();
    assert_eq!(all.len(), 18);
    io::save(&path, &all).unwrap();
    for (name, t) in io::load(&path, &cpu).unwrap() {
        assert_eq!(format!("{:?}", t.dtype()), name);
        assert_eq!(t.to_bytes(), all[&name].to_bytes());
    }
    let nibbles = base.to_dtype(DType::I4);
    assert!(io::save(&path, &[("n".to_string(), nibbles)].into()).is_err());
    // The format stores whole bytes.
    let odd = base.narrow(1, 0, 7).to_dtype(DType::F4E2M1);
    assert!(io::save(&path, &[("odd".to_string(), odd)].into()).is_err());
    // A model takes the values in its own type.
    let p = Param::new(&Tensor::zeros(&[3, 8], &cpu));
    io::load_params(&path, &[("F16".into(), p.clone())]).unwrap();
    assert_eq!(
        (p.get().dtype(), p.get().to_vec()),
        (DType::F32, base.to_vec())
    );
    let q = Tensor::zeros(&[1, 32], &cpu).to_dtype(DType::Q4_0);
    assert!(io::save(&path, &[("q".to_string(), q)].into()).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
#[should_panic(expected = "does not hold whole blocks")]
fn blocks_must_fit_the_last_axis() {
    Tensor::zeros(&[64, 8], &Device::cpu()).to_dtype(DType::Q4_0);
}

const ELEMENT_FIXTURES: &[u8] = include_bytes!("data/dtypes.safetensors");
/// Types of 8 bits or fewer in scripts/gen_dtype_fixtures.py, and the 16-bit integers.
const SMALL: [(&str, DType); 12] = [
    ("f8e4m3fn", DType::F8E4M3FN),
    ("f8e4m3fnuz", DType::F8E4M3FNUZ),
    ("f8e5m2", DType::F8E5M2),
    ("f8e5m2fnuz", DType::F8E5M2FNUZ),
    ("f4e2m1", DType::F4E2M1),
    ("i8", DType::I8),
    ("i4", DType::I4),
    ("u4", DType::U4),
    ("i2", DType::I2),
    ("u2", DType::U2),
    ("i16", DType::I16),
    ("u16", DType::U16),
];

/// The raw stored bytes of a fixture, whatever its type.
fn raw(
    fx: &std::collections::BTreeMap<String, Tensor>,
    key: &str,
    used: &mut Vec<String>,
) -> Vec<u8> {
    used.push(key.to_string());
    fx[key].to_bytes()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

/// Compares stored codes element by element, naming the input bits of the first that differs.
/// With `nan_sign`, an input NaN may give the code of either sign: arithmetic on NaN does not
/// keep its sign on every GPU.
fn same_codes(got: &[u8], want: &[u8], bits: usize, inputs: &[u32], what: &str, nan_sign: bool) {
    assert_eq!(got.len(), want.len(), "{what}");
    let code = |b: &[u8], i: usize| match bits {
        16 => u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32,
        _ => (b[i * bits / 8] >> (i * bits % 8)) as u32 & ((1 << bits) - 1),
    };
    let sign = 1 << (bits - 1);
    for (i, &x) in inputs.iter().enumerate() {
        let (g, w) = (code(got, i), code(want, i));
        let free = nan_sign && f32::from_bits(x).is_nan();
        if g != w && !(free && g ^ w == sign) {
            panic!("{what}: element {i} from {x:#x} is {g:#x}, not {w:#x}");
        }
    }
}

/// Every code decodes and every value encodes as `ml_dtypes` does, bit for bit, and saturating
/// conversions give what the ONNX reference gives.
#[test]
fn element_types_match_ml_dtypes() {
    let cpu = Device::cpu();
    let fx = io::from_bytes(ELEMENT_FIXTURES, &cpu).unwrap();
    let mut used = Vec::new();
    let x = raw(&fx, "x", &mut used);
    let ints = raw(&fx, "ints", &mut used);
    let quarters = raw(&fx, "quarters", &mut used);
    let xs = words(&x);
    for dev in devices() {
        let x = Tensor::from_bytes(&x, &[xs.len()], DType::F32, &dev);
        let ints = Tensor::from_bytes(&ints, &[ints.len() / 4], DType::I32, &dev);
        let quarters = Tensor::from_bytes(&quarters, &[quarters.len() / 4], DType::F32, &dev);
        for (name, dtype) in SMALL {
            let bits = dtype.bits().unwrap();
            let float = dtype.is_small_float();
            let lane = if float { DType::F32 } else { DType::I32 };
            let (codes, decoded) = if bits == 16 {
                // Every code, and its value by the formula of the script.
                let codes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
                let value = |c: u16| {
                    if dtype == DType::I16 {
                        c as i16 as i32
                    } else {
                        c as i32
                    }
                };
                let decoded = (0..=u16::MAX)
                    .flat_map(|c| value(c).to_le_bytes())
                    .collect();
                (codes, decoded)
            } else {
                let codes = raw(&fx, &format!("{name}.codes"), &mut used);
                (codes, raw(&fx, &format!("{name}.decoded"), &mut used))
            };
            let n = 1 << bits;
            let t = Tensor::from_bytes(&codes, &[n], dtype, &dev);
            assert_eq!(t.to_bytes(), codes);
            let got = t.to_dtype(lane);
            assert_eq!(got.dtype(), lane);
            for (code, (g, w)) in words(&got.to_bytes())
                .iter()
                .zip(words(&decoded))
                .enumerate()
            {
                assert_eq!(
                    *g, w,
                    "{name} code {code:#x} on {dev:?}: {g:#x}, not {w:#x}"
                );
            }
            let source = if float { &x } else { &ints };
            let encoded = raw(&fx, &format!("{name}.encoded"), &mut used);
            let inputs = words(&source.to_bytes());
            let got = source.to_dtype(dtype).to_bytes();
            same_codes(
                &got,
                &encoded,
                bits,
                &inputs,
                &format!("{name} encoding on {dev:?}"),
                false,
            );
            if bits < 8 && !float {
                let want = raw(&fx, &format!("{name}.from_float"), &mut used);
                let got = quarters.to_dtype(dtype).to_bytes();
                let what = format!("{name} from floats on {dev:?}");
                same_codes(
                    &got,
                    &want,
                    bits,
                    &words(&quarters.to_bytes()),
                    &what,
                    false,
                );
            }
            if float {
                let want = raw(&fx, &format!("{name}.saturated"), &mut used);
                let got = x.to_dtype_saturated(dtype).to_bytes();
                same_codes(
                    &got,
                    &want,
                    bits,
                    &xs,
                    &format!("{name} saturated on {dev:?}"),
                    true,
                );
            }
            // An odd stretch, which does not start or end on a byte for the 4- and 2-bit types.
            let part = t.narrow(0, 1, 3);
            assert_eq!(part.dtype(), dtype);
            let want = t.to_dtype(lane).narrow(0, 1, 3).to_dtype(dtype).to_bytes();
            assert_eq!(part.to_bytes(), want, "{name} narrowed on {dev:?}");
            assert_eq!(part.to_bytes().len(), dtype.bytes(3));
        }

        // Doubles round to nearest, ties to even, and floats widen exactly.
        let f64x = raw(&fx, "f64.x", &mut used);
        let rounded = raw(&fx, "f64.rounded", &mut used);
        let len = f64x.len() / 8;
        let t = Tensor::from_bytes(&f64x, &[len], DType::F64, &dev);
        let got = t.to_dtype(DType::F32).to_bytes();
        for (i, (g, w)) in words(&got).iter().zip(words(&rounded)).enumerate() {
            let nan = f32::from_bits(*g).is_nan() && f32::from_bits(w).is_nan();
            assert!(*g == w || nan, "double {i} on {dev:?}: {g:#x}, not {w:#x}");
        }
        let back = Tensor::from_bytes(&rounded, &[len], DType::F32, &dev).to_dtype(DType::F64);
        let wide = words(&rounded)
            .into_iter()
            .map(|w| (f32::from_bits(w) as f64).to_bits());
        for (i, (g, w)) in back
            .to_bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .zip(wide)
            .enumerate()
        {
            let g = u64::from_le_bytes(*g);
            let nan = f64::from_bits(g).is_nan() && f64::from_bits(w).is_nan();
            assert!(
                g == w || nan,
                "float {i} to double on {dev:?}: {g:#x}, not {w:#x}"
            );
        }

        // Wide integers saturate in I32, and I32 widens with its sign.
        for (name, dtype) in [
            ("u32", DType::U32),
            ("i64", DType::I64),
            ("u64", DType::U64),
        ] {
            let bytes = raw(&fx, &format!("wide.{name}"), &mut used);
            let lane = raw(&fx, &format!("wide.{name}.lane"), &mut used);
            let n = bytes.len() / (dtype.bits().unwrap() / 8);
            let t = Tensor::from_bytes(&bytes, &[n], dtype, &dev);
            assert_eq!(t.to_bytes(), bytes);
            assert_eq!(t.to_dtype(DType::I32).to_bytes(), lane, "{name} on {dev:?}");
            let lane = Tensor::from_bytes(&lane, &[n], DType::I32, &dev);
            let want: Vec<u8> = lane
                .to_vec_i32()
                .into_iter()
                .flat_map(|v| match dtype {
                    DType::U32 => (v as u32).to_le_bytes().to_vec(),
                    _ => (v as i64).to_le_bytes().to_vec(),
                })
                .collect();
            assert_eq!(
                lane.to_dtype(dtype).to_bytes(),
                want,
                "I32 to {name} on {dev:?}"
            );
        }
    }
    used.sort();
    used.dedup();
    let unused: Vec<&String> = fx.keys().filter(|k| !used.contains(k)).collect();
    assert!(unused.is_empty(), "fixtures not checked: {unused:?}");
}

/// Operations read the new types in their lane: 64-bit floats keep their type and gradients,
/// the others give `F32` or `I32`.
#[test]
fn operations_on_element_types() {
    let cpu = Device::cpu();
    let values = vec![-3.0, -1.5, 0.0, 0.5, 2.0, 6.0];
    for dev in devices() {
        let x = Tensor::from_vec(values.clone(), &[2, 3], &dev);
        for dtype in [
            DType::F64,
            DType::F8E4M3FN,
            DType::F8E5M2FNUZ,
            DType::F4E2M1,
        ] {
            let t = x.to_dtype(dtype);
            let y = &(&t * &t) + 1.0;
            let result = if dtype == DType::F64 {
                DType::F64
            } else {
                DType::F32
            };
            assert_eq!(y.dtype(), result, "{dtype:?}");
            let want: Vec<f32> = values.iter().map(|v| v * v + 1.0).collect();
            assert_eq!(y.to_vec(), want, "{dtype:?} on {dev:?}");
        }
        let t = x.to_dtype(DType::F64).requires_grad();
        let g = t.square().sum().backward().get(&t).unwrap().clone();
        assert_eq!(g.dtype(), DType::F64);
        assert_eq!(
            g.to_vec(),
            values.iter().map(|v| 2.0 * v).collect::<Vec<_>>()
        );

        let i = Tensor::from_i32(vec![-100, -8, -1, 0, 7, 100], &[6], &dev);
        for (dtype, want) in [
            (DType::I8, vec![-100, -8, -1, 0, 7, 100]),
            (DType::I4, vec![-4, -8, -1, 0, 7, 4]),
            (DType::U2, vec![0, 0, 3, 0, 3, 0]),
            (DType::U16, vec![65436, 65528, 65535, 0, 7, 100]),
            (DType::I64, vec![-100, -8, -1, 0, 7, 100]),
        ] {
            let t = i.to_dtype(dtype);
            assert_eq!(
                (t.dtype(), t.to_vec_i32()),
                (dtype, want.clone()),
                "on {dev:?}"
            );
            let sum = t.sum();
            let result = if dev.computes(dtype) {
                dtype
            } else {
                DType::I32
            };
            assert_eq!(sum.dtype(), result);
            assert_eq!(
                sum.item() as i32,
                want.iter().sum::<i32>(),
                "{dtype:?} on {dev:?}"
            );
        }
        // Floats truncate toward zero, then wrap.
        let f = Tensor::from_vec(vec![2.7, -2.7, 300.0, -129.5], &[4], &dev);
        assert_eq!(f.to_dtype(DType::I8).to_vec_i32(), [2, -2, 44, 127]);
        let big = [u64::MAX, 5, 1 << 40];
        let bytes: Vec<u8> = big.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = Tensor::from_bytes(&bytes, &[3], DType::U64, &dev);
        assert_eq!(t.to_vec_i32(), [i32::MAX, 5, i32::MAX]);
        assert_eq!(t.to_device(&cpu).to_bytes(), bytes);
    }
}
