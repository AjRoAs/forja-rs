//! `autocast`: products in half precision against the same ones in `F64`, computed here.

use forja::nn::{self, KvCache};
use forja::{DType, Device, Rng, Tensor, autocast, no_grad};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn devices() -> Vec<Device> {
    // In a browser the variable is read when compiling.
    let only = option_env!("FORJA_TEST_DEVICES")
        .map(String::from)
        .or_else(|| std::env::var("FORJA_TEST_DEVICES").ok());
    let ids: Vec<String> = match only {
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

/// Relative rounding of an operand.
fn unit(ty: DType) -> f64 {
    if ty == DType::F16 {
        2f64.powi(-11)
    } else {
        2f64.powi(-8)
    }
}

/// Every value of `got` within `limit` times the sum of magnitudes of its terms.
fn check(what: &str, got: &[f32], want: &[(f64, f64)], limit: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (&g, &(w, size))) in got.iter().zip(want).enumerate() {
        let far = (g as f64 - w).abs();
        assert!(
            far <= limit * size + 1e-30,
            "{what} at {i}: {g} for {w}, {:.1e} of {size}",
            far / size
        );
    }
}

#[test]
fn products_are_close_to_exact() {
    let mut rng = Rng::new(5);
    for dev in devices() {
        for ty in HALVES {
            // Two operands rounded, sums in F32; a device without half precision does better.
            let limit = 2.5 * unit(ty);
            for (batch, m, k, n) in [
                (1, 1, 7, 5),
                (1, 33, 64, 17),
                (3, 9, 31, 12),
                (1, 130, 257, 65),
            ] {
                let a = Tensor::randn(&[batch, m, k], &mut rng, &dev);
                let b = Tensor::randn(&[batch, k, n], &mut rng, &dev);
                let (av, bv) = (a.to_vec(), b.to_vec());
                let mut want = Vec::new();
                for z in 0..batch {
                    for i in 0..m {
                        for j in 0..n {
                            let term = |l: usize| {
                                av[(z * m + i) * k + l] as f64 * bv[(z * k + l) * n + j] as f64
                            };
                            want.push(
                                (0..k)
                                    .map(term)
                                    .fold((0.0, 0.0), |s, t| (s.0 + t, s.1 + t.abs())),
                            );
                        }
                    }
                }
                let what = format!("{batch}x{m}x{k}x{n} {ty:?} on {}", dev.name());
                let y = autocast(ty, || a.matmul(&b));
                assert_eq!(
                    (y.shape(), y.dtype()),
                    (&[batch, m, n][..], DType::F32),
                    "{what}"
                );
                check(&what, &y.to_vec(), &want, limit);
                // Transposed weights, as a linear layer has them, stored in any type.
                if batch == 1 {
                    let (a, w) = (a.reshape(&[m, k]), b.reshape(&[k, n]).transpose(0, 1));
                    for stored in [DType::F32, DType::F16, DType::BF16] {
                        let w = w.to_dtype(stored);
                        let limit = limit
                            + if stored == DType::F32 {
                                0.0
                            } else {
                                unit(stored)
                            };
                        let y = autocast(ty, || a.matmul_t(&w));
                        check(&format!("{what} by {stored:?}"), &y.to_vec(), &want, limit);
                    }
                }
            }
        }
    }
}

/// Where the device says that it uses half precision, it does; elsewhere nothing changes.
#[test]
fn it_changes_products_only_where_it_is_faster() {
    let mut rng = Rng::new(6);
    for dev in devices() {
        let a = Tensor::randn(&[40, 64], &mut rng, &dev);
        let x = Tensor::randn(&[1, 4, 16, 16], &mut rng, &dev);
        let k = Tensor::randn(&[8, 4, 3, 3], &mut rng, &dev);
        // With a stride: without one, 3x3 kernels of few channels are faster in `F32`, by Winograd.
        let run = || {
            [
                a.matmul_t(&a).to_vec(),
                no_grad(|| x.conv2d(&k, 2, 1)).to_vec(),
            ]
        };
        let wide = run();
        for ty in HALVES {
            let half = autocast(ty, run);
            for (w, h) in wide.iter().zip(&half) {
                assert_eq!(w != h, dev.half_products(ty), "{ty:?} on {}", dev.name());
            }
            // Only inside, also when it is nested or panics.
            assert_eq!(run(), wide);
            autocast(ty, || assert_eq!(autocast(DType::F32, run), wide));
        }
        assert!(!dev.half_products(DType::F32) && !dev.half_products(DType::Q8_0));
    }
}

#[test]
fn convolutions_are_close_to_exact() {
    let mut rng = Rng::new(8);
    for dev in devices() {
        // n, c, h, w, out, kh, kw, stride, padding
        for [n, c, h, w, out, kh, kw, stride, padding] in [
            [1, 3, 9, 11, 5, 3, 3, 1, 1],
            [2, 4, 8, 7, 6, 3, 3, 2, 1],
            [3, 5, 6, 6, 4, 1, 1, 1, 0],
            [1, 5, 7, 6, 4, 1, 1, 2, 0],
            [2, 2, 10, 5, 3, 2, 4, 1, 2],
            [1, 2, 5, 5, 3, 5, 5, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            // More windows than are multiplied at a time: 8192 of 4 KiB or more.
            [1, 256, 92, 91, 2, 3, 3, 1, 1],
        ] {
            let x = Tensor::randn(&[n, c, h, w], &mut rng, &dev);
            let k = Tensor::randn(&[out, c, kh, kw], &mut rng, &dev);
            let (xv, kv) = (x.to_vec(), k.to_vec());
            let (lh, lw) = (
                (h + 2 * padding - kh) / stride + 1,
                (w + 2 * padding - kw) / stride + 1,
            );
            let mut want = Vec::new();
            for i in 0..n * out * lh * lw {
                let (image, o, y0, x0) = (
                    i / (out * lh * lw),
                    i / (lh * lw) % out,
                    i / lw % lh * stride,
                    i % lw * stride,
                );
                let (mut sum, mut size) = (0.0, 0.0);
                for q in 0..c * kh * kw {
                    let (ch, y, z) = (q / (kh * kw), y0 + q / kw % kh, x0 + q % kw);
                    if (padding..h + padding).contains(&y) && (padding..w + padding).contains(&z) {
                        let at = ((image * c + ch) * h + y - padding) * w + z - padding;
                        let t = xv[at] as f64 * kv[o * c * kh * kw + q] as f64;
                        (sum, size) = (sum + t, size + t.abs());
                    }
                }
                want.push((sum, size));
            }
            for ty in HALVES {
                let what = format!(
                    "{:?} by {:?} stride {stride} padding {padding} {ty:?} on {}",
                    x.shape(),
                    k.shape(),
                    dev.name()
                );
                let y = no_grad(|| autocast(ty, || x.conv2d(&k, stride, padding)));
                assert_eq!(
                    (y.shape(), y.dtype()),
                    (&[n, out, lh, lw][..], DType::F32),
                    "{what}"
                );
                check(&what, &y.to_vec(), &want, 2.5 * unit(ty));
                let y = no_grad(|| {
                    autocast(ty, || {
                        x.to_dtype(ty).conv2d(&k.to_dtype(ty), stride, padding)
                    })
                });
                assert_eq!(y.dtype(), ty, "{what}");
            }
        }
    }
}

#[test]
fn attention_with_a_cache_agrees() {
    let mut rng = Rng::new(9);
    for dev in devices() {
        for ty in HALVES {
            for stored in [None, Some(DType::F16)] {
                // Grouped heads, a cache with room to spare, many queries and then one.
                let mut wide = stored.map_or_else(KvCache::new, KvCache::with_dtype);
                wide.reserve(40);
                let mut half = wide.clone();
                for tq in [20, 1, 9] {
                    let q = Tensor::randn(&[2, 4, tq, 16], &mut rng, &dev);
                    let [k, v] = [0, 1].map(|_| Tensor::randn(&[2, 2, tq, 16], &mut rng, &dev));
                    let want = no_grad(|| wide.attention(&q, &k, &v, true, None)).to_vec();
                    let got = no_grad(|| autocast(ty, || half.attention(&q, &k, &v, true, None)))
                        .to_vec();
                    let far = want
                        .iter()
                        .zip(&got)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(
                        far < 16.0 * unit(ty) as f32,
                        "{ty:?}, cache {stored:?}, {tq} queries on {}: {far}",
                        dev.name()
                    );
                }
            }
            // With a mask it is composed of products.
            let [q, k, v] = [0, 1, 2].map(|_| Tensor::randn(&[1, 2, 12, 8], &mut rng, &dev));
            let mask = Tensor::randn(&[12, 12], &mut rng, &dev).lt(1.0);
            let run = || nn::attention(&q, &k, &v, Some(&mask), true, None).to_vec();
            let far = run()
                .iter()
                .zip(autocast(ty, run))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                far < 16.0 * unit(ty) as f32,
                "{ty:?} with a mask on {}: {far}",
                dev.name()
            );
        }
    }
}

#[test]
fn gradients_flow_in_the_types_of_the_operands() {
    let mut rng = Rng::new(10);
    for dev in devices() {
        for ty in HALVES {
            for weights in [DType::F32, ty] {
                let x = Tensor::randn(&[2, 6, 24], &mut rng, &dev).requires_grad();
                let w = Tensor::randn(&[10, 24], &mut rng, &dev)
                    .to_dtype(weights)
                    .requires_grad();
                let b = Tensor::randn(&[2, 10, 5], &mut rng, &dev).requires_grad();
                let k = Tensor::randn(&[3, 2, 3, 3], &mut rng, &dev).requires_grad();
                let loss = || {
                    let y = x.matmul_t(&w).matmul(&b);
                    let image = x.reshape(&[1, 2, 6, 24]).conv2d(&k, 1, 1);
                    &y.square().mean() + &image.square().mean()
                };
                let want = loss().backward();
                let got = autocast(ty, || loss().backward());
                for (name, t) in [("x", &x), ("w", &w), ("b", &b), ("k", &k)] {
                    let (a, g) = (want.get(t).unwrap(), got.get(t).unwrap());
                    assert_eq!((g.dtype(), g.shape()), (t.dtype(), t.shape()), "{name}");
                    let (a, g) = (a.to_vec(), g.to_vec());
                    let size = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let far = a
                        .iter()
                        .zip(&g)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    let limit = 16.0 * unit(ty) as f32 * size;
                    assert!(
                        far <= limit,
                        "{name}, weights {weights:?}, {ty:?} on {}: {far} of {size}",
                        dev.name()
                    );
                }
            }
        }
    }
}

/// The range of `F16` ends at 65504, and small values lose digits: `BF16` has neither problem.
#[test]
fn operands_out_of_range() {
    for dev in devices() {
        let a = Tensor::from_vec(vec![1e6, 1e-9], &[1, 2], &dev);
        let b = Tensor::from_vec(vec![2.0, 1.0], &[1, 2], &dev);
        let y = autocast(DType::BF16, || a.matmul_t(&b)).item();
        assert!((y / 2e6 - 1.0).abs() < 0.01, "{y} on {}", dev.name());
        let y = autocast(DType::F16, || a.matmul_t(&b)).item();
        assert_eq!(
            y.is_infinite(),
            dev.half_products(DType::F16),
            "{y} on {}",
            dev.name()
        );
    }
}

/// Each task has the modes of the caller, and gives the same bits as alone, whatever the device and the costs.
#[test]
fn tasks_at_once_give_the_same_bits() {
    for dev in devices() {
        let mut rng = Rng::new(5);
        let w = Tensor::randn(&[40, 96, 64], &mut rng, &dev).to_dtype(DType::Q8_0);
        let x = Tensor::randn(&[3, 64], &mut rng, &dev);
        let leaf = Tensor::randn(&[64, 64], &mut rng, &dev).requires_grad();
        let task = |i: usize| {
            let y = x.matmul(&leaf).matmul_t(&w.narrow_stored(i, 1).squeeze(&[0])).softmax(-1);
            (y.to_bytes(), y.is_tracked())
        };
        // Balanced, and one that costs more than all the others.
        let uneven: Vec<usize> = (0..40).map(|i| if i == 7 { 1000 } else { 1 }).collect();
        for ty in [DType::F32, DType::BF16] {
            autocast(ty, || {
                let alone: Vec<_> = no_grad(|| (0..40).map(task).collect());
                assert!(alone.iter().all(|a| !a.1));
                for costs in [&[1; 40][..], &uneven] {
                    assert!(no_grad(|| dev.at_once(costs, task)) == alone, "{ty:?} on {}", dev.name());
                }
                // With gradients, in order and recorded.
                assert!(dev.at_once(&[1; 4], task).iter().all(|a| a.1));
            });
        }
        assert!(no_grad(|| dev.at_once(&[], task)).is_empty());
    }
}
