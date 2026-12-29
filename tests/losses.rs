//! Loss functions against PyTorch and torchaudio, on the CPU and on every GPU, and CTC and RNN-T
//! also against the sum over every alignment. Fixtures come from scripts/gen_loss_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, dead_code))]

use forja::loss::{self, CrossEntropy, Ctc, Reduction, Rnnt};
use forja::{DType, Device, Rng, Status, Tensor, Tolerance, io, no_grad};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[path = "cases/loss.rs"]
mod cases;
use cases::{Alignments, CASES};

const FIXTURES: &[u8] = include_bytes!("data/torch_loss.safetensors");

#[test]
fn multilabel_margin_matches_pytorch() {
    for dev in devices() {
        for dtype in [DType::F32, DType::F64] {
            if dtype == DType::F64 && !dev.computes(dtype) {
                continue;
            }
            let x = Tensor::from_vec(
                vec![
                    0.1, 0.2, 0.3, 1.3, 1.0, 0.5, -1.0, 0.0, 0.2, 1.0, -1.0, 0.4, 2.0, 1.0, 0.0,
                    -1.0,
                ],
                &[4, 4],
                &dev,
            )
            .to_dtype(dtype)
            .requires_grad();
            let targets = Tensor::from_i32(
                vec![0, 2, -1, -1, 1, 1, -1, -1, -1, 2, -1, -1, 0, 1, 2, 3],
                &[4, 4],
                &dev,
            )
            .to_dtype(DType::I64);
            let output = loss::multilabel_margin(&x, &targets, Reduction::None);
            close(
                "multilabel margin",
                &output,
                &Tensor::from_vec(vec![1.55, 1.0, 0.0, 0.0], &[4], &dev).to_dtype(dtype),
                1e-6,
            );
            let grads = output.sum().backward();
            close(
                "multilabel margin gradient",
                grads.get(&x).unwrap(),
                &Tensor::from_vec(
                    vec![
                        -0.5, 0.5, -0.5, 0.5, 0.5, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0,
                    ],
                    &[4, 4],
                    &dev,
                )
                .to_dtype(dtype),
                1e-6,
            );
            for (reduction, expected) in [
                (Reduction::Sum, 2.55),
                (Reduction::Mean, 0.6375),
                (Reduction::BatchMean, 0.6375),
            ] {
                let result = loss::multilabel_margin(&x, &targets, reduction);
                assert!(result.shape().is_empty());
                assert!((result.item() - expected).abs() < 1e-6);
            }
            let single_x = x.narrow(0, 0, 1).reshape(&[4]);
            let single_targets = targets.narrow(0, 0, 1).reshape(&[4]);
            let single = loss::multilabel_margin(&single_x, &single_targets, Reduction::None);
            assert!(single.shape().is_empty());
            assert!((single.item() - 1.55).abs() < 1e-6);
        }
        for values in [
            vec![f32::NAN, 0.0, 1.0],
            vec![f32::INFINITY, f32::INFINITY, 2.0],
            vec![0.0, 0.0, -1.0],
        ] {
            let x = Tensor::from_vec(values.clone(), &[3], &dev).requires_grad();
            let targets = Tensor::from_i32(vec![0, -1, -1], &[3], &dev);
            let y = loss::multilabel_margin(&x, &targets, Reduction::None);
            let expected = if values[0] == 0.0 { 1.0 / 3.0 } else { 0.0 };
            assert!((y.item() - expected).abs() < 1e-6);
            let grad = y.backward().get(&x).unwrap().to_vec();
            let expected = if values[0] == 0.0 {
                vec![-1.0 / 3.0, 1.0 / 3.0, 0.0]
            } else {
                vec![0.0; 3]
            };
            assert!(grad.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        let empty = Tensor::zeros(&[0, 3], &dev).requires_grad();
        let targets = Tensor::from_i32(vec![], &[0, 3], &dev);
        assert_eq!(
            loss::multilabel_margin(&empty, &targets, Reduction::None).shape(),
            [0]
        );
        for reduction in [Reduction::Sum, Reduction::Mean] {
            let y = loss::multilabel_margin(&empty, &targets, reduction);
            assert_eq!(y.item(), 0.0);
            assert!(y.backward().get(&empty).is_some_and(Tensor::is_empty));
        }
    }
}

#[test]
fn multilabel_margin_rejects_invalid_targets_even_after_padding() {
    let dev = Device::cpu();
    let x = Tensor::zeros(&[3], &dev);
    for values in [vec![0, -1, 3], vec![-1, -2, -1]] {
        let targets = Tensor::from_i32(values, &[3], &dev);
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                loss::multilabel_margin(&x, &targets, Reduction::None)
            }))
            .is_err()
        );
    }
}

#[test]
fn multilabel_soft_margin_and_custom_triplet_match_pytorch() {
    for dev in devices() {
        let x = Tensor::from_vec(vec![1., -2., 0.5, 0.2, 3., -4.], &[2, 3], &dev).requires_grad();
        let target = Tensor::from_vec(vec![1., 0., 1., 0., 1., 0.], &[2, 3], &dev);
        let weight = Tensor::from_vec(vec![1., 2., 0.5], &[3], &dev);
        let y = loss::multilabel_soft_margin(&x, &target, Some(&weight), Reduction::None);
        close(
            "multilabel soft margin",
            &y,
            &Tensor::from_vec(vec![0.26805207, 0.30146286], &[2], &dev),
            1e-6,
        );
        let grads = y.sum().backward();
        close(
            "multilabel soft margin gradient",
            grads.get(&x).unwrap(),
            &Tensor::from_vec(
                vec![
                    -0.08964714,
                    0.079468615,
                    -0.06292345,
                    0.18327801,
                    -0.03161725,
                    0.0029977018,
                ],
                &[2, 3],
                &dev,
            ),
            1e-6,
        );
        let single = loss::multilabel_soft_margin(
            &x.narrow(0, 0, 1).reshape(&[3]),
            &target.narrow(0, 0, 1).reshape(&[3]),
            Some(&weight),
            Reduction::None,
        );
        assert!(single.shape().is_empty());

        let a = Tensor::from_vec(vec![0.2, 0.5, 1., 2.], &[2, 2], &dev).requires_grad();
        let p = Tensor::from_vec(vec![0.3, 1., 2., 2.1], &[2, 2], &dev).requires_grad();
        let n = Tensor::from_vec(vec![0.4, 1.5, 2.2, 2.4], &[2, 2], &dev).requires_grad();
        let distance = |x: &Tensor, y: &Tensor| (x - y).abs().sum_axis(-1).squeeze(&[-1]);
        let y =
            loss::triplet_margin_with_distance(&a, &p, &n, distance, 1.0, true, Reduction::None);
        close(
            "custom triplet",
            &y,
            &Tensor::from_vec(vec![1., 1.6], &[2], &dev),
            1e-6,
        );
        let grads = y.sum().backward();
        for (x, expected) in [
            (&a, vec![-1., -1., -1., -1.]),
            (&p, vec![2., 2., 2., 2.]),
            (&n, vec![-1., -1., -1., -1.]),
        ] {
            close(
                "custom triplet gradient",
                grads.get(x).unwrap(),
                &Tensor::from_vec(expected, &[2, 2], &dev),
                1e-6,
            );
        }
    }
}

#[test]
fn indexed_cross_entropy_backward() {
    let grad = |y: &Tensor, x: &Tensor| y.sum().backward().get(x).unwrap().to_vec();
    for dev in devices() {
        let n = 257;
        let x = Tensor::zeros(&[3, n], &dev).requires_grad();
        let target = [256, 0, 123];
        let loss = x.cross_entropy(&target) * -6.0;
        assert!((loss.item() + 6.0 * (n as f32).ln()).abs() < 1e-5);
        for (i, v) in grad(&loss, &x).into_iter().enumerate() {
            let want = 2.0 * (f32::from(i % n == target[i / n] as usize) - 1.0 / n as f32);
            assert!((v - want).abs() < 1e-6, "{dev:?} {i}: {v} != {want}");
        }
        for bad in [f32::INFINITY, f32::NAN] {
            let x = Tensor::from_vec(vec![0.0, bad, 0.0], &[1, 3], &dev).requires_grad();
            let logp = x.detach().log_softmax(1).to_vec();
            let same = |a: f32, b: f32| a == b || (a.is_nan() && b.is_nan());
            let loss = x.cross_entropy(&[0]);
            assert!(
                same(loss.item(), -logp[0]),
                "{dev:?}: {} {}",
                loss.item(),
                -logp[0]
            );
            let want = logp
                .iter()
                .enumerate()
                .map(|(i, l)| l.exp() - f32::from(i == 0));
            let got = grad(&loss, &x);
            assert!(
                got.iter().zip(want).all(|(&a, b)| same(a, b)),
                "{dev:?}: {got:?}"
            );
        }
        let x = Tensor::zeros(&[0, n], &dev).requires_grad();
        let loss = x.cross_entropy(&[]);
        assert!(loss.item().is_nan());
        let g = loss.backward();
        assert!(g.get(&x).is_none_or(|g| g.is_empty()));
    }
}

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or(fixed.map(String::from))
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

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    assert_eq!(
        (got.shape(), got.dtype()),
        (want.shape(), want.dtype()),
        "{what}"
    );
    let scale = want.to_vec_f64().iter().fold(1.0f64, |m, v| m.max(v.abs()));
    if let Err(e) = got.check_close(want, Tolerance::absolute(tol * scale)) {
        panic!("{what} on {:?}: {e}", got.device());
    }
}

/// Every case in `F32`, and in `F64` where the device computes in it.
#[test]
fn cases_and_gradients() {
    for dev in devices() {
        let stored = io::from_bytes(FIXTURES, &dev).unwrap();
        for (dtype, tol) in [(DType::F32, 1e-5), (DType::F64, 1e-12)] {
            if dtype == DType::F64 && !dev.computes(dtype) {
                continue;
            }
            let fx = |name: String| stored.get(&name).map(|t| t.to_dtype(dtype));
            for (name, f) in CASES {
                let inputs = (0..).map_while(|i| fx(format!("{name}.x{i}")));
                let xs: Vec<Tensor> = inputs.map(|x| x.requires_grad()).collect();
                assert!(!xs.is_empty(), "no fixture for {name}");
                let y = f(&xs);
                close(name, &y, &fx(format!("{name}.y")).unwrap(), tol);
                let grads = y.backward_with(&fx(format!("{name}.w")).unwrap());
                for (i, x) in xs.iter().enumerate() {
                    let zeros = Tensor::zeros(x.shape(), &dev).to_dtype(dtype);
                    let got = grads.get(x).unwrap_or(&zeros);
                    let want = fx(format!("{name}.g{i}")).unwrap();
                    close(&format!("{name} grad {i}"), got, &want, 2.0 * tol);
                }
            }
        }
    }
}

#[test]
fn every_fixture_is_tested() {
    let fx = io::from_bytes(FIXTURES, &Device::cpu()).unwrap();
    for name in fx.keys().filter_map(|k| k.strip_suffix(".x0")) {
        assert!(
            CASES.iter().any(|c| c.0 == name),
            "fixture {name} is unused"
        );
    }
}

/// Values where the formulas give infinity or NaN if written as they read.
#[test]
fn extremes_stay_finite() {
    let inf = f32::INFINITY;
    for dev in devices() {
        let of = |v: &[f32]| Tensor::from_vec(v.to_vec(), &[v.len()], &dev);
        let grad = |y: &Tensor, x: &Tensor| y.sum().backward().get(x).unwrap().to_vec();

        // Certain and wrong, then certain and right.
        let p = of(&[0.0, 1.0, 0.0, 1.0]).requires_grad();
        let y = loss::bce(&p, &of(&[1.0, 0.0, 0.0, 1.0]), None, Reduction::None);
        assert_eq!(y.to_vec(), [100.0, 100.0, 0.0, 0.0], "{dev:?}");
        let g = grad(&y, &p);
        assert!(
            (g[0] / -1e12 - 1.0).abs() < 1e-5 && (g[1] / 1e12 - 1.0).abs() < 1e-5,
            "{g:?}"
        );
        assert!(g[2].abs() <= 1.0 && g[3].abs() <= 1.0, "{g:?} on {dev:?}");

        let x = of(&[200.0, -200.0, 200.0, -200.0, 30.0]).requires_grad();
        let y = loss::bce_with_logits(
            &x,
            &of(&[1.0, 0.0, 0.0, 1.0, 1.0]),
            None,
            None,
            Reduction::None,
        );
        let v = y.to_vec();
        assert_eq!(v[..4], [0.0, 0.0, 200.0, 200.0], "{dev:?}");
        assert!(
            (v[4] / 9.357623e-14 - 1.0).abs() < 1e-4,
            "{} on {dev:?}",
            v[4]
        );
        let g = grad(&y, &x);
        assert!(g[..2].iter().all(|v| v.abs() < 1e-30), "{g:?} on {dev:?}");
        assert_eq!(g[2..4], [1.0, -1.0], "{dev:?}");

        // A masked class, which is not the target.
        let x = Tensor::from_vec(vec![0.0, -inf, 0.0], &[1, 3], &dev).requires_grad();
        let target = Tensor::from_i32(vec![2], &[1], &dev);
        let soft = Tensor::from_vec(vec![0.0, 0.0, 1.0], &[1, 3], &dev);
        let options = CrossEntropy::default();
        for y in [
            x.cross_entropy(&[2]),
            options.forward(&x, &target),
            options.forward_soft(&x, &soft),
        ] {
            assert!((y.item() - 2f32.ln()).abs() < 1e-6, "{y} on {dev:?}");
            let g = grad(&y, &x);
            let right = g
                .iter()
                .zip([0.5, 0.0, -0.5])
                .all(|(g, w)| (g - w).abs() < 1e-6);
            assert!(right, "{g:?} on {dev:?}");
        }

        // No target counts: PyTorch gives NaN for the mean and 0 for the sum.
        let ignore = vec![2];
        let mean = CrossEntropy {
            ignore: ignore.clone(),
            ..Default::default()
        }
        .forward(&x, &target);
        assert!(mean.item().is_nan(), "{dev:?}");
        let sum = CrossEntropy {
            ignore,
            reduction: Reduction::Sum,
            ..Default::default()
        };
        assert_eq!(sum.forward(&x, &target).item(), 0.0, "{dev:?}");

        // Counts of 0 have no Stirling term.
        let y = loss::poisson_nll(&of(&[0.5]), &of(&[0.0]), true, true, 1e-8, Reduction::Sum);
        assert!((y.item() - 0.5f32.exp()).abs() < 1e-6, "{dev:?}");
    }
}

#[test]
fn reductions() {
    for dev in devices() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 9.0], &[2, 3], &dev);
        let zero = Tensor::zeros(&[2, 3], &dev);
        let of = |r| loss::lp(&x, &zero, 1.0, r);
        assert_eq!(of(Reduction::None).shape(), [2, 3]);
        for (r, want) in [
            (Reduction::Mean, 4.0),
            (Reduction::Sum, 24.0),
            (Reduction::BatchMean, 12.0),
        ] {
            let y = of(r);
            assert_eq!(y.shape(), [0usize; 0]);
            assert!((y.item() - want).abs() < 1e-5, "{r:?} on {dev:?}");
        }
        // Half types and integers compute in `F32`.
        let half = loss::mse(
            &x.to_dtype(DType::F16),
            &zero.to_dtype(DType::I32),
            Reduction::Sum,
        );
        assert_eq!((half.dtype(), half.item()), (DType::F32, 136.0), "{dev:?}");
    }
}

/// The versions for browsers, also without a graph.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn asynchronous_alignments() {
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        for name in ["ctc_mean", "ctc_infinite", "rnnt"] {
            let x = fx[&format!("{name}.x0")]
                .to_dtype(DType::F32)
                .requires_grad();
            let loss = Alignments::of(name, &x).unwrap();
            let (y, z) = (loss.run(), pollster::block_on(loss.run_async()));
            assert_eq!(y.to_vec(), z.to_vec(), "{name} on {dev:?}");
            let grad = |y: &Tensor| y.sum().backward().get(&x).unwrap().to_vec();
            assert_eq!(grad(&y), grad(&z), "{name} on {dev:?}");
        }
        let x = Tensor::zeros(&[4, 1, 3], &dev).requires_grad();
        let later = no_grad(|| Ctc::default().forward_async(&x, &[4], &[&[1]]));
        assert!(!pollster::block_on(later).is_tracked(), "{dev:?}");
        let empty = Tensor::zeros(&[4, 0, 3], &dev);
        let none: [&[u32]; 0] = [];
        assert_eq!(
            Ctc {
                reduction: Reduction::None,
                ..Default::default()
            }
            .forward(&empty, &[], &none)
            .shape(),
            [0]
        );
    }
}

/// `ln(sum(e^v))`.
fn total(v: &[f64]) -> f64 {
    let top = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    top + v.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
}

/// All 4^5 sequences of classes, merged as CTC says, against the loss of each target.
#[test]
fn ctc_adds_up_every_alignment() {
    let (time, classes) = (5, 4);
    let mut rng = Rng::new(7);
    let dev = Device::cpu();
    let x = Tensor::randn(&[time, 1, classes], &mut rng, &dev).to_dtype(DType::F64);
    let v = x.to_vec_f64();
    for blank in [0, 2] {
        let mut sums = std::collections::BTreeMap::<Vec<u32>, Vec<f64>>::new();
        for code in 0..classes.pow(time as u32) {
            let path: Vec<usize> = (0..time)
                .map(|t| code / classes.pow(t as u32) % classes)
                .collect();
            let mut merged = path.clone();
            merged.dedup();
            let labels = merged
                .iter()
                .filter(|&&c| c != blank)
                .map(|&c| c as u32)
                .collect();
            let p = path
                .iter()
                .enumerate()
                .map(|(t, c)| v[t * classes + c])
                .sum();
            sums.entry(labels).or_default().push(p);
        }
        assert!(sums.len() > 100);
        let options = Ctc {
            blank,
            reduction: Reduction::Sum,
            ..Default::default()
        };
        for (labels, ways) in &sums {
            let want = -total(ways);
            let tracked = options
                .forward(&x.requires_grad(), &[time], &[labels])
                .item_f64();
            let plain = no_grad(|| options.forward(&x, &[time], &[labels])).item_f64();
            assert!(
                (tracked - want).abs() < 1e-12,
                "{labels:?}: {tracked}, not {want}"
            );
            assert_eq!(tracked, plain, "{labels:?} without gradient");
        }
        // Three equal labels need two blanks between them, which makes five steps.
        let same = [(blank as u32 + 1) % 4; 3];
        assert_eq!(sums[&same.to_vec()].len(), 1);
        let y = options.forward(&x, &[time - 1], &[&same]);
        assert_eq!(y.item(), f32::INFINITY);
    }
}

/// Every order of blanks and labels, against the loss.
#[test]
fn rnnt_adds_up_every_alignment() {
    let (time, width, classes) = (4, 4, 5);
    let mut rng = Rng::new(8);
    let dev = Device::cpu();
    let x = Tensor::randn(&[1, time, width, classes], &mut rng, &dev).to_dtype(DType::F64);
    let v = x.to_vec_f64();
    for labels in [vec![], vec![2], vec![3, 3], vec![1, 4, 2]] {
        for steps in 1..=time {
            // A set bit gives a label, and a clear one moves on. The last move is a blank.
            let moves = steps + labels.len();
            let mut ways = Vec::new();
            for code in 0..1u32 << (moves - 1) {
                if code.count_ones() as usize != labels.len() {
                    continue;
                }
                let (mut t, mut u, mut p) = (0, 0, 0.0);
                for m in 0..moves {
                    let at = (t * width + u) * classes;
                    if code >> m & 1 == 1 {
                        p += v[at + labels[u] as usize];
                        u += 1;
                    } else {
                        p += v[at];
                        t += 1;
                    }
                }
                ways.push(p);
            }
            let want = -total(&ways);
            let options = Rnnt {
                log_probs: true,
                reduction: Reduction::Sum,
                ..Default::default()
            };
            let tracked = options
                .forward(&x.requires_grad(), &[steps], &[&labels])
                .item_f64();
            let plain = no_grad(|| options.forward(&x, &[steps], &[&labels])).item_f64();
            assert!(
                (tracked - want).abs() < 1e-12,
                "{labels:?}: {tracked}, not {want}"
            );
            assert_eq!(tracked, plain, "{labels:?} without gradient");
        }
    }
}

/// Long sequences whose likely paths are the wrong ones: the right one has probability e^-40000,
/// which no type holds.
#[test]
fn long_and_unlikely_alignments() {
    for dev in devices() {
        let (time, classes) = (2000, 3);
        let labels: Vec<u32> = (0..999).map(|i| 1 + i % 2).collect();
        let row = [0.0, -40.0, -40.0];
        let x = Tensor::from_vec(row.repeat(time), &[time, 1, classes], &dev).requires_grad();
        let options = Ctc {
            reduction: Reduction::Sum,
            ..Default::default()
        };
        let y = options.forward(&x, &[time], &[&labels]);
        // C(n + k, 2k) alignments would give every label once; longer runs cost 40 each.
        assert!(
            y.item().is_finite() && y.item() > 37_000.0 && y.item() < 40_000.0,
            "{y}"
        );
        // Each step is at one class, so its gradients add up to -1.
        let sums = y.backward().get(&x).unwrap().sum_axis(2).to_vec();
        assert!(sums.iter().all(|s| (s + 1.0).abs() < 1e-5), "{dev:?}");

        // As many steps as labels: the only alignment, of which two steps are against the odds.
        let odds = 900.0;
        let v = vec![
            0.0, -odds, -odds, 0.0, -odds, -odds, -odds, 0.0, -odds, -odds, -odds, 0.0,
        ];
        let x = Tensor::from_vec(v, &[4, 1, 3], &dev).requires_grad();
        let y = options.forward(&x, &[4], &[&[1, 2, 1, 2]]);
        assert_eq!(y.item(), 2.0 * odds, "{dev:?}");
        let g = y.backward().get(&x).unwrap().to_vec();
        assert_eq!(
            g,
            [
                0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0
            ],
            "{dev:?}"
        );

        // A transducer that gives 20 labels, each against the odds.
        let (time, width) = (300, 21);
        let v = [0.0, -odds].repeat(time * width);
        let x = Tensor::from_vec(v, &[1, time, width, 2], &dev);
        let options = Rnnt {
            log_probs: true,
            reduction: Reduction::Sum,
            ..Default::default()
        };
        // As many alignments as ways to place 20 labels in 300 steps, all alike.
        let ways: f64 = (1..=20).map(|i| ((299 + i) as f64 / i as f64).ln()).sum();
        let y = options.forward(&x, &[time], &[&[1; 20]]);
        assert!(
            (y.item() as f64 - (20.0 * odds as f64 - ways)).abs() < 0.01,
            "{y} on {dev:?}"
        );
    }
}

/// The kernels of the GPUs against the host in `f64`, around the sizes at which they change: steps in
/// eights, a group of 256 labels and the blank, and more labels, which the host takes.
#[test]
fn alignments_match_double_precision() {
    let mut rng = Rng::new(11);
    let cpu = Device::cpu();
    // Steps, classes, blank, and the labels of each sequence.
    let cases: [(usize, usize, usize, &[usize]); 7] = [
        (1, 3, 0, &[0, 1, 2]),
        (7, 4, 1, &[3, 0, 2]),
        (8, 5, 4, &[4, 1]),
        (9, 5, 0, &[0]),
        (70, 6, 2, &[31, 32, 33, 0, 20]),
        (600, 30, 0, &[255, 100]),
        (600, 30, 0, &[256, 3]),
    ];
    for (time, classes, blank, counts) in cases {
        let batch = counts.len();
        // Runs of equal labels, which need a blank between them.
        let labels: Vec<Vec<u32>> = counts
            .iter()
            .map(|&n| (0..n).map(|i| ((blank + 1 + i / 2 % (classes - 1)) % classes) as u32).collect())
            .collect();
        // The first sequence has all the steps, and the others fewer.
        let lengths: Vec<usize> = (0..batch).map(|i| (time - i * time / 9).max(1)).collect();
        let near = |got: &Tensor, want: &Tensor, what: &str| {
            let (got, want) = (got.to_vec_f64(), want.to_vec_f64());
            assert_eq!(got.len(), want.len(), "{what}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let same = g == w || (g.is_nan() && w.is_nan());
                assert!(same || (g - w).abs() < 2e-5 * w.abs().max(1.0), "{what} {i}: {g}, not {w}");
            }
        };
        let x = &Tensor::randn(&[time, batch, classes], &mut rng, &cpu) * 3.0;
        let ctc = |x: &Tensor, zero_infinity: bool| {
            let options = Ctc { blank, zero_infinity, reduction: Reduction::None };
            let x = x.requires_grad();
            let y = options.forward(&x.log_softmax(2), &lengths, &labels);
            let plain = no_grad(|| options.forward(&x.log_softmax(2), &lengths, &labels));
            (y.detach(), plain, y.sum().backward().get(&x).unwrap().clone())
        };
        let rows = counts.iter().max().unwrap() + 1;
        let steps = time.min(100);
        let z = &Tensor::randn(&[batch, steps, rows, classes], &mut rng, &cpu) * 3.0;
        let rnnt = |x: &Tensor| {
            let options = Rnnt { blank, log_probs: false, reduction: Reduction::None };
            let lengths: Vec<usize> = lengths.iter().map(|&n| n.min(steps)).collect();
            let x = x.requires_grad();
            let y = options.forward(&x, &lengths, &labels);
            let plain = no_grad(|| options.forward(&x, &lengths, &labels));
            (y.detach(), plain, y.sum().backward().get(&x).unwrap().clone())
        };
        let double = |x: &Tensor| x.to_dtype(DType::F64);
        let (want, zeros, wide) = (ctc(&double(&x), false), ctc(&double(&x), true), rnnt(&double(&z)));
        for dev in devices() {
            let (x, z) = (x.to_device(&dev), z.to_device(&dev));
            for (name, got, want) in [
                ("ctc", ctc(&x, false), &want),
                ("ctc without infinities", ctc(&x, true), &zeros),
                ("rnnt", rnnt(&z), &wide),
            ] {
                let what = |part: &str| format!("{name} {time} {counts:?} {part} on {}", dev.name());
                near(&got.0, &want.0, &what("loss"));
                near(&got.1, &want.0, &what("loss without gradient"));
                near(&got.2, &want.2, &what("gradient"));
            }
        }
    }
}

/// A loss without alignments is infinite, and one of broken logits is NaN, only in its sequence and
/// only if the logits are within its length.
#[test]
fn infinite_and_broken_sequences() {
    for dev in devices() {
        let mut v = vec![0.0; 4 * 3 * 3];
        // Step 1 of the second sequence, and step 3 of the first, which has 3.
        v[(3 + 1) * 3] = f32::NAN;
        v[3 * 3 * 3] = f32::NAN;
        let x = Tensor::from_vec(v.clone(), &[4, 3, 3], &dev).requires_grad();
        for zero_infinity in [false, true] {
            let options = Ctc {
                zero_infinity,
                reduction: Reduction::None,
                ..Default::default()
            };
            let y = options.forward(&x, &[3, 4, 2], &[&[1, 2][..], &[1], &[1, 1]]);
            let (y, g) = (
                y.to_vec(),
                y.sum()
                    .backward()
                    .get(&x)
                    .unwrap()
                    .permute(&[1, 0, 2])
                    .to_vec(),
            );
            assert!(
                y[0].is_finite() && g[..12].iter().all(|v| v.is_finite()),
                "{dev:?}"
            );
            assert!(
                y[1].is_nan() && g[12..24].iter().any(|v| v.is_nan()),
                "{dev:?}"
            );
            if zero_infinity {
                assert!(y[2] == 0.0 && g[24..].iter().all(|v| *v == 0.0), "{dev:?}");
            } else {
                assert!(
                    y[2] == f32::INFINITY && g[24..].iter().any(|v| v.is_nan()),
                    "{dev:?}"
                );
            }
        }
        let x = Tensor::from_vec(v[..24].to_vec(), &[2, 2, 2, 3], &dev);
        let options = Rnnt {
            reduction: Reduction::None,
            ..Default::default()
        };
        let y = options.forward(&x, &[2, 2], &[&[1], &[2]]).to_vec();
        assert!(y[0].is_nan() != y[1].is_nan(), "{y:?} on {dev:?}");
    }
}

/// The options that a shape or a class out of place would silently spoil.
#[cfg(not(target_arch = "wasm32"))] // A panic ends the program there.
#[test]
fn wrong_arguments_panic() {
    let dev = Device::cpu();
    let x = Tensor::zeros(&[4, 2, 3], &dev);
    let fails = |f: &dyn Fn() -> Tensor| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f().shape().to_vec())).is_err()
    };
    let ctc = Ctc::default();
    let of = |lengths: &[usize], labels: &[&[u32]]| fails(&|| ctc.forward(&x, lengths, labels));
    assert!(!of(&[4, 4], &[&[1], &[2]]));
    assert!(of(&[5, 4], &[&[1], &[2]]), "more steps than there are");
    assert!(of(&[4, 4], &[&[1], &[3]]), "a label that is not a class");
    assert!(of(&[4, 4], &[&[1], &[0]]), "the blank as a label");
    assert!(of(&[4], &[&[1]]), "a sequence without target");
    let (a, b) = (Tensor::zeros(&[4, 1], &dev), Tensor::zeros(&[4], &dev));
    assert!(
        fails(&|| loss::mse(&a, &b, Reduction::Mean)),
        "shapes that would broadcast"
    );
    let target = Tensor::from_i32(vec![0, -100, 1, 1], &[4], &dev);
    let logits = Tensor::zeros(&[4, 3], &dev);
    assert!(
        fails(&|| CrossEntropy::default().forward(&logits, &target)),
        "-100 without ignore"
    );
}

/// Cross-entropy by rows, which writes no `log_softmax`: short, long and many rows, with every option,
/// against `F64`, whose losses are composed.
#[test]
fn cross_entropy_of_rows_matches_double_precision() {
    let cpu = Device::cpu();
    let grad = |y: &Tensor, x: &Tensor| y.backward_with(&Tensor::ones(y.shape(), x.device()).to_dtype(y.dtype())).get(x).unwrap().clone();
    for dev in devices() {
        let mut rng = Rng::new(11);
        for (rows, classes) in [(1, 1), (5, 10), (3, 33), (7, 255), (2, 1000), (3, 1024), (2, 1025), (3, 5000), (66000, 34)] {
            // Far from 0, where a loss made from large sums would lose its digits.
            let x = &(&Tensor::randn(&[rows, classes], &mut rng, &cpu) * 4.0) + 300.0;
            let p = Tensor::randn(&[rows, classes], &mut rng, &cpu).softmax(1);
            let w = Tensor::uniform(&[classes], 0.1, 2.0, &mut rng, &cpu);
            let t: Vec<i32> = (0..rows).map(|i| if i % 4 == 3 { -100 } else { (i * 7919 % classes) as i32 }).collect();
            for (smoothing, weighted) in [(0.0, false), (0.1, false), (0.0, true), (0.2, true)] {
                let run = |d: &Device, ty: DType| {
                    let o = CrossEntropy {
                        weight: weighted.then(|| w.to_device(d)),
                        smoothing,
                        ignore: vec![-100],
                        reduction: Reduction::None,
                    };
                    let x = x.to_device(d).to_dtype(ty).requires_grad();
                    let y = o.forward(&x, &Tensor::from_i32(t.clone(), &[rows], d));
                    let mean = CrossEntropy { reduction: Reduction::Mean, ..o.clone() };
                    let mean = no_grad(|| mean.forward(&x, &Tensor::from_i32(t.clone(), &[rows], d)));
                    [grad(&y, &x), y, mean]
                };
                let want = run(&cpu, DType::F64);
                for (i, (got, want)) in run(&dev, DType::F32).iter().zip(&want).enumerate() {
                    let what = format!("{rows}x{classes}, smoothing {smoothing}, weights {weighted}, {i}");
                    close(&what, &got.to_device(&cpu), &want.to_dtype(DType::F32), 1e-6 * 8.0);
                }
            }
            for smoothing in [0.0, 0.1] {
                let run = |d: &Device, ty: DType| {
                    let o = CrossEntropy { smoothing, reduction: Reduction::None, ..Default::default() };
                    let x = x.to_device(d).to_dtype(ty).requires_grad();
                    let y = o.forward_soft(&x, &p.to_device(d).to_dtype(ty));
                    [grad(&y, &x), y]
                };
                let want = run(&cpu, DType::F64);
                for (i, (got, want)) in run(&dev, DType::F32).iter().zip(&want).enumerate() {
                    let what = format!("soft {rows}x{classes}, smoothing {smoothing}, {i}");
                    close(&what, &got.to_device(&cpu), &want.to_dtype(DType::F32), 1e-6 * 8.0);
                }
            }
        }
        // A class of probability 0 counts nothing, and one of almost 1 keeps the digits of its loss.
        let x = Tensor::from_vec(vec![f32::NEG_INFINITY, 0.0, 1.0], &[1, 3], &dev);
        let p = Tensor::from_vec(vec![0.0, 0.5, 0.5], &[1, 3], &dev);
        let y = CrossEntropy::default().forward_soft(&x, &p).item();
        assert!((y - 0.813_261_7).abs() < 1e-6, "{dev:?}: {y}");
        let mut row = vec![0.0; 40];
        row[7] = 20.0;
        let y = Tensor::from_vec(row, &[1, 40], &dev).cross_entropy(&[7]).item();
        let want = (39.0 * (-20f64).exp()).ln_1p();
        assert!((f64::from(y) / want - 1.0).abs() < 1e-5, "{dev:?}: {y}, not {want}");
    }
}

/// The gradients of a layer normalization, which a kernel computes by rows, against `F64`.
#[test]
fn layer_norm_gradients_match_double_precision() {
    let cpu = Device::cpu();
    for dev in devices() {
        let mut rng = Rng::new(13);
        for (rows, n) in [(1, 1), (100, 3), (5, 15), (17, 16), (33, 63), (18, 64), (7, 65), (5, 256), (6, 257), (3, 1024), (2, 1025), (3, 5000), (70000, 17)] {
            // Rows with different scales, away from 0.
            let x = &(&Tensor::randn(&[rows, n], &mut rng, &cpu) * &Tensor::uniform(&[rows, 1], 0.1, 1.0, &mut rng, &cpu)) + 2.0;
            let g = Tensor::randn(&[rows, n], &mut rng, &cpu);
            let (w, b) = (Tensor::randn(&[n], &mut rng, &cpu), Tensor::randn(&[n], &mut rng, &cpu));
            let run = |d: &Device, ty: DType, shifted: bool| {
                let [x, w, b] = [&x, &w, &b].map(|t| t.to_device(d).to_dtype(ty).requires_grad());
                let y = forja::nn::layer_norm_scaled(&x, 1e-2, &w, shifted.then_some(&b));
                let grads = y.backward_with(&g.to_device(d).to_dtype(ty));
                let mut all = vec![y.detach()];
                all.extend([&x, &w, &b][..2 + shifted as usize].iter().map(|t| grads.get(t).unwrap().clone()));
                all.iter().map(|t| t.to_device(&cpu).to_dtype(DType::F32)).collect::<Vec<_>>()
            };
            for shifted in [false, true] {
                let (got, want) = (run(&dev, DType::F32, shifted), run(&cpu, DType::F64, shifted));
                for (what, (got, want)) in ["result", "x", "scale", "shift"].iter().zip(got.iter().zip(&want)) {
                    close(&format!("{what} of {rows}x{n}, {shifted}"), got, want, 1e-5);
                }
            }
            // Without a scale.
            let run = |d: &Device, ty: DType| {
                let x = x.to_device(d).to_dtype(ty).requires_grad();
                let y = x.normalize(&[-1], 1e-2);
                let g = y.backward_with(&g.to_device(d).to_dtype(ty)).get(&x).unwrap().clone();
                g.to_device(&cpu).to_dtype(DType::F32)
            };
            let (got, want) = (run(&dev, DType::F32), run(&cpu, DType::F64));
            close(&format!("{rows}x{n} without a scale"), &got, &want, 1e-5);
        }
        // A row that is not a number spoils no other.
        let x = Tensor::from_vec([vec![f32::NAN; 40], (0..40).map(|i| i as f32).collect()].concat(), &[2, 40], &dev);
        let (x, w) = (x.requires_grad(), Tensor::ones(&[40], &dev));
        let g = forja::nn::layer_norm_scaled(&x, 1e-5, &w, None).square().sum().backward().get(&x).unwrap().to_vec();
        assert!(g[..40].iter().all(|v| v.is_nan()) && g[40..].iter().all(|v| v.is_finite()), "{dev:?}: {g:?}");
    }
}

/// The gradients of softmax and its logarithm, which a kernel computes by rows, against `F64`.
#[test]
fn softmax_gradients_match_double_precision() {
    let cpu = Device::cpu();
    for dev in devices() {
        let mut rng = Rng::new(12);
        for (rows, n) in [(1, 1), (100, 3), (5, 15), (17, 16), (33, 63), (18, 64), (7, 65), (5, 256), (6, 257), (3, 1024), (2, 1025), (3, 5000), (70000, 17)] {
            let x = &Tensor::randn(&[rows, n], &mut rng, &cpu) * 3.0;
            let g = Tensor::randn(&[rows, n], &mut rng, &cpu);
            for log in [false, true] {
                let run = |d: &Device, ty: DType| {
                    let x = x.to_device(d).to_dtype(ty).requires_grad();
                    let y = if log { x.log_softmax(1) } else { x.softmax(1) };
                    y.backward_with(&g.to_device(d).to_dtype(ty)).get(&x).unwrap().to_device(&cpu)
                };
                let what = format!("{rows}x{n}, logarithm {log}");
                close(&what, &run(&dev, DType::F32), &run(&cpu, DType::F64).to_dtype(DType::F32), 3e-6);
            }
        }
        // A row that is not a number spoils no other.
        let x = Tensor::from_vec([vec![f32::NAN; 40], vec![1.0; 40]].concat(), &[2, 40], &dev).requires_grad();
        let g = x.softmax(1).square().sum().backward().get(&x).unwrap().to_vec();
        assert!(g[..40].iter().all(|v| v.is_nan()) && g[40..].iter().all(|v| v.abs() < 1e-8), "{dev:?}: {g:?}");
    }
}
