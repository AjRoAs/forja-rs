//! The one-pass kernels of backend/paired.rs against the same loss composed in `F64` on the CPU, with odd
//! lengths, zeros, infinities and NaN, on every device.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, dead_code))]

use forja::loss::{self, CrossEntropy, Reduction};
use forja::{DType, Device, Rng, Status, Tensor, no_grad};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES")
        .ok()
        .or(fixed.map(String::from))
}

/// Profiling on CUDA holds the launches back, and hangs if another thread waits for the device meanwhile.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn devices() -> Vec<Device> {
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

/// Of the prediction, the target and a third input.
type Loss = fn(&Tensor, &Tensor, &Tensor, Reduction) -> Tensor;
/// What the inputs have to be.
#[derive(Clone, Copy, PartialEq)]
enum Of {
    /// Any number, and signs as the third.
    Numbers,
    /// Any number for a sign.
    Signs,
    /// Any number for a probability.
    Chances,
    /// Two probabilities.
    TwoChances,
    /// Any number for a count.
    Counts,
    /// A rate for a count.
    Rates,
    /// The third is a variance.
    Variances,
}

/// Of a variance, and the same number in `F32`: near a gradient of 0 it counts 500 times.
const LEAST: f64 = 1.0 / 1024.0;

const LOSSES: &[(&str, Of, Loss)] = &[
    ("mse", Of::Numbers, |a, b, _, r| loss::mse(a, b, r)),
    ("l1", Of::Numbers, |a, b, _, r| loss::lp(a, b, 1.0, r)),
    ("huber", Of::Numbers, |a, b, _, r| loss::huber(a, b, 0.7, r)),
    ("smooth_l1", Of::Numbers, |a, b, _, r| {
        loss::smooth_l1(a, b, 0.3, r)
    }),
    ("gaussian", Of::Variances, |a, b, c, r| {
        loss::gaussian_nll(a, b, c, false, LEAST, r)
    }),
    ("gaussian full", Of::Variances, |a, b, c, r| {
        loss::gaussian_nll(a, b, c, true, LEAST, r)
    }),
    ("poisson", Of::Counts, |a, b, _, r| {
        loss::poisson_nll(a, b, true, false, 1e-8, r)
    }),
    ("poisson full", Of::Counts, |a, b, _, r| {
        loss::poisson_nll(a, b, true, true, 1e-8, r)
    }),
    ("poisson of rates", Of::Rates, |a, b, _, r| {
        loss::poisson_nll(a, b, false, true, 1e-3, r)
    }),
    ("bce", Of::TwoChances, |a, b, _, r| loss::bce(a, b, None, r)),
    ("bce_with_logits", Of::Chances, |a, b, _, r| {
        loss::bce_with_logits(a, b, None, None, r)
    }),
    ("kl_div", Of::Chances, |a, b, _, r| {
        loss::kl_div(a, b, false, r)
    }),
    ("kl_div of logarithms", Of::Numbers, |a, b, _, r| {
        loss::kl_div(a, b, true, r)
    }),
    ("hinge_embedding", Of::Signs, |a, b, _, r| {
        loss::hinge_embedding(a, b, 0.4, r)
    }),
    ("soft_margin", Of::Signs, |a, b, _, r| {
        loss::soft_margin(a, b, r)
    }),
    ("margin_ranking", Of::Numbers, |a, b, c, r| {
        loss::margin_ranking(a, b, c, 0.2, r)
    }),
];

/// The three inputs of a loss, with `n` values each and some exact ones among them.
fn inputs(of: Of, n: usize, rng: &mut Rng) -> [Vec<f32>; 3] {
    let cpu = Device::cpu();
    let mut normal = || Tensor::randn(&[n], rng, &cpu).to_vec();
    let (mut a, mut b, c) = (normal(), normal(), normal());
    let chance = |v: &mut Vec<f32>| {
        v.iter_mut()
            .for_each(|x| *x = 1.0 / (1.0 + (-2.0 * *x).exp()))
    };
    let sign = |v: &[f32]| v.iter().map(|x| x.signum()).collect::<Vec<_>>();
    let mut c = if of == Of::Variances {
        c.iter().map(|x| x.abs()).collect()
    } else {
        sign(&c)
    };
    match of {
        Of::Numbers | Of::Variances => {}
        Of::Signs => b = sign(&b),
        Of::Chances => chance(&mut b),
        Of::TwoChances => {
            chance(&mut a);
            chance(&mut b);
        }
        Of::Counts | Of::Rates => b.iter_mut().for_each(|x| *x = (x.abs() * 3.0).floor()),
    }
    if of == Of::Rates {
        a.iter_mut().for_each(|x| *x = x.abs());
    }
    // Equal values, targets that are certain and a variance under the least one.
    if n > 6 {
        match of {
            Of::Numbers | Of::Variances => a[3] = b[3],
            Of::Chances | Of::TwoChances => (b[3], b[4]) = (0.0, 1.0),
            _ => {}
        }
        if of == Of::Variances {
            c[5] = 0.0;
        }
        if of == Of::TwoChances {
            (a[3], a[4], a[5], a[6]) = (0.0, 1.0, 1e-20, 1.0 - 1e-6);
        }
    }
    [a, b, c]
}

#[track_caller]
fn near(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    assert_eq!(got.shape(), want.shape(), "{what} on {:?}", got.device());
    for (i, (g, w)) in got
        .to_vec_f64()
        .into_iter()
        .zip(want.to_vec_f64())
        .enumerate()
    {
        let same = g == w || g.is_nan() && w.is_nan() || (g - w).abs() <= tol * w.abs().max(1.0);
        assert!(same, "{what} on {:?}: {g} for {w} at {i}", got.device());
    }
}

fn wide(v: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f64(
        v.iter().map(|&x| f64::from(x)).collect(),
        shape,
        &Device::cpu(),
    )
}

/// Every loss with every reduction, and its gradients, one input at a time and all at once.
#[test]
fn losses_match_their_composition_in_f64() {
    let _one = one_at_a_time();
    let rng = &mut Rng::new(3);
    let reductions = [
        Reduction::None,
        Reduction::Mean,
        Reduction::Sum,
        Reduction::BatchMean,
    ];
    for dev in devices() {
        for &(name, of, f) in LOSSES {
            // Under, at and over the parts of the kernels and the lanes and tasks of the CPU.
            for shape in [vec![1], vec![7], vec![5, 13], vec![31, 33], vec![3, 16411]] {
                let n = shape.iter().product();
                let given = inputs(of, n, rng);
                for r in reductions {
                    let g_shape = if r == Reduction::None {
                        shape.clone()
                    } else {
                        vec![]
                    };
                    let g_len: usize = g_shape.iter().product();
                    let g: Vec<f32> = (0..g_len).map(|i| (i % 5) as f32 - 1.5).collect();
                    let g = [
                        Tensor::from_vec(g.clone(), &g_shape, &dev),
                        wide(&g, &g_shape),
                    ];
                    for tracked in [0b001, 0b011, 0b100, 0b111] {
                        let side = |x: Tensor, i: usize| {
                            if tracked >> i & 1 == 1 {
                                x.requires_grad()
                            } else {
                                x
                            }
                        };
                        let x: [Tensor; 3] = std::array::from_fn(|i| {
                            side(Tensor::from_vec(given[i].clone(), &shape, &dev), i)
                        });
                        let w: [Tensor; 3] =
                            std::array::from_fn(|i| side(wide(&given[i], &shape), i));
                        let y = f(&x[0], &x[1], &x[2], r);
                        let want = f(&w[0], &w[1], &w[2], r);
                        let what = format!("{name} {shape:?} {r:?}, gradients {tracked:b}");
                        // A sum of many terms may have lost as many digits.
                        let size = if r == Reduction::Sum {
                            1.0 + (n as f64).sqrt()
                        } else {
                            1.0
                        };
                        near(&what, &y, &want, 4e-6 * size);
                        let (gx, gw) = (y.backward_with(&g[0]), want.backward_with(&g[1]));
                        for i in 0..3 {
                            let (got, want) = (gx.get(&x[i]), gw.get(&w[i]));
                            assert_eq!(got.is_some(), want.is_some(), "{what}, input {i}");
                            if let (Some(got), Some(want)) = (got, want) {
                                near(&format!("{what}, input {i}"), got, want, 6e-6);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The gradient of a variance is what is left of two numbers that are often nearly equal.
#[test]
fn a_variance_that_is_nearly_right() {
    let _one = one_at_a_time();
    let rng = &mut Rng::new(11);
    let [a, b, off] = [0; 3].map(|_| Tensor::randn(&[200_000], rng, &Device::cpu()).to_vec());
    let square = |i: usize| (a[i] - b[i]).powi(2);
    let var: Vec<f32> = (0..a.len()).map(|i| square(i) * (1.0 + 0.1 * off[i])).collect();
    let grad = |x: [&Tensor; 2], var: Tensor| {
        let var = var.requires_grad();
        let y = loss::gaussian_nll(x[0], x[1], &var, false, LEAST, Reduction::Sum);
        y.backward().get(&var).unwrap().clone()
    };
    let shape = [a.len()];
    let want = grad([&wide(&a, &shape), &wide(&b, &shape)], wide(&var, &shape));
    for dev in devices() {
        let of = |v: &[f32]| Tensor::from_vec(v.to_vec(), &shape, &dev);
        near("variance", &grad([&of(&a), &of(&b)], of(&var)), &want, 2e-6);
    }
}

/// A NaN in the prediction reaches its loss and the mean, and infinities give what they should.
#[test]
fn losses_of_nan_and_infinity() {
    let _one = one_at_a_time();
    for dev in devices() {
        // Shaders may take for granted that there are none.
        // Behind a server only the name tells what the device is.
        let shader = dev.id().starts_with("gpu") || dev.name().contains("Vulkan");
        if shader || dev.id() == "webgl" {
            continue;
        }
        for &(name, of, f) in LOSSES {
            let [mut a, b, c] = inputs(of, 40, &mut Rng::new(5));
            a[33] = f32::NAN;
            let of = |v: &[f32]| Tensor::from_vec(v.to_vec(), &[40], &dev);
            let (x, b, c) = (of(&a).requires_grad(), of(&b), of(&c));
            // A target of 1 takes the other branch of the hinge.
            let y = f(&x, &b, &c, Reduction::None).to_vec();
            for (i, v) in y.iter().enumerate() {
                assert_eq!(v.is_nan(), i == 33, "{name} on {dev:?} at {i}: {v}");
            }
            assert!(
                f(&x, &b, &c, Reduction::Mean).item().is_nan(),
                "{name} on {dev:?}"
            );
        }
        let inf = f32::INFINITY;
        let of = |v: &[f32]| Tensor::from_vec(v.to_vec(), &[v.len()], &dev);
        let (x, zero) = (of(&[inf, -inf, inf, 1e30]), of(&[0.0; 4]));
        let none = Reduction::None;
        assert_eq!(loss::mse(&x, &zero, none).to_vec(), [inf; 4], "{dev:?}");
        assert_eq!(
            loss::lp(&x, &zero, 1.0, none).to_vec(),
            [inf, inf, inf, 1e30]
        );
        assert_eq!(
            loss::huber(&x, &zero, 1.0, none).to_vec(),
            [inf, inf, inf, 1e30]
        );
        let sign = of(&[-1.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            loss::soft_margin(&x, &sign, none).to_vec(),
            [inf, inf, 0.0, 0.0]
        );
    }
}

#[test]
fn losses_of_nothing() {
    let _one = one_at_a_time();
    for dev in devices() {
        let x = Tensor::zeros(&[0, 3], &dev);
        for &(name, _, f) in LOSSES {
            assert_eq!(f(&x, &x, &x, Reduction::None).shape(), [0, 3], "{name}");
            assert_eq!(
                f(&x, &x, &x, Reduction::Sum).item(),
                0.0,
                "{name} on {dev:?}"
            );
        }
        let y = Tensor::einsum("bij,bij->b", &[&Tensor::zeros(&[2, 0, 3], &dev); 2]);
        assert_eq!(y.to_vec(), [0.0; 2], "{dev:?}");
    }
}

/// What goes over rows, with few and many of them, short and long.
#[test]
fn rows_match_their_composition_in_f64() {
    let _one = one_at_a_time();
    type Op = fn(&Tensor, &Tensor) -> Tensor;
    const OPS: &[(&str, Op)] = &[
        ("dot", |a, b| Tensor::einsum("bi,bi->b", &[a, b])),
        ("distance", |a, b| a.pairwise_distance(b, 2.0, 1e-6)),
        ("cosine", |a, b| a.cosine_similarity(b, -1, 1e-8)),
        ("triplet_margin", |a, b| {
            let far = b.detach() * -0.5;
            loss::triplet_margin(a, b, &far, 1.0, 2.0, false, Reduction::Mean)
        }),
        ("cosine_embedding", |a, b| {
            let signs = (0..a.shape()[0])
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            let y = Tensor::from_vec(signs, &a.shape()[..1], a.device());
            loss::cosine_embedding(a, b, &y, 0.1, Reduction::Mean)
        }),
    ];
    let rng = &mut Rng::new(4);
    let cpu = Device::cpu();
    for dev in devices() {
        for shape in [[1, 1], [1, 70000], [3, 129], [130, 257], [5000, 3]] {
            let n = shape[0] * shape[1];
            let mut a = Tensor::randn(&[n], rng, &cpu).to_vec();
            let b = Tensor::randn(&[n], rng, &cpu).to_vec();
            if shape[0] > 2 {
                // A row of zeros, whose cosine is 0.
                a[..shape[1]].fill(0.0);
            }
            for (name, f) in OPS {
                for tracked in [0b01, 0b10, 0b11] {
                    let side = |x: Tensor, i: usize| {
                        if tracked >> i & 1 == 1 {
                            x.requires_grad()
                        } else {
                            x
                        }
                    };
                    let (x, y) = (
                        side(Tensor::from_vec(a.clone(), &shape, &dev), 0),
                        side(Tensor::from_vec(b.clone(), &shape, &dev), 1),
                    );
                    let (wx, wy) = (side(wide(&a, &shape), 0), side(wide(&b, &shape), 1));
                    let (got, want) = (f(&x, &y), f(&wx, &wy));
                    let what = format!("{name} {shape:?}, gradients {tracked:b}");
                    near(&what, &got, &want, 2e-5);
                    let (g, w) = (got.sum().backward(), want.sum().backward());
                    for (x, w) in [(g.get(&x), w.get(&wx)), (g.get(&y), w.get(&wy))] {
                        if let (Some(x), Some(w)) = (x, w) {
                            near(&what, x, w, 2e-5);
                        }
                    }
                }
            }
        }
    }
}

/// Also with classes that do not exist, which a GPU counts without a right class.
#[test]
fn multi_margin_matches_its_composition_in_f64() {
    let _one = one_at_a_time();
    let rng = &mut Rng::new(6);
    for dev in devices() {
        for [n, classes] in [[1, 1], [1, 9], [3, 1000], [700, 33], [40000, 2]] {
            let x = Tensor::randn(&[n, classes], rng, &Device::cpu()).to_vec();
            let class: Vec<i32> = (0..n).map(|i| (i * 7919 % classes) as i32).collect();
            for (p, r) in [
                (1, Reduction::Mean),
                (2, Reduction::Mean),
                (1, Reduction::None),
                (2, Reduction::Sum),
            ] {
                let t = Tensor::from_i32(class.clone(), &[n], &dev);
                let a = Tensor::from_vec(x.clone(), &[n, classes], &dev).requires_grad();
                let b = wide(&x, &[n, classes]).requires_grad();
                let y = loss::multi_margin(&a, &t, p, 0.5, None, r);
                let want = loss::multi_margin(&b, &t.to_device(&Device::cpu()), p, 0.5, None, r);
                let what = format!("[{n}, {classes}], p = {p}, {r:?}");
                near(&what, &y, &want, 1e-5 * (1.0 + (n as f64).sqrt()));
                let (g, w) = (y.sum().backward(), want.sum().backward());
                near(&what, g.get(&a).unwrap(), w.get(&b).unwrap(), 1e-5);
            }
        }
    }
}

/// Diagonals go through strides and not through a list of positions.
#[test]
fn einsum_takes_diagonals() {
    let _one = one_at_a_time();
    for dev in devices() {
        let x = Tensor::from_vec((0..150).map(|i| i as f32).collect(), &[6, 5, 5], &dev)
            .requires_grad();
        let y = Tensor::einsum("bii->bi", &[&x]);
        let want: Vec<f32> = (0..30).map(|i| (i / 5 * 25 + i % 5 * 6) as f32).collect();
        assert_eq!((y.shape(), y.to_vec()), (&[6, 5][..], want), "{dev:?}");
        let g = (&y * &y.detach()).sum().backward();
        let want: Vec<f32> = (0..150)
            .map(|i| if i % 25 % 6 == 0 { i as f32 } else { 0.0 })
            .collect();
        assert_eq!(g.get(&x).unwrap().to_vec(), want, "{dev:?}");
        let cube = Tensor::from_vec((0..27).map(|i| i as f32).collect(), &[3, 3, 3], &dev);
        assert_eq!(
            Tensor::einsum("iii->i", &[&cube]).to_vec(),
            [0.0, 13.0, 26.0],
            "{dev:?}"
        );
        assert_eq!(
            Tensor::einsum("iij->j", &[&cube]).to_vec(),
            [36.0, 39.0, 42.0],
            "{dev:?}"
        );
    }
}

/// The composed forms give the same numbers, so only the kernels tell whether they ran.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn one_pass_each() {
    let _one = one_at_a_time();
    let kernels = ["cuda", "hip", "opencl", "gpu"];
    for dev in devices()
        .into_iter()
        .filter(|d| kernels.iter().any(|k| d.id().starts_with(k)))
    {
        let x = Tensor::randn(&[64, 100], &mut Rng::new(1), &dev);
        let y = (&x * 0.5).detach();
        let leaf = x.requires_grad();
        let run = || {
            for &(_, _, f) in LOSSES {
                f(&leaf, &y, &y, Reduction::Mean).backward();
            }
            no_grad(|| x.pairwise_distance(&y, 2.0, 1e-6)).to_vec();
        };
        run();
        let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
        let count = |name: &str| {
            let found = report
                .by_kernel()
                .into_iter()
                .filter(|k| k.0.ends_with(name));
            found.map(|k| k.1).sum::<u64>() as usize
        };
        assert_eq!(
            count("paired_sum"),
            LOSSES.len(),
            "{dev:?}: {:?}",
            report.by_kernel()
        );
        assert_eq!(count("paired_grad"), LOSSES.len(), "{dev:?}");
        assert_eq!(count("paired_rows"), 1, "{dev:?}");
    }
}

/// Half types go through `F32`.
#[test]
fn half_types() {
    let _one = one_at_a_time();
    for dev in devices() {
        let x = Tensor::from_vec(vec![0.5, -1.0, 2.0], &[3], &dev)
            .to_dtype(DType::F16)
            .requires_grad();
        let y = loss::huber(&x, &Tensor::zeros(&[3], &dev), 1.0, Reduction::Sum);
        assert_eq!((y.item(), y.dtype()), (2.125, DType::F32), "{dev:?}");
        let g = y.backward();
        let g = g.get(&x).unwrap();
        assert_eq!(
            (g.to_vec(), g.dtype()),
            (vec![0.5, -1.0, 1.0], DType::F16),
            "{dev:?}"
        );
    }
}

/// Products with many rows of transposed weights, which the CPU cuts into parts.
#[test]
fn products_by_parts() {
    let _one = one_at_a_time();
    let rng = &mut Rng::new(8);
    for dev in devices() {
        for [m, k, n] in [
            [33, 129, 517],
            [70, 64, 1031],
            [257, 100, 100],
            [1, 300, 4099],
        ] {
            let a = Tensor::randn(&[m, k], rng, &Device::cpu()).to_vec();
            let w = Tensor::randn(&[n, k], rng, &Device::cpu()).to_vec();
            let y = Tensor::from_vec(a.clone(), &[m, k], &dev).matmul_t(&Tensor::from_vec(
                w.clone(),
                &[n, k],
                &dev,
            ));
            let want = wide(&a, &[m, k]).matmul_t(&wide(&w, &[n, k]));
            near(&format!("[{m}, {k}, {n}]"), &y, &want, 2e-5);
        }
    }
}

/// Both kinds along every axis, with ties, a value far above the rest wherever a maximum could be lost, and one
/// that leaves a logarithm of 1e-8.
#[test]
fn softmax_along_any_axis_matches_f64() {
    let _one = one_at_a_time();
    let rng = &mut Rng::new(9);
    for dev in devices() {
        for shape in [
            [1, 1, 1],
            [3, 1, 7],
            [5, 300, 1],
            [2, 257, 3],
            [70, 10, 33],
            [1, 5000, 2],
        ] {
            let n: usize = shape.iter().product();
            let mut x = Tensor::randn(&[n], rng, &Device::cpu()).to_vec();
            for at in [0, n / 3, n - 1] {
                x[at] = 95.0;
            }
            if n > 40 {
                (x[7], x[8]) = (18.0, 18.0);
            }
            let (a, b) = (Tensor::from_vec(x.clone(), &shape, &dev), wide(&x, &shape));
            for axis in 0..3 {
                let what = format!("{shape:?} along {axis}");
                near(&what, &a.softmax(axis), &b.softmax(axis), 1e-6);
                near(
                    &format!("log, {what}"),
                    &a.log_softmax(axis),
                    &b.log_softmax(axis),
                    2e-6,
                );
            }
        }
        // The largest is almost certain: its logarithm is minus the sum of the others.
        let x = Tensor::from_vec(vec![0.0, 18.0, -1.0, 18.0, 0.0, -1.0], &[2, 3], &dev);
        let want = -((-18f64).exp() + (-19f64).exp()).ln_1p();
        for (y, at) in [
            (x.log_softmax(1), [1, 3]),
            (x.transpose(0, 1).log_softmax(0).transpose(0, 1), [1, 3]),
        ] {
            let y = y.to_vec();
            for i in at {
                let error = (f64::from(y[i]) - want).abs();
                assert!(error < 1e-6 * want.abs(), "{} for {want} on {dev:?}", y[i]);
            }
        }
    }
}

/// The way through `log_softmax` gives the same values, but writes and reads all of it.
#[test]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn cross_entropy_takes_two_kernels() {
    let _one = one_at_a_time();
    let gpu = |d: &Device| ["gpu", "cuda", "hip", "opencl"].iter().any(|p| d.id().starts_with(p));
    for dev in devices().into_iter().filter(gpu) {
        let x = Tensor::randn(&[64, 100], &mut Rng::new(1), &dev);
        let t = Tensor::from_i32(vec![5; 64], &[64], &dev);
        let run = || no_grad(|| CrossEntropy::default().forward(&x, &t)).item();
        let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
        let names: Vec<String> = report.kernels.iter().map(|k| k.kernel.to_string()).collect();
        assert!(names.iter().any(|n| n.contains("class_rows")), "{dev:?}: {names:?}");
        assert!(!names.iter().any(|n| n.contains("softmax") || n.contains("exp")), "{dev:?}: {names:?}");
    }
}
