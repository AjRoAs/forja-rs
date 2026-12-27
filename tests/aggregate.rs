//! One number per line of a tensor (sums, extremes, norms, variances...) against plain loops in
//! `f64`, in every type that is stored and along every axis.

#[cfg(not(target_arch = "wasm32"))]
use forja::Status;
use forja::{DType, Device, Rng, Tensor};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    #[cfg(target_arch = "wasm32")]
    let ids: Vec<String> = option_env!("FORJA_TEST_DEVICES").unwrap_or("cpu").split(',').map(String::from).collect();
    #[cfg(not(target_arch = "wasm32"))]
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids.iter().filter(|id| *id != "cpu").map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

/// `[outer, n, inner]`: lines of one element, that fit in one item, of 1 more or less than a
/// multiple of a register, in several parts, one line alone, and few or many columns.
const SHAPES: &[[usize; 3]] = &[
    [5, 1, 1],
    [3, 16, 1],
    [7, 17, 1],
    [9, 64, 1],
    [3, 130, 1],
    [66, 1000, 1],
    [5, 1024, 1],
    [2, 8193, 1],
    [1, 70_001, 1],
    [1, 262_144, 1],
    [3, 7, 5],
    [2, 40, 3],
    [3, 1100, 16],
    [2, 65, 33],
    [1, 300, 1030],
    [6, 5, 1030],
];

const FLOATS: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// The lines of `x` along the middle axis, in the order of the result.
fn lines(x: &[f32], [outer, n, inner]: [usize; 3]) -> Vec<Vec<f64>> {
    let line = |i: usize| (0..n).map(move |j| (i / inner * n + j) * inner + i % inner);
    (0..outer * inner).map(|i| line(i).map(|at| x[at] as f64).collect()).collect()
}

/// `x` rounded to the type, which for the narrow ones is exact in `f32`.
fn rounded(x: f64, ty: DType) -> f64 {
    let one = Tensor::from_vec(vec![x as f32], &[1], &Device::cpu());
    one.to_dtype(ty).to_dtype(DType::F32).to_vec()[0] as f64
}

fn check(what: &str, got: &Tensor, want: Vec<f64>, ty: DType, tolerance: f64) {
    let sizes = want.iter().map(|w| w.abs()).collect();
    check_terms(what, got, want, sizes, ty, tolerance)
}

/// The same for sums of two terms, with the size of the larger one: where they nearly cancel, the
/// rounding of a term alone is more than any fraction of the result.
fn check_terms(what: &str, got: &Tensor, want: Vec<f64>, sizes: Vec<f64>, ty: DType, tolerance: f64) {
    assert_eq!(got.dtype(), ty, "{what}");
    let got = got.to_dtype(DType::F32).to_vec();
    assert_eq!(got.len(), want.len(), "{what}");
    // Half a unit of the last place of the type, twice.
    let unit = match ty {
        DType::F16 => 9.8e-4,
        DType::BF16 => 7.9e-3,
        _ => 0.0,
    };
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        let w = rounded(w, ty);
        // Any number is near infinity by this measure.
        let near = w.is_finite() && (g as f64 - w).abs() <= tolerance * sizes[i].max(tolerance) + unit * w.abs().max(tolerance);
        assert!(near || g as f64 == w || (g.is_nan() && w.is_nan()), "{what}: line {i} is {g}, not {w}");
    }
}

fn max(l: &[f64]) -> f64 {
    l.iter().fold(f64::NEG_INFINITY, |m, &v| if v > m || v.is_nan() { v } else { m })
}
fn log_sum_exp(l: &[f64]) -> f64 {
    let m = max(l);
    if m.is_infinite() { m } else { m + l.iter().map(|v| (v - m).exp()).sum::<f64>().ln() }
}
/// The larger of the maximum and the result, which differ in the logarithm.
fn log_sum_exp_size(l: &[f64]) -> f64 {
    let size = max(l).abs().max(log_sum_exp(l).abs());
    if size.is_finite() { size } else { 0.0 }
}
fn squares(l: &[f64]) -> f64 {
    let mean = l.iter().sum::<f64>() / l.len() as f64;
    l.iter().map(|v| (v - mean).powi(2)).sum()
}

#[test]
fn every_statistic_matches_f64() {
    for dev in devices() {
        for ty in FLOATS {
            for &shape in SHAPES {
                // Away from 0, so that errors of sums are relative to them.
                let x = &Tensor::randn(&shape, &mut Rng::new(7), &Device::cpu()) + 0.5;
                let x = x.to_dtype(ty);
                let l = lines(&x.to_dtype(DType::F32).to_vec(), shape);
                let x = x.to_device(&dev);
                let what = |name: &str| format!("{name} of {ty:?} {shape:?} on {dev:?}");
                let each = |f: &dyn Fn(&[f64]) -> f64| -> Vec<f64> { l.iter().map(|l| f(l)).collect() };
                let n = shape[1] as f64;
                // Sums that nearly cancel are compared with what was added up.
                let sums = x.sum_axis(1).to_dtype(DType::F32).to_vec();
                for (l, s) in l.iter().zip(sums) {
                    let (want, size) = (l.iter().sum::<f64>(), l.iter().map(|v| v.abs()).sum::<f64>());
                    let unit = [1e-6, 1e-3, 8e-3][FLOATS.iter().position(|&t| t == ty).unwrap()];
                    let most = if ty == DType::F16 { 65504.0 } else { f64::MAX };
                    let near = (s as f64 - want).abs() <= unit * size || want.abs() > most && s.is_infinite();
                    assert!(near, "{}: {s}, not {want}", what("sum"));
                }
                check(&what("max"), &x.max_axis(1), each(&max), ty, 0.0);
                let min = |l: &[f64]| -max(&l.iter().map(|v| -v).collect::<Vec<_>>());
                check(&what("min"), &x.min_axis(1), each(&min), ty, 0.0);
                check(&what("nan_max"), &x.nan_max_axis(1), each(&max), ty, 0.0);
                check(&what("L1"), &x.vector_norm(1.0, &[1]), each(&|l| l.iter().map(|v| v.abs()).sum()), ty, 2e-6);
                let l2 = |l: &[f64]| l.iter().map(|v| v * v).sum::<f64>().sqrt();
                check(&what("L2"), &x.vector_norm(2.0, &[1]), each(&l2), ty, 2e-6);
                for p in [3.0, 2.5] {
                    let lp = |l: &[f64]| l.iter().map(|v| v.abs().powf(p)).sum::<f64>().powf(1.0 / p);
                    check(&what("Lp"), &x.vector_norm(p as f32, &[1]), each(&lp), ty, 1e-5);
                }
                check_terms(&what("logsumexp"), &x.logsumexp_axis(1), each(&log_sum_exp), each(&log_sum_exp_size), ty, 2e-6);
                check(&what("variance"), &x.var_axes(&[1]), each(&|l| squares(l) / n), ty, 5e-6);
                if shape[1] > 1 {
                    check(&what("var"), &x.var(1, 1), each(&|l| squares(l) / (n - 1.0)), ty, 5e-6);
                    let (var, mean) = x.var_mean(1, 1);
                    check(&what("var_mean"), &var, each(&|l| squares(l) / (n - 1.0)), ty, 5e-6);
                    assert_eq!(mean.to_dtype(DType::F32).to_vec(), x.mean_axis(1).to_dtype(DType::F32).to_vec());
                }
                if shape[1] <= 130 {
                    check(&what("prod"), &x.prod_axis(1), each(&|l| l.iter().product()), ty, 2e-5);
                }
                let first = |l: &[f64], m: f64| l.iter().position(|&v| v == m).unwrap() as i32;
                let (y, at) = x.max_with_indices(1);
                check(&what("max with places"), &y, each(&max), ty, 0.0);
                let want: Vec<i32> = l.iter().map(|l| first(l, max(l))).collect();
                assert_eq!(at.to_vec_i32(), want, "{}", what("places"));
                assert_eq!(x.argmax_axis(1).to_vec_i32(), want, "{}", what("argmax"));
                let want: Vec<i32> = l.iter().map(|l| first(l, min(l))).collect();
                assert_eq!(x.argmin_axis(1).to_vec_i32(), want, "{}", what("argmin"));
            }
        }
    }
}

/// NaN and infinities at the start, in the middle and at the end of a line.
#[test]
fn what_is_not_finite_counts() {
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    for dev in devices() {
        for ty in FLOATS {
            for &shape in SHAPES {
                let [outer, n, inner] = shape;
                let columns = outer * inner;
                for (k, &put) in [nan, inf, -inf].iter().enumerate() {
                    let mut x = Tensor::randn(&shape, &mut Rng::new(9), &Device::cpu()).to_vec();
                    // One per line at another place of each; every fourth line has none.
                    let place = |i: usize| [0, n / 2, n - 1][(i + k) % 3];
                    for i in (0..columns).filter(|i| i % 4 != 3) {
                        x[(i / inner * n + place(i)) * inner + i % inner] = put;
                    }
                    let x = Tensor::from_vec(x, &shape, &Device::cpu()).to_dtype(ty);
                    let l = lines(&x.to_dtype(DType::F32).to_vec(), shape);
                    let x = x.to_device(&dev);
                    let what = |name: &str| format!("{name} with {put} of {ty:?} {shape:?} on {dev:?}");
                    let each = |f: &dyn Fn(&[f64]) -> f64| -> Vec<f64> { l.iter().map(|l| f(l)).collect() };
                    let all = |y: Tensor| y.to_dtype(DType::F32).to_vec();
                    for (i, s) in all(x.sum_axis(1)).into_iter().enumerate().filter(|(i, _)| i % 4 != 3) {
                        assert!(s == put || s.is_nan() && put.is_nan(), "{}: line {i} is {s}", what("sum"));
                    }
                    check(&what("max"), &x.max_axis(1), each(&max), ty, 0.0);
                    let least = |l: &[f64]| l.iter().fold(f64::INFINITY, |m, &v| if v < m || v.is_nan() { v } else { m });
                    check(&what("min"), &x.min_axis(1), each(&least), ty, 0.0);
                    // `f64::max` skips NaN.
                    check(&what("nan_max"), &x.nan_max_axis(1), each(&|l| l.iter().copied().fold(f64::NAN, f64::max)), ty, 0.0);
                    check(&what("nan_min"), &x.nan_min_axis(1), each(&|l| l.iter().copied().fold(f64::NAN, f64::min)), ty, 0.0);
                    check_terms(&what("logsumexp"), &x.logsumexp_axis(1), each(&log_sum_exp), each(&log_sum_exp_size), ty, 2e-6);
                    for (i, s) in all(x.vector_norm(2.0, &[1])).into_iter().enumerate().filter(|(i, _)| i % 4 != 3) {
                        assert!(s == put.abs() || s.is_nan() && put.is_nan(), "{}: line {i} is {s}", what("L2"));
                    }
                    for (i, s) in all(x.var_axes(&[1])).into_iter().enumerate().filter(|(i, _)| i % 4 != 3) {
                        assert!(s.is_nan(), "{}: line {i} is {s}", what("variance"));
                    }
                    let first = |l: &[f64], m: f64| {
                        l.iter().position(|&v| if m.is_nan() { v.is_nan() } else { v == m }).unwrap() as i32
                    };
                    let want: Vec<i32> = l.iter().map(|l| first(l, max(l))).collect();
                    assert_eq!(x.argmax_axis(1).to_vec_i32(), want, "{}", what("argmax"));
                    let want: Vec<i32> = l.iter().map(|l| first(l, least(l))).collect();
                    assert_eq!(x.argmin_axis(1).to_vec_i32(), want, "{}", what("argmin"));
                }
            }
        }
    }
}

#[test]
fn integers_and_flags_match() {
    for dev in devices() {
        for &shape in SHAPES {
            let [outer, n, inner] = shape;
            let len = outer * n * inner;
            // Sums wrap around, also in the middle.
            let mut state = 1u32;
            let x: Vec<i32> = (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    state as i32
                })
                .collect();
            let line = |i: usize| (0..n).map(move |j| (i / inner * n + j) * inner + i % inner);
            let each = |f: &dyn Fn(Vec<i32>) -> i32| -> Vec<i32> {
                (0..outer * inner).map(|i| f(line(i).map(|at| x[at]).collect())).collect()
            };
            let t = Tensor::from_i32(x.clone(), &shape, &dev);
            let what = format!("{shape:?} on {dev:?}");
            assert_eq!(t.sum_axis(1).to_vec_i32(), each(&|l| l.into_iter().fold(0, i32::wrapping_add)), "sum {what}");
            assert_eq!(t.prod_axis(1).to_vec_i32(), each(&|l| l.into_iter().fold(1, i32::wrapping_mul)), "prod {what}");
            assert_eq!(t.max_axis(1).to_vec_i32(), each(&|l| l.into_iter().max().unwrap()), "max {what}");
            assert_eq!(t.min_axis(1).to_vec_i32(), each(&|l| l.into_iter().min().unwrap()), "min {what}");

            // One flag that differs per line, at another place of each, and lines without any.
            for value in [true, false] {
                let mut flags = vec![!value as i32; len];
                for i in (0..outer * inner).filter(|i| i % 3 != 2) {
                    flags[line(i).nth(i * 7 % n).unwrap()] = value as i32;
                }
                let t = Tensor::from_i32(flags.clone(), &shape, &dev).to_dtype(DType::Bool);
                let found = |v: i32| -> Vec<bool> {
                    (0..outer * inner).map(|i| line(i).any(|at| flags[at] == v)).collect()
                };
                let bools = |t: Tensor| -> Vec<bool> {
                    assert_eq!(t.dtype(), DType::Bool);
                    t.to_dtype(DType::I32).to_vec_i32().into_iter().map(|v| v == 1).collect()
                };
                assert_eq!(bools(t.any_axis(1)), found(1), "any {what}");
                assert_eq!(bools(t.all_axis(1)), found(0).iter().map(|z| !z).collect::<Vec<_>>(), "all {what}");
                assert_eq!(bools(t.any()), [flags.contains(&1)], "any of {what}");
                assert_eq!(bools(t.all()), [!flags.contains(&0)], "all of {what}");
                let count: Vec<i32> = (0..outer * inner).map(|i| line(i).map(|at| flags[at]).sum()).collect();
                assert_eq!(t.sum_axis(1).to_vec_i32(), count, "count {what}");
            }
        }
    }
}

#[test]
fn lines_without_elements() {
    for dev in devices() {
        for ty in FLOATS {
            let x = Tensor::zeros(&[3, 0, 2], &dev).to_dtype(ty);
            assert_eq!(x.sum_axis(1).to_dtype(DType::F32).to_vec(), [0.0; 6], "{ty:?} on {dev:?}");
            assert_eq!(x.vector_norm(2.0, &[1]).to_dtype(DType::F32).to_vec(), [0.0; 6], "{ty:?} on {dev:?}");
            assert_eq!(x.sum_axis(0).shape(), [1, 0, 2]);
            assert_eq!(x.max_axis(0).shape(), [1, 0, 2]);
        }
        let x = Tensor::zeros(&[3, 0], &dev).to_dtype(DType::Bool);
        assert_eq!(x.any_axis(1).to_dtype(DType::I32).to_vec_i32(), [0; 3]);
        assert_eq!(x.all_axis(1).to_dtype(DType::I32).to_vec_i32(), [1; 3]);
    }
}

/// The gradients in narrow types are those in `F32` of the same values, and these are those of the
/// formulas.
#[test]
fn gradients_match_the_formulas() {
    type Case = (&'static str, fn(&Tensor) -> Tensor, fn(&[f64], usize) -> f64);
    let cases: [Case; 6] = [
        ("mean", |x| x.mean_axis(1), |l, _| 1.0 / l.len() as f64),
        ("L1", |x| x.vector_norm(1.0, &[1]), |l, j| l[j].signum()),
        ("L2", |x| x.vector_norm(2.0, &[1]), |l, j| l[j] / l.iter().map(|v| v * v).sum::<f64>().sqrt()),
        ("L3", |x| x.vector_norm(3.0, &[1]), |l, j| {
            let y = l.iter().map(|v| v.abs().powi(3)).sum::<f64>().cbrt();
            l[j] * l[j].abs() / (y * y)
        }),
        ("variance", |x| x.var(1, 1), |l, j| {
            let mean = l.iter().sum::<f64>() / l.len() as f64;
            2.0 * (l[j] - mean) / (l.len() - 1) as f64
        }),
        ("logsumexp", |x| x.logsumexp_axis(1), |l, j| (l[j] - log_sum_exp(l)).exp()),
    ];
    for dev in devices() {
        for (ty, unit) in FLOATS.into_iter().zip([2e-5, 3e-3, 2e-2]) {
            for shape in [[3, 40, 1], [2, 33, 5]] {
                let x = Tensor::randn(&shape, &mut Rng::new(3), &Device::cpu()).to_dtype(ty);
                let l = lines(&x.to_dtype(DType::F32).to_vec(), shape);
                for (name, f, slope) in cases {
                    let x = x.to_device(&dev).detach().requires_grad();
                    let y = f(&x);
                    let g = y.to_dtype(DType::F32).sum().backward().get(&x).unwrap().clone();
                    assert_eq!(g.dtype(), ty);
                    let g = lines(&g.to_dtype(DType::F32).to_vec(), shape);
                    for (g, l) in g.iter().zip(&l) {
                        for (j, &g) in g.iter().enumerate() {
                            let want = slope(l, j);
                            assert!((g - want).abs() <= unit, "{name} of {ty:?} {shape:?} on {dev:?}: {g}, not {want}");
                        }
                    }
                }
            }
        }
        // Where the norm has no slope.
        let x = Tensor::zeros(&[2, 5], &dev).requires_grad();
        for p in [1.0, 2.0, 3.0] {
            let g = x.vector_norm(p, &[1]).sum().backward().get(&x).unwrap().to_vec();
            assert_eq!(g, [0.0; 10], "L{p} on {dev:?}");
        }
    }
}

/// Tests that give a `Bool` each, at lengths that do not fill the last word, with a tensor or a
/// number on either side, and the logic of the results.
#[test]
fn flags_match_plain_loops() {
    let special = [0.0, -0.0, 1.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-40, -1e-40, 3.4e38, 1.000001];
    for dev in devices() {
        for len in [1usize, 3, 4, 63, 64, 65, 130, 1027, 100_003] {
            let mut state = 7u32;
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state >> 16
            };
            let mut make = || -> Vec<f32> {
                (0..len)
                    .map(|_| match next() % 3 {
                        0 => special[next() as usize % special.len()],
                        1 => (next() % 5) as f32 - 2.0,
                        _ => next() as f32 / 65536.0 - 0.5,
                    })
                    .collect()
            };
            let (a, b) = (make(), make());
            // Subnormal numbers are 0 on some devices when they are compared.
            let zero = |v: f32| if v.is_subnormal() { 0.0 } else { v };
            let (x, y) = (Tensor::from_vec(a.clone(), &[len], &dev), Tensor::from_vec(b.clone(), &[len], &dev));
            let same = |what: &str, got: Tensor, want: &dyn Fn(f32, f32) -> bool| {
                assert_eq!(got.dtype(), DType::Bool);
                let got = got.to_dtype(DType::I32).to_vec_i32();
                for (i, &g) in got.iter().enumerate() {
                    let (exact, flushed) = (want(a[i], b[i]), want(zero(a[i]), zero(b[i])));
                    let ok = g == exact as i32 || g == flushed as i32;
                    assert!(ok, "{what} of {} and {} (element {i} of {len}) on {dev:?}: {g}", a[i], b[i]);
                }
            };
            same("==", x.eq(&y), &|a, b| a == b);
            same("!=", x.ne(&y), &|a, b| a != b);
            same("<", x.lt(&y), &|a, b| a < b);
            same("<=", x.le(&y), &|a, b| a <= b);
            same(">", x.gt(&y), &|a, b| a > b);
            same(">=", x.ge(&y), &|a, b| a >= b);
            same("< 0.25", x.lt(0.25), &|a, _| a < 0.25);
            same("> 0.25", x.gt(0.25), &|a, _| a > 0.25);
            same("!= NaN", x.ne(f32::NAN), &|_, _| true);
            same("== infinity", x.eq(f32::INFINITY), &|a, _| a == f32::INFINITY);
            same("is_nan", x.is_nan(), &|a, _| a.is_nan());
            same("is_inf", x.is_inf(), &|a, _| a.is_infinite());
            same("is_finite", x.is_finite(), &|a, _| a.is_finite());
            let close = |a: f32, b: f32| a == b || (b.is_finite() && (a - b).abs() <= 1e-5 + 1e-3 * b.abs());
            same("is_close", x.is_close(&y, 1e-3, 1e-5), &close);
            let (p, q) = (x.lt(&y), x.gt(0.0));
            // Also true where one of them is NaN.
            same("not", !&p, &|a, b| a.partial_cmp(&b) != Some(std::cmp::Ordering::Less));
            same("and", &p & &q, &|a, b| a < b && a > 0.0);
            same("or", &p | &q, &|a, b| a < b || a > 0.0);
            same("xor", &p ^ &q, &|a, b| (a < b) != (a > 0.0));
            // The bytes after the last element do not count.
            assert_eq!((!&p).all().to_dtype(DType::I32).to_vec_i32(), [!a.iter().zip(&b).any(|(a, b)| a < b) as i32]);
            let bytes: Vec<i32> = a.iter().map(|v| v.to_bits() as i32 >> 24 & 255).collect();
            let u = Tensor::from_i32(bytes.clone(), &[len], &dev).to_dtype(DType::U8);
            let got = (!&u).to_dtype(DType::I32).to_vec_i32();
            assert_eq!(got, bytes.iter().map(|v| 255 - v).collect::<Vec<_>>(), "not of U8 on {dev:?}");

            let ints = |v: &[f32]| -> Vec<i32> { v.iter().map(|v| v.to_bits() as i32).collect() };
            let (m, n) = (ints(&a), ints(&b));
            let (s, t) = (Tensor::from_i32(m.clone(), &[len], &dev), Tensor::from_i32(n.clone(), &[len], &dev));
            let same = |what: &str, got: Tensor, want: &dyn Fn(i32, i32) -> bool| {
                let want: Vec<i32> = m.iter().zip(&n).map(|(&m, &n)| want(m, n) as i32).collect();
                assert_eq!(got.to_dtype(DType::I32).to_vec_i32(), want, "{what} of integers on {dev:?}");
            };
            same("==", s.eq(&t), &|a, b| a == b);
            same("!=", s.ne(&t), &|a, b| a != b);
            same("<", s.lt(&t), &|a, b| a < b);
            same("<=", s.le(&t), &|a, b| a <= b);
            same("> 5", s.gt(5), &|a, _| a > 5);
        }
        // Other shapes.
        let (row, column) = (Tensor::arange(0, 5, 1, &dev), Tensor::arange(0, 3, 1, &dev).reshape(&[3, 1]));
        let got = row.to_dtype(DType::F32).lt(&column.to_dtype(DType::F32));
        assert_eq!(got.shape(), [3, 5]);
        assert_eq!(got.to_dtype(DType::I32).to_vec_i32(), [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0]);
    }
}

/// Batch normalization reads the data once for both statistics: the same values, gradients and
/// running statistics as with the basic operations.
#[test]
fn batch_norm_matches_the_composition() {
    use forja::nn::{BatchNorm, Module};
    for dev in devices() {
        // Channels of one part, long and odd ones, and short ones, which keep the old way.
        for shape in [[1usize, 3, 16, 5], [4, 5, 9, 7], [3, 2, 60, 41], [3, 7, 41, 45], [6, 4, 1, 2], [11, 70, 4, 5], [2, 3, 90, 91]] {
            let c = shape[1];
            let make = |seed: u64, shape: &[usize]| Tensor::randn(shape, &mut Rng::new(seed), &dev);
            let x = (&(&make(1, &shape) * 2.0) + 3.0).requires_grad();
            let mut norm = BatchNorm::new(c, &dev);
            norm.weight.set(&make(2, &[c]));
            norm.bias.set(&make(3, &[c]));
            let g = make(4, &shape);
            let per = |t: &Tensor| t.reshape(&[1, c, 1, 1]);
            let near = |what: &str, a: &Tensor, b: &Tensor| {
                for (i, (a, b)) in a.to_vec().into_iter().zip(b.to_vec()).enumerate() {
                    assert!((a - b).abs() <= 2e-5 * b.abs().max(1.0), "{what} {i} of {shape:?} on {dev:?}: {a}, not {b}");
                }
            };
            let axes = [0isize, 2, 3];
            let formula = |x: &Tensor| {
                let centered = x - &x.mean_axes(&axes);
                let y = &centered / &(centered.square().mean_axes(&axes) + 1e-5).sqrt();
                &(&y * &per(&norm.weight.get())) + &per(&norm.bias.get())
            };
            let slope = |y: &Tensor, of: &Tensor| (y * &g).sum().backward().get(of).unwrap().clone();
            let (y, want) = (norm.forward(&x), formula(&x));
            near("value", &y, &want);
            near("gradient", &slope(&y, &x), &slope(&want, &x));
            let w = norm.weight.get();
            near("gradient of the weight", &slope(&y, &w), &slope(&want, &w));
            let b = norm.bias.get();
            near("gradient of the bias", &slope(&y, &b), &slope(&want, &b));
            let count = (shape[0] * shape[2] * shape[3]) as f32;
            let (mean, var) = (x.detach().mean_axes(&axes), x.detach().var_axes(&axes));
            near("running mean", &norm.running_mean.get(), &(&mean * 0.1).reshape(&[c]));
            let var = &(&var * (0.1 * count / (count - 1.0))) + 0.9;
            near("running variance", &norm.running_var.get(), &var.reshape(&[c]));
            norm.set_training(false);
            let (m, v) = (per(&norm.running_mean.get()), per(&norm.running_var.get()));
            let want = &(&(&(&x - &m) / &(&v + 1e-5).sqrt()) * &per(&w)) + &per(&norm.bias.get());
            let y = norm.forward(&x);
            near("inference", &y, &want);
            near("gradient of inference", &slope(&y, &x), &slope(&want, &x));
            near("inference without history", &norm.forward(&x.detach()), &want);
        }
    }
}

/// More than the caches hold, in one line of an odd length: parts of the largest size, and the last one short. Whole
/// numbers, so that every sum is exact.
#[test]
fn a_line_larger_than_the_caches_matches() {
    let n = (8 << 20) + 4101;
    let mut x: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
    // What only the last elements have.
    x[n - 1] = 9.0;
    x[n - 2] = -7.0;
    let sum: f64 = x.iter().map(|&v| v as f64).sum();
    let ints: Vec<i32> = x.iter().map(|&v| v as i32).collect();
    let mut bad = x.clone();
    bad[n - 1] = f32::NAN;
    for d in devices() {
        let t = Tensor::from_vec(x.clone(), &[n], &d);
        assert_eq!(t.sum().item() as f64, sum, "{d:?}");
        assert_eq!((t.max().item(), t.min().item()), (9.0, -7.0), "{d:?}");
        assert_eq!(t.argmax(), [n - 1], "{d:?}");
        let whole = Tensor::from_vec(x.clone(), &[n], &d).to_dtype(DType::I32);
        assert_eq!(whole.sum_axis(0).to_vec_i32(), [ints.iter().sum::<i32>()], "{d:?}");
        assert_eq!(whole.max_axis(0).to_vec_i32(), [9], "{d:?}");
        let t = Tensor::from_vec(bad.clone(), &[n], &d);
        assert!(t.sum().item().is_nan() && t.max().item().is_nan(), "{d:?}");
    }
}

/// Results of less than 32 bits share words, which a reduction writes whole: every number of lines, in one launch and
/// in several, with nothing left in the bytes after the last one.
#[test]
fn few_lines_fill_their_words() {
    for d in devices() {
        for rows in (1usize..=9).chain([257]) {
            for n in [20usize, 48, 1024, 9000] {
                let x: Vec<f32> = (0..rows * n).map(|i| (i % 13) as f32 - (i / n % 3) as f32).collect();
                let want = |f: &dyn Fn(&[f32]) -> f32| x.chunks(n).map(f).collect::<Vec<f32>>();
                let t = Tensor::from_vec(x.clone(), &[rows, n], &d);
                let read = |t: Tensor| t.to_dtype(DType::F32).to_vec();
                let what = format!("{rows} rows of {n} on {d:?}");
                for ty in [DType::F16, DType::BF16] {
                    assert_eq!(read(t.to_dtype(ty).max_axis(-1)), want(&|l| l.iter().copied().fold(f32::MIN, f32::max)), "max {ty:?} {what}");
                    assert_eq!(read(t.to_dtype(ty).min_axis(-1)), want(&|l| l.iter().copied().fold(f32::MAX, f32::min)), "min {ty:?} {what}");
                }
                // One element decides the first and the last line of three.
                let flags: Vec<f32> = (0..rows * n).map(|i| (i / n % 3 == 0 && i % n == n - 1) as u8 as f32).collect();
                let lines = |all: bool| flags.chunks(n).map(|l| if all { l.iter().all(|&v| v == 0.0) } else { l.iter().any(|&v| v != 0.0) } as u8 as f32).collect::<Vec<f32>>();
                let b = Tensor::from_vec(flags.clone(), &[rows, n], &d).to_dtype(DType::Bool);
                let (any, all) = (b.any_axis(-1), (!&b).all_axis(-1));
                // Words with rubbish after the last byte would show here.
                assert_eq!([any.to_bytes().len(), all.to_bytes().len()], [rows; 2]);
                assert_eq!(any.any().to_dtype(DType::I32).to_vec_i32(), [1], "{what}");
                assert_eq!((read(any), read(all)), (lines(false), lines(true)), "flags of {what}");
            }
        }
    }
}

/// A launch covers all words at every length: fewer items than words do the work.
#[test]
fn words_of_bytes_reach_the_end() {
    for d in devices() {
        for n in [1usize, 2, 3, 4, 5, 15, 16, 17, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 8195, 100_003] {
            let bytes = |k: usize, m: usize| (0..n).map(|i| ((i * k + i / 7) % m) as f32).collect::<Vec<f32>>();
            let tensor = |v: &[f32], ty: DType| Tensor::from_vec(v.to_vec(), &[n], &d).to_dtype(ty);
            let (a, b, u) = (bytes(3, 2), bytes(5, 2), bytes(37, 256));
            let floats = |t: Tensor| t.to_dtype(DType::F32).to_vec();
            let (x, y) = (tensor(&a, DType::Bool), tensor(&b, DType::Bool));
            let pairs = |f: fn(bool, bool) -> bool| -> Vec<f32> {
                a.iter().zip(&b).map(|(&a, &b)| f(a != 0.0, b != 0.0) as u32 as f32).collect()
            };
            let what = format!("{n} on {}", d.name());
            assert_eq!(floats(x.clone()), a, "Bool, {what}");
            assert_eq!(floats(tensor(&u, DType::U8)), u, "U8, {what}");
            assert_eq!(floats(&x & &y), pairs(|a, b| a & b), "and, {what}");
            assert_eq!(floats(&x | &y), pairs(|a, b| a | b), "or, {what}");
            assert_eq!(floats(&x ^ &y), pairs(|a, b| a ^ b), "xor, {what}");
            assert_eq!(floats(!&x), pairs(|a, _| !a), "not, {what}");
            // The bytes after the last element of a word do not count.
            assert_eq!(floats((!&x).any()), [a.contains(&0.0) as u32 as f32], "any, {what}");
            assert_eq!(floats((!&x).all()), [!a.contains(&1.0) as u32 as f32], "all, {what}");
        }
    }
}

/// Lines long enough to be cut between threads, in whole numbers that wrap around, and columns with runs of every
/// length an item may take.
#[test]
fn long_lines_of_integers_match() {
    for d in devices() {
        for shape in [[1usize, 16_384], [3, 16_385], [2, 100_003], [1, 70_001]] {
            let n = shape[1];
            let x: Vec<i32> = (0..shape[0] * n).map(|i| (i as i32).wrapping_mul(2_654_435_761u32 as i32)).collect();
            let t = Tensor::from_i32(x.clone(), &shape, &d);
            let fold = |f: fn(i32, i32) -> i32| -> Vec<i32> { x.chunks(n).map(|l| l.iter().copied().reduce(f).unwrap()).collect() };
            assert_eq!(t.sum_axis(1).to_vec_i32(), fold(i32::wrapping_add), "sum of {shape:?} on {d:?}");
            assert_eq!(t.max_axis(1).to_vec_i32(), fold(i32::max), "max of {shape:?} on {d:?}");
            assert_eq!(t.min_axis(1).to_vec_i32(), fold(i32::min), "min of {shape:?} on {d:?}");
        }
        for [n, inner] in [[70usize, 70_000], [300, 40_000], [1000, 17_000], [257, 300]] {
            let at = |i: usize, k: usize| ((i * 31 + k * 7) % 1009) as f32;
            let x: Vec<f32> = (0..n * inner).map(|e| at(e / inner, e % inner)).collect();
            let t = Tensor::from_vec(x, &[n, inner], &d);
            let sums: Vec<f32> = (0..inner).map(|k| (0..n).map(|i| at(i, k)).sum()).collect();
            assert_eq!(t.sum_axis(0).to_vec(), sums, "sum of [{n}, {inner}] on {d:?}");
            let least = |k: usize| (0..n).fold(0, |m, i| if at(i, k) < at(m, k) { i } else { m }) as i32;
            assert_eq!(t.argmin_axis(0).to_vec_i32(), (0..inner).map(least).collect::<Vec<_>>(), "argmin of [{n}, {inner}] on {d:?}");
        }
    }
}
