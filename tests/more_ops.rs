//! Combinations, searches, special functions, transforms over several axes, matrix functions and
//! distributions against PyTorch in double precision. Fixtures come from
//! scripts/gen_more_fixtures.py.

use forja::distribution::{Bernoulli, Beta, Categorical, Dirichlet, Distribution, Gamma, Kindred, Normal, Uniform, divergence};
use forja::{Between, DType, Device, Rng, Status, Tensor, Tolerance, io};
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const FIXTURES: &[u8] = include_bytes!("data/torch_more.safetensors");
const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
}

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => {
            let usable = Device::list().into_iter().filter(|d| d.status != Status::DetectedOnly);
            usable.map(|d| d.id).collect()
        }
    };
    let others = ids.iter().filter(|id| *id != "cpu").map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

/// `tol` times the largest expected value, or 1.
#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    let known = want.to_vec_f64().into_iter().filter(|v| v.is_finite());
    let scale = known.fold(1.0f64, |m, v| m.max(v.abs()));
    let want = want.to_device(&Device::cpu()).to_dtype(got.dtype());
    if let Err(e) = got.to_device(&Device::cpu()).check_close(&want, Tolerance::absolute(tol * scale)) {
        panic!("{what} in {:?} on {:?}: {e}", got.dtype(), got.device());
    }
}
#[track_caller]
fn same(what: &str, got: &Tensor, want: &[f32]) {
    let got_v = got.to_vec();
    let equal = got_v.len() == want.len() && got_v.iter().zip(want).all(|(a, b)| a == b || (a.is_nan() && b.is_nan()));
    assert!(equal, "{what} on {:?}: {got_v:?} and not {want:?}", got.device());
}
fn f(v: &[f32], dev: &Device) -> Tensor {
    Tensor::from_vec(v.to_vec(), &[v.len()], dev)
}
fn i(v: &[i32], dev: &Device) -> Tensor {
    Tensor::from_i32(v.to_vec(), &[v.len()], dev)
}

type Case = (&'static str, fn(&[Tensor]) -> Tensor);

/// Everything that a distribution says, in a row.
fn everything<D: Kindred>(x: &Tensor, a: &D, b: &D) -> Tensor {
    let parts = [a.log_prob(x), a.entropy(), a.mean(), a.variance(), divergence(a, b)];
    let parts: Vec<Tensor> = parts.iter().map(|p| p.reshape(&[p.len()])).collect();
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
}

const CASES: &[Case] = &[
    ("lerp", |x| x[0].lerp(&x[1], 0.3)),
    ("lerp_weight", |x| x[0].lerp(&x[1], &x[2])),
    ("addcmul", |x| x[0].addcmul(&x[1], &x[2], 0.7)),
    ("addcdiv", |x| x[0].addcdiv(&x[1], &x[2], -1.3)),
    ("copysign", |x| x[0].copysign(&x[1])),
    ("mantissa", |x| x[0].frexp().0),
    ("ldexp", |x| x[0].ldexp(&i(&[-3, 0, 2, 5, 1], x[0].device()))),
    ("kron", |x| x[0].kron(&x[1])),
    ("tensordot", |x| x[0].tensordot(&x[1], [&[2, 0], &[1, 2]])),
    ("diff", |x| x[0].diff(2, 0)),
    ("trapezoid", |x| x[0].trapezoid(0.25, 1)),
    ("trapezoid_at", |x| x[0].trapezoid_at(&x[1], 1)),
    ("rot90", |x| x[0].rot90(1, [0, 1])),
    ("rot90_back", |x| x[0].rot90(-1, [0, 2])),
    ("repeat_interleave", |x| x[0].repeat_interleave(3, 1)),
    ("repeat_each", |x| x[0].repeat_each(&[2, 0, 3], 0)),
    ("quantile", |x| x[0].quantile(&[0.1, 0.5, 0.99], 1, Between::Linear)),
    ("quantile_lower", |x| x[0].quantile(&[0.25, 0.6], 0, Between::Lower)),
    ("quantile_higher", |x| x[0].quantile(&[0.25, 0.6], 0, Between::Higher)),
    ("quantile_nearest", |x| x[0].quantile(&[0.25, 0.6], 0, Between::Nearest)),
    ("quantile_midpoint", |x| x[0].quantile(&[0.25, 0.6], 0, Between::Midpoint)),
    ("kthvalue", |x| x[0].kthvalue(3, 1).0),
    ("cdist", |x| x[0].cdist(&x[1], 2.0)),
    ("cdist_one", |x| x[0].cdist(&x[1], 1.0)),
    ("cdist_three", |x| x[0].cdist(&x[1], 3.0)),
    ("cdist_most", |x| x[0].cdist(&x[1], INF)),
    ("pdist", |x| x[0].pdist(2.0)),
    ("lgamma", |x| x[0].lgamma()),
    ("digamma", |x| x[0].digamma()),
    ("trigamma", |x| x[0].polygamma(1)),
    ("polygamma2", |x| x[0].polygamma(2)),
    ("polygamma5", |x| x[0].polygamma(5)),
    ("erfinv", |x| x[0].erfinv()),
    ("i0", |x| x[0].i0()),
    ("i1", |x| x[0].i1()),
    ("sinc", |x| x[0].sinc()),
    ("xlogy", |x| x[0].xlogy(&x[1])),
    ("fftn", |x| x[0].dft_axes(&[0, 1], None, false, false)),
    ("ifftn", |x| x[0].dft_axes(&[0, 1], Some(&[4, 8]), true, false)),
    ("rfftn", |x| x[0].dft_axes(&[2, 0], None, false, true)),
    ("irfftn", |x| x[0].dft_axes(&[0, 1], Some(&[5, 7]), true, true)),
    ("hfft", |x| x[0].hfft(0, Some(9))),
    ("ihfft", |x| x[0].ihfft(1, None)),
    ("fftshift", |x| x[0].fftshift(&[0, 1])),
    ("ifftshift", |x| x[0].ifftshift(&[0, 1])),
    ("solve_lower", |x| x[0].solve_triangular(&x[1], false, false)),
    ("solve_upper_unit", |x| x[0].solve_triangular(&x[1], true, true)),
    ("cholesky_solve", |x| x[1].cholesky_solve(&x[0], false)),
    ("cholesky_solve_upper", |x| x[1].cholesky_solve(&x[0], true)),
    ("slogdet", |x| x[0].slogdet().1),
    ("matrix_power", |x| x[0].matrix_power(5).unwrap()),
    ("matrix_power_back", |x| x[0].matrix_power(-2).unwrap()),
    ("matrix_exp", |x| x[0].matrix_exp()),
    ("matrix_exp_large", |x| x[0].matrix_exp()),
    ("pinv_tall", |x| x[0].pinv(None)),
    ("pinv_wide", |x| x[0].pinv(None)),
    ("lstsq", |x| x[0].lstsq(&x[1], None)),
    ("eigvalsh", |x| x[0].eigh().0),
    ("eigh", |x| {
        let (w, v) = x[0].eigh();
        (&v * &w.exp().unsqueeze(-2)).matmul(&v.transpose(-1, -2))
    }),
    ("normal", |x| {
        everything(&x[0], &Normal::new(x[1].clone(), x[2].clone()), &Normal::new(x[3].clone(), x[4].clone()))
    }),
    ("uniform", |x| {
        everything(&x[0], &Uniform::new(x[1].clone(), x[2].clone()), &Uniform::new(x[3].clone(), x[4].clone()))
    }),
    ("bernoulli", |x| everything(&x[0], &Bernoulli::new(x[1].clone()), &Bernoulli::new(x[2].clone()))),
    ("gamma", |x| {
        everything(&x[0], &Gamma::new(x[1].clone(), x[2].clone()), &Gamma::new(x[3].clone(), x[4].clone()))
    }),
    ("beta", |x| {
        everything(&x[0], &Beta::new(x[1].clone(), x[2].clone()), &Beta::new(x[3].clone(), x[4].clone()))
    }),
    ("dirichlet", |x| everything(&x[0], &Dirichlet::new(x[1].clone()), &Dirichlet::new(x[2].clone()))),
    ("categorical", |x| {
        let (a, b) = (Categorical::new(&x[0]), Categorical::new(&x[1]));
        let picked = Tensor::from_i32(vec![0, 3, 2, 1, 4, 4], &[3, 2], x[0].device());
        let logs = a.log_prob(&picked).reshape(&[6]);
        Tensor::cat(&[&logs, &a.entropy(), &divergence(&a, &b)], 0)
    }),
];

/// How far from PyTorch results and gradients may be in `F32`, where rounding grows.
fn tolerance(name: &str) -> f64 {
    match name {
        // The gradient has the square of the inverse, and that of eigenvectors the inverse of gaps.
        "pinv_wide" | "pinv_tall" | "lstsq" | "eigh" | "matrix_power_back" => 5e-5,
        _ => 1e-5,
    }
}

fn check(dev: &Device, ty: DType) {
    let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, &Device::cpu()).unwrap();
    let here = |x: &Tensor| x.to_dtype(ty).to_device(dev);
    for (name, f) in CASES {
        let tol = if ty == DType::F64 { 1e-11 } else { tolerance(name) };
        let inputs = (0..).map_while(|i| fx.get(&format!("{name}.x{i}")));
        let xs: Vec<Tensor> = inputs.map(|x| here(x).requires_grad()).collect();
        assert!(!xs.is_empty(), "no fixture for {name}");
        let y = f(&xs);
        assert_eq!(y.dtype(), ty, "{name}");
        close(name, &y, &fx[&format!("{name}.y")], tol);
        let grads = (&y * &here(&fx[&format!("{name}.w")])).sum().backward();
        for (i, x) in xs.iter().enumerate() {
            let zeros = here(&Tensor::zeros(x.shape(), &Device::cpu()));
            let got = grads.get(x).unwrap_or(&zeros);
            close(&format!("{name} grad {i}"), got, &fx[&format!("{name}.g{i}")], 2.0 * tol);
        }
    }
    let used = |key: &String| key.starts_with("values.") || CASES.iter().any(|c| key.split('.').next() == Some(c.0));
    assert!(fx.keys().all(used), "a fixture that nobody uses");
}

#[test]
fn cases_and_gradients() {
    for dev in devices() {
        check(&dev, DType::F32);
        if dev.computes(DType::F64) {
            check(&dev, DType::F64);
        }
    }
}

/// Element by element, and not next to the largest one: a small result needs its digits too.
#[test]
fn special_functions_keep_their_digits() {
    type Function = (&'static str, fn(&Tensor) -> Tensor, f64);
    // In units of the last place of `F32`, 6e-8.
    let functions: [Function; 8] = [
        ("lgamma", Tensor::lgamma, 20.0),
        ("digamma", Tensor::digamma, 20.0),
        ("trigamma", |x| x.polygamma(1), 20.0),
        ("polygamma2", |x| x.polygamma(2), 40.0),
        ("polygamma5", |x| x.polygamma(5), 80.0),
        ("erfinv", Tensor::erfinv, 12.0),
        ("i0", Tensor::i0, 20.0),
        ("i1", Tensor::i1, 20.0),
    ];
    let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, &Device::cpu()).unwrap();
    for dev in devices() {
        for (name, f, units) in functions {
            let x = &fx[&format!("{name}.x0")];
            let want = fx[&format!("{name}.y")].to_vec_f64();
            let got = f(&x.to_dtype(DType::F32).to_device(&dev)).to_vec_f64();
            for ((x, got), want) in x.to_vec_f64().into_iter().zip(got).zip(want) {
                // Next to a zero of the function, and where the argument itself is rounded, only the
                // absolute error is small.
                let scale = want.abs().max(if matches!(name, "lgamma" | "digamma") { 0.3 * x.abs().max(1.0) } else { 0.0 });
                let error = (got - want).abs() / scale.max(1e-30) / f64::from(f32::EPSILON / 2.0);
                // The exponential of Vulkan and WebGPU may be `3 + 2 |x|` units away.
                let units = if name.starts_with('i') { units + 2.0 * x.abs() } else { units };
                assert!(error <= units, "{name}({x}) on {dev:?}: {got} and not {want}, {error:.1} units");
            }
        }
    }
}

#[test]
fn functions_of_two_numbers() {
    let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, &Device::cpu()).unwrap();
    for dev in devices() {
        let types: &[DType] = if dev.computes(DType::F64) { &[DType::F32, DType::F64] } else { &[DType::F32] };
        for &ty in types {
            let tol = if ty == DType::F64 { 1e-12 } else { 3e-6 };
            let get = |name: &str| fx[&format!("values.{name}")].to_dtype(ty).to_device(&dev);
            let q = get("zeta_q").requires_grad();
            let y = get("zeta_s").zeta(&q);
            close("zeta", &y, &get("zeta"), tol);
            close("zeta gradient", y.sum().backward().get(&q).unwrap(), &get("zeta_g"), 2.0 * tol);
            let x = get("igamma_x").requires_grad();
            let y = get("igamma_a").igamma(&x);
            close("igamma", &y, &get("igamma"), tol);
            close("igamma gradient", y.sum().backward().get(&x).unwrap(), &get("igamma_g"), tol);
            close("igammac", &get("igamma_a").igammac(&x), &get("igammac"), tol);
            let holes = get("holes");
            close("nan_quantile", &holes.nan_quantile(&[0.2, 0.75], 1), &get("nan_quantile"), tol);
            close("nan_sum", &holes.nan_sum_axes(&[1]), &get("nan_sum"), tol);
            close("nan_mean", &holes.nan_mean_axes(&[1]), &get("nan_mean"), tol);
            close("sign", &fx["slogdet.x0"].to_dtype(ty).to_device(&dev).slogdet().0, &get("slogdet_sign"), 0.0);
        }
        let window = |name: &str, w: Tensor| close(name, &w, &fx[&format!("values.{name}")], 1e-7);
        window("bartlett", Tensor::bartlett_window(9, true, &dev));
        window("bartlett_symmetric", Tensor::bartlett_window(8, false, &dev));
        window("kaiser", Tensor::kaiser_window(9, true, 12.0, &dev));
        window("kaiser_symmetric", Tensor::kaiser_window(8, false, 5.0, &dev));
        same("a window of one", &Tensor::kaiser_window(1, true, 12.0, &dev), &[1.0]);
    }
}

/// Values from PyTorch 2.16, except where a comment says otherwise.
#[test]
fn ends_of_the_range() {
    for dev in devices() {
        let x = f(&[0.0, -1.0, -3.0, INF, -INF, NAN, 1.0, 2.0], &dev);
        same("lgamma", &x.lgamma(), &[INF, INF, INF, INF, INF, NAN, 0.0, 0.0]);
        same("digamma", &x.digamma().narrow(0, 0, 6), &[-INF, NAN, NAN, INF, NAN, NAN]);
        same("polygamma", &x.polygamma(2).narrow(0, 0, 3), &[-INF, -INF, -INF]);
        same("erfinv", &f(&[1.0, -1.0, 1.5, -2.0, NAN, 0.0], &dev).erfinv(), &[INF, -INF, NAN, NAN, NAN, 0.0]);
        same("i0", &f(&[0.0, INF, -INF, NAN], &dev).i0(), &[1.0, INF, INF, NAN]);
        same("i1", &f(&[0.0, INF, -INF, NAN], &dev).i1(), &[0.0, INF, -INF, NAN]);
        same("sinc", &f(&[0.0, 1.0, 1e6, NAN], &dev).sinc(), &[1.0, 0.0, 0.0, NAN]);
        let one = |v| f(&[v], &dev);
        same("zeta of 1", &one(1.0).zeta(&one(2.0)), &[INF]);
        same("zeta below 1", &one(0.5).zeta(&one(2.0)), &[NAN]);
        same("zeta at a pole", &one(3.0).zeta(&one(-2.0)), &[INF]);
        let (a, b) = (f(&[0.0, 0.0, 0.0, 2.0, 0.0], &dev), f(&[0.0, -1.0, NAN, 0.0, INF], &dev));
        same("xlogy", &a.xlogy(&b), &[0.0, 0.0, NAN, -INF, 0.0]);
        let (a, x) = (f(&[0.0, 0.0, 1.0, 1.0, -1.0, INF], &dev), f(&[0.0, 1.0, 0.0, INF, 1.0, 1.0], &dev));
        same("igamma", &a.igamma(&x), &[NAN, 1.0, 0.0, 1.0, NAN, 0.0]);
        same("igammac", &a.igammac(&x), &[NAN, 0.0, 1.0, 0.0, NAN, 1.0]);

        let x = f(&[NAN, INF, -INF, 1.5, -0.0], &dev);
        same("nan_to_num", &x.nan_to_num(7.0, None, None), &[7.0, f32::MAX, f32::MIN, 1.5, 0.0]);
        same("nan_to_num given", &x.nan_to_num(0.0, Some(9.0), Some(-8.0)), &[0.0, 9.0, -8.0, 1.5, 0.0]);
        same("nan_to_num of halves", &x.to_dtype(DType::F16).nan_to_num(0.0, None, None), &[0.0, 65504.0, -65504.0, 1.5, 0.0]);
        same("heaviside", &f(&[-2.0, 0.0, 3.0, NAN, -0.0], &dev).heaviside(0.5), &[0.0, 0.5, 1.0, NAN, 0.5]);
        let signs = f(&[-0.0, 0.0, -INF, -NAN.abs(), 3.0], &dev);
        same("sign_bit", &signs.sign_bit().to_dtype(DType::F32), &[1.0, 0.0, 1.0, 1.0, 0.0]);
        same("copysign", &f(&[1.0, -1.0, 2.0, 3.0, -4.0], &dev).copysign(&signs), &[-1.0, 1.0, -2.0, -3.0, 4.0]);
        let (m, e) = f(&[0.0, 1.0, -6.0, INF, NAN, 0.1, f32::MIN_POSITIVE], &dev).frexp();
        same("mantissa", &m, &[0.0, 0.5, -0.75, INF, NAN, 0.8, 0.5]);
        assert_eq!(e.to_vec_i32(), [0, 1, 3, 0, 0, -3, -125]);
        // Without the infinity or the zero that the power of two alone would give on the way.
        let x = f(&[f32::MIN_POSITIVE, 1.0, 1.0, INF, 0.0], &dev).ldexp(&i(&[253, 128, -126, -400, 400], &dev));
        same("ldexp", &x, &[2f32.powi(127), INF, f32::MIN_POSITIVE, INF, 0.0]);
        same("lerp to the end", &f(&[1e8], &dev).lerp(&f(&[1.0], &dev), 1.0), &[1.0]);
    }
}

#[test]
fn integers() {
    for dev in devices() {
        let (a, b) = (i(&[12, -18, 0, 0, 7, 1836311903, 1 << 30], &dev), i(&[18, 12, 5, 0, -21, 1134903170, 3 << 28], &dev));
        assert_eq!(a.gcd(&b).to_vec_i32(), [6, 6, 5, 0, 7, 1, 1 << 28]);
        let few = |x: &Tensor| x.narrow(0, 0, 5);
        assert_eq!(few(&a).lcm(&few(&b)).to_vec_i32(), [36, 36, 0, 0, 21]);
        assert_eq!(a.gcd(4).to_vec_i32(), [4, 2, 4, 4, 1, 1, 4]);
        let x = i(&[1, 16777217, 5, 9], &dev);
        assert_eq!(x.diff(1, 0).to_vec_i32(), [16777216, -16777212, 4]);
        assert_eq!(x.diff(4, 0).shape(), [0]);
        let m = Tensor::from_i32(vec![1, 2, 3, 40_000_001], &[2, 2], &dev);
        assert_eq!(m.tensordot(&m, [&[1], &[0]]).narrow(0, 0, 1).to_vec_i32(), [7, 80_000_004]);
        assert_eq!(m.kron(&i(&[1, 2], &dev)).to_vec_i32(), [1, 2, 2, 4, 3, 6, 40_000_001, 80_000_002]);
        assert_eq!(m.reshape_infer(&[-1, 1]).shape(), [4, 1]);
        assert_eq!(m.reshape_infer(&[4]).shape(), [4]);
        if dev.computes(DType::I64) {
            let big = |v: Vec<i64>| Tensor::from_i64(v, &[2], &dev);
            // Two Fibonacci numbers in a row take the most steps.
            let (a, b) = (big(vec![7540113804746346429, 1 << 40]), big(vec![4660046610375530309, 3 << 41]));
            assert_eq!(a.gcd(&b).to_vec_i64(), [1, 1 << 40]);
        }
    }
}

#[test]
fn numbers_in_a_line() {
    for dev in devices() {
        same("linspace", &Tensor::linspace(-1.0, 2.0, 4, &dev), &[-1.0, 0.0, 1.0, 2.0]);
        same("linspace of one", &Tensor::linspace(3.0, 9.0, 1, &dev), &[3.0]);
        assert!(Tensor::linspace(3.0, 9.0, 0, &dev).is_empty());
        let x = Tensor::linspace(0.1, 0.7, 1000, &dev).to_vec();
        assert_eq!((x[0], x[999]), (0.1, 0.7));
        same("logspace", &Tensor::logspace(-1.0, 2.0, 4, 10.0, &dev), &[0.1, 1.0, 10.0, 100.0]);
    }
}

#[test]
fn searches() {
    for dev in devices() {
        let edges = f(&[1.0, 2.0, 2.0, 4.0, 8.0], &dev);
        let x = Tensor::from_vec(vec![0.0, 2.0, 3.0, 8.0, 9.0, NAN], &[2, 3], &dev);
        let at = edges.searchsorted(&x, false);
        assert_eq!((at.shape(), at.to_vec_i32()), (&[2, 3][..], vec![0, 1, 3, 4, 5, 5]));
        assert_eq!(x.bucketize(&edges, true).to_vec_i32(), [0, 3, 3, 5, 5, 5]);
        let rows = Tensor::from_vec(vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0], &[2, 3], &dev);
        let x = Tensor::from_vec(vec![2.0, 9.0, 15.0, 31.0], &[2, 2], &dev);
        assert_eq!(rows.searchsorted(&x, true).to_vec_i32(), [2, 3, 1, 3]);
        assert_eq!(f(&[], &dev).searchsorted(&x, true).to_vec_i32(), [0; 4]);
        // Every length around the powers of two, each number in its place.
        for n in 1..70 {
            let sorted = Tensor::arange(0, 2 * n, 2, &dev);
            let got = sorted.searchsorted(&Tensor::arange(-1, 2 * n + 1, 1, &dev), false).to_vec_i32();
            let want: Vec<i32> = (-1..2 * n + 1).map(|v| ((v + 1) / 2).clamp(0, n)).collect();
            assert_eq!(got, want, "{n} on {dev:?}");
        }
        // Numbers that `F32` would join.
        let big = i(&[16777216, 16777217, 16777219], &dev);
        assert_eq!(big.searchsorted(&i(&[16777217, 16777218], &dev), true).to_vec_i32(), [2, 2]);
        let of = i(&[16777217, 5, 5], &dev);
        assert_eq!(big.isin(&of).to_vec_i32(), [0, 1, 0]);
        assert_eq!(f(&[NAN, 1.0, 2.5], &dev).isin(&f(&[2.5, NAN], &dev)).to_vec_i32(), [0, 0, 1]);
        assert_eq!(big.isin(&f(&[], &dev)).to_vec_i32(), [0; 3]);

        let q = f(&[1.0, INF, 3.0], &dev);
        same("quantiles next to infinity", &q.quantile(&[0.0, 0.5, 1.0], 0, Between::Linear), &[1.0, 3.0, INF]);
        same("quantile of NaN", &f(&[1.0, NAN, 3.0], &dev).quantile(&[0.0], 0, Between::Linear), &[NAN]);
        same("nan_quantile of NaN", &f(&[NAN, NAN], &dev).nan_quantile(&[0.5], 0), &[NAN]);
        same("nan_mean of NaN", &f(&[NAN, NAN], &dev).nan_mean_axes(&[0]), &[NAN]);

        let x = Tensor::from_vec(vec![3.0, 1.0, 3.0, 1.0, 2.0, 5.0, 4.0, 4.0, 5.0, 4.0], &[2, 5], &dev);
        let (values, at) = x.mode(1);
        same("mode", &values, &[1.0, 4.0]);
        assert_eq!(x.take_along_axis(1, &at).to_vec(), [1.0, 4.0]);
        assert_eq!(x.mode(0).0.to_vec(), [3.0, 1.0, 3.0, 1.0, 2.0]);
        let (values, at) = x.kthvalue(2, 1);
        same("kthvalue", &values, &[1.0, 4.0]);
        assert_eq!(at.to_vec_i32(), [3, 2]);
    }
}

#[test]
fn counts() {
    for dev in devices() {
        let x = i(&[1, 4, 1, 0, 4, 4], &dev);
        assert_eq!(x.bincount(None, 0).to_vec_i32(), [1, 2, 0, 0, 3]);
        assert_eq!(x.bincount(None, 7).to_vec_i32(), [1, 2, 0, 0, 3, 0, 0]);
        let weights = f(&[0.5, 1.0, 0.25, 2.0, 1.0, 1.0], &dev);
        same("bincount with weights", &x.bincount(Some(&weights), 0), &[2.0, 0.75, 0.0, 0.0, 3.0]);
        assert_eq!(i(&[], &dev).bincount(None, 2).to_vec_i32(), [0, 0]);
        // More than `F32` counts.
        let big = i(&[1 << 24, 1], &dev);
        assert_eq!(i(&[0, 0], &dev).bincount(Some(&big), 0).to_vec_i32(), [(1 << 24) + 1]);

        let x = f(&[-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.1, NAN], &dev);
        let (counts, edges) = x.histogram_of(2, 0.0, 2.0);
        assert_eq!((counts.to_vec_i32(), edges.to_vec()), (vec![2, 3], vec![0.0, 1.0, 2.0]));
        let edges = f(&[0.0, 0.5, 2.05], &dev);
        same("histogram with weights", &x.histogram(&edges, Some(&(&x.nan_to_num(0.0, None, None) + 1.0))), &[1.0, 9.0]);

        let u = f(&[1.0, 1.0, 2.0, 1.0, 1.0, 1.0], &dev).unique_consecutive(None);
        same("values", &u.values, &[1.0, 2.0, 1.0]);
        assert_eq!((u.indices.to_vec_i32(), u.counts.to_vec_i32()), (vec![0, 2, 3], vec![2, 1, 3]));
        assert_eq!(u.inverse.to_vec_i32(), [0, 0, 1, 2, 2, 2]);
        let rows = Tensor::from_i32(vec![1, 2, 1, 2, 1, 3], &[3, 2], &dev).unique_consecutive(Some(0));
        assert_eq!((rows.values.to_vec_i32(), rows.counts.to_vec_i32()), (vec![1, 2, 1, 3], vec![2, 1]));
        assert!(f(&[], &dev).unique_consecutive(None).values.is_empty());
    }
}

#[test]
fn distances() {
    for dev in devices() {
        let mut rng = Rng::new(5);
        let x = Tensor::randn(&[40, 3], &mut rng, &dev).requires_grad();
        // Where a point meets itself there is no gradient, not NaN.
        let d = x.cdist(&x, 2.0);
        let g = d.sum().backward();
        assert!(g.get(&x).unwrap().to_vec().iter().all(|v| v.is_finite()));
        same("the diagonal", &d.diagonal(), &[0.0; 40]);
        let pairs: Vec<u32> = (0..40).flat_map(|i| (i + 1..40).map(move |j| i * 40 + j)).collect();
        close("pdist", &x.pdist(2.0), &d.take(&pairs), 1e-6);
        // Near points far from 0, whose distance comes from the difference.
        let far = Tensor::from_vec(vec![4096.0, 4096.0], &[1, 2], &dev);
        same("digits", &far.cdist(&(&far + 0.0625), INF), &[0.0625]);
        same("how many differ", &far.cdist(&Tensor::from_vec(vec![4096.0, 0.0], &[1, 2], &dev), 0.0), &[1.0]);
    }
    // In several parts, on the CPU alone because of its size.
    let x = Tensor::randn(&[700, 60], &mut Rng::new(6), &Device::cpu());
    let y = Tensor::randn(&[900, 60], &mut Rng::new(7), &Device::cpu());
    let all = x.cdist(&y, 2.0);
    let some = x.narrow(0, 500, 3).cdist(&y, 2.0);
    assert_eq!((all.shape(), all.narrow(0, 500, 3).to_vec()), (&[700, 900][..], some.to_vec()));
}

#[test]
fn matrices() {
    for dev in devices() {
        let m = |v: &[f32], rows: usize| Tensor::from_vec(v.to_vec(), &[rows, v.len() / rows], &dev);
        let singular = m(&[1.0, 2.0, 2.0, 4.0], 2);
        let (sign, log) = singular.slogdet();
        same("slogdet of a singular one", &Tensor::stack(&[&sign, &log], 0), &[0.0, -INF]);
        // Determinants that are not numbers of the type.
        let (sign, log) = (&Tensor::eye(60, &dev) * -1e-3).slogdet();
        close("a small determinant", &Tensor::stack(&[&sign, &log], 0), &f(&[1.0, 60.0 * 1e-3f32.ln()], &dev), 1e-6);
        assert_eq!(singular.matrix_rank(None).to_vec_i32(), [1]);
        let many = Tensor::stack(&[&singular, &Tensor::eye(2, &dev), &Tensor::zeros(&[2, 2], &dev)], 0);
        assert_eq!(many.matrix_rank(None).to_vec_i32(), [1, 2, 0]);
        close("pinv without full rank", &singular.pinv(None), &m(&[0.04, 0.08, 0.08, 0.16], 2), 1e-6);
        same("pinv of zeros", &Tensor::zeros(&[2, 3], &dev).pinv(None), &[0.0; 6]);
        same("a power of 0", &singular.matrix_power(0).unwrap(), &[1.0, 0.0, 0.0, 1.0]);
        assert!(singular.matrix_power(-1).is_err());
        close("exp of zeros", &Tensor::zeros(&[2, 2], &dev).matrix_exp(), &Tensor::eye(2, &dev), 0.0);
        // A turn by an angle.
        close("exp of a turn", &m(&[0.0, -9.0, 9.0, 0.0], 2).matrix_exp(), &m(&[9f32.cos(), -(9f32.sin()), 9f32.sin(), 9f32.cos()], 2), 1e-5);
        assert!(m(&[INF, 0.0, 0.0, 1.0], 2).matrix_exp().to_vec().iter().any(|v| !v.is_finite()));

        // Eigenvalues of both signs, equal and repeated, in order.
        for (v, want) in [([2.0, 9.0, 1.0, 2.0], [1.0, 3.0]), ([0.0, 9.0, 1.0, 0.0], [-1.0, 1.0]), ([5.0, 9.0, 0.0, 5.0], [5.0, 5.0])] {
            let (w, u) = m(&v, 2).eigh();
            close("eigenvalues", &w, &f(&want, &dev), 1e-6);
            close("orthogonal", &u.transpose(0, 1).matmul(&u), &Tensor::eye(2, &dev), 1e-6);
        }
        let x = Tensor::randn(&[90, 90], &mut Rng::new(8), &dev);
        let x = &x + &x.transpose(0, 1);
        let (w, u) = x.eigh();
        close("together again", &(&u * &w.unsqueeze(0)).matmul(&u.transpose(0, 1)), &x, 2e-6);
        assert!(w.to_vec().is_sorted());
        // Only the values, which have a gradient also where they repeat.
        let x = Tensor::eye(3, &dev).requires_grad();
        close("gradient of the values", x.eigh().0.sum().backward().get(&x).unwrap(), &Tensor::eye(3, &dev), 1e-6);
    }
}

/// Mean and variance of the draws, within 5 deviations of what chance gives.
#[test]
fn draws_follow_their_distribution() {
    const N: usize = 40_000;
    fn check(what: &str, d: &dyn Distribution, rng: &mut Rng) {
        let x = d.sample(&[N], rng);
        assert_eq!(x.shape()[1..], d.mean().shape()[..], "{what}");
        let x = x.to_dtype(DType::F32).reshape(&[N, d.mean().len()]);
        let (mean, variance) = (d.mean().to_vec(), d.variance().to_vec());
        let columns = x.transpose(0, 1).to_vec();
        for (k, column) in columns.chunks(N).enumerate() {
            let v = f64::from(variance[k]);
            let m = column.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
            let fourth = column.iter().map(|&x| (f64::from(x) - m).powi(4)).sum::<f64>() / N as f64;
            let second = column.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>() / N as f64;
            let error = (m - f64::from(mean[k])).abs();
            assert!(error < 5.0 * (v / N as f64).sqrt(), "{what} {k}: mean {m} and not {}", mean[k]);
            let error = (second - v).abs();
            assert!(error < 5.0 * ((fourth - v * v) / N as f64).sqrt() + 1e-6, "{what} {k}: variance {second} and not {v}");
        }
    }
    for dev in devices() {
        let rng = &mut Rng::new(11);
        let v = |v: &[f32]| f(v, &dev);
        check("normal", &Normal::new(v(&[1.0, -2.0]), v(&[0.5, 3.0])), rng);
        check("uniform", &Uniform::new(v(&[-1.0, 2.0]), v(&[1.0, 8.0])), rng);
        check("bernoulli", &Bernoulli::from_probabilities(&v(&[0.1, 0.7])), rng);
        check("categorical", &Categorical::from_probabilities(&Tensor::from_vec(vec![1.0, 2.0, 7.0, 5.0, 0.0, 5.0], &[2, 3], &dev)), rng);
        check("gamma", &Gamma::new(v(&[0.2, 1.0, 7.0]), v(&[1.0, 2.0, 0.5])), rng);
        check("beta", &Beta::new(v(&[0.5, 2.0]), v(&[0.5, 6.0])), rng);
        check("dirichlet", &Dirichlet::new(v(&[0.5, 1.0, 4.0])), rng);

        // Both ways to draw from Poisson's, whose variance is its mean.
        for mean in [0.0f32, 0.7, 9.0, 11.0, 400.0] {
            let x = Tensor::full(mean, &[N], &dev).poisson(rng).to_vec();
            let m = x.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
            let s = x.iter().map(|&v| (f64::from(v) - m).powi(2)).sum::<f64>() / N as f64;
            let mean = f64::from(mean);
            assert!((m - mean).abs() <= 5.0 * (mean / N as f64).sqrt(), "poisson: mean {m} and not {mean}");
            let spread = 5.0 * ((mean + 2.0 * mean * mean) / N as f64).sqrt();
            assert!((s - mean).abs() <= spread, "poisson: variance {s} and not {mean}");
            assert!(x.iter().all(|v| *v >= 0.0 && v.fract() == 0.0));
        }
        // Euler's constant and pi^2 / 6.
        let g = Tensor::gumbel(&[N], rng, &dev);
        assert!((g.mean().item() - std::f32::consts::EULER_GAMMA).abs() < 0.033, "{}", g.mean().item());
        assert!((g.var(0, 0).item() - 1.6449).abs() < 0.09);
        let x = Tensor::randint(-3, 4, &[7 * 3000], rng, &dev);
        let counts = (&x + 3.0).bincount(None, 0).to_vec_i32();
        assert!(counts.len() == 7 && counts.iter().all(|c| (c - 3000).abs() < 5 * 51), "{counts:?}");
        assert!(Tensor::randint(i32::MIN, i32::MAX, &[100], rng, &dev).to_vec_i32().iter().any(|v| *v < 0));
        let p = Tensor::randperm(1000, rng, &dev);
        assert_ne!(p.to_vec_i32(), (0..1000).collect::<Vec<_>>());
        assert_eq!(p.sort(0, false).0.to_vec_i32(), (0..1000).collect::<Vec<_>>());
    }
    // The same seed gives the same draws.
    let draw = || Tensor::full(3.0, &[5], &Device::cpu()).standard_gamma(&mut Rng::new(1)).to_vec();
    assert_eq!(draw(), draw());
}

#[test]
fn out_of_the_range_of_a_distribution() {
    for dev in devices() {
        let v = |v: &[f32]| f(v, &dev);
        let unit = Uniform::new(v(&[0.0]), v(&[1.0]));
        same("uniform", &unit.log_prob(&v(&[-0.1, 0.0, 0.5, 1.0])), &[-INF, 0.0, 0.0, -INF]);
        same("uniform apart", &divergence(&unit, &Uniform::new(v(&[0.5]), v(&[2.0]))), &[INF]);
        let e = Gamma::new(v(&[1.0]), v(&[1.0]));
        same("gamma", &e.log_prob(&v(&[-1.0, 0.0, 2.0])), &[-INF, 0.0, -2.0]);
        let b = Beta::new(v(&[1.0]), v(&[1.0]));
        same("beta", &b.log_prob(&v(&[-0.5, 0.25, 1.0, 1.5])), &[-INF, 0.0, 0.0, -INF]);
        // A class that never comes out adds nothing.
        let c = Categorical::from_probabilities(&v(&[0.5, 0.5, 0.0]));
        close("entropy", &c.entropy(), &Tensor::full(2f32.ln(), &[], &dev), 1e-6);
        // Draws carry the gradient of the parameters.
        let mean = v(&[1.0, 2.0]).requires_grad();
        let x = Normal::new(mean.clone(), v(&[1.0, 1.0])).sample(&[10], &mut Rng::new(1));
        same("gradient of a draw", x.sum().backward().get(&mean).unwrap(), &[10.0, 10.0]);
    }
}

/// The gradients of the first argument of `igamma` and of the draws made from it. The numbers are of mpmath 1.3.
#[test]
fn concentrations_have_gradients() {
    for dev in devices() {
        for ty in [DType::F32, DType::F64] {
            let v = |v: &[f32]| f(v, &dev).to_dtype(ty);
            // `diff(P, a)`.
            let a = v(&[2.5, 7.0]).requires_grad();
            let x = v(&[6.0, 8.0]).requires_grad();
            let want = v(&[-0.043_929_24, -0.133_622_6]);
            let grads = a.igamma(&x).sum().backward();
            close("igamma along a", grads.get(&a).unwrap(), &want, 1e-6);
            assert!(grads.get(&x).is_some());
            close("igammac along a", a.igammac(&x).sum().backward().get(&a).unwrap(), &want.neg(), 1e-6);
            // One for several.
            let one = v(&[2.5]).requires_grad();
            let g = one.igamma(&v(&[6.0, 6.0])).sum().backward();
            close("broadcast", g.get(&one).unwrap(), &v(&[-0.087_858_48]), 1e-6);
            assert!(a.igamma(&x).sum().backward_graph().is_err(), "it lacks its own derivative");

            let x = v(&[-20.3, -0.4, -1.5]);
            close("polygamma 2", &x.polygamma(2), &v(&[68.835_23, 21.287_168, -0.236_204_05]), 2e-5);
            close("polygamma 5", &v(&[-17.6]).polygamma(5), &v(&[31_893.174]), 2e-5);
        }
        // The mean of the draws moves as the mean of the distribution, within 5 deviations of chance.
        const N: usize = 40_000;
        let rng = &mut Rng::new(3);
        let (a, b) = (f(&[0.7, 3.0], &dev).requires_grad(), f(&[2.0, 1.5], &dev).requires_grad());
        let beta = Beta::new(a.clone(), b.clone());
        let gamma = Gamma::new(a.clone(), b.clone());
        let dirichlet = Dirichlet::new(a.clone());
        let weights = f(&[1.0, 0.0], &dev);
        for (what, d) in [("beta", &beta as &dyn Distribution), ("gamma", &gamma), ("dirichlet", &dirichlet)] {
            let by = if what == "dirichlet" { &weights } else { &Tensor::ones(&[2], &dev) };
            let drawn = (&d.sample(&[N], rng) * by).sum().backward();
            let exact = (&d.mean() * by).sum().backward();
            for p in [&a, &b] {
                let Some(want) = exact.get(p) else { continue };
                let got = drawn.get(p).unwrap() / N as f32;
                // No slope of a draw here deviates more than 3 from the mean.
                close(what, &got, want, 5.0 * 3.0 / (N as f64).sqrt());
            }
        }
    }
}

/// What is not a number stays in the windows that see it, in both float types, with the values of PyTorch 2.x.
#[test]
fn windows_keep_their_not_numbers() {
    const N: f32 = f32::NAN;
    for dev in devices() {
        for ty in [DType::F32, DType::F64] {
            let mut x: Vec<f32> = (0..24).map(|v| v as f32).collect();
            x[8] = N;
            let x = Tensor::from_vec(x, &[1, 1, 4, 6], &dev).to_dtype(ty);
            let is = |y: Tensor, want: &[f32], name: &str| {
                let got = y.to_vec();
                let same = |(g, w): (&f32, &f32)| g.is_nan() && w.is_nan() || (g - w).abs() < 1e-5;
                assert!(got.len() == want.len() && got.iter().zip(want).all(same), "{name} {ty:?} {dev:?}: {got:?}");
            };
            is(x.max_pool2d(2, 2), &[7.0, N, 11.0, 19.0, 21.0, 23.0], "max");
            is(x.max_pool2d(3, 1), &[N, N, N, 17.0, N, N, N, 23.0], "max");
            is(x.adaptive_avg_pool(&[2, 3]), &[3.5, N, 7.5, 15.5, 17.5, 19.5], "average");
            let want = [3.5, N, 6.5, 7.5, 9.5, N, 12.5, 13.5, 15.5, 16.5, 18.5, 19.5];
            is(x.adaptive_avg_pool(&[3, 4]), &want, "average");
            let line = Tensor::from_vec(vec![1.0, f32::INFINITY, 3.0, 4.0, 5.0], &[1, 1, 5], &dev).to_dtype(ty);
            assert_eq!(line.adaptive_avg_pool(&[3]).to_vec(), [f32::INFINITY, f32::INFINITY, 4.5], "{ty:?} {dev:?}");
        }
    }
}
