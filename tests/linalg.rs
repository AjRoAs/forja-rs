//! Linear algebra against PyTorch, on the CPU and on every GPU, in `F32` and, where devices compute
//! in it, `F64`. Fixtures come from scripts/gen_linalg_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use forja::{DType, Device, Error, Rng, Status, Tensor, Tolerance, io};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const FIXTURES: &[u8] = include_bytes!("data/torch_linalg.safetensors");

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

/// Several results in one vector, as the fixtures store them.
fn flat(parts: &[&Tensor]) -> Tensor {
    let parts: Vec<Tensor> = parts.iter().map(|p| p.reshape(&[p.len()])).collect();
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)
}
fn t(x: &Tensor) -> Tensor {
    x.transpose(-1, -2)
}

fn lu(x: &[Tensor]) -> Tensor {
    let (_, l, u) = x[0].lu();
    flat(&[&l, &u])
}
fn qr(x: &[Tensor]) -> Tensor {
    let (q, r) = x[0].qr(true);
    flat(&[&q, &r])
}
fn svd(x: &[Tensor]) -> Tensor {
    let (u, s, vt) = x[0].svd();
    let values = s.reshape(&[1, s.len()]);
    flat(&[
        &s,
        &(&u * &values.square()).matmul(&vt),
        &(&u * &values).matmul(&t(&u)),
        &(&t(&vt) * &values).matmul(&vt),
    ])
}
fn solve(x: &[Tensor]) -> Tensor {
    x[0].solve(&x[1]).unwrap()
}
fn cholesky(x: &[Tensor]) -> Tensor {
    x[0].cholesky(false).unwrap()
}

type Case = (&'static str, fn(&[Tensor]) -> Tensor);

const CASES: &[Case] = &[
    ("lu_square", lu),
    ("lu_tall", lu),
    ("lu_wide", lu),
    ("lu_batch", lu),
    ("lu_big", lu),
    ("lu_big_tall", lu),
    ("lu_big_wide", lu),
    ("qr_square", qr),
    ("qr_tall", qr),
    ("qr_wide", qr),
    ("qr_batch", qr),
    ("qr_big", qr),
    ("qr_big_tall", qr),
    ("qr_big_wide", qr),
    ("qr_full_wide", |x| {
        let (q, r) = x[0].qr(false);
        flat(&[&q, &r])
    }),
    ("cholesky_small", cholesky),
    ("cholesky_batch", cholesky),
    ("cholesky_big", cholesky),
    ("cholesky_upper", |x| x[0].cholesky(true).unwrap()),
    ("svd_square", svd),
    ("svd_tall", svd),
    ("svd_wide", svd),
    ("svd_big", svd),
    ("svd_batch", |x| x[0].svd().1),
    ("svd_equal", |x| x[0].svd().1.exp().sum()),
    ("solve", solve),
    ("solve_vector", solve),
    ("solve_vectors", solve),
    ("solve_broadcast", solve),
    ("solve_one_matrix", solve),
    ("solve_big", solve),
    ("det", |x| x[0].det()),
    ("det_one", |x| x[0].det()),
    ("det_big", |x| x[0].det()),
    ("det_singular", |x| x[0].det()),
    ("diagonal", |x| x[0].diagonal()),
    ("diagonal_tall", |x| x[0].diagonal()),
    ("trace", |x| x[0].trace()),
    ("matvec", |x| x[0].matvec(&x[1])),
    ("matvec_broadcast", |x| x[0].matvec(&x[1])),
    ("outer", |x| x[0].outer(&x[1], -1)),
    ("outer_axis", |x| x[0].outer(&x[1], 1)),
    ("dot", |x| x[0].dot(&x[1])),
    ("cross", |x| x[0].cross(&x[1], 1)),
    ("norm_0", |x| x[0].vector_norm(0.0, &[1])),
    ("norm_1", |x| x[0].vector_norm(1.0, &[1])),
    ("norm_2", |x| x[0].vector_norm(2.0, &[0, 2])),
    ("norm_3", |x| x[0].vector_norm(3.0, &[-1])),
    ("norm_half", |x| x[0].vector_norm(0.5, &[-1])),
    ("norm_inf", |x| x[0].vector_norm(f32::INFINITY, &[1, 2])),
    ("norm_minus_inf", |x| {
        x[0].vector_norm(f32::NEG_INFINITY, &[0])
    }),
    ("norm_2_zero", |x| x[0].vector_norm(2.0, &[1])),
    ("normalize", |x| x[0].vector_normalize(2.0, 1, 1.0 / 1024.0)),
    ("normalize_3", |x| {
        x[0].vector_normalize(3.0, 0, 1.0 / 1024.0)
    }),
    ("normalize_eps", |x| x[0].vector_normalize(1.0, 1, 3.0)),
    ("cosine_similarity", |x| {
        x[0].cosine_similarity(&x[1], 1, 1e-8).unsqueeze(1)
    }),
];

#[test]
fn cases_and_gradients() {
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        for (dtype, tol) in [(DType::F32, 2e-5), (DType::F64, 1e-12)] {
            if dtype == DType::F64 && !dev.computes(dtype) {
                continue;
            }
            for (name, f) in CASES {
                let get = |part: &str| fx.get(&format!("{name}.{part}")).map(|x| x.to_dtype(dtype));
                let inputs = (0..).map_while(|i| get(&format!("x{i}")));
                let xs: Vec<Tensor> = inputs.map(|x| x.requires_grad()).collect();
                assert!(!xs.is_empty(), "no fixture for {name}");
                let close = |what: &str, got: &Tensor, want: &Tensor| {
                    assert_eq!(got.dtype(), dtype, "{name} {what}");
                    let scale = want.to_vec_f64().iter().fold(1.0f64, |m, v| m.max(v.abs()));
                    if let Err(e) = got.check_close(want, Tolerance::absolute(tol * scale)) {
                        panic!("{name} {what} in {dtype:?} on {:?}: {e}", got.device());
                    }
                };
                let y = f(&xs);
                close("result", &y, &get("y").unwrap());
                let grads = (&y * &get("w").unwrap()).sum().backward();
                for (i, x) in xs.iter().enumerate() {
                    let zeros = Tensor::zeros(x.shape(), &dev).to_dtype(dtype);
                    let got = grads.get(x).unwrap_or(&zeros);
                    close(
                        &format!("gradient {i}"),
                        got,
                        &get(&format!("g{i}")).unwrap(),
                    );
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

fn largest(x: &Tensor) -> f64 {
    // NaN must not get lost in the maximum.
    let v = x.to_vec_f64();
    if v.iter().any(|v| v.is_nan()) {
        f64::NAN
    } else {
        v.iter().fold(0.0, |m, v| m.max(v.abs()))
    }
}
#[track_caller]
fn small(what: &str, x: &Tensor, tol: f64) {
    let e = largest(x);
    assert!(e <= tol, "{what}: error {e:e} over {tol:e}");
}
fn eye_like(x: &Tensor, n: usize) -> Tensor {
    Tensor::eye(n, x.device()).to_dtype(x.dtype())
}
fn random(shape: &[usize], seed: u64, dtype: DType) -> Tensor {
    let mut rng = Rng::new(seed);
    let len = shape.iter().product();
    let v = (0..len)
        .map(|_| rng.normal() as f64 + rng.normal() as f64 * 1e-8)
        .collect();
    Tensor::from_f64(v, shape, &Device::cpu()).to_dtype(dtype)
}

/// The definitions, at sizes that split several times and use several threads.
#[test]
fn factorizations_of_large_matrices() {
    for (dtype, eps) in [(DType::F32, 1.2e-7), (DType::F64, 2.2e-16)] {
        for (m, n) in [(150, 150), (201, 130), (90, 203), (300, 9), (9, 300)] {
            let (a, k) = (random(&[m, n], 1, dtype), m.min(n));
            let what = |f: &str| format!("{f} of {m} x {n} {dtype:?}");
            // Values are about 1, so this is generous but far below any wrong digit.
            let tol = eps * 60.0 * (m.max(n) as f64).sqrt();

            let (p, l, u) = a.lu();
            small(&what("lu"), &(&p.matmul(&l.matmul(&u)) - &a), tol * 4.0);
            small(&what("above l"), &l.triu(1), 0.0);
            small(&what("below u"), &u.tril(-1), 0.0);
            assert_eq!(largest(&l), 1.0, "{}", what("pivots"));

            for reduced in [true, false] {
                let (q, r) = a.qr(reduced);
                let width = if reduced { k } else { m };
                assert_eq!((q.shape(), r.shape()), (&[m, width][..], &[width, n][..]));
                small(&what("qr"), &(&q.matmul(&r) - &a), tol);
                small(
                    &what("q^T q"),
                    &(&t(&q).matmul(&q) - &eye_like(&q, width)),
                    tol,
                );
                small(&what("below r"), &r.tril(-1), 0.0);
            }

            let (u, s, vt) = a.svd();
            assert_eq!(
                (u.shape(), s.shape(), vt.shape()),
                (&[m, k][..], &[k][..], &[k, n][..])
            );
            small(&what("svd"), &(&(&u * &s).matmul(&vt) - &a), tol);
            small(&what("u^T u"), &(&t(&u).matmul(&u) - &eye_like(&u, k)), tol);
            small(
                &what("vt v"),
                &(&vt.matmul(&t(&vt)) - &eye_like(&u, k)),
                tol,
            );
            let s = s.to_vec_f64();
            assert!(
                s.windows(2).all(|w| w[0] >= w[1]) && s[k - 1] > 0.0,
                "{}",
                what("order")
            );

            let spd = &a.matmul(&t(&a)) + &eye_like(&a, m);
            let l = spd.cholesky(false).unwrap();
            small(
                &what("cholesky"),
                &(&l.matmul(&t(&l)) - &spd),
                tol * n as f64,
            );
            let b = random(&[m, 5], 2, dtype);
            let x = spd.solve(&b).unwrap();
            small(&what("solve"), &(&spd.matmul(&x) - &b), tol * n as f64);
        }
    }
}

/// Matrices without full rank, with repeated or very different singular values, or none.
#[test]
fn singular_values_of_awkward_matrices() {
    let dev = Device::cpu();
    let f64s = |v: Vec<f64>, shape: &[usize]| Tensor::from_f64(v, shape, &dev);
    let hilbert = |n: usize| {
        f64s(
            (0..n * n)
                .map(|i| 1.0 / (i / n + i % n + 1) as f64)
                .collect(),
            &[n, n],
        )
    };
    let thin = random(&[90, 3], 3, DType::F64);
    let graded: Vec<f64> = (0..80).map(|i| 10f64.powi(-i / 4)).collect();
    let cases = [
        ("zeros", Tensor::zeros(&[5, 3], &dev).to_dtype(DType::F64)),
        ("identity", Tensor::eye(100, &dev).to_dtype(DType::F64)),
        ("ones", Tensor::ones(&[70, 90], &dev).to_dtype(DType::F64)),
        ("rank 3", thin.matmul(&random(&[3, 80], 4, DType::F64))),
        ("hilbert 12", hilbert(12)),
        ("hilbert 100", hilbert(100)),
        (
            "graded",
            &random(&[80, 80], 5, DType::F64) * &f64s(graded.clone(), &[80, 1]),
        ),
        (
            "graded columns",
            &random(&[80, 80], 5, DType::F64) * &f64s(graded, &[80]),
        ),
        ("huge", random(&[70, 70], 6, DType::F64).mul_f64(1e300)),
        ("tiny", random(&[70, 70], 6, DType::F64).mul_f64(1e-300)),
        ("one column", random(&[9, 1], 7, DType::F64)),
        ("orthogonal", random(&[130, 130], 8, DType::F64).qr(true).0),
        ("negative", f64s(vec![-2.0], &[1, 1])),
    ];
    for (name, a) in &cases {
        let (u, s, vt) = a.svd();
        let k = s.len();
        let top = largest(a).max(f64::MIN_POSITIVE);
        let back = (&u * &s).matmul(&vt);
        small(name, &(&back - a).mul_f64(1.0 / top), 1e-13);
        small(name, &(&t(&u).matmul(&u) - &eye_like(&u, k)), 1e-13);
        small(name, &(&vt.matmul(&t(&vt)) - &eye_like(&u, k)), 1e-13);
        let s = s.to_vec_f64();
        assert!(
            s.windows(2).all(|w| w[0] >= w[1]) && s.iter().all(|s| *s >= 0.0),
            "{name}: {s:?}"
        );
    }
    let nan = f64s(vec![1.0, f64::NAN, 2.0, 3.0], &[2, 2]);
    assert!(nan.svd().1.to_vec_f64().iter().all(|v| v.is_nan()));
    // The smallest one of a Hilbert matrix, from 50 digits: relative precision that a method working
    // on a^T a would not reach.
    let least = *hilbert(6).svd().1.to_vec_f64().last().unwrap();
    assert!(
        (least / 1.082_799_484_565_549_8e-7 - 1.0).abs() < 1e-8,
        "{least:e}"
    );
}

#[test]
fn odd_square_orthogonal_factors() {
    for dev in devices() {
        let n = 129;
        let a = random(&[n, n], 53, DType::F32).to_device(&dev);
        let eye = Tensor::eye(n, &dev);
        let (q, r) = a.qr(true);
        small("QR", &(&q.matmul(&r) - &a), 1e-5);
        small("QtQ", &(&t(&q).matmul(&q) - &eye), 2e-6);
        assert_eq!(r.tril(-1).to_vec(), vec![0.; n * n]);
        let (u, s, vt) = a.svd();
        small("USVt", &(&(&u * &s).matmul(&vt) - &a), 4e-6);
        small("UtU", &(&t(&u).matmul(&u) - &eye), 1e-6);
        small("VtV", &(&vt.matmul(&t(&vt)) - &eye), 1e-6);
        assert!(s.to_vec().windows(2).all(|v| v[0] >= v[1] && v[1] >= 0.));
    }
}

#[test]
fn small_batches_match_the_cpu() {
    let cpu = Device::cpu();
    for n in [8, 17, 64] {
        // Scaled so that det stays inside f32 at n = 64.
        let a = random(&[5, n, n], 77 + n as u64, DType::F32) * (1.0 / (n as f32).sqrt());
        let spd = &a.matmul(&t(&a)) + &(Tensor::eye(n, &cpu) * n as f32);
        let b = random(&[5, n, 3], 7, DType::F32);
        let (p, l, u) = a.lu();
        let want = [
            p.matmul(&l.matmul(&u)),
            a.det(),
            a.solve(&b).unwrap(),
            a.inverse().unwrap(),
            spd.cholesky(false).unwrap(),
        ];
        for dev in devices() {
            let (a, spd, b) = (a.to_device(&dev), spd.to_device(&dev), b.to_device(&dev));
            let (p, l, u) = a.lu();
            let got = [
                p.matmul(&l.matmul(&u)),
                a.det(),
                a.solve(&b).unwrap(),
                a.inverse().unwrap(),
                spd.cholesky(false).unwrap(),
            ];
            for (what, (g, w)) in ["plu", "det", "solve", "inverse", "cholesky"]
                .iter()
                .zip(got.iter().zip(&want))
            {
                let scale = largest(w).max(1.0);
                small(
                    &format!("{what} {n} on {}", dev.id()),
                    &(&g.to_device(&cpu) - w),
                    1e-4 * scale,
                );
            }
            small("plu = a", &(&p.matmul(&l.matmul(&u)) - &a), 1e-4);
        }
        // One singular matrix among good ones keeps the host's message.
        let mut v = a.to_vec();
        v[3 * n * n..4 * n * n].fill(0.0);
        for dev in devices() {
            let bad = Tensor::from_vec(v.clone(), &[5, n, n], &dev);
            let e = bad.solve(&b.to_device(&dev)).unwrap_err().to_string();
            assert!(e.contains("matrix 3 "), "{e}");
        }
    }
}

/// Batches of small matrices, which GPUs eliminate one per group: every order around the edges of
/// the kernel, permutations (whose pivots are far, and of either sign), equal candidates for a
/// pivot, determinants out of range halfway, several right sides, and matrices without a pivot.
#[test]
fn small_batches_with_awkward_pivots() {
    let cpu = Device::cpu();
    for n in [7, 8, 9, 31, 32, 33, 63, 64, 65] {
        let count = 6;
        let mut rng = Rng::new(n as u64);
        let mut moved = vec![0.0f32; count * n * n];
        let mut whole = vec![0.0f32; count * n * n];
        for (i, v) in moved.chunks_exact_mut(n * n).enumerate() {
            // Cycles of every length, by turns.
            (0..n).for_each(|r| v[r * n + (r + i) % n] = if r < i { -2.0 } else { 0.5 });
        }
        // Small whole numbers: pivots tie all the time.
        for (at, v) in whole.iter_mut().enumerate() {
            let near = (at / n % n) == at % n;
            *v = (rng.normal() * 1.5).round() + if near { 9.0 } else { 0.0 };
        }
        // Pivots of 1e20 and 1e-20: the product leaves `f32` halfway.
        let mut far = vec![0.0f32; count * n * n];
        for (at, v) in far.iter_mut().enumerate() {
            let (r, c) = (at / n % n, at % n);
            if r == c {
                *v = if r < n / 2 {
                    1e20
                } else if r < n / 2 * 2 {
                    1e-20
                } else {
                    3.0
                };
            }
        }
        for (what, v) in [("moved", &moved), ("whole", &whole), ("far", &far)] {
            let a = Tensor::from_vec(v.clone(), &[count, n, n], &cpu);
            for cols in [1, 5] {
                let b = random(&[count, n, cols], 3, DType::F32);
                let want = (a.det(), a.lu());
                for dev in devices() {
                    let what = format!("{what} {n} on {}", dev.id());
                    let (a, b) = (a.to_device(&dev), b.to_device(&dev));
                    // Some of these are nearly singular, so what tells a wrong solution from the
                    // rounding of a right one is what is left of `a x - b`.
                    let solves = |part: &str, x: &Tensor, b: &Tensor| {
                        let top = largest(&a) * largest(x);
                        let left = largest(&(&a.matmul(x) - b));
                        assert!(left <= 1e-6 * top, "{what} {part}: {left:e} of {top:e}");
                    };
                    let eye = eye_like(&a, n);
                    solves("solve", &a.solve(&b).unwrap(), &b);
                    for (g, w) in a.det().to_vec().iter().zip(want.0.to_vec()) {
                        let error = (g - w).abs();
                        assert!(
                            g == &w || error <= 1e-5 * w.abs(),
                            "{what} det: {g} not {w}"
                        );
                    }
                    solves("inverse", &a.inverse().unwrap(), &eye);
                    let (p, l, u) = a.lu();
                    assert_eq!(p.to_vec(), want.1.0.to_vec(), "{what} pivots");
                    let left = largest(&(&p.matmul(&l.matmul(&u)) - &a));
                    assert!(left <= 4e-6 * largest(&a), "{what} plu: {left:e}");
                    assert_eq!(largest(&l), 1.0, "{what} l");
                    // The gradient takes another way to the same values.
                    let x = a.requires_grad();
                    solves("tracked solve", &x.solve(&b).unwrap(), &b);
                    solves("tracked inverse", &x.inverse().unwrap(), &eye);
                }
            }
        }
        for dev in devices() {
            let mut v = whole.clone();
            (0..n).for_each(|r| v[4 * n * n + r * n + n - 1] = 0.0);
            let bad = Tensor::from_vec(v.clone(), &[count, n, n], &dev);
            for e in [bad.inverse(), bad.solve(&Tensor::ones(&[n, 1], &dev))] {
                let e = e.unwrap_err().to_string();
                assert!(e.contains("matrix 4 "), "{e}");
            }
            let d = bad.det().to_vec();
            assert!(d[4] == 0.0 && d[3] != 0.0, "{d:?}");
            v[4 * n * n + 1] = f32::NAN;
            let nan = Tensor::from_vec(v, &[count, n, n], &dev);
            let d = nan.det().to_vec();
            assert!(d[4].is_nan() && !d[5].is_nan(), "{d:?}");
            // Without a pivot there are factors all the same, and only a NaN spoils them.
            let what = format!("order {n} on {}", dev.id());
            let (p, l, u) = bad.lu();
            let left = largest(&(&p.matmul(&l.matmul(&u)) - &bad));
            assert!(left <= 4e-6 * largest(&bad), "{what}: {left:e}");
            let (_, _, u) = nan.lu();
            let sums = u.sum_axis(-1).sum_axis(-2).to_vec();
            assert!(sums[4].is_nan() && !sums[5].is_nan(), "{what}: {sums:?}");
            // An infinite pivot, determinants out of range at both ends, and one that is not normal.
            let mut v = vec![0.0f32; count * n * n];
            for (i, v) in v.chunks_exact_mut(n * n).enumerate() {
                (0..n).for_each(|r| v[r * (n + 1)] = [1.0, 1e9, 1e-9, 0.5, 1.0, 1.0][i]);
            }
            v[n + 1] = -f32::INFINITY;
            v[3 * n * n] = 1.5 * 2f32.powi(n as i32 - 131);
            v[4 * n * n] = f32::INFINITY;
            v[4 * n * n + n + 1] = 0.0;
            v[5 * n * n + 1] = 1.0;
            let d = Tensor::from_vec(v, &[count, n, n], &dev).det().to_vec();
            assert!(d[0] == f32::NEG_INFINITY && d[1] == f32::INFINITY && d[2] == 0.0, "{what}: {d:?}");
            // A shader may take numbers that are not normal for 0.
            let tiny = 1.5 * 2f32.powi(-130);
            assert!(d[3] == tiny || dev.id().starts_with("gpu") && d[3] == 0.0, "{what}: {d:?}");
            assert!(d[4].is_nan() && d[5] == 1.0, "{what}: {d:?}");
        }
    }
}

/// The digits of many small singular values. The two items that turn a pair of columns have to agree
/// on the angle: where they did not, one matrix in some hundreds lost two digits.
#[test]
fn small_batches_of_singular_values_keep_their_digits() {
    let cpu = Device::cpu();
    let sizes = [(8, 8), (32, 16), (13, 30), (32, 32)];
    for ((m, n), kind) in sizes.into_iter().flat_map(|s| (0..3).map(move |k| (s, k))) {
        let mut a = random(&[256, m, n], 43, DType::F32);
        // Close to a matrix without full rank, from nearly regular to a copy of another row and
        // column, and with a few that are empty in part or whole: these go to the host.
        if kind > 0 {
            let mut v = a.to_vec();
            for (i, v) in v.chunks_exact_mut(m * n).enumerate() {
                let far = if i % 9 == 8 { 0.0 } else { 10f32.powi(-3 - (i % 9) as i32) };
                (0..n).for_each(|c| v[n + c] = v[c] + far * v[n + c]);
                (0..m).for_each(|r| v[r * n + 1] = v[r * n] + far * v[r * n + 1]);
                match i {
                    _ if kind == 1 => {}
                    7 => v.fill(0.0),
                    100 => v[..n].fill(0.0),
                    255 => (0..m).for_each(|r| v[r * n + 3] = 0.0),
                    _ => {}
                }
            }
            a = Tensor::from_vec(v, &[256, m, n], &cpu);
        }
        for dev in devices() {
            let (u, s, vt) = a.to_device(&dev).svd();
            let [u, s, vt] = [u, s, vt].map(|x| x.to_device(&cpu));
            let what = |part: &str| format!("{part} {m}x{n} kind {kind} on {}", dev.id());
            let left = &(&u * &s.unsqueeze(-2)).matmul(&vt) - &a;
            small(&what("u s v^T"), &left, 1e-6 * largest(&s));
            let k = m.min(n);
            small(&what("u^T u"), &(&t(&u).matmul(&u) - &eye_like(&u, k)), 4e-6);
            small(&what("v^T v"), &(&vt.matmul(&t(&vt)) - &eye_like(&u, k)), 4e-6);
        }
    }
}

/// More small matrices than a GPU puts in one group, with the last group part full, more columns on
/// the right than one launch takes, and only the lower triangle of those for a Cholesky.
#[test]
fn small_batches_in_several_groups() {
    let cpu = Device::cpu();
    let count = 19;
    for n in [8, 13, 32, 34, 64] {
        let a = random(&[count, n, n], 500 + n as u64, DType::F32) * (0.5 / (n as f32).sqrt());
        let a = &a + &Tensor::eye(n, &cpu);
        let spd = &a.matmul(&t(&a)) + &(&Tensor::eye(n, &cpu) * 0.1);
        let mut lower = spd.to_vec();
        for (at, v) in lower.iter_mut().enumerate() {
            if at % n > at / n % n {
                *v = f32::NAN;
            }
        }
        let want = spd.cholesky(false).unwrap();
        for dev in devices() {
            let what = |part: &str| format!("{part} {n} on {}", dev.id());
            let half = Tensor::from_vec(lower.clone(), &[count, n, n], &dev);
            let l = half.cholesky(false).unwrap().to_device(&cpu);
            small(&what("cholesky"), &(&l - &want), 2e-5);
            assert_eq!(largest(&l.triu(1)), 0.0, "{}", what("above the diagonal"));
            // Matrix 17 is in the last group. Its last pivot is -1.
            let mut bad = lower.clone();
            bad[18 * n * n - 1] = -1.0;
            let bad = Tensor::from_vec(bad, &[count, n, n], &dev);
            let e = bad.cholesky(false).unwrap_err().to_string();
            assert!(e.contains("matrix 17 "), "{e}");
            let x = a.to_device(&dev);
            for cols in [1, 32, 33, 70] {
                let b = random(&[count, n, cols], 9, DType::F32).to_device(&dev);
                let left = &x.matmul(&x.solve(&b).unwrap()) - &b;
                small(&what("solve"), &left, 4e-5);
            }
            let left = &x.matmul(&x.inverse().unwrap()) - &eye_like(&x, n);
            small(&what("inverse"), &left, 2e-5);
            let (p, l, u) = x.lu();
            small(&what("plu"), &(&p.matmul(&l.matmul(&u)) - &x), 2e-6);
            for (g, w) in x.det().to_vec().iter().zip(a.det().to_vec()) {
                assert!((g / w - 1.0).abs() < 2e-5, "{}: {g} not {w}", what("det"));
            }
        }
    }
}

/// The CPU makes the three parts of a batch in one pass: the same bits as matrix by matrix, also for
/// those that are not square, a column of zeros, and NaN.
#[test]
fn lu_of_a_batch_on_the_cpu_is_that_of_each_matrix() {
    let bits = |x: &Tensor| x.to_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (m, n) in [(1, 1), (5, 5), (9, 4), (4, 9), (1, 7), (7, 1), (33, 33), (70, 41), (41, 70)] {
        let (count, size) = (6, m * n);
        let mut data = random(&[count, m, n], 5 + size as u64, DType::F32).to_vec();
        // Every matrix but these two is regular.
        (0..m).for_each(|row| data[2 * size + row * n + n / 2] = 0.0);
        data[4 * size + size / 2] = f32::NAN;
        let x = Tensor::from_vec(data, &[2, 3, m, n], &Device::cpu());
        let (p, l, u) = x.lu();
        let k = m.min(n);
        assert_eq!(p.shape(), [2, 3, m, m]);
        assert_eq!(l.shape(), [2, 3, m, k]);
        assert_eq!(u.shape(), [2, 3, k, n]);
        for i in 0..count {
            let one = |x: &Tensor| x.narrow(0, i / 3, 1).narrow(1, i % 3, 1);
            let (p1, l1, u1) = one(&x).lu();
            for (what, all, alone) in [("p", &p, p1), ("l", &l, l1), ("u", &u, u1)] {
                assert_eq!(bits(&one(all)), bits(&alone), "{what} {m}x{n}, matrix {i}");
            }
        }
    }
}

/// Batches of small matrices, which CUDA leaves to cuSOLVER: every shape around its limits, and
/// batches with a matrix that it must not get, because its vectors would not be orthogonal.
#[test]
fn small_batches_of_singular_values() {
    let cpu = Device::cpu();
    for (m, n) in [
        (2, 2),
        (5, 3),
        (3, 5),
        (17, 32),
        (32, 17),
        (32, 32),
        (33, 33),
        (1, 4),
    ] {
        let count = 9;
        let good = random(&[count, m, n], 41, DType::F32);
        let with = |f: &dyn Fn(usize, usize, f32) -> f32| {
            let mut v = good.to_vec();
            for (at, v) in v[3 * m * n..4 * m * n].iter_mut().enumerate() {
                *v = f(at / n, at % n, *v);
            }
            Tensor::from_vec(v, &[count, m, n], &cpu)
        };
        let cases = [
            ("random", good.clone()),
            ("large", &good * 1e15),
            ("tiny", &good * 1e-15),
            ("zeros", with(&|_, _, _| 0.0)),
            ("ones", with(&|_, _, _| 1.0)),
            ("identity", with(&|r, c, _| (r == c) as u32 as f32)),
            (
                "empty column",
                with(&|_, c, v| if c == 0 { 0.0 } else { v }),
            ),
            ("graded", with(&|r, c, v| v * 10f32.powi(-((r + c) as i32)))),
        ];
        for dev in devices() {
            for (name, a) in &cases {
                let what = format!("{name} {m}x{n} on {}", dev.id());
                let want = a.svd().1;
                let (u, s, vt) = a.to_device(&dev).svd();
                let (u, s, vt) = (u.to_device(&cpu), s.to_device(&cpu), vt.to_device(&cpu));
                let k = m.min(n);
                let top = largest(&want);
                // As in the other tests of `f32`: GPUs rotate in that type.
                let tol = 1.2e-7 * 60.0 * (m.max(n) as f64).sqrt();
                small(&what, &(&s - &want), tol * top);
                small(
                    &what,
                    &(&(&u * &s.unsqueeze(-2)).matmul(&vt) - a),
                    tol * top,
                );
                small(&what, &(&t(&u).matmul(&u) - &eye_like(&u, k)), tol);
                small(&what, &(&vt.matmul(&t(&vt)) - &eye_like(&u, k)), tol);
            }
            let nan = with(&|_, _, _| f32::NAN).to_device(&dev).svd().1.to_vec();
            let k = m.min(n);
            assert!(nan[3 * k..4 * k].iter().all(|v| v.is_nan()));
            assert!(nan[..3 * k].iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn pivoted_odd_systems() {
    for dev in devices() {
        let n = 129;
        let eye = Tensor::eye(n, &dev);
        let mut order: Vec<_> = (0..n as u32).collect();
        order.swap(0, n - 1);
        let perm = eye.index_select(0, &order);
        let x = perm.requires_grad();
        let (p, l, u) = x.lu();
        assert_eq!(p.matmul(&l.matmul(&u)).to_vec(), perm.to_vec());
        let det = x.det();
        assert_eq!(det.item(), -1.0);
        assert_eq!(
            det.backward().get(&x).unwrap().to_vec(),
            perm.neg().to_vec()
        );
        let rhs = random(&[n, 7], 10, DType::F32)
            .to_device(&dev)
            .requires_grad();
        let y = x.solve(&rhs).unwrap();
        assert_eq!(y.to_vec(), rhs.index_select(0, &order).to_vec());
        assert_eq!(
            y.sum().backward().get(&rhs).unwrap().to_vec(),
            vec![1.; n * 7]
        );
        assert_eq!(x.inverse().unwrap().to_vec(), perm.to_vec());
        assert!(Tensor::zeros(&[n, n], &dev).solve(&rhs).is_err());
    }
}

#[test]
fn cholesky_large_uses_only_its_triangle() {
    for dev in devices() {
        let n = 129;
        let a = random(&[n, n], 123, DType::F32).to_device(&dev);
        let spd = &a.matmul(&t(&a)) + &(Tensor::eye(n, &dev) * n as f32);
        let mut data = spd.to_vec();
        for (i, row) in data.chunks_exact_mut(n).enumerate() {
            row[i + 1..].fill(f32::NAN);
        }
        let x = Tensor::from_vec(data.clone(), &[n, n], &dev).requires_grad();
        let l = x.cholesky(false).unwrap();
        small("LLt", &(&l.matmul(&t(&l)) - &spd), 3e-4);
        assert!(
            l.sum()
                .backward()
                .get(&x)
                .unwrap()
                .to_vec()
                .iter()
                .all(|v| v.is_finite())
        );
        assert_eq!(x.tril(0).to_vec(), spd.tril(0).to_vec());
        for bad in [0., -1., f32::INFINITY, f32::NAN] {
            data[0] = bad;
            assert!(
                Tensor::from_vec(data.clone(), &[n, n], &dev)
                    .cholesky(false)
                    .is_err()
            );
        }
    }
}

#[test]
fn cholesky_batches_at_tile_edge() {
    for dev in devices() {
        for n in [31, 64, 65] {
            let a = random(&[7, n, n], 91, DType::F32).to_device(&dev);
            let spd = &a.matmul(&t(&a)) + &(Tensor::eye(n, &dev) * n as f32);
            let l = spd.cholesky(false).unwrap();
            small("batched LLt", &(&l.matmul(&t(&l)) - &spd), 2e-4);
            assert_eq!(l.triu(1).to_vec(), vec![0.; l.len()]);
        }
        for bad in [0., -1., f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut values = Tensor::eye(33, &dev).expand(&[3, 33, 33]).to_vec();
            *values.last_mut().unwrap() = bad;
            let a = Tensor::from_vec(values, &[3, 33, 33], &dev);
            let err = a.cholesky(false).unwrap_err().to_string();
            assert!(
                err.contains("matrix 2 ") && err.contains("33 rows"),
                "{err}"
            );
        }
    }
}

#[test]
fn inverse_batches_and_gradient() {
    for dev in devices() {
        // Batch equal to order: the identity must not be interpreted as a batch of vectors.
        let eye = Tensor::eye(3, &dev).expand(&[3, 3, 3]);
        let x = (&eye * 2.0).requires_grad();
        let y = x.inverse().unwrap();
        assert_eq!(y.shape(), x.shape());
        assert_eq!(y.to_vec(), (&eye * 0.5).to_vec());
        assert_eq!(y.sum().backward().get(&x).unwrap().to_vec(), [-0.25; 27]);
        assert!(Tensor::zeros(&[3, 3], &dev).inverse().is_err());
        for shape in [[2, 0, 0], [0, 3, 3]] {
            assert_eq!(
                Tensor::zeros(&shape, &dev).inverse().unwrap().shape(),
                shape
            );
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let a = Tensor::from_vec(vec![1., bad, 0., 1.], &[2, 2], &dev);
            assert!(!a.inverse().unwrap().to_vec()[1].is_finite());
        }
    }
}

#[test]
fn matrices_that_do_not_qualify_are_errors() {
    for dev in devices() {
        let a = |v: &[f32]| Tensor::from_vec(v.to_vec(), &[2, 2], &dev);
        let singular = a(&[1.0, 2.0, 2.0, 4.0]);
        let b = Tensor::ones(&[2], &dev);
        for (what, r) in [
            ("solve", singular.solve(&b)),
            ("cholesky", singular.cholesky(false)),
            ("cholesky", a(&[1.0, 2.0, 2.0, 1.0]).cholesky(true)),
            ("cholesky", a(&[f32::NAN, 0.0, 0.0, 1.0]).cholesky(false)),
        ] {
            assert!(
                matches!(&r, Err(Error::Numeric(m)) if m.contains(what)),
                "{r:?}"
            );
        }
        // One bad matrix among good ones, named by its number.
        let eye = Tensor::eye(2, &dev);
        let many = Tensor::stack(&[&eye, &eye, &singular], 0);
        let e = many
            .solve(&Tensor::ones(&[2, 1], &dev))
            .unwrap_err()
            .to_string();
        assert!(e.contains("matrix 2 "), "{e}");
        assert_eq!(singular.det().item(), 0.0);
        assert_eq!(many.det().to_vec(), [1.0, 1.0, 0.0]);
    }
}

#[test]
fn only_one_triangle_is_read() {
    let dev = Device::cpu();
    let lower = Tensor::from_vec(vec![4.0, f32::NAN, 2.0, 5.0], &[2, 2], &dev);
    assert_eq!(
        lower.cholesky(false).unwrap().to_vec(),
        [2.0, 0.0, 1.0, 2.0]
    );
    assert_eq!(
        t(&lower).cholesky(true).unwrap().to_vec(),
        [2.0, 1.0, 0.0, 2.0]
    );
}

#[test]
fn empty_and_other_types() {
    for dev in devices() {
        let none = Tensor::zeros(&[2, 0, 0], &dev);
        assert_eq!(none.det().to_vec(), [1.0, 1.0]);
        assert_eq!(none.lu().0.shape(), [2, 0, 0]);
        assert_eq!(none.svd().1.shape(), [2, 0]);
        assert_eq!(
            Tensor::zeros(&[0, 3, 3], &dev)
                .cholesky(false)
                .unwrap()
                .shape(),
            [0, 3, 3]
        );
        assert_eq!(
            Tensor::zeros(&[3, 0], &dev).qr(false).0.to_vec(),
            Tensor::eye(3, &dev).to_vec()
        );

        let a = Tensor::from_vec(vec![4.0, 2.0, 2.0, 5.0], &[2, 2], &dev);
        for ty in [DType::F16, DType::BF16] {
            let h = a.to_dtype(ty);
            assert_eq!(h.cholesky(false).unwrap().dtype(), ty);
            assert_eq!(h.det().dtype(), ty);
            assert_eq!(h.det().item(), 16.0);
            assert_eq!(h.solve(&h).unwrap().to_vec(), [1.0, 0.0, 0.0, 1.0]);
        }
        let i = Tensor::from_i32(vec![1, 2, 3, 4], &[2, 2], &dev);
        assert!((i.det().item() + 2.0).abs() < 1e-6);
        // Whole numbers that `f32` cannot hold.
        let big = Tensor::from_i32(vec![16_777_217, 1, 0, 1], &[2, 2], &dev);
        let v = Tensor::from_i32(vec![1, 2], &[2], &dev);
        assert_eq!(big.matvec(&v).to_vec_i32(), [16_777_219, 2]);
        assert_eq!(big.trace().to_vec_i32(), [16_777_218]);
        assert_eq!(v.outer(&v, 0).to_vec_i32(), [1, 2, 2, 4]);
        assert_eq!(big.vector_norm(1.0, &[1]).to_vec_i32(), [16_777_218, 1]);
        assert_eq!(big.vector_norm(0.0, &[0]).to_vec_i32(), [1, 2]);
    }
}

/// Orders from which GPUs without a vendor library do Cholesky by blocks, on both kinds of card, with
/// a partial last block, and what must go back to the host: a bad pivot in the last block, and NaN.
#[test]
fn cholesky_by_blocks() {
    let cpu = Device::cpu();
    for n in [191, 1024, 1061, 2049] {
        let a = random(&[n, 64], 300 + n as u64, DType::F32);
        // Not a multiple of the identity plus little: columns of every block depend on all before.
        let spd = &a.matmul(&t(&a)) + &(&Tensor::eye(n, &cpu) * 8.0);
        let want = spd.cholesky(false).unwrap();
        for dev in devices() {
            let what = format!("cholesky {n} on {}", dev.id());
            // Nobody may read the triangle above the diagonal.
            let above = Tensor::full(f32::NAN, &[n, n], &cpu).triu(1);
            let input = &spd.tril(0) + &above.keep(&Tensor::triu_mask(n, n, 1, &cpu));
            let l = input.to_device(&dev).cholesky(false).unwrap();
            assert_eq!(largest(&l.triu(1)), 0.0, "{what}");
            let l = l.to_device(&cpu);
            small(&what, &(&l - &want), 2e-5 * largest(&want));
            small(&what, &(&l.matmul(&t(&l)) - &spd), 4e-6 * largest(&spd));
            for bad in [-1.0, f32::NAN] {
                let mut v = spd.to_vec();
                v[n * n - 1] = bad;
                let e = Tensor::from_vec(v, &[n, n], &dev).cholesky(false);
                assert!(e.is_err(), "{what} with {bad}");
            }
        }
    }
}

/// QR of one large matrix on every device: the signs of LAPACK, part full last blocks and panels, a
/// column of zeros, values whose squares leave `f32`, and NaN.
#[test]
fn large_orthogonal_factors() {
    let cpu = Device::cpu();
    for n in [128, 150, 191, 257, 1030, 2049] {
        let a = random(&[n, n], 700 + n as u64, DType::F32);
        let zero = {
            let mut v = a.to_vec();
            (0..n).for_each(|r| v[r * n + 70] = 0.0);
            Tensor::from_vec(v, &[n, n], &cpu)
        };
        for dev in devices() {
            for (name, a) in [("random", a.clone()), ("zeros", zero.clone()), ("large", &a * 1e25), ("tiny", &a * 1e-25)] {
                if n > 1030 && name != "random" {
                    continue;
                }
                let what = |part: &str| format!("{part} of {name} {n} on {}", dev.id());
                let (q, r) = a.to_device(&dev).qr(true);
                let (q, r) = (q.to_device(&cpu), r.to_device(&cpu));
                let top = largest(&a);
                let tol = 1.2e-7 * 60.0 * (n as f64).sqrt();
                small(&what("q r"), &(&q.matmul(&r) - &a), tol * top);
                small(&what("q^T q"), &(&t(&q).matmul(&q) - &Tensor::eye(n, &cpu)), tol);
                assert_eq!(largest(&r.tril(-1)), 0.0, "{}", what("below r"));
                if name == "random" {
                    let signs = |x: &Tensor| -> Vec<bool> { x.diagonal().to_vec().iter().map(|d| *d < 0.0).collect() };
                    assert_eq!(signs(&r), signs(&a.qr(true).1), "{}", what("signs"));
                }
            }
            let mut v = a.to_vec();
            v[n + 3] = f32::NAN;
            let (_, r) = Tensor::from_vec(v, &[n, n], &dev).qr(true);
            assert!(r.to_vec()[n * n - 1].is_nan());
        }
    }
}

/// Orders from which GPUs without a vendor library leave the products of an LU to the device, with a
/// partial last panel, pivots that are far away, and matrices without an inverse.
#[test]
fn lu_with_products_on_the_device() {
    let cpu = Device::cpu();
    for n in [1061, 2049, 4099] {
        // Near the identity, so that the determinant is in range, and then with its rows moved.
        let near =
            &Tensor::eye(n, &cpu) + &(random(&[n, n], 61, DType::F32) * (0.3 / (n as f32).sqrt()));
        let rows: Vec<u32> = (0..n).map(|i| ((i * 7 + 3) % n) as u32).collect();
        let a = near.index_select(0, &rows);
        let b = random(&[n, 3], 62, DType::F32);
        let det = a.det().item();
        assert!(det.is_finite() && det != 0.0);
        for dev in devices() {
            let what = |part: &str| format!("{part} {n} on {}", dev.id());
            let (x, b) = (a.to_device(&dev), b.to_device(&dev));
            let got = x.det().item();
            assert!(
                (got / det - 1.0).abs() < 1e-3,
                "{}: {got} not {det}",
                what("det")
            );
            // In f64, so that it is the error of the solution and not that of this product.
            let wide = |x: &Tensor| x.to_device(&cpu).to_dtype(DType::F64);
            let left = &wide(&x).matmul(&wide(&x.solve(&b).unwrap())) - &wide(&b);
            // The largest order has more to add up: cuSOLVER itself is off by 2.1e-5 there.
            small(&what("solve"), &left, if n > 4096 { 4e-5 } else { 2e-5 });
            // The largest one is there for its tall panels, and an inverse takes too much memory.
            if n > 4096 {
                continue;
            }
            let left = &x.matmul(&x.inverse().unwrap()) - &Tensor::eye(n, &dev);
            small(&what("inverse"), &left, 2e-5);
            for value in [0.0, f32::NAN] {
                let mut v = a.to_vec();
                (0..n).for_each(|r| v[r * n + n - 5] = value);
                let bad = Tensor::from_vec(v, &[n, n], &dev);
                let d = bad.det().item();
                if value == 0.0 {
                    assert_eq!(d, 0.0, "{}", what("det"));
                    assert!(bad.solve(&b).is_err() && bad.inverse().is_err());
                } else {
                    assert!(d.is_nan(), "{}: {d}", what("det"));
                }
            }
        }
    }
}

/// One large matrix on every device: sizes that leave a partial last panel, a pivot that must come from a later block, NaN and singular matrices.
#[test]
fn large_factorizations_match_the_cpu() {
    let cpu = Device::cpu();
    for n in [128, 130, 193, 257] {
        let a = random(&[n, n], 300 + n as u64, DType::F32) * (1.0 / (n as f32).sqrt());
        let spd = &a.matmul(&t(&a)) + &Tensor::eye(n, &cpu);
        let b = random(&[n, 3], 5, DType::F32);
        let want = [
            a.det(),
            a.solve(&b).unwrap(),
            a.inverse().unwrap(),
            spd.cholesky(false).unwrap(),
        ];
        for dev in devices() {
            let (a, spd, b) = (a.to_device(&dev), spd.to_device(&dev), b.to_device(&dev));
            let (p, l, u) = a.lu();
            let id = dev.id();
            small(
                &format!("plu {n} on {id}"),
                &(&p.matmul(&l.matmul(&u)) - &a),
                2e-5,
            );
            assert_eq!(largest(&l), 1.0, "pivots {n} on {id}");
            small(&format!("above l {n} on {id}"), &l.triu(1), 0.0);
            small(&format!("below u {n} on {id}"), &u.tril(-1), 0.0);
            let got = [
                a.det(),
                a.solve(&b).unwrap(),
                a.inverse().unwrap(),
                spd.cholesky(false).unwrap(),
            ];
            for (what, (g, w)) in ["det", "solve", "inverse", "cholesky"]
                .iter()
                .zip(got.iter().zip(&want))
            {
                let scale = largest(w).max(1.0);
                small(
                    &format!("{what} {n} on {id}"),
                    &(&g.to_device(&cpu) - w),
                    2e-4 * scale,
                );
            }
            let l = spd.cholesky(false).unwrap();
            assert_eq!(l.triu(1).to_vec(), vec![0.; n * n]);
        }
    }
    let n = 150;
    for dev in devices() {
        // Column 0 is 0 down to the last row, so the first pivot crosses every block.
        let mut v = random(&[n, n], 9, DType::F32).to_vec();
        (0..n - 1).for_each(|i| v[i * n] = 0.0);
        v[(n - 1) * n] = 3.0;
        let a = Tensor::from_vec(v.clone(), &[n, n], &dev);
        let (p, l, u) = a.lu();
        small("far pivot", &(&p.matmul(&l.matmul(&u)) - &a), 2e-5);
        // A zero column below the first block: a zero pivot that skips its step.
        let mut z = v.clone();
        (0..n).for_each(|i| z[i * n + 70] = 0.0);
        let rhs = Tensor::ones(&[n, 1], &dev);
        let bad = Tensor::from_vec(z, &[n, n], &dev);
        assert_eq!(bad.det().item(), 0.0, "det on {}", dev.id());
        assert!(bad.solve(&rhs).is_err(), "solve on {}", dev.id());
        let (p, l, u) = bad.lu();
        small("zero column", &(&p.matmul(&l.matmul(&u)) - &bad), 2e-5);
        let zeros = Tensor::zeros(&[n, n], &dev);
        assert!(zeros.solve(&rhs).is_err() && zeros.inverse().is_err());
        assert_eq!(zeros.det().item(), 0.0);
        // NaN anywhere spreads; it never panics or hangs.
        v[5 * n + 70] = f32::NAN;
        let nan = Tensor::from_vec(v, &[n, n], &dev);
        assert!(nan.det().item().is_nan(), "NaN det on {}", dev.id());
        assert!(nan.lu().2.to_vec().iter().any(|v| v.is_nan()));
        let inf = &Tensor::eye(n, &dev) * f32::INFINITY;
        assert!(inf.cholesky(false).is_err());
    }
}

/// Sizes that go through a bidiagonal matrix in their own type, with values that are far apart,
/// equal, in groups, or 0: the halves then have poles that vanish or coincide.
#[test]
fn singular_values_in_halves() {
    let cpu = Device::cpu();
    for (dtype, eps) in [(DType::F32, 1.2e-7), (DType::F64, 2.2e-16)] {
        for n in [257, 290] {
            let q = random(&[n, n], 31, dtype).qr(true).0;
            let p = random(&[n, n], 32, dtype).qr(true).0;
            let with = |f: &dyn Fn(usize) -> f64| {
                let s = Tensor::from_f64((0..n).map(f).collect(), &[n], &cpu).to_dtype(dtype);
                (&q * &s).matmul(&p)
            };
            let bidiagonal = |d: f64, e: f64| {
                let at = |i: usize| match (i % n).wrapping_sub(i / n) {
                    0 => d,
                    1 => e,
                    _ => 0.0,
                };
                Tensor::from_f64((0..n * n).map(at).collect(), &[n, n], &cpu).to_dtype(dtype)
            };
            let cases = [
                ("random", random(&[n, n], 33, dtype)),
                ("orthogonal", q.clone()),
                ("negated", q.neg()),
                ("identity", eye_like(&q, n)),
                ("steps", with(&|i| (i / 40) as f64)),
                ("graded", with(&|i| 10f64.powi(-(i as i32) / 16))),
                ("rank 7", with(&|i| (i < 7) as usize as f64)),
                ("one", with(&|i| (i == 0) as usize as f64)),
                ("ones", Tensor::ones(&[n, n], &cpu).to_dtype(dtype)),
                ("bidiagonal", bidiagonal(1.0, 1.0)),
                ("shift", bidiagonal(0.0, 1.0)),
                ("nearly diagonal", bidiagonal(-1.0, eps)),
                ("tall", random(&[n + 60, n], 34, dtype)),
                ("wide", random(&[n, n + 9], 35, dtype)),
            ];
            for (name, a) in &cases {
                let what = format!("{name} {n} {dtype:?}");
                let (u, s, vt) = a.svd();
                let top = s.to_vec_f64()[0].max(1.0);
                // The rounding errors of a sum of equal terms do not cancel.
                let tol = eps
                    * if *name == "ones" {
                        2.0 * n as f64
                    } else {
                        60.0
                    };
                small(&what, &(&(&u * &s).matmul(&vt) - a), tol * top);
                small(&what, &(&t(&u).matmul(&u) - &eye_like(&u, n)), tol);
                small(&what, &(&vt.matmul(&t(&vt)) - &eye_like(&u, n)), tol);
                let s = s.to_vec_f64();
                assert!(
                    s.windows(2).all(|w| w[0] >= w[1]) && s[n - 1] >= 0.0,
                    "{what}"
                );
            }
        }
    }
    for bad in [f32::NAN, f32::INFINITY] {
        let mut v = random(&[300, 300], 36, DType::F32).to_vec();
        v[300 * 170 + 5] = bad;
        let a = Tensor::from_vec(v, &[300, 300], &cpu);
        assert!(a.svd().1.to_vec().iter().all(|v| v.is_nan()));
        assert!(a.qr(true).1.to_vec().iter().any(|v| v.is_nan()));
    }
}

/// The one-pass `cross` against the composition, which a tracked tensor still takes, over the
/// first, a middle and the last axis, with NaN and infinity.
#[test]
fn cross_in_one_pass_matches_the_composition() {
    let cpu = Device::cpu();
    for (shape, axis) in [
        (vec![5, 3], 1),
        (vec![2, 3, 4], 1),
        (vec![3, 7], 0),
        (vec![1000, 3], -1),
        // Long enough for several threads, and the last one for writes around the caches.
        (vec![5, 3, 2111], 1),
        (vec![3, 70001], 0),
        (vec![1_100_001, 3], 1),
    ] {
        let mut a = random(&shape, 21, DType::F32).to_vec();
        let b = random(&shape, 22, DType::F32);
        a[0] = f32::NAN;
        a[2] = f32::INFINITY;
        let a = Tensor::from_vec(a, &shape, &cpu);
        let want = a.requires_grad().cross(&b, axis);
        for dev in devices() {
            let got = a.to_device(&dev).cross(&b.to_device(&dev), axis);
            assert_eq!(got.shape(), &shape[..]);
            for (g, w) in got.to_vec().iter().zip(want.to_vec()) {
                assert!(
                    g == &w
                        || (g.is_nan() && w.is_nan())
                        || (g - w).abs() <= 1e-6 * w.abs().max(1.0),
                    "{shape:?} on {}: {g} against {w}",
                    dev.id()
                );
            }
        }
    }
}

/// A product of 200 pivots leaves the range of the type halfway, and the determinant does not.
#[test]
fn determinants_do_not_overflow_on_the_way() {
    let n = 200;
    let v: Vec<f32> = (0..n * n)
        .map(|i| match i / n == i % n {
            true if i / n < n / 2 => 1e30,
            true => 1e-30,
            false => 0.0,
        })
        .collect();
    let a = Tensor::from_vec(v, &[n, n], &Device::cpu());
    let d = a.det().item();
    assert!((d - 1.0).abs() < 1e-4, "{d}");
    assert_eq!((&a * 2.0).det().item(), f32::INFINITY);
}
