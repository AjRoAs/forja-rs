//! Layer norm, group norm, RMS norm and softmax of `F32`, and of `F16` and `BF16` without leaving the type,
//! against plain loops in `f64` rounded once.

#[cfg(not(target_arch = "wasm32"))]
use forja::Status;
use forja::nn::{LayerNorm, Module, layer_norm_scaled};
use forja::{DType, Device, Rng, Tensor, no_grad};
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

/// Teams of every size, rows that an item keeps and longer ones, lengths that are no multiple of 8
/// or 4 (which take the way through `F32`), and one row.
const SHAPES: &[[usize; 2]] =
    &[[5, 8], [70, 64], [3, 256], [9, 264], [130, 1024], [2, 4104], [1, 20_000], [4, 12], [6, 30], [3, 7]];
const TYPES: [DType; 3] = [DType::F16, DType::BF16, DType::F32];

fn wide(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32).to_vec()
}

/// `got` against `want` rounded to its type: at most the neighbouring value.
fn check(what: &str, got: &Tensor, want: Vec<f64>, ty: DType) {
    assert_eq!(got.dtype(), ty, "{what}");
    let got = wide(got);
    assert_eq!(got.len(), want.len(), "{what}");
    let (unit, least) = match ty {
        DType::F16 => (1.0 / 1024.0, 6e-8),
        DType::BF16 => (1.0 / 128.0, 1e-37),
        _ => (2e-6, 1e-37),
    };
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        // Terms near 0 may cancel, and then the error is that of the terms, in `f32`.
        let near = w.is_finite() && (g as f64 - w).abs() <= 1.01 * unit * w.abs() + least + 2e-6;
        assert!(near || g as f64 == w || g.is_nan() && w.is_nan(), "{what}: value {i} is {g}, not {w}");
    }
}

fn normalized(l: &[f64], rms: bool, eps: f64) -> Vec<f64> {
    let n = l.len() as f64;
    let mean = if rms { 0.0 } else { l.iter().sum::<f64>() / n };
    let var = l.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    l.iter().map(|v| (v - mean) / (var + eps).sqrt()).collect()
}
fn log_softmax(l: &[f64]) -> Vec<f64> {
    let m = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum = l.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    l.iter().map(|v| v - m - sum).collect()
}

#[test]
fn rows_match_f64() {
    for dev in devices() {
        for ty in TYPES {
            for &[rows, n] in SHAPES {
                let make = |seed: u64, shape: &[usize]| {
                    Tensor::randn(shape, &mut Rng::new(seed), &Device::cpu()).to_dtype(ty)
                };
                let x = (&(&make(1, &[rows, n]) * 3.0) + 1.0).to_dtype(ty);
                let (w, b) = (make(2, &[n]), make(3, &[n]));
                let lines: Vec<Vec<f64>> =
                    wide(&x).chunks(n).map(|l| l.iter().map(|&v| v as f64).collect()).collect();
                let (vw, vb) = (wide(&w), wide(&b));
                let [x, w, b] = [x, w, b].map(|t| t.to_device(&dev));
                let what = |name: &str| format!("{name} of {ty:?} [{rows}, {n}] on {dev:?}");
                let each = |f: &dyn Fn(&[f64]) -> Vec<f64>| -> Vec<f64> { lines.iter().flat_map(|l| f(l)).collect() };
                let place = |e: usize| (vw[e] as f64, vb[e] as f64);
                let layer = |l: &[f64]| -> Vec<f64> {
                    let y = normalized(l, false, 1e-5).into_iter().enumerate();
                    y.map(|(e, v)| v * place(e).0 + place(e).1).collect()
                };
                let scaled = |l: &[f64]| -> Vec<f64> {
                    let y = normalized(l, false, 1e-5).into_iter().enumerate();
                    y.map(|(e, v)| v * place(e).0).collect()
                };
                let rms = |l: &[f64]| -> Vec<f64> {
                    let y = normalized(l, true, 1e-6).into_iter().enumerate();
                    y.map(|(e, v)| v * place(e).0).collect()
                };
                check(&what("layer norm"), &layer_norm_scaled(&x, 1e-5, &w, Some(&b)), each(&layer), ty);
                check(&what("scaled layer norm"), &layer_norm_scaled(&x, 1e-5, &w, None), each(&scaled), ty);
                check(&what("RMS norm"), &x.rms_norm(&w, 1e-6), each(&rms), ty);
                let soft = |l: &[f64]| -> Vec<f64> { log_softmax(l).into_iter().map(f64::exp).collect() };
                check(&what("softmax"), &x.softmax(-1), each(&soft), ty);
                check(&what("log softmax"), &x.log_softmax(-1), each(&log_softmax), ty);
                let unit = |l: &[f64]| -> Vec<f64> {
                    let size = l.iter().map(|v| v * v).sum::<f64>().sqrt();
                    l.iter().map(|v| v / size.max(1e-12)).collect()
                };
                check(&what("unit"), &x.vector_normalize(2.0, -1, 1e-12), each(&unit), ty);
                // The layer keeps its weights in `F32`.
                let layer = LayerNorm::new(n, &dev);
                let y = no_grad(|| layer.forward(&x));
                check(&what("LayerNorm"), &y, each(&|l| normalized(l, false, 1e-5)), ty);
            }
        }
    }
}

/// Groups too long for one reading by a team, whose moments come from another launch, few and many, and
/// with a mean far larger than the distances to it.
#[test]
fn long_groups_match_f64() {
    for dev in devices() {
        for &[n, groups, c, inner] in &[[1usize, 1, 2, 50_000], [2, 2, 6, 7001], [3, 32, 64, 5000], [1, 4, 4, 9973]] {
            for far in [0.0, 100.0] {
                let make = |seed: u64, shape: &[usize]| Tensor::randn(shape, &mut Rng::new(seed), &Device::cpu());
                let x = &(&make(1, &[n, c, inner]) * 3.0) + far;
                let (w, b) = (make(2, &[c]), make(3, &[c]));
                let (vw, vb) = (w.to_vec(), b.to_vec());
                let per = c / groups * inner;
                let mut want: Vec<f64> = Vec::new();
                for l in x.to_vec().chunks(per) {
                    let l: Vec<f64> = l.iter().map(|&v| v as f64).collect();
                    want.extend(normalized(&l, false, 1e-5));
                }
                for (e, v) in want.iter_mut().enumerate() {
                    *v = *v * vw[e / inner % c] as f64 + vb[e / inner % c] as f64;
                }
                let [x, w, b] = [x, w, b].map(|t| t.to_device(&dev));
                let got = forja::nn::group_norm_scaled(&x, groups, 1e-5, &w, &b).to_vec();
                // Rounding 100 to `F32` already moves a distance of 3 by 1e-6 of itself.
                let least = if far > 0.0 { 2e-5 } else { 4e-6 };
                for (i, (&g, &v)) in got.iter().zip(&want).enumerate() {
                    assert!((g as f64 - v).abs() <= least * (1.0 + v.abs()), "[{n}, {c}, {inner}] {far} on {dev:?}: value {i} is {g}, not {v}");
                }
            }
        }
    }
}

/// Squares that overflow in `F16`, values far below the largest, minus infinity, and NaN, which
/// stays in its row.
#[test]
fn extremes_of_narrow_types() {
    for dev in devices() {
        for ty in TYPES {
            let n = 64;
            let mut x: Vec<f32> = (0..3 * n).map(|i| (i % n) as f32 * 1000.0).collect();
            x[n..2 * n].fill(-1.0);
            x[n + 5] = f32::NEG_INFINITY;
            x[2 * n + 7] = f32::NAN;
            let t = Tensor::from_vec(x, &[3, n], &Device::cpu()).to_dtype(ty);
            let lines: Vec<Vec<f64>> = wide(&t).chunks(n).map(|l| l.iter().map(|&v| v as f64).collect()).collect();
            let t = t.to_device(&dev);
            let one = Tensor::ones(&[n], &dev).to_dtype(ty);
            let row = |y: &Tensor, k: usize| y.narrow(0, k, 1);
            let what = |name: &str| format!("{name} of {ty:?} on {dev:?}");
            let y = layer_norm_scaled(&t, 1e-5, &one, None);
            check(&what("large layer norm"), &row(&y, 0), normalized(&lines[0], false, 1e-5), ty);
            assert!(wide(&row(&y, 2)).iter().all(|v| v.is_nan()), "{}", what("NaN in layer norm"));
            let y = t.rms_norm(&one, 1e-6);
            check(&what("large RMS norm"), &row(&y, 0), normalized(&lines[0], true, 1e-6), ty);
            // Rows shorter than the limit are divided by it, and one of zeros stays.
            let small = (&(&t.to_dtype(DType::F32).narrow(0, 0, 1) * 0.0) + 0.25).to_dtype(ty);
            check(&what("short unit"), &small.vector_normalize(2.0, -1, 8.0), vec![0.25 / 8.0; n], ty);
            check(&what("zero unit"), &(&small * 0.0).vector_normalize(2.0, -1, 1e-3), vec![0.0; n], ty);
            assert!(wide(&row(&t.vector_normalize(2.0, -1, 1e-3), 2)).iter().all(|v| v.is_nan()), "{}", what("NaN in unit"));
            let y = t.softmax(-1);
            let soft = |l: &[f64]| -> Vec<f64> { log_softmax(l).into_iter().map(f64::exp).collect() };
            check(&what("softmax far apart"), &row(&y, 0), soft(&lines[0]), ty);
            check(&what("softmax with -inf"), &row(&y, 1), soft(&lines[1]), ty);
            assert!(wide(&row(&y, 2)).iter().all(|v| v.is_nan()), "{}", what("NaN in softmax"));
            let y = t.log_softmax(-1);
            check(&what("log softmax with -inf"), &row(&y, 1), log_softmax(&lines[1]), ty);
        }
    }
}
