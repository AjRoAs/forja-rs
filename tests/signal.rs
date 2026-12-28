//! Fourier transforms against PyTorch and against their definition, on the CPU and on every GPU.
//! Fixtures come from scripts/gen_signal_fixtures.py.
#![cfg_attr(target_arch = "wasm32", allow(unused_imports))]

use forja::{DType, Device, Rng, Status, Stft, Tensor, Tolerance, io};
use std::f64::consts::TAU;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

const FIXTURES: &[u8] = include_bytes!("data/torch_signal.safetensors");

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

fn fft(x: &[Tensor]) -> Tensor {
    x[0].dft(1, None, false, false)
}
fn ifft(x: &[Tensor]) -> Tensor {
    x[0].dft(1, None, true, false)
}
fn rfft(x: &[Tensor]) -> Tensor {
    x[0].unsqueeze(-1).dft(1, None, false, true)
}
fn irfft(x: &Tensor, n: Option<usize>) -> Tensor {
    x.dft(1, n, true, true).squeeze(&[-1])
}
fn hann(n: usize, x: &[Tensor]) -> Tensor {
    Tensor::hann_window(n, true, x[0].device())
}
fn hamming(n: usize, x: &[Tensor]) -> Tensor {
    Tensor::hamming_window(n, true, x[0].device())
}
const S: Stft = Stft {
    frame: 16,
    step: 4,
    window: 16,
    center: true,
    onesided: true,
};

type Case = (&'static str, fn(&[Tensor]) -> Tensor);

const CASES: &[Case] = &[
    ("fft_1", fft),
    ("fft_2", fft),
    ("fft_12", fft),
    ("fft_77", fft),
    ("fft_67", fft),
    ("fft_34", fft),
    ("ifft_1", ifft),
    ("ifft_2", ifft),
    ("ifft_12", ifft),
    ("ifft_77", ifft),
    ("ifft_67", ifft),
    ("ifft_34", ifft),
    ("rfft_1", rfft),
    ("rfft_2", rfft),
    ("rfft_12", rfft),
    ("rfft_77", rfft),
    ("rfft_67", rfft),
    ("rfft_34", rfft),
    ("irfft_1", |x| irfft(&x[0], Some(1))),
    ("irfft_2", |x| irfft(&x[0], Some(2))),
    ("irfft_12", |x| irfft(&x[0], Some(12))),
    ("irfft_77", |x| irfft(&x[0], Some(77))),
    ("irfft_67", |x| irfft(&x[0], Some(67))),
    ("irfft_34", |x| irfft(&x[0], Some(34))),
    ("fft_axis", fft),
    ("fft_cut", |x| x[0].dft(1, Some(6), false, false)),
    ("fft_long", |x| x[0].dft(1, Some(16), false, false)),
    ("fft_of_real", |x| {
        x[0].unsqueeze(-1).dft(1, None, false, false)
    }),
    ("rfft_long", |x| {
        x[0].unsqueeze(-1).dft(1, Some(20), false, true)
    }),
    ("irfft_default", |x| irfft(&x[0], None)),
    ("irfft_cut", |x| irfft(&x[0], Some(8))),
    ("irfft_long", |x| irfft(&x[0], Some(24))),
    ("stft", |x| {
        x[0].stft_with(Some(&hann(16, x)), &Stft::new(16))
    }),
    ("stft_plain", |x| x[0].stft(16, 5, None, true)),
    ("stft_window", |x| {
        x[0].stft_with(Some(&x[1]), &Stft { window: 11, ..S })
    }),
    ("stft_short_ones", |x| {
        x[0].stft_with(None, &Stft { window: 11, ..S })
    }),
    ("stft_twosided", |x| {
        let s = Stft {
            onesided: false,
            step: 4,
            ..Stft::new(15)
        };
        x[0].stft_with(Some(&hann(15, x)), &s)
    }),
    ("istft", |x| x[0].istft(Some(&hann(16, x)), &S, None)),
    ("istft_plain", |x| {
        let s = Stft {
            step: 5,
            center: false,
            ..S
        };
        x[0].istft(Some(&hamming(16, x)), &s, None)
    }),
    ("istft_window", |x| {
        x[0].istft(Some(&hamming(11, x)), &Stft { window: 11, ..S }, None)
    }),
    ("istft_cut", |x| {
        x[0].istft(Some(&hann(16, x)), &S, Some(40))
    }),
    ("istft_twosided", |x| {
        x[0].istft(
            Some(&hann(16, x)),
            &Stft {
                onesided: false,
                ..S
            },
            None,
        )
    }),
];

#[test]
fn cases_and_gradients() {
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        // Windows are made in `F32`, which bounds the digits in `F64`.
        for (dtype, tol) in [(DType::F32, 1e-5), (DType::F64, 1e-6)] {
            if dtype == DType::F64 && !dev.computes(dtype) {
                continue;
            }
            for (name, f) in CASES {
                let tol = if dtype == DType::F64 && !name.contains("stft") {
                    1e-13
                } else {
                    tol
                };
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
                    let got = grads.get(x).unwrap();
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

fn noise(shape: &[usize], seed: u64) -> Tensor {
    let mut rng = Rng::new(seed);
    let v = (0..shape.iter().product()).map(|_| rng.normal() as f64 + rng.normal() as f64 * 1e-8);
    Tensor::from_f64(v.collect(), shape, &Device::cpu())
}

/// The root mean square of `a - b` over that of `b`.
fn error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let squares = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>();
    (squares(&mut a.iter().zip(b).map(|(a, b)| a - b)) / squares(&mut b.iter().copied())).sqrt()
}

/// Lengths of every radix, products of several, primes, and long ones, by themselves and several
/// together: they take different ways.
fn lengths() -> Vec<(usize, usize)> {
    let mut all: Vec<(usize, usize)> = (1..=130).map(|n| (3, n)).collect();
    all.extend([
        (1, 400),
        (40, 400),
        (17, 1024),
        (1, 1155),
        (2, 2 * 4095),
        (1, 8192),
        (9, 6561),
    ]);
    all.extend([
        (1, 1009),
        (33, 1021),
        (200, 67),
        (3, 4099),
        (1, 2 * 17 * 256),
        (1, 1 << 16),
        (1, 100_100),
        (2, 50_000),
    ]);
    all
}

/// The definition for some frequencies.
fn slow(x: &[f64], n: usize, k: usize) -> [f64; 2] {
    let mut y = [0.0; 2];
    for (j, v) in x.as_chunks::<2>().0.iter().enumerate() {
        let (s, c) = (TAU * ((j as u64 * k as u64) % n as u64) as f64 / n as f64).sin_cos();
        y[0] += v[0] * c + v[1] * s;
        y[1] += v[1] * c - v[0] * s;
    }
    y
}

#[test]
fn every_length_follows_the_definition() {
    for (count, n) in lengths() {
        let x = noise(&[count, n, 2], n as u64);
        let y = x.dft(1, None, false, false).to_vec_f64();
        let v = x.to_vec_f64();
        let bins: Vec<usize> = (0..n)
            .step_by(n.div_ceil(40))
            .chain([n - 1, n / 2])
            .collect();
        let last = count - 1;
        for i in [0, last] {
            let part = |v: &[f64]| v[i * 2 * n..][..2 * n].to_vec();
            let (x, y) = (part(&v), part(&y));
            let want: Vec<f64> = bins.iter().flat_map(|&k| slow(&x, n, k)).collect();
            let got: Vec<f64> = bins
                .iter()
                .flat_map(|&k| [y[2 * k], y[2 * k + 1]])
                .collect();
            // The slow sum is what loses digits.
            let e = error(&got, &want);
            assert!(e < 1e-15 * (20.0 + n as f64), "{count} of {n}: {e:e}");
        }
    }
}

/// Against `F64` on the CPU, which the test above checks.
#[test]
fn every_kind_on_every_device() {
    for dev in devices() {
        let (mut worst, limit) = (0.0f64, 1e-6);
        for (count, n) in lengths() {
            let mut check = |what: &str, got: &Tensor, want: &Tensor| {
                assert_eq!(got.shape(), want.shape());
                let e = error(&got.to_vec_f64(), &want.to_vec_f64());
                assert!(
                    e < limit,
                    "{what} of {count} signals of {n} on {dev:?}: {e:e}"
                );
                worst = worst.max(e);
            };
            let x = noise(&[count, n, 2], n as u64);
            let y = x.dft(1, None, false, false);
            let here = |x: &Tensor| x.to_dtype(DType::F32).to_device(&dev);
            check("fft", &here(&x).dft(1, None, false, false), &y);
            check("ifft", &here(&y).dft(1, None, true, false), &x);

            let x = noise(&[count, n, 1], n as u64);
            let y = x.dft(1, None, false, true);
            let long = x.pad(&[(0, 0), (0, 0), (0, 1)]).dft(1, None, false, false);
            let e = error(&y.to_vec_f64(), &long.narrow(1, 0, n / 2 + 1).to_vec_f64());
            assert!(e < 2e-15, "rfft of {n}: {e:e}");
            let e = error(&y.dft(1, Some(n), true, true).to_vec_f64(), &x.to_vec_f64());
            assert!(e < 2e-15, "irfft of {n}: {e:e}");
            check("rfft", &here(&x).dft(1, None, false, true), &y);
            check("irfft", &here(&y).dft(1, Some(n), true, true), &x);
        }
        println!("{dev:?}: largest relative error {worst:.1e}");
    }
}

#[test]
fn istft_undoes_stft() {
    for dev in devices() {
        for (s, len) in [
            (Stft::new(400), 16_000),
            (
                Stft {
                    step: 160,
                    ..Stft::new(400)
                },
                16_000,
            ),
            (
                Stft {
                    window: 320,
                    ..Stft::new(512)
                },
                5_000,
            ),
            (
                Stft {
                    onesided: false,
                    ..Stft::new(75)
                },
                1_000,
            ),
        ] {
            let x = noise(&[2, len], 5).to_dtype(DType::F32).to_device(&dev);
            let w = Tensor::hann_window(s.window, true, &dev);
            let y = x.stft_with(Some(&w), &s);
            assert_eq!(y.shape()[1], len / s.step + 1);
            // The last frame may end before the signal does.
            let used = len / s.step * s.step;
            let back = y.istft(Some(&w), &s, Some(used));
            let e = error(&back.to_vec_f64(), &x.narrow(1, 0, used).to_vec_f64());
            assert!(e < 1e-6, "{s:?} on {dev:?}: {e:e}");
        }
        // Past the last frame there is nothing.
        let s = Stft {
            center: false,
            ..Stft::new(8)
        };
        let y = Tensor::ones(&[1, 20], &dev).stft_with(None, &s);
        let back = y.istft(None, &s, Some(25)).to_vec();
        assert!(back[..20].iter().all(|v| (v - 1.0).abs() < 1e-6) && back[20..] == [0.0; 5]);
    }
}

/// The one-kernel overlap-add of untracked spectra against the composition that tracked ones take,
/// with odd sizes, short windows, cuts and padding, and NaN and infinity in the spectrum.
#[test]
fn istft_without_gradients_matches_the_composition() {
    for dev in devices() {
        let configs = [
            (
                Stft {
                    step: 160,
                    ..Stft::new(400)
                },
                3,
                31,
                None,
            ),
            (
                Stft {
                    window: 11,
                    step: 5,
                    ..Stft::new(16)
                },
                2,
                7,
                Some(34),
            ),
            (
                Stft {
                    step: 3,
                    ..Stft::new(9)
                },
                1,
                1,
                None,
            ),
            (
                Stft {
                    step: 7,
                    ..Stft::new(16)
                },
                2,
                9,
                Some(200),
            ),
            (
                Stft {
                    onesided: false,
                    step: 25,
                    ..Stft::new(75)
                },
                1,
                13,
                None,
            ),
        ];
        for (s, batch, frames, len) in configs {
            let bins = if s.onesided { s.frame / 2 + 1 } else { s.frame };
            let mut x = noise(&[batch, frames, bins, 2], 9).to_vec_f64();
            x[3] = f64::NAN;
            let last = x.len() - 5;
            x[last] = f64::INFINITY;
            let x = Tensor::from_f64(x, &[batch, frames, bins, 2], &dev).to_dtype(DType::F32);
            let w = Tensor::hann_window(s.window, true, &dev);
            let fast = x.istft(Some(&w), &s, len).to_vec();
            let slow = x.requires_grad().istft(Some(&w), &s, len).to_vec();
            assert_eq!(fast.len(), slow.len());
            for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
                let same = a == b
                    || (a.is_nan() && b.is_nan())
                    || (a - b).abs() <= 1e-6 * b.abs().max(1.0);
                assert!(same, "{s:?} on {dev:?} at {i}: {a} against {b}");
            }
        }
    }
}

/// A Hann window starts with 0, so without centring nothing knows the first sample.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn istft_refuses_to_divide_by_zero_on_every_device() {
    for dev in devices() {
        let s = Stft {
            center: false,
            ..Stft::new(16)
        };
        let w = Tensor::hann_window(16, true, &dev);
        let x = Tensor::ones(&[1, 5, 9, 2], &dev);
        for tracked in [false, true] {
            let x = if tracked {
                x.requires_grad()
            } else {
                x.clone()
            };
            let run = std::panic::AssertUnwindSafe(|| x.istft(Some(&w), &s, None));
            let refused = std::panic::catch_unwind(run);
            assert!(refused.is_err(), "{dev:?}, tracked {tracked}");
        }
    }
}

/// A Hann window starts with 0, so without centring nothing knows the first sample.
#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "no window reaches")]
fn istft_refuses_to_divide_by_zero() {
    let dev = Device::cpu();
    let s = Stft {
        center: false,
        ..Stft::new(16)
    };
    let w = Tensor::hann_window(16, true, &dev);
    Tensor::ones(&[1, 5, 9, 2], &dev).istft(Some(&w), &s, None);
}

/// As PyTorch and SciPy, and not the first value of the formula, which is 0.
#[test]
fn windows_of_one_sample() {
    let dev = Device::cpu();
    for periodic in [false, true] {
        assert_eq!(Tensor::hann_window(1, periodic, &dev).to_vec(), [1.0]);
        assert_eq!(Tensor::blackman_window(1, periodic, &dev).to_vec(), [1.0]);
    }
}

#[test]
fn frequencies_and_other_types() {
    for dev in devices() {
        let f = |n| Tensor::dft_frequencies(n, 10.0, &dev).to_vec();
        assert_eq!(f(5), [0.0, 2.0, 4.0, -4.0, -2.0]);
        assert_eq!(f(4), [0.0, 2.5, -5.0, -2.5]);
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[4, 1], &dev);
        for ty in [DType::F16, DType::I32] {
            let y = x.to_dtype(ty).dft(0, None, false, true);
            assert_eq!(y.to_vec(), [10.0, 0.0, -2.0, 2.0, -2.0, 0.0]);
        }
        let none = Tensor::zeros(&[0, 8, 2], &dev);
        assert_eq!(none.dft(1, None, false, false).shape(), [0, 8, 2]);
    }
}
