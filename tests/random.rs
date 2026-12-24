//! Random tensors and dropout: the same bits from a seed on every device, the right distributions, and
//! one draw of the generator for each tensor.

use forja::{DType, Device, Rng, Tensor, nn};
#[cfg(not(target_arch = "wasm32"))]
use forja::{Status, profile::Profile};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
    #[cfg(target_arch = "wasm32")]
    let ids: Vec<String> = option_env!("FORJA_TEST_DEVICES")
        .unwrap_or("cpu")
        .split(',')
        .map(String::from)
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => {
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

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_vec().iter().map(|v| v.to_bits()).collect()
}

/// Empty, one element, odd lengths, around the sizes that kernels and threads work in, and more
/// workgroups than one dimension of a dispatch takes.
const SHAPES: &[&[usize]] = &[
    &[],
    &[0, 4],
    &[1],
    &[7],
    &[31],
    &[32],
    &[33],
    &[3, 1, 129, 5],
    &[255],
    &[257],
    &[16384],
    &[16385],
    &[3, 16411],
];

#[test]
fn a_seed_gives_the_same_bits_everywhere() {
    type Draw = fn(&[usize], &mut Rng, &Device) -> Tensor;
    let draws: [(&str, Draw); 8] = [
        ("randn", |s, r, d| Tensor::randn(s, r, d)),
        ("normal", |s, r, d| Tensor::normal(s, -3.0, 0.7, r, d)),
        ("uniform", |s, r, d| Tensor::uniform(s, 0.0, 1.0, r, d)),
        ("uniform between", |s, r, d| {
            Tensor::uniform(s, -0.3, 17.0, r, d)
        }),
        ("bernoulli", |s, r, d| Tensor::bernoulli(s, 0.3, r, d)),
        ("dropout", |s, r, d| {
            let ones: Vec<f32> = (0..s.iter().product()).map(|i| i as f32 + 0.1).collect();
            nn::dropout(&Tensor::from_vec(ones, s, d), 0.3, r)
        }),
        ("uniform_seeded", |s, r, d| {
            Tensor::uniform_seeded(s, r.next_u64(), d)
        }),
        ("normal_seeded", |s, r, d| {
            Tensor::normal_seeded(s, r.next_u64(), d)
        }),
    ];
    let devices = devices();
    for (name, draw) in draws {
        for &shape in SHAPES {
            let want = draw(shape, &mut Rng::new(77), &devices[0]);
            assert_eq!((want.shape(), want.dtype()), (shape, DType::F32));
            for dev in &devices[1..] {
                let mut rng = Rng::new(77);
                let got = draw(shape, &mut rng, dev);
                assert_eq!(got.shape(), shape);
                assert!(bits(&got) == bits(&want), "{name} of {shape:?} on {dev:?}");
                // One draw of the generator, whatever the size: what a resumed run counts on.
                let mut one = Rng::new(77);
                one.next_u64();
                assert_eq!(rng.state(), one.state(), "{name}");
            }
        }
    }
}

/// The numbers of a seed are part of what a version promises: a resumed run and a saved experiment
/// count on them. Changing them needs a word in docs/BACKENDS.md.
#[test]
fn the_numbers_of_a_seed_have_not_changed() {
    let of = |t: Tensor| {
        let start = 0xCBF2_9CE4_8422_2325u64;
        let mix = |h: u64, &w: &u32| (h ^ w as u64).wrapping_mul(0x100_0000_01B3);
        bits(&t).iter().fold(start, mix)
    };
    let (d, s) = (&Device::cpu(), &[1001][..]);
    let rng = || Rng::new(5);
    let weights = Tensor::uniform(&[100, 50], 0.0, 1.0, &mut rng(), d);
    let got = [
        of(Tensor::randn(s, &mut rng(), d)),
        of(Tensor::uniform(s, -1.0, 1.0, &mut rng(), d)),
        of(Tensor::bernoulli(s, 0.4, &mut rng(), d)),
        of(nn::dropout(&Tensor::ones(s, d), 0.4, &mut rng())),
        of(weights.categorical(2, &mut rng()).to_dtype(DType::F32)),
    ];
    assert_eq!(
        got.map(|h| format!("{h:016x}")),
        [
            "a6c6fb6c7aeb7890",
            "94cb0d07157b8103",
            "4026820844313a3f",
            "906f21e448e6105a",
            "f5942593392dc8c5"
        ]
    );
}

/// One kernel on the device for each tensor, and nothing drawn on the host.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn numbers_are_drawn_where_they_are_used() {
    let ours = ["CPU (", "(CUDA)", "(HIP)", "(OpenCL)", "(Vulkan)"];
    for dev in devices() {
        // llvmpipe is a CPU that rounds `fma` in another way. A remote device has no clock.
        let name = format!("{dev:?}");
        if !ours.iter().any(|o| name.contains(o))
            || name.contains("llvmpipe")
            || name.contains(" at ")
        {
            continue;
        }
        let x = Tensor::ones(&[64, 1000], &dev);
        let run = || {
            let rng = &mut Rng::new(1);
            let shape = x.shape();
            vec![
                Tensor::randn(shape, rng, &dev),
                Tensor::uniform(shape, 0.0, 2.0, rng, &dev),
                Tensor::bernoulli(shape, 0.5, rng, &dev),
                nn::dropout(&x, 0.5, rng),
            ]
        };
        let (_, report) = Profile::new(&dev).run(run).unwrap();
        for name in ["normal", "uniform", "bernoulli", "dropout"] {
            let ours = report
                .kernels
                .iter()
                .filter(|k| k.kernel.contains(&format!("random_{name}")));
            assert_eq!(
                ours.map(|k| k.launches).sum::<u64>(),
                1,
                "{name} on {dev:?}\n{report}"
            );
        }
    }
}

/// Every normal number there is comes from two words. Many of them, on every device, against the CPU:
/// a logarithm or a root that one device rounds another way shows up here.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn millions_of_normal_numbers_agree() {
    let devices = devices();
    const N: usize = 3_000_001;
    for seed in 0..4 {
        let want = bits(&Tensor::normal_seeded(&[N], seed, &devices[0]));
        for dev in &devices[1..] {
            let got = bits(&Tensor::normal_seeded(&[N], seed, dev));
            let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(wrong, 0, "of {N} on {dev:?}");
        }
    }
}

#[test]
fn bounds_and_probabilities_hold() {
    const N: usize = 100_003;
    for dev in devices() {
        let rng = &mut Rng::new(3);
        // So far from 0 that rounding would often give the upper end.
        let (lo, hi) = (1e6, 1e6 + 0.5);
        let x = Tensor::uniform(&[N], lo, hi, rng, &dev).to_vec();
        assert!(x.iter().all(|v| (lo..hi).contains(v)), "{dev:?}");
        let x = Tensor::uniform(&[N], 2.0, 2.0, rng, &dev).to_vec();
        assert!(x.iter().all(|&v| v == 2.0), "{dev:?}");
        let x = Tensor::uniform(&[N], 1.0, -1.0, rng, &dev).to_vec();
        assert!(x.iter().all(|v| (-1.0..=1.0).contains(v)), "{dev:?}");
        assert!(x.iter().sum::<f32>().abs() < 1500.0, "{dev:?}");
        let x = Tensor::normal(&[N], 5.0, 0.0, rng, &dev).to_vec();
        assert!(x.iter().all(|&v| v == 5.0), "{dev:?}");
        for p in [0.0, 1e-3, 0.3, 0.999, 1.0] {
            let x = Tensor::bernoulli(&[N], p, rng, &dev).to_vec();
            assert!(x.iter().all(|&v| v == 0.0 || v == 1.0));
            let hits = x.iter().filter(|&&v| v == 1.0).count() as f64;
            let (want, spread) = (
                N as f64 * p as f64,
                (N as f64 * (p * (1.0 - p)) as f64).sqrt(),
            );
            assert!(
                (hits - want).abs() <= 5.0 * spread,
                "{hits} of {want} on {dev:?}"
            );
        }
    }
}

/// The share of numbers below each of many points against the normal distribution, and the tails.
#[test]
fn normal_numbers_are_normal() {
    const N: usize = 1 << 20;
    let mut x = Tensor::normal_seeded(&[N], 11, &Device::cpu()).to_vec();
    // Neighbours share a radius and must not be related.
    let pairs = x.as_chunks::<2>().0.iter();
    let (mut product, mut squares) = (0.0, 0.0);
    for &[a, b] in pairs {
        product += (a * b) as f64;
        squares += (a * a - 1.0) as f64 * (b * b - 1.0) as f64;
    }
    let n = (N / 2) as f64;
    assert!((product / n).abs() < 5.0 / n.sqrt());
    assert!((squares / n).abs() < 10.0 / n.sqrt());
    x.sort_by(f32::total_cmp);
    let below = |v: f64| 0.5 * (2.0 - erfc(v / 2f64.sqrt()));
    // Kolmogorov-Smirnov: 1.95 is exceeded once in a thousand seeds.
    let gap = x
        .iter()
        .enumerate()
        .map(|(i, &v)| (below(v as f64) - i as f64 / N as f64).abs());
    let gap = gap.fold(0.0, f64::max) * (N as f64).sqrt();
    assert!(gap < 1.95, "{gap}");
    // 66 of a million are further than 4 deviations.
    let far = x.iter().filter(|v| v.abs() > 4.0).count();
    assert!((35..105).contains(&far), "{far}");
}

/// `1 - erf(x)`, from Numerical Recipes, to 1e-7.
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let c = [
        0.17087277,
        -0.82215223,
        1.48851587,
        -1.13520398,
        0.27886807,
        -0.18628806,
        0.09678418,
        0.37409196,
        1.00002368,
        -1.26551223,
    ];
    let y = t * (c.iter().fold(0.0, |acc, k| acc * t + k) - z * z).exp();
    if x >= 0.0 { y } else { 2.0 - y }
}

/// Short and long rows, which take one pass or several, against the CPU, and the shares against the
/// weights.
#[test]
fn classes_follow_their_weights() {
    let devices = devices();
    let shapes = [[1, 1], [5, 3], [2, 33], [7, 1025], [1, 40_003], [600, 129]];
    for [rows, classes] in shapes {
        let weights: Vec<f32> = (0..rows * classes)
            .map(|i| ((i * 7919 % 13) as f32 - 3.0).max(0.0) * 1e-3)
            .collect();
        for count in [1, 3, 9] {
            // A row with a single class of weight above 0 would be a poor test, and one with none fails.
            let of = |d: &Device| Tensor::from_vec(weights.clone(), &[rows, classes], d) + 1e-9;
            let want = of(&devices[0]).categorical(count, &mut Rng::new(6));
            assert_eq!(
                (want.shape(), want.dtype()),
                (&[rows, count][..], DType::I32)
            );
            let want = want.to_vec_i32();
            assert!(want.iter().all(|&c| (0..classes as i32).contains(&c)));
            for dev in &devices[1..] {
                let mut rng = Rng::new(6);
                let got = of(dev).categorical(count, &mut rng).to_vec_i32();
                assert_eq!(got, want, "{rows} rows of {classes} on {dev:?}");
            }
        }
    }
    for dev in &devices {
        let row = [0.0, 1.0, 0.0, 3.0, 1e-20, 4.0, -0.0];
        const ROWS: usize = 40_000;
        let weights = Tensor::from_vec(row.repeat(ROWS), &[ROWS, 7], dev);
        let drawn = weights.categorical(2, &mut Rng::new(1)).to_vec_i32();
        for (class, weight) in row.iter().enumerate() {
            let n = drawn.iter().filter(|&&c| c == class as i32).count() as f64;
            let (all, p) = (2.0 * ROWS as f64, *weight as f64 / 8.0);
            let spread = (all * p * (1.0 - p)).sqrt();
            assert!(
                (n - all * p).abs() <= 5.0 * spread,
                "class {class}: {n} on {dev:?}"
            );
        }
        // The two draws of a row have nothing to do with each other.
        let equal = drawn
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|d| d[0] == d[1])
            .count() as f64;
        let p = (1.0 + 9.0 + 16.0) / 64.0;
        assert!((equal - ROWS as f64 * p).abs() < 5.0 * (ROWS as f64 * p * (1.0 - p)).sqrt());
        let none = Tensor::from_vec(Vec::new(), &[0, 3], dev);
        assert_eq!(none.categorical(2, &mut Rng::new(1)).shape(), [0, 2]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn wrong_weights_are_refused() {
    for dev in devices() {
        for (bad, count) in [f32::NAN, f32::INFINITY, -1.0, -1e-40, 0.0]
            .into_iter()
            .flat_map(|b| [(b, 1), (b, 9)])
        {
            for classes in [3, 5000] {
                let mut row = vec![if bad == 0.0 { 0.0 } else { 1.0 }; 2 * classes];
                row[..classes].fill(1.0);
                row[2 * classes - 1] = bad;
                let weights = Tensor::from_vec(row, &[2, classes], &dev);
                let run =
                    std::panic::AssertUnwindSafe(|| weights.categorical(count, &mut Rng::new(1)));
                assert!(
                    std::panic::catch_unwind(run).is_err(),
                    "{bad} among {classes} on {dev:?}"
                );
            }
        }
    }
}

#[test]
fn dropout_and_its_gradient_use_one_mask() {
    for dev in devices() {
        for len in [1, 6, 33, 4097] {
            let values: Vec<f32> = (0..len).map(|i| i as f32 - 2.5).collect();
            let x = Tensor::from_vec(values.clone(), &[len], &dev).requires_grad();
            let y = x.dropout_seeded(0.25, 9);
            let weights =
                Tensor::from_vec((0..len).map(|i| 1.0 + i as f32).collect(), &[len], &dev);
            let g = (&y * &weights).sum().backward();
            let (y, g) = (y.to_vec(), g.get(&x).unwrap().to_vec());
            let keep = 1.0 / 0.75;
            for i in 0..len {
                let kept = y[i] != 0.0;
                assert_eq!(
                    y[i],
                    if kept { values[i] * keep } else { 0.0 },
                    "{i} on {dev:?}"
                );
                assert_eq!(
                    g[i],
                    if kept {
                        weights.to_vec()[i] * keep
                    } else {
                        0.0
                    },
                    "{i} on {dev:?}"
                );
            }
            if len > 1000 {
                let dropped = y.iter().filter(|&&v| v == 0.0).count();
                assert!((880..1170).contains(&dropped), "{dropped} on {dev:?}");
            }
        }
        // Nothing dropped, and nothing to drop.
        let x = Tensor::from_vec(vec![1.0, -2.0, 3.0], &[3], &dev);
        assert_eq!(x.dropout_seeded(0.0, 1).to_vec(), [1.0, -2.0, 3.0]);
        let none = Tensor::from_vec(Vec::new(), &[0, 3], &dev);
        assert_eq!(none.dropout_seeded(0.5, 1).shape(), [0, 3]);
    }
}

/// What is not finite stays so where it is kept and gives NaN where it is dropped, as `x * mask` in
/// PyTorch; also in the types that go through a mask.
#[test]
fn dropout_does_not_hide_what_is_not_finite() {
    const N: usize = 999;
    let special = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for dev in devices() {
        let mask = Tensor::ones(&[N], &dev).dropout_seeded(0.5, 4).to_vec();
        let values: Vec<f32> = (0..N).map(|i| special[i % 3]).collect();
        for dtype in [DType::F32, DType::F16] {
            let x = Tensor::from_vec(values.clone(), &[N], &dev).to_dtype(dtype);
            let y = x.dropout_seeded(0.5, 4);
            assert_eq!(y.dtype(), dtype);
            let y = y.to_dtype(DType::F32).to_vec();
            for i in 0..N {
                let want = values[i] * mask[i];
                let same = y[i] == want || y[i].is_nan() && want.is_nan();
                assert!(
                    same,
                    "{} times {} gave {} as {dtype:?} on {dev:?}",
                    values[i], mask[i], y[i]
                );
            }
        }
    }
}
