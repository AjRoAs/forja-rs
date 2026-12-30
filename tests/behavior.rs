//! What the whole library promises: gradients, large and empty tensors, memory that is used again,
//! saved parameters, and every device against the CPU.
#![cfg_attr(not(feature = "std"), allow(dead_code, unused_imports))]
#![cfg_attr(target_arch = "wasm32", allow(unused_imports, dead_code))]
use forja::nn::{Linear, Module, Param};
use forja::{DType, Device, Rng, Status, Tensor, io, no_grad};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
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

/// Operators that own their operands may reuse the memory of one, which nobody else may notice.
#[test]
fn owned_operands_give_the_same_and_touch_nobody() {
    let mut rng = Rng::new(5);
    for dev in devices() {
        let shapes: [(&[usize], &[usize]); 8] = [
            (&[3, 5, 7], &[3, 5, 7]),
            (&[3, 5, 7], &[1, 5, 1]),
            (&[3, 5, 7], &[7]),
            (&[3, 1, 7], &[3, 5, 1]),
            (&[1, 40, 70, 60], &[1, 40, 1, 1]),
            (&[7], &[3, 5, 7]),
            (&[2, 3], &[]),
            (&[70_000], &[70_000]),
        ];
        for (sa, sb) in shapes {
            let a = Tensor::randn(sa, &mut rng, &dev);
            let b = Tensor::randn(sb, &mut rng, &dev);
            let (va, vb) = (a.to_vec(), b.to_vec());
            let own = |t: &Tensor, v: &[f32]| Tensor::from_vec(v.to_vec(), t.shape(), &dev);
            type Op = [(fn(&Tensor, &Tensor) -> Tensor, fn(Tensor, Tensor) -> Tensor); 4];
            let ops: Op = [
                (|a, b| a + b, |a, b| a + b),
                (|a, b| a - b, |a, b| a - b),
                (|a, b| a * b, |a, b| a * b),
                (|a, b| a / b, |a, b| a / b),
            ];
            for (i, (by_ref, owned)) in ops.into_iter().enumerate() {
                let want = by_ref(&a, &b);
                // Both alone, each one shared with another tensor or with a view, and with gradients.
                let views = (a.reshape(&[a.len()]).reshape(sa), b.reshape(&[b.len()]).reshape(sb));
                let all = [
                    owned(own(&a, &va), own(&b, &vb)),
                    owned(a.clone(), own(&b, &vb)),
                    owned(own(&a, &va), b.clone()),
                    owned(views.0, views.1),
                    owned(own(&a, &va).requires_grad(), own(&b, &vb)),
                    owned(own(&a, &va), own(&b, &vb).requires_grad()),
                    no_grad(|| owned(own(&a, &va).requires_grad(), own(&b, &vb))),
                ];
                for (j, y) in all.iter().enumerate() {
                    let at = format!("{sa:?} {sb:?}, operator {i}, case {j} on {}", dev.name());
                    assert_eq!(y.shape(), want.shape(), "{at}");
                    assert_eq!(y.to_vec(), want.to_vec(), "{at}");
                }
                assert_eq!((a.to_vec(), b.to_vec()), (va.clone(), vb.clone()), "{sa:?} {sb:?}, {i}");
            }
            // The same tensor on both sides.
            let x = own(&a, &va);
            let twice = x.clone() + x;
            assert_eq!(twice.to_vec(), va.iter().map(|v| v + v).collect::<Vec<_>>());
        }
    }
}

/// Where shader languages promise less than C: powers of negative numbers, quotients rounded to
/// nearest and logarithms near 1.
#[test]
fn elementary_functions_are_as_exact_as_on_the_cpu() {
    let mut rng = Rng::new(5);
    let v: Vec<f32> = (0..4096).map(|_| rng.uniform() * 8.0 - 4.0).collect();
    for dev in devices() {
        let name = dev.name();
        let x = Tensor::from_vec(v.clone(), &[v.len()], &dev);
        let near = |what: &str, got: Tensor, f: &dyn Fn(f32) -> f64| {
            for (g, &x) in got.to_vec().into_iter().zip(&v) {
                let w = f(x);
                let ok = (g.is_nan() && w.is_nan()) || (f64::from(g) - w).abs() <= 4e-6 * w.abs();
                assert!(ok, "{what} of {x} on {name}: {g}, want {w}");
            }
        };
        for c in [0.0, 1.0, 2.0, 3.0, 4.0, -1.0, -2.0, 0.5] {
            near(&format!("power {c}"), x.powf(c), &|x| f64::from(x).powf(f64::from(c)));
        }
        near("log1p", (&x * 1e-3).log1p(), &|x| f64::from(x * 1e-3).ln_1p());
        // A quantization by 0.05: the quotient of 0.125 and 0.05 is a tie that must stay one.
        let v: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.0) * 0.0125).collect();
        let x = Tensor::from_vec(v.clone(), &[v.len()], &dev);
        for s in [0.05f32, 0.1, 0.003_921_569, 3.0, -3.0, 7.0, 255.0] {
            let y = (&x / &Tensor::full(s, &[], &dev)).to_vec();
            // Bits, so that the sign of a zero counts.
            let pairs = y.iter().zip(&v);
            let wrong = pairs.filter(|&(&y, &x)| y.to_bits() != (x / s).to_bits()).count();
            // An NPU divides on the CPU; nothing here rounds to 16 bits.
            assert_eq!(wrong, 0, "quotients by {s} on {name}");
        }
        // Any two numbers whose quotient is far from the ends of the range, and those next to powers of two.
        let mut any = |n: usize| -> Vec<f32> {
            let bits = |rng: &mut Rng| match rng.below(8) {
                0 => [0, 1, 2, 0x7f_ffff, 0x7f_fffe][rng.below(5)],
                _ => rng.below(1 << 23) as u32,
            };
            let one = |rng: &mut Rng| f32::from_bits((rng.below(2) as u32) << 31 | (97 + rng.below(60) as u32) << 23 | bits(rng));
            (0..n).map(|_| one(&mut rng)).collect()
        };
        let (a, b) = (any(1 << 20), any(1 << 20));
        let on = |v: &[f32]| Tensor::from_vec(v.to_vec(), &[v.len()], &dev);
        let y = (&on(&a) / &on(&b)).to_vec();
        let wrong: Vec<_> = (0..a.len()).filter(|&i| y[i].to_bits() != (a[i] / b[i]).to_bits()).collect();
        let first = wrong.first().map(|&i| (a[i], b[i], y[i]));
        assert!(wrong.is_empty(), "{} quotients on {name}, the first one of {first:?}", wrong.len());
    }
}

/// What detectors do with an image where they find nothing.
#[test]
fn empty_tensors_go_through_every_kind_of_operation() {
    for dev in devices() {
        let name = dev.name();
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &dev);
        let none = x.narrow(0, 0, 0);
        assert_eq!(none.to_vec(), Vec::<f32>::new(), "{name}");
        let shapes = [
            none.transpose(0, 1),
            none.narrow(1, 1, 2),
            none.relu() + 1.0,
            &none * &x.narrow(0, 1, 1),
            none.sum_axis(1),
            none.max_axis(1),
            none.min_axis(1),
            none.softmax(1),
            none.matmul(&x.transpose(0, 1)),
            none.reshape(&[0, 1, 3]).expand(&[0, 4, 3]),
            none.reshape(&[1, 0, 3]).matmul(&x.transpose(0, 1)),
            x.index_select(0, &[]),
            none.index_select(1, &[2, 0]),
            none.pad(&[(0, 0), (1, 1)]),
            none.to_dtype(DType::I32),
            Tensor::cat(&[&none, &none], 0),
        ];
        let want: [&[usize]; 16] = [
            &[3, 0],
            &[0, 2],
            &[0, 3],
            &[0, 3],
            &[0, 1],
            &[0, 1],
            &[0, 1],
            &[0, 3],
            &[0, 2],
            &[0, 4, 3],
            &[1, 0, 2],
            &[0, 3],
            &[0, 2],
            &[0, 5],
            &[0, 3],
            &[0, 3],
        ];
        for (i, (t, want)) in shapes.iter().zip(want).enumerate() {
            assert_eq!(t.shape(), want, "{name}: operation {i}");
            assert!(t.to_vec().is_empty(), "{name}: operation {i}");
        }
        // Those that give something: sums, padding, products over an empty axis, joining.
        assert_eq!(none.sum_axis(0).to_vec(), [0.0; 3], "{name}");
        assert_eq!(none.pad_value(&[(1, 0), (0, 0)], 7.0).to_vec(), [7.0; 3], "{name}");
        assert_eq!(Tensor::cat(&[&none, &x], 0).to_vec(), x.to_vec(), "{name}");
        assert_eq!(Tensor::cat(&[&x, &none], 0).to_vec(), x.to_vec(), "{name}");
        let inner = none.transpose(0, 1).matmul(&none);
        assert_eq!((inner.shape(), inner.to_vec()), (&[3, 3][..], vec![0.0; 9]), "{name}");
        let batch = none.transpose(0, 1).reshape(&[1, 3, 0]).matmul(&none);
        assert_eq!((batch.shape(), batch.to_vec()), (&[1, 3, 3][..], vec![0.0; 9]), "{name}");
        // And backwards.
        let x = x.requires_grad();
        let y = &x.narrow(0, 0, 0).transpose(0, 1).sum() + &x.sum();
        assert_eq!(y.backward().get(&x).unwrap().to_vec(), [1.0; 6], "{name}");
    }
}

#[test]
fn empty_sum_preserves_gradient_history() {
    for dev in devices() {
        for dtype in [DType::F32, DType::F64, DType::F16, DType::BF16] {
            if !dev.computes(dtype) {
                continue;
            }
            let x = Tensor::zeros(&[2, 0, 3], &dev)
                .to_dtype(dtype)
                .requires_grad();
            let seed = Tensor::ones(&[2, 1, 3], &dev)
                .to_dtype(dtype)
                .requires_grad();
            let y = x.sum_axis(1);
            assert_eq!(y.to_vec(), vec![0.0; 6]);
            let first = y.backward_graph_with(&seed).unwrap();
            let dx = first.get(&x).unwrap();
            assert_eq!(dx.shape(), x.shape());
            assert!(dx.is_empty());
            let second = dx.sum().backward();
            assert_eq!(second.get(&seed).unwrap().to_vec(), vec![0.0; 6]);
        }
    }
}

#[test]
fn long_graphs_do_not_overflow_the_stack() {
    let x = Tensor::ones(&[1], &Device::cpu()).requires_grad();
    let mut y = x.clone();
    for _ in 0..200_000 {
        y = y + 1.0;
    }
    assert_eq!(y.sum().backward().get(&x).unwrap().item(), 1.0);
}

#[test]
fn reused_tensors_accumulate_gradients() {
    for dev in devices() {
        let x = Tensor::from_vec(vec![3.0], &[1], &dev).requires_grad();
        let y = &(&x * &x) * &x;
        assert_eq!(
            (y + x.clone()).sum().backward().get(&x).unwrap().item(),
            28.0
        );
    }
}

/// The methods for browsers give the same as the blocking ones, here with finished futures.
#[cfg(not(target_arch = "wasm32"))] // Browsers cannot wait for a future.
#[test]
fn async_reads_match_the_blocking_ones() {
    use forja::DType;
    use pollster::block_on;
    let cpu = Device::cpu();
    assert!(block_on(Device::open_async("cpu")).unwrap() == cpu);
    assert!(block_on(Device::open_async("nothing:0")).is_err());
    for dev in devices() {
        let x = Tensor::from_vec(vec![1.5, -2.0, 7.0, 9.0, 0.0, 9.0], &[2, 3], &dev);
        assert_eq!(block_on(x.to_vec_async()), x.to_vec());
        assert_eq!(block_on(x.to_vec_i32_async()), [1, -2, 7, 9, 0, 9]);
        assert_eq!(block_on(x.sum().item_async()), 24.5);
        assert_eq!(block_on(x.argmax_async()), [2, 0]);
        assert_eq!(x.argmax(), [2, 0]);
        let half = x.to_dtype(DType::F16);
        let moved = block_on(half.to_device_async(&cpu));
        assert!(*moved.device() == cpu);
        assert_eq!((moved.dtype(), moved.shape()), (DType::F16, x.shape()));
        assert_eq!(moved.to_bytes(), half.to_bytes());
        assert!(block_on(Tensor::zeros(&[0], &dev).to_vec_async()).is_empty());
    }
}

#[test]
fn no_grad_and_detach_stop_gradients() {
    let x = Tensor::ones(&[2], &Device::cpu()).requires_grad();
    assert!(no_grad(|| (&x * 2.0).sum()).backward().get(&x).is_none());
    assert!((x.detach() * 2.0).sum().backward().get(&x).is_none());
}

/// Recycled buffers must not leak values between queued dispatches.
#[test]
fn queued_work_survives_buffer_reuse() {
    for dev in devices() {
        let mut keep = Vec::new();
        let mut t = Tensor::ones(&[1000], &dev);
        for i in 0..500 {
            t = &(&t * 0.5) + &Tensor::full(i as f32, &[1000], &dev);
            if i % 50 == 0 {
                keep.push((i, t.clone()));
            }
        }
        let mut want = 1.0f32;
        let mut kept = keep.iter();
        for i in 0..500 {
            want = want * 0.5 + i as f32;
            if i % 50 == 0 {
                let (at, t) = kept.next().unwrap();
                assert_eq!(*at, i);
                assert!(t.to_vec().iter().all(|v| *v == want), "step {i} on {dev:?}");
            }
        }
    }
}

/// Sizes past the CPU threading threshold and past one GPU dispatch row (4,194,240 invocations).
#[test]
fn large_tensors_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(3);
    let (n, m) = (1300, 3301);
    let a = Tensor::randn(&[n, m], &mut rng, &cpu);
    let b = Tensor::randn(&[m, 63], &mut rng, &cpu);
    let run = |d: &Device| {
        let (a, b) = (a.to_device(d), b.to_device(d));
        vec![
            (&a * 2.0).to_vec(),
            a.transpose(0, 1).to_vec(),
            a.sum_axis(0).to_vec(),
            a.sum_axis(1).to_vec(),
            a.max_axis(0).to_vec(),
            a.matmul(&b).to_vec(),
            a.narrow(1, 5, 3000).pad(&[(1, 0), (2, 3)]).to_vec(),
        ]
    };
    let want = run(&cpu);
    assert_eq!(want[1][1], a.to_vec()[m]);
    for dev in &devices()[1..] {
        for (op, (g, w)) in run(dev).iter().zip(&want).enumerate() {
            assert_eq!(g.len(), w.len());
            let worst = g
                .iter()
                .zip(w)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0, f32::max);
            assert!(worst < 2e-3, "op {op} on {dev:?}: error {worst}");
        }
    }
}

/// A small output with a long inner axis runs in parts on a GPU, for every transposition.
#[test]
fn long_inner_axis_products_agree_with_the_cpu() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(4);
    let a = Tensor::randn(&[3, 5, 20_001], &mut rng, &cpu);
    let b = Tensor::randn(&[3, 20_001, 6], &mut rng, &cpu);
    let run = |d: &Device| {
        let (a, b) = (
            a.to_device(d).requires_grad(),
            b.to_device(d).requires_grad(),
        );
        let y = a.matmul(&b);
        // Gradients with long inner axes come from products whose operands are outputs of size 20001.
        let z = a.transpose(1, 2).matmul(&y).transpose(1, 2).matmul(&b);
        let grads = (&z * 1e-4).sum().backward();
        [
            y.to_vec(),
            z.to_vec(),
            grads.get(&a).unwrap().to_vec(),
            grads.get(&b).unwrap().to_vec(),
        ]
    };
    let want = run(&cpu);
    for dev in &devices()[1..] {
        for (i, (g, w)) in run(dev).iter().zip(&want).enumerate() {
            let scale = w.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            let worst = g
                .iter()
                .zip(w)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0, f32::max);
            assert!(
                worst < 1e-5 * scale,
                "result {i} on {dev:?}: error {worst}, scale {scale}"
            );
        }
    }
}

/// Products big enough for every NPU, in all layouts, with sizes that need padding.
#[test]
fn large_products_in_every_layout() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(8);
    let (m, k, n) = (1000, 1010, 500);
    let a = Tensor::randn(&[2, m, k], &mut rng, &cpu);
    let b = Tensor::randn(&[2, k, n], &mut rng, &cpu);
    let w = Tensor::randn(&[2, m, n], &mut rng, &cpu);
    // Gradients with respect to a and b are the products g b^T and a^T g.
    let run = |d: &Device| {
        let (a, b, w) = (
            a.to_device(d).requires_grad(),
            b.to_device(d).requires_grad(),
            w.to_device(d),
        );
        let y = a.matmul(&b);
        let grads = (&y * &w).sum().backward();
        [
            y.to_vec(),
            grads.get(&a).unwrap().to_vec(),
            grads.get(&b).unwrap().to_vec(),
        ]
    };
    let want = run(&cpu);
    for dev in &devices()[1..] {
        let offload = dev.name().contains("matrix products");
        for (i, (g, w)) in run(dev).iter().zip(&want).enumerate() {
            let square = |x: f32| (x as f64).powi(2);
            let error: f64 = g.iter().zip(w).map(|(g, w)| square(g - w)).sum();
            let error = (error / w.iter().map(|w| square(*w)).sum::<f64>()).sqrt();
            assert!(
                error < if offload { 1e-2 } else { 1e-6 },
                "result {i} on {dev:?}: relative error {error:e}"
            );
            if dev.name().contains("XDNA") {
                assert!(
                    error > 1e-4,
                    "result {i}: the NPU rounds to bf16, so an exact result came from the CPU"
                );
            }
        }
    }
}

/// A first matrix over 4 MiB does not fit the memory inside a Hexagon NPU in one piece.
#[test]
fn products_with_a_tall_first_matrix() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(9);
    let a = Tensor::randn(&[4100, 1024], &mut rng, &cpu);
    let b = Tensor::randn(&[1024, 70], &mut rng, &cpu);
    let want = a.matmul(&b).to_vec();
    for dev in &devices()[1..] {
        let got = a.to_device(dev).matmul(&b.to_device(dev)).to_vec();
        let square = |x: f32| (x as f64).powi(2);
        let error: f64 = got.iter().zip(&want).map(|(g, w)| square(g - w)).sum();
        let error = (error / want.iter().map(|w| square(*w)).sum::<f64>()).sqrt();
        let limit = if dev.name().contains("matrix products") {
            1e-2
        } else {
            1e-6
        };
        assert!(error < limit, "{dev:?}: relative error {error:e}");
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))] // Browsers have no files.
#[test]
fn parameters_round_trip_through_safetensors() {
    let (cpu, mut rng) = (Device::cpu(), Rng::new(5));
    let path = std::env::temp_dir().join(format!("forja-{}.safetensors", std::process::id()));
    let a = Linear::new(4, 3, true, &mut rng, &cpu);
    io::save_params(&path, &a.params()).unwrap();
    for dev in devices() {
        let b = Linear::new(4, 3, true, &mut rng, &dev);
        io::load_params(&path, &b.params()).unwrap();
        assert_eq!(a.weight.get().to_vec(), b.weight.get().to_vec());
    }
    let wrong = Linear::new(5, 3, true, &mut rng, &cpu);
    let before = wrong.weight.get().to_vec();
    assert!(io::load_params(&path, &wrong.params()).is_err());

    // Whole numbers take fractions only if nothing is lost.
    let counts = Param::new(&Tensor::from_i32(vec![7, 8], &[2], &Device::cpu()));
    let params = [("n".to_string(), counts.clone())];
    for (v, fits) in [([1.7, 2.0], false), ([1.0, 2.0], true)] {
        let file: std::collections::BTreeMap<_, _> = [("n".to_string(), Tensor::from_vec(v.to_vec(), &[2], &Device::cpu()))].into();
        io::save(&path, &file).unwrap();
        assert_eq!(io::load_params(&path, &params).is_ok(), fits);
        assert_eq!(io::Remap::new().load(&file, &params).is_ok(), fits);
        assert_eq!(counts.get().to_vec(), if fits { [1.0, 2.0] } else { [7.0, 8.0] });
    }
    assert_eq!(before, wrong.weight.get().to_vec());
    std::fs::remove_file(path).unwrap();
}

#[test]
#[should_panic(expected = "do not broadcast")]
fn incompatible_shapes_panic() {
    let d = Device::cpu();
    let _ = &Tensor::ones(&[2, 3], &d) + &Tensor::ones(&[2], &d);
}

/// With AVX-512 the CPU takes rows of up to 16 values in one register, longer ones in groups of 32
/// and 16 with a mask for the rest, and rows over 4096 values in place. From 5 * 2^20 values it
/// writes whole cache lines past the cache, joining the end of a row and the start of the next.
/// These shapes reach all of that; rows of 17 and 33 start at every offset within a line. Once on
/// the threads of the backend and once on those of Rayon, which is what a program that calls from
/// its own pool gets.
#[cfg(not(target_arch = "wasm32"))] // Too large for a browser test.
#[test]
fn cpu_softmax_of_every_row_length() {
    softmax_of_every_row_length();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    pool.install(softmax_of_every_row_length);
}

#[cfg(not(target_arch = "wasm32"))]
fn softmax_of_every_row_length() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(11);
    let large = 5 << 20;
    let shapes = (1..=70).map(|n| (5, n)).chain([(5, 4096), (5, 4097), (5, 9000)]);
    let streamed = [17, 33, 300, 4096].map(|n: usize| (large / n + 3, n));
    for (rows, n) in shapes.chain(streamed) {
        let mut x: Vec<f32> = (0..rows * n).map(|_| rng.normal() * 4.0).collect();
        if n > 4 {
            // Two maxima, one value too small to count, and a row with an infinite one.
            (x[1], x[n - 2], x[n - 1]) = (60.0, 60.0, -500.0);
            (x[n], x[n + 3]) = (f32::NEG_INFINITY, x[n + 2]);
            x[2 * n + 4] = f32::INFINITY;
            // Maxima far above the rest, at the end of a row and in the middle of a group of 64:
            // shifting by a smaller value, which gives the same up to rounding, would overflow.
            x[4 * n - 1] = 200.0;
            x[4 * n + n.min(41) - 1] = 200.0;
        }
        let t = Tensor::from_vec(x.clone(), &[rows, n], &cpu);
        let (soft, log) = (t.softmax(1).to_vec(), t.log_softmax(1).to_vec());
        for (r, row) in x.chunks(n).enumerate() {
            let (soft, log) = (&soft[r * n..][..n], &log[r * n..][..n]);
            let m = row.iter().copied().fold(f32::MIN, f32::max) as f64;
            if m.is_infinite() {
                // As PyTorch: nothing is left for the others, and infinity minus itself is NaN.
                for ((&v, s), l) in row.iter().zip(soft).zip(log) {
                    assert!(if v == f32::INFINITY { s.is_nan() && l.is_nan() } else { *s == 0.0 });
                }
                continue;
            }
            let s: f64 = row.iter().map(|&v| (v as f64 - m).exp()).sum();
            for (j, &v) in row.iter().enumerate() {
                let (ws, wl) = ((v as f64 - m).exp() / s, v as f64 - m - s.ln());
                let (gs, gl) = (soft[j] as f64, log[j] as f64);
                let at = (n, r, j);
                assert!((gs - ws).abs() <= 6e-6 * ws + 1e-37, "{at:?}: {gs} for {ws}");
                assert!(wl == gl || (gl - wl).abs() <= 1e-6 * (1.0 + wl.abs()), "{at:?}: {gl} for {wl}");
            }
        }
    }
}

/// The CPU runs softmax, convolutions, pooling and their gradients in one pass each. These sizes
/// reach every branch, twice, so that the second round also writes into reused buffers. One
/// thread packs every block into the memory it used for the one before and accumulates the
/// kernel gradient over all of them; three threads split that gradient into parts.
#[cfg(not(target_arch = "wasm32"))] // Browsers have no threads.
#[test]
fn cpu_softmax_convolution_and_pooling_match_their_definitions() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(5);
    let worst = |got: &Tensor, want: &[f64]| {
        assert_eq!(got.len(), want.len());
        let diff = |(&g, &w): (&f32, &f64)| {
            if g as f64 == w {
                0.0
            } else {
                (g as f64 - w).abs() / (1.0 + w.abs())
            }
        };
        got.to_vec().iter().zip(want).map(diff).fold(0.0, f64::max)
    };
    for threads in [1, 1, 3, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let (rows, n) = (150, 307);
            let mut x: Vec<f32> = (0..rows * n).map(|_| rng.normal() * 4.0).collect();
            (x[3], x[n + 5], x[2 * n]) = (f32::NEG_INFINITY, -500.0, 90.0);
            let (mut soft, mut log) = (Vec::new(), Vec::new());
            for row in x.chunks(n) {
                let m = row.iter().copied().fold(f32::MIN, f32::max) as f64;
                let s: f64 = row.iter().map(|&v| (v as f64 - m).exp()).sum();
                soft.extend(row.iter().map(|&v| (v as f64 - m).exp() / s));
                log.extend(row.iter().map(|&v| v as f64 - m - s.ln()));
            }
            let t = Tensor::from_vec(x, &[rows, n], &cpu);
            assert!(worst(&t.softmax(1), &soft) < 1e-6);
            assert!(worst(&t.log_softmax(1), &log) < 5e-6);
            // The same along the first axis, where whole lines are handled at a time.
            let t = t.transpose(0, 1);
            assert!(worst(&t.softmax(0).transpose(0, 1), &soft) < 1e-6);
            assert!(worst(&t.log_softmax(0).transpose(0, 1), &log) < 5e-6);

            // Several blocks per image, padding wider than the kernel, a kernel that only fits thanks
            // to the padding, and a single image, whose input gradient is split by channels. The
            // gradients are those of `sum(conv * r)`.
            for (xs, ws, stride, pad) in [
                ([3, 8, 37, 41], [7, 8, 3, 4], 1, 2),
                ([3, 8, 37, 41], [7, 8, 3, 4], 2, 1),
                ([2, 3, 20, 19], [4, 3, 5, 2], 3, 0),
                // Kernels one column wide, whose lines are packed in one copy: several blocks,
                // and the padding and stride that rule that out.
                ([2, 6, 1700, 3], [4, 6, 5, 1], 1, 0),
                ([1, 6, 40, 3], [4, 6, 5, 1], 1, 1),
                ([1, 6, 40, 3], [4, 6, 5, 1], 2, 0),
                ([1, 2, 5, 5], [2, 2, 2, 2], 2, 3),
                ([2, 1, 1, 2], [3, 1, 3, 4], 1, 1),
                ([1, 9, 30, 30], [5, 9, 3, 3], 1, 1),
            ] {
                let x = Tensor::randn(&xs, &mut rng, &cpu).requires_grad();
                let w = Tensor::randn(&ws, &mut rng, &cpu).requires_grad();
                let (xv, wv) = (x.to_vec(), w.to_vec());
                let [n, c, h, wd] = xs;
                let [out, _, kh, kw] = ws;
                let (lh, lw) = (
                    (h + 2 * pad - kh) / stride + 1,
                    (wd + 2 * pad - kw) / stride + 1,
                );
                let r = Tensor::randn(&[n, out, lh, lw], &mut rng, &cpu);
                let rv = r.to_vec();
                let mut want = Vec::new();
                let (mut want_gx, mut want_gw) = (vec![0.0f64; xv.len()], vec![0.0f64; wv.len()]);
                for (at, (i, o, y, xo)) in indices(n, out, lh, lw).enumerate() {
                    let mut sum = 0.0f64;
                    for (ch, ky, kx) in
                        (0..c * kh * kw).map(|r| (r / (kh * kw), r / kw % kh, r % kw))
                    {
                        let (iy, ix) = (y * stride + ky, xo * stride + kx);
                        if (pad..h + pad).contains(&iy) && (pad..wd + pad).contains(&ix) {
                            let xi = ((i * c + ch) * h + iy - pad) * wd + ix - pad;
                            let wi = ((o * c + ch) * kh + ky) * kw + kx;
                            sum += xv[xi] as f64 * wv[wi] as f64;
                            want_gx[xi] += rv[at] as f64 * wv[wi] as f64;
                            want_gw[wi] += rv[at] as f64 * xv[xi] as f64;
                        }
                    }
                    want.push(sum);
                }
                let got = x.conv2d(&w, stride, pad);
                assert_eq!(got.shape(), [n, out, lh, lw]);
                let err = worst(&got, &want);
                assert!(err < 1e-4, "conv {xs:?} {ws:?} {stride} {pad}: error {err}");
                let grads = (&got * &r).sum().backward();
                let err = worst(grads.get(&x).unwrap(), &want_gx);
                assert!(
                    err < 1e-4,
                    "input gradient {xs:?} {ws:?} {stride} {pad}: error {err}"
                );
                let err = worst(grads.get(&w).unwrap(), &want_gw);
                assert!(
                    err < 1e-3,
                    "kernel gradient {xs:?} {ws:?} {stride} {pad}: error {err}"
                );
                // The kernel gradient alone, as for a first layer.
                let only = (&x.detach().conv2d(&w, stride, pad) * &r).sum().backward();
                assert!(only.get(&x).is_none());
                assert!(worst(only.get(&w).unwrap(), &want_gw) < 1e-3);
            }

            // Pooling of small integers, so that windows have ties, which share the gradient.
            for (xs, size, stride) in [
                ([2, 3, 9, 8], 2, 2),
                ([2, 3, 9, 11], 3, 2),
                ([4, 40, 30, 31], 3, 1),
            ] {
                let [n, c, h, wd] = xs;
                let xv: Vec<f32> = (0..n * c * h * wd)
                    .map(|_| (rng.normal() * 1.5).round())
                    .collect();
                let x = Tensor::from_vec(xv.clone(), &xs, &cpu).requires_grad();
                let (lh, lw) = ((h - size) / stride + 1, (wd - size) / stride + 1);
                let r = Tensor::randn(&[n, c, lh, lw], &mut rng, &cpu);
                let rv = r.to_vec();
                let (mut want, mut want_gx) = (Vec::new(), vec![0.0f64; xv.len()]);
                for (at, (i, ch, y, xo)) in indices(n, c, lh, lw).enumerate() {
                    let window: Vec<usize> = (0..size * size)
                        .map(|j| {
                            ((i * c + ch) * h + y * stride + j / size) * wd + xo * stride + j % size
                        })
                        .collect();
                    let m = window.iter().map(|&j| xv[j]).fold(f32::MIN, f32::max);
                    let ties: Vec<_> = window.into_iter().filter(|&j| xv[j] == m).collect();
                    for &j in &ties {
                        want_gx[j] += rv[at] as f64 / ties.len() as f64;
                    }
                    want.push(m as f64);
                }
                let got = x.max_pool2d(size, stride);
                assert_eq!(worst(&got, &want), 0.0, "pool {xs:?} {size} {stride}");
                let gx = (&got * &r).sum().backward();
                let err = worst(gx.get(&x).unwrap(), &want_gx);
                assert!(
                    err < 1e-6,
                    "pool gradient {xs:?} {size} {stride}: error {err}"
                );
            }
        });
    }
}

/// Every index of a 4-D array in row-major order.
fn indices(
    a: usize,
    b: usize,
    c: usize,
    d: usize,
) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..a * b * c * d).map(move |i| (i / (b * c * d), i / (c * d) % b, i / d % c, i % d))
}
