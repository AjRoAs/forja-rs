//! Chains of operations in one generated kernel must give the bits that they give one by one.

use forja::backend::fusion::Counts;
use forja::custom::{Kernel, Wgsl};
use forja::nn::{LayerNorm, Linear, Module, TransformerBlock};
use forja::optim::AdamW;
#[cfg(not(target_arch = "wasm32"))]
use forja::profile::{Phase, Profile, scope};
use forja::{DType, Device, Fusion, Rng, Status, Tensor, no_grad};
#[cfg(not(target_arch = "wasm32"))]
use forja::{Error, attempt};
use std::sync::{Mutex, MutexGuard};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// A browser has no environment, so there the variable is read when the test is compiled.
fn test_devices() -> Option<String> {
    let fixed = option_env!("FORJA_TEST_DEVICES").filter(|_| cfg!(target_arch = "wasm32"));
    std::env::var("FORJA_TEST_DEVICES").ok().or(fixed.map(String::from))
}

/// The devices that fuse, all by default. The mode belongs to the device, so one test at a time.
fn devices() -> (MutexGuard<'static, ()>, Vec<Device>) {
    static ONE: Mutex<()> = Mutex::new(());
    let guard = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let ids: Vec<String> = match test_devices() {
        Some(only) => only.split(',').map(String::from).collect(),
        None => (Device::list().into_iter())
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    let open = ids.iter().map(|id| Device::open(id).unwrap());
    let fuse = open.filter(|d| d.fusion_counts().is_some()).collect();
    (guard, fuse)
}

/// The results of `f` in one mode, and what ran.
fn run(d: &Device, mode: Fusion, f: impl Fn(&Device) -> Vec<Tensor>) -> (Vec<Vec<i32>>, Counts) {
    let before = d.fusion_counts().unwrap();
    let old = d.set_fusion(mode);
    let out = f(d).iter().map(bits).collect();
    d.set_fusion(old);
    let after = d.fusion_counts().unwrap();
    let ran = Counts {
        kernels: after.kernels - before.kernels,
        fused: after.fused - before.fused,
        single: after.single - before.single,
    };
    (out, ran)
}

/// The stored words, with one pattern for every NaN.
fn bits(t: &Tensor) -> Vec<i32> {
    let words = t.to_bytes();
    let words = words.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()));
    let nan = |w: i32| t.dtype() == DType::F32 && f32::from_bits(w as u32).is_nan();
    words.map(|w| if nan(w) { 0x7fc0_0000 } else { w }).collect()
}

/// Checks that both modes agree, and returns what ran with fusion.
fn check(d: &Device, what: &str, f: impl Fn(&Device) -> Vec<Tensor>) -> Counts {
    let (want, _) = run(d, Fusion::Off, &f);
    let (got, ran) = run(d, Fusion::Wait, &f);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.len(), w.len());
        if let Some(at) = (0..w.len()).find(|&k| g[k] != w[k]) {
            let show = |v: i32| format!("{v:#x} ({:e})", f32::from_bits(v as u32));
            let off = g.iter().zip(w).filter(|(g, w)| g != w).count();
            panic!(
                "{what} on {d:?}: element {at} of result {i} is {} fused and {} alone; {off} of {} differ",
                show(g[at]),
                show(w[at]),
                w.len()
            );
        }
    }
    ran
}

/// Ordinary values and those where formulas change or fail.
fn floats(d: &Device) -> (Tensor, Tensor) {
    let odd = [
        0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, -3.0, 1e-3, -1e-3, 1e-30, 1e30, -1e30, 80.0, -80.0, 100.0, 15.5,
        f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, f32::MIN_POSITIVE, 0.999_999_9, 1.000_000_1,
    ];
    let mut rng = Rng::new(5);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for a in odd {
        for b in odd {
            x.push(a);
            y.push(b);
        }
    }
    for scale in [1.0, 10.0, 1e-2] {
        for _ in 0..500 {
            x.push(rng.normal() * scale);
            y.push(rng.normal() * scale);
        }
    }
    let n = x.len();
    (Tensor::from_vec(x, &[n], d), Tensor::from_vec(y, &[n], d))
}

/// Every operation in the middle of a chain, where a compiler could join it with its neighbours.
#[test]
fn operations_keep_their_bits_in_a_chain() {
    type Op = (&'static str, fn(&Tensor, &Tensor) -> Tensor);
    let ops: [Op; 52] = [
        ("neg", |x, _| x.neg()),
        ("exp", |x, _| x.exp()),
        ("ln", |x, _| x.ln()),
        ("sqrt", |x, _| x.sqrt()),
        ("abs", |x, _| x.abs()),
        ("tanh", |x, _| x.tanh()),
        ("sigmoid", |x, _| x.sigmoid()),
        ("relu", |x, _| x.relu()),
        ("step", |x, _| x.step()),
        ("gelu", |x, _| x.gelu()),
        ("gelu gradient", |x, _| {
            let x = x.requires_grad();
            x.gelu().sum().backward().get(&x).unwrap().clone()
        }),
        ("add scalar", |x, _| x + 0.1),
        ("mul scalar", |x, _| x * 0.1),
        ("pow scalar", |x, _| x.powf(1.7)),
        ("whole pow scalar", |x, _| x.powf(3.0)),
        ("sin", |x, _| x.sin()),
        ("cos", |x, _| x.cos()),
        ("erf", |x, _| x.erf()),
        ("erfc", |x, _| x.erfc()),
        ("floor", |x, _| x.floor()),
        ("softplus", |x, _| x.softplus()),
        ("mish", |x, _| x.mish()),
        ("selu", |x, _| x.selu()),
        ("silu", |x, _| x.silu()),
        ("exact gelu", |x, _| x.gelu_erf()),
        ("clamp", |x, _| x.clamp(-0.3, 0.8)),
        ("round", |x, _| x.round()),
        ("log1p", |x, _| x.abs().log1p()),
        ("tan", |x, _| x.tan()),
        ("sinh", |x, _| x.sinh()),
        ("asinh", |x, _| x.asinh()),
        ("acosh", |x, _| x.acosh()),
        ("silu gradient", |x, _| {
            let x = x.requires_grad();
            x.silu().sum().backward().get(&x).unwrap().clone()
        }),
        ("hypot", |x, y| x.hypot(y)),
        ("remainder", |x, y| x.remainder(y)),
        ("logaddexp", |x, y| x.logaddexp(y)),
        ("asin", |x, _| x.asin()),
        ("atanh", |x, _| x.atanh()),
        ("add", |x, y| x + y),
        ("sub", |x, y| x - y),
        ("mul", |x, y| x * y),
        ("div", |x, y| x / y),
        ("max", |x, y| x.maximum(y)),
        ("min", |x, y| x.minimum(y)),
        ("pow", |x, y| x.pow(y)),
        ("atan2", |x, y| x.atan2(y)),
        ("fmod", |x, y| x.fmod(y)),
        ("eq", |x, y| x.eq(y).to_dtype(DType::F32)),
        ("lt", |x, y| x.lt(y).to_dtype(DType::F32)),
        ("le", |x, y| x.le(y).to_dtype(DType::F32)),
        ("where", |x, y| Tensor::where_(&x.gt(0.0), x, y)),
        ("truncate", |x, _| x.to_dtype(DType::I32).to_dtype(DType::F32)),
    ];
    let (_one, devices) = devices();
    for d in devices {
        let (x, y) = floats(&d);
        for (name, op) in ops {
            let ran = check(&d, name, |_| {
                // A product goes in and a sum comes out: the usual pair to join.
                let z = op(&(&x * &y), &(&y * 1.5));
                vec![&(&z * &x) + &y, &op(&x, &y) + &(&z - &y)]
            });
            assert!(ran.kernels > 0, "{name} did not fuse on {d:?}");
        }
    }
}

/// Reductions read a chain in the order in which they read a tensor: rows of whole registers and
/// others, long lines in parts, and columns.
#[test]
fn reductions_keep_their_bits_in_a_chain() {
    type Reduction = (&'static str, fn(&Tensor) -> Tensor);
    let (_one, devices) = devices();
    for d in &devices {
        for shape in [[33, 1024, 1], [7, 131, 1], [1, 100_000, 1], [2, 300, 5], [3, 50, 40], [4, 9, 1]] {
            let x = Tensor::randn(&shape, &mut Rng::new(5), d);
            let y = Tensor::randn(&[shape[0], 1, 1], &mut Rng::new(6), d);
            let reduce: [Reduction; 9] = [
                ("sum", |t| t.sum_axis(1)),
                ("mean", |t| t.mean_axis(1)),
                ("max", |t| t.max_axis(1)),
                ("min", |t| t.min_axis(1)),
                ("prod", |t| t.prod_axis(1)),
                ("L2", |t| t.vector_norm(2.0, &[1])),
                ("L2.5", |t| t.vector_norm(2.5, &[1])),
                ("var", |t| t.var(1, 1)),
                ("logsumexp", |t| t.logsumexp_axis(1)),
            ];
            for (name, f) in reduce {
                // A product before a sum, which a compiler would like to join.
                let ran = check(d, &format!("{name} of {shape:?}"), |_| no_grad(|| vec![f(&(&(&x * &y) * 1.1))]));
                assert!(ran.single == 0 && ran.fused >= 3, "{name} of {shape:?} on {d:?} ran alone: {ran:?}");
            }
        }
    }
}

#[test]
fn integers_keep_their_bits_in_a_chain() {
    type Op = (&'static str, fn(&Tensor, &Tensor) -> Tensor);
    let ops: [Op; 14] = [
        ("add", |x, y| x + y),
        ("sub", |x, y| x - y),
        ("mul", |x, y| x * y),
        ("max", |x, y| x.maximum(y)),
        ("min", |x, y| x.minimum(y)),
        ("pow", |x, y| x.pow(y)),
        ("fmod", |x, y| x.fmod(y)),
        ("and", |x, y| x & y),
        ("or", |x, y| x | y),
        ("xor", |x, y| x ^ y),
        ("shl", |x, y| x << y),
        ("shr", |x, y| x >> y),
        ("abs", |x, _| x.abs()),
        ("to float and back", |x, _| (&x.to_dtype(DType::F32) * 0.5).to_dtype(DType::I32)),
    ];
    let (_one, devices) = devices();
    for d in devices {
        let odd = [0, 1, -1, 2, -2, 7, -7, 31, 32, 33, i32::MAX, i32::MIN, i32::MIN + 1, 1 << 24, 123_456_789];
        let pairs = || odd.iter().flat_map(|&a| odd.iter().map(move |&b| (a, b)));
        let n = odd.len() * odd.len();
        let x = Tensor::from_i32(pairs().map(|p| p.0).collect(), &[n], &d);
        let y = Tensor::from_i32(pairs().map(|p| p.1).collect(), &[n], &d);
        for (name, op) in ops {
            let ran = check(&d, name, |_| vec![op(&(&x + &y), &y), &op(&x, &y) - &x]);
            assert!(ran.kernels > 0, "{name} did not fuse on {d:?}");
        }
    }
}

/// Random chains over random shapes: operands read out of order, reductions in the middle, results
/// used twice, kept or dropped.
#[test]
fn random_chains_keep_their_bits() {
    let (_one, devices) = devices();
    for d in devices {
        let mut total = Counts::default();
        for seed in 0..150 {
            let ran = check(&d, &format!("chain {seed}"), |d| random_chain(seed, d));
            total.kernels += ran.kernels;
            total.fused += ran.fused;
        }
        assert!(total.kernels > 150 && total.fused > 3 * total.kernels, "{total:?} on {d:?}");
    }
}

fn random_chain(seed: u64, d: &Device) -> Vec<Tensor> {
    let mut rng = Rng::new(seed);
    let rank = 1 + rng.below(4);
    let full: Vec<usize> = (0..rank).map(|_| [1, 2, 3, 5, 8, 70, 130][rng.below(if rank > 2 { 5 } else { 7 })]).collect();
    // Some axes of size 1, to broadcast.
    let part = |rng: &mut Rng| -> Vec<usize> { full.iter().map(|&n| if rng.below(3) == 0 { 1 } else { n }).collect() };
    let mut all: Vec<Tensor> = Vec::new();
    for _ in 0..3 {
        let shape = part(&mut rng);
        all.push(Tensor::randn(&shape, &mut rng, d));
    }
    let mut kept = Vec::new();
    for _ in 0..4 + rng.below(30) {
        let any = |rng: &mut Rng| all[rng.below(all.len())].clone();
        let (x, y) = (any(&mut rng), any(&mut rng));
        let axis = rng.below(rank);
        let z = match rng.below(16) {
            0 | 1 => &x + &y,
            2 | 3 => &x * &y,
            4 => &x - &y,
            5 => &x / &(&y.square() + 1.0),
            6 => x.tanh(),
            7 => &x * rng.normal(),
            8 => &x + rng.normal(),
            9 => x.sigmoid(),
            10 => x.expand(&full),
            11 => x.sum_axis(axis as isize),
            12 => x.max_axis(axis as isize),
            13 => x.mean_axis(axis as isize),
            14 => {
                // Another place of the same axis, at the size it had.
                let n = x.shape()[axis];
                let k = rng.below(n);
                Tensor::cat(&[&x.narrow(axis as isize, k, n - k), &x.narrow(axis as isize, 0, k)][..1 + (k > 0) as usize], axis as isize)
            }
            _ => {
                // The selection cuts the chain: with tensors of one shape it has a kernel of its own,
                // faster than what it could join. Then as many operations as it used to be made of.
                let z = Tensor::where_(&x.lt(&y), &x, &y);
                &(&(&z - 0.5) * &x).tanh() + &(&y * &z)
            }
        };
        if rng.below(5) == 0 {
            kept.push(z.clone());
        }
        let at = rng.below(all.len());
        if all.len() < 6 { all.push(z) } else { all[at] = z }
    }
    kept.extend(all);
    kept
}

/// Views that read across rows go in the kernel of what uses them: a copy first is a second pass over
/// the memory.
#[test]
fn views_across_rows_need_no_copy() {
    let (_one, devices) = devices();
    for d in devices {
        let x = Tensor::randn(&[3, 70, 90, 4], &mut Rng::new(8), &d);
        type View = (&'static str, fn(&Tensor) -> Tensor);
        let views: [View; 5] = [
            ("transpose", |x| x.transpose(1, 2)),
            ("permute", |x| x.permute(&[0, 3, 1, 2])),
            ("pixel shuffle", |x| x.reshape(&[3, 40, 90, 7]).pixel_shuffle(2)),
            ("every other", |x| x.slice(&forja::s![.., 1..;2, 0..;2, 3])),
            ("diagonal", |x| x.diagonal()),
        ];
        for (name, view) in views {
            let ran = check(&d, name, |d| vec![view(&x.to_device(d)) * 2.0]);
            assert_eq!(ran, Counts { kernels: 1, fused: 2, single: 0 }, "{name} on {d:?}");
            // The same view twice, and with another operand.
            let ran = check(&d, name, |d| {
                let v = view(&x.to_device(d));
                vec![&v.tanh() + &(&v * &v)]
            });
            assert_eq!(ran.kernels, 1, "{name} on {d:?}: {ran:?}");
        }
    }
}

/// Parts of a buffer, such as one of several statistics per channel, are read where they are, also when each value goes
/// to many results, and when no kernel joins the operations.
#[test]
fn runs_are_read_where_they_are() {
    let (_one, devices) = devices();
    for d in devices {
        let all = Tensor::randn(&[4 * 7], &mut Rng::new(3), &d);
        let x = Tensor::randn(&[3, 7, 5], &mut Rng::new(4), &d);
        let part = |d: &Device, i: usize| all.to_device(d).narrow(0, 7 * i, 7).reshape(&[7, 1]);
        let ran = check(&d, "a mean and a scale", |d| vec![&(&x.to_device(d) - &part(d, 1)) * &part(d, 3)]);
        assert_eq!((ran.kernels, ran.single), (1, 0), "{d:?}: {ran:?}");
        // One operation, which runs without a kernel of its own.
        check(&d, "one sum", |d| vec![&x.to_device(d) + &part(d, 2)]);
        check(&d, "one maximum", |d| vec![part(d, 2).maximum(&x.to_device(d))]);
        check(&d, "two parts", |d| vec![&part(d, 1) * &part(d, 2).reshape(&[1, 7])]);
        check(&d, "part of a pending result", |d| {
            vec![&x.to_device(d) + &(&all.to_device(d) * 2.0).narrow(0, 7, 7).reshape(&[7, 1])]
        });
    }
}

/// The first elements of a narrow type convert without a copy of them, which was a launch more for each number read.
#[test]
fn first_elements_convert_where_they_are() {
    let (_one, devices) = devices();
    for d in devices {
        let x = Tensor::randn(&[300], &mut Rng::new(6), &d);
        for ty in [DType::Bool, DType::U8, DType::F16, DType::BF16] {
            let y = if ty == DType::U8 { (&x.abs() * 20.0).to_dtype(ty) } else { x.to_dtype(ty) };
            let whole = bits(&y.to_dtype(DType::F32));
            for (at, n) in [(0, 1), (0, 3), (0, 4), (0, 129), (4, 5), (1, 2), (299, 1)] {
                let before = d.fusion_counts().unwrap().single;
                let old = d.set_fusion(Fusion::Wait);
                let part = y.narrow(0, at, n).to_dtype(DType::F32);
                let copies = d.fusion_counts().unwrap().single - before;
                let got = bits(&part);
                d.set_fusion(old);
                assert_eq!(got, whole[at..at + n], "{n} from {at} of {ty:?} on {d:?}");
                assert!(at > 0 || copies == 0, "{n} of {ty:?} on {d:?} were copied");
            }
        }
    }
}

#[test]
fn reductions_take_the_chain_before_them() {
    let (_one, devices) = devices();
    for d in devices {
        for n in [1, 63, 64, 65, 1000] {
            let x = Tensor::randn(&[3, n, 5], &mut Rng::new(1), &d);
            let y = Tensor::randn(&[3, n, 5], &mut Rng::new(2), &d);
            let ran = check(&d, "mean of squares", |_| vec![(&x - &y).square().sum_axis(1)]);
            assert_eq!((ran.kernels, ran.fused, ran.single), (1, 3, 0), "{n} elements on {d:?}");
            check(&d, "other reductions", |_| {
                let z = &(&x * &y) + 0.5;
                vec![z.max_axis(1), z.min_axis(1), z.prod_axis(1), z.sum_axis(0), z.sum_axis(2), z.sum()]
            });
        }
    }
}

/// What the module promises about when things run.
#[test]
fn kernels_run_once_and_only_if_needed() {
    let (_one, devices) = devices();
    for d in devices {
        let x = Tensor::randn(&[100], &mut Rng::new(1), &d);
        let ran = check(&d, "five operations", |_| vec![&(&(&x * 2.0).exp() + &x).tanh() - 1.0]);
        assert_eq!((ran.kernels, ran.fused, ran.single), (1, 5, 0), "{d:?}");

        // Never read.
        let ran = check(&d, "dropped", |_| {
            let _ = (&x * 2.0).exp();
            vec![&x + 1.0]
        });
        assert_eq!((ran.kernels, ran.single), (0, 1), "{d:?}");

        // Somebody holds the middle: the same kernel stores it.
        let ran = check(&d, "kept", |_| {
            let middle = (&x * 2.0).exp();
            let last = &middle + &x;
            vec![last, middle]
        });
        assert_eq!((ran.kernels, ran.fused, ran.single), (1, 3, 0), "{d:?}");

        // Chains longer than a kernel.
        check(&d, "long", |_| {
            let mut y = x.clone();
            for i in 0..200 {
                y = &(&y * 0.9) + &(&x * i as f32);
            }
            vec![y]
        });
        // As many uses of each result as doubling allows.
        check(&d, "doubling", |_| vec![(0..60).fold(x.clone(), |y, _| &(&y + &y) * 0.5)]);
    }
}

/// Kernels from outside, and results written in place, see finished values.
#[test]
fn other_kernels_read_pending_results() {
    let kernel = Kernel {
        name: "fusion_test_double".into(),
        c: Some("KERNEL fusion_test_double(GLOBAL float* o, GLOBAL const float* a, Params p) { ITEM; o[i] = 2.0f * a[i]; }".into()),
        wgsl: Some(Wgsl {
            output: "f32".into(),
            inputs: vec!["f32".into()],
            body: "o[i] = 2.0 * a[i];".into(),
            functions: String::new(),
        }),
        ..Kernel::default()
    };
    let (_one, devices) = devices();
    for d in devices {
        let x = Tensor::randn(&[4, 100], &mut Rng::new(1), &d);
        check(&d, "custom kernel", |_| {
            let y = &(&x * 3.0) + 1.0;
            let z = Tensor::launch(&kernel, &[&y], &[], &[4, 100], DType::F32);
            z.map(|z| vec![&z.exp() - &y]).unwrap_or_default()
        });
        // Pending views of the cache must not see what is written later.
        check(&d, "cache", |_| {
            let mut cache = forja::nn::KvCache::new();
            let row = |i: usize| &(&Tensor::randn(&[1, 2, 1, 8], &mut Rng::new(i as u64), &x.device().clone()) * 2.0) + 1.0;
            let mut seen = Vec::new();
            for i in 0..5 {
                let (k, v) = no_grad(|| cache.append(&row(i), &row(i + 10)));
                seen.push(&k * 2.0);
                seen.push(&v + 1.0);
            }
            seen
        });
    }
}

/// Training steps: gradients, results that the graph keeps, optimizer states. `AdamW` updates in place with a
/// kernel of its own, and with `amsgrad` by basic operations, which are the ones that fuse.
#[test]
fn training_keeps_its_bits() {
    let (_one, devices) = devices();
    for (d, amsgrad) in devices.into_iter().flat_map(|d| [(d.clone(), false), (d, true)]) {
        let ran = check(&d, "training", |d| {
            let mut rng = Rng::new(1);
            let block = TransformerBlock::new(16, 2, true, &mut rng, d);
            let (norm, head) = (LayerNorm::new(16, d), Linear::new(16, 5, true, &mut rng, d));
            let params: Vec<_> = [block.params(), norm.params(), head.params()].concat();
            let mut opt = AdamW::new(params.clone(), 1e-2, 1e-2);
            opt.amsgrad = amsgrad;
            let x = Tensor::randn(&[3, 7, 16], &mut rng, d);
            let y: Vec<u32> = (0..21).map(|i| i % 5).collect();
            let mut out = Vec::new();
            for _ in 0..3 {
                let logits = head.forward(&norm.forward(&block.forward(&x))).reshape(&[21, 5]);
                let loss = logits.cross_entropy(&y);
                opt.step(&loss.backward());
                out.push(loss.detach());
            }
            out.extend(params.iter().map(|(_, p)| p.get()));
            out
        });
        assert!(!amsgrad || ran.fused > 4 * ran.kernels, "{ran:?} on {d:?}");
    }
}

/// By default a chain changes from one way to the other in the middle of a program.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn kernels_built_on_the_way_change_nothing() {
    let (_one, devices) = devices();
    for d in devices {
        // A chain that no other test has.
        let x = Tensor::randn(&[1000], &mut Rng::new(1), &d);
        let chain = || (0..9).fold(x.clone(), |y, _| &(&y.sin() * &x) + 0.25);
        let (want, _) = run(&d, Fusion::Off, |_| vec![chain()]);
        let start = std::time::Instant::now();
        loop {
            let (got, ran) = run(&d, Fusion::On, |_| vec![chain()]);
            assert_eq!(got, want, "{d:?}");
            if ran.kernels > 0 {
                break;
            }
            assert!(start.elapsed().as_secs() < 60, "no kernel after a minute on {d:?}");
        }
    }
}

/// Several threads that need the same pending results.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn threads_share_pending_results() {
    let (_one, devices) = devices();
    for d in devices {
        let old = d.set_fusion(Fusion::Wait);
        let x = Tensor::randn(&[500], &mut Rng::new(1), &d);
        for _ in 0..20 {
            let middle = (&x * 0.5).exp();
            let ends = [&middle + &x, &middle * &x, middle.tanh(), middle.sum()];
            let read = |t: &Tensor| t.to_vec();
            let together: Vec<Vec<f32>> = std::thread::scope(|s| {
                let handles: Vec<_> = ends.iter().map(|t| s.spawn(move || read(t))).collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let again: Vec<Vec<f32>> = ends.iter().map(read).collect();
            assert_eq!(together, again);
        }
        d.set_fusion(old);
    }
}

/// Waiting for the device, or for its failures, runs what is pending.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn waiting_runs_what_is_pending() {
    let (_one, devices) = devices();
    for d in devices {
        let old = d.set_fusion(Fusion::Wait);
        let x = Tensor::randn(&[100], &mut Rng::new(1), &d);
        let waits: [(&str, &dyn Fn()); 3] = [
            ("sync", &|| d.sync().unwrap()),
            ("flush", &|| d.flush().unwrap()),
            ("attempt", &|| attempt(|| ()).unwrap()),
        ];
        for (what, wait) in waits {
            let middle = (&x * 2.0).exp();
            let last = &middle + &x;
            let before = d.fusion_counts().unwrap();
            wait();
            let after = d.fusion_counts().unwrap();
            assert_eq!((after.kernels - before.kernels, after.fused - before.fused), (1, 3), "{what} on {d:?}");
            last.to_vec();
            middle.to_vec();
            assert_eq!(d.fusion_counts().unwrap(), after, "{what} on {d:?} left something");
        }

        // The failure belongs to the attempt that asked for the result, not to who reads it.
        let used = d.memory_usage().unwrap().used;
        assert!(d.limit_memory(Some(used + (8 << 20))));
        let large = attempt(|| &Tensor::ones(&[1], &d).expand(&[16 << 20]) * 2.0);
        assert!(d.limit_memory(None));
        assert!(matches!(large, Err(Error::OutOfMemory(_))), "{:?} on {d:?}", large.err());
        assert_eq!((&x + 1.0).to_vec().len(), 100, "{d:?} after a failure");
        d.set_fusion(old);
    }
}

/// A result that could not be computed for lack of memory is computed later.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn a_pending_result_survives_a_failure() {
    let (_one, devices) = devices();
    for d in devices {
        let old = d.set_fusion(Fusion::Wait);
        let x = Tensor::randn(&[4 << 20], &mut Rng::new(1), &d);
        let y = &(&x * 2.0) + 1.0;
        d.release_memory().unwrap();
        let used = d.memory_usage().unwrap().used;
        assert!(d.limit_memory(Some(used + (1 << 20))));
        let failed = attempt(|| y.to_vec());
        assert!(d.limit_memory(None));
        assert!(matches!(failed, Err(Error::OutOfMemory(_))), "{d:?}");
        let want: Vec<f32> = x.to_vec().iter().map(|v| v * 2.0 + 1.0).collect();
        assert_eq!(y.to_vec(), want, "{d:?}");
        d.set_fusion(old);
    }
}

/// The time of a fused kernel goes to the parts of the program that asked for its operations.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn a_profile_splits_a_fused_kernel() {
    let (_one, devices) = devices();
    for d in devices {
        let old = d.set_fusion(Fusion::Wait);
        let x = Tensor::randn(&[1 << 20], &mut Rng::new(1), &d);
        let program = || {
            let a = scope("a", || (&x * 2.0).exp().tanh());
            let b = scope("b", || &a + &x);
            scope("reader", || b.to_vec())
        };
        let want = program();
        let (got, r) = Profile::new(&d).run(program).unwrap();
        d.set_fusion(old);
        assert_eq!(got, want, "{d:?}");
        let rows: Vec<_> = r.kernels.iter().filter(|k| k.kernel.starts_with("chain of 4 ")).collect();
        let of = |layer: &str| *rows.iter().find(|k| k.layer == layer).unwrap_or_else(|| panic!("no {layer} on {d:?}\n{r}"));
        let (a, b) = (of("a"), of("b"));
        assert_eq!((rows.len(), a.launches, b.launches), (2, 0, 1), "{d:?}\n{r}");
        assert!(a.seconds > 0.0 && (a.seconds - 3.0 * b.seconds).abs() < 1e-3 * a.seconds, "{d:?}\n{r}");
        assert!(rows.iter().all(|k| k.phase == Phase::Forward));
    }
}
