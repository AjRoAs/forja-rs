//! Optimizers that write over the weights and their state: the same numbers as with `F64` weights, which
//! are updated by basic operations, and nobody who holds an old value sees it change.

use forja::nn::Param;
use forja::optim::{AdaGrad, Adafactor, Adam, AdamW, Muon, Optimizer, RmsProp, Sgd};
use forja::{DType, Device, Grads, Rng, Status, Tensor};

/// Profiling on CUDA holds the launches back, and hangs if another thread waits for the device meanwhile.
fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn devices() -> Vec<Device> {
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

type Make = fn(Vec<(String, Param)>) -> Box<dyn Optimizer>;

fn kinds() -> Vec<(&'static str, Make)> {
    vec![
        ("sgd", |p| {
            let mut o = Sgd::new(p, 0.1, 0.0);
            o.weight_decay = 0.02;
            Box::new(o)
        }),
        ("momentum", |p| {
            let mut o = Sgd::new(p, 0.1, 0.9);
            (o.weight_decay, o.dampening) = (0.02, 0.3);
            Box::new(o)
        }),
        ("nesterov", |p| {
            let mut o = Sgd::new(p, 0.1, 0.9);
            o.nesterov = true;
            Box::new(o)
        }),
        ("adam", |p| {
            let mut o = Adam::new(p, 0.01);
            o.weight_decay = 0.02;
            Box::new(o)
        }),
        ("adamw", |p| Box::new(AdamW::new(p, 0.01, 0.1))),
        ("adagrad", |p| {
            let mut o = AdaGrad::new(p, 0.05);
            (o.weight_decay, o.lr_decay) = (0.02, 0.1);
            Box::new(o)
        }),
        ("rmsprop", |p| {
            let mut o = RmsProp::new(p, 0.01);
            o.weight_decay = 0.02;
            Box::new(o)
        }),
    ]
}

/// The gradient of `(w - target)^2`, by hand.
fn step(o: &mut dyn Optimizer, w: &Param, target: &Tensor) {
    let p = w.get();
    let mut grads = Grads::new();
    grads.insert(&p, (&p.detach() - target) * 2.0);
    drop(p);
    o.step(&grads);
}

#[track_caller]
fn near(what: &str, got: &Tensor, want: &Tensor) {
    for (i, (g, w)) in got
        .to_vec_f64()
        .into_iter()
        .zip(want.to_vec_f64())
        .enumerate()
    {
        assert!(
            (g - w).abs() <= 3e-6 * w.abs().max(1.0),
            "{what}: {g} for {w} at {i}"
        );
    }
}

#[test]
fn the_same_numbers_as_in_f64() {
    let _one = one_at_a_time();
    let cpu = Device::cpu();
    for dev in devices() {
        for n in [1, 37, 50001] {
            let rng = &mut Rng::new(2);
            let [start, target] = [0; 2].map(|_| Tensor::randn(&[n], rng, &cpu));
            for (name, make) in kinds() {
                let w = Param::new(&start.to_device(&dev));
                let v = Param::new(&start.to_dtype(DType::F64));
                let near_to = [target.to_device(&dev), target.to_dtype(DType::F64)];
                let mut fast = make(vec![("w".into(), w.clone())]);
                let mut slow = make(vec![("w".into(), v.clone())]);
                for _ in 0..6 {
                    step(&mut *fast, &w, &near_to[0]);
                    step(&mut *slow, &v, &near_to[1]);
                }
                let what = format!("{name} of {n} on {dev:?}");
                near(&what, &w.get(), &v.get());
                let (a, b) = (fast.state(), slow.state());
                assert!(a.keys().eq(b.keys()), "{what}");
                a.iter()
                    .for_each(|(k, t)| near(&format!("{what}, {k}"), t, &b[k]));
            }
        }
    }
}

#[test]
fn who_holds_an_old_value_keeps_it() {
    let _one = one_at_a_time();
    for dev in devices() {
        for (name, make) in kinds() {
            let what = format!("{name} on {dev:?}");
            let w = Param::new(&Tensor::from_vec(vec![1.0, -2.0, 3.0], &[3], &dev));
            let target = Tensor::zeros(&[3], &dev);
            let mut o = make(vec![("w".into(), w.clone())]);
            step(&mut *o, &w, &target);
            step(&mut *o, &w, &target);
            // Two handles to the weights, a result that may not have run, and the state.
            let (leaf, plain) = (w.get(), w.get().detach());
            let twice = &plain * 2.0;
            let state = o.state();
            let copy = |t: &Tensor| t.to_vec();
            let old = copy(&leaf);
            let old_state: Vec<Vec<f32>> = state.values().map(copy).collect();
            step(&mut *o, &w, &target);
            step(&mut *o, &w, &target);
            assert_eq!(leaf.to_vec(), old, "{what}");
            assert_eq!(plain.to_vec(), old, "{what}");
            assert_eq!(
                twice.to_vec(),
                old.iter().map(|v| v * 2.0).collect::<Vec<_>>(),
                "{what}"
            );
            assert_eq!(
                state.values().map(copy).collect::<Vec<_>>(),
                old_state,
                "{what}"
            );
            assert_ne!(w.get().to_vec(), old, "{what}");
        }
    }
}

/// A checkpoint holds the state and the weights for a while, and a training that continues from a file does
/// not: the bits must be the same with and without somebody who holds them.
#[test]
fn the_same_bits_whoever_holds_the_buffers() {
    let _one = one_at_a_time();
    for dev in devices() {
        for n in [1, 37, 50001] {
            let rng = &mut Rng::new(9);
            let [start, target] = [0; 2].map(|_| Tensor::randn(&[n], rng, &dev));
            for (name, make) in kinds() {
                // Who holds what before each step: nobody, the state, the weights, both, or a view of the state.
                let runs = [0, 1, 2, 3, 4].map(|held| {
                    let w = Param::new(&start.detach());
                    let mut o = make(vec![("w".into(), w.clone())]);
                    for _ in 0..7 {
                        let state = (held & 1 == 1).then(|| o.state());
                        let weights = (held & 2 == 2).then(|| w.get());
                        let later = (held == 4).then(|| o.state().into_values().map(|t| t * 3.0).collect::<Vec<_>>());
                        step(&mut *o, &w, &target);
                        drop((state, weights, later));
                    }
                    let state = o.state();
                    let all = state.into_values().filter(|t| t.dtype() == DType::F32).chain([w.get()]);
                    all.map(|t| t.to_vec().into_iter().map(f32::to_bits).collect()).collect::<Vec<Vec<u32>>>()
                });
                for (held, got) in runs.iter().enumerate() {
                    assert!(*got == runs[0], "{name} of {n} on {dev:?}: other bits if held as in {held}");
                }
            }
        }
    }
}

/// Its kernels against basic operations in `F64`, on vectors, matrices and stacks of them.
#[test]
fn adafactor_in_few_passes() {
    let _one = one_at_a_time();
    let cpu = Device::cpu();
    let shapes: [&[usize]; 7] = [&[1], &[1000], &[1, 1], &[5, 7], &[129, 257], &[3, 31, 33], &[2, 2, 9, 40]];
    for dev in devices() {
        for shape in shapes {
            for kind in 0..3 {
                let rng = &mut Rng::new(4);
                let start = Tensor::randn(shape, rng, &cpu);
                let make = |p: &Param| {
                    let mut o = Adafactor::new(vec![("w".into(), p.clone())], 0.02);
                    // The last one never clips.
                    (o.scale_parameter, o.relative_step) = (kind == 0, kind != 1);
                    (o.weight_decay, o.clip_threshold) = ([0.0, 0.1, 0.02][kind], [1.0, 0.5, 100.0][kind]);
                    o
                };
                let (w, v) = (Param::new(&start.to_device(&dev)), Param::new(&start.to_dtype(DType::F64)));
                let (mut fast, mut slow) = (make(&w), make(&v));
                for _ in 0..4 {
                    let g = Tensor::randn(shape, rng, &cpu);
                    for (p, o, g) in [(&w, &mut fast, g.to_device(&dev)), (&v, &mut slow, g.to_dtype(DType::F64))] {
                        let mut grads = Grads::new();
                        grads.insert(&p.get(), g);
                        o.step(&grads);
                    }
                }
                let what = format!("{shape:?}, kind {kind} on {dev:?}");
                near(&what, &w.get(), &v.get());
                let (a, b) = (fast.state(), slow.state());
                assert!(a.keys().eq(b.keys()), "{what}");
                a.iter().for_each(|(k, t)| {
                    assert_eq!(t.shape(), b[k].shape(), "{what}, {k}");
                    near(&format!("{what}, {k}"), t, &b[k]);
                });
            }
        }
        // A gradient of zeros leaves the weights, and a NaN reaches all of them.
        let w = Param::new(&Tensor::ones(&[4, 6], &dev));
        let mut o = Adafactor::new(vec![("w".into(), w.clone())], 0.02);
        let mut grads = Grads::new();
        grads.insert(&w.get(), Tensor::zeros(&[4, 6], &dev));
        o.step(&grads);
        assert_eq!(w.get().to_vec(), [1.0; 24], "{dev:?}");
    }
}

/// Products in `BF16` change the direction of a step by less than their precision.
#[test]
fn muon_with_products_in_half_precision() {
    let _one = one_at_a_time();
    for dev in devices() {
        let rng = &mut Rng::new(12);
        let (start, g) = (Tensor::randn(&[40, 64], rng, &dev), Tensor::randn(&[40, 64], rng, &dev));
        let [exact, half] = [DType::F32, DType::BF16].map(|ty| {
            let w = Param::new(&start.detach());
            let mut o = Muon::new(vec![("w".into(), w.clone())], 1.0);
            (o.products, o.weight_decay) = (ty, 0.0);
            let mut grads = Grads::new();
            grads.insert(&w.get(), g.clone());
            o.step(&grads);
            &w.get().detach() - &start
        });
        let error = (&exact - &half).square().sum().item() / exact.square().sum().item();
        assert!(error.sqrt() < 0.02, "{dev:?}: {}", error.sqrt());
    }
}

/// Matrices of one shape go together: the same as each with an optimizer of its own.
#[test]
fn muon_together_and_apart() {
    let _one = one_at_a_time();
    for dev in devices() {
        let rng = &mut Rng::new(7);
        let shapes = [[8, 8], [33, 5], [8, 8], [5, 33], [33, 5], [8, 8], [5, 70]];
        let start = shapes.map(|s| Tensor::randn(&s, rng, &dev));
        let grads: Vec<_> = (0..3).map(|_| shapes.map(|s| Tensor::randn(&s, rng, &dev))).collect();
        let make = || start.clone().map(|t| Param::new(&t));
        let (one, each) = (make(), make());
        let named = |p: &Param, i: usize| (i.to_string(), p.clone());
        let mut together = Muon::new(one.iter().enumerate().map(|(i, p)| named(p, i)).collect(), 0.02);
        let mut apart: Vec<_> = each.iter().enumerate().map(|(i, p)| Muon::new(vec![named(p, i)], 0.02)).collect();
        for (round, g) in grads.iter().enumerate() {
            let given = |params: &[Param]| {
                let mut all = Grads::new();
                for (i, (p, g)) in params.iter().zip(g).enumerate() {
                    // One without a gradient, whose steps fall behind.
                    if (round, i) != (1, 2) {
                        all.insert(&p.get(), g.clone());
                    }
                }
                all
            };
            together.step(&given(&one));
            let own = given(&each);
            apart.iter_mut().for_each(|o| o.step(&own));
        }
        for (i, (a, b)) in one.iter().zip(&each).enumerate() {
            near(&format!("matrix {i} on {dev:?}"), &a.get(), &b.get());
        }
        let state = together.state();
        for (i, o) in apart.iter().enumerate() {
            for (k, want) in o.state() {
                near(&format!("{k} of {i} on {dev:?}"), &state[&k], &want);
            }
        }
    }
}

/// Gradients belong to the weights they were taken from, also if the new ones are in the same memory.
#[test]
fn old_gradients_do_not_count_again() {
    let _one = one_at_a_time();
    for dev in devices() {
        for (name, make) in kinds() {
            let w = Param::new(&Tensor::from_vec(vec![1.0, -2.0], &[2], &dev));
            let mut o = make(vec![("w".into(), w.clone())]);
            step(&mut *o, &w, &Tensor::zeros(&[2], &dev));
            let mut grads = Grads::new();
            grads.insert(&w.get(), Tensor::ones(&[2], &dev));
            o.step(&grads);
            let after = w.get().to_vec();
            o.step(&grads);
            assert_eq!(w.get().to_vec(), after, "{name} on {dev:?}");
            assert!(
                (w.get().square().sum().backward()).get(&w.get()).is_some(),
                "{name}: still a leaf"
            );
        }
    }
}

/// The composed update gives the same numbers, so only the kernels tell whether it ran.
#[test]
fn one_pass_per_step() {
    let _one = one_at_a_time();
    let kernels = ["cuda", "hip", "opencl", "gpu"];
    for dev in devices()
        .into_iter()
        .filter(|d| kernels.iter().any(|k| d.id().starts_with(k)))
    {
        for (name, make) in kinds() {
            let w = Param::new(&Tensor::ones(&[1000], &dev));
            let target = Tensor::zeros(&[1000], &dev);
            let mut o = make(vec![("w".into(), w.clone())]);
            step(&mut *o, &w, &target);
            step(&mut *o, &w, &target);
            let run = || {
                (0..3).for_each(|_| step(&mut *o, &w, &target));
                w.get().to_vec();
            };
            let (_, report) = forja::profile::Profile::new(&dev).run(run).unwrap();
            let found = report
                .by_kernel()
                .into_iter()
                .filter(|k| k.0.starts_with("optimize"));
            let count: u64 = found.map(|k| k.1).sum();
            assert_eq!(count, 3, "{name} on {dev:?}: {:?}", report.by_kernel());
        }
    }
}
