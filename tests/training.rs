//! Training at scale: resuming, clipping, schedules, LoRA, gradient checkpointing and several
//! devices. Fixtures come from scripts/gen_train_fixtures.py.
#![cfg_attr(not(feature = "std"), allow(dead_code, unused_imports))]

use forja::nn::{Linear, Module, Param, TransformerBlock, dropout, lora_params, scoped};
use forja::optim::{AdamW, Optimizer, Schedule, Sgd, clip_grad_norm, clip_grad_value};
#[cfg(feature = "std")]
use forja::parallel::DataParallel;
use forja::{ConvOptions, DType, Device, Rng, Status, Tensor, io};
use std::collections::BTreeMap;
use std::sync::Arc;

const FIXTURES: &[u8] = include_bytes!("data/torch_train.safetensors");

fn devices() -> Vec<Device> {
    // FORJA_TEST_DEVICES=cuda:0,xdna limits a run to some devices, which must then exist.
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

fn fixtures(dev: &Device) -> BTreeMap<String, Tensor> {
    io::from_bytes(FIXTURES, dev).unwrap()
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f32) {
    assert_eq!(got.shape(), want.shape(), "{what} on {:?}", got.device());
    let (g, w) = (got.to_vec(), want.to_vec());
    let scale = w.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in g.iter().zip(&w).enumerate() {
        assert!(
            (g - w).abs() <= tol * scale,
            "{what}[{i}] on {:?}: got {g}, want {w}",
            got.device()
        );
    }
}

#[test]
fn schedules_match_pytorch() {
    let fx = fixtures(&Device::cpu());
    let cases = [
        (
            "step",
            Schedule::Step {
                every: 4,
                gamma: 0.5,
            },
        ),
        ("exponential", Schedule::Exponential { gamma: 0.9 }),
        (
            "cosine",
            Schedule::Cosine {
                steps: 10,
                min_lr: 0.001,
            },
        ),
        (
            "linear",
            Schedule::Linear {
                from: 0.25,
                to: 1.0,
                steps: 5,
            },
        ),
        (
            "sequential",
            Schedule::Then {
                first: Box::new(Schedule::Linear {
                    from: 0.1,
                    to: 1.0,
                    steps: 5,
                }),
                steps: 5,
                then: Box::new(Schedule::Cosine {
                    steps: 15,
                    min_lr: 1e-4,
                }),
            },
        ),
        ("warmup_cosine", Schedule::warmup_cosine(5, 20, 0.0)),
    ];
    let used: Vec<String> = fx
        .keys()
        .filter(|k| k.starts_with("lr."))
        .cloned()
        .collect();
    assert_eq!(
        used.len(),
        cases.len(),
        "unused schedule fixtures: {used:?}"
    );
    for (name, s) in cases {
        for (step, want) in fx[&format!("lr.{name}")].to_vec().into_iter().enumerate() {
            let got = s.lr(0.1, step);
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1e-3),
                "{name} at step {step}: {got} vs {want}"
            );
        }
    }
}

struct Mlp(Linear, Linear);

impl Mlp {
    fn new(rng: &mut Rng, d: &Device) -> Mlp {
        Mlp(
            Linear::new(6, 16, true, rng, d),
            Linear::new(16, 3, true, rng, d),
        )
    }
}

impl Module for Mlp {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.1.forward(&self.0.forward(x).tanh())
    }
    fn params(&self) -> Vec<(String, Param)> {
        [scoped("0", &self.0), scoped("2", &self.1)].concat()
    }
}

fn mlp_from(fx: &BTreeMap<String, Tensor>, prefix: &str, d: &Device) -> Mlp {
    let m = Mlp::new(&mut Rng::new(0), d);
    for (n, p) in m.params() {
        p.set(&fx[&format!("{prefix}.init.{n}")]);
    }
    m
}

#[test]
fn clipped_training_matches_pytorch() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let (x, y) = (&fx["clip.x"], &fx["clip.y"]);
        let model = mlp_from(&fx, "clip", &dev);
        let params = model.params();
        let mut opt = AdamW::new(params.clone(), 0.05, 0.1);
        let sched = Schedule::Then {
            first: Box::new(Schedule::Linear {
                from: 0.2,
                to: 1.0,
                steps: 3,
            }),
            steps: 3,
            then: Box::new(Schedule::Cosine {
                steps: 9,
                min_lr: 0.001,
            }),
        };
        let (losses, norms) = (fx["clip.losses"].to_vec(), fx["clip.norms"].to_vec());
        for step in 0..12 {
            opt.set_lr(sched.lr(0.05, step));
            let loss = model.forward(x).mse(y);
            let mut grads = loss.backward();
            let norm = clip_grad_norm(&params, &mut grads, 1.0);
            assert!(
                (loss.item() - losses[step]).abs() < 1e-4,
                "loss {step} on {dev:?}"
            );
            assert!(
                (norm - norms[step]).abs() < 1e-4 * norms[step],
                "norm {step} on {dev:?}: {norm} vs {}",
                norms[step]
            );
            opt.step(&grads);
        }
        assert!(norms.iter().any(|&n| n > 1.0) && norms.iter().any(|&n| n < 1.0));
        for (n, p) in &params {
            close(
                &format!("clip {n}"),
                &p.get(),
                &fx[&format!("clip.final.{n}")],
                1e-5,
            );
        }

        let model = mlp_from(&fx, "clipv", &dev);
        let params = model.params();
        let mut opt = Sgd::new(params.clone(), 0.1, 0.9);
        for _ in 0..6 {
            let mut grads = model.forward(x).mse(y).backward();
            clip_grad_value(&params, &mut grads, 0.05);
            opt.step(&grads);
        }
        for (n, p) in &params {
            close(
                &format!("clipv {n}"),
                &p.get(),
                &fx[&format!("clipv.final.{n}")],
                1e-5,
            );
        }
    }
}

#[test]
fn lora_matches_peft() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let mut layer = Linear::new(8, 6, true, &mut Rng::new(0), &dev);
        layer.weight.set(&fx["lora.weight"]);
        layer.bias.as_ref().unwrap().set(&fx["lora.bias"]);
        layer.add_lora(4, 16.0, &mut Rng::new(0));
        let lora = layer.lora.as_ref().unwrap();
        // PEFT starts B at zero, so the adapted layer starts as the frozen one.
        assert!(lora.b.get().to_vec().iter().all(|&v| v == 0.0));
        lora.a.set(&fx["lora.a"]);
        lora.b.set(&fx["lora.b"]);
        let names: Vec<String> = lora_params(layer.params())
            .into_iter()
            .map(|p| p.0)
            .collect();
        assert_eq!(names, ["lora_A.weight", "lora_B.weight"]);
        let mut opt = AdamW::new(lora_params(layer.params()), 0.01, 0.0);
        let (x, y) = (&fx["lora.x"], &fx["lora.y"]);
        for _ in 0..6 {
            let grads = layer.forward(x).mse(y).backward();
            assert!(
                grads.get(&layer.weight.get()).is_none(),
                "frozen weight got a gradient"
            );
            assert_eq!(grads.len(), 2, "gradients beyond A and B on {dev:?}");
            opt.step(&grads);
        }
        let lora = layer.lora.as_ref().unwrap();
        close("lora A", &lora.a.get(), &fx["lora.final_a"], 1e-5);
        close("lora B", &lora.b.get(), &fx["lora.final_b"], 1e-5);
        close(
            "frozen weight",
            &layer.weight.get(),
            &fx["lora.weight"],
            0.0,
        );
        let before = layer.forward(x);
        layer.merge_lora();
        assert!(layer.lora.is_none());
        close(
            "merged weight",
            &layer.weight.get(),
            &fx["lora.merged"],
            1e-5,
        );
        close("merged forward", &layer.forward(x), &before, 1e-5);
    }
}

/// QLoRA: the adapter trains over a quantized weight, which stays as it was.
#[test]
fn lora_trains_over_quantized_weights() {
    for dev in devices() {
        let mut rng = Rng::new(7);
        let mut layer = Linear::new(64, 32, false, &mut rng, &dev);
        let target = Linear::new(64, 32, false, &mut rng, &dev);
        layer.weight.convert(DType::Q8_0);
        let frozen = layer.weight.get().to_bytes();
        layer.add_lora(8, 16.0, &mut rng);
        let mut opt = AdamW::new(lora_params(layer.params()), 0.01, 0.0);
        let x = Tensor::randn(&[64, 64], &mut rng, &dev);
        let y = target.forward(&x).detach();
        let first = layer.forward(&x).mse(&y).item();
        let mut last = first;
        for _ in 0..40 {
            let loss = layer.forward(&x).mse(&y);
            last = loss.item();
            opt.step(&loss.backward());
        }
        assert!(
            last < 0.5 * first,
            "QLoRA loss {first} -> {last} on {dev:?}"
        );
        assert_eq!(layer.weight.get().dtype(), DType::Q8_0);
        assert_eq!(
            layer.weight.get().to_bytes(),
            frozen,
            "quantized weight changed"
        );
    }
}

#[test]
fn optimizer_state_rejects_foreign_tensors() {
    let dev = Device::cpu();
    let model = Mlp::new(&mut Rng::new(1), &dev);
    let mut opt = AdamW::new(model.params(), 0.01, 0.0);
    opt.step(&model.forward(&Tensor::ones(&[2, 6], &dev)).sum().backward());
    let state = opt.state();
    assert_eq!(state.len(), 3 * 4);
    assert_eq!(state["0.weight.step"].to_vec_i32(), [1]);
    let mut wrong = state.clone();
    wrong.insert("0.weight.exp_avg".into(), Tensor::zeros(&[3], &dev));
    assert!(opt.load_state(&wrong).is_err());
    let mut wrong = state.clone();
    wrong.insert("9.weight.exp_avg".into(), Tensor::zeros(&[3], &dev));
    assert!(opt.load_state(&wrong).is_err());
    let mut wrong = state.clone();
    wrong.remove("0.weight.exp_avg_sq");
    assert!(opt.load_state(&wrong).is_err());
    assert_eq!(
        opt.state()["0.weight.step"].to_vec_i32(),
        [1],
        "a failed load changed the state"
    );
    let mut sgd = Sgd::new(model.params(), 0.1, 0.9);
    assert!(sgd.load_state(&state).is_err());
}

const BASE_LR: f32 = 0.01;

/// Steps `from..to` of a run with everything that has state: shuffling and dropout draw from
/// `rng`, AdamW, gradient clipping and a schedule.
fn train(
    model: &TransformerBlock,
    opt: &mut AdamW,
    rng: &mut Rng,
    data: &(Tensor, Tensor),
    steps: std::ops::Range<usize>,
) {
    let params = model.params();
    let schedule = Schedule::warmup_cosine(3, 10, 0.001);
    for step in steps {
        opt.set_lr(schedule.lr(BASE_LR, step));
        let mut order: Vec<u32> = (0..16).collect();
        rng.shuffle(&mut order);
        let pick = |t: &Tensor| t.select(&order[..4]).reshape(&[4, 6, 16]);
        let h = dropout(&model.forward(&pick(&data.0)), 0.1, rng);
        let mut grads = h.mse(&pick(&data.1)).backward();
        clip_grad_norm(&params, &mut grads, 1.0);
        opt.step(&grads);
    }
}

/// The condition of phase 7: an interrupted and resumed run ends with the same weights, bit for
/// bit.
#[cfg(feature = "std")]
#[test]
fn resumed_training_gives_the_same_weights() {
    for dev in devices() {
        let mut rng = Rng::new(11);
        let data = (
            Tensor::randn(&[16, 96], &mut rng, &dev),
            Tensor::randn(&[16, 96], &mut rng, &dev),
        );

        let straight = TransformerBlock::new(16, 4, true, &mut Rng::new(1), &dev);
        let mut opt = AdamW::new(straight.params(), BASE_LR, 0.1);
        let mut rng = Rng::new(5);
        train(&straight, &mut opt, &mut rng, &data, 0..10);

        let path = std::env::temp_dir().join(format!(
            "forja-resume-{}-{}.safetensors",
            std::process::id(),
            dev.name().replace(|c: char| !c.is_alphanumeric(), "_")
        ));
        {
            let first = TransformerBlock::new(16, 4, true, &mut Rng::new(1), &dev);
            let mut opt = AdamW::new(first.params(), BASE_LR, 0.1);
            let mut rng = Rng::new(5);
            train(&first, &mut opt, &mut rng, &data, 0..4);
            let meta = BTreeMap::from([
                ("step".to_string(), "4".to_string()),
                ("rng".to_string(), rng.state().to_string()),
            ]);
            io::save_checkpoint(&path, &first.params(), &opt, &meta).unwrap();
        }
        // A fresh process: other initial weights, a new optimizer, everything from the file.
        let resumed = TransformerBlock::new(16, 4, true, &mut Rng::new(99), &dev);
        let mut opt = AdamW::new(resumed.params(), BASE_LR, 0.1);
        let meta = io::load_checkpoint(&path, &resumed.params(), &mut opt).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut rng = Rng::new(meta["rng"].parse().unwrap());
        let step: usize = meta["step"].parse().unwrap();
        train(&resumed, &mut opt, &mut rng, &data, step..10);

        for ((n, a), (_, b)) in straight.params().iter().zip(resumed.params()) {
            assert_eq!(a.get().to_bytes(), b.get().to_bytes(), "{n} on {dev:?}");
        }
        // And the comparison can fail: one step fewer does not give the same weights.
        let short = TransformerBlock::new(16, 4, true, &mut Rng::new(1), &dev);
        let mut opt = AdamW::new(short.params(), BASE_LR, 0.1);
        train(&short, &mut opt, &mut Rng::new(5), &data, 0..9);
        let differs = (straight.params().iter().zip(short.params()))
            .any(|((_, a), (_, b))| a.get().to_bytes() != b.get().to_bytes());
        assert!(differs);
    }
}

#[test]
fn checkpointed_blocks_give_the_same_gradients() {
    for dev in devices() {
        let mut rng = Rng::new(3);
        let blocks: Vec<Arc<TransformerBlock>> = (0..3)
            .map(|_| Arc::new(TransformerBlock::new(16, 4, true, &mut rng, &dev)))
            .collect();
        let x = Tensor::randn(&[2, 5, 16], &mut rng, &dev).requires_grad();
        let plain = blocks.iter().fold(x.clone(), |h, b| b.forward(&h));
        let saved = blocks.iter().fold(x.clone(), |h, b| {
            let b = b.clone();
            Tensor::checkpoint(&[&h], move |xs| b.forward(&xs[0]))
        });
        close("checkpointed forward", &saved, &plain, 0.0);
        let (gp, gs) = (
            plain.square().sum().backward(),
            saved.square().sum().backward(),
        );
        let params = blocks
            .iter()
            .flat_map(|b| b.params())
            .map(|(n, p)| (n, p.get()));
        for (n, t) in params.chain([("x".to_string(), x.clone())]) {
            let (want, got) = (gp.get(&t).unwrap(), gs.get(&t).unwrap());
            close(&format!("checkpointed gradient {n}"), got, want, 1e-6);
        }
    }
}

/// The same bits as a whole pass, for each choice of targets, and nothing else computed.
#[test]
fn gradients_of_some_tensors_match_the_whole_pass() {
    for d in devices() {
        let mut rng = Rng::new(5);
        let x = Tensor::randn(&[2, 4, 9, 7], &mut rng, &d).requires_grad();
        let w = Tensor::randn(&[6, 4, 3, 3], &mut rng, &d).requires_grad();
        let v = Tensor::randn(&[6, 5, 4, 4], &mut rng, &d).requires_grad();
        let apart = Tensor::randn(&[3], &mut rng, &d).requires_grad();
        let o = ConvOptions::default().padding(&[1, 1]);
        let twice = ConvOptions::default().padding(&[1, 1]).stride(&[2, 2]);
        // `x` reaches the result by two ways, one of them without `w`.
        let middle = x.conv(&w, &o);
        let y = (&middle.conv_transpose(&v, &twice).square().sum() + &x.square().sum()).sum();
        let whole = y.backward();
        let leaves = [&x, &w, &v];
        for choice in 0..8 {
            let wanted: Vec<&Tensor> = (0..3).filter(|i| choice >> i & 1 == 1).map(|i| leaves[i]).collect();
            let some = y.backward_to(&wanted);
            assert_eq!(some.len(), wanted.len(), "{choice} on {}", d.name());
            for t in wanted {
                assert_eq!(some.get(t).unwrap().to_vec(), whole.get(t).unwrap().to_vec(), "{choice} on {}", d.name());
            }
        }
        assert!(y.backward_to(&[&apart]).is_empty());
        assert_eq!(y.backward_to(&[&y]).get(&y).unwrap().item(), 1.0);
        // A result inside of the graph together with a leaf before it.
        let both = y.backward_to(&[&middle, &w]);
        assert_eq!(both.get(&w).unwrap().to_vec(), whole.get(&w).unwrap().to_vec());
        let alone = middle.detach().requires_grad();
        let want = alone.conv_transpose(&v, &twice).square().sum().backward();
        assert_eq!(both.get(&middle).unwrap().to_vec(), want.get(&alone).unwrap().to_vec());
    }
}

/// What nobody asked for is not computed: its gradient would panic.
#[test]
fn gradients_that_nobody_wants_are_not_computed() {
    let d = Device::cpu();
    let mut rng = Rng::new(6);
    let x = Tensor::randn(&[4, 4], &mut rng, &d).requires_grad();
    let w = Tensor::randn(&[4, 4], &mut rng, &d).requires_grad();
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = calls.clone();
    // The backward pass of a checkpoint runs its function again.
    let before = Tensor::checkpoint(&[&x], move |x| {
        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        x[0].square()
    });
    let y = before.matmul(&w).sum();
    let runs = || calls.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(runs(), 1);
    y.backward_to(&[&w]);
    assert_eq!(runs(), 1);
    y.backward_to(&[&x]);
    assert_eq!(runs(), 2);
}

/// Several devices: the gradients of a split batch are those of the whole batch on one device.
#[cfg(feature = "std")]
#[test]
fn data_parallel_matches_one_device() {
    let cpu = Device::cpu();
    for dev in devices() {
        let mut rng = Rng::new(21);
        let x = Tensor::randn(&[4, 6, 16], &mut rng, &cpu);
        let y = Tensor::randn(&[4, 6, 16], &mut rng, &cpu);
        let single = TransformerBlock::new(16, 4, true, &mut Rng::new(2), &cpu);
        // Built from another seed: `new` must copy the first copy's weights to the others.
        let seeds = std::sync::atomic::AtomicU64::new(2);
        let devs = [cpu.clone(), dev.clone()];
        let dp = DataParallel::new(&devs, |d| {
            let seed = seeds.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            TransformerBlock::new(16, 4, true, &mut Rng::new(seed), d)
        });
        let mut opt_single = AdamW::new(single.params(), 0.01, 0.1);
        let mut opt_dp = AdamW::new(dp.params(), 0.01, 0.1);
        // Uneven shares: 1 sample on the first device, 3 on the second.
        let shares = [(0, 1), (1, 3)];
        for step in 0..3 {
            let loss = single.forward(&x).mse(&y);
            let grads = loss.backward();
            let (dp_loss, dp_grads) = dp.backward(|i, model, d| {
                let (start, len) = shares[i];
                let part = |t: &Tensor| t.narrow(0, start, len).to_device(d);
                (model.forward(&part(&x)).mse(&part(&y)), len)
            });
            assert!(
                (dp_loss.item() - loss.item()).abs() < 1e-5,
                "loss {step} on {dev:?}"
            );
            for ((n, a), (_, b)) in single.params().iter().zip(dp.params()) {
                let (want, got) = (
                    grads.get(&a.get()).unwrap(),
                    dp_grads.get(&b.get()).unwrap(),
                );
                close(
                    &format!("data parallel gradient {n}, step {step}"),
                    got,
                    want,
                    1e-5,
                );
            }
            opt_single.step(&grads);
            opt_dp.step(&dp_grads);
            dp.sync();
        }
        for ((n, a), (_, b)) in single.params().iter().zip(dp.params()) {
            let (mut got, mut want) = (b.get(), a.get());
            if n == "attn.qkv.bias" {
                // The key bias has an exact gradient of 0, so Adam turns rounding noise into
                // full-size steps that differ with the order of the sums.
                let without_k =
                    |t: Tensor| Tensor::cat(&[&t.narrow(0, 0, 16), &t.narrow(0, 32, 16)], 0);
                (got, want) = (without_k(got), without_k(want));
            }
            close(&format!("data parallel {n}"), &got, &want, 1e-4);
        }
    }
}

/// Each device takes the step of its parameters and keeps their state.
#[cfg(feature = "std")]
#[test]
fn a_spread_optimizer_gives_the_same_weights() {
    for dev in devices() {
        struct Net {
            up: Linear,
            down: Linear,
        }
        impl Module for Net {
            fn forward(&self, x: &Tensor) -> Tensor {
                self.down.forward(&self.up.forward(x).tanh())
            }
            forja::submodules!(up, down);
        }
        let on = [dev.clone(), Device::cpu()];
        let make = |d: &Device| {
            let mut rng = Rng::new(3);
            Net {
                up: Linear::new(4, 8, true, &mut rng, d),
                down: Linear::new(8, 2, true, &mut rng, d),
            }
        };
        let (first, spread) = (DataParallel::new(&on, make), DataParallel::new(&on, make).spread());
        let owned = spread.params();
        let weight = |p: &(String, Param)| p.1.get().device().clone();
        // 32 values in one device, and 16 + 8 + 2 in the other.
        assert_eq!(owned.iter().map(weight).collect::<Vec<_>>(), [&on[0], &on[1], &on[1], &on[1]].map(Device::clone));
        let mut optimizers = [&first, &spread].map(|m| AdamW::new(m.params(), 0.05, 0.01));
        for step in 0..5 {
            for (model, optimizer) in [&first, &spread].into_iter().zip(&mut optimizers) {
                let (_, mut grads) = model.backward(|i, m, d| {
                    let x = Tensor::randn(&[3 + i, 4], &mut Rng::new(10 * step + i as u64), d);
                    (m.forward(&x).square().mean(), 3 + i)
                });
                forja::optim::clip_grad_norm(&model.params(), &mut grads, 0.5);
                optimizer.step(&grads);
                model.sync();
            }
        }
        for (name, t) in optimizers[1].state().iter().filter(|(k, _)| !k.ends_with("step")) {
            let param = owned.iter().find(|(n, _)| name.starts_with(&format!("{n}."))).unwrap();
            assert_eq!(t.device(), param.1.get().device(), "{name}");
        }
        for m in first.models().chain(spread.models()) {
            for ((name, p), (_, q)) in m.params().iter().zip(first.params()) {
                let error = p.get().to_vec().iter().zip(q.get().to_vec()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(error < 2e-5, "{name} on {}: {error}", dev.name());
            }
        }
    }
}
