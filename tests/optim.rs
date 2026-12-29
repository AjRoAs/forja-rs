//! Optimizers, schedules and mixed precision against their reference implementations, on every
//! device, and resuming each from a checkpoint. Fixtures come from scripts/gen_optim_fixtures.py.
#![cfg_attr(not(feature = "std"), allow(dead_code, unused_imports))]

use forja::nn::{Linear, Module, Param, ParamGroup, scoped};
use forja::optim::{
    ASGD, AdaGrad, Adadelta, Adafactor, Adam, Adam8, AdamW, Adamax, Adan, Ema, Groups, Lamb, Lars,
    Lbfgs, Lion, LossScaler, Muon, MuonLr, NAdam, Optimizer, Plateau, RAdam, RmsProp, Rprop,
    Schedule, Sgd, Swa, clip_grad_norm_each,
};
use forja::{DType, Device, Grads, Rng, Status, Tensor, io};
use std::collections::{BTreeMap, BTreeSet};

const FIXTURES: &[u8] = include_bytes!("data/torch_optim.safetensors");
const STEPS: usize = 8;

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

struct Mlp(Linear, Linear);

impl Mlp {
    fn new(rng: &mut Rng, d: &Device) -> Mlp {
        Mlp(
            Linear::new(6, 16, true, rng, d),
            Linear::new(16, 3, true, rng, d),
        )
    }
    fn from(fx: &BTreeMap<String, Tensor>, d: &Device) -> Mlp {
        let m = Mlp::new(&mut Rng::new(0), d);
        for (n, p) in m.params() {
            p.set(&fx[&format!("init.{n}")]);
        }
        m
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

type Make = fn(Vec<(String, Param)>) -> Box<dyn Optimizer>;

/// Every optimizer configuration with a fixture of the same name; the configuration must match
/// the script's.
fn cases() -> Vec<(&'static str, Make)> {
    vec![
        ("sgd_nesterov", |p| {
            let mut o = Sgd::new(p, 0.05, 0.9);
            (o.nesterov, o.weight_decay) = (true, 0.01);
            Box::new(o)
        }),
        ("sgd_dampening", |p| {
            let mut o = Sgd::new(p, 0.05, 0.9);
            (o.dampening, o.weight_decay) = (0.3, 0.01);
            Box::new(o)
        }),
        ("adam", |p| {
            let mut o = Adam::new(p, 0.01);
            o.weight_decay = 0.01;
            Box::new(o)
        }),
        ("adam_amsgrad", |p| {
            let mut o = Adam::new(p, 0.01);
            o.amsgrad = true;
            Box::new(o)
        }),
        ("adamw_amsgrad", |p| {
            let mut o = AdamW::new(p, 0.01, 0.1);
            o.amsgrad = true;
            Box::new(o)
        }),
        ("adamw_cautious", |p| {
            let mut o = AdamW::new(p, 0.01, 0.1);
            o.cautious = true;
            Box::new(o)
        }),
        ("adamw_bf16_state", |p| {
            Box::new(AdamW::new(p, 0.01, 0.1).state_dtype(DType::BF16))
        }),
        ("adagrad", |p| {
            let mut o = AdaGrad::new(p, 0.1);
            (o.lr_decay, o.weight_decay, o.initial_accumulator_value) = (0.01, 0.01, 0.1);
            Box::new(o)
        }),
        ("rmsprop", |p| {
            let mut o = RmsProp::new(p, 0.01);
            (o.alpha, o.weight_decay) = (0.9, 0.01);
            Box::new(o)
        }),
        ("rmsprop_centered", |p| {
            let mut o = RmsProp::new(p, 0.01);
            (o.momentum, o.centered) = (0.9, true);
            Box::new(o)
        }),
        ("adafactor_relative", |p| Box::new(Adafactor::new(p, 0.01))),
        ("adafactor_fixed", |p| {
            let mut o = Adafactor::new(p, 0.05);
            (o.relative_step, o.weight_decay) = (false, 0.01);
            Box::new(o)
        }),
        ("lamb", |p| {
            let mut o = Lamb::new(p, 0.01);
            o.weight_decay = 0.01;
            Box::new(o)
        }),
        ("adan", |p| {
            let mut o = Adan::new(p, 0.01);
            o.weight_decay = 0.02;
            Box::new(o)
        }),
        ("adan_noprox", |p| {
            let mut o = Adan::new(p, 0.01);
            (o.weight_decay, o.no_prox) = (0.02, true);
            Box::new(o)
        }),
        ("lion", |p| {
            let mut o = Lion::new(p, 0.003);
            o.weight_decay = 0.1;
            Box::new(o)
        }),
        ("clip_each", |p| Box::new(AdamW::new(p, 0.01, 0.0))),
        ("muon", |p| muon(p, MuonLr::Original)),
        ("muon_adamw_rms", |p| muon(p, MuonLr::MatchRmsAdamW)),
    ]
}

/// Muon for the matrices and AdamW for the biases, as the script does with two optimizers.
fn muon(params: Vec<(String, Param)>, adjust: MuonLr) -> Box<dyn Optimizer> {
    let groups = Groups::split(params)
        .group(ParamGroup::all(), |p| AdamW::new(p, 0.01, 0.0))
        .group(ParamGroup::glob("*.weight"), move |p| {
            let mut m = Muon::new(p, 0.02);
            m.adjust_lr = adjust;
            m
        });
    Box::new(groups.build())
}

/// Losses before each step and final weights against the fixture `name`.
fn check_run(fx: &BTreeMap<String, Tensor>, name: &str, model: &Mlp, losses: &[f32], tol: f32) {
    let want = fx[&format!("{name}.losses")].to_vec();
    assert_eq!(losses.len(), want.len(), "{name}: steps");
    for (i, (got, want)) in losses.iter().zip(&want).enumerate() {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "{name}: loss {i} on {:?}: got {got}, want {want}",
            model.0.weight.get().device()
        );
    }
    for (n, p) in model.params() {
        let want = &fx[&format!("{name}.final.{n}")];
        close(&format!("{name} {n}"), &p.get(), want, tol);
    }
}

#[test]
fn optimizers_follow_their_references() {
    let cpu = fixtures(&Device::cpu());
    let named: BTreeSet<&str> = cpu
        .keys()
        .filter_map(|k| k.strip_suffix(".losses"))
        .collect();
    let mut tested: BTreeSet<&str> = cases().iter().map(|c| c.0).collect();
    tested.extend(["lbfgs_step", "lbfgs_wolfe", "scaler"]);
    assert_eq!(
        named, tested,
        "fixtures without a test, or tests without a fixture"
    );
    for dev in devices() {
        let fx = fixtures(&dev);
        let (x, y) = (&fx["x"], &fx["y"]);
        for (name, make) in cases() {
            let model = Mlp::from(&fx, &dev);
            let params = model.params();
            let mut opt = make(params.clone());
            let mut losses = Vec::new();
            for _ in 0..STEPS {
                let loss = model.forward(x).mse(y);
                let mut grads = loss.backward();
                if name == "clip_each" {
                    clip_grad_norm_each(&params, &mut grads, 0.5);
                }
                opt.step(&grads);
                losses.push(loss.item());
            }
            check_run(&fx, name, &model, &losses, 1e-5);
        }
    }
}

#[test]
fn lbfgs_matches_pytorch() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let (x, y) = (&fx["x"], &fx["y"]);
        // One iteration per step with gradients computed outside, as PyTorch with max_iter = 1.
        let model = Mlp::from(&fx, &dev);
        let mut opt = Lbfgs::new(model.params(), 0.1);
        let mut losses = Vec::new();
        for _ in 0..STEPS {
            let loss = model.forward(x).mse(y);
            opt.step(&loss.backward());
            losses.push(loss.item());
        }
        check_run(&fx, "lbfgs_step", &model, &losses, 1e-5);

        // The whole method with the strong Wolfe line search, twice.
        let model = Mlp::from(&fx, &dev);
        let mut opt = Lbfgs::new(model.params(), 1.0);
        (opt.history_size, opt.strong_wolfe) = (10, true);
        let losses: Vec<f32> = (0..2)
            .map(|_| opt.minimize(|| model.forward(x).mse(y)))
            .collect();
        check_run(&fx, "lbfgs_wolfe", &model, &losses, 1e-4);
    }
}

#[test]
fn new_schedules_match_pytorch() {
    let fx = fixtures(&Device::cpu());
    let linear = || Schedule::Linear {
        from: 0.1,
        to: 1.0,
        steps: 5,
    };
    let cases = [
        (
            "noam",
            Schedule::Noam {
                warmup: 5,
                size: 64,
            },
        ),
        (
            "product",
            Schedule::Product(vec![
                linear(),
                Schedule::Cosine {
                    steps: 20,
                    min_lr: 0.01,
                },
            ]),
        ),
        (
            "sum",
            Schedule::Sum(vec![linear(), Schedule::Exponential { gamma: 0.9 }]),
        ),
        (
            "mean",
            Schedule::Mean(vec![linear(), Schedule::Exponential { gamma: 0.9 }]),
        ),
        ("one_cycle", Schedule::one_cycle(30)),
        (
            "one_cycle_three",
            Schedule::OneCycle {
                total: 30,
                pct_start: 0.2,
                div_factor: 10.0,
                final_div_factor: 100.0,
                linear: true,
                three_phase: true,
            },
        ),
    ];
    let named = fx.keys().filter(|k| k.starts_with("lr.")).count();
    assert_eq!(named, cases.len(), "schedule fixtures without a test");
    for (name, s) in cases {
        for (step, want) in fx[&format!("lr.{name}")].to_vec().into_iter().enumerate() {
            let got = s.lr(0.1, step);
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1e-3),
                "{name} at step {step}: {got} vs {want}"
            );
        }
    }
    let momentum = [("one_cycle", 0.85, 0.95), ("one_cycle_three", 0.8, 0.9)];
    let named = fx.keys().filter(|k| k.starts_with("momentum.")).count();
    assert_eq!(named, momentum.len());
    for (name, base, max) in momentum {
        let s = match name {
            "one_cycle" => Schedule::one_cycle(30),
            _ => Schedule::OneCycle {
                total: 30,
                pct_start: 0.2,
                div_factor: 10.0,
                final_div_factor: 100.0,
                linear: true,
                three_phase: true,
            },
        };
        for (step, want) in fx[&format!("momentum.{name}")]
            .to_vec()
            .into_iter()
            .enumerate()
        {
            let got = s.momentum(step, base, max).unwrap();
            assert!(
                (got - want).abs() <= 1e-6,
                "{name} momentum at {step}: {got} vs {want}"
            );
        }
    }
    assert!(Schedule::Constant.momentum(0, 0.85, 0.95).is_none());
}

#[test]
fn plateau_matches_pytorch() {
    let fx = fixtures(&Device::cpu());
    let metrics = fx["plateau.metrics"].to_vec();
    let mut min = Plateau::new(0.1);
    (
        min.factor,
        min.patience,
        min.threshold,
        min.cooldown,
        min.min_lr,
    ) = (0.5, 2, 0.01, 1, 0.02);
    let mut max = Plateau::new(0.1).maximizing();
    (max.factor, max.patience, max.threshold, max.relative) = (0.3, 1, 0.02, false);
    for (name, mut p, sign) in [("min", min, 1.0), ("max_abs", max, -1.0)] {
        let want = fx[&format!("plateau.{name}")].to_vec();
        let mut saved = None;
        for (i, (m, want)) in metrics.iter().zip(&want).enumerate() {
            let got = p.step(sign * m);
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "{name} at {i}: {got} vs {want}"
            );
            if i == 7 {
                saved = Some((p.state(), p.clone()));
            }
        }
        // Resuming from the saved text continues the same way.
        let (text, mut copy) = saved.unwrap();
        copy.load_state("garbage").unwrap_err();
        let mut resumed = Plateau::new(1.0);
        resumed.clone_from(&copy);
        resumed.load_state(&text).unwrap();
        for m in &metrics[8..] {
            assert_eq!(resumed.step(sign * m), copy.step(sign * m));
        }
        assert_eq!(resumed.lr(), p.lr());
    }
}

#[test]
fn loss_scaler_matches_pytorch() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let (x, y) = (&fx["x"], &fx["y"]);
        let model = Mlp::from(&fx, &dev);
        let mut opt = LossScaler::new(Sgd::new(model.params(), 0.05, 0.9)).with_scale(1024.0);
        opt.growth_interval = 2;
        let (scales, skipped) = (fx["scaler.scales"].to_vec(), fx["scaler.skipped"].to_vec());
        let mut losses = Vec::new();
        for step in 0..STEPS {
            let mut loss = model.forward(x).mse(y);
            if step == 2 || step == 5 {
                loss = loss * 1e38;
            }
            opt.step(&opt.scale_loss(&loss).backward());
            assert_eq!(
                opt.skipped(),
                skipped[step] == 1.0,
                "skip {step} on {dev:?}"
            );
            assert_eq!(opt.scale(), scales[step], "scale {step} on {dev:?}");
            losses.push(loss.item());
        }
        check_run(&fx, "scaler", &model, &losses, 1e-5);

        // Unscaling first, to clip, gives the same step as letting `step` do it.
        let a = Mlp::from(&fx, &dev);
        let b = Mlp::from(&fx, &dev);
        let mut oa = LossScaler::new(Sgd::new(a.params(), 0.05, 0.9));
        let mut ob = LossScaler::new(Sgd::new(b.params(), 0.05, 0.9));
        let mut grads = oa.scale_loss(&a.forward(x).mse(y)).backward();
        assert!(oa.unscale(&mut grads));
        oa.step(&grads);
        ob.step(&ob.scale_loss(&b.forward(x).mse(y)).backward());
        for ((n, pa), (_, pb)) in a.params().iter().zip(b.params()) {
            assert_eq!(pa.get().to_bytes(), pb.get().to_bytes(), "{n} on {dev:?}");
        }
    }
}

/// Gradients that do not depend on the weights, for exact comparisons.
fn constant_grads(params: &[(String, Param)], g: &Tensor) -> Grads {
    let mut grads = Grads::new();
    for (_, p) in params {
        grads.insert(&p.get(), g.clone());
    }
    grads
}

#[test]
fn master_weights_keep_steps_smaller_than_bf16() {
    for dev in devices() {
        let g = Tensor::full(1.0, &[4], &dev);
        let run = |dtype, master| {
            let params = vec![("w".to_string(), Param::new(&Tensor::ones(&[4], &dev)))];
            params[0].1.convert(dtype);
            let mut opt = Sgd::new(params.clone(), 1e-3, 0.0);
            if master {
                opt = opt.master_weights();
            }
            for _ in 0..10 {
                opt.step(&constant_grads(&params, &g));
            }
            (params[0].1.get(), opt.state())
        };
        // A step of 1e-3 is below half a bf16 ulp at 1: without a master copy nothing moves.
        let (plain, _) = run(DType::BF16, false);
        assert_eq!(plain.to_vec(), [1.0; 4], "on {dev:?}");
        let (wide, _) = run(DType::F32, false);
        let (narrow, state) = run(DType::BF16, true);
        let master = &state["w.master"];
        assert_eq!(master.dtype(), DType::F32);
        assert_eq!(master.to_bytes(), wide.to_bytes(), "master copy on {dev:?}");
        assert_eq!(narrow.dtype(), DType::BF16);
        assert_eq!(narrow.to_bytes(), wide.to_dtype(DType::BF16).to_bytes());
        assert!(narrow.to_vec()[0] < 1.0);
        // An F32 parameter needs no copy.
        let (_, state) = run(DType::F32, true);
        assert!(!state.contains_key("w.master"));
    }
}

#[test]
fn groups_route_state_and_restore_on_error() {
    let dev = Device::cpu();
    let model = Mlp::new(&mut Rng::new(1), &dev);
    let mut opt = Groups::split(model.params())
        .group(ParamGroup::all(), |p| AdamW::new(p, 0.01, 0.1))
        .group(ParamGroup::glob("*.bias"), |p| Sgd::new(p, 0.1, 0.9))
        .build();
    assert_eq!(opt.names(1), ["0.bias", "2.bias"]);
    opt.group_mut(1).set_lr(0.5);
    assert_eq!((opt.group(0).lr(), opt.group(1).lr()), (0.01, 0.5));
    opt.step(&model.forward(&Tensor::ones(&[2, 6], &dev)).sum().backward());
    let state = opt.state();
    assert!(state.contains_key("0.weight.exp_avg") && state.contains_key("0.bias.momentum_buffer"));
    assert!(!state.contains_key("0.bias.exp_avg"));
    let bytes = |s: &BTreeMap<String, Tensor>| {
        let all = s.iter().map(|(k, t)| (k.clone(), t.to_bytes()));
        all.collect::<Vec<_>>()
    };
    // A bad tensor for the second group leaves the first group's state as it was.
    let mut zeroed: BTreeMap<String, Tensor> = state
        .iter()
        .map(|(k, t)| {
            (
                k.clone(),
                Tensor::zeros(t.shape(), &dev).to_dtype(t.dtype()),
            )
        })
        .collect();
    zeroed.insert("2.bias.momentum_buffer".into(), Tensor::zeros(&[7], &dev));
    assert!(opt.load_state(&zeroed).is_err());
    assert_eq!(bytes(&opt.state()), bytes(&state));
    let mut unknown = state.clone();
    unknown.insert("groups.0.what".into(), Tensor::zeros(&[1], &dev));
    assert!(opt.load_state(&unknown).is_err());
    opt.load_state(&state).unwrap();
    assert_eq!(bytes(&opt.state()), bytes(&state));
}

#[test]
#[should_panic(expected = "in no group")]
fn groups_need_every_parameter() {
    let model = Mlp::new(&mut Rng::new(1), &Device::cpu());
    Groups::split(model.params())
        .group(ParamGroup::glob("*.weight"), |p| AdamW::new(p, 0.01, 0.1))
        .build();
}

/// Every kind of optimizer, for the resume test.
fn resumable() -> Vec<(&'static str, Make, DType)> {
    let mut all: Vec<(&str, Make, DType)> = cases()
        .into_iter()
        .map(|(n, m)| (n, m, DType::F32))
        .collect();
    all.extend([
        (
            "lbfgs",
            (|p| Box::new(Lbfgs::new(p, 0.1))) as Make,
            DType::F32,
        ),
        (
            "scaled adamw",
            |p| Box::new(LossScaler::new(AdamW::new(p, 0.01, 0.1))),
            DType::F32,
        ),
        (
            "bf16 adam with master weights",
            |p| Box::new(Adam::new(p, 0.01).master_weights().state_dtype(DType::BF16)),
            DType::BF16,
        ),
        (
            "f16 lion with master weights and loss scaling",
            |p| Box::new(LossScaler::new(Lion::new(p, 0.003).master_weights())),
            DType::F16,
        ),
    ]);
    all
}

fn build(seed: u64, dtype: DType, dev: &Device) -> Mlp {
    let m = Mlp::new(&mut Rng::new(seed), dev);
    for (_, p) in m.params() {
        p.convert(dtype);
    }
    m
}

fn train(model: &Mlp, opt: &mut dyn Optimizer, x: &Tensor, y: &Tensor, steps: usize) {
    for _ in 0..steps {
        let loss = model.forward(x).mse(y);
        opt.step(&loss.backward());
    }
}

/// The condition of phase 7 for every optimizer: interrupted and resumed, the same weights.
#[cfg(feature = "std")]
#[test]
fn every_optimizer_resumes_bit_for_bit() {
    for dev in devices() {
        let fx = fixtures(&dev);
        let (x, y) = (&fx["x"], &fx["y"]);
        for (name, make, dtype) in resumable() {
            let straight = build(1, dtype, &dev);
            train(&straight, make(straight.params()).as_mut(), x, y, 6);

            let path = std::env::temp_dir().join(format!(
                "forja-optim-{}-{}-{}.safetensors",
                std::process::id(),
                name.replace(' ', "_"),
                dev.name().replace(|c: char| !c.is_alphanumeric(), "_")
            ));
            {
                let first = build(1, dtype, &dev);
                let mut opt = make(first.params());
                train(&first, opt.as_mut(), x, y, 3);
                io::save_checkpoint(&path, &first.params(), opt.as_ref(), &BTreeMap::new())
                    .unwrap();
            }
            let resumed = build(99, dtype, &dev);
            let mut opt = make(resumed.params());
            io::load_checkpoint(&path, &resumed.params(), opt.as_mut()).unwrap();
            std::fs::remove_file(&path).unwrap();
            train(&resumed, opt.as_mut(), x, y, 3);
            for ((n, a), (_, b)) in straight.params().iter().zip(resumed.params()) {
                assert_eq!(a.get().dtype(), dtype);
                let same = a.get().to_bytes() == b.get().to_bytes();
                assert!(same, "{name}: {n} differs after resuming on {dev:?}");
            }
            // And the comparison can fail: one step fewer gives other weights.
            let short = build(1, dtype, &dev);
            train(&short, make(short.params()).as_mut(), x, y, 5);
            let differs = (straight.params().iter().zip(short.params()))
                .any(|((_, a), (_, b))| a.get().to_bytes() != b.get().to_bytes());
            assert!(
                differs,
                "{name}: five steps gave the weights of six on {dev:?}"
            );
        }
    }
}

#[test]
fn optimizer_state_is_checked() {
    let dev = Device::cpu();
    let model = Mlp::new(&mut Rng::new(1), &dev);
    let mut opt = Adafactor::new(model.params(), 0.01);
    opt.step(&model.forward(&Tensor::ones(&[2, 6], &dev)).sum().backward());
    let state = opt.state();
    // Factored moments for the matrices, a full one for the vectors.
    assert_eq!(state["0.weight.exp_avg_sq_row"].shape(), [16]);
    assert_eq!(state["0.weight.exp_avg_sq_col"].shape(), [6]);
    assert_eq!(state["0.bias.exp_avg_sq"].shape(), [16]);
    assert_eq!(state["0.bias.step"].to_vec_i32(), [1]);
    for (key, bad) in [
        ("0.weight.exp_avg_sq_col", Tensor::zeros(&[16], &dev)),
        ("0.bias.step", Tensor::from_i32(vec![0], &[1], &dev)),
        ("0.bias.exp_avg", Tensor::zeros(&[16], &dev)),
    ] {
        let mut wrong = state.clone();
        wrong.insert(key.into(), bad);
        assert!(opt.load_state(&wrong).is_err(), "{key} accepted");
    }
    let mut wrong = state.clone();
    wrong.remove("0.bias.step");
    assert!(
        opt.load_state(&wrong).is_err(),
        "buffers without their step accepted"
    );
    let lbfgs_state = {
        let mut l = Lbfgs::new(model.params(), 0.1);
        l.step(&model.forward(&Tensor::ones(&[2, 6], &dev)).sum().backward());
        l.step(&model.forward(&Tensor::ones(&[2, 6], &dev)).sum().backward());
        l.state()
    };
    assert!(opt.load_state(&lbfgs_state).is_err());
    let mut l = Lbfgs::new(model.params(), 0.1);
    l.load_state(&lbfgs_state).unwrap();
    let mut wrong = lbfgs_state.clone();
    wrong.insert("old_dirs.9".into(), Tensor::zeros(&[1], &dev));
    assert!(l.load_state(&wrong).is_err());
}

#[test]
fn adam8_follows_bitsandbytes() {
    let dev = Device::cpu();
    let values = (0..513).map(|i| (i % 37) as f32 * 0.1 - 1.8).collect();
    let p = Param::new(&Tensor::from_vec(values, &[513], &dev));
    let mut opt = Adam8::new(vec![("w".into(), p.clone())], 0.01, 0.1);
    for step in 0..8 {
        let target = (0..513)
            .map(|i| ((i % 19) as f32 - 9.0) * (0.02 * (step + 1) as f32))
            .collect();
        let target = Tensor::from_vec(target, &[513], &dev);
        opt.step(&(&p.get() - &target).square().sum().backward());
    }
    let got = p.get().to_vec();
    let expected = [
        -1.7109349,
        -1.6104577,
        -0.11783745,
        -0.021384548,
        1.4084979,
        1.5072234,
        1.2213107,
    ];
    for (i, expected) in [0, 1, 16, 128, 255, 256, 512].into_iter().zip(expected) {
        assert!(
            (got[i] - expected).abs() < 1e-5,
            "element {i}: got {}, expected {expected}",
            got[i]
        );
    }
}

#[test]
fn adam8_zero_blocks_resume_and_validate_state() {
    let dev = Device::cpu();
    let p = Param::new(&Tensor::zeros(&[513], &dev));
    let mut opt = Adam8::new(vec![("w".into(), p.clone())], 0.01, 0.1);
    opt.step(&p.get().square().sum().backward());
    assert!(p.get().to_vec().iter().all(|&x| x == 0.0));

    let state = opt.state();
    let mut invalid = state.clone();
    invalid.insert(
        "w.exp_avg_codes".into(),
        state["w.exp_avg_codes"].to_dtype(DType::F32),
    );
    assert!(opt.load_state(&invalid).is_err());
    let restored = Param::new(&p.get());
    let mut resumed = Adam8::new(vec![("w".into(), restored.clone())], 0.01, 0.1);
    resumed.load_state(&state).unwrap();
    let target = Tensor::from_vec(
        (0..513).map(|i| (i % 7) as f32 - 3.0).collect(),
        &[513],
        &dev,
    );
    for _ in 0..3 {
        opt.step(&(&p.get() - &target).square().sum().backward());
        resumed.step(&(&restored.get() - &target).square().sum().backward());
    }
    assert_eq!(p.get().to_vec(), restored.get().to_vec());
}

#[test]
fn new_optimizers_follow_pytorch_trajectories() {
    let cases: Vec<(&str, Make, [f32; 2])> = vec![
        (
            "RAdam",
            |p| Box::new(RAdam::new(p, 0.01)),
            [0.9418175, -1.8277628],
        ),
        (
            "NAdam",
            |p| Box::new(NAdam::new(p, 0.01)),
            [0.9584679, -1.9010247],
        ),
        (
            "Adamax",
            |p| Box::new(Adamax::new(p, 0.01)),
            [0.9695548, -1.9108856],
        ),
        (
            "Adadelta",
            |p| Box::new(Adadelta::new(p, 0.01)),
            [0.9998191, -1.9995533],
        ),
        (
            "ASGD",
            |p| {
                let mut o = ASGD::new(p, 0.01);
                o.t0 = 2.0;
                o.lambd = 0.1;
                Box::new(o)
            },
            [0.772719, -1.5497855],
        ),
        (
            "Rprop",
            |p| Box::new(Rprop::new(p, 0.01)),
            [1.0196875, -1.6041949],
        ),
    ];
    let dev = Device::cpu();
    for (name, make, expected) in cases {
        let p = Param::new(&Tensor::from_vec(vec![1.0, -2.0], &[2], &dev));
        let mut opt = make(vec![("w".into(), p.clone())]);
        for i in 0..12 {
            let target = Tensor::from_vec(
                vec![
                    if i % 2 == 0 { 1.5 } else { -1.5 },
                    (i % 3) as f32 * 0.75 - 0.75,
                ],
                &[2],
                &dev,
            );
            opt.step(&(&p.get() - &target).square().sum().backward());
        }
        close(
            name,
            &p.get(),
            &Tensor::from_vec(expected.to_vec(), &[2], &dev),
            2e-5,
        );
    }
}

#[test]
fn training_stage_4_optimizers_resume_and_averages() {
    let dev = Device::cpu();
    let optimizers: Vec<Make> = vec![
        |p| Box::new(Adam8::new(p, 0.01, 0.1)),
        |p| Box::new(RAdam::new(p, 0.01)),
        |p| Box::new(NAdam::new(p, 0.01)),
        |p| Box::new(Adamax::new(p, 0.01)),
        |p| Box::new(Adadelta::new(p, 0.01)),
        |p| Box::new(ASGD::new(p, 0.01)),
        |p| Box::new(Rprop::new(p, 0.01)),
        |p| Box::new(Lars::new(p, 0.01)),
    ];
    for make in optimizers {
        let p = Param::new(&Tensor::from_vec(vec![1.0, -2.0], &[2], &dev));
        let params = vec![("w".to_string(), p.clone())];
        let mut optimizer = make(params);
        for _ in 0..3 {
            optimizer.step(&p.get().square().sum().backward());
        }
        let state = optimizer.state();
        let restored = Param::new(&p.get());
        let mut resumed = make(vec![("w".into(), restored.clone())]);
        resumed.load_state(&state).unwrap();
        for _ in 0..3 {
            optimizer.step(&p.get().square().sum().backward());
            resumed.step(&restored.get().square().sum().backward());
        }
        assert_eq!(p.get().to_vec(), restored.get().to_vec());
    }

    let p = Param::new(&Tensor::from_vec(vec![1.0, -2.0], &[2], &dev));
    let params = vec![("w".to_string(), p.clone())];
    let mut ema = Ema::new(params.clone(), 0.9);
    p.set(&Tensor::from_vec(vec![3.0, -4.0], &[2], &dev));
    ema.update();
    ema.apply();
    close(
        "ema",
        &p.get(),
        &Tensor::from_vec(vec![1.2, -2.2], &[2], &dev),
        1e-6,
    );

    let mut swa = Swa::new(params);
    p.set(&Tensor::from_vec(vec![3.0, -4.0], &[2], &dev));
    swa.update();
    swa.apply();
    close(
        "swa",
        &p.get(),
        &Tensor::from_vec(vec![2.1, -3.1], &[2], &dev),
        1e-6,
    );
}

#[test]
#[should_panic(expected = "Muon takes matrices")]
fn muon_refuses_vectors() {
    let model = Mlp::new(&mut Rng::new(1), &Device::cpu());
    Muon::new(model.params(), 0.02);
}

/// A parameter that two layers share counts once, as in PyTorch's `parameters()`.
#[test]
fn shared_parameters_count_once() {
    for dev in devices() {
        let p = Param::new(&Tensor::from_vec(vec![3.0, 4.0], &[2], &dev));
        let twice = vec![("a".to_string(), p.clone()), ("b".to_string(), p.clone())];
        let square = |p: &Param| (&p.get().square() * 0.5).sum();
        let mut grads = square(&p).backward();
        let norm = forja::optim::clip_grad_norm(&twice, &mut grads, 1.0);
        assert!((norm - 5.0).abs() < 1e-5, "{dev:?}: {norm}");
        close("clipped", grads.get(&p.get()).unwrap(), &Tensor::from_vec(vec![0.6, 0.8], &[2], &dev), 1e-5);

        let run = |params: Vec<(String, Param)>, p: &Param| {
            let mut o = Lbfgs::new(params, 0.1);
            o.max_iter = 3;
            o.minimize(|| square(p));
            p.get().to_vec()
        };
        let once = Param::new(&Tensor::from_vec(vec![3.0, 4.0], &[2], &dev));
        let want = run(vec![("a".to_string(), once.clone())], &once);
        assert_eq!(run(twice, &p), want, "{dev:?}");
    }
}
