//! Mixture of Experts (`nn::route`, `nn::Routing`, `nn::GatedFeedForward`, `nn::Moe`) against
//! PyTorch in double precision on the CPU and single precision on every device. Fixtures come from
//! `scripts/gen_moe_fixtures.py`.

use forja::nn::{FeedForward, GatedFeedForward, Linear, Moe, MoeConfig, Module, SigmoidRouter, route};
use forja::{DType, Device, Rng, Status, Tensor, Tolerance, io};
use std::collections::BTreeMap;

const FIXTURES: &[u8] = include_bytes!("data/moe.safetensors");

fn devices() -> Vec<Device> {
    let ids: Vec<String> = match std::env::var("FORJA_TEST_DEVICES") {
        Ok(only) => only.split(',').map(String::from).collect(),
        Err(_) => Device::list()
            .into_iter()
            .filter(|d| d.status != Status::DetectedOnly)
            .map(|d| d.id)
            .collect(),
    };
    let others = ids
        .iter()
        .filter(|id| *id != "cpu")
        .map(|id| Device::open(id).unwrap());
    std::iter::once(Device::cpu()).chain(others).collect()
}

fn fixtures() -> BTreeMap<String, Tensor> {
    io::from_bytes(FIXTURES, &Device::cpu()).unwrap()
}

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    let scale = want
        .to_vec_f64()
        .into_iter()
        .filter(|v| v.is_finite())
        .fold(1.0f64, |m, v| m.max(v.abs()));
    let want = want.to_device(&Device::cpu()).to_dtype(got.dtype());
    if let Err(e) = got
        .to_device(&Device::cpu())
        .check_close(&want, Tolerance::absolute(tol * scale))
    {
        panic!("{what} in {:?} on {}: {e}", got.dtype(), got.device().name());
    }
}

fn cast(t: &Tensor, dtype: DType, dev: &Device) -> Tensor {
    t.to_dtype(dtype).to_device(dev)
}

#[test]
fn routing_and_balance_loss_match_pytorch() {
    let fx = fixtures();
    for dev in devices() {
        let dtypes: &[DType] = if dev == Device::cpu() {
            &[DType::F64, DType::F32]
        } else {
            &[DType::F32]
        };
        for &dtype in dtypes {
            let tol = if dtype == DType::F64 { 1e-11 } else { 1e-5 };
            for (name, normalize) in [("route_norm", true), ("route_raw", false)] {
                let logits = cast(&fx[&format!("{name}.logits")], dtype, &dev).requires_grad();
                let routing = route(&logits, 2, normalize);
                assert_eq!(
                    routing.indices.to_vec_i32(),
                    fx[&format!("{name}.indices")].to_vec_i32(),
                    "{name} indices on {}",
                    dev.name()
                );
                close(
                    &format!("{name}.weights"),
                    &routing.weights,
                    &fx[&format!("{name}.y")],
                    tol,
                );
                let aux = routing.balance_loss().reshape(&[1]);
                close(
                    &format!("{name}.aux"),
                    &aux,
                    &fx[&format!("{name}.y1")],
                    tol,
                );
                let w0 = cast(&fx[&format!("{name}.w")], dtype, &dev);
                let w1 = cast(&fx[&format!("{name}.w1")], dtype, &dev);
                let loss = &(&routing.weights * &w0).sum() + &(&aux * &w1).sum();
                let grads = loss.backward();
                close(
                    &format!("{name}.logits.grad"),
                    grads.get(&logits).unwrap(),
                    &fx[&format!("{name}.logits.grad")],
                    tol,
                );
            }
        }
    }
}

#[test]
fn moe_swiglu_and_ffn_match_pytorch() {
    let fx = fixtures();
    for dev in devices() {
        let dtypes: &[DType] = if dev == Device::cpu() {
            &[DType::F64, DType::F32]
        } else {
            &[DType::F32]
        };
        for &dtype in dtypes {
            let tol = if dtype == DType::F64 { 1e-11 } else { 2e-5 };
            let mut rng = Rng::new(0);

            // 1. SwiGLU MoE with shared expert.
            let mut cfg = MoeConfig::new(8, 12, 4);
            cfg.top_k = 2;
            cfg.normalize = true;
            cfg.shared_expert = true;
            let moe = Moe::swiglu(&cfg, &mut rng, &dev);
            for (pname, p) in moe.params() {
                p.convert(dtype);
                p.set(&cast(&fx[&format!("moe_swiglu.{pname}")], dtype, &dev));
            }
            let x = cast(&fx["moe_swiglu.x"], dtype, &dev).requires_grad();
            let (y, routing) = moe.forward_routed(&x);
            assert_eq!(
                routing.indices.to_vec_i32(),
                fx["moe_swiglu.indices"].to_vec_i32()
            );
            close("moe_swiglu.y", &y, &fx["moe_swiglu.y"], tol);
            let w = cast(&fx["moe_swiglu.w"], dtype, &dev);
            let grads = (&y * &w).sum().backward();
            close(
                "moe_swiglu.x.grad",
                grads.get(&x).unwrap(),
                &fx["moe_swiglu.x.grad"],
                tol,
            );
            for (pname, p) in moe.params() {
                let want = &fx[&format!("moe_swiglu.{pname}.grad")];
                let got = grads
                    .get(&p.get())
                    .cloned()
                    .unwrap_or_else(|| Tensor::zeros(p.get().shape(), &dev).to_dtype(dtype));
                close(&format!("moe_swiglu.{pname}.grad"), &got, want, tol);
            }

            // 2. FeedForward MoE with bias, top_k=1, normalize=false, and an unvisited expert.
            let mut cfg2 = MoeConfig::new(6, 10, 3);
            cfg2.top_k = 1;
            cfg2.normalize = false;
            cfg2.bias = true;
            let moe2 = Moe::feed_forward(&cfg2, &mut rng, &dev);
            for (pname, p) in moe2.params() {
                p.convert(dtype);
                p.set(&cast(&fx[&format!("moe_ffn.{pname}")], dtype, &dev));
            }
            let x2 = cast(&fx["moe_ffn.x"], dtype, &dev).requires_grad();
            let (y2, r2) = moe2.forward_routed(&x2);
            assert_eq!(r2.indices.to_vec_i32(), fx["moe_ffn.indices"].to_vec_i32());
            close("moe_ffn.y", &y2, &fx["moe_ffn.y"], tol);
            let w2 = cast(&fx["moe_ffn.w"], dtype, &dev);
            let grads2 = (&y2 * &w2).sum().backward();
            close(
                "moe_ffn.x.grad",
                grads2.get(&x2).unwrap(),
                &fx["moe_ffn.x.grad"],
                tol,
            );
            for (pname, p) in moe2.params() {
                let want = &fx[&format!("moe_ffn.{pname}.grad")];
                let got = grads2
                    .get(&p.get())
                    .cloned()
                    .unwrap_or_else(|| Tensor::zeros(p.get().shape(), &dev).to_dtype(dtype));
                close(&format!("moe_ffn.{pname}.grad"), &got, want, tol);
            }
            // Expert 2 got zero tokens, so its parameters must have no gradient.
            for (pname, p) in moe2.params() {
                if pname.starts_with("experts.2.") {
                    assert!(
                        grads2.get(&p.get()).is_none(),
                        "unvisited {pname} should have no grad"
                    );
                }
            }
        }
    }
}

#[test]
fn moe_edge_cases_and_second_derivatives() {
    let cpu = Device::cpu();
    let mut rng = Rng::new(7);

    // Empty batch: [0, 8] and [2, 0, 8].
    let cfg = MoeConfig::new(8, 12, 4);
    let moe = Moe::swiglu(&cfg, &mut rng, &cpu);
    for shape in [&[0usize, 8][..], &[2, 0, 8][..]] {
        let empty = Tensor::zeros(shape, &cpu);
        let (y, routing) = moe.forward_routed(&empty);
        assert_eq!(y.shape(), shape);
        assert_eq!(routing.indices.shape(), &[0, 2]);
        assert_eq!(routing.weights.shape(), &[0, 2]);
        assert_eq!(routing.balance_loss().item(), 0.0);
    }

    // NaN and Inf propagate cleanly through routing.
    let nan_logits = Tensor::from_vec(vec![f32::NAN, 1.0, 2.0, 0.0, 1.0, 2.0], &[2, 3], &cpu);
    let r_nan = route(&nan_logits, 2, true);
    assert!(r_nan.weights.to_vec()[..2].iter().all(|v| v.is_nan()));
    let inf_logits = Tensor::from_vec(vec![f32::NEG_INFINITY, 0.0, 1.0], &[1, 3], &cpu);
    let r_inf = route(&inf_logits, 2, true);
    assert!(r_inf.weights.to_vec().iter().all(|v| v.is_finite()));

    // Config JSON round-trip and custom expert via Moe::new.
    assert_eq!(MoeConfig::from_json(&cfg.to_json()).unwrap(), cfg);
    let gate = Linear::new(4, 2, false, &mut rng, &cpu);
    let experts = vec![
        GatedFeedForward::new(4, 6, false, &mut rng, &cpu),
        GatedFeedForward::new(4, 6, false, &mut rng, &cpu),
    ];
    let custom = Moe::new(gate, experts, 1);
    let x = Tensor::randn(&[3, 4], &mut rng, &cpu).requires_grad();
    let y = custom.forward(&x);
    assert_eq!(y.shape(), &[3, 4]);

    // Second derivative via backward_graph matches finite differences of first derivative.
    let x64 = Tensor::from_f64(
        vec![0.4, -0.7, 0.2, 0.9, -0.3, 0.5, 0.8, -0.2],
        &[2, 4],
        &cpu,
    )
    .requires_grad();
    let gate_ff = Moe::feed_forward(&MoeConfig::new(4, 6, 2), &mut rng, &cpu);
    for (_, p) in gate_ff.params() {
        p.convert(DType::F64);
    }
    let y = gate_ff.forward(&x64);
    let loss = y.square().sum();
    let g1 = loss.backward_graph().unwrap();
    let dx = g1.get(&x64).unwrap().clone();
    let g2 = dx.square().sum().backward();
    let h_got = g2.get(&x64).unwrap().to_vec_f64();
    // Central finite difference of grad(dx^2.sum()) w.r.t. x64.
    let eps = 1e-6;
    let base = x64.to_vec_f64();
    for i in 0..base.len() {
        let eval = |delta: f64| {
            let mut v = base.clone();
            v[i] += delta;
            let t = Tensor::from_f64(v, &[2, 4], &cpu).requires_grad();
            let l = gate_ff.forward(&t).square().sum();
            let d = l.backward();
            d.get(&t).unwrap().square().sum().to_vec_f64()[0]
        };
        let fd = (eval(eps) - eval(-eps)) / (2.0 * eps);
        assert!(
            (h_got[i] - fd).abs() < 1e-5 * fd.abs().max(1.0),
            "second grad mismatch at {i}: got {}, fd {fd}",
            h_got[i]
        );
    }
    let _ = FeedForward::new(4, 6, &mut rng, &cpu);
}

#[test]
fn sigmoid_routing_matches_transformers() {
    let fx = fixtures();
    let base = SigmoidRouter { scale: 2.5, ..SigmoidRouter::new(4) };
    for dev in devices() {
        let bias = fx["sigmoid.bias"].to_device(&dev);
        for (name, router) in [
            ("plain", SigmoidRouter::new(4)),
            ("biased", SigmoidRouter { normalize: false, ..base.clone() }.with_bias(&bias)),
            ("grouped", SigmoidRouter { groups: (4, 2), ..base.clone() }.with_bias(&bias)),
        ] {
            let get = |what: &str| fx[&format!("sigmoid.{name}.{what}")].to_device(&dev);
            let logits = fx["sigmoid.logits"].to_device(&dev).requires_grad();
            let routing = router.route(&logits);
            // Those of the fixture go by index, and ours from the best to the worst.
            let (indices, order) = routing.indices.sort(-1, false);
            assert_eq!(indices.to_vec_i32(), get("indices").to_vec_i32(), "{name} on {}", dev.name());
            let weights = routing.weights.take_along_axis(-1, &order);
            close(name, &weights, &get("weights"), 1e-6);
            let grads = (&weights * &get("w")).sum().backward();
            close(name, grads.get(&logits).unwrap(), &get("grad"), 1e-6);
        }
        let empty = Tensor::zeros(&[0, 12], &dev);
        assert_eq!(SigmoidRouter { groups: (4, 2), ..base.clone() }.route(&empty).indices.shape(), [0, 4]);
    }
}

/// The layer adds up the experts of its router with the weights of the router, and keeps the bias with the weights.
#[test]
fn a_layer_with_a_sigmoid_router() {
    for dev in devices() {
        let mut rng = Rng::new(5);
        let config = MoeConfig { shared_expert: true, bias: false, ..MoeConfig::new(6, 8, 5) };
        let mut moe = Moe::swiglu(&config, &mut rng, &dev);
        let bias = Tensor::randn(&[5], &mut rng, &dev);
        moe.router = Some(SigmoidRouter { scale: 1.5, ..SigmoidRouter::new(2) }.with_bias(&bias));
        let x = Tensor::randn(&[2, 3, 6], &mut rng, &dev);
        let (y, routing) = moe.forward_routed(&x);
        let flat = x.reshape(&[6, 6]);
        let want = moe.router.as_ref().unwrap().route(&moe.gate.forward(&flat));
        let each: Vec<Tensor> = moe.experts.iter().map(|e| e.forward(&flat).unsqueeze(1)).collect();
        let each = Tensor::cat(&each.iter().collect::<Vec<_>>(), 1);
        let at = want.indices.unsqueeze(-1).expand(&[6, 2, 6]);
        let sum = (&each.take_along_axis(1, &at) * &want.weights.unsqueeze(-1)).sum_axis(1).reshape(&[6, 6]);
        let sum = &sum + &moe.shared_expert.as_ref().unwrap().forward(&flat);
        close("sigmoid layer", &y.reshape(&[6, 6]), &sum, 1e-5);
        assert_eq!(routing.indices.shape(), [6, 2]);
        let params = moe.params();
        assert_eq!((params[1].0.as_str(), params[1].1.requires_grad()), ("gate.e_score_correction_bias", false));
        assert!(y.sum().backward().get(&bias).is_none());
    }
}

#[test]
#[should_panic(expected = "no balance loss")]
fn sigmoid_scores_are_no_probabilities() {
    SigmoidRouter::new(1).route(&Tensor::zeros(&[2, 3], &Device::cpu())).balance_loss();
}

#[test]
#[should_panic(expected = "4 of 12 experts from 1 of 4 groups")]
fn groups_with_too_few_experts() {
    SigmoidRouter { groups: (4, 1), ..SigmoidRouter::new(4) }.route(&Tensor::zeros(&[2, 12], &Device::cpu()));
}
