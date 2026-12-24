//! Outputs, gradients and training steps against PyTorch, on the CPU and on every GPU.
//! Fixtures come from scripts/gen_fixtures.py.

use forja::nn::{Module, Param, TransformerBlock};
use forja::optim::{AdamW, Sgd};
use forja::{Device, Grads, Rng, Status, Tensor, io};
use std::collections::BTreeMap;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

#[path = "cases/parity.rs"]
mod cases;
use cases::CASES;

const FIXTURES: &[u8] = include_bytes!("data/torch.safetensors");

#[test]
fn softplus_and_mish_tails() {
    for d in devices() {
        for n in [0, 257, 65539] {
            let data: Vec<_> = (0..n)
                .map(|i| match i {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => ((i % 2001) as f32 - 1000.) * 0.1,
                })
                .collect();
            let x = Tensor::from_vec(data.clone(), &[n], &d).requires_grad();
            for mish in [false, true] {
                let y = if mish { x.mish() } else { x.softplus() };
                assert_eq!(y.shape(), &[n]);
                if n == 0 {
                    continue;
                }
                let dx = (&y * -2.0).sum().backward().get(&x).unwrap().to_vec();
                for ((&a, b), g) in data.iter().zip(y.to_vec()).zip(dx) {
                    let v = f64::from(a);
                    let s = v.exp().ln_1p();
                    let t = s.tanh();
                    let p = 1. / (1. + (-v).exp());
                    let (value, deriv) = if mish {
                        (v * t, t + v * (1. - t * t) * p)
                    } else {
                        (s, p)
                    };
                    for (got, want) in [(b, value as f32), (g, (-2. * deriv) as f32)] {
                        assert!(
                            got == want
                                || (got.is_nan() && want.is_nan())
                                || (want.is_finite() && (got - want).abs() <= 3e-6 * want.abs().max(1e-30)),
                            "mish={mish} x={v}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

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

#[track_caller]
fn close(what: &str, got: &Tensor, want: &Tensor, tol: f32) {
    assert_eq!(got.shape(), want.shape(), "{what} on {:?}", got.device());
    let (g, w) = (got.to_vec(), want.to_vec());
    let scale = w.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in g.iter().zip(&w).enumerate() {
        assert!(
            (g - w).abs() <= tol * scale,
            "{what}[{i}] on {:?}: got {g}, want {w}",
            got.device()
        );
    }
}

/// The fixture holds the formula, which the case rebuilds so that gradients reach its inputs.
#[test]
fn layer_norm_layer() {
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        let layer = forja::nn::LayerNorm {
            weight: Param::new(&fx["layer_norm.x1"]),
            bias: Some(Param::new(&fx["layer_norm.x2"])),
            eps: 1e-5,
        };
        close("LayerNorm layer", &layer.forward(&fx["layer_norm.x0"]), &fx["layer_norm.y"], 1e-5);
    }
}

#[test]
fn ops_and_gradients() {
    for dev in devices() {
        let fx = io::from_bytes(FIXTURES, &dev).unwrap();
        for (name, f) in CASES {
            let xs: Vec<Tensor> = (0..)
                .map_while(|i| fx.get(&format!("{name}.x{i}")))
                .map(Tensor::requires_grad)
                .collect();
            assert!(!xs.is_empty(), "no fixture for {name}");
            let y = f(&xs);
            close(name, &y, &fx[&format!("{name}.y")], 1e-5);
            let grads = (&y * &fx[&format!("{name}.w")]).sum().backward();
            for (i, x) in xs.iter().enumerate() {
                close(
                    &format!("{name} grad {i}"),
                    grads.get(x).unwrap(),
                    &fx[&format!("{name}.g{i}")],
                    2e-5,
                );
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

fn train(dev: &Device, name: &str, make: impl Fn(Vec<(String, Param)>) -> Box<dyn FnMut(&Grads)>) {
    let fx: BTreeMap<String, Tensor> = io::from_bytes(FIXTURES, dev).unwrap();
    let model = TransformerBlock::new(16, 4, true, &mut Rng::new(1), dev);
    for (n, p) in model.params() {
        p.set(&fx[&format!("{name}.init.{n}")]);
    }
    let (x, y) = (&fx[&format!("{name}.x")], &fx[&format!("{name}.y")]);
    close(
        "transformer forward",
        &model.forward(x),
        &fx[&format!("{name}.forward")],
        1e-5,
    );
    let mut step = make(model.params());
    for want in fx[&format!("{name}.losses")].to_vec() {
        let loss = model.forward(x).mse(y);
        assert!(
            (loss.item() - want).abs() < 1e-4,
            "{name} loss on {dev:?}: {} vs {want}",
            loss.item()
        );
        step(&loss.backward());
    }
    for (n, p) in model.params() {
        let (mut got, mut want) = (p.get(), fx[&format!("{name}.final.{n}")].clone());
        if n == "attn.qkv.bias" {
            // A key bias shifts all scores of a query equally, which softmax ignores: its exact
            // gradient is 0, and Adam scales the rounding noise that is left into full-size steps.
            let without_k =
                |t: Tensor| Tensor::cat(&[&t.narrow(0, 0, 16), &t.narrow(0, 32, 16)], 0);
            (got, want) = (without_k(got), without_k(want));
        }
        close(&format!("{name} {n}"), &got, &want, 1e-5);
    }
}

#[test]
fn transformer_training_steps() {
    for dev in devices() {
        train(&dev, "adamw", |p| {
            let mut o = AdamW::new(p, 0.01, 0.1);
            Box::new(move |g| o.step(g))
        });
        train(&dev, "sgd", |p| {
            let mut o = Sgd::new(p, 0.05, 0.9);
            Box::new(move |g| o.step(g))
        });
    }
}
